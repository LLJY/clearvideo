#!/usr/bin/env python3
"""The plan of Longpipe medium on the NPU: where every tensor lives in DDR, what every core does on every pass, and
the transfers that feed it. Pure Python (no IRON): `npu/lp_design.py` turns it into a design, `npu/kernels/lp.cc`
implements what it describes, and `run_layer` runs it in numpy (object by object, as the cores would) so the plan can
be checked bit for bit against the integer oracle (`npu/longpipe.py`, `npu/tests/test_lp_plan.py`) before any
hardware is involved.

Arithmetic (the oracle's `QNet`, calibrated by `longpipe.py calibrate`): int16 activations holding 12-bit values
(u12 after a ReLU/ReLU6, s12 otherwise), 12-bit weights (per output channel) run as two int8 slices w = hi 2^6 + lo,
int32 accumulation of each slice, requantization y = clip(rne_S((2^6 acc_hi + acc_lo + bias) mult [+ skip skip_mult]),
lo, hi). The kernels' matrix unit is the 4x8x8 int16 x int8 mmul: a tile is 4 pixels x 8 channels.

Mapping (layer-sequential, as the ResNet backbone): the 5 columns x 4 cores of columns 0-4 of a design compiled for
its own hardware context. Every layer runs on all 20 cores: column c owns rows [c H/5, (c + 1) H/5) of the output
(every height is a multiple of 5), the four cores of a column split the output of every row: either by channel
blocks ("blk": core j owns blocks [j nb, (j + 1) nb); a tensor whose block count is no multiple of 4 gets zero
blocks) or, for the big tensors with few channels, by pixels ("pix": core j owns pixels [j W/4, (j + 1) W/4) of all
blocks). Activations live in DDR (argument S), one tensor after the other, int16, row y being 4 core areas of PJ bytes
at y * pitch, an area holding [block][pixel][8 channels] of its core's share. A layer runs in passes (bands of output
rows); a pass is three streams per column: activation objects (the input rows, then the residual rows, broadcast to
the column's four cores), weight slots (core j's share, broadcast to the same core of every column) and output
objects (joined by the memtile).

Op kinds: K_MM (every convolution; depthwise ones run as diagonal 8x8 weight blocks, the first one reads the u8 RGBX
input X, the last one reads the resized head input plus X, merged into one block, and writes the u8 alpha through a
256-entry table), K_RS (bilinear x2, its own op, vector arithmetic).

The streams' framing (all sizes multiples of the object sizes below):
    ACT   G_A = 2048 B objects: a byte stream of the pass's segments, each [row][area j][useful bytes of the area]
          (X rows: 512 RGBX pixels = 2048 B, one object)
    W     SLOT = 4608 B objects: per (layer, core, pass) a control object, then the weight slots: 4096 B of weights
          [slice][nob][ib][tap][8 ic][8 oc] int8, then 512 B of aux (per block bias[8], mult[8] int32; the head's
          slot also carries its alpha table at +64)
    OUT   G_O = 1024 B objects per core: its share of a row (padded to a multiple of G_O), the four cores' objects of
          one index forming a joined object
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longpipe as LP  # noqa: E402

NC, NJ = 5, 4                 # columns, cores per column
ES = 2                        # bytes of an activation element
PXB = 8 * ES                  # bytes of a pixel: 8 channels
G_A, G_O = 2048, 1024         # activation / output object bytes
SLOT_W, AUX = 4096, 512
SLOT = SLOT_W + AUX
LUT_AT = SLOT_W + 64          # the head's alpha table in its slot
ARENA = 43264                 # bytes of a core's arena (the 4 KB of data memory left beside the fifos and the stack, less the kernels' statics)
ACT_MAX = 4095               # the largest magnitude of an activation: 12-bit values (a u12 after a ReLU/ReLU6, an s12 else)
TILE = 4                      # pixels of a matrix tile
WSHIFT = 6                    # weights are hi * 2^WSHIFT + lo, lo in [0, 2^WSHIFT)
X_H, X_W, X_PX = 320, 512, 4  # the network input: RGBX u8
X_ROW = X_W * X_PX            # 2048 B = one activation object
# Measurement only (npu/tests/test_longpipe.py profile, a build with -DLP_PROFILE, never installed): the fields of a
# profile record (npu/kernels/lp.cc `Prof`: PROF_N int32 per op and core; a first wait is also added to the field 8
# above it), kept in the arena's tail (PROF_BYTES past ARENA) and drained, G_O bytes an object, after a dispatch's
# last op to S past the scratch.
PROF_FIELDS = ("T0 T1 C_WAIT C_WORK A_WAIT A_WORK W_WAIT W_WORK O_WAIT O_WORK X10 X11 A_WAIT0 X13 W_WAIT0 X15").split()
PROF_N = len(PROF_FIELDS)
PROF_OPS = 24                 # ops of the longest dispatch of a profile build at most (the cores' spare data memory)
PROF_OBJS = (PROF_OPS * PROF_N * 4 + G_O - 1) // G_O
PROF_BYTES = PROF_OPS * PROF_N * 4 + 64    # the records and the stopwatch's last lap
RS_VT = (80 + 8) * PXB        # a resize's scratch in its PART region: the vertical sums of one output row


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def split(n: int, k: int) -> list[tuple[int, int]]:
    base, extra, out, a = n // k, n % k, [], 0
    for i in range(k):
        b = a + base + (1 if i < extra else 0)
        out.append((a, b))
        a = b
    return out


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


# =============================================================================================
# Tensors in DDR
# =============================================================================================
@dataclass
class Tensor:
    name: str
    c: int            # real channels
    h: int
    w: int
    split: str        # "blk" | "pix" | "x" (the network input, not in S)
    nb: int           # blocks of a core's area
    npx: int          # pixels of a core's area
    off: int = 0      # byte offset in S

    @property
    def ob(self) -> int:           # real 8-channel blocks
        return cdiv(self.c, 8)

    @property
    def area(self) -> int:         # useful bytes of one core's share of a row
        return self.nb * self.npx * PXB

    @property
    def pj(self) -> int:           # bytes between areas (padded to the output object)
        return cdiv(self.area, G_O) * G_O

    @property
    def pitch(self) -> int:
        return NJ * self.pj

    @property
    def blocks(self) -> int:       # blocks of a row including the zero ones of a "blk" tensor
        return self.nb * NJ if self.split == "blk" else self.ob

    @property
    def row_bytes(self) -> int:    # bytes of a row as a stream: the four areas' useful bytes
        return X_ROW if self.split == "x" else NJ * self.area

    @property
    def bytes(self) -> int:
        return self.h * self.pitch

    def own(self, j: int) -> tuple[int, int, int, int]:
        """(first block, blocks, first pixel, pixels) core j produces (and its area holds)."""
        if self.split == "blk":
            return j * self.nb, self.nb, 0, self.w
        return 0, self.nb, j * self.npx, self.npx


def make_tensor(name: str, c: int, h: int, w: int) -> Tensor:
    ob = cdiv(c, 8)
    if ob % NJ == 0 or h * w < 8192 or w % (NJ * TILE):
        return Tensor(name, c, h, w, "blk", cdiv(ob, NJ), w)
    return Tensor(name, c, h, w, "pix", ob, w // NJ)


XT = Tensor("x", 3, X_H, X_W, "x", 1, X_W)


# =============================================================================================
# Control object of an op: int32 fields the kernels read
# =============================================================================================
K_MM, K_RS = range(2)
FL_ALPHA = 1                  # the op's output is the u8 alpha (stage [R][npx] u8, drained into O)
FL_WIDE = 2                   # the op's int32 sums may overflow 2^6 acc_hi + acc_lo + bias: the epilogue adds them in 64 bits
SEG_FIELDS = "KIND BYTES NR SPLIT NBA NPXA IB0 CH0".split()      # KIND: 0 tensor rows to IN, 1 residual, 2 X rows
NSEG_MAX = 3
FIELDS = ("KIND NACT NW NOUT FLAGS Y0 R RPC HIN WIN HOUT WOUT K STRIDE PT PL DW SPLIT NB NPX NIBP ICBC NCHUNK NOB "
          "NGROUP SHIFT SKIPM LO HI WSHIFT NSEG IN_OFF IBS ROWB PS LEAD NSLOT SKIP_OFF STAGE_OFF PART_OFF ZERO NK AREA "
          "YMUL YSH").split() + [f"S{i}_{f}" for i in range(NSEG_MAX) for f in SEG_FIELDS]
F = {n: i for i, n in enumerate(FIELDS)}
NFIELDS = len(FIELDS)
CTRL_BYTES = 4 * NFIELDS


def fields_header() -> str:
    lines = ["// Generated by npu/lp_plan.py (fields_header): the control object's int32 fields. Do not edit.", "#pragma once",
             "enum LpField {"]
    lines += [f"  F_{n} = {i}," for i, n in enumerate(FIELDS)]
    lines += [f"  F_COUNT = {NFIELDS}", "};", "enum LpSeg {"]
    lines += [f"  SG_{n} = {i}," for i, n in enumerate(SEG_FIELDS)]
    lines += [f"  SG_N = {len(SEG_FIELDS)}", "};"]
    lines += [f"constexpr int LP_K_MM = {K_MM}, LP_K_RS = {K_RS};", f"constexpr int LP_FL_ALPHA = {FL_ALPHA};",
              f"constexpr int LP_FL_WIDE = {FL_WIDE};",
              f"constexpr int LP_NJ = {NJ};", f"constexpr int LP_G_A = {G_A}, LP_G_O = {G_O};", f"constexpr int LP_SLOT_W = {SLOT_W};",
              f"constexpr int LP_LUT_AT = {LUT_AT};", f"constexpr int LP_ARENA = {ARENA};", f"constexpr int LP_PXB = {PXB};",
              f"constexpr int LP_X_ROW = {X_ROW};"]
    return "\n".join(lines) + "\n"


# =============================================================================================
# One layer on the array
# =============================================================================================
@dataclass
class Seg:
    """One input stream of an op: rows of a tensor, in the order [row][area][useful bytes]."""
    kind: int          # 0: rows go to IN, 1: residual rows go to SKIP, 2: X rows (widened) go to IN
    t: Tensor
    ib0: int           # first IN block of the segment's blocks
    ch0: int = 0       # first channel (lane) in that block (X merged into the head's block)


@dataclass
class Layer:
    name: str
    kind: int
    q: object                       # LP.QLayer
    out: Tensor
    srcs: list[Tensor]
    skip: Tensor | None
    alpha: bool = False             # the head: u8 alpha into O
    lut: np.ndarray | None = None
    rpc: int = 0                    # output rows per column
    bands: list[tuple[int, int]] = field(default_factory=list)   # per pass: (first row of the column's band, rows)
    segs: list[Seg] = field(default_factory=list)
    nib: int = 0                    # IN blocks (a dense layer: the chunks' padded total; depthwise: own blocks)
    icbc: int = 1
    nchunk: int = 1
    nob: int = 1
    ngroup: int = 1
    nslot_w: int = 0                # weight slots of a pass
    rowpos: int = 0                 # pixels of an IN slot row (stride 2: both planes)
    ps: int = 0                     # stride 2: pixels of a plane
    lead: int = 0                   # bytes before slot 0 of every IN block's plane
    wide: bool = False              # the int32 sums can overflow (acc_bound): the epilogue adds in 64 bits
    regions: dict = field(default_factory=dict)
    wbase: int = 0                  # byte offset in W of core 0's block of this layer
    wstride: int = 0                # bytes of one core's block (passes x (ctrl + slots))

    @property
    def npass(self) -> int:
        return len(self.bands)

    @property
    def rs(self) -> bool:
        return self.kind == K_RS

    @property
    def dw(self) -> bool:
        return self.kind == K_MM and self.q.groups > 1

    @property
    def taps(self) -> int:
        return self.q.k * self.q.k

    @property
    def ymul(self) -> tuple[int, int, int]:
        """(YMUL, YSH, PT): the nominal first input row of the output row y is (y * YMUL >> YSH) - PT."""
        return (1, 1, 1) if self.rs else (self.q.stride, 0, self.q.pad[0])

    def nslot(self, r: int) -> int:
        """Rows of the IN window of a pass of r output rows."""
        return min(r // 2 + 2, self.q.hin) if self.rs else (r - 1) * self.q.stride + self.q.k

    def nr(self, r: int) -> int:
        """Rows of the activation stream of a pass of r output rows (the window clamped into the tensor)."""
        return min(self.nslot(r), self.q.hin)

    def ya(self, y: int) -> int:
        m, s, pt = self.ymul
        return ((y * m) >> s) - pt

    def base(self, y: int, r: int) -> int:
        """First source row of the stream of the pass whose first output row (global) is y."""
        return clamp(self.ya(y), 0, self.q.hin - self.nr(r))


def in_geometry(l: Layer, r: int) -> dict:
    """Sizes of the IN region of a pass of r rows: IN[ib][slot][pos] of PXB-byte pixels behind one zero vector (`lead`
    bytes), every row a multiple of 4 pixels (64 bytes) so that a tile's 4 pixels are one aligned vector. A 1x1 layer's
    row is its npx pixels. A larger kernel's row ends in one zero vector (a stride-1 row is npx + 4 pixels; its first
    pixel is position 0, and the taps left of it read the previous row's trailing vector, the first row's the previous
    block's last row's or the lead): the 3x3 / 5x5 taps are shifts of the aligned vectors. A stride-2 row is two planes
    of ps = npx + 4 pixels, the even source columns first (a stride-2 row has no left taps)."""
    npx = l.out.npx
    lead = 0
    if l.rs:
        rowpos, ps = cdiv(npx // 2 + 2, 4) * 4, 0
    elif l.q.k == 1:
        assert l.q.stride == 1, l.name
        rowpos, ps = npx, 0
    elif l.q.stride == 1:
        rowpos, ps, lead = npx + 4, 0, 4 * PXB
    else:
        ps = npx + 4
        rowpos, lead = 2 * ps, 4 * PXB
    nslot = l.nslot(r)
    return dict(rowpos=rowpos, ps=ps, lead=lead, nslot=nslot, ibs=nslot * rowpos * PXB)


def stage_bytes(l: Layer, r: int) -> int:
    return r * l.out.npx if l.alpha else r * l.out.nb * l.out.npx * PXB


def plan_layer(l: Layer) -> None:
    """Passes, slots and arena regions of a layer."""
    q, o = l.q, l.out
    taps = l.taps
    merged = any(sg.ch0 for sg in l.segs)
    nib_src = sum(sg.t.blocks for sg in l.segs if sg.kind != 1 and not sg.ch0)
    if l.rs:
        assert len(l.segs) == 1 and (o.split == "pix" or l.srcs[0].nb == o.nb), l.name
        l.nib, l.icbc, l.nchunk, l.nob = o.nb, 1, 1, 1
    elif l.dw:
        assert l.srcs[0].split == "blk" and o.split == "blk" and l.srcs[0].nb == o.nb, l.name
        l.nib, l.icbc, l.nchunk = o.nb, 1, 1
        l.nob = clamp(SLOT_W // (2 * taps * 64), 1, min(8, o.nb))
    else:
        per_blk = 2 * nib_src * taps * 64                 # two weight slices
        if per_blk <= SLOT_W:
            l.icbc, l.nchunk = nib_src, 1
            l.nob = clamp(SLOT_W // per_blk, 1, min(8, o.nb))
        else:
            l.nchunk = cdiv(nib_src, SLOT_W // (2 * taps * 64))
            l.icbc = cdiv(nib_src, l.nchunk)
            l.nob = 1
        l.nib = l.nchunk * l.icbc
    l.ngroup = 1 if l.rs else cdiv(o.nb, l.nob)
    l.nslot_w = 0 if l.rs else l.ngroup * l.nchunk
    l.rpc = o.h // NC
    assert l.rpc * NC == o.h, l.name
    unit = 2 if l.rs else (8 if l.alpha else 1)           # rows of a pass come in multiples of unit
    assert l.rpc % unit == 0, l.name
    skip_b = lambda r: r * o.nb * o.npx * PXB if l.skip is not None else 0   # noqa: E731
    part_b = lambda r: (RS_VT if l.rs else r * (o.npx // TILE) * 2 * 128 if l.nchunk > 1 else 0)   # noqa: E731
    R = 0
    for r in range(l.rpc, 0, -unit):
        if l.nib * in_geometry(l, r)["ibs"] + in_geometry(l, r)["lead"] + skip_b(r) + stage_bytes(l, r) + part_b(r) <= ARENA:
            R = r
            break
    assert R, f"{l.name}: no pass fits the arena"
    l.bands = [(a * unit, b * unit) for a, b in split(l.rpc // unit, cdiv(l.rpc // unit, R // unit))]
    l.bands = [(a, b - a) for a, b in l.bands]
    Rm = max(r for _, r in l.bands)
    g = in_geometry(l, Rm)
    l.rowpos, l.ps, l.lead = g["rowpos"], g["ps"], g["lead"]
    off, reg = 0, {}
    for name, n in (("in", g["lead"] + l.nib * g["ibs"]), ("skip", skip_b(Rm)), ("stage", stage_bytes(l, Rm)),
                    ("part", part_b(Rm))):
        reg[name] = off
        off += cdiv(n, 64) * 64
    assert off <= ARENA, (l.name, off)
    reg["in"] += g["lead"]                                 # IN_OFF: block 0's slot 0 (ZERO starts LEAD bytes before)
    l.regions = {**reg, "ibs": g["ibs"]}
    if l.skip is not None:
        assert (l.skip.split, l.skip.nb, l.skip.npx, l.skip.h) == (o.split, o.nb, o.npx, o.h), l.name
        l.segs.append(Seg(1, l.skip, 0))
    assert not merged or l.alpha
    # the X rows follow the stream's G_A-aligned part: each is one object
    off_b = 0
    for sg in l.segs:
        if sg.kind == 2:
            assert off_b % G_A == 0, l.name
        off_b += l.nr(Rm) * sg.t.row_bytes


# =============================================================================================
# Weights
# =============================================================================================
def split_weights(wq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int16 weights (|w| < 2^11) -> (hi, lo) int8 with w = hi * 64 + lo, lo in [0, 63]."""
    w = wq.astype(np.int16)
    return (w >> WSHIFT).astype(np.int8), (w & ((1 << WSHIFT) - 1)).astype(np.int8)


def padded_weights(l: Layer) -> np.ndarray:
    """The layer's weights on the padded channel grid: [out blocks * 8, in blocks * 8 (1 for depthwise), K, K] int16,
    input channel c of source i at position ib0_i * 8 + ch0_i + (c - first channel of i)."""
    q, o = l.q, l.out
    k = q.k
    cout_p = o.blocks * 8
    if l.dw:
        wp = np.zeros((cout_p, 1, k, k), np.int16)
        wp[:q.cout, 0] = q.wq[:, 0]
        return wp
    wp = np.zeros((cout_p, l.nib * 8, k, k), np.int16)
    c0 = 0
    for sg in l.segs:
        if sg.kind == 1:
            continue
        n = sg.t.c
        at = sg.ib0 * 8 + sg.ch0
        wp[:q.cout, at: at + n] = q.wq[:, c0:c0 + n]
        c0 += n
    assert c0 == q.cin, (l.name, c0, q.cin)
    return wp


def acc_bound(l: Layer) -> int:
    """The largest magnitude, over the layer's output channels and any input (|x| <= ACT_MAX on every tap with the
    sign of its weight), of each int32 value the epilogue's narrow path forms: 2^6 acc_hi on its own (`upshift(vh,
    6)` converts through a saturating acc64 -> int32, and for a negative weight |2^6 hi| = |w - lo| can exceed |w|),
    and the whole 2^6 acc_hi + acc_lo + bias. A partial sum over fewer input chunks is bounded by the same sums."""
    wp = padded_weights(l).astype(np.int64)
    hi, _ = split_weights(wp)
    bias = np.zeros(l.out.blocks * 8, np.int64)
    bias[:l.q.cout] = l.q.bias
    total = ACT_MAX * np.abs(wp).sum(axis=(1, 2, 3)) + np.abs(bias)
    high = ACT_MAX * np.abs(hi.astype(np.int64) << WSHIFT).sum(axis=(1, 2, 3))
    return int(np.maximum(total, high).max())


def pack_slots(l: Layer, j: int) -> np.ndarray:
    """Core j's weight slots of the layer [nslot_w, SLOT] uint8, in consumption order (block group, input chunk)."""
    q, o = l.q, l.out
    k, taps = q.k, q.k * q.k
    wp = padded_weights(l)
    hi, lo = split_weights(wp)
    ob0 = o.own(j)[0]
    bias = np.zeros(o.blocks * 8, np.int32)
    mult = np.zeros(o.blocks * 8, np.int32)
    bias[:q.cout], mult[:q.cout] = q.bias, q.mult
    assert int(np.abs(mult.astype(np.int64)).max()) * 64 < 2 ** 31, l.name
    out = np.zeros((l.nslot_w, SLOT), np.uint8)
    for g in range(l.ngroup):
        for kc in range(l.nchunk):
            slot = out[g * l.nchunk + kc]
            for sl, wsl in enumerate((hi, lo)):
                for bl in range(l.nob):
                    bo = ob0 + g * l.nob + bl
                    if g * l.nob + bl >= o.nb:
                        continue
                    for ib in range(l.icbc):
                        igl = kc * l.icbc + ib
                        for tap in range(taps):
                            ky, kx = divmod(tap, k)
                            if l.dw:
                                blk = np.zeros((8, 8), np.int8)
                                blk[np.arange(8), np.arange(8)] = wsl[bo * 8:bo * 8 + 8, 0, ky, kx]
                            else:
                                blk = wsl[bo * 8:bo * 8 + 8, igl * 8:igl * 8 + 8, ky, kx].T     # [ic][oc]
                            at = sl * l.nob * l.icbc * taps * 64 + ((bl * l.icbc + ib) * taps + tap) * 64
                            slot[at:at + 64] = blk.reshape(64).view(np.uint8)
            for bl in range(l.nob):
                bo = ob0 + g * l.nob + bl
                if g * l.nob + bl >= o.nb:
                    continue
                aux = np.concatenate([bias[bo * 8:bo * 8 + 8], mult[bo * 8:bo * 8 + 8]]).astype(np.int32)
                slot[SLOT_W + bl * 64: SLOT_W + (bl + 1) * 64] = aux.view(np.uint8)
            if l.lut is not None:
                slot[LUT_AT:LUT_AT + 256] = l.lut
            assert 2 * l.nob * l.icbc * taps * 64 <= SLOT_W and l.nob <= AUX // 64 and (l.lut is None or l.nob == 1)
    return out


def seg_rows(l: Layer, sg: Seg, y0: int, r: int, col: int) -> tuple[int, int]:
    """(first source row, rows) the stream of segment sg carries for a pass of r rows starting at y0 of column col."""
    if sg.kind == 1:
        return col * l.rpc + y0, r
    return l.base(col * l.rpc + y0, r), l.nr(r)


def ctrl_object(l: Layer, p: int) -> np.ndarray:
    """The SLOT-sized control object of pass p of the layer: the int32 fields."""
    q, o = l.q, l.out
    y0, r = l.bands[p]
    segs = [(sg, r if sg.kind == 1 else l.nr(r)) for sg in l.segs]
    total = sum(nr * sg.t.row_bytes for sg, nr in segs)
    nact = cdiv(total, G_A)
    nk = o.pj // G_O
    g = in_geometry(l, r)
    nout = cdiv(r * o.npx, G_O) if l.alpha else r * nk
    ymul, ysh, pt = l.ymul
    v = dict(KIND=l.kind, NACT=nact, NW=l.nslot_w, NOUT=nout, FLAGS=(FL_ALPHA if l.alpha else 0) | (FL_WIDE if l.wide else 0),
             Y0=y0, R=r, RPC=l.rpc,
             HIN=q.hin, WIN=q.win, HOUT=q.hout, WOUT=q.wout, K=q.k, STRIDE=q.stride, PT=pt, PL=q.pad[1],
             DW=int(l.dw or l.rs), SPLIT=int(o.split == "pix"), NB=o.nb, NPX=o.npx, NIBP=l.nib, ICBC=l.icbc,
             NCHUNK=l.nchunk, NOB=l.nob, NGROUP=l.ngroup, SHIFT=q.shift, SKIPM=q.skip_mult, LO=q.lo, HI=q.hi,
             WSHIFT=WSHIFT, NSEG=len(segs), IN_OFF=l.regions["in"], IBS=l.regions["ibs"], ROWB=l.rowpos * PXB, PS=l.ps,
             LEAD=l.lead,
             NSLOT=g["nslot"], SKIP_OFF=l.regions["skip"], STAGE_OFF=l.regions["stage"], PART_OFF=l.regions["part"],
             ZERO=0 if l.rs else l.lead + l.nib * l.regions["ibs"], NK=nk, AREA=o.area, YMUL=ymul, YSH=ysh)
    for i, (sg, nr) in enumerate(segs):
        t = sg.t
        v.update({f"S{i}_KIND": sg.kind, f"S{i}_BYTES": nr * t.row_bytes, f"S{i}_NR": nr, f"S{i}_SPLIT": int(t.split == "pix"),
                  f"S{i}_NBA": t.nb, f"S{i}_NPXA": t.npx, f"S{i}_IB0": sg.ib0, f"S{i}_CH0": sg.ch0})
    f = np.zeros(NFIELDS, np.int32)
    for k_, x in v.items():
        f[F[k_]] = x
    obj = np.zeros(SLOT, np.uint8)
    obj[:CTRL_BYTES] = f.view(np.uint8)
    return obj


def entry_ctrl(nops: int) -> np.ndarray:
    """The object that opens a dispatch on every core: NACT = the number of ops."""
    f = np.zeros(NFIELDS, np.int32)
    f[F["NACT"]] = nops
    obj = np.zeros(SLOT, np.uint8)
    obj[:CTRL_BYTES] = f.view(np.uint8)
    return obj


def prof_ctrl(nobj: int) -> np.ndarray:
    """Profile builds: the object that closes a dispatch on every core: NOUT output objects of the profile records,
    which sit in the arena past ARENA (lp_out's alpha path copies them: a stage of u8 rows)."""
    f = np.zeros(NFIELDS, np.int32)
    f[F["NOUT"]] = nobj
    f[F["FLAGS"]] = FL_ALPHA
    f[F["STAGE_OFF"]] = ARENA
    obj = np.zeros(SLOT, np.uint8)
    obj[:CTRL_BYTES] = f.view(np.uint8)
    return obj


# =============================================================================================
# The whole plan
# =============================================================================================
class Plan:
    """Tensors, layers, their buffers and control objects for a calibrated network (`LP.QNet`)."""

    def __init__(self, qnet):
        self.q = qnet
        by = qnet.by_name()
        tl = by["tail"]
        ex = tl.extra
        ql_up = LP.QLayer("tail.r", "resize", ["expand"], None, 2, 2, 160, 256, 320, 512, lo=0, hi=4095)
        wq = np.asarray(ex["wc"], np.int16)[None]
        ql_tail = LP.QLayer("tail", "conv", ["tail.r", "x"], None, 5, 1, 320, 512, 320, 512, k=3, stride=1,
                            pad=(1, 1, 1, 1), wq=wq, bias=np.array([int(ex["bc"])], np.int32),
                            mult=np.array([int(ex["ml"])], np.int32), shift=int(ex["sl"]), lo=-128, hi=127)
        order = []
        for ql in qnet.layers:
            if ql.op == "tail":
                order += [ql_up, ql_tail]
            elif ql.op != "concat":
                order.append(ql)
        self.tensors: dict[str, Tensor] = {}
        for ql in order:
            if ql.name != "tail":
                self.tensors[ql.name] = make_tensor(ql.name, ql.cout, ql.hout, ql.wout)
        off = 0
        for t in self.tensors.values():
            t.off = off
            off = cdiv(off + t.bytes + G_A, 64) * 64
        self.s_bytes = off
        self.x_bytes = X_H * X_ROW + G_A
        self.o_bytes = X_H * X_W
        self.layers: list[Layer] = []

        def tensors_of(name: str) -> list[Tensor]:
            if name == "x":
                return [XT]
            if name in by and by[name].op == "concat":
                return [self.tensors[s] for s in by[name].src]
            return [self.tensors[name]]

        for ql in order:
            srcs = tensors_of(ql.src[0])
            if ql.name == "tail":
                srcs = [self.tensors["tail.r"], XT]
            skip = self.tensors[ql.skip] if ql.skip else None
            if ql.op == "resize":
                l = Layer(ql.name, K_RS, ql, self.tensors[ql.name], srcs, None)
                l.segs = [Seg(0, srcs[0], 0)]
            else:
                out = make_tensor("alpha", 1, 320, 512) if ql.name == "tail" else self.tensors[ql.name]
                l = Layer(ql.name, K_MM, ql, out, srcs, skip, alpha=ql.name == "tail",
                          lut=np.asarray(ex["lut_alpha"], np.uint8) if ql.name == "tail" else None)
                ib0 = 0
                for t in srcs:
                    if t is XT and l.alpha:
                        l.segs.append(Seg(2, t, 0, 2))
                    else:
                        l.segs.append(Seg(2 if t is XT else 0, t, ib0))
                        ib0 += t.blocks
            plan_layer(l)
            l.wide = not l.rs and acc_bound(l) >= 2 ** 31
            assert not (l.alpha and l.wide), f"{l.name}: the head's epilogue (lp.cc epi_alpha) has no 64-bit path"
            self.layers.append(l)
        w = 0
        for l in self.layers:
            l.wbase = w
            l.wstride = l.npass * (1 + l.nslot_w) * SLOT
            w += NJ * l.wstride
        self.ctrl_base = w
        self.n_entries = 0
        self.profile = False
        self.w_bytes = w

    def layer(self, name: str) -> Layer:
        return next(l for l in self.layers if l.name == name)

    def set_entries(self, ranges: list[tuple[int, int]], profile: bool = False) -> None:
        """The dispatches: ranges of layer indices; every core's W region ends with one control object per entry (and,
        in a profile build, one more per entry: the closing object that drains the records)."""
        self.entries = ranges
        self.profile = profile
        self.n_entries = len(ranges)
        self.w_bytes = self.ctrl_base + (2 if profile else 1) * self.n_entries * NJ * SLOT

    def prof_objs(self, e: int) -> int:
        """Profile objects per core entry e drains after its last op (0: not a profile build)."""
        return cdiv(self.entry_ops(e) * PROF_N * 4, G_O) if self.profile else 0

    def entry_ops(self, e: int) -> int:
        a, b = self.entries[e]
        return sum(l.npass for l in self.layers[a:b])

    def weights(self, l: Layer) -> np.ndarray:
        """The layer's block of W: for each core j, for each pass: the control object, then the weight slots."""
        out = np.zeros(NJ * l.wstride, np.uint8)
        ctrl = [ctrl_object(l, p) for p in range(l.npass)]
        for j in range(NJ):
            slots = pack_slots(l, j) if not l.rs else np.zeros((0, SLOT), np.uint8)
            for p in range(l.npass):
                at = j * l.wstride + p * (1 + l.nslot_w) * SLOT
                out[at:at + SLOT] = ctrl[p]
                out[at + SLOT:at + SLOT * (1 + l.nslot_w)] = slots.reshape(-1)
        return out

    def weights_blob(self) -> np.ndarray:
        w = np.zeros(self.w_bytes, np.uint8)
        for l in self.layers:
            b = self.weights(l)
            w[l.wbase:l.wbase + len(b)] = b
        for e in range(self.n_entries):
            for j in range(NJ):
                at = self.ctrl_off(e, j)
                w[at:at + SLOT] = entry_ctrl(self.entry_ops(e))
                if self.profile:
                    at = self.ctrl_off(e, j, 1)
                    w[at:at + SLOT] = prof_ctrl(self.prof_objs(e))
        return w

    def ctrl_off(self, e: int, j: int, closing: int = 0) -> int:
        """The entry's opening control object (closing 0) or, in a profile build, its closing one (1)."""
        return self.ctrl_base + ((closing * self.n_entries + e) * NJ + j) * SLOT

    # -- DMA patterns: (buffer, offset, sizes, strides) in bytes ----------------------------------
    def act_taps(self, l: Layer, p: int, col: int) -> list[tuple[str, int, list[int], list[int]]]:
        """The fills of pass p's activation stream in column col."""
        y0, r = l.bands[p]
        taps, total = [], 0
        for sg in l.segs:
            base, nr = seg_rows(l, sg, y0, r, col)
            t = sg.t
            if sg.kind == 2:
                taps.append(("X", base * X_ROW, [nr, X_ROW], [X_ROW, 1]))
            else:
                taps.append(("S", t.off + base * t.pitch, [nr, NJ, t.area], [t.pitch, t.pj, 1]))
            total += nr * t.row_bytes
        pad = cdiv(total, G_A) * G_A - total
        if pad:
            taps.append(("S", 0, [pad], [1]))
        return taps

    def out_tap(self, l: Layer, col: int, p0: int = 0, p1: int | None = None) -> tuple[str, int, list[int], list[int]]:
        """The drain of passes [p0, p1) of column col: the joined objects of its rows, in order."""
        o = l.out
        p1 = l.npass if p1 is None else p1
        a = l.bands[p0][0]
        n = sum(r for _, r in l.bands[p0:p1])
        if l.alpha:
            return ("O", (col * l.rpc + a) * X_W, [n // 8, NJ, 8, o.npx], [8 * X_W, o.npx, X_W, 1])
        return ("S", o.off + (col * l.rpc + a) * o.pitch, [n, o.pj // G_O, NJ, G_O], [o.pitch, G_O, o.pj, 1])

    def w_tap(self, l: Layer, j: int, p0: int = 0, p1: int | None = None) -> tuple[str, int, list[int], list[int]]:
        p1 = l.npass if p1 is None else p1
        per = (1 + l.nslot_w) * SLOT
        return ("W", l.wbase + j * l.wstride + p0 * per, [(p1 - p0) * per], [1])


def gather(off: int, sizes: list[int], strides: list[int]) -> np.ndarray:
    """The byte offsets a DMA pattern addresses: row-major over `sizes`, offset off + sum(i_k stride_k)."""
    idx = np.zeros((), np.int64)
    for n, s in zip(sizes, strides):
        idx = idx[..., None] + np.arange(n, dtype=np.int64) * s
    return idx.reshape(-1) + off


# =============================================================================================
# Packing tensors into S (tests)
# =============================================================================================
def put_tensor(S: np.ndarray, t: Tensor, q: np.ndarray) -> None:
    """Write the quantized tensor q [C,H,W] (ints) into S in the tensor's layout (zero blocks elsewhere)."""
    c, h, w = q.shape
    pad = np.zeros((t.blocks * 8, h, w), np.int16)
    pad[:c] = q
    blk = pad.reshape(t.blocks, 8, h, w).transpose(2, 0, 3, 1)               # [y][block][x][8]
    for j in range(NJ):
        b0, nb, x0, npx = t.own(j)
        a = np.ascontiguousarray(blk[:, b0:b0 + nb, x0:x0 + npx])             # [y][bl][x][8] int16
        for y in range(h):
            at = t.off + y * t.pitch + j * t.pj
            S[at:at + t.area] = a[y].reshape(-1).view(np.uint8)


def get_tensor(S: np.ndarray, t: Tensor) -> np.ndarray:
    """The tensor as [C,H,W] int16 from its layout in S."""
    blk = np.zeros((t.h, t.blocks, t.w, 8), np.int16)
    for j in range(NJ):
        b0, nb, x0, npx = t.own(j)
        for y in range(t.h):
            at = t.off + y * t.pitch + j * t.pj
            blk[y, b0:b0 + nb, x0:x0 + npx] = S[at:at + t.area].view(np.int16).reshape(nb, npx, 8)
    return blk.transpose(1, 3, 0, 2).reshape(t.blocks * 8, t.h, t.w)[:t.c]


def x_buffer(plan: Plan, xq: np.ndarray) -> np.ndarray:
    """X from the network input u8 [3,320,512]: RGBX rows (X = 0xA5, ignored by every consumer)."""
    x = np.full((X_H, X_W, X_PX), 0xA5, np.uint8)
    x[..., :3] = np.asarray(xq, np.uint8).transpose(1, 2, 0)
    out = np.zeros(plan.x_bytes, np.uint8)
    out[:X_H * X_ROW] = x.reshape(-1)
    return out


# =============================================================================================
# The kernels, as Python (what npu/kernels/lp.cc does, object by object)
# =============================================================================================
def round_shift(t: np.ndarray, s: int) -> np.ndarray:
    return (t + (1 << (s - 1)) - 1 + ((t >> s) & 1)) >> s


class CoreModel:
    """One core's arena and the three object handlers of an op: act (one input object), w (one weight slot), out (one
    output object). `npu/kernels/lp.cc` implements the same arithmetic and addressing in C++."""

    def __init__(self, col: int, j: int):
        self.col, self.j = col, j
        self.ar = np.zeros(ARENA, np.uint8)
        self.t: np.ndarray | None = None

    def ctrl(self, obj: np.ndarray) -> None:
        self.t = obj[:CTRL_BYTES].view(np.int32).copy()

    def f(self, name: str) -> int:
        return int(self.t[F[name]])

    def own(self) -> tuple[int, int]:
        """(first own block, first own pixel) of the output."""
        f = self.f
        return (0, self.j * f("NPX")) if f("SPLIT") else (self.j * f("NB"), 0)

    def geometry(self, g: int) -> tuple[int, int, int]:
        """(slot of source row 0 of segment g's stream, first slot's nominal row, rows): window of this core's pass."""
        f = self.f
        y0g = self.col * f("RPC") + f("Y0")
        ya = ((y0g * f("YMUL")) >> f("YSH")) - f("PT")
        nr = f(f"S{g}_NR")
        base = clamp(ya, 0, f("HIN") - nr)
        return base, ya, nr

    # -- activations ------------------------------------------------------------------------
    def act(self, obj: np.ndarray, s: int) -> None:
        f = self.f
        if s == 0:
            self.ar[f("IN_OFF") - f("LEAD"):f("IN_OFF") - f("LEAD") + f("ZERO")] = 0
        soff, s0 = s * G_A, 0
        for g in range(f("NSEG")):
            n = f(f"S{g}_BYTES")
            lo, hi = max(s0, soff), min(s0 + n, soff + G_A)
            if lo < hi:
                if f(f"S{g}_KIND") == 2:
                    assert lo == soff and hi - lo == X_ROW and (lo - s0) % X_ROW == 0
                    self.x_row(g, obj[:X_ROW], (lo - s0) // X_ROW)
                else:
                    self.seg_piece(g, obj, lo - soff, lo - s0, hi - lo)
            s0 += n

    def seg_piece(self, g: int, obj: np.ndarray, oo: int, rel: int, n: int) -> None:
        f = self.f
        chunk = f(f"S{g}_NPXA") * PXB
        area = f(f"S{g}_NBA") * chunk
        rowb = NJ * area
        pos, end = rel, rel + n
        while pos < end:
            row, r1 = divmod(pos, rowb)
            a, r2 = divmod(r1, area)
            bl, c0 = divmod(r2, chunk)
            m = min(end - pos, chunk - c0)
            self.copy_run(g, row, a, bl, c0 // PXB, obj[oo + pos - rel: oo + pos - rel + m])
            pos += m

    def xrange(self) -> tuple[int, int, int]:
        """(first source x kept, end, x of position 0): the source columns this core's pixels read. A stride-1 row's
        position 0 is the core's first output pixel (the taps left of it are the negative positions), a stride-2
        row's the first source column its first pixel reads, and a resize row's the first column it keeps."""
        f = self.f
        _, px0 = self.own()
        if f("KIND") == K_RS:
            xa = max(px0 // 2 - 1, 0)
            return xa, min((px0 + f("NPX")) // 2 + 1, f("WIN")), xa
        x00 = px0 * f("STRIDE") - f("PL")
        return max(x00, 0), min((px0 + f("NPX") - 1) * f("STRIDE") - f("PL") + f("K"), f("WIN")), (x00 if f("STRIDE") == 2 else px0)

    def position(self, x: int, x00: int) -> int:
        f = self.f
        c = x - x00
        if f("KIND") == K_MM and f("STRIDE") == 2:
            return (c & 1) * f("PS") + (c >> 1)
        return c

    def slot_of(self, g: int, row: int) -> int:
        f = self.f
        base, ya, _ = self.geometry(g)
        slot = row if f("KIND") == K_RS else base + row - ya
        return slot if 0 <= slot < f("NSLOT") else -1

    def copy_run(self, g: int, row: int, a: int, bl: int, px: int, data: np.ndarray) -> None:
        f, ar = self.f, self.ar
        npix = len(data) // PXB
        if f(f"S{g}_KIND") == 1:                        # residual: only this core's area
            if a == self.j:
                dst = f("SKIP_OFF") + ((row * f("NB") + bl) * f("NPX") + px) * PXB
                ar[dst:dst + len(data)] = data
            return
        split = f(f"S{g}_SPLIT")
        b = (0 if split else a * f(f"S{g}_NBA")) + bl
        x_first = (a * f(f"S{g}_NPXA") if split else 0) + px
        slot = self.slot_of(g, row)
        if slot < 0:
            return
        ob0, _ = self.own()
        if f("DW"):
            if not ob0 <= b < ob0 + f("NB"):
                return
            ib = b - ob0
        else:
            ib = f(f"S{g}_IB0") + b
        xa, xb, x00 = self.xrange()
        for x in range(max(x_first, xa), min(x_first + npix, xb)):
            dst = f("IN_OFF") + ib * f("IBS") + slot * f("ROWB") + self.position(x, x00) * PXB
            ar[dst:dst + PXB] = data[(x - x_first) * PXB:(x - x_first + 1) * PXB]

    def x_row(self, g: int, row_bytes: np.ndarray, row: int) -> None:
        """An X row: its RGBX pixels widened to int16 into lanes ch0..ch0+3 of the pixels of block ib0."""
        f, ar = self.f, self.ar
        slot = self.slot_of(g, row)
        if slot < 0:
            return
        xa, xb, x00 = self.xrange()
        px = row_bytes.reshape(X_W, X_PX)
        ar16 = ar.view(np.int16)
        for x in range(xa, xb):
            dst = (f("IN_OFF") + f(f"S{g}_IB0") * f("IBS") + slot * f("ROWB") + self.position(x, x00) * PXB) // 2 + f(f"S{g}_CH0")
            ar16[dst:dst + 4] = px[x]

    # -- weights / compute ------------------------------------------------------------------
    def w(self, slot: np.ndarray, s: int) -> None:
        f, ar = self.f, self.ar
        nchunk, icbc, nob, k_ = f("NCHUNK"), f("ICBC"), f("NOB"), f("K")
        taps = k_ * k_
        g, kc = divmod(s, nchunk)
        R, npx, nb, s_ = f("R"), f("NPX"), f("NB"), f("STRIDE")
        tp_n = npx // TILE
        T = R * tp_n
        ar16 = ar.view(np.int16)
        nw = 2 * nob * icbc * taps * 64
        wt = slot[:nw].view(np.int8).reshape(2, nob, icbc, taps, 8, 8).astype(np.int64)
        aux = slot[SLOT_W:].view(np.int32).reshape(8, 16)
        t = np.arange(T)
        rr, tp = t // tp_n, t % tp_n
        has_skip = f(f"S{f('NSEG') - 1}_KIND") == 1
        for bl in range(nob):
            blk = g * nob + bl
            if blk >= nb:
                break
            acc = [np.zeros((T, 4, 8), np.int64) for _ in range(2)]
            po = f("PART_OFF")
            if kc > 0:
                part = ar[po:po + T * 256].view(np.int32).reshape(2, T, 4, 8).astype(np.int64)
                acc = [part[0].copy(), part[1].copy()]
            for ib in range(icbc):
                ibg = blk if f("DW") else kc * icbc + ib
                for tap in range(taps):
                    dy, dx = divmod(tap, k_)
                    toff = dy * f("ROWB") + ((dx - f("PL")) * PXB if s_ == 1 else ((dx & 1) * f("PS") + (dx >> 1)) * PXB)
                    off = f("IN_OFF") + ibg * f("IBS") + rr * s_ * f("ROWB") + tp * TILE * PXB + toff
                    a = ar16[(off // 2)[:, None] + np.arange(32)[None, :]].reshape(T, 4, 8).astype(np.int64)
                    for sl in range(2):
                        acc[sl] += np.einsum("tmk,kn->tmn", a, wt[sl, bl, ib, tap])
            if kc < nchunk - 1:
                ar[po:po + T * 256] = np.stack(acc).astype(np.int32).reshape(-1).view(np.uint8)
                continue
            bias, mult = aux[bl, :8].astype(np.int64), aux[bl, 8:].astype(np.int64)
            p = ((acc[0] << f("WSHIFT")) + acc[1] + bias[None, None, :]) * mult[None, None, :]
            if has_skip:
                so = f("SKIP_OFF")
                sk = ar[so:so + R * nb * npx * PXB].view(np.int16).reshape(R, nb, npx, 8)[:, blk]
                p = p + sk.reshape(T, 4, 8).astype(np.int64) * f("SKIPM")
            y = np.clip(round_shift(p, f("SHIFT")), f("LO"), f("HI")).astype(np.int16)
            so = f("STAGE_OFF")
            if f("FLAGS") & FL_ALPHA:
                lut = slot[LUT_AT:LUT_AT + 256]
                a8 = lut[y[:, :, 0].astype(np.int64) + 128]                       # [T][4]
                ar[so:so + R * npx] = a8.reshape(R, npx).reshape(-1)
                continue
            st = ar[so:so + R * nb * npx * PXB].view(np.int16).reshape(R, nb, npx, 8)
            st[:, blk] = y.reshape(R, tp_n * 4, 8)

    def resize(self) -> None:
        """K_RS: bilinear x2 of the loaded source rows into the stage."""
        f, ar = self.f, self.ar
        R, nb, npx, nslot = f("R"), f("NB"), f("NPX"), f("NSLOT")
        xa, xb, _ = self.xrange()
        n = xb - xa
        base, _, _ = self.geometry(0)
        y0g = self.col * f("RPC") + f("Y0")
        _, px0 = self.own()
        ar16 = ar.view(np.int16)
        st = ar[f("STAGE_OFF"):f("STAGE_OFF") + R * nb * npx * PXB].view(np.int16).reshape(R, nb, npx, 8)
        xo = np.arange(px0, px0 + npx)
        ii = (xo >> 1) - xa
        for ib in range(nb):
            for r in range(R):
                Y = y0g + r
                i = Y >> 1
                ra, rb, wa, wb = (i, i + 1, 3, 1) if Y & 1 else (i - 1, i, 1, 3)
                rows = []
                for rr_ in (ra, rb):
                    sl = clamp(rr_, 0, f("HIN") - 1) - base
                    o = (f("IN_OFF") + ib * f("IBS") + sl * f("ROWB")) // 2
                    rows.append(ar16[o:o + n * 8].reshape(n, 8).astype(np.int64))
                v = wa * rows[0] + wb * rows[1]
                vt = np.concatenate([v[:1], v, v[-1:]])
                prev, cur, nxt = vt[ii], vt[ii + 1], vt[ii + 2]
                out = np.where((xo & 1)[:, None] == 1, 3 * cur + nxt, prev + 3 * cur)
                st[r, ib] = ((out + 8) >> 4).astype(np.int16)

    # -- output -----------------------------------------------------------------------------
    def out(self, s: int) -> np.ndarray:
        f, ar = self.f, self.ar
        if s == 0 and f("KIND") == K_RS:
            self.resize()
        obj = np.zeros(G_O, np.uint8)
        so = f("STAGE_OFF")
        if f("FLAGS") & FL_ALPHA:
            obj[:] = ar[so + s * G_O: so + (s + 1) * G_O]
            return obj
        r, kk = divmod(s, f("NK"))
        area = f("AREA")
        n = max(0, min(G_O, area - kk * G_O))
        at = so + r * area + kk * G_O
        obj[:n] = ar[at:at + n]
        return obj


def run_layer(plan: Plan, l: Layer, S: np.ndarray, W: np.ndarray, X: np.ndarray, O: np.ndarray) -> None:
    """Run the layer as the array would (every column, pass and core, object by object), reading and writing S/O."""
    bufs = {"S": S, "X": X, "W": W}
    cores = [[CoreModel(c, j) for j in range(NJ)] for c in range(NC)]
    for p in range(l.npass):
        for c in range(NC):
            stream = np.concatenate([bufs[b][gather(off, sz, st)] for b, off, sz, st in plan.act_taps(l, p, c)])
            for j in range(NJ):
                base = l.wbase + j * l.wstride + p * (1 + l.nslot_w) * SLOT
                core = cores[c][j]
                core.ctrl(W[base:base + SLOT])
                nact, nw, nout = core.f("NACT"), core.f("NW"), core.f("NOUT")
                assert len(stream) == nact * G_A, (l.name, len(stream), nact)
                for s in range(nact):
                    core.act(stream[s * G_A:(s + 1) * G_A], s)
                for s in range(nw):
                    core.w(W[base + SLOT * (1 + s): base + SLOT * (2 + s)], s)
                o, nk = l.out, core.f("NK")
                y0, _ = l.bands[p]
                for s in range(nout):
                    obj = core.out(s)
                    if l.alpha:
                        r0 = c * l.rpc + y0 + 8 * s
                        for rr in range(8):
                            O[(r0 + rr) * X_W + j * o.npx: (r0 + rr) * X_W + (j + 1) * o.npx] = obj[rr * o.npx:(rr + 1) * o.npx]
                    else:
                        rr, kk = divmod(s, nk)
                        dst = o.off + (c * l.rpc + y0 + rr) * o.pitch + j * o.pj + kk * G_O
                        S[dst:dst + G_O] = obj


def summary(plan: Plan) -> str:
    rows = [f"{'layer':10s} {'kind':4s} {'out':>16s} {'passes':>6s} {'R':>3s} {'slots':>5s} {'W KB/core':>9s} {'IN KB':>6s}"]
    for l in plan.layers:
        o = l.out
        rows.append(f"{l.name:10s} {'RS' if l.rs else ('DW' if l.dw else 'MM'):4s} {f'{o.c}x{o.h}x{o.w} {o.split}':>16s} "
                    f"{l.npass:6d} {max(r for _, r in l.bands):3d} {l.nslot_w:5d} {l.wstride / 1024:9.1f} "
                    f"{l.nib * l.regions['ibs'] / 1024:6.1f}")
    ops = sum(l.npass for l in plan.layers)
    rows.append(f"{len(plan.layers)} layers, {ops} ops, S {plan.s_bytes / 1e6:.2f} MB, W {plan.w_bytes / 1e6:.2f} MB, "
                f"X {plan.x_bytes / 1e3:.0f} KB, O {plan.o_bytes / 1e3:.0f} KB")
    return "\n".join(rows)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("header", help="write npu/kernels/lp_fields.h")
    sub.add_parser("summary", help="the layers of the calibrated network")
    a = ap.parse_args()
    if a.cmd == "header":
        (HERE / "kernels" / "lp_fields.h").write_text(fields_header())
    else:
        print(summary(Plan(LP.load_qnet())))


if __name__ == "__main__":
    main()
