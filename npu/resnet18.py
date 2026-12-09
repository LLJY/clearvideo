#!/usr/bin/env python3
"""IRON ResNet-18 backbone: the shipped SVDLUT PPR10K retoucher's ResNet-18 (`enhance_lut.SHIPPED_RETOUCHER`) on
columns 0-4 of the resident design (npu/design.py).

Bit-exact with the integer oracle (`npu/oracle.py`, the calibrated `resnet18_q.npz`): input `rgb224` u8 HWC, output
the global-average-pool int32 sums of the 512 channels (the host multiplies by `avgpool.out_scale`, as
`oracle.resnet_features_q`).

Mapping (layer-sequential, every layer on all 20 cores):
* Column c (0-4) owns a contiguous range of every layer's output rows (as even as the row count allows); the four
  cores of a column (rows 2-5, j = 0-3) split the layer's output channels: core j owns blocks [j*nbc, (j+1)*nbc) of
  8 channels (nbc = blocks / 4; the stem: blocks j and j+4; the max pool: 2j and 2j+1).
* Activations live in DDR (argument S) between layers, row-major blocked: row y of a tensor is [C/8][W][8] bytes,
  so one stage-1..4 row is 3584 bytes, and the four cores of a column together emit exactly one row (896 bytes each).
  The network input X is RGBX: the host copies rgb224 into it with a zero fourth byte per pixel (896 bytes a row).
  Residuals do not: the layer whose output is a later layer's residual keeps its rows of the column's band (its
  core's blocks) in a keep region at the top of the core's arena, and the residual's consumer overwrites it in place
  with its own output (`keep_out`, `keep_src`; a residual never crosses the dispatch boundary).
* Streams (one ObjectFifo each, slots of fixed size):
    A_c   shim c -> the 4 cores of column c (broadcast): the column's input rows, 3584 B each
    W_j   shim j -> core j of every column (broadcast across columns): core group j's weight slots, 4672 B each:
          one output block x one input-channel chunk of 64 (a whole 1x1 or stem block), then bias[8], mult[8]
    O_c   the 4 cores of column c -> memtile c (join) -> shim c: one output row (or the pooled sums) per object
  The weights are read from DDR once per pass of a layer, one task per core group and layer (the weight stream
  bounds layer 4, see `test_resnet18.py profile`); a 3x3 layer's column reads its input rows once: the cores carry
  the rows two passes share over in the arena (`carry`, `pass_input`).
* A layer runs in passes: a pass is the band of output rows whose padded input rows and outputs fit the core's arena
  beside the keep region; all columns run the same number of passes. One TaskGroup per layer: its drains land in S
  before the next layer's fills read them.
* Two dispatches a frame (design.py entries backbone_a, backbone_b): the stem to SPLIT_AFTER, then the rest, so no
  single dispatch holds the array for the whole network. Nothing but S crosses between them. Each dispatch opens
  with a control object on every column's A stream (from W, see `op_ranges`) naming the op range the cores run, so a
  core never depends on where its program stopped before: another context's dispatch in between reloads the array
  and restarts every core program (without the control object, backbone_b then hung the NPU).
* Every core runs the same program (`core`), a loop over its op table: one op = one pass of one layer; the kernels
  (`npu/kernels/rn18.cc`) read shapes, offsets and requantization constants from the table, so the core program and
  the kernel object are the same for every layer (program memory is 16 KB a core).
* The stem's 7x7/2 convolution runs as a 7-row x 4-pair convolution over RGBX pixel pairs (pair q = pixels 2q-4,
  2q-3, eight bytes; the first pixel of a window and the X lanes get zero weights), so the stem needs no im2col: the
  core copies RGBX rows into a zero-padded row ring. The global average pool is fused into the last convolution's
  epilogue: each column returns the int32 sums of its rows, the host adds the five (exact integers) and scales.

Arguments: X RGBX rows (+ slack the stem's last fill reads past), W `backbone.weights` (weights_blob), S the
scratch (every layer's output, then the pooled sums at FEAT_OFF: [column 5][core 4][896 B], the first 512 B of
each holding that core's 128 channel sums as int32).
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(KERNELS))
import oracle as O  # noqa: E402
import pack  # noqa: E402

COLS = (0, 1, 2, 3, 4)
NJ = 4                       # cores per column (rows 2-5)
ACT = 3584                   # activation object: one stage-1..4 row
SLOT_W = 4608                # weight bytes of a slot
SLOT = SLOT_W + 64           # + bias[8], mult[8]
OUT = 896                    # one core's share of an output row
PROF_REC = 7                 # int32 per op of a profile record (rn18.cc `Prof`)
PROF_BYTES = len(COLS) * NJ * OUT   # one dispatch's profile records: [column][core][OUT bytes]
E = 32                       # int32 fields per op (rn18.cc `Field`)
ARENA = 36864                # arena bytes per core (rn18.cc's regions)
FEAT_BYTES = 512             # 16 blocks x 8 int32: the pooled sums of one core
IN_W, IN_C = 224, 4          # X is RGBX
X_ROW = IN_W * IN_C
X_BYTES = IN_W * X_ROW + ACT
STEM_LEAD = 16               # bytes before pixel 0 of a stem row in the arena (rn18.cc): pair q at byte 8q
STEM_ROW = 960               # bytes of a stem row: STEM_LEAD + X_ROW + zeros, up to the vector of pairs 112-119
STEM, MAXP, C3S1, C3S2, C1S2 = range(5)
FL_OUT_S8, FL_SKIP, FL_SKIP_S8, FL_AVG, FL_AVG_FIRST, FL_KEEP = 1, 2, 4, 8, 16, 32
FIELDS = ("KIND NACT NW NOUT R SLOT0 WIN WK WOUT ICB NBC BLK0 NCHUNK ICBC SHIFT SKIPM FLAGS IN_OFF IN_ROW "
          "SKIP_OFF STAGE_OFF PART_OFF ZERO FEAT_OFF IBS ROWSTEP NROWS PB LEAD CARRY CFROM").split()
F = {n: i for i, n in enumerate(FIELDS)}
SPLIT_AFTER = "layer2.1.conv2"   # the last layer of backbone_a (balances the two dispatches, measured)


def ceil8(n: int) -> int:
    return -(-n // 8) * 8


def ceil64(n: int) -> int:
    return -(-n // 64) * 64


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


@cache
def qnet() -> O.QNet:
    return O.load_qnet("resnet18")


# =============================================================================================
# Plan: layers, tensors, partitions
# =============================================================================================
@dataclass
class Tensor:
    name: str
    c: int
    h: int
    w: int
    off: int = 0             # byte offset in S (X for the input)
    signed: bool = False

    @property
    def row(self) -> int:
        return self.c * self.w if self.name != "x" else self.w * IN_C

    @property
    def bytes(self) -> int:
        return self.h * self.row


@dataclass
class Layer:
    q: O.QLayer
    kind: int
    src: Tensor
    out: Tensor
    skip: Tensor | None
    nbc: int
    nchunk: int
    icbc: int
    rows: list[tuple[int, int]] = field(default_factory=list)    # per column: output rows [a, b)
    npass: int = 1
    passes: list[list[tuple[int, int]]] = field(default_factory=list)  # per column: per pass [y0, y1)
    r: int = 0               # output rows of the arena geometry every pass uses (the longest pass)
    avg: bool = False
    wbase: int = 0           # byte offset of the layer's slots in W
    keep_out: bool = False   # its output stays in the arena's keep region (a later layer's residual)
    keep_src: bool = False   # its residual is the keep region (overwritten in place with its output)
    keep_res: int = 0        # bytes the keep region takes at the top of the arena while this layer runs
    keep_off: int = 0        # arena offset of the keep region this layer writes or reads

    @property
    def name(self) -> str:
        return self.q.name

    @property
    def wk(self) -> int:
        return ceil8(self.q.wout)

    @property
    def nslot(self) -> int:  # weight slots of one core per pass
        return 0 if self.kind == MAXP else self.nbc * self.nchunk

    def blocks(self, j: int) -> list[int]:
        if self.kind == STEM:
            return [j, j + NJ]
        return list(range(j * self.nbc, (j + 1) * self.nbc))

    @property
    def pb(self) -> int:
        return self.wk // 8

    # --- arena geometry of a pass of r output rows (rn18.cc's IN layouts)
    def pitch(self) -> int:
        """C3S1, C3S2: the 64-byte vectors of one input row in a block's plane."""
        if self.kind == C3S1:
            return self.pb + (1 if self.src.w == self.wk else 0)
        return 2 * self.pb

    def lead(self) -> int:
        """Bytes before the first input row of a block's plane (C3S1, C3S2: one zero vector)."""
        return 64 if self.kind in (C3S1, C3S2) else 0

    def in_row(self) -> int:
        """Bytes between consecutive input rows."""
        icb, wk = self.q.cin // 8, self.wk
        if self.kind in (C3S1, C3S2):
            return self.pitch() * 64
        return {STEM: STEM_ROW, MAXP: 2 * 2 * (wk + 1) * 8, C1S2: icb * wk * 8}[self.kind]

    def ibs(self, r: int) -> int:
        """Bytes between input-channel blocks."""
        wk = self.wk
        if self.kind in (C3S1, C3S2):
            return self.nslots(r) * self.in_row() + 2 * 64
        return {STEM: 0, MAXP: 2 * (wk + 1) * 8, C1S2: wk * 8}[self.kind]

    def in_bytes(self, r: int) -> int:
        if self.kind in (C3S1, C3S2):
            return self.q.cin // 8 * self.ibs(r)
        return self.nslots(r) * self.in_row()

    def nslots(self, r: int) -> int:
        return {STEM: 2 * r + 5, MAXP: 2 * r + 1, C3S1: r + 2, C3S2: 2 * r + 1, C1S2: r}[self.kind]

    def in_rows(self, y0: int, r: int) -> tuple[int, int, int, int]:
        """Input rows the pass [y0, y0+r) reads: (first, count, row step, arena slot of the first)."""
        h = self.src.h
        first = {STEM: 2 * y0 - 3, MAXP: 2 * y0 - 1, C3S1: y0 - 1, C3S2: 2 * y0 - 1, C1S2: 2 * y0}[self.kind]
        if self.kind == C1S2:
            return first, r, 2, 0
        a, b = max(first, 0), min(first + self.nslots(r), h)
        return a, b - a, 1, a - first

    def nin(self, nrows: int) -> int:
        """Activation objects carrying the pass's input rows: 4 RGBX rows (stem), half a row (max pool), two even
        rows of even pixels (downsample), else one row."""
        return {STEM: cdiv(nrows, 4), MAXP: 2 * nrows, C1S2: cdiv(nrows, 2)}.get(self.kind, nrows)

    def carry(self) -> int:
        """C3S1, C3S2: the input rows a pass shares with the next one, which the core carries over in the arena."""
        return {C3S1: 2, C3S2: 1}.get(self.kind, 0)

    def pass_input(self, col: int, p: int) -> tuple[int, int, int, int]:
        """Pass p of column col: (arena slot of its first new input row, its new input rows, the rows carried over
        from the previous pass to slots 0.., the previous pass's slot of the first of them)."""
        y0, y1 = self.passes[col][p]
        if p == 0 or not self.carry():
            _, nrows, _, slot0 = self.in_rows(y0, y1 - y0)
            return slot0, nrows, 0, 0
        py0, py1 = self.passes[col][p - 1]
        if self.kind == C3S1:   # slot k holds row y0 - 1 + k
            return 2, min(y1 + 1, self.src.h) - (y0 + 1), 2, py1 - py0
        return 1, 2 * (y1 - y0), 1, 2 * (py1 - py0)   # C3S2: slot k holds row 2 y0 - 1 + k

    def col_input(self, col: int) -> tuple[int, int]:
        """C3S1, C3S2: (first, count) of the input rows column col reads, every pass's new rows in order."""
        y0, y1 = self.passes[col][0]
        first = self.in_rows(y0, y1 - y0)[0]
        n = sum(self.pass_input(col, p)[1] for p in range(self.npass))
        assert first + n == (min(self.rows[col][1] + 1, self.src.h) if self.kind == C3S1 else 2 * self.rows[col][1])
        return first, n

    def regions(self, r: int) -> dict[str, int]:
        """Arena offsets of a pass of r rows; 'end' is the bytes used."""
        off, reg = 0, {}

        def take(name, n):
            nonlocal off
            reg[name] = off
            off += ceil64(n)

        take("in", self.in_bytes(r))
        # the outputs (unless kept: a residual's producer and consumer use the keep region; residuals arrive there)
        take("stage", r * self.nbc * self.wk * 8 if self.kind != MAXP and not self.keep_out else 0)
        # int32 sums: every tile's across input-channel chunks, else one group of four tiles
        take("part", 0 if self.kind == MAXP else cdiv(r * self.pb, 4) * 1024 if self.nchunk > 1 else 1024)
        reg["end"] = off
        return reg


def split(n: int, k: int) -> list[tuple[int, int]]:
    """n rows into k contiguous ranges, the first n % k one longer."""
    base, extra, out, a = n // k, n % k, [], 0
    for i in range(k):
        b = a + base + (1 if i < extra else 0)
        out.append((a, b))
        a = b
    return out


@cache
def plan() -> tuple[list[Layer], dict[str, Tensor], int, int]:
    """(layers, tensors, S bytes, W bytes)."""
    q = qnet()
    tensors = {"x": Tensor("x", IN_C, IN_W, IN_W)}
    layers: list[Layer] = []
    for ql in q.layers:
        if ql.op == "avgpool":
            layers[-1].avg = True
            continue
        out = Tensor(ql.name, ql.cout, ql.hout, ql.wout, signed=ql.lo < 0)
        tensors[ql.name] = out
        src = tensors[ql.src[0]]
        if ql.op == "maxpool":
            kind = MAXP
        elif ql.k == 7:
            kind = STEM
        elif ql.k == 3:
            kind = C3S1 if ql.stride == 1 else C3S2
        else:
            assert ql.k == 1 and ql.stride == 2, ql.name
            kind = C1S2
        ocb, icb = ql.cout // 8, ql.cin // 8
        nbc = 2 if kind in (STEM, MAXP) else ocb // NJ
        nchunk, icbc = (icb // 8, 8) if kind in (C3S1, C3S2) else (1, 1 if kind == STEM else icb)
        layers.append(Layer(ql, kind, src, out, tensors[ql.skip] if ql.skip else None, nbc, nchunk, icbc))
    assert all(t.signed is False for n, t in tensors.items() if not n.endswith(".ds")), "only downsamples are s8"

    for L in layers:
        L.rows = split(L.q.hout, len(COLS))
    # Residuals stay on chip: a layer whose output is a later layer's residual keeps its rows of the column's band
    # (its core's blocks) in a region at the top of the arena; the consumer reads it there and overwrites it in place
    # with its own output, and every layer in between leaves the region alone.
    index = {L.name: i for i, L in enumerate(layers)}
    cut = index[SPLIT_AFTER] + 1
    for i, L in enumerate(layers):
        if L.skip is None:
            continue
        p = index[L.skip.name]
        P = layers[p]
        assert (P.nbc, P.wk, P.rows) == (L.nbc, L.wk, L.rows), L.name
        assert (p < cut) == (i < cut), "a residual crosses the dispatch boundary"
        P.keep_out = L.keep_src = True
        kb = ceil64(max(b - a for a, b in L.rows) * L.nbc * L.wk * 8)
        assert P.keep_off in (0, ARENA - kb), L.name
        P.keep_off = L.keep_off = ARENA - kb
        for M in layers[p:i + 1]:
            M.keep_res = max(M.keep_res, kb)

    for L in layers:
        longest = max(b - a for a, b in L.rows)
        r = longest
        while L.regions(r)["end"] > ARENA - L.keep_res:
            r -= 1
        assert r >= 1, L.name
        L.npass = cdiv(longest, r)
        L.r = cdiv(longest, L.npass)
        L.passes = [[(a + y0, a + y1) for y0, y1 in split(b - a, L.npass)] for a, b in L.rows]
        assert all(y1 > y0 for ps in L.passes for y0, y1 in ps), L.name

    # S: every layer's output, then the pooled sums; each region followed by one object of slack
    off = 0
    for L in layers:
        if L.avg:
            continue
        L.out.off = off
        off = ceil64(off + L.out.bytes + ACT)
    feat_off = off
    s_bytes = feat_off + len(COLS) * NJ * OUT
    # W: per layer [core group j][slot]
    w = 0
    for L in layers:
        L.wbase = w
        w += NJ * L.nslot * SLOT
    # the control objects, one per dispatch (rn_ctrl)
    tensors["ctrl"] = Tensor("ctrl", 0, 0, 0, w)
    w += 2 * ACT
    tensors["feat"] = Tensor("feat", 0, 0, 0, feat_off)
    return layers, tensors, s_bytes, w


def ops_of(L: Layer, col: int) -> list[tuple[int, int, int]]:
    """The column's passes of a layer: (pass index, y0, rows)."""
    return [(p, y0, y1 - y0) for p, (y0, y1) in enumerate(L.passes[col])]


# =============================================================================================
# Weights
# =============================================================================================
def slot_bytes(L: Layer, b: int, k: int) -> np.ndarray:
    """Weight slot of output block b, input-channel chunk k."""
    q = L.q
    s = np.zeros(SLOT, np.uint8)
    wq = q.wq[8 * b:8 * b + 8]                                  # [8 oc, cin, k, k]
    if L.kind == STEM:
        # tap (ky, kq), lane h * 4 + c (pixel h of pair x + kq, RGBX channel c): input column 2x - 4 + 2 kq + h, so
        # kx = 2 kq + h - 1 (kx = -1 and the X lanes are zero)
        w = np.zeros((7, 4, 8, 8), np.int8)                     # [ky][kq][lane][oc]
        for kq in range(4):
            for h in range(2):
                kx = 2 * kq + h - 1
                if 0 <= kx < 7:
                    w[:, kq, h * 4:h * 4 + 3, :] = wq[:, :, :, kx].transpose(2, 1, 0)   # [ky][c][oc]
        wb = w.reshape(-1)
    else:
        packed = pack.conv_weights(wq)                         # [1][icb][taps][8 ic][8 oc]
        icb = q.cin // 8
        wb = packed.reshape(icb, -1)[k * L.icbc:(k + 1) * L.icbc].reshape(-1)
    s[:wb.size] = wb.view(np.uint8)
    aux = np.concatenate([q.bias[8 * b:8 * b + 8], q.mult[8 * b:8 * b + 8]]).astype(np.int32)
    s[SLOT_W:] = aux.view(np.uint8)
    return s


@cache
def weights_blob() -> np.ndarray:
    """W: for every layer, for every core group j, the slots of one pass in consumption order (block, chunk)."""
    layers, _, _, w_bytes = plan()
    out = np.zeros(w_bytes, np.uint8)
    for L in layers:
        if L.kind == MAXP:
            continue
        o = L.wbase
        for j in range(NJ):
            for b in L.blocks(j):
                for k in range(L.nchunk):
                    out[o:o + SLOT] = slot_bytes(L, b, k)
                    o += SLOT
    for e, (a, b) in enumerate(op_ranges()):
        out[ctrl_off(e):ctrl_off(e) + 2] = (a, b)
    return out.view(np.int8)


def ctrl_off(e: int) -> int:
    """Byte offset in W of dispatch e's control object: int8 [first op, end op) of every core's op table."""
    return plan()[1]["ctrl"].off + e * ACT


def op_ranges() -> list[tuple[int, int]]:
    """Each dispatch's ops (every core's table has one op per pass of each layer, so the same ranges for all)."""
    layers = plan()[0]
    k = split_index()
    a = sum(L.npass for L in layers[:k])
    assert n_ops() < 128, "the control object holds op indices as int8"
    return [(0, a), (a, n_ops())]


# =============================================================================================
# Core op tables
# =============================================================================================
def core_table(col: int, j: int) -> np.ndarray:
    layers, _, _, _ = plan()
    rows = []
    for L in layers:
        q = L.q
        reg = L.regions(L.r)
        keep_row = L.nbc * L.wk * 8
        for p, y0, r in ops_of(L, col):
            slot0, nrows, carry, cfrom = L.pass_input(col, p)
            nin = L.nin(nrows)
            keep = L.keep_off + (y0 - L.rows[col][0]) * keep_row
            flags = 0
            if L.out.signed:
                flags |= FL_OUT_S8
            if L.skip is not None:
                flags |= FL_SKIP | (FL_SKIP_S8 if L.skip.signed else 0)
            if L.avg:
                flags |= FL_AVG | (FL_AVG_FIRST if p == 0 else 0)
            if L.kind == MAXP and L.keep_out:
                flags |= FL_KEEP
            nout = (1 if p == L.npass - 1 else 0) if L.avg else (2 * r if L.kind == STEM else r)
            e = np.zeros(E, np.int32)
            v = dict(KIND=L.kind, NACT=nin, NW=L.nslot, NOUT=nout, R=r, SLOT0=slot0,
                     WIN=L.src.w, WK=L.wk, WOUT=q.wout, ICB=q.cin // 8, NBC=L.nbc, BLK0=L.blocks(j)[0],
                     NCHUNK=L.nchunk, ICBC=L.icbc, SHIFT=q.shift, SKIPM=q.skip_mult, FLAGS=flags,
                     IN_OFF=reg["in"], IN_ROW=L.in_row(), SKIP_OFF=keep if L.keep_src else 0,
                     STAGE_OFF=keep if L.keep_out else reg["stage"], PART_OFF=reg["part"],
                     ZERO=ceil64(L.in_bytes(L.r)), FEAT_OFF=ARENA, IBS=L.ibs(L.r),
                     ROWSTEP=1 if L.kind in (C3S1, C1S2) else 2, NROWS=nrows, PB=L.pb, LEAD=L.lead(), CARRY=carry,
                     CFROM=cfrom)
            for k, x in v.items():
                e[F[k]] = x
            rows.append(e)
    return np.concatenate(rows)


def n_ops() -> int:
    layers, _, _, _ = plan()
    return sum(L.npass for L in layers)


# =============================================================================================
# Design
# =============================================================================================
def _ty(n: int, dtype=np.int8):
    return np.ndarray[(n,), np.dtype[dtype]]


def build(cols: tuple[int, ...] = COLS, profile: bool = False):
    """The backbone's Parts for design.compose (see npu/design.py). `profile` (measurement only, never installed):
    rn18.cc's per-op cycle records, drained after each dispatch's last layer to S[s_bytes + e * PROF_BYTES]."""
    import aie.iron as iron  # noqa: F401
    from aie.dialects.arith import index_cast
    from aie.extras.types import i32 as mlir_i32
    from aie.helpers.taplib import TensorAccessPattern
    from aie.ir import IndexType
    from aie.iron import Buffer, ObjectFifo, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernel import ExternalFunction
    from aie.utils.config import aie_kernels_dir

    from design import Parts

    assert tuple(cols) == COLS, "the backbone's mapping is laid out for columns 0-4"
    layers, tensors, s_bytes, w_bytes = plan()
    s_arg = s_bytes + (2 * PROF_BYTES if profile else 0)
    nops = n_ops()
    ntab = nops * E
    arena_t = _ty(ARENA + FEAT_BYTES + (nops * PROF_REC * 4 if profile else 0))
    tab_t = _ty(ntab, np.int32)
    i32 = np.int32
    k_act = ExternalFunction("rn_act", source_file=str(KERNELS / "rn18.cc"),
                             arg_types=[_ty(ACT), arena_t, tab_t, i32, i32],
                             include_dirs=[str(KERNELS), aie_kernels_dir()],
                             compile_flags=["-DRN_PROFILE"] if profile else [])
    k_w = k_act.object_file.bind("rn_w", [_ty(SLOT), arena_t, tab_t, i32, i32])
    k_out = k_act.object_file.bind("rn_out", [_ty(OUT), arena_t, tab_t, i32, i32])
    k_prof = [k_act.object_file.bind("rn_prof", [_ty(OUT), arena_t, tab_t, i32, i32])] if profile else []

    acts = [ObjectFifo(_ty(ACT), name=f"rn_a{c}", depth=2) for c in cols]
    wts = [ObjectFifo(_ty(SLOT), name=f"rn_w{j}", depth=2) for j in range(NJ)]
    outs = [ObjectFifo(_ty(NJ * OUT), name=f"rn_o{c}", depth=2) for c in cols]
    subs = [outs[i].prod().join([OUT * j for j in range(NJ)], tile=Tile(c, 1), obj_types=[_ty(OUT)] * NJ,
                                names=[f"rn_o{c}_{j}" for j in range(NJ)], depths=[2] * NJ)
            for i, c in enumerate(cols)]

    def core(a_h, w_h, o_h, tab, arena, ka, kw, ko, kp=None):
        def i32v(x):
            return index_cast(mlir_i32(), x)

        def count(op, fld):
            return index_cast(IndexType.get(), tab[op * E + F[fld]])

        # Every dispatch opens with a control object naming its ops, so a core never relies on where its program
        # stopped in the previous dispatch (another context's dispatch in between reloads the array).
        c = a_h.acquire(1)
        first, end = index_cast(IndexType.get(), c[0]), index_cast(IndexType.get(), c[1])
        a_h.release(1)
        for op in range_(first, end):
            opi = i32v(op)
            for s in range_(count(op, "NACT")):
                a = a_h.acquire(1)
                ka(a, arena, tab, opi, i32v(s))
                a_h.release(1)
            for s in range_(count(op, "NW")):
                w = w_h.acquire(1)
                kw(w, arena, tab, opi, i32v(s))
                w_h.release(1)
            for s in range_(count(op, "NOUT")):
                o = o_h.acquire(1)
                ko(o, arena, tab, opi, i32v(s))
                o_h.release(1)
        if kp is not None:
            o = o_h.acquire(1)
            kp(o, arena, tab, i32v(first), i32v(end))
            o_h.release(1)

    workers = []
    for i, c in enumerate(cols):
        for j in range(NJ):
            tab = Buffer(tab_t, name=f"rn_tab{c}_{j}", initial_value=core_table(i, j))
            arena = Buffer(arena_t, name=f"rn_arena{c}_{j}")
            workers.append(Worker(core, [acts[i].cons(), wts[j].cons(), subs[i][j].prod(), tab, arena, k_act, k_w, k_out,
                                         *k_prof],
                                  tile=Tile(c, 2 + j), dynamic_objfifo_lowering=True,
                                  name=f"rn_core{c}_{j}"))

    def run_layers(bufs, handles, e, todo):
        X, W, S = bufs
        a_hs, w_hs, o_hs = handles
        x_t = tensors["x"]
        if profile:  # lets the cores read their timer (rn18.cc cycles: lda.tm needs Core_Processor_Bus enabled)
            from aie.dialects.aiex import npu_maskwrite32
            for c in cols:
                for j in range(NJ):
                    npu_maskwrite32(column=c, row=2 + j, address=0x32038, value=1, mask=1)
        tg = TaskGroup()
        for i in range(len(cols)):
            a_hs[i].fill(W, TensorAccessPattern((w_bytes,), ctrl_off(e), [ACT], [1]), group=tg, wait=True)
        tg.finish()
        for L in todo:
            # Each layer's first transfers wait for the previous layer's drains: the activations go first (every core
            # starts with them), then the weights and the drains (the first output is far off). A 3x3 layer's column
            # reads its input rows once (the cores carry the rows two passes share), the other layers' per pass; the
            # weights of all passes are one task. A channel runs its tasks in order, so only its last task of the
            # layer is awaited. Residuals stay on chip (keep_src): no transfer carries them.
            assert L.skip is None or L.keep_src, L.name
            tg = TaskGroup()
            src, buf, size = (L.src, X, X_BYTES) if L.src is x_t else (L.src, S, s_arg)
            nfill = 1 if L.carry() else L.npass
            for p in range(nfill):
                for i in range(len(cols)):
                    if L.carry():
                        first, nrows = L.col_input(i)
                        tap = TensorAccessPattern((size,), src.off + first * src.row, [nrows * src.row], [1])
                    else:
                        y0, y1 = L.passes[i][p]
                        first, nrows, step, _ = L.in_rows(y0, y1 - y0)
                        if L.kind == C1S2:  # even rows, even pixels; two rows an object (an odd count reads one more)
                            icb, wh = L.q.cin // 8, src.w // 2
                            tap = TensorAccessPattern((size,), src.off + first * src.row,
                                                      [2 * cdiv(nrows, 2), icb, wh, 8], [2 * src.row, src.w * 8, 16, 1])
                        else:
                            tap = TensorAccessPattern((size,), src.off + first * src.row, [L.nin(nrows) * ACT], [1])
                    a_hs[i].fill(buf, tap, group=tg, wait=p == nfill - 1)
                if p > 0:
                    continue
                if L.nslot:
                    n = L.nslot * SLOT
                    for j in range(NJ):
                        tap = (TensorAccessPattern((w_bytes,), L.wbase + j * n, [n], [1]) if L.npass == 1 else
                               TensorAccessPattern((w_bytes,), L.wbase + j * n, [L.npass, n // 64, 64], [0, 64, 1]))
                        w_hs[j].fill(W, tap, group=tg, wait=True)
                for i in range(len(cols)):
                    if L.avg:
                        o_hs[i].drain(S, TensorAccessPattern((s_arg,), tensors["feat"].off + i * NJ * OUT, [NJ * OUT],
                                                             [1]), group=tg, wait=True)
                    else:
                        a, b = L.rows[i]
                        o_hs[i].drain(S, TensorAccessPattern((s_arg,), L.out.off + a * L.out.row,
                                                             [(b - a) * L.out.row], [1]), group=tg, wait=True)
            tg.finish()
        if profile:
            tg = TaskGroup()
            for i in range(len(cols)):
                o_hs[i].drain(S, TensorAccessPattern((s_arg,), s_bytes + e * PROF_BYTES + i * NJ * OUT, [NJ * OUT], [1]),
                              group=tg, wait=True)
            tg.finish()

    k = split_index()
    entries = {"backbone_a": lambda b, h: run_layers(b, h, 0, layers[:k]),
               "backbone_b": lambda b, h: run_layers(b, h, 1, layers[k:])}
    handles = [[f.prod(tile=Tile(c, 0)) for f, c in zip(acts, cols)],
               [f.prod(tile=Tile(j, 0)) for j, f in enumerate(wts)],
               [f.cons(tile=Tile(c, 0)) for f, c in zip(outs, cols)]]
    key = hashlib.sha256(b"".join(core_table(i, j).tobytes() for i in range(len(cols)) for j in range(NJ))
                         + repr((ARENA, SLOT, ACT, OUT, k, profile)).encode()).hexdigest()
    layout = {"X_BYTES": X_BYTES, "X_PIXELS": IN_W * IN_W, "W_BYTES": w_bytes, "S_BYTES": s_bytes,
              "FEAT_OFF": tensors["feat"].off, "FEAT_COLS": len(cols), "FEAT_CORES": NJ, "FEAT_STRIDE": OUT,
              "FEAT_PER_CORE": 512 // NJ, "N_FEAT": 512, "FEAT_SCALE": float(np.float32(qnet().by_name()["avgpool"].out_scale))}
    return Parts("backbone", workers, [_ty(X_BYTES), _ty(w_bytes), _ty(s_arg)], handles, None, key,
                 [KERNELS / "rn18.cc", KERNELS / "cvk_common.h", HERE / "resnet18.py"], layout, entries)


def split_index() -> int:
    """Layers in backbone_a: the stem to SPLIT_AFTER."""
    layers = plan()[0]
    return [L.name for L in layers].index(SPLIT_AFTER) + 1


# =============================================================================================
# Host-side helpers (tests)
# =============================================================================================
FEAT_LEN = len(COLS) * NJ * OUT   # bytes of the pooled sums in S


def x_input(rgb224: np.ndarray) -> np.ndarray:
    """X from rgb224 u8 [224,224,3] HWC: RGBX rows, then the zero slack."""
    x = np.zeros(X_BYTES, np.uint8)
    x[:IN_W * X_ROW].reshape(IN_W * IN_W, IN_C)[:, :3] = rgb224.reshape(-1, 3)
    return x


def features_from_feat(f: np.ndarray) -> np.ndarray:
    """int64 [512] pooled sums from the FEAT_LEN bytes at S[FEAT_OFF]: the five columns' partial sums added."""
    f = np.ascontiguousarray(f, np.uint8).reshape(len(COLS), NJ, OUT)[:, :, :512].copy()
    return f.view(np.int32).reshape(len(COLS), 512).astype(np.int64).sum(0)


def tensor_from_s(s: np.ndarray, name: str) -> np.ndarray:
    """A layer's output [C,H,W] from the S buffer bytes (row-major blocked)."""
    _, tensors, _, _ = plan()
    t = tensors[name]
    raw = s.view(np.uint8)[t.off:t.off + t.bytes].reshape(t.h, t.c // 8, t.w, 8)
    out = raw.transpose(1, 3, 0, 2).reshape(t.c, t.h, t.w)
    return out.view(np.int8) if t.signed else out


def summary() -> str:
    layers, tensors, s_bytes, w_bytes = plan()
    lines = [f"ops per core {n_ops()}, W {w_bytes} B, S {s_bytes} B, X {X_BYTES} B"]
    for L in layers:
        r = max(y1 - y0 for ps in L.passes for y0, y1 in ps)
        lines.append(f"{L.name:16s} kind {L.kind} rows/col {[b - a for a, b in L.rows]} passes {L.npass} "
                     f"R {r} arena {L.regions(r)['end']} slots/pass {L.nslot}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
