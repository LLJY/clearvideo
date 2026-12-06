"""IRON YuNet: the calibrated 640x640 integer YuNet of `npu/oracle.py` (folded 1-channel Conv_0, landmark
branches pruned, merged heads) as a row-streamed pipeline on 12 cores, bit-exact with the oracle.

`build(cols)` returns YuNet's share of the resident design (`design.Parts`, see npu/design.py):
  * 12 workers on the cores of `cols` (rows 2..5), one per entry of CORE_NODES; Conv_15/16/MaxPool_18 split in
    channel halves over two cores and joined in a memtile. Weights live in each core's data memory as Buffer initial
    values (reloaded with the PDI after autosuspend), so a dispatch moves only the input and the heads.
  * Every activation travels one row at a time, [C/8][W][8]: within a core through rings (`Plan` storage), between
    cores through ObjectFifos; rows the neck adds read long after they are made wait in memtile holds.
  * The host sends only the 640x360 stretched gray; Conv_0 makes the 280 zero rows itself. Rows below the image's
    receptive field are constant in every frame and skipped once their buffers hold them (`Plan.skip`).
  * Runtime buffers: in (IN_BYTES), out (the three heads, `layout`). Decode: npu/yunet_ref.py.

Kernels: `npu/kernels/yunet_rows.cc` (row kernels with runtime shapes) on the library's `cvk_common.h` requantize.
`python npu/yunet.py` prints the plan and its simulated run; npu/test_yunet.py holds the hardware tests.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(KERNELS))
import oracle as O  # noqa: E402
import pack  # noqa: E402

NET = "yunet640x640"
U8 = np.uint8


def ceil8(n: int) -> int:
    return -(-n // 8) * 8


# =============================================================================================
# Parameter blobs (the layouts `yunet_rows.cc` reads)
# =============================================================================================
def aux(bias: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """Per 8-channel block: int32 bias[8], mult[8] -> bytes."""
    c = len(bias)
    return np.stack([bias.reshape(c // 8, 8), mult.reshape(c // 8, 8)], 1).astype(np.int32).reshape(-1).view(U8)


def padded(q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """wq, bias, mult with the output channels (and a depthwise layer's input channels) padded to a multiple of 8.
    Padded channels have zero weights, bias and multiplier, so they come out as 0."""
    oc = ceil8(q.cout)
    wq = np.zeros((oc, *q.wq.shape[1:]), np.int8)
    wq[: q.cout] = q.wq
    b, m = np.zeros(oc, np.int32), np.zeros(oc, np.int32)
    b[: q.cout], m[: q.cout] = q.bias, q.mult
    return wq, b, m


def pack_layer(q, b0: int = 0, b1: int | None = None) -> np.ndarray:
    """The parameter blob of a conv/dw QLayer, for its output channel blocks [b0, b1)."""
    wq, bias, mult = padded(q)
    b1 = len(bias) // 8 if b1 is None else b1
    sl = slice(8 * b0, 8 * b1)
    if q.op == "dw":  # [C/8][9 taps][8 ic][8 oc], each tap's 8 channel weights on the diagonal
        cw = wq[sl].reshape(-1, 8, 9).transpose(0, 2, 1)                  # [cb][tap][c]
        w = np.zeros((cw.shape[0], 9, 8, 8), np.int8)
        w[:, :, np.arange(8), np.arange(8)] = cw
        w = w.reshape(-1).view(U8)
    elif q.k == 1:
        w = pack.conv_weights(wq[sl]).reshape(-1).view(U8)
    else:  # Conv_0: [16 oc][9 taps][64 lanes]; all 16 channels (the kernel picks its blocks)
        assert q.name == "Conv_0" and wq.shape == (16, 1, 3, 3)
        w = np.ascontiguousarray(np.broadcast_to(wq.reshape(16, 9, 1), (16, 9, 64))).reshape(-1).view(U8)
        sl = slice(0, 16)
    return np.concatenate([w, aux(bias[sl], mult[sl])])


# =============================================================================================
# Kernels
# =============================================================================================
def ty(n: int, dtype=np.int8):
    return np.ndarray[(n,), np.dtype[dtype]]


I32 = np.int32
B = ty(64)  # every buffer argument: the kernels take bare pointers, the calls pass views (`view`)

# argument types by kind
SIGS = {
    "pw": [B, B, B] + [I32] * 8,       # in, w, out, W, OCB, shift, wv, irow, ins, orow, ons
    "dw": [B, B, B] + [I32] * 9,       # ring, w, out, y, h, ns, W, CB, shift, wv, orow, ons
    "conv0": [B] * 5 + [I32] * 4,      # prev, cur, w, out, scratch, shift, mode, ob0, nob
    "pool": [B, B, B] + [I32] * 3,     # a, b, out, W, CB, wvo
    "addup": [B, B, B] + [I32] * 5,    # a, b, out, W, CB, shift, ma, mb
    "copy": [B, B, I32],               # src, dst, n
}
FLAGS = {
    "pw2": ("-DYN_PW=2",), "pw4": ("-DYN_PW=4",), "pw8": ("-DYN_PW=8",),
    "dw": ("-DYN_DW", "-DYN_OUT16=0"), "dw16": ("-DYN_DW", "-DYN_OUT16=1"),
    "conv0": ("-DYN_CONV0",), "pool": ("-DYN_POOL",), "addup": ("-DYN_ADDUP",), "copy": ("-DYN_COPY",),
}


def kernel(kind: str):
    """The kernel `kind` (pw2 | pw4 | pw8 | dw | dw16 | conv0 | pool | addup | copy). A design makes one per kind and
    shares it with every call and worker, so each core links one object per kind. Buffer arguments are 64-byte views
    (see `view`)."""
    from aie.iron.kernel import ExternalFunction

    base = kind.rstrip("0123456789") if kind.startswith(("pw", "dw")) else kind
    name = f"yn_{kind}"
    return ExternalFunction(name, source_file=str(KERNELS / "yunet_rows.cc"), arg_types=SIGS[base],
                            compile_flags=[*FLAGS[kind], f"-DYN_SYMBOL={name}"],
                            include_dirs=[str(KERNELS), _kdir()])


def view(x, offset=0, size: int = 64):
    """`size` bytes of an int8 Buffer or acquired element from byte `offset` (an int or an index value): the type every
    kernel buffer argument has."""
    from aie.dialects import memref
    from aie.extras.dialects.arith import constant
    from aie.helpers.util import np_ndarray_type_to_memref_type
    from aie.iron import Buffer

    src = x.op if isinstance(x, Buffer) else x
    at = constant(offset, index=True) if isinstance(offset, int) else offset
    return memref.view(np_ndarray_type_to_memref_type(ty(size)), src, at, [])


@cache
def _kdir() -> str:
    from aie.utils.config import aie_kernels_dir

    return aie_kernels_dir()


# =============================================================================================
# The plan: which core computes what, when each row is made, where it is kept
# =============================================================================================
# Cores in pipeline order. Core i sits in column cols[i // 4] and snakes through rows 2..5, so consecutive cores are
# neighbours. "<layer>:<h>" is half h of the layer's output channel blocks (both halves read the whole input).
CORE_NODES = (
    ("Conv_0",),
    ("Conv_2", "Conv_3", "MaxPool_5"),
    ("Conv_6", "Conv_7", "Conv_9", "Conv_10"),
    ("Conv_12", "Conv_13"),
    ("Conv_15:0", "Conv_16:0", "MaxPool_18:0"),
    ("Conv_15:1", "Conv_16:1", "MaxPool_18:1"),
    ("Conv_19", "Conv_20"),
    ("Conv_22", "Conv_23", "MaxPool_25"),
    ("Add_50", "Conv_51", "Conv_52", "head8.pw", "head8.dw"),
    ("Conv_26", "Conv_27", "Conv_29", "Conv_30", "MaxPool_32"),
    ("Conv_33", "Conv_34", "Conv_36", "Conv_37", "Conv_39", "Conv_40", "head32.pw", "head32.dw"),
    ("Add_44", "Conv_45", "Conv_46", "head16.pw", "head16.dw"),
)
JOINS = {"MaxPool_18": ("MaxPool_18:0", "MaxPool_18:1")}    # halves joined in a memtile
HEADS = {8: "head8.dw", 16: "head16.dw", 32: "head32.dw"}
IN_ROWS, IN_W = 360, 640          # what the host sends: the stretched gray, rows 360..639 of the 640x640 input are 0
IN_BYTES = IN_ROWS * IN_W
PAIR = 2 * IN_W                   # Conv_0 takes the input two rows at a time
TICKS = 320                       # the schedule's unit: one row of the 320-row maps
DEPTH = 2                         # every fifo end
HOLD_MARGIN = 2                   # rows a memtile hold keeps beyond what the schedule needs
L1_LIMIT = 61 * 1024              # 64 KB of core data memory less the stack and the core's own data
DMA_BPUS = 4000.0                 # bytes per us of one DMA transfer (simulation only)


@dataclass(eq=False)
class Node:
    """One kernel stage on one core: output channel blocks [b0, b1) of oracle layer `q`, one row per firing."""
    name: str
    q: object
    kind: str                     # conv0 | pw | dw | pool | add
    core: int
    b0: int
    b1: int
    srcs: tuple                   # tensors read: node names, a JOINS name, or "x" (the input)
    h: int                        # output rows
    wp: int                       # stored width (a multiple of 8)
    wv: int                       # valid width
    esize: int                    # bytes per value (2: the s16 heads)
    period: int = 0               # ticks per row
    offset: int = 0               # tick of row 0

    @property
    def cb(self) -> int:
        return self.b1 - self.b0

    @property
    def row(self) -> int:
        return self.cb * self.wp * 8 * self.esize

    def tick(self, r: int) -> int:
        return self.offset + r * self.period


class Plan:
    """The row-streamed pipeline of the whole network (`upto=None`: the three heads go to the host) or of the part
    of it that tensor `upto` (a node or JOINS name) depends on, which then goes to the host (sub-network tests).

    Schedule: every node makes row r at tick offset + r * period (period = 320 / rows). Offsets are as early as the
    rows a node reads allow: a row read on the same core may be made in the same tick (earlier in the core's order),
    a row from another core one tick earlier at least. Each core loops over its own steps (its shortest period), a
    node firing on the steps that land on its ticks. Locks pace the real run; the schedule only fixes each core's
    order, the ring sizes and the memtile holds, and `simulate` checks it runs through.

    Storage of a node's rows: `ring` (ns slots, read by a depthwise node of the same core), `pair` (2 slots, read
    by a pool of the same core), `local` (one slot, read in the same tick by a node of the same core), `fifo` (read
    by other cores or the host; a pool or 1x1 node of the same core reads the producer's own elements) or `part`
    (a half of a JOINS tensor).

    Constant rows: rows below the image's receptive field (the 280 zero input rows) are equal and the same in every
    frame; per node `const[n] = (a, b)`. Once rows a.. have been written into every slot they cycle through, the
    kernel call is skipped (`skip[n]`): the slots already hold the row.
    """

    def __init__(self, upto: str | None = None):
        self.qnet = O.load_qnet(NET)
        layers = self.qnet.by_name()
        names = [n for c in CORE_NODES for n in c]
        core_of = {n: i for i, c in enumerate(CORE_NODES) for n in c}
        self.nodes = {n: self._node(n, core_of[n], layers, set(names)) for n in names}
        if upto is not None:
            keep, todo = set(), upto.split(",")
            while todo:
                for p in self.parts(todo.pop()):
                    if p.name not in keep:
                        keep.add(p.name)
                        todo += [s for s in p.srcs if s != "x"]
            self.nodes = {k: v for k, v in self.nodes.items() if k in keep}
        self.upto = upto
        self.outputs = list(HEADS.values()) if upto is None else upto.split(",")
        self.order = self._topo()
        self.cores: dict[int, list[Node]] = {}
        for n in self.order:
            self.cores.setdefault(n.core, []).append(n)
        self.consumers: dict[str, list[Node]] = {}
        for n in self.order:
            for s in n.srcs:
                self.consumers.setdefault(s, []).append(n)
        self._storage()
        self._schedule()
        self._consts()
        self._memory()

    # -- structure ------------------------------------------------------------------------------
    @staticmethod
    def _node(name: str, core: int, layers: dict, names: set) -> Node:
        layer, _, half = name.partition(":")
        q = layers[layer]
        nb = ceil8(q.cout) // 8
        b0, b1 = (0, nb) if not half else (int(half) * nb // 2, (int(half) + 1) * nb // 2)
        srcs = tuple(f"{s}:{half}" if half and f"{s}:{half}" in names else s for s in q.src)
        kind = "conv0" if layer == "Conv_0" else {"conv": "pw", "dw": "dw", "maxpool": "pool", "add": "add"}[q.op]
        assert kind != "pw" or q.k == 1, name
        return Node(name, q, kind, core, b0, b1, srcs, q.hout, ceil8(q.wout), q.wout, 2 if q.hi > 255 else 1)

    def _topo(self) -> list[Node]:
        out, seen = [], set()

        def visit(n: Node):
            if n.name in seen:
                return
            seen.add(n.name)
            for s in n.srcs:
                if s != "x":
                    for p in self.parts(s):
                        visit(p)
            out.append(n)

        for c in CORE_NODES:
            for name in c:
                if name in self.nodes:
                    visit(self.nodes[name])
        return out

    def parts(self, t: str) -> list[Node]:
        return [self.nodes[p] for p in JOINS[t]] if t in JOINS else [self.nodes[t]]

    def row(self, t: str) -> int:
        return sum(p.row for p in self.parts(t))

    def blocks(self, t: str) -> int:
        return sum(p.cb for p in self.parts(t))

    def local(self, t: str, n: Node) -> bool:
        """Does `n` read tensor `t` on the core that makes it?"""
        return t not in JOINS and self.nodes[t].core == n.core

    def elem(self, t: str) -> int:
        """Bytes of one element of `t`'s fifo: a row, or its valid pixels for a trimmed head."""
        if t in self.trim:
            n = self.nodes[t]
            return n.cb * n.wv * 8 * n.esize
        return self.row(t)

    def kind_of(self, n: Node) -> str:
        if n.kind == "pw":
            return f"pw{self.blocks(n.srcs[0])}"
        if n.kind == "dw":
            return "dw16" if n.esize == 2 else "dw"
        return {"add": "addup"}.get(n.kind, n.kind)

    def _storage(self) -> None:
        self.store: dict[str, str] = {}
        self.cross: dict[str, list[Node]] = {}      # fifo tensor -> its readers on other cores
        self.readers: dict[str, list[Node]] = {}    # fifo tensor -> its readers on the producer's core
        self.trim = {t for t in self.outputs if t in HEADS.values() and self.nodes[t].wv < self.nodes[t].wp}
        tensors = [n.name for n in self.order] + [j for j in JOINS if (j in self.consumers or j in self.outputs)
                                                  and all(p in self.nodes for p in JOINS[j])]
        joined = {p for j in tensors if j in JOINS for p in JOINS[j]}   # parts of a join this plan makes
        for t in tensors:
            if t in joined:
                self.store[t] = "part"
                continue
            cons = self.consumers.get(t, [])
            same = [c for c in cons if self.local(t, c)]
            cross = [c for c in cons if c not in same]
            if cross or t in JOINS or t in self.outputs:
                assert all(c.kind in ("pw", "pool") for c in same), t
                assert len({c.kind for c in same}) <= 1 and len({c.core for c in cross}) == len(cross), t
                assert all(c.kind in ("pw", "add") for c in cross), t
                self.store[t], self.cross[t], self.readers[t] = "fifo", cross, same
            else:
                assert len(same) == 1, t
                self.store[t] = {"dw": "ring", "pool": "pair"}.get(same[0].kind, "local")
        for n in self.order:
            assert n.kind != "dw" or self.store[n.srcs[0]] == "ring", n.name
            assert n.kind != "add" or n.h % 2 == 0, n.name
        # same-core readers of a fifo's elements run inside their producer's row (see `build`)
        self.fused = {c.name for cs in self.readers.values() for c in cs}

    # -- schedule -------------------------------------------------------------------------------
    @staticmethod
    def _need(n: Node, i: int, r: int, hs: int) -> int:
        """The last row of input i that row r of n reads."""
        if n.kind == "dw":
            return min(r + 1, hs - 1)
        if n.kind == "pool":
            return 2 * r + 1
        if n.kind == "add" and i == 1:
            return r // 2
        return r

    def _schedule(self) -> None:
        for n in self.order:
            n.period = TICKS // n.h
        self.period = {c: min(n.period for n in ns) for c, ns in self.cores.items()}
        self.base: dict[int, int] = {}
        for n in self.order:
            o = 0
            for i, s in enumerate(n.srcs):
                if s == "x":
                    continue
                ps, d = self.parts(s), 0 if self.local(s, n) else 1
                o = max(o, max(max(p.tick(self._need(n, i, r, ps[0].h)) for p in ps) + d - r * n.period
                               for r in range(n.h)))
            pc, base = self.period[n.core], self.base.setdefault(n.core, o)
            assert o >= base, n.name
            n.offset = base + -(-(o - base) // pc) * pc
        self.steps = {c: (max(n.tick(n.h - 1) for n in ns) - self.base[c]) // self.period[c] + 1
                      for c, ns in self.cores.items()}
        # same-core reads in the producing tick: one slot (local), the pool's pair, the producer's own elements
        for t, st in self.store.items():
            if st in ("local", "pair") or (st == "fifo" and self.readers[t]):
                p = self.nodes[t]
                for c in [c for c in self.consumers[t] if self.local(t, c)]:
                    for r in range(c.h):
                        assert c.tick(r) == p.tick(self._need(c, 0, r, p.h)), (t, c.name, r)
        self.ns: dict[str, int] = {}
        for t, st in self.store.items():
            if st == "ring":
                p, (c,) = self.nodes[t], self.consumers[t]
                self.ns[t] = max(3, max(max(k for k in range(p.h) if p.tick(k) <= c.tick(y)) - y + 2
                                        for y in range(c.h)))
        # memtile holds: rows a cross-core reader still holds when the producer takes a slot for the next one
        self.hold: dict[tuple[str, str], int] = {}
        for t, cs in self.cross.items():
            ps, h = self.parts(t), self.parts(t)[0].h
            for c in cs:
                i = c.srcs.index(t)
                rel = [c.tick(min(2 * k + 1, c.h - 1) if (c.kind == "add" and i == 1) else k) for k in range(h)]
                tp = [max(p.tick(k) for p in ps) for k in range(h)]
                req = max(sum(rel[j] >= tp[k] for j in range(k + 1)) for k in range(h))
                if req > 2 * DEPTH:
                    self.hold[(t, c.name)] = req - 2 * DEPTH + HOLD_MARGIN
                    assert self.hold[(t, c.name)] <= 63, (t, c.name)   # a lock counts at most 63 objects

    def fires(self, n: Node, s: int) -> int | None:
        """The row node n makes on step s of its core, if any."""
        pc = self.period[n.core]
        d, k = (n.offset - self.base[n.core]) // pc, n.period // pc
        if s < d or (s - d) % k or (s - d) // k >= n.h:
            return None
        return (s - d) // k

    # -- constant rows --------------------------------------------------------------------------
    def _consts(self) -> None:
        self.const: dict[str, tuple[int, int]] = {}
        rng: dict[str, tuple[int, int]] = {}
        for n in self.order:
            src = [rng[p.name] for p in self.parts(n.srcs[0])][0] if n.srcs[0] != "x" else None
            if n.kind == "conv0":   # input rows 2y-1 .. 2y+1 all zero and inside the 640 rows
                a, b = (IN_ROWS + 2) // 2, n.h
            elif n.kind == "pw":
                a, b = src
            elif n.kind == "dw":
                a, b = src[0] + 1, min(src[1], n.h) - 1
            elif n.kind == "pool":
                a, b = -(-src[0] // 2), src[1] // 2
            else:
                bb = rng[self.parts(n.srcs[1])[0].name]
                a, b = max(src[0], 2 * bb[0]), min(src[1], 2 * bb[1])
            rng[n.name] = self.const[n.name] = (a, b)
        cycle = {"ring": None, "pair": 2, "local": 1, "part": DEPTH}
        self.skip: dict[str, tuple[int, int]] = {}
        for n in self.order:
            a, b = self.const[n.name]
            st = self.store[n.name]
            k = self.ns[n.name] if st == "ring" else self.pbufs(n.name) if st == "fifo" else cycle[st]
            if n.name not in self.trim and a + k < b:
                self.skip[n.name] = (a + k, b)

    def skipped(self, n: Node, r: int) -> bool:
        s = self.skip.get(n.name)
        return s is not None and s[0] <= r < s[1]

    def pbufs(self, t: str) -> int:
        """Objects of a fifo producer end: IRON gives an end that acquires DEPTH objects at once one more."""
        return DEPTH + any(c.kind == "pool" for c in self.readers.get(t, []))

    # -- memory ---------------------------------------------------------------------------------
    def _memory(self) -> None:
        """Per core: the weight blob (with each node's offset) and the data memory every buffer takes."""
        self.weights: dict[int, np.ndarray] = {}
        self.woff: dict[str, int] = {}
        self.mem: dict[int, dict[str, int]] = {}
        for c, ns in self.cores.items():
            blobs, at, m = [], 0, {}
            for n in ns:
                if n.kind in ("conv0", "pw", "dw"):
                    b = pack_layer(n.q, n.b0, n.b1)
                    b = np.concatenate([b, np.zeros(-b.size % 64, U8)])
                    self.woff[n.name] = at
                    blobs.append(b)
                    at += b.size
                st = self.store[n.name]
                m[n.name] = {"ring": self.ns.get(n.name, 0), "pair": 2, "local": 1, "fifo": self.pbufs(n.name)}.get(
                    st, DEPTH) * n.row
                if n.name in self.trim:
                    m[n.name] = n.row + DEPTH * self.elem(n.name)
                if n.kind == "conv0":
                    m["x"] = DEPTH * PAIR + IN_W + 1600   # input pairs, the previous row, scratch
                for i, s in enumerate(n.srcs):
                    if s != "x" and self.store[s] == "fifo" and not self.local(s, n):
                        m[f"<{s}"] = DEPTH * self.row(s)
                        if n.kind == "add" and i == 1:
                            m[f"<{s}"] += self.row(s)   # the copy kept for two rows
            self.weights[c] = np.concatenate(blobs) if blobs else np.zeros(0, U8)
            m["weights"] = at
            self.mem[c] = m
            assert sum(m.values()) <= L1_LIMIT, (c, sum(m.values()), m)

    # -- time model (us per row, from the kernels' measured rates; simulation only) ---------------
    def cost(self, n: Node) -> float:
        pb = n.wp // 8
        if n.kind == "conv0":
            return 2.5 * n.cb
        if n.kind == "pw":
            return n.cb * (0.1 + pb * (0.006 + 0.003 * self.blocks(n.srcs[0])))
        if n.kind == "dw":
            return 0.2 + n.cb * (0.15 + 0.03 * pb)
        if n.kind == "pool":
            return n.cb * (0.05 + 0.012 * (self.parts(n.srcs[0])[0].wp // 8))
        return n.cb * (0.05 + 0.015 * pb)

    # -- simulation -----------------------------------------------------------------------------
    def row_events(self, n: Node, r: int, given: frozenset = frozenset()) -> list[tuple]:
        """The fifo operations and the work of row r of n, in the order `build` emits them, same-core readers of
        its elements included. Ends: (tensor, "p") a producer end, (tensor, consumer) a consumer end,
        ("x", "Conv_0") the input."""
        ev, rel = [], []
        if n.kind == "conv0" and r < IN_ROWS // 2:
            ev.append(("acq", ("x", n.name), 1))
            rel.append(("rel", ("x", n.name), 1))
        for i, s in enumerate(n.srcs):
            if s == "x" or s in given or self.store[s] != "fifo":
                continue
            if n.kind == "add" and i == 1:
                if r % 2 == 0:
                    ev += [("acq", (s, n.name), 1), ("work", self.row(s) / 64e3), ("rel", (s, n.name), 1)]
            else:
                ev.append(("acq", (s, n.name), 1))
                rel.append(("rel", (s, n.name), 1))
        tail = []
        if self.store[n.name] in ("fifo", "part"):
            readers = self.readers.get(n.name, [])
            if any(c.kind == "pool" for c in readers):
                ev.append(("acq", (n.name, "p"), 2 if r % 2 else 1))
                if r % 2:
                    tail = [e for c in readers for e in self.row_events(c, r // 2, frozenset({n.name}))]
                    tail.append(("rel", (n.name, "p"), 2))
            else:
                ev.append(("acq", (n.name, "p"), 1))
                tail = [e for c in readers for e in self.row_events(c, r, frozenset({n.name}))]
                tail.append(("rel", (n.name, "p"), 1))
        work = 0.0 if self.skipped(n, r) else self.cost(n) + (self.elem(n.name) / 64e3 if n.name in self.trim else 0)
        return ev + [("work", work + 0.05)] + tail + rel

    def simulate(self) -> dict:
        """Run every core's program against the fifos (ends of depth DEPTH, holds, the join, broadcast, DMA time):
        the estimated dispatch time and per-core busy time, or the blocked cores if it deadlocks."""
        INF = 1 << 30
        ends: dict = {}

        def end(key, kind, depth):
            ends[key] = {"kind": kind, "free": depth, "ready": 0, "held": 0}
            return key

        hops = []

        def hop(src, dst, nbytes):
            hops.append({"src": src, "dst": dst, "dt": nbytes / DMA_BPUS, "until": None})

        rows_out = 0
        x = end(("x", "host"), "src", 0)
        ends[x]["ready"] = IN_ROWS // 2
        if any(n.kind == "conv0" for n in self.order):
            hop([x], [end(("x", "Conv_0"), "cons", DEPTH)], PAIR)
        for t, cs in self.cross.items():
            srcs = [end((p.name, "p"), "prod", self.pbufs(p.name)) for p in self.parts(t)]
            if t in JOINS:
                stage = end((t, "join"), "stage", DEPTH)
                hop(srcs, [stage], self.row(t) // len(srcs))
                srcs = [stage]
            dsts = []
            for c in cs:
                ce = end((t, c.name), "cons", DEPTH)
                if (t, c.name) in self.hold:
                    he = end((t, c.name, "hold"), "stage", self.hold[(t, c.name)])
                    hop([he], [ce], self.row(t))
                    ce = he
                dsts.append(ce)
            if t in self.outputs:
                dsts.append(end((t, "host"), "sink", INF))
                rows_out += self.parts(t)[0].h
            hop(srcs, dsts, self.elem(t))
        progs = {c: [e for s in range(self.steps[c]) for n in ns if n.name not in self.fused
                     and (r := self.fires(n, s)) is not None
                     for e in self.row_events(n, r)] for c, ns in self.cores.items()}
        pc = {c: 0 for c in progs}
        busy = {c: 0.0 for c in progs}
        work = {c: 0.0 for c in progs}
        done_at = {c: 0.0 for c in progs}
        now = 0.0
        while True:
            moved = True
            while moved:
                moved = False
                for c, prog in progs.items():
                    while busy[c] <= now and pc[c] < len(prog):
                        op, key, k = prog[pc[c]] if prog[pc[c]][0] != "work" else (*prog[pc[c]], None)
                        if op == "work":
                            busy[c] = now + key
                            work[c] += key
                        elif op == "acq":
                            e = ends[key]
                            need = max(0, k - e["held"])
                            pool = "free" if e["kind"] == "prod" else "ready"
                            if e[pool] < need:
                                break
                            e[pool] -= need
                            e["held"] += need
                        else:
                            e = ends[key]
                            e["held"] -= k
                            e["ready" if e["kind"] == "prod" else "free"] += k
                        pc[c] += 1
                        moved = True
                        if pc[c] == len(prog):
                            done_at[c] = max(now, busy[c])
                for hp in hops:
                    if hp["until"] is not None:
                        continue
                    if all(ends[s]["ready"] >= 1 for s in hp["src"]) and all(ends[d]["free"] >= 1 for d in hp["dst"]):
                        for s in hp["src"]:
                            ends[s]["ready"] -= 1
                        for d in hp["dst"]:
                            ends[d]["free"] -= 1
                        hp["until"] = now + hp["dt"]
                        moved = True
            sunk = sum(e["ready"] for e in ends.values() if e["kind"] == "sink")
            if all(pc[c] == len(p) for c, p in progs.items()) and sunk == rows_out and all(
                    hp["until"] is None for hp in hops):
                return {"ok": True, "us": max(now, *busy.values()), "work": work, "done": done_at}
            times = [b for b in busy.values() if b > now] + [hp["until"] for hp in hops if hp["until"] is not None]
            if not times:
                return {"ok": False, "us": now, "blocked": {c: progs[c][pc[c]] for c in progs if pc[c] < len(progs[c])},
                        "ends": {k: v for k, v in ends.items() if v["held"] or v["ready"]}}
            now = min(times)
            for hp in hops:
                if hp["until"] is not None and hp["until"] <= now:
                    for s in hp["src"]:
                        if ends[s]["kind"] != "src":
                            ends[s]["free"] += 1
                    for d in hp["dst"]:
                        ends[d]["ready"] += 1
                    hp["until"] = None

    def report(self) -> str:
        lines = []
        for c, ns in self.cores.items():
            lines.append(f"core {c} ({self.period[c]} ticks/step, {self.steps[c]} steps, base {self.base[c]}, "
                         f"{sum(self.mem[c].values())} B): "
                         + ", ".join(f"{n.name}@{n.offset}/{n.period}[{self.store[n.name]}"
                                     f"{self.ns.get(n.name, '')}]"
                                     f"{' skip %d-%d' % self.skip[n.name] if n.name in self.skip else ''}" for n in ns))
        lines.append(f"holds: {self.hold}")
        return "\n".join(lines)

    def key(self, cols) -> str:
        """A digest of everything the generator captures beyond the source files."""
        h = hashlib.sha256((O.BUILD / f"{NET}_q.npz").read_bytes())
        h.update(repr((tuple(cols), self.upto, self.report(), sorted(self.woff.items()))).encode())
        return h.hexdigest()[:16]


# =============================================================================================
# Host-visible layout
# =============================================================================================
def out_spans(plan: Plan) -> list[tuple[str, int, int]]:
    """(tensor, byte offset, bytes) of each output in the output buffer, in drain order."""
    spans, at = [], 0
    for t in plan.outputs:
        size = plan.elem(t) * plan.parts(t)[0].h
        spans.append((t, at, size))
        at += size
    return spans


def layout(plan: Plan) -> dict:
    """The constants the host shim needs (cvv_layout.h). Output buffer: per stride s in (8, 16, 32), at
    YN_HEAD<s>_OFFSET, a [g][g][8] int16 array (g = 640 / s, row-major cells, 8 channels per cell): channels 0..5
    are the quantized cls logit, obj logit and bbox regressions (dx, dy, log w, log h); 6 and 7 are 0. The real value
    of channel c is the int16 times YN_HEAD<s>_SCALE<c>."""
    assert plan.upto is None
    lay = {"YN_IN_BYTES": IN_BYTES, "YN_OUT_BYTES": sum(s for _, _, s in out_spans(plan))}
    by = plan.qnet.by_name()
    for (t, off, size), (st, name) in zip(out_spans(plan), HEADS.items()):
        assert t == name
        lay[f"YN_HEAD{st}_OFFSET"] = off
        lay[f"YN_HEAD{st}_GRID"] = 640 // st
        for c, s in enumerate(np.asarray(by[name].out_scale, np.float64)):
            lay[f"YN_HEAD{st}_SCALE{c}"] = float(np.float32(s))
    return lay


# =============================================================================================
# The IRON design
# =============================================================================================
def build(cols: tuple[int, ...] = (5, 6, 7), upto: str | None = None):
    """YuNet's share of the resident design (`design.Parts`, see npu/design.py): 12 workers on `cols` (rows 2..5),
    the joins and holds in those columns' memtiles, the input fill and output drains on their shims.

    Runtime buffers: in = the 640x360 stretched gray u8 (IN_BYTES), out = the heads (`layout`), or with `upto` that
    tensor's rows ([rows][C/8][W][8]). Weights are in each core's data memory (Buffer initial values)."""
    from aie.dialects.arith import index_cast
    from aie.extras.dialects.arith import constant, select
    from aie.extras.types import i32
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, ObjectFifo, TaskGroup, Worker
    from aie.iron.controlflow import else_, if_, range_
    from aie.iron.device import Tile
    from design import Parts

    p = Plan(upto)
    assert len(cols) * 4 >= len(CORE_NODES)

    def at(core: int) -> tuple[int, int]:
        i = core % 4
        return cols[core // 4], 2 + (i if (core // 4) % 2 == 0 else 3 - i)

    def mem(core: int):
        return Tile(at(core)[0], 1)

    shim_use: dict[int, list[int]] = {}

    def shim(core: int, s2mm: int):
        for c in (at(core)[0], *cols):
            u = shim_use.setdefault(c, [0, 0])
            if u[s2mm] < 2:
                u[s2mm] += 1
                return Tile(c, 0)
        raise RuntimeError("out of shim channels")

    def sym(t: str) -> str:
        return "yn_" + t.replace(".", "_").replace(":", "_")

    kerns: dict = {}

    def K(kind: str):
        if kind not in kerns:
            kerns[kind] = kernel(kind)
        return kerns[kind]

    # -- fifos
    fin = ObjectFifo(ty(PAIR), depth=DEPTH, name="yn_x")
    fill = fin.prod(tile=shim(0, 0))
    prod, cons, drain_of = {}, {}, {}
    for t, cs in p.cross.items():
        of = ObjectFifo(ty(p.elem(t)), depth=DEPTH, name=sym(t))
        if t in JOINS:
            ps = p.parts(t)
            offs = [sum(q.row for q in ps[:i]) for i in range(len(ps))]
            subs = of.prod().join(offs, tile=mem(ps[0].core), obj_types=[ty(q.row) for q in ps],
                                  depths=[DEPTH] * len(ps), names=[sym(q.name) for q in ps])
            for q, sub in zip(ps, subs):
                prod[q.name] = sub.prod()
        else:
            prod[t] = of.prod()
        for c in cs:
            src = of
            if (t, c.name) in p.hold:
                src = of.cons(depth=p.hold[(t, c.name)]).forward(tile=mem(c.core), depth=DEPTH, name=sym(t) + "_hold")
            cons[(t, c.name)] = src.cons(depth=DEPTH)
        if t in p.outputs:
            drain_of[t] = of.cons(depth=DEPTH, tile=shim(p.parts(t)[0].core, 1))
    drains = [drain_of[t] for t, _, _ in out_spans(p)]   # in the order of the output buffer

    # -- workers
    def body_of(core: int, nodes: list[Node], keys: list):
        base, pc = p.base[core], p.period[core]

        def emit(n: Node, r, v: dict, given: dict | None = None) -> None:
            """Row r of n. `given`: inputs the caller holds (a producer emitting its same-core readers in its own
            branch: re-acquiring held objects in another region acquires 0 more, which hangs the core)."""
            q = n.q
            ri = index_cast(i32(), r)
            w = view(v["w"], p.woff[n.name]) if n.name in p.woff else None
            skip = p.skip.get(n.name)

            def guarded(call) -> None:
                if skip is None:
                    call()
                else:
                    with if_((r < skip[0]) | (r >= skip[1])):
                        call()

            # inputs
            ins, rels = [], []
            for i, s in enumerate(n.srcs):
                if s == "x":
                    continue
                st = p.store[s]
                if given and s in given:
                    ins.append(given[s])
                elif st == "fifo":
                    h = v[("c", s)]
                    if n.kind == "add" and i == 1:   # the half-height row serves rows 2y and 2y+1: keep a copy
                        with if_(r % 2 == 0):
                            K("copy")(view(h.acquire(1)), view(v[("up", n.name)]), p.row(s))
                            h.release(1)
                        ins.append(view(v[("up", n.name)]))
                    else:
                        ins.append(view(h.acquire(1)))
                        rels.append(h)
                elif st == "pair":
                    ins.append([view(v[s]), view(v[s], p.nodes[s].row)])
                else:
                    ins.append(view(v[s]))

            def call(o, orow=0, ons=0) -> None:
                if n.kind == "pw":
                    K(p.kind_of(n))(ins[0], w, o, n.wp, n.cb, q.shift, n.wv, 0, 0, orow, ons)
                elif n.kind == "dw":
                    K(p.kind_of(n))(ins[0], w, o, ri, n.h, p.ns[n.srcs[0]], n.wp, n.cb, q.shift, n.wv, orow, ons)
                elif n.kind == "pool":
                    a, b = ins[0]
                    K("pool")(a, b, o, p.parts(n.srcs[0])[0].wp, n.cb, n.wv)
                elif n.kind == "add":
                    K("addup")(ins[0], ins[1], o, n.wp, n.cb, q.shift, int(q.mult[0]), int(q.skip_mult))

            st = p.store[n.name]
            readers = p.readers.get(n.name, [])
            out_h = v.get(("p", n.name))
            if n.kind == "conv0":
                e = out_h.acquire(1)
                half = IN_ROWS // 2
                c0 = lambda m: constant(m, type=i32())  # noqa: E731
                with if_(r < half) as br:
                    x = v["x"].acquire(1)
                    K("conv0")(view(v["prev"]), view(x), w, view(e), view(v["scr"]), q.shift,
                               select(r == 0, c0(2), c0(3)), 0, n.cb)
                    v["x"].release(1)
                with else_(br):
                    guarded(lambda: K("conv0")(view(v["prev"]), view(v["scr"]), w, view(e), view(v["scr"]), q.shift,
                                               select(r == half, c0(1), c0(0)), 0, n.cb))
                if not readers:
                    out_h.release(1)
            elif st in ("fifo", "part"):
                if any(c.kind == "pool" for c in readers):   # the pool reads rows 2y, 2y+1 as two held elements
                    with if_(r % 2 == 0) as br:
                        e = out_h.acquire(1)
                        guarded(lambda: call(view(e)))
                    with else_(br):
                        e2 = out_h.acquire(2)
                        guarded(lambda: call(view(e2[1])))
                        for c in readers:
                            emit(c, r // 2, v, {n.name: [view(e2[0]), view(e2[1])]})
                        out_h.release(2)
                elif n.name in p.trim:
                    e = out_h.acquire(1)
                    call(view(v[("trim", n.name)]))
                    K("copy")(view(v[("trim", n.name)]), view(e), p.elem(n.name))
                    out_h.release(1)
                else:
                    e = out_h.acquire(1)
                    guarded(lambda: call(view(e)))
                    for c in readers:
                        emit(c, r, v, {n.name: view(e)})
                    out_h.release(1)
            elif st in ("ring", "pair"):
                guarded(lambda: call(view(v[n.name]), ri, p.ns.get(n.name, 2)))
            else:
                guarded(lambda: call(view(v[n.name])))
            for h in rels:
                h.release(1)

        def body(*vals):
            v = dict(zip(keys, vals))
            steps = p.steps[core]
            for s in range_(steps):
                for n in nodes:
                    if n.name in p.fused:
                        continue
                    d, k = (n.offset - base) // pc, n.period // pc
                    conds = []
                    if d:
                        conds.append(s >= d)
                    if d + n.h * k < steps:
                        conds.append(s < d + n.h * k)
                    rel = s - d if d else s
                    if k > 1:
                        conds.append(rel % k == 0)
                    r = rel // k if k > 1 else rel
                    if not conds:
                        emit(n, r, v)
                        continue
                    cond = conds[0]
                    for c in conds[1:]:
                        cond = cond & c
                    with if_(cond):
                        emit(n, r, v)

        return body

    workers = []
    for core, nodes in p.cores.items():
        keys, args = [], []

        def add(key, obj):
            keys.append(key)
            args.append(obj)

        blob = p.weights[core]
        if blob.size:
            add("w", Buffer(ty(blob.size), initial_value=blob.view(np.int8), name=f"yn_w{core}"))
        kinds = set()
        for n in nodes:
            st = p.store[n.name]
            if st in ("ring", "pair", "local"):
                add(n.name, Buffer(ty({"ring": p.ns.get(n.name, 0), "pair": 2, "local": 1}[st] * n.row),
                                   name=sym(n.name) + "_buf"))
            if n.name in p.trim:
                add(("trim", n.name), Buffer(ty(n.row), name=sym(n.name) + "_trim"))
                kinds.add("copy")
            if n.kind == "add":
                add(("up", n.name), Buffer(ty(p.row(n.srcs[1])), name=sym(n.name) + "_up"))
                kinds.add("copy")
            if n.kind == "conv0":
                add("prev", Buffer(ty(IN_W), name="yn_prev"))
                add("scr", Buffer(ty(1600), name="yn_scratch"))
                add("x", fin.cons(depth=DEPTH))
            if st in ("fifo", "part"):
                add(("p", n.name), prod[n.name])
            for s in n.srcs:
                if s != "x" and p.store[s] == "fifo" and not p.local(s, n):
                    add(("c", s), cons[(s, n.name)])
            kinds.add(p.kind_of(n))
        for kind in sorted(kinds):
            add(("k", kind), K(kind))
        # every kernel call names its ExternalFunction through `K`, which the args list hands the worker
        workers.append(Worker(body_of(core, nodes, keys), args, tile=Tile(*at(core)), dynamic_objfifo_lowering=True,
                              name=f"yn_core{core}"))

    spans = out_spans(p)
    out_bytes = sum(s for _, _, s in spans)

    def sequence(bufs, handles) -> None:
        inp, out = bufs
        fill_h, drain_hs = handles
        tg = TaskGroup()
        for h, (_, off, size) in zip(drain_hs, spans):
            h.drain(out, tap=TensorAccessPattern((out_bytes,), off, [1, 1, 1, size], [0, 0, 0, 1]), wait=True, group=tg)
        fill_h.fill(inp, wait=True, group=tg)
        tg.finish()

    return Parts(name="yunet", workers=workers, arg_types=[ty(IN_BYTES), ty(out_bytes)], handles=[fill, drains],
                 sequence=sequence, key=p.key(cols), sources=[KERNELS / "yunet_rows.cc", KERNELS / "cvk_common.h",
                                                             HERE / "yunet.py"],
                 layout=layout(p) if upto is None else {})


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Print YuNet's pipeline plan and its simulated run (no hardware).")
    ap.add_argument("--upto", help="plan only what this tensor depends on")
    a = ap.parse_args()
    p = Plan(a.upto)
    print(p.report())
    sim = p.simulate()
    if sim["ok"]:
        print(f"simulated: {sim['us']:.0f} us; core busy/done us: "
              + ", ".join(f"{c}:{sim['work'][c]:.0f}/{sim['done'][c]:.0f}" for c in sim["work"]))
    else:
        print("DEADLOCK", sim)


if __name__ == "__main__":
    main()
