#!/usr/bin/env python3
"""IRON design of Longpipe medium (512x320 person matting, `npu/longpipe.py`): the plan of `npu/lp_plan.py` on
columns 0-4 of an xclbin of its own, loaded into a hardware context of its own beside the resident design
(`npu/design.py`), only while background blur is on.

Every core (5 columns x 4) runs the same program, a loop over the ops of a dispatch (one op = one pass of one
layer), each op three object streams the kernels of `npu/kernels/lp.cc` handle one object at a time:

    W_j   shim j -> core j of every column (broadcast): per op its control object (lp_ctrl, the int32 fields of
          lp_fields.h, kept in the core's ctl buffer), then the op's weight slots (lp_w)
    A_c   shim c -> the 4 cores of column c (broadcast): the op's activation objects (lp_act)
    O_c   the 4 cores of column c -> memtile c (join) -> shim c: the op's output objects (lp_out)

A dispatch opens with a control object on every W stream naming its op count, so a core program never depends on
where it stopped in an earlier dispatch (another context's dispatch in between restarts it). The cores keep nothing
between ops but the arena of the current op; activations go through DDR (S) between layers. The core's identity
(column, core row) is the initial value of its ctl buffer past the fields.

Runtime sequence of a dispatch (one entry per dispatch, `SPLIT`): per layer, its passes in groups of at most
MAX_BDS outstanding buffer descriptors per shim tile; a group is one TaskGroup: the W fills first (one BD per core
row: the group's control objects and slots), then the drains (one BD per column), then the activation fills pass by
pass, round-robin across the columns (a shim channel queues only a few tasks and the command processor blocks on a
full queue, so one column's whole stream first would starve the others). `finish()` before the next group: the next
layer reads what this one drained.

Arguments (every entry takes all four): X the RGBX input rows (512 x 320 x 4 u8, + one object of slack), W
`longpipe.weights` (Plan.weights_blob), S the DDR scratch (every layer's output), O the u8 alpha [320][512].

    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/lp_design.py --export DIR       # longpipe.xclbin, seg_<x>.insts, longpipe.weights, cvv_seg_layout.h
    python npu/lp_design.py --summary          # dispatches, ops and BD groups

`build(profile=True)` (measurement only, never exported or installed; npu/tests/test_longpipe.py profile): the same
design with lp.cc's stopwatch laps around every wait and kernel call of the core program, each op's cycles per phase
drained to S past the scratch after a dispatch's last op.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
sys.path.insert(0, str(HERE))
import lp_plan as P  # noqa: E402

COLS = (0, 1, 2, 3, 4)
# The first layer of each dispatch after the first. From the per-layer times (`npu/tests/test_longpipe.py hw --split
# each --repeat 100`: 7.55 ms of layers, ~0.075 ms per dispatch) and the switch into this context, which the first
# dispatch of a frame pays (~1.4 ms at 30 Hz beside the resident design: seg_a 3.89 vs 2.48 ms p50 back to back):
# four dispatches of ~2.3 ms each, the first one's switch included, leaving margin under the 5 ms limit.
SPLIT = ("b0.0.pwl", "b3.2.dw", "b6.0.dw")
MAX_BDS = 12                 # outstanding buffer descriptors per shim tile in one TaskGroup (16 exist)
WORD = 4                     # shim DMA granule
MAX_WRAP = 1023              # d0 (words) and d1 sizes of a shim BD
MAX_ITER = 64                # d3 (iteration) size of a shim BD


def entry_names(n: int) -> list[str]:
    return [f"seg_{chr(ord('a') + e)}" if n <= 26 else f"seg_{e:02d}" for e in range(n)]


@cache
def plan(split: tuple[str, ...] = SPLIT, profile: bool = False) -> P.Plan:
    """The calibrated network's plan with its dispatches: layer ranges cut before each name of `split`. `profile`:
    the control objects of a profile build (measurement only, see `build`)."""
    import longpipe as LP

    pl = P.Plan(LP.load_qnet())
    names = [l.name for l in pl.layers]
    cuts = [0, *(names.index(n) for n in split), len(names)]
    assert cuts == sorted(set(cuts)), split
    pl.set_entries(list(zip(cuts, cuts[1:])), profile)
    return pl


@cache
def weights_blob(split: tuple[str, ...] = SPLIT, profile: bool = False) -> np.ndarray:
    return plan(split, profile).weights_blob()


def profile_split() -> tuple[str, ...]:
    """The dispatches of a profile build: layer ranges of at most P.PROF_OPS ops (the cores' spare data memory holds
    that many records), cut greedily."""
    pl = plan(())
    cuts, n = [], 0
    for l in pl.layers:
        if n + l.npass > P.PROF_OPS:
            cuts.append(l.name)
            n = 0
        n += l.npass
    return tuple(cuts)


def bd_dims(sizes: list[int], strides: list[int]) -> tuple[list[int], list[int]]:
    """A byte access pattern (row-major sizes, strides; innermost stride 1) as one shim BD can walk it: unit and
    contiguous dimensions merged, an innermost run longer than a BD wrap split in two."""
    s, t = [], []
    for n, st in zip(sizes, strides):
        if n > 1:
            s.append(n)
            t.append(st)
    if not s:
        return [WORD], [1]
    i = len(s) - 2
    while i >= 0:
        if t[i] == s[i + 1] * t[i + 1]:
            s[i + 1] *= s[i]
            del s[i], t[i]
        i -= 1
    assert t[-1] == 1 and s[-1] % WORD == 0, (sizes, strides)
    if len(s) > 1 and s[-1] > MAX_WRAP * WORD:
        words = s[-1] // WORD
        b = max(d for d in range(1, MAX_WRAP + 1) if words % d == 0)
        s[-1:] = [words // b, b * WORD]
        t[-1:] = [b * WORD, 1]
    assert len(s) <= 4 and (len(s) < 2 or s[-2] <= MAX_WRAP) and (len(s) < 4 or s[0] <= MAX_ITER), (sizes, strides, s)
    return s, t


def pass_groups(pl: P.Plan, l: P.Layer, opens_entry: bool) -> list[tuple[int, int]]:
    """The layer's passes in TaskGroups: [p0, p1) ranges whose BDs fit MAX_BDS on every shim tile (columns 0-3 carry
    a W fill, the drain and the activation fills; the first group of a dispatch also the dispatch's control
    object)."""
    out, p0 = [], 0
    while p0 < l.npass:
        n = 2 + (1 if opens_entry and not out else 0)
        p1 = p0
        while p1 < l.npass:
            k = max(len(pl.act_taps(l, p1, c)) for c in range(len(COLS)))
            if n + k > MAX_BDS:
                break
            n += k
            p1 += 1
        assert p1 > p0, l.name
        out.append((p0, p1))
        p0 = p1
    return out


def _ty(n: int, dtype=np.int8):
    return np.ndarray[(n,), np.dtype[dtype]]


def prof_layout(pl: P.Plan) -> tuple[int, int, int]:
    """(objects per core of the largest dispatch, bytes of one dispatch's records, bytes of all) of a profile build: the
    records follow the scratch in S, per dispatch [column][object][core][G_O]."""
    per = max(pl.prof_objs(e) for e in range(len(pl.entries)))
    one = len(COLS) * P.NJ * per * P.G_O
    return per, one, one * len(pl.entries)


def build(cols: tuple[int, ...] = COLS, split: tuple[str, ...] = SPLIT, profile: bool = False,
          flags: tuple[str, ...] = ()):
    """The segmentation network's Parts for design.compose / design.compile_parts (see npu/design.py). `profile`
    (measurement only, never installed): lp.cc's per-op stopwatch laps (-DLP_PROFILE), drained after each dispatch's
    last op to S[s_bytes + e * one dispatch's records] (`prof_layout`); `flags` its extra compiler flags
    (-DLP_PROF_NOMAC / -DLP_PROF_NOEPI: the epilogue / the matrix work left out, to time the other)."""
    import aie.iron as iron  # noqa: F401
    from aie.dialects.arith import constant, index_cast
    from aie.extras.types import i32 as mlir_i32
    from aie.helpers.taplib import TensorAccessPattern
    from aie.ir import IndexType
    from aie.iron import Buffer, ObjectFifo, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernel import ExternalFunction
    from aie.utils.config import aie_kernels_dir

    from design import Parts

    assert tuple(cols) == COLS, "the plan is laid out for columns 0-4"
    pl = plan(split, profile)
    nj, nf = P.NJ, P.NFIELDS
    prof_per, prof_one, prof_all = prof_layout(pl) if profile else (0, 0, 0)
    sizes = {"X": pl.x_bytes, "W": pl.w_bytes, "S": pl.s_bytes + prof_all, "O": pl.o_bytes}
    arena_t, ctl_t, i32 = _ty(P.ARENA + (P.PROF_BYTES if profile else 0)), _ty(nf + 2, np.int32), np.int32
    k_ctrl = ExternalFunction("lp_ctrl", source_file=str(KERNELS / "lp.cc"), arg_types=[_ty(P.SLOT), ctl_t],
                              include_dirs=[str(KERNELS), aie_kernels_dir()],
                              compile_flags=["-DLP_PROFILE", *flags] if profile else [])
    k_act = k_ctrl.object_file.bind("lp_act", [_ty(P.G_A), arena_t, ctl_t, i32])
    k_w = k_ctrl.object_file.bind("lp_w", [_ty(P.SLOT), arena_t, ctl_t, i32])
    k_out = k_ctrl.object_file.bind("lp_out", [_ty(P.G_O), arena_t, ctl_t, i32])
    k_prof = [k_ctrl.object_file.bind("lp_lap", [arena_t, i32, i32, i32]),
              k_ctrl.object_file.bind("lp_mark", [arena_t, i32, i32])] if profile else []

    acts = [ObjectFifo(_ty(P.G_A), name=f"lp_a{c}", depth=2) for c in cols]
    wts = [ObjectFifo(_ty(P.SLOT), name=f"lp_w{j}", depth=2) for j in range(nj)]
    outs = [ObjectFifo(_ty(nj * P.G_O), name=f"lp_o{c}", depth=2) for c in cols]
    subs = [outs[i].prod().join([P.G_O * j for j in range(nj)], tile=Tile(c, 1), obj_types=[_ty(P.G_O)] * nj,
                                names=[f"lp_o{c}_{j}" for j in range(nj)], depths=[2] * nj)
            for i, c in enumerate(cols)]
    F = P.F

    def core(a_h, w_h, o_h, ctl, arena, kc, ka, kw, ko, k_lap=None, k_mark=None):
        def i32v(x):
            return index_cast(mlir_i32(), x)

        def count(fld):
            return index_cast(IndexType.get(), ctl[F[fld]])

        def lap(op, field, s=None):      # profile builds: the cycles since the previous lap into a field of op's record
            if k_lap is not None:
                k_lap(arena, op, constant(mlir_i32(), P.PROF_FIELDS.index(field)),
                      constant(mlir_i32(), 1) if s is None else i32v(s))

        def mark(op, field):
            if k_mark is not None:
                k_mark(arena, op, constant(mlir_i32(), P.PROF_FIELDS.index(field)))

        w = w_h.acquire(1)          # the dispatch's control object: NACT = its op count
        kc(w, ctl)
        w_h.release(1)
        nops = count("NACT")
        for op in range_(nops):
            opi = i32v(op)
            mark(opi, "T0")
            w = w_h.acquire(1)      # the op's control object
            lap(opi, "C_WAIT")
            kc(w, ctl)
            w_h.release(1)
            lap(opi, "C_WORK")
            for s in range_(count("NACT")):
                a = a_h.acquire(1)
                lap(opi, "A_WAIT", s)
                ka(a, arena, ctl, i32v(s))
                a_h.release(1)
                lap(opi, "A_WORK")
            for s in range_(count("NW")):
                w = w_h.acquire(1)
                lap(opi, "W_WAIT", s)
                kw(w, arena, ctl, i32v(s))
                w_h.release(1)
                lap(opi, "W_WORK")
            for s in range_(count("NOUT")):
                o = o_h.acquire(1)
                lap(opi, "O_WAIT")
                ko(o, arena, ctl, i32v(s))
                o_h.release(1)
                lap(opi, "O_WORK")
            mark(opi, "T1")
        if profile:                 # the closing control object, then the records as NOUT output objects
            w = w_h.acquire(1)
            kc(w, ctl)
            w_h.release(1)
            for s in range_(count("NOUT")):
                o = o_h.acquire(1)
                ko(o, arena, ctl, i32v(s))
                o_h.release(1)

    workers = []
    for i, c in enumerate(cols):
        for j in range(nj):
            ident = np.zeros(nf + 2, np.int32)
            ident[nf:] = (i, j)
            ctl = Buffer(ctl_t, name=f"lp_ctl{c}_{j}", initial_value=ident)
            arena = Buffer(arena_t, name=f"lp_arena{c}_{j}")
            workers.append(Worker(core, [acts[i].cons(), wts[j].cons(), subs[i][j].prod(), ctl, arena, k_ctrl, k_act,
                                         k_w, k_out, *k_prof], tile=Tile(c, 2 + j), dynamic_objfifo_lowering=True,
                                  name=f"lp_core{c}_{j}"))

    def tap(buf: str, off: int, sz: list[int], st: list[int]):
        s, t = bd_dims(sz, st)
        return TensorAccessPattern((sizes[buf],), off, s, t)

    def run_entry(bufs, handles, e):
        named = dict(zip("XWSO", bufs))
        a_hs, w_hs, o_hs = handles
        a, b = pl.entries[e]
        opens = True
        if profile:  # lets the cores read their timer (lp.cc cycles: lda.tm needs Core_Processor_Bus enabled)
            from aie.dialects.aiex import npu_maskwrite32
            for c in cols:
                for j in range(nj):
                    npu_maskwrite32(column=c, row=2 + j, address=0x32038, value=1, mask=1)
        for l in pl.layers[a:b]:
            for p0, p1 in pass_groups(pl, l, opens):
                tg = TaskGroup()
                for j in range(nj):
                    if opens:
                        w_hs[j].fill(named["W"], tap("W", pl.ctrl_off(e, j), [P.SLOT], [1]), group=tg, wait=True)
                    w_hs[j].fill(named["W"], tap(*pl.w_tap(l, j, p0, p1)), group=tg, wait=True)
                for i in range(len(cols)):
                    t = pl.out_tap(l, i, p0, p1)
                    o_hs[i].drain(named[t[0]], tap(*t), group=tg, wait=True)
                for p in range(p0, p1):
                    for i in range(len(cols)):
                        for t in pl.act_taps(l, p, i):
                            a_hs[i].fill(named[t[0]], tap(*t), group=tg, wait=True)
                tg.finish()
                opens = False
        if profile:  # the closing control object and the cores' records: [column][object][core][G_O] in S past the scratch
            tg = TaskGroup()
            for j in range(nj):
                w_hs[j].fill(named["W"], tap("W", pl.ctrl_off(e, j, 1), [P.SLOT], [1]), group=tg, wait=True)
            for i in range(len(cols)):
                at = pl.s_bytes + e * prof_one + i * nj * prof_per * P.G_O
                o_hs[i].drain(named["S"], tap("S", at, [pl.prof_objs(e) * nj * P.G_O], [1]), group=tg, wait=True)
            tg.finish()

    names = entry_names(len(pl.entries))
    entries = {n: (lambda b, h, e=e: run_entry(b, h, e)) for e, n in enumerate(names)}
    handles = [[f.prod(tile=Tile(c, 0)) for f, c in zip(acts, cols)],
               [f.prod(tile=Tile(j, 0)) for j, f in enumerate(wts)],
               [f.cons(tile=Tile(c, 0)) for f, c in zip(outs, cols)]]
    key = hashlib.sha256(weights_blob(split, profile).tobytes()
                         + repr((sequence_digest(pl), profile, flags)).encode()).hexdigest()
    return Parts("longpipe", workers, [_ty(sizes[k]) for k in "XWSO"], handles, None, key,
                 [KERNELS / "lp.cc", KERNELS / "lp_fields.h", HERE / "lp_design.py", HERE / "lp_plan.py"],
                 layout(pl), entries)


def sequence_digest(pl: P.Plan) -> str:
    """Every transfer the runtime sequences issue (IRON's cache cannot see the plan's values)."""
    h = hashlib.sha256()
    for l in pl.layers:
        for p in range(l.npass):
            h.update(repr([pl.act_taps(l, p, c) for c in range(len(COLS))]).encode())
        h.update(repr([pl.out_tap(l, c) for c in range(len(COLS))] + [pl.w_tap(l, j) for j in range(P.NJ)]).encode())
    h.update(repr((pl.entries, MAX_BDS, P.ARENA, P.SLOT, P.G_A, P.G_O)).encode())
    return h.hexdigest()


def layout(pl: P.Plan) -> dict[str, int]:
    """Constants of cvv_seg_layout.h (the shim's buffer sizes and geometry)."""
    return {"SEG_X_BYTES": pl.x_bytes, "SEG_W_BYTES": pl.w_bytes, "SEG_S_BYTES": pl.s_bytes, "SEG_O_BYTES": pl.o_bytes,
            "SEG_W": P.X_W, "SEG_H": P.X_H, "SEG_X_ROW": P.X_ROW, "SEG_N_ENTRIES": len(pl.entries)}


def export(out_dir: Path, split: tuple[str, ...] = SPLIT) -> None:
    """Write longpipe.xclbin, seg_<x>.insts per dispatch, longpipe.weights and cvv_seg_layout.h into out_dir."""
    import design

    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build(split=split)
    built = design.compile_parts([parts], "longpipe")
    shutil.copyfile(built / "final.xclbin", out_dir / "longpipe.xclbin")
    names = list(parts.runs())
    for e in names:
        shutil.copyfile(built / f"insts_{e}.bin", out_dir / f"{e}.insts")
    (out_dir / "longpipe.weights").write_bytes(weights_blob(split).tobytes())
    lines = ["// Generated by npu/lp_design.py --export; matches longpipe.xclbin, seg_*.insts and longpipe.weights.",
             "#pragma once", "#include <cstddef>", "namespace cvv {"]
    lines += [f"constexpr size_t {k} = {v};" for k, v in parts.layout.items()]
    lines.append("constexpr const char *SEG_ENTRIES[SEG_N_ENTRIES] = {" + ", ".join(f'"{n}"' for n in names) + "};")
    lines.append("}  // namespace cvv")
    (out_dir / "cvv_seg_layout.h").write_text("\n".join(lines) + "\n")


def summary(split: tuple[str, ...] = SPLIT) -> str:
    pl = plan(split)
    rows = []
    for e, (n, (a, b)) in enumerate(zip(entry_names(len(pl.entries)), pl.entries)):
        groups = sum(len(pass_groups(pl, l, i == 0)) for i, l in enumerate(pl.layers[a:b]))
        rows.append(f"{n}: layers {pl.layers[a].name}..{pl.layers[b - 1].name} ({b - a}), ops {pl.entry_ops(e)}, "
                    f"task groups {groups}")
    rows.append(f"X {pl.x_bytes} B, W {pl.w_bytes} B, S {pl.s_bytes} B, O {pl.o_bytes} B")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, help="output directory")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.export:
        export(a.export)
    if a.summary or not a.export:
        print(summary())


if __name__ == "__main__":
    main()
