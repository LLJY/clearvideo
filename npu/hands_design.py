#!/usr/bin/env python3
"""One self-contained, 20-core XDNA2 context for the calibrated palm and landmark networks.

Each entry opens with its own op count. Four palm and four landmark entries share streams and scratch; the two
palm x2 resizes and the landmark GAP/Gemm/sigmoid are host operations between/after those entries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from functools import cache
from pathlib import Path

import numpy as np
import hands_plan as HP
import lp_design as D
import lp_plan as P

HERE = Path(__file__).resolve().parent
KERNELS = HERE / 'kernels'
COLS = (0, 1, 2, 3, 4)
ENTRIES = tuple(f'{model}_{letter}' for model in ('palm', 'landmark') for letter in 'abcd')


@cache
def plan():
    return HP.HandsPlan()


def build():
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

    pl = plan()
    sizes = dict(X=pl.x_bytes, W=pl.w_bytes, S=pl.s_bytes, O=pl.o_bytes)
    ty = D._ty
    arena_t, ctl_t = ty(P.ARENA), ty(P.NFIELDS + 2, np.int32)
    kc = ExternalFunction('hands_ctrl', source_file=str(KERNELS / 'hands.cc'), arg_types=[ty(P.SLOT), ctl_t],
                          include_dirs=[str(KERNELS), aie_kernels_dir()])
    ka = kc.object_file.bind('hands_act', [ty(P.G_A), arena_t, ctl_t, np.int32])
    kw = kc.object_file.bind('hands_w', [ty(P.SLOT), arena_t, ctl_t, np.int32])
    ko = kc.object_file.bind('hands_out', [ty(P.G_O), arena_t, ctl_t, np.int32])
    acts = [ObjectFifo(ty(P.G_A), name=f'hands_a{c}', depth=2) for c in COLS]
    wts = [ObjectFifo(ty(P.SLOT), name=f'hands_w{j}', depth=2) for j in range(P.NJ)]
    outs = [ObjectFifo(ty(P.NJ * P.G_O), name=f'hands_o{c}', depth=2) for c in COLS]
    subs = [outs[i].prod().join([P.G_O*j for j in range(P.NJ)], tile=Tile(c, 1),
             obj_types=[ty(P.G_O)] * P.NJ, names=[f'hands_o{c}_{j}' for j in range(P.NJ)], depths=[2] * P.NJ)
            for i, c in enumerate(COLS)]

    def core(a_h, w_h, o_h, ctl, arena, kc, ka, kw, ko):
        def i32v(x):
            return index_cast(mlir_i32(), x)
        def count(name):
            return index_cast(IndexType.get(), ctl[P.F[name]])
        w = w_h.acquire(1)
        kc(w, ctl)
        w_h.release(1)
        nops = count('NACT')
        for _ in range_(nops):
            w = w_h.acquire(1)
            kc(w, ctl)
            w_h.release(1)
            for s in range_(count('NACT')):
                a = a_h.acquire(1)
                ka(a, arena, ctl, i32v(s))
                a_h.release(1)
            for s in range_(count('NW')):
                w = w_h.acquire(1)
                kw(w, arena, ctl, i32v(s))
                w_h.release(1)
            for s in range_(count('NOUT')):
                o = o_h.acquire(1)
                ko(o, arena, ctl, i32v(s))
                o_h.release(1)

    workers = []
    for c in COLS:
        for j in range(P.NJ):
            ident = np.zeros(P.NFIELDS + 2, np.int32)
            ident[P.NFIELDS:] = (c, j)
            ctl = Buffer(ctl_t, name=f'hands_ctl{c}_{j}', initial_value=ident)
            arena = Buffer(arena_t, name=f'hands_arena{c}_{j}')
            workers.append(Worker(core, [acts[c].cons(), wts[j].cons(), subs[c][j].prod(), ctl, arena, kc, ka, kw, ko],
                                  tile=Tile(c, 2+j), dynamic_objfifo_lowering=True, name=f'hands_core{c}_{j}'))

    def tap(buf, off, sz, st):
        s, t = D.bd_dims(sz, st)
        return TensorAccessPattern((sizes[buf],), off, s, t)

    def run_entry(bufs, handles, e):
        named = dict(zip('XWSO', bufs))
        ah, wh, oh = handles
        start, end = pl.entries[e]
        opens = True
        for layer in pl.layers[start:end]:
            for p0, p1 in D.pass_groups(pl, layer, opens):
                tg = TaskGroup()
                for j in range(P.NJ):
                    if opens:
                        wh[j].fill(named['W'], tap('W', pl.ctrl_off(e, j), [P.SLOT], [1]), group=tg, wait=True)
                    wh[j].fill(named['W'], tap(*pl.w_tap(layer, j, p0, p1)), group=tg, wait=True)
                for c in COLS:
                    t = pl.out_tap(layer, c, p0, p1)
                    oh[c].drain(named[t[0]], tap(*t), group=tg, wait=True)
                for p in range(p0, p1):
                    for c in COLS:
                        for t in pl.act_taps(layer, p, c):
                            ah[c].fill(named[t[0]], tap(*t), group=tg, wait=True)
                tg.finish()
                opens = False

    handles = [[f.prod(tile=Tile(c, 0)) for c, f in enumerate(acts)],
               [f.prod(tile=Tile(j, 0)) for j, f in enumerate(wts)],
               [f.cons(tile=Tile(c, 0)) for c, f in enumerate(outs)]]
    entries = {name: (lambda b, h, e=e: run_entry(b, h, e)) for e, name in enumerate(ENTRIES)}
    key = hashlib.sha256(pl.weights_blob().tobytes() + D.sequence_digest(pl).encode()).hexdigest()
    return Parts('hands', workers, [ty(sizes[k]) for k in 'XWSO'], handles, None, key,
                 [KERNELS / 'hands.cc', KERNELS / 'lp_fields.h', HERE / 'hands_plan.py', HERE / 'hands_design.py',
                  HERE / 'lp_plan.py', HERE / 'lp_design.py'], sizes, entries)


def tensor_layout(t, shape):
    return dict(offset=t.off, channels=shape[1], height=shape[2], width=shape[3],
                padded_height=t.h, padded_width=t.w, blocks_per_core=t.nb, area=t.area, pitch=t.pitch, core_pitch=t.pj)


def layout(pl):
    palm, hand = pl.palm, pl.landmark
    heads = {str(l.node): tensor_layout(l.out, palm.q.graph.shapes[l.out.name])
             for l in palm.layers if l.node in (98, 101, 116, 120)}
    resizes = [dict(src=tensor_layout(src, palm.q.graph.shapes[src.name]),
                    dst=tensor_layout(dst, palm.q.graph.shapes[dst.name])) for _, src, dst in palm.host]
    last = hand.layers[-1].out
    return dict(x_bytes=pl.x_bytes, w_bytes=pl.w_bytes, s_bytes=pl.s_bytes, o_bytes=pl.o_bytes,
                x_row=P.X_ROW, entries=ENTRIES, heads=heads, resizes=resizes,
                landmark=tensor_layout(last, hand.q.graph.shapes[last.name]),
                palm_scales=[palm.q.scales[palm.q.graph.outputs[i]] for i in range(2)],
                landmark_scale=hand.q.scales[last.name])


def export(out: Path):
    import design
    pl = plan()
    out.mkdir(parents=True, exist_ok=True)
    parts = build()
    built = design.compile_parts([parts], 'hands')
    shutil.copyfile(built / 'final.xclbin', out / 'hands.xclbin')
    for name in ENTRIES:
        shutil.copyfile(built / f'insts_{name}.bin', out / f'{name}.insts')
    (out / 'hands.weights').write_bytes(pl.weights_blob().tobytes())
    info = layout(pl)
    (out / 'hands-layout.json').write_text(json.dumps(info, indent=2) + '\n')
    graph = pl.landmark.q.graph
    # On-disk order follows the C ABI: crop points, presence logit, handedness logit, world points.
    with (out / 'hands-heads.bin').open('wb') as f:
        for i in (95, 93, 94, 96):
            node = graph.nodes[i]
            for name in node.input[1:]:
                f.write(np.asarray(graph.params[name], dtype='<f4').tobytes())
    def tensor(t):
        return '{' + ', '.join(str(t[k]) for k in ('offset', 'channels', 'height', 'width', 'padded_width',
                                                     'blocks_per_core', 'pitch', 'core_pitch')) + '}'
    lines = ['// Generated by npu/hands_design.py; matches the hashed hands artifacts.', '#pragma once',
             '#include <cstddef>', 'namespace cvv {',
             'struct HandsTensor { size_t offset, channels, height, width, padded_width, blocks_per_core, pitch, core_pitch; };']
    for key in ('x_bytes', 'w_bytes', 's_bytes', 'o_bytes', 'x_row'):
        lines.append(f'constexpr size_t HANDS_{key.upper()} = {info[key]};')
    lines.append('constexpr size_t HANDS_N_ENTRIES = 8;')
    lines.append('constexpr const char *HANDS_ENTRIES[] = {' + ', '.join(f'"{n}"' for n in ENTRIES) + '};')
    lines.append('constexpr HandsTensor HANDS_HEADS[] = {' + ', '.join(tensor(info['heads'][str(i)]) for i in (116, 98, 120, 101)) + '};')
    lines.append('constexpr HandsTensor HANDS_RESIZE_SRC[] = {' + ', '.join(tensor(r['src']) for r in info['resizes']) + '};')
    lines.append('constexpr HandsTensor HANDS_RESIZE_DST[] = {' + ', '.join(tensor(r['dst']) for r in info['resizes']) + '};')
    lines.append('constexpr HandsTensor HANDS_LANDMARK = ' + tensor(info['landmark']) + ';')
    lines.append('constexpr float HANDS_SCALES[] = {' + ', '.join(f'{v:.17g}f' for v in info['palm_scales']) + '};')
    lines.append(f"constexpr float HANDS_GAP_SCALE = {info['landmark_scale']/49:.17g}f;")
    lines.append('}  // namespace cvv')
    (out / 'cvv_hands_layout.h').write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if args.export:
        export(args.export)
    if args.summary or not args.export:
        print(json.dumps(layout(plan()), indent=2))


if __name__ == '__main__':
    main()
