#!/usr/bin/env python3
"""The segmentation plan (`npu/lp_plan.py`) run in numpy, layer by layer, against the integer oracle (`npu/longpipe.py`).

    ~/.cache/clearvideo/venv/bin/python npu/tests/test_lp_plan.py [layer ...] [--take T --frame N]

Each layer is run alone: its input tensors (the oracle's, for one frame) are packed into the scratch buffer S (and the
network input into X) in the plan's layouts, the layer runs as the array would (control object, activation objects
scattered into the arena, weight slots convolved, output objects joined and drained), and the tensor read back must
equal the oracle's bit for bit. Exit status 1 on any difference.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import longpipe as LP  # noqa: E402
import lp_plan as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layers", nargs="*")
    ap.add_argument("--take", default=LP.TAKES[0])
    ap.add_argument("--frame", type=int, default=8)
    a = ap.parse_args()
    q = LP.load_qnet()
    xq = LP.to_input_u8(LP.load_pre(a.take, a.frame))
    tq = q.forward(xq)
    plan = P.Plan(q)
    names = a.layers or [l.name for l in plan.layers]
    bad = 0
    X = P.x_buffer(plan, xq)
    for name in names:
        l = plan.layer(name)
        t0 = time.time()
        S = np.zeros(plan.s_bytes, np.uint8)
        O = np.zeros(plan.o_bytes, np.uint8)
        W = np.zeros(plan.w_bytes, np.uint8)
        blob = plan.weights(l)
        W[l.wbase:l.wbase + len(blob)] = blob
        for t in l.srcs + ([l.skip] if l.skip is not None else []):
            if t is not P.XT:
                P.put_tensor(S, t, tq[t.name])
        P.run_layer(plan, l, S, W, X, O)
        got = O.reshape(1, 320, 512).astype(np.int64) if l.alpha else P.get_tensor(S, l.out).astype(np.int64)
        want = tq["tail"] if l.alpha else tq[name]
        nd = int((got != want).sum())
        bad += nd
        print(f"{name:10s} {'ok' if nd == 0 else f'{nd} of {want.size} differ'}  passes {l.npass} R {max(r for _, r in l.bands)} "
              f"slots {l.nslot_w}  {time.time() - t0:.1f} s", flush=True)
        if nd:
            idx = np.argwhere(got != want)[:4]
            print("   first:", [(tuple(i), int(want[tuple(i)]), int(got[tuple(i)])) for i in idx])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
