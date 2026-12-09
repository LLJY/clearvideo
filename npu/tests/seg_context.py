#!/usr/bin/env python3
"""Mapping evidence for the segmentation network: can a second hardware context (its own xclbin) live in the same
process as the resident ResNet/YuNet context, and what do the alternating dispatches cost?

    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/tests/seg_context.py DIR [--seconds S] [--second passthrough|seg --seg-dir D]

DIR is an installed (or staged) resident design (`build-npu.sh`). The "second" context is a design compiled for all 8
columns: by default a one-core passthrough (the cheapest possible array program, so the numbers are the cost of the
context switch itself), or with `--second seg` the real segmentation design of --seg-dir (`npu/seg_design.py --export`).

Per frame (30 Hz, or 15 Hz with --hz 15) the process runs backbone_a, backbone_b, then the second context's dispatch,
and checks both against their references (the oracle's pooled sums; the passthrough's input). It prints each
dispatch's time next to the same dispatch run alone, so the difference is what the other context costs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import hw  # noqa: E402
import install  # noqa: E402
import resnet18 as R  # noqa: E402
import test_resnet18 as T  # noqa: E402

N = 4096


def passthrough_context():
    """A hw.Dispatch on the one-core passthrough design compiled for 8 columns (tests/coexist.py's)."""
    import coexist

    xclbin, insts = hw.build_design(coexist.passthrough, "coexist8", None)
    d = hw.Dispatch(xclbin, insts, [N, N])
    x = (np.arange(N, dtype=np.uint32) * 7).astype(np.uint8)
    d.write(0, x)
    return d, lambda: bool(np.array_equal(d.read(1, np.uint8), x))


def stats(v: list[float]) -> str:
    s = sorted(v)
    q = lambda p: s[min(len(s) - 1, int(len(s) * p))]  # noqa: E731
    return f"p50 {q(.5):.3f} p99 {q(.99):.3f} p99.9 {q(.999):.3f} max {s[-1]:.3f} ms (n={len(s)})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--hz", type=float, default=30.0)
    a = ap.parse_args()
    src = install.pin(a.dir)
    _, _, s_bytes, w_bytes = R.plan()
    res = T.Xrt(src / "clearvideo.xclbin", {e: src / f"{e}.insts" for e in ("backbone_a", "backbone_b")},
                [R.X_BYTES, w_bytes, s_bytes, 640 * 360, 134400], T.PRIORITY_NORMAL)
    res.write(1, np.fromfile(src / "backbone.weights", np.uint8))
    ref = T.load_ref(T.TAKES[0])
    feat_off = R.plan()[1]["feat"].off
    print("resident context open", flush=True)
    two, check_two = passthrough_context()   # a second hw_context on a second xclbin, same process
    print("second context open (same process)", flush=True)

    def backbone(i):
        res.write(0, R.x_input(ref["rgb224"][i % len(ref["rgb224"])]))
        ta = res.run("backbone_a")
        tb = res.run("backbone_b")
        got = R.features_from_feat(res.read(2, R.FEAT_LEN, feat_off))
        return ta, tb, bool((got == ref["sums"][i % len(ref["sums"])]).all())

    for _ in range(20):
        backbone(0)
        two.run()
    alone = [backbone(i) for i in range(300)]
    alone2 = [two.run() for _ in range(300)]
    print(f"alone, back to back: backbone a {stats([t[0] for t in alone])}")
    print(f"alone, back to back: backbone b {stats([t[1] for t in alone])}")
    print(f"alone, back to back: second     {stats(alone2)}")

    lat = {"a": [], "b": [], "second": []}
    bad = 0
    n = int(a.hz * a.seconds)
    t0 = time.perf_counter()
    for i in range(n):
        w = t0 + i / a.hz - time.perf_counter()
        if w > 0:
            time.sleep(w)
        ta, tb, ok = backbone(i)
        lat["a"].append(ta)
        lat["b"].append(tb)
        lat["second"].append(two.run())
        bad += (not ok) + (not check_two())
    for k, v in lat.items():
        print(f"{a.hz:g} Hz, both contexts alternating: {k:6s} {stats(v)}")
    print(f"mismatches: {bad} of {2 * n} checks")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
