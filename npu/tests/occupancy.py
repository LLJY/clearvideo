#!/usr/bin/env python3
"""Per-entry dispatch times of an installed resident design through pyxrt (priority NORMAL), to separate our own
NPU occupancy from queueing behind other contexts.

    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/tests/occupancy.py DIR [--seconds S]

1. back to back: each entry 300 times in a row (backbone_a, backbone_b, yunet). The minimum and p50 are the
   entry's own occupancy (run.start to completion, including the submit and completion interrupt), since another
   context's dispatch can only land between ours.
2. the engine's cadence for S seconds: per frame backbone_a, backbone_b, and yunet every third frame, each timed,
   plus the gap between a's completion and b's start (host only) and the whole backbone call. A dispatch's time
   beyond its back-to-back p50 is waiting: for another context's dispatch in flight and the array reload to ours.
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
import install  # noqa: E402
import resnet18 as R  # noqa: E402
import test_resnet18 as T  # noqa: E402
import yunet_ref  # noqa: E402


def stats(v: list[float]) -> str:
    s = sorted(v)
    q = lambda p: s[min(len(s) - 1, int(len(s) * p))]  # noqa: E731
    return f"min {s[0]:.3f} p50 {q(.5):.3f} p99 {q(.99):.3f} p99.9 {q(.999):.3f} max {s[-1]:.3f} ms (n={len(s)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    a.dir = install.pin(a.dir)   # the version it resolves to, leased: --gc never deletes it under the run
    names = ("backbone_a", "backbone_b", "yunet")
    _, _, s_bytes, w_bytes = R.plan()
    names = tuple(e for e in names if (a.dir / f"{e}.insts").exists())   # an older backbone-only install has no yunet
    sizes = [R.X_BYTES, w_bytes, s_bytes] + ([640 * 360, yunet_ref.OUT_BYTES] if "yunet" in names else [])
    d = T.Xrt(a.dir / "clearvideo.xclbin", {e: a.dir / f"{e}.insts" for e in names}, sizes, T.PRIORITY_NORMAL)
    d.write(1, np.fromfile(a.dir / "backbone.weights", np.uint8))
    ref = T.load_ref(T.TAKES[0])
    d.write(0, R.x_input(ref["rgb224"][0]))
    own = {}
    if "yunet" in names:
        d.write(3, ref["yn_in"][0])
    for e in names:
        for _ in range(20):
            d.run(e)
        v = [d.run(e) for _ in range(300)]
        own[e] = sorted(v)[len(v) // 2]
        print(f"back to back {e:10s}: {stats(v)}", flush=True)

    lat: dict[str, list[float]] = {}
    n = int(30 * a.seconds)
    t0 = time.perf_counter()
    for i in range(n):
        w = t0 + i / 30 - time.perf_counter()
        if w > 0:
            time.sleep(w)
        c0 = time.perf_counter()
        lat.setdefault("backbone_a", []).append(d.run("backbone_a"))
        g0 = time.perf_counter()
        lat.setdefault("backbone_b", []).append(d.run("backbone_b"))
        lat.setdefault("a+b", []).append((time.perf_counter() - c0) * 1e3)
        lat.setdefault("b submit gap", []).append((g0 - c0) * 1e3 - lat["backbone_a"][-1])
        if i % 3 == 0 and "yunet" in names:
            lat.setdefault("yunet", []).append(d.run("yunet"))
    for k, v in lat.items():
        print(f"30 Hz {k:12s}: {stats(v)}")
    # Waiting = a dispatch's time beyond its back-to-back p50; "delayed" = waited more than 0.5 ms.
    for e in names:
        wait = np.array(lat[e]) - own[e]
        slow = wait[wait > 0.5]
        print(f"30 Hz {e:12s} waited > 0.5 ms in {len(slow)}/{len(wait)} dispatches"
              + (f", by p50 {np.median(slow):.3f} p90 {np.percentile(slow, 90):.3f} max {slow.max():.3f} ms"
                 if len(slow) else ""))


if __name__ == "__main__":
    main()
