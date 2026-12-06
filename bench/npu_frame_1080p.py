#!/usr/bin/env python3
"""Per-frame cost of streaming a full 1080p RGBA frame through a fused
5-kernel line pipeline on the XDNA2 NPU (IRON vision/edge_detect, one column).

Run inside ~/.cache/clearvoice/npu/iron_env.sh. Answers: what does one
frame-sized NPU pass cost in wall time and host CPU at 30 fps cadence, and how
much of it is the host sync of 2 x 8.3 MB?

--lines N makes the frame N rows tall (8640 = 8 frames, a ~8 ms dispatch that
stands in for a CNN); --load S just runs that at 30 fps for S seconds, to
measure what a video workload does to ClearVoice's 10 ms audio dispatch.
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np

EXAMPLE = Path.home() / ".cache/clearvoice/npu/mlir-aie/programming_examples/vision/edge_detect"
sys.path.insert(0, str(EXAMPLE))

import aie.iron as iron  # noqa: E402
from aie.iron.device import from_name  # noqa: E402
from aie.utils.hostruntime import set_current_device  # noqa: E402
from edge_detect import _edge_detect_ref, edge_detect  # noqa: E402

W, N = 1920, 90


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def stats(ms):
    a = np.array(ms)
    return f"p50 {np.median(a):.2f} ms  p95 {np.percentile(a, 95):.2f} ms  max {a.max():.2f} ms"


def check(in_t, b_t, out_t, frame, h, label):
    in_t.numpy()[:] = frame.view(np.int8)
    in_t._sync_to_device()
    edge_detect(in_t, b_t, out_t, width=W, height=h)
    out_t._sync_from_device()
    got = out_t.numpy().view(np.uint8)
    err = np.abs(got.astype(np.int32) - _edge_detect_ref(frame, h, W).astype(np.int32)).sum() / (W * h)
    print(f"{label}: L1 error per pixel vs numpy reference {err:.4f} (example tolerance 2.0)")


def frame_loop(in_t, b_t, out_t, h, n, period, sync):
    """n frames; returns (latencies ms, sync ms, cpu s, wall s)."""
    ms, sy, c0, w0 = [], [], cpu_s(), time.perf_counter()
    nxt = time.perf_counter()
    for _ in range(n):
        t = time.perf_counter()
        if sync:
            in_t._sync_to_device()
        s = time.perf_counter()
        edge_detect(in_t, b_t, out_t, width=W, height=h)
        e = time.perf_counter()
        if sync:
            out_t._sync_from_device()
        end = time.perf_counter()
        ms.append((end - t) * 1e3)
        sy.append(((s - t) + (end - e)) * 1e3)
        nxt += period
        time.sleep(max(0.0, nxt - time.perf_counter()))
    return ms, sy, cpu_s() - c0, time.perf_counter() - w0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines", type=int, default=1080)
    p.add_argument("--load", type=float, default=0.0, metavar="SECONDS")
    a = p.parse_args()
    h = a.lines

    set_current_device(from_name("npu2"))
    size = W * h * 4
    rng = np.random.default_rng(0)
    in_t = iron.zeros(size, dtype=np.int8, device="npu")
    b_t = iron.zeros(16 * 16, dtype=np.int32, device="npu")
    out_t = iron.zeros(size, dtype=np.int8, device="npu")

    t0 = time.perf_counter()
    check(in_t, b_t, out_t, rng.integers(0, 256, size=size, dtype=np.uint8), h, "first call")
    print(f"first call incl. JIT compile + load: {time.perf_counter() - t0:.1f} s")

    if a.load:
        n = int(a.load * 30)
        ms, sy, cpu, wall = frame_loop(in_t, b_t, out_t, h, n, 1 / 30, True)
        print(f"load {W}x{h} @30fps for {wall:.0f} s: {stats(ms)}  host CPU {cpu / wall * 100:.1f}% of one core")
        return

    # A camera loop writes a new frame and reads the result every time, so force
    # both cache syncs (the runtime would skip them for an untouched host buffer).
    for label, period, sync in (("dispatch only", 0.0, False), ("back-to-back", 0.0, True),
                                ("30 fps cadence", 1 / 30, True)):
        ms, sy, cpu, wall = frame_loop(in_t, b_t, out_t, h, N, period, sync)
        print(f"{label:15s} {stats(ms)}  of which sync p50 {np.median(sy):.2f} ms  "
              f"host CPU {cpu / N * 1e3:.2f} ms/frame ({cpu / wall * 100:.1f}% of one core)")

    # The timed calls must really run on new data, not hit a cached result.
    check(in_t, b_t, out_t, rng.integers(0, 256, size=size, dtype=np.uint8), h, "fresh frame")


if __name__ == "__main__":
    main()
