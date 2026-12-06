#!/usr/bin/env python3
"""CPU floor for the per-frame models: YuNet face detection and Robust Video
Matting (MobileNetV3) with ONNX Runtime on the CPU, at a 30 fps cadence.
This is what the NPU has to beat on CPU time and what runs if it is absent.

Models (~15 MB) go in ~/.cache/clearvideo/models; bench/setup.sh fetches them.
"""
import resource
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

M = Path.home() / ".cache/clearvideo/models"
N = 60


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def bench(name, sess, feeds_fn, threads, recurrent=None):
    feeds = feeds_fn()
    for _ in range(5):
        out = sess.run(None, feeds)
    lat, c0, w0, nxt = [], cpu_s(), time.perf_counter(), time.perf_counter()
    for _ in range(N):
        t = time.perf_counter()
        out = sess.run(None, feeds)
        lat.append((time.perf_counter() - t) * 1e3)
        if recurrent:
            recurrent(feeds, out)
        nxt += 1 / 30
        time.sleep(max(0.0, nxt - time.perf_counter()))
    cpu = cpu_s() - c0
    wall = time.perf_counter() - w0
    a = np.array(lat)
    print(f"{name:42s} threads={threads}  p50 {np.median(a):6.2f} ms  p95 {np.percentile(a, 95):6.2f} ms  "
          f"CPU {cpu / N * 1e3:6.2f} ms/frame = {cpu / wall * 100:5.1f}% of one core")


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # spin-wait inflates CPU time
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def main():
    threads = [int(a) for a in sys.argv[1:]] or [1, 4]
    rng = np.random.default_rng(0)
    for t in threads:
        s = session(M / "yunet.onnx", t)
        inp = s.get_inputs()[0]
        shape = inp.shape  # the opencv_zoo 2023mar export is fixed at 1x3x640x640
        x = rng.random(shape, dtype=np.float32) * 255
        bench(f"YuNet face det {shape[3]}x{shape[2]}", s, lambda: {inp.name: x}, t)

        s = session(M / "rvm_mobilenetv3_fp32.onnx", t)
        for (w, h), ratio in (((1920, 1080), 0.25), ((1280, 720), 0.375), ((640, 360), 1.0)):
            src = rng.random((1, 3, h, w), dtype=np.float32)

            def feeds(src=src, ratio=ratio):
                z = np.zeros((1, 1, 1, 1), np.float32)
                return {"src": src, "r1i": z, "r2i": z, "r3i": z, "r4i": z,
                        "downsample_ratio": np.array([ratio], np.float32)}

            def carry(f, out):  # recurrent state feeds back, as in live use
                f["r1i"], f["r2i"], f["r3i"], f["r4i"] = out[2:6]

            bench(f"RVM matting {w}x{h} (internal {int(w * ratio)}x{int(h * ratio)})", s, feeds, t, carry)


if __name__ == "__main__":
    main()
