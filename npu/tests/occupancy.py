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


def hands_occupancy(directory: Path, seconds: float, switch_samples: int = 0, elapsed_only: bool = False) -> None:
    import hands as H
    import hands_design as HD
    import lp_plan as P
    from test_hands_hw import Hands

    pl = HD.plan()
    src = directory / 'hands'
    d = T.Xrt(src / 'hands.xclbin', {e: src / f'{e}.insts' for e in HD.ENTRIES},
              [pl.x_bytes, pl.w_bytes, pl.s_bytes, pl.o_bytes], T.PRIORITY_NORMAL)
    d.write(1, np.fromfile(src / 'hands.weights', np.uint8))
    fixture = H.CACHE / 'hands-npu' / 'rust-ref'
    palm = np.fromfile(fixture / 'palm-input.bin', np.uint8).reshape(192, 192, 3)
    hand = np.fromfile(fixture / 'landmark-input.bin', np.uint8).reshape(224, 224, 3)
    palm_ref = [np.fromfile(fixture / f'palm-{i}.bin', np.int16).reshape(shape)
                for i, shape in enumerate(((1, 2016, 18), (1, 2016, 1)))]
    hand_ref = [np.fromfile(fixture / f'landmark-{i}.bin', np.float32).reshape(1, n)
                for i, n in enumerate((63, 1, 1, 63))]
    resident = T.Shim(directory)
    resident_ref = T.load_ref(T.TAKES[0])['rgb224'][0]
    baseline = [resident.backbone(resident_ref)[1] for _ in range(10)]
    lat = {name: [] for name in HD.ENTRIES}
    reload = []
    scratch = np.zeros(pl.s_bytes, np.uint8)
    d.write(2, scratch)

    def model(image, network):
        index = 0 if network == 'palm' else 4
        x = np.zeros(pl.x_bytes, np.uint8)
        size = image.shape[0]
        x[:P.X_H * P.X_ROW].reshape(P.X_H, P.X_W, 4)[:size, :size, :3] = image
        d.write(0, x)
        for i in range(4):
            if network == 'palm' and i in (2, 3):
                _, src_t, dst_t = pl.palm.host[i-2]
                shape = pl.palm.q.graph.shapes[src_t.name]
                v = P.get_tensor(scratch, src_t)[:shape[1], :shape[2], :shape[3]]
                z = H.resize2_q(v).astype(np.int16)
                dst = np.zeros((dst_t.c, dst_t.h, dst_t.w), np.int16)
                dst[:, :z.shape[1], :z.shape[2]] = z
                P.put_tensor(scratch, dst_t, dst)
                d.write(2, scratch)
            name = HD.ENTRIES[index+i]
            dt = d.run(name)
            lat[name].append(dt)
            if dt > 5 and not elapsed_only:
                raise RuntimeError(f'{name} dispatch exceeded 5 ms: {dt:.3f}')
            if network == 'palm' and i in (1, 2):
                scratch[:] = d.read(2, pl.s_bytes)

    if switch_samples:
        # Seed valid persistent DDR tensors once; every measured entry is preceded by a resident dispatch.
        # The resident owns a different hardware context, forcing the following hands dispatch to reload.
        model(palm, 'palm')
        model(hand, 'landmark')
        lat = {name: [] for name in HD.ENTRIES}
        warm = {name: [] for name in HD.ENTRIES}
        reload = []
        t0 = time.perf_counter()
        try:
            for i in range(10 + switch_samples):
                for name in HD.ENTRIES:
                    delay = t0 + (i * len(HD.ENTRIES) + HD.ENTRIES.index(name)) / 15 - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    reload_ms = resident.backbone(resident_ref)[1]
                    dt = d.run(name)
                    (warm if i < 10 else lat)[name].append(dt)
                    if i >= 10:
                        reload.append(reload_ms)
        finally:
            resident.close()
        for name in HD.ENTRIES:
            print(f'forced reload {name}: {stats(lat[name])}', flush=True)
            print(f'warm-up {name}: {stats(warm[name])}', flush=True)
        print(f'resident before hands (whole backbone): {stats(reload)}', flush=True)
        failed = [name for name in HD.ENTRIES if max(lat[name]) > 5]
        print(f'entries exceeding 5 ms: {failed}', flush=True)
        if failed and not elapsed_only:
            sys.exit(1)
        return

    # Whole-call checks use the same resident order and independently check output after every context switch.
    shim = Hands(directory)
    t0 = time.perf_counter()
    try:
        for i in range(max(1, int(seconds * 15))):
            delay = t0 + i / 15 - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            model(palm, 'palm')
            model(hand, 'landmark')
            model(hand, 'landmark')
            reload.append(resident.backbone(resident_ref)[1])
            got = shim.palm(palm)
            if any(not np.array_equal(a, b) for a, b in zip(got, palm_ref)):
                raise AssertionError('palm mismatch after context switch')
            got = shim.landmark(hand)
            if any(not np.array_equal(a, b) for a, b in zip(got, hand_ref)):
                raise AssertionError('landmark mismatch after context switch')
    finally:
        shim.close()
        resident.close()
    for name, v in lat.items():
        print(f'hands {name}: {stats(v)}')
    print(f'resident reload whole backbone: {stats(reload)}')
    print(f'resident warm whole backbone (includes initial warm-up): {stats(baseline)}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--hands", action="store_true", help="measure hand entries at 15 Hz with resident reloads")
    ap.add_argument("--switch-samples", type=int, default=0, help="force a resident reload before each hands entry")
    ap.add_argument("--elapsed-only", action="store_true", help="report queue-inclusive elapsed times without a 5 ms gate")
    a = ap.parse_args()
    a.dir = install.pin(a.dir)   # the version it resolves to, leased: --gc never deletes it under the run
    if a.hands:
        hands_occupancy(a.dir, a.seconds, a.switch_samples, a.elapsed_only)
        return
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
