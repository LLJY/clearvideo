#!/usr/bin/env python3
"""Tests of the IRON Longpipe design (`npu/lp_design.py`) against the integer oracle (`npu/longpipe.py`).

    P=~/.cache/clearvideo/venv/bin/python
    $P npu/tests/test_longpipe.py ref                      # the oracle's alpha of every cached frame of every take
    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/tests/test_longpipe.py hw [--take T] [--frames N] [--tensors] [--build DIR] [--split L,..|each]
    python npu/tests/test_longpipe.py hw --dir DIR         # the exported artifacts of DIR/seg instead of a build
    $P npu/tests/test_longpipe.py shim DIR [--take T] [--frames N]   # cvv_seg_* of the shim build of DIR

`ref` runs in the venv (one process per take); `hw` in the IRON environment (pyxrt). The reference files live in
~/.cache/clearvideo/seg-npu/ref/. `hw` compares the NPU's u8 alpha with the oracle's on every frame (all of a take's
cached frames, or the first N) and exits non-zero on any difference; `--tensors` also compares every layer's output
on the first frame of the first take (they stay in S), stopping at the first that differs. It prints each dispatch's
time (pyxrt, back to back). `--split each` builds one dispatch per layer: the per-layer times that choose SPLIT.
`shim` runs every frame through cvv_seg (bit-exact), a padded row pitch, back-to-back times with the calling thread's
CPU time, and the failure path (CVV_NPU_FAULT=timeout).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import longpipe as LP  # noqa: E402

REF = LP.OUT / "ref"
TENSOR_TAKE, TENSOR_FRAME = LP.TAKES[0], 0


def alpha_path(take: str) -> Path:
    return REF / f"alpha_{take}.npy"


def inputs(take: str) -> np.ndarray:
    """The network inputs u8 [n][3][320][512] of every cached frame of a take, as `ref` stored them (the IRON
    environment has no OpenCV for the INTER_AREA downscale)."""
    return np.load(REF / f"x_{take}.npy", mmap_mode="r")


def _ref_frames(take: str, idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The inputs and the oracle's alphas of frames idx of a take (and, for the tensor frame, every tensor into
    tensors.npz)."""
    q = LP.load_qnet()
    xs = np.zeros((len(idx), 3, LP.H, LP.W), np.uint8)
    out = np.zeros((len(idx), LP.H, LP.W), np.uint8)
    first = LP.available(take)[TENSOR_FRAME] if take == TENSOR_TAKE else None
    for k, i in enumerate(idx):
        xs[k] = LP.to_input_u8(LP.load_pre(take, i))
        t = q.forward(xs[k])
        out[k] = t["tail"][0]
        if i == first:
            np.savez(REF / "tensors.npz", **{n: v for n, v in t.items() if n != "x"})
    return xs, out


def cmd_ref(a) -> None:
    REF.mkdir(parents=True, exist_ok=True)
    chunk = 40
    with ProcessPoolExecutor(a.jobs) as ex:
        jobs = {take: [ex.submit(_ref_frames, take, idx[k:k + chunk]) for k in range(0, len(idx), chunk)]
                for take in a.take or LP.TAKES for idx in [LP.available(take)]}
        for take, fs in jobs.items():
            res = [f.result() for f in fs]
            np.save(REF / f"x_{take}.npy", np.concatenate([r[0] for r in res]))
            np.save(alpha_path(take), np.concatenate([r[1] for r in res]))
            print(f"{take}: {sum(len(r[1]) for r in res)} frames", flush=True)


def split_arg(s: str | None, names: list[str]) -> tuple[str, ...] | None:
    if s is None:
        return None
    return tuple(names[1:]) if s == "each" else tuple(x for x in s.split(",") if x)


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(len(s) * p))]


def cmd_hw(a) -> None:
    import design
    import lp_design as D
    import lp_plan as P
    import test_resnet18 as T

    if a.dir:
        import install

        src = install.pin(a.dir) / "seg"
        n = sum(1 for _ in src.glob("seg_*.insts"))
        names = D.entry_names(n)
        split = D.SPLIT
        xclbin, insts = src / "longpipe.xclbin", {e: src / f"{e}.insts" for e in names}
        weights = np.fromfile(src / "longpipe.weights", np.uint8)
    else:
        names_all = [l.name for l in D.plan().layers]
        split = split_arg(a.split, names_all) or D.SPLIT
        if a.build:
            design.BUILD = a.build
        t0 = time.time()
        built = design.compile_parts([D.build(split=split)], "longpipe")
        print(f"build {built} ({time.time() - t0:.0f} s)", flush=True)
        names = D.entry_names(len(split) + 1)
        xclbin, insts = built / "final.xclbin", {e: built / f"insts_{e}.bin" for e in names}
        weights = D.weights_blob(split)
    pl = D.plan(split)
    assert weights.size == pl.w_bytes
    d = T.Xrt(xclbin, insts, [pl.x_bytes, pl.w_bytes, pl.s_bytes, pl.o_bytes], T.PRIORITY_NORMAL)
    d.write(1, weights)
    lat: dict[str, list[float]] = {e: [] for e in names}

    def run(xq: np.ndarray) -> np.ndarray:
        d.write(0, P.x_buffer(pl, xq))
        for e in names:
            lat[e].append(d.run(e, a.timeout))
        return d.read(3, pl.o_bytes).reshape(LP.H, LP.W)

    bad = 0
    if a.tensors:
        ref = np.load(REF / "tensors.npz")
        xq = inputs(TENSOR_TAKE)[TENSOR_FRAME]
        alpha = run(xq)
        s = d.read(2, pl.s_bytes)
        for l in pl.layers:
            want = ref["tail"][0] if l.alpha else ref[l.name]
            got = alpha if l.alpha else P.get_tensor(s, l.out)
            nd = int((want != got).sum())
            print(f"  {l.name:10s} {'ok' if nd == 0 else f'{nd} of {want.size} differ'}", flush=True)
            if nd:
                idx = np.argwhere(want != got)[:6]
                print("   first (index, oracle, npu):", [(tuple(int(v) for v in i), int(want[tuple(i)]), int(got[tuple(i)]))
                                                       for i in idx])
                np.save(LP.OUT / "npu_s.npy", s)
                sys.exit(1)
    for take in a.take or LP.TAKES:
        want = np.load(alpha_path(take), mmap_mode="r")
        xs = inputs(take)
        n = min(a.frames or len(xs), len(xs))
        nd = 0
        for k in range(n):
            got = run(xs[k])
            nd += int((got != want[k]).any())
        bad += nd
        print(f"{take}: {n} frames, {nd} differ from the oracle (bit-exact: {nd == 0})", flush=True)
    for e in names:
        v = lat[e]
        print(f"{e}: x{len(v)} p50 {pct(v, .5):.3f} p99 {pct(v, .99):.3f} max {max(v):.3f} ms")
    if a.repeat:
        xq = inputs(TENSOR_TAKE)[0]
        for v in lat.values():
            v.clear()
        for _ in range(a.repeat):
            run(xq)
        total = [sum(x) for x in zip(*lat.values())]
        for e in names:
            v = lat[e]
            a_ = pl.entries[names.index(e)]
            print(f"back to back {e} ({pl.layers[a_[0]].name}..{pl.layers[a_[1] - 1].name}): p50 {pct(v, .5):.3f} "
                  f"p99 {pct(v, .99):.3f} max {max(v):.3f} ms")
        print(f"back to back, all dispatches: p50 {pct(total, .5):.3f} p99 {pct(total, .99):.3f} ms")
    sys.exit(1 if bad else 0)


def rgbx(xq: np.ndarray) -> np.ndarray:
    """The shim's input from the network input u8 [3,320,512]: [320][512][R,G,B,X] (X = 0xA5, ignored)."""
    x = np.full((LP.H, LP.W, 4), 0xA5, np.uint8)
    x[..., :3] = np.asarray(xq, np.uint8).transpose(1, 2, 0)
    return x


def cadence_frames(n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """RGBX inputs [n][320][512][4] and the oracle's alphas of the first n frames of the first take (cadence tests)."""
    return np.stack([rgbx(x) for x in inputs(TENSOR_TAKE)[:n]]), np.load(alpha_path(TENSOR_TAKE))[:n]


class SegShim:
    """cvv_seg_* of a shim build (libcv_video_npu.so of an install or staged version directory)."""

    def __init__(self, d: Path, lib=None):
        import ctypes

        import install
        import test_resnet18 as T

        self.lib = lib = lib or T.load_shim(d)
        lib.cvv_seg_open.restype = ctypes.c_void_p
        lib.cvv_seg_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.cvv_seg.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.cvv_seg_error.argtypes = [ctypes.c_void_p]
        lib.cvv_seg_error.restype = ctypes.c_char_p
        lib.cvv_seg_close.argtypes = [ctypes.c_void_p]
        err = ctypes.create_string_buffer(512)
        self.h = lib.cvv_seg_open(str(install.pin(d)).encode(), err, len(err))
        if not self.h:
            raise RuntimeError(err.value.decode())
        self.alpha = np.zeros((LP.H, LP.W), np.uint8)

    def seg(self, x: np.ndarray, pitch: int = 4 * LP.W) -> tuple[np.ndarray, float, float]:
        """(alpha, wall ms, CPU ms of the calling thread) of one cvv_seg call on RGBX rows x."""
        x = np.ascontiguousarray(x, np.uint8)
        t0, c0 = time.perf_counter(), time.thread_time()
        rc = self.lib.cvv_seg(self.h, x.ctypes.data, pitch, self.alpha.ctypes.data)
        dt, dc = (time.perf_counter() - t0) * 1e3, (time.thread_time() - c0) * 1e3
        if rc != 0:
            raise RuntimeError(f"cvv_seg returned {rc}: {self.lib.cvv_seg_error(self.h).decode()}")
        return self.alpha.copy(), dt, dc

    def close(self) -> None:
        self.lib.cvv_seg_close(self.h)


def cmd_shim(a) -> None:
    """Every frame through cvv_seg of a shim build (bit-exact against the oracle), a padded row pitch, back-to-back
    times, the failure path (CVV_NPU_FAULT=timeout: the call fails, the handle stays poisoned, a fresh handle works),
    and blur off: the resident backbone's time with no segmentation handle open, while one runs, and after it is
    closed."""
    import os

    shim = SegShim(a.dir)
    bad = 0
    for take in a.take or LP.TAKES:
        want = np.load(alpha_path(take), mmap_mode="r")
        xs = inputs(take)
        n = min(a.frames or len(xs), len(xs))
        nd = sum(int((shim.seg(rgbx(xs[k]))[0] != want[k]).any()) for k in range(n))
        bad += nd
        print(f"{take}: {n} frames, {nd} differ from the oracle (bit-exact: {nd == 0})", flush=True)
    want = np.load(alpha_path(TENSOR_TAKE), mmap_mode="r")
    x0 = rgbx(inputs(TENSOR_TAKE)[0])
    padded = np.zeros((LP.H, 4 * LP.W + 256), np.uint8)
    padded[:, :4 * LP.W] = x0.reshape(LP.H, -1)
    ok = bool((shim.seg(padded, padded.shape[1])[0] == want[0]).all())
    print(f"row pitch {padded.shape[1]}: bit-exact {ok}")
    bad += not ok
    lat, cpu = [], []
    for _ in range(200):
        _, dt, dc = shim.seg(x0)
        lat.append(dt)
        cpu.append(dc)
    print(f"back to back x200: wall p50 {pct(lat, .5):.3f} p99 {pct(lat, .99):.3f} max {max(lat):.3f} ms, "
          f"calling thread CPU p50 {pct(cpu, .5):.3f} ms")
    t0 = time.perf_counter()
    shim.close()
    t1 = time.perf_counter()
    shim = SegShim(a.dir, shim.lib)
    t2 = time.perf_counter()
    _, first, _ = shim.seg(x0)
    shim.close()
    print(f"cvv_seg_close {(t1 - t0) * 1e3:.1f} ms, cvv_seg_open {(t2 - t1) * 1e3:.1f} ms, first cvv_seg after open "
          f"{first:.1f} ms")
    os.environ["CVV_NPU_FAULT"] = "timeout"
    f = SegShim(a.dir, shim.lib)
    del os.environ["CVV_NPU_FAULT"]
    try:
        f.seg(x0)
        ok = False
    except RuntimeError as e:
        print(f"CVV_NPU_FAULT=timeout: {e}")
        ok = "did not complete" in str(e) and "the run stopped" in str(e)
    try:
        f.seg(x0)
        ok = False
    except RuntimeError:
        pass
    f.close()
    f = SegShim(a.dir, shim.lib)
    ok &= bool((f.seg(x0)[0] == want[0]).all())
    f.close()
    print(f"failure path (fails as a timeout, stays poisoned, a fresh handle is bit-exact): {'ok' if ok else 'FAIL'}")
    bad += not ok
    import test_resnet18 as T

    x224 = T.load_ref(T.TAKES[0])["rgb224"]
    rn = T.Shim(a.dir, shim.lib)

    def backbone(n: int, seg: SegShim | None = None) -> float:
        t = []
        for i in range(n):
            t.append(rn.backbone(x224[i % len(x224)])[1])
            if seg:
                seg.seg(x0)
        return pct(t, .5)

    before = backbone(300)
    f = SegShim(a.dir, shim.lib)
    during = backbone(100, f)
    f.close()
    after = backbone(300)
    print(f"cvv_backbone p50, back to back: no segmentation handle open {before:.3f} ms, alternating with cvv_seg "
          f"{during:.3f} ms, after cvv_seg_close {after:.3f} ms")
    rn.close()
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ref")
    p.add_argument("--take", action="append", choices=LP.TAKES)
    p.add_argument("--jobs", type=int, default=6)
    p = sub.add_parser("hw")
    p.add_argument("--take", action="append", choices=LP.TAKES)
    p.add_argument("--frames", type=int, default=0, help="the first N frames of each take (default: all)")
    p.add_argument("--tensors", action="store_true", help="first compare every layer's output on one frame")
    p.add_argument("--build", type=Path, help="IRON build directory (default: npu/design.py's)")
    p.add_argument("--split", help="the dispatches' first layers, comma separated, or 'each' (default lp_design.SPLIT)")
    p.add_argument("--dir", type=Path, help="test the artifacts of an install or staged version directory instead")
    p.add_argument("--repeat", type=int, default=0, help="then time N back-to-back frames")
    p.add_argument("--timeout", type=int, default=100, help="ms per dispatch")
    p = sub.add_parser("shim")
    p.add_argument("dir", type=Path, help="the install or a staged version directory")
    p.add_argument("--take", action="append", choices=LP.TAKES)
    p.add_argument("--frames", type=int, default=0, help="the first N frames of each take (default: all)")
    a = ap.parse_args()
    {"ref": cmd_ref, "hw": cmd_hw, "shim": cmd_shim}[a.cmd](a)


if __name__ == "__main__":
    main()
