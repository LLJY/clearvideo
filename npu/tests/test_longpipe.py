#!/usr/bin/env python3
"""Tests of the IRON Longpipe design (`npu/lp_design.py`) against the integer oracle (`npu/longpipe.py`).

    P=~/.cache/clearvideo/venv/bin/python
    $P npu/tests/test_longpipe.py ref                      # the oracle's alpha of every cached frame of every take
    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/tests/test_longpipe.py hw [--take T] [--frames N] [--tensors] [--build DIR] [--split L,..|each]
    python npu/tests/test_longpipe.py hw --dir DIR         # the exported artifacts of DIR/seg instead of a build
    $P npu/tests/test_longpipe.py shim DIR [--take T] [--frames N]   # cvv_seg_* of the shim build of DIR
    python npu/tests/test_longpipe.py profile [--frames N] [--variant nomac|noepi] [--build DIR] [--save F.npz]

`ref` runs in the venv (one process per take); `hw` in the IRON environment (pyxrt). The reference files live in
~/.cache/clearvideo/seg-npu/ref/. `hw` compares the NPU's u8 alpha with the oracle's on every frame (all of a take's
cached frames, or the first N) and exits non-zero on any difference; `--tensors` also compares every layer's output
on the first frame of the first take (they stay in S), stopping at the first that differs. It prints each dispatch's
time (pyxrt, back to back). `--split each` builds one dispatch per layer: the per-layer times that choose SPLIT.
`shim` runs every frame through cvv_seg (bit-exact), a padded row pitch, back-to-back times with the calling thread's
CPU time, and the failure path (CVV_NPU_FAULT=timeout). `profile` (measurement only, a -DLP_PROFILE build that is never
installed) times every op's phases on every core with the core timer and prints the breakdown per layer, per layer kind
and per bucket (see `cmd_profile`).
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
    if a.synthetic:
        q = LP.load_qnet()
        for name, xq in synthetic_inputs():
            nd = int((run(xq) != q.forward(xq)["tail"][0]).sum())
            bad += nd > 0
            print(f"synthetic {name}: {nd} alpha values differ from the oracle (bit-exact: {nd == 0})", flush=True)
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


def synthetic_inputs() -> list[tuple[str, np.ndarray]]:
    """Extreme network inputs u8 [3,320,512] (not from any take): they drive activations far past what a take does, so
    they test the arithmetic beyond the calibration (the epilogue's int32 sums, the clamps)."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:LP.H, 0:LP.W]

    def rgb(a):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(a, np.uint8), (3, LP.H, LP.W)))

    return [("noise", rng.integers(0, 256, (3, LP.H, LP.W), dtype=np.uint8)),
            ("binary noise", (rng.integers(0, 2, (3, LP.H, LP.W)) * 255).astype(np.uint8)),
            ("white", rgb(255)), ("black", rgb(0)),
            ("stripes", rgb(((xx // 3) % 2) * 255)), ("checker", rgb((((xx // 8) + (yy // 8)) % 2) * 255)),
            ("ramp", rgb(xx * 255 // (LP.W - 1)))]


def layer_type(l) -> str:
    """The kind of a plan layer for the profile tables: pw, dw KxK sS, conv3x3 (dense 3x3, incl. the stride-2 stem and
    down1, and the decoder's, whose Concat inputs it reads as segments), resize, head (the alpha conv and its table)."""
    q = l.q
    if l.rs:
        return "resize"
    if l.alpha:
        return "head"
    if l.dw:
        return f"dw{q.k}x{q.k} s{q.stride}"
    return "pw" if q.k == 1 else "conv3x3"


def cmd_profile(a) -> None:
    """Measurement only: the design built with lp.cc's per-op stopwatch laps (lp_design.build(profile=True)), run at
    30 Hz for a.frames frames. Every core laps its core timer at each boundary between a wait on a stream and the
    kernel behind it, so each op's cycles split exactly into: ctrl (the wait for the op's control object, which is
    the inter-op barrier, and its copy), the wait for the first and the other activation objects (a_wait0, a_wait),
    the activation scatter (a_work), the weight waits (w_wait0, w_wait) and the convolution calls (w_work: MAC +
    epilogue), the waits for the output objects (o_wait) and the output copies / resize (o_work); `lap` is what the
    laps themselves cost. Tables: per layer, per layer kind and the buckets. --variant nomac / noepi rebuild without
    the matrix work / without the epilogue (garbage values; timing only) to split w_work. Exits non-zero if the
    plain profile build's alpha differs from the oracle's."""
    import design
    import lp_design as D
    import lp_plan as P
    import test_resnet18 as T

    flags = tuple(f"-DLP_PROF_{v.upper()}" for v in a.variant)
    split = D.profile_split()
    if a.build:
        design.BUILD = a.build
    built = design.compile_parts([D.build(split=split, profile=True, flags=flags)], "longpipe-prof")
    pl = D.plan(split, True)
    names = D.entry_names(len(pl.entries))
    per, one, allb = D.prof_layout(pl)
    d = T.Xrt(built / "final.xclbin", {e: built / f"insts_{e}.bin" for e in names},
              [pl.x_bytes, pl.w_bytes, pl.s_bytes + allb, pl.o_bytes], T.PRIORITY_NORMAL)
    d.write(1, D.weights_blob(split, True))
    xs, want = inputs(TENSOR_TAKE), np.load(alpha_path(TENSOR_TAKE), mmap_mode="r")
    nops, ncore, nf = pl.entry_ops, len(D.COLS) * P.NJ, P.PROF_N
    total_ops = sum(nops(e) for e in range(len(names)))
    recs, wall, bad = [], {e: [] for e in names}, 0
    t0 = time.perf_counter()
    for i in range(a.frames + 5):
        w = t0 + i / 30 - time.perf_counter()
        if w > 0:
            time.sleep(w)
        k = i % len(xs)
        d.write(0, P.x_buffer(pl, xs[k]))
        dt = [d.run(e) for e in names]
        got = d.read(3, pl.o_bytes).reshape(LP.H, LP.W)
        raw = d.read(2, allb, pl.s_bytes).view(np.int32)
        bad += int((got != want[k]).any())
        if i < 5:
            continue
        for e, x in zip(names, dt):
            wall[e].append(x)
        out = np.zeros((ncore, total_ops, nf), np.int64)
        o0 = 0
        for e in range(len(names)):
            reg = raw[e * one // 4:(e + 1) * one // 4].reshape(len(D.COLS), per, P.NJ, P.G_O // 4)
            no, nob = nops(e), pl.prof_objs(e)
            mine = reg[:, :nob].transpose(0, 2, 1, 3).reshape(ncore, nob * P.G_O // 4)[:, :no * nf]
            out[:, o0:o0 + no] = mine.reshape(ncore, no, nf)
            o0 += no
        recs.append(out)
    r = np.stack(recs)                                   # [frame, core, op, field]
    if a.save:
        np.savez(a.save, rec=r, ops=np.array([nops(e) for e in range(len(names))]),
                 wall=np.array([wall[e] for e in names]))
    F = {n: i for i, n in enumerate(P.PROF_FIELDS)}
    rel = lambda x, base: (x - base) % (1 << 32)   # noqa: E731
    tot = rel(r[..., F["T1"]], r[..., F["T0"]])
    ph = {n: r[..., F[n.upper()]] for n in ("c_wait", "c_work", "a_wait0", "a_wait", "a_work", "w_wait0", "w_wait", "w_work",
                                           "o_wait", "o_work")}
    laps = sum(ph[n] for n in ("c_wait", "c_work", "a_wait", "a_work", "w_wait", "w_work", "o_wait", "o_work"))
    ph["lap"] = tot - laps
    ph["a_wait"] = ph["a_wait"] - ph["a_wait0"]          # the other activation waits
    ph["w_wait"] = ph["w_wait"] - ph["w_wait0"]
    cols = ["c_wait", "c_work", "a_wait0", "a_wait", "a_work", "w_wait0", "w_wait", "w_work", "o_wait", "o_work", "lap"]
    med = lambda x: np.median(x, axis=0)           # noqa: E731  (over frames)
    mean_core = {n: med(ph[n].mean(1)) for n in cols}  # [op]: mean over the cores, median over the frames
    tot_mean, tot_max = med(tot.mean(1)), med(tot.max(1))
    # per dispatch: the slowest core's cycles from its first op's start to its last op's end, and the wall time
    o0, spans = 0, []
    for e in range(len(names)):
        no = nops(e)
        spans.append(float(np.median(rel(r[:, :, o0 + no - 1, F["T1"]], r[:, :, o0, F["T0"]]).max(1))))
        o0 += no
    wall_p50 = [pct(wall[e], .5) for e in names]
    cyc = np.array(spans)
    # wall = fixed + cycles / f, least squares over the dispatches
    A = np.stack([np.ones(len(cyc)), cyc], 1)
    fixed, per_cycle = np.linalg.lstsq(A, np.array(wall_p50), rcond=None)[0]
    f_ghz = 1e-6 / per_cycle if per_cycle > 0 else float("nan")
    us = lambda c: c * per_cycle * 1e3                  # noqa: E731  (cycles -> microseconds at the fitted rate)
    print(f"dispatches ({a.frames} frames at 30 Hz, p50): " + "; ".join(
        f"{e} wall {w:.3f} ms, slowest core {c:.0f} cycles" for e, w, c in zip(names, wall_p50, cyc)))
    print(f"wall = {fixed:.3f} ms fixed per dispatch + cycles / {f_ghz:.3f} GHz (least squares over the {len(names)} "
          f"dispatches; the timer rate at this power state)")
    print(f"\n{'layer':10s} {'kind':9s} {'ops':>3} {'cycles':>8} " + " ".join(f"{c:>8}" for c in cols) + "   (cycles per layer, "
          "mean over cores; cycles = the layer's ops, slowest core)")
    lay = []
    o = 0
    for l in pl.layers:
        sl = slice(o, o + l.npass)
        lay.append((l, sl))
        print(f"{l.name:10s} {layer_type(l):9s} {l.npass:3d} {tot_max[sl].sum():8.0f} "
              + " ".join(f"{mean_core[c][sl].sum():8.0f}" for c in cols))
        o += l.npass
    by: dict[str, dict[str, float]] = {}
    for l, sl in lay:
        t = by.setdefault(layer_type(l), {"layers": 0, "ops": 0, "cycles": 0.0, **{c: 0.0 for c in cols}})
        t["layers"] += 1
        t["ops"] += l.npass
        t["cycles"] += tot_mean[sl].sum()
        for c in cols:
            t[c] += mean_core[c][sl].sum()
    grand = sum(t["cycles"] for t in by.values())
    print(f"\nby layer kind (mean over cores; {grand:.0f} cycles = {us(grand) / 1e3:.2f} ms of {sum(wall_p50):.2f} ms wall)")
    print(f"{'kind':9s} {'layers':>6} {'ops':>4} {'ms':>7} {'%':>5} | " + " ".join(f"{c:>8}" for c in cols) + "   (% of the kind's time)")
    for k, t in sorted(by.items(), key=lambda kv: -kv[1]["cycles"]):
        print(f"{k:9s} {t['layers']:6d} {t['ops']:4d} {us(t['cycles']) / 1e3:7.3f} {100 * t['cycles'] / grand:5.1f} | "
              + " ".join(f"{100 * t[c] / t['cycles']:8.1f}" for c in cols))
    print("\nbuckets (ms, mean over cores) and their share of the cores' time:")
    sums = {c: sum(t[c] for t in by.values()) for c in cols}
    buckets = {"barrier + control (ctrl wait + copy)": sums["c_wait"] + sums["c_work"],
               "first data after the barrier (a_wait0 + w_wait0)": sums["a_wait0"] + sums["w_wait0"],
               "DDR streaming waits (a_wait + w_wait + o_wait)": sums["a_wait"] + sums["w_wait"] + sums["o_wait"],
               "activation scatter (a_work)": sums["a_work"],
               "convolution calls (w_work: MAC + epilogue)": sums["w_work"],
               "output copy / resize (o_work)": sums["o_work"], "laps (measurement)": sums["lap"]}
    for k, v in buckets.items():
        print(f"  {k:52s} {us(v) / 1e3:7.3f} ms {100 * v / grand:5.1f} %")
    print(f"  {f'fixed per dispatch (wall - core span), x{len(names)}':52s} {fixed * len(names):7.3f} ms")
    print(f"frames differing from the oracle: {bad} of {a.frames + 5}" + (" (a variant: values are garbage)" if flags else ""))
    sys.exit(0 if flags else (1 if bad else 0))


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
    p.add_argument("--synthetic", action="store_true", help="also run extreme synthetic inputs (noise, stripes, ...)")
    p = sub.add_parser("shim")
    p.add_argument("dir", type=Path, help="the install or a staged version directory")
    p.add_argument("--take", action="append", choices=LP.TAKES)
    p.add_argument("--frames", type=int, default=0, help="the first N frames of each take (default: all)")
    p = sub.add_parser("profile")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--variant", action="append", default=[], choices=("nomac", "noepi"))
    p.add_argument("--build", type=Path, help="IRON build directory (default: npu/design.py's)")
    p.add_argument("--save", type=Path, help="the raw records ([frame, core, op, field]) into this .npz")
    a = ap.parse_args()
    {"ref": cmd_ref, "hw": cmd_hw, "shim": cmd_shim, "profile": cmd_profile}[a.cmd](a)


if __name__ == "__main__":
    main()
