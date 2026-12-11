#!/usr/bin/env python3
"""Tests of the IRON ResNet-18 backbone and the resident design against the integer oracle.

    P=~/.cache/clearvideo/venv/bin/python
    $P npu/tests/test_resnet18.py ref                 # oracle pooled sums of every sequence frame (+ one frame's tensors)
    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/tests/test_resnet18.py hw [--take T] [--frames N] [--tensors]   # the design through pyxrt
    $P npu/tests/test_resnet18.py shim DIR [--cadence S] [--idle S]            # the installed shim through ctypes
    $P npu/tests/test_resnet18.py parity              # SVDLUT with the NPU features vs fp32, >= 40 dB per frame
    $P npu/tests/test_resnet18.py cadence DIR --via shim [--yunet] [--yunet-every N] [--seg [--seg-first] | --seg-every N]   # 30 Hz through the shim of DIR
    python npu/tests/test_resnet18.py cadence DIR --via xrt [--priority default] [--yunet] [--yunet-every N] [--seg [--seg-first] | --seg-every N]   # per-entry times
    $P npu/tests/test_resnet18.py fault DIR           # the shim's dispatch-failure path (CVV_NPU_FAULT)

`ref` runs in the venv (torch makes the oracle fast); `hw` and `cadence --via xrt` in the IRON environment (pyxrt);
the files in between live in ~/.cache/clearvideo/b3npu/. `hw` and `shim` compare the NPU's pooled int32 sums with
the oracle's, all 512 of every frame, and exit non-zero on any difference; `--tensors` also compares every layer's
output for the first frame (they stay in S), and any difference fails the run. `cadence --yunet` adds YuNet at
10 Hz beside the backbone's 30 Hz, as the engine did, `--yunet-every N` on every Nth backbone frame instead (N = 2:
the engine's 15 Hz, N = 1: every frame), its heads checked against the oracle too (--via xrt: the
resident design's build in the IRON cache; --via shim: the shim of DIR). `cadence --seg` adds the segmentation
network (DIR/seg, its own hardware context) on every frame, `--seg-every 2` on every second frame, the YuNet frames
with `--yunet-every 2` (the engine's 15 Hz), its alpha checked against the oracle (`test_longpipe.py ref` first).
The dispatch order per frame is the engine's: YuNet, backbone, segmentation; but on a frame after one that
segmented the backbone comes first and YuNet after it, so the dispatch that pays the resident design's reload is
always the backbone. That dispatch is timed apart, as "(after seg)". `--seg --seg-first` is the order of the
engine's `segmentation_timing = "current"` at 30 Hz instead: YuNet, segmentation, backbone.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import hw  # noqa: E402
import install  # noqa: E402
import oracle as O  # noqa: E402

OUT = Path.home() / ".cache/clearvideo/b3npu"
TAKES = O.TAKES


def ref_path(take: str) -> Path:
    return OUT / f"ref_{take}.npz"


YN_FRAMES = 30   # YuNet reference frames (the first take's evaluation clip)


def cmd_ref(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = O.load_qnet("resnet18")
    for take in a.take or TAKES:
        inp = O.load_inputs(take, O.EVAL_CONFIG)
        rgb = inp["rgb224"]
        sums = np.stack([q.forward(x.transpose(2, 0, 1))["avgpool"].reshape(512) for x in rgb])
        tensors = {k: v for k, v in q.forward(rgb[0].transpose(2, 0, 1)).items() if k not in ("x", "avgpool")}
        extra = {}
        if take == TAKES[0]:  # the oracle's YuNet head tensors (int16 [6, g, g] per stride) for the coexistence check
            yq = O.load_qnet("yunet640x640")
            gray = np.stack([O.stretch_u8(g) for g in inp["gray_small"][:YN_FRAMES]])
            heads = {s: [] for s in (8, 16, 32)}
            for g in gray:
                xx = np.zeros((1, 640, 640), np.int64)
                xx[0, :360] = g
                t = yq.forward(xx)
                for s in heads:
                    heads[s].append(t[f"head{s}.dw"].astype(np.int16))
            extra = {"yn_in": gray, **{f"yn{s}": np.stack(v) for s, v in heads.items()}}
        np.savez(ref_path(take), rgb224=rgb, sums=sums, **extra, **{f"t/{k}": v for k, v in tensors.items()})
        print(f"{take}: {len(rgb)} frames")


def load_ref(take: str) -> dict:
    z = np.load(ref_path(take))
    return {k: z[k] for k in z.files}


PRIORITY_NORMAL = 0x200


class Xrt:
    """One hardware context on an xclbin, its argument BOs, and one pre-built run per entry (pyxrt)."""

    def __init__(self, xclbin: Path, insts: dict[str, Path], sizes: list[int], priority: int | None = None):
        import pyxrt

        self.pyxrt = pyxrt
        self.device = pyxrt.device(0)
        xb = pyxrt.xclbin(str(xclbin))
        self.device.register_xclbin(xb)
        self.ctx = (pyxrt.hw_context(self.device, xb.get_uuid(), {"priority": priority}) if priority
                    else pyxrt.hw_context(self.device, xb.get_uuid()))
        self.kernel = pyxrt.kernel(self.ctx, xb.get_kernels()[0].get_name())
        self.bos = [pyxrt.bo(self.device, n, pyxrt.bo.host_only, self.kernel.group_id(3 + i)) for i, n in enumerate(sizes)]
        self.runs, self.insts = {}, []
        for name, path in insts.items():
            words = np.fromfile(path, np.uint32)
            ib = pyxrt.bo(self.device, words.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
            ib.write(words.tobytes(), 0)
            ib.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
            r = pyxrt.run(self.kernel)
            r.set_arg(0, 3)
            r.set_arg(1, ib)
            r.set_arg(2, words.size)
            for i, bo in enumerate(self.bos):
                r.set_arg(3 + i, bo)
            self.runs[name] = r
            self.insts.append(ib)

    def write(self, i: int, data: np.ndarray) -> None:
        raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        self.bos[i].write(raw.tobytes(), 0)
        self.bos[i].sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, raw.size, 0)

    def read(self, i: int, nbytes: int, offset: int = 0) -> np.ndarray:
        self.bos[i].sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, nbytes, offset)
        return np.frombuffer(self.bos[i].read(nbytes, offset), np.uint8).copy()

    def run(self, name: str, timeout_ms: int = 100) -> float:
        """One dispatch of entry `name`; wall ms (hw.dispatch: any failure after submission raises only once the run
        has stopped, and the process ends if it never does). Drop this Xrt after a failure."""
        return hw.dispatch(self.runs[name], self.pyxrt.ert_cmd_state, timeout_ms, name)


def backbone_xrt(xclbin: Path, insts_dir: Path, pattern: str, extra: list[int] = (), priority=None):
    """An Xrt on a backbone build: entries backbone_a, backbone_b (pattern formats the insts file name)."""
    import resnet18 as R

    _, _, s_bytes, w_bytes = R.plan()
    names = ("backbone_a", "backbone_b")
    return Xrt(xclbin, {e: insts_dir / pattern.format(e) for e in names}, [R.X_BYTES, w_bytes, s_bytes, *extra], priority)


def cmd_hw(a) -> None:
    import design
    import resnet18 as R

    built = design.compile_parts([R.build()], "backbone")
    d = backbone_xrt(built / "final.xclbin", built, "insts_{}.bin")
    d.write(1, R.weights_blob())
    feat_off = R.plan()[1]["feat"].off
    bad_frames = bad_tensors = 0
    for take in a.take or TAKES:
        ref = load_ref(take)
        n = min(a.frames or len(ref["sums"]), len(ref["sums"]))
        got = np.zeros((n, 512), np.int64)
        for i in range(n):
            d.write(0, R.x_input(ref["rgb224"][i]))
            d.run("backbone_a")
            d.run("backbone_b")
            if a.tensors and i == 0:
                s = d.read(2, d.bos[2].size())
                for name in [L.name for L in R.plan()[0] if not L.avg]:
                    want, have = ref[f"t/{name}"], R.tensor_from_s(s, name).astype(np.int64)
                    nd = int((want != have).sum())
                    bad_tensors += nd
                    print(f"  {name:16s} {'ok' if nd == 0 else f'{nd} of {want.size} differ'}")
                    if nd and a.stop:
                        idx = np.argwhere(want != have)[:5]
                        print("   first:", [(tuple(ix), int(want[tuple(ix)]), int(have[tuple(ix)])) for ix in idx])
                        sys.exit(1)
                got[i] = R.features_from_feat(s[feat_off:feat_off + R.FEAT_LEN])
            else:
                got[i] = R.features_from_feat(d.read(2, R.FEAT_LEN, feat_off))
        diff = (got != ref["sums"][:n]).any(1)
        bad_frames += int(diff.sum())
        np.save(OUT / f"npu_sums_{take}.npy", got)
        print(f"{take}: {n} frames, {int(diff.sum())} differ (bit-exact: {not diff.any()})")
    ta, tb = [], []
    for _ in range(200):
        ta.append(d.run("backbone_a"))
        tb.append(d.run("backbone_b"))
    print(f"back to back x200 (pyxrt): a p50 {pct(ta, .5):.3f} p99 {pct(ta, .99):.3f}, "
          f"b p50 {pct(tb, .5):.3f} p99 {pct(tb, .99):.3f} ms")
    if bad_tensors:
        print(f"intermediate tensors of the first frame: {bad_tensors} values differ")
    sys.exit(1 if bad_frames or bad_tensors else 0)


def cmd_profile(a) -> None:
    """Measurement only: the backbone built with rn18.cc's per-op cycle records (resnet18.build(profile=True)) at
    30 Hz for a.frames frames; per layer the cycles of the slowest core (the gap before the layer's first activation
    and its op span), the cycles inside its activation, convolution and output calls and the waits before them
    (means over cores), and each dispatch's wall time. Exits non-zero if any frame's features differ from the
    oracle's."""
    import design
    import resnet18 as R

    built = design.compile_parts([R.build(profile=True)], "backbone-prof")
    layers, tensors, s_bytes, w_bytes = R.plan()
    names = ("backbone_a", "backbone_b")
    d = Xrt(built / "final.xclbin", {e: built / f"insts_{e}.bin" for e in names},
            [R.X_BYTES, w_bytes, s_bytes + 2 * R.PROF_BYTES])
    d.write(1, R.weights_blob())
    ref = load_ref(TAKES[0])
    feat_off = tensors["feat"].off
    ncore = len(R.COLS) * R.NJ
    ranges = R.op_ranges()
    recs, wall, bad = [], {e: [] for e in names}, 0
    t0 = time.perf_counter()
    for i in range(a.frames + 5):
        w = t0 + i / 30 - time.perf_counter()
        if w > 0:
            time.sleep(w)
        k = i % len(ref["rgb224"])
        d.write(0, R.x_input(ref["rgb224"][k]))
        dt = [d.run(e) for e in names]
        s = d.read(2, 2 * R.PROF_BYTES, s_bytes).view(np.uint32).reshape(2, ncore, -1)
        bad += int((R.features_from_feat(d.read(2, R.FEAT_LEN, feat_off)) != ref["sums"][k]).any())
        if i < 5:
            continue
        for e, x in zip(names, dt):
            wall[e].append(x)
        recs.append(np.concatenate([s[e, :, :(b - a_) * R.PROF_REC].reshape(ncore, b - a_, R.PROF_REC)
                                    for e, (a_, b) in enumerate(ranges)], 1).astype(np.int64))
    r = np.stack(recs)                                    # [frame, core, op, field] (rn18.cc `Prof`)
    tab = R.core_table(0, 0).reshape(-1, R.E)
    nw, nout = tab[:, R.F["NW"]], tab[:, R.F["NOUT"]]
    rel = lambda x, base: (x - base) % (1 << 32)        # noqa: E731
    a0, a1, w0, wl, w1, o0, o1 = (r[..., f] for f in range(7))
    w_end = np.where(nw > 0, w1, a1)
    end = np.where(nout > 0, o1, w_end)
    phases = {"ingest": rel(a1, a0), "w.wait": np.where(nw > 0, rel(w0, a1), 0),
              "conv": np.where(nw > 0, rel(w1, w0), 0), "busy": np.where(nw > 0, rel(w1, wl) * nw, 0),
              "o.wait": np.where(nout > 0, rel(o0, w_end), 0), "out": np.where(nout > 0, rel(o1, o0), 0)}
    span = rel(end, a0)
    gap = np.zeros_like(span)
    for o in range(1, r.shape[2]):
        if o not in (a_ for a_, _ in ranges):
            gap[..., o] = rel(a0[..., o], end[..., o - 1])
    print(f"timer cycles per layer, means over {len(r)} frames: gap (before the layer's first activation) and "
          f"gap + span of the slowest core; the phases are means over the cores (busy: last slot's call x slots)")
    print(f"{'layer':16s} {'passes':>6} {'gap':>7} {'g+span':>7} | " + " ".join(f"{k:>7}" for k in phases))
    crit = {e: 0.0 for e in names}
    o = 0
    for L in layers:
        sl = slice(o, o + L.npass)
        cs = (span[..., sl] + gap[..., sl]).sum(2).max(1).mean()
        crit[names[0] if o < ranges[1][0] else names[1]] += cs
        print(f"{L.name:16s} {L.npass:6d} {gap[..., sl].sum(2).max(1).mean():7.0f} {cs:7.0f} | "
              + " ".join(f"{v[..., sl].sum(2).mean():7.0f}" for v in phases.values()))
        o += L.npass
    by_col = lambda x: " ".join(f"{v:7.0f}" for v in x.sum(2).mean(0).reshape(len(R.COLS), R.NJ).mean(1))  # noqa: E731
    print(f"per column, summed over the layers: gap {by_col(gap)} | ingest {by_col(phases['ingest'])} | "
          f"conv {by_col(phases['conv'])}")
    for e, (a_, b) in zip(names, ranges):
        core_span = np.median(rel(end[..., b - 1], a0[..., a_]).max(1))
        print(f"{e}: wall p50 {pct(wall[e], .5):.3f} ms; slowest core first act -> last out {core_span:.0f} cycles; "
              f"sum of the layers' gap + span {crit[e]:.0f}")
    print(f"frames differing from the oracle: {bad} of {a.frames + 5}")
    sys.exit(1 if bad else 0)


CVV_FACE_HEADS = 67200   # cv_video_npu.h: int16 values of cvv_face's output


def load_shim(d: Path) -> ctypes.CDLL:
    """The shim of `d` (pinned: install.pin), loaded from the version directory `d` resolves to."""
    lib = ctypes.CDLL(str(install.pin(d) / "libcv_video_npu.so"))
    lib.cvv_npu_open.restype = ctypes.c_void_p
    lib.cvv_npu_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.cvv_backbone.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
    lib.cvv_face.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t]
    lib.cvv_npu_close.argtypes = [ctypes.c_void_p]
    lib.cvv_npu_error.argtypes = [ctypes.c_void_p]
    lib.cvv_npu_error.restype = ctypes.c_char_p
    return lib


class Shim:
    """A shim build's libcv_video_npu.so through its C ABI."""

    def __init__(self, d: Path, lib: ctypes.CDLL | None = None):
        d = install.pin(d)
        self.lib = lib or load_shim(d)
        err = ctypes.create_string_buffer(512)
        self.h = self.lib.cvv_npu_open(str(d).encode(), err, len(err))
        if not self.h:
            raise RuntimeError(err.value.decode())
        self.feat = (ctypes.c_float * 512)()
        self.heads = (ctypes.c_int16 * CVV_FACE_HEADS)()

    def error(self) -> str:
        return self.lib.cvv_npu_error(self.h).decode()

    def backbone(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        buf = np.ascontiguousarray(rgb, np.uint8).tobytes()
        t0 = time.perf_counter()
        rc = self.lib.cvv_backbone(self.h, buf, self.feat)
        dt = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"cvv_backbone returned {rc}: {self.error()}")
        return np.frombuffer(self.feat, np.float32).copy(), dt

    def face(self, luma: np.ndarray) -> tuple[np.ndarray, float]:
        """The heads as the raw output bytes (yunet_ref's layout) and the call's wall ms."""
        buf = np.ascontiguousarray(luma, np.uint8).tobytes()
        assert len(buf) == 640 * 360
        t0 = time.perf_counter()
        rc = self.lib.cvv_face(self.h, buf, self.heads, CVV_FACE_HEADS)
        dt = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"cvv_face returned {rc}: {self.error()}")
        return np.frombuffer(self.heads, np.int16).view(np.uint8).copy(), dt

    def close(self) -> None:
        self.lib.cvv_npu_close(self.h)


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(len(s) * p))]


def cmd_shim(a) -> None:
    scale = np.float32(O.load_qnet("resnet18").by_name()["avgpool"].out_scale)
    shim = Shim(a.dir)
    bad = 0
    for take in a.take or TAKES:
        ref = load_ref(take)
        feats = np.stack([shim.backbone(x)[0] for x in ref["rgb224"]])
        np.save(OUT / f"npu_feat_{take}.npy", feats)
        nd = int((feats != ref["sums"].astype(np.float32) * scale).any(1).sum())
        bad += nd
        print(f"{take}: {len(feats)} frames, {nd} differ from the oracle's features (bit-exact: {nd == 0})")
    x = load_ref(TAKES[0])["rgb224"]
    lat = [shim.backbone(x[i % len(x)])[1] for i in range(300)]
    print(f"back to back x300: p50 {pct(lat, .5):.3f} p99 {pct(lat, .99):.3f} max {max(lat):.3f} ms")
    if a.cadence:
        n, period, lat = int(30 * a.cadence), 1 / 30, []
        t0 = time.perf_counter()
        for i in range(n):
            w = t0 + i * period - time.perf_counter()
            if w > 0:
                time.sleep(w)
            lat.append(shim.backbone(x[i % len(x)])[1])
        print(f"30 Hz x{n}: p50 {pct(lat, .5):.3f} p99 {pct(lat, .99):.3f} p99.9 {pct(lat, .999):.3f} max {max(lat):.3f} ms")
    if a.idle:
        f0, _ = shim.backbone(x[3])
        time.sleep(a.idle)
        f1, dt = shim.backbone(x[3])
        same = bool((f0 == f1).all())
        print(f"after {a.idle:g} s idle: identical features {same} (dispatch {dt:.3f} ms)")
        bad += 0 if same else 1
    shim.close()
    sys.exit(1 if bad else 0)


def partitions() -> str:
    """The NPU's hardware contexts as xrt-smi reports them (submissions, migrations, suspensions per context)."""
    import os
    import subprocess

    env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / ".cache/clearvoice/npu/prefix/lib"))
    out = subprocess.run(["xrt-smi", "examine", "-r", "aie-partitions"], capture_output=True, text=True, env=env).stdout
    return out[out.find("AIE Partitions"):].rstrip()


def cmd_cadence(a) -> None:
    """The backbone at 30 Hz for a.seconds, every frame checked against the oracle, and with --yunet YuNet on every
    a.yunet_every-th frame (default 3, 10 Hz; its heads checked too). With --seg / --seg-every N the segmentation
    network too (its own hardware context, npu/lp_design.py) on every Nth frame from the first (N = 1: 30 Hz, 2: 15 Hz
    on the YuNet frames of --yunet-every 2), its alpha checked against the oracle (`test_longpipe.py ref`). The order
    per frame is the engine's (clearvideo/src/pipeline.rs `Enhance::frame`): YuNet, backbone, segmentation, except on
    a frame after one that segmented: backbone, YuNet, segmentation; with --seg-first (segmentation_timing "current"
    at 30 Hz): YuNet, segmentation, backbone. The resident dispatch right after a segmentation call (it reloads the
    resident design) is timed apart, its label suffixed "(after seg)". --via shim: the shim of a.dir (priority
    NORMAL), each whole call timed, with the calling thread's CPU time of the frame's calls. --via xrt: pyxrt on the
    artifacts of a.dir, each entry timed, at priority NORMAL or XRT's default (HIGH). Exits non-zero on any mismatch."""
    import resnet18 as R
    import yunet_ref

    ref = load_ref(TAKES[0])
    x, sums = ref["rgb224"], ref["sums"]
    scale = np.float32(R.qnet().by_name()["avgpool"].out_scale)
    lat: dict[str, list[float]] = {}
    bad = {"backbone": 0, "yunet": 0, "seg": 0, "hands": 0}
    hand = None
    if a.hands:
        import test_hands_hw as TH
        hand = TH.Hands(a.dir)
        fixture = Path.home() / '.cache/clearvideo/hands-npu/rust-ref'
        palm_x = np.fromfile(fixture / 'palm-input.bin', np.uint8).reshape(192, 192, 3)
        palm_ref = [np.fromfile(fixture / f'palm-{i}.bin', np.int16).reshape(shape)
                    for i, shape in enumerate(((1, 2016, 18), (1, 2016, 1)))]
        hand_x = np.fromfile(fixture / 'landmark-input.bin', np.uint8).reshape(224, 224, 3)
        hand_ref = [np.fromfile(fixture / f'landmark-{i}.bin', np.float32).reshape(1, n)
                    for i, n in enumerate((63, 1, 1, 63))]

    def hands_sample():
        t0 = time.perf_counter()
        result = hand.palm(palm_x)
        lat.setdefault('hands palm call', []).append((time.perf_counter() - t0) * 1e3)
        bad['hands'] += int(any(not np.array_equal(got, want) for got, want in zip(result, palm_ref)))
        for _ in range(2):
            t0 = time.perf_counter()
            result = hand.landmark(hand_x)
            lat.setdefault('hands landmark call', []).append((time.perf_counter() - t0) * 1e3)
            bad['hands'] += int(any(not np.array_equal(got, want) for got, want in zip(result, hand_ref)))
        last_seg[0] = True
    every = 3 if a.yunet_every is None else a.yunet_every
    if every < 1:
        sys.exit("--yunet-every must be at least 1")
    yn = a.yunet or a.yunet_every is not None
    seg_every = a.seg_every or (1 if a.seg else 0)
    seg_first = a.seg_first
    if seg_first and seg_every != 1:
        sys.exit("--seg-first needs segmentation on every frame (--seg)")
    if seg_every:
        import test_longpipe as TL

        seg_x, seg_want = TL.cadence_frames()

    def seg_due(i: int) -> bool:
        return seg_every > 0 and i % seg_every == 0

    # The NPU's last call was segmentation: the next resident dispatch pays the reload and is timed apart.
    last_seg = [False]

    def key(name: str) -> str:
        k = f"{name} (after seg)" if last_seg[0] else name
        last_seg[0] = False
        return k

    def order(i: int) -> tuple[bool, bool]:
        """(YuNet before the backbone, YuNet after it) for frame i: YuNet follows the backbone when the previous
        frame's last call was segmentation (not with --seg-first: its last call is the backbone)."""
        yunet = yn and i % every == 0
        after = seg_due(i - 1) and not seg_first
        return yunet and not after, yunet and after

    def check_alpha(alpha: np.ndarray, i: int) -> None:
        bad["seg"] += int((alpha.reshape(seg_want.shape[1:]) != seg_want[(i // seg_every) % len(seg_want)]).any())

    def check_heads(out: np.ndarray, k: int) -> None:
        h = yunet_ref.heads_q(out)
        bad["yunet"] += int(any((h[s] != ref[f"yn{s}"][k]).any() for s in yunet_ref.STRIDES))

    if a.via == "shim":
        shim = Shim(a.dir)
        seg = TL.SegShim(a.dir, shim.lib) if seg_every else None

        def face(i):
            k = (i // every) % YN_FRAMES
            out, dt = shim.face(ref["yn_in"][k])
            lat.setdefault(key("cvv_face"), []).append(dt)
            check_heads(out, k)

        def segment(i):
            alpha, dt, _ = seg.seg(seg_x[(i // seg_every) % len(seg_x)])
            lat.setdefault("cvv_seg", []).append(dt)
            last_seg[0] = True
            check_alpha(alpha, i)

        def frame(i):
            c0 = time.thread_time()
            first, then = order(i)
            if first:
                face(i)
            if seg_first and seg_due(i):
                segment(i)
            f, dt = shim.backbone(x[i % len(x)])
            lat.setdefault(key("cvv_backbone"), []).append(dt)
            bad["backbone"] += int((f != sums[i % len(x)].astype(np.float32) * scale).any())
            if then:
                face(i)
            if not seg_first and seg_due(i):
                segment(i)
            if hand is not None and i % 2 == 0:
                hands_sample()
            lat.setdefault("calling thread CPU per frame", []).append((time.thread_time() - c0) * 1e3)
    else:
        if hand is not None:
            raise ValueError('--hands requires --via shim')
        prio = PRIORITY_NORMAL if a.priority == "normal" else None
        feat_off = R.plan()[1]["feat"].off
        names = ("backbone_a", "backbone_b", "yunet")
        _, _, s_bytes, w_bytes = R.plan()
        src = install.pin(a.dir)
        d = Xrt(src / "clearvideo.xclbin", {e: src / f"{e}.insts" for e in names},
                [R.X_BYTES, w_bytes, s_bytes, 640 * 360, yunet_ref.OUT_BYTES], prio)
        d.write(1, np.fromfile(src / "backbone.weights", np.uint8))
        if seg_every:
            import lp_design as LD

            pl, ss = LD.plan(), src / "seg"
            seg_names = LD.entry_names(len(list(ss.glob("seg_*.insts"))))
            sw = np.fromfile(ss / "longpipe.weights", np.uint8)
            sd = Xrt(ss / "longpipe.xclbin", {e: ss / f"{e}.insts" for e in seg_names},
                     [pl.x_bytes, sw.size, pl.s_bytes, pl.o_bytes], prio)
            sd.write(1, sw)

        def face(i):
            k = (i // every) % YN_FRAMES
            d.write(3, ref["yn_in"][k])
            lat.setdefault(key("yunet"), []).append(d.run("yunet"))
            check_heads(d.read(4, yunet_ref.OUT_BYTES), k)

        def segment(i):
            t1 = time.perf_counter()
            sd.write(0, seg_x[(i // seg_every) % len(seg_x)])
            for e in seg_names:
                lat.setdefault(e, []).append(sd.run(e))
            last_seg[0] = True
            check_alpha(sd.read(3, pl.o_bytes), i)
            lat.setdefault("seg (all + io)", []).append((time.perf_counter() - t1) * 1e3)

        def frame(i):
            first, then = order(i)
            if first:
                face(i)
            if seg_first and seg_due(i):
                segment(i)
            t0 = time.perf_counter()
            d.write(0, R.x_input(x[i % len(x)]))
            lat.setdefault(key("backbone_a"), []).append(d.run("backbone_a"))
            lat.setdefault("backbone_b", []).append(d.run("backbone_b"))
            got = R.features_from_feat(d.read(2, R.FEAT_LEN, feat_off))
            lat.setdefault("backbone (a+b+io)", []).append((time.perf_counter() - t0) * 1e3)
            bad["backbone"] += int((got != sums[i % len(x)]).any())
            if then:
                face(i)
            if not seg_first and seg_due(i):
                segment(i)
    for i in range(10):
        frame(i)
    lat.clear()
    n = int(30 * a.seconds)
    t0 = time.perf_counter()
    for i in range(n):
        w = t0 + i / 30 - time.perf_counter()
        if w > 0:
            time.sleep(w)
        frame(i)
    label = (("shim, NORMAL" if a.via == "shim" else f"pyxrt, {a.priority.upper()}")
             + (f", + YuNet {30 / every:g} Hz" if yn else "") + (f", + seg {30 / seg_every:g} Hz" if seg_every else "")
             + (" first" if seg_first else ""))
    for k, v in lat.items():
        print(f"{k} ({label}) x{len(v)}: p50 {pct(v, .5):.3f} p99 {pct(v, .99):.3f} p99.9 {pct(v, .999):.3f} "
              f"max {max(v):.3f} ms")
    nseg = sum(seg_due(i) for i in range(10)) + sum(seg_due(i) for i in range(n))
    print(f"frames differing from the oracle: backbone {bad['backbone']} of {n + 10}"
          + (f", yunet {bad['yunet']} of {-(-n // every) - (-10 // every)}" if yn else "")
          + (f", seg {bad['seg']} of {nseg}" if seg_every else "")
          + (f", hands {bad['hands']} mismatches" if hand is not None else ""))
    if hand is not None:
        hand.close()
    if a.counters:
        print(partitions())
    sys.exit(1 if any(bad.values()) else 0)


def cmd_parity(a) -> None:
    q = O.load_qnet("resnet18")
    net = O.make_net("resnet18")
    scale = np.float32(q.by_name()["avgpool"].out_scale)
    worst = 99.0
    for take in a.take or TAKES:
        src = OUT / f"npu_feat_{take}.npy"
        feats = np.load(src) if src.exists() else np.load(OUT / f"npu_sums_{take}.npy").astype(np.float32) * scale
        inp = O.load_inputs(take, O.EVAL_CONFIG)
        if len(feats) != len(inp["an224"]):
            print(f"{take}: {src.name} holds {len(feats)} frames, the take has {len(inp['an224'])}; rerun `shim`")
            sys.exit(1)
        pre = np.load(O.CALIB / take / O.EVAL_CONFIG / "pre.npy", mmap_mode="r")
        sref, snpu = O.Svdlut(), O.Svdlut()
        ps = []
        for i in range(len(feats)):
            fr = O.resnet_features_fp32(net, inp["an224"][i])
            x = np.asarray(pre[i], np.float32)
            ps.append(O.psnr(sref.apply(x, sref.params(fr)), snpu.apply(x, snpu.params(feats[i]))))
        worst = min(worst, min(ps))
        print(f"{take}: {len(ps)} frames, SVDLUT with NPU features vs fp32: min {min(ps):.2f} dB, mean {np.mean(ps):.2f} dB")
    sys.exit(0 if worst >= 40 else 1)


def cmd_fault(a) -> None:
    """The shim's dispatch-failure path, without hanging the device: CVV_NPU_FAULT=timeout makes each dispatch's
    bounded wait report a timeout right after submission, so the call must poison the handle, wait for the run to
    stop, and leave a handle that cvv_npu_close destroys (an unfinished run there would abort the process);
    CVV_NPU_FAULT=stuck skips that wait, so the handle must be leaked. A fresh handle must then work."""
    import os

    import yunet_ref

    ref = load_ref(TAKES[0])
    lib = load_shim(a.dir)
    scale = np.float32(O.load_qnet("resnet18").by_name()["avgpool"].out_scale)
    ok = True

    def expect(cond: bool, what: str) -> None:
        nonlocal ok
        ok &= cond
        print(f"  {'ok  ' if cond else 'FAIL'} {what}")

    for fault, call in [("timeout", "backbone"), ("timeout", "face"), ("stuck", "backbone")]:
        print(f"CVV_NPU_FAULT={fault}, {call}:")
        os.environ["CVV_NPU_FAULT"] = fault
        shim = Shim(a.dir, lib)
        del os.environ["CVV_NPU_FAULT"]
        go = (lambda: shim.backbone(ref["rgb224"][0])) if call == "backbone" else (lambda: shim.face(ref["yn_in"][0]))
        try:
            go()
            expect(False, "the call fails")
        except RuntimeError as e:
            print(f"  {e}")
            expect("did not complete" in str(e), "the call fails as a timeout")
            expect(("leaked" in str(e)) == (fault == "stuck"),
                   "the handle is leaked" if fault == "stuck" else "the run stopped before the call returned")
        try:
            shim.backbone(ref["rgb224"][1])
            expect(False, "the handle is poisoned")
        except RuntimeError:
            expect(True, "the handle is poisoned (a later call fails)")
        shim.close()
        expect(True, "cvv_npu_close returned")
    shim = Shim(a.dir, lib)
    f, _ = shim.backbone(ref["rgb224"][0])
    expect(bool((f == ref["sums"][0].astype(np.float32) * scale).all()), "a fresh handle gives the oracle's features")
    out, _ = shim.face(ref["yn_in"][0])
    h = yunet_ref.heads_q(out)
    expect(all((h[s] == ref[f"yn{s}"][0]).all() for s in (8, 16, 32)), "a fresh handle gives the oracle's heads")
    shim.close()
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ref")
    p.add_argument("--take", action="append", choices=TAKES)
    p = sub.add_parser("hw")
    p.add_argument("--take", action="append", choices=TAKES)
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--tensors", action="store_true", help="also compare every layer's output on the first frame")
    p.add_argument("--stop", action="store_true", help="with --tensors: stop at the first differing layer")
    p = sub.add_parser("shim")
    p.add_argument("dir", type=Path)
    p.add_argument("--take", action="append", choices=TAKES)
    p.add_argument("--cadence", type=float, default=0.0, help="seconds of 30 Hz dispatches")
    p.add_argument("--idle", type=float, default=0.0, help="idle seconds before a repeated dispatch")
    p = sub.add_parser("parity")
    p.add_argument("--take", action="append", choices=TAKES)
    p = sub.add_parser("cadence")
    p.add_argument("dir", type=Path, help="the install or a staged version directory")
    p.add_argument("--seconds", type=float, default=65.0)
    p.add_argument("--via", choices=("shim", "xrt"), default="shim")
    p.add_argument("--priority", choices=("normal", "default"), default="normal", help="--via xrt")
    p.add_argument("--yunet", action="store_true", help="YuNet beside the backbone (every 3rd frame, 10 Hz, unless --yunet-every)")
    p.add_argument("--yunet-every", type=int, metavar="N", help="YuNet with every Nth backbone frame (implies --yunet; "
                   "default 3 = 10 Hz, 2 = 15 Hz, 1 = every frame)")
    p.add_argument("--counters", action="store_true", help="print xrt-smi's per-context counters at the end")
    p.add_argument("--seg", action="store_true", help="the segmentation network with every backbone frame (30 Hz)")
    p.add_argument("--seg-every", type=int, metavar="N", help="the segmentation network on every Nth frame (the first "
                   "of each N; implies --seg: 2 = 15 Hz on the frames of --yunet-every 2, as the engine's light rate)")
    p.add_argument("--seg-first", action="store_true", help="with --seg: segmentation before the backbone (after "
                   "YuNet), as the engine's segmentation_timing = \"current\" at 30 Hz")
    p.add_argument("--hands", action="store_true", help="palm plus two landmark calls at 15 Hz with oracle comparisons")
    p = sub.add_parser("fault")
    p.add_argument("dir", type=Path, help="the install or a staged version directory")
    p = sub.add_parser("profile")
    p.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    {"ref": cmd_ref, "hw": cmd_hw, "shim": cmd_shim, "parity": cmd_parity, "cadence": cmd_cadence,
     "fault": cmd_fault, "profile": cmd_profile}[a.cmd](a)


if __name__ == "__main__":
    main()
