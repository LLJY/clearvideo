#!/usr/bin/env python3
"""g0-eval: person-segmentation models for a background-blur setting, scored on the user's takes.

Stages (each cached under OUT/cache and rerunnable; run them one at a time, in this order):
  frames        run chains.AdaptiveDenoise sequentially over each take, cache the pre-chain frames
  teacher_probe BiRefNet general vs portrait on a few frames, to pick the teacher by eye
  teacher       the chosen BiRefNet (1024x1024, CPU, alone) on the sample frames -> pseudo ground truth
  faces         chains.face_of boxes of the sample frames (shoulder / hair regions)
  masks         every model x input size on the cached frames, low-res masks cached (recurrent models run the stream)
  eval          guided upsample + metrics vs the teacher, flicker, empty room  -> cache/eval/<id>.json
  cost          MACs / params / op types / ORT CPU ms per frame at a 30 fps cadence
  rvm_diag      why the subject-lift test lost the shoulders (ratio / warm-up / downscale sweeps)
  sheets        seg/sheet_<take>.png
  videos        seg/flicker_<model>.mp4
  report        seg/metrics.json + seg/ranking.md

Every job runs in a memory-capped scope (a kill is exit 137, then reduce memory, never raise the cap):
  systemd-run --user --scope --quiet -p MemoryMax=14G -p MemorySwapMax=0 -- nice -n 15 env OMP_NUM_THREADS=6 \
      ~/.cache/clearvideo/seg-venv/bin/python bench/seg_eval.py <stage> [args]
CPU only, at most THREADS threads in total (cv2, ORT, ffmpeg), one ORT session alive at a time.
"""
import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

THREADS = 6
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(THREADS))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import camera_probe as cp  # noqa: E402  (read-only: only to cap the YuNet session's threads)
import background as B  # noqa: E402  (the background stage's mask path: motion / timing / upsample stages)
import chains  # noqa: E402  (read-only use: AdaptiveDenoise, face_of, constants)

cv2.setNumThreads(THREADS)

CLIPS = Path.home() / ".local/share/clearvideo/clips"
OUT = CLIPS / "seg"
CACHE = OUT / "cache"
MODELS = Path.home() / ".cache/clearvideo/models/seg"
W, H = chains.W, chains.H

PERSON_TAKES = ["20261206-143831", "20261206-145214", "20261206-235558", "20261207-012544"]
EMPTY = "empty-window"
DARK = "dark-20261208-015240"
TAKES = PERSON_TAKES + [EMPTY, DARK]
SHORT = {"20261206-143831": "t143831", "20261206-145214": "t145214", "20261206-235558": "t235558",
         "20261207-012544": "t012544", EMPTY: "empty", DARK: "dark"}
LONG = {v: k for k, v in SHORT.items()}

N_SAMPLES = 15
RUN_LEN = 30
DARK_RANGE = (40, 900)  # frames the denoiser runs over (warm-up from 40); samples/runs are inside
EMPTY_STEP = 6  # the empty room is judged after guided upsampling on every EMPTY_STEP-th frame, at low res on all

GF_R, GF_EPS = 8, 1e-3  # the guided upsample of every model: radius in 1080p pixels, eps on a [0, 1] guide
BLUR_SIGMA = 12


def take_clip(take):
    return CLIPS / take / "tuned_flat.mkv"


def n_frames(take):
    return len(list((CACHE / "frames" / take).glob("pre_*.png")))


def stream_frames(clip, start, stop, threads=3):
    """Yield (index, rgb uint8 HxWx3) for start <= index < stop, decoded by ffmpeg with a bounded thread count."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", str(threads), "-i", str(clip), "-fps_mode",
           "passthrough", "-vf", f"select=gte(n\\,{start})", "-frames:v", str(stop - start), "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    i = start
    try:
        while i < stop:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield i, np.frombuffer(b, np.uint8).reshape(H, W, 3)
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def frame_plan(take):
    """The frame indices of a take: run range, the teacher sample set, and the consecutive flicker runs."""
    if take == DARK:
        still = np.linspace(60, 419, N_SAMPLES).round().astype(int)
        motion = np.linspace(420, 899, N_SAMPLES).round().astype(int)
        mrun = json.loads((CACHE / "dark_motion_run.json").read_text())["start"]
        return dict(range=DARK_RANGE, samples=[int(i) for i in np.concatenate([still, motion])],
                    still_samples=[int(i) for i in still], motion_samples=[int(i) for i in motion],
                    runs={"still": (200, 200 + RUN_LEN), "motion": (mrun, mrun + RUN_LEN)})
    n = n_frames(take)
    s = [int(i) for i in np.linspace(4, n - 1, N_SAMPLES).round().astype(int)]
    runs = {} if take == EMPTY else {"still": (10, 10 + RUN_LEN)}
    return dict(range=(0, n), samples=s if take != EMPTY else [], runs=runs)


def pre_path(take, i):
    return CACHE / "frames" / take / f"pre_{i:04d}.png"


def raw_path(take, i):
    return CACHE / "frames" / take / f"raw_{i:04d}.png"


def save_png(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def load_png(path):
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def needed_indices(plan):
    s = set(plan["samples"])
    for a, b in plan["runs"].values():
        s |= set(range(a, b))
    return s


def mem_note():
    return f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"


STAGES = {}


def stage(fn):
    STAGES[fn.__name__.removeprefix("stage_")] = fn
    return fn


def ort_session(path, threads=THREADS, lean=False, spin=True):
    """One CPU session. `lean`: no memory arena / pattern planning (big models: BiRefNet)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.log_severity_level = 3
    if lean:
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
    if not spin:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # spin-wait inflates CPU time
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


# --- stage: frames ------------------------------------------------------------------------------------------------
@stage
def stage_frames(takes):
    for take in takes:
        plan = frame_plan(take) if take != DARK or (CACHE / "dark_motion_run.json").exists() else dict(range=DARK_RANGE)
        a, b = plan["range"]
        d = CACHE / "frames" / take
        d.mkdir(parents=True, exist_ok=True)
        if all(pre_path(take, i).exists() for i in range(a, b)) and (take != DARK or (CACHE / "dark_motion_run.json").exists()):
            print(f"{take}: frames cached", flush=True)
            continue
        den = chains.AdaptiveDenoise()
        need = needed_indices(plan) if "runs" in plan else set()
        t0, prev_small, energy = time.time(), None, {}
        for i, f in stream_frames(take_clip(take), a, b):
            x = den(f.astype(np.float32) / 255, {})
            pre = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
            save_png(pre_path(take, i), pre)
            if i in need:
                save_png(raw_path(take, i), f)
            small = cv2.resize(pre, (240, 135), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_small is not None:
                energy[i] = float(np.abs(small - prev_small).mean())
            prev_small = small
            if (i - a) % 20 == 0:
                print(f"{take}: {i - a + 1}/{b - a}  {(time.time() - t0) / (i - a + 1):.2f}s/frame", flush=True)
        if take == DARK:  # the busiest 30 consecutive frames of the motion segment
            idx = np.arange(420, 899 - RUN_LEN)
            sc = [sum(energy.get(j, 0) for j in range(k, k + RUN_LEN)) for k in idx]
            k = int(idx[int(np.argmax(sc))])
            (CACHE / "dark_motion_run.json").write_text(json.dumps({"start": k, "energy": sc[int(np.argmax(sc))] / RUN_LEN}))
            print(f"dark motion run: {k}..{k + RUN_LEN}", flush=True)
            plan = frame_plan(take)
            need = needed_indices(plan)
            for i, f in stream_frames(take_clip(take), a, b):
                if i in need and not raw_path(take, i).exists():
                    save_png(raw_path(take, i), f)
        os.sync()
        print(f"{take}: done in {time.time() - t0:.0f}s", flush=True)


# --- stage: teacher -----------------------------------------------------------------------------------------------
TEACHERS = {"general": "birefnet_general.onnx", "portrait": "birefnet_portrait.onnx"}
EMPTY_CHECK = [5, 30, 55]  # the teacher also looks at these empty-room frames (its own false positives)
IMNET_MEAN, IMNET_STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def teacher_path(name, take, i):
    return CACHE / f"teacher_{name}" / f"{SHORT[take]}_{i:04d}.png"


def teacher_frames(take):
    return EMPTY_CHECK if take == EMPTY else frame_plan(take)["samples"]


def sigmoid(y):
    return 0.5 * (1 + np.tanh(0.5 * y))  # no exp overflow


def lift_for_teacher(img_u8):
    """The dark take only: scale the exposure up so the teacher sees a normal picture (the models under test
    still see the real dark frame; the geometry is the same)."""
    x = img_u8.astype(np.float32) / 255
    y = x @ chains.LUMA
    k = float(np.clip(0.6 / max(float(np.percentile(y, 99.5)), 1e-3), 1.0, 8.0))
    return (np.clip(x * k, 0, 1) * 255 + 0.5).astype(np.uint8)


def birefnet_alpha(sess, img_u8):
    x = (cv2.resize(img_u8, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - IMNET_MEAN) / IMNET_STD
    y = sess.run(None, {"input_image": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    return np.clip(cv2.resize(sigmoid(y), (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)


def to_u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def probe_set():
    """A few frames across takes and light levels for choosing the teacher by eye."""
    d = frame_plan(DARK)
    return [("t143831", 16), ("t235558", frame_plan(LONG["t235558"])["samples"][7]),
            ("t012544", frame_plan(LONG["t012544"])["samples"][10]), ("dark", d["still_samples"][7]),
            ("dark", d["motion_samples"][7])]


@stage
def stage_teacher_probe(args):
    """general vs portrait on the probe frames (the dark ones also without the exposure lift) -> cache/probe/."""
    pdir = CACHE / "probe"
    pdir.mkdir(exist_ok=True)
    for name in TEACHERS:
        sess = ort_session(MODELS / TEACHERS[name], THREADS, lean=True)
        t0 = time.time()
        for short, i in probe_set():
            take = LONG[short]
            img = load_png(pre_path(take, i))
            variants = [("lift" if take == DARK else "", lift_for_teacher(img) if take == DARK else img)]
            if take == DARK and name == "general":
                variants.append(("nolift", img))
            for tag, x in variants:
                p = pdir / f"{name}_{short}_{i:04d}{('_' + tag) if tag else ''}.png"
                if not p.exists():
                    cv2.imwrite(str(p), to_u8(birefnet_alpha(sess, x)))
                    print(f"probe {name} {short} {i} {tag}  {(time.time() - t0):.0f}s  {mem_note()}", flush=True)
        del sess
        gc.collect()
    os.sync()


@stage
def stage_teacher(args):
    """BiRefNet at its native 1024x1024 on the pre-chain frames; the alpha is stored at 1080p as 8-bit PNG.
    usage: teacher <general|portrait> [short:idx ...]   (no selection: every planned frame)"""
    name = args[0]
    only = {(s.split(":")[0], int(s.split(":")[1])) for s in args[1:]}
    sess = ort_session(MODELS / TEACHERS[name], THREADS, lean=True)
    (CACHE / f"teacher_{name}").mkdir(parents=True, exist_ok=True)
    jobs = [(t, i) for t in TAKES for i in teacher_frames(t) if not only or (SHORT[t], i) in only]
    t0, done = time.time(), 0
    for n, (take, i) in enumerate(jobs):
        p = teacher_path(name, take, i)
        if p.exists():
            continue
        img = load_png(pre_path(take, i))
        cv2.imwrite(str(p), to_u8(birefnet_alpha(sess, lift_for_teacher(img) if take == DARK else img)))
        done += 1
        print(f"teacher {name} {n + 1}/{len(jobs)} {SHORT[take]} {i}  {(time.time() - t0) / done:.1f}s/frame  {mem_note()}", flush=True)
        if done % 8 == 0:
            os.sync()
    os.sync()


@stage
def stage_teacher_runs(args):
    """The teacher on the dark take's two flicker runs: its own flicker is the floor set by the real motion."""
    name = teacher_name()
    d = CACHE / f"teacher_{name}_runs"
    d.mkdir(exist_ok=True)
    plan = frame_plan(DARK)
    todo = [(run, i) for run, (a, b) in plan["runs"].items() for i in range(a, b) if not (d / f"dark_{run}_{i:04d}.png").exists()]
    if todo:
        sess = ort_session(MODELS / TEACHERS[name], THREADS, lean=True)
        t0 = time.time()
        for n, (run, i) in enumerate(todo, 1):
            cv2.imwrite(str(d / f"dark_{run}_{i:04d}.png"), to_u8(birefnet_alpha(sess, lift_for_teacher(load_png(pre_path(DARK, i))))))
            if n % 8 == 0:
                print(f"teacher runs {n}/{len(todo)}  {(time.time() - t0) / n:.1f}s/frame  {mem_note()}", flush=True)
                os.sync()
        del sess
        gc.collect()
    res = {}
    for run, (a, b) in plan["runs"].items():
        res[f"dark_{run}"] = flicker_run(None, DARK, a, b, get=lambda i, run=run: cv2.imread(str(d / f"dark_{run}_{i:04d}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255)
    (CACHE / "teacher_flicker.json").write_text(json.dumps(res))
    print(json.dumps(res), flush=True)
    os.sync()


# --- stage: faces -------------------------------------------------------------------------------------------------
def _limit_yunet(threads=2):
    """chains.face_of builds its YuNet session with ORT's default thread count; give it a capped one (read-only)."""
    s = ort_session(cp.YUNET, threads)
    cp._yunet = lambda: s


def faces_path():
    return CACHE / "faces.json"


def load_faces():
    f = json.loads(faces_path().read_text())
    return {k: {int(i): v for i, v in d.items()} for k, d in f.items()}


@stage
def stage_faces(args):
    """chains.face_of (YuNet at 640x360) on every teacher / flicker-run frame of the person takes."""
    _limit_yunet()
    out = {}
    for take in PERSON_TAKES + [DARK]:
        plan = frame_plan(take)
        idx = sorted(set(plan["samples"]) | {a for a, _ in plan["runs"].values()})
        out[SHORT[take]] = {}
        for i in idx:
            img = load_png(pre_path(take, i))
            fb = chains.face_of(img)
            if fb is None and take == DARK:  # YuNet stretches dark frames itself; a lifted copy only if it is blind
                fb = chains.face_of(lift_for_teacher(img))
            out[SHORT[take]][i] = [int(v) for v in fb] if fb else None
        miss = sum(v is None for v in out[SHORT[take]].values())
        print(f"{SHORT[take]}: {len(idx)} frames, {miss} without a face", flush=True)
    faces_path().write_text(json.dumps(out))
    os.sync()


# --- models under test --------------------------------------------------------------------------------------------
# id -> (family, file under MODELS, (h, w) of the network input, kind). kind picks the pre/post-processing.
RVM = "../rvm_mobilenetv3_fp32.onnx"
CONFIGS = {
    "rvm_384x216": ("RVM MobileNetV3", RVM, (216, 384), "rvm"),
    "rvm_512x288": ("RVM MobileNetV3", RVM, (288, 512), "rvm"),
    "rvm_640x360": ("RVM MobileNetV3", RVM, (360, 640), "rvm"),
    "mp_selfie_256": ("MediaPipe selfie general", "selfie_segmenter_256.onnx", (256, 256), "mp"),
    "mp_landscape_144x256": ("MediaPipe selfie landscape", "selfie_segmenter_landscape_144x256.onnx", (144, 256), "mp"),
    "mp_multiclass_256": ("MediaPipe selfie multiclass", "selfie_multiclass_256x256.onnx", (256, 256), "mpmc"),
    "modnet_webcam_160x288": ("MODNet webcam", "modnet_webcam.onnx", (160, 288), "modnet"),
    "modnet_webcam_288x512": ("MODNet webcam", "modnet_webcam.onnx", (288, 512), "modnet"),
    "modnet_photo_160x288": ("MODNet photographic", "modnet_photographic.onnx", (160, 288), "modnet"),
    "modnet_photo_288x512": ("MODNet photographic", "modnet_photographic.onnx", (288, 512), "modnet"),
    "pphs_lite_192": ("PP-HumanSegV2-Lite", "pp_humansegv2_lite_192x192.onnx", (192, 192), "pphs"),
    "pphs_mobile_192": ("PP-HumanSegV2-Mobile", "pp_humansegv2_mobile_192x192.onnx", (192, 192), "pphs"),
    "ppmatv2_160x288": ("PP-MattingV2", "ppmattingv2.onnx", (160, 288), "ppmat"),
    "ppmatv2_288x512": ("PP-MattingV2", "ppmattingv2.onnx", (288, 512), "ppmat"),
    "lp_xs_240x384": ("Longpipe xs", "longpipe/xs_matting_landscape.onnx", (240, 384), "lp"),
    "lp_small_224x384": ("Longpipe small", "longpipe/small_matting_landscape.onnx", (224, 384), "lp"),
    "lp_medium_320x512": ("Longpipe medium", "longpipe/medium_matting_landscape.onnx", (320, 512), "lp"),
    "lp_large_400x640": ("Longpipe large", "longpipe/large_matting_landscape.onnx", (400, 640), "lp"),
    "lp_xl_768x1280": ("Longpipe xl", "longpipe/xl_matting_landscape.onnx", (768, 1280), "lp"),
    "birefnet_lite_1024": ("BiRefNet-lite", "birefnet_lite.onnx", (1024, 1024), "birefnet"),
    "litematte_pipe_176x96": ("LiteMatte", "litematte/segmentation_176x96.onnx", (96, 176), "litematte"),
}
RECURRENT = {"rvm", "litematte"}
LITE_SRC = Path.home() / ".cache/clearvideo/src/LiteMatte/src"
LITE_HI_GRID = (256, 144)  # grid_size(1920, 1080, scale=2): the ROI's hi-res states; every state's mask is resized to it


def lite_pipeline():
    """LiteMatte's own FramePipeline (MIT, https://github.com/discipulab/LiteMatte), weights from MODELS/litematte."""
    import torch
    torch.set_num_threads(THREADS)
    sys.path.insert(0, str(LITE_SRC))
    from litematte import load_pretrained
    from litematte.pipeline import FramePipeline
    return FramePipeline(load_pretrained(MODELS / "litematte/litematte.pt"))


def prep(kind, img, h, w):
    """1080p RGB uint8 -> the network feed (an area-averaged downscale, as the engine's box downscale would give)."""
    x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if kind in ("mp", "mpmc"):
        return x[None]  # NHWC, [0, 1]
    if kind in ("modnet", "ppmat", "pphs"):
        x = (x - 0.5) / 0.5  # [-1, 1]
    elif kind == "birefnet":
        x = (x - IMNET_MEAN) / IMNET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])  # NCHW (rvm, lp: [0, 1])


class Runner:
    """One model at one input size. `predict(img_1080p)` -> the person alpha at the network's resolution."""

    def __init__(self, cid, threads=THREADS, spin=True):
        self.cid = cid
        self.family, self.file, (self.h, self.w), self.kind = CONFIGS[cid]
        if self.kind == "litematte":  # PyTorch: the repo's own FramePipeline (grid sampling, ROI, previous mask, EMA)
            self.pipe, self.names = lite_pipeline(), []
        else:
            self.sess = ort_session(MODELS / self.file, threads, lean=self.kind == "birefnet", spin=spin)
            self.names = [i.name for i in self.sess.get_inputs()]
        self.reset()

    def reset(self):
        if self.kind == "rvm":
            self.rec = {n: np.zeros((1, 1, 1, 1), np.float32) for n in ("r1i", "r2i", "r3i", "r4i")}
        elif self.kind == "litematte":
            self.pipe.reset()

    def feeds(self, x):
        if self.kind == "rvm":
            return {"src": x, "downsample_ratio": np.array([1.0], np.float32), **self.rec}
        return {self.names[0]: x}

    def post(self, outs):
        o = outs[0]
        if self.kind == "rvm":
            self.rec = {"r1i": outs[2], "r2i": outs[3], "r3i": outs[4], "r4i": outs[5]}
            o = outs[1]
        if self.kind == "mp":
            return o[0, :, :, 0]
        if self.kind == "mpmc":
            p = o[0]
            if abs(float(p.sum(-1).mean()) - 1) > 1e-2:  # logits
                e = np.exp(p - p.max(-1, keepdims=True))
                p = e / e.sum(-1, keepdims=True)
            return 1 - p[..., 0]  # everything that is not background
        if self.kind == "pphs":
            return o[0, 1]
        if self.kind == "birefnet":
            return sigmoid(o[0, 0])
        return o[0, 0]

    def predict(self, img):
        if self.kind == "litematte":
            mask, _ = self.pipe(img)  # u8 grid mask, its size follows the ROI state; kept at the hi-res grid
            return cv2.resize(mask.astype(np.float32) / 255, LITE_HI_GRID, interpolation=cv2.INTER_LINEAR)
        x = prep(self.kind, img, self.h, self.w)
        return self.post(self.sess.run(None, self.feeds(x))).astype(np.float32)


def mask_path(cid, take):
    return CACHE / "masks" / cid / f"{SHORT[take]}.npz"


def mask_frames(take, cid):
    """(frames to run, frames to keep). A recurrent model runs the whole stream from the first frame. The empty room
    is kept whole, except for the multi-second-per-frame models (every EMPTY_STEP-th frame, the ones judged after
    the guided upsample anyway)."""
    plan = frame_plan(take)
    if take == EMPTY:
        keep = set(range(*plan["range"])) if CONFIGS[cid][3] != "birefnet" else set(range(0, plan["range"][1], EMPTY_STEP))
    else:
        keep = needed_indices(plan)
    return plan["range"], sorted(keep)


@stage
def stage_masks(args):
    """usage: masks [id ...]   (no ids: every config).  Low-res masks go to cache/masks/<id>/<take>.npz (float16)."""
    ids = args or list(CONFIGS)
    for cid in ids:
        if all(mask_path(cid, t).exists() for t in TAKES):
            print(f"{cid}: cached", flush=True)
            continue
        r = Runner(cid)
        t0, n = time.time(), 0
        for take in TAKES:
            p = mask_path(cid, take)
            if p.exists():
                continue
            (a, b), keep = mask_frames(take, cid)
            run = range(a, b) if r.kind in RECURRENT else keep
            keep_s = set(keep)
            r.reset()
            got = {}
            for i in run:
                m = r.predict(load_png(pre_path(take, i)))
                n += 1
                if i in keep_s:
                    got[i] = m.astype(np.float16)
            idx = np.array(sorted(got))
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, idx=idx, m=np.stack([got[i] for i in idx]))
        print(f"{cid}: {n} frames, {(time.time() - t0) / max(n, 1) * 1e3:.0f} ms/frame incl. decode  {mem_note()}", flush=True)
        os.sync()
        del r
        gc.collect()


def load_masks(cid, take):
    z = np.load(mask_path(cid, take))
    return {int(i): m for i, m in zip(z["idx"], z["m"])}


# --- guided upsample and metrics ----------------------------------------------------------------------------------
def teacher_name():
    return json.loads((CACHE / "teacher_choice.json").read_text())["name"]


def guide_of(img):
    return img.astype(np.float32) / 255


def guided_up(lo, guide):
    """The same upsample for every model: bilinear to 1080p, then a guided filter on the frame (r=8, eps=1e-3)."""
    up = cv2.resize(lo.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(cv2.ximgproc.guidedFilter(guide, up, GF_R, GF_EPS), 0, 1)


K3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
BAND = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))  # +-8 px around a contour


def contour(fg):
    """1-px inner contour of a bool mask. The frame border is not a contour (the person is cut by it)."""
    er = cv2.erode(fg.astype(np.uint8) * 255, K3, borderType=cv2.BORDER_CONSTANT, borderValue=255)
    return fg & (er == 0)


def dist_to(b):
    """Distance of every pixel to the nearest True pixel of b."""
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)


def boundary_f(pb, gb, dp, dg, taus, box=None):
    """Boundary F-measure at each tolerance (px): precision = share of the prediction's contour within tau of the
    teacher's, recall the other way round. `box` = (y0, y1, x0, x1) keeps only the contour pixels inside it."""
    if box is not None:
        y0, y1, x0, x1 = box
        pb, gb, dp, dg = pb[y0:y1, x0:x1], gb[y0:y1, x0:x1], dp[y0:y1, x0:x1], dg[y0:y1, x0:x1]
    n_p, n_g = int(pb.sum()), int(gb.sum())
    out = {}
    for t in taus:
        if n_p == 0 and n_g == 0:
            out[t] = 1.0
        elif n_p == 0 or n_g == 0:
            out[t] = 0.0
        else:
            p, r = float((dg[pb] <= t).mean()), float((dp[gb] <= t).mean())
            out[t] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return out


def holes_pct(fg):
    """Background islands (>= 400 px, not touching the frame border) inside the mask, in % of its area."""
    n, _, st, _ = cv2.connectedComponentsWithStats((~fg).astype(np.uint8), connectivity=4)
    area = 0
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a >= 400 and x > 0 and y > 0 and x + w < W and y + h < H:
            area += int(a)
    return 100.0 * area / max(int(fg.sum()), 1)


def regions(face):
    """(y0, y1, x0, x1) boxes from the face box (x, y, w, h): the shoulders (below the face, 1.5 face widths each
    side) and the hair band (the head's top and sides)."""
    fx, fy, fw, fh = face
    shoulder = (min(fy + fh, H - 1), H, max(0, int(fx - 1.5 * fw)), min(W, int(fx + 2.5 * fw)))
    hair = (max(0, int(fy - 0.8 * fh)), min(H, int(fy + 0.5 * fh)), max(0, int(fx - 0.4 * fw)), min(W, int(fx + 1.4 * fw)))
    return shoulder, hair


def group_of(take, i):
    if take != DARK:
        return "lit"
    return "dark_still" if i in frame_plan(take)["still_samples"] else "dark_motion"


def teacher_mask(tname, take, i):
    return cv2.imread(str(teacher_path(tname, take, i)), cv2.IMREAD_GRAYSCALE) >= 128


def frame_metrics(M, G, face):
    """Metrics of one upsampled mask M (float 1080p) against the teacher's bool mask G."""
    P = M > 0.5
    gb, pb = contour(G), contour(P)
    dg, dp = dist_to(gb), dist_to(pb)
    d = dict(iou=float(np.logical_and(P, G).sum() / max(np.logical_or(P, G).sum(), 1)),
             fg_pct=float(P.mean() * 100), holes_pct=holes_pct(P))
    bf = boundary_f(pb, gb, dp, dg, (3, 8))
    d["bf3"], d["bf8"] = bf[3], bf[8]
    if face:
        shoulder, hair = regions(face)
        y0, y1, x0, x1 = shoulder
        g = G[y0:y1, x0:x1]
        d["shoulder_recall"] = float(np.logical_and(P[y0:y1, x0:x1], g).sum() / max(int(g.sum()), 1))
        hf = boundary_f(pb, gb, dp, dg, (3, 8), hair)
        d["hair_f3"], d["hair_f8"] = hf[3], hf[8]
    return d


def flicker_run(lo, take, a, b, get=None):
    """Mean |m_t - m_(t-1)| of the upsampled masks over frames a..b-1: in the +-8 px band around the contours of
    both frames, over the whole frame, and the foreground-area change (% of the frame) between frames."""
    prev, prev_c, band_v, all_v, area_v = None, None, [], [], []
    for i in range(a, b):
        M = get(i) if get else guided_up(lo[i], guide_of(load_png(pre_path(take, i))))
        c = contour(M > 0.5)
        if prev is not None:
            band = cv2.dilate((c | prev_c).astype(np.uint8), BAND) > 0
            diff = np.abs(M - prev)
            band_v.append(float(diff[band].mean()) if band.any() else 0.0)
            all_v.append(float(diff.mean()))
            area_v.append(abs(float((M > 0.5).mean() - (prev > 0.5).mean())) * 100)
        prev, prev_c = M, c
    return dict(band=float(np.mean(band_v)) * 100, all=float(np.mean(all_v)) * 100, area_pct=float(np.mean(area_v)))


@stage
def stage_eval(args):
    """usage: eval [id ...]. Per config: metrics of every teacher frame, flicker of every run, the empty room
    -> cache/eval/<id>.json (alpha values in %, positions in px)."""
    ids = args or list(CONFIGS)
    tname, faces = teacher_name(), load_faces()
    (CACHE / "eval").mkdir(exist_ok=True)
    for cid in ids:
        p = CACHE / "eval" / f"{cid}.json"
        if p.exists():
            print(f"{cid}: cached", flush=True)
            continue
        t0, res = time.time(), dict(frames=[], flicker={}, empty={})
        for take in PERSON_TAKES + [DARK]:
            lo, plan = load_masks(cid, take), frame_plan(take)
            for i in plan["samples"]:
                M = guided_up(lo[i], guide_of(load_png(pre_path(take, i))))
                m = frame_metrics(M, teacher_mask(tname, take, i), faces[SHORT[take]].get(i))
                res["frames"].append(dict(take=SHORT[take], idx=i, group=group_of(take, i), **m))
            for name, (a, b) in plan["runs"].items():
                res["flicker"][f"{SHORT[take]}_{name}"] = flicker_run(lo, take, a, b)
        lo = load_masks(cid, EMPTY)
        n = n_frames(EMPTY)
        low = [float((m.astype(np.float32) > 0.5).mean()) * 100 for m in lo.values()]
        hi, soft = [], []
        for i in range(0, n, EMPTY_STEP):
            M = guided_up(lo[i], guide_of(load_png(pre_path(EMPTY, i))))
            hi.append(float((M > 0.5).mean()) * 100)
            soft.append(float(M.mean()) * 100)
        res["empty"] = dict(lowres_mean_pct=float(np.mean(low)), lowres_max_pct=float(np.max(low)),
                            fg_mean_pct=float(np.mean(hi)), fg_max_pct=float(np.max(hi)), soft_mean_pct=float(np.mean(soft)))
        p.write_text(json.dumps(res))
        fr = res["frames"]
        print(f"{cid}: {time.time() - t0:.0f}s  IoU {np.mean([f['iou'] for f in fr]):.3f}  "
              f"shoulder {np.mean([f['shoulder_recall'] for f in fr if 'shoulder_recall' in f]):.3f}  "
              f"empty {res['empty']['fg_mean_pct']:.2f}%  {mem_note()}", flush=True)
        os.sync()


# --- stage: cost --------------------------------------------------------------------------------------------------
# What the IRON stack has (npu/kernels): dense conv 3x3 stride 1/2, 1x1, depthwise 3x3 stride 1, max/avg pooling, add
# (with a fused nearest x2 upsample of one operand), the requantize step (relu / relu6 as a clamp). The user's list:
# conv, depthwise conv, add, relu/relu6, sigmoid, pooling.
OPS_OK = {"Conv", "Add", "Relu", "Sigmoid", "MaxPool", "AveragePool", "GlobalAveragePool"}
OPS_GLUE = {"Concat", "Slice", "Split", "Pad", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Identity",
            "Cast", "Constant", "ConstantOfShape", "Shape", "Gather", "Expand", "Mul", "Sub", "Div", "Neg", "Clip",
            "Ceil", "Floor", "Range", "Equal", "Where", "Max", "Min", "Abs"}
CONV_OK = {"1x1s1", "1x1s2", "3x3s1", "3x3s2", "dw3x3s1"}


def pin_inputs(m, shapes):
    """Fix every graph input to a concrete shape (a `downsample_ratio` input becomes the constant 1.0)."""
    import onnx
    from onnx import numpy_helper
    g = m.graph
    for vi in list(g.input):
        if vi.name in {i.name for i in g.initializer}:
            continue
        if vi.name == "downsample_ratio":
            g.initializer.append(numpy_helper.from_array(np.array([1.0], np.float32), "downsample_ratio"))
            g.input.remove(vi)
            continue
        dims = vi.type.tensor_type.shape
        del dims.dim[:]
        for d in shapes[vi.name]:
            dims.dim.add().dim_value = int(d)
    for o in g.output:  # outputs follow from shape inference
        del o.type.tensor_type.shape.dim[:]
    return m


def analyse(cid, shapes, path=None):
    """Parameters, MACs (conv / conv-transpose / matmul), op types and conv forms of one config at its input size."""
    import onnx
    from collections import Counter
    path = path or MODELS / CONFIGS[cid][1]
    m = pin_inputs(onnx.load(str(path)), shapes)
    tmp = Path("/tmp") / f"segcost_{cid}_{Path(path).stem}.onnx"
    onnx.save(m, str(tmp))
    del m
    gc.collect()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # constant folding + conv/bn fusion
    so.optimized_model_filepath = str(tmp.with_suffix(".opt.onnx"))
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
    raw = onnx.load(str(tmp))
    ops_raw = Counter(n.op_type for n in raw.graph.node)
    del raw
    m = onnx.load(str(tmp.with_suffix(".opt.onnx")))
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
    g = m.graph
    shp = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        d = vi.type.tensor_type.shape.dim
        shp[vi.name] = [x.dim_value if x.HasField("dim_value") else None for x in d]
    params, wshape = 0, {}
    for t in g.initializer:
        wshape[t.name] = list(t.dims)
        if t.data_type in (1, 10, 11):
            params += int(np.prod(t.dims)) if t.dims else 1
    for n in g.node:  # weights held in Constant nodes
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and a.t.data_type in (1, 10, 11):
                    wshape[n.output[0]] = list(a.t.dims)
                    if int(np.prod(a.t.dims) if a.t.dims else 1) > 16:
                        params += int(np.prod(a.t.dims))
    macs = dict(total=0, dw=0, conv1x1=0, conv3x3=0, convk=0, convt=0, matmul=0)
    forms, gaps = Counter(), 0
    for n in g.node:
        if n.op_type == "Conv":
            w, out = wshape.get(n.input[1]), shp.get(n.output[0])
            at = {a.name: a for a in n.attribute}
            k = list(at["kernel_shape"].ints) if "kernel_shape" in at else (w[2:] if w else [])
            st = list(at["strides"].ints) if "strides" in at else [1, 1]
            grp = at["group"].i if "group" in at else 1
            dil = list(at["dilations"].ints) if "dilations" in at else [1, 1]
            if not w or not out or None in out:
                gaps += 1
                continue
            mac = int(np.prod(out)) * w[1] * int(np.prod(w[2:]))
            dw = grp > 1 and w[1] == 1
            forms[("dw" if dw else (f"g{grp}" if grp > 1 else "")) + f"{k[0]}x{k[1]}s{st[0]}" + ("d" + str(dil[0]) if dil[0] > 1 else "")] += 1
            macs["total"] += mac
            macs["dw" if dw else "conv1x1" if k == [1, 1] else "conv3x3" if k == [3, 3] else "convk"] += mac
        elif n.op_type == "ConvTranspose":
            w, x = wshape.get(n.input[1]), shp.get(n.input[0])
            if not w or not x or None in x:
                gaps += 1
                continue
            mac = int(np.prod(x)) * w[1] * int(np.prod(w[2:]))
            macs["total"] += mac
            macs["convt"] += mac
            forms[f"convT{w[2]}x{w[3]}"] += 1
        elif n.op_type in ("MatMul", "Gemm"):
            a, out = shp.get(n.input[0]), shp.get(n.output[0])
            if not a or not out or None in a or None in out:
                gaps += 1
                continue
            mac = int(np.prod(out)) * a[-1]
            macs["total"] += mac
            macs["matmul"] += mac
    ops = Counter(n.op_type for n in g.node)
    for f in (tmp, tmp.with_suffix(".opt.onnx")):
        f.unlink(missing_ok=True)
    return dict(params=params, macs=macs, ops=dict(ops), ops_raw=dict(ops_raw), conv_forms=dict(forms), shape_gaps=gaps)


def port_flags(ops, forms):
    """The ops / conv forms our IRON stack lacks, with a rough effort class."""
    new = {o: c for o, c in ops.items() if o not in OPS_OK and o not in OPS_GLUE}
    glue = {o: c for o, c in ops.items() if o in OPS_GLUE and o not in {"Constant", "Shape", "Identity"}}
    conv_new = {f: c for f, c in forms.items() if f not in CONV_OK}
    return dict(needs_kernel=new, glue=glue, conv_forms_missing=conv_new)


def bench(r, x, threads, budget_s=8.0):
    """ORT CPU latency and CPU time per frame at a 30 fps cadence (saturated when the model is slower than that)."""
    feeds = r.feeds(x)

    def step():
        outs = r.sess.run(None, feeds)
        r.post(outs)
        if r.kind == "rvm":
            feeds.update(r.rec)

    for _ in range(3):
        step()
    t = time.perf_counter()
    step()
    one = time.perf_counter() - t
    n = int(np.clip(budget_s / max(one, 1 / 30), 6, 60))
    lat = []
    ru0, w0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    nxt = w0
    for _ in range(n):
        t = time.perf_counter()
        step()
        lat.append((time.perf_counter() - t) * 1e3)
        nxt += 1 / 30
        time.sleep(max(0.0, nxt - time.perf_counter()))
    ru1, wall = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter() - w0
    cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
    a = np.array(lat)
    return dict(threads=threads, n=n, p50_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)),
                cpu_ms_per_frame=cpu / n * 1e3, cpu_pct_of_one_core_at_30fps=cpu / wall * 100 if wall else None,
                keeps_30fps=bool(np.percentile(a, 95) < 1e3 / 30))


class _StaticFeeds:
    """What `bench` needs from a model that is one fixed ORT call."""
    kind = "static"

    def __init__(self, sess, feeds):
        self.sess, self._f = sess, feeds

    def feeds(self, x):
        return self._f

    def post(self, outs):
        return None


def cost_litematte(cid, path_out):
    """LiteMatte's two ONNX exports (stage export_litematte): the segmentation net per frame at the 176x96 grid, the
    mapping net once per MAPPING_REFRESH (150) passes. The ROI's hi-res states run a 256x144 grid (1.9x the pixels)."""
    seg, mp = MODELS / "litematte/segmentation_176x96.onnx", MODELS / "litematte/mapping_176x96.onnx"
    rng = np.random.default_rng(0)
    f_seg = {"bgrm": rng.uniform(-1, 1, (1, 4, 96, 176)).astype(np.float32), "mm_w": rng.normal(0, 1, (1, 208, 1, 1)).astype(np.float32)}
    f_map = {"bgr": rng.uniform(-1, 1, (1, 3, 96, 176)).astype(np.float32)}
    res = dict(id=cid, family=CONFIGS[cid][0], file=CONFIGS[cid][1], size_hw=list(CONFIGS[cid][2]), ort={}, mapping=dict(ort={}))
    for thr in (2, 4):
        res["ort"][f"threads{thr}"] = bench(_StaticFeeds(ort_session(seg, thr, spin=False), f_seg), None, thr)
        res["mapping"]["ort"][f"threads{thr}"] = bench(_StaticFeeds(ort_session(mp, thr, spin=False), f_map), None, thr)
        gc.collect()
    res.update(analyse(cid, {"bgrm": (1, 4, 96, 176), "mm_w": (1, 208, 1, 1)}, seg))
    am = analyse(cid, {"bgr": (1, 3, 96, 176)}, mp)
    res["mapping"].update(params=am["params"], macs=am["macs"], ops=am["ops"])
    res["flags"] = port_flags(res["ops"], res["conv_forms"])
    res["note"] = "segmentation net per frame; the mapping net runs every 150 passes and is not in params/macs/ort above"
    path_out.write_text(json.dumps(res))
    o2, o4 = res["ort"]["threads2"], res["ort"]["threads4"]
    print(f"{cid}: {res['macs']['total'] / 1e9:.3f} GMAC {res['params'] / 1e6:.2f} M  ORT 2t {o2['p50_ms']:.1f} ms  4t {o4['p50_ms']:.1f} ms  "
          f"mapping {res['mapping']['macs']['total'] / 1e9:.3f} GMAC  gaps {res['shape_gaps']}  {mem_note()}", flush=True)
    os.sync()


@stage
def stage_export_litematte(args):
    """Export LiteMatte's networks to ONNX at the 1080p grid (176x96) for the op / MAC / ORT analysis and check them
    against PyTorch on a real frame. Needs torch: run with the bench venv (~/.cache/clearvideo/venv)."""
    import torch
    pipe = lite_pipeline()
    net, out = pipe.net, MODELS / "litematte"
    seg_in = (torch.zeros(1, 4, 96, 176), torch.zeros(1, 208, 1, 1))
    map_in = (torch.zeros(1, 3, 96, 176),)
    torch.onnx.export(net.segmentation, seg_in, str(out / "segmentation_176x96.onnx"), input_names=["bgrm", "mm_w"], output_names=["mask"], opset_version=17, dynamo=False)
    torch.onnx.export(net.mapping, map_in, str(out / "mapping_176x96.onnx"), input_names=["bgr"], output_names=["mm_w"], opset_version=17, dynamo=False)
    from litematte.pipeline import sample_grid, to_bgr
    bgr = to_bgr(torch.from_numpy(sample_grid(load_png(pre_path(LONG["t235558"], 34)), 176, 96)).permute(2, 0, 1)[None])
    with torch.no_grad():
        mm = net.mapping(bgr)
        y = net.segmentation(torch.cat([bgr, torch.zeros(1, 1, 96, 176)], 1), mm)
    s_m, s_s = ort_session(out / "mapping_176x96.onnx", 2), ort_session(out / "segmentation_176x96.onnx", 2)
    mm_o = s_m.run(None, {"bgr": bgr.numpy()})[0]
    y_o = s_s.run(None, {"bgrm": torch.cat([bgr, torch.zeros(1, 1, 96, 176)], 1).numpy(), "mm_w": mm.numpy()})[0]
    print(f"onnx vs torch: mapping max abs diff {np.abs(mm_o - mm.numpy()).max():.2e}, segmentation {np.abs(y_o - y.numpy()).max():.2e}", flush=True)
    os.sync()


@stage
def stage_cost(args):
    """usage: cost [id ...] -> cache/cost/<id>.json: params, MACs, op types, ORT CPU ms at 2 and 4 threads."""
    ids = args or list(CONFIGS)
    (CACHE / "cost").mkdir(exist_ok=True)
    img = load_png(pre_path(LONG["t235558"], 34))
    for cid in ids:
        p = CACHE / "cost" / f"{cid}.json"
        if p.exists():
            print(f"{cid}: cached", flush=True)
            continue
        if CONFIGS[cid][3] == "litematte":
            cost_litematte(cid, p)
            continue
        res = dict(id=cid, family=CONFIGS[cid][0], file=CONFIGS[cid][1], size_hw=list(CONFIGS[cid][2]))
        runs = {}
        for thr in (2, 4):
            r = Runner(cid, thr, spin=False)
            x = prep(r.kind, img, r.h, r.w)
            if thr == 2:  # the input shapes of the analysis, incl. the recurrent states of the first call's outputs
                shapes = {r.names[0]: x.shape}
                if r.kind == "rvm":
                    outs = r.sess.run(None, r.feeds(x))
                    shapes.update({"r1i": outs[2].shape, "r2i": outs[3].shape, "r3i": outs[4].shape, "r4i": outs[5].shape})
            runs[f"threads{thr}"] = bench(r, x, thr)
            del r
            gc.collect()
        res["ort"] = runs
        res.update(analyse(cid, shapes))
        res["flags"] = port_flags(res["ops"], res["conv_forms"])
        p.write_text(json.dumps(res))
        o2, o4 = runs["threads2"], runs["threads4"]
        print(f"{cid}: {res['macs']['total'] / 1e9:.2f} GMAC {res['params'] / 1e6:.2f} M  ORT 2t {o2['p50_ms']:.1f} ms  4t {o4['p50_ms']:.1f} ms  "
              f"gaps {res['shape_gaps']}  {mem_note()}", flush=True)
        os.sync()


# --- stage: rvm_diag ----------------------------------------------------------------------------------------------
DIAG_RATIOS = [0.125, 0.2, 0.25, 0.375, 0.5, 0.75]
DIAG_FROM, DIAG_WARM_MIN, DIAG_TO = 4, 20, 50  # the stream starts at the first teacher frame; scored from frame 20 on


def rvm_native(sess, img, ratio, rec):
    """The earlier subject-lift test's call: the 1080p frame in, `downsample_ratio` = ratio, state carried."""
    x = np.ascontiguousarray(img.astype(np.float32).transpose(2, 0, 1)[None] / 255)
    outs = sess.run(None, {"src": x, "downsample_ratio": np.array([ratio], np.float32), **rec})
    return outs[1][0, 0], dict(zip(("r1i", "r2i", "r3i", "r4i"), outs[2:6]))


@stage
def stage_rvm_diag(args):
    """Why did the subject-lift test lose the shoulders? RVM on the teacher frames of the lit takes: the earlier
    test's call (1080p in, ratio 0.25, state kept), then one change at a time. -> seg/rvm_diag.json"""
    tname, faces = teacher_name(), load_faces()
    sess = ort_session(MODELS / RVM, THREADS)
    zero = {n: np.zeros((1, 1, 1, 1), np.float32) for n in ("r1i", "r2i", "r3i", "r4i")}
    res = {}  # variant -> list of frame metric dicts
    show = LONG["t235558"]  # the take of the earlier sheet; its masks are kept for the figure
    store = {}

    def score(name, take, i, M):
        G = teacher_mask(tname, take, i)
        m = frame_metrics(M, G, faces[SHORT[take]].get(i))
        res.setdefault(name, []).append(dict(take=SHORT[take], idx=i, **m))
        if take == show and i in (DIAG_FROM, 34):
            store[(name, i)] = (M > 0.5)

    t_native = {}
    for take in PERSON_TAKES:
        samples = [i for i in frame_plan(take)["samples"] if DIAG_FROM <= i < DIAG_TO]
        idx = range(DIAG_FROM, max(samples) + 1)
        imgs = {}
        for ratio in DIAG_RATIOS:
            rec, t0 = zero, time.time()
            for i in idx:
                img = imgs.get(i)
                if img is None:
                    img = load_png(pre_path(take, i))
                    if ratio == DIAG_RATIOS[0]:
                        imgs[i] = img
                pha, rec = rvm_native(sess, img, ratio, rec)
                if i in samples:
                    if i == DIAG_FROM and ratio == 0.25:  # first call, zero state
                        score("native_r0.25_cold_first_frame", take, i, pha)
                    if i >= DIAG_WARM_MIN:
                        score(f"native_r{ratio}", take, i, pha)
            t_native.setdefault(ratio, []).append((time.time() - t0) / len(idx) * 1e3)
            print(f"{SHORT[take]} native r={ratio}: {t_native[ratio][-1]:.0f} ms/frame  {mem_note()}", flush=True)
        for h, w in ((216, 384), (270, 480), (288, 512), (360, 640)):  # area-averaged low-res input, ratio 1, guided up
            rec = zero
            for i in idx:
                img = imgs.get(i)
                if img is None:
                    img = load_png(pre_path(take, i))
                x = np.ascontiguousarray(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32).transpose(2, 0, 1)[None] / 255)
                outs = sess.run(None, {"src": x, "downsample_ratio": np.array([1.0], np.float32), **rec})
                rec = dict(zip(("r1i", "r2i", "r3i", "r4i"), outs[2:6]))
                if i in samples and i >= DIAG_WARM_MIN:
                    score(f"area_{w}x{h}_r1_guided", take, i, guided_up(outs[1][0, 0], guide_of(img)))
                    score(f"area_{w}x{h}_r1_bilinear_only", take, i, cv2.resize(outs[1][0, 0], (W, H), interpolation=cv2.INTER_LINEAR))
        del imgs
        gc.collect()
    summary = {}
    for name, rows in res.items():
        keys = ("iou", "shoulder_recall", "bf3", "bf8", "hair_f3", "holes_pct")
        summary[name] = {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}
        summary[name]["n"] = len(rows)
    out = dict(summary=summary, native_ms_per_frame={str(k): float(np.mean(v)) for k, v in t_native.items()}, frames=res,
               settings="1080p pre-chain frame, RGB [0,1], recurrent state kept, scored vs the teacher on frames 20-49 of the 4 lit takes")
    (OUT / "rvm_diag.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(CACHE / "rvm_diag_masks.npz", **{f"{n}|{i}": m for (n, i), m in store.items()})
    print(f"{'variant':36s} {'IoU':>6s} {'shoulder':>8s} {'bf3':>6s} {'hair f3':>7s} {'holes%':>6s}")
    for name, s in summary.items():
        print(f"{name:36s} {s['iou']:6.3f} {s['shoulder_recall']:8.3f} {s['bf3']:6.3f} {s['hair_f3']:7.3f} {s['holes_pct']:6.2f}")
    os.sync()


# --- summaries and ranking ----------------------------------------------------------------------------------------
def mean_of(rows, k):
    v = [r[k] for r in rows if k in r]
    return float(np.mean(v)) if v else None


def summarise(cid):
    """Group means of the per-frame metrics, flicker, empty room of one config (from cache/eval)."""
    e = json.loads((CACHE / "eval" / f"{cid}.json").read_text())
    fr = e["frames"]
    groups = {"all": fr, **{g: [r for r in fr if r["group"] == g] for g in ("lit", "dark_still", "dark_motion")}}
    keys = ("iou", "bf3", "bf8", "shoulder_recall", "hair_f3", "hair_f8", "holes_pct", "fg_pct")
    out = {g: {k: mean_of(rows, k) for k in keys} for g, rows in groups.items()}
    fl = e["flicker"]
    lit = [fl[f"{SHORT[t]}_still"] for t in PERSON_TAKES]
    out["flicker"] = dict(
        still_lit_band=float(np.mean([f["band"] for f in lit])), still_lit_all=float(np.mean([f["all"] for f in lit])),
        still_lit_area_pct=float(np.mean([f["area_pct"] for f in lit])),
        still_dark_band=fl["dark_still"]["band"], still_dark_area_pct=fl["dark_still"]["area_pct"],
        motion_dark_band=fl["dark_motion"]["band"], motion_dark_area_pct=fl["dark_motion"]["area_pct"])
    out["empty"] = e["empty"]
    return out


RANK_METRICS = [  # name, getter, higher is better
    ("iou", lambda s: s["all"]["iou"], True),
    ("bf3", lambda s: s["all"]["bf3"], True),
    ("shoulder_recall", lambda s: s["all"]["shoulder_recall"], True),
    ("hair_f3", lambda s: s["all"]["hair_f3"], True),
    ("holes_pct", lambda s: s["all"]["holes_pct"], False),
    ("flicker_still", lambda s: (s["flicker"]["still_lit_band"] + s["flicker"]["still_dark_band"]) / 2, False),
    ("iou_dark_motion", lambda s: s["dark_motion"]["iou"], True),  # flicker on the motion run is set by the motion itself
    ("empty_fg", lambda s: s["empty"]["fg_mean_pct"], False),
]


def ranking(ids=None):
    """[(id, mean rank over RANK_METRICS, {metric: rank})] best first. Rank 1 = best on that metric."""
    ids = ids or [c for c in CONFIGS if (CACHE / "eval" / f"{c}.json").exists()]
    sm = {c: summarise(c) for c in ids}
    ranks = {c: {} for c in ids}
    for name, get, hi in RANK_METRICS:
        order = sorted(ids, key=lambda c: -get(sm[c]) if hi else get(sm[c]))
        for r, c in enumerate(order, 1):
            ranks[c][name] = r
    return sorted(((c, float(np.mean(list(ranks[c].values()))), ranks[c]) for c in ids), key=lambda t: t[1])


def family_best(order):
    """The best-ranked config of every family, in rank order."""
    seen, out = set(), []
    for cid, *_ in order:
        fam = CONFIGS[cid][0]
        if fam not in seen:
            seen.add(fam)
            out.append(cid)
    return out


@stage
def stage_rvm_fig(args):
    """seg/rvm_shoulders.png: the teacher frame of the earlier sheet's take with RVM at several downsample ratios and
    with area-averaged low-res input. Green = agrees with the teacher, cyan = the teacher's person that RVM drops,
    magenta = RVM's person that the teacher does not have."""
    z = np.load(CACHE / "rvm_diag_masks.npz")
    take, i = LONG["t235558"], 34
    frame = load_png(pre_path(take, i))
    G = teacher_mask(teacher_name(), take, i)
    face = load_faces()["t235558"][i]
    sh = regions(face)[0]

    def tile(label, P):
        out = frame.astype(np.float32) * 0.45
        both, miss, extra = P & G, G & ~P, P & ~G
        for m, col in ((both, (60, 255, 60)), (miss, (0, 230, 255)), (extra, (255, 0, 255))):
            out[m] = out[m] * 0.4 + np.array(col, np.float32) * 0.6
        y0, y1, x0, x1 = sh
        rec = np.logical_and(P[y0:y1, x0:x1], G[y0:y1, x0:x1]).sum() / G[y0:y1, x0:x1].sum()
        t = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (int(x0 / 3), int(y0 / 3)), (int(x1 / 3) - 1, int(y1 / 3) - 1), (255, 255, 255), 1)
        put(t, label, (6, 20), 0.5)
        put(t, f"shoulder recall {rec:.3f}", (6, 42), 0.5, (255, 255, 0))
        return t

    names = [("native_r0.125", "1080p in, r=0.125"), ("native_r0.2", "1080p in, r=0.2"), ("native_r0.25", "1080p in, r=0.25 (earlier test)"),
             ("native_r0.375", "1080p in, r=0.375"), ("native_r0.5", "1080p in, r=0.5"), ("native_r0.75", "1080p in, r=0.75"),
             ("area_384x216_r1_guided", "area 384x216, r=1, guided"), ("area_512x288_r1_guided", "area 512x288, r=1, guided"),
             ("area_640x360_r1_guided", "area 640x360, r=1, guided")]
    tiles = [tile("teacher (BiRefNet)", G)] + [tile("RVM " + lab, z[f"{n}|{i}"]) for n, lab in names if f"{n}|{i}" in z.files]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]
    cv2.imwrite(str(OUT / "rvm_shoulders.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    os.sync()


# --- stage: ema ---------------------------------------------------------------------------------------------------
EMA_A = 0.5  # weight of the new low-res mask in the temporal filter m' = a m + (1 - a) m'_prev


@stage
def stage_ema(args):
    """usage: ema [id ...] (default: the best config of the top 4 families). Flicker of the runs with a one-tap
    temporal filter on the low-res masks (what a GPU pass before the guided upsample would give). -> cache/ema/<id>.json"""
    ids = args or family_best(ranking())[:4]
    (CACHE / "ema").mkdir(exist_ok=True)
    for cid in ids:
        p = CACHE / "ema" / f"{cid}.json"
        if p.exists():
            continue
        res = {}
        for take in PERSON_TAKES[2:3] + [DARK]:  # one lit take (the earlier sheet's) and the dark take
            lo, plan = load_masks(cid, take), frame_plan(take)
            for name, (a, b) in plan["runs"].items():
                s, sm = None, {}
                for i in range(a, b):
                    m = lo[i].astype(np.float32)
                    s = m if s is None else EMA_A * m + (1 - EMA_A) * s
                    sm[i] = s
                res[f"{SHORT[take]}_{name}"] = dict(raw=flicker_run(lo, take, a, b), ema=flicker_run(sm, take, a, b))
        p.write_text(json.dumps(dict(alpha=EMA_A, runs=res)))
        print(cid + ": " + "  ".join(f"{k} {v['raw']['band']:.2f}->{v['ema']['band']:.2f}" for k, v in res.items()), flush=True)
        os.sync()


# --- stage: sheets / videos ---------------------------------------------------------------------------------------
def blur_preview(frame, M, bg):
    a = M[..., None]
    return (frame.astype(np.float32) * a + bg.astype(np.float32) * (1 - a) + 0.5).astype(np.uint8)


def put(img, text, org=(6, 20), scale=0.5, col=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def crop_at(img, cx, cy, w=400, h=300):
    x0, y0 = int(np.clip(cx - w // 2, 0, W - w)), int(np.clip(cy - h // 2, 0, H - h))
    return img[y0:y0 + h, x0:x0 + w]


def crop_centres(face):
    fx, fy, fw, fh = face
    return (fx - 0.55 * fw, fy + 1.30 * fh), (fx + 0.5 * fw, fy - 0.15 * fh)  # left shoulder, top of the head


def contour_lines(img, mask, col, size, thick=1):
    m = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, col, thick)


def sheet_row(label, frame, bg, M, face, G):
    """overlay (mask tint, model contour yellow, teacher contour green) | blur preview | shoulder 1:1 | hair 1:1"""
    ov = cv2.resize(frame, (533, 300), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.resize(M, (533, 300), interpolation=cv2.INTER_AREA)[..., None]
    ov = (ov * (1 - 0.55 * a) + np.array([255, 40, 40], np.float32) * 0.55 * a).astype(np.uint8)
    if G is not None:
        contour_lines(ov, G, (0, 255, 0), (533, 300))
    contour_lines(ov, M > 0.5, (255, 255, 0), (533, 300))
    put(ov, label)
    prev = blur_preview(frame, M, bg)
    pv = cv2.resize(prev, (533, 300), interpolation=cv2.INTER_AREA)
    cells = [ov, pv]
    for c in crop_centres(face) if face else [(W / 2, H * 0.8), (W / 2, H * 0.3)]:
        cr = crop_at(prev, *c).copy()
        if G is not None:
            x0, y0 = int(np.clip(c[0] - 200, 0, W - 400)), int(np.clip(c[1] - 150, 0, H - 300))
            cs, _ = cv2.findContours(G[y0:y0 + 300, x0:x0 + 400].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(cr, cs, -1, (0, 255, 0), 1)
        cells.append(cr)
    return np.hstack(cells)


def sheet_frames():
    d = frame_plan(DARK)
    return {"sheet_t143831": (PERSON_TAKES[0], frame_plan(PERSON_TAKES[0])["samples"][7]),
            "sheet_t145214": (PERSON_TAKES[1], frame_plan(PERSON_TAKES[1])["samples"][7]),
            "sheet_t235558": (PERSON_TAKES[2], frame_plan(PERSON_TAKES[2])["samples"][7]),
            "sheet_t012544": (PERSON_TAKES[3], frame_plan(PERSON_TAKES[3])["samples"][7]),
            "sheet_empty": (EMPTY, 30), "sheet_dark": (DARK, d["still_samples"][7]),
            "sheet_dark_motion": (DARK, d["motion_samples"][7])}


@stage
def stage_sheets(args):
    """seg/sheet_<take>.png: one row per model (its best input size): mask overlay, blur preview, shoulder and hair 1:1."""
    ids = family_best(ranking())
    tname, faces = teacher_name(), load_faces()
    for name, (take, i) in sheet_frames().items():
        frame = load_png(pre_path(take, i))
        guide, bg = guide_of(frame), cv2.GaussianBlur(frame, (0, 0), BLUR_SIGMA)
        face = faces.get(SHORT[take], {}).get(i)
        G = teacher_mask(tname, take, i) if take != EMPTY else None
        rows = []
        if G is not None:
            A = cv2.imread(str(teacher_path(tname, take, i)), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
            rows.append(sheet_row(f"teacher BiRefNet-{tname}", frame, bg, A, face, G))
        for cid in ids:
            M = guided_up(load_masks(cid, take)[i], guide)
            lab = f"{CONFIGS[cid][0]} {CONFIGS[cid][2][1]}x{CONFIGS[cid][2][0]}  fg {100 * (M > 0.5).mean():.1f}%"
            if G is not None:
                lab += f"  IoU {np.logical_and(M > 0.5, G).sum() / np.logical_or(M > 0.5, G).sum():.3f}"
            rows.append(sheet_row(lab, frame, bg, M, face, G))
        sheet = np.vstack(rows)
        cv2.imwrite(str(OUT / f"{name}.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"{name}: {take} frame {i}  {sheet.shape[1]}x{sheet.shape[0]}  {mem_note()}", flush=True)
        os.sync()


VIDEO_SEGMENTS = [("lit still", PERSON_TAKES[2], 10, 10 + RUN_LEN), ("dark still", DARK, 200, 200 + RUN_LEN)]


@stage
def stage_videos(args):
    """seg/flicker_<id>.mp4 for the top 3 families (or the ids given): lit still, dark still, dark motion, 3x slow-mo.
    Left: blur preview; right: the hair edge and the left shoulder at 1:1 (shown 2x)."""
    cv2.setNumThreads(THREADS - 2)  # ffmpeg's x264 gets 2 of the 6
    ids = args or family_best(ranking())[:3]
    faces = load_faces()
    mrun = json.loads((CACHE / "dark_motion_run.json").read_text())["start"]
    segs = VIDEO_SEGMENTS + [("dark motion", DARK, mrun, mrun + RUN_LEN)]
    for cid in ids:
        p = OUT / f"flicker_{cid}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", "1920x540", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                               "-threads", "2", str(p)], stdin=subprocess.PIPE)
        for label, take, a, b in segs:
            lo = load_masks(cid, take)
            face = faces[SHORT[take]].get(a) or next(iter(faces[SHORT[take]].values()))
            for i in range(a, b):
                frame = load_png(pre_path(take, i))
                M = guided_up(lo[i], guide_of(frame))
                prev = blur_preview(frame, M, cv2.GaussianBlur(frame, (0, 0), BLUR_SIGMA))
                left = cv2.resize(prev, (960, 540), interpolation=cv2.INTER_AREA)
                put(left, f"{CONFIGS[cid][0]} {CONFIGS[cid][2][1]}x{CONFIGS[cid][2][0]}  |  {label}  frame {i}  (10 fps, 3x slow)", (8, 24), 0.6)
                sh, hr = crop_centres(face)
                strips = [cv2.resize(crop_at(prev, *c, 480, 135), (960, 270), interpolation=cv2.INTER_CUBIC) for c in (hr, sh)]
                ff.stdin.write(np.ascontiguousarray(np.hstack([left, np.vstack(strips)])).tobytes())
        ff.stdin.close()
        ff.wait()
        print(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB", flush=True)
        os.sync()


# --- stage: motion (the background stage's mask timing: bench/background.py) ---------------------------------------
SYNTH = ["multi-synth-a", "multi-synth-b", "multi-synth-c"]
MOTION_TAKES = PERSON_TAKES + [DARK] + SYNTH
MOTION_START = {DARK: DARK_RANGE[0]}  # where the pre-chain run starts: the frame cache's start
MOTION_KEEP = {DARK: 150}  # the dark take's frames before this are warm-up only


def motion_dir(take):
    return CACHE / "motion" / take


def motion_frames(take):
    """(start, keep, stop): the pre-chain runs over start..stop-1, the frames keep..stop-1 are kept."""
    if take in SYNTH:
        stop = json.loads((CLIPS / take / "events.json").read_text())["frames"]
    else:
        stop = DARK_RANGE[1] if take == DARK else n_frames(take)
    start = MOTION_START.get(take, 0)
    return start, MOTION_KEEP.get(take, start), stop


@stage
def stage_motion(args):
    """usage: motion [take ...]. Per take: the pre-chain again (AdaptiveDenoise from the frame cache's start; its frames
    must equal the cache's; takes without a cache, multi-synth-*, are added to it), its gated flow at the mask's texels
    (background.flow_at_mask), the network input and the integer oracle's mask of every kept frame ->
    cache/motion/<take>/: index.json {start, keep, stop, has_flow}, seg_in.npy (N,320,512,3) u8, flow.npy
    (N,320,512,2) f32 (mask pixels, current -> previous; zero where has_flow is false), mask.npy (N,320,512) u8."""
    from numpy.lib.format import open_memmap
    for take in args or MOTION_TAKES:
        d, (start, keep, stop) = motion_dir(take), motion_frames(take)
        if (d / "index.json").exists() and json.loads((d / "index.json").read_text()).get("complete"):
            print(f"{take}: cached", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        (CACHE / "frames" / take).mkdir(parents=True, exist_ok=True)
        n = stop - keep
        seg_in = open_memmap(d / "seg_in.npy", "w+", np.uint8, (n, B.SEG_H, B.SEG_W, 3))
        flow = open_memmap(d / "flow.npy", "w+", np.float32, (n, B.SEG_H, B.SEG_W, 2))
        has_flow, written, t0 = [], 0, time.time()
        den = chains.AdaptiveDenoise()
        for i, f in stream_frames(take_clip(take), start, stop):
            ctx = {}
            x = den(f.astype(np.float32) / 255, ctx)
            pre = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
            if pre_path(take, i).exists():
                assert np.array_equal(load_png(pre_path(take, i)), pre), f"{take} {i}: the pre-chain differs from the cache"
            else:
                save_png(pre_path(take, i), pre)
                written += 1
            if i >= keep:
                seg_in[i - keep] = B.seg_input(x)
                has_flow.append(ctx["flow"] is not None)
                flow[i - keep] = B.flow_at_mask(ctx["flow"]) if has_flow[-1] else 0
            if (i - start) % 100 == 0:
                print(f"{take}: pre {i - start + 1}/{stop - start}  {time.time() - t0:.0f}s", flush=True)
        assert len(has_flow) == n, (take, len(has_flow), n)
        seg_in.flush()
        flow.flush()
        del seg_in, flow
        np.save(d / "mask.npy", B.oracle_all(d / "seg_in.npy", THREADS,
                                             lambda s: print(f"{take}: {s}  {time.time() - t0:.0f}s", flush=True)))
        (d / "index.json").write_text(json.dumps(dict(take=take, start=start, keep=keep, stop=stop, has_flow=has_flow,
                                                      cache_frames_written=written, complete=True)))
        print(f"{take}: {n} frames in {time.time() - t0:.0f}s ({written} frames added to the frame cache)", flush=True)
        os.sync()


# --- stage: timing ----------------------------------------------------------------------------------------------------
# How the mask's timing costs at moving edges. name -> (rate, late, warp, EMA weight a of a new mask); 1.0 = no EMA.
# "ref" is the reference: the network's own answer for the frame (same frame, no temporal filter).
TIMING_VARIANTS = {
    "ref": ("full", False, False, 1.0),
    "a": ("full", False, False, B.EMA_A),  # (a) same frame, EMA 0.5
    "a_warp": ("full", False, True, B.EMA_A),  # (a) same frame, the EMA's history warped
    "b_raw": ("full", True, False, 1.0),  # (b) one frame late, no EMA
    "b": ("full", True, False, B.EMA_A),  # (b) one frame late, EMA
    "c_raw": ("full", True, True, 1.0),  # (c) one frame late, warped to the frame
    "c": ("full", True, True, B.EMA_A),  # (c) one frame late, EMA, warped
    "d_hold": ("light", True, False, 1.0),  # (d) 15 Hz, one frame late, held
    "d_ema": ("light", True, False, B.EMA_A),  # (d) 15 Hz, one frame late, EMA, held
    "d_warp_raw": ("light", True, True, 1.0),  # (d) 15 Hz, one frame late, warped every frame
    "d_warp": ("light", True, True, B.EMA_A),  # (d) 15 Hz, one frame late, EMA, warped every frame
    "d_same_ema": ("light", False, False, B.EMA_A),  # (d) 15 Hz, same frame (then held), EMA
}
MOVING_PX = 1.0  # a frame is moving when the flow along the reference contour averages at least this (1080p px/frame)
TIMING_SKIP = 3  # the first kept frames of a take (no mask yet in the late variants) are not scored
TIMING_CHUNK = 30


def teacher_any(take, i):
    """The teacher's bool mask of frame i if it has one (the samples, the dark take's two runs), else None."""
    if take in PERSON_TAKES + [DARK] and i in frame_plan(take)["samples"]:
        return teacher_mask(teacher_name(), take, i)
    if take == DARK:
        for run, (a, b) in frame_plan(DARK)["runs"].items():
            if a <= i < b:
                return cv2.imread(str(CACHE / f"teacher_{teacher_name()}_runs" / f"dark_{run}_{i:04d}.png"),
                                  cv2.IMREAD_GRAYSCALE) >= 128
    return None


def simulate(take, variants, upto):
    """background.simulate over the take's kept frames 0..upto-1 (cache/motion): yields (k, {name: z}, flow)."""
    d = motion_dir(take)
    meta = json.loads((d / "index.json").read_text())
    masks, flows = np.load(d / "mask.npy", mmap_mode="r"), np.load(d / "flow.npy", mmap_mode="r")
    yield from B.simulate(masks, flows, meta["has_flow"], meta["keep"], variants, upto)


def _mean_in(x, m):
    """Mean of x where m holds; NaN where nothing does (no person in either frame)."""
    return float(x[m].mean()) if m.any() else float("nan")


def _timing_chunk(job):
    """Scores the kept frames k0..k1-1 of a take (worker): every variant's 1080p alpha against the reference's."""
    take, k0, k1 = job
    cv2.setNumThreads(1)
    keep = json.loads((motion_dir(take) / "index.json").read_text())["keep"]
    rows, prev = [], None
    for k, zs, flow in simulate(take, TIMING_VARIANTS, k1):
        if k < max(k0 - 1, TIMING_SKIP - 1):
            continue
        i = keep + k
        guide = guide_of(load_png(pre_path(take, i)))
        A = {v: B.matte(z, guide) for v, z in zs.items()}
        P = {v: a > 0.5 for v, a in A.items()}
        C = {v: contour(p) for v, p in P.items()}
        if k >= max(k0, TIMING_SKIP):
            dR, cR = dist_to(C["ref"]), C["ref"]
            near = cv2.dilate(cR.astype(np.uint8), BAND) > 0
            mag = np.zeros((H, W), np.float32) if flow is None else B.resample(
                np.hypot(flow[..., 0] * (W / B.SEG_W), flow[..., 1] * (H / B.SEG_H)), W, H)
            G = teacher_any(take, i)
            row = dict(i=i, motion=float(mag[near].mean()) if near.any() else 0.0, var={})
            if G is not None:
                gc_ = contour(G)
                dg = dist_to(gc_)
            for v in TIMING_VARIANTS:
                c, dP = C[v], dist_to(C[v])
                r = dict(iou=float(np.logical_and(P[v], P["ref"]).sum() / max(np.logical_or(P[v], P["ref"]).sum(), 1)))
                bf = boundary_f(c, cR, dP, dR, (1, 3))
                band = cv2.dilate((c | cR).astype(np.uint8), BAND) > 0
                r.update(bf1=bf[1], bf3=bf[3], band=_mean_in(np.abs(A[v] - A["ref"]), band) * 100,
                         chamfer=float(0.5 * (dR[c].mean() + dP[cR].mean())) if c.any() and cR.any() else float("nan"))
                if prev is not None:
                    fb = cv2.dilate((c | prev[1][v]).astype(np.uint8), BAND) > 0
                    r["flicker"] = _mean_in(np.abs(A[v] - prev[0][v]), fb) * 100
                if G is not None:
                    r["iou_t"] = float(np.logical_and(P[v], G).sum() / max(np.logical_or(P[v], G).sum(), 1))
                    r["bf3_t"] = boundary_f(c, gc_, dP, dg, (3,))[3]
                row["var"][v] = r
            rows.append(row)
        prev = (A, C)
    return rows


@stage
def stage_timing(args):
    """usage: timing [take ...]. Every TIMING_VARIANTS mask of every kept frame (cache/motion, from `motion`) through
    the background stage's upsample (background.matte, guided by the cached pre frame), scored against the reference
    (same frame, raw): IoU, boundary F@1/F@3, mean |alpha - ref| in the +-8 px band (%), chamfer distance of the
    contours (px); flicker (band, %) against the variant's previous frame; IoU / F@3 against the teacher where it has
    the frame; `motion` = mean |flow| along the reference contour (1080p px). -> cache/timing/<take>.json, then the
    table (seg/timing.txt)."""
    import multiprocessing as mp
    (CACHE / "timing").mkdir(exist_ok=True)
    for take in args or MOTION_TAKES:
        p = CACHE / "timing" / f"{take}.json"
        if p.exists():
            print(f"{take}: cached", flush=True)
            continue
        n = len(np.load(motion_dir(take) / "mask.npy", mmap_mode="r"))
        jobs = [(take, k0, min(n, k0 + TIMING_CHUNK)) for k0 in range(0, n, TIMING_CHUNK)]
        t0 = time.time()
        with mp.get_context("spawn").Pool(THREADS) as pool:
            rows = [r for part in pool.imap(_timing_chunk, jobs) for r in part]
        p.write_text(json.dumps(rows))
        print(f"{take}: {len(rows)} frames scored in {time.time() - t0:.0f}s", flush=True)
    text = timing_table()
    (OUT / "timing.txt").write_text(text)
    print(text)


def timing_groups():
    """name -> (take, frame filter): the groups the table reports. multi-synth-b and -c hold frozen photos that pop in
    and out (one resize in c): their few "moving" frames are those cuts, not motion."""
    moving = lambda r: r["motion"] >= MOVING_PX  # noqa: E731
    return {"dark motion (420-899), moving": (DARK, lambda r: 420 <= r["i"] and moving(r)),
            "dark still (150-419)": (DARK, lambda r: r["i"] < 420),
            "multi-synth-a, moving (person B crosses at up to 25 px/frame)": (SYNTH[0], moving),
            "multi-synth-b, 'moving' (frozen photos popping in: cuts, not motion)": (SYNTH[1], moving),
            "multi-synth-c, 'moving' (frozen photos popping in, one resize)": (SYNTH[2], moving),
            **{f"{SHORT[t]} (lit), all (no lit take has motion)": (t, lambda r: True) for t in PERSON_TAKES}}


def timing_table():
    rows = {t: json.loads((CACHE / "timing" / f"{t}.json").read_text()) for t in MOTION_TAKES
            if (CACHE / "timing" / f"{t}.json").exists()}
    out = [f"Mask timing vs the same-frame raw mask (`ref`), after the background stage's upsample. Moving: mean |flow| "
           f"along the reference contour >= {MOVING_PX} px/frame. IoU and F are means (IoU p5 = the worst 5 %); band = "
           "mean |alpha - ref| in the +-8 px band (%); chamfer = mean contour distance (px); flicker = band change vs "
           "the previous frame (%); teacher = BiRefNet-portrait where it has the frame (dark: motion samples + the "
           "565-594 run)."]
    keys = [k for k in TIMING_VARIANTS if k != "ref"]
    for g, (take, keep) in timing_groups().items():
        sel = [r for r in rows.get(take, []) if keep(r)]
        if not sel:
            continue
        mot = np.array([r["motion"] for r in sel])
        n_t = sum("iou_t" in r["var"]["ref"] for r in sel)
        out.append(f"\n{g}: {len(sel)} frames, motion median {np.median(mot):.1f} p95 {np.percentile(mot, 95):.1f} px/frame"
                   + (f", {n_t} with the teacher" if n_t else ""))
        out.append(f"  {'variant':11s} {'IoU':>6s} {'IoU p5':>6s} {'F@1':>6s} {'F@3':>6s} {'band%':>6s} {'chamf':>6s} "
                   f"{'flick%':>6s}" + (f" {'IoU t':>6s} {'F@3 t':>6s}" if n_t else ""))
        for v in (["ref"] if n_t else []) + keys:
            m = lambda k: float(np.nanmean([r["var"][v][k] for r in sel if k in r["var"][v]] or [np.nan]))  # noqa: E731
            p5 = float(np.percentile([r["var"][v]["iou"] for r in sel], 5))
            line = (f"  {v:11s} {m('iou'):6.4f} {p5:6.4f} {m('bf1'):6.3f} {m('bf3'):6.3f} {m('band'):6.2f} "
                    f"{m('chamfer'):6.2f} {m('flicker'):6.2f}")
            if n_t:
                line += f" {m('iou_t'):6.4f} {m('bf3_t'):6.3f}"
            out.append(line)
    return "\n".join(out) + "\n"


# --- stage: upsample / bleed (the background stage's matte and blur) ------------------------------------------------
_POST = None


def post_image(pre_u8, face):
    """The final pass's image (ShadowToe output) of a cached pre frame: SVDLUT, MafTone and ShadowToe from fresh state
    (one frame, no history; the scene p95 from the frame's own luma)."""
    global _POST
    if _POST is None:
        _POST = chains.SVDLUT_SHIPPED()
    _POST.e.reset()
    x = pre_u8.astype(np.float32) / 255
    ctx = {"face": face, "scene_p95": float(np.percentile(cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)[::8, ::8, 0], 95))}
    for s in (_POST, chains.MafTone(), chains.ShadowToe()):
        x = s(x, ctx)
    return x


def matte_colour(z, guide):
    """background.matte with the colour guide (He et al.'s 3x3 covariance per texel: 13 box channels, a 3-vector a)
    instead of luma, otherwise the same: LO, box r 2, eps 1e-3, coefficients upsampled bilinearly."""
    p, g = B.resample(z, B.LO_W, B.LO_H), B.mean4(guide)
    g0, g1, g2 = g[..., 0], g[..., 1], g[..., 2]
    m = B.box(np.stack([g0, g1, g2, p, g0 * p, g1 * p, g2 * p, g0 * g0, g0 * g1, g0 * g2, g1 * g1, g1 * g2, g2 * g2], -1))
    m0, m1, m2, mp = m[..., 0], m[..., 1], m[..., 2], m[..., 3]
    v0, v1, v2 = m[..., 4] - m0 * mp, m[..., 5] - m1 * mp, m[..., 6] - m2 * mp
    eps = np.float32(B.GF_EPS)
    s00, s01, s02 = m[..., 7] - m0 * m0 + eps, m[..., 8] - m0 * m1, m[..., 9] - m0 * m2
    s11, s12, s22 = m[..., 10] - m1 * m1 + eps, m[..., 11] - m1 * m2, m[..., 12] - m2 * m2 + eps
    c00, c01, c02 = s11 * s22 - s12 * s12, s02 * s12 - s01 * s22, s01 * s12 - s02 * s11
    c11, c12, c22 = s00 * s22 - s02 * s02, s01 * s02 - s00 * s12, s00 * s11 - s01 * s01
    det = s00 * c00 + s01 * c01 + s02 * c02
    a0, a1, a2 = ((c00 * v0 + c01 * v1 + c02 * v2) / det, (c01 * v0 + c11 * v1 + c12 * v2) / det,
                  (c02 * v0 + c12 * v1 + c22 * v2) / det)
    c = B.resample(B.box(np.stack([a0, a1, a2, mp - (a0 * m0 + a1 * m1 + a2 * m2)], -1)), W, H)
    return np.clip(c[..., 0] * guide[..., 0] + c[..., 1] * guide[..., 1] + c[..., 2] * guide[..., 2] + c[..., 3], 0, 1)


def teacher_set():
    """(take, frame) of every teacher sample of the person takes and the dark take, and the oracle masks (u8 320x512)
    of those frames: from cache/motion where it has them, else run now."""
    out, oracle = [], None
    for take in PERSON_TAKES + [DARK]:
        meta = json.loads((motion_dir(take) / "index.json").read_text())
        masks = np.load(motion_dir(take) / "mask.npy", mmap_mode="r")
        for i in frame_plan(take)["samples"]:
            if meta["keep"] <= i < meta["stop"]:
                m = np.asarray(masks[i - meta["keep"]])
            else:
                oracle = oracle or B.Oracle()
                m = oracle(B.seg_input(load_png(pre_path(take, i)).astype(np.float32) / 255))
            out.append((take, i, m))
    return out


UPSAMPLES = {  # name -> (guide: "pre" | "post", function of (z 320x512 float32, guide) -> 1080p alpha)
    "bilinear": ("pre", lambda z, g: B.resample(z, W, H)),
    "full r8 (seg_eval)": ("pre", lambda z, g: guided_up(z, g)),
    "LO colour (pre)": ("pre", matte_colour),
    "LO luma (pre)": ("pre", B.matte),
    "LO colour (post)": ("post", matte_colour),
    "LO luma (post) = stage": ("post", B.matte),
}


@stage
def stage_upsample(args):
    """The background stage's upsample (background.matte: the guided filter at 1/4 resolution with a luma guide, box r
    2 there, eps 1e-3, its coefficients upsampled bilinearly, guided by the final pass's image) against bilinear,
    seg_eval's full-resolution colour guided filter (r 8), the colour guide at LO, and the pre frame as the guide
    (post_image: the final pass's image), scored against the teacher on its samples: IoU, F@3, F@8, hair F@3, shoulder
    recall (frame_metrics). -> seg/upsample.txt"""
    tname, faces = teacher_name(), load_faces()
    res = {k: {"lit": [], "dark": []} for k in UPSAMPLES}
    t0 = time.time()
    for n, (take, i, m) in enumerate(teacher_set()):
        pre = load_png(pre_path(take, i))
        face = faces[SHORT[take]].get(i)
        guides = {"pre": guide_of(pre), "post": post_image(pre, face)}
        z, G = m.astype(np.float32) / 255, teacher_mask(tname, take, i)
        for k, (g, fn) in UPSAMPLES.items():
            res[k]["dark" if take == DARK else "lit"].append(frame_metrics(fn(z, guides[g]), G, face))
        if n % 10 == 0:
            print(f"upsample {n + 1} frames {time.time() - t0:.0f}s", flush=True)
    cols = ("iou", "bf3", "bf8", "hair_f3", "shoulder_recall")
    lines = ["The 1080p matte of the integer oracle's mask vs the teacher (BiRefNet-portrait) on its samples "
             "(lit: 4 takes x 15, dark: 30). LO = 1/4 resolution (480x270), box r 2 there, eps 1e-3.",
             f"{'upsample':22s} {'group':5s} " + " ".join(f"{c:>9s}" for c in cols)]
    for k, groups in res.items():
        for gname, rows in groups.items():
            lines.append(f"{k:22s} {gname:5s} " + " ".join(f"{mean_of(rows, c):9.4f}" for c in cols))
    text = "\n".join(lines) + "\n"
    (OUT / "upsample.txt").write_text(text)
    print(text)


# The `edge` candidates (background.matte's eps and r, background.remap's lo and hi). The look's steps
# (chains.LOOK["edge"]) are among them.
EDGE_CANDIDATES = {  # name -> (eps, r, lo, hi)
    "remap .5-1": (1e-3, 2, 0.5, 1.0), "remap .4-.9": (1e-3, 2, 0.4, 0.9), "remap .3-.9": (1e-3, 2, 0.3, 0.9),
    "remap .25-.85": (1e-3, 2, 0.25, 0.85), "remap .15-.85": (1e-3, 2, 0.15, 0.85), "today (1e-3, r 2)": (1e-3, 2, 0.0, 1.0),
    "eps 4e-3": (4e-3, 2, 0.0, 1.0), "eps 1.6e-2": (1.6e-2, 2, 0.0, 1.0),
    "r 3": (1e-3, 3, 0.0, 1.0), "r 3, eps 4e-3": (4e-3, 3, 0.0, 1.0), "r 3, eps 1.6e-2": (1.6e-2, 3, 0.0, 1.0),
    "r 4": (1e-3, 4, 0.0, 1.0), "r 4, eps 4e-3": (4e-3, 4, 0.0, 1.0), "r 4, eps 1.6e-2": (1.6e-2, 4, 0.0, 1.0),
}
EDGE_RING = 8  # px on either side of the teacher's contour where a fringe or a choked strand shows


def _edge_job(job):
    """The edge metrics of one teacher frame (worker) for every EDGE_CANDIDATES entry."""
    take, i, m, face = job
    cv2.setNumThreads(1)
    G = teacher_mask(teacher_name(), take, i)
    guide = guide_of(load_png(pre_path(take, i)))
    z = m.astype(np.float32) / 255
    d_out = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, 3)  # background pixels: distance to the person
    d_in = cv2.distanceTransform(G.astype(np.uint8), cv2.DIST_L2, 3)
    ring_out, ring_in = (~G) & (d_out <= EDGE_RING), G & (d_in <= EDGE_RING)
    boxes = dict(zip(("shoulder", "hair"), regions(face)))
    base, leaks, out = {}, {}, {}
    for name, (eps, rad, lo, hi) in EDGE_CANDIDATES.items():
        gf = (eps, rad)
        if gf not in base:  # the blur's weights and its bleed depend on the filter only: the remap is the composite's
            base[gf] = B.matte(z, guide, eps, rad)
            halo = (base[gf] < 0.05) & (dist_to(contour(base[gf] > 0.5)) <= BLEED_RING)
            leaks[gf] = _mean_in(B.leak(base[gf], chains.LOOK["blur"][2], 2), halo) * 100
        a = B.remap(base[gf], lo, hi)
        r = frame_metrics(a, G, face)
        for part, (y0, y1, x0, x1) in boxes.items():
            sel = np.zeros_like(G)
            sel[y0:y1, x0:x1] = True
            r[f"fringe_{part}"] = _mean_in(a, ring_out & sel) * 100  # the original background shown outside the person
            r[f"loss_{part}"] = _mean_in(1 - a, ring_in & sel) * 100  # the person replaced inside its edge
        r["width"] = float(((a > 0.05) & (a < 0.95)).sum() / max(int(contour(a > 0.5).sum()), 1))
        r["bleed"] = leaks[gf]
        out[name] = r
    return take, out


@stage
def stage_edge(args):
    """The look's `edge` candidates (EDGE_CANDIDATES: the guided filter's eps, the choke remap) on the teacher samples
    (lit takes, dark take; the pre frame as the guide): IoU and F@3 vs the teacher, hair F@3, shoulder recall, the
    fringe (mean alpha of the background within EDGE_RING px outside the teacher's contour, %) and the loss (mean
    1 - alpha of the person within EDGE_RING px inside it, %) in the hair and shoulder boxes, the transition width
    (pixels with 0.05 < alpha < 0.95 per contour pixel) and the bleed at the default blur (stage_bleed's, %).
    -> seg/edge.txt"""
    import multiprocessing as mp
    faces = load_faces()
    jobs = [(take, i, m, faces[SHORT[take]].get(i)) for take, i, m in teacher_set() if faces[SHORT[take]].get(i)]
    res = {k: {"lit": [], "dark": []} for k in EDGE_CANDIDATES}
    with mp.get_context("spawn").Pool(THREADS) as pool:
        for take, out in pool.imap_unordered(_edge_job, jobs):
            for k, r in out.items():
                res[k]["dark" if take == DARK else "lit"].append(r)
    cols = ("iou", "bf3", "hair_f3", "shoulder_recall", "fringe_hair", "loss_hair", "fringe_shoulder", "loss_shoulder",
            "width", "bleed")
    lines = [f"The edge candidates on the teacher samples (lit {len(res[next(iter(res))]['lit'])}, dark "
             f"{len(res[next(iter(res))]['dark'])} frames). fringe / loss: mean alpha outside / 1 - alpha inside the "
             f"teacher's contour within {EDGE_RING} px (%); width: px of 0.05 < alpha < 0.95 per contour px; bleed: the "
             f"person's share of the blurred background (%, default blur).",
             f"{'candidate':24s} {'group':5s} " + " ".join(f"{c[:9]:>9s}" for c in cols)]
    for k, groups in res.items():
        for gname, rows in groups.items():
            lines.append(f"{k:24s} {gname:5s} " + " ".join(f"{mean_of(rows, c):9.4f}" for c in cols))
    text = "\n".join(lines) + "\n"
    (OUT / "edge.txt").write_text(text)
    print(text)


BLEED_RING = 40  # px outside the person where a halo would show


@stage
def stage_bleed(args):
    """How much of the blurred background is the person (background.leak) in the ring up to BLEED_RING px outside it
    (alpha < 0.05), for a plain blur (power 0) and the mask-aware one (weights (1 - alpha)^power, 1 and 2; the stage's is
    2), at the 5 `blur` steps, on the teacher samples with the stage's matte (pre guide): mean and p99 in %.
    -> seg/bleed.txt"""
    rows = {}
    for take, i, m in teacher_set():
        alpha = B.matte(m.astype(np.float32) / 255, guide_of(load_png(pre_path(take, i))))
        ring = (alpha < 0.05) & (dist_to(contour(alpha > 0.5)) <= BLEED_RING)
        for step, sigma in zip(range(-2, 3), chains.LOOK["blur"]):
            for power in (0, 1, 2):
                v = B.leak(alpha, sigma, power)[ring] * 100
                rows.setdefault((step, power), []).append((float(v.mean()), float(np.percentile(v, 99))))
    lines = [f"Person share of the blurred background (%) within {BLEED_RING} px outside the person, mean / p99 over the "
             "teacher samples (lit + dark). power 0 = plain blur; 1, 2: weights (1 - alpha)^power.",
             f"{'blur step':>9s} {'sigma':>6s} " + " ".join(f"{'power ' + str(p):>14s}" for p in (0, 1, 2))]
    for step, sigma in zip(range(-2, 3), chains.LOOK["blur"]):
        cells = [f"{np.mean([a for a, _ in rows[(step, p)]]):6.2f} / {np.mean([b for _, b in rows[(step, p)]]):5.2f}"
                 for p in (0, 1, 2)]
        lines.append(f"{step:9d} {sigma:6.1f} " + " ".join(f"{c:>14s}" for c in cells))
    text = "\n".join(lines) + "\n"
    (OUT / "bleed.txt").write_text(text)
    print(text)


# --- stage: report ------------------------------------------------------------------------------------------------
LICENCE = {"RVM MobileNetV3": "GPL-3.0", "BiRefNet-lite": "MIT (training data mixed)", "LiteMatte": "MIT (training data not stated)"}
for _f in ("MediaPipe selfie general", "MediaPipe selfie landscape", "MediaPipe selfie multiclass", "MODNet webcam",
           "MODNet photographic", "PP-HumanSegV2-Lite", "PP-HumanSegV2-Mobile", "PP-MattingV2"):
    LICENCE[_f] = "Apache-2.0"
for _f in ("Longpipe xs", "Longpipe small", "Longpipe medium", "Longpipe large", "Longpipe xl"):
    LICENCE[_f] = "MIT"

# Rough per-frame cost on the other two paths, from the MACs (ESTIMATES, not measurements):
#  NPU: ResNet-18 = 1813.6 MMAC in 0.98 + 0.95 ms on 20 cores (ARCHITECTURE section 10) -> 0.94 TMAC/s for dense convs
#       incl. its weight streaming; depthwise 3x3 runs at 10.7 GMAC/s per core (npu/SIZING.md) -> 0.214 TMAC/s on 20 cores.
#  GPU: hand-written Vulkan convs reach about 1 TFLOP/s fp16 effective on the 890M (assumption, not measured).
NPU_DENSE_MACS_PER_S, NPU_DW_MACS_PER_S, GPU_FLOPS_PER_S = 0.94e12, 20 * 10.7e9, 1.0e12


def est_paths(cost):
    m = cost["macs"]
    dense = m["total"] - m["dw"]
    return dict(npu_ms=round(dense / NPU_DENSE_MACS_PER_S * 1e3 + m["dw"] / NPU_DW_MACS_PER_S * 1e3, 2),
                gpu_ms=round(2 * m["total"] / GPU_FLOPS_PER_S * 1e3, 2))


def teacher_stats(tname):
    holes, fg = [], []
    for take in PERSON_TAKES + [DARK]:
        for i in frame_plan(take)["samples"]:
            G = teacher_mask(tname, take, i)
            holes.append(holes_pct(G))
            fg.append(float(G.mean() * 100))
    empty = [float(teacher_mask(tname, EMPTY, i).mean() * 100) for i in EMPTY_CHECK]
    return dict(holes_pct=float(np.mean(holes)), fg_pct=float(np.mean(fg)), empty_fg_pct=float(np.mean(empty)))


@stage
def stage_report(args):
    """seg/metrics.json and seg/ranking.md from cache/eval, cache/cost, rvm_diag.json."""
    tname = teacher_name()
    order = ranking()
    models = {}
    for pos, (cid, mean_rank, ranks) in enumerate(order, 1):
        fam, file, (h, w), kind = CONFIGS[cid]
        entry = dict(rank=pos, mean_rank=mean_rank, ranks=ranks, family=fam, file=file, input_hw=[h, w],
                     licence=LICENCE[fam], quality=summarise(cid))
        cp_ = CACHE / "cost" / f"{cid}.json"
        if cp_.exists():
            c = json.loads(cp_.read_text())
            entry["cost"] = {k: c[k] for k in ("params", "macs", "ort", "ops", "ops_raw", "conv_forms", "flags", "shape_gaps")}
            entry["est_other_paths"] = est_paths(c)
        models[cid] = entry
    diag = json.loads((OUT / "rvm_diag.json").read_text()) if (OUT / "rvm_diag.json").exists() else None
    tf = CACHE / "teacher_flicker.json"
    for cid, m in models.items():
        ep = CACHE / "ema" / f"{cid}.json"
        if ep.exists():
            e = json.loads(ep.read_text())
            m["flicker_with_ema"] = dict(alpha=e["alpha"], runs={k: dict(raw_band=v["raw"]["band"], ema_band=v["ema"]["band"]) for k, v in e["runs"].items()})
    out = dict(
        meta=dict(teacher=tname, teacher_choice=json.loads((CACHE / "teacher_choice.json").read_text()),
                  teacher_stats=teacher_stats(tname), teacher_flicker_dark=json.loads(tf.read_text()) if tf.exists() else None,
                  guided_upsample=dict(radius_px_1080p=GF_R, eps=GF_EPS, guide="pre-chain frame, RGB [0,1]"),
                  frames=dict(per_take_samples=N_SAMPLES, dark="15 still (60-419) + 15 motion (420-899)", flicker_run_frames=RUN_LEN,
                              dark_motion_run=json.loads((CACHE / "dark_motion_run.json").read_text()), empty_frames_checked_after_guided_upsample=len(range(0, n_frames(EMPTY), EMPTY_STEP))),
                  units="IoU/F/recall 0-1; flicker and area in % (alpha 0-100); holes_pct and fg_pct in % of foreground / frame",
                  ranking_method="mean over the 8 RANK_METRICS of the rank of each config (1 = best), equal weights; flicker on the motion run is not ranked (set by the motion), the IoU on the motion samples is",
                  path_estimate_basis=dict(npu_dense_macs_per_s=NPU_DENSE_MACS_PER_S, npu_dw_macs_per_s=NPU_DW_MACS_PER_S,
                                           gpu_flops_per_s=GPU_FLOPS_PER_S, status="ESTIMATE from MACs, not measured")),
        models=models, rvm_diag=diag)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1))
    Q = ["| # | model | input | IoU | F@3 | F@8 | shoulder recall lit / dark | hair F@3 lit | holes % | flicker still lit / dark (band %) | with EMA 0.5 lit / dark | IoU dark motion | empty fg % |",
         "|--|--|--|--|--|--|--|--|--|--|--|--|--|"]
    C = ["| model | input | GMAC | M params | ORT p50 ms 2t / 4t (30 fps at 4t) | est. NPU ms | est. GPU ms | ops needing a new kernel | conv forms not in IRON | licence |",
         "|--|--|--|--|--|--|--|--|--|--|"]
    for cid, m in models.items():
        q, fl = m["quality"], m["quality"]["flicker"]
        ema = m.get("flicker_with_ema")
        ema_s = f"{ema['runs']['t235558_still']['ema_band']:.2f} / {ema['runs']['dark_still']['ema_band']:.2f}" if ema else "-"
        Q.append(f"| {m['rank']} | {m['family']} | {m['input_hw'][1]}x{m['input_hw'][0]} | {q['all']['iou']:.3f} | {q['all']['bf3']:.3f} | {q['all']['bf8']:.3f} | "
                 f"{q['lit']['shoulder_recall']:.3f} / {(q['dark_still']['shoulder_recall'] + q['dark_motion']['shoulder_recall']) / 2:.3f} | {q['lit']['hair_f3']:.3f} | {q['all']['holes_pct']:.2f} | "
                 f"{fl['still_lit_band']:.2f} / {fl['still_dark_band']:.2f} | {ema_s} | {q['dark_motion']['iou']:.3f} | {q['empty']['fg_mean_pct']:.2f} |")
        c = m.get("cost")
        if c:
            o2, o4, e = c["ort"]["threads2"], c["ort"]["threads4"], m["est_other_paths"]
            fl_ = c["flags"]
            C.append(f"| {m['family']} | {m['input_hw'][1]}x{m['input_hw'][0]} | {c['macs']['total'] / 1e9:.2f} | {c['params'] / 1e6:.2f} | "
                     f"{o2['p50_ms']:.1f} / {o4['p50_ms']:.1f} ({'yes' if o4['keeps_30fps'] else 'NO'}) | {e['npu_ms']:.2f} | {e['gpu_ms']:.2f} | "
                     f"{', '.join(f'{k} x{v}' for k, v in fl_['needs_kernel'].items()) or '-'} | {', '.join(f'{k} x{v}' for k, v in fl_['conv_forms_missing'].items()) or '-'} | {m['licence']} |")
    tfl = out["meta"]["teacher_flicker_dark"]
    head = (f"Teacher: BiRefNet-{tname}. Ranked by the mean rank over iou, bf3, shoulder_recall, hair_f3, holes, flicker (still), IoU on the dark motion samples, empty fg "
            f"(1 = best on a metric). Teacher's own numbers: holes {out['meta']['teacher_stats']['holes_pct']:.2f} %, empty-room fg {out['meta']['teacher_stats']['empty_fg_pct']:.2f} % (its own false positive there)"
            + (f"; its flicker band on the dark runs: still {tfl['dark_still']['band']:.2f}, motion {tfl['dark_motion']['band']:.2f} (the floor set by the real motion)." if tfl else "."))
    (OUT / "ranking.md").write_text(head + "\n\nQuality (on the teacher frames: 60 lit, 15 dark still, 15 dark motion; flicker on 30 consecutive frames)\n\n" + "\n".join(Q)
                                    + "\n\nCost (MACs from shape inference; ORT 1.32 CPU, one session, paced at 30 fps; NPU and GPU are estimates from MACs)\n\n" + "\n".join(C) + "\n")
    os.sync()
    print(head)
    print("\n".join(Q))
    print("\n".join(C))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.stage == "frames":
        STAGES["frames"](a.args or TAKES)
    else:
        STAGES[a.stage](a.args)


if __name__ == "__main__":
    main()
