#!/usr/bin/env python3
"""Measure what the webcam actually delivers: real fps, MJPEG quality and
bitrate, temporal noise, decode cost, the effect of in-camera sharpening, and
whether UVC 1.5 region-of-interest auto exposure is honoured (on the face, if
~/.cache/clearvideo/models/yunet.onnx and onnxruntime are available).

Captures live into a temp dir that is deleted on exit; prints JSON.
Restores every control it touches.
"""
import ctypes
import functools
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

DEV = sys.argv[1] if len(sys.argv) > 1 else "/dev/video0"
W, H = 1920, 1080

# --- V4L2 extended controls (compound ROI rect) -------------------------------
CID_ROI_RECT = 0x00981AE1
CID_ROI_AUTO = 0x00981AE2
WHICH_CUR, WHICH_MIN, WHICH_MAX = 0, 0x0F020000, 0x0F030000
S_EXT, G_EXT = 0xC0205648, 0xC0205647


class Rect(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int32), ("top", ctypes.c_int32),
                ("width", ctypes.c_uint32), ("height", ctypes.c_uint32)]


class _Val(ctypes.Union):
    _fields_ = [("value", ctypes.c_int32), ("value64", ctypes.c_int64), ("ptr", ctypes.c_void_p)]


class ExtCtrl(ctypes.Structure):
    _layout_ = "ms"  # same as GCC __attribute__((packed)) for these fields
    _pack_ = 1
    _fields_ = [("id", ctypes.c_uint32), ("size", ctypes.c_uint32),
                ("reserved2", ctypes.c_uint32), ("u", _Val)]


class ExtCtrls(ctypes.Structure):
    _fields_ = [("which", ctypes.c_uint32), ("count", ctypes.c_uint32),
                ("error_idx", ctypes.c_uint32), ("request_fd", ctypes.c_int32),
                ("reserved", ctypes.c_uint32), ("controls", ctypes.POINTER(ExtCtrl))]


assert ctypes.sizeof(ExtCtrl) == 20 and ctypes.sizeof(ExtCtrls) == 32


def _ext(fd, req, ctrl, which=WHICH_CUR):
    cs = ExtCtrls(which=which, count=1, controls=ctypes.pointer(ctrl))
    fcntl.ioctl(fd, req, cs)


def roi_rect(fd, which=WHICH_CUR):
    r = Rect()
    _ext(fd, G_EXT, ExtCtrl(id=CID_ROI_RECT, size=16, u=_Val(ptr=ctypes.addressof(r))), which)
    return (r.left, r.top, r.width, r.height)


def set_roi(fd, rect, auto):
    r = Rect(*rect)
    _ext(fd, S_EXT, ExtCtrl(id=CID_ROI_RECT, size=16, u=_Val(ptr=ctypes.addressof(r))))
    _ext(fd, S_EXT, ExtCtrl(id=CID_ROI_AUTO, u=_Val(value=auto)))


def roi_auto(fd):
    c = ExtCtrl(id=CID_ROI_AUTO)
    _ext(fd, G_EXT, c)
    return c.u.value


# --- helpers ------------------------------------------------------------------
def ctl_get(name):
    out = subprocess.run(["v4l2-ctl", "-d", DEV, "-C", name], capture_output=True, text=True).stdout
    return int(out.split(":")[1].split()[0])  # menus print "3 (Aperture Priority Mode)"


def ctl_set(name, value):
    subprocess.run(["v4l2-ctl", "-d", DEV, "-c", f"{name}={value}"], check=True)


def capture(path, seconds):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "v4l2",
                    "-input_format", "mjpeg", "-video_size", f"{W}x{H}", "-framerate", "30",
                    "-i", DEV, "-t", str(seconds), "-c:v", "copy", path], check=True)


def packets(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time,size", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    rows = [l.split(",") for l in out.split() if l]
    t = np.array([float(a) for a, _ in rows])
    s = np.array([int(b) for _, b in rows])
    return t, s


def decode_y(path, skip, n):
    """Full-res luma planes of captured frames [skip, skip+n), no CFR duplicates."""
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
                          "-fps_mode", "passthrough", "-vf", f"select=gte(n\\,{skip}),format=gray",
                          "-frames:v", str(n), "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def temporal_sigma(y):
    """Temporal noise (DN, 8-bit) from consecutive-frame differences.

    The median of integer diffs only takes steps of ~0.7 DN, so use the mean
    |diff| of the 90% quietest pixels (motion and edges trimmed), scaled as for
    Gaussian noise. Consistent for comparing settings, slightly biased low."""
    d = np.abs(np.diff(y, axis=0)).ravel()
    d = d[d <= np.percentile(d, 90)]
    return float(d.mean() * np.sqrt(np.pi / 2) / np.sqrt(2))


def immerkaer_sigma(y):
    """Fast spatial noise estimate (Immerkaer 1996) on one luma plane."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    from numpy.lib.stride_tricks import sliding_window_view
    conv = np.einsum("ijkl,kl->ij", sliding_window_view(y, (3, 3)), k)
    return float(np.sqrt(np.pi / 2) * np.mean(np.abs(conv)) / 6)


IJG_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24,
                     40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77,
                     24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95,
                     98, 112, 100, 103, 99])


def jpeg_quality(path, tmp):
    jpg = os.path.join(tmp, "f.jpg")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-c:v", "copy",
                    "-bsf:v", "mjpeg2jpeg", "-frames:v", "1", jpg], check=True)
    im = Image.open(jpg)
    q = np.array(im.quantization[0])
    scale = q.sum() * 100.0 / IJG_LUMA.sum()  # order-independent
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    sub = {(2, 1): "4:2:2", (2, 2): "4:2:0", (1, 1): "4:4:4"}.get(
        tuple(im.layer[0][1:3]) if hasattr(im, "layer") else (0, 0), "unknown")
    return round(float(quality), 1), sub


def decode_cost(path, frames, hw):
    args = ["ffmpeg", "-hide_banner", "-benchmark", "-threads", "1"]
    if hw:
        args += ["-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi"]
    out = subprocess.run(args + ["-i", path, "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.search(r"utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s", out)
    u, s, r = map(float, m.groups())
    return {"cpu_ms_per_frame": round((u + s) * 1000 / frames, 2),
            "wall_ms_per_frame": round(r * 1000 / frames, 2)}


def stream_stats(path):
    t, s = packets(path)
    t = t - t[0]
    fps = (len(t) - 1) / t[-1]
    return {"frames": int(len(t)), "fps": round(float(fps), 2),
            "kB_per_frame": round(float(s.mean()) / 1024, 1),
            "Mbit_s": round(float(s.mean()) * 8 * fps / 1e6, 1)}


def manual_exposure_sweep(tmp, values=(100, 333, 1000)):
    """Host-driven AE feasibility: in manual mode, does luma track exposure_time
    (sensor gain frozen) or does the ISP keep compensating?"""
    saved = ctl_get("auto_exposure")
    out = {}
    try:
        ctl_set("auto_exposure", 1)
        for v in values:
            ctl_set("exposure_time_absolute", v)
            p = os.path.join(tmp, f"exp{v}.mkv")
            capture(p, 3)
            y = decode_y(p, 6, 12)
            out[f"{v / 10:g} ms"] = {"fps": stream_stats(p)["fps"], "mean_luma": round(float(y.mean()), 1),
                                     "temporal_sigma_dn": round(temporal_sigma(y), 2)}
    finally:
        ctl_set("auto_exposure", saved)
    return out


def bias_sweep(tmp):
    """Which controls steer the camera's own AE (exposure rises: noise and fps change,
    shadows scale) versus act as a post-ISP curve (offset/gamma, noise unchanged)?
    Run at fixed 30 fps, the configuration a call would use."""
    names = ("exposure_dynamic_framerate", "brightness", "backlight_compensation", "gamma")
    saved = {c: ctl_get(c) for c in names}
    configs = {"base": {}, "brightness=64": {"brightness": 64}, "brightness=192": {"brightness": 192},
               "backlight_comp=0": {"backlight_compensation": 0},
               "backlight_comp=2": {"backlight_compensation": 2},
               "gamma=90": {"gamma": 90}, "gamma=150": {"gamma": 150}}
    out = {}
    try:
        for i, (name, ctrls) in enumerate(configs.items()):
            for c, v in saved.items():
                ctl_set(c, ctrls.get(c, 0 if c == "exposure_dynamic_framerate" else v))
            p = os.path.join(tmp, f"bias{i}.mkv")
            capture(p, 3)
            y = decode_y(p, 30, 20)
            p1, p50, p99 = np.percentile(y[::2, ::4, ::4], (1, 50, 99))
            out[name] = {"fps": stream_stats(p)["fps"], "p1": round(float(p1), 1),
                         "p50": round(float(p50), 1), "p99": round(float(p99), 1),
                         "temporal_sigma_dn": round(temporal_sigma(y), 2)}
    finally:
        for c, v in saved.items():
            ctl_set(c, v)
    return out


# --- ROI auto-exposure experiment --------------------------------------------
YUNET = Path.home() / ".cache/clearvideo/models/yunet.onnx"


@functools.cache
def _yunet():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not YUNET.exists():
        return None
    return ort.InferenceSession(str(YUNET), providers=["CPUExecutionProvider"])


FACE_THRESHOLD = 0.6  # a cell is a face candidate at this score or above
FACE_SCRATCH = 64  # candidates kept for the NMS: the highest scores (the engine's fixed scratch)
FACE_MAX = 4  # faces returned
FACE_NMS_IOU = 0.3  # a candidate overlapping a better one by more than this IoU (clipped float boxes) is dropped
FACE_MIN_WIDTH = (2, 5)  # a face narrower than 2/5 of the widest kept one is dropped: 5 * w < 2 * widest


def yunet_outputs(gray):
    """YuNet (opencv_zoo 2023mar, fixed 640x640 input) on a 640x360 luma frame: its outputs by name, or None without
    the model. Dark frames are stretched (no-op on lit ones)."""
    s = _yunet()
    if s is None:
        return None
    h, w = gray.shape
    g = gray.astype(np.float32)
    g *= 255 / max(float(np.percentile(g, 99.5)), 16.0)  # stretch dark frames; no-op on lit ones
    x = np.zeros((1, 3, 640, 640), np.float32)
    x[0, :, :h, :w] = np.minimum(g, 255)  # luma replicated into B, G, R
    return dict(zip((o.name for o in s.get_outputs()), s.run(None, {s.get_inputs()[0].name: x})))


def _face_box(box, h, w):
    """A cell's (cx, cy, bw, bh) in 640x360 pixels -> (clipped float corners, the 1080p int box)."""
    cx, cy, bw, bh = box
    x0, y0 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
    x1, y1 = min(w, cx + bw / 2), min(h, cy + bh / 2)
    k = W / w
    return (float(x0), float(y0), float(x1), float(y1)), (int(x0 * k), int(y0 * k), int((x1 - x0) * k), int((y1 - y0) * k))


def _core_empty(box):
    """The face core of a 1080p (x, y, w, h) box, the inner 60 % `[y + h//5, y + 4h//5) x [x + w//5, x + 4w//5)` in
    integer pixels (what FaceStat and `golden._core_mean` measure), has no pixel: the box is under 2 px wide or high."""
    return box[2] // 5 >= 4 * box[2] // 5 or box[3] // 5 >= 4 * box[3] // 5


def _iou_over(a, b, limit):
    """IoU of two clipped float boxes (x0, y0, x1, y1) is above `limit`."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union > limit


def decode_faces(out, h=360, w=640, width_rule=True, limit=FACE_MAX):
    """The faces of YuNet's outputs `out` (a `yunet_outputs` dict) in a h x w frame: ([(box, score, stride, cell)], info).

    Every cell with score sqrt(cls * obj) >= FACE_THRESHOLD is a candidate; the FACE_SCRATCH highest are kept, ordered
    by score (descending), then stride 8, 16, 32, then row-major cell. A candidate whose box has an empty face core
    (`_core_empty`: under 2 px wide or high in 1080p pixels, after clipping both corners to the frame) is dropped; the
    greedy NMS drops those with IoU above FACE_NMS_IOU with a better kept one (on the clipped float boxes); faces
    narrower than 40 % of the widest survivor go; the FACE_MAX best remain. `box` is (x, y, w, h) in 1080p pixels,
    `score` the unrounded cell score.
    `info`: above (all candidates), overflow (more than FACE_SCRATCH), nms (survivors of the NMS), kept, best (the
    best cell score over all cells, whatever the threshold) and its raw cell (stride, cell). `width_rule=False` keeps the
    narrow faces and `limit` raises the cap (test-data calibration only)."""
    cands, best = [], (0.0, None)
    for k, st in enumerate((8, 16, 32)):
        score = np.sqrt(np.clip(out[f"cls_{st}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{st}"][0, :, 0], 0, 1))
        i = int(np.argmax(score))
        if score[i] > best[0]:
            best = (float(score[i]), (st, i))
        cands += [(float(score[j]), k, int(j)) for j in np.flatnonzero(score >= FACE_THRESHOLD)]
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    info = {"above": len(cands), "overflow": len(cands) > FACE_SCRATCH, "best": best[0], "best_cell": best[1]}
    kept = []
    for sc, k, i in cands[:FACE_SCRATCH]:
        st = (8, 16, 32)[k]
        r, c = divmod(i, 640 // st)
        b = out[f"bbox_{st}"][0, i]
        clip, box = _face_box(((c + b[0]) * st, (r + b[1]) * st, np.exp(b[2]) * st, np.exp(b[3]) * st), h, w)
        if not _core_empty(box) and not any(_iou_over(clip, f[4], FACE_NMS_IOU) for f in kept):
            kept.append((box, sc, st, i, clip))
    info["nms"] = len(kept)
    widest = max((f[0][2] for f in kept), default=0) if width_rule else 0
    kept = [f for f in kept if FACE_MIN_WIDTH[1] * f[0][2] >= FACE_MIN_WIDTH[0] * widest][:limit]
    info["kept"] = len(kept)
    return [f[:4] for f in kept], info


def detect_faces(gray):
    """The faces in a 640x360 luma frame with YuNet: ([((x, y, w, h) in 1080p coordinates, score)], best cell score),
    best first (`decode_faces`); scores rounded to 3 decimals."""
    out = yunet_outputs(gray)
    if out is None:
        return [], 0.0
    faces, info = decode_faces(out, *gray.shape)
    return [(f[0], round(f[1], 3)) for f in faces], round(info["best"], 3)


def detect_face(gray):
    """The best face in a 640x360 luma frame, as ((x, y, w, h) in 1080p coordinates or None, score): the first of
    `detect_faces` (the highest score of the faces kept); without one, None and the best cell's score."""
    faces, best = detect_faces(gray)
    return faces[0] if faces else (None, best)


def roi_experiment():
    sw, sh = 640, 360
    k = W // sw
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2",
                             "-input_format", "mjpeg", "-video_size", f"{W}x{H}", "-framerate", "30",
                             "-i", DEV, "-fps_mode", "passthrough", "-vf", f"scale={sw}:{sh},format=gray",
                             "-f", "rawvideo", "-"],
                            stdout=subprocess.PIPE)
    frames = deque(maxlen=64)  # (t, uint8 frame); only the last second is ever read
    lock = threading.Lock()
    stop = threading.Event()

    def reader():
        n = sw * sh
        while not stop.is_set():
            b = proc.stdout.read(n)
            if len(b) < n:
                return
            with lock:
                frames.append((time.monotonic(), np.frombuffer(b, np.uint8).reshape(sh, sw)))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    fd = os.open(DEV, os.O_RDWR)
    saved_rect, saved_auto = roi_rect(fd), roi_auto(fd)
    try:
        bounds = {"min": roi_rect(fd, WHICH_MIN), "max": roi_rect(fd, WHICH_MAX)}
    except OSError as e:
        bounds = {"error": str(e)}

    def window(t0, t1):
        with lock:
            sel = [f for t, f in frames if t0 <= t <= t1]
        return np.mean(sel, axis=0, dtype=np.float32), sel[-1], len(sel) / (t1 - t0)

    def region(img, rect):
        x, y, w, h = (v // k for v in rect)
        return round(float(img[y:y + h, x:x + w].mean()), 1)

    phases = []
    full = (0, 0, W, H)
    face = None
    try:
        set_roi(fd, full, 0)
        time.sleep(4.0)
        now = time.monotonic()
        base, last, _ = window(now - 1, now)
        tm = base.reshape(4, sh // 4, 4, sw // 4).mean(axis=(1, 3))

        def tile_rect(ij):
            r, c = ij
            return (int(c * W // 4), int(r * H // 4), W // 4, H // 4)

        dark = tile_rect(np.unravel_index(np.argmin(tm), tm.shape))
        bright = tile_rect(np.unravel_index(np.argmax(tm), tm.shape))
        face, score = detect_face(last)
        probes = {"dark_tile": dark, "bright_tile": bright} | ({"face": face} if face else {})
        # Alternate so a drifting scene or slow AE cannot pass for an ROI effect;
        # exposure_time_absolute is not reported, it is stale while AE is on.
        target = ("face", face) if face else ("dark", dark)
        seq = (("off", None), target, ("off", None), target, ("bright", bright), ("off", None))
        for name, rect in seq:
            set_roi(fd, rect or full, 0 if rect is None else 1)
            time.sleep(3.0)
            now = time.monotonic()
            img, _, fps = window(now - 1, now)
            phases.append({"roi": name, "rect": rect, "readback": roi_rect(fd),
                           "mean": round(float(img.mean()), 1), "fps": round(fps, 1)}
                          | {p: region(img, r) for p, r in probes.items()})
    finally:
        # auto first: the firmware rejects a degenerate rect (the driver's 1x1 placeholder)
        # while ROI-AE is on; fall back to the full frame.
        _ext(fd, S_EXT, ExtCtrl(id=CID_ROI_AUTO, u=_Val(value=saved_auto)))
        try:
            set_roi(fd, saved_rect, saved_auto)
            restored = saved_rect
        except OSError:
            set_roi(fd, full, saved_auto)
            restored = full
        os.close(fd)
        stop.set()
        proc.kill()  # SIGTERM deadlocks: ffmpeg flushes into a pipe nobody drains
        proc.wait()
        th.join()
    return {"bounds": bounds, "restored": {"rect": restored, "auto": saved_auto},
            "face": {"rect": face, "score": score} if phases else None, "phases": phases}


def main():
    res = {"device": DEV}
    saved = {c: ctl_get(c) for c in ("sharpness", "exposure_dynamic_framerate")}
    try:
        with tempfile.TemporaryDirectory(prefix="clearvideo-probe-") as tmp:
            main_cap = os.path.join(tmp, "cap.mkv")
            capture(main_cap, 6)
            st = stream_stats(main_cap)
            res["stream_1080p_mjpeg"] = st
            res["jpeg_quality_ijg"], res["chroma_subsampling"] = jpeg_quality(main_cap, tmp)
            res["decode_mjpeg_1080p"] = {
                "cpu_libjpeg_1thread": decode_cost(main_cap, st["frames"], False),
                "vaapi_vcn": decode_cost(main_cap, st["frames"], True)}

            configs = {"sharpness=0": {"sharpness": 0},
                       f"sharpness={saved['sharpness']} (current)": {},
                       "sharpness=7": {"sharpness": 7},
                       "dynamic_framerate=0": {"exposure_dynamic_framerate": 0}}
            sweep = res["control_sweep"] = {}
            try:
                for i, (name, ctrls) in enumerate(configs.items()):
                    for c, v in saved.items():
                        ctl_set(c, ctrls.get(c, v))
                    p = os.path.join(tmp, f"sweep{i}.mkv")
                    capture(p, 5)
                    y = decode_y(p, 8, 30)  # skip AE/ISP settle
                    s = stream_stats(p)
                    sweep[name] = {"fps": s["fps"], "kB_per_frame": s["kB_per_frame"],
                                   "mean_luma": round(float(y.mean()), 1),
                                   "temporal_sigma_dn": round(temporal_sigma(y), 2),
                                   "spatial_sigma_dn": round(immerkaer_sigma(y[-1]), 2)}
            finally:
                for c, v in saved.items():
                    ctl_set(c, v)
            res["manual_exposure"] = manual_exposure_sweep(tmp)
            res["ae_bias_controls"] = bias_sweep(tmp)
            res["roi_auto_exposure"] = roi_experiment()
    finally:
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
