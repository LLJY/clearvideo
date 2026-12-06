#!/usr/bin/env python3
"""Record one continuous 1080p MJPEG take while switching camera settings, so
every configuration sees the same scene and AE never restarts. Splits it into
one clip per configuration (first 2 s after each switch dropped) and prints
exposure/clipping stats per configuration as JSON.

Clips go to ~/.local/share/clearvideo/clips/<timestamp>/: persistent, since they
are the test inputs and can't be recreated, and out of the project tree since
they show your face. Add a LIGHTING.txt per take. Restores every control it touches.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import camera_probe as cp  # noqa: E402

SEG = 5.0      # seconds per configuration
SETTLE = 2.0   # seconds dropped after each switch
OUT = Path.home() / ".local/share/clearvideo/clips" / time.strftime("%Y%m%d-%H%M%S")

CONTROLS = ("sharpness", "exposure_dynamic_framerate", "contrast", "saturation", "backlight_compensation")
TUNED = {"sharpness": 0, "exposure_dynamic_framerate": 0}
CONFIGS = {  # name -> (controls on top of the saved state, face ROI on?)
    "stock": ({}, False),
    "tuned": (TUNED, True),
    "tuned_bc2": (TUNED | {"backlight_compensation": 2}, True),
    "tuned_flat": (TUNED | {"contrast": 22, "saturation": 54}, True),
    # one AE target step down (backlight_compensation 1 -> 0): headroom for a lit ceiling/wall, face lifted in post
    "tuned_flat_bc0": (TUNED | {"contrast": 22, "saturation": 54, "backlight_compensation": 0}, True),
    # the camera's own low-light answer: let AE lengthen exposure and drop fps
    "slow_flat": ({"sharpness": 0, "exposure_dynamic_framerate": 1, "contrast": 22, "saturation": 54}, True),
}


def main():
    names = CONTROLS
    saved = {c: cp.ctl_get(c) for c in names}
    OUT.mkdir(parents=True)
    fd = os.open(cp.DEV, os.O_RDWR)
    saved_rect, saved_auto = cp.roi_rect(fd), cp.roi_auto(fd)
    full = (0, 0, cp.W, cp.H)
    try:
        with tempfile.TemporaryDirectory(prefix="clearvideo-probe-") as tmp:
            pre = os.path.join(tmp, "pre.mkv")
            cp.capture(pre, 3)
            face, score = face_from(pre)
        print(f"face {face} score {score}", file=sys.stderr)

        take = OUT / "take.mkv"
        proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "v4l2",
                                 "-input_format", "mjpeg", "-video_size", f"{cp.W}x{cp.H}",
                                 "-framerate", "30", "-i", cp.DEV, "-c:v", "copy", str(take)])
        t0 = time.monotonic()
        marks = []
        for i, (name, (ctrls, roi)) in enumerate(CONFIGS.items()):
            for c in names:
                cp.ctl_set(c, ctrls.get(c, saved[c]))
            if roi and face:
                cp.set_roi(fd, face, 1)
            else:
                cp.set_roi(fd, full, 0)
            marks.append((name, time.monotonic() - t0))
            time.sleep(max(0.0, (i + 1) * SEG - (time.monotonic() - t0)))
        proc.terminate()
        proc.wait()
    finally:
        cp._ext(fd, cp.S_EXT, cp.ExtCtrl(id=cp.CID_ROI_AUTO, u=cp._Val(value=saved_auto)))
        try:
            cp.set_roi(fd, saved_rect, saved_auto)
        except OSError:
            cp.set_roi(fd, full, saved_auto)
        os.close(fd)
        for c, v in saved.items():
            cp.ctl_set(c, v)

    res = {"dir": str(OUT), "face": face, "face_score": score, "configs": {}}
    for name, start in marks:
        clip = OUT / f"{name}.mkv"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start + SETTLE:.2f}",
                        "-t", f"{SEG - SETTLE - 0.3:.2f}", "-i", str(take), "-c:v", "copy", str(clip)],
                       check=True)
        res["configs"][name] = stats(clip, face)
    take.unlink()
    print(json.dumps(res, indent=1))


def face_from(path):
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
                          "-fps_mode", "passthrough", "-vf", "select=gte(n\\,20),scale=640:360,format=gray",
                          "-frames:v", "1", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return cp.detect_face(np.frombuffer(raw, np.uint8).reshape(360, 640))


def stats(clip, face):
    s = cp.stream_stats(str(clip))
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(clip), "-fps_mode",
                          "passthrough", "-vf", "scale=960:540,format=rgb24", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, 540, 960, 3)
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    out = {"fps": s["fps"], "frames": s["frames"],
           "p1_p50_p99": [round(float(v), 1) for v in np.percentile(y[::2], (1, 50, 99))],
           "clipped_hi_pct": round(float((rgb.max(axis=3) >= 254).mean() * 100), 2),
           "clipped_lo_pct": round(float((rgb.min(axis=3) <= 1).mean() * 100), 2)}
    if face:
        x, yy, w, h = (v // 2 for v in face)
        out["face_luma"] = round(float(y[:, yy:yy + h, x:x + w].mean()), 1)
    return out


if __name__ == "__main__":
    main()
