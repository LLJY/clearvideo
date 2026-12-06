#!/usr/bin/env python3
"""B1 ghosting sheet: the prototype's pre output (golden) beside cv-pre's for frames 50-59 of the fan take.

    ~/.cache/clearvideo/venv/bin/python engine/crates/cv-pre/tools/ghost_sheet.py

Golden only stores the pre output at the spatial frames, so this runs `chains.AdaptiveDenoise` from fresh state over
processed frames 0-59 (decoded from the golden .mjpeg with ffmpeg, as the golden render does). cv-pre's frames are the
rgb24 files `pre_50.rgb` .. `pre_59.rgb` that `cargo test --release -p cv-pre --test chain` writes to
~/.cache/clearvideo/b1/. Both are converted to u8 the same way ((clip(x, 0, 1) * 255 + 0.5) truncated).

Writes to ~/.cache/clearvideo/b1/:
    ghost_sheet.png     per frame: golden | cv-pre, full frame at 1/4 scale (480x270 each)
    ghost_fan_crop.png  per frame: golden | cv-pre | 4x |difference|, native-resolution crop around the fan (located
                        from the golden flow of the motion frame, 54)
and prints the per-frame PSNR (whole frame and crop) of cv-pre vs the prototype.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[4] / "bench"
sys.path.insert(0, str(BENCH))
import golden  # noqa: E402

TAKE = "20261206-145214"
FRAMES = range(50, 60)
OUT = Path.home() / ".cache/clearvideo/b1"
H, W = 1080, 1920


def fan_box(g, pad=32):
    """Crop (x0, y0, x1, y1) around the pixels the golden flow moves by more than 20 px at the motion frame (the fan
    blades; a lower threshold also takes in the slow drift of the rest of the frame)."""
    flow = np.asarray(g.spatial(g.meta["motion_frame"], "flow"), np.float32)
    ys, xs = np.nonzero(np.hypot(flow[..., 0], flow[..., 1]) > 20)
    x0, x1 = np.percentile(xs, (1, 99)).astype(int)
    y0, y1 = np.percentile(ys, (1, 99)).astype(int)
    return max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)


def label(img, text, cv2):
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def decode(g):
    """golden.Golden.decode, but the .mjpeg goes to ffmpeg through a pipe: the system AppArmor profile for ffmpeg denies
    it opening files under ~/.cache."""
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "mjpeg", "-i", "pipe:0", "-fps_mode",
                          "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=(g.root / g.meta["mjpeg"]).read_bytes(), capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def main():
    cv2, _, chains, _, _ = golden._proto()
    g = golden.load(TAKE)
    mine = {}
    for i in FRAMES:
        p = OUT / f"pre_{i:02d}.rgb"
        if not p.exists():
            sys.exit(f"{p} missing: run `cargo test --release -p cv-pre --test chain` first")
        mine[i] = np.fromfile(p, np.uint8).reshape(H, W, 3)
    frames = decode(g)
    den = chains.AdaptiveDenoise()
    ref = {}
    for i in range(FRAMES.stop):
        pre = den(frames[i].astype(np.float32) / 255, {"face": None, "taps": {}})
        if i in g.spatial_frames:   # the re-run reproduces the stored fixture
            print(f"prototype re-run vs golden f{i:02d}/pre: PSNR {golden.psnr(pre, g.spatial(i, 'pre')):.1f} dB")
        if i in FRAMES:
            ref[i] = golden._u8(pre)
        print(f"prototype frame {i + 1}/{FRAMES.stop}", file=sys.stderr, flush=True)

    x0, y0, x1, y1 = fan_box(g)
    print(f"fan crop x {x0}..{x1}, y {y0}..{y1} (from the golden f{g.meta['motion_frame']} flow)")
    rows, crops = [], []
    for i in FRAMES:
        a, b = ref[i], mine[i]
        ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        diff = np.clip(np.abs(ca.astype(np.int16) - cb.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        print(f"f{i}: PSNR cv-pre vs prototype {golden.psnr(b, a):.1f} dB, fan crop {golden.psnr(cb, ca):.1f} dB, "
              f"crop max abs {golden.max_abs(cb, ca):.0f}")
        small = [cv2.resize(v, (W // 4, H // 4), interpolation=cv2.INTER_AREA) for v in (a, b)]
        rows.append(np.hstack([label(small[0].copy(), f"f{i} golden", cv2), label(small[1].copy(), f"f{i} cv-pre", cv2)]))
        crops.append(np.hstack([label(ca.copy(), f"f{i} golden", cv2), label(cb.copy(), f"f{i} cv-pre", cv2),
                                label(diff, "4x |diff|", cv2)]))
    for name, tiles in (("ghost_sheet.png", rows), ("ghost_fan_crop.png", crops)):
        path = OUT / name
        cv2.imwrite(str(path), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR))
        print(path)


if __name__ == "__main__":
    main()
