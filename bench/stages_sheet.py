#!/usr/bin/env python3
"""Where does the picture change? Runs chain 12_pp_light on a capture.py take one stage at a time and
writes, for the last processed frame, a sheet (stock | camera tuned_flat | pre | SVDLUT | face lift | toe |
sharpen = final) plus per-stage metrics as JSON. Also checks the engine against the prototype on the same
frames when --engine is given.

    ~/.cache/clearvideo/venv/bin/python bench/stages_sheet.py <take_dir> [--frames 30] [--engine path/to/clearvideo]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import chains as C  # noqa: E402

START = 5  # chains.py processes from source frame 5


def metrics(rgb_u8, face):
    y = rgb_u8 @ C.LUMA
    ycc = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    chroma = np.hypot(ycc[..., 1] - 128, ycc[..., 2] - 128)
    m = {"p1_p50_p99": [round(float(v), 1) for v in np.percentile(y[::4, ::4], (1, 50, 99))],
         "clipped_hi_pct": round(float((rgb_u8.max(axis=2) >= 254).mean() * 100), 2),
         "mean_chroma": round(float(chroma.mean()), 2)}
    if face:
        fx, fy, fw, fh = face
        core = (slice(fy + fh // 5, fy + 4 * fh // 5), slice(fx + fw // 5, fx + 4 * fw // 5))
        m["face_luma"] = round(float(y[core].mean()), 1)
        m["face_chroma"] = round(float(chroma[core].mean()), 2)
        bg = np.ones(y.shape, bool)
        bg[max(0, fy - fh // 2): fy + 2 * fh, max(0, fx - fw // 2): fx + fw + fw // 2] = False
        m["background_luma_p50"] = round(float(np.median(y[bg][::16])), 1)
        m["background_clipped_pct"] = round(float((rgb_u8.max(axis=2)[bg] >= 254).mean() * 100), 2)
    return m


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take", type=Path)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--engine", type=Path)
    a = ap.parse_args()
    out_dir = a.take / "stages"
    out_dir.mkdir(exist_ok=True)

    flat = C.read_frames(a.take / "tuned_flat.mkv", START, a.frames)
    stock = C.read_frames(a.take / "stock.mkv", START, a.frames)[-1]
    names = ["pre", "svdlut", "facetone", "toe", "sharpen"]
    stages = [C.AdaptiveDenoise(), C.SVDLUT_SHIPPED(), C.POST[0](), C.POST[1](), C.POST[2]()]
    track, face = C.FaceTrack(), None
    for i, f in enumerate(flat):
        if i % C.FACE_EVERY == 0:
            face = track.update(C.face_of(f))
        x = f.astype(np.float32) / 255
        ctx = {"face": face}
        snaps = {"camera_tuned_flat": f}
        for n, s in zip(names, stages):
            x = s(x, ctx)
            snaps[n] = to_u8(x)
    face_stock = C.face_of(stock) or face
    report = {"face": face, "stock": metrics(stock, face_stock)}
    report.update({n: metrics(img, face) for n, img in snaps.items()})

    tiles = [("stock camera", stock)] + list(snaps.items())
    sheet = C.grid([C.label(cv2.resize(img, C.TILE, interpolation=cv2.INTER_AREA), n,
                            f"p50 {report[k]['p1_p50_p99'][1]}  clip {report[k]['clipped_hi_pct']}%  "
                            f"chroma {report[k]['mean_chroma']}")
                    for (n, img), k in zip(tiles, ["stock"] + list(snaps))], 4)
    cv2.imwrite(str(out_dir / "stages.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    for n, img in tiles:
        cv2.imwrite(str(out_dir / f"{n.replace(' ', '_')}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    if a.engine:  # the engine on the same packets: is it the chain, or the port?
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(a.take / "tuned_flat.mkv"),
                            "-c:v", "copy", "-f", "image2", f"{tmp}/%05d.jpg"], check=True)
            jpgs = sorted(Path(tmp).glob("*.jpg"))[START:START + a.frames]
            mj = Path(tmp) / "in.mjpeg"
            mj.write_bytes(b"".join(p.read_bytes() for p in jpgs))
            subprocess.run([str(a.engine), "offline", "--input", str(mj), "--output", f"{tmp}/out.rgb"],
                           check=True, capture_output=True)
            eng = np.fromfile(f"{tmp}/out.rgb", np.uint8).reshape(-1, C.H, C.W, 3)[-1]
        mse = float(((eng.astype(np.float64) - snaps["sharpen"]) ** 2).mean())
        report["engine_vs_prototype_psnr_db"] = round(10 * np.log10(255 ** 2 / max(mse, 1e-9)), 2)
        report["engine"] = metrics(eng, face)
        cv2.imwrite(str(out_dir / "engine.png"), cv2.cvtColor(eng, cv2.COLOR_RGB2BGR))

    (out_dir / "stages.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(out_dir / "stages.png")


if __name__ == "__main__":
    main()
