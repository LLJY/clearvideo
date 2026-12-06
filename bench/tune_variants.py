#!/usr/bin/env python3
"""Render chain variants on one capture.py take, for choosing the look. Each variant runs on source frames
5..5+N of its camera clip with fresh state; the sheet shows the last frame of each, with metrics.

    ~/.cache/clearvideo/venv/bin/python bench/tune_variants.py <take_dir> [--frames 30]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import chains as C  # noqa: E402
from stages_sheet import metrics, to_u8  # noqa: E402

START = 5


class Blend:
    """Run `stage`, then keep only `strength` of its change (sRGB)."""

    def __init__(self, stage, strength):
        self.stage, self.strength = stage, strength

    def __call__(self, x, ctx):
        return x + self.strength * (self.stage(x, ctx) - x)


class HighlightAnchor:
    """Global exposure in linear light that puts the frame's 95th luma percentile at `anchor` (only darkens,
    at most to `floor`), smoothed over time: undoes the brightening face-metered AE did to the background."""

    def __init__(self, anchor=0.55, floor=0.5, ema=0.9):
        self.anchor, self.floor, self.ema, self.k = anchor, floor, ema, None

    def __call__(self, x, ctx):
        lin = C.to_lin(x)
        p95 = float(np.percentile(lin[::8, ::8] @ C.LUMA, 95))
        k = float(np.clip(self.anchor / max(p95, 1e-4), self.floor, 1.0))
        self.k = k if self.k is None else self.ema * self.k + (1 - self.ema) * k
        return C.to_srgb(lin * self.k)


def face_tone(**kw):
    return lambda: C.FaceTone(**kw)


class Saturate:
    """Scale chroma (YCrCb) by `s`: restores what the flat camera setting (saturation 54 vs 64) took off."""

    def __init__(self, s=64 / 54):
        self.s = s

    def __call__(self, x, ctx):
        ycc = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2YCrCb)
        ycc[..., 1:] = 0.5 + (ycc[..., 1:] - 0.5) * self.s
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


class Exposure:
    """Fixed exposure scale `k` in linear light (a plain 'make it darker')."""

    def __init__(self, k):
        self.k = k

    def __call__(self, x, ctx):
        return C.to_srgb(C.to_lin(x) * self.k)


VARIANTS = {  # name -> (camera clip, stage factories, caption)
    "A_current": ("tuned_flat", [C.AdaptiveDenoise, C.SVDLUT_SHIPPED, *C.POST], "chain 12 as shipped"),
    "B_svdlut_half": ("tuned_flat", [C.AdaptiveDenoise, lambda: Blend(C.SVDLUT_SHIPPED(), 0.5), *C.POST],
                      "SVDLUT at 50%"),
    "C_no_svdlut": ("tuned_flat", [C.AdaptiveDenoise, C.Unflatten, *C.POST], "unflatten instead of SVDLUT"),
    "D_local_face": ("tuned_flat", [C.AdaptiveDenoise, C.Unflatten, HighlightAnchor,
                                    face_tone(target=0.45, max_gain=4.0, min_gain=1.0, global_share=0.0),
                                    C.ShadowToe, C.AdaptiveSharpen],
                     "unflatten, background back down, face lifted locally"),
    "E_stock_clean": ("stock", [C.AdaptiveDenoise, C.ShadowToe, C.AdaptiveSharpen], "stock camera, denoise only"),
    "F_svdlut_b": ("tuned_flat", [C.AdaptiveDenoise, lambda: C.Model("svdlut_ppr10k_b"), *C.POST], "retoucher b"),
    "G_svdlut_c": ("tuned_flat", [C.AdaptiveDenoise, lambda: C.Model("svdlut_ppr10k_c"), *C.POST], "retoucher c"),
    "H_svdlut_anchor": ("tuned_flat", [C.AdaptiveDenoise, lambda: C.Model("svdlut_ppr10k_a"), HighlightAnchor,
                                       face_tone(target=0.45, max_gain=2.0, min_gain=1.0), C.ShadowToe,
                                       C.AdaptiveSharpen], "retoucher a, background pulled back down"),
    "I_stock_face": ("stock", [C.AdaptiveDenoise, face_tone(target=0.45, max_gain=3.0, min_gain=1.0,
                                                            global_share=0.15), C.ShadowToe, C.AdaptiveSharpen],
                     "stock camera colours + face lift"),
    "J_anchor_sat": ("tuned_flat", [C.AdaptiveDenoise, lambda: C.Model("svdlut_ppr10k_a"), HighlightAnchor,
                                    lambda: Saturate(1.3),
                                    face_tone(target=0.45, max_gain=2.0, min_gain=1.0), C.ShadowToe,
                                    C.AdaptiveSharpen], "a + background down + saturation x1.3"),
    "K_c_anchor_sat": ("tuned_flat", [C.AdaptiveDenoise, lambda: C.Model("svdlut_ppr10k_c"), HighlightAnchor,
                                      lambda: Saturate(1.2), face_tone(target=0.45, max_gain=2.0, min_gain=1.0),
                                      C.ShadowToe, C.AdaptiveSharpen], "c + background down + saturation x1.2"),
    "L_c_blend": ("tuned_flat", [C.AdaptiveDenoise, lambda: Blend(C.Model("svdlut_ppr10k_c"), 0.5),
                                 lambda: Saturate(1.2), face_tone(target=0.45, max_gain=2.0, min_gain=1.0),
                                 C.ShadowToe, C.AdaptiveSharpen], "c blended 50% with its input + sat x1.2"),
    "M_c_fixed_dim": ("tuned_flat", [C.AdaptiveDenoise, lambda: C.Model("svdlut_ppr10k_c"), lambda: Exposure(0.75),
                                     lambda: Saturate(1.2), face_tone(target=0.45, max_gain=2.0, min_gain=1.0),
                                     C.ShadowToe, C.AdaptiveSharpen], "c, fixed exposure x0.75 + sat x1.2"),
}


def run(clip, factories, n):
    frames = C.read_frames(clip, START, n)
    stages = [f() for f in factories]
    track, face = C.FaceTrack(), None
    for i, f in enumerate(frames):
        if i % C.FACE_EVERY == 0:
            face = track.update(C.face_of(f))
        x = f.astype(np.float32) / 255
        ctx = {"face": face}
        for s in stages:
            x = s(x, ctx)
    return to_u8(x), face


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take", type=Path, nargs="?")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--only")
    ap.add_argument("--round1", action="store_true", help="run the four-take ISP comparison")
    ap.add_argument("--round2", action="store_true", help="run the Maf comparison on the given take")
    ap.add_argument("--round2-summary", action="store_true", help="summarize completed round-two takes")
    ap.add_argument("--clips", help="comma-separated clip names for --round2")
    a = ap.parse_args()
    if a.round2_summary:
        from tune_round2 import write_summary
        write_summary()
        return
    if a.round2:
        if a.take is None:
            ap.error("take is required for --round2")
        from tune_round2 import run_round2
        run_round2(a.take, a.frames, a.clips.split(',') if a.clips else None)
        return
    if a.round1:
        from tune_round1 import run_round1
        run_round1(a.frames)
        return
    if a.take is None:
        ap.error("take is required unless --round1 is set")
    out_dir = a.take / "variants"
    out_dir.mkdir(exist_ok=True)
    names = a.only.split(",") if a.only else list(VARIANTS)
    stock = C.read_frames(a.take / "stock.mkv", START, a.frames)[-1]
    face_ref = C.face_of(C.read_frames(a.take / "tuned_flat.mkv", START, 1)[0])
    report = {"stock_camera": metrics(stock, C.face_of(stock) or face_ref)}
    tiles = [("stock camera", stock, "reference, unprocessed")]
    for name in names:
        clip, factories, caption = VARIANTS[name]
        img, face = run(a.take / f"{clip}.mkv", factories, a.frames)
        report[name] = metrics(img, face or face_ref)
        tiles.append((name, img, caption))
        cv2.imwrite(str(out_dir / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(name, report[name], file=sys.stderr)

    def sub(k):
        m = report[k]
        return (f"face {m.get('face_luma', '-')}  bg {m.get('background_luma_p50', '-')}  "
                f"chroma {m['mean_chroma']}  p1 {m['p1_p50_p99'][0]}")

    keys = ["stock_camera"] + names
    sheet = C.grid([C.label(cv2.resize(img, C.TILE, interpolation=cv2.INTER_AREA), f"{n}: {cap}", sub(k))
                    for (n, img, cap), k in zip(tiles, keys)], 3)
    cv2.imwrite(str(out_dir / "variants.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    (out_dir / "variants.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(out_dir / "variants.png")


if __name__ == "__main__":
    main()
