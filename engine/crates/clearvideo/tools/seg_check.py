#!/usr/bin/env python3
"""Checks the engine's person segmentation from `clearvideo offline --look <blur look> --dump-seg DIR` dumps:

- the input pass: every `input_N.rgbx` (the network input the engine computed on the GPU) against
  `cv2.resize(pre_N, (512, 320), interpolation=cv2.INTER_AREA)` of the engine's own pre-chain output `pre_N.rgb`
  (its u8 values): byte-identical, else the max and mean abs difference;
- the masks: every `mask_N.u8` (read back from the mask image the post-chain is given) against the integer oracle
  `npu/longpipe.py` `QNet` on the engine's own input `input_N`: bit for bit.

    ~/.cache/clearvideo/venv/bin/python engine/crates/clearvideo/tools/seg_check.py DIR [DIR ...] [--jobs 6]

Needs the calibration the NPU build was made with (`~/.cache/clearvideo/npu-build/longpipe_q.npz`). Exit status 1
if a frame differs or a dump holds no masks.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "npu"))
W, H = 512, 320

_qnet = None


def check(path: str, n: int) -> tuple[int, bool, int, float, bool | None]:
    """(frame, input identical, input max diff, input mean diff, mask bit-exact or None without a mask)."""
    global _qnet
    d = Path(path)
    rgbx = np.fromfile(d / f"input_{n:06d}.rgbx", np.uint8).reshape(H, W, 4)
    pre = np.fromfile(d / f"pre_{n:06d}.rgb", np.uint8).reshape(1080, 1920, 3)
    want = cv2.resize(pre, (W, H), interpolation=cv2.INTER_AREA)
    diff = np.abs(rgbx[..., :3].astype(np.int16) - want)
    mask_path = d / f"mask_{n:06d}.u8"
    exact = None
    if mask_path.exists():
        if _qnet is None:
            import longpipe

            _qnet = longpipe.load_qnet()
        alpha = _qnet.forward(np.ascontiguousarray(rgbx[..., :3].transpose(2, 0, 1)))["tail"][0]
        exact = bool((np.fromfile(mask_path, np.uint8).reshape(H, W) == alpha).all())
    return n, not diff.any(), int(diff.max()), float(diff.mean()), exact


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    ok = True
    with ProcessPoolExecutor(a.jobs) as ex:
        for d in a.dirs:
            frames = sorted(int(p.stem.split("_")[1]) for p in d.glob("input_*.rgbx"))
            rows = list(ex.map(check, [str(d)] * len(frames), frames))
            same = sum(r[1] for r in rows)
            masks = [r for r in rows if r[4] is not None]
            exact = sum(r[4] for r in masks)
            worst = max((r[2] for r in rows), default=0)
            mean = float(np.mean([r[3] for r in rows])) if rows else 0.0
            print(f"{d}: input pass {same}/{len(rows)} frames identical to cv2.resize INTER_AREA (max abs diff "
                  f"{worst}, mean {mean:.4f}); masks {exact}/{len(masks)} bit-exact with QNet(engine input)")
            for r in rows:
                if not r[1] or r[4] is False:
                    print(f"  frame {r[0]}: input identical {r[1]} (max {r[2]}, mean {r[3]:.4f}), mask exact {r[4]}")
            ok &= same == len(rows) and exact == len(masks) and len(masks) > 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
