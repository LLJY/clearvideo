#!/usr/bin/env python3
"""Integer-oracle features of the golden NPU inputs, the reference of `tests/npu.rs`.

    ~/.cache/clearvideo/venv/bin/python engine/crates/cv-npu/tests/oracle_feat.py

For each golden take, runs `npu/oracle.resnet_features_q` (the calibrated `resnet18_q.npz`) on every
`an224_u8` frame and writes `~/.cache/clearvideo/cv-npu/oracle_feat_<take>.bin`: (N, 512) float32,
raw little-endian, no header. Rerun after a recalibration of the backbone.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "npu"))
import oracle  # noqa: E402

OUT = oracle.CACHE / "cv-npu"


def main() -> None:
    q = oracle.load_qnet("resnet18")
    OUT.mkdir(parents=True, exist_ok=True)
    for take in oracle.TAKES:
        d = oracle.GOLDEN / take
        n = json.loads((d / "index.json").read_text())["frames"]
        rgb = np.fromfile(d / "an224_u8.bin", np.uint8).reshape(n, 224, 224, 3)
        feat = np.stack([oracle.resnet_features_q(q, f) for f in rgb]).astype("<f4")
        path = OUT / f"oracle_feat_{take}.bin"
        tmp = path.with_suffix(".tmp")
        feat.tofile(tmp)
        tmp.replace(path)
        print(f"{path}: {n} frames")


if __name__ == "__main__":
    main()
