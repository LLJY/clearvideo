#!/usr/bin/env python3
"""Integer-oracle YuNet heads and their reference decode on B4's frame set, the reference of `tests/npu.rs`.

    ~/.cache/clearvideo/venv/bin/python engine/crates/cv-npu/tests/oracle_face.py

For every frame `npu/test_yunet.py` evaluates the YuNet rule on (each take's stored frames, 215 in all), writes to
`~/.cache/clearvideo/cv-npu/face/`, raw little-endian, no header:
  luma.bin    (N, 360, 640) u8      the stretched gray the engine sends (`oracle.stretch_u8`)
  heads.bin   (N, 67200) int16      the oracle's heads in the NPU output layout (`npu/yunet_ref.py`)
  decode.bin  (N, 6) float64        `yunet_ref.decode` of those heads: score (-1 if no cell scores above 0), has box,
                                    then the 1080p box x, y, w, h (0 without a box)
Rerun after a recalibration of YuNet.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "npu"))
import oracle  # noqa: E402
import test_yunet  # noqa: E402
import yunet  # noqa: E402
import yunet_ref  # noqa: E402

OUT = oracle.CACHE / "cv-npu" / "face"


def main() -> None:
    qn = oracle.load_qnet(yunet.NET)
    scales = yunet_ref.scales_of(qn)
    offsets = yunet_ref.offsets()
    lumas, heads, decoded = [], [], []
    for take, cfg, i, g in test_yunet.frames():
        luma = oracle.stretch_u8(g)
        x = np.zeros((1, 640, 640), np.int64)
        x[0, :360] = luma
        acts = qn.forward(x)
        out = np.zeros(yunet_ref.OUT_BYTES // 2, np.int16)
        for s in yunet_ref.STRIDES:
            gs = 640 // s
            cells = np.zeros((gs, gs, 8), np.int16)
            cells[:, :, :6] = acts[f"head{s}.dw"].astype(np.int16).transpose(1, 2, 0)
            out[offsets[s] // 2: offsets[s] // 2 + cells.size] = cells.reshape(-1)
        face = yunet_ref.decode(out.view(np.uint8), scales)
        row = [-1.0, 0, 0, 0, 0, 0] if face is None else [face.score, face.box is not None, *(face.box or (0, 0, 0, 0))]
        lumas.append(luma)
        heads.append(out)
        decoded.append(np.array(row, np.float64))
        print(f"{take}/{cfg} {i}: {row}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, arr in [("luma", lumas), ("heads", heads), ("decode", decoded)]:
        path = OUT / f"{name}.bin"
        tmp = path.with_suffix(".tmp")
        np.stack(arr).astype(arr[0].dtype.newbyteorder("<")).tofile(tmp)
        tmp.replace(path)
    print(f"{OUT}: {len(lumas)} frames")


if __name__ == "__main__":
    main()
