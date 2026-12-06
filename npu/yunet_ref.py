"""Reference host decode of YuNet's NPU output, which the Rust side ports (`cv_npu::Npu::face`).

The `yunet` entry's output buffer (`yunet.layout`, cvv_layout.h): for each stride s in (8, 16, 32), at byte
YN_HEAD<s>_OFFSET, an int16 array [g][g][8] with g = YN_HEAD<s>_GRID = 640 / s: cell (r, x) row-major, 8 channels per
cell. Channels 0..5 are cls logit, obj logit, bbox dx, dy, log w, log h (6 and 7 are 0). The value of channel c is
q * YN_HEAD<s>_SCALE<c> (float32). Total 134,400 bytes: stride 8 at 0, 16 at 102,400, 32 at 128,000.

Decode, as `camera_probe.detect_face` and `oracle.decode_best_anchor`:
  v = float32(q) * float32(scale);  cls, obj = sigmoid(v0), sigmoid(v1) in float64;  score = sqrt(cls * obj)
  per stride the first maximum of score in row-major cell order; over strides 8, 16, 32 a later one wins only if
  strictly greater
  box (640x640 input units): cx = (x + v2) * s, cy = (r + v3) * s, w = exp(v4) * s, h = exp(v5) * s
  score < 0.6: no face. Else clip to the 640x360 frame: x0 = max(0, cx - w/2), y0 = max(0, cy - h/2),
  x1 = min(640, cx + w/2), y1 = min(360, cy + h/2), and scale by 3 to 1080p, truncating:
  (int(3 x0), int(3 y0), int(3 (x1 - x0)), int(3 (y1 - y0)))
The YuNet acceptance rule also needs the selected anchor: `Face.stride`, `Face.row`, `Face.col`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRIDES = (8, 16, 32)
FRAME_W, FRAME_H, SCALE_1080 = 640, 360, 3
THRESHOLD = 0.6


def offsets() -> dict[int, int]:
    """Byte offset of each stride's [g][g][8] int16 array."""
    out, at = {}, 0
    for s in STRIDES:
        out[s] = at
        at += (640 // s) ** 2 * 8 * 2
    return out


OUT_BYTES = sum((640 // s) ** 2 * 16 for s in STRIDES)


def heads_q(out) -> dict[int, np.ndarray]:
    """The output buffer -> per stride the int16 heads [6, g, g]."""
    raw = np.frombuffer(np.ascontiguousarray(out).tobytes()[:OUT_BYTES], np.int16)
    res = {}
    for s, off in offsets().items():
        g = 640 // s
        res[s] = raw[off // 2: off // 2 + g * g * 8].reshape(g, g, 8).transpose(2, 0, 1)[:6]
    return res


def scales_of(source) -> dict[int, np.ndarray]:
    """Per stride the 6 float32 channel scales, from a `yunet.layout` dict or a calibrated oracle QNet."""
    if isinstance(source, dict):
        return {s: np.array([source[f"YN_HEAD{s}_SCALE{c}"] for c in range(6)], np.float32) for s in STRIDES}
    by = source.by_name()
    return {s: np.asarray(by[f"head{s}.dw"].out_scale, np.float32) for s in STRIDES}


def heads(out, scales: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Per stride [6, g, g] float64: cls and obj probabilities, then the bbox regressions (as `oracle.yunet_heads_q`)."""
    res = {}
    for s, q in heads_q(out).items():
        v = (q.astype(np.float32) * scales[s][:, None, None]).astype(np.float64)
        v[:2] = 1 / (1 + np.exp(-v[:2]))
        res[s] = v
    return res


@dataclass
class Face:
    score: float
    box: tuple[int, int, int, int] | None      # 1080p (x, y, w, h); None below the threshold
    box640: tuple[float, float, float, float]  # (cx, cy, w, h) in input units
    stride: int
    row: int
    col: int


def decode(out, scales: dict[int, np.ndarray]) -> Face | None:
    """The best face (None if no cell scores above 0)."""
    best = None
    for s, h in heads(out, scales).items():
        score = np.sqrt(np.clip(h[0], 0, 1) * np.clip(h[1], 0, 1))
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[r, c] > (best.score if best else 0.0):
            b = h[2:6, r, c]
            box640 = ((c + b[0]) * s, (r + b[1]) * s, np.exp(b[2]) * s, np.exp(b[3]) * s)
            best = Face(float(score[r, c]), None, tuple(float(v) for v in box640), s, int(r), int(c))
    if best is None or best.score < THRESHOLD:
        return best
    cx, cy, bw, bh = best.box640
    x0, y0 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
    x1, y1 = min(FRAME_W, cx + bw / 2), min(FRAME_H, cy + bh / 2)
    k = SCALE_1080
    best.box = (int(x0 * k), int(y0 * k), int((x1 - x0) * k), int((y1 - y0) * k))
    return best
