"""Contract check for every enhancer in enhance_lut.py: output shape/range/finite on
a 1080p frame, CPU time, and the parameter EMA semantics (p = ema*p_prev +
(1-ema)*p_new; reset() clears the state). Needs only the weights, no upstream."""
import time
import warnings

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from common import SRC

import enhance_lut as E

warnings.filterwarnings("ignore")
img = TF.to_tensor(Image.open(SRC / "Image-Adaptive-3DLUT/demo_images/sRGB/a1629.jpg")).unsqueeze(0)
x = F.interpolate(img, size=(1080, 1920), mode="bilinear", align_corners=False).clamp(0, 1).contiguous()
x2 = (x * 0.7).contiguous()
for name, factory in E.ENHANCERS.items():
    e = factory()
    times = []
    for _ in range(3):
        t = time.perf_counter()
        y = e(x)
        times.append(time.perf_counter() - t)
    assert y.shape == x.shape and y.dtype == torch.float32 and torch.isfinite(y).all() and 0 <= y.min() and y.max() <= 1
    e.reset(); e(x2); p_new = e._prev
    e.reset(); e(x); p_old = e._prev
    e(x2, ema=0.9)
    blend_ok = all(torch.allclose(g, 0.9 * a + 0.1 * b, atol=1e-5) for g, a, b in zip(e._prev, p_old, p_new))
    e.reset()
    print(f"{name}: {min(times):.2f} s per 1080p frame, ema blend ok {blend_ok}, reset ok {e._prev is None}")
