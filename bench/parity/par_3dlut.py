"""lut3d_fivek port vs upstream Image-Adaptive-3DLUT (sRGB paired weights) with its
own CPU trilinear kernel, on upstream's demo image. Expected: ~145 dB with
antialias=False (the default), and kernel-only max abs error ~1e-7."""
import os
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from common import BUILD, SRC

S = SRC / "Image-Adaptive-3DLUT"
sys.path.insert(0, str(BUILD / "tri3d"))
os.chdir(S)
sys.path.insert(0, str(S))
import models_x as M  # noqa: E402  (upstream; imports the compiled `trilinear`)

import enhance_lut as E  # noqa: E402


def psnr(a, b, q=False):
    if q:
        a, b = ((t * 255 + .5).clamp(0, 255).floor() / 255 for t in (a, b))
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1 / mse) if mse > 0 else float("inf")


img = TF.to_tensor(Image.open("demo_images/sRGB/a1629.jpg")).unsqueeze(0)
luts = [M.Generator3DLUT_identity(), M.Generator3DLUT_zero(), M.Generator3DLUT_zero()]
clf = M.Classifier()
L = torch.load("pretrained_models/sRGB/LUTs.pth", map_location="cpu")
for i, lut in enumerate(luts):
    lut.load_state_dict(L[str(i)])
clf.load_state_dict(torch.load("pretrained_models/sRGB/classifier.pth", map_location="cpu"))
clf.eval()
tri = M.TrilinearInterpolation()
with torch.no_grad():
    pred = clf(img).squeeze()
    lut = sum(p * l.LUT for p, l in zip(pred, luts))
    ref_raw = tri(lut, img)[1]
ref = ref_raw.clamp(0, 1)  # upstream output is unclamped (about -0.13..1.08)
print("upstream blend weights", [round(v, 4) for v in pred.tolist()])

for aa in (False, True):
    e = E.ENHANCERS["lut3d_fivek"]()
    e.antialias = aa
    out = e(img)
    print(f"antialias={aa}: PSNR float {psnr(out, ref):.2f}  uint8 {psnr(out, ref, True):.2f}  "
          f"maxabs {(out - ref).abs().max():.2e}")
print(f"kernel only, same LUT: maxabs {(E._lut3d_apply(lut, img) - ref_raw).abs().max():.2e}")
