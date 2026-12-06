"""svdlut_fivek / svdlut_ppr10k_a ports vs upstream SVDLUT with its own CPU slicing
kernel, on upstream's demo image. Expected: ~148 dB port vs upstream-CPU for both,
~72.7 dB vs the shipped demo PNG (fiveK), and identical predicted tensors.

Also shows why the port keeps upstream's integer division in the spatial grid
coordinate (x // (w-1)): with the intended float math the fiveK demo drops to
~12 dB, so the checkpoints were trained with the bug."""
import os
import sys
import types
import warnings

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from common import BUILD, SRC

warnings.filterwarnings("ignore")
S = SRC / "SVDLUT"
sys.path.insert(0, str(BUILD / "svd"))
os.chdir(S)
sys.path.insert(0, str(S))
from models import SVDLUT  # noqa: E402  (upstream; imports the compiled slicing kernel)

import enhance_lut as E  # noqa: E402

CONFIGS = {  # upstream demo.py settings per checkpoint
    "fiveK": ("pretrained/fiveK_sRGB.pth", "svdlut_fivek", dict(backbone_type="cnn", lut_n_ranks=8, lut_weight_ranks=8)),
    "ppr": ("pretrained/ppr10K_a.pth", "svdlut_ppr10k_a", dict(backbone_type="resnet", lut_n_ranks=10, lut_weight_ranks=10)),
}
COMMON = dict(backbone_coef=8, lut_n_vertices=33, grid_n_vertices=17, grid_n_ranks=8, ch_per_grid=2,
              grid_weight_ranks=8, lut_n_singular=8, grid_n_singular=8)


def u8(t):  # demo.py saves with a truncating cast
    return (t * 255).clamp(0, 255).to(torch.uint8).float()


def psnr(a, b, peak=1.0):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(peak ** 2 / mse) if mse > 0 else float("inf")


img = TF.to_tensor(Image.open("demo_img/input/a4632.jpg")).unsqueeze(0)
refpng = torch.from_numpy(np.array(Image.open("demo_img/result/a4632.png"))).permute(2, 0, 1).float().unsqueeze(0)

src = open(E.__file__).read()
fixed_src = (src.replace('torch.div(torch.arange(w), w - 1, rounding_mode="floor")', "torch.arange(w) / (w - 1)")
                .replace('torch.div(torch.arange(h), h - 1, rounding_mode="floor")', "torch.arange(h) / (h - 1)"))
assert fixed_src != src, "integer-division grid coordinate no longer found in enhance_lut.py"
fixed = types.ModuleType("E_float_coords")
fixed.__file__ = E.__file__
exec(compile(fixed_src, "E_float_coords", "exec"), fixed.__dict__)

for kind, (ckpt, name, cfg) in CONFIGS.items():
    m = SVDLUT(**COMMON, **cfg)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    with torch.no_grad():
        up, _, _, g3, gb = m(img)
    up = up.clamp(0, 1)
    print(f"{kind}: upstream-CPU vs demo png {psnr(u8(up), refpng, 255):.2f} dB")
    for aa in (False, True):
        e = E.ENHANCERS[name]()
        e.antialias = aa
        out = e(img)
        print(f"  port antialias={aa}: vs upstream-CPU {psnr(out, up):.2f} dB (maxabs {(out - up).abs().max():.1e}), "
              f"vs demo png {psnr(u8(out), refpng, 255):.2f} dB")
        if not aa:
            p = e._prev
            print(f"    predicted lut maxabs {(p[0].view(1, 3, 3, 33, 33) - g3).abs().max():.1e}, "
                  f"grid maxabs {(p[3].view(1, 6, 3, 17, 17) - gb).abs().max():.1e}")
    out_f = fixed.ENHANCERS[name]()(img)
    print(f"  port with float grid coords: vs demo png {psnr(u8(out_f), refpng, 255):.2f} dB, "
          f"vs upstream-CPU {psnr(out_f, up):.2f} dB")
