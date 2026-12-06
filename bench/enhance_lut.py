# Pure-torch CPU ports of two LUT-based image enhancers.
#   Image-Adaptive-3DLUT (sRGB paired) -- https://github.com/HuiZeng/Image-Adaptive-3DLUT (Apache-2.0)
#   SVDLUT (ICCV 2025)                 -- https://github.com/WontaeaeKim/SVDLUT           (Apache-2.0)
# Network definitions follow models_x.py / models.py; the C++/CUDA trilinear, slicing and LUT-transform
# kernels (trilinear_cpp/src/trilinear.cpp, kernel_code/bilateral_slicing_LUTTransform/src/*_cpu.cpp)
# are re-expressed with F.grid_sample. Weights are the upstream checkpoints, unmodified.
#
# Contract: Enhancer(x: (1,3,H,W) float32 sRGB in [0,1], ema) -> same shape, clamped to [0,1].
# With ema > 0 the *predicted parameters* are smoothed across calls: p = ema*p_prev + (1-ema)*p_new.
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

WEIGHTS_DIR = Path(os.environ.get("CLEARVIDEO_WEIGHTS", Path.home() / ".cache/clearvideo/weights"))


def _load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


class Enhancer:
    name: str

    def __init__(self) -> None:
        self._prev: tuple[torch.Tensor, ...] | None = None

    def reset(self) -> None:
        self._prev = None

    def _smooth(self, params: tuple[torch.Tensor, ...], ema: float) -> tuple[torch.Tensor, ...]:
        if ema > 0 and self._prev is not None:
            params = tuple(ema * p0 + (1 - ema) * p for p0, p in zip(self._prev, params))
        self._prev = params
        return params

    def __call__(self, x: torch.Tensor, ema: float = 0.0) -> torch.Tensor:
        raise NotImplementedError


def _analysis(x: torch.Tensor, size: int, antialias: bool) -> torch.Tensor:
    # Upstream feeds the full image into nn.Upsample(size, 'bilinear') (no antialias), which is what the
    # default (antialias=False) reproduces. On 1080p that point-samples 2x2 neighbourhoods and can alias
    # sensor noise into the predicted parameters; antialias=True low-passes instead (changes predictions).
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=antialias)


# --------------------------------------------------------------------------------------------------
# Image-Adaptive-3DLUT
# --------------------------------------------------------------------------------------------------
def _discriminator_block(cin: int, cout: int, norm: bool) -> list[nn.Module]:
    layers: list[nn.Module] = [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.LeakyReLU(0.2)]
    if norm:
        layers.append(nn.InstanceNorm2d(cout, affine=True))
    return layers


def _lut3d_classifier() -> nn.Sequential:
    # models_x.Classifier; index 0 (nn.Upsample upstream) is done by _analysis() so keys stay "model.N.*".
    return nn.Sequential(
        nn.Identity(),
        nn.Conv2d(3, 16, 3, stride=2, padding=1),
        nn.LeakyReLU(0.2),
        nn.InstanceNorm2d(16, affine=True),
        *_discriminator_block(16, 32, True),
        *_discriminator_block(32, 64, True),
        *_discriminator_block(64, 128, True),
        *_discriminator_block(128, 128, False),
        nn.Dropout(p=0.5),
        nn.Conv2d(128, 3, 8, padding=0),
    )


def _lut3d_apply(lut: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """trilinear.cpp: lut (3,D,D,D) indexed [out_ch, b, g, r]; position = v / binsize, binsize = 1.000001/(D-1)."""
    # grid_sample(align_corners=True) maps n in [-1,1] to v*(D-1); matching the upstream binsize needs
    # n = 2*v/1.000001 - 1. Grid order is (W,H,D) = (r,g,b), exactly the LUT's last three axes reversed.
    grid = (x * (2 / 1.000001) - 1).permute(0, 2, 3, 1).unsqueeze(1)
    out = F.grid_sample(lut.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[:, :, 0]


class Lut3D(Enhancer):
    def __init__(self, name: str, weights: Path, antialias: bool = False) -> None:
        super().__init__()
        self.name = name
        self.antialias = antialias
        self.classifier = _lut3d_classifier().eval()
        sd = {k.removeprefix("model."): v for k, v in _load(weights / "classifier.pth").items()}
        self.classifier.load_state_dict(sd)
        luts = _load(weights / "LUTs.pth")
        # LUTs["0"], ["1"], ["2"] each hold {"LUT": (3,33,33,33)}; blend weights come from the classifier.
        self.luts = torch.stack([luts[str(i)]["LUT"] for i in range(3)])

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, ema: float = 0.0) -> torch.Tensor:
        (w,) = self._smooth((self.classifier(_analysis(x, 256, self.antialias)).flatten(),), ema)
        lut = torch.tensordot(w, self.luts, dims=1)
        return _lut3d_apply(lut, x).clamp_(0, 1)


# --------------------------------------------------------------------------------------------------
# SVDLUT
# --------------------------------------------------------------------------------------------------
_LUT_V, _LUT_SV = 33, 8  # lut_n_vertices, lut_n_singular (demo.py defaults; both checkpoints)
_GRID_V, _GRID_PER_CH = 17, 2  # grid_n_vertices, ch_per_grid


def _svdlut_backbone(kind: str) -> tuple[nn.Module, int, int]:
    """Returns (module, analysis size, feature dim)."""
    if kind == "resnet":
        net = torchvision.models.resnet18(weights=None)
        net.fc = nn.Identity()
        return net, 224, 512
    c = 8  # backbone_coef
    net = nn.Sequential(
        nn.Identity(),
        nn.Conv2d(3, c, 3, stride=2, padding=1),
        nn.LeakyReLU(0.2),
        nn.InstanceNorm2d(c, affine=True),
        *_discriminator_block(c, 2 * c, True),
        *_discriminator_block(2 * c, 4 * c, True),
        *_discriminator_block(4 * c, 8 * c, True),
        *_discriminator_block(8 * c, 8 * c, False),
        nn.Dropout(p=0.5),
        nn.AvgPool2d(5, stride=2),
        nn.Flatten(),
    )
    return net, 256, 32 * c


def _sample(tables: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    # tables (N,C,V,V) indexed [row, col]; grid (N,H,W,2) = (col, row) in [-1,1]
    return F.grid_sample(tables, grid, mode="bilinear", padding_mode="border", align_corners=True)


class SVDLUT(Enhancer):
    def __init__(self, name: str, ckpt: Path, backbone: str, antialias: bool = False) -> None:
        super().__init__()
        self.name = name
        self.antialias = antialias
        sd = _load(ckpt)
        self.backbone, self.size, _ = _svdlut_backbone(backbone)
        self.backbone.load_state_dict({k.removeprefix("backbone.model."): v for k, v in sd.items() if k.startswith("backbone.")})
        self.backbone.eval()
        self.heads = {k: v for k, v in sd.items() if not k.startswith("backbone.")}

    def _head(self, prefix: str, bank: str, feat: torch.Tensor) -> torch.Tensor:
        h = self.heads
        w = F.linear(feat, h[f"{prefix}.weights_generator.weight"], h[f"{prefix}.weights_generator.bias"])
        return F.linear(w, h[f"{prefix}.{bank}.weight"], h[f"{prefix}.{bank}.bias"])

    def _predict(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feat = self.backbone(_analysis(x, self.size, self.antialias)).flatten(1)
        # Gen_2D_SVD_LUT: lut = U diag(s) V per (colour, pair) -> (3 colours, 3 pairs rg/rb/gb, V, V)
        n_svd = 2 * _LUT_V * _LUT_SV + _LUT_SV
        svd = self._head("gen_2d_lut", "basis_luts_bank", feat).view(-1, n_svd)
        u = svd[:, : _LUT_V * _LUT_SV].view(-1, _LUT_V, _LUT_SV)
        s = svd[:, _LUT_V * _LUT_SV : (_LUT_V + 1) * _LUT_SV]
        v = svd[:, (_LUT_V + 1) * _LUT_SV :].view(-1, _LUT_SV, _LUT_V)
        lut = torch.bmm(u * s.unsqueeze(1), v).view(3, 3, _LUT_V, _LUT_V)
        lw = self._head("gen_2d_lut_weight_bias", "basis_luts_bank", feat).view(3, 4)
        grid = self._head("gen_2d_bilateral", "basis_grids_bank", feat).view(3 * _GRID_PER_CH, 3, _GRID_V, _GRID_V)
        gw = self._head("gen_2d_grid_weight_bias", "basis_luts_bank", feat).view(_GRID_PER_CH, 4 * 3)
        return lut, lw[:, :3], lw[:, 3], grid, gw[:, :9], gw[:, 9:]

    @staticmethod
    def _transform(x: torch.Tensor, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """bilateral2D_slicing_LUTTransform (*_cpu.cpp forward), folded into 18 bilinear table lookups.

        Per pixel and output colour c the kernel adds, with j = i + ch_per_grid*c, flat grid_weights[3j+k]
        and flat grid_bias[j] (the kernel indexes both flat, not per (i,c)):
            sum_i  gw[3j]  *bil(grid[j,0]; x,y) + gw[3j+1]*bil(grid[j,1]; x,ch_c) + gw[3j+2]*bil(grid[j,2]; y,ch_c) + gb[j]
          + lw[c,0]*bil(lut[c,0]; r,g) + lw[c,1]*bil(lut[c,1]; r,b) + lw[c,2]*bil(lut[c,2]; g,b) + lb[c]
        Interpolation is linear in the tables and the weights are per image, so weights are folded into the
        tables first. Table axes are [second, first] (flat index first + second*dim); the output is relu'ed.
        """
        lut, lw, lb, grid, gw, gb = params
        h, w = x.shape[-2:]
        gtab = (gw.reshape(3 * _GRID_PER_CH, 3, 1, 1) * grid).view(3, _GRID_PER_CH, 3, _GRID_V, _GRID_V).sum(1)  # (c,k,V,V)
        ltab = lut * lw.unsqueeze(-1).unsqueeze(-1)  # (c,pair,V,V)
        bias = lb + gb.reshape(3, _GRID_PER_CH).sum(1)

        img = x[0] * 2 - 1  # (3,H,W) in [-1,1]
        # Upstream computes x = x_ / (width - 1) with *integer* operands (CPU and CUDA kernels alike), so
        # x is 1 on the last column and 0 elsewhere (likewise y). The checkpoints were trained with it.
        xn = (torch.div(torch.arange(w), w - 1, rounding_mode="floor") * 2 - 1).float().expand(h, w)
        yn = (torch.div(torch.arange(h), h - 1, rounding_mode="floor") * 2 - 1).float()[:, None].expand(h, w)

        out = _sample(gtab[:, 0].unsqueeze(0), torch.stack([xn, yn], -1).unsqueeze(0))[0]  # (3,H,W)
        a = torch.cat([xn.expand(3, h, w), yn.expand(3, h, w)])
        t = torch.cat([gtab[:, 1], gtab[:, 2]]).unsqueeze(1)  # (6,1,V,V): x/r,x/g,x/b,y/r,y/g,y/b
        sl = _sample(t, torch.stack([a, img.repeat(2, 1, 1)], -1))  # (6,1,H,W)
        out += sl[:3, 0] + sl[3:, 0]
        r, g, b = img
        pairs = torch.stack([torch.stack([r, g], -1), torch.stack([r, b], -1), torch.stack([g, b], -1)])  # (3,H,W,2)
        out += _sample(ltab.transpose(0, 1), pairs).sum(0)  # (3pair,3c,V,V) -> (3,3c,H,W) -> (3c,H,W)
        out += bias[:, None, None]
        return out.unsqueeze(0)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, ema: float = 0.0) -> torch.Tensor:
        params = self._smooth(self._predict(x), ema)
        return self._transform(x, params).clamp_(0, 1)  # relu + clamp


def _lut3d_fivek() -> Enhancer:
    return Lut3D("lut3d_fivek", WEIGHTS_DIR / "lut3d_fivek")


def _svdlut_fivek() -> Enhancer:
    return SVDLUT("svdlut_fivek", WEIGHTS_DIR / "svdlut/fiveK_sRGB.pth", "cnn")


def _ppr10k_ckpt(expert: str) -> Path:
    return WEIGHTS_DIR / f"svdlut/ppr10K_{expert}.pth"


def _svdlut_ppr10k(expert: str) -> Callable[[], Enhancer]:
    """PPR10K ships one model per retoucher (a, b, c): same network, different style."""
    return lambda: SVDLUT(f"svdlut_ppr10k_{expert}", _ppr10k_ckpt(expert), "resnet")


ENHANCERS: dict[str, Callable[[], Enhancer]] = {
    "lut3d_fivek": _lut3d_fivek,
    "svdlut_fivek": _svdlut_fivek,
    **{f"svdlut_ppr10k_{e}": _svdlut_ppr10k(e) for e in "abc"},
}

# The PPR10K retoucher the engine ships: the shipped chain (chains.SHIPPED_CHAIN), the NPU oracle and calibration,
# and the heads export (npu/export_heads.py) all read it from here.
SHIPPED_RETOUCHER = "c"
SVDLUT_SHIPPED = f"svdlut_ppr10k_{SHIPPED_RETOUCHER}"
SVDLUT_SHIPPED_CKPT = _ppr10k_ckpt(SHIPPED_RETOUCHER)
