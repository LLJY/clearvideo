# Pixel-output enhancers, pure PyTorch / CPU.
#   LPTN     https://github.com/csjliang/LPTN     (Apache-2.0)  codes/models/archs/LPTN_arch.py
#   MobileIE https://github.com/AVC2-UESTC/MobileIE (Apache-2.0)  model/lle.py (MobileIELLENetS)
# The network definitions below are ports of those files (CUDA-only bits removed, same parameter names
# so the upstream checkpoints load unchanged). Pixel-output models: `ema` is accepted and ignored.
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = Path.home() / ".cache/clearvideo/weights"

# ----------------------------------------------------------------------------------------------
# weights
# ----------------------------------------------------------------------------------------------
_LPTN_FIVEK = (
    WEIGHTS / "lptn_fivek/net_g_FiveK_numhigh3.pth",
    "11yuFgHqZe9e4OheJ9YHp9lS-4kQC1Fml",  # README "Use Pretrained Models" Google Drive file id
    "938542ae41c954759ca8c32140c133fea3f75373267ba5ab9b34d59eedda6154",
)
_MOBILEIE_URL = "https://github.com/AVC2-UESTC/MobileIE/raw/7030d125e28a0b9c30075f84f79f165acd13bdc5/pretrain/{}"
_MOBILEIE = {
    "lolv1": ("lolv1_best_slim.pkl", "d40a930fbc0435f47ce08dda17b1c630b86a501be9423b8f48dab14722fb5548"),
    "lolv2": ("lolv2_real_best_slim.pkl", "477b0391a367bc174258ad5cdc5fefa3b96e483f10e2118210870fad86fcb27c"),
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(p: Path, sha: str) -> Path:
    if _sha256(p) != sha:
        raise RuntimeError(f"{p}: sha256 mismatch (expected {sha})")
    return p


# ----------------------------------------------------------------------------------------------
# LPTN
# ----------------------------------------------------------------------------------------------
class _LapPyramidConv(nn.Module):
    """Upstream Lap_Pyramid_Conv. The 5x5 binomial blur + ::2 decimation is a stride-2 depthwise conv; the
    zero-stuffing upsample is a strided assignment. Arbitrary H, W work (upstream falls back to nearest
    interpolation when odd sizes make the levels disagree), so no padding to 2**depth is needed."""

    def __init__(self, num_high: int = 3):
        super().__init__()
        self.num_high = num_high
        k = torch.tensor([[1., 4., 6., 4., 1.],
                          [4., 16., 24., 16., 4.],
                          [6., 24., 36., 24., 6.],
                          [4., 16., 24., 16., 4.],
                          [1., 4., 6., 4., 1.]]) / 256.
        self.register_buffer("kernel", k.repeat(3, 1, 1, 1), persistent=False)

    def _blur(self, x, kernel, stride=1):
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kernel, stride=stride, groups=x.shape[1])

    def upsample(self, x):
        up = x.new_zeros(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3] * 2)
        up[:, :, ::2, ::2] = x
        return self._blur(up, 4 * self.kernel)

    def pyramid_decom(self, img):
        current, pyr = img, []
        for _ in range(self.num_high):
            down = self._blur(current, self.kernel, stride=2)
            up = self.upsample(down)
            if up.shape[2:] != current.shape[2:]:
                up = F.interpolate(up, size=current.shape[2:])
            pyr.append(current - up)
            current = down
        pyr.append(current)
        return pyr

    def pyramid_recons(self, pyr):
        image = pyr[-1]
        for level in reversed(pyr[:-1]):
            up = self.upsample(image)
            if up.shape[2:] != level.shape[2:]:
                up = F.interpolate(up, size=level.shape[2:])
            image = up + level
        return image


class _ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.block(x)


class _TransLow(nn.Module):
    def __init__(self, nrb):
        super().__init__()
        m = [nn.Conv2d(3, 16, 3, padding=1), nn.InstanceNorm2d(16), nn.LeakyReLU(),
             nn.Conv2d(16, 64, 3, padding=1), nn.LeakyReLU()]
        m += [_ResidualBlock(64) for _ in range(nrb)]
        m += [nn.Conv2d(64, 16, 3, padding=1), nn.LeakyReLU(), nn.Conv2d(16, 3, 3, padding=1)]
        self.model = nn.Sequential(*m)

    def forward(self, x):
        return torch.tanh(x + self.model(x))


class _TransHigh(nn.Module):
    def __init__(self, nrb, num_high):
        super().__init__()
        self.num_high = num_high
        m = [nn.Conv2d(9, 64, 3, padding=1), nn.LeakyReLU()]
        m += [_ResidualBlock(64) for _ in range(nrb)]
        m += [nn.Conv2d(64, 3, 3, padding=1)]
        self.model = nn.Sequential(*m)
        for i in range(num_high):
            setattr(self, f"trans_mask_block_{i}",
                    nn.Sequential(nn.Conv2d(3, 16, 1), nn.LeakyReLU(), nn.Conv2d(16, 3, 1)))

    def forward(self, x, pyr_original, fake_low):
        mask = self.model(x)
        out = []
        for i in range(self.num_high):
            orig = pyr_original[-2 - i]
            mask = F.interpolate(mask, size=orig.shape[2:])
            out.append(getattr(self, f"trans_mask_block_{i}")(torch.mul(orig, mask) + orig))
        out.reverse()  # finest level first, as pyramid_recons expects
        out.append(fake_low)
        return out


class _LPTN(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=3):
        super().__init__()
        self.lap_pyramid = _LapPyramidConv(num_high)
        self.trans_low = _TransLow(nrb_low)
        self.trans_high = _TransHigh(nrb_high, num_high)

    def forward(self, x):
        pyr = self.lap_pyramid.pyramid_decom(x)
        fake_low = self.trans_low(pyr[-1])
        size = pyr[-2].shape[2:]
        high_with_low = torch.cat([pyr[-2], F.interpolate(pyr[-1], size=size), F.interpolate(fake_low, size=size)], 1)
        return self.lap_pyramid.pyramid_recons(self.trans_high(high_with_low, pyr, fake_low))


def _load_lptn_fivek() -> _LPTN:
    path, gdrive_id, sha = _LPTN_FIVEK
    if not path.exists():
        import gdown  # only needed for the first download

        path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=gdrive_id, output=str(path), quiet=True)
    _check(path, sha)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    # upstream's Trans_high.forward rebinds `self.trans_mask_block` on every call, so the checkpoint carries a
    # stray duplicate (copy of trans_mask_block_2) that never takes part in the forward pass.
    sd = {k: v for k, v in sd.items() if not k.startswith("trans_high.trans_mask_block.")}
    # test_FiveK.yml: nrb_low=5, nrb_high=3, num_high=3
    net = _LPTN(nrb_low=5, nrb_high=3, num_high=3)
    net.load_state_dict(sd)
    return net


# ----------------------------------------------------------------------------------------------
# MobileIE (lle task, re-parameterized "slim" network)
# ----------------------------------------------------------------------------------------------
class _FSTS(nn.Module):
    def __init__(self, block1, channels):
        super().__init__()
        self.block1 = block1
        self.weight1 = nn.Parameter(torch.zeros(1))
        self.weight2 = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        x1 = self.block1(x)
        return (self.weight1 * x1) * (self.weight2 * x1) + self.bias


class _MobileIELLENetS(nn.Module):
    def __init__(self, channels=12):
        super().__init__()
        self.head = _FSTS(nn.Sequential(nn.Conv2d(3, channels, 5, 1, 2), nn.PReLU(channels),
                                        nn.Conv2d(channels, channels, 3, 1, 1)), channels)
        self.body = _FSTS(nn.Conv2d(channels, channels, 3, 1, 1), channels)
        self.att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.att1 = nn.Sequential(nn.Conv2d(1, channels, 1, 1), nn.Sigmoid())
        self.tail = nn.Conv2d(channels, 3, 3, 1, 1)

    def forward(self, x):
        x1 = self.body(self.head(x))
        x2 = self.att(x1)  # global (whole-frame) channel attention
        max_out, _ = torch.max(x2 * x1, dim=1, keepdim=True)
        x3 = self.att1(max_out)
        return self.tail(torch.mul(x3, x2) * x1)


def _load_mobileie(which: str) -> _MobileIELLENetS:
    fname, sha = _MOBILEIE[which]
    path = WEIGHTS / "mobileie" / fname
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_MOBILEIE_URL.format(fname)) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
    _check(path, sha)
    net = _MobileIELLENetS(12)  # config/lle.yaml: channels=12
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net


# ----------------------------------------------------------------------------------------------
# contract
# ----------------------------------------------------------------------------------------------
class Enhancer:
    """Pixel-output enhancer: (1,3,H,W) float32 sRGB [0,1] -> same shape, clamped to [0,1]."""

    def __init__(self, name: str, net: nn.Module):
        self.name = name
        self.net = net.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, ema: float = 0.0) -> torch.Tensor:
        return self.net(x).clamp_(0.0, 1.0)

    def reset(self) -> None:
        pass


ENHANCERS: dict[str, Callable[[], Enhancer]] = {
    "lptn_fivek": lambda: Enhancer("lptn_fivek", _load_lptn_fivek()),
    "mobileie_lolv2": lambda: Enhancer("mobileie_lolv2", _load_mobileie("lolv2")),
    "mobileie_lolv1": lambda: Enhancer("mobileie_lolv1", _load_mobileie("lolv1")),
}
