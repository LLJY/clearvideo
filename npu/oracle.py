#!/usr/bin/env python3
"""Integer numpy oracle for the two NPU networks of ClearVideo (SVDLUT's ResNet-18 backbone, YuNet).

Run with ~/.cache/clearvideo/venv/bin/python (torch CPU, onnx, onnxruntime, OpenCV). Sub-commands:

    oracle.py prep       render the engine's NPU inputs from the clips with the prototype functions
    oracle.py inventory  per-layer tables (MACs, weight bytes, activation bytes) of both graphs
    oracle.py calibrate  choose the activation scales, write ~/.cache/clearvideo/npu-build/<net>_q.npz
    oracle.py parity     SVDLUT (>= 40 dB) and YuNet (IoU, score, misses) against fp32, per take
    oracle.py sizing     dispatch-time estimate per layer and network from the measured kernel rates
    oracle.py dump-acts  real u8 activations of the calibrated ResNet, for the hardware tests (no torch needed there)

Arithmetic (what the kernels in npu/kernels implement, bit for bit):

* Activations are u8 (after a ReLU, and the network input) or s8 (before a ReLU), zero point 0, one fp32 scale
  per tensor. Tensors that only depthwise convolutions (or the host) read may carry one scale per channel.
* Weights are s8, one scale per output channel; biases are s32 in the accumulator's unit.
* acc = sum(x_q * w_q) in int32. Output:  y = clip(rne_S((acc + bias[c]) * mult[c] [+ skip_q * skip_mult]), lo, hi)
  where mult/skip_mult are int32 fixed-point factors, S a per-layer shift and rne_S the round-half-to-even
  right shift of the exact int64 product (`requant`). No float arithmetic runs on the device.
* maxpool works on the quantized values, global average pooling returns int32 sums (the host applies s/49).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))

CLIPS = Path.home() / ".local/share/clearvideo/clips"
CACHE = Path.home() / ".cache/clearvideo"
CALIB = CACHE / "npu-calib"
BUILD = CACHE / "npu-build"
GOLDEN = CACHE / "golden"
YUNET = CACHE / "models/yunet.onnx"
TAKES = ("20261206-143831", "20261206-145214", "empty-window")
EVAL_CONFIG = "tuned_flat"
CALIB_CONFIGS = ("stock", "tuned", "tuned_bc2")  # held out from the evaluation clip
START = 5  # first processed source frame, as the golden fixtures and `chains.py`
MULT_BITS = 22  # the largest fixed-point multiplier of a layer is scaled to 2^22


# =============================================================================================
# Inputs: what the engine sends the NPU
# =============================================================================================
def gray_small(rgb_u8: np.ndarray) -> np.ndarray:
    """`chains.face_of`: cv2 RGB2GRAY u8, INTER_AREA to 640x360."""
    import cv2

    return cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)


def stretch_f32(small: np.ndarray) -> np.ndarray:
    """`camera_probe.detect_face` preprocessing: g * 255 / max(p99.5, 16), clipped to 255 (float)."""
    g = small.astype(np.float32)
    g *= 255 / max(float(np.percentile(g, 99.5)), 16.0)
    return np.minimum(g, 255)


def stretch_u8(small: np.ndarray) -> np.ndarray:
    """What the engine sends YuNet: the stretched gray rounded to u8 (`floor(x + 0.5)`)."""
    return (stretch_f32(small) + 0.5).astype(np.uint8)


def analysis224(pre: np.ndarray) -> np.ndarray:
    """`enhance_lut._analysis` of the unclipped pre-chain output (HWC float32) -> float32 HWC 224x224x3."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(pre.transpose(2, 0, 1)))[None]
    return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False, antialias=False)[0].permute(1, 2, 0).numpy()


def to_u8(x: np.ndarray) -> np.ndarray:
    """The engine's transport: clip to [0, 1], `x * 255 + 0.5` truncated."""
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def prep(take: str, config: str, n: int, keep_pre: bool = False, start: int = START) -> Path:
    """Run `chains.AdaptiveDenoise` over a clip and store the NPU inputs of every frame."""
    import chains

    out = CALIB / take / config
    out.mkdir(parents=True, exist_ok=True)
    frames = chains.read_frames(CLIPS / take / f"{config}.mkv", start, n)
    stage = chains.AdaptiveDenoise()
    an, small = [], []
    pre_mm = None
    if keep_pre:
        pre_mm = np.lib.format.open_memmap(out / "pre.npy", mode="w+", dtype=np.float16,
                                            shape=(len(frames), chains.H, chains.W, 3))
    t0 = time.time()
    for i, f in enumerate(frames):
        y = stage(f.astype(np.float32) / 255, {"face": None})
        an.append(analysis224(y))
        small.append(gray_small(f))
        if pre_mm is not None:
            pre_mm[i] = y.astype(np.float16)
        print(f"{take}/{config}: frame {i + 1}/{len(frames)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    if pre_mm is not None:
        pre_mm.flush()
    an = np.stack(an)
    np.savez(out / "inputs.npz", an224=an, rgb224=to_u8(an), gray_small=np.stack(small), start=start)
    return out


def prep_gray(take: str, config: str) -> Path:
    """The face-detector input of the first 80 frames of a clip (no pre-chain needed)."""
    import chains

    out = CALIB / take / config
    out.mkdir(parents=True, exist_ok=True)
    frames = chains.read_frames(CLIPS / take / f"{config}.mkv", 0, 80)
    np.savez(out / "gray_all.npz", gray_small=np.stack([gray_small(f) for f in frames]))
    return out


def load_inputs(take: str, config: str) -> dict[str, np.ndarray]:
    """rgb224 u8 [N,224,224,3], an224 f32 (the unclipped `_analysis` output), gray_small u8 [N,360,640]."""
    z = np.load(CALIB / take / config / "inputs.npz")
    return {k: z[k] for k in z.files}


def load_gray_all(take: str, config: str) -> np.ndarray:
    return np.load(CALIB / take / config / "gray_all.npz")["gray_small"]


# =============================================================================================
# Graph IR
# =============================================================================================
@dataclass
class Layer:
    name: str                       # also the name of the tensor it produces
    op: str                         # conv | dw | maxpool | add | avgpool
    src: list[str]                  # input tensor names; add: [a, b]
    cin: int
    cout: int
    hin: int
    win: int
    hout: int
    wout: int
    k: int = 1
    stride: int = 1
    pad: int = 0
    w: np.ndarray | None = None     # fp32 [cout, cin // groups, k, k], BN folded
    b: np.ndarray | None = None     # fp32 [cout]
    relu: bool = False
    skip: str | None = None         # conv: tensor added to the accumulator output (residual), before the ReLU
    up2: bool = False               # add: the second input is nearest-upsampled x2 first
    pruned: bool = False


@dataclass
class Net:
    name: str
    input: str
    in_shape: tuple[int, int, int]
    layers: list[Layer]
    outputs: list[str] = field(default_factory=list)

    def by_name(self) -> dict[str, Layer]:
        return {l.name: l for l in self.layers}

    def consumers(self) -> dict[str, list[Layer]]:
        c: dict[str, list[Layer]] = {}
        for l in self.layers:
            for s in l.src + ([l.skip] if l.skip else []):
                c.setdefault(s, []).append(l)
        return c

    def shapes(self) -> dict[str, tuple[int, int, int]]:
        s = {self.input: self.in_shape}
        for l in self.layers:
            s[l.name] = (l.cout, l.hout, l.wout)
        return s


def _hw(h: int, k: int, s: int, p: int) -> int:
    return (h + 2 * p - k) // s + 1


def _conv_layer(name, src, shapes, w, b, stride, pad, relu, groups=1, skip=None) -> Layer:
    cin, hin, win = shapes[src]
    cout, _, k, _ = w.shape
    op = "dw" if groups > 1 else "conv"
    if groups > 1:
        assert groups == cin == cout, (name, groups, cin, cout)
    return Layer(name, op, [src], cin, cout, hin, win, _hw(hin, k, stride, pad), _hw(win, k, stride, pad), k, stride, pad,
                 np.ascontiguousarray(w, np.float32), np.ascontiguousarray(b, np.float32), relu, skip)


def resnet18_net() -> Net:
    """torchvision resnet18 with fc = Identity, loaded with the shipped SVDLUT PPR10K retoucher's backbone
    (`enhance_lut.SVDLUT_SHIPPED`), BN folded."""
    import torch
    import enhance_lut

    mod, _, _ = enhance_lut._svdlut_backbone("resnet")
    sd = torch.load(enhance_lut.SVDLUT_SHIPPED_CKPT, map_location="cpu", weights_only=True)
    mod.load_state_dict({k.removeprefix("backbone.model."): v for k, v in sd.items() if k.startswith("backbone.")})
    mod.eval()

    def fold(conv, bn):
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        w = conv.weight.double() * scale[:, None, None, None]
        b = bn.bias.double() - bn.running_mean.double() * scale
        return w.detach().float().numpy(), b.detach().float().numpy()

    shapes = {"x": (3, 224, 224)}
    layers: list[Layer] = []

    def add(l: Layer):
        layers.append(l)
        shapes[l.name] = (l.cout, l.hout, l.wout)

    w, b = fold(mod.conv1, mod.bn1)
    add(_conv_layer("conv1", "x", shapes, w, b, 2, 3, True))
    c, h, ww = shapes["conv1"]
    add(Layer("maxpool", "maxpool", ["conv1"], c, c, h, ww, _hw(h, 3, 2, 1), _hw(ww, 3, 2, 1), 3, 2, 1))
    prev = "maxpool"
    for li in range(1, 5):
        for bi, blk in enumerate(getattr(mod, f"layer{li}")):
            stride = blk.conv1.stride[0]
            n1, n2, nd = f"layer{li}.{bi}.conv1", f"layer{li}.{bi}.conv2", f"layer{li}.{bi}.ds"
            w, b = fold(blk.conv1, blk.bn1)
            add(_conv_layer(n1, prev, shapes, w, b, stride, 1, True))
            skip = prev
            if blk.downsample is not None:
                w, b = fold(blk.downsample[0], blk.downsample[1])
                add(_conv_layer(nd, prev, shapes, w, b, stride, 0, False))
                skip = nd
            w, b = fold(blk.conv2, blk.bn2)
            add(_conv_layer(n2, n1, shapes, w, b, 1, 1, True, skip=skip))
            prev = n2
    c, h, ww = shapes[prev]
    add(Layer("avgpool", "avgpool", [prev], c, c, h, ww, 1, 1))
    return Net("resnet18", "x", (3, 224, 224), layers, ["avgpool"])


def yunet_net(h: int = 640, w: int = 640) -> Net:
    """YuNet (opencv_zoo 2023mar) at 1 x 1 x h x w gray input, landmark branches pruned, the replicated
    gray channels folded into conv0, and the cls/obj/bbox branch of each stride merged into one 1x1 conv
    (64 -> 6: cls, obj, bbox x4) and one depthwise 3x3 conv, which is exact: they share their input."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(YUNET))
    init = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
    attrs = lambda n: {a.name: (list(a.ints) if a.ints else (a.s.decode() if a.s else a.i)) for a in n.attribute}  # noqa: E731

    shapes = {"x": (1, h, w)}
    layers: list[Layer] = []
    tname: dict[str, str] = {m.graph.input[0].name: "x"}   # onnx tensor -> our tensor
    pending_up: dict[str, str] = {}                        # onnx Resize output -> our source tensor

    def add(l: Layer):
        layers.append(l)
        shapes[l.name] = (l.cout, l.hout, l.wout)

    head_nodes = []
    for n in m.graph.node:
        a = attrs(n)
        if n.op_type == "Conv":
            if n.input[1].startswith("bbox_head."):
                head_nodes.append(n)
                continue
            wt, bt = init[n.input[1]], init[n.input[2]]
            if n.input[0] == m.graph.input[0].name:
                wt = wt.sum(1, keepdims=True)          # replicated gray channels: one channel
            add(_conv_layer(n.name, tname[n.input[0]], shapes, wt, bt, a["strides"][0], a["pads"][0], False, a["group"]))
            tname[n.output[0]] = n.name
        elif n.op_type == "Relu":
            src = tname[n.input[0]]
            (layer,) = [l for l in layers if l.name == src]
            layer.relu = True
            tname[n.output[0]] = src
        elif n.op_type == "MaxPool":
            src = tname[n.input[0]]
            c, hh, ww = shapes[src]
            kk = a["kernel_shape"][0]
            add(Layer(n.name, "maxpool", [src], c, c, hh, ww, hh // kk, ww // kk, kk, a["strides"][0], 0))
            tname[n.output[0]] = n.name
        elif n.op_type == "Resize":
            assert a["mode"] == "nearest" and a["coordinate_transformation_mode"] == "asymmetric"
            pending_up[n.output[0]] = tname[n.input[0]]
        elif n.op_type == "Add":
            ia, ib = n.input
            up = ib in pending_up
            assert up != (ia in pending_up)
            sa, sb = (tname[ia], pending_up[ib]) if up else (tname[ib], pending_up[ia])
            c, hh, ww = shapes[sa]
            assert shapes[sb] == (c, hh // 2, ww // 2), (shapes[sa], shapes[sb])
            add(Layer(n.name, "add", [sa, sb], c, c, hh, ww, hh, ww, up2=True))
            tname[n.output[0]] = n.name

    # the three prediction branches per stride: stride 8/16/32 <- multi_level_*.{0,1,2}
    outputs = []
    for lvl, stride in enumerate((8, 16, 32)):
        conv1 = {nm: [n for n in head_nodes if n.input[1] == f"bbox_head.multi_level_{nm}.{lvl}.conv1.weight"][0]
                 for nm in ("cls", "obj", "bbox")}
        srcs = {tname[n.input[0]] for n in conv1.values()}
        assert len(srcs) == 1
        src = srcs.pop()
        pw_w = np.concatenate([init[f"bbox_head.multi_level_{nm}.{lvl}.conv1.weight"] for nm in ("cls", "obj", "bbox")])
        pw_b = np.concatenate([init[f"bbox_head.multi_level_{nm}.{lvl}.conv1.bias"] for nm in ("cls", "obj", "bbox")])
        dw_w = np.concatenate([init[f"bbox_head.multi_level_{nm}.{lvl}.conv2.weight"] for nm in ("cls", "obj", "bbox")])
        dw_b = np.concatenate([init[f"bbox_head.multi_level_{nm}.{lvl}.conv2.bias"] for nm in ("cls", "obj", "bbox")])
        assert pw_w.shape == (6, 64, 1, 1) and dw_w.shape == (6, 1, 3, 3)
        add(_conv_layer(f"head{stride}.pw", src, shapes, pw_w, pw_b, 1, 0, False))
        add(_conv_layer(f"head{stride}.dw", f"head{stride}.pw", shapes, dw_w, dw_b, 1, 1, False, groups=6))
        outputs.append(f"head{stride}.dw")
    return Net(f"yunet{w}x{h}", "x", (1, h, w), layers, outputs)


# =============================================================================================
# fp32 reference execution of the IR (torch)
# =============================================================================================
def forward_fp32(net: Net, x: np.ndarray) -> dict[str, np.ndarray]:
    """x: float32 [C,H,W] in the network's input units. Returns every tensor (fp32 [C,H,W])."""
    import torch
    import torch.nn.functional as F

    t = {net.input: torch.from_numpy(np.ascontiguousarray(x, np.float32))[None]}
    with torch.inference_mode():
        for l in net.layers:
            if l.op in ("conv", "dw"):
                y = F.conv2d(t[l.src[0]], torch.from_numpy(l.w), torch.from_numpy(l.b), l.stride, l.pad,
                             groups=l.cout if l.op == "dw" and l.cin > 1 else 1)
                if l.skip:
                    y = y + t[l.skip]
                if l.relu:
                    y = F.relu(y)
            elif l.op == "maxpool":
                y = F.max_pool2d(t[l.src[0]], l.k, l.stride, l.pad)
            elif l.op == "add":
                y = t[l.src[0]] + F.interpolate(t[l.src[1]], scale_factor=2, mode="nearest")
            elif l.op == "avgpool":
                y = t[l.src[0]].mean((2, 3), keepdim=True)
            t[l.name] = y
    return {k: v[0].numpy() for k, v in t.items()}


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 to the nearest bfloat16 (ties to even); the result is float32 holding exactly that value."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def forward_bf16(net: Net, x: np.ndarray, bf16_layers: set[str] | None = None) -> dict[str, np.ndarray]:
    """The bf16 execution of the IR: bf16 weights and activations, fp32 accumulation and bias, the result of every
    layer rounded to bf16. bf16_layers=None runs every layer in bf16 (otherwise the rest stays fp32).
    Accumulation order differs from the hardware's mmul, so kernels are compared to this within one bf16 ulp."""
    import torch
    import torch.nn.functional as F

    on = lambda n: bf16_layers is None or n in bf16_layers  # noqa: E731
    t = {net.input: torch.from_numpy(to_bf16(x))[None]}
    with torch.inference_mode():
        for l in net.layers:
            if l.op in ("conv", "dw"):
                w = torch.from_numpy(to_bf16(l.w) if on(l.name) else l.w)
                y = F.conv2d(t[l.src[0]], w, torch.from_numpy(l.b), l.stride, l.pad, groups=l.cout if l.op == "dw" and l.cin > 1 else 1)
                if l.skip:
                    y = y + t[l.skip]
                if l.relu:
                    y = F.relu(y)
            elif l.op == "maxpool":
                y = F.max_pool2d(t[l.src[0]], l.k, l.stride, l.pad)
            elif l.op == "add":
                y = t[l.src[0]] + F.interpolate(t[l.src[1]], scale_factor=2, mode="nearest")
            elif l.op == "avgpool":
                y = t[l.src[0]].mean((2, 3), keepdim=True)
            if on(l.name):
                y = torch.from_numpy(to_bf16(y.numpy()))
            t[l.name] = y
    return {k: v[0].numpy() for k, v in t.items()}


# =============================================================================================
# Exact integer operations (the kernel contracts)
# =============================================================================================
def conv_acc(x: np.ndarray, w: np.ndarray, stride: int, pad: int, groups: int = 1) -> np.ndarray:
    """int32-exact accumulation sum(x * w): x int [C,H,W], w int8 [cout, cin/groups, k, k] -> int64 [cout,Ho,Wo].

    Evaluated in float64 with torch (exact: every partial sum is far below 2^53), or with int64 einsum where torch is
    not installed (the NPU tests run in the IRON environment)."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return conv_acc_np(x, w, stride, pad, groups)
    xt = torch.from_numpy(np.ascontiguousarray(x, np.float64))[None]
    wt = torch.from_numpy(np.ascontiguousarray(w, np.float64))
    y = F.conv2d(xt, wt, None, stride, pad, groups=groups)[0].numpy()
    return np.rint(y).astype(np.int64)


def conv_acc_np(x: np.ndarray, w: np.ndarray, stride: int, pad: int, groups: int = 1) -> np.ndarray:
    """`conv_acc` in plain numpy int64 (slow; for tests of single layers)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv

    k = w.shape[-1]
    xp = np.pad(np.asarray(x, np.int64), ((0, 0), (pad, pad), (pad, pad)))
    win = swv(xp, (k, k), axis=(1, 2))[:, ::stride, ::stride]            # [C, Ho, Wo, k, k]
    w64 = np.asarray(w, np.int64)
    if groups == 1:
        return np.einsum("chwyx,ocyx->ohw", win, w64, optimize=True)
    assert groups == w.shape[0] == x.shape[0] and w.shape[1] == 1
    return np.einsum("chwyx,cyx->chw", win, w64[:, 0], optimize=True)


def round_shift(t: np.ndarray, s: int) -> np.ndarray:
    """Round-half-to-even right shift of an int64 array by s >= 1 bits (the AIE `conv_even` srs)."""
    return (t + (1 << (s - 1)) - 1 + ((t >> s) & 1)) >> s


def requant(acc: np.ndarray, bias: np.ndarray, mult: np.ndarray, shift: int, lo: int, hi: int,
            skip: np.ndarray | None = None, skip_mult: int = 0) -> np.ndarray:
    """y = clip(rne_shift((acc + bias[c]) * mult[c] + skip * skip_mult, shift), lo, hi); acc [C,H,W] int."""
    t = (acc.astype(np.int64) + bias.astype(np.int64)[:, None, None]) * mult.astype(np.int64)[:, None, None]
    if skip is not None:
        t = t + skip.astype(np.int64) * np.int64(skip_mult)
    return np.clip(round_shift(t, shift), lo, hi)


def maxpool_q(x: np.ndarray, k: int, stride: int, pad: int) -> np.ndarray:
    """Max pooling of quantized values. Padding is -inf (the dtype's minimum); for the u8 tensors the networks pool,
    that equals the zero padding the kernel's input carries."""
    c, h, w = x.shape
    ho, wo = _hw(h, k, stride, pad), _hw(w, k, stride, pad)
    xp = np.full((c, h + 2 * pad, w + 2 * pad), np.iinfo(x.dtype).min, x.dtype)
    xp[:, pad:pad + h, pad:pad + w] = x
    out = None
    for dy in range(k):
        for dx in range(k):
            t = xp[:, dy:dy + stride * (ho - 1) + 1:stride, dx:dx + stride * (wo - 1) + 1:stride]
            out = t if out is None else np.maximum(out, t)
    return out


def upsample2(x: np.ndarray) -> np.ndarray:
    """Nearest x2 (ONNX Resize, asymmetric, floor): out[y][x] = in[y // 2][x // 2]."""
    return x.repeat(2, axis=-2).repeat(2, axis=-1)


# =============================================================================================
# Quantized network
# =============================================================================================
@dataclass
class QLayer:
    name: str
    op: str
    src: list[str]
    skip: str | None
    k: int
    stride: int
    pad: int
    cin: int
    cout: int
    hin: int
    win: int
    hout: int
    wout: int
    up2: bool = False
    wq: np.ndarray | None = None      # int8 [cout, cin/groups, k, k]
    bias: np.ndarray | None = None    # int32 [cout]
    mult: np.ndarray | None = None    # int32 [cout]
    shift: int = 0
    skip_mult: int = 0
    lo: int = 0
    hi: int = 255
    out_scale: np.ndarray | float = 1.0   # real value of one output step: scalar, or [cout] for per-channel tensors
    macs: int = 0


@dataclass
class QNet:
    name: str
    input: str
    in_shape: tuple[int, int, int]
    in_scale: float
    layers: list[QLayer]
    outputs: list[str]

    def forward(self, xq: np.ndarray) -> dict[str, np.ndarray]:
        """xq: int [C,H,W] in the input's quantization. Returns every tensor as int64."""
        t = {self.input: np.asarray(xq, np.int64)}
        for l in self.layers:
            if l.op in ("conv", "dw"):
                acc = conv_acc(t[l.src[0]], l.wq, l.stride, l.pad, l.cout if l.op == "dw" and l.cin > 1 else 1)
                sk = t[l.skip] if l.skip else None
                t[l.name] = requant(acc, l.bias, l.mult, l.shift, l.lo, l.hi, sk, l.skip_mult)
            elif l.op == "maxpool":
                t[l.name] = maxpool_q(t[l.src[0]], l.k, l.stride, l.pad)
            elif l.op == "add":
                a, b = t[l.src[0]], t[l.src[1]]
                b = upsample2(b) if l.up2 else b
                t[l.name] = requant(a, np.zeros(l.cout, np.int64), np.full(l.cout, l.mult[0]), l.shift, l.lo, l.hi,
                                    b, l.skip_mult)
            elif l.op == "avgpool":
                t[l.name] = t[l.src[0]].sum((1, 2), keepdims=True)
        return t

    def dequant(self, name: str, q: np.ndarray) -> np.ndarray:
        s = self.by_name()[name].out_scale
        s = np.asarray(s, np.float32)
        return q.astype(np.float32) * (s[:, None, None] if s.ndim else s)

    def by_name(self) -> dict[str, QLayer]:
        return {l.name: l for l in self.layers}

    # -- persistence: one npz, per-layer fields under "<layer>/<field>"
    def save(self, path: Path) -> None:
        arrays, meta = {}, {"name": self.name, "input": self.input, "in_shape": list(self.in_shape),
                            "in_scale": self.in_scale, "outputs": self.outputs, "layers": []}
        for l in self.layers:
            d = {k: getattr(l, k) for k in ("name", "op", "src", "skip", "k", "stride", "pad", "cin", "cout", "hin", "win",
                                            "hout", "wout", "up2", "shift", "skip_mult", "lo", "hi", "macs")}
            meta["layers"].append(d)
            for f in ("wq", "bias", "mult"):
                if getattr(l, f) is not None:
                    arrays[f"{l.name}/{f}"] = getattr(l, f)
            arrays[f"{l.name}/out_scale"] = np.asarray(l.out_scale, np.float64)
        arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "QNet":
        z = np.load(path)
        meta = json.loads(bytes(z["meta"]).decode())
        layers = []
        for d in meta["layers"]:
            l = QLayer(**d)
            for f in ("wq", "bias", "mult"):
                if f"{l.name}/{f}" in z.files:
                    setattr(l, f, z[f"{l.name}/{f}"])
            s = z[f"{l.name}/out_scale"]
            l.out_scale = s if s.ndim else float(s)
            layers.append(l)
        return cls(meta["name"], meta["input"], tuple(meta["in_shape"]), meta["in_scale"], layers, meta["outputs"])


def load_qnet(name: str) -> QNet:
    """The calibrated network written by `oracle.py calibrate` (resnet18 | yunet640x640 | yunet640x384)."""
    return QNet.load(BUILD / f"{name}_q.npz")


# -- calibration ------------------------------------------------------------------------------
def tensor_ranges(net: Net, samples: list[np.ndarray], pct: float, reduce: str = "max") -> dict[str, np.ndarray]:
    """Per-channel |value| percentile of every tensor over the calibration samples ([C] arrays)."""
    acc: dict[str, list[np.ndarray]] = {}
    for x in samples:
        for name, v in forward_fp32(net, x).items():
            c = v.shape[0]
            r = np.percentile(np.abs(v).reshape(c, -1), pct, axis=1)
            acc.setdefault(name, []).append(r)
    red = {"max": np.max, "mean": np.mean}[reduce]
    return {k: red(np.stack(v), axis=0) for k, v in acc.items()}


def calibrate(net: Net, samples: list[np.ndarray], in_scale: float, pct: float = 99.99, reduce: str = "max",
              out_bits: dict[str, int] | None = None, pct_for: dict[str, float] | None = None,
              act_per_channel: str = "dw") -> QNet:
    """Choose the scales of every tensor from the calibration samples and quantize the weights.

    out_bits: tensors read by the host that should be s16 instead of s8 (YuNet heads). pct_for: per-tensor
    percentile overrides. act_per_channel: which tensors carry one scale per channel. "dw": those only depthwise
    convolutions read; "conv": those only convolutions read (through maxpools), a dense conv folding its input
    channels' scales into its weights (w[o,i] * s[i]) before the per-output-channel quantization; "off": none.
    Network outputs are always per channel (the host applies them)."""
    out_bits = out_bits or {}
    rng = tensor_ranges(net, samples, pct, reduce)
    if pct_for:
        for nm, p in pct_for.items():
            rng[nm] = tensor_ranges(net, samples, p, reduce)[nm]
    cons = net.consumers()

    def conv_only(name: str) -> bool:
        """Only layers that can absorb a per-channel scale read this tensor."""
        if act_per_channel == "off" or name == net.input:
            return False
        for r in cons.get(name, []):
            if act_per_channel == "dw":
                if r.op != "dw":
                    return False
            elif r.op == "maxpool":
                if not conv_only(r.name):
                    return False
            elif r.op not in ("conv", "dw") or r.skip == name:
                return False
        return bool(cons.get(name))

    # tensor kind and scale
    kind: dict[str, str] = {net.input: "u8"}
    scale: dict[str, np.ndarray | float] = {net.input: in_scale}
    for l in net.layers:
        if l.op in ("conv", "dw"):
            kind[l.name] = "u8" if l.relu else ("s16" if out_bits.get(l.name) == 16 else "s8")
        elif l.op == "maxpool":
            kind[l.name] = kind[l.src[0]]
            scale[l.name] = scale[l.src[0]]
            continue
        elif l.op == "add":
            kind[l.name] = "u8"
        elif l.op == "avgpool":
            kind[l.name] = "sum"
            scale[l.name] = scale[l.src[0]] / (l.hin * l.win)
            continue
        qmax = {"u8": 255, "s8": 127, "s16": 32767}[kind[l.name]]
        per_channel = (l.name in net.outputs) or conv_only(l.name)
        amax = np.maximum(rng[l.name], max(float(rng[l.name].max()) * 1e-3, 1e-6)) if per_channel else rng[l.name]
        scale[l.name] = (amax / qmax) if per_channel else float(max(amax.max(), 1e-6) / qmax)

    qlayers: list[QLayer] = []
    for l in net.layers:
        q = QLayer(l.name, l.op, list(l.src), l.skip, l.k, l.stride, l.pad, l.cin, l.cout, l.hin, l.win, l.hout, l.wout, l.up2)
        q.lo, q.hi = {"u8": (0, 255), "s8": (-128, 127), "s16": (-32768, 32767), "sum": (0, 0)}[kind[l.name]]
        q.out_scale = scale[l.name]
        sy = np.broadcast_to(np.asarray(scale[l.name], np.float64), (l.cout,))
        if l.op in ("conv", "dw"):
            sx = np.broadcast_to(np.asarray(scale[l.src[0]], np.float64), (l.cin,))
            wf = l.w.astype(np.float64) * (sx[None, :, None, None] if l.op == "conv" else sx[:, None, None, None])
            sw = np.maximum(np.abs(wf.reshape(l.cout, -1)).max(1) / 127, 1e-12)   # acc unit of output channel o
            q.wq = np.clip(np.rint(wf / sw[:, None, None, None]), -127, 127).astype(np.int8)
            q.bias = np.rint(l.b / sw).astype(np.int32)
            mr = sw / sy
            ms = float(scale[l.skip] / sy[0]) if l.skip else 0.0
            _fixed_point(q, mr, ms)
            q.macs = l.cout * (l.cin if l.op == "conv" else 1) * l.k * l.k * l.hout * l.wout
        elif l.op == "add":
            ma, mb = float(scale[l.src[0]] / sy[0]), float(scale[l.src[1]] / sy[0])
            _fixed_point(q, np.full(l.cout, ma), mb)
        qlayers.append(q)
    return QNet(net.name, net.input, net.in_shape, in_scale, qlayers, list(net.outputs))


def _fixed_point(q: QLayer, mr: np.ndarray, ms: float) -> None:
    top = max(float(mr.max()), ms, 1e-12)
    q.shift = int(np.clip(np.floor(np.log2(2.0 ** MULT_BITS / top)), 1, 62))
    q.mult = np.rint(mr * 2.0 ** q.shift).astype(np.int32)
    q.skip_mult = int(np.rint(ms * 2.0 ** q.shift))
    assert np.abs(q.mult).max() < 2 ** (MULT_BITS + 1) and q.skip_mult < 2 ** (MULT_BITS + 1), q.name


# =============================================================================================
# Inventory
# =============================================================================================
def plane_bytes(c: int, h: int, w: int) -> int:
    """Bytes of a C/8 x (H+2) x (W+1) x 8 plane tensor, the layout the kernels use."""
    return -(-c // 8) * (h + 2) * (w + 1) * 8


def inventory(net: Net, wbytes_aux: int = 8) -> list[dict]:
    rows = []
    shapes = net.shapes()
    for l in net.layers:
        n_w = 0 if l.w is None else int(l.w.size)
        macs = 0
        if l.op in ("conv", "dw"):
            macs = l.cout * (l.cin if l.op == "conv" else 1) * l.k * l.k * l.hout * l.wout
        rows.append({
            "name": l.name, "op": l.op + (f"{l.k}x{l.k}/{l.stride}" if l.op in ("conv", "dw", "maxpool") else ""),
            "in": shapes[l.src[0]], "out": (l.cout, l.hout, l.wout),
            "macs": macs, "w_int8": n_w + (l.cout * wbytes_aux if l.w is not None else 0), "w_bf16": 2 * n_w + 4 * l.cout * (l.w is not None),
            "act_in": int(np.prod(shapes[l.src[0]])), "act_out": l.cout * l.hout * l.wout,
            "plane_out": plane_bytes(l.cout, l.hout, l.wout),
            "relu": l.relu, "skip": l.skip or "", "pruned": l.pruned,
        })
    return rows


def format_inventory(rows: list[dict], title: str) -> str:
    out = [f"### {title}", "", "| layer | op | in (C,H,W) | out (C,H,W) | MMAC | int8 weights+aux KB | bf16 weights KB | act in KB | act out KB |",
           "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['name']} | {r['op']} | {r['in']} | {r['out']} | {r['macs'] / 1e6:.2f} | {r['w_int8'] / 1024:.1f} | "
                   f"{r['w_bf16'] / 1024:.1f} | {r['act_in'] / 1024:.1f} | {r['act_out'] / 1024:.1f} |")
    tot = lambda k: sum(r[k] for r in rows)  # noqa: E731
    out.append(f"| **total** | | | | **{tot('macs') / 1e6:.1f}** | **{tot('w_int8') / 1024:.1f}** | **{tot('w_bf16') / 1024:.1f}** | | |")
    return "\n".join(out)


# Measured on the NPU (npu/tests/rate.py, one core; layer4.py, 8 shim channels): per-core MAC rates of the kernels,
# and the weight-streaming bandwidth of the layer-4 prototype.
RATE_GMACS = {"c3": 350.0, "c1": 160.0, "dw": 10.8}
STREAM_GBS = 19.6
MEMTILE_BUDGET = 3 * 1024 * 1024   # activations that fit the memtiles (8 x 512 KB, leaving room for buffers)
SYNC_US = 5.0                      # [INFERENCE] per-layer lock/DMA hand-off, not measured


def _ceil8(n: int) -> int:
    return -(-n // 8) * 8


ELT_GBS = 32.0   # [INFERENCE] per-core streaming rate of the elementwise kernels (maxpool, add, avgpool); not measured


def estimate(net: Net, cores: int = 32, eff: float = 0.5, bw: float = STREAM_GBS, stem_k: int | None = 152) -> dict:
    """Layer-sequential dispatch estimate: every layer runs on all `cores` cores at `eff` of the measured kernel rate
    (elementwise layers: maxpool, add, avgpool, at `ELT_GBS` per core), weights stream from DDR at `bw` GB/s, and
    activations stay in the memtiles unless a layer's input plus output exceed them: then the layer reads its input
    from DDR and writes its output back (both counted, at the same bandwidth). A layer takes the max of compute,
    weight stream and spill traffic, plus the hand-off."""
    shapes = net.shapes()
    rows, total = [], 0.0
    for l in net.layers:
        ho, wo = l.hout, l.wout
        act_in = sum(int(np.prod(shapes[s])) for s in l.src) + (int(np.prod(shapes[l.skip])) if l.skip else 0)
        act_out = l.cout * ho * wo
        if l.op == "dw":
            cls, macs = "dw", _ceil8(l.cout) * l.k * l.k * ho * wo
            t_compute = macs / (cores * RATE_GMACS[cls] * 1e9 * eff) * 1e6
        elif l.op == "conv":
            kin = stem_k if (l.k == 7 and stem_k) else _ceil8(l.cin) * l.k * l.k
            cls, macs = ("c1" if l.k in (1, 7) else "c3"), _ceil8(l.cout) * kin * ho * wo
            t_compute = macs / (cores * RATE_GMACS[cls] * 1e9 * eff) * 1e6
        else:
            cls, macs = "elt", 0
            t_compute = (act_in + act_out) / (cores * ELT_GBS * 1e9 * eff) * 1e6
        t_weights = (l.w.size / (bw * 1e9) * 1e6) if l.w is not None else 0.0
        t_act = (act_in + act_out) / (bw * 1e9) * 1e6 if act_in + act_out > MEMTILE_BUDGET else 0.0
        t = max(t_compute, t_weights, t_act) + SYNC_US
        total += t
        rows.append({"name": l.name, "cls": cls, "macs": macs, "compute_us": t_compute, "weights_us": t_weights,
                     "act_us": t_act, "us": t})
    return {"layers": rows, "total_ms": total / 1e3}


def cmd_sizing(a) -> None:
    for name, builder in (("ResNet-18 (224x224)", resnet18_net), ("YuNet 640x640", lambda: yunet_net(640, 640)),
                          ("YuNet 640x384", lambda: yunet_net(384, 640))):
        net = builder()
        cons, opt = estimate(net, eff=0.5, bw=STREAM_GBS), estimate(net, eff=1.0, bw=2 * STREAM_GBS)
        w = sum(l.w.size + 8 * l.cout for l in net.layers if l.w is not None)
        print(f"{name}: weights {w / 1e6:.2f} MB int8; layer-sequential on 32 cores: "
              f"conservative (50% of the kernel rate, {STREAM_GBS:g} GB/s) {cons['total_ms']:.2f} ms, "
              f"optimistic (100%, {2 * STREAM_GBS:g} GB/s) {opt['total_ms']:.2f} ms")
        if a.layers:
            for r in cons["layers"]:
                print(f"   {r['name']:16s} {r['cls']:3s} {r['macs'] / 1e6:8.1f} MMAC  compute {r['compute_us']:7.1f}  "
                      f"weights {r['weights_us']:7.1f}  act {r['act_us']:7.1f}  -> {r['us']:7.1f} us")


# =============================================================================================
# SVDLUT heads and parity metrics
# =============================================================================================
class Svdlut:
    """The prototype's shipped SVDLUT PPR10K (enhance_lut.SVDLUT_SHIPPED): heads, EMA and `_transform` on given
    features."""

    def __init__(self) -> None:
        import enhance_lut

        self.m = enhance_lut.SVDLUT(enhance_lut.SVDLUT_SHIPPED, enhance_lut.SVDLUT_SHIPPED_CKPT, "resnet")
        self.reset()

    def reset(self) -> None:
        self.m.reset()

    def params(self, feat: np.ndarray, ema: float = 0.8):
        """features [512] -> the six predicted tensors after the EMA (`Enhancer._smooth`), as `_predict` computes them."""
        import torch
        from enhance_lut import _GRID_PER_CH, _GRID_V, _LUT_SV, _LUT_V

        m = self.m
        with torch.inference_mode():
            f = torch.from_numpy(np.asarray(feat, np.float32))[None]
            n_svd = 2 * _LUT_V * _LUT_SV + _LUT_SV
            svd = m._head("gen_2d_lut", "basis_luts_bank", f).view(-1, n_svd)
            u = svd[:, : _LUT_V * _LUT_SV].view(-1, _LUT_V, _LUT_SV)
            s = svd[:, _LUT_V * _LUT_SV: (_LUT_V + 1) * _LUT_SV]
            v = svd[:, (_LUT_V + 1) * _LUT_SV:].view(-1, _LUT_SV, _LUT_V)
            lut = torch.bmm(u * s.unsqueeze(1), v).view(3, 3, _LUT_V, _LUT_V)
            lw = m._head("gen_2d_lut_weight_bias", "basis_luts_bank", f).view(3, 4)
            grid = m._head("gen_2d_bilateral", "basis_grids_bank", f).view(3 * _GRID_PER_CH, 3, _GRID_V, _GRID_V)
            gw = m._head("gen_2d_grid_weight_bias", "basis_luts_bank", f).view(_GRID_PER_CH, 4 * 3)
            p = (lut, lw[:, :3], lw[:, 3], grid, gw[:, :9], gw[:, 9:])
        return m._smooth(p, ema)

    def apply(self, x_hwc: np.ndarray, params) -> np.ndarray:
        """x: float32 [H,W,3] sRGB -> SVDLUT output [H,W,3] in [0,1]."""
        import torch

        t = torch.from_numpy(np.ascontiguousarray(x_hwc.transpose(2, 0, 1), np.float32))[None]
        with torch.inference_mode():
            return self.m._transform(t, params).clamp_(0, 1)[0].permute(1, 2, 0).numpy()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def resnet_features_q(qnet: QNet, rgb224: np.ndarray) -> np.ndarray:
    """rgb224 u8 [224,224,3] -> 512 float32 features: the int32 sums of the last layer times scale/49."""
    t = qnet.forward(rgb224.transpose(2, 0, 1))
    return (t["avgpool"].reshape(512).astype(np.float32) * np.float32(qnet.by_name()["avgpool"].out_scale))


def resnet_features_fp32(net: Net, an224: np.ndarray) -> np.ndarray:
    return forward_fp32(net, an224.transpose(2, 0, 1))["avgpool"].reshape(512)


# -- YuNet decode (camera_probe.detect_face) ---------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x.astype(np.float64)))


def decode_best_anchor(heads: dict[int, np.ndarray]):
    """-> (best score, (cx, cy, w, h), (stride, row, col)) of the best cell, as `camera_probe.detect_face`."""
    best = (0.0, None, None)
    for st in (8, 16, 32):
        h = heads[st]
        score = np.sqrt(np.clip(h[0], 0, 1) * np.clip(h[1], 0, 1))
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[r, c] > best[0]:
            best = (float(score[r, c]), box_at(heads, (st, int(r), int(c))), (st, int(r), int(c)))
    return best


def box_at(heads: dict[int, np.ndarray], anchor) -> tuple[float, float, float, float]:
    st, r, c = anchor
    b = heads[st][2:6, r, c].astype(np.float64)
    return ((c + b[0]) * st, (r + b[1]) * st, np.exp(b[2]) * st, np.exp(b[3]) * st)


def score_at(heads: dict[int, np.ndarray], anchor) -> float:
    st, r, c = anchor
    h = heads[st]
    return float(np.sqrt(np.clip(h[0, r, c], 0, 1) * np.clip(h[1, r, c], 0, 1)))


def decode_best(heads: dict[int, np.ndarray]) -> tuple[float, tuple[float, float, float, float] | None]:
    """heads[stride]: [6, H/s, W/s] cls and obj probabilities and the bbox regressions
    -> (best score, (cx, cy, w, h)), as `camera_probe.detect_face`."""
    s, b, _ = decode_best_anchor(heads)
    return s, b


def tie_verdict(ref_heads, ref_anchor, q_anchor, q_box, strict_iou: float) -> tuple[str, dict]:
    """The acceptance rule for the best box where ORT sees a face (ORT best >= 0.6). 'strict' when the argmax boxes
    overlap >= 0.9. Otherwise 'tie' only if all three hold: ORT's own score at the anchor the NPU selected (same
    stride and cell) is >= max(0.6, ORT best - 0.02); that anchor's ORT box overlaps ORT's winning box >= 0.85; and the
    NPU's box matches that same-anchor ORT box >= 0.9. Else 'fail'. The measured quantities are returned."""
    if strict_iou >= 0.9:
        return "strict", {}
    s_best = score_at(ref_heads, ref_anchor)
    s_a = score_at(ref_heads, q_anchor)
    box_a = box_at(ref_heads, q_anchor)
    i_win = iou(box_xyxy(box_at(ref_heads, ref_anchor)), box_xyxy(box_a))
    i_npu = iou(box_xyxy(box_a), box_xyxy(q_box))
    ok = s_a >= max(0.6, s_best - 0.02) and i_win >= 0.85 and i_npu >= 0.9
    return ("tie" if ok else "fail"), {"anchor": list(q_anchor), "ref_anchor": list(ref_anchor), "ort_score_at_anchor": s_a,
                                       "gap": s_best - s_a, "iou_anchor_vs_winner": i_win, "iou_npu_vs_anchor": i_npu}


def yunet_heads_bf16(net: Net, small: np.ndarray) -> dict[int, np.ndarray]:
    """The bf16 execution of the YuNet IR on the engine's u8 gray input -> per stride [6, H/s, W/s] (host sigmoid)."""
    _, hh, ww = net.in_shape
    x = np.zeros((1, hh, ww), np.float32)
    x[0, : min(360, hh)] = stretch_u8(small)[: min(360, hh)]
    t = forward_bf16(net, x)
    out = {}
    for st in (8, 16, 32):
        h = t[f"head{st}.dw"].astype(np.float64)
        h[:2] = sigmoid(h[:2])
        out[st] = h
    return out


def box_xyxy(box, w: int = 640, h: int = 360):
    cx, cy, bw, bh = box
    return max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(w, cx + bw / 2), min(h, cy + bh / 2)


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    u = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / u if u > 0 else 0.0


@dataclass
class YunetRef:
    """ORT fp32 at 1x3x640x640 with the prototype preprocessing (`camera_probe.detect_face`)."""
    sess: object = None

    def __post_init__(self):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(YUNET), providers=["CPUExecutionProvider"])

    def heads(self, small: np.ndarray) -> dict[int, np.ndarray]:
        x = np.zeros((1, 3, 640, 640), np.float32)
        x[0, :, :360, :640] = stretch_f32(small)
        names = [o.name for o in self.sess.get_outputs()]
        out = dict(zip(names, self.sess.run(None, {self.sess.get_inputs()[0].name: x})))
        res = {}
        for st in (8, 16, 32):
            g = 640 // st
            cls, obj, bb = out[f"cls_{st}"][0, :, 0], out[f"obj_{st}"][0, :, 0], out[f"bbox_{st}"][0]
            res[st] = np.concatenate([cls[None], obj[None], bb.T]).reshape(6, g, g)
        return res


def yunet_heads_q(qnet: QNet, small: np.ndarray) -> dict[int, np.ndarray]:
    """gray u8 (640x360, stretched and rounded as the engine sends it) -> per stride [6, H/s, W/s]: cls and obj
    probabilities (host sigmoid of the dequantized logits) and the dequantized bbox regressions."""
    _, hh, ww = qnet.in_shape
    x = np.zeros((1, hh, ww), np.int64)
    x[0, :360, :640] = stretch_u8(small)[: min(360, hh)]
    t = qnet.forward(x)
    out = {}
    for st in (8, 16, 32):
        h = qnet.dequant(f"head{st}.dw", t[f"head{st}.dw"]).astype(np.float64)
        h[:2] = sigmoid(h[:2])
        out[st] = h
    return out


# =============================================================================================
# Calibration drivers, parity, CLI
# =============================================================================================
NETS = ("resnet18", "yunet640x640", "yunet640x384")
HEAD_S16 = {f"head{s}.dw": 16 for s in (8, 16, 32)}   # YuNet logits and regressions are stored as s16
PCT = {"resnet18": 99.99, "yunet640x640": 99.9, "yunet640x384": 99.9}   # |activation| percentile that sets a scale


def make_net(name: str) -> Net:
    if name == "resnet18":
        return resnet18_net()
    w, h = (int(v) for v in name.removeprefix("yunet").split("x"))
    return yunet_net(h, w)


def calibration_samples(kind: str, n_per_clip: int, h: int = 640, configs=CALIB_CONFIGS) -> list[np.ndarray]:
    """fp32 network inputs of `n_per_clip` evenly spaced frames of every held-out clip. YuNet inputs are the
    stretched gray (0..255 units) in a [1, h, 640] zero-padded plane."""
    out: list[np.ndarray] = []
    for take in TAKES:
        for cfg in configs:
            if kind == "resnet":
                an = load_inputs(take, cfg)["an224"]
                idx = np.linspace(0, len(an) - 1, n_per_clip).astype(int)
                out += [an[i].transpose(2, 0, 1) for i in idx]
            else:
                g = load_gray_all(take, cfg)
                idx = np.linspace(0, len(g) - 1, n_per_clip).astype(int)
                for i in idx:
                    x = np.zeros((1, h, 640), np.float32)
                    x[0, : min(360, h)] = stretch_f32(g[i])[: min(360, h)]
                    out.append(x)
    return out


def calibrate_named(name: str, n: int = 6, pct: float = 99.99, reduce: str = "max", s16: bool = True,
                    pct_for: dict[str, float] | None = None, act_per_channel: str = "dw") -> tuple[Net, QNet]:
    net = make_net(name)
    if name == "resnet18":
        return net, calibrate(net, calibration_samples("resnet", n), 1 / 255, pct, reduce, pct_for=pct_for,
                              act_per_channel=act_per_channel)
    return net, calibrate(net, calibration_samples("yunet", n, net.in_shape[1]), 1.0, pct, reduce,
                          out_bits=HEAD_S16 if s16 else None, pct_for=pct_for, act_per_channel=act_per_channel)


def parity_resnet(qnet: QNet, net: Net, take: str) -> dict:
    """SVDLUT output with the oracle's features vs with fp32 features, every frame of the evaluation clip.

    fp32 path: the prototype (unclipped analysis image -> fp32 ResNet). Oracle path: the engine's transport
    (clipped, u8) -> integer ResNet. Both run through the EMA and the SVDLUT transform on the pre-chain output."""
    inp = load_inputs(take, EVAL_CONFIG)
    pre = np.load(CALIB / take / EVAL_CONFIG / "pre.npy", mmap_mode="r")
    sref, sq = Svdlut(), Svdlut()
    ps, ferr = [], []
    for i in range(len(inp["rgb224"])):
        fr = resnet_features_fp32(net, inp["an224"][i])
        fq = resnet_features_q(qnet, inp["rgb224"][i])
        x = np.asarray(pre[i], np.float32)
        ref = sref.apply(x, sref.params(fr))
        ps.append(psnr(ref, sq.apply(x, sq.params(fq))))
        ferr.append(float(np.linalg.norm(fq - fr) / np.linalg.norm(fr)))
        print(f"{net.name} {take} frame {i}: {ps[-1]:.2f} dB  feature rel err {ferr[-1]:.4f}", file=sys.stderr, flush=True)
    return {"take": take, "psnr": ps, "min_psnr": min(ps), "mean_psnr": float(np.mean(ps)), "max_feat_rel_err": max(ferr)}


def parity_yunet(run, label: str, take: str, configs=(EVAL_CONFIG, "slow_flat"), stride: int = 1) -> dict:
    """Best box of an implementation (`run(gray_small) -> heads`) vs ORT fp32 at 1x3x640x640, over every stored frame
    of the evaluation clips (all configs). Where ORT's best score is >= 0.6 each frame is 'strict' (argmax IoU >= 0.9),
    'tie' (see `tie_verdict`) or 'fail'. Always: global best-score difference, misses, false positives."""
    ref = YunetRef()
    rows = []
    for cfg in configs:
        if not (CALIB / take / cfg / "gray_all.npz").exists():
            continue
        g = load_gray_all(take, cfg)
        for i in range(0, len(g), stride):
            hr = ref.heads(g[i])
            sr, br, ar = decode_best_anchor(hr)
            sq_, bq, aq = decode_best_anchor(run(g[i]))
            u = iou(box_xyxy(br), box_xyxy(bq)) if br is not None and bq is not None else 0.0
            row = {"cfg": cfg, "frame": i, "ref": sr, "q": sq_, "iou": u, "verdict": None, "tie": {}}
            if sr >= 0.6:
                row["verdict"], row["tie"] = tie_verdict(hr, ar, aq, bq, u) if bq is not None else ("fail", {})
            rows.append(row)
            print(f"{label} {take}/{cfg} frame {i}: ref {sr:.3f} q {sq_:.3f} iou {u:.3f} {row['verdict']} {row['tie']}",
                  file=sys.stderr, flush=True)
    face = [r for r in rows if r["ref"] >= 0.6]
    cnt = lambda v: int(sum(r["verdict"] == v for r in face))  # noqa: E731
    ties = [r["tie"] for r in face if r["verdict"] == "tie"]
    return {
        "take": take, "frames": len(rows), "frames_with_face": len(face),
        "min_iou": min((r["iou"] for r in face), default=None),
        "strict": cnt("strict"), "tie": cnt("tie"), "fail": cnt("fail"),
        "tie_min_iou_npu_vs_anchor": min((t["iou_npu_vs_anchor"] for t in ties), default=None),
        "tie_min_iou_anchor_vs_winner": min((t["iou_anchor_vs_winner"] for t in ties), default=None),
        "tie_max_gap": max((t["gap"] for t in ties), default=None),
        "max_score_diff_face": max((abs(r["ref"] - r["q"]) for r in face), default=None),
        "max_score_diff_all": float(max(abs(r["ref"] - r["q"]) for r in rows)),
        "misses": int(sum(r["q"] < 0.6 for r in face)),
        "false_positives": int(sum(r["q"] >= 0.6 > r["ref"] for r in rows)),
        "rows": rows,
    }


def check_fp32_yunet(net: Net, take: str = "20261206-143831") -> float:
    """The merged, folded, pruned IR in fp32 against ORT on one frame: max abs difference of the six heads' tensors."""
    ref = YunetRef()
    g = load_gray_all(take, EVAL_CONFIG)[10]
    hr = ref.heads(g)
    x = np.zeros((1, net.in_shape[1], 640), np.float32)
    x[0, : min(360, net.in_shape[1])] = stretch_f32(g)[: min(360, net.in_shape[1])]
    t = forward_fp32(net, x)
    worst = 0.0
    for st in (8, 16, 32):
        h = t[f"head{st}.dw"].astype(np.float64)
        h[:2] = sigmoid(h[:2])
        rows = h.shape[1]
        worst = max(worst, float(np.abs(h - hr[st][:, :rows]).max()))
    return worst


def cmd_inventory(a) -> None:
    r18 = resnet18_net()
    print(format_inventory(inventory(r18), "ResNet-18 backbone (224x224, BN folded)"))
    print()
    for h in (640, 384):
        yn = yunet_net(h, 640)
        print(format_inventory(inventory(yn), f"YuNet 640x{h}, kps pruned, heads merged, conv0 folded to 1 channel"))
        print()


def cmd_calibrate(a) -> None:
    for name in a.net or NETS:
        _, q = calibrate_named(name, a.n, a.pct or PCT[name], a.reduce, not a.no_s16, act_per_channel=a.pc)
        BUILD.mkdir(parents=True, exist_ok=True)
        q.save(BUILD / f"{name}_q.npz")
        print(f"{name}: {len(q.layers)} layers, shifts {sorted({l.shift for l in q.layers if l.op in ('conv', 'dw', 'add')})}")


def cmd_dump_acts(a) -> None:
    """Real u8 activations of the calibrated ResNet on one frame, for the hardware tests (which run without torch)."""
    q = load_qnet("resnet18")
    rgb = load_inputs(TAKES[0], EVAL_CONFIG)["rgb224"][10]
    t = q.forward(rgb.transpose(2, 0, 1))
    keep = {k: t[k].astype(np.uint8) for k in ("layer3.1.conv2", "layer4.0.conv1", "layer4.0.conv2", "layer4.1.conv1")}
    np.savez(BUILD / "resnet_acts.npz", **keep)
    print({k: v.shape for k, v in keep.items()})


def cmd_parity(a) -> None:
    for name in a.net or NETS:
        q = load_qnet(name)
        takes = a.take or TAKES
        if name == "resnet18":
            res = [parity_resnet(q, make_net(name), t) for t in takes]
            for r in res:
                print(f"{name} {r['take']}: min {r['min_psnr']:.2f} dB, mean {r['mean_psnr']:.2f} dB, "
                      f"max feature rel err {r['max_feat_rel_err']:.4f}")
        else:
            print(f"{name}: fp32 IR vs ORT max abs diff {check_fp32_yunet(make_net(name)):.2e}")
            if a.bf16:
                net = make_net(name)
                run, label = (lambda s: yunet_heads_bf16(net, s)), name + "-bf16"
            else:
                run, label = (lambda s: yunet_heads_q(q, s)), name
            res = [parity_yunet(run, label, t, stride=a.stride) for t in takes]
            for r in res:
                print(f"{label} {r['take']}: {r['frames']} frames, {r['frames_with_face']} with a face: strict {r['strict']}, "
                      f"tie {r['tie']}, FAIL {r['fail']}; min argmax IoU {r['min_iou']}; tie min IoU anchor-vs-winner "
                      f"{r['tie_min_iou_anchor_vs_winner']}, npu-vs-anchor {r['tie_min_iou_npu_vs_anchor']}; "
                      f"max score diff {r['max_score_diff_all']:.3f}, misses {r['misses']}, false positives {r['false_positives']}")
        suffix = f"_{takes[0]}" if len(takes) == 1 else ""
        (BUILD / f"parity_{name}{'_bf16' if name != 'resnet18' and a.bf16 else ''}{suffix}.json").write_text(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--take", choices=TAKES)
    p.add_argument("--config")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--keep-pre", action="store_true")
    p.add_argument("--gray", action="store_true", help="face-detector inputs of the whole clip only")
    sub.add_parser("inventory")
    sub.add_parser("dump-acts")
    p = sub.add_parser("sizing")
    p.add_argument("--layers", action="store_true", help="per-layer estimate")
    p = sub.add_parser("calibrate")
    p.add_argument("--net", action="append", choices=NETS)
    p.add_argument("--n", type=int, default=6, help="frames per held-out clip")
    p.add_argument("--pct", type=float, default=None, help="default per network (PCT)")
    p.add_argument("--reduce", choices=("max", "mean"), default="max")
    p.add_argument("--no-s16", action="store_true", help="YuNet heads as s8 instead of s16")
    p.add_argument("--pc", choices=("off", "dw", "conv"), default="dw", help="tensors that carry per-channel scales")
    p = sub.add_parser("parity")
    p.add_argument("--net", action="append", choices=NETS)
    p.add_argument("--take", action="append", choices=TAKES)
    p.add_argument("--stride", type=int, default=1, help="YuNet: every n-th frame")
    p.add_argument("--bf16", action="store_true", help="YuNet: evaluate the bf16 execution instead of the integer one")
    a = ap.parse_args()
    if a.cmd == "prep":
        print(prep_gray(a.take, a.config) if a.gray else prep(a.take, a.config, a.frames, a.keep_pre))
    else:
        {"inventory": cmd_inventory, "calibrate": cmd_calibrate, "parity": cmd_parity, "dump-acts": cmd_dump_acts,
         "sizing": cmd_sizing}[a.cmd](a)


if __name__ == "__main__":
    main()
