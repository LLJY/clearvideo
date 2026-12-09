#!/usr/bin/env python3
"""Longpipe medium (512x320 person matting, MIT) as the NPU sees it: the graph, an fp32 reference, the integer
quantization with its calibration, and the integer oracle the NPU must match bit for bit.

Run with ~/.cache/clearvideo/venv/bin/python (torch CPU, onnx, onnxruntime, OpenCV). Sub-commands:

    longpipe.py check                the fp32 reference against ONNX Runtime (every intermediate tensor, one frame)
    longpipe.py calibrate            choose the activation scales on the user's takes, write <BUILD>/longpipe_q.npz
    longpipe.py quality              the integer oracle against fp32 ONNX Runtime after the guided upsample (the gate)

The hardware test frames' oracle outputs: `npu/tests/test_longpipe.py ref`.

THE MODEL (`medium_matting_landscape.onnx`, 737 nodes, 62 convolutions; input `rgb` float32 [1,3,320,512] in [0,1]
(RGB, no mean/std: the area-averaged downscale of the pre-chain output / 255); output `alpha` [1,1,320,512]):

    down1   conv3x3/2 3->4 + ReLU, adapter 1x1 4->3                      (a learned 2x downscale to 160x256)
    stem    conv3x3/2 3->32 (bottom/right pad) + ReLU6                   80x128
    encoder 16 MBConv blocks (pw expand ReLU6, depthwise 3x3/5x5 stride 1/2 ReLU6, pw project, residual Add when the
            shapes agree), 24/40/80/112/192/320 channels at 40x64 .. 5x8
    decoder bottleneck 1x1 320->128, then 3 x [bilinear x2 Resize, Concat with the encoder skip, conv3x3 + ReLU6 twice]
            at 10x16, 20x32, 40x64; final_upsample: Resize, 1x1 16->16 ReLU6, Resize (160x256)
    head    expand_feat conv3x3 16->2 + ReLU, Resize x2 (320x512) -> channel 0 (c0) and channel 1 (c1)
    gate    a ConvGRU step with a zero hidden state (the export bakes ConstantOfShape 0). Its update is z tanh(n) with
            n = cand_conv(c1) + 0 and *the candidate convolution's weights and bias are exactly zero* (`cand.weight`
            max |w| = 0 in all five Longpipe sizes), so tanh(n) = 0 and the gate is the identity g = c1; the reset
            gate, Sub and the Muls by the zero state are dead anyway, Mul_5's constant is 1. `graph()` asserts the
            zero weights, so a checkpoint where they are not fails loudly instead of losing the gate.
    alpha   sigmoid(conv3x3([c0, c1, R, G, B]; up_combine) + bias)

Ops the IRON kernel library did not have: 6 bilinear x2 Resize (half_pixel), depthwise 5x5 stride 1 (x7) and 2 (x2),
depthwise 3x3 stride 2 (x2), the final Sigmoid (a 256-entry table), Clip as ReLU6 (a saturating requantize),
asymmetric stride-2 padding. The Tanh/Sigmoid/Mul/Sub gate needs no kernel (identity, above).

QUANTIZATION (the calibrated defaults, `Scheme`; 8-bit weights or activations fail the quality gate): activations
are 12-bit values in int16 (u12 after a ReLU/ReLU6 and the input's u8, else s12), zero point 0, one scale per tensor
(a Concat tensor carries one scale per source, which the consuming convolution folds into its weights); weights
12-bit (GPTQ) with one scale per output channel; biases s32; acc = sum(x w) exactly;
y = clip(rne_S((acc + bias[c]) mult[c] [+ skip skip_mult]), lo, hi). ReLU6 is the saturation at 4095 with scale
min(6, p)/4095. Resize is integer on the quantized values (weights 1 and 3 over 4 in each direction, (sum + 8) >> 4),
so the scale is unchanged. The head resizes the 2-channel expand tensor, convolves [c0, c1, R, G, B] 3x3 with 8-bit
weights to one sum, requantizes it to an s8 index and maps that through a 256-entry sigmoid table to the u8 alpha.
`npu/lp_plan.py` describes how the NPU computes the same numbers (two int8 weight slices, int32 sums).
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
sys.path.insert(0, str(HERE))
import oracle as O  # noqa: E402  (requant, round_shift, conv_acc: the shared integer contract)

MODEL = Path.home() / ".cache/clearvideo/models/seg/longpipe/medium_matting_landscape.onnx"
FRAMES = Path.home() / ".local/share/clearvideo/clips/seg/cache/frames"
CACHE = Path.home() / ".cache/clearvideo"
BUILD = CACHE / "npu-build"
OUT = CACHE / "seg-npu"
NET = "longpipe512x320"
H, W = 320, 512
MULT_BITS = O.MULT_BITS


# =============================================================================================
# The graph
# =============================================================================================
@dataclass
class Layer:
    name: str
    op: str                   # conv | resize | concat | tail
    src: list[str]
    cin: int
    cout: int
    hin: int
    win: int
    hout: int
    wout: int
    k: int = 1
    stride: int = 1
    pad: tuple[int, int, int, int] = (0, 0, 0, 0)    # top, left, bottom, right
    groups: int = 1
    act: str = "none"         # none | relu | relu6
    skip: str | None = None   # a residual Add after the convolution
    w: np.ndarray | None = None
    b: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    @property
    def dw(self) -> bool:
        return self.op == "conv" and self.groups > 1

    @property
    def macs(self) -> int:
        if self.op != "conv":
            return 0
        return self.cout * (self.cin // self.groups) * self.k * self.k * self.hout * self.wout


def params() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Convolution node name -> (weight, bias) float32, from the ONNX initializers."""
    import onnx
    from onnx import numpy_helper

    g = onnx.load(str(MODEL)).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    return {n.name: (init[n.input[1]].astype(np.float32), init[n.input[2]].astype(np.float32))
            for n in g.node if n.op_type == "Conv"}


# (encoder block, cin, expanded, cout, kernel, stride, residual)
BLOCKS = [
    ("0.0", 32, 32, 16, 3, 1, False),
    ("1.0", 16, 96, 24, 3, 2, False), ("1.1", 24, 144, 24, 3, 1, True),
    ("2.0", 24, 144, 40, 5, 2, False), ("2.1", 40, 240, 40, 5, 1, True),
    ("3.0", 40, 240, 80, 3, 2, False), ("3.1", 80, 480, 80, 3, 1, True), ("3.2", 80, 480, 80, 3, 1, True),
    ("4.0", 80, 480, 112, 5, 1, False), ("4.1", 112, 672, 112, 5, 1, True), ("4.2", 112, 672, 112, 5, 1, True),
    ("5.0", 112, 672, 192, 5, 2, False), ("5.1", 192, 1152, 192, 5, 1, True), ("5.2", 192, 1152, 192, 5, 1, True),
    ("5.3", 192, 1152, 192, 5, 1, True),
    ("6.0", 192, 1152, 320, 3, 1, False),
]


def same_pad(k: int, stride: int) -> tuple[int, int, int, int]:
    """The export's padding: symmetric for stride 1, TF 'same' (begin = total // 2) for even sizes at stride 2."""
    if stride == 1:
        p = (k - 1) // 2
        return (p, p, p, p)
    total = k - 2
    b = total // 2
    return (b, b, total - b, total - b)


def graph() -> list[Layer]:
    """The network as the NPU runs it (every Clip/Relu fused into its convolution, every residual Add into the
    projection that feeds it), in execution order. `x` is the input."""
    P = params()
    out: list[Layer] = []
    shp: dict[str, tuple[int, int, int]] = {"x": (3, H, W)}

    def add(l: Layer) -> Layer:
        out.append(l)
        shp[l.name] = (l.cout, l.hout, l.wout)
        return l

    def conv(name, node, src, k, stride, act, cin, cout, groups=1, pad=None, skip=None):
        w, b = P[f"/w/{node}/Conv"]
        assert w.shape == (cout, cin // groups, k, k), (name, w.shape)
        c, h, wd = shp[src]
        assert c == cin, (name, c, cin)
        pad = same_pad(k, stride) if pad is None else pad
        ho = (h + pad[0] + pad[2] - k) // stride + 1
        wo = (wd + pad[1] + pad[3] - k) // stride + 1
        return add(Layer(name, "conv", [src], cin, cout, h, wd, ho, wo, k, stride, pad, groups, act, skip, w, b))

    def resize(name, src):
        c, h, wd = shp[src]
        return add(Layer(name, "resize", [src], c, c, h, wd, 2 * h, 2 * wd))

    def concat(name, a, b):
        (ca, h, wd), (cb, h2, w2) = shp[a], shp[b]
        assert (h, wd) == (h2, w2), name
        return add(Layer(name, "concat", [a, b], ca + cb, ca + cb, h, wd, h, wd))

    conv("down1", "down1", "x", 3, 2, "relu", 3, 4, pad=(1, 1, 1, 1))
    conv("adapter", "adapter", "down1", 1, 1, "none", 4, 3)
    conv("stem", "encoder/conv_stem", "adapter", 3, 2, "relu6", 3, 32, pad=same_pad(3, 2))
    prev = "stem"
    skip_of: dict[str, str] = {}
    for blk, cin, exp, cout, k, stride, res in BLOCKS:
        base = f"encoder/blocks.{blk[0]}/blocks.{blk}"
        n = f"b{blk}"
        if blk == "0.0":      # depthwise-separable: dw 3x3 then the linear 1x1 (no expansion)
            conv(f"{n}.dw", f"{base}/conv_dw", prev, k, stride, "relu6", exp, exp, groups=exp)
            conv(f"{n}.pwl", f"{base}/conv_pw", f"{n}.dw", 1, 1, "none", exp, cout)
        else:
            conv(f"{n}.pw", f"{base}/conv_pw", prev, 1, 1, "relu6", cin, exp)
            conv(f"{n}.dw", f"{base}/conv_dw", f"{n}.pw", k, stride, "relu6", exp, exp, groups=exp)
            conv(f"{n}.pwl", f"{base}/conv_pwl", f"{n}.dw", 1, 1, "none", exp, cout, skip=prev if res else None)
        prev = f"{n}.pwl"
    conv("bott", "bottleneck/bottleneck.0", prev, 1, 1, "relu6", 320, 128)
    prev = "bott"
    for i, skip in enumerate(("b4.2.pwl", "b2.1.pwl", "b1.1.pwl")):
        up = resize(f"d{i}.up", prev)
        cat = concat(f"d{i}.cat", up.name, skip)
        d = f"decoder_blocks.{i}/conv"
        c0 = conv(f"d{i}.c0", f"{d}/conv.0/conv.0.0", cat.name, 3, 1, "relu6", cat.cout, [64, 32, 16][i])
        conv(f"d{i}.c1", f"{d}/conv.1/conv.1.0", c0.name, 3, 1, "relu6", c0.cout, c0.cout)
        prev = f"d{i}.c1"
    resize("fu.up", prev)
    conv("fu.pw", "final_upsample/final_upsample.1", "fu.up", 1, 1, "relu6", 16, 16)
    resize("up2", "fu.pw")
    conv("expand", "expand_feat", "up2", 3, 1, "relu", 16, 2)
    # the head: Resize_1, the zero-state gate (an identity, see the module docstring) and up_combine
    cw, cb = P["/w/gru_output/cand/Conv"]
    uw, ub = P["/w/up_combine/Conv"]
    assert uw.shape == (1, 5, 3, 3) and cw.shape == (1, 2, 3, 3)
    assert not cw.any() and not cb.any(), "the ConvGRU candidate is not zero: the gate is not an identity, port it"
    add(Layer("tail", "tail", ["expand", "x"], 2, 1, H // 2, W // 2, H, W, 3, 1, (1, 1, 1, 1),
              extra=dict(wc=uw[0].copy(), bc=float(ub[0]))))
    return out


# =============================================================================================
# fp32 reference
# =============================================================================================
def _t(x):
    import torch

    return torch.from_numpy(np.ascontiguousarray(x, np.float32))


def resize2_f32(x: np.ndarray) -> np.ndarray:
    """ONNX Resize, linear, half_pixel, x2: bilinear with align_corners=False (edge clamped)."""
    import torch
    import torch.nn.functional as F

    return F.interpolate(_t(x)[None], scale_factor=2, mode="bilinear", align_corners=False)[0].numpy()


def conv_f32(l: Layer, x: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    t, lf, b, r = l.pad
    xp = F.pad(_t(x)[None], (lf, r, t, b))
    y = F.conv2d(xp, _t(l.w), _t(l.b), l.stride, 0, groups=l.groups)[0]
    return y.numpy()


def act_f32(a: str, y: np.ndarray) -> np.ndarray:
    return {"none": y, "relu": np.maximum(y, 0), "relu6": np.clip(y, 0, 6)}[a]


def tail_f32(l: Layer, e: np.ndarray, x: np.ndarray, tap: dict | None = None) -> np.ndarray:
    """The head in float32; `tap` (a dict) receives the intermediates calibration needs."""
    import torch.nn.functional as F

    ex = l.extra
    r = resize2_f32(e)
    comb = np.concatenate([r, x], 0)     # [c0, c1 (= g), R, G, B]
    logit = F.conv2d(F.pad(_t(comb)[None], (1, 1, 1, 1)), _t(ex["wc"])[None], _t(np.array([ex["bc"]])))[0].numpy()
    if tap is not None:
        tap.update({"tail.r": r, "tail.logit": logit})
    return (1 / (1 + np.exp(-logit.astype(np.float64)))).astype(np.float32)


def forward_f32(layers: list[Layer], x: np.ndarray) -> dict[str, np.ndarray]:
    """x float32 [3,H,W] in [0,1]. Every tensor [C,H,W] by layer name (a conv with a skip: after the Add)."""
    t = {"x": x.astype(np.float32)}
    for l in layers:
        if l.op == "conv":
            y = conv_f32(l, t[l.src[0]])
            if l.skip:
                y = y + t[l.skip]
            t[l.name] = act_f32(l.act, y)
        elif l.op == "resize":
            t[l.name] = resize2_f32(t[l.src[0]])
        elif l.op == "concat":
            t[l.name] = np.concatenate([t[s] for s in l.src], 0)
        else:
            t[l.name] = tail_f32(l, t[l.src[0]], t["x"], t)
    return t


# =============================================================================================
# Inputs
# =============================================================================================
TAKES = ("20261206-143831", "20261206-145214", "20261206-235558", "20261207-012544", "empty-window", "dark-20261208-015240")


def load_pre(take: str, i: int) -> np.ndarray:
    """The 1080p pre-chain output (RGB u8) of frame i of a take, from the frame cache."""
    import cv2

    return cv2.cvtColor(cv2.imread(str(FRAMES / take / f"pre_{i:04d}.png")), cv2.COLOR_BGR2RGB)


def to_input_u8(img: np.ndarray) -> np.ndarray:
    """1080p RGB u8 -> the network input, u8 [3,320,512]: the area-averaged downscale (`seg_eval.prep`)."""
    import cv2

    return np.ascontiguousarray(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))


def available(take: str) -> list[int]:
    return sorted(int(p.stem[4:]) for p in (FRAMES / take).glob("pre_*.png"))



# =============================================================================================
# Quantization and the integer oracle
# =============================================================================================
@dataclass
class QLayer:
    name: str
    op: str                   # conv | resize | concat | tail
    src: list[str]
    skip: str | None
    cin: int
    cout: int
    hin: int
    win: int
    hout: int
    wout: int
    k: int = 1
    stride: int = 1
    pad: tuple[int, int, int, int] = (0, 0, 0, 0)
    groups: int = 1
    wq: np.ndarray | None = None      # int8 [cout, cin/groups, k, k]
    bias: np.ndarray | None = None    # int32 [cout]
    mult: np.ndarray | None = None    # int32 [cout]
    shift: int = 0
    skip_mult: int = 0
    lo: int = -128                    # output saturation: 0..255 after a ReLU / ReLU6 (u8), else -128..127 (s8)
    hi: int = 127
    out_scale: object = 1.0           # real value of one output step: scalar, or [cout] (a tensor of per-channel scales)
    macs: int = 0
    extra: dict = field(default_factory=dict)   # the head's integer parameters (arrays and ints)

    @property
    def u8(self) -> bool:
        return self.lo == 0


@dataclass
class QNet:
    layers: list[QLayer]
    in_scale: float
    meta: dict = field(default_factory=dict)

    def by_name(self) -> dict[str, QLayer]:
        return {l.name: l for l in self.layers}

    def forward(self, xq: np.ndarray, upto: str | None = None) -> dict[str, np.ndarray]:
        """xq: int [3,H,W] u8 values. Every tensor as int64 (alpha: the u8 values), in the quantized domain."""
        t = {"x": np.asarray(xq, np.int64)}
        for l in self.layers:
            if l.op == "conv":
                acc = conv_acc(t[l.src[0]], l.wq, l.stride, l.pad, l.groups)
                t[l.name] = O.requant(acc, l.bias, l.mult, l.shift, l.lo, l.hi,
                                      t[l.skip] if l.skip else None, l.skip_mult)
            elif l.op == "resize":
                t[l.name] = resize2_q(t[l.src[0]])
            elif l.op == "concat":
                t[l.name] = np.concatenate([t[s] for s in l.src], 0)
            else:
                t.update(tail_q(l, t[l.src[0]], t["x"]))
            if l.name == upto:
                break
        return t

    def save(self, path: Path) -> None:
        arrays, meta = {}, {"in_scale": self.in_scale, "meta": self.meta, "layers": []}
        for l in self.layers:
            d = {k: getattr(l, k) for k in ("name", "op", "src", "skip", "cin", "cout", "hin", "win", "hout", "wout", "k",
                                            "stride", "groups", "shift", "skip_mult", "lo", "hi", "macs")}
            d["pad"] = list(l.pad)
            ex = {}
            for k, v in l.extra.items():
                arrays[f"{l.name}/extra/{k}"] = np.asarray(v)
                ex[k] = True
            d["extra"] = sorted(ex)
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
            ex = d.pop("extra")
            pad = tuple(d.pop("pad"))
            l = QLayer(**d, pad=pad)
            for f in ("wq", "bias", "mult"):
                if f"{l.name}/{f}" in z.files:
                    setattr(l, f, z[f"{l.name}/{f}"])
            s = z[f"{l.name}/out_scale"]
            l.out_scale = s if s.ndim else float(s)
            l.extra = {k: z[f"{l.name}/extra/{k}"] for k in ex}
            layers.append(l)
        return cls(layers, meta["in_scale"], meta["meta"])


def load_qnet(path: Path | None = None) -> QNet:
    return QNet.load(path or BUILD / "longpipe_q.npz")


def conv_acc(x: np.ndarray, w: np.ndarray, stride: int, pad: tuple[int, int, int, int], groups: int) -> np.ndarray:
    """Exact int accumulation of a convolution whose input is zero padded by (top, left, bottom, right)."""
    t, lf, b, r = pad
    xp = np.pad(x, ((0, 0), (t, b), (lf, r)))
    return O.conv_acc(xp, w, stride, 0, groups)


def resize2_q(x: np.ndarray) -> np.ndarray:
    """Bilinear x2 (ONNX half_pixel, edge clamped) on quantized values: weights (1, 3) / 4 per axis, one rounding:
    (sum + 8) >> 4. The scale is unchanged. int64 [C,H,W] -> [C,2H,2W]."""
    def up(v: np.ndarray, axis: int) -> np.ndarray:
        n = v.shape[axis]
        prev = np.concatenate([np.take(v, [0], axis), np.take(v, range(n - 1), axis)], axis)
        nxt = np.concatenate([np.take(v, range(1, n), axis), np.take(v, [n - 1], axis)], axis)
        st = np.stack([prev + 3 * v, 3 * v + nxt], axis + 1)          # [.., n, 2, ..]: output 2i, 2i + 1
        shape = list(v.shape)
        shape[axis] = 2 * n
        return st.reshape(shape)

    return (up(up(np.asarray(x, np.int64), 1), 2) + 8) >> 4


def conv3_1ch(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """3x3 zero-padded correlation of one plane [H,W] with w [3,3] (int64)."""
    h, wd = a.shape
    ap = np.pad(a, 1)
    out = np.zeros((h, wd), np.int64)
    for dy in range(3):
        for dx in range(3):
            out += ap[dy:dy + h, dx:dx + wd] * int(w[dy, dx])
    return out


def tail_q(l: QLayer, e: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    """The head on quantized values (see the module docstring). e: the expand layer's output [2,160,256] (u8 values),
    x: the input u8 [3,H,W]. Returns the intermediates by name and `l.name` = alpha (u8 values, [1,H,W])."""
    ex = l.extra
    r = resize2_q(e)
    lacc = sum(conv3_1ch(c, ex["wc"][i]) for i, c in enumerate([r[0], r[1], x[0], x[1], x[2]]))
    half = len(ex["lut_alpha"]) // 2
    li = np.clip(O.round_shift((lacc + int(ex["bc"])) * int(ex["ml"]), int(ex["sl"])), -half, half - 1)
    alpha = ex["lut_alpha"].astype(np.int64)[li + half]
    return {"tail.r": r, "tail.li": li, l.name: alpha[None]}


def pct_abs(a: np.ndarray, pct: float) -> np.ndarray:
    """Per-row |value| percentile (linear interpolation) of a [C, N] array."""
    a = np.abs(a.reshape(a.shape[0], -1))
    n = a.shape[1]
    k = (n - 1) * pct / 100
    lo = int(np.floor(k))
    hi = min(lo + 1, n - 1)
    p = np.partition(a, [lo, hi], axis=1)
    return p[:, lo] * (1 - (k - lo)) + p[:, hi] * (k - lo)


def tensor_ranges(layers: list[Layer], xs: list[np.ndarray], pct: float) -> dict[str, np.ndarray]:
    """Per-channel |value| percentile of every tensor (and the head's intermediates), the maximum over the frames."""
    rng: dict[str, np.ndarray] = {}
    for x in xs:
        for name, v in forward_f32(layers, x).items():
            if v.ndim == 3:
                r = pct_abs(v, pct)
                rng[name] = np.maximum(rng[name], r) if name in rng else r
    return rng


@dataclass
class Scheme:
    """The quantization knobs `calibrate` takes (and records in the calibration file)."""
    pct: float = 99.99               # |activation| percentile that sets a scale
    pct_linear: float | None = None  # ... for the tensors without an activation (None: pct)
    per_channel: bool = False        # one scale per channel for the tensors every consumer can fold
    act_bits: int = 12               # activation width: u<bits> after a ReLU/ReLU6, s<bits> otherwise (int16 containers)
    hi16: tuple = ()                 # tensors kept in 16 bits whatever act_bits is: mixed precision
    gptq: bool = True                # round the weights with the layer-output Hessian (GPTQ) instead of to nearest
    damp: float = 0.01               # GPTQ's Hessian damping, relative to the mean diagonal
    actorder: bool = False           # GPTQ: columns with the most input energy first
    wbits: int = 12                  # weight width: the NPU runs it as two int8 slices (hi * 2^6 + lo, lo in [0, 63])
    tail_wbits: int = 8              # the head's weight width (one scale for its five input planes)
    idx_bits: int = 8                # width of the head's sigmoid-table index
    cap_logit: float = 8.0           # the head's sigmoid table covers at most +-cap

    def asdict(self) -> dict:
        return dict(self.__dict__)

    def bits(self, name: str) -> int:
        return 16 if name in self.hi16 else self.act_bits


def act_range(bits: int, u: bool) -> tuple[int, int]:
    return (0, 2 ** bits - 1) if u else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)


def layer_hessians(layers: list[Layer], xs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Second moments of every convolution's input patches over the frames (float64): [C, C] for a dense layer
    (C = cin k k, patches ordered like the weights' rows), [cin, kk, kk] for a depthwise one; divided by the sample
    count."""
    import torch
    import torch.nn.functional as F

    H: dict[str, np.ndarray] = {}
    n: dict[str, int] = {}
    for x in xs:
        t = forward_f32(layers, x)
        for l in layers:
            if l.op != "conv":
                continue
            tp, lf, bt, rt = l.pad
            xin = F.pad(torch.from_numpy(t[l.src[0]])[None], (lf, rt, tp, bt))
            p = F.unfold(xin, l.k, stride=l.stride)[0].double()          # [cin k k, N]
            if l.dw:
                p = p.reshape(l.cin, l.k * l.k, -1)
                h = torch.einsum("ckn,cjn->ckj", p, p).numpy()
            else:
                h = (p @ p.T).numpy()
            H[l.name] = H.get(l.name, 0) + h
            n[l.name] = n.get(l.name, 0) + p.shape[-1]
    return {k: v / n[k] for k, v in H.items()}


def gptq_round(W: np.ndarray, H: np.ndarray, step: np.ndarray, lim: int, damp: float, actorder: bool = False) -> np.ndarray:
    """GPTQ: the integers q [R, C] (|q| <= lim) minimizing the output error  sum_r (w_r - step_r q_r)^T H (...)  by
    rounding the columns one at a time and spreading each column's error over the ones still to come. W [R, C]
    float64, H [C, C], step [R, C] the real size of one integer step of each weight; actorder: the columns with the
    largest input energy first."""
    R, C = W.shape
    perm = np.argsort(-np.diag(H), kind="stable") if actorder else np.arange(C)
    W, H, step = W[:, perm].copy(), H[np.ix_(perm, perm)].copy(), step[:, perm]
    dead = np.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H[np.diag_indices(C)] += damp * float(np.mean(np.diag(H)))
    U = np.linalg.cholesky(np.linalg.inv(H)).T                      # inv(H) = U^T U, U upper triangular
    Q = np.zeros((R, C), np.int64)
    for i in range(C):
        w = W[:, i]
        q = np.clip(np.rint(w / step[:, i]), -lim, lim)
        Q[:, i] = q
        err = (w - q * step[:, i]) / U[i, i]
        W[:, i + 1:] -= np.outer(err, U[i, i + 1:])
    out = np.zeros_like(Q)
    out[:, perm] = Q
    return out


def gptq_layer(l: Layer, H: np.ndarray, sx: np.ndarray, sw: np.ndarray, damp: float, actorder: bool = False,
               lim: int = 127) -> np.ndarray:
    """The integer weights of a layer by GPTQ. sx: the input channels' activation scales, sw: the output channels'
    weight scales (in the folded domain, w_q = w sx / sw)."""
    kk = l.k * l.k
    if l.dw:
        out = np.zeros((l.cout, 1, l.k, l.k), np.int64)
        for c in range(l.cout):
            step = np.full((1, kk), sw[c] / sx[c])
            out[c, 0] = gptq_round(l.w[c].reshape(1, kk).astype(np.float64), H[c], step, lim, damp,
                                   actorder).reshape(l.k, l.k)
        return out
    step = (sw[:, None] / np.repeat(sx, kk)[None, :])
    q = gptq_round(l.w.reshape(l.cout, -1).astype(np.float64), H, step, lim, damp, actorder)
    return q.reshape(l.w.shape)



class _Fix:
    """What oracle._fixed_point fills: mult, shift, skip_mult."""
    def __init__(self, name: str):
        self.name = name
        self.mult = self.shift = self.skip_mult = None


def _fixed(name: str, mr: np.ndarray, ms: float = 0.0) -> _Fix:
    f = _Fix(name)
    O._fixed_point(f, np.asarray(mr, np.float64), ms)
    return f


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def calibrate(layers: list[Layer], xs: list[np.ndarray], sch: Scheme | None = None) -> QNet:
    """Choose the scales from the frames `xs` (float32 [3,H,W]) and quantize the weights."""
    sch = sch or Scheme()
    rng = tensor_ranges(layers, xs, sch.pct)
    if sch.pct_linear is not None and sch.pct_linear != sch.pct:
        rng_lin = tensor_ranges(layers, xs, sch.pct_linear)
        for l in layers:
            if l.op == "conv" and l.act == "none":
                rng[l.name] = rng_lin[l.name]
    by = {l.name: l for l in layers}
    consumers: dict[str, list[Layer]] = {}
    for l in layers:
        for s in l.src + ([l.skip] if l.skip else []):
            consumers.setdefault(s, []).append(l)

    def foldable(name: str) -> bool:
        """Every consumer can absorb a per-channel scale of this tensor (a convolution input, not a residual)."""
        cs = consumers.get(name, [])
        for c in cs:
            if c.skip == name or c.op == "tail" and name != "expand":
                return False
            if c.op == "resize" and not foldable(c.name):
                return False
            if c.op == "concat" and not foldable(c.name):
                return False
        return bool(cs)

    scale: dict[str, object] = {"x": 1.0 / 255}
    for l in layers:
        if l.op == "conv":
            u8 = l.act != "none"
            r = rng[l.name]
            if l.name == "expand":      # the head's two planes are independent: one scale each
                r = np.maximum(r, 1e-6)
            elif sch.per_channel and foldable(l.name):
                r = np.maximum(r, max(float(r.max()) * 1e-3, 1e-6))
            else:
                r = np.array(max(float(r.max()), 1e-6))
            if l.act == "relu6":
                r = np.minimum(r, 6.0)
            lo, hi = act_range(sch.bits(l.name), u8)
            s = r / hi
            scale[l.name] = s if s.ndim else float(s)
        elif l.op == "resize":
            scale[l.name] = scale[l.src[0]]
        elif l.op == "concat":
            scale[l.name] = np.concatenate([np.broadcast_to(np.asarray(scale[s], np.float64), (by[s].cout if s in by else 3,))
                                            for s in l.src])
    hess = layer_hessians(layers, xs) if sch.gptq else {}
    q: list[QLayer] = []
    for l in layers:
        ql = QLayer(l.name, l.op, list(l.src), l.skip, l.cin, l.cout, l.hin, l.win, l.hout, l.wout, l.k, l.stride, l.pad,
                    l.groups)
        if l.op == "conv":
            u8 = l.act != "none"
            ql.lo, ql.hi = act_range(sch.bits(l.name), u8)
            sy = np.broadcast_to(np.asarray(scale[l.name], np.float64), (l.cout,))
            sx = np.broadcast_to(np.asarray(scale[l.src[0]], np.float64), (l.cin,))
            ql.out_scale = sy.copy() if np.ndim(scale[l.name]) else float(sy[0])
            wf = l.w.astype(np.float64) * (sx[None, :, None, None] if not l.dw else sx[:, None, None, None])
            # a channel whose weights are all zero (or tiny next to its bias) still needs a bias that fits an int32
            wlim = 2 ** (sch.wbits - 1) - 1
            sw = np.maximum(np.abs(wf.reshape(l.cout, -1)).max(1) / wlim, np.abs(l.b) / 2.0 ** 26)
            sw = np.maximum(sw, 1e-12)
            ql.wq = (gptq_layer(l, hess[l.name], sx, sw, sch.damp, sch.actorder, wlim) if sch.gptq else
                     np.clip(np.rint(wf / sw[:, None, None, None]), -wlim, wlim))
            ql.wq = ql.wq.astype(np.int8 if sch.wbits <= 8 else np.int16)
            ql.bias = np.rint(l.b / sw).astype(np.int32)
            ms = 0.0
            if l.skip:
                ss = scale[l.skip]
                assert np.ndim(ss) == 0, f"{l.name}: the residual's tensor {l.skip} must have one scale"
                ms = float(ss) / sy[0]
            f = _fixed(l.name, sw / sy, ms)
            ql.mult, ql.shift, ql.skip_mult = f.mult, f.shift, f.skip_mult
            ql.macs = l.macs
        elif l.op == "resize":
            ql.lo, ql.hi = q[[x.name for x in q].index(l.src[0])].lo, q[[x.name for x in q].index(l.src[0])].hi
            ql.out_scale = scale[l.name]
        elif l.op == "concat":
            ql.out_scale = scale[l.name]
        else:
            ql.extra = tail_params(l, rng, sch, scale)
            ql.lo, ql.hi = 0, 255
            ql.out_scale = 1.0 / 255
        q.append(ql)
    return QNet(q, 1.0 / 255, {"scheme": sch.asdict(), "frames": len(xs)})


def tail_params(l: Layer, rng: dict[str, np.ndarray], sch: Scheme, scale: dict) -> dict:
    """Integer parameters of the head, from the float ones and the calibrated ranges."""
    ex = l.extra
    se = np.asarray(scale["expand"], np.float64)            # per-channel scales of the expand tensor (c0, c1)
    sin = np.array([se[0], se[1], 1 / 255, 1 / 255, 1 / 255])
    wf = ex["wc"].astype(np.float64) * sin[:, None, None]
    wlim = 2 ** (sch.tail_wbits - 1) - 1
    sw = max(np.abs(wf).max() / wlim, 1e-12)
    ilim = 2 ** (sch.idx_bits - 1) - 1                      # the sigmoid table's index range is [-ilim - 1, ilim]
    sl = min(float(rng["tail.logit"].max()), sch.cap_logit) / ilim      # one step of the sigmoid table's index
    f = _fixed("l", np.array([sw / sl]))
    i = np.arange(-ilim - 1, ilim + 1)
    return dict(wc=np.clip(np.rint(wf / sw), -wlim, wlim).astype(np.int8 if sch.tail_wbits <= 8 else np.int16),
                bc=np.int64(round(ex["bc"] / sw)), ml=np.int32(f.mult[0]), sl=np.int32(f.shift),
                lut_alpha=np.rint(255 * _sigmoid(i * sl)).astype(np.uint8), idx_scale=np.float64(sl))


def calib_frames(per_take: int = 12) -> list[tuple[str, int]]:
    """Calibration frames: frames of the six takes that the evaluation does not use (the teacher samples and the
    flicker runs of seg_eval's plan; for the empty room every frame the guided check does not look at)."""
    sys.path.insert(0, str(HERE.parent / "bench"))
    import seg_eval as S

    out = []
    for take in TAKES:
        plan = S.frame_plan(take)
        used = set(plan["samples"]) | {i for a, b in plan["runs"].values() for i in range(a, b)}
        have = available(take)
        if take == S.EMPTY:
            free = [i for i in have if i % S.EMPTY_STEP == S.EMPTY_STEP // 2]
        else:
            free = [i for i in have if i not in used and plan["range"][0] <= i < plan["range"][1]]
        pick = np.linspace(0, len(free) - 1, min(per_take, len(free))).round().astype(int)
        out += [(take, free[i]) for i in dict.fromkeys(pick)]
    return out


def load_inputs(frames: list[tuple[str, int]]) -> list[np.ndarray]:
    return [to_input_u8(load_pre(t, i)) for t, i in frames]

# =============================================================================================
# Checking the reference against ONNX Runtime
# =============================================================================================
def ort_trace(x: np.ndarray) -> dict[str, np.ndarray]:
    """Every tensor of the original graph for input x float32 [3,H,W] (graph optimisations off, one CPU session)."""
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(MODEL))
    have = {o.name for o in m.graph.output}
    for n in m.graph.node:
        for o in n.output:
            if o not in have:
                m.graph.output.append(onnx.helper.make_empty_tensor_value_info(o))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    return dict(zip(names, s.run(None, {"rgb": x[None].astype(np.float32)})))


def onnx_names() -> dict[str, str]:
    """Layer name -> the ONNX tensor that holds its (post activation, post Add) output."""
    import onnx
    from onnx import numpy_helper

    g = onnx.load(str(MODEL)).graph
    consumers: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    mine = [l for l in graph() if l.op == "conv"]
    convs = [n for n in g.node if n.op_type == "Conv" and "gru_output" not in n.name and "up_combine" not in n.name]
    assert len(convs) == len(mine), (len(convs), len(mine))
    out = {}
    for n, l in zip(convs, mine):
        assert init[n.input[1]].shape == l.w.shape and np.array_equal(init[n.input[1]], l.w), (l.name, n.name)
        t, scope = n.output[0], n.name.rsplit("/", 1)[0]
        while True:   # follow the activation, and the residual Add of a projection, to the fused output
            nxt = [c for c in consumers.get(t, []) if (c.op_type in ("Clip", "Relu") or (c.op_type == "Add" and l.skip))
                   and c.name.startswith(scope.rsplit("/", 1)[0] if c.op_type == "Add" else scope.rsplit("/", 1)[0] + "/")]
            if not nxt:
                break
            t = nxt[0].output[0]
        out[l.name] = t
    return out


def cmd_check(a) -> None:
    layers = graph()
    take = TAKES[0]
    x = to_input_u8(load_pre(take, 10)).astype(np.float32) / 255
    t0 = time.time()
    mine = forward_f32(layers, x)
    print(f"fp32 reference: {time.time() - t0:.2f} s")
    ref = ort_trace(x)
    names = onnx_names()
    worst = 0.0
    for l in layers:
        if l.op == "conv":
            r = ref[names[l.name]][0]
            d = float(np.abs(mine[l.name] - r).max())
            worst = max(worst, d)
            print(f"  {l.name:10s} {tuple(mine[l.name].shape)!s:16s} max |diff| {d:.2e}  (max |value| {float(np.abs(r).max()):.2f})")
    alpha = ref["alpha"][0]
    d = float(np.abs(mine["tail"] - alpha).max())
    print(f"  alpha {alpha.shape} max |diff| {d:.2e}; worst intermediate {worst:.2e}")
    sys.exit(0 if d < 1e-4 and worst < 1e-3 else 1)


def cmd_calibrate(a) -> None:
    frames = calib_frames(a.per_take)
    print(f"{len(frames)} calibration frames", flush=True)
    xs = [x.astype(np.float32) / 255 for x in load_inputs(frames)]
    sch = Scheme(pct=a.pct, pct_linear=a.pct_linear, per_channel=a.per_channel, act_bits=a.act_bits, gptq=a.gptq,
                 damp=a.damp, actorder=a.actorder, wbits=a.wbits, tail_wbits=a.tail_wbits, idx_bits=a.idx_bits,
                 hi16=tuple(a.hi16.split(",")) if a.hi16 else ())
    t0 = time.time()
    q = calibrate(graph(), xs, sch)
    q.meta["calibration_frames"] = [[t, i] for t, i in frames]
    path = Path(a.out) if a.out else BUILD / "longpipe_q.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    q.save(path)
    print(f"calibrated in {time.time() - t0:.0f} s -> {path}")


def ort_session():
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])


def eval_frames(S, take: str) -> dict:
    """What the gate looks at in a take: the teacher samples, the flicker runs (consecutive frames), and for the empty
    room every frame (low resolution) with every EMPTY_STEP-th one judged after the guided upsample."""
    plan = S.frame_plan(take)
    if take == S.EMPTY:
        n = len(available(take))
        return dict(samples=[], runs={}, empty=list(range(n)), guided=list(range(0, n, S.EMPTY_STEP)))
    return dict(samples=plan["samples"], runs=plan["runs"], empty=[], guided=[])


def alphas(S, take: str, idx: list[int], q: QNet | None, tag: str) -> dict[int, np.ndarray]:
    """fp32 (ONNX Runtime) or integer-oracle alpha [320,512] float32 of the frames, cached under OUT."""
    cache = OUT / "alpha" / f"{tag}_{S.SHORT[take]}.npz"
    have: dict[int, np.ndarray] = {}
    if cache.exists():
        z = np.load(cache)
        have = {int(i): a for i, a in zip(z["idx"], z["a"])}
    todo = [i for i in idx if i not in have]
    if todo:
        sess = ort_session() if q is None else None
        for i in todo:
            xq = to_input_u8(load_pre(take, i))
            if q is None:
                have[i] = sess.run(None, {"rgb": (xq.astype(np.float32) / 255)[None]})[0][0, 0]
            else:
                have[i] = (q.forward(xq)["tail"][0] / 255.0).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(have)
        np.savez(cache, idx=np.array(keys), a=np.stack([have[k] for k in keys]))
    return {i: have[i] for i in idx}


def cmd_quality(a) -> None:
    """The gate: the integer oracle against fp32 ONNX Runtime after seg_eval's guided upsample to 1080p, on the
    teacher frames of every take. IoU and boundary F@3 are between the two masks; shoulder recall is each mask's
    against the teacher; flicker is seg_eval's band flicker on the still runs; the empty room's foreground is the
    integer mask's."""
    sys.path.insert(0, str(HERE.parent / "bench"))
    import seg_eval as S

    qpath = Path(a.q) if a.q else BUILD / "longpipe_q.npz"
    q = load_qnet(qpath)
    tag = a.tag or qpath.stem
    tname, faces = S.teacher_name(), S.load_faces()
    rows, t0 = {}, time.time()
    for take in (a.take or TAKES):
        short = S.SHORT[take]
        ef = eval_frames(S, take)
        idx = sorted(set(ef["samples"]) | {i for a_, b_ in ef["runs"].values() for i in range(a_, b_)} | set(ef["empty"]))
        lo_f = alphas(S, take, idx, None, "fp32")
        lo_q = alphas(S, take, idx, q, tag)
        fr = []
        for i in ef["samples"] + ef["guided"]:
            guide = S.guide_of(S.load_png(S.pre_path(take, i)))
            Mf, Mq = S.guided_up(lo_f[i], guide), S.guided_up(lo_q[i], guide)
            Pf, Pq = Mf > .5, Mq > .5
            bf, bq = S.contour(Pf), S.contour(Pq)
            r = dict(idx=i, group=S.group_of(take, i), iou=float(np.logical_and(Pf, Pq).sum() / max(np.logical_or(Pf, Pq).sum(), 1)),
                     bf3=S.boundary_f(bq, bf, S.dist_to(bq), S.dist_to(bf), (3,))[3], fg_q=float(Pq.mean() * 100),
                     fg_f=float(Pf.mean() * 100))
            if take != S.EMPTY:
                G = S.teacher_mask(tname, take, i)
                mq, mf = S.frame_metrics(Mq, G, faces[short].get(i)), S.frame_metrics(Mf, G, faces[short].get(i))
                r.update(iou_t_q=mq["iou"], iou_t_f=mf["iou"])
                if "shoulder_recall" in mq:
                    r.update(sh_q=mq["shoulder_recall"], sh_f=mf["shoulder_recall"])
            fr.append(r)
        fl = {}
        for name, (a_, b_) in ef["runs"].items():
            fl[name] = dict(f=S.flicker_run(lo_f, take, a_, b_)["band"], q=S.flicker_run(lo_q, take, a_, b_)["band"])
        e = {}
        if ef["empty"]:
            e = dict(low_q=float(np.mean([(lo_q[i] > .5).mean() for i in ef["empty"]]) * 100),
                     low_f=float(np.mean([(lo_f[i] > .5).mean() for i in ef["empty"]]) * 100),
                     hi_q=float(np.mean([r["fg_q"] for r in fr])), hi_f=float(np.mean([r["fg_f"] for r in fr])),
                     hi_q_max=float(np.max([r["fg_q"] for r in fr])))
        rows[take] = dict(frames=fr, flicker=fl, empty=e)
        print(f"{take}: {len(fr)} guided frames, {time.time() - t0:.0f} s", flush=True)
    out = OUT / f"quality_{tag}.json"
    out.write_text(json.dumps(rows))
    print_quality(rows, S)


def print_quality(rows: dict, S) -> bool:
    """The per-take table and the verdict against the gate (IoU >= 0.98, BF@3 >= 0.95, shoulder within 0.01,
    empty <= 0.5 %, still flicker within 10 % of fp32)."""
    ok = True
    m = lambda fr, k: float(np.mean([r[k] for r in fr if k in r])) if any(k in r for r in fr) else float("nan")  # noqa: E731
    print(f"{'take / group':34s} {'n':>3s} {'IoU':>7s} {'IoUmin':>7s} {'BF@3':>7s} {'BFmin':>7s} {'shoulder f32/int8/diff':>24s}"
          f" {'IoU vs teacher f32/int8':>24s}")
    for take, row in rows.items():
        groups = {"": row["frames"]}
        if take == S.DARK:
            groups.update({g: [r for r in row["frames"] if r["group"] == g] for g in ("dark_still", "dark_motion")})
        for g, fr in groups.items():
            if not fr or take == S.EMPTY:
                continue
            iou, bf3 = m(fr, "iou"), m(fr, "bf3")
            sf, sq = m(fr, "sh_f"), m(fr, "sh_q")
            print(f"{(take + ' ' + g).strip():34s} {len(fr):3d} {iou:7.4f} {min(r['iou'] for r in fr):7.4f} {bf3:7.4f} "
                  f"{min(r['bf3'] for r in fr):7.4f} {sf:8.4f}/{sq:.4f}/{sq - sf:+.4f} {m(fr, 'iou_t_f'):12.4f}/{m(fr, 'iou_t_q'):.4f}")
            if g == "":
                ok &= iou >= 0.98 and bf3 >= 0.95 and (np.isnan(sf) or abs(sq - sf) <= 0.01)
    for take, row in rows.items():
        for name, f in row["flicker"].items():
            ratio = f["q"] / max(f["f"], 1e-9)
            print(f"flicker {take} {name}: fp32 {f['f']:.3f} int8 {f['q']:.3f}  ratio {ratio:.3f}")
            if name == "still":
                ok &= ratio <= 1.10
        if row["empty"]:
            e = row["empty"]
            print(f"empty room: foreground int8 {e['hi_q']:.3f} % (max {e['hi_q_max']:.3f}) fp32 {e['hi_f']:.3f} % after the guided "
                  f"upsample; low-res int8 {e['low_q']:.3f} % fp32 {e['low_f']:.3f} %")
            ok &= e["hi_q"] <= 0.5
    print("GATE:", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("calibrate")
    p.add_argument("--per-take", type=int, default=40)
    p.add_argument("--pct", type=float, default=99.99)
    p.add_argument("--pct-linear", type=float)
    p.add_argument("--per-channel", action="store_true")
    p.add_argument("--hi16", help="comma separated tensors kept in 16 bits")
    p.add_argument("--act-bits", type=int, default=12)
    p.add_argument("--gptq", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--actorder", action="store_true")
    p.add_argument("--wbits", type=int, default=12)
    p.add_argument("--tail-wbits", type=int, default=8)
    p.add_argument("--idx-bits", type=int, default=8)
    p.add_argument("--out")
    p = sub.add_parser("quality")
    p.add_argument("--q", help="calibration file (default <BUILD>/longpipe_q.npz)")
    p.add_argument("--tag", help="name of the cached integer alphas and the result (default: the file's stem)")
    p.add_argument("--take", action="append", choices=TAKES)
    a = ap.parse_args()
    {"check": cmd_check, "calibrate": cmd_calibrate, "quality": cmd_quality}[a.cmd](a)


if __name__ == "__main__":
    main()
