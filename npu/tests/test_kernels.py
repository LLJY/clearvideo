"""Bit-exact hardware tests of the kernel library against the integer oracle.

    . ~/.cache/clearvoice/npu/iron_env.sh && python npu/tests/test_kernels.py [name-substring ...]

Each case builds random but realistic tensors (and one extreme case per kernel that drives the accumulator and the
multiplier to their limits), runs the kernel on one NPU core, and compares every output byte with `oracle.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "kernels"))
import ktest  # noqa: E402
import oracle as O  # noqa: E402
import pack  # noqa: E402

CTYPE = {np.uint8: "uint8_t", np.int8: "int8_t", np.int16: "int16_t"}
RANGE = {np.uint8: (0, 255), np.int8: (-128, 127), np.int16: (-32768, 32767)}


class L:  # the fields of a QLayer that the packers read
    def __init__(self, wq, bias, mult):
        self.wq, self.bias, self.mult = wq, bias, mult


def rand_layer(rng, oc, ic, k, extreme: bool, dw: bool = False) -> L:
    """Weights, bias and fixed-point multipliers like `oracle.calibrate` produces them (multipliers up to 2^22)."""
    shape = (oc, 1 if dw else ic, k, k)
    wq = rng.integers(-127, 128, shape).astype(np.int8)
    top = 2 ** O.MULT_BITS
    if extreme:
        wq = np.where(rng.random(shape) < 0.5, 127, -127).astype(np.int8)
        bias = rng.integers(-(1 << 26), 1 << 26, oc).astype(np.int32)
        mult = rng.integers(top // 2, top, oc).astype(np.int32)
    else:
        bias = rng.integers(-(1 << 18), 1 << 18, oc).astype(np.int32)
        mult = rng.integers(top // 64, top, oc).astype(np.int32)
    mult[0] = top - 1
    return L(wq, bias, mult)


def rand_act(rng, shape, t, extreme: bool):
    lo, hi = RANGE[t]
    if extreme:
        return np.full(shape, hi, t) if t == np.uint8 else np.where(rng.random(shape) < 0.5, hi, lo).astype(t)
    x = rng.integers(lo, hi + 1, shape)
    small = rng.integers(0, 4, shape) if t == np.uint8 else rng.integers(-3, 4, shape)
    return np.where(rng.random(shape) < 0.35, small, x).astype(t)


def pick_shift(acc, ly: L, sk, sk_mult: int, hi: int, extreme: bool) -> int:
    """A shift that keeps most outputs in range, and lets a few saturate (so clipping is exercised too)."""
    t = (acc + ly.bias.astype(np.int64)[:, None, None]) * ly.mult.astype(np.int64)[:, None, None]
    if sk is not None:
        t = t + sk.astype(np.int64) * sk_mult
    m = float(np.percentile(np.abs(t), 90 if extreme else 99.5))
    return int(np.clip(np.ceil(np.log2(max(m, 1.0) / hi)), 1, 62))


def finish(name, ref, raw, out_t, oc, h, w, info):
    return name, ref, pack.unpack_act(raw.view(out_t), oc, h, w), info


def sat_info(shift, acc, ref, lo, hi):
    return {"shift": shift, "max|acc|": int(np.abs(acc).max()), "saturated": float(((ref == lo) | (ref == hi)).mean().round(3))}


def case_conv1x1(name, w, ic, oc, in_t, out_t, skip: bool, extreme: bool, seed: int):
    def run():
        rng = np.random.default_rng(seed)
        ly = rand_layer(rng, oc, ic, 1, extreme)
        x = rand_act(rng, (ic, 1, w), in_t, extreme)
        sk_mult = int(rng.integers(1 << 16, 1 << 21)) if skip else 0
        sk = rand_act(rng, (oc, 1, w), np.uint8, extreme) if skip else None
        acc = O.conv_acc(x.astype(np.int64), ly.wq, 1, 0)
        lo, hi = RANGE[out_t]
        shift = pick_shift(acc, ly, sk, sk_mult, hi, extreme)
        ref = O.requant(acc, ly.bias, ly.mult, shift, lo, hi, None if sk is None else sk.astype(np.int64), sk_mult).astype(out_t)
        flags = [f"-DCVK_W={w}", f"-DCVK_IC={ic}", f"-DCVK_OC={oc}", f"-DCVK_IN_T={CTYPE[in_t]}", f"-DCVK_OUT_T={CTYPE[out_t]}",
                 f"-DCVK_SHIFT={shift}"] + (["-DCVK_SKIP=1", f"-DCVK_SKIP_MULT={sk_mult}"] if skip else [])
        inp = pack.pack_act(x).reshape(-1).view(np.uint8)
        if sk is not None:
            inp = np.concatenate([inp, pack.pack_act(sk).reshape(-1)])
        raw = ktest.run("conv1x1.cc", "cvk_conv1x1", flags, inp, pack.conv_blob(ly), oc * w * np.dtype(out_t).itemsize)
        return finish(name, ref, raw, out_t, oc, 1, w, sat_info(shift, acc, ref, lo, hi))
    return name, run


def case_conv3x3(name, w, rows, ic, oc, stride, in_t, out_t, skip: bool, extreme: bool, seed: int, tapx: bool = False,
                 valid_w: int | None = None):
    def run():
        rng = np.random.default_rng(seed)
        ly = rand_layer(rng, oc, ic, 3, extreme)
        hin, win = (rows, w) if stride == 1 else (2 * rows, 2 * w)
        x = rand_act(rng, (ic, hin, win), in_t, extreme)
        sk_mult = int(rng.integers(1 << 16, 1 << 21)) if skip else 0
        sk = rand_act(rng, (oc, rows, w), np.uint8, extreme) if skip else None
        acc = O.conv_acc(x.astype(np.int64), ly.wq, stride, 1)
        assert acc.shape == (oc, rows, w), acc.shape
        lo, hi = RANGE[out_t]
        shift = pick_shift(acc, ly, sk, sk_mult, hi, extreme)
        ref = O.requant(acc, ly.bias, ly.mult, shift, lo, hi, None if sk is None else sk.astype(np.int64), sk_mult).astype(out_t)
        if valid_w is not None:
            ref[:, :, valid_w:] = 0
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        xp = xp[:, : rows + 2] if stride == 1 else xp[:, : 2 * rows + 1]
        if tapx:
            packed = pack.pack_act(pack.tap_expand(xp, stride, w))
        else:
            packed = pack.pack_act(xp if stride == 1 else pack.split_parity(xp))
        inp = packed.reshape(-1).view(np.uint8)
        if sk is not None:
            inp = np.concatenate([inp, np.zeros(-inp.size % 64, np.uint8), pack.pack_act(sk).reshape(-1)])
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={rows}", f"-DCVK_IC={ic}", f"-DCVK_OC={oc}", f"-DCVK_STRIDE={stride}",
                 f"-DCVK_IN_T={CTYPE[in_t]}", f"-DCVK_OUT_T={CTYPE[out_t]}", f"-DCVK_SHIFT={shift}"] + (
                     ["-DCVK_SKIP=1", f"-DCVK_SKIP_MULT={sk_mult}"] if skip else []) + (["-DCVK_TAPX=1"] if tapx else []) + (
                     [f"-DCVK_VALID_W={valid_w}"] if valid_w else [])
        raw = ktest.run("conv3x3.cc", "cvk_conv3x3", flags, inp, pack.conv_blob(ly), oc * rows * w * np.dtype(out_t).itemsize)
        return finish(name, ref, raw, out_t, oc, rows, w, sat_info(shift, acc, ref, lo, hi))
    return name, run


def case_dw3x3(name, w, rows, c, in_t, out_t, extreme: bool, seed: int):
    def run():
        rng = np.random.default_rng(seed)
        ly = rand_layer(rng, c, 1, 3, extreme, dw=True)
        x = rand_act(rng, (c, rows, w), in_t, extreme)
        acc = O.conv_acc(x.astype(np.int64), ly.wq, 1, 1, groups=c)
        lo, hi = RANGE[out_t]
        shift = pick_shift(acc, ly, None, 0, hi, extreme)
        ref = O.requant(acc, ly.bias, ly.mult, shift, lo, hi).astype(out_t)
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={rows}", f"-DCVK_C={c}", f"-DCVK_IN_T={CTYPE[in_t]}", f"-DCVK_OUT_T={CTYPE[out_t]}",
                 f"-DCVK_SHIFT={shift}"]
        inp = pack.pack_act(np.pad(x, ((0, 0), (1, 1), (1, 1)))).reshape(-1).view(np.uint8)
        raw = ktest.run("dwconv3x3.cc", "cvk_dwconv3x3", flags, inp, pack.dw_blob(ly), c * rows * w * np.dtype(out_t).itemsize)
        return finish(name, ref, raw, out_t, c, rows, w, sat_info(shift, acc, ref, lo, hi))
    return name, run


def case_maxpool(name, w, rows, c, k, t, seed: int):
    def run():
        rng = np.random.default_rng(seed)
        x = rand_act(rng, (c, 2 * rows, 2 * w), t, False)
        ref = O.maxpool_q(x.astype(np.int64), k, 2, 1 if k == 3 else 0).astype(t)
        xp = np.pad(x, ((0, 0), (1, 0), (1, 0)))[:, : 2 * rows + 1] if k == 3 else x
        inp = pack.pack_act(pack.split_parity(xp)).reshape(-1).view(np.uint8)
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={rows}", f"-DCVK_C={c}", f"-DCVK_K={k}", f"-DCVK_T={CTYPE[t]}"]
        raw = ktest.run("maxpool.cc", "cvk_maxpool", flags, inp, np.zeros(64, np.uint8), c * rows * w)
        return finish(name, ref, raw, t, c, rows, w, {})
    return name, run


def case_addup(name, w, rows, c, seed: int, extreme: bool = False):
    def run():
        rng = np.random.default_rng(seed)
        a = rand_act(rng, (c, rows, w), np.uint8, extreme)
        b = rand_act(rng, (c, rows // 2, w // 2), np.uint8, extreme)
        top = 2 ** O.MULT_BITS
        ma, mb = int(rng.integers(top // 8, top)), int(rng.integers(top // 8, top))
        t = a.astype(np.int64) * ma + O.upsample2(b).astype(np.int64) * mb
        shift = int(np.clip(np.ceil(np.log2(np.percentile(t, 99.5 if not extreme else 90) / 255)), 1, 62))
        ref = O.requant(a, np.zeros(c, np.int64), np.full(c, ma), shift, 0, 255, O.upsample2(b), mb).astype(np.uint8)
        pa = pack.pack_act(a).reshape(-1)
        inp = np.concatenate([pa, np.zeros(-pa.size % 64, np.uint8), pack.pack_act(b).reshape(-1)])
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={rows}", f"-DCVK_C={c}", f"-DCVK_SHIFT={shift}", f"-DCVK_MA={ma}", f"-DCVK_MB={mb}"]
        raw = ktest.run("addup.cc", "cvk_addup", flags, inp, np.zeros(64, np.uint8), c * rows * w)
        return finish(name, ref, raw, np.uint8, c, rows, w, {"shift": shift, "saturated": float(((ref == 0) | (ref == 255)).mean().round(3))})
    return name, run


def case_avgpool(name, npix_real, npix, c, seed: int, extreme: bool = False):
    def run():
        rng = np.random.default_rng(seed)
        x = rand_act(rng, (c, 1, npix_real), np.uint8, extreme)
        ref = x.astype(np.int64).sum(axis=(1, 2)).astype(np.int32)
        xz = np.zeros((c, 1, npix), np.uint8)
        xz[:, :, :npix_real] = x
        flags = [f"-DCVK_NPIX={npix}", f"-DCVK_C={c}"]
        raw = ktest.run("avgpool.cc", "cvk_avgpool", flags, pack.pack_act(xz).reshape(-1), np.zeros(64, np.uint8), c * 4)
        got = raw.view(np.int32)
        return name, ref, got, {"max sum": int(ref.max())}
    return name, run


def case_stem(name, row: int):
    """ResNet's conv1 (7x7/2, 3 channels, pad 3) as a 1x1 GEMM over im2col'd pixels: K = 3*7*7 = 147, padded to 152.
    Real calibrated weights and a real frame; one output row of 112 pixels. The host (or the input DMA) builds the
    patches, so the kernel is the plain `conv1x1`. The ReLU is the u8 clip."""
    def run():
        q = O.load_qnet("resnet18").by_name()["conv1"]
        x = O.load_inputs(O.TAKES[0], O.EVAL_CONFIG)["rgb224"][10].transpose(2, 0, 1)      # [3,224,224] u8
        acc = O.conv_acc(x.astype(np.int64), q.wq, 2, 3)[:, row:row + 1]
        ref = O.requant(acc, q.bias, q.mult, q.shift, 0, 255).astype(np.uint8)
        xp = np.pad(x, ((0, 0), (3, 3), (3, 3)))
        patches = np.zeros((152, 1, 112), np.uint8)
        for xo in range(112):
            patches[:147, 0, xo] = xp[:, 2 * row:2 * row + 7, 2 * xo:2 * xo + 7].reshape(147)   # (c, ky, kx), as wq.reshape
        wq = np.zeros((64, 152, 1, 1), np.int8)
        wq[:, :147, 0, 0] = q.wq.reshape(64, 147)
        ly = L(wq, q.bias, q.mult)
        flags = ["-DCVK_W=112", "-DCVK_IC=152", "-DCVK_OC=64", "-DCVK_IN_T=uint8_t", "-DCVK_OUT_T=uint8_t", f"-DCVK_SHIFT={q.shift}"]
        raw = ktest.run("conv1x1.cc", "cvk_conv1x1", flags, pack.pack_act(patches).reshape(-1), pack.conv_blob(ly), 64 * 112)
        return finish(name, ref, raw, np.uint8, 64, 1, 112, {"shift": q.shift, "max|acc|": int(np.abs(acc).max()),
                                                              "saturated": float((ref == 255).mean().round(4))})
    return name, run


CASES = [
    case_conv1x1("conv1x1 u8>u8 W32 64>64", 32, 64, 64, np.uint8, np.uint8, False, False, 1),
    case_conv1x1("conv1x1 s8>s8 W8 32>64", 8, 32, 64, np.int8, np.int8, False, False, 2),
    case_conv1x1("conv1x1 u8>s16 W16 24>16", 16, 24, 16, np.uint8, np.int16, False, False, 3),
    case_conv1x1("conv1x1 u8>u8 W16 16>16 (2-trip IC loop, 2-tile group)", 16, 16, 16, np.uint8, np.uint8, False, False, 8),
    case_conv1x1("conv1x1 u8>s16 W16 24>8 (3-trip IC loop, 2-tile group)", 16, 24, 8, np.uint8, np.int16, False, False, 9),
    case_conv1x1("conv1x1 u8>u8 +skip W32 64>32", 32, 64, 32, np.uint8, np.uint8, True, False, 4),
    case_conv1x1("conv1x1 stem GEMM u8>u8 W32 152>64", 32, 152, 64, np.uint8, np.uint8, False, False, 5),
    case_conv1x1("conv1x1 extreme u8>s16 W32 128>16", 32, 128, 16, np.uint8, np.int16, False, True, 6),
    case_conv1x1("conv1x1 extreme s8>s8 +skip W32 128>16", 32, 128, 16, np.int8, np.int8, True, True, 7),
    case_conv3x3("conv3x3 s1 u8>u8 W16 R2 16>16", 16, 2, 16, 16, 1, np.uint8, np.uint8, False, False, 11),
    case_conv3x3("conv3x3 s1 s8>s8 +skip W8 R3 32>24", 8, 3, 32, 24, 1, np.int8, np.int8, True, False, 12),
    case_conv3x3("conv3x3 s1 u8>u8 +skip W32 R2 32>32", 32, 2, 32, 32, 1, np.uint8, np.uint8, True, False, 13),
    case_conv3x3("conv3x3 s2 u8>u8 W8 R2 16>16", 8, 2, 16, 16, 2, np.uint8, np.uint8, False, False, 14),
    case_conv3x3("conv3x3 s2 u8>u8 +skip W16 R2 32>16", 16, 2, 32, 16, 2, np.uint8, np.uint8, True, False, 15),
    case_conv3x3("conv3x3 s2 s8>s16 W8 R3 24>16", 8, 3, 24, 16, 2, np.int8, np.int16, False, False, 16),
    case_conv3x3("conv3x3 extreme s1 u8>s16 W8 R2 64>8", 8, 2, 64, 8, 1, np.uint8, np.int16, False, True, 17),
    case_conv3x3("conv3x3 extreme s2 s8>s8 +skip W8 R2 64>8", 8, 2, 64, 8, 2, np.int8, np.int8, True, True, 18),
    case_conv3x3("conv3x3 s1 u8>u8 W16 R1 16>16 (2-trip IC loop, 2-tile group)", 16, 1, 16, 16, 1, np.uint8, np.uint8, False, False, 19),
    case_conv3x3("conv3x3 s1 u8>s16 W16 R1 24>8 (3-trip IC loop, 2-tile group)", 16, 1, 24, 8, 1, np.uint8, np.int16, False, False, 20),
    case_conv3x3("conv3x3 tapx s1 u8>u8 W16 R1 24>8 (3-trip IC loop, 2-tile group)", 16, 1, 24, 8, 1, np.uint8, np.uint8, False, False, 65, True),
    case_conv3x3("conv3x3 tapx s1 u8>u8 W16 R2 16>16", 16, 2, 16, 16, 1, np.uint8, np.uint8, False, False, 61, True),
    case_conv3x3("conv3x3 tapx s1 s8>s8 +skip W8 R7 64>8", 8, 7, 64, 8, 1, np.int8, np.int8, True, False, 62, True),
    case_conv3x3("conv3x3 tapx s2 u8>u8 +skip W16 R3 32>16", 16, 3, 32, 16, 2, np.uint8, np.uint8, True, False, 63, True),
    case_conv3x3("conv3x3 tapx extreme s1 u8>s16 W8 R2 64>8", 8, 2, 64, 8, 1, np.uint8, np.int16, False, True, 64, True),
    case_conv3x3("conv3x3 tapx s1 u8>u8 +skip W8 R7 64>8 valid 7 (layer-4 shape)", 8, 7, 64, 8, 1, np.uint8, np.uint8, True, False, 66, True, 7),
    case_conv3x3("conv3x3 s1 u8>u8 W16 R2 16>16 valid 13", 16, 2, 16, 16, 1, np.uint8, np.uint8, False, False, 67, False, 13),
    case_conv3x3("conv3x3 s1 u8>u8 W8 R1 24>8 (3-trip IC loop, 1-tile group)", 8, 1, 24, 8, 1, np.uint8, np.uint8, False, False, 68),
    case_conv3x3("conv3x3 s1 u8>u8 W8 R3 16>8 (2-trip IC loop, 3-tile group)", 8, 3, 16, 8, 1, np.uint8, np.uint8, False, False, 69),
    case_conv3x3("conv3x3 s2 u8>u8 W16 R1 16>8 (2-trip IC loop, 2-tile group)", 16, 1, 16, 8, 2, np.uint8, np.uint8, False, False, 70),
    case_conv3x3("conv3x3 tapx s1 u8>u8 W8 R3 16>8 (2-trip IC loop, 3-tile group)", 8, 3, 16, 8, 1, np.uint8, np.uint8, False, False, 71, True),
    case_conv3x3("conv3x3 tapx s1 u8>u8 W8 R1 16>8 (2-trip IC loop, 1-tile group)", 8, 1, 16, 8, 1, np.uint8, np.uint8, False, False, 72, True),
    case_dw3x3("dw3x3 s8>u8 W16 R3 16", 16, 3, 16, np.int8, np.uint8, False, 21),
    case_dw3x3("dw3x3 u8>s16 W32 R2 24", 32, 2, 24, np.uint8, np.int16, False, 22),
    case_dw3x3("dw3x3 extreme u8>s16 W8 R2 16", 8, 2, 16, np.uint8, np.int16, True, 23),
    case_maxpool("maxpool 3x3/2 pad1 u8 W16 R2 16", 16, 2, 16, 3, np.uint8, 31),
    case_maxpool("maxpool 2x2/2 u8 W8 R3 24", 8, 3, 24, 2, np.uint8, 32),
    case_maxpool("maxpool 2x2/2 s8 W16 R2 16", 16, 2, 16, 2, np.int8, 33),
    case_addup("addup W16 R4 16", 16, 4, 16, 41),
    case_addup("addup extreme W32 R2 8", 32, 2, 8, 42, True),
    case_avgpool("avgpool 49>56 px 64ch", 49, 56, 64, 51),
    case_avgpool("avgpool extreme 49>56 px 64ch", 49, 56, 64, 52, True),
    case_stem("stem conv1 7x7/2 as GEMM, real layer, output row 0 (top padding)", 0),
    case_stem("stem conv1 7x7/2 as GEMM, real layer, output row 57", 57),
]


def main() -> int:
    pats = sys.argv[1:]
    bad = 0
    for name, run in CASES:
        if pats and not any(p in name for p in pats):
            continue
        try:
            _, ref, got, info = run()
        except Exception as e:  # report and go on: one broken kernel must not hide the rest
            print(f"ERROR {name}: {e!r}"[:600], flush=True)
            bad += 1
            continue
        n = int((np.asarray(ref) != np.asarray(got)).sum())
        print(f"{'ok  ' if n == 0 else 'FAIL'} {name}: {n}/{np.asarray(ref).size} values differ  {info}", flush=True)
        bad += n != 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
