"""Time the kernels on one core: the slope of a dispatch's duration against the number of calls inside it.

    . ~/.cache/clearvoice/npu/iron_env.sh && python npu/tests/rate.py

The kernel runs `n` times on resident buffers (no DMA between calls), so the difference between two repeat
counts is pure compute. Reported with the MAC rate it implies (every figure is one core of 32).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kernels"))
import ktest  # noqa: E402
import pack  # noqa: E402
import test_kernels as T  # noqa: E402


def slope(source, symbol, flags, inp, w, out_bytes, macs, n=400):
    t1 = ktest.run(source, symbol, flags, inp, w, out_bytes, timing=True, repeat=1)[1]["p50"]
    tn = ktest.run(source, symbol, flags, inp, w, out_bytes, timing=True, repeat=n)[1]["p50"]
    per = (tn - t1) / (n - 1) * 1e3  # us
    return per, macs / per / 1e3  # us per call, GMAC/s


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    # conv3x3 s1: the layer-4 chunk (W padded to 8, 7 rows, 64 ic -> 8 oc), and a wide early layer slice
    for name, w, r, ic, oc in (("conv3x3 s1 W8 R7 64>8 (layer4 chunk)", 8, 7, 64, 8), ("conv3x3 s1 W56 R2 64>16 (layer1)", 56, 2, 64, 16),
                               ("conv3x3 s1 W32 R2 32>32", 32, 2, 32, 32)):
        ly = T.rand_layer(rng, oc, ic, 3, False)
        x = T.rand_act(rng, (ic, r + 2, w + 2), np.uint8, False)
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={r}", f"-DCVK_IC={ic}", f"-DCVK_OC={oc}", "-DCVK_STRIDE=1", "-DCVK_IN_T=uint8_t",
                 "-DCVK_OUT_T=uint8_t", "-DCVK_SHIFT=33"]
        per, g = slope("conv3x3.cc", "cvk_conv3x3", flags, pack.pack_act(x).reshape(-1), pack.conv_blob(ly), oc * r * w, ic * oc * 9 * r * w)
        rows.append((name, per, g))
    for name, w, r, ic, oc in (("conv3x3 tapx W8 R7 64>8 (layer4 chunk)", 8, 7, 64, 8), ("conv3x3 tapx W56 R2 32>16", 56, 2, 32, 16),
                               ("conv3x3 tapx W32 R2 32>32", 32, 2, 32, 32), ("conv3x3 tapx W56 R4 32>32", 56, 4, 32, 32)):
        ly = T.rand_layer(rng, oc, ic, 3, False)
        xp = np.pad(T.rand_act(rng, (ic, r, w), np.uint8, False), ((0, 0), (1, 1), (1, 1)))
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={r}", f"-DCVK_IC={ic}", f"-DCVK_OC={oc}", "-DCVK_STRIDE=1", "-DCVK_IN_T=uint8_t",
                 "-DCVK_OUT_T=uint8_t", "-DCVK_SHIFT=33", "-DCVK_TAPX=1"]
        per, g = slope("conv3x3.cc", "cvk_conv3x3", flags, pack.pack_act(pack.tap_expand(xp, 1, w)).reshape(-1), pack.conv_blob(ly), oc * r * w, ic * oc * 9 * r * w)
        rows.append((name, per, g))
    for name, w, ic, oc in (("conv1x1 W32 64>64", 32, 64, 64), ("conv1x1 W56 64>128", 56, 64, 128)):
        ly = T.rand_layer(rng, oc, ic, 1, False)
        x = T.rand_act(rng, (ic, 1, w), np.uint8, False)
        flags = [f"-DCVK_W={w}", f"-DCVK_IC={ic}", f"-DCVK_OC={oc}", "-DCVK_IN_T=uint8_t", "-DCVK_OUT_T=uint8_t", "-DCVK_SHIFT=33"]
        per, g = slope("conv1x1.cc", "cvk_conv1x1", flags, pack.pack_act(x).reshape(-1), pack.conv_blob(ly), oc * w, ic * oc * w)
        rows.append((name, per, g))
    for name, w, r, c in (("dw3x3 W32 R2 32ch", 32, 2, 32),):
        ly = T.rand_layer(rng, c, 1, 3, False, dw=True)
        x = T.rand_act(rng, (c, r + 2, w + 2), np.uint8, False)
        flags = [f"-DCVK_W={w}", f"-DCVK_ROWS={r}", f"-DCVK_C={c}", "-DCVK_IN_T=uint8_t", "-DCVK_OUT_T=uint8_t", "-DCVK_SHIFT=33"]
        per, g = slope("dwconv3x3.cc", "cvk_dwconv3x3", flags, pack.pack_act(x).reshape(-1), pack.dw_blob(ly), c * r * w, c * 9 * r * w)
        rows.append((name, per, g))
    for name, per, g in rows:
        print(f"{name:42s} {per:9.2f} us/call  {g:7.2f} GMAC/s")


if __name__ == "__main__":
    main()
