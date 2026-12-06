"""Hardware prototype of ResNet-18's weight-streaming-bound group (layer 4): one 3x3 convolution of 512 output
channels on 7x7 pixels, weights streamed from DDR, run on N cores, bit-exact against the oracle with the real
calibrated weights and real activations. Its dispatch time calibrates the sizing estimate of the whole group.

    . ~/.cache/clearvoice/npu/iron_env.sh
    ~/.cache/clearvideo/venv/bin/python npu/oracle.py dump-acts      # once: real activations
    python npu/tests/layer4.py 8 [layer4.1.conv2 | layer4.0.conv1] [chunk_ic] [hz seconds]

With `hz seconds` it also dispatches at that rate for that long and prints the latency percentiles (run it next to
ClearVoice's `npu_cadence` to see what two contexts cost each other).

Mapping: core j owns the output-channel blocks [j*nb, (j+1)*nb) (nb = 64 / N). The input channels come in chunks
(CH, default 64) that every core receives by broadcast, tap-expanded and 8-channel interleaved, as the kernel's aligned
layout wants. For each chunk the core runs the kernel once per owned block with that block's weight tile from its own
DDR stream; the int32 sums stay in the core's L1 between chunks (CVK_PART mode), and the last chunk requantizes.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.kernel import ExternalFunction
from aie.utils.config import aie_kernels_dir

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "kernels"))
import hw  # noqa: E402
import oracle as O  # noqa: E402
import pack  # noqa: E402

KERNELS = HERE.parent / "kernels"
U8 = np.uint8


def build(layer, n_cores: int, ch: int, name: str):
    """Compile the design for `layer` (a calibrated QLayer) on `n_cores` cores. Returns (xclbin, insts, sizes)."""
    stride, ic, oc = layer.stride, layer.cin, layer.cout
    rows, w = 7, 8
    nch, ob_total = ic // ch, oc // 8
    nb = ob_total // n_cores
    in_rows = rows + 2 if stride == 1 else 2 * rows + 1
    act_el = (ch // 8) * in_rows * 3 * w * 8
    wt_el = (ch // 8) * 9 * 64
    out_el = nb * rows * 64
    part_el = nb * rows * 64 * 4
    aux_el = nb * 512

    def flags(sym, from_acc, to_acc):
        return [f"-DCVK_W={w}", f"-DCVK_ROWS={rows}", f"-DCVK_IC={ch}", "-DCVK_OC=8", f"-DCVK_STRIDE={stride}",
                "-DCVK_IN_T=uint8_t", "-DCVK_OUT_T=uint8_t", f"-DCVK_SHIFT={layer.shift}", "-DCVK_TAPX=1", "-DCVK_PART=1",
                f"-DCVK_VALID_W=7", f"-DCVK_FROM_ACC={int(from_acc)}", f"-DCVK_TO_ACC={int(to_acc)}", f"-DCVK_SYMBOL={sym}"]

    ty = lambda n: np.ndarray[(n,), np.dtype[U8]]  # noqa: E731
    sig = [ty(act_el), ty(wt_el), ty(aux_el), ty(part_el), ty(out_el), np.int32]
    mk = lambda sym, f, t: ExternalFunction(sym, source_file=str(KERNELS / "conv3x3.cc"), arg_types=sig,  # noqa: E731
                                             compile_flags=flags(sym, f, t), include_dirs=[str(KERNELS), aie_kernels_dir()])
    k_first, k_mid, k_last = mk("cvk_l4_first", False, True), mk("cvk_l4_mid", True, True), mk("cvk_l4_last", True, False)
    aux_all = pack.aux_blob(layer.bias, layer.mult).view(np.int32).reshape(ob_total, 128)

    @iron.jit
    def design(act: iron.In, wts: iron.In, out: iron.Out):
        of_act = ObjectFifo(ty(act_el), name="act", depth=2)
        of_w = [ObjectFifo(ty(wt_el), name=f"w{j}", depth=2) for j in range(n_cores)]
        of_o = [ObjectFifo(ty(out_el), name=f"o{j}", depth=1) for j in range(n_cores)]

        def core(act_h, w_h, out_h, aux, part, kf, km, kl):
            o = out_h.acquire(1)
            for c in range(nch):
                a = act_h.acquire(1)
                k = kf if c == 0 else (kl if c == nch - 1 else km)
                for b in range(nb):
                    wt = w_h.acquire(1)
                    k(a, wt, aux, part, o, b)
                    w_h.release(1)
                act_h.release(1)
            out_h.release(1)

        workers = [Worker(core, [of_act.cons(), of_w[j].cons(), of_o[j].prod(),
                                 Buffer(ty(aux_el), name=f"aux{j}", initial_value=aux_all[j * nb:(j + 1) * nb].reshape(-1).view(U8)),
                                 Buffer(ty(part_el), name=f"part{j}"), k_first, k_mid, k_last], stack_size=2048)
                   for j in range(n_cores)]

        w_per, o_per = nch * nb * wt_el, out_el

        def sequence(a, wv, o, ha, hws, hos):
            tg = TaskGroup()
            ha.fill(a, group=tg, wait=True)
            for j in range(n_cores):
                hws[j].fill(wv, TensorAccessPattern((n_cores * w_per,), j * w_per, [w_per], [1]), group=tg, wait=True)
            for j in range(n_cores):
                hos[j].drain(o, TensorAccessPattern((n_cores * o_per,), j * o_per, [o_per], [1]), group=tg, wait=True)
            tg.finish()

        rt = Runtime(sequence, [ty(nch * act_el), ty(n_cores * w_per), ty(n_cores * o_per),
                                of_act.prod(), [h.prod() for h in of_w], [h.cons() for h in of_o]])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    cols = int(os.environ.get("COLS", 0)) or None            # compiled partition width; unset = all 8 columns
    key = hashlib.sha256(repr((layer.shift, layer.skip_mult, n_cores, ch, layer.stride)).encode() + aux_all.tobytes()).hexdigest()
    xclbin, insts = hw.build_design(design, name + (f"_w{cols}" if cols else ""), cols, [KERNELS / "conv3x3.cc"], key)
    return xclbin, insts, [nch * act_el, n_cores * nch * nb * wt_el, n_cores * out_el]


def weight_stream(layer, n_cores: int, ch: int) -> np.ndarray:
    """[core][chunk][block of the core] weight tiles, each [ch/8][9][8 ic][8 oc]."""
    ob_total, nch = layer.cout // 8, layer.cin // ch
    nb = ob_total // n_cores
    wp = pack.conv_weights(layer.wq).reshape(ob_total, layer.cin // 8, 9, 64)           # [ob][ib][tap][64]
    out = np.zeros((n_cores, nch, nb, ch // 8, 9, 64), np.int8)
    for j in range(n_cores):
        for c in range(nch):
            for b in range(nb):
                out[j, c, b] = wp[j * nb + b, c * (ch // 8):(c + 1) * (ch // 8)]
    return out.reshape(-1).view(U8)


def act_stream(x: np.ndarray, stride: int, ch: int) -> np.ndarray:
    xp = np.pad(x, ((0, 0), (1, 1), (1, 2)))
    xp = xp[:, : (9 if stride == 1 else 15)]
    chunks = [pack.pack_act(pack.tap_expand(xp[c0:c0 + ch], stride, 8)).reshape(-1) for c0 in range(0, x.shape[0], ch)]
    return np.concatenate(chunks)


def main() -> None:
    n_cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    lname = sys.argv[2] if len(sys.argv) > 2 else "layer4.1.conv2"
    ch = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    q = O.load_qnet("resnet18")
    layer = q.by_name()[lname]
    acts = np.load(O.BUILD / "resnet_acts.npz")
    src = layer.src[0]
    x = acts[src].astype(np.int64)
    acc = O.conv_acc(x, layer.wq, layer.stride, 1)
    ref = O.requant(acc, layer.bias, layer.mult, layer.shift, 0, 255).astype(U8)   # the conv alone, without its residual
    assert ref.shape == (layer.cout, 7, 7)

    xclbin, insts, sizes = build(layer, n_cores, ch, f"layer4_{lname.replace('.', '_')}_n{n_cores}_c{ch}")
    d = hw.Dispatch(xclbin, insts, sizes)
    d.write(0, act_stream(x.astype(U8), layer.stride, ch))
    d.write(1, weight_stream(layer, n_cores, ch))
    d.run()
    got = pack.unpack_act(d.read(2, U8), layer.cout, 7, 8)[:, :, :7]
    bad = int((got != ref).sum())
    t = d.time(300, 20)
    wbytes = layer.cout * layer.cin * 9
    print(f"{lname} on {n_cores} cores, chunk {ch} ic: {'bit-exact' if bad == 0 else f'{bad} values differ'} of {ref.size};  "
          f"dispatch ms p50 {t['p50']:.3f} p99 {t['p99']:.3f} max {t['max']:.3f};  weights {wbytes / 1e6:.2f} MB "
          f"-> {wbytes / (t['p50'] * 1e-3) / 1e9:.1f} GB/s at p50;  {layer.macs / 1e6:.1f} MMAC -> {layer.macs / (t['p50'] * 1e-3) / 1e9:.0f} GMAC/s")
    if len(sys.argv) > 5:
        hz, secs = float(sys.argv[4]), float(sys.argv[5])
        n, period, lat = int(hz * secs), 1.0 / hz, []
        t0 = time.perf_counter()
        for i in range(n):
            wait = t0 + i * period - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            lat.append(d.run())
        lat.sort()
        print(f"cadence {hz:g} Hz x {n}: p50 {lat[n // 2]:.3f} p99 {lat[int(n * .99) - 1]:.3f} p99.9 {lat[min(n - 1, int(n * .999))]:.3f} max {lat[-1]:.3f} ms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
