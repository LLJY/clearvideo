"""Run one kernel of npu/kernels on the NPU, alone on one core, and return its output bytes.

Every kernel has the ABI `void f(const uint8_t *in, const uint8_t *w, uint8_t *out)` and takes its shapes and
constants from -D flags, so a test is: pack the tensors, `run(...)`, unpack, compare with the oracle bit for bit.
A residual operand follows the input in `in`. The three buffers live in L1 whole (one fifo element each; a core
tile has two input DMA channels), so a test's blobs together stay under ~48 KB.

    . ~/.cache/clearvoice/npu/iron_env.sh && python npu/tests/test_kernels.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.kernel import ExternalFunction
from aie.utils.config import aie_kernels_dir

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw  # noqa: E402

KERNELS = HERE.parent / "kernels"


def _pad(n: int) -> int:
    return max(64, -(-n // 64) * 64)


def run(source: str, symbol: str, flags: list[str], inp: np.ndarray, w: np.ndarray, out_bytes: int,
        timing: bool = False, repeat: int = 1):
    """Compile (cached) and dispatch once. Returns the output bytes, plus the dispatch timing when asked.
    `repeat` calls the kernel that many times on the same buffers inside one dispatch (to time it)."""
    bufs = [np.ascontiguousarray(inp).view(np.uint8).reshape(-1), np.ascontiguousarray(w).view(np.uint8).reshape(-1)]
    sizes = [_pad(b.size) for b in bufs] + [_pad(out_bytes)]
    tag = hashlib.sha1(repr((source, symbol, flags, sizes, repeat)).encode()).hexdigest()[:10]
    ty = [np.ndarray[(n,), np.dtype[np.uint8]] for n in sizes]

    kern = ExternalFunction(symbol, source_file=str(KERNELS / source), arg_types=ty,
                            compile_flags=[*flags, f"-DCVK_SYMBOL={symbol}"], include_dirs=[str(KERNELS), aie_kernels_dir()])

    @iron.jit
    def design(a: In, b: In, o: Out):
        fa, fb = (ObjectFifo(ty[i], name=n, depth=1) for i, n in enumerate(("fa", "fb")))
        fo = ObjectFifo(ty[2], name="fo", depth=1)

        def core(ia, ib, oo, f):
            ea, eb, eo = ia.acquire(1), ib.acquire(1), oo.acquire(1)
            for _ in range_(repeat):
                f(ea, eb, eo)
            ia.release(1)
            ib.release(1)
            oo.release(1)

        wk = Worker(core, [fa.cons(), fb.cons(), fo.prod(), kern])
        rt = Runtime(lambda a, b, o, ha, hb, ho: (ha.fill(a), hb.fill(b), ho.drain(o, wait=True)),
                     [*ty, fa.prod(), fb.prod(), fo.cons()])
        return Program(iron.get_current_device(), rt, workers=[wk]).resolve_program()

    xclbin, insts = hw.build_design(design, f"k_{symbol}_{tag}", 1, [KERNELS / source])
    d = hw.Dispatch(xclbin, insts, sizes)
    for i, b in enumerate(bufs):
        d.write(i, b)
    d.run()
    out = d.read(2, np.uint8, out_bytes)
    return (out, d.time(100, 10)) if timing else out
