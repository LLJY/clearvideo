"""Does a design compiled for N columns run next to another process's 8-column partition?

Builds a one-core passthrough design for each width, opens it as a hardware context while whatever else is
resident on the NPU (ClearVoice, normally) stays loaded, dispatches it 200 times, and prints the partition table
`xrt-smi examine -r aie-partitions` shows while our context is alive.

    . ~/.cache/clearvoice/npu/iron_env.sh && python npu/tests/coexist.py 4 2 8
"""
import subprocess
import sys

import aie.iron as iron
import numpy as np
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker, kernels

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import hw  # noqa: E402

N = 4096


@iron.jit
def passthrough(a: In, b: Out):
    ty = np.ndarray[(N,), np.dtype[np.uint8]]
    of_in, of_out = ObjectFifo(ty, name="in"), ObjectFifo(ty, name="out")
    k = kernels.passthrough(tile_size=N, dtype=np.uint8)

    def core(i, o, f):
        eo, ei = o.acquire(1), i.acquire(1)
        f(ei, eo, N)
        i.release(1)
        o.release(1)

    w = Worker(core, [of_in.cons(), of_out.prod(), k])
    rt = Runtime(lambda a, b, ih, oh: (ih.fill(a), oh.drain(b, wait=True)), [ty, ty, of_in.prod(), of_out.cons()])
    return Program(iron.get_current_device(), rt, workers=[w]).resolve_program()


def main() -> None:
    for width in [int(a) for a in sys.argv[1:]] or [4]:
        print(f"=== compiled width {width}", flush=True)
        xclbin, insts = hw.build_design(passthrough, f"coexist{width}", width)
        d = hw.Dispatch(xclbin, insts, [N, N])
        x = np.arange(N, dtype=np.uint32).astype(np.uint8)
        d.write(0, x)
        try:
            t = d.time(200, 10)
        except RuntimeError as e:
            print("dispatch failed:", e)
            continue
        ok = np.array_equal(d.read(1, np.uint8), x)
        print(f"  correct={ok}  dispatch ms p50 {t['p50']:.3f} p99 {t['p99']:.3f} max {t['max']:.3f}")
        out = subprocess.run(["xrt-smi", "examine", "-r", "aie-partitions"], capture_output=True, text=True).stdout
        print("\n".join(l for l in out.splitlines() if "Columns" in l or "PID" in l or "Active" in l or "Partition" in l
                        or l.strip().startswith("|") and "|" in l and l.count("|") > 3 and "Process" not in l
                        and "Memory Usage" not in l and "---" not in l))
        del d


if __name__ == "__main__":
    main()
