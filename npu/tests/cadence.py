"""Dispatch latency of a resident design at a fixed cadence, to see what two contexts cost each other.

Two hardware contexts on this device share one 8-column partition and take turns (xrt-smi lists them under
partition 0), so a context switch happens whenever the other process dispatched in between. Run two copies
at once, e.g. the engine's 30 Hz next to a 100 Hz stand-in for ClearVoice, and compare with each run alone:

    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/tests/cadence.py 8 100 5 &  python npu/tests/cadence.py 4 30 5

Arguments: compiled width (columns), rate (Hz), duration (s). Prints the wall time of each dispatch (ms).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coexist  # noqa: E402
import hw  # noqa: E402


def main() -> None:
    width, hz, secs = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    xclbin, insts = hw.build_design(coexist.passthrough, f"coexist{width}", width)
    d = hw.Dispatch(xclbin, insts, [coexist.N, coexist.N])
    d.write(0, np.arange(coexist.N, dtype=np.uint32).astype(np.uint8))
    for _ in range(5):
        d.run()
    period, ts = 1.0 / hz, []
    t0 = time.perf_counter()
    n = int(secs * hz)
    for i in range(n):
        wait = t0 + i * period - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        ts.append(d.run())
    ts.sort()
    q = lambda p: ts[min(len(ts) - 1, int(len(ts) * p))]  # noqa: E731
    print(f"width {width} @ {hz:g} Hz, {n} dispatches: p50 {q(.5):.3f} p90 {q(.9):.3f} p99 {q(.99):.3f} max {ts[-1]:.3f} ms")


if __name__ == "__main__":
    main()
