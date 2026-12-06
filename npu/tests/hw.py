"""Hardware helpers for the kernel tests: compile an IRON design to an xclbin and time its dispatches.

Everything runs inside `. ~/.cache/clearvoice/npu/iron_env.sh` (XRT 2.25 user-prefix shim, mlir_aie 1.4.5).
Build products go to ~/.cache/clearvideo/npu-build/ and are reused while the generating sources are unchanged.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

BUILD = Path.home() / ".cache/clearvideo/npu-build"
HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "kernels"


def build_design(design, name: str, n_cols: int | None, sources: list[Path] = (), key: str = "") -> tuple[Path, Path]:
    """Compile an `@iron.jit` generator to <name>.xclbin/.insts under BUILD, for a partition `n_cols` wide.

    `n_cols=None` means all 8 columns (the width ClearVoice's shipped design uses). The build is skipped
    when it is newer than the kernels sources and the generator's own file, and `key` (a digest of whatever the design
    embeds that is not in those files, e.g. calibrated shifts and parameters) equals the one the build was made with.
    """
    import aie.iron as iron
    from aie.iron.device import from_name

    out = BUILD / name
    out.mkdir(parents=True, exist_ok=True)
    xclbin, insts, keyfile = out / "final.xclbin", out / "insts.bin", out / "key.txt"
    deps = [Path(design.compilable.mlir_generator.__code__.co_filename), *KERNELS.glob("*"), *sources]
    if xclbin.exists() and insts.exists() and keyfile.exists() and keyfile.read_text() == key:
        newest = max(p.stat().st_mtime for p in deps if p.is_file())
        if min(xclbin.stat().st_mtime, insts.stat().st_mtime) > newest:
            return xclbin, insts
    keyfile.unlink(missing_ok=True)
    iron.set_current_device(from_name("npu2", n_cols=n_cols))
    design.specialize().compile(xclbin_path=str(xclbin), inst_path=str(insts))
    keyfile.write_text(key)
    return xclbin, insts


# The exit status of a process ended by settle(): a run never confirmed stopping.
EXIT_RUN_NOT_STOPPED = 99


@contextlib.contextmanager
def sigint_deferred():
    """Holds back SIGINT (Ctrl-C's KeyboardInterrupt) during the block and delivers it right after. Only the main
    thread receives KeyboardInterrupt, so elsewhere this does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    caught = []
    previous = signal.signal(signal.SIGINT, lambda *_: caught.append(True))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if caught:
            signal.raise_signal(signal.SIGINT)


def dispatch(run, states, timeout_ms: int, what: str, settle_s: float = 10.0) -> float:
    """Starts `run` (a pyxrt.run with its arguments set) and waits up to timeout_ms for it to complete; its wall ms.
    `states` is pyxrt.ert_cmd_state.

    XRT aborts the process when a run is destroyed unfinished (~run_impl), or its buffers or hardware context are, and
    pyxrt cannot abort a run (amdxdna has no ERT_ABORT; the driver ends a hung run within about 2 s). So one guard
    spans submission to confirmed completion: SIGINT is deferred until then, and any failure after submission (a wait
    that ends short of completion, an exception from the wait or the timing) raises only once settle() confirms the
    run stopped; if it never does, settle() ends the process. Drop the run's context after a failure."""
    with sigint_deferred():
        submitted = False
        try:
            t0 = time.perf_counter()
            run.start()
            submitted = True
            state = run.wait(timeout_ms)
            dt = (time.perf_counter() - t0) * 1e3
            if state == states.ERT_CMD_STATE_COMPLETED:
                return dt
            stopped = settle(run, states, what, settle_s)
        except BaseException:
            if submitted:   # a start that raised left the run idle (XRT marks it done again)
                settle(run, states, what, settle_s)
            raise
    raise RuntimeError(f"{what} ended in state {state}; {stopped}")


def settle(run, states, what: str, seconds: float = 10.0) -> str:
    """Waits up to `seconds` for a submitted run to stop, i.e. reach a state XRT counts as done (>= COMPLETED:
    completed, or ended by the driver's timeout detection), retrying errors from the polling; returns the diagnosis.
    A KeyboardInterrupt (any BaseException) from the polling is raised only once the run has stopped. Unless that is
    confirmed no XRT object may ever be destroyed, so it prints the diagnosis and ends the process at once, without
    Python or XRT finalization: os._exit(EXIT_RUN_NOT_STOPPED). Call it with SIGINT deferred."""
    end = time.monotonic() + seconds
    stopped, last, pending = None, "never read", None
    while stopped is None and time.monotonic() < end:
        try:
            state = run.state()
            last = str(state)
            if state.value >= states.ERT_CMD_STATE_COMPLETED.value:
                stopped = f"the run has stopped ({state})"
            else:
                run.wait(100)
        except BaseException as e:   # retried; the first KeyboardInterrupt and the like are raised once it stopped
            if pending is None and not isinstance(e, Exception):
                pending = e
            last = f"{type(e).__name__}: {e}"
            time.sleep(0.01)
    if stopped is None:
        try:
            sys.stdout.flush()
            print(f"{what}: the run did not stop within {seconds:g} s (last state: {last}). XRT aborts the process "
                  f"when an unfinished run, its buffers or its hardware context are destroyed, so the process ends now "
                  f"without finalization (exit status {EXIT_RUN_NOT_STOPPED}).", file=sys.stderr, flush=True)
        finally:
            os._exit(EXIT_RUN_NOT_STOPPED)
    if pending is not None:
        raise pending
    return stopped


class Dispatch:
    """One loaded design: an hw_context, a kernel, and buffer objects for each runtime-sequence argument."""

    def __init__(self, xclbin: Path, insts: Path, sizes: list[int]):
        import pyxrt

        self.pyxrt = pyxrt
        self.device = pyxrt.device(0)
        xb = pyxrt.xclbin(str(xclbin))
        self.device.register_xclbin(xb)
        self.ctx = pyxrt.hw_context(self.device, xb.get_uuid())
        name = xb.get_kernels()[0].get_name()
        self.kernel = pyxrt.kernel(self.ctx, name)
        words = np.fromfile(insts, dtype=np.uint32)
        self.insts_bytes = words.nbytes
        self.insts_bo = pyxrt.bo(self.device, words.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        self.insts_bo.write(words.tobytes(), 0)
        self.insts_bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.bos = [pyxrt.bo(self.device, max(n, 4), pyxrt.bo.host_only, self.kernel.group_id(3 + i))
                    for i, n in enumerate(sizes)]
        self.sizes = sizes
        self.run_obj = None

    def write(self, i: int, data: np.ndarray) -> None:
        raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        assert raw.size <= self.sizes[i], (i, raw.size, self.sizes[i])
        self.bos[i].write(raw.tobytes(), 0)
        self.bos[i].sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    def read(self, i: int, dtype, count: int | None = None, offset: int = 0) -> np.ndarray:
        n = self.sizes[i] - offset if count is None else count * np.dtype(dtype).itemsize
        self.bos[i].sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, n, offset)
        return np.frombuffer(self.bos[i].read(n, offset), dtype=dtype).copy()

    def run(self, timeout_ms: int = 3000) -> float:
        """One dispatch; wall time in ms (dispatch(): a failure raises once the run has stopped, and the process ends
        if it never does). Drop this Dispatch after a failure."""
        run = self.pyxrt.run(self.kernel)
        run.set_arg(0, 3)
        run.set_arg(1, self.insts_bo)
        run.set_arg(2, self.insts_bytes)
        for i, bo in enumerate(self.bos):
            run.set_arg(3 + i, bo)
        return dispatch(run, self.pyxrt.ert_cmd_state, timeout_ms, "dispatch")

    def time(self, iters: int = 200, warmup: int = 20) -> dict[str, float]:
        for _ in range(warmup):
            self.run()
        ts = sorted(self.run() for _ in range(iters))
        return {"p50": ts[len(ts) // 2], "p99": ts[int(len(ts) * 0.99) - 1], "min": ts[0], "max": ts[-1],
                "mean": statistics.fmean(ts)}


def digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]
