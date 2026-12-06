#!/usr/bin/env python3
"""hw.dispatch, the guard around every pyxrt run (hw.Dispatch.run, test_resnet18.Xrt.run), with fake runs (no NPU):
from submission to confirmed completion every exit path either waits for the run to stop or ends the process without
finalization, since XRT aborts the process when an unfinished run, its buffers or its context are destroyed.

    ~/.cache/clearvideo/venv/bin/python npu/tests/test_dispatch.py [-v]
"""
from __future__ import annotations

import enum
import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw  # noqa: E402


class State(enum.Enum):   # pyxrt.ert_cmd_state's values (xrt/detail/ert.h)
    ERT_CMD_STATE_NEW = 1
    ERT_CMD_STATE_RUNNING = 3
    ERT_CMD_STATE_COMPLETED = 4
    ERT_CMD_STATE_TIMEOUT = 10


class FakeRun:
    """A run whose wait returns `waited` (COMPLETED: stopped), then reports RUNNING for `polls` state() calls (forever
    if None) before reaching `final`; the hooks `on_start`/`on_wait`/`on_poll` run inside those calls."""

    def __init__(self, waited=State.ERT_CMD_STATE_COMPLETED, polls=0, final=State.ERT_CMD_STATE_TIMEOUT,
                 on_start=None, on_wait=None, on_poll=None):
        self.waited, self.polls, self.final = waited, polls, final
        self.on_start, self.on_wait, self.on_poll = on_start, on_wait, on_poll
        self.started = self.stopped = False
        self.log: list[str] = []

    def start(self) -> None:
        self.started = True
        self.log.append("start")
        if self.on_start:
            self.on_start()

    def wait(self, timeout_ms: int) -> State:
        self.log.append("wait")
        if self.on_wait:
            self.on_wait()
        if self.waited == State.ERT_CMD_STATE_COMPLETED:
            self.stopped = True
        return self.waited

    def state(self) -> State:
        self.log.append("state")
        if self.on_poll:
            self.on_poll()
        if self.stopped:
            return self.final
        if self.polls is not None:
            if self.polls == 0:
                self.stopped = True
                return self.final
            self.polls -= 1
        return State.ERT_CMD_STATE_RUNNING


def sigint() -> None:
    os.kill(os.getpid(), signal.SIGINT)


class DispatchTest(unittest.TestCase):
    def test_completed(self) -> None:
        run = FakeRun()
        self.assertGreaterEqual(hw.dispatch(run, State, 100, "a"), 0.0)
        self.assertEqual(run.log, ["start", "wait"])

    def test_timeout_raises_once_the_run_stopped(self) -> None:
        run = FakeRun(waited=State.ERT_CMD_STATE_TIMEOUT, polls=3)
        with self.assertRaisesRegex(RuntimeError, r"a ended in state .*TIMEOUT.*the run has stopped"):
            hw.dispatch(run, State, 1, "a")
        self.assertTrue(run.stopped)

    def test_polling_errors_are_retried(self) -> None:
        errors = [RuntimeError("busy")] * 3

        def flaky():
            if errors:
                raise errors.pop()

        run = FakeRun(waited=State.ERT_CMD_STATE_TIMEOUT, polls=1, on_poll=flaky)
        with self.assertRaisesRegex(RuntimeError, "the run has stopped"):
            hw.dispatch(run, State, 1, "a")
        self.assertTrue(run.stopped)

    def test_keyboard_interrupt_from_the_wait_quiesces(self) -> None:
        def interrupt():
            raise KeyboardInterrupt

        run = FakeRun(waited=State.ERT_CMD_STATE_TIMEOUT, polls=2, on_wait=interrupt)
        with self.assertRaises(KeyboardInterrupt):
            hw.dispatch(run, State, 1, "a")
        self.assertTrue(run.stopped, "the KeyboardInterrupt surfaced before the run stopped")

    def test_sigint_right_after_start_quiesces(self) -> None:
        """Ctrl-C between start() and the wait (where a try around the wait alone misses it)."""
        run = FakeRun(waited=State.ERT_CMD_STATE_TIMEOUT, polls=2, on_start=sigint)
        with self.assertRaises(KeyboardInterrupt):
            hw.dispatch(run, State, 1, "a")
        self.assertTrue(run.stopped, "the KeyboardInterrupt surfaced before the run stopped")
        self.assertIn("state", run.log, "the run was not quiesced")

    def test_sigint_during_timeout_handling_quiesces(self) -> None:
        """Ctrl-C while the timed-out run is being quiesced (the timing and state handling after the wait)."""
        run = FakeRun(waited=State.ERT_CMD_STATE_TIMEOUT, polls=3, on_poll=lambda: sigint() if run.polls == 2 else 0)
        with self.assertRaises(KeyboardInterrupt):
            hw.dispatch(run, State, 1, "a")
        self.assertTrue(run.stopped, "the KeyboardInterrupt surfaced before the run stopped")

    def test_sigint_during_a_completed_wait_is_delivered_after(self) -> None:
        run = FakeRun(on_wait=sigint)
        with self.assertRaises(KeyboardInterrupt):
            hw.dispatch(run, State, 100, "a")
        self.assertTrue(run.stopped)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler, "the handler is restored")

    def test_a_start_that_raises_needs_no_quiesce(self) -> None:
        def fail():
            raise RuntimeError("no hardware context")

        run = FakeRun(on_start=fail)
        with self.assertRaisesRegex(RuntimeError, "no hardware context"):
            hw.dispatch(run, State, 100, "a")
        self.assertEqual(run.log, ["start"])

    # A run that never stops: the process must end at once (os._exit), with no finalizer (atexit, __del__, which
    # would destroy XRT objects) running, a KeyboardInterrupt meanwhile included.
    NEVER_STOPS = f"""
import atexit, os, signal, sys
sys.path.insert(0, {str(HERE)!r})
import hw
from test_dispatch import FakeRun, State

class Context:
    def __del__(self):
        print("FINALIZED: context destroyed", flush=True)

atexit.register(lambda: print("FINALIZED: atexit", flush=True))
ctx = Context()
hook = {{"on_wait": "on_wait", "on_poll": "on_poll"}}.get(sys.argv[1])
run = FakeRun(waited=State.ERT_CMD_STATE_TIMEOUT, polls=None,
              **({{hook: lambda: os.kill(os.getpid(), signal.SIGINT)}} if hook else {{}}))
try:
    hw.dispatch(run, State, 1, "backbone_a", settle_s=0.3)
except BaseException as e:
    print(f"RAISED: {{e!r}}", flush=True)
print("RETURNED", flush=True)
"""

    def never_stops(self, interrupt: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", self.NEVER_STOPS, interrupt], capture_output=True, text=True,
                              timeout=30)

    def test_a_run_that_never_stops_ends_the_process(self) -> None:
        for interrupt in ("none", "on_wait", "on_poll"):
            with self.subTest(interrupt=interrupt):
                r = self.never_stops(interrupt)
                self.assertEqual(r.returncode, hw.EXIT_RUN_NOT_STOPPED, r.stdout + r.stderr)
                self.assertIn("backbone_a: the run did not stop within 0.3 s", r.stderr)
                self.assertNotIn("FINALIZED", r.stdout)
                self.assertNotIn("RAISED", r.stdout)
                self.assertNotIn("RETURNED", r.stdout)


if __name__ == "__main__":
    unittest.main()
