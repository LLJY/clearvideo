#!/usr/bin/env python3
"""The NPU install's versions, leases and garbage collection (build-npu.sh, npu/tests/install.py), in a temporary
install with a fake toolchain (no NPU, no compiler, no IRON): the real build-npu.sh publishes, activates and collects.

    ~/.cache/clearvideo/venv/bin/python npu/tests/test_install.py [-v]

$BUILD_NPU runs another build-npu.sh (default: the repository's); it needs npu/host/cv_video_npu.h beside it.
"""
from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import install  # noqa: E402

SCRIPT = Path(os.environ.get("BUILD_NPU") or HERE.parent.parent / "build-npu.sh")

# npu/design.py --export DIR, as the IRON environment's python (a function the sourced iron_env.sh defines).
IRON_ENV = r"""
python() {
    local out="$3" e
    printf 'xclbin %s' "$FAKE_SEED" > "$out/clearvideo.xclbin"
    for e in backbone_a backbone_b yunet; do printf '%s %s' "$e" "$FAKE_SEED" > "$out/$e.insts"; done
    printf 'weights' > "$out/backbone.weights"
    : > "$out/cvv_layout.h"
}
"""
EXPORT_HEADS = '#!/bin/sh\nprintf heads > "$3/svdlut_heads.bin"\n'   # npu/export_heads.py --out DIR
GXX = '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && { echo shim > "$2"; exit 0; }; shift; done; exit 1\n'

# A process that pins argv[1] through install.pin, says so, and holds the lease until its stdin closes.
PIN_HOLDER = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(HERE)!r})
import install
print(install.pin(Path(sys.argv[1])), flush=True)
sys.stdin.read()
"""


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class InstallTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cv-install-test."))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        home, cv = self.tmp / "home", self.tmp / "clearvoice"
        executable(cv / "iron_env.sh", IRON_ENV)
        executable(cv / "ironenv/bin/python", "#!/bin/sh\nexit 1\n")
        build = cv / "xdna-driver/build-user"
        for lib in ("xrt/src/runtime_src/core/common/libxrt_coreutil.so.2",
                    "xrt/src/runtime_src/core/pcie/linux/libxrt_core.so.2", "src/shim/libxrt_driver_xdna.so.2"):
            executable(build / lib, "")
        executable(self.tmp / "venv/python", EXPORT_HEADS)
        executable(self.tmp / "bin/g++", GXX)
        self.link = home / ".local/lib/clearvideo/npu"
        self.env = dict(os.environ, HOME=str(home), CLEARVOICE_NPU_CACHE=str(cv), CLEARVIDEO_NPU_DIR=str(self.link),
                        CLEARVIDEO_PYTHON=str(self.tmp / "venv/python"),
                        PATH=f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}")
        self.holders: list[subprocess.Popen] = []
        self.addCleanup(self.release_all)
        # install.pin reads the install's location from the environment, as build-npu.sh does
        old = os.environ.get("CLEARVIDEO_NPU_DIR")
        os.environ["CLEARVIDEO_NPU_DIR"] = str(self.link)
        self.addCleanup(lambda: os.environ.pop("CLEARVIDEO_NPU_DIR") if old is None
                        else os.environ.__setitem__("CLEARVIDEO_NPU_DIR", old))

    def script(self, *args: str, seed: str = "1", timeout: float = 60) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(SCRIPT), *args], env=dict(self.env, FAKE_SEED=seed), capture_output=True,
                              text=True, timeout=timeout)

    def publish(self, *args: str, seed: str = "1") -> Path:
        """Builds seed's version (install, or --stage) and returns its directory."""
        r = self.script(*args, seed=seed)
        self.assertEqual(r.returncode, 0, r.stderr)
        line = next(s for s in r.stdout.splitlines() if s.startswith(("Published ", "Already published: ")))
        return Path(line.split()[-3 if line.startswith("Published ") else -1])

    def gc(self) -> str:
        r = self.script("--gc")
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def current(self) -> Path:
        return self.link.resolve(strict=True)

    def pin_in_process(self, d: Path) -> Path:
        """Pins d in another process (install.pin), held until release_all."""
        p = subprocess.Popen([sys.executable, "-c", PIN_HOLDER, str(d)], env=self.env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.holders.append(p)
        line = p.stdout.readline()
        self.assertTrue(line, p.stderr.read() if p.poll() is not None else "no output")
        return Path(line.strip())

    def flock_in_process(self, path: Path, how: str = "-s") -> subprocess.Popen:
        """Holds a flock on path (as the engine holds its lease: Npu::open) in another process until released."""
        p = subprocess.Popen(["flock", how, str(path), "sh", "-c", "echo held; exec cat"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
        self.holders.append(p)
        self.assertEqual(p.stdout.readline(), "held\n")
        return p

    def release(self, p: subprocess.Popen) -> str:
        """Ends a holder (closes its stdin); the rest of its output."""
        self.holders.remove(p)
        return p.communicate(timeout=10)[0]

    def release_all(self) -> None:
        for p in list(self.holders):
            self.release(p)

    # --- earlier cases: publish, activate, GC with engine leases ---------------------------------------------------

    def test_publish_activate_and_rebuild(self) -> None:
        v1 = self.publish(seed="1")
        self.assertEqual(self.current(), v1)
        for f in (".lease", ".complete", "libcv_video_npu.so", "clearvideo.xclbin", "svdlut_heads.bin", "lib"):
            self.assertTrue((v1 / f).exists(), f)
        self.assertEqual((v1 / ".complete").read_text().strip(), v1.name)
        self.assertEqual(self.publish(seed="1"), v1, "an unchanged rebuild maps onto the published version")
        v2 = self.publish("--stage", seed="2")
        self.assertNotEqual(v2, v1)
        self.assertEqual(self.current(), v1, "--stage does not switch the symlink")
        self.assertEqual(self.script("--activate", v2.name).returncode, 0)
        self.assertEqual(self.current(), v2)
        (v1 / ".complete").unlink()
        r = self.script("--activate", v1.name)
        self.assertNotEqual(r.returncode, 0, "--activate refuses an incomplete version")
        self.assertIn("is not a complete version directory", r.stderr)
        self.assertEqual(self.current(), v2)

    def test_gc_keeps_current_leased_and_unleasable_versions(self) -> None:
        v1, v2, v3, v4 = (self.publish(seed=s) for s in "1234")
        self.assertEqual(self.current(), v4)
        self.flock_in_process(v2 / ".lease")   # an engine on v2
        (v3 / ".lease").unlink()               # built before leases
        out = self.gc()
        self.assertIn(f"removed {v1}", out)
        self.assertIn(f"keep {v2} (leased by a running engine or test)", out)
        self.assertIn(f"keep {v3} (no .lease", out)
        self.assertIn(f"keep {v4} (current)", out)
        self.assertEqual([v.exists() for v in (v1, v2, v3, v4)], [False, True, True, True])
        self.release_all()
        self.assertIn(f"removed {v2}", self.gc())

    def test_gc_waits_for_a_pin_holding_the_install_lock(self) -> None:
        v1 = self.publish(seed="1")
        self.publish(seed="2")
        self.flock_in_process(self.link.parent / ".npu.lock")   # a pin resolving, between lock and lease
        p = subprocess.Popen(["bash", str(SCRIPT), "--gc"], env=self.env, stdout=subprocess.PIPE, text=True)
        time.sleep(0.5)
        self.assertIsNone(p.poll(), "--gc must wait for the install lock")
        self.assertTrue(v1.exists())
        self.release_all()
        out, _ = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0)
        self.assertIn(f"removed {v1}", out)

    # --- CR2N1: Python loaders pin their version ------------------------------------------------------------------

    def test_python_pin_blocks_gc_of_a_non_current_version(self) -> None:
        v1 = self.publish(seed="1")
        self.assertEqual(self.pin_in_process(self.link), v1, "pin resolves the symlink to its canonical version")
        v2 = self.publish(seed="2")   # v1 is no longer current, and the holder maps nothing from it
        out = self.gc()
        self.assertIn(f"keep {v1} (leased by a running engine or test)", out)
        self.assertIn(f"keep {v2} (current)", out)
        self.assertTrue((v1 / "libcv_video_npu.so").exists())
        self.release_all()
        self.assertIn(f"removed {v1}", self.gc())

    def test_unpinned_use_does_not_block_gc(self) -> None:
        """The control: a process that only resolved the path (the loaders before the pin) loses the version."""
        v1 = self.publish(seed="1")
        resolved = self.current()
        self.publish(seed="2")
        self.assertIn(f"removed {v1}", self.gc())
        self.assertFalse(resolved.exists())

    def test_pin_waits_for_an_activation_holding_the_install_lock(self) -> None:
        v1 = self.publish(seed="1")
        v2 = self.publish("--stage", seed="2")
        lock = self.flock_in_process(self.link.parent / ".npu.lock", "-x")   # an activation in progress
        p = subprocess.Popen([sys.executable, "-c", PIN_HOLDER, str(self.link)], env=self.env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
        self.holders.append(p)
        time.sleep(0.5)
        self.assertIsNone(p.poll())
        tmp = self.link.with_name("npu.link")
        tmp.symlink_to(v2.name)
        os.replace(tmp, self.link)   # the activation switches the symlink, then releases the lock
        self.release(lock)
        self.assertEqual(Path(p.stdout.readline().strip()), v2, "the pin resolves only after the activation")
        self.assertTrue(v1.exists())

    def test_pin_resolves_again_when_the_version_vanishes_before_its_lease(self) -> None:
        v1 = self.publish(seed="1")
        v2 = self.publish("--stage", seed="2")
        resolve, calls = Path.resolve, []

        def racing_resolve(path: Path, strict: bool = False) -> Path:
            real = resolve(path, strict=strict)
            if path == self.link and not calls:   # deleted and re-pointed right after this resolve
                calls.append(real)
                shutil.rmtree(v1)
                tmp = self.link.with_name("npu.link")
                tmp.symlink_to(v2.name)
                os.replace(tmp, self.link)
            return real

        Path.resolve = racing_resolve
        try:
            got = install.pin(self.link)
        finally:
            Path.resolve = resolve
        self.assertEqual(calls, [v1])
        self.assertEqual(got, v2)
        lease = os.open(v2 / ".lease", os.O_RDONLY)
        try:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(lease)

    def test_pin_refuses_a_version_without_a_lease(self) -> None:
        v1 = self.publish(seed="1")
        (v1 / ".lease").unlink()
        with self.assertRaisesRegex(RuntimeError, "has no .lease"):
            install.pin(v1)

    # --- CR2N2: publish repair respects leases ---------------------------------------------------------------------

    def test_publish_refuses_to_relocate_a_leased_incomplete_version(self) -> None:
        v1 = self.publish(seed="1")
        (v1 / ".complete").unlink()
        self.assertEqual(self.pin_in_process(v1), v1)
        r = self.script(seed="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("a running engine or test leases it", r.stderr)
        self.assertTrue((v1 / "libcv_video_npu.so").exists())
        self.assertFalse((v1 / ".complete").exists(), "left as it was")
        self.assertEqual(list(v1.parent.glob("npu-*.broken.*")), [])
        self.assertEqual(list(v1.parent.glob(".npu-stage.*")), [], "the stage is cleaned up")

    def test_publish_relocates_an_unleased_incomplete_version(self) -> None:
        v1 = self.publish(seed="1")
        (v1 / ".complete").unlink()
        r = self.script(seed="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("was incomplete or altered; moved it to", r.stderr)
        aside = list(v1.parent.glob(f"{v1.name}.broken.*"))
        self.assertEqual(len(aside), 1)
        self.assertFalse((aside[0] / ".complete").exists())
        self.assertEqual((v1 / ".complete").read_text().strip(), v1.name, "republished complete")
        self.assertEqual(self.current(), v1)

    def test_publish_refuses_to_relocate_a_version_without_a_lease(self) -> None:
        v1 = self.publish(seed="1")
        (v1 / ".lease").unlink()
        r = self.script(seed="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("has no .lease", r.stderr)
        self.assertTrue((v1 / "libcv_video_npu.so").exists())
        self.assertEqual(list(v1.parent.glob("npu-*.broken.*")), [])


if __name__ == "__main__":
    unittest.main()
