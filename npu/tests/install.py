"""Pins a version of the ClearVideo NPU install for a test that loads from it, as cv-npu's Npu::open does, so that
`build-npu.sh --gc` never deletes it under the process.

The install is the symlink ~/.local/lib/clearvideo/npu ($CLEARVIDEO_NPU_DIR moves it, as for build-npu.sh) to a
version directory npu-<id> beside it. build-npu.sh publishes, activates and garbage-collects versions holding the
install lock .npu.lock (beside the symlink) exclusively. pin() holds it shared only while it resolves the path and
takes the version's lease: a shared flock on <version>/.lease, held (its descriptor never closed) for the life of the
process. --gc deletes a version only while it holds that lease exclusively.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path

LEASE = ".lease"
ATTEMPTS = 3   # resolves when the version resolved to vanished before its lease

_pinned: dict[Path, Path] = {}


def install_link() -> Path:
    return Path(os.path.abspath(os.environ.get("CLEARVIDEO_NPU_DIR") or Path.home() / ".local/lib/clearvideo/npu"))


def pin(d: Path) -> Path:
    """The canonical directory of `d` (the install symlink, a version directory, or any other directory), with the
    version's lease held for the life of the process when it is a version of the install (a directory npu-* beside
    the symlink, which --gc may delete). Load from the returned path only: the symlink may move on meanwhile. The
    same `d` is pinned once per process."""
    key = Path(os.path.abspath(d))
    if key in _pinned:
        return _pinned[key]
    link = install_link()
    if not link.parent.is_dir():   # no install: nothing --gc could delete
        return _pinned.setdefault(key, key.resolve(strict=True))
    lock = os.open(link.parent / f".{link.name}.lock", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
    try:
        fcntl.flock(lock, fcntl.LOCK_SH)
        parent = link.parent.resolve()
        for _ in range(ATTEMPTS):
            real = key.resolve(strict=True)
            if real.parent != parent or not real.name.startswith(f"{link.name}-"):
                break   # not a version of the install
            try:
                lease = os.open(real / LEASE, os.O_RDONLY)
            except FileNotFoundError:
                if real.exists():
                    raise RuntimeError(f"{real} has no {LEASE} (built before leases); rerun ./build-npu.sh") from None
                continue   # deleted between the resolve and the lease
            fcntl.flock(lease, fcntl.LOCK_SH)
            if os.fstat(lease).st_nlink == 0:   # deleted (with its directory) before the lease was taken
                os.close(lease)
                continue
            break   # the lease stays held: its descriptor is never closed
        else:
            raise RuntimeError(f"{d} kept changing while it was pinned")
    finally:
        os.close(lock)
    _pinned[key] = _pinned[real] = real
    return real
