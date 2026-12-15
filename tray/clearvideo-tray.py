#!/usr/bin/python3
"""ClearVideo tray: status, on/off, the live look tunables and the background of the ClearVideo engine.

The tray owns $XDG_CONFIG_HOME/clearvideo/look.toml (five steps from -2 to 2 per tunable, plus the background: off,
blur or image, its blur strength, the edge around the person, its picture, the segmentation rate and its timing,
plus reactions and their detection rate).
A change is written atomically and the engine's main process gets SIGHUP (`systemctl --user kill`), so the new look
applies without a restart. The status comes from the unit's state (systemd's D-Bus signals) plus the engine's files in
$XDG_RUNTIME_DIR/clearvideo/ (`state`, `background` and `reactions`), through an inotify directory monitor.
Nothing polls: everything is read once at start and then updated
only by events. Unless the unit is active and its engine has written `background`, the tray offers only Off for the
background, so it never writes background keys an older engine would reject.

Background pictures are converted to the engine's .cvbg by cvbg.py (beside this script), in its own process group.

Try it against another unit: python3 tray/clearvideo-tray.py --unit clearvideo-try
"""

import argparse
import fcntl
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gtk, GLib, Gio, GdkPixbuf

try:
    gi.require_version("AyatanaAppIndicator3", "0.1")
    from gi.repository import AyatanaAppIndicator3 as AppIndicator

    HAS_APPINDICATOR = True
except (ValueError, ImportError):
    try:
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3 as AppIndicator

        HAS_APPINDICATOR = True
    except (ValueError, ImportError):
        HAS_APPINDICATOR = False

# cvbg.py: beside this script in a checkout; packages put it in /usr/lib/clearvideo, and a user install in
# ~/.local/lib/clearvideo (no modules in bin).
_HERE = Path(__file__).resolve().parent
_CANDS = (_HERE, Path("/usr/lib/clearvideo"), _HERE.parent / "lib/clearvideo")
sys.path.insert(0, str(next((p for p in _CANDS if (p / "cvbg.py").is_file()), _CANDS[1])))
import cvbg  # noqa: E402


# ── Constants ─────────────────────────────────────────────────────────────────

APP_ID = "clearvideo"
APP_NAME = "ClearVideo"
DEFAULT_UNIT = "clearvideo.service"

STEP_MIN, STEP_MAX = -2, 2
ACTION_TIMEOUT = 15  # enable/disable --now start or stop the engine
QUERY_TIMEOUT = 1.5  # `systemctl is-active` before a SIGHUP; anything slower is a hang
CONVERT_TIMEOUT = cvbg.DECODER_TIMEOUT + 60  # the decoders' deadline, then reading, scaling and writing the picture
DBUS_TIMEOUT_MS = 5000

SYSTEMD = "org.freedesktop.systemd1"  # the user manager, on the session bus
SYSTEMD_PATH = "/org/freedesktop/systemd1"
MANAGER_IFACE = "org.freedesktop.systemd1.Manager"
ALREADY_SUBSCRIBED = "org.freedesktop.systemd1.AlreadySubscribed"
UNIT_IFACE = "org.freedesktop.systemd1.Unit"
PROPS_IFACE = "org.freedesktop.DBus.Properties"

LOOK_HEADER = "# Written by clearvideo-tray. Each value is a step from -2 to 2; 0 is the tuned default.\n"
BACKGROUND_HEADER = (
    "# Background: off, blur or image; blur and edge are steps; segmentation full (30 fps) or light (15 fps);\n"
    "# segmentation_timing previous (low latency) or current (exact).\n"
)

# (look.toml key, submenu title, labels for steps -2..2)
CONTROLS = (
    ("room", "Room brightness", ("Much darker", "Darker", "Default", "Brighter", "No darkening")),
    ("face", "Face brightness", ("Dimmer", "Slightly dimmer", "Default", "Brighter", "Much brighter")),
    ("color", "Colour", ("Camera colour", "Subtle", "Default", "Rich", "Vivid")),
    ("warmth", "Warmth", ("Much cooler", "Cooler", "Default", "Warmer", "Much warmer")),
    ("sharpness", "Sharpness", ("Off", "Soft", "Default", "Crisp", "Maximum")),
    ("denoise", "Noise reduction", ("Minimum", "Less", "Default", "More", "Maximum")),
)

# The background (look.toml keys background, blur, background_image, segmentation).
BACKGROUND_MODES = (("off", "Off"), ("blur", "Blur"), ("image", "Image"))
BLUR_LABELS = ("Lightest", "Light", "Default", "Strong", "Strongest")  # blur = -2..2
EDGE_LABELS = ("Tighter", "Tight", "Default", "Soft", "Softer")  # edge = -2..2: the person's edge in Blur and Image
SEGMENTATION = (("full", "Full (30 fps)"), ("light", "Light (15 fps, less power)"))
TIMINGS = (
    ("previous", "Low latency (previous frame, motion-matched)"),
    ("current", "Exact (current frame, about 10 ms more latency)"),
)
BACKGROUND_KEYS = ("background", "blur", "edge", "background_image", "segmentation", "segmentation_timing")
REACTIONS_MODES = (("off", "Off"), ("on", "On"))
REACTIONS_RATES = ((5, "5 Hz (less power)"), (10, "10 Hz"), (15, "15 Hz (most responsive)"))
REACTIONS_KEYS = ("reactions", "reactions_rate")
CHOICES = {
    "background": tuple(v for v, _ in BACKGROUND_MODES),
    "reactions": tuple(v for v, _ in REACTIONS_MODES),
    "segmentation": tuple(v for v, _ in SEGMENTATION),
    "segmentation_timing": tuple(v for v, _ in TIMINGS),
}
RECENT_LABEL_MAX = 40

# First installed name wins; the last is the fallback when none is in the theme.
ICON_CANDIDATES = {
    "streaming": ("camera-video", "camera-video-symbolic", "camera-web"),
    "idle": ("camera-web", "camera-web-symbolic", "camera-video"),
    "stopped": ("camera-off", "camera-disabled-symbolic", "camera-web-symbolic"),
    "error": ("dialog-error", "dialog-error-symbolic", "dialog-warning-symbolic"),
}

log = logging.getLogger("clearvideo-tray")


# ── Look file ─────────────────────────────────────────────────────────────────


class Look(NamedTuple):
    room: int = 0
    face: int = 0
    color: int = 0
    sharpness: int = 0
    warmth: int = 0
    denoise: int = 0
    background: str = "off"
    blur: int = 0
    edge: int = 0
    background_image: str = ""  # an absolute path to a .cvbg, or empty
    segmentation: str = "full"
    segmentation_timing: str = "previous"  # "current": the mask of this frame, waited for
    reactions: str = "off"
    reactions_rate: int = 10


DEFAULT_LOOK = Look()


def _xdg_dir(var: str, home_relative: str) -> Path:
    """`$var` if set and not empty, else `~/<home_relative>` (the engine resolves its paths the same way)."""
    return Path(os.environ.get(var) or Path.home() / home_relative)


def look_path() -> Path:
    return _xdg_dir("XDG_CONFIG_HOME", ".config") / APP_ID / "look.toml"


def runtime_dir() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")


def state_path() -> Path:
    return runtime_dir() / APP_ID / "state"


def background_status_path() -> Path:
    return runtime_dir() / APP_ID / "background"


def reactions_status_path() -> Path:
    return runtime_dir() / APP_ID / "reactions"


def parse_look(text: str) -> Look:
    """The contract's rules: a missing key is its default; an unknown key, or a value of the wrong type or outside
    its range or set, is invalid. Steps are integers from -2 to 2, background_image an absolute path or empty."""
    table = tomllib.loads(text)
    unknown = sorted(set(table) - set(Look._fields))
    if unknown:
        raise ValueError(f"unknown key {unknown[0]!r}")
    for key, value in table.items():
        if key in CHOICES:
            if type(value) is not str or value not in CHOICES[key]:
                raise ValueError(f"{key} must be one of {', '.join(CHOICES[key])}, got {value!r}")
        elif key == "reactions_rate":
            if type(value) is not int or value not in (5, 10, 15):
                raise ValueError(f"reactions_rate must be 5, 10 or 15, got {value!r}")
        elif key == "background_image":
            if type(value) is not str or value and not value.startswith("/"):
                raise ValueError(f"background_image must be an absolute path or empty, got {value!r}")
        elif type(value) is not int or not STEP_MIN <= value <= STEP_MAX:
            raise ValueError(f"{key} must be an integer from {STEP_MIN} to {STEP_MAX}, got {value!r}")
    return Look(**table)


def load_look(path: Path) -> Look:
    """The saved look; the defaults when the file is missing or invalid (nothing is written either way)."""
    try:
        return parse_look(path.read_text(encoding="utf-8-sig"))  # the engine accepts a BOM, so does the tray
    except FileNotFoundError:
        return DEFAULT_LOOK
    except (OSError, ValueError) as e:  # tomllib.TOMLDecodeError and UnicodeDecodeError are ValueErrors
        log.warning("ignoring %s: %s", path, e)
        return DEFAULT_LOOK


def _toml(value) -> str:
    """An int, or a string as a TOML basic string."""
    if isinstance(value, int):
        return str(value)
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return '"' + re.sub(r"[\x00-\x1f\x7f]", lambda m: f"\\u{ord(m.group()):04x}", escaped) + '"'


def format_look(look: Look) -> str:
    """The six tunables, background keys when used, and only non-default reaction keys; older engines need no
    new keys until those features are used."""
    keys = [k for k in Look._fields if k not in BACKGROUND_KEYS + REACTIONS_KEYS]
    text = LOOK_HEADER + "".join(f"{key} = {_toml(getattr(look, key))}\n" for key in keys)
    if any(getattr(look, k) != getattr(DEFAULT_LOOK, k) for k in BACKGROUND_KEYS):
        text += BACKGROUND_HEADER + "".join(f"{key} = {_toml(getattr(look, key))}\n" for key in BACKGROUND_KEYS)
    text += "".join(
        f"{key} = {_toml(getattr(look, key))}\n" for key in REACTIONS_KEYS
        if getattr(look, key) != getattr(DEFAULT_LOOK, key)
    )
    return text


def write_look(path: Path, look: Look) -> None:
    """Atomic replace (cvbg.write_atomic): trays of several units may write at once; a failure leaves the old file."""
    cvbg.write_atomic(path, (format_look(look).encode("utf-8"),))


def choose_mode(look: Look, mode: str) -> Look | None:
    """The look with background `mode`; None for "image" while the look has no usable picture (the tray then asks
    for one first)."""
    if mode == "image" and not (look.background_image and cvbg.is_background(Path(look.background_image))):
        return None
    return look._replace(background=mode)


def keep_background(current: Look, look: Look) -> Look:
    """`look` with the background of `current`, except that Off may always be chosen: what the tray writes while the
    engine cannot blur or replace the background, or while no engine says it can. An older engine rejects the whole
    look.toml for one background key it does not know, and one without segmentation has no use for a new one."""
    kept = look._replace(**{key: getattr(current, key) for key in BACKGROUND_KEYS})
    return kept._replace(background="off") if look.background == "off" else kept


def keep_reactions(current: Look, look: Look) -> Look:
    """Keep unavailable reaction settings unchanged, except that Off is always allowed."""
    kept = look._replace(**{key: getattr(current, key) for key in REACTIONS_KEYS})
    return kept._replace(reactions="off") if look.reactions == "off" else kept


# ── systemd: actions (systemctl, on the action thread) ────────────────────────


def systemctl(*args: str) -> list[str]:
    return ["systemctl", "--user", *args]


def signal_command(unit: str) -> list[str]:
    """SIGHUP to the unit's main process only; works for units without ExecReload=."""
    return systemctl("kill", "--kill-whom=main", "--signal=SIGHUP", unit)


def _one_line(text: str, limit: int = 80) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _run(cmd: list[str], run, timeout: float) -> tuple[bool, str]:
    """(succeeded, first line of stderr) of a command; a missing binary or a hang is a failure, not an exception."""
    try:
        r = run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, _one_line(str(e))
    return r.returncode == 0, _one_line(r.stderr or r.stdout)


def set_enabled(unit: str, enabled: bool, run=subprocess.run) -> str | None:
    """`enable --now` / `disable --now`; an error message, or None on success."""
    ok, err = _run(systemctl("enable" if enabled else "disable", "--now", unit), run, ACTION_TIMEOUT)
    return None if ok else err or "systemctl failed"


# `systemctl is-active` prints the state and exits 0 for active, 3 for every other state.
NOT_ACTIVE_EXIT = 3
NOT_ACTIVE_STATES = frozenset(("inactive", "failed", "activating", "deactivating"))


def query_active(unit: str, run=subprocess.run) -> tuple[bool | None, str]:
    """(True, "") if the unit is active, (False, "") if it is stopped, failed or still starting (`activating`), and
    (None, why) if the question itself failed: a hang, a missing systemctl, no bus. Only the first two may be acted
    on; a failed query says nothing about the unit."""
    try:
        r = run(systemctl("is-active", unit), capture_output=True, text=True, timeout=QUERY_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"`systemctl is-active` timed out after {QUERY_TIMEOUT:g} s"
    except OSError as e:
        return None, f"cannot run systemctl: {e.strerror or e}"
    if r.returncode == 0:
        return True, ""
    if r.returncode == NOT_ACTIVE_EXIT or _one_line(r.stdout) in NOT_ACTIVE_STATES:
        return False, ""
    return None, _one_line(r.stderr or r.stdout) or f"`systemctl is-active` exited {r.returncode}"


def reload_engine(unit: str, run=subprocess.run) -> str | None:
    """SIGHUP to the engine, so it re-reads look.toml. An error message, or None on success."""
    ok, err = _run(signal_command(unit), run, ACTION_TIMEOUT)
    return None if ok else f"reload failed: {err}" if err else "reload failed"


def apply_look(path: Path, look: Look, unit: str, run=subprocess.run) -> str | None:
    """Write look.toml, then SIGHUP the engine if the unit is active. A unit that is not (stopped, or still starting)
    gets no signal: a stopped engine reads the file as it starts, and the tray reloads a starting one once it is
    active (`ClearVideoTray._render`), since it may have read the file before this write.

    An error message, or None on success."""
    try:
        write_look(path, look)
    except OSError as e:
        return f"cannot write {path.name}: {e.strerror or e}"
    active, why = query_active(unit, run)
    if active is None:
        return f"look saved but not applied: {why}"
    if not active:
        return None
    return reload_engine(unit, run)


# ── Background pictures (converted on the converter thread, by cvbg.py in its own process) ─────────────────────


def convert_command(src: Path) -> list[str]:
    return [sys.executable, str(Path(cvbg.__file__).resolve()), str(src)]


def run_converter(cmd: list[str], timeout: float, env: dict[str, str]) -> subprocess.CompletedProcess:
    """subprocess.run for the converter, in a session of its own. On a timeout its whole process group is killed (the
    converter and the decoder it waits for), the temp files it was writing among the backgrounds are removed, and
    TimeoutExpired is raised."""
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True
    ) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)  # not reaped yet, so the group ID is still the converter's
            proc.communicate()
            cvbg.remove_temps(cvbg.backgrounds_dir(), proc.pid)
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def convert_image(src: Path, run=run_converter) -> tuple[Path | None, str | None]:
    """(the .cvbg of the picture at `src`, None), or (None, an error message for the user). A decoder's memory,
    crash or hang stays in the converter's process group, and its temp files in a directory of this call (the
    converter's TMPDIR), removed whatever happened."""
    with tempfile.TemporaryDirectory(prefix="clearvideo-convert.") as tmp:
        try:
            r = run(convert_command(src), timeout=CONVERT_TIMEOUT, env={**os.environ, "TMPDIR": tmp})
        except subprocess.TimeoutExpired:
            return None, f"{src.name}: converting took longer than {CONVERT_TIMEOUT} s"
        except OSError as e:
            return None, f"cannot run the picture converter: {e.strerror or e}"
    if r.returncode == 0:
        return Path(r.stdout.strip()), None
    if r.returncode < 0:
        return None, f"{src.name}: the picture converter crashed (signal {-r.returncode})"
    lines = [ln.strip() for ln in r.stderr.splitlines() if ln.strip()]  # warnings first, the error last
    return None, lines[-1] if lines else f"{src.name}: the picture converter failed (exit {r.returncode})"


def touch_background(path: Path) -> str | None:
    """Mark a recent background as used, so it moves to the top of the list. An error message, or None."""
    try:
        cvbg.touch(path)
    except OSError as e:
        return f"cannot use {path.name}: {e.strerror or e}"
    return None


# ── systemd: events (D-Bus signals, mapped here without D-Bus) ────────────────

# "transient": a unit made by systemd-run (the test unit) lives exactly as long as it runs.
ENABLED_FILE_STATES = ("enabled", "enabled-runtime", "transient")

UNIT_SUFFIXES = (".service", ".socket", ".target", ".device", ".mount", ".automount", ".swap", ".timer", ".path")
UNIT_SUFFIXES += (".slice", ".scope")


def full_unit_name(unit: str) -> str:
    """systemctl appends .service to a bare name; D-Bus does not, and rejects it."""
    return unit if unit.endswith(UNIT_SUFFIXES) else unit + ".service"


def glob_literal(name: str) -> str:
    """`name` as a glob that matches only itself (ListUnitsByPatterns takes globs)."""
    return re.sub(r"([*?\[])", r"[\1]", name)


def is_enabled(file_state: str | None) -> bool:
    return file_state in ENABLED_FILE_STATES


class UnitEvent(NamedTuple):
    kind: str  # "attach": watch this object path; "detach": the unit is unloaded; "files": unit files changed
    path: str | None = None


def manager_event(member: str, args: tuple, unit_name: str, current_path: str | None) -> UnitEvent | None:
    """What a Manager signal means for our unit. UnitNew/UnitRemoved are sent for every unit on the system.

    A transient unit unloads when it stops and comes back as a new object, so a UnitRemoved for an object we no
    longer watch (the old one, arriving after the new UnitNew) is ignored."""
    if member == "UnitFilesChanged":
        return UnitEvent("files")
    if member == "UnitNew" and args[0] == unit_name:
        return UnitEvent("attach", args[1])
    if member == "UnitRemoved" and args[0] == unit_name and args[1] == current_path:
        return UnitEvent("detach")
    return None


def merge_properties(active, file_state, changed: dict, invalidated) -> tuple[str | None, str | None, bool]:
    """Apply a PropertiesChanged of the Unit interface; the last item says a value must be read again."""
    reread = "ActiveState" in invalidated or "UnitFileState" in invalidated
    return changed.get("ActiveState", active), changed.get("UnitFileState", file_state), reread


# ── Status ────────────────────────────────────────────────────────────────────


class Status(NamedTuple):
    kind: str  # key of ICON_CANDIDATES
    text: str


def read_engine_state(path: Path) -> str | None:
    """The one line of an engine file (`state`, `background` or `reactions`); None if
    missing."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


# Gio.FileMonitorEvent nicks that can mean "the state file changed": the engine writes state.tmp and renames it over
# state (created / moved-in / renamed, depending on the backend), may rewrite in place (changed, changes-done-hint)
# and removes it on a clean exit (deleted, moved-out).
STATE_FILE_EVENTS = frozenset(
    ("changed", "changes-done-hint", "created", "deleted", "moved", "renamed", "moved-in", "moved-out")
)


def state_event_affects(event: str, name: str | None, other_name: str | None = None, wanted: str = "state") -> bool:
    """Is this directory event about the state file? `other_name` is the target of a rename."""
    return event in STATE_FILE_EVENTS and wanted in (name, other_name)


def compute_status(active: str, engine_state: str | None) -> Status:
    if active in ("active", "reloading"):
        if engine_state == "streaming":
            return Status("streaming", "Streaming")
        if engine_state == "idle":
            return Status("idle", "Idle — camera off")
        if engine_state is not None and engine_state.split(None, 1)[:1] == ["error"]:
            message = _one_line(engine_state[len("error") :])
            return Status("error", f"Error: {message or 'engine error'}")
        return Status("idle", "Running")  # up, but the state file is not there (yet)
    if active == "activating":
        return Status("idle", "Starting…")
    if active == "deactivating":
        return Status("stopped", "Stopping…")
    if active == "failed":
        return Status("error", "Error: service failed")
    return Status("stopped", "Stopped")


class FeatureStatus(NamedTuple):
    available: bool  # False: this feature cannot work with this engine
    message: str = ""  # why not, or the engine's latest transient error


def parse_feature_status(line: str | None, active: str | None) -> FeatureStatus:
    """The engine's `background` or `reactions` file: `available`, `unavailable <why>` for unsupported features,
    or `error <why>` for transient failures. Published before READY and removed on exit; only trust it while the
    unit is active, since a fatal exit can leave a stale file. A missing file means an older engine."""
    if active not in ("active", "reloading"):
        return FeatureStatus(False, "engine starting" if active == "activating" else "engine not running")
    if line is None:
        return FeatureStatus(False, "needs a newer ClearVideo engine")
    word, _, rest = line.partition(" ")
    if word == "unavailable":
        return FeatureStatus(False, _one_line(rest) or "not supported by this engine")
    if word == "error":
        return FeatureStatus(True, _one_line(rest) or "engine error")
    return FeatureStatus(True)


class BackgroundMenu(NamedTuple):
    note: str  # an insensitive first line; "" hides it
    modes: dict[str, bool]  # mode -> its radio item is sensitive
    options: bool  # Blur strength, Edge, Quality and Timing are sensitive
    pictures: bool  # "Choose image…" and the recent pictures are sensitive
    choose: str  # the label of "Choose image…"


def background_menu(status: FeatureStatus, converting: str | None) -> BackgroundMenu:
    """Off always stays selectable; an engine that cannot blur, or none at all, greys out everything else, and a
    picture being converted greys out the picture items."""
    on = status.available
    note = f"{'Error' if on else 'Unavailable'}: {status.message}" if status.message else ""
    choose = f"Converting {_one_line(converting, RECENT_LABEL_MAX)}…" if converting else "Choose image…"
    modes = {mode: on or mode == "off" for mode, _ in BACKGROUND_MODES}
    return BackgroundMenu(note, modes, on, on and not converting, choose)


# ── Single instance ───────────────────────────────────────────────────────────

_lock_fd: int | None = None


def lock_path(unit: str) -> Path:
    """The lock file of a unit's tray: `foo` and `foo.service` are one unit, so they share one."""
    name = re.sub(r"[^A-Za-z0-9_.@-]", "_", full_unit_name(unit))
    return runtime_dir() / f"{APP_ID}-tray-{name}.lock"


def acquire_instance_lock(unit: str) -> bool:
    """One tray per unit. flock dies with the process, so there is no stale lock to clean up."""
    global _lock_fd
    try:
        fd = os.open(lock_path(unit), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as e:
        log.warning("no instance lock: %s", e)
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return False
    _lock_fd = fd
    return True


# ── systemd over D-Bus (asynchronous: the GTK thread never waits for a reply) ─────────────────────────────────


class SystemdWatcher:
    """One unit's ActiveState and UnitFileState, from the user manager's replies and signals. Nothing here is GTK:
    `on_change()` follows every change of `active` / `file_state`, `on_lost()` the manager leaving the bus.

    The manager's owner on the bus can change (it restarts). `_owner_gen` is bumped when it appears and when it
    vanishes; every reply and signal handler remembers the value it was made under and does nothing once that is
    stale, so an answer from a manager that is gone cannot touch the state of the next one."""

    def __init__(self, unit_name: str, on_change, on_lost):
        self.unit_name = unit_name
        self.active: str | None = None  # ActiveState ("inactive" while the unit is not loaded); None = not read yet
        self.file_state: str | None = None  # UnitFileState
        self.up = False  # the manager is on the bus
        self._on_change = on_change
        self._on_lost = on_lost
        self._conn: Gio.DBusConnection | None = None
        self._owner_gen = 0
        self._manager_subs: list[int] = []
        self._unit_path: str | None = None
        self._unit_sub: int | None = None
        self._unit_gen = 0  # a snapshot taken before the latest change of the state is dropped
        self._file_state_seq = 0  # likewise for GetUnitFileState replies that arrive out of order

    def start(self):
        Gio.bus_watch_name(
            Gio.BusType.SESSION, SYSTEMD, Gio.BusNameWatcherFlags.NONE, self.on_appeared, self.on_vanished
        )

    def _reset(self):
        """Forget the manager we knew: fence its pending replies and handlers, drop its subscriptions and state."""
        self._owner_gen += 1
        self._unwatch_unit()
        if self._conn is not None:
            for sub in self._manager_subs:
                self._conn.signal_unsubscribe(sub)
        self._manager_subs = []
        self._conn = None
        self.up = False
        self.active = self.file_state = None

    def _fenced(self, handler):
        """`handler` as a signal callback that does nothing once the manager it was subscribed under is gone: GDBus
        may still deliver signals that were queued before the unsubscribe."""
        owner = self._owner_gen

        def fenced(*args):
            if owner == self._owner_gen:
                handler(*args)

        return fenced

    def on_appeared(self, conn, _name, _owner):
        self._reset()
        self._conn = conn
        self.up = True
        # arg0 is the unit name in UnitNew / UnitRemoved: the bus filters out every other unit's signals.
        self._manager_subs = [
            conn.signal_subscribe(
                SYSTEMD,
                MANAGER_IFACE,
                member,
                SYSTEMD_PATH,
                arg0,
                Gio.DBusSignalFlags.NONE,
                self._fenced(self._on_manager_signal),
            )
            for member, arg0 in (
                ("UnitNew", self.unit_name),
                ("UnitRemoved", self.unit_name),
                ("UnitFilesChanged", None),
            )
        ]
        # The manager emits unit signals only to subscribed clients. Subscribe, then read: nothing is missed. A manager
        # that re-executed (`systemctl --user daemon-reexec`, run by pacman hooks) leaves the bus and comes back keeping
        # our subscription, so it answers AlreadySubscribed: subscribed all the same. Any other failure still reads the
        # unit, so the status never stays on "not reachable" while the manager answers.
        self._call(SYSTEMD_PATH, MANAGER_IFACE, "Subscribe", None, lambda _r: self._resolve_unit(), self._subscribe_failed)

    def _subscribe_failed(self, e: GLib.Error):
        if Gio.DBusError.get_remote_error(e) != ALREADY_SUBSCRIBED:
            log.warning("%s.Subscribe failed: %s", MANAGER_IFACE, e.message)
        self._resolve_unit()

    def on_vanished(self, _conn, _name):
        # (fires once at start too, when the manager is not on the bus)
        self._reset()
        self._on_lost()

    def _call(self, path, iface, method, params, on_ok, on_err=None):
        conn, owner = self._conn, self._owner_gen

        def done(_source, res):
            if owner != self._owner_gen:  # asked of a manager that has left since
                return
            try:
                reply = conn.call_finish(res)
            except GLib.Error as e:
                if on_err:
                    on_err(e)
                else:
                    log.warning("%s.%s failed: %s", iface, method, e.message)
                return
            on_ok(reply.unpack() if reply else ())

        conn.call(SYSTEMD, path, iface, method, params, None, Gio.DBusCallFlags.NONE, DBUS_TIMEOUT_MS, None, done)

    def _resolve_unit(self):
        self._refresh_active()
        self.read_file_state()

    def _attach(self, path: str) -> bool:
        """Watch the unit object at `path` for PropertiesChanged; False if it is watched already."""
        if path == self._unit_path:
            return False
        self._unwatch_unit()
        self._unit_path = path
        self._unit_sub = self._conn.signal_subscribe(
            SYSTEMD,
            PROPS_IFACE,
            "PropertiesChanged",
            path,
            UNIT_IFACE,
            Gio.DBusSignalFlags.NONE,
            self._fenced(self._on_unit_props),
        )
        return True

    def _refresh_active(self):
        """Read the unit's state and watch its object if it is loaded. One ListUnitsByPatterns call: it lists loaded
        units only. LoadUnit, ListUnitsByNames, or Properties.GetAll on a path systemd has already dropped all load
        the unit again, systemd garbage-collects an inactive one at once, and the UnitNew / UnitRemoved of that
        feed each other without end (measured: thousands of signals per second). A unit that is not loaded is
        inactive, and UnitNew tells us when it comes back.

        A snapshot that starts watching the unit was taken before the subscription, so a change in between (the unit
        failed, say) is in neither the snapshot nor a signal. That one is followed by a second snapshot: the
        subscription is in place by then, and the bus keeps the order of our messages."""
        self._unit_gen += 1
        gen = self._unit_gen

        def got(r):
            if gen != self._unit_gen:  # a newer signal or read superseded this reply
                return
            entries = [e for e in r[0] if e[0] == self.unit_name]
            attached = False
            if entries:
                attached = self._attach(entries[0][6])
                self.active = entries[0][3]
            else:
                self._unwatch_unit()
                self.active = "inactive"
            self._on_change()
            if attached:
                self._refresh_active()

        self._call(
            SYSTEMD_PATH,
            MANAGER_IFACE,
            "ListUnitsByPatterns",
            GLib.Variant("(asas)", ([], [glob_literal(self.unit_name)])),
            got,
        )

    def _unwatch_unit(self):
        if self._unit_sub is not None and self._conn is not None:
            self._conn.signal_unsubscribe(self._unit_sub)
        self._unit_sub = None
        self._unit_path = None

    def read_file_state(self):
        """UnitFileState from the manager: it asks the unit files; the unit object's copy can be stale."""
        if self._conn is None:
            return
        self._file_state_seq += 1
        seq = self._file_state_seq

        def got(r):
            if seq == self._file_state_seq:
                self.file_state = r[0]
                self._on_change()

        def missing(_e):  # no unit file: a transient unit that has stopped, or a name that does not exist
            if seq == self._file_state_seq:
                self.file_state = ""
                self._on_change()

        self._call(
            SYSTEMD_PATH, MANAGER_IFACE, "GetUnitFileState", GLib.Variant("(s)", (self.unit_name,)), got, missing
        )

    def _on_manager_signal(self, _conn, _sender, _path, _iface_name, member, params, *_):
        args = params.unpack()
        event = manager_event(member, args, self.unit_name, self._unit_path)
        log.debug("manager %s%s -> %s", member, args, event)
        if event is None:
            return
        if event.kind == "attach":
            self._attach(event.path)
            self._refresh_active()  # not a guess: after a daemon-reload the unit comes back already active
            self.read_file_state()
        elif event.kind == "detach":
            # The state is kept: a real stop already moved ActiveState to inactive (a PropertiesChanged comes first),
            # while a daemon-reload unloads and reloads a running unit, and must not flash "Stopped".
            self._unwatch_unit()
            self._unit_gen += 1
            self.read_file_state()
        else:  # "files": enable/disable may not touch the unit object at all
            self.read_file_state()

    def _on_unit_props(self, _conn, _sender, path, _iface_name, _member, params, *_):
        if path != self._unit_path:  # a signal of an object we have left, queued before the unsubscribe
            return
        _iface, changed, invalidated = params.unpack()
        log.debug(
            "unit properties: ActiveState=%s UnitFileState=%s invalidated=%s",
            changed.get("ActiveState"),
            changed.get("UnitFileState"),
            list(invalidated),
        )
        if "ActiveState" in changed:
            self._unit_gen += 1  # a snapshot still in flight is older than this signal
        self.active, file_state, reread = merge_properties(self.active, self.file_state, changed, invalidated)
        if "UnitFileState" in changed:
            self.file_state = file_state
        if reread:
            self.read_file_state()
            if "ActiveState" in invalidated:
                self._refresh_active()
        self._on_change()


# ── Tray ──────────────────────────────────────────────────────────────────────


class ClearVideoTray:
    def __init__(self, unit: str):
        self.unit = unit
        self.unit_name = full_unit_name(unit)
        self.look_file = look_path()
        self.state_file = state_path()
        self.background_file = background_status_path()
        self.reactions_file = reactions_status_path()
        self.backgrounds = cvbg.backgrounds_dir()
        self.look = load_look(self.look_file)  # nothing is written until the user changes something

        self._actions = ThreadPoolExecutor(max_workers=1, thread_name_prefix="action")  # FIFO: last click wins
        self._actions_pending = 0
        self._error_dialog = None
        self._status: Status | None = None
        self._icons = self._resolve_icons()
        self._title = APP_NAME if unit == DEFAULT_UNIT else f"{APP_NAME} ({unit})"

        # What the status is made of. None = not read yet; a part changes only on its first read or on an event.
        self._engine: str | None = None  # the engine state file's line, None when the file is missing
        # A look written while the unit was not active: the engine may have read look.toml before the write (it
        # reads it during startup, before READY), so it gets one SIGHUP when the unit becomes active.
        self._reload_when_active = False
        self._systemd = SystemdWatcher(self.unit_name, self._render, self._on_systemd_lost)
        self._state_monitor: Gio.FileMonitor | None = None
        self._background_line: str | None = None  # the engine's `background` file, None when it is missing
        self._reactions_line: str | None = None

        # Pictures are converted on their own thread (one at a time), so look changes never wait for one.
        self._converter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="convert")
        self._converting: str | None = None  # the name of the picture being converted
        self._chooser: Gtk.FileChooserNative | None = None
        self._picture_folder: str | None = None  # where the last picture came from

        icon = self._icons["stopped"]
        if HAS_APPINDICATOR:
            self.indicator = AppIndicator.Indicator.new(
                APP_ID, icon, AppIndicator.IndicatorCategory.APPLICATION_STATUS
            )
            self.indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
            self.indicator.set_title(self._title)
            self.status_icon = None
        else:
            self.indicator = None
            self.status_icon = Gtk.StatusIcon()
            self.status_icon.set_from_icon_name(icon)
            self.status_icon.set_title(self._title)
            self.status_icon.set_visible(True)
            self.status_icon.connect("popup-menu", self._on_popup)

        self._build_menu()
        self._watch_engine_state()
        self._systemd.start()

    @staticmethod
    def _resolve_icons() -> dict[str, str]:
        theme = Gtk.IconTheme.get_default()
        return {
            kind: next((n for n in names if theme.has_icon(n)), names[-1]) for kind, names in ICON_CANDIDATES.items()
        }

    # ── Menu ──

    def _build_menu(self):
        m = Gtk.Menu()

        self._mi_status = Gtk.MenuItem(label="Checking…")
        self._mi_status.set_sensitive(False)
        m.append(self._mi_status)

        self._mi_enable = Gtk.CheckMenuItem(label=f"{APP_NAME} Enabled")
        self._enable_handler = self._mi_enable.connect("toggled", self._on_enable)
        m.append(self._mi_enable)

        m.append(Gtk.SeparatorMenuItem())

        self._radios: dict[str, list[tuple[object, Gtk.RadioMenuItem, int]]] = {}
        self._build_background_menu(m)
        self._build_reactions_menu(m)
        m.append(Gtk.SeparatorMenuItem())
        for key, title, labels in CONTROLS:
            self._add_radios(self._submenu(m, title).get_submenu(), key, zip(range(STEP_MIN, STEP_MAX + 1), labels))
        self._sync_radios()

        mi_reset = Gtk.MenuItem(label="Reset look to defaults")
        mi_reset.connect("activate", self._on_reset)
        m.append(mi_reset)

        m.append(Gtk.SeparatorMenuItem())

        mi_quit = Gtk.MenuItem(label="Quit")
        mi_quit.connect("activate", self._on_quit)
        m.append(mi_quit)

        m.show_all()
        self._render_background()
        self._render_reactions()
        if self.indicator:
            self.indicator.set_menu(m)
        self.menu = m

    def _build_background_menu(self, m: Gtk.Menu):
        """A note when the engine cannot do it, the mode, blur strength, edge, quality and timing, then "Choose
        image…" and the recent pictures."""
        sub = self._submenu(m, "Background").get_submenu()
        self._mi_bg_note = Gtk.MenuItem(label="")
        self._mi_bg_note.set_sensitive(False)
        self._mi_bg_note.set_no_show_all(True)  # shown only when the engine has something to say
        sub.append(self._mi_bg_note)
        self._add_radios(sub, "background", BACKGROUND_MODES)
        sub.append(Gtk.SeparatorMenuItem())
        self._mi_strength = self._submenu(sub, "Blur strength")
        self._add_radios(self._mi_strength.get_submenu(), "blur", zip(range(STEP_MIN, STEP_MAX + 1), BLUR_LABELS))
        self._mi_edge = self._submenu(sub, "Edge")
        self._add_radios(self._mi_edge.get_submenu(), "edge", zip(range(STEP_MIN, STEP_MAX + 1), EDGE_LABELS))
        self._mi_quality = self._submenu(sub, "Quality")
        self._add_radios(self._mi_quality.get_submenu(), "segmentation", SEGMENTATION)
        self._mi_timing = self._submenu(sub, "Timing")
        self._add_radios(self._mi_timing.get_submenu(), "segmentation_timing", TIMINGS)
        sub.append(Gtk.SeparatorMenuItem())
        self._mi_choose = Gtk.MenuItem(label="Choose image…")
        self._mi_choose.connect("activate", self._on_choose)
        sub.append(self._mi_choose)
        self._bg_menu = sub
        self._recent_items: list[Gtk.MenuItem] = []
        self._show_recent()

    def _build_reactions_menu(self, m: Gtk.Menu):
        sub = self._submenu(m, "Reactions").get_submenu()
        self._mi_reactions_note = Gtk.MenuItem(label="")
        self._mi_reactions_note.set_sensitive(False)
        self._mi_reactions_note.set_no_show_all(True)
        sub.append(self._mi_reactions_note)
        self._add_radios(sub, "reactions", REACTIONS_MODES)
        sub.append(Gtk.SeparatorMenuItem())
        self._mi_reactions_rate = self._submenu(sub, "Detection rate")
        self._add_radios(self._mi_reactions_rate.get_submenu(), "reactions_rate", REACTIONS_RATES)
        info = Gtk.MenuItem(label="👍 👎 ✌️ 🫶, one or two hands")
        info.set_sensitive(False)
        sub.append(info)

    @staticmethod
    def _submenu(menu: Gtk.Menu, title: str) -> Gtk.MenuItem:
        parent = Gtk.MenuItem(label=title)
        parent.set_submenu(Gtk.Menu())
        menu.append(parent)
        return parent

    def _add_radios(self, menu: Gtk.Menu, key: str, options):
        """One radio group for a look.toml key, from (value, label) pairs."""
        first = None
        items = []
        for value, label in options:
            ri = Gtk.RadioMenuItem(label=label, group=first)
            first = first or ri
            items.append((value, ri, ri.connect("toggled", self._on_step, key, value)))
            menu.append(ri)
        self._radios[key] = items

    def _show_recent(self):
        """The recent pictures under "Choose image…", the look's own first, the rest most recently used first."""
        for item in self._recent_items:
            item.destroy()
        current = Path(self.look.background_image) if self.look.background_image else None
        paths = cvbg.recent(self.backgrounds)
        paths.sort(key=lambda p: p != current)
        self._recent_items = [self._recent_item(p) for p in paths]
        for item in self._recent_items:
            self._bg_menu.append(item)
            item.show()
        self._render_background()

    def _recent_item(self, path: Path) -> Gtk.MenuItem:
        """The picture's source file name and thumbnail, from the PNG the converter wrote beside the .cvbg. An image
        menu item is the only kind whose icon reaches an AppIndicator menu; its properties are set at construction,
        since its setters warn that they are deprecated."""
        label = _one_line(cvbg.thumbnail_title(path) or path.stem, RECENT_LABEL_MAX)
        try:
            image = Gtk.Image.new_from_pixbuf(GdkPixbuf.Pixbuf.new_from_file(str(cvbg.thumbnail_path(path))))
        except GLib.Error:
            image = None
        item = Gtk.ImageMenuItem(label=label, image=image, always_show_image=True)
        item.connect("activate", self._on_recent, path)
        return item

    def _background_status(self) -> FeatureStatus:
        return parse_feature_status(self._background_line, self._systemd.active)

    def _render_background(self):
        state = background_menu(self._background_status(), self._converting)
        self._mi_bg_note.set_label(state.note)
        self._mi_bg_note.set_visible(bool(state.note))
        for mode, item, _ in self._radios["background"]:
            item.set_sensitive(state.modes[mode])
        self._mi_strength.set_sensitive(state.options)
        self._mi_edge.set_sensitive(state.options)
        self._mi_quality.set_sensitive(state.options)
        self._mi_timing.set_sensitive(state.options)
        self._mi_choose.set_label(state.choose)
        for item in (self._mi_choose, *self._recent_items):
            item.set_sensitive(state.pictures)

    def _reactions_status(self) -> FeatureStatus:
        return parse_feature_status(self._reactions_line, self._systemd.active)

    def _render_reactions(self):
        status = self._reactions_status()
        note = f"{'Error' if status.available else 'Unavailable'}: {status.message}" if status.message else ""
        self._mi_reactions_note.set_label(note)
        self._mi_reactions_note.set_visible(bool(note))
        for mode, item, _ in self._radios["reactions"]:
            item.set_sensitive(status.available or mode == "off")
        self._mi_reactions_rate.set_sensitive(status.available)

    def _sync_radios(self):
        """Select the radio items of self.look without firing their handlers."""
        for key, items in self._radios.items():
            current = getattr(self.look, key)
            for value, item, handler in items:
                if value == current:
                    item.handler_block(handler)
                    item.set_active(True)
                    item.handler_unblock(handler)

    def _on_popup(self, icon, button, timestamp):
        self.menu.popup(None, None, Gtk.StatusIcon.position_menu, icon, button, timestamp)

    # ── Actions (subprocesses and file writes run on the action thread, never on the GTK thread) ──

    def _on_step(self, item, key, value):
        if not item.get_active():
            return
        look = choose_mode(self.look, value) if key == "background" else self.look._replace(**{key: value})
        if look is None:  # Image, but no picture yet: stay on the current mode and ask for one
            self._sync_radios()
            self._on_choose()
            return
        self._set_look(look)

    def _on_reset(self, _item):
        """The six tunables; background and reactions have their own submenus and stay."""
        keys = BACKGROUND_KEYS + REACTIONS_KEYS
        self._set_look(DEFAULT_LOOK._replace(**{key: getattr(self.look, key) for key in keys}))

    def _set_look(self, look: Look):
        active = self._systemd.active in ("active", "reloading")
        # A running engine without a feature's status file rejects every key of that feature, even Off.
        if active and self._background_line is None:
            look = look._replace(**{key: getattr(DEFAULT_LOOK, key) for key in BACKGROUND_KEYS})
        elif not self._background_status().available:  # e.g. a conversion ended after the engine stopped
            look = keep_background(self.look, look)
        if active and self._reactions_line is None:
            look = look._replace(**{key: getattr(DEFAULT_LOOK, key) for key in REACTIONS_KEYS})
        elif not self._reactions_status().available:
            look = keep_reactions(self.look, look)
        self.look = look
        self._sync_radios()
        if self._systemd.active != "active":
            self._reload_when_active = True
        self._submit(False, apply_look, self.look_file, look, self.unit)

    def _on_enable(self, item):
        self._submit(True, set_enabled, self.unit, item.get_active())

    def _submit(self, changes_unit_files: bool, fn, *args):
        self._actions_pending += 1
        fut = self._actions.submit(fn, *args)
        fut.add_done_callback(lambda f: GLib.idle_add(self._action_done, f, changes_unit_files))

    def _action_done(self, fut, changes_unit_files: bool):
        self._actions_pending -= 1
        try:
            error = fut.result()
        except Exception as e:  # a bug in the action must show up, not vanish in the pool
            log.exception("action failed")
            error = _one_line(str(e)) or type(e).__name__
        if error:
            log.warning("%s", error)
            self._show_error(error)
        if changes_unit_files:
            # The events carry the change. This read settles the checkbox after the action: a failed one changed
            # nothing and no event comes, and events handled while it was pending left the checkbox alone.
            self._systemd.read_file_state()
        self._render()
        return GLib.SOURCE_REMOVE

    def _show_error(self, message: str):
        if self._error_dialog is not None:  # one at a time; the rest is in the log
            return
        d = Gtk.MessageDialog(
            transient_for=None,
            flags=0,
            message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK,
            text=APP_NAME,
        )
        d.format_secondary_text(message)
        d.connect("response", self._on_error_response)
        self._error_dialog = d
        d.show()

    def _on_error_response(self, dialog, _response):
        dialog.destroy()
        self._error_dialog = None

    # ── Background pictures (converted on the converter thread) ──

    def _on_choose(self, _item=None):
        if self._chooser is not None or self._converting:  # one picture at a time
            return
        chooser = Gtk.FileChooserNative.new(
            "Choose a background picture", None, Gtk.FileChooserAction.OPEN, "_Use", "_Cancel"
        )
        pictures = Gtk.FileFilter()
        pictures.set_name("Pictures")
        for mime in cvbg.MIME_TYPES:
            pictures.add_mime_type(mime)
        chooser.add_filter(pictures)
        folder = self._picture_folder or GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_PICTURES)
        if folder:
            chooser.set_current_folder(folder)
        chooser.connect("response", self._on_chosen)
        self._chooser = chooser
        chooser.show()

    def _on_chosen(self, chooser, response):
        self._chooser = None
        filename = chooser.get_filename() if response == Gtk.ResponseType.ACCEPT else None
        chooser.destroy()
        if not filename:
            return
        src = Path(filename)
        self._picture_folder = str(src.parent)
        self._converting = src.name
        self._render_background()
        fut = self._converter.submit(convert_image, src)
        fut.add_done_callback(lambda f: GLib.idle_add(self._converted, f))

    def _converted(self, fut):
        self._converting = None
        try:
            path, error = fut.result()
        except Exception as e:  # a bug in the conversion must show up, not vanish in the pool
            log.exception("conversion failed")
            path, error = None, _one_line(str(e)) or type(e).__name__
        if error:
            log.warning("%s", error)
            self._show_error(error)
        else:
            self._use_picture(path)
        self._render_background()
        return GLib.SOURCE_REMOVE

    def _on_recent(self, _item, path: Path):
        self._submit(False, touch_background, path)
        self._use_picture(path)

    def _use_picture(self, path: Path):
        self._set_look(self.look._replace(background="image", background_image=str(path)))
        self._show_recent()

    # ── Engine state files (inotify) ──

    def _watch_engine_state(self):
        """Monitor the engine's own directory, not $XDG_RUNTIME_DIR, which every desktop service churns. The engine
        only ever removes its files, never the directory, so the watch stays valid across engine restarts."""
        d = self.state_file.parent
        try:
            d.mkdir(mode=0o700)  # the engine's create_dir_all reuses it
        except FileExistsError:
            pass
        except OSError as e:
            log.warning("cannot create %s, the engine state is not shown: %s", d, e)
            return
        try:
            gio_dir = Gio.File.new_for_path(str(d))
            self._state_monitor = gio_dir.monitor_directory(Gio.FileMonitorFlags.WATCH_MOVES, None)
        except GLib.Error as e:
            log.warning("cannot watch %s, the engine state is not shown: %s", d, e.message)
            return
        self._state_monitor.connect("changed", self._on_state_dir_event)
        # Read after the watch is in place, so a write in between is not lost. One line from tmpfs does not block.
        self._engine = read_engine_state(self.state_file)
        self._background_line = read_engine_state(self.background_file)
        self._reactions_line = read_engine_state(self.reactions_file)
        self._render_background()
        self._render_reactions()

    def _on_state_dir_event(self, _monitor, file, other_file, event):
        name = file.get_basename() if file else None
        other = other_file.get_basename() if other_file else None
        log.debug("state dir event %s %s %s", event.value_nick, name, other)
        if state_event_affects(event.value_nick, name, other):
            self._engine = read_engine_state(self.state_file)
            self._render()
        if state_event_affects(event.value_nick, name, other, self.background_file.name):
            self._background_line = read_engine_state(self.background_file)
            self._render_background()
        if state_event_affects(event.value_nick, name, other, self.reactions_file.name):
            self._reactions_line = read_engine_state(self.reactions_file)
            self._render_reactions()

    # ── Showing ──

    def _render(self):
        sd = self._systemd
        self._render_background()  # it follows the unit's state too
        self._render_reactions()
        if not sd.up:
            return  # the status says systemd is gone (or nothing was read yet) until it is back
        if sd.active is not None:
            self._show_status(compute_status(sd.active, self._engine))
        if self._reload_when_active and sd.active == "active":
            self._reload_when_active = False
            self._submit(False, reload_engine, self.unit)
        if sd.file_state is not None and self._actions_pending == 0:
            self._show_enabled(is_enabled(sd.file_state))

    def _on_systemd_lost(self):
        self._show_status(Status("error", "Error: user systemd not reachable"))
        self._render_background()
        self._render_reactions()

    def _show_status(self, status: Status):
        if status == self._status:
            return
        self._status = status
        log.debug("status %s", status)
        self._mi_status.set_label(status.text)
        icon = self._icons[status.kind]
        description = f"{self._title}: {status.text}"
        if self.indicator:
            self.indicator.set_icon_full(icon, description)
        else:
            self.status_icon.set_from_icon_name(icon)
            self.status_icon.set_tooltip_text(description)

    def _show_enabled(self, enabled: bool):
        if self._mi_enable.get_active() != enabled:
            self._mi_enable.handler_block(self._enable_handler)
            self._mi_enable.set_active(enabled)
            self._mi_enable.handler_unblock(self._enable_handler)

    def _on_quit(self, _item):
        Gtk.main_quit()  # the engine keeps running; only the tray goes away

    def shutdown(self):
        """After the main loop: queued actions and conversions are dropped, so a SIGTERM does not wait for them; the
        ones that are running finish (their own timeouts bound them)."""
        self._actions.shutdown(wait=False, cancel_futures=True)
        self._converter.shutdown(wait=False, cancel_futures=True)


# ── Main ──────────────────────────────────────────────────────────────────────


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ClearVideo tray: status, on/off and look tunables.")
    ap.add_argument("--unit", default=DEFAULT_UNIT, help=f"systemd user unit to control (default {DEFAULT_UNIT})")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    unit = full_unit_name(args.unit)  # the lock and the tray must agree on one spelling of the unit
    if not acquire_instance_lock(unit):
        print(f"{APP_NAME} tray for {unit} is already running.", file=sys.stderr)
        return 0
    if not Gtk.init_check()[0]:
        print("clearvideo-tray: no display", file=sys.stderr)
        return 1

    tray = ClearVideoTray(unit)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, Gtk.main_quit)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, Gtk.main_quit)
    log.info("tray ready for %s (look file %s)", unit, look_path())
    Gtk.main()
    tray.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
