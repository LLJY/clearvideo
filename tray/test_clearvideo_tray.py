"""Tests of the tray's GTK-free logic. Run: python3 -m pytest tray/test_clearvideo_tray.py (or python3 -m unittest)."""

import gzip
import hashlib
import importlib.util
import itertools
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from PIL import ExifTags, Image, ImageDraw, ImageFile, PngImagePlugin, features

_spec = importlib.util.spec_from_file_location("clearvideo_tray", Path(__file__).with_name("clearvideo-tray.py"))
tray = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tray)
cvbg = tray.cvbg

Look = tray.Look
UNIT = "clearvideo-try.service"


class FakeRunner:
    """Stands in for subprocess.run: records command lines and answers from `returncodes` keyed by systemctl verb (an
    exception there is raised, as a timeout or a missing binary would); `stdouts` overrides `stdout` per verb."""

    def __init__(self, returncodes=None, stdout="", stderr="", stdouts=None):
        self.calls = []
        self.returncodes = returncodes or {}
        self.stdout = stdout
        self.stderr = stderr
        self.stdouts = stdouts or {}

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        outcome = self.returncodes.get(cmd[2], 0)
        if isinstance(outcome, Exception):
            raise outcome
        return subprocess.CompletedProcess(cmd, outcome, self.stdouts.get(cmd[2], self.stdout), self.stderr)


class TempDirCase(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.file = self.dir / "clearvideo" / "look.toml"


class LookFileTest(TempDirCase):
    def test_round_trip_every_step(self):
        for values in itertools.product(range(-2, 3), repeat=len(tray.CONTROLS)):
            look = Look(*values)
            self.assertEqual(tray.parse_look(tray.format_look(look)), look)

    def test_written_file_is_the_contract_format(self):
        tray.write_look(self.file, Look(room=-1, face=2, color=0, sharpness=-2, warmth=1, denoise=-1))
        self.assertEqual(
            self.file.read_text(),
            "# Written by clearvideo-tray. Each value is a step from -2 to 2; 0 is the tuned default.\n"
            "room = -1\nface = 2\ncolor = 0\nsharpness = -2\nwarmth = 1\ndenoise = -1\n",
        )
        self.assertEqual(tray.load_look(self.file), Look(-1, 2, 0, -2, 1, -1))

    def test_missing_key_is_zero(self):
        self.assertEqual(tray.parse_look("# only one\nface = 1\n"), Look(face=1))
        self.assertEqual(tray.parse_look(""), Look())

    def test_file_from_before_warmth_is_still_valid(self):
        old = "# Written by clearvideo-tray.\nroom = -1\nface = 0\ncolor = 2\nsharpness = 1\n"
        self.assertEqual(tray.parse_look(old), Look(room=-1, color=2, sharpness=1, warmth=0, denoise=0))

    def test_missing_file_gives_defaults_and_writes_nothing(self):
        self.assertEqual(tray.load_look(self.file), Look())
        self.assertFalse(self.file.parent.exists())

    def test_invalid_files_give_defaults(self):
        invalid = {
            "unknown key": "room = 1\nbrightness = 1\n",
            "string": 'room = "1"\n',
            "float": "face = 1.0\n",
            "bool": "color = true\n",
            "too high": "sharpness = 3\n",
            "warmth too high": "warmth = 3\n",
            "warmth too low": "warmth = -3\n",
            "warmth float": "warmth = 0.5\n",
            "warmth bool": "warmth = false\n",
            "denoise too high": "denoise = 3\n",
            "denoise float": "denoise = -1.5\n",
            "too low": "room = -3\n",
            "table": "[room]\nx = 1\n",
            "not toml": "room 1\n",
        }
        for name, text in invalid.items():
            with self.subTest(name):
                self.file.parent.mkdir(parents=True, exist_ok=True)
                self.file.write_text(text)
                with self.assertRaises(ValueError):
                    tray.parse_look(text)
                self.assertEqual(tray.load_look(self.file), Look())
        self.file.write_bytes(b"\xff\xfe room = 1")
        self.assertEqual(tray.load_look(self.file), Look())

    def test_one_bad_value_does_not_keep_the_good_ones(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_text("room = 2\nface = 9\n")
        self.assertEqual(tray.load_look(self.file), Look())

    def test_write_replaces_the_file_and_leaves_no_temp(self):
        tray.write_look(self.file, Look(room=1))
        tray.write_look(self.file, Look(room=2))
        self.assertEqual(sorted(p.name for p in self.file.parent.iterdir()), ["look.toml"])
        self.assertEqual(tray.load_look(self.file), Look(room=2))

    def test_failed_write_keeps_the_old_file_and_leaves_no_temp(self):
        tray.write_look(self.file, Look(room=1))
        with mock.patch.object(tray.os, "replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                tray.write_look(self.file, Look(room=-2))
        self.assertEqual(sorted(p.name for p in self.file.parent.iterdir()), ["look.toml"])
        self.assertEqual(tray.load_look(self.file), Look(room=1))

    def test_bom_prefixed_file_is_read(self):
        """The engine accepts a BOM; a tray that rejected it would show defaults and overwrite the user's values."""
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"\xef\xbb\xbf" + b"room = -1\nwarmth = 2\n")
        self.assertEqual(tray.load_look(self.file), Look(room=-1, warmth=2))

    def test_concurrent_writes_leave_a_valid_file_and_no_temp(self):
        """A second tray writes, start to finish, while the first has its temp file: they must not share one."""
        real_replace = os.replace
        started = []

        def replace(src, dst):
            if not started:
                started.append(src)
                tray.write_look(self.file, Look(room=2))  # the other tray
            real_replace(src, dst)

        with mock.patch.object(tray.os, "replace", replace):
            tray.write_look(self.file, Look(room=-1))
        self.assertEqual(tray.load_look(self.file), Look(room=-1))
        self.assertEqual(sorted(p.name for p in self.file.parent.iterdir()), ["look.toml"])
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o644)

    def test_paths_follow_xdg_and_ignore_empty_values(self):
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": "/cfg", "XDG_RUNTIME_DIR": "/run/u"}):
            self.assertEqual(tray.look_path(), Path("/cfg/clearvideo/look.toml"))
            self.assertEqual(tray.state_path(), Path("/run/u/clearvideo/state"))
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": "", "HOME": "/home/x"}):
            self.assertEqual(tray.look_path(), Path("/home/x/.config/clearvideo/look.toml"))

    def test_menu_table_matches_the_look_fields(self):
        tunables = [f for f in Look._fields if f not in tray.BACKGROUND_KEYS + tray.REACTIONS_KEYS]
        self.assertEqual(sorted(key for key, _, _ in tray.CONTROLS), sorted(tunables))
        self.assertEqual([key for key, _, _ in tray.CONTROLS][3], "warmth")  # right after Colour
        self.assertEqual([key for key, _, _ in tray.CONTROLS][-1], "denoise")  # last: Noise reduction
        for _, _, labels in tray.CONTROLS:
            self.assertEqual(len(labels), 5)
        self.assertEqual(len(tray.BLUR_LABELS), 5)


class ApplyTest(TempDirCase):
    def test_signal_command_line(self):
        self.assertEqual(
            tray.signal_command(UNIT),
            ["systemctl", "--user", "kill", "--kill-whom=main", "--signal=SIGHUP", UNIT],
        )

    def test_running_unit_gets_the_file_then_sighup(self):
        run = FakeRunner(stdouts={"is-active": "active\n"})
        self.assertIsNone(tray.apply_look(self.file, Look(room=-2), UNIT, run))
        self.assertEqual(
            run.calls,
            [["systemctl", "--user", "is-active", UNIT], tray.signal_command(UNIT)],
        )
        self.assertEqual(tray.load_look(self.file), Look(room=-2))

    def test_only_an_active_unit_is_signalled_and_a_failed_query_is_an_error(self):
        timeout = subprocess.TimeoutExpired(["systemctl", "is-active"], tray.QUERY_TIMEOUT)
        missing = FileNotFoundError(2, "No such file or directory")
        saved = "look saved but not applied: "
        cases = [  # (name, is-active exit or exception, stdout, stderr, SIGHUP sent, error prefix)
            ("active", 0, "active\n", "", True, None),
            ("inactive", 3, "inactive\n", "", False, None),
            ("failed", 3, "failed\n", "", False, None),
            ("starting", 3, "activating\n", "", False, None),
            ("starting, other exit code", 1, "activating\n", "", False, None),
            ("exit 3, no output", 3, "", "", False, None),
            ("timeout", timeout, "", "", False, saved + "`systemctl is-active` timed out after 1.5 s"),
            ("no systemctl", missing, "", "", False, saved + "cannot run systemctl: No such file or directory"),
            ("no bus", 1, "", "Failed to connect to bus\n", False, saved + "Failed to connect to bus"),
        ]
        for name, outcome, stdout, stderr, signalled, error in cases:
            with self.subTest(name):
                run = FakeRunner({"is-active": outcome}, stderr=stderr, stdouts={"is-active": stdout})
                result = tray.apply_look(self.file, Look(face=1), UNIT, run)
                self.assertEqual(result, error)
                is_active = ["systemctl", "--user", "is-active", UNIT]
                expected = [is_active] + ([tray.signal_command(UNIT)] if signalled else [])
                self.assertEqual(run.calls, expected)
                self.assertEqual(tray.load_look(self.file), Look(face=1))  # saved whatever the query said

    def test_failed_signal_is_reported_but_the_file_is_kept(self):
        run = FakeRunner({"kill": 1}, stderr="Failed to kill unit: no main process\n")
        error = tray.apply_look(self.file, Look(color=2), UNIT, run)
        self.assertEqual(error, "reload failed: Failed to kill unit: no main process")
        self.assertEqual(tray.load_look(self.file), Look(color=2))

    def test_reload_engine_sends_only_the_signal(self):
        run = FakeRunner()
        self.assertIsNone(tray.reload_engine(UNIT, run))
        self.assertEqual(run.calls, [tray.signal_command(UNIT)])
        run = FakeRunner({"kill": 1}, stderr="Failed to kill unit: no main process\n")
        self.assertEqual(tray.reload_engine(UNIT, run), "reload failed: Failed to kill unit: no main process")

    def test_unwritable_file_sends_no_signal(self):
        self.dir.joinpath("clearvideo").write_text("a file where the directory should be")
        run = FakeRunner()
        self.assertIn("cannot write", tray.apply_look(self.file, Look(), UNIT, run))
        self.assertEqual(run.calls, [])


class UnitEventsTest(unittest.TestCase):
    NAME = "clearvideo-try.service"
    PATH = "/org/freedesktop/systemd1/unit/clearvideo_2dtry_2eservice"

    def test_bare_unit_names_get_service_for_dbus(self):
        self.assertEqual(tray.full_unit_name("clearvideo-try"), "clearvideo-try.service")
        self.assertEqual(tray.full_unit_name("clearvideo.service"), "clearvideo.service")
        self.assertEqual(tray.full_unit_name("x.slice"), "x.slice")

    def test_glob_literal_matches_only_the_name(self):
        import fnmatch

        self.assertEqual(tray.glob_literal("clearvideo-try.service"), "clearvideo-try.service")
        pattern = tray.glob_literal("a[1]*?.service")
        self.assertTrue(fnmatch.fnmatchcase("a[1]*?.service", pattern))
        self.assertFalse(fnmatch.fnmatchcase("a1x.service", pattern))

    def test_manager_signals_for_other_units_are_ignored(self):
        other = "/org/freedesktop/systemd1/unit/other_2eservice"
        self.assertIsNone(tray.manager_event("UnitNew", ("other.service", other), self.NAME, self.PATH))
        self.assertIsNone(tray.manager_event("UnitRemoved", ("other.service", other), self.NAME, self.PATH))
        self.assertIsNone(tray.manager_event("JobNew", (1, other, self.NAME), self.NAME, self.PATH))

    def test_new_object_of_our_unit_is_attached(self):
        self.assertEqual(
            tray.manager_event("UnitNew", (self.NAME, self.PATH), self.NAME, None), tray.UnitEvent("attach", self.PATH)
        )

    def test_removal_detaches_only_the_object_we_watch(self):
        self.assertEqual(
            tray.manager_event("UnitRemoved", (self.NAME, self.PATH), self.NAME, self.PATH), tray.UnitEvent("detach")
        )
        # a transient unit restarted: the new object was attached before the old one's removal arrived
        self.assertIsNone(tray.manager_event("UnitRemoved", (self.NAME, "/old/object"), self.NAME, self.PATH))

    def test_unit_files_changed_rereads_the_file_state(self):
        self.assertEqual(tray.manager_event("UnitFilesChanged", (), self.NAME, self.PATH), tray.UnitEvent("files"))

    def test_properties_changed_updates_only_what_it_carries(self):
        self.assertEqual(
            tray.merge_properties("inactive", "enabled", {"ActiveState": "active", "SubState": "running"}, []),
            ("active", "enabled", False),
        )
        self.assertEqual(
            tray.merge_properties("active", "enabled", {"UnitFileState": "disabled"}, []),
            ("active", "disabled", False),
        )
        self.assertEqual(tray.merge_properties("active", "enabled", {}, ["ActiveState"]), ("active", "enabled", True))

    def test_enabled_means_enabled_or_transient(self):
        for file_state, enabled in [
            ("enabled", True),
            ("enabled-runtime", True),
            ("transient", True),
            ("disabled", False),
            ("masked", False),
            ("", False),
            (None, False),
        ]:
            with self.subTest(file_state):
                self.assertEqual(tray.is_enabled(file_state), enabled)


class StateFileEventsTest(TempDirCase):
    """The engine publishes `state` with a tmp file and a rename; Gio reports it differently per backend."""

    def setUp(self):
        super().setUp()
        self.state = self.dir / "state"

    def engine_writes(self, line):
        tmp = self.dir / "state.tmp"
        tmp.write_text(line + "\n")
        os.rename(tmp, self.state)

    def replay(self, events):
        """What the tray's handler does: re-read on every event about `state`. Returns the reads' results."""
        reads = []
        for event, name, other in events:
            if tray.state_event_affects(event, name, other):
                reads.append(tray.read_engine_state(self.state))
        return reads

    def test_rename_with_move_events(self):
        self.engine_writes("streaming")
        events = [
            ("created", "state.tmp", None),
            ("changed", "state.tmp", None),
            ("changes-done-hint", "state.tmp", None),
            ("renamed", "state.tmp", "state"),
        ]
        self.assertEqual(self.replay(events), ["streaming"])

    def test_rename_seen_as_moved_in_or_created(self):
        self.engine_writes("idle")
        for events in (
            [("deleted", "state.tmp", None), ("created", "state", None), ("changes-done-hint", "state", None)],
            [("moved-out", "state.tmp", "state"), ("moved-in", "state", "state.tmp")],
        ):
            with self.subTest(events):
                self.assertEqual(set(self.replay(events)), {"idle"})

    def test_in_place_rewrite(self):
        self.state.write_text("error NPU not found\n")
        self.assertEqual(self.replay([("changed", "state", None), ("changes-done-hint", "state", None)]), 2 * ["error NPU not found"])

    def test_clean_exit_removes_the_file(self):
        self.engine_writes("idle")
        self.state.unlink()
        self.assertEqual(self.replay([("deleted", "state", None)]), [None])

    def test_other_files_and_attribute_changes_are_ignored(self):
        self.engine_writes("idle")
        events = [
            ("created", "state.tmp", None),
            ("changed", "state.tmp", None),
            ("deleted", "other", None),
            ("attribute-changed", "state", None),
            ("pre-unmount", None, None),
        ]
        self.assertEqual(self.replay(events), [])

    def test_every_engine_state_reaches_the_status(self):
        for line, expected in [
            ("streaming", "Streaming"),
            ("idle", "Idle — camera off"),
            ("error camera unplugged", "Error: camera unplugged"),
        ]:
            with self.subTest(line):
                self.engine_writes(line)
                (state,) = self.replay([("renamed", "state.tmp", "state")])
                self.assertEqual(tray.compute_status("active", state).text, expected)
        self.state.unlink()
        (state,) = self.replay([("deleted", "state", None)])
        self.assertEqual(tray.compute_status("active", state).text, "Running")


class SystemdTest(unittest.TestCase):
    def test_enable_and_disable_start_and_stop_the_unit(self):
        run = FakeRunner()
        self.assertIsNone(tray.set_enabled(UNIT, True, run))
        self.assertIsNone(tray.set_enabled(UNIT, False, run))
        self.assertEqual(
            run.calls,
            [["systemctl", "--user", "enable", "--now", UNIT], ["systemctl", "--user", "disable", "--now", UNIT]],
        )

    def test_enable_failure_reports_systemctls_message(self):
        run = FakeRunner({"enable": 1}, stderr="Failed to enable unit: Unit file clearvideo.service does not exist.\n")
        self.assertEqual(
            tray.set_enabled(UNIT, True, run), "Failed to enable unit: Unit file clearvideo.service does not exist."
        )


class StatusTest(unittest.TestCase):
    def test_status_table(self):
        cases = [
            (("active", "streaming"), ("streaming", "Streaming")),
            (("active", "idle"), ("idle", "Idle — camera off")),
            (("active", "error NPU not found"), ("error", "Error: NPU not found")),
            (("active", "error"), ("error", "Error: engine error")),
            (("active", None), ("idle", "Running")),
            (("inactive", None), ("stopped", "Stopped")),
            (("failed", None), ("error", "Error: service failed")),
            (("activating", None), ("idle", "Starting…")),
            (("deactivating", "streaming"), ("stopped", "Stopping…")),
        ]
        for (active, engine), expected in cases:
            with self.subTest(active=active, engine=engine):
                self.assertEqual(tray.compute_status(active, engine), expected)

    def test_a_stale_state_file_does_not_show_for_a_stopped_unit(self):
        self.assertEqual(tray.compute_status("inactive", "streaming"), ("stopped", "Stopped"))

    def test_engine_state_file(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "state"
            self.assertIsNone(tray.read_engine_state(f))
            f.write_text("error camera unplugged\n")
            self.assertEqual(tray.read_engine_state(f), "error camera unplugged")

    def test_long_engine_errors_are_cut_to_one_line(self):
        status = tray.compute_status("active", "error " + "x" * 200 + "\nsecond line")
        self.assertEqual(status.kind, "error")
        self.assertLessEqual(len(status.text), len("Error: ") + 80)
        self.assertNotIn("\n", status.text)


class InstanceLockTest(TempDirCase):
    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(self.dir)})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.release)

    @staticmethod
    def release():
        if tray._lock_fd is not None:
            os.close(tray._lock_fd)
            tray._lock_fd = None

    def test_one_unit_has_one_lock_whatever_its_spelling(self):
        self.assertEqual(tray.lock_path("clearvideo-try"), tray.lock_path("clearvideo-try.service"))
        self.assertNotEqual(tray.lock_path("clearvideo-try"), tray.lock_path("clearvideo"))
        self.assertTrue(tray.acquire_instance_lock("clearvideo-try"))
        self.assertFalse(tray.acquire_instance_lock("clearvideo-try.service"))


class ShutdownTest(unittest.TestCase):
    def test_quit_drops_queued_actions_and_conversions_and_lets_the_running_ones_finish(self):
        actions, converter = ThreadPoolExecutor(max_workers=1), ThreadPoolExecutor(max_workers=1)
        started, release = threading.Barrier(3), threading.Event()

        def running():
            started.wait(5)
            release.wait(5)
            return "done"

        first = [actions.submit(running), converter.submit(running)]
        queued = [actions.submit(lambda: "never"), converter.submit(lambda: "never")]
        started.wait(5)
        tray.ClearVideoTray.shutdown(types.SimpleNamespace(_actions=actions, _converter=converter))
        self.assertTrue(all(f.cancelled() for f in queued))
        release.set()
        self.assertEqual([f.result(5) for f in first], ["done", "done"])


class FakeReply:
    def __init__(self, value):
        self.value = value

    def unpack(self):
        return self.value


class FakeConn:
    """The part of Gio.DBusConnection the watcher uses. Calls stay pending until the test answers them."""

    def __init__(self):
        self.log = []  # ("subscribe", member, path) and ("call", method), in the order the watcher did them
        self.subs = {}  # id -> (member, path, callback)
        self.pending = []  # (method, callback)
        self._ids = itertools.count(1)

    def signal_subscribe(self, _sender, _iface, member, path, _arg0, _flags, callback):
        sid = next(self._ids)
        self.subs[sid] = (member, path, callback)
        self.log.append(("subscribe", member, path))
        return sid

    def signal_unsubscribe(self, sid):
        del self.subs[sid]

    def call(self, _sender, _path, _iface, method, _params, _reply_type, _flags, _timeout, _cancellable, callback):
        self.log.append(("call", method))
        self.pending.append((method, callback))

    def call_finish(self, res):
        if isinstance(res, tray.GLib.Error):
            raise res
        return res

    def answer(self, method, *value):
        index = next(i for i, (m, _) in enumerate(self.pending) if m == method)
        _, callback = self.pending.pop(index)
        callback(None, FakeReply(value))

    def fail(self, method, dbus_error, message):
        """Answer the pending `method` call with the D-Bus error `dbus_error`, as GDBus delivers a remote error."""
        index = next(i for i, (m, _) in enumerate(self.pending) if m == method)
        _, callback = self.pending.pop(index)
        callback(None, tray.Gio.DBusError.new_for_dbus_error(dbus_error, message))

    def waiting(self, method):
        return sum(1 for m, _ in self.pending if m == method)

    def handlers(self, member):
        return [cb for m, _, cb in self.subs.values() if m == member]


class WatcherTest(unittest.TestCase):
    NAME = "clearvideo-try.service"
    PATH = "/org/freedesktop/systemd1/unit/clearvideo_2dtry_2eservice"
    LIST = "ListUnitsByPatterns"

    def setUp(self):
        self.lost = 0
        self.watcher = tray.SystemdWatcher(self.NAME, lambda: None, self.on_lost)

    def on_lost(self):
        self.lost += 1

    def appear(self):
        """A manager comes onto the bus and answers Subscribe; its snapshot and file-state calls are pending."""
        conn = FakeConn()
        self.watcher.on_appeared(conn, tray.SYSTEMD, ":1.1")
        conn.answer("Subscribe")
        return conn

    def entry(self, active, path=None):
        return (self.NAME, "ClearVideo", "loaded", active, "running", "", path or self.PATH, 0, "", "/")

    def props(self, **changed):
        values = {key: tray.GLib.Variant("s", value) for key, value in changed.items()}
        return tray.GLib.Variant("(sa{sv}as)", (tray.UNIT_IFACE, values, []))

    def test_a_change_between_the_snapshot_and_the_subscription_is_not_lost(self):
        conn = self.appear()
        conn.answer(self.LIST, [self.entry("active")])
        self.assertEqual(self.watcher.active, "active")
        # The unit failed after systemd answered but before our subscription was in place: no signal will tell us.
        # So the watcher asks again, and only after it has subscribed.
        snapshots = [i for i, event in enumerate(conn.log) if event == ("call", self.LIST)]
        subscribed = conn.log.index(("subscribe", "PropertiesChanged", self.PATH))
        self.assertEqual(len(snapshots), 2)
        self.assertLess(snapshots[0], subscribed)
        self.assertLess(subscribed, snapshots[1])
        conn.answer(self.LIST, [self.entry("failed")])
        self.assertEqual(self.watcher.active, "failed")
        self.assertEqual(conn.waiting(self.LIST), 0)  # the second snapshot is the last: it found the unit watched

    def test_a_unit_that_is_not_loaded_needs_no_second_snapshot(self):
        conn = self.appear()
        conn.answer(self.LIST, [])
        self.assertEqual(self.watcher.active, "inactive")
        self.assertEqual(conn.waiting(self.LIST), 0)
        self.assertEqual(conn.handlers("PropertiesChanged"), [])

    def test_reply_to_a_manager_that_vanished_is_ignored(self):
        conn = self.appear()
        self.watcher.on_vanished(None, tray.SYSTEMD)
        conn.answer(self.LIST, [self.entry("active")])  # raised on a missing connection before the fence
        conn.answer("GetUnitFileState", "enabled")
        self.assertIsNone(self.watcher.active)
        self.assertIsNone(self.watcher.file_state)
        self.assertIsNone(self.watcher._unit_path)
        self.assertEqual(conn.handlers("PropertiesChanged"), [])
        self.assertEqual((self.lost, self.watcher.up), (1, False))

    def test_reply_of_the_old_manager_after_the_new_one_appeared_is_ignored(self):
        old = self.appear()
        self.watcher.on_vanished(None, tray.SYSTEMD)
        new = self.appear()
        old.answer(self.LIST, [self.entry("failed")])
        self.assertIsNone(self.watcher.active)
        self.assertEqual(new.handlers("PropertiesChanged"), [])
        new.answer(self.LIST, [self.entry("active")])
        self.assertEqual(self.watcher.active, "active")

    def test_a_manager_back_from_a_reexec_that_kept_our_subscription_is_read(self):
        # pacman hooks run `systemctl --user daemon-reexec`: the manager leaves the bus, comes back, and answers our
        # Subscribe with AlreadySubscribed. The tray once stopped there and showed "not reachable" until restarted.
        old = self.appear()
        old.answer(self.LIST, [self.entry("active")])
        self.watcher.on_vanished(None, tray.SYSTEMD)
        self.assertEqual((self.lost, self.watcher.up), (1, False))
        new = FakeConn()
        self.watcher.on_appeared(new, tray.SYSTEMD, ":1.1")
        new.fail("Subscribe", tray.ALREADY_SUBSCRIBED, "Client is already subscribed.")
        new.answer(self.LIST, [self.entry("active")])
        self.assertEqual((self.watcher.up, self.watcher.active), (True, "active"))

    def test_a_failed_subscribe_still_reads_the_unit(self):
        conn = FakeConn()
        self.watcher.on_appeared(conn, tray.SYSTEMD, ":1.1")
        with self.assertLogs(tray.log, "WARNING"):
            conn.fail("Subscribe", "org.freedesktop.DBus.Error.AccessDenied", "denied")
        conn.answer(self.LIST, [self.entry("failed")])
        self.assertEqual(self.watcher.active, "failed")

    def test_manager_back_at_the_same_path_is_watched_again(self):
        old = self.appear()
        old.answer(self.LIST, [self.entry("active")])
        self.assertEqual(len(old.handlers("PropertiesChanged")), 1)
        self.watcher.on_vanished(None, tray.SYSTEMD)
        self.assertEqual(old.subs, {})  # every subscription of the old manager is gone
        new = self.appear()
        new.answer(self.LIST, [self.entry("active")])  # same object path as before
        (on_props,) = new.handlers("PropertiesChanged")
        on_props(new, ":1.1", self.PATH, tray.PROPS_IFACE, "PropertiesChanged", self.props(ActiveState="failed"))
        self.assertEqual(self.watcher.active, "failed")

    def test_signals_queued_before_the_manager_left_are_ignored(self):
        old = self.appear()
        old.answer(self.LIST, [self.entry("active")])
        (stale_props,) = old.handlers("PropertiesChanged")
        stale_new = old.handlers("UnitNew")[0]
        self.watcher.on_vanished(None, tray.SYSTEMD)
        new = self.appear()
        stale_props(old, ":1.1", self.PATH, tray.PROPS_IFACE, "PropertiesChanged", self.props(ActiveState="failed"))
        unit_new = tray.GLib.Variant("(so)", (self.NAME, self.PATH))
        stale_new(old, ":1.1", tray.SYSTEMD_PATH, tray.MANAGER_IFACE, "UnitNew", unit_new)
        self.assertIsNone(self.watcher.active)
        self.assertEqual(new.waiting(self.LIST), 1)  # only the snapshot of the new manager's own start
        self.assertEqual(new.handlers("PropertiesChanged"), [])

    def test_signal_of_an_object_we_left_is_ignored(self):
        conn = self.appear()
        conn.answer(self.LIST, [self.entry("active")])
        conn.answer(self.LIST, [self.entry("active")])
        (on_props,) = conn.handlers("PropertiesChanged")
        on_props(conn, ":1.1", "/old/object", tray.PROPS_IFACE, "PropertiesChanged", self.props(ActiveState="inactive"))
        self.assertEqual(self.watcher.active, "active")


# ── Background: look.toml keys, the engine's background file, menu state ────────────────────────────────────────

IMAGE = "/home/u/.local/share/clearvideo/backgrounds/0123456789abcdef.cvbg"


class BackgroundLookTest(TempDirCase):
    def test_round_trip_of_the_background_keys(self):
        images = ["", IMAGE, '/tmp/a "quoted" \\ name\twith tab/ünïcödé ☃.cvbg', "/x/\x7fdel\x01.cvbg"]
        modes, qualities, steps = tray.CHOICES["background"], tray.CHOICES["segmentation"], range(-2, 3)
        timings = tray.CHOICES["segmentation_timing"]
        for mode, blur, edge, image, quality, timing in itertools.product(
            modes, steps, steps, images, qualities, timings
        ):
            look = Look(room=-1, denoise=2, background=mode, blur=blur, edge=edge, background_image=image,
                        segmentation=quality, segmentation_timing=timing)
            with self.subTest(look=look):
                self.assertEqual(tray.parse_look(tray.format_look(look)), look)
        tray.write_look(self.file, look)
        self.assertEqual(tray.load_look(self.file), look)

    def test_a_look_that_never_used_the_background_is_written_as_before(self):
        self.assertEqual(
            tray.format_look(Look(room=1, denoise=-2)),
            "# Written by clearvideo-tray. Each value is a step from -2 to 2; 0 is the tuned default.\n"
            "room = 1\nface = 0\ncolor = 0\nsharpness = 0\nwarmth = 0\ndenoise = -2\n",
        )

    def test_background_keys_are_written_together_once_one_is_set(self):
        defaults = (
            'background = "off"\nblur = 0\nedge = 0\nbackground_image = ""\nsegmentation = "full"\n'
            'segmentation_timing = "previous"\n'
        )
        cases = [("blur", 1, "blur = 1"), ("edge", -1, "edge = -1")]
        cases += [("segmentation_timing", "current", 'segmentation_timing = "current"')]
        for key, value, line in cases:
            with self.subTest(key):
                expected = "".join(f"{line}\n" if d.startswith(f"{key} =") else f"{d}\n" for d in defaults.splitlines())
                self.assertTrue(tray.format_look(Look(**{key: value})).endswith(tray.BACKGROUND_HEADER + expected))
        tray.write_look(self.file, Look(background="image", edge=2, background_image=IMAGE, segmentation="light"))
        self.assertIn(
            f'denoise = 0\n{tray.BACKGROUND_HEADER}background = "image"\nblur = 0\nedge = 2\n'
            f'background_image = "{IMAGE}"\nsegmentation = "light"\nsegmentation_timing = "previous"\n',
            self.file.read_text(),
        )

    def test_missing_background_keys_are_their_defaults(self):
        self.assertEqual(tray.parse_look('room = 1\nbackground = "blur"\n'), Look(room=1, background="blur"))
        self.assertEqual(tray.parse_look("blur = -2\n"), Look(blur=-2))
        self.assertEqual(tray.parse_look('background = "image"\nedge = 2\n'), Look(background="image", edge=2))
        before = tray.parse_look('background = "blur"\nblur = 1\nsegmentation = "light"\n')  # an older file
        self.assertEqual((before.edge, before.segmentation_timing), (0, "previous"))
        self.assertEqual(tray.parse_look('segmentation_timing = "current"\n'), Look(segmentation_timing="current"))

    def test_invalid_background_values_invalidate_the_file(self):
        invalid = {
            "unknown mode": 'background = "replace"\n',
            "mode in capitals": 'background = "Blur"\n',
            "mode as a number": "background = 1\n",
            "mode as a bool": "background = true\n",
            "blur too strong": "blur = 3\n",
            "blur too light": "blur = -3\n",
            "blur as a string": 'blur = "1"\n',
            "blur float": "blur = 0.5\n",
            "edge too tight": "edge = -3\n",
            "edge too soft": "edge = 3\n",
            "edge as a string": 'edge = "soft"\n',
            "edge as a bool": "edge = true\n",
            "unknown quality": 'segmentation = "half"\n',
            "quality as a number": "segmentation = 15\n",
            "unknown timing": 'segmentation_timing = "next"\n',
            "timing in capitals": 'segmentation_timing = "Current"\n',
            "timing as a number": "segmentation_timing = 0\n",
            "timing as a bool": "segmentation_timing = true\n",
            "relative picture": 'background_image = "backgrounds/a.cvbg"\n',
            "picture as a number": "background_image = 1\n",
            "picture as a list": 'background_image = ["/a.cvbg"]\n',
        }
        self.file.parent.mkdir(parents=True)
        for name, text in invalid.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    tray.parse_look(text)
                self.file.write_text("room = 2\n" + text)
                self.assertEqual(tray.load_look(self.file), Look())

    def test_reset_keeps_the_background(self):
        looks = []
        background = dict(background="image", blur=2, edge=-2, background_image=IMAGE, segmentation="light",
                          segmentation_timing="current", reactions="on", reactions_rate=15)
        fake = types.SimpleNamespace(look=Look(room=2, warmth=-1, **background), _set_look=looks.append)
        tray.ClearVideoTray._on_reset(fake, None)
        self.assertEqual(looks, [Look(**background)])

    def test_no_new_background_keys_while_no_engine_can_blur(self):
        """With no engine that can blur (none running, an older one, one without segmentation), only Off applies: a
        picture whose conversion ends then is not switched on, and a look without background keys gains none."""
        current = Look(room=1, background="blur", blur=2, edge=-1)
        wanted = current._replace(room=2, background="image", background_image=IMAGE, segmentation="light")
        self.assertEqual(tray.keep_background(current, wanted), current._replace(room=2))
        self.assertEqual(
            tray.keep_background(current, wanted._replace(background="off")),
            current._replace(room=2, background="off"),
        )
        never = tray.keep_background(Look(), Look(face=1, background="blur", blur=1, edge=2))
        self.assertEqual(tray.format_look(never), tray.format_look(Look(face=1)))
        picture = Look(room=1, background="image", background_image=IMAGE)
        for line, active, written in [
            (None, "inactive", Look(room=1)),
            (None, "active", Look(room=1)),
            ("available", "failed", Look(room=1)),  # the last line of a fatal exit
            ("unavailable no segmentation in this NPU build", "active", Look(room=1)),
            ("available", "active", picture),
        ]:
            with self.subTest(line=line, active=active):
                submitted = []
                fake = types.SimpleNamespace(
                    look=Look(room=1), _background_line=line, _reactions_line=None,
                    _systemd=types.SimpleNamespace(active=active),
                    _sync_radios=lambda: None, _submit=lambda *args: submitted.append(args), look_file=self.file,
                    unit=UNIT,
                )
                fake._background_status = lambda fake=fake: tray.ClearVideoTray._background_status(fake)
                fake._reactions_status = lambda fake=fake: tray.ClearVideoTray._reactions_status(fake)
                tray.ClearVideoTray._set_look(fake, picture)
                self.assertEqual(submitted, [(False, tray.apply_look, self.file, written, UNIT)])

    def test_image_mode_needs_a_usable_picture(self):
        picture = self.dir / "a.cvbg"
        with_picture = Look(blur=1, background_image=str(picture))
        self.assertIsNone(tray.choose_mode(Look(), "image"))
        self.assertIsNone(tray.choose_mode(with_picture, "image"))  # the file is gone
        picture.write_bytes(bytes(cvbg.FILE_SIZE))  # the right size without the header
        self.assertIsNone(tray.choose_mode(with_picture, "image"))
        picture.write_bytes(cvbg.HEADER + bytes(100))  # cut short
        self.assertIsNone(tray.choose_mode(with_picture, "image"))
        picture.write_bytes(cvbg.HEADER + bytes(cvbg.FILE_SIZE - len(cvbg.HEADER)))
        self.assertEqual(tray.choose_mode(with_picture, "image"), with_picture._replace(background="image"))
        for mode in ("off", "blur"):
            self.assertEqual(tray.choose_mode(Look(background="image"), mode), Look(background=mode))

    def test_paths_follow_xdg(self):
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/data", "XDG_RUNTIME_DIR": "/run/u"}):
            self.assertEqual(cvbg.backgrounds_dir(), Path("/data/clearvideo/backgrounds"))
            self.assertEqual(tray.background_status_path(), Path("/run/u/clearvideo/background"))
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "", "HOME": "/home/x"}):
            self.assertEqual(cvbg.backgrounds_dir(), Path("/home/x/.local/share/clearvideo/backgrounds"))


@unittest.skipUnless(tray.Gtk.init_check()[0], "needs a display")
class BackgroundMenuWidgetsTest(TempDirCase):
    """The real Gtk menu, built without an indicator, systemd or engine."""

    def build(self, look, line, active="active"):
        t = tray.ClearVideoTray.__new__(tray.ClearVideoTray)
        t.look, t.backgrounds, t.indicator = look, self.dir / "backgrounds", None
        t._background_line, t._reactions_line, t._converting = line, "available", None
        t._systemd = types.SimpleNamespace(active=active)
        t._build_menu()
        self.addCleanup(t.menu.destroy)
        return t

    def test_submenus_sit_in_order_and_show_the_look(self):
        t = self.build(Look(background="blur", edge=1, segmentation_timing="current"), "available")
        items = [c.get_label() for c in t._bg_menu.get_children() if not isinstance(c, tray.Gtk.SeparatorMenuItem)]
        start = items.index("Blur strength")
        self.assertEqual(items[start : start + 4], ["Blur strength", "Edge", "Quality", "Timing"])
        self.assertEqual(
            [(item.get_label(), item.get_active()) for _, item, _ in t._radios["edge"]],
            [("Tighter", False), ("Tight", False), ("Default", False), ("Soft", True), ("Softer", False)],
        )
        self.assertEqual(
            [(item.get_label(), item.get_active()) for _, item, _ in t._radios["segmentation_timing"]],
            [
                ("Low latency (previous frame, motion-matched)", False),
                ("Exact (current frame, about 10 ms more latency)", True),
            ],
        )

    def test_options_are_greyed_out_together(self):
        for line, on in [("available", True), ("error NPU reset", True), ("unavailable no seg", False), (None, False)]:
            with self.subTest(line):
                t = self.build(Look(background="image"), line)
                options = (t._mi_strength, t._mi_edge, t._mi_quality, t._mi_timing)
                self.assertEqual([item.get_sensitive() for item in options], [on] * 4)
                self.assertEqual([item.get_sensitive() for _, item, _ in t._radios["background"]], [True, on, on])
        self.assertEqual(t._mi_bg_note.get_label(), "Unavailable: needs a newer ClearVideo engine")
        self.assertTrue(t._mi_bg_note.get_visible())

    def test_picking_an_edge_step_or_a_timing_applies_it(self):
        t = self.build(Look(background="blur", blur=-1), "available")
        looks = []
        t._set_look = looks.append
        next(item for value, item, _ in t._radios["edge"] if value == -2).set_active(True)
        next(item for value, item, _ in t._radios["segmentation_timing"] if value == "current").set_active(True)
        self.assertEqual(
            looks,
            [
                Look(background="blur", blur=-1, edge=-2),
                Look(background="blur", blur=-1, segmentation_timing="current"),
            ],
        )


class BackgroundStatusTest(TempDirCase):
    def test_engine_background_lines(self):
        cases = [
            (None, "active", (False, "needs a newer ClearVideo engine")),  # up, but from before the file
            (None, "reloading", (False, "needs a newer ClearVideo engine")),
            (None, "activating", (False, "engine starting")),
            (None, "inactive", (False, "engine not running")),
            (None, "failed", (False, "engine not running")),
            (None, None, (False, "engine not running")),  # systemd not read yet, or gone
            ("available", "active", (True, "")),
            ("available", "failed", (False, "engine not running")),  # the last line of a fatal exit is not trusted
            ("error NPU reset", "activating", (False, "engine starting")),
            ("unavailable no segmentation in this NPU build", "active", (False, "no segmentation in this NPU build")),
            ("unavailable", "active", (False, "not supported by this engine")),
            ("error NPU reset, retrying", "active", (True, "NPU reset, retrying")),
            ("error", "active", (True, "engine error")),
            ("a word from a newer engine", "active", (True, "")),
        ]
        for line, active, expected in cases:
            with self.subTest(line=line, active=active):
                self.assertEqual(tray.parse_feature_status(line, active), expected)

    def test_menu_state(self):
        every = {"off": True, "blur": True, "image": True}
        cases = [
            ("available", None, ("", every, True, True, "Choose image…")),
            (
                "unavailable no segmentation in this NPU build",
                None,
                (
                    "Unavailable: no segmentation in this NPU build",
                    {"off": True, "blur": False, "image": False},
                    False,
                    False,
                    "Choose image…",
                ),
            ),
            ("error NPU reset", None, ("Error: NPU reset", every, True, True, "Choose image…")),
            ("available", "IMG_0042.HEIC", ("", every, True, False, "Converting IMG_0042.HEIC…")),
            (None, None, ("Unavailable: engine not running", {"off": True, "blur": False, "image": False}, False,
                          False, "Choose image…")),
        ]
        for line, converting, expected in cases:
            with self.subTest(line=line, converting=converting):
                status = tray.parse_feature_status(line, "inactive" if line is None else "active")
                self.assertEqual(tray.background_menu(status, converting), expected)
        long = tray.background_menu(tray.FeatureStatus(True), "x" * 200).choose
        self.assertLessEqual(len(long), len("Converting …") + tray.RECENT_LABEL_MAX)

    def test_hand_written_background_file_through_its_events(self):
        """The engine publishes `background` like `state`: a temp file renamed over it, removed on a clean exit."""
        path = self.dir / "background"

        def replay(events, active="active"):
            return [
                tray.parse_feature_status(tray.read_engine_state(path), active)
                for event, name, other in events
                if tray.state_event_affects(event, name, other, path.name)
            ]

        tmp = self.dir / "background.tmp"
        tmp.write_text("unavailable no segmentation in this NPU build\n")
        os.rename(tmp, path)
        events = [("created", "background.tmp", None), ("renamed", "background.tmp", "background")]
        events += [("renamed", "state.tmp", "state")]
        self.assertEqual(replay(events), [(False, "no segmentation in this NPU build")])
        self.assertFalse(tray.state_event_affects("renamed", "background.tmp", "background"))  # not the status
        path.write_text("error NPU reset\n")
        self.assertEqual(replay([("changed", "background", None)]), [(True, "NPU reset")])
        path.unlink()
        self.assertEqual(replay([("deleted", "background", None)], "inactive"), [(False, "engine not running")])


# ── Reactions: look keys, availability and recovery ──────────────────────────────────────────────────────────


class ReactionsLookTest(TempDirCase):
    def test_only_nondefault_reaction_keys_are_written(self):
        for mode, rate in itertools.product(("off", "on"), (5, 10, 15)):
            with self.subTest(mode=mode, rate=rate):
                look = Look(reactions=mode, reactions_rate=rate)
                tray.write_look(self.file, look)
                table = tray.tomllib.loads(self.file.read_text())
                self.assertEqual("reactions" in table, mode != "off")
                self.assertEqual("reactions_rate" in table, rate != 10)
                self.assertEqual(tray.load_look(self.file), look)
        tray.write_look(self.file, Look())
        self.assertNotIn("reactions", self.file.read_text())

    def test_changing_reactions_preserves_every_other_key_and_back(self):
        saved = Look(room=-2, face=1, color=2, sharpness=-1, warmth=1, denoise=2,
                     background="image", blur=1, edge=-2, background_image=IMAGE,
                     segmentation="light", segmentation_timing="current")
        tray.write_look(self.file, saved)
        changed = tray.load_look(self.file)._replace(reactions="on", reactions_rate=5)
        tray.write_look(self.file, changed)
        self.assertEqual(tray.load_look(self.file), saved._replace(reactions="on", reactions_rate=5))
        tray.write_look(self.file, tray.load_look(self.file)._replace(room=0, background="blur"))
        self.assertEqual(tray.load_look(self.file), changed._replace(room=0, background="blur"))

    def test_invalid_reaction_values_reject_the_file(self):
        invalid = ['reactions = "auto"', 'reactions = "On"', 'reactions = true', 'reactions = 1']
        invalid += [f"reactions_rate = {v}" for v in ('0', '1', '-5', '6', '9', '11', '20', '10.0', 'true', '"10"', '[10]')]
        self.file.parent.mkdir(parents=True)
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    tray.parse_look(text)
                self.file.write_text("face = 2\n" + text)
                self.assertEqual(tray.load_look(self.file), Look())
        for rate in (5, 10, 15):
            with self.subTest(step=rate), self.assertRaises(ValueError):
                tray.parse_look(f"room = {rate}")

    def test_unavailable_reactions_only_allow_off_without_losing_saved_rate(self):
        for current in (Look(face=1), Look(face=1, reactions="on", reactions_rate=15)):
            wanted = current._replace(face=2, reactions="on", reactions_rate=5)
            self.assertEqual(tray.keep_reactions(current, wanted), current._replace(face=2))
            self.assertEqual(tray.keep_reactions(current, wanted._replace(reactions="off")),
                             current._replace(face=2, reactions="off"))
        for line, active, available in [(None, "active", False), (None, "inactive", False),
                                        ("available", "failed", False), ("unavailable missing atlas", "active", False),
                                        ("error NPU reset", "active", True), ("available", "active", True)]:
            with self.subTest(line=line, active=active):
                submitted = []
                current = Look(background="blur", reactions="on", reactions_rate=15)
                fake = types.SimpleNamespace(
                    look=current, _systemd=types.SimpleNamespace(active=active), _reactions_line=line,
                    _background_line="available", _background_status=lambda: tray.FeatureStatus(True),
                    _sync_radios=lambda: None,
                    _submit=lambda *args: submitted.append(args), look_file=self.file, unit=UNIT,
                )
                fake._reactions_status = lambda: tray.ClearVideoTray._reactions_status(fake)
                wanted = current._replace(room=2, reactions_rate=5)
                tray.ClearVideoTray._set_look(fake, wanted)
                expected = wanted if available else current._replace(room=2)
                if line is None and active == "active":
                    expected = expected._replace(reactions="off", reactions_rate=10)
                self.assertEqual(submitted, [(False, tray.apply_look, self.file, expected, UNIT)])
                tray.ClearVideoTray._set_look(fake, wanted._replace(reactions="off"))
                self.assertEqual(fake.look, expected._replace(reactions="off"))

    def test_reaction_status_path_follows_xdg(self):
        with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(self.dir)}):
            self.assertEqual(tray.reactions_status_path(), self.dir / "clearvideo" / "reactions")


class LegacyEngineLookTest(TempDirCase):
    def make_tray(self, look, active, background_line, reactions_line):
        fake = types.SimpleNamespace(
            look=look, _systemd=types.SimpleNamespace(active=active),
            _background_line=background_line, _reactions_line=reactions_line,
            _sync_radios=lambda: None, look_file=self.file, unit=UNIT,
            _submit=lambda _, fn, *args: fn(*args, run=FakeRunner()),
        )
        fake._background_status = lambda: tray.ClearVideoTray._background_status(fake)
        fake._reactions_status = lambda: tray.ClearVideoTray._reactions_status(fake)
        return fake

    def test_legacy_engines_omit_every_unsupported_key_on_every_write(self):
        for feature, keys in (("background", tray.BACKGROUND_KEYS), ("reactions", tray.REACTIONS_KEYS)):
            for active, rate in itertools.product(("active", "reloading"), (5, 15)):
                current = Look(face=1, background="image", background_image=IMAGE, blur=2, edge=-1,
                               segmentation="light", segmentation_timing="current",
                               reactions="on", reactions_rate=rate)
                lines = {"background_line": "available", "reactions_line": "available"}
                lines[feature + "_line"] = None
                fake = self.make_tray(current, active, **lines)
                for wanted in (current._replace(room=2), current._replace(room=-1, **{feature: "off"})):
                    with self.subTest(feature=feature, active=active, rate=rate, wanted=wanted):
                        tray.ClearVideoTray._set_look(fake, wanted)
                        table = tray.tomllib.loads(self.file.read_text())
                        self.assertTrue(set(keys).isdisjoint(table))
                        expected = wanted._replace(**{key: getattr(tray.DEFAULT_LOOK, key) for key in keys})
                        self.assertEqual(tray.load_look(self.file), expected)
                        self.assertEqual(fake.look, expected)

    def test_unavailable_or_stopped_engines_keep_saved_feature_settings(self):
        current = Look(background="image", background_image=IMAGE, blur=2, edge=-1,
                       segmentation="light", segmentation_timing="current", reactions="on", reactions_rate=5)
        for active, line in (("active", "unavailable NPU build missing"), ("inactive", None)):
            with self.subTest(active=active):
                fake = self.make_tray(current, active, line, line)
                tray.ClearVideoTray._set_look(fake, current._replace(room=2))
                self.assertEqual(tray.load_look(self.file), current._replace(room=2))
                tray.ClearVideoTray._set_look(fake, current._replace(background="off", reactions="off"))
                self.assertEqual(tray.load_look(self.file), current._replace(background="off", reactions="off"))


class ReactionsStatusTest(TempDirCase):
    def make_tray(self, active="active"):
        fake = types.SimpleNamespace(
            _systemd=types.SimpleNamespace(active=active), _reactions_line=None,
            _mi_reactions_note=mock.Mock(), _mi_reactions_rate=mock.Mock(),
            _radios={"reactions": [("off", mock.Mock(), 0), ("on", mock.Mock(), 0)]},
            state_file=self.dir / "state", background_file=self.dir / "background",
            reactions_file=self.dir / "reactions", _render=mock.Mock(), _render_background=mock.Mock(),
        )
        fake._reactions_status = lambda: tray.ClearVideoTray._reactions_status(fake)
        fake._render_reactions = lambda: tray.ClearVideoTray._render_reactions(fake)
        return fake

    def assert_controls(self, fake, available, note):
        fake._mi_reactions_note.set_label.assert_called_with(note)
        fake._mi_reactions_note.set_visible.assert_called_with(bool(note))
        for mode, item, _ in fake._radios["reactions"]:
            item.set_sensitive.assert_called_with(available or mode == "off")
        fake._mi_reactions_rate.set_sensitive.assert_called_with(available)

    def test_status_controls_and_messages(self):
        cases = [(None, "active", False, "Unavailable: needs a newer ClearVideo engine"),
                 (None, "inactive", False, "Unavailable: engine not running"),
                 ("available", "failed", False, "Unavailable: engine not running"),
                 ("available", "activating", False, "Unavailable: engine starting"),
                 ("unavailable missing hands design", "active", False, "Unavailable: missing hands design"),
                 ("error hands reset, retrying", "active", True, "Error: hands reset, retrying"),
                 ("available", "active", True, ""), ("available", "reloading", True, "")]
        for line, active, available, note in cases:
            with self.subTest(line=line, active=active):
                fake = self.make_tray(active)
                fake._reactions_line = line
                fake._render_reactions()
                self.assert_controls(fake, available, note)

    def test_status_file_events_and_recovery(self):
        fake = self.make_tray()
        fake._render_reactions()
        self.assert_controls(fake, False, "Unavailable: needs a newer ClearVideo engine")
        tmp = self.dir / "reactions.tmp"
        file = lambda name: types.SimpleNamespace(get_basename=lambda: name)
        renamed = types.SimpleNamespace(value_nick="renamed")
        for text, available, note in [("unavailable atlas missing", False, "Unavailable: atlas missing"),
                                      ("error NPU reset", True, "Error: NPU reset"),
                                      ("available", True, "")]:
            tmp.write_text(text + "\n")
            tmp.replace(fake.reactions_file)
            tray.ClearVideoTray._on_state_dir_event(fake, None, file(tmp.name), file("reactions"), renamed)
            self.assert_controls(fake, available, note)
        fake._render.assert_not_called()
        fake._render_background.assert_not_called()
        fake.reactions_file.unlink()
        deleted = types.SimpleNamespace(value_nick="deleted")
        tray.ClearVideoTray._on_state_dir_event(fake, None, file("reactions"), None, deleted)
        self.assert_controls(fake, False, "Unavailable: needs a newer ClearVideo engine")


@unittest.skipUnless(tray.Gtk.init_check()[0], "needs a display")
class ReactionsMenuWidgetsTest(TempDirCase):
    def build(self, look=Look(), line="available"):
        t = BackgroundMenuWidgetsTest.build(self, look, "available")
        t._reactions_line = line
        t._render_reactions()
        return t

    def test_menu_order_defaults_and_gesture_info(self):
        t = self.build()
        labels = [c.get_label() for c in t.menu.get_children()]
        self.assertEqual(labels[labels.index("Background") + 1], "Reactions")
        for key, expected in [("reactions", "off"), ("reactions_rate", 10)]:
            self.assertEqual([v for v, item, _ in t._radios[key] if item.get_active()], [expected])
        sub = next(c.get_submenu() for c in t.menu.get_children() if c.get_label() == "Reactions")
        info = sub.get_children()[-1]
        self.assertEqual(info.get_label(), "👍 👎 ✌️ 🫶, one or two hands")
        self.assertFalse(info.is_sensitive())

    def test_status_greying_error_and_recovery(self):
        t = self.build(Look(reactions="on", reactions_rate=15), None)
        for line, on, note in [(None, False, "Unavailable: needs a newer ClearVideo engine"),
                               ("unavailable missing atlas", False, "Unavailable: missing atlas"),
                               ("error NPU reset", True, "Error: NPU reset"), ("available", True, "")]:
            t._reactions_line = line
            t._render_reactions()
            self.assertEqual([item.is_sensitive() for _, item, _ in t._radios["reactions"]], [True, on])
            self.assertEqual(t._mi_reactions_rate.is_sensitive(), on)
            self.assertEqual(t._mi_reactions_note.get_label(), note)
            self.assertEqual(t._mi_reactions_note.get_visible(), bool(note))

    def test_changing_mode_and_rate_keeps_background_and_look(self):
        t = self.build(Look(room=1, background="blur", edge=-1))
        submitted = []
        t.look_file, t.unit = self.file, UNIT
        t._submit = lambda *args: submitted.append(args)
        next(item for value, item, _ in t._radios["reactions"] if value == "on").set_active(True)
        next(item for value, item, _ in t._radios["reactions_rate"] if value == 5).set_active(True)
        expected = Look(room=1, background="blur", edge=-1, reactions="on", reactions_rate=5)
        self.assertEqual(t.look, expected)
        self.assertEqual(submitted[-1], (False, tray.apply_look, self.file, expected, UNIT))


class ConvertImageTest(TempDirCase):
    """The tray's side: cvbg.py in its own process, its outcome as a path or one message."""

    @staticmethod
    def fake(returncode=0, stdout="", stderr="", raises=None):
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if raises:
                raise raises
            return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

        return run, calls

    def test_command_line_and_result(self):
        out = "/d/clearvideo/backgrounds/0123456789abcdef.cvbg"
        run, calls = self.fake(stdout=out + "\n", stderr="ignoring the colour profile, reading the picture as sRGB\n")
        self.assertEqual(tray.convert_image(Path("/pics/beach.jpg"), run), (Path(out), None))
        ((cmd, kwargs),) = calls
        self.assertEqual(cmd, [sys.executable, str(Path(cvbg.__file__).resolve()), "/pics/beach.jpg"])
        self.assertEqual(kwargs["timeout"], tray.CONVERT_TIMEOUT)

    def test_failures_become_one_message(self):
        heic = "beach.heic: HEIC/HEIF needs heif-dec: install it with `sudo pacman -S libheif`"
        missing = FileNotFoundError(2, "No such file or directory")
        cases = [
            (dict(returncode=1, stderr=f"a warning first\n{heic}\n"), heic),
            (dict(returncode=1), "beach.heic: the picture converter failed (exit 1)"),
            (dict(returncode=-11), "beach.heic: the picture converter crashed (signal 11)"),
            (dict(raises=subprocess.TimeoutExpired("python3", 180)), "beach.heic: converting took longer than 180 s"),
            (dict(raises=missing), "cannot run the picture converter: No such file or directory"),
        ]
        for outcome, message in cases:
            with self.subTest(message):
                run, _ = self.fake(**outcome)
                self.assertEqual(tray.convert_image(Path("/pics/beach.heic"), run), (None, message))

    def test_real_conversion_in_its_own_process(self):
        src = self.dir / "beach.png"
        Image.new("RGB", (32, 18), (10, 200, 30)).save(src)
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir / "data")}):
            path, error = tray.convert_image(src)
            self.assertIsNone(error)
            self.assertEqual(path.parent, cvbg.backgrounds_dir())
        self.assertTrue(cvbg.is_background(path))
        self.assertEqual(cvbg.recent(path.parent), [path])
        self.assertEqual(tray.convert_image(self.dir / "gone.png")[1], "gone.png: No such file or directory")

    def test_a_timeout_kills_the_decoder_too_and_leaves_no_temp_files(self):
        """A converter hangs in its decoder while it writes a background: the timeout kills both, and neither the
        decoder's output (in the converter's TMPDIR) nor the background's temp file stays."""
        info = self.dir / "info"
        converter = (
            "import subprocess, sys, tempfile, time\n"
            f"sys.path.insert(0, {str(Path(cvbg.__file__).parent)!r})\n"
            "import cvbg\n"
            "decoder = subprocess.Popen(['sleep', '60'])\n"
            "_, output = tempfile.mkstemp()\n"
            "def chunks():\n"
            "    open(sys.argv[1], 'w').write(f'{decoder.pid} {output}')\n"
            "    time.sleep(60)\n"
            "    yield b''\n"
            "cvbg.write_atomic(cvbg.backgrounds_dir() / '0123456789abcdef.cvbg', chunks())\n"
        )
        with (
            mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir / "data")}),
            mock.patch.object(tray, "convert_command", lambda src: [sys.executable, "-c", converter, str(info)]),
            mock.patch.object(tray, "CONVERT_TIMEOUT", 2),
        ):
            result = tray.convert_image(self.dir / "photo.heic")
        pid, output = info.read_text().split()

        def alive():
            try:
                return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
            except FileNotFoundError:
                return False

        self.addCleanup(lambda: alive() and os.kill(int(pid), 9))
        self.addCleanup(Path(output).unlink, missing_ok=True)
        self.assertEqual(result, (None, "photo.heic: converting took longer than 2 s"))
        self.assertFalse(Path(output).exists())
        self.assertEqual(list((self.dir / "data/clearvideo/backgrounds").iterdir()), [])
        deadline = time.monotonic() + 5  # SIGKILL lands at once; this only waits for the scheduler
        while alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(alive())

    def test_touching_a_vanished_background_is_an_error(self):
        self.assertEqual(tray.touch_background(self.dir / "a.cvbg"), "cannot use a.cvbg: No such file or directory")


# ── The converter: fixtures are generated here, small ─────────────────────────────────────────────────────────────

BG = (128, 64, 32)
P3_ICC = cvbg.rgb_profile("Display P3", cvbg.PRIMARIES[12], cvbg.SRGB_TRC)
T = Image.Transpose
# The stored pixels that EXIF orientation N turns into the card (the inverse of what it applies).
STORED_FOR = {2: T.FLIP_LEFT_RIGHT, 3: T.ROTATE_180, 4: T.FLIP_TOP_BOTTOM, 5: T.TRANSPOSE, 6: T.ROTATE_90}
STORED_FOR |= {7: T.TRANSVERSE, 8: T.ROTATE_270}
# Points of the output: a 160x90 card scales by 12 and is not cropped.
SAMPLES = {"red": (240, 180), "green": (1680, 180), "blue": (240, 900), "corner": (1680, 900), "bg": (960, 540)}


def card(corner=(255, 255, 0, 255), size=(160, 90)):
    """The picture as it is meant to be seen: BG with red top-left, green top-right, blue bottom-left, `corner`
    bottom-right (three corners pin every rotation and mirroring)."""
    w, h = size
    im = Image.new("RGBA", size, BG + (255,))
    d = ImageDraw.Draw(im)
    bw, bh = w // 4, h // 3
    d.rectangle((0, 0, bw - 1, bh - 1), fill=(255, 0, 0, 255))
    d.rectangle((w - bw, 0, w - 1, bh - 1), fill=(0, 255, 0, 255))
    d.rectangle((0, h - bh, bw - 1, h - 1), fill=(0, 0, 255, 255))
    d.rectangle((w - bw, h - bh, w - 1, h - 1), fill=corner)
    return im


def p3_to_srgb(rgb):
    """Display P3 to sRGB by the published linear matrix, independent of lcms."""
    m = ((1.2249, -0.2247, 0.0), (-0.0420, 1.0419, 0.0), (-0.0197, -0.0786, 1.0979))
    lin = [(c / 255 / 12.92) if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    out = [min(max(sum(m[i][k] * lin[k] for k in range(3)), 0.0), 1.0) for i in range(3)]
    return tuple(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055) for v in out)


def exif(orientation):
    e = Image.Exif()
    e[ExifTags.Base.Orientation] = orientation
    return e.tobytes()


class ConvertCase(TempDirCase):
    def setUp(self):
        super().setUp()
        self.out = self.dir / "backgrounds"

    def convert(self, src):
        """The converted pixels (RGBA), after checking the file's header and size."""
        path = cvbg.convert(src, self.out)
        raw = path.read_bytes()
        self.assertEqual(raw[:16], b"CVBG\x01\x00\x00\x00\x80\x07\x00\x00\x38\x04\x00\x00")
        self.assertEqual(len(raw), 16 + 1920 * 1080 * 4)
        return Image.frombytes("RGBA", (1920, 1080), raw[16:])

    def assert_upright(self, im):
        """Red top-left, green top-right, blue bottom-left (lossy codecs and wide gamut only shift the shades)."""
        dominant = [max(range(3), key=im.getpixel(SAMPLES[k]).__getitem__) for k in ("red", "green", "blue")]
        self.assertEqual(dominant, [0, 1, 2])

    def assert_colour(self, im, point, expected, tolerance):
        got = im.getpixel(SAMPLES[point])[:3]
        self.assertTrue(all(abs(g - e) <= tolerance for g, e in zip(got, expected)), f"{got} vs {expected}")

    def save(self, im, name, **params):
        path = self.dir / name
        im.save(path, **params)
        return path


class ConverterTest(ConvertCase):
    def test_header_rows_and_opaque_alpha(self):
        im = self.convert(self.save(card(), "card.png"))
        self.assert_upright(im)  # rows top to bottom
        self.assert_colour(im, "bg", BG, 0)
        self.assertEqual(im.getchannel("A").getextrema(), (255, 255))

    def test_exif_orientation_is_applied(self):
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                stored = card().transpose(STORED_FOR[orientation]) if orientation > 1 else card()
                self.assert_upright(self.convert(self.save(stored, f"o{orientation}.png", exif=exif(orientation))))

    def test_large_phone_jpeg_upright_in_srgb(self):
        """A portrait-stored 8 MP JPEG with orientation 6 and a Display P3 profile, as phones write them."""
        stored = card(size=(3840, 2160)).convert("RGB").transpose(T.ROTATE_90)
        im = self.convert(self.save(stored, "phone.jpg", quality=95, exif=exif(6), icc_profile=P3_ICC))
        self.assert_upright(im)
        self.assert_colour(im, "bg", p3_to_srgb(BG), 3)

    def test_colour_profile_is_converted_to_srgb(self):
        im = self.convert(self.save(card(), "p3.png", icc_profile=P3_ICC))
        self.assert_colour(im, "bg", p3_to_srgb(BG), 1)
        self.assertNotEqual(im.getpixel(SAMPLES["bg"])[:3], BG)

    def test_a_broken_profile_is_ignored(self):
        im = self.convert(self.save(card(), "broken.png", icc_profile=b"not a profile" * 10))
        self.assert_colour(im, "bg", BG, 0)

    def test_png_cicp_is_converted_to_srgb(self):
        info = PngImagePlugin.PngInfo()
        info.add(b"cICP", bytes((12, 13, 0, 1)))  # Display P3, sRGB transfer
        im = self.convert(self.save(card(), "cicp.png", pnginfo=info))
        self.assert_colour(im, "bg", p3_to_srgb(BG), 1)

    @unittest.skipUnless(features.check("avif"), "Pillow without AVIF")
    def test_avif_nclx_colour_and_hdr(self):
        src = self.save(card().convert("RGB"), "srgb.avif", quality=100)
        self.assert_colour(self.convert(src), "bg", BG, 3)
        data = bytearray(src.read_bytes())
        colr = data.find(b"colrnclx")
        data[colr + 8 : colr + 10] = (12).to_bytes(2, "big")  # primaries: Display P3
        (p3 := self.dir / "p3.avif").write_bytes(data)
        self.assert_colour(self.convert(p3), "bg", p3_to_srgb(BG), 3)
        data[colr + 10 : colr + 12] = (16).to_bytes(2, "big")  # transfer: PQ
        (pq := self.dir / "pq.avif").write_bytes(data)
        with self.assertRaisesRegex(cvbg.ConvertError, "HDR"):
            cvbg.convert(pq, self.out)

    def test_transparency_is_flattened_over_white(self):
        rgba = card(corner=(0, 0, 0, 0))
        ImageDraw.Draw(rgba).rectangle((60, 35, 99, 54), fill=(0, 0, 0, 128))  # half-transparent black
        for name, im in [("rgba.png", rgba), ("grey.png", rgba.convert("LA")), ("palette.gif", rgba)]:
            with self.subTest(name):
                out = self.convert(self.save(im, name))
                self.assert_colour(out, "corner", (255, 255, 255), 0)
                if name != "palette.gif":  # GIF transparency is all or nothing
                    self.assert_colour(out, "bg", (127, 127, 127), 1)
                self.assertEqual(out.getchannel("A").getextrema(), (255, 255))

    def test_colour_key_transparency_is_flattened_over_white(self):
        """PNG tRNS: one colour of an RGB or grey picture is transparent, and turns white like alpha does."""
        rgb = card().convert("RGB")
        for name, im in [("keyed-rgb.png", rgb), ("keyed-grey.png", rgb.convert("L"))]:
            with self.subTest(name):
                out = self.convert(self.save(im, name, transparency=im.getpixel((159, 89))))
                self.assert_colour(out, "corner", (255, 255, 255), 0)
                self.assert_colour(out, "bg", im.convert("RGB").getpixel((80, 45)), 0)

    def test_more_than_8_bits_of_grey_are_scaled_not_clipped(self):
        """16-bit grey (PNG; TIFF in big-endian), 32-bit integer grey (read as 16-bit) and float grey (0..1) become 8
        bits by scaling, rounded. A 16-bit colour key is compared before the scaling: 1000 turns white, 1001 (which
        rounds to the same 4) does not."""
        values = {"bg": 32896, "red": 25700, "green": 65535, "blue": 1001, "corner": 1000}
        expected = {"bg": 128, "red": 100, "green": 255, "blue": 4, "corner": 4}
        w, h, bw, bh = 160, 90, 40, 30  # card()'s layout

        def region(x, y):
            if y < bh:
                return "red" if x < bw else "green" if x >= w - bw else "bg"
            if y >= h - bh:
                return "blue" if x < bw else "corner" if x >= w - bw else "bg"
            return "bg"

        samples = [values[region(x, y)] for y in range(h) for x in range(w)]
        grey16 = Image.frombytes("I;16", (w, h), b"".join(v.to_bytes(2, "little") for v in samples))
        grey16be = Image.frombytes("I;16B", (w, h), b"".join(v.to_bytes(2, "big") for v in samples))
        integer, real = Image.new("I", (w, h)), Image.new("F", (w, h))
        integer.putdata(samples)
        real.putdata([v / 65535 for v in samples])
        cases = [
            ("grey16.png", grey16, {}),
            ("grey16be.tif", grey16be, {}),
            ("grey32.tif", integer, {}),
            ("float.tif", real, {}),
            ("keyed16.png", grey16, {"transparency": 1000}),
        ]
        for name, im, params in cases:
            with self.subTest(name):
                src = self.save(im, name, **params)
                with Image.open(src) as stored:
                    self.assertEqual(stored.mode, im.mode)
                out = self.convert(src)
                for point, grey in expected.items():
                    grey = 255 if params and point == "corner" else grey
                    self.assert_colour(out, point, (grey, grey, grey), 0)

    def test_a_deep_grey_colour_key_does_not_come_back_after_flattening(self):
        """A 16-bit grey PNG keyed at 255: the keyed half turns white, and neither it nor the picture's own white half
        may become transparent again in the background or in its thumbnail."""
        w, h = 160, 90
        samples = [255 if x < w // 2 else 65535 for _ in range(h) for x in range(w)]
        im = Image.frombytes("I;16", (w, h), b"".join(v.to_bytes(2, "little") for v in samples))
        path = cvbg.convert(self.save(im, "keyed.png", transparency=255), self.out)
        self.assertEqual(Image.frombytes("RGBA", (1920, 1080), path.read_bytes()[16:]).getextrema(), ((255, 255),) * 4)
        with Image.open(cvbg.thumbnail_path(path)) as thumb:
            self.assertNotIn("transparency", thumb.info)
            self.assertEqual(thumb.convert("RGBA").getextrema(), ((255, 255),) * 4)

    @unittest.skipUnless(features.check("webp"), "Pillow without WebP")
    def test_webp_canvas_is_checked_before_libwebp_allocates_it(self):
        """libwebp allocates the whole canvas as Pillow opens a WebP file, and Pillow refuses there only above twice
        its limit: the converter reads the canvas size from the header first, for each kind of WebP."""
        from PIL import WebPImagePlugin

        im = card().convert("RGB")  # 160 x 90 = 14,400 pixels
        sources = [
            (b"VP8 ", self.save(im, "lossy.webp")),
            (b"VP8L", self.save(im, "lossless.webp", lossless=True)),
            (b"VP8X", self.save(card(corner=(0, 0, 0, 0)), "alpha.webp")),
            (b"VP8X", self.save(im, "animated.webp", save_all=True, append_images=[im.rotate(180)], duration=100)),
        ]
        for kind, src in sources:
            with (
                self.subTest(src.name),
                mock.patch.object(cvbg, "MAX_PIXELS", 14_399),
                mock.patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS),
                mock.patch.object(WebPImagePlugin._webp, "WebPAnimDecoder", side_effect=AssertionError("allocated")),
            ):
                with self.assertRaisesRegex(cvbg.ConvertError, "larger than"):
                    cvbg.convert(src, self.out)
                data = src.read_bytes()
                self.assertEqual((data[12:16], cvbg.webp_size(data)), (kind, (160, 90)))

    def test_the_converter_process_caps_its_own_memory(self):
        """Pillow decodes inside the converter, so its command line caps its own address space: a picture that needs
        more fails with a message, and converts under the real cap. Flattening this 48 MP RGBA takes about 0.9 GB."""
        src = self.save(Image.new("RGBA", (8000, 6000), (10, 200, 30, 128)), "large.png")

        def run(setup):
            code = f"import sys; sys.path.insert(0, {str(Path(cvbg.__file__).parent)!r}); import cvbg; {setup}"
            code += f"sys.exit(cvbg.main([{str(src)!r}]))"
            env = {**os.environ, "XDG_DATA_HOME": str(self.dir / "data")}
            return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)

        r = run("cvbg.CONVERTER_MEMORY = 512 << 20; ")
        self.assertEqual((r.returncode, r.stderr), (1, "large.png: converting it needs more than 0.5 GiB of memory\n"))
        self.assertEqual(run("").returncode, 0)

    def test_too_many_pixels_are_refused_from_the_header(self):
        """Above MAX_PIXELS a picture is refused before anything decodes it: Pillow loads no pixels, and of the
        external decoders only the program that reads sizes runs. A HEIF file counts all its top-level images (heif-dec
        writes them all), a JPEG XL animation all its frames (djxl decodes them all)."""
        im = card().convert("RGB")  # 160 x 90 = 14,400 pixels
        sources = [(self.save(im, f"a.{ext}"), 14_399, []) for ext in ("jpg", "png", "gif", "bmp", "tif")]
        sources += [(self.save(im, f"a.{ext}"), 14_399, []) for ext in ("webp", "avif") if features.check(ext)]
        png = sources[1][0]
        if shutil.which("heif-enc") and cvbg.available(cvbg.CODECS["HEIF"]):
            heic = self.dir / "two.heic"
            subprocess.run(["heif-enc", "-o", str(heic), str(png), str(png)], check=True, capture_output=True)
            sources.append((heic, 20_000, ["heif-info"]))  # one image fits, both do not
        if shutil.which("cjxl") and cvbg.available(cvbg.CODECS["JXL"]):
            frames = [card(corner=c).convert("RGB") for c in ((255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255))]
            frames[0].save(apng := self.dir / "anim.png", save_all=True, append_images=frames[1:], duration=100)
            subprocess.run(["cjxl", str(apng), str(jxl := self.dir / "anim.jxl")], check=True, capture_output=True)
            sources.append((jxl, 20_000, ["jxlinfo"]))  # one frame fits, three do not
        real_run = cvbg._run
        for src, limit, programs in sources:
            ran = []

            def run(cmd, *args, ran=ran):
                ran.append(cmd[0])
                return real_run(cmd, *args)

            with (
                self.subTest(src.name),
                mock.patch.object(cvbg, "MAX_PIXELS", limit),
                mock.patch.object(cvbg, "_run", run),
                mock.patch.object(ImageFile.ImageFile, "load", side_effect=AssertionError("decoded")),
                mock.patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS),
            ):
                with self.assertRaisesRegex(cvbg.ConvertError, "larger than"):
                    cvbg.convert(src, self.out)
                self.assertEqual(ran, programs)

    def test_cover_fit_crops_the_long_side_evenly(self):
        """Bands that the crop must remove (red), keep at the very edge (green), and the short side kept whole."""
        tall = Image.new("RGB", (160, 120), "blue")  # 4:3: scale 12, 15 rows cut at the top and at the bottom
        d = ImageDraw.Draw(tall)
        for top, colour in ((0, "red"), (10, "lime"), (100, "lime"), (110, "red")):
            d.rectangle((0, top, 159, top + 9), fill=colour)
        d.rectangle((0, 20, 9, 99), fill="yellow")
        im = self.convert(self.save(tall, "tall.png"))
        self.assertEqual(im.getpixel((960, 0))[:3], (0, 255, 0))
        self.assertEqual(im.getpixel((960, 1079))[:3], (0, 255, 0))
        self.assertEqual(im.getpixel((5, 540))[:3], (255, 255, 0))
        wide = Image.new("RGB", (320, 90), "blue")  # 32:9: scale 12, 80 columns cut on each side
        d = ImageDraw.Draw(wide)
        for left, width, colour in ((0, 70, "red"), (70, 20, "lime"), (230, 20, "lime"), (250, 70, "red")):
            d.rectangle((left, 0, left + width - 1, 89), fill=colour)
        d.rectangle((90, 0, 229, 9), fill="yellow")
        im = self.convert(self.save(wide, "wide.png"))
        self.assertEqual(im.getpixel((0, 540))[:3], (0, 255, 0))
        self.assertEqual(im.getpixel((1919, 540))[:3], (0, 255, 0))
        self.assertEqual(im.getpixel((960, 5))[:3], (255, 255, 0))
        self.assertEqual(im.getpixel((960, 540))[:3], (0, 0, 255))

    def test_same_source_same_file(self):
        src = self.save(card(), "card.png")
        twin = self.dir / "copy of card.png"
        shutil.copyfile(src, twin)
        a = cvbg.convert(src, self.dir / "a")
        b = cvbg.convert(twin, self.dir / "b")
        self.assertEqual(a.name, hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".cvbg")
        self.assertEqual(a.name, b.name)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(cvbg.thumbnail_title(b), "copy of card.png")  # same pixels, its own source's name
        os.utime(a, (1, 1))
        self.assertEqual(cvbg.convert(src, self.dir / "a"), a)  # converted once, reused and marked as used
        self.assertGreater(a.stat().st_mtime, 1)
        other = cvbg.convert(self.save(card(corner=(9, 9, 9, 255)), "other.png"), self.dir / "a")
        self.assertNotEqual(other, a)
        self.assertEqual(sorted(p.name for p in (self.dir / "a").iterdir()), sorted(
            [a.name, other.name, cvbg.thumbnail_path(a).name, cvbg.thumbnail_path(other).name]
        ))  # no temp files

    def test_damaged_and_unknown_files_are_clear_errors_and_leave_nothing(self):
        jpeg = self.save(card().convert("RGB"), "good.jpg").read_bytes()
        cases = {
            "truncated.jpg": (jpeg[: len(jpeg) // 2], "it may be damaged"),
            "garbage.jpg": (b"\xff\xd8\xff" + bytes(range(256)) * 8, "it may be damaged"),
            "zeros.png": (b"\x89PNG\r\n\x1a\n" + bytes(100), "it may be damaged"),
            "notes.txt": (b"hello\n", "not a picture format"),
            "empty.webp": (b"", "not a picture format"),
            "movie.mp4": (b"\0\0\0\x18ftypisom\0\0\0\0isomavc1" + bytes(64), "not a picture format"),
        }
        for name, (data, message) in cases.items():
            with self.subTest(name):
                (src := self.dir / name).write_bytes(data)
                with self.assertRaisesRegex(cvbg.ConvertError, message):
                    cvbg.convert(src, self.out)
        self.assertEqual(list(self.out.iterdir()) if self.out.exists() else [], [])

    def test_a_format_without_its_decoder_says_what_to_install(self):
        (src := self.dir / "photo.heic").write_bytes(b"\0\0\0\x18ftypheic\0\0\0\0mif1heic" + bytes(64))
        with mock.patch.object(cvbg.shutil, "which", return_value=None):
            with self.assertRaisesRegex(cvbg.ConvertError, "heif-dec.*sudo pacman -S libheif"):
                cvbg.convert(src, self.out)

    def test_thumbnail_carries_the_source_name(self):
        path = cvbg.convert(self.save(card(), "Plage à Biarritz ☀.png"), self.out)
        self.assertEqual(cvbg.thumbnail_title(path), "Plage à Biarritz ☀.png")
        pixbuf = tray.GdkPixbuf.Pixbuf.new_from_file(str(cvbg.thumbnail_path(path)))  # the tray's menu icon
        self.assertEqual((pixbuf.get_width(), pixbuf.get_height()), (64, 36))
        self.assertIsNone(cvbg.thumbnail_title(self.dir / "none.cvbg"))

    def test_recent_order_touch_and_prune(self):
        self.out.mkdir()
        paths = []
        for i in range(7):
            p = self.out / f"{i:016x}.cvbg"
            p.write_bytes(b"x")
            cvbg.thumbnail_path(p).write_bytes(b"png")
            os.utime(p, (1000 + i, 1000 + i))
            paths.append(p)
        self.assertEqual(cvbg.recent(self.out), paths[:1:-1])  # newest first, five of them
        cvbg.touch(paths[0])
        kept = [paths[0], *paths[:1:-1][:4]]
        self.assertEqual(cvbg.recent(self.out), kept)
        cvbg.prune(self.out)
        names = sorted(p.name for p in self.out.iterdir())
        self.assertEqual(names, sorted([p.name for p in kept] + [cvbg.thumbnail_path(p).name for p in kept]))

    def test_sniffing(self):
        svg = b'<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="4" height="3"/>'
        cases = [
            (b"\xff\xd8\xff\xe1", "JPEG"),
            (b"\x89PNG\r\n\x1a\n", "PNG"),
            (b"GIF89a", "GIF"),
            (b"BM\0\0", "BMP"),
            (b"II*\0", "TIFF"),
            (b"MM\0*", "TIFF"),
            (b"RIFF\0\0\0\0WEBPVP8 ", "WebP"),
            (b"\0\0\0\x1cftypavif\0\0\0\0avifmif1miaf", "AVIF"),
            (b"\0\0\0\x1cftypmif1\0\0\0\0mif1avifmiaf", "AVIF"),
            (b"\0\0\0\x18ftypheic\0\0\0\0mif1heic", "HEIF"),
            (b"\0\0\0\x18ftypmif1\0\0\0\0mif1heic", "HEIF"),
            (b"\xff\x0a", "JXL"),
            (b"\0\0\0\x0cJXL \r\n\x87\n", "JXL"),
            (svg, "SVG"),
            (b"\xef\xbb\xbf  <svg width='1'/>", "SVG"),
            (gzip.compress(svg), "SVG"),
            (b"<html><body>no</body></html>", None),
            (b"\0\0\0\x18ftypisom\0\0\0\0isomavc1", None),
            (b"", None),
        ]
        for data, key in cases:
            with self.subTest(data[:12]):
                self.assertEqual(cvbg.sniff(data), key)


class ExternalDecoderTest(ConvertCase):
    """HEIF, JPEG XL and SVG go through command-line decoders; each test needs its encoder for the fixture."""

    @unittest.skipUnless(shutil.which("heif-enc") and shutil.which("heif-dec"), "needs libheif")
    def test_heic_rotation_property_without_a_second_exif_turn(self):
        """iPhone style: the pixels stored sideways, an irot that turns them upright, and an EXIF orientation that
        says the same and must be ignored."""
        stored = self.save(card().transpose(T.ROTATE_90), "stored.png", exif=exif(6), icc_profile=P3_ICC)
        heic = self.dir / "photo.heic"
        subprocess.run(["heif-enc", "-q", "95", "--rotate-cw", "90", "-o", str(heic), str(stored)], check=True,
                       capture_output=True)
        im = self.convert(heic)
        self.assert_upright(im)
        self.assert_colour(im, "bg", p3_to_srgb(BG), 4)
        self.assert_colour(im, "corner", (255, 255, 0), 6)

    @unittest.skipUnless(shutil.which("cjxl") and shutil.which("djxl"), "needs libjxl")
    def test_jpeg_xl_orientation_and_colour(self):
        stored = self.save(card().transpose(T.ROTATE_90), "stored.png", exif=exif(6), icc_profile=P3_ICC)
        jxl = self.dir / "photo.jxl"
        subprocess.run(["cjxl", "-d", "0", str(stored), str(jxl)], check=True, capture_output=True)
        im = self.convert(jxl)
        self.assert_upright(im)
        self.assert_colour(im, "bg", p3_to_srgb(BG), 1)

    @unittest.skipUnless(shutil.which("rsvg-convert"), "needs librsvg")
    def test_svg_is_rendered_to_cover(self):
        """A 4:3 drawing: the bands at the top and bottom edge that the cover crop must cut and keep."""
        (svg := self.dir / "drawing.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120" viewBox="0 0 160 120">'
            '<rect width="160" height="120" fill="#0000ff"/>'
            '<rect width="160" height="10" fill="#ff0000"/><rect y="10" width="160" height="10" fill="#00ff00"/>'
            '<rect y="100" width="160" height="10" fill="#00ff00"/><rect y="110" width="160" height="10" fill="#f00"/>'
            '<rect y="20" width="10" height="80" fill="#ffff00"/>'
            "</svg>"
        )
        im = self.convert(svg)
        self.assertEqual(im.getpixel((960, 2))[:3], (0, 255, 0))
        self.assertEqual(im.getpixel((960, 1077))[:3], (0, 255, 0))
        self.assertEqual(im.getpixel((5, 540))[:3], (255, 255, 0))
        self.assertEqual(im.getpixel((960, 540))[:3], (0, 0, 255))

    @unittest.skipUnless(shutil.which("rsvg-convert"), "needs librsvg")
    def test_svg_cannot_pull_in_files_beside_it_or_from_the_network(self):
        """A drawing that shows a picture beside it (by a relative and an absolute reference) and one from a server
        renders without them: blue where they would be, and the server gets no connection."""
        Image.new("RGB", (8, 8), (255, 0, 0)).save(private := self.dir / "private.png")
        with socket.create_server(("127.0.0.1", 0)) as server:
            server.setblocking(False)
            url = f"http://127.0.0.1:{server.getsockname()[1]}/private.png"
            (svg := self.dir / "drawing.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="160" '
                'height="90"><rect width="160" height="90" fill="#00f"/>'
                '<image href="private.png" width="40" height="90" preserveAspectRatio="none"/>'
                f'<image x="60" href="{private.as_uri()}" width="40" height="90" preserveAspectRatio="none"/>'
                f'<image x="120" xlink:href="{url}" width="40" height="90" preserveAspectRatio="none"/>'
                "</svg>"
            )
            im = self.convert(svg)
            with self.assertRaises(BlockingIOError):
                server.accept()
        for x in (240, 960, 1680):
            self.assertEqual(im.getpixel((x, 540))[:3], (0, 0, 255))

    @unittest.skipUnless(shutil.which("rsvg-convert"), "needs librsvg")
    def test_the_decoder_runs_of_one_picture_share_one_deadline(self):
        """An SVG takes two rsvg-convert runs, 0.6 s each here: one fits a 1 s deadline, both do not."""
        slow = self.dir / "slow-rsvg-convert"
        slow.write_text(
            f"#!{sys.executable}\nimport os, sys, time\ntime.sleep(0.6)\n"
            f"os.execv({shutil.which('rsvg-convert')!r}, ['rsvg-convert', *sys.argv[1:]])\n"
        )
        slow.chmod(0o755)
        (svg := self.dir / "drawing.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" width="16" height="9"/>')
        with (
            mock.patch.dict(cvbg.CODECS, SVG=cvbg.CODECS["SVG"]._replace(command=str(slow))),
            mock.patch.object(cvbg, "DECODER_TIMEOUT", 1),
        ):
            with self.assertRaisesRegex(cvbg.ConvertError, "took longer than 1 s"):
                cvbg.convert(svg, self.out)

    @unittest.skipUnless(shutil.which("cjxl") and shutil.which("djxl") and shutil.which("jxlinfo"), "needs libjxl")
    def test_decoders_run_within_memory_and_file_size_limits(self):
        """A lossless noise picture: djxl writes a 196 KB PNG of it and needs over 100 MB of address space."""
        noise = Image.merge("RGB", [Image.effect_noise((256, 256), 64)] * 3)
        jxl = self.dir / "noise.jxl"
        png = self.save(noise, "noise.png")
        subprocess.run(["cjxl", "-d", "0", str(png), str(jxl)], check=True, capture_output=True)
        self.convert(jxl)  # within the real limits
        for limit, value in (("DECODER_FILE_SIZE", 64 << 10), ("DECODER_MEMORY", 64 << 20)):
            with self.subTest(limit), mock.patch.object(cvbg, limit, value):
                with self.assertRaisesRegex(cvbg.ConvertError, "djxl cannot read it"):
                    cvbg.convert(jxl, self.dir / limit)


if __name__ == "__main__":
    unittest.main()
