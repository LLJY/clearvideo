"""Tests of the tray's GTK-free logic. Run: python3 -m pytest tray/test_clearvideo_tray.py (or python3 -m unittest)."""

import importlib.util
import itertools
import os
import stat
import subprocess
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

_spec = importlib.util.spec_from_file_location("clearvideo_tray", Path(__file__).with_name("clearvideo-tray.py"))
tray = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tray)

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
        for values in itertools.product(range(-2, 3), repeat=len(Look._fields)):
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
        self.assertEqual(sorted(key for key, _, _ in tray.CONTROLS), sorted(Look._fields))
        self.assertEqual([key for key, _, _ in tray.CONTROLS][3], "warmth")  # right after Colour
        self.assertEqual([key for key, _, _ in tray.CONTROLS][-1], "denoise")  # last: Noise reduction
        for _, _, labels in tray.CONTROLS:
            self.assertEqual(len(labels), 5)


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
    def test_quit_drops_queued_actions_and_lets_the_running_one_finish(self):
        pool = ThreadPoolExecutor(max_workers=1)
        started, release = threading.Event(), threading.Event()

        def running():
            started.set()
            release.wait(5)
            return "done"

        first = pool.submit(running)
        queued = pool.submit(lambda: "never")
        self.assertTrue(started.wait(5))
        tray.ClearVideoTray.shutdown(types.SimpleNamespace(_actions=pool))
        self.assertTrue(queued.cancelled())
        release.set()
        self.assertEqual(first.result(5), "done")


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
        return res

    def answer(self, method, *value):
        index = next(i for i, (m, _) in enumerate(self.pending) if m == method)
        _, callback = self.pending.pop(index)
        callback(None, FakeReply(value))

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


if __name__ == "__main__":
    unittest.main()
