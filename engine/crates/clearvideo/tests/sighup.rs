//! SIGHUP (the tray's "re-read look.toml") never terminates the engine and never costs work: the signal helpers
//! hold it, report it once and wake the idle wait; a real process that is hammered with SIGHUP from its start through
//! GPU init and every frame still writes exactly the frames an undisturbed run writes. CPU only: the process test uses
//! the bypass (VA-API decode, no NPU, no camera, no loopback).

use clearvideo::signals::{Signals, hold_hup};
use std::os::fd::RawFd;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const TAKE: &str = "20261206-143831";
const FRAME_BYTES: u64 = 1920 * 1080 * 3;

fn hup(thread: libc::pthread_t) {
    // SAFETY: `thread` is a live thread of this process.
    assert_eq!(unsafe { libc::pthread_kill(thread, libc::SIGHUP) }, 0);
}

/// A pipe's read end never polls POLLPRI: only a signal ends a wait on it.
fn never_ready() -> RawFd {
    let mut fds = [0; 2];
    // SAFETY: `fds` holds two ints. The pipe stays open for the test's lifetime.
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    fds[0]
}

#[test]
fn sighup_is_held_reported_once_and_wakes_the_idle_wait() {
    hold_hup();
    let signals = Signals::block();
    let me = unsafe { libc::pthread_self() };
    assert!(!signals.take_hup());

    // Blocked while it arrives: the process lives, and the next check sees it, once (a burst counts once).
    hup(me);
    hup(me);
    assert!(signals.take_hup());
    assert!(!signals.take_hup());

    // The idle wait wakes for a SIGHUP that arrives while it sleeps ...
    let fd = never_ready();
    let sent = Arc::new(AtomicBool::new(false));
    let sender = {
        let sent = sent.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            sent.store(true, Ordering::SeqCst);
            hup(me);
        })
    };
    signals.wait_pri(fd).unwrap();
    assert!(sent.load(Ordering::SeqCst), "the wait returned before any signal");
    assert!(signals.take_hup());
    sender.join().unwrap();

    // ... and for one that was already pending when the wait began (no lost wakeup), and then waits on again.
    hup(me);
    signals.wait_pri(fd).unwrap();
    assert!(signals.take_hup());
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        hup(me);
    });
    signals.wait_pri(fd).unwrap();
    assert!(signals.take_hup());
    sender.join().unwrap();
}

fn offline(input: &PathBuf, output: &PathBuf, hammer: bool) -> std::process::ExitStatus {
    let mut child = Command::new(env!("CARGO_BIN_EXE_clearvideo"))
        .args(["--enhance", "false", "offline", "--input"])
        .arg(input)
        .arg("--output")
        .arg(output)
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    if hammer {
        // Past exec and the runtime's start, then SIGHUP every few ms until the process ends: it lands during GPU
        // init, the decode of every frame and the shutdown.
        std::thread::sleep(Duration::from_millis(100));
        while child.try_wait().unwrap().is_none() {
            // SAFETY: the child is not reaped yet, so the pid is its own.
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGHUP) };
            std::thread::sleep(Duration::from_millis(3));
        }
    }
    child.wait().unwrap()
}

#[test]
fn a_process_hammered_with_sighup_finishes_every_frame() {
    let home = PathBuf::from(std::env::var_os("HOME").expect("HOME"));
    let input = home.join(format!(".cache/clearvideo/golden/{TAKE}/{TAKE}.mjpeg"));
    assert!(input.exists(), "{}: render the golden fixtures with bench/golden.py", input.display());
    let tmp = |name: &str| std::env::temp_dir().join(format!("cv-sighup-{}-{name}.rgb", std::process::id()));
    let (quiet, noisy) = (tmp("quiet"), tmp("noisy"));
    let ok = offline(&input, &quiet, false);
    assert!(ok.success(), "reference run: {ok}");
    let status = offline(&input, &noisy, true);
    assert!(status.success(), "a SIGHUP-hammered run ended with {status}");
    let (a, b) = (std::fs::read(&quiet).unwrap(), std::fs::read(&noisy).unwrap());
    for f in [&quiet, &noisy] {
        std::fs::remove_file(f).unwrap();
        std::fs::remove_file(f.with_extension("jsonl")).unwrap();
    }
    assert!(a.len() as u64 >= 30 * FRAME_BYTES && (a.len() as u64).is_multiple_of(FRAME_BYTES), "{} bytes", a.len());
    assert!(a == b, "the SIGHUP-hammered run's frames differ from the undisturbed run's");
}
