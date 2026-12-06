//! SIGINT/SIGTERM/SIGHUP delivery for `run`, so the idle wait can block without a timeout.
//!
//! cv-camera's handlers set the shutdown flag and interrupt the blocking call they land in. `run` blocks the signals
//! before it creates any thread (threads inherit the mask, so Mesa's and XRT's never take them), opens SIGINT and
//! SIGTERM while it streams (the camera's waits return EINTR) and waits for demand in `ppoll` with all three open: the
//! mask swap is atomic there, so a signal cannot slip in between a check and the wait.
//!
//! SIGHUP (re-read look.toml) never interrupts anything but the idle wait: it stays blocked while streaming, where
//! [`Signals::take_hup`] picks it up at a frame boundary. [`hold_hup`] runs first thing in `main`, so SIGHUP never
//! takes its default action (terminate), not while the NPU or GPU initialise and not in `offline`.

use std::io;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicBool, Ordering};

/// Set by the SIGHUP handler; cleared by [`Signals::take_hup`].
static HUP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_hup(_: libc::c_int) {
    HUP.store(true, Ordering::Release);
}

fn sigset(signals: &[libc::c_int]) -> libc::sigset_t {
    // SAFETY: sigemptyset initializes the set; sigaddset only takes valid signal numbers here.
    unsafe {
        let mut set = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for &s in signals {
            libc::sigaddset(&mut set, s);
        }
        set
    }
}

fn mask(how: libc::c_int, set: &libc::sigset_t) -> libc::sigset_t {
    // SAFETY: both sets are valid; pthread_sigmask cannot fail with SIG_BLOCK/SIG_UNBLOCK/SIG_SETMASK.
    unsafe {
        let mut old = std::mem::zeroed();
        libc::pthread_sigmask(how, set, &mut old);
        old
    }
}

/// Gives SIGHUP a handler that sets a flag (no `SA_RESTART`: it interrupts the idle `ppoll`), then blocks it in the
/// calling thread. Call it before any thread exists: every thread started afterwards inherits the block, so a SIGHUP
/// waits until `ppoll` (or [`Signals::take_hup`]) takes it. Idempotent.
pub fn hold_hup() {
    // SAFETY: a zeroed sigaction is valid; the handler only stores to an atomic (async-signal-safe).
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_hup as extern "C" fn(libc::c_int) as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGHUP, &sa, std::ptr::null_mut());
    }
    mask(libc::SIG_BLOCK, &sigset(&[libc::SIGHUP]));
}

/// SIGINT, SIGTERM and SIGHUP blocked in the calling thread from `block` on.
pub struct Signals {
    /// SIGINT and SIGTERM: open while streaming.
    shutdown: libc::sigset_t,
    hup: libc::sigset_t,
    /// The thread's mask without the three signals: what `wait_pri` waits with.
    open: libc::sigset_t,
}

impl Signals {
    pub fn block() -> Signals {
        hold_hup();
        let shutdown = sigset(&[libc::SIGINT, libc::SIGTERM]);
        let mut open = mask(libc::SIG_BLOCK, &shutdown);
        // SAFETY: `open` is a valid set.
        unsafe {
            for s in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                libc::sigdelset(&mut open, s);
            }
        }
        Signals { shutdown, hup: sigset(&[libc::SIGHUP]), open }
    }

    /// Runs `f` with SIGINT and SIGTERM deliverable to this thread (a pending one is handled right away). SIGHUP
    /// stays blocked.
    pub fn opened<T>(&self, f: impl FnOnce() -> T) -> T {
        mask(libc::SIG_UNBLOCK, &self.shutdown);
        let r = f();
        mask(libc::SIG_BLOCK, &self.shutdown);
        r
    }

    /// Sleeps until `fd` polls `POLLPRI` or one of the signals arrives (SIGHUP included: the caller checks
    /// [`Signals::take_hup`] and waits again).
    pub fn wait_pri(&self, fd: RawFd) -> io::Result<()> {
        let mut pfd = libc::pollfd { fd, events: libc::POLLPRI, revents: 0 };
        // SAFETY: one valid pollfd, no timeout, a valid signal mask.
        if unsafe { libc::ppoll(&mut pfd, 1, std::ptr::null(), &self.open) } < 0 {
            let e = io::Error::last_os_error();
            if e.kind() != io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
        Ok(())
    }

    /// Whether a SIGHUP arrived since the last call (several count once). One signal-mask round trip, no allocation.
    pub fn take_hup(&self) -> bool {
        // A SIGHUP that arrived while blocked is delivered by the unblock: its handler has run when this returns.
        mask(libc::SIG_UNBLOCK, &self.hup);
        mask(libc::SIG_BLOCK, &self.hup);
        HUP.swap(false, Ordering::Acquire)
    }
}

/// Runs `f` with SIGINT, SIGTERM and SIGHUP blocked in this thread, so the threads it starts never take them.
pub fn blocked<T>(f: impl FnOnce() -> T) -> T {
    let set = sigset(&[libc::SIGINT, libc::SIGTERM, libc::SIGHUP]);
    let old = mask(libc::SIG_BLOCK, &set);
    let r = f();
    mask(libc::SIG_SETMASK, &old);
    r
}
