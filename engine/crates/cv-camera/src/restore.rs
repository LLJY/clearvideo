//! Control restore state shared with the SIGINT/SIGTERM handler.
//!
//! The handler may only use async-signal-safe calls, so everything it reads lives in statics and is restored with
//! raw ioctls on the camera fd. `Camera::drop` runs the same routine, so a normal exit and a signal restore alike.
//!
//! Every restore writes the saved values again, even after an earlier one: the handler may run in the middle of a
//! control-mutation sequence (`Camera::set_roi`), which then resumes and writes a tuned value after it. Writing the
//! same originals twice is harmless.

use crate::v4l2::{self, Rect};
use std::os::fd::RawFd;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::SeqCst};

/// The controls `tuned_flat` changes, with their tuned values.
pub(crate) const TUNED: [(u32, i32); 4] = [
    (v4l2::CID_SHARPNESS, 0),
    (v4l2::CID_EXPOSURE_AUTO_PRIORITY, 0),
    (v4l2::CID_CONTRAST, 22),
    (v4l2::CID_SATURATION, 54),
];

static FD: AtomicI32 = AtomicI32::new(-1);
static ARMED: AtomicBool = AtomicBool::new(false);
static SAVED: [AtomicI32; 4] = [const { AtomicI32::new(0) }; 4];
static ROI_SAVED: AtomicBool = AtomicBool::new(false);
static ROI_RECT: [AtomicI32; 4] = [const { AtomicI32::new(0) }; 4];
static ROI_AUTO: AtomicU32 = AtomicU32::new(0);
static FULL: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

static SHUTDOWN: AtomicBool = AtomicBool::new(false);
static SIGNALS: AtomicU32 = AtomicU32::new(0);
static INSTALL: Once = Once::new();

pub(crate) fn set_frame_size(w: u32, h: u32) {
    FULL[0].store(w, SeqCst);
    FULL[1].store(h, SeqCst);
}

/// Record the camera's current values: the originals to restore, kept for the camera's whole life (also across
/// reopens). The handler gets an fd separately (`set_fd`).
pub(crate) fn arm(saved: [i32; 4], roi: Option<(Rect, u32)>) {
    for (s, v) in SAVED.iter().zip(saved) {
        s.store(v, SeqCst);
    }
    ROI_SAVED.store(roi.is_some(), SeqCst);
    if let Some((r, auto)) = roi {
        for (s, v) in ROI_RECT.iter().zip([r.left, r.top, r.width as i32, r.height as i32]) {
            s.store(v, SeqCst);
        }
        ROI_AUTO.store(auto, SeqCst);
    }
    ARMED.store(true, SeqCst);
}

/// Point the handler at `fd`, once the tuned controls are fully applied on it.
pub(crate) fn set_fd(fd: RawFd) {
    FD.store(fd, SeqCst);
}

/// Detach the handler from its fd (before that fd is closed).
pub(crate) fn clear_fd() {
    FD.store(-1, SeqCst);
}

pub(crate) fn disarm() {
    ARMED.store(false, SeqCst);
}

/// Restore the saved controls on `fd` while armed. Async-signal-safe.
pub(crate) fn restore_saved(fd: RawFd) {
    if ARMED.load(SeqCst) {
        restore_raw(fd);
    }
}

/// What the signal handler does to the camera: restore through the fd it was given, if any.
pub(crate) fn restore_from_handler() {
    let fd = FD.load(SeqCst);
    if fd >= 0 {
        restore_saved(fd);
    }
}

/// Restore every changed control on `fd`. Async-signal-safe: atomics and ioctls only.
fn restore_raw(fd: RawFd) {
    for ((id, _), v) in TUNED.iter().zip(&SAVED) {
        v4l2::set_ctrl_raw(fd, *id, v.load(SeqCst));
    }
    if !ROI_SAVED.load(SeqCst) {
        return;
    }
    let auto = ROI_AUTO.load(SeqCst);
    let saved = Rect {
        left: ROI_RECT[0].load(SeqCst),
        top: ROI_RECT[1].load(SeqCst),
        width: ROI_RECT[2].load(SeqCst) as u32,
        height: ROI_RECT[3].load(SeqCst) as u32,
    };
    // Auto first: the firmware rejects a degenerate rect (the driver's 1x1 placeholder) while ROI auto is on.
    v4l2::set_roi_auto_raw(fd, auto);
    if !v4l2::set_roi_rect_raw(fd, saved) {
        let full = Rect { left: 0, top: 0, width: FULL[0].load(SeqCst), height: FULL[1].load(SeqCst) };
        v4l2::set_roi_rect_raw(fd, full);
    }
    v4l2::set_roi_auto_raw(fd, auto);
}

extern "C" fn on_signal(sig: libc::c_int) {
    SHUTDOWN.store(true, SeqCst);
    restore_from_handler();
    // A second signal means the process did not wind down on the first: die with the default action.
    if SIGNALS.fetch_add(1, SeqCst) >= 1 {
        // SAFETY: signal/raise are async-signal-safe.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }
}

/// Install SIGINT/SIGTERM handlers (idempotent). They restore the camera controls, set the flag behind
/// [`shutdown_requested`], and interrupt blocking calls (no `SA_RESTART`) so loops can wind down and drop the
/// camera. A second signal terminates the process with the default action.
pub fn install_signal_handlers() {
    INSTALL.call_once(|| {
        // SAFETY: zeroed sigaction is valid; the handler is async-signal-safe.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut sa.sa_mask);
            sa.sa_flags = 0;
            libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
        }
    });
}

/// True once SIGINT or SIGTERM was received.
pub fn shutdown_requested() -> bool {
    SHUTDOWN.load(SeqCst)
}
