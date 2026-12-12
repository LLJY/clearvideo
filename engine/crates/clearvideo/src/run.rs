//! `clearvideo run`: publish the camera on the loopback device while an application is reading it.
//!
//! The loopback stays attached while idle (apps only see the device while a producer is attached) but the camera
//! is closed, so its controls are restored, and the engine sleeps in the kernel until a consumer arrives.
//!
//! SIGHUP re-reads look.toml: in the idle wait (which then waits on) and at the frame boundary while streaming,
//! before the next frame is processed. The engine's state (`idle`, `streaming`, `error ...`) and whether background
//! blur and replacement can work (`available`, `unavailable ...`, `error ...`) are published for the tray on
//! transitions only.

use crate::clip;
use crate::config::Config;
use crate::face::RoiDriver;
use crate::look::{Look, LookFile};
use crate::notify;
use crate::pipeline::{FrameError, HEIGHT, Pipeline, WIDTH};
use crate::signals::Signals;
use crate::spool::{EXIT_DRAIN, Spool};
use crate::state::{State, StateFile};
use crate::stats::{FrameRecord, Recorder, Stats};
use anyhow::{Context, Result, bail};
use cv_camera::{Camera, FPS, install_signal_handlers, shutdown_requested};
use cv_gpu::{Gpu, PackOut, YuyvOut};
use cv_output::Loopback;
use std::io::ErrorKind;
use std::path::Path;
use std::time::{Duration, Instant};

/// A camera that cannot be opened is retried after this long, as long as a consumer is waiting.
const OPEN_RETRY: Duration = Duration::from_secs(1);
/// This many undecodable frames in a row mean the decoder is broken, not that the camera hiccuped.
const MAX_CONSECUTIVE_BAD_FRAMES: u32 = 30;
/// The state file's message while the NPU is in an outage (the log has the cause).
const NPU_DOWN: &str = "NPU unavailable, frames use the last good tables";
/// At login the user manager can start the engine before the seat's ACL reaches the loopback device (a loopback setup
/// without the `clearvideo` group rule of engine/setup/loopback/install.sh): "Permission denied" is waited out this
/// long instead of failing the start, so the engine still attaches before WirePlumber, which the unit orders after it.
const LOOPBACK_ACCESS_WAIT: Duration = Duration::from_secs(10);
const LOOPBACK_ACCESS_POLL: Duration = Duration::from_millis(250);

struct Engine {
    gpu: Gpu,
    pipe: Pipeline,
    yuyv: YuyvOut,
    sink: Loopback,
    rec: Option<Recorder>,
    clip: Option<Spool>,
}

impl Drop for Engine {
    /// Engine exit: both writers drain against one deadline, so together they take at most `EXIT_DRAIN` plus one
    /// grace period (their own `Drop`s then only join or detach). After a session that already finished them, this
    /// returns at once.
    fn drop(&mut self) {
        let drain_until = Instant::now() + EXIT_DRAIN;
        for s in self.clip.as_ref().into_iter().chain(self.rec.as_deref()) {
            s.finish(drain_until);
        }
    }
}

/// What `run` keeps besides the pipeline: the look file SIGHUP re-reads and the status files.
struct Control {
    looks: LookFile,
    state: StateFile,
    /// Whether background blur and replacement can work (`state::BackgroundState`).
    background: StateFile,
    reactions: StateFile,
}

impl Control {
    /// If SIGHUP arrived since the last check: re-reads look.toml (one log line) and switches the pipeline to it.
    fn apply_hup(&mut self, signals: &Signals, pipe: &mut Pipeline) {
        if signals.take_hup() {
            pipe.set_look(&self.looks.reload());
        }
    }
}

pub fn run(cfg: &Config, stats: Option<&Path>, record: Option<&Path>) -> Result<()> {
    install_signal_handlers();
    // Before any thread exists (Vulkan, XRT): they inherit the blocked mask.
    let signals = Signals::block();
    let mut ctl = Control {
        looks: LookFile::new(Look::default_path()),
        state: StateFile::new(StateFile::default_path()),
        background: StateFile::new(StateFile::background_path()),
        reactions: StateFile::new(StateFile::reactions_path()),
    };
    let result = serve(cfg, stats, record, &signals, &mut ctl);
    // A clean exit leaves no status files; a failure leaves its `error` line (systemd restarts the service).
    match &result {
        Ok(()) => {
            ctl.state.remove();
            ctl.background.remove();
            ctl.reactions.remove();
        }
        Err(e) => ctl.state.set(State::Error(&format!("{e:#}"))),
    }
    result
}

fn serve(
    cfg: &Config,
    stats: Option<&Path>,
    record: Option<&Path>,
    signals: &Signals,
    ctl: &mut Control,
) -> Result<()> {
    let gpu = Gpu::new()?;
    let mut pipe = Pipeline::new(&gpu, cfg.enhance)?;
    pipe.set_look(&ctl.looks.reload());
    let yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT)?;
    let sink = retry_denied(
        LOOPBACK_ACCESS_WAIT,
        LOOPBACK_ACCESS_POLL,
        || Loopback::open(&cfg.loopback_label, WIDTH, HEIGHT, FPS),
        shutdown_requested,
    )
    .with_context(|| format!("opening the loopback device \"{}\"", cfg.loopback_label))?;
    let rec = stats.map(Recorder::create).transpose()?;
    let clip = record.map(clip::create).transpose()?;
    eprintln!(
        "clearvideo: {} -> \"{}\" ({}), {}",
        cfg.camera.display(),
        cfg.loopback_label,
        gpu.name(),
        if cfg.enhance { "enhancing" } else { "bypass" }
    );
    if gpu.high_priority() {
        eprintln!("clearvideo: GPU queue priority HIGH");
    } else {
        eprintln!(
            "clearvideo: GPU queue priority default (no CAP_SYS_NICE), so other GPU work can delay frames; fix: \
             reinstall the clearvideo package, or `sudo setcap cap_sys_nice+ep /usr/bin/clearvideo`, and the \
             systemd unit must not set NoNewPrivileges"
        );
    }
    if let Some(dir) = pipe.npu_dir() {
        eprintln!(
            "clearvideo: NPU design {} (a newer ./build-npu.sh install is used from the next restart)",
            dir.display()
        );
    }
    if let Some(c) = &clip {
        eprintln!("clearvideo: recording the camera packets to {}", c.path().display());
    }
    let mut e = Engine { gpu, pipe, yuyv, sink, rec, clip };
    ctl.state.set(State::Idle);
    // Before READY=1: the tray reads an active unit without the `background` file as an engine without background
    // support (whether this build has it was decided when the pipeline loaded the NPU shim, above).
    ctl.background.set(e.pipe.background_state());
    ctl.reactions.set(e.pipe.reactions_state());
    // Everything the unit's `active` promises is up: GPU, pipeline (NPU open), loopback, and (long since) the SIGHUP
    // hold. Init failures never get here: the process exits non-zero without READY=1 and systemd fails the start.
    notify::ready();
    while !shutdown_requested() {
        // A SIGHUP that landed anywhere else (init, the end of a session) is taken here; one that lands in the wait
        // below wakes it, and the loop comes back to this check.
        ctl.apply_hup(signals, &mut e.pipe);
        if e.sink.consumers_active()? {
            signals.opened(|| stream(&mut e, cfg, signals, ctl))?;
        } else {
            ctl.state.set(State::Idle);
            ctl.background.set(e.pipe.background_state());
            ctl.reactions.set(e.pipe.reactions_state());
            signals.wait_pri(e.sink.demand_fd())?;
        }
    }
    // A shutdown signal ended the loop; announce it before the exit drain in `Engine`'s drop.
    notify::stopping();
    Ok(())
}

/// One streaming session: from the first consumer to the last one leaving (or a shutdown signal). On return the
/// camera is closed, the stage state reset and the recording and stats file synced (on their own threads); when the
/// engine is exiting, both are finished first (bounded by `EXIT_DRAIN`), so the summary counts what their exit drain
/// left out.
fn stream(e: &mut Engine, cfg: &Config, signals: &Signals, ctl: &mut Control) -> Result<()> {
    let mut cam = match Camera::open(&cfg.camera) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("clearvideo: cannot open {}: {err}", cfg.camera.display());
            ctl.state.set(State::Error(&format!("cannot open {}: {err}", cfg.camera.display())));
            std::thread::sleep(OPEN_RETRY);
            return Ok(());
        }
    };
    ctl.state.set(State::Streaming);
    eprintln!("clearvideo: consumer attached, streaming");
    let mut stats = Stats::default();
    let dropped_before = (e.clip.as_ref().map(Spool::dropped), e.rec.as_ref().map(|r| r.dropped()));
    let result = frames(e, cfg, &mut cam, &mut stats, signals, ctl);
    // v4l2loopback keeps the last frame written and shows it to the next consumer first: replace the last camera image
    // before anything slower (a session that ended in an error included). A failure is not worth the engine.
    if let Err(err) = e.sink.write_black() {
        eprintln!("clearvideo: cannot write the black end-of-session frame: {err}");
    }
    drop(cam);
    // The stage state starts over and the segmentation handle closes until the next session wants it.
    e.pipe.end_session();
    let exiting = result.is_err() || shutdown_requested();
    if !exiting {
        ctl.state.set(State::Idle);
    }
    // One drain deadline for both writers (see `Engine`'s `Drop`).
    let drain_until = Instant::now() + EXIT_DRAIN;
    if let Some(c) = &e.clip {
        if exiting {
            c.finish(drain_until);
        } else {
            c.end_session();
        }
        stats.record_dropped = dropped_before.0.map(|d| c.dropped() - d);
    }
    if let Some(rec) = &e.rec {
        // The summary is the last line queued: if the exit drain leaves lines out, it is one of them, so a summary
        // that reaches the file counts every line it misses.
        stats.stats_dropped = dropped_before.1.map(|d| rec.dropped() - d);
        rec.summary(&stats);
        if exiting {
            rec.finish(drain_until);
        } else {
            rec.end_session();
        }
    }
    eprintln!("clearvideo: streaming stopped, camera closed: {stats}");
    result
}

fn frames(
    e: &mut Engine,
    cfg: &Config,
    cam: &mut Camera,
    stats: &mut Stats,
    signals: &Signals,
    ctl: &mut Control,
) -> Result<()> {
    let mut roi = RoiDriver::new(cfg.face_roi && cfg.enhance);
    let mut epoch = None;
    let mut bad = 0;
    while e.sink.consumers_active()? {
        // Every wait and retry for a frame checks that someone still reads the loopback, so the camera closes
        // when the last consumer leaves even while it delivers no good frames.
        let (frame, frame_epoch) = match cam.next_frame_epoch(|| e.sink.consumers_active()) {
            Ok(f) => f,
            // Shutdown signal, or the last consumer left while waiting for a frame.
            Err(err) if matches!(err.kind(), ErrorKind::Interrupted | ErrorKind::NotConnected) => break,
            Err(err) => return Err(err.into()),
        };
        let (dequeue_ns, cpu0) = (clock_ns(libc::CLOCK_MONOTONIC), clock_ns(libc::CLOCK_THREAD_CPUTIME_ID));
        if let Some(c) = &e.clip {
            c.push(frame.jpeg);
        }
        let (sequence, ts_ns) = (frame.sequence, frame.ts_ns);
        stats.sequence(sequence, frame_epoch);
        // A reopened device: the frame history is gone.
        if epoch.replace(frame_epoch).is_some_and(|old| old != frame_epoch) {
            e.pipe.reset();
        }
        // The frame boundary: a look change is in force before this frame is processed.
        ctl.apply_hup(signals, &mut e.pipe);
        match e.pipe.process(&e.gpu, frame.jpeg, ts_ns, PackOut::Yuyv(&mut e.yuyv)) {
            Ok(out) => {
                bad = 0;
                e.sink.write_frame(out).context("writing to the loopback device")?;
                let write_ns = clock_ns(libc::CLOCK_MONOTONIC);
                stats.written(ts_ns, dequeue_ns, write_ns);
                if let Some(rec) = &e.rec {
                    let f = FrameRecord {
                        sequence,
                        ts_ns,
                        epoch: frame_epoch,
                        dequeue_ns,
                        write_ns,
                        cpu_ms: clock_ns(libc::CLOCK_THREAD_CPUTIME_ID).saturating_sub(cpu0) as f32 * 1e-6,
                        yuyv_ms: e.yuyv.gpu_ms(),
                        record_dropped: e.clip.as_ref().map(Spool::dropped),
                    };
                    rec.frame(&f, &e.pipe);
                }
            }
            // A poisoned GPU or an unrecoverable NPU: returning drops the camera (restoring its controls) and
            // exits non-zero, so systemd restarts the service.
            Err(FrameError::Fatal(err)) => return Err(err),
            Err(FrameError::Skip(err)) => {
                bad += 1;
                if bad >= MAX_CONSECUTIVE_BAD_FRAMES {
                    bail!("{bad} frames in a row failed to decode, last: {err:#}");
                }
                eprintln!("clearvideo: skipping frame {sequence}: {err:#}");
                stats.skipped();
                if let Some(rec) = &e.rec {
                    rec.skipped(sequence, ts_ns, frame_epoch, dequeue_ns);
                }
            }
        }
        ctl.state.set(if e.pipe.npu_down() { State::Error(NPU_DOWN) } else { State::Streaming });
        ctl.background.set(e.pipe.background_state());
        ctl.reactions.set(e.pipe.reactions_state());
        roi.update(cam, e.pipe.face(), ts_ns);
    }
    Ok(())
}

/// `open()` again every `poll` while it fails with "Permission denied", for at most `wait` and while `stop()` is false;
/// any other result (or the last denial) is returned as is. One log line when it starts waiting.
fn retry_denied<T>(
    wait: Duration,
    poll: Duration,
    mut open: impl FnMut() -> std::io::Result<T>,
    mut stop: impl FnMut() -> bool,
) -> std::io::Result<T> {
    let deadline = Instant::now() + wait;
    let mut logged = false;
    loop {
        match open() {
            Err(e) if e.kind() == ErrorKind::PermissionDenied && Instant::now() < deadline && !stop() => {
                if !logged {
                    eprintln!(
                        "clearvideo: {e}; waiting up to {} s for access (the login seat grants it)",
                        wait.as_secs()
                    );
                    logged = true;
                }
                std::thread::sleep(poll);
            }
            result => return result,
        }
    }
}

fn clock_ns(clock: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out pointer; both clocks used here always exist.
    unsafe { libc::clock_gettime(clock, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    fn denied() -> io::Error {
        io::Error::from(ErrorKind::PermissionDenied)
    }

    #[test]
    fn a_denial_that_clears_is_waited_out() {
        let mut calls = 0;
        let r = retry_denied(
            Duration::from_secs(5),
            Duration::ZERO,
            || {
                calls += 1;
                if calls < 3 { Err(denied()) } else { Ok(calls) }
            },
            || false,
        );
        assert_eq!(r.unwrap(), 3);
    }

    #[test]
    fn other_errors_and_a_lasting_denial_fail_as_before() {
        let mut calls = 0;
        let r: io::Result<()> = retry_denied(
            Duration::from_secs(5),
            Duration::ZERO,
            || {
                calls += 1;
                Err(io::Error::from(ErrorKind::NotFound))
            },
            || false,
        );
        assert_eq!((r.unwrap_err().kind(), calls), (ErrorKind::NotFound, 1));
        let r: io::Result<()> = retry_denied(Duration::ZERO, Duration::ZERO, || Err(denied()), || false);
        assert_eq!(r.unwrap_err().kind(), ErrorKind::PermissionDenied);
    }

    #[test]
    fn shutdown_ends_the_wait() {
        let mut calls = 0;
        let r: io::Result<()> = retry_denied(
            Duration::from_secs(60),
            Duration::ZERO,
            || {
                calls += 1;
                Err(denied())
            },
            || true,
        );
        assert_eq!((r.unwrap_err().kind(), calls), (ErrorKind::PermissionDenied, 1));
    }
}
