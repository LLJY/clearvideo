//! The segmentation retry policy under a fault, through the offline path on hardware with an NPU build that segments
//! (the install, or `CLEARVIDEO_NPU_DIR` naming a staged build's symlink; skipped with a message otherwise). With
//! CVV_NPU_FAULT=timeout in the environment of `cvv_seg_open`, every segmentation handle opens but fails its calls:
//! - the reopens back off 1 s, 2 s, .. apart, as after a failed open, instead of starting over at 1 s after each
//!   successful open: each failing call holds the NPU link the resident dispatches wait on, so they must stay rare;
//! - the `background` status stays `error` from the first failure on (an open is no recovery), and the resident
//!   dispatches keep working;
//! - once the session ends, the status is `available` at once.
//!
//! A test binary of its own: the variable must reach no other test's handle.

use clearvideo::look::{BackgroundMode, Look, SegmentationTiming};
use clearvideo::offline::Offline;
use clearvideo::state::BackgroundState;
use cv_gpu::{Gpu, split_mjpeg};
use std::io::sink;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const TAKE: &str = "20261206-143831";

#[test]
fn failing_segmentation_calls_back_off_although_every_reopen_succeeds() {
    let path = PathBuf::from(std::env::var_os("HOME").expect("HOME"))
        .join(format!(".cache/clearvideo/golden/{TAKE}/{TAKE}.mjpeg"));
    let data = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; render the golden fixtures with bench/golden.py", path.display()));
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap_or_else(|e| panic!("{e:#}"));
    if let BackgroundState::Unavailable(reason) = off.pipeline_mut().background_state() {
        eprintln!("SKIP: the NPU build cannot segment: {reason}");
        return;
    }
    // SAFETY: this binary runs one test, and no NPU call is in flight: the segmentation thread waits for work, and
    // reads the variable when it opens its first handle (in `settle` below) and every later one.
    unsafe { std::env::set_var("CVV_NPU_FAULT", "timeout") };
    // "current": a frame that segments waits for its call, so the call is over when the frame returns.
    let timing = SegmentationTiming::Current;
    off.pipeline_mut().set_look(&Look {
        background: BackgroundMode::Blur,
        segmentation_timing: timing,
        ..Look::default()
    });
    off.pipeline_mut().settle();

    let period = Duration::from_nanos(33_333_333);
    let start = Instant::now();
    let mut calls = Vec::new();
    let mut frame = 0;
    while calls.len() < 3 {
        assert!(start.elapsed() < Duration::from_secs(10), "only {} segmentation calls in 10 s", calls.len());
        off.frame(&gpu, frame, packets[frame % packets.len()], &mut sink(), &mut sink()).unwrap();
        if off.pipeline().seg_input(|_| ()).is_some() {
            calls.push(Instant::now());
            assert_eq!(off.pipeline().timings().seg_ms, None, "frame {frame}: a call succeeded despite the fault");
        }
        assert!(!off.pipeline().npu_down(), "frame {frame}: failing segmentation calls took the resident design down");
        if !calls.is_empty() {
            match off.pipeline_mut().background_state() {
                BackgroundState::Error(e) => assert!(e.contains("CVV_NPU_FAULT"), "frame {frame}: {e}"),
                state => panic!("frame {frame}: background {state:?} while every segmentation call fails"),
            }
        }
        frame += 1;
        std::thread::sleep((start + period * frame as u32).saturating_duration_since(Instant::now()));
    }
    let gaps: Vec<f64> = calls.windows(2).map(|w| (w[1] - w[0]).as_secs_f64()).collect();
    println!("{} failing segmentation calls in {frame} frames, {gaps:.2?} s apart", calls.len());
    // The backoff after the first failure is 1 s; after the second (its handle opened fine) it must have doubled.
    assert!(gaps[0] >= 1.0 && gaps[1] >= 2.0, "failing calls {gaps:.2?} s apart: the backoff did not grow");

    off.pipeline_mut().end_session();
    assert_eq!(off.pipeline_mut().background_state(), BackgroundState::Available, "after the session");
}
