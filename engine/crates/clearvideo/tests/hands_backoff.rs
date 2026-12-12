//! A failing hands context must back off without poisoning enhancement or background segmentation.
use clearvideo::look::{BackgroundMode, Look, Reactions, SegmentationTiming};
use clearvideo::offline::Offline;
use clearvideo::state::BackgroundState;
use cv_gpu::{Gpu, split_mjpeg};
use std::io::sink;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[test]
fn hands_failures_back_off_and_clear_when_disabled() {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let data = std::fs::read(home.join(".cache/clearvideo/golden/20261206-143831/20261206-143831.mjpeg")).unwrap();
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap();
    if let BackgroundState::Unavailable(reason) = off.pipeline_mut().reactions_state() {
        eprintln!("SKIP: hands unavailable: {reason}");
        return;
    }
    let mut look =
        Look { background: BackgroundMode::Blur, segmentation_timing: SegmentationTiming::Current, ..Look::default() };
    off.pipeline_mut().set_look(&look);
    off.pipeline_mut().settle();
    // SAFETY: one test in this binary; resident and segmentation handles have opened already. Only the hands
    // thread will open a handle after this point, and the shim captures the fault at open, not at dispatch.
    unsafe { std::env::set_var("CVV_NPU_FAULT", "timeout") };
    look.reactions = Reactions::On;
    off.pipeline_mut().set_look(&look);
    off.pipeline_mut().settle();
    let start = Instant::now();
    let mut calls = Vec::new();
    let mut frame = 0;
    while calls.len() < 3 {
        assert!(start.elapsed() < Duration::from_secs(10));
        off.frame(&gpu, frame, packets[frame % packets.len()], &mut sink(), &mut sink()).unwrap();
        let h = off.pipeline().scalars().unwrap().hands.unwrap();
        if h.sampled {
            calls.push(Instant::now());
        }
        assert!(!off.pipeline().npu_down());
        assert_eq!(off.pipeline_mut().background_state(), BackgroundState::Available);
        assert!(off.pipeline().timings().seg_ms.is_some(), "background continues");
        if frame > 0 && !calls.is_empty() {
            assert!(
                matches!(off.pipeline_mut().reactions_state(), BackgroundState::Error(e) if e.contains("CVV_NPU_FAULT"))
            );
            assert!(h.tracks.iter().all(Option::is_none));
            assert!(h.event.is_none());
        }
        frame += 1;
        std::thread::sleep(
            (start + Duration::from_nanos(33_333_333) * frame as u32).saturating_duration_since(Instant::now()),
        );
    }
    let gaps: Vec<f64> = calls.windows(2).map(|w| (w[1] - w[0]).as_secs_f64()).collect();
    println!("hands failing calls {gaps:.3?} s apart");
    assert!(gaps[0] >= 1.0 && gaps[1] >= 2.0);
    off.pipeline_mut().end_session();
    assert_eq!(off.pipeline_mut().reactions_state(), BackgroundState::Available);
    look.reactions = Reactions::Off;
    off.pipeline_mut().set_look(&look);
    assert_eq!(off.pipeline_mut().reactions_state(), BackgroundState::Available);
}
