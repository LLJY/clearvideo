//! Hands must preserve mask age in every background schedule, including live rate/on/off changes.
use clearvideo::look::{BackgroundMode, Look, Reactions, Segmentation, SegmentationTiming};
use clearvideo::offline::Offline;
use clearvideo::state::BackgroundState;
use cv_gpu::{Gpu, split_mjpeg};
use std::io::sink;
use std::path::PathBuf;

#[test]
fn hand_samples_preserve_background_schedule_and_live_look_changes() {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let data = std::fs::read(home.join(".cache/clearvideo/golden/20261206-143831/20261206-143831.mjpeg")).unwrap();
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap();
    if let BackgroundState::Unavailable(reason) = off.pipeline_mut().reactions_state() {
        eprintln!("SKIP: hands unavailable: {reason}");
        return;
    }
    let has_seg = off.pipeline_mut().background_state() == BackgroundState::Available;
    let mut index = 0;
    for (mode, rate, timing) in [
        (BackgroundMode::Off, Segmentation::Full, SegmentationTiming::Previous),
        (BackgroundMode::Blur, Segmentation::Full, SegmentationTiming::Previous),
        (BackgroundMode::Blur, Segmentation::Full, SegmentationTiming::Current),
        (BackgroundMode::Blur, Segmentation::Light, SegmentationTiming::Previous),
        (BackgroundMode::Blur, Segmentation::Light, SegmentationTiming::Current),
    ] {
        let mut look = Look {
            background: mode,
            segmentation: rate,
            segmentation_timing: timing,
            reactions: Reactions::On,
            ..Look::default()
        };
        off.pipeline_mut().reset();
        off.pipeline_mut().set_look(&look);
        off.pipeline_mut().settle();
        let (mut latest, mut pending) = (None, None);
        let mut samples = 0;
        for j in 0..32 {
            if j == 8 {
                look.reactions_rate = toml::from_str::<Look>("reactions_rate = 15").unwrap().reactions_rate;
                off.pipeline_mut().set_look(&look);
            }
            off.frame(&gpu, index, packets[index % packets.len()], &mut sink(), &mut sink()).unwrap();
            let s = off.pipeline().scalars().unwrap();
            let hands = s.hands.unwrap();
            samples += usize::from(hands.sampled);
            if j == 0 || j == 8 {
                assert!(hands.sampled, "new stream or rate must sample immediately");
            }
            assert!(!off.pipeline().npu_down());
            if mode != BackgroundMode::Off && has_seg {
                if let Some(p) = pending.take() {
                    latest = Some(p);
                }
                let segment = rate == Segmentation::Full || s.detection.is_some();
                if segment {
                    match timing {
                        SegmentationTiming::Previous => pending = Some(index as u64),
                        SegmentationTiming::Current => latest = Some(index as u64),
                    }
                }
                let expected = latest.map(|f| (f, index as u64 - f));
                assert_eq!(s.background.unwrap().mask, expected, "{rate:?}/{timing:?}, frame {index}");
            }
            index += 1;
        }
        assert!(samples >= 2);
        look.reactions = Reactions::Off;
        off.pipeline_mut().set_look(&look);
        off.frame(&gpu, index, packets[0], &mut sink(), &mut sink()).unwrap();
        index += 1;
        assert!(off.pipeline().scalars().unwrap().hands.is_none());
        assert_eq!(off.pipeline_mut().reactions_state(), BackgroundState::Available);
    }
}
