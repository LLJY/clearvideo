//! The background runtime through the offline path, on hardware with an NPU build that segments (the install, or
//! `CLEARVIDEO_NPU_DIR` naming a staged build's symlink; skipped with a message otherwise):
//! - the schedule: at the full rate every frame's mask is the previous frame's (one frame late); at the light rate
//!   only the frames without face detection segment and each frame gets the latest of their masks; with the
//!   background off there is no background record at all; the `background` status is `available`;
//! - image mode: a missing picture falls back to blur, a `.cvbg` is used once loaded, and its upload holds the
//!   picture's 8-bit values exactly.
//!
//! `paced_timing` (ignored: run it alone with `--ignored --nocapture`, behind the timing gate) prints per-frame
//! processing and latency, the post-chain's GPU time and the NPU call times at the camera's 30 fps, background off,
//! blurred and replaced, at both rates.

use clearvideo::look::{BackgroundMode, CVBG_H, CVBG_W, Look, Segmentation, load_cvbg};
use clearvideo::offline::Offline;
use clearvideo::state::BackgroundState;
use cv_gpu::{Gpu, download_rgb, split_mjpeg};
use serde_json::Value;
use std::io::sink;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const TAKE: &str = "20261206-143831";

fn packets() -> Vec<Vec<u8>> {
    let path = PathBuf::from(std::env::var_os("HOME").expect("HOME"))
        .join(format!(".cache/clearvideo/golden/{TAKE}/{TAKE}.mjpeg"));
    let data = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; render the golden fixtures with bench/golden.py", path.display()));
    split_mjpeg(&data).unwrap().into_iter().map(<[u8]>::to_vec).collect()
}

fn blur(segmentation: Segmentation) -> Look {
    Look { background: BackgroundMode::Blur, segmentation, ..Look::default() }
}

/// An offline pipeline whose NPU build segments, None (with a message) otherwise.
fn offline(gpu: &Gpu) -> Option<Offline> {
    let mut off = Offline::new(gpu, true).unwrap_or_else(|e| panic!("{e:#}"));
    if let BackgroundState::Unavailable(reason) = off.pipeline_mut().background_state() {
        eprintln!("SKIP: the NPU build cannot segment: {reason}");
        return None;
    }
    Some(off)
}

/// Runs `packets` from frame `first` on; the scalar records, parsed.
fn run(gpu: &Gpu, off: &mut Offline, packets: &[Vec<u8>], first: usize) -> Vec<Value> {
    let mut json = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        off.frame(gpu, first + i, p, &mut sink(), &mut json).unwrap();
    }
    std::str::from_utf8(&json).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// The (source frame, age) of a record's mask; None: no mask.
fn mask(record: &Value) -> Option<(u64, u64)> {
    let m = &record["background"]["mask"];
    (!m.is_null()).then(|| (m["frame"].as_u64().unwrap(), m["age"].as_u64().unwrap()))
}

#[test]
fn masks_follow_the_schedule_at_both_rates_and_off_does_nothing() {
    let packets = packets();
    let gpu = Gpu::new().unwrap();
    let Some(mut off) = offline(&gpu) else { return };
    assert_eq!(off.pipeline_mut().background_state(), BackgroundState::Available);

    // Full: from the second frame on, the previous frame's mask.
    off.pipeline_mut().set_look(&blur(Segmentation::Full));
    off.pipeline_mut().settle();
    let full = run(&gpu, &mut off, &packets[..30], 0);
    assert_eq!(full[0]["background"]["fill"], "blur");
    assert_eq!(mask(&full[0]), None, "the first frame has no mask yet");
    for (i, r) in full.iter().enumerate().skip(1) {
        assert_eq!(mask(r), Some((i as u64 - 1, 1)), "full rate, frame {i}");
    }
    assert!(off.pipeline().timings().seg_ms.is_some(), "the last frame uploaded a mask");

    // Light, after a stream restart (no mask, detection on the next frame): only frames without detection segment.
    off.pipeline_mut().reset();
    off.pipeline_mut().set_look(&blur(Segmentation::Light));
    let light = run(&gpu, &mut off, &packets[..30], 30);
    let mut latest = None;
    for (i, r) in light.iter().enumerate() {
        let frame = 30 + i as u64;
        assert_eq!(mask(r), latest.map(|s| (s, frame - s)), "light rate, frame {frame}");
        assert!(mask(r).is_none_or(|(_, age)| age <= 2), "frame {frame}: a mask older than 2 frames");
        if r["face_detect"] == false {
            latest = Some(frame);
        }
    }
    assert!(light.iter().filter(|r| r["face_detect"] == true).count() >= 14, "detection every second frame");

    // Off: no background work and no record of it.
    off.pipeline_mut().set_look(&Look::default());
    let plain = run(&gpu, &mut off, &packets[..4], 60);
    assert!(plain.iter().all(|r| r.get("background").is_none()), "a background record with the background off");
    assert_eq!(off.pipeline().timings().seg_ms, None);
}

/// A `.cvbg` file of a picture whose pixel (x, y) is `rgb(x, y)`.
fn cvbg(path: &std::path::Path, rgb: impl Fn(u32, u32) -> [u8; 3]) {
    let mut data = b"CVBG".to_vec();
    data.extend(1u16.to_le_bytes());
    data.extend(0u16.to_le_bytes());
    data.extend(CVBG_W.to_le_bytes());
    data.extend(CVBG_H.to_le_bytes());
    for y in 0..CVBG_H {
        for x in 0..CVBG_W {
            data.extend(rgb(x, y));
            data.push(255);
        }
    }
    std::fs::write(path, data).unwrap();
}

#[test]
fn image_mode_uses_its_picture_once_loaded_and_blur_without_one() {
    let gpu = Gpu::new().unwrap();
    let dir = std::env::temp_dir().join(format!("cv-seg-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let picture = dir.join("0123456789abcdef.cvbg");
    let rgb = |x: u32, y: u32| [(x % 256) as u8, (y % 256) as u8, ((x / 7 + y * 3) % 256) as u8];
    cvbg(&picture, rgb);

    // The upload holds the 8-bit values exactly (k / 255 through the engine's u8 conversion).
    let img = load_cvbg(&gpu, &picture).unwrap();
    let values = download_rgb(&gpu, &img).unwrap();
    let mut bad = 0;
    for (i, px) in values.as_chunks::<3>().0.iter().enumerate() {
        let want = rgb(i as u32 % CVBG_W, i as u32 / CVBG_W);
        bad += (px.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8) != want) as usize;
    }
    assert_eq!(bad, 0, "pixels of the uploaded picture differ from the file's");

    let packets = packets();
    let Some(mut off) = offline(&gpu) else { return };
    let image = |path: PathBuf| Look { background: BackgroundMode::Image, background_image: path, ..Look::default() };
    off.pipeline_mut().set_look(&image(dir.join("missing.cvbg")));
    off.pipeline_mut().settle();
    let missing = run(&gpu, &mut off, &packets[..2], 0);
    assert!(missing.iter().all(|r| r["background"]["fill"] == "blur"), "a missing picture must fall back to blur");
    off.pipeline_mut().set_look(&image(picture));
    off.pipeline_mut().settle();
    let loaded = run(&gpu, &mut off, &packets[2..4], 2);
    assert!(loaded.iter().all(|r| r["background"]["fill"] == "image"), "the loaded picture must be used");
    assert!(loaded.iter().all(|r| mask(r).is_some()), "the masks carry over a change of fill");
    std::fs::remove_dir_all(dir).unwrap();
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// p50 / p99 / max of the values, or "-" when there are none.
fn stats(mut v: Vec<f64>) -> String {
    if v.is_empty() {
        return "-".into();
    }
    let max = v.iter().copied().fold(f64::MIN, f64::max);
    format!("{:.2} / {:.2} / {:.2}", pct(&mut v, 0.5), pct(&mut v, 0.99), max)
}

#[test]
#[ignore = "timing: run alone behind the timing gate"]
fn paced_timing() {
    let packets = packets();
    let gpu = Gpu::new().unwrap();
    let Some(mut off) = offline(&gpu) else { return };
    let (warmup, frames) = (30, 300);
    let period = Duration::from_nanos(33_333_333);
    println!(
        "{TAKE}, {frames} frames at 30 fps after {warmup}; p50 / p99 / max ms (backbone and YuNet split by whether \
         segmentation ran just before them on the NPU)"
    );
    let dir = std::env::temp_dir().join(format!("cv-seg-timing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let picture = dir.join("0123456789abcdef.cvbg");
    cvbg(&picture, |x, y| [(x / 8 % 256) as u8, (y / 5 % 256) as u8, 128]);
    let image = |segmentation| Look {
        background: BackgroundMode::Image,
        segmentation,
        background_image: picture.clone(),
        ..Look::default()
    };
    for (name, look) in [
        ("off", Look::default()),
        ("blur 30 Hz", blur(Segmentation::Full)),
        ("blur 15 Hz", blur(Segmentation::Light)),
        ("image 30 Hz", image(Segmentation::Full)),
        ("image 15 Hz", image(Segmentation::Light)),
    ] {
        off.pipeline_mut().reset();
        off.pipeline_mut().set_look(&look);
        off.pipeline_mut().settle();
        let (mut processing, mut latency, mut seg, mut post) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut backbone, mut face) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
        let mut seg_before = false;
        let start = Instant::now();
        for i in 0..warmup + frames {
            let tick = start + period * i as u32;
            std::thread::sleep(tick.saturating_duration_since(Instant::now()));
            let t0 = Instant::now();
            let mut json = Vec::new();
            off.frame(&gpu, i, &packets[i % packets.len()], &mut sink(), &mut json).unwrap();
            let done = Instant::now();
            let t = off.pipeline().timings();
            if i >= warmup {
                processing.push((done - t0).as_secs_f64() * 1e3);
                latency.push((done - tick).as_secs_f64() * 1e3);
                post.push(t.post.unwrap().total() as f64);
                // The first resident dispatch after a segmentation call pays the reload: YuNet on a detection frame,
                // else the backbone.
                match t.face_ms {
                    Some(ms) => {
                        face[seg_before as usize].push(ms as f64);
                        backbone[0].push(t.backbone_ms.unwrap() as f64);
                    }
                    None => backbone[seg_before as usize].push(t.backbone_ms.unwrap() as f64),
                }
                seg.extend(t.seg_ms.map(f64::from));
            }
            // Whether this frame started a segmentation call, by the schedule: every frame at the full rate, the
            // frames without face detection at the light rate.
            let record: Value = serde_json::from_slice(&json).unwrap();
            seg_before = match look.background {
                BackgroundMode::Off => false,
                _ => look.segmentation == Segmentation::Full || record["face_detect"] == false,
            };
        }
        println!("  {name}:");
        println!("    processing        {}", stats(processing));
        println!("    latency           {}", stats(latency));
        println!("    post-chain GPU    {}", stats(post));
        println!("    backbone          {}   after seg {}", stats(backbone[0].clone()), stats(backbone[1].clone()));
        println!("    YuNet             {}   after seg {}", stats(face[0].clone()), stats(face[1].clone()));
        println!("    seg call          {}", stats(seg));
    }
    std::fs::remove_dir_all(dir).unwrap();
}
