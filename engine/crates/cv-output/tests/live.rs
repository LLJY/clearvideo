//! Live validation against the real `ClearVideo` v4l2loopback device (needs engine/setup/loopback/install.sh,
//! ffmpeg and v4l-utils). Run with:
//!
//! `cargo test --release -p cv-output --test live -- --ignored --nocapture`
//!
//! A writer thread paces a moving test pattern at 30 fps while the main thread starts `ffmpeg -f v4l2`
//! on /dev/video42 and records it. Checks: captured frames are bit-exact copies of the written ones,
//! `consumers_active` flips true when ffmpeg starts and false after it exits, and the colour metadata
//! the capture side sees is SMPTE 170M / limited range. The `write()` cost per frame is reported.

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cv_output::Loopback;

const W: usize = 1920;
const H: usize = 1080;
const FPS: u32 = 30;
/// Distinct pattern frames, cycled; the frame index is also encoded in the first eight luma samples.
const PATTERNS: usize = 32;
const CAPTURED: usize = 30;

/// Moving diagonal luma ramp with drifting chroma, limited range. Samples 0..8 carry `m` in binary
/// (16 = 0, 235 = 1) so a captured frame identifies which written frame it is.
fn pattern(m: usize) -> Vec<u8> {
    let mut f = vec![0u8; W * H * 2];
    for y in 0..H {
        let row = &mut f[y * W * 2..(y + 1) * W * 2];
        let u = 128 + ((y + 3 * m) % 64) as i32 - 32;
        for (px, chunk) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let x = px * 2;
            let v = 128 + ((px + 5 * m) % 64) as i32 - 32;
            chunk[0] = (16 + (x + 2 * y + 12 * m) % 220) as u8;
            chunk[1] = u as u8;
            chunk[2] = (16 + (x + 1 + 2 * y + 12 * m) % 220) as u8;
            chunk[3] = v as u8;
        }
    }
    for bit in 0..8 {
        f[2 * bit] = if m >> bit & 1 == 1 { 235 } else { 16 };
    }
    f
}

fn decode_marker(frame: &[u8]) -> usize {
    (0..8).fold(0, |m, bit| m | usize::from(frame[2 * bit] > 126) << bit)
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let sq: u64 = a.iter().zip(b).map(|(&x, &y)| u64::from(x.abs_diff(y)).pow(2)).sum();
    if sq == 0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 * a.len() as f64 / sq as f64).log10() }
}

struct WriterLog {
    /// (seconds since test start, consumers_active) for every drained event, plus the initial state.
    events: Vec<(f64, bool)>,
    /// write() duration and the consumer state when it was issued.
    writes: Vec<(Duration, bool)>,
}

fn stats(label: &str, mut d: Vec<Duration>) {
    if d.is_empty() {
        println!("write() {label}: no samples");
        return;
    }
    d.sort();
    let us = |x: Duration| x.as_secs_f64() * 1e6;
    let mean = d.iter().map(|&x| us(x)).sum::<f64>() / d.len() as f64;
    println!(
        "write() {label}: n={} mean={mean:.0}us p50={:.0}us p99={:.0}us max={:.0}us",
        d.len(),
        us(d[d.len() / 2]),
        us(d[(d.len() * 99 / 100).min(d.len() - 1)]),
        us(*d.last().unwrap())
    );
}

/// Both live tests drive the one device; the harness would otherwise run them in parallel.
static DEVICE: Mutex<()> = Mutex::new(());

#[test]
#[ignore = "needs the ClearVideo loopback device, ffmpeg and v4l2-ctl"]
fn pattern_roundtrip_and_demand_events() {
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let t0 = Instant::now();
    let patterns: Arc<Vec<Vec<u8>>> = Arc::new((0..PATTERNS).map(pattern).collect());
    let stop = Arc::new(AtomicBool::new(false));

    let writer = {
        let (patterns, stop) = (patterns.clone(), stop.clone());
        thread::spawn(move || -> WriterLog {
            let mut lb = Loopback::open("ClearVideo", W as u32, H as u32, FPS).expect("open");
            let mut log = WriterLog {
                events: vec![(t0.elapsed().as_secs_f64(), lb.consumers_active().unwrap())],
                writes: vec![],
            };
            let mut active = log.events[0].1;
            let write = |lb: &mut Loopback, k: usize, active: bool, log: &mut WriterLog| {
                let s = Instant::now();
                lb.write_frame(&patterns[k % PATTERNS]).expect("write_frame");
                log.writes.push((s.elapsed(), active));
            };
            // Unpaced burst: pure write() cost with no reader attached.
            for k in 0..200 {
                write(&mut lb, k, false, &mut log);
            }
            let period = Duration::from_secs_f64(1.0 / f64::from(FPS));
            let mut next = Instant::now();
            let mut k = 0;
            while !stop.load(Ordering::Relaxed) {
                // Sleep until the next frame slot, waking early for demand events.
                while let Some(left) = next.checked_duration_since(Instant::now()) {
                    if lb.wait_demand(Some(left)).expect("poll") {
                        active = lb.consumers_active().expect("consumers_active");
                        log.events.push((t0.elapsed().as_secs_f64(), active));
                    }
                }
                write(&mut lb, k, active, &mut log);
                k += 1;
                next += period;
            }
            log
        })
    };

    thread::sleep(Duration::from_millis(1500));

    let fmt = Command::new("v4l2-ctl").args(["-d", "/dev/video42", "--get-fmt-video"]).output().expect("v4l2-ctl");
    let fmt = String::from_utf8_lossy(&fmt.stdout).into_owned();
    println!("{fmt}");
    for needle in ["YUYV", "1920/1080", "SMPTE 170M", "Limited Range"] {
        assert!(fmt.contains(needle), "v4l2-ctl format lacks {needle:?}");
    }

    let spawn = t0.elapsed().as_secs_f64();
    let ff = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "v4l2",
            "-input_format",
            "yuyv422",
            "-video_size",
            "1920x1080",
        ])
        .args(["-framerate", "30", "-i", "/dev/video42", "-frames:v", &CAPTURED.to_string()])
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuyv422", "-"])
        .output()
        .expect("ffmpeg");
    let exited = t0.elapsed().as_secs_f64();
    assert!(ff.status.success(), "ffmpeg failed: {}", String::from_utf8_lossy(&ff.stderr));

    thread::sleep(Duration::from_millis(1000));
    stop.store(true, Ordering::Relaxed);
    let log = writer.join().expect("writer thread");

    println!("ffmpeg spawned at {spawn:.3}s, exited at {exited:.3}s");
    for (t, a) in &log.events {
        println!("event t={t:.3}s consumers_active={a}");
    }
    stats("idle burst (no reader)", log.writes[..200].iter().map(|w| w.0).collect());
    stats("paced, no reader", log.writes[200..].iter().filter(|w| !w.1).map(|w| w.0).collect());
    stats("paced, ffmpeg reading", log.writes[200..].iter().filter(|w| w.1).map(|w| w.0).collect());

    let frame_len = W * H * 2;
    assert_eq!(ff.stdout.len(), CAPTURED * frame_len, "ffmpeg output size");
    let mut exact = 0;
    let mut markers = vec![];
    for (i, got) in ff.stdout.chunks_exact(frame_len).enumerate() {
        let m = decode_marker(got);
        markers.push(m);
        let want = &patterns[m % PATTERNS];
        if got == want.as_slice() {
            exact += 1;
        } else {
            println!("frame {i} (marker {m}) differs: PSNR {:.2} dB", psnr(got, want));
        }
    }
    println!(
        "captured frames matching the written pattern exactly: {exact}/{CAPTURED} (PSNR inf); markers {markers:?}"
    );
    assert_eq!(exact, CAPTURED);

    // Event log: starts false, goes true after ffmpeg started, ends false after it exited.
    assert!(!log.events[0].1, "a reader was already active before the test");
    let first_true = log.events.iter().find(|e| e.1).expect("no active event while ffmpeg read");
    assert!(first_true.0 >= spawn, "active event at {:.3}s precedes ffmpeg spawn", first_true.0);
    let last = log.events.last().unwrap();
    assert!(!last.1 && last.0 > first_true.0, "no inactive event after the reader exited");
    assert!(last.0 < exited + 0.5, "inactive event arrived {:.3}s after ffmpeg exit", last.0 - exited);
}

/// 30 fps-paced `write()` cost over 10 s with no reader, then 10 s with an ffmpeg reader decoding to null.
/// The plan switches to mmap streaming only if this exceeds 1 ms per frame.
#[test]
#[ignore = "needs the ClearVideo loopback device and ffmpeg"]
fn write_cost_per_frame() {
    const N: usize = 300;
    let patterns: Vec<Vec<u8>> = (0..PATTERNS).map(pattern).collect();
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let mut lb = Loopback::open("ClearVideo", W as u32, H as u32, FPS).expect("open");
    let period = Duration::from_secs_f64(1.0 / f64::from(FPS));
    let paced = |lb: &mut Loopback| -> Vec<Duration> {
        let mut next = Instant::now();
        (0..N)
            .map(|k| {
                if let Some(left) = next.checked_duration_since(Instant::now()) {
                    thread::sleep(left);
                }
                next += period;
                let s = Instant::now();
                lb.write_frame(&patterns[k % PATTERNS]).expect("write_frame");
                s.elapsed()
            })
            .collect()
    };
    let idle = paced(&mut lb);
    stats("30 fps paced, no reader", idle);

    let mut ff = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "v4l2",
            "-input_format",
            "yuyv422",
            "-video_size",
            "1920x1080",
        ])
        .args(["-framerate", "30", "-i", "/dev/video42", "-f", "null", "-"])
        .spawn()
        .expect("ffmpeg");
    thread::sleep(Duration::from_millis(500));
    let busy = paced(&mut lb);
    assert!(lb.consumers_active().unwrap(), "ffmpeg should be an active consumer");
    stats("30 fps paced, ffmpeg reading", busy);
    ff.kill().unwrap();
    ff.wait().unwrap();
    thread::sleep(Duration::from_millis(100));
    assert!(!lb.consumers_active().unwrap(), "consumer must be gone after ffmpeg is killed");
}
