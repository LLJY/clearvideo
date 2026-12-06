//! Capture live frames for a few seconds (or until SIGINT/SIGTERM) and print stream statistics.
//!
//! `cargo run --release -p cv-camera --example capture -- [--dev /dev/video0] [--seconds 5] [--out take.mjpeg]`
//! `--out` writes the JPEG packets back to back, the format of the golden `.mjpeg` files.

use cv_camera::Camera;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() -> io::Result<()> {
    let mut dev = PathBuf::from("/dev/video0");
    let mut seconds = 5.0f64;
    let mut out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--dev" => dev = value().into(),
            "--seconds" => seconds = value().parse().expect("--seconds takes a number"),
            "--out" => out = Some(value().into()),
            _ => panic!("unknown argument {a}"),
        }
    }
    let mut out = out.map(std::fs::File::create).transpose()?;

    let mut cam = Camera::open(&dev)?;
    let t0 = Instant::now();
    let (mut frames, mut gaps, mut bytes) = (0u64, 0u64, 0u64);
    let (mut last_seq, mut first_ts, mut last_ts) = (None::<u32>, 0u64, 0u64);
    let mut interrupted = false;
    while t0.elapsed() < Duration::from_secs_f64(seconds) {
        let f = match cam.next_frame() {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                interrupted = true;
                break;
            }
            Err(e) => return Err(e),
        };
        if let Some(s) = last_seq {
            gaps += u64::from(f.sequence.wrapping_sub(s).saturating_sub(1));
        }
        last_seq = Some(f.sequence);
        if frames == 0 {
            first_ts = f.ts_ns;
        }
        last_ts = f.ts_ns;
        frames += 1;
        bytes += f.jpeg.len() as u64;
        if let Some(o) = out.as_mut() {
            o.write_all(f.jpeg)?;
        }
    }
    let span = (last_ts - first_ts) as f64 / 1e9;
    println!(
        "frames {frames} gaps {gaps} jpeg_avg {:.0} B fps {:.2} (ts span {span:.2} s) interrupted {interrupted}",
        bytes as f64 / frames.max(1) as f64,
        frames.saturating_sub(1) as f64 / span.max(1e-9),
    );
    Ok(())
}
