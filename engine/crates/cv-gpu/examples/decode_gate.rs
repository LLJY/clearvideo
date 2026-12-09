//! The A3 decode gate: decode an `.mjpeg` (JPEG packets back to back) with the VA-API `Decoder`, print what the
//! driver exported and how it was imported, per-frame costs, the resident set size after frame 100 and after the
//! last frame (a per-frame leak shows as growth between the two), and optionally write the frames as rgb24.
//!
//! `cargo run --release -p cv-gpu --example decode_gate -- take.mjpeg [--loops K] [--frames N] [--out frames.rgb]`
//! `--loops` decodes the file K times over.

use cv_gpu::{Decoder, Gpu, Rgb8Out, split_mjpeg};
use std::io::Write;
use std::time::Instant;

fn percentile(v: &mut [f32], p: f64) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// VmRSS of this process in kB.
fn rss_kb() -> anyhow::Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let line = status.lines().find(|l| l.starts_with("VmRSS:")).ok_or_else(|| anyhow::anyhow!("no VmRSS"))?;
    Ok(line.split_whitespace().nth(1).unwrap_or("0").parse()?)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let input = args.next().expect("usage: decode_gate <file.mjpeg> [--loops K] [--frames N] [--out frames.rgb]");
    let (mut frames, mut loops, mut out) = (usize::MAX, 1, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--frames" => frames = args.next().unwrap().parse()?,
            "--loops" => loops = args.next().unwrap().parse()?,
            "--out" => out = Some(std::fs::File::create(args.next().unwrap())?),
            _ => panic!("unknown argument {a}"),
        }
    }
    let data = std::fs::read(&input)?;
    let jpegs = split_mjpeg(&data)?;
    let n = (jpegs.len() * loops).min(frames);

    let gpu = Gpu::new()?;
    let (w, h) = (1920, 1080);
    let mut dec = Decoder::new(&gpu, w, h)?;
    let mut rgb = Rgb8Out::new(&gpu, w, h)?;
    println!("device: {}", gpu.name());
    println!("export: {}", dec.export_info());

    let (mut sub, mut sync, mut conv, mut wall) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let mut rss_100 = None;
    for (i, j) in jpegs.iter().cycle().take(n).enumerate() {
        let t = Instant::now();
        dec.decode(&gpu, j)?;
        let img = dec.finish()?.clone();
        wall.push(t.elapsed().as_secs_f32() * 1e3);
        sub.push(dec.timings().submit_ms);
        sync.push(dec.timings().sync_ms);
        conv.push(dec.timings().convert_ms);
        if let Some(o) = out.as_mut() {
            o.write_all(rgb.convert(&gpu, &img)?)?;
        }
        if i == 0 {
            println!(
                "first frame: submit {:.2} sync {:.2} convert {:.3} wall {:.2} ms",
                sub[0], sync[0], conv[0], wall[0]
            );
        }
        if i + 1 == 100 {
            rss_100 = Some(rss_kb()?);
        }
    }
    let rss_100 = rss_100.map_or("-".to_string(), |r| format!("{r} kB"));
    println!("RSS after frame 100: {rss_100}, after frame {n}: {} kB", rss_kb()?);
    if std::env::var_os("GATE_VERBOSE").is_some() {
        println!("convert ms per frame: {:.2?}", conv);
    }
    // The first frames include driver warm-up.
    let skip = (n / 10).min(5);
    for (name, v) in [
        ("VA submit (CPU: buffers, begin/render/end)", &mut sub),
        ("VA sync (wait for the VCN job)", &mut sync),
        ("convert dispatch (GPU timestamps)", &mut conv),
        ("decode() wall total", &mut wall),
    ] {
        let mut s = v[skip..].to_vec();
        println!(
            "{name}: p50 {:.3} p99 {:.3} max {:.3} ms over {} frames",
            percentile(&mut s, 0.5),
            percentile(&mut s, 0.99),
            s.iter().cloned().fold(0.0, f32::max),
            s.len()
        );
    }
    Ok(())
}
