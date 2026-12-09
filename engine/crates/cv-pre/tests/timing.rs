//! GPU ms per stage of `PreChain::run`, from its timestamps after warm-up: frames of a take decoded and run at the
//! camera cadence (30 fps), then back to back (the GPU busy, so its clock governor ramps up). Per stage and per
//! frame: mean, p50, p99; then the slow frames (total > 1.5x the median) with the stages that carry their excess
//! over each stage's median, and the GPU shader clock read from sysfs around them. Run with `--nocapture`.

mod common;

use common::{H, TAKES, W, golden};
use cv_gpu::{Decoder, Gpu, Mem};
use cv_pre::{FACE_BYTES, PreChain};
use std::time::{Duration, Instant};

/// The current shader clock in MHz (the `*` level of amdgpu's pp_dpm_sclk), if readable.
fn sclk_mhz() -> Option<u32> {
    let dir = std::fs::read_dir("/sys/class/drm").ok()?;
    for e in dir.flatten() {
        let Ok(s) = std::fs::read_to_string(e.path().join("device/pp_dpm_sclk")) else { continue };
        let line = s.lines().find(|l| l.ends_with('*'))?;
        return line.split_whitespace().nth(1)?.trim_end_matches(['*', ' ']).trim_end_matches("Mhz").parse().ok();
    }
    None
}

fn pct(sorted: &[f64], p: usize) -> f64 {
    sorted[(sorted.len() * p / 100).min(sorted.len() - 1)]
}

fn measure(gpu: &Gpu, dec: &mut Decoder, chain: &mut PreChain, packets: &[Vec<u8>], paced: bool) {
    let (frames, warmup) = (300, 30);
    let mut labels: Vec<&'static str> = Vec::new();
    // per frame: ms per stage (in `labels` order; a label in both submissions is summed), total, sclk
    let mut rows: Vec<(Vec<f64>, f64, Option<u32>)> = Vec::new();
    let face = gpu.buffer(FACE_BYTES, Mem::Readback).unwrap();
    chain.reset();
    let start = Instant::now();
    for i in 0..frames {
        let img = dec.decode(gpu, &packets[i % packets.len()]).unwrap();
        chain.run(gpu, img, Some(&face)).unwrap();
        if i >= warmup {
            let mut per = vec![0.0; labels.len()];
            let mut total = 0.0;
            for ts in chain.timestamps().iter().flatten() {
                total += ts[ts.len() - 1].1 as f64;
                for w in ts.windows(2) {
                    let k = labels.iter().position(|l| *l == w[1].0).unwrap_or_else(|| {
                        labels.push(w[1].0);
                        per.push(0.0);
                        labels.len() - 1
                    });
                    per[k] += (w[1].1 - w[0].1) as f64;
                }
            }
            rows.push((per, total, sclk_mhz()));
        }
        if paced {
            let due = start + Duration::from_micros(33_333 * (i as u64 + 1));
            if let Some(d) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(d);
            }
        }
    }
    let n = rows.len();
    let stage = |k: usize| {
        let mut v: Vec<f64> = rows.iter().map(|r| r.0.get(k).copied().unwrap_or(0.0)).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let mut totals: Vec<f64> = rows.iter().map(|r| r.1).collect();
    totals.sort_by(f64::total_cmp);
    println!("  {}: {n} frames after {warmup} warm-up", if paced { "30 fps" } else { "back to back" });
    println!("    GPU ms per stage, mean / p50 / p99:");
    let mut medians = Vec::new();
    for (k, l) in labels.iter().enumerate() {
        let v = stage(k);
        medians.push(pct(&v, 50));
        println!("      {l:<13} {:.3} / {:.3} / {:.3}", v.iter().sum::<f64>() / n as f64, pct(&v, 50), pct(&v, 99));
    }
    let med = pct(&totals, 50);
    println!(
        "    GPU ms per frame: mean {:.3}, p50 {med:.3}, p99 {:.3}, max {:.3}",
        totals.iter().sum::<f64>() / n as f64,
        pct(&totals, 99),
        totals[n - 1]
    );
    let mut clocks: Vec<u32> = rows.iter().filter_map(|r| r.2).collect();
    clocks.sort();
    if !clocks.is_empty() {
        println!(
            "    sclk after each frame: p1 {} MHz, p50 {} MHz",
            clocks[clocks.len() / 100],
            clocks[clocks.len() / 2]
        );
    }
    // Slow frames: where is their excess? Spread over every stage = the whole GPU ran slow (clock, other queues);
    // in one stage = that dispatch.
    let slow: Vec<&(Vec<f64>, f64, Option<u32>)> = rows.iter().filter(|r| r.1 > 1.5 * med).collect();
    println!("    slow frames (> 1.5x p50): {} of {n}", slow.len());
    for r in slow.iter().take(8) {
        let excess: Vec<String> = labels
            .iter()
            .enumerate()
            .filter_map(|(k, l)| {
                let x = r.0.get(k).copied().unwrap_or(0.0) - medians[k];
                (x > 0.1).then(|| format!("{l} +{x:.2}"))
            })
            .collect();
        let clk = r.2.map_or(String::from("?"), |c| c.to_string());
        println!("      total {:.2} ms, sclk {clk} MHz: {}", r.1, excess.join(", "));
    }
}

#[test]
fn gpu_ms_per_stage() {
    let g = golden(TAKES[0]);
    let packets = g.packets();
    let gpu = Gpu::new().unwrap();
    let mut dec = Decoder::new(&gpu, W, H).unwrap();
    let mut chain = PreChain::new(&gpu).unwrap();
    println!("{} (GPU queue priority: {})", g.take, if gpu.high_priority() { "HIGH" } else { "default" });
    measure(&gpu, &mut dec, &mut chain, &packets, true);
    measure(&gpu, &mut dec, &mut chain, &packets, false);
}
