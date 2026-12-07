//! GPU ms per stage of `PostChain::run` at 1080p after warm-up, on a golden frame with a face and an active toe
//! (`cargo test --release -p cv-post --test timing -- --nocapture`). Reports; asserts only that every stage ran.

mod common;

use common::Golden;
use cv_gpu::{Gpu, upload_rgb};
use cv_post::{GTAB_LEN, HEIGHT, LTAB_LEN, PostChain, PostParams, PostTimings, WIDTH};
use std::time::Instant;

const WARMUP: usize = 10;
const FRAMES: usize = 200;

#[test]
fn post_chain_gpu_ms() {
    let g = Golden::load("20261206-143831");
    let f = 10;
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
    let (gtab, ltab, bias) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let face = g.faces()[f].expect("frame 10 of the bright take has a face");
    let mut p = PostParams {
        gtab: &gtab[f * GTAB_LEN..(f + 1) * GTAB_LEN],
        ltab: &ltab[f * LTAB_LEN..(f + 1) * LTAB_LEN],
        bias: [bias[f * 3], bias[f * 3 + 1], bias[f * 3 + 2]],
        face: Some(face),
        sigma: g.f64s("sigma")[f] as f32,
        scene_p95: g.f64s("scene_p95")[f] as f32,
    };
    for _ in 0..WARMUP {
        chain.run(&gpu, &input, &p).unwrap();
    }

    let mut sum = PostTimings::default();
    let (mut totals, mut walls) = (Vec::with_capacity(FRAMES), Vec::with_capacity(FRAMES));
    for _ in 0..FRAMES {
        let t0 = Instant::now();
        chain.run(&gpu, &input, &p).unwrap();
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        let t = chain.timings();
        totals.push(t.total() as f64);
        for (s, v) in fields_mut(&mut sum).into_iter().zip(fields(&t)) {
            *s += v;
        }
    }
    let n = FRAMES as f32;
    let mean: Vec<f32> = fields(&sum).iter().map(|v| v / n).collect();
    let names = ["svdlut", "face_mask", "face_stat", "facetone", "luma_pct", "toe", "sharpen"];
    for (name, v) in names.iter().zip(&mean) {
        println!("{name:10} {v:.3} ms");
    }
    let pct = |v: &mut Vec<f64>, q: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q).round() as usize]
    };
    println!(
        "GPU total  mean {:.3} ms, p50 {:.3}, p99 {:.3}; wall per run p50 {:.3} ms, p99 {:.3} ({FRAMES} frames)",
        mean.iter().sum::<f32>(),
        pct(&mut totals, 0.5),
        pct(&mut totals, 0.99),
        pct(&mut walls, 0.5),
        pct(&mut walls, 0.99)
    );

    // The mask rebuild, by alternating the face box.
    let other = [face[0] + 8, face[1], face[2], face[3]];
    let mut mask = 0.0;
    for i in 0..20 {
        p.face = Some(if i % 2 == 0 { other } else { face });
        chain.run(&gpu, &input, &p).unwrap();
        mask += chain.timings().face_mask;
    }
    println!("face mask rebuild (when the box changes) {:.3} ms", mask / 20.0);
    assert!(mean.iter().enumerate().all(|(i, &v)| i == 1 || v > 0.0), "a stage did not run: {mean:?}");
}

fn fields(t: &PostTimings) -> [f32; 7] {
    [t.svdlut, t.face_mask, t.face_stat, t.facetone, t.luma_pct, t.toe, t.sharpen]
}

fn fields_mut(t: &mut PostTimings) -> [&mut f32; 7] {
    [&mut t.svdlut, &mut t.face_mask, &mut t.face_stat, &mut t.facetone, &mut t.luma_pct, &mut t.toe, &mut t.sharpen]
}
