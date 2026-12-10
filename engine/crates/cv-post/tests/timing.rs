//! GPU ms per stage of `PostChain::run_packed` into YUYV (the live path: the last pass toes, sharpens and packs) at
//! 1080p after warm-up, on a golden frame with a face and an active toe (`cargo test --release -p cv-post --test
//! timing -- --nocapture`); and of the background passes. Reports; asserts only that every stage ran.

mod common;

use common::{Golden, ellipse_mask, one_face, uniform_flow};
use cv_gpu::{Gpu, Image, PackOut, YuyvOut, upload_rgb};
use cv_post::{
    Background, CompositorTimings, Edge, FaceSlot, Fill, GTAB_LEN, HEIGHT, LTAB_LEN, LookParams, Mask, PostChain,
    PostParams, PostTimings, WIDTH,
};
use std::time::Instant;

const WARMUP: usize = 10;
const FRAMES: usize = 200;

#[test]
fn post_chain_gpu_ms() {
    let g = Golden::load("20261206-143831");
    let f = 10;
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
    let (gtab, ltab, bias) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let face = g.faces()[f].expect("frame 10 of the bright take has a face");
    let mut p = PostParams {
        gtab: &gtab[f * GTAB_LEN..(f + 1) * GTAB_LEN],
        ltab: &ltab[f * LTAB_LEN..(f + 1) * LTAB_LEN],
        bias: [bias[f * 3], bias[f * 3 + 1], bias[f * 3 + 2]],
        faces: one_face(Some(face)),
        sigma: g.f64s("sigma")[f] as f32,
        scene_p95: g.f64s("scene_p95")[f] as f32,
        background: None,
    };
    for _ in 0..WARMUP {
        run(&mut chain, &gpu, &input, &p, &mut yuyv);
    }

    let mut sum = PostTimings::default();
    let (mut totals, mut walls) = (Vec::with_capacity(FRAMES), Vec::with_capacity(FRAMES));
    for _ in 0..FRAMES {
        let t0 = Instant::now();
        run(&mut chain, &gpu, &input, &p, &mut yuyv);
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        let t = chain.timings();
        totals.push(t.total() as f64);
        for (s, v) in fields_mut(&mut sum).into_iter().zip(fields(&t)) {
            *s += v;
        }
    }
    let n = FRAMES as f32;
    let mean: Vec<f32> = fields(&sum).iter().map(|v| v / n).collect();
    let names = ["face_mask", "face_stat", "anchor_pct", "facetone", "sharpen"];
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
        p.faces = one_face(Some(if i % 2 == 0 { other } else { face }));
        run(&mut chain, &gpu, &input, &p, &mut yuyv);
        mask += chain.timings().face_mask;
    }
    println!("face mask rebuild (when the box changes) {:.3} ms", mask / 20.0);
    assert!(mean.iter().enumerate().all(|(i, &v)| i == 0 || v > 0.0), "a stage did not run: {mean:?}");
}

/// GPU ms by the number of faces (0 to 4) on the 4-face frame of the multi-face take `multi-synth-c`: the stages that
/// scale with it (the face masks when their boxes change, the face-core histograms, the tone pass's mask taps) and the
/// total, steady state and with every box moving (all masks rebuilt).
#[test]
fn post_chain_gpu_ms_per_face() {
    let g = Golden::load("multi-synth-c");
    let f = g.spatial[g.spatial.len() / 2];
    let m = g.multi();
    let all = m.slots(f);
    assert_eq!(all.iter().flatten().count(), 4, "frame {f} of multi-synth-c holds four faces");
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
    let (gtab, ltab, bias) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let mut p = PostParams {
        gtab: &gtab[f * GTAB_LEN..(f + 1) * GTAB_LEN],
        ltab: &ltab[f * LTAB_LEN..(f + 1) * LTAB_LEN],
        bias: [bias[f * 3], bias[f * 3 + 1], bias[f * 3 + 2]],
        faces: [None; 4],
        sigma: g.f64s("sigma")[f] as f32,
        scene_p95: g.f64s("scene_p95")[f] as f32,
        background: None,
    };
    println!("faces  steady total  face_stat  facetone | masks moving: total  face_mask   (GPU ms, mean of {FRAMES})");
    let mut steady = Vec::new();
    for n in 0..=4 {
        p.faces = std::array::from_fn(|i| if i < n { all[i] } else { None });
        for _ in 0..WARMUP {
            run(&mut chain, &gpu, &input, &p, &mut yuyv);
        }
        let (mut total, mut stat, mut tone) = (0.0, 0.0, 0.0);
        for _ in 0..FRAMES {
            run(&mut chain, &gpu, &input, &p, &mut yuyv);
            let t = chain.timings();
            (total, stat, tone) = (total + t.total(), stat + t.face_stat, tone + t.facetone);
        }
        let moved = |shift: u32| {
            p.faces.map(|f| f.map(|f| FaceSlot { rect: [f.rect[0] + shift, f.rect[1], f.rect[2], f.rect[3]], ..f }))
        };
        let (mut total_m, mut mask_m) = (0.0, 0.0);
        for i in 0..FRAMES {
            let q = PostParams { gtab: p.gtab, ltab: p.ltab, bias: p.bias, faces: moved(8 * (i as u32 % 2)), ..p };
            run(&mut chain, &gpu, &input, &q, &mut yuyv);
            let t = chain.timings();
            (total_m, mask_m) = (total_m + t.total(), mask_m + t.face_mask);
        }
        let k = FRAMES as f32;
        println!(
            "{n}      {:>12.3}  {:>9.3}  {:>8.3} |               {:>12.3}  {:>9.3}",
            total / k,
            stat / k,
            tone / k,
            total_m / k,
            mask_m / k
        );
        steady.push(total / k);
    }
    println!(
        "steady-state GPU ms added per face (1 to 4 faces, against no face): {:.3?}",
        (1..=4).map(|n| (steady[n] - steady[0]) / n as f32).collect::<Vec<_>>()
    );
}

/// GPU ms of the background passes and of the final pass (toe, sharpen, composite, YUYV), mean of `FRAMES` after
/// warm-up, on the frame of `post_chain_gpu_ms` with a new mask (an ellipse) every frame and a flow: Off, Blur at the
/// default step and at the widest kernel (step 2), Blur at the edge's widest box (step 2: radius 4), and Image.
#[test]
fn background_gpu_ms() {
    let g = Golden::load("20261206-143831");
    let f = 10;
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let pre = g.spatial(f, "pre");
    let input = upload_rgb(&gpu, &pre, WIDTH, HEIGHT).unwrap();
    let picture = upload_rgb(&gpu, &pre.iter().map(|v| 1.0 - v).collect::<Vec<_>>(), WIDTH, HEIGHT).unwrap();
    let masks = [0.0, 4.0].map(|dx| ellipse_mask(&gpu, dx));
    let flow = uniform_flow(&gpu, 2.5, -1.0);
    let (gtab, ltab, bias) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let face = g.faces()[f].expect("frame 10 of the bright take has a face");
    let soft = Edge { eps: 1.6e-2, radius: 4, lo: 0.0, k: 1.0 };
    let configs: [(&str, Option<bool>, i8, Edge); 5] = [
        ("off", None, 0, Edge::default()),
        ("blur 0", Some(false), 0, Edge::default()),
        ("blur 2", Some(false), 2, Edge::default()),
        ("blur 0, edge 2", Some(false), 0, soft),
        ("image", Some(true), 0, Edge::default()),
    ];
    println!(
        "GPU ms, mean of {FRAMES} frames: {:<14} {:>10} {:>8} {:>8} {:>9} {:>7} {:>7} {:>12} {:>10}",
        "", "mask_state", "guide_lo", "guide_ab", "blur_down", "blur_h", "blur_v", "final pass", "post total"
    );
    let mut frame = 0u64;
    for (name, image, blur, edge) in configs {
        chain.set_look(&LookParams { edge, ..LookParams::default() });
        let (mut bg, mut last, mut total) = (CompositorTimings::default(), 0.0, 0.0);
        for i in 0..WARMUP + FRAMES {
            let background = image.map(|image| Background {
                fill: if image { Fill::Image(&picture) } else { Fill::Blur },
                blur,
                mask: frame.checked_sub(1).map(|m| Mask { image: &masks[m as usize % 2], frame: m, age: 1 }),
                previous: None,
                flow: Some(&flow),
                frame,
                ts_ns: frame * 1_000_000_000 / 30,
            });
            frame += 1;
            let p = PostParams {
                gtab: &gtab[f * GTAB_LEN..(f + 1) * GTAB_LEN],
                ltab: &ltab[f * LTAB_LEN..(f + 1) * LTAB_LEN],
                bias: [bias[f * 3], bias[f * 3 + 1], bias[f * 3 + 2]],
                faces: one_face(Some(face)),
                sigma: g.f64s("sigma")[f] as f32,
                scene_p95: g.f64s("scene_p95")[f] as f32,
                background,
            };
            run(&mut chain, &gpu, &input, &p, &mut yuyv);
            if i >= WARMUP {
                let t = chain.timings();
                let b = t.background;
                for (s, v) in [
                    (&mut bg.mask_state, b.mask_state),
                    (&mut bg.guide_lo, b.guide_lo),
                    (&mut bg.guide_ab, b.guide_ab),
                    (&mut bg.blur_down, b.blur_down),
                    (&mut bg.blur_h, b.blur_h),
                    (&mut bg.blur_v, b.blur_v),
                ] {
                    *s += v / FRAMES as f32;
                }
                last += t.sharpen / FRAMES as f32;
                total += t.total() / FRAMES as f32;
            }
        }
        println!(
            "GPU ms, mean of {FRAMES} frames: {name:<14} {:>10.3} {:>8.3} {:>8.3} {:>9.3} {:>7.3} {:>7.3} {last:>12.3} \
             {total:>10.3}",
            bg.mask_state, bg.guide_lo, bg.guide_ab, bg.blur_down, bg.blur_h, bg.blur_v
        );
        let ran = [bg.mask_state, bg.guide_lo, bg.guide_ab].iter().all(|&v| v > 0.0)
            && (image != Some(false) || [bg.blur_down, bg.blur_h, bg.blur_v].iter().all(|&v| v > 0.0));
        assert!(image.is_none() || ran, "{name}: a background pass did not run: {bg:?}");
    }
}

fn run(chain: &mut PostChain, gpu: &Gpu, input: &Image, p: &PostParams, yuyv: &mut YuyvOut) {
    let out = PackOut::Yuyv(yuyv);
    chain.run_packed(gpu, input, p, &out).unwrap();
    std::hint::black_box(out.packed()[0]);
}

fn fields(t: &PostTimings) -> [f32; 5] {
    [t.face_mask, t.face_stat, t.anchor_pct, t.facetone, t.sharpen]
}

fn fields_mut(t: &mut PostTimings) -> [&mut f32; 5] {
    [&mut t.face_mask, &mut t.face_stat, &mut t.anchor_pct, &mut t.facetone, &mut t.sharpen]
}
