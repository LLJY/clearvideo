//! The whole `PreChain` over every frame of each take (and of the denoise look fixtures), fed from `<take>.mjpeg`
//! through cv-gpu's `Decoder`: pre-output temporal noise vs golden, nlf/rej after frame 10, PSNR vs the golden pre output at the spatial
//! frames, GPU ms per stage. Writes the fan take's pre outputs of frames 50-59 (rgb24) to ~/.cache/clearvideo/b1/
//! for `tools/ghost_sheet.py`. Run with `--nocapture` for the numbers.

mod common;

use common::{
    DENOISE_FIXTURES, DENOISE_TAKE, Golden, H, TAKES, W, frame_noise, golden, golden_in, max_abs_u8, out_dir, psnr,
};
use cv_gpu::{Decoder, Gpu, Mem, Rgb8Out, download_rgb};
use cv_pre::{DenoiseParams, FACE_BYTES, PreChain, RGB224_BYTES};

const WARMUP: usize = 5;
/// The scene p95 differs from the golden's by the decoder's difference (VA-API vs ffmpeg: about 1 DN of luma, 0.004
/// in sRGB [0, 1]); the stage test compares it to 0.2 % on the golden luma itself.
const SCENE_P95_TOL: f64 = 0.005;
/// Below this golden mean noise (DN) the output's frame-to-frame difference is a few flipped u8 levels (the
/// lights-off take: 0.04 DN, bimodal 0.7x / 1.25x of the golden from frame to frame at an unchanged mean): the
/// per-frame ratio is then not a measurement, and the mean (within 20 %) is what is compared.
const PER_FRAME_MIN_NOISE: f64 = 0.1;
const GHOST_TAKE: &str = "20261206-145214";
const GHOST_FRAMES: std::ops::Range<usize> = 50..60;

fn rel(a: f32, b: f32) -> f64 {
    (a as f64 / b as f64 - 1.0).abs()
}

#[test]
fn pre_chain_on_takes() {
    let gpu = Gpu::new().unwrap();
    let mut dec = Decoder::new(&gpu, W, H).unwrap();
    let mut chain = PreChain::new(&gpu).unwrap();
    let mut face = gpu.buffer(FACE_BYTES, Mem::Readback).unwrap();
    let mut rgb8 = Rgb8Out::new(&gpu, W, H).unwrap();
    let mut failures = Vec::new();
    // The three takes under the shipped denoise, then the denoise look fixtures under the numbers they were rendered
    // with (20 frames, so the calibration after frame 10 is compared too).
    let mut cases: Vec<(String, Golden, DenoiseParams)> =
        TAKES.iter().map(|t| (t.to_string(), golden(t), DenoiseParams::default())).collect();
    for dir in DENOISE_FIXTURES {
        let g = golden_in(dir, DENOISE_TAKE);
        let look = g.denoise();
        assert_ne!(look, DenoiseParams::default(), "{dir}: the fixture holds the shipped denoise");
        cases.push((format!("{DENOISE_TAKE} a_max {}", look.a_max), g, look));
    }
    for (take, g, look) in cases {
        chain.reset();
        chain.set_denoise(look);
        let (nlf_a, rej_a, sigma) = (g.f32s("nlf_after"), g.f32s("rej_after"), g.f64s("sigma"));
        let scene = g.f64s("scene_p95");
        let (an_u8, det) = (g.u8s("an224_u8"), g.u8s("det_luma"));
        let golden_noise = g.f64s("pre_noise");
        let mut noise = Vec::new();
        let mut prev: Option<Vec<u8>> = None;
        let (mut worst_nlf, mut worst_rej, mut worst_sigma, mut worst_scene) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut an_max, mut face_max) = (0u8, 0u8);
        let mut stage_ms: Vec<(&'static str, f64)> = Vec::new();
        let mut timed = 0usize;
        let mut spatial = Vec::new();
        for (i, pkt) in g.packets().iter().enumerate() {
            let img = dec.decode(&gpu, pkt).unwrap();
            let out = chain.run(&gpu, img, Some(&face)).unwrap();
            an_max = an_max.max(max_abs_u8(out.rgb224, &an_u8[i * RGB224_BYTES..(i + 1) * RGB224_BYTES]));
            face_max = face_max.max(max_abs_u8(face.mapped(), &det[i * FACE_BYTES..(i + 1) * FACE_BYTES]));
            let rs = rel(out.sigma, sigma[i] as f32);
            if rs.is_nan() {
                failures.push(format!("{take} f{i:02}: published sigma {} vs golden {}", out.sigma, sigma[i]));
            }
            worst_sigma = worst_sigma.max(rs);
            // the scene p95 (the face lift's fade input)
            let ps = (out.scene_p95 as f64 - scene[i]).abs();
            if !(0.0..=SCENE_P95_TOL).contains(&ps) {
                failures.push(format!("{take} f{i:02}: scene p95 {} vs golden {}", out.scene_p95, scene[i]));
            }
            worst_scene = worst_scene.max(ps);
            if g.spatial.contains(&i) {
                let p = psnr(&download_rgb(&gpu, out.image).unwrap(), &g.sp(i, "pre"));
                if p.is_nan() {
                    failures.push(format!("{take} f{i:02}: PSNR vs golden pre is NaN"));
                }
                spatial.push(format!("f{i:02} {p:.1} dB"));
            }
            let u8s = rgb8.convert(&gpu, out.image).unwrap().to_vec();
            if take == GHOST_TAKE && GHOST_FRAMES.contains(&i) {
                std::fs::write(out_dir().join(format!("pre_{i:02}.rgb")), &u8s).unwrap();
            }
            if let Some(p) = &prev {
                noise.push(frame_noise(p, &u8s));
            }
            prev = Some(u8s);
            if i >= 10 {
                let c = chain.calib();
                let (gn, gr) = (Golden::band8(&nlf_a, i), Golden::band8(&rej_a, i));
                for b in 0..8 {
                    let (en, er) = (rel(c.nlf[b], gn[b]), rel(c.rej[b], gr[b]));
                    if !((0.0..=0.1).contains(&en) && (0.0..=0.1).contains(&er)) {
                        failures.push(format!(
                            "{take} f{i:02} band {b}: nlf {} vs golden {}, rej {} vs golden {} (beyond 10 %)",
                            c.nlf[b], gn[b], c.rej[b], gr[b]
                        ));
                    }
                    worst_nlf = worst_nlf.max(en);
                    worst_rej = worst_rej.max(er);
                }
            }
            if i >= WARMUP {
                timed += 1;
                for ts in chain.timestamps().iter().flatten() {
                    for w in ts.windows(2) {
                        let ms = (w[1].1 - w[0].1) as f64;
                        match stage_ms.iter_mut().find(|(l, _)| *l == w[1].0) {
                            Some(e) => e.1 += ms,
                            None => stage_ms.push((w[1].0, ms)),
                        }
                    }
                }
            }
        }
        assert_eq!(noise.len(), golden_noise.len(), "{take}: noise sequence vs golden pre_noise");
        assert_eq!(spatial.len(), g.spatial.len(), "{take}: spatial frames compared");
        // every consecutive pair: noise[k] is frame_noise(k, k + 1), as golden pre_noise[k]
        let ratios: Vec<f64> = noise.iter().zip(&golden_noise).map(|(a, b)| a / b).collect();
        for (k, &r) in ratios.iter().enumerate() {
            if golden_noise.iter().sum::<f64>() / golden_noise.len() as f64 >= PER_FRAME_MIN_NOISE
                && !(0.8..=1.2).contains(&r)
            {
                failures.push(format!(
                    "{take} f{k:02}->f{:02}: noise {:.4} DN vs golden {:.4} DN (ratio {r:.3})",
                    k + 1,
                    noise[k],
                    golden_noise[k]
                ));
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (mn, gn) = (mean(&noise), mean(&golden_noise));
        let (rmin, rmax) = ratios.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &r| (lo.min(r), hi.max(r)));
        println!("{take} ({} frames)", g.frames);
        println!(
            "  pre-output noise: mean {mn:.4} DN vs golden {gn:.4} DN ({:+.1} %); per frame ratio {rmin:.2} .. {rmax:.2}",
            (mn / gn - 1.0) * 100.0
        );
        println!(
            "  after frame 10: nlf within {:.2} %, rej within {:.2} % of golden; published sigma within {:.2} %, scene p95 within {:.4} abs (all frames)",
            worst_nlf * 100.0,
            worst_rej * 100.0,
            worst_sigma * 100.0,
            worst_scene
        );
        println!("  PSNR vs golden pre: {}", spatial.join(", "));
        println!("  decoded input (VA-API vs ffmpeg): Analysis224 max abs {an_max}, FaceLuma max abs {face_max}");
        let total: f64 = stage_ms.iter().map(|(_, ms)| ms).sum::<f64>() / timed as f64;
        let per: Vec<String> = stage_ms.iter().map(|(l, ms)| format!("{l} {:.3}", ms / timed as f64)).collect();
        println!("  GPU ms per frame (mean of {timed} after warm-up): {} | total {total:.3}", per.join(", "));
        if !(0.0..=0.2).contains(&(mn / gn - 1.0).abs()) {
            failures.push(format!("{take}: noise {mn:.4} vs {gn:.4}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
