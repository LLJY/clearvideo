//! Plan B2 validation against the golden fixtures of the three takes (`cargo test -p cv-post --test golden --
//! --nocapture` prints the numbers).

mod common;

use common::{DARK, Golden, MULTI, TAKES, one_face, one_gain, opt, psnr};
use cv_gpu::{Gpu, download_rgb, upload_rgb};
use cv_post::{
    Birth, FACE_SLOTS, FaceStat, FaceTone, GTAB_LEN, HEIGHT, LTAB_LEN, LookParams, LumaPercentile, PostChain,
    PostParams, PostState, ShadowToe, Sharpen, SvdlutApply, WIDTH, face_fade,
};

const STAGE_DB: f64 = 45.0;
const CHAIN_DB: f64 = 42.0;

/// The golden tables of frame `f`.
struct Tables {
    gtab: Vec<f32>,
    ltab: Vec<f32>,
    bias: Vec<f32>,
}

impl Tables {
    fn load(g: &Golden) -> Tables {
        Tables { gtab: g.f32s("gtab"), ltab: g.f32s("ltab"), bias: g.f32s("bias") }
    }

    fn frame(&self, f: usize) -> (&[f32], &[f32], [f32; 3]) {
        let b = &self.bias[f * 3..f * 3 + 3];
        (&self.gtab[f * GTAB_LEN..(f + 1) * GTAB_LEN], &self.ltab[f * LTAB_LEN..(f + 1) * LTAB_LEN], [b[0], b[1], b[2]])
    }
}

fn rel(a: f32, b: f64) -> f64 {
    (a as f64 - b).abs() / b.abs()
}

/// Each stage from its golden input and golden scalars; FaceStat and LumaPercentile against the golden statistics.
/// Every comparison meets its threshold on its own (a NaN fails) before the worst cases are aggregated.
#[test]
fn stages_match_golden() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (WIDTH, HEIGHT);
    let mut svdlut = SvdlutApply::new(&gpu, w, h).unwrap();
    let mut stat = FaceStat::new(&gpu, w, h).unwrap();
    let mut tone = FaceTone::new(&gpu, w, h).unwrap();
    let mut pct = LumaPercentile::new(&gpu, w, h).unwrap();
    let mut anchor = LumaPercentile::linear(&gpu, w, h).unwrap();
    let mut toe = ShadowToe::new(&gpu, w, h).unwrap();
    let mut sharpen = Sharpen::new(&gpu, w, h).unwrap();
    let (mut worst_db, mut worst_median, mut worst_pct) = (f64::INFINITY, 0.0f64, 0.0f64);
    let (mut frames, mut face_frames) = (0usize, 0usize);
    println!("take             frame  svdlut  facetone   toe   sharpen (dB)   median rel   pct rel");
    for take in TAKES {
        let g = Golden::load(take);
        let tables = Tables::load(&g);
        let (lg, toe_b, sigma) = (g.f64s("log_gain_after"), g.f64s("toe_b"), g.f64s("sigma"));
        let (median, toe_pct) = (g.f64s("face_core_median"), g.f64s("toe_pct"));
        let (anchor_p95, exposure) = (g.f64s("anchor_p95"), g.f64s("anchor_k_after"));
        let faces = g.faces();
        for &f in &g.spatial {
            let stage =
                |img: &cv_gpu::Image, golden: &str| psnr(&download_rgb(&gpu, img).unwrap(), &g.spatial(f, golden));
            let input = |name: &str| upload_rgb(&gpu, &g.spatial(f, name), w, h).unwrap();

            let (gtab, ltab, bias) = tables.frame(f);
            let db_svd = stage(svdlut.run(&gpu, &input("pre"), gtab, ltab, bias).unwrap(), "svdlut");

            // a face frame is one with a face box (face_present); the golden median exists exactly there
            assert_eq!(median[f].is_nan(), faces[f].is_none(), "{take} f{f}: face_core_median vs face presence");
            let svd_golden = input("svdlut");
            let anchor_rel = rel(anchor.run_quantile(&gpu, &svd_golden, 0.95).unwrap(), anchor_p95[f]);
            assert!(anchor_rel <= 0.005, "{take} f{f}: anchor p95 error {:.4}%", anchor_rel * 100.0);
            let db_tone = stage(
                tone.run(&gpu, &svd_golden, faces[f], opt(lg[f]).unwrap_or(0.0), exposure[f] as f32).unwrap(),
                "facetone",
            );
            let face = faces[f].map(|face| {
                let m = stat.run(&gpu, &svd_golden, face).unwrap() * exposure[f] as f32;
                rel(m, median[f])
            });

            let tone_golden = input("facetone");
            let pct_rel = rel(pct.run(&gpu, &tone_golden).unwrap(), toe_pct[f]);
            let db_toe = stage(toe.run(&gpu, &tone_golden, toe_b[f] as f32).unwrap(), "toe");
            // the toe's black point 0: the stage alone, from the golden toe output
            sharpen.run(&gpu, &input("toe"), 0.0, sigma[f] as f32, None).unwrap();
            let db_sharp = stage(sharpen.output(), "final");

            println!(
                "{take:16} {f:5}  {db_svd:6.2}  {:>8}  {db_toe:6.2}  {db_sharp:7.2}        {:>10}   {:.5}%",
                format!("{db_tone:.2}"),
                face.map_or("-".into(), |r| format!("{:.5}%", r * 100.0)),
                pct_rel * 100.0
            );
            let dbs = [("svdlut", db_svd), ("facetone", db_tone), ("toe", db_toe), ("sharpen", db_sharp)];
            for (name, db) in dbs {
                assert!(db >= STAGE_DB, "{take} f{f} {name}: {db:.2} dB, below {STAGE_DB} dB");
                worst_db = worst_db.min(db);
            }
            assert!(pct_rel <= 0.005, "{take} f{f}: LumaPercentile off by {:.4} %", pct_rel * 100.0);
            worst_pct = worst_pct.max(pct_rel);
            if let Some(r) = face {
                assert!(r <= 0.005, "{take} f{f}: FaceStat median off by {:.4} %", r * 100.0);
                worst_median = worst_median.max(r);
                face_frames += 1;
            }
            frames += 1;
        }
    }
    println!(
        "{frames} frames ({face_frames} with a face): worst stage {worst_db:.2} dB, worst median error {:.4}%, worst percentile error {:.4}%",
        worst_median * 100.0,
        worst_pct * 100.0
    );
    assert!(face_frames > 0, "no spatial frame has a face: FaceStat and FaceTone were never compared");
}

/// The whole chain per spatial frame, from the golden pre output, tables and EMA state before the frame.
#[test]
fn chain_matches_golden() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let mut worst = f64::INFINITY;
    println!("take             frame  final dB   log gain after (golden)   bp after (golden)");
    for take in TAKES.into_iter().chain([DARK]) {
        let g = Golden::load(take);
        let tables = Tables::load(&g);
        let (lg0, lg1) = (g.f64s("log_gain_before"), g.f64s("log_gain_after"));
        let (bp0, bp1) = (g.f64s("toe_bp_before"), g.f64s("toe_bp_after"));
        let exposure0 = g.f64s("anchor_k_before");
        let (sigma, scene) = (g.f64s("sigma"), g.f64s("scene_p95"));
        let faces = g.faces();
        for &f in &g.spatial {
            let (gtab, ltab, bias) = tables.frame(f);
            let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
            chain.set_state(PostState {
                log_gain: one_gain(opt(lg0[f])),
                bp: opt(bp0[f]),
                exposure: opt(exposure0[f]),
            });
            let p = PostParams {
                gtab,
                ltab,
                bias,
                faces: one_face(faces[f]),
                sigma: sigma[f] as f32,
                scene_p95: scene[f] as f32,
                background: None,
            };
            let out = chain.run(&gpu, &input, &p).unwrap();
            let db = psnr(&download_rgb(&gpu, out).unwrap(), &g.spatial(f, "final"));
            let s = chain.state();
            println!(
                "{take:16} {f:5}  {db:8.2}   {:>10} ({:>10.6})   {:.6} ({:.6})",
                s.log_gain[0].map_or("-".into(), |v| format!("{v:.6}")),
                lg1[f],
                s.bp.unwrap(),
                bp1[f]
            );
            println!("  post GPU {:.3} ms (correctness run, not timing-grade)", chain.timings().total());
            assert!(db >= CHAIN_DB, "{take} f{f}: the chain is below {CHAIN_DB} dB: {db:.2} dB");
            worst = worst.min(db);
        }
    }
    println!("worst chain {worst:.2} dB");
}

/// The CPU EMA logic over all frames, fed the golden per-frame statistics.
#[test]
fn ema_reproduces_golden() {
    for take in TAKES.into_iter().chain([DARK]) {
        let g = Golden::load(take);
        let (median, pct) = (g.f64s("face_core_median"), g.f64s("toe_pct"));
        let (lg, bp, toe_b) = (g.f64s("log_gain_after"), g.f64s("toe_bp_after"), g.f64s("toe_b"));
        let (p95, exposure) = (g.f64s("anchor_p95"), g.f64s("anchor_k_after"));
        let (scene, gfade) = (g.f64s("scene_p95"), g.f64s("face_fade"));
        let active = g.f64s("toe_active");
        let faces = g.faces();
        let mut s = PostState::default();
        let (mut d_lg, mut d_bp) = (0.0f64, 0.0f64);
        for i in 0..g.n {
            let k = s.exposure_step(p95[i] as f32);
            assert!((k as f64 - exposure[i]).abs() <= 1e-6, "{take} frame {i}: exposure {k} vs golden {}", exposure[i]);
            let fade = face_fade(scene[i] as f32);
            assert!((fade - gfade[i]).abs() <= 1e-6, "{take} frame {i}: face fade {fade} vs golden {}", gfade[i]);
            let gain = s.face_step_with(0, &LookParams::default(), faces[i].map(|_| median[i] as f32), fade);
            assert_eq!(gain.is_some(), faces[i].is_some(), "{take} frame {i}: face pass-through");
            assert_eq!(s.log_gain[0].is_some(), !lg[i].is_nan(), "{take} frame {i}: log gain initialization");
            if let Some(v) = s.log_gain[0] {
                let e = (v as f64 - lg[i]).abs();
                assert!(e <= 1e-4, "{take} frame {i}: log gain {v} vs golden {}", lg[i]);
                d_lg = d_lg.max(e);
            }
            let b = s.toe_step(pct[i] as f32);
            assert_eq!(ShadowToe::active(b), active[i] != 0.0, "{take} frame {i}: toe activity");
            let bp_mine = s.bp.unwrap();
            let (e_bp, e_b) = ((bp_mine as f64 - bp[i]).abs(), (b as f64 - toe_b[i]).abs());
            assert!(
                e_bp <= 1e-4 && e_b <= 1e-4,
                "{take} frame {i}: bp {bp_mine} vs golden {}, b {b} vs golden {}",
                bp[i],
                toe_b[i]
            );
            d_bp = d_bp.max(e_bp).max(e_b);
        }
        println!("{take:16} {} frames: max |log gain - golden| {d_lg:.2e}, max |bp - golden| {d_bp:.2e}", g.n);
    }
}

/// The lights-off take (scene p95 about 0.145, below the fade's 0.15): the face lift is faded out to nothing, so the
/// head is not lit into a glowing oval. Every other take is lit and keeps the full lift.
#[test]
fn dark_scene_fades_the_face_lift() {
    let dark = Golden::load(DARK);
    let (scene, fade) = (dark.f64s("scene_p95"), dark.f64s("face_fade"));
    assert!(!fade.is_empty() && fade.len() == dark.n, "face_fade is stored for every frame");
    for (i, (&p95, &f)) in scene.iter().zip(&fade).enumerate() {
        assert!(f < 0.05, "{DARK} frame {i}: face fade {f} (scene p95 {p95}), expected < 0.05");
    }
    let worst = fade.iter().fold(0.0f64, |m, &f| m.max(f));
    for take in TAKES {
        let g = Golden::load(take);
        let lit = g.f64s("face_fade");
        assert!(lit.iter().all(|&f| f == 1.0), "{take}: a lit take must keep the full face lift: {lit:?}");
        println!("{take}: scene p95 {:.3} .. {:.3}, fade 1", g.f64s("scene_p95")[0], g.f64s("scene_p95")[g.n - 1]);
    }
    println!("{DARK}: scene p95 {:.4} .. {:.4}, worst fade {worst:.4}", scene[0], scene[dark.n - 1]);
}

/// The post-chain over the consecutive frames of a multi-face take's windows with its state carried from frame to frame
/// (from the golden state before the window's first frame, no injection after it): per face slot the measured median
/// and the EMA'd log gain against the golden's, and the output against the golden `final`. Covers what the stateless
/// tests cannot: a face born with its gain ramping up from 0 (`Later`), a face held then fading out (no measurement,
/// the gain applied times the ramp) and its slot freed and reused, two lifts in one image.
#[test]
fn multiface_windows_match_golden() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    for take in MULTI {
        let g = Golden::load(take);
        let (m, tables) = (g.multi(), Tables::load(&g));
        let (sigma, scene) = (g.f64s("sigma"), g.f64s("scene_p95"));
        let (bp0, exposure0) = (g.f64s("toe_bp_before"), g.f64s("anchor_k_before"));
        let (mut worst_db, mut worst_median, mut worst_gain) = (f64::INFINITY, 0.0f64, 0.0f64);
        let (mut measured, mut faded, mut born_later, mut two_faces) = (0, 0, 0, 0);
        for &f in &g.spatial {
            // a window starts from the golden state before its first frame; its frames then run on the chain's own
            if !f.checked_sub(1).is_some_and(|prev| g.spatial.contains(&prev)) {
                chain.set_state(PostState {
                    log_gain: m.gains_before(f),
                    bp: opt(bp0[f]),
                    exposure: opt(exposure0[f]),
                });
            }
            let (gtab, ltab, bias) = tables.frame(f);
            let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
            let faces = m.slots(f);
            let p = PostParams {
                gtab,
                ltab,
                bias,
                faces,
                sigma: sigma[f] as f32,
                scene_p95: scene[f] as f32,
                background: None,
            };
            let out = chain.run(&gpu, &input, &p).unwrap();
            let db = psnr(&download_rgb(&gpu, out).unwrap(), &g.spatial(f, "final"));
            assert!(db >= 40.0, "{take} f{f}: the output is {db:.2} dB from the golden final");
            worst_db = worst_db.min(db);
            let (medians, state, golden_after) = (chain.face_medians(), chain.state(), m.gains_after(f));
            two_faces += (faces.iter().flatten().count() >= 2) as usize;
            for i in 0..FACE_SLOTS {
                let want = m.median[f * FACE_SLOTS + i];
                assert_eq!(
                    medians[i].is_some(),
                    !want.is_nan(),
                    "{take} f{f} slot {i}: measured or not (fading faces are not)"
                );
                if let Some(got) = medians[i] {
                    let e = rel(got, want);
                    assert!(e <= 0.01, "{take} f{f} slot {i}: median {got} vs golden {want} ({:.3} %)", e * 100.0);
                    worst_median = worst_median.max(e);
                    measured += 1;
                }
                assert_eq!(
                    state.log_gain[i].is_some(),
                    golden_after[i].is_some(),
                    "{take} f{f} slot {i}: gain initialized"
                );
                if let (Some(got), Some(want)) = (state.log_gain[i], golden_after[i]) {
                    let e = (got - want).abs() as f64;
                    assert!(e <= 0.02, "{take} f{f} slot {i}: log gain {got} vs golden {want}");
                    worst_gain = worst_gain.max(e);
                }
                faded += faces[i].is_some_and(|s| s.ramp < 1.0) as usize;
                born_later += (faces[i].and_then(|s| s.birth) == Some(Birth::Later)) as usize;
            }
        }
        println!(
            "{take}: {} frames: worst output {worst_db:.2} dB, median error {:.3} %, log gain error {worst_gain:.4}; \
             {measured} medians, {two_faces} frames with 2+ faces, {faded} fading slot-frames, {born_later} later births",
            g.spatial.len(),
            worst_median * 100.0
        );
    }
}
