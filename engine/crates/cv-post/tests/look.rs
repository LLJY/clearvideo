//! The non-default look against its golden fixture (`bench/golden.py --look room=-2,face=1,color=2,sharpness=1,
//! warmth=2`, take 20261206-145214, 10 frames): each stage from its golden input with the fixture's resolved look
//! parameters, the whole chain, and the EMA sequence under that look.

mod common;

use common::{Golden, one_face, one_gain, opt, psnr};
use cv_gpu::{Gpu, download_rgb, upload_rgb};
use cv_post::{
    Edge, FaceTone, GTAB_LEN, HEIGHT, LTAB_LEN, LookParams, LumaPercentile, PostChain, PostParams, PostState,
    ShadowToe, Sharpen, SvdlutApply, WIDTH, face_fade,
};

const TAKE: &str = "20261206-145214";
const STAGE_DB: f64 = 45.0;
const CHAIN_DB: f64 = 42.0;

/// The fixture's `look.params`: what the engine has to derive from the steps.
fn fixture_look(g: &Golden) -> LookParams {
    let p = &g.look["params"];
    let f =
        |k: &str| p[k].as_f64().unwrap_or_else(|| panic!("look.params.{k} missing; re-render with bench/golden.py"));
    let w = p["warmth_gains"].as_array().expect("look.params.warmth_gains");
    let look = LookParams {
        anchor_target: f("anchor_target"),
        anchor_floor: f("anchor_floor"),
        face_target: f("face_target") as f32,
        face_max_gain: f("face_max_gain"),
        saturation: f("saturation") as f32,
        sharpen_amount: f("sharpen_amount") as f32,
        warmth: [0, 1, 2].map(|i| w[i].as_f64().unwrap() as f32),
        edge: Edge::default(),
    };
    // Guards the fixture itself: every tunable is away from the default.
    let d = LookParams::default();
    assert!(
        look.anchor_target != d.anchor_target
            && look.face_target != d.face_target
            && look.face_max_gain != d.face_max_gain
            && look.saturation != d.saturation
            && look.sharpen_amount != d.sharpen_amount
            && look.warmth != d.warmth,
        "the look fixture holds the default look in some tunable: {look:?}"
    );
    look
}

fn frame_tables<'a>(gt: &'a [f32], lt: &'a [f32], bi: &[f32], f: usize) -> (&'a [f32], &'a [f32], [f32; 3]) {
    (
        &gt[f * GTAB_LEN..(f + 1) * GTAB_LEN],
        &lt[f * LTAB_LEN..(f + 1) * LTAB_LEN],
        [bi[f * 3], bi[f * 3 + 1], bi[f * 3 + 2]],
    )
}

/// Each stage from its golden input and golden scalars, the tone and sharpen stages under the fixture's look.
#[test]
fn look_stages_match_golden() {
    let gpu = Gpu::new().unwrap();
    let g = Golden::load_look(TAKE);
    let look = fixture_look(&g);
    let (w, h) = (WIDTH, HEIGHT);
    let mut svdlut = SvdlutApply::new(&gpu, w, h).unwrap();
    let mut tone = FaceTone::new(&gpu, w, h).unwrap();
    let mut pct = LumaPercentile::new(&gpu, w, h).unwrap();
    let mut toe = ShadowToe::new(&gpu, w, h).unwrap();
    let mut sharpen = Sharpen::new(&gpu, w, h).unwrap();
    tone.set_saturation(look.saturation);
    tone.set_warmth(look.warmth);
    sharpen.set_amount(look.sharpen_amount);
    let (gt, lt, bi) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let (lg, toe_b, sigma) = (g.f64s("log_gain_after"), g.f64s("toe_b"), g.f64s("sigma"));
    let (toe_pct, exposure) = (g.f64s("toe_pct"), g.f64s("anchor_k_after"));
    let faces = g.faces();
    let mut worst = f64::INFINITY;
    println!("frame  svdlut  facetone   toe   sharpen (dB)   pct rel");
    for &f in &g.spatial {
        let stage = |img: &cv_gpu::Image, golden: &str| psnr(&download_rgb(&gpu, img).unwrap(), &g.spatial(f, golden));
        let input = |name: &str| upload_rgb(&gpu, &g.spatial(f, name), w, h).unwrap();
        let (gtab, ltab, bias) = frame_tables(&gt, &lt, &bi, f);
        let db_svd = stage(svdlut.run(&gpu, &input("pre"), gtab, ltab, bias).unwrap(), "svdlut");
        let db_tone = stage(
            tone.run(&gpu, &input("svdlut"), faces[f], opt(lg[f]).unwrap_or(0.0), exposure[f] as f32).unwrap(),
            "facetone",
        );
        let tone_golden = input("facetone");
        let pct_rel = (pct.run(&gpu, &tone_golden).unwrap() as f64 - toe_pct[f]).abs() / toe_pct[f];
        let db_toe = stage(toe.run(&gpu, &tone_golden, toe_b[f] as f32).unwrap(), "toe");
        // the toe's black point 0: the stage alone, from the golden toe output
        sharpen.run(&gpu, &input("toe"), 0.0, sigma[f] as f32, None).unwrap();
        let db_sharp = stage(sharpen.output(), "final");
        println!("{f:5}  {db_svd:6.2}  {db_tone:8.2}  {db_toe:6.2}  {db_sharp:7.2}   {:.5}%", pct_rel * 100.0);
        for (name, db) in [("svdlut", db_svd), ("facetone", db_tone), ("toe", db_toe), ("sharpen", db_sharp)] {
            assert!(db >= STAGE_DB, "f{f} {name}: {db:.2} dB, below {STAGE_DB} dB");
            worst = worst.min(db);
        }
        assert!(pct_rel <= 0.005, "f{f}: LumaPercentile off by {:.4} %", pct_rel * 100.0);
    }
    assert!(faces.iter().any(Option::is_some), "the fixture has no face: FaceTone's face path was not compared");
    println!("worst stage {worst:.2} dB");
}

/// The whole chain per spatial frame under the fixture's look, from the golden pre output, tables and EMA state.
#[test]
fn look_chain_matches_golden() {
    let gpu = Gpu::new().unwrap();
    let g = Golden::load_look(TAKE);
    let mut chain = PostChain::new(&gpu).unwrap();
    chain.set_look(&fixture_look(&g));
    let (gt, lt, bi) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let (lg0, bp0, ex0) = (g.f64s("log_gain_before"), g.f64s("toe_bp_before"), g.f64s("anchor_k_before"));
    let (sigma, scene) = (g.f64s("sigma"), g.f64s("scene_p95"));
    let faces = g.faces();
    let mut worst = f64::INFINITY;
    for &f in &g.spatial {
        let (gtab, ltab, bias) = frame_tables(&gt, &lt, &bi, f);
        let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
        chain.set_state(PostState { log_gain: one_gain(opt(lg0[f])), bp: opt(bp0[f]), exposure: opt(ex0[f]) });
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
        println!("f{f}: chain {db:.2} dB");
        assert!(db >= CHAIN_DB, "f{f}: the chain is below {CHAIN_DB} dB: {db:.2} dB");
        worst = worst.min(db);
    }
    println!("worst chain {worst:.2} dB");
}

/// The CPU EMAs over all frames under the fixture's look, fed the golden per-frame statistics: exposure (k) and face
/// log gain, with the default-look test's tolerances.
#[test]
fn look_ema_reproduces_golden() {
    let g = Golden::load_look(TAKE);
    let look = fixture_look(&g);
    let (median, pct) = (g.f64s("face_core_median"), g.f64s("toe_pct"));
    let (lg, bp, toe_b) = (g.f64s("log_gain_after"), g.f64s("toe_bp_after"), g.f64s("toe_b"));
    let (p95, exposure, k_raw) = (g.f64s("anchor_p95"), g.f64s("anchor_k_after"), g.f64s("anchor_k_raw"));
    let scene = g.f64s("scene_p95");
    let faces = g.faces();
    let mut s = PostState::default();
    let (mut d_k, mut d_lg) = (0.0f64, 0.0f64);
    for i in 0..g.n {
        let k = s.exposure_step_with(&look, p95[i] as f32);
        let e = (k as f64 - exposure[i]).abs();
        assert!(e <= 1e-6, "frame {i}: exposure {k} vs golden {} (raw {})", exposure[i], k_raw[i]);
        d_k = d_k.max(e);
        let gain = s.face_step_with(0, &look, faces[i].map(|_| median[i] as f32), face_fade(scene[i] as f32));
        assert_eq!(gain.is_some(), faces[i].is_some(), "frame {i}: face pass-through");
        assert_eq!(s.log_gain[0].is_some(), !lg[i].is_nan(), "frame {i}: log gain initialization");
        if let Some(v) = s.log_gain[0] {
            let e = (v as f64 - lg[i]).abs();
            assert!(e <= 1e-4, "frame {i}: log gain {v} vs golden {}", lg[i]);
            d_lg = d_lg.max(e);
        }
        let b = s.toe_step(pct[i] as f32);
        assert!(
            (s.bp.unwrap() as f64 - bp[i]).abs() <= 1e-4 && (b as f64 - toe_b[i]).abs() <= 1e-4,
            "frame {i}: black point"
        );
    }
    println!("{} frames: max |k - golden| {d_k:.2e}, max |log gain - golden| {d_lg:.2e}", g.n);
}

/// Changing the look leaves the EMA state alone: only the targets they chase move, so the exposure ramps (10 % of
/// the way to the new target per frame) instead of jumping.
#[test]
fn set_look_keeps_the_ema_state_and_the_ramp() {
    let gpu = Gpu::new().unwrap();
    let g = Golden::load_look(TAKE);
    let look = fixture_look(&g);
    let f = g.spatial[1];
    let (gt, lt, bi) = (g.f32s("gtab"), g.f32s("ltab"), g.f32s("bias"));
    let (gtab, ltab, bias) = frame_tables(&gt, &lt, &bi, f);
    let input = upload_rgb(&gpu, &g.spatial(f, "pre"), WIDTH, HEIGHT).unwrap();
    let p = PostParams {
        gtab,
        ltab,
        bias,
        faces: one_face(g.faces()[f]),
        sigma: g.f64s("sigma")[f] as f32,
        scene_p95: g.f64s("scene_p95")[f] as f32,
        background: None,
    };
    let mut chain = PostChain::new(&gpu).unwrap();
    let state = PostState { log_gain: one_gain(Some(0.5)), bp: Some(0.1), exposure: Some(0.8) };
    chain.set_state(state);
    chain.set_look(&look);
    assert_eq!(chain.state(), state);
    chain.run(&gpu, &input, &p).unwrap();
    // This frame's linear-luma p95 does not depend on the look (it is measured before the tone stage).
    let k_new = (look.anchor_target / g.f64s("anchor_p95")[f]).max(look.anchor_floor).min(1.0);
    let got = chain.state().exposure.unwrap() as f64;
    assert!((got - (0.9 * 0.8 + 0.1 * k_new)).abs() <= 2e-3, "exposure {got} after one frame, target {k_new}");
}
