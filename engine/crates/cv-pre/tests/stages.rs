//! Each stage on the spatial golden fixtures of all four takes (and the denoise look fixtures for the MCTF and the
//! guided clean), fed golden inputs and scalars. Run with `--nocapture` for the per-frame numbers.

mod common;

use common::{
    DENOISE_FIXTURES, DENOISE_TAKE, Golden, H, TAKES, W, download, download_alpha, golden, golden_in, max_abs_u8, psnr,
    scalars, upload,
};
use cv_gpu::{Fmt, Gpu, Image, Mem};
use cv_pre::{
    Analysis224, BandResult, BandStats, Calib, Deblock, DenoiseParams, FACE_BYTES, FLOW_GATE_K, FLOW_GATE_SCALE,
    FaceLuma, Flow, FlowGate, FlowWarp, HIST_BYTES, MIN_FLAT, MctfClean, RGB224_BYTES, ScenePercentile, Sigma,
    band_results,
};

const MIN_DB: f64 = 45.0;

fn takes() -> impl Iterator<Item = Golden> {
    TAKES.iter().map(|t| golden(t))
}

/// The three takes under the shipped denoise, then the denoise look fixtures (`bench/golden.py --look denoise=-2` and
/// `denoise=2`, 20 frames of the take `DENOISE_TAKE`) under the numbers they were rendered with.
fn mctf_cases() -> Vec<(Golden, DenoiseParams)> {
    let mut cases: Vec<_> = takes().map(|g| (g, DenoiseParams::default())).collect();
    for dir in DENOISE_FIXTURES {
        let g = golden_in(dir, DENOISE_TAKE);
        let look = g.denoise();
        assert_ne!(look, DenoiseParams::default(), "{dir}: the fixture holds the shipped denoise");
        cases.push((g, look));
    }
    cases
}

fn img(gpu: &Gpu, f: Fmt) -> Image {
    gpu.image(W, H, f).unwrap()
}

/// FlowWarp's warped_y: R32f at y[::2, ::2].
fn half_img(gpu: &Gpu) -> Image {
    let (sw, sh) = FlowWarp::warped_y_size(W, H);
    gpu.image(sw, sh, Fmt::R32f).unwrap()
}

/// The calibration sample [::2, ::2] of a full-resolution one-channel array (the golden warped_y as FlowWarp keeps
/// it).
fn sample2(v: &[f32]) -> Vec<f32> {
    let sw = (W / 2) as usize;
    (0..sw * (H / 2) as usize).map(|i| v[2 * (i / sw) * W as usize + 2 * (i % sw)]).collect()
}

/// Deblock from golden `in` + t: y (fp32, deblocked), x, y8.
fn deblock(gpu: &Gpu, st: &Deblock, input: &Image, t: f32) -> (Image, Image, Image) {
    let (y, x, y8) = (img(gpu, Fmt::R32f), img(gpu, Fmt::Rgba16f), gpu.image(W / 2, H / 2, Fmt::R8u).unwrap());
    let scal = scalars(gpu, &[t]);
    let mut cmd = gpu.begin().unwrap();
    st.record(&mut cmd, input, &scal, 0, &y, Some(&x), &y8).unwrap();
    cmd.submit_wait().unwrap();
    (y, x, y8)
}

#[test]
fn deblock_and_sigma() {
    let gpu = Gpu::new().unwrap();
    let st = Deblock::new(&gpu, W, H).unwrap();
    let sig = Sigma::new(&gpu, W, H).unwrap();
    for g in takes() {
        let (t, ds, ps) = (g.f64s("deblock_t"), g.f64s("deblock_sigma"), g.f64s("sigma"));
        let (nlf_b, nlf_a) = (g.f32s("nlf_before"), g.f32s("nlf_after"));
        for &f in &g.spatial {
            let input = upload(&gpu, &g.sp(f, "in"), W, H, Fmt::Rgba16f);
            // sigma_med on the input's Y with the NLF before calibration = the deblock sigma
            let mut out = gpu.buffer(16, Mem::Readback).unwrap();
            let mut cmd = gpu.begin().unwrap();
            sig.input(&mut cmd, &input, &Golden::band8(&nlf_b, f), &out, 0).unwrap();
            cmd.submit_wait().unwrap();
            let s = out.mapped().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect::<Vec<_>>();
            let (sd, td) = (s[0] as f64, s[1] as f64);

            let (y, x, y8) = deblock(&gpu, &st, &input, t[f] as f32);
            let py = psnr(&download(&gpu, &y), &g.sp(f, "y"));
            let px = psnr(&download(&gpu, &x), &g.sp(f, "x"));
            let my8 = download(&gpu, &y8);
            let gy8 = g.u8s(&Golden::spatial_name(f, "y8"));
            let y8_diff = my8.iter().zip(&gy8).filter(|(a, b)| **a as u8 != **b).count();

            // published sigma: deblocked y with the NLF after calibration
            let mut cmd = gpu.begin().unwrap();
            sig.luma(&mut cmd, &y, &Golden::band8(&nlf_a, f), &out, 2).unwrap();
            cmd.submit_wait().unwrap();
            let sp = f32::from_le_bytes(out.mapped()[8..12].try_into().unwrap()) as f64;
            println!(
                "{} f{f:02} Deblock: x {px:.1} dB, y {py:.1} dB, y8 {y8_diff} px differ | Sigma: deblock {sd:.6} vs {:.6} (t {td:.6} vs {:.6}), published {sp:.6} vs {:.6}",
                g.take, ds[f], t[f], ps[f]
            );
            assert!(px >= MIN_DB && py >= MIN_DB, "Deblock below {MIN_DB} dB");
            for (a, b) in [(sd, ds[f]), (td, t[f]), (sp, ps[f])] {
                assert!((a / b - 1.0).abs() < 1e-3, "sigma {a} vs golden {b}");
            }
        }
    }
}

#[test]
fn flow_warp_mctf_guided() {
    let gpu = Gpu::new().unwrap();
    let warp = FlowWarp::new(&gpu, W, H).unwrap();
    let mctf = MctfClean::new(&gpu, W, H).unwrap();
    for (g, look) in mctf_cases() {
        let (rej_a, sigma) = (g.f32s("rej_after"), g.f64s("sigma"));
        for f in g.later_spatial() {
            let rgb = |n: &str| upload(&gpu, &g.sp(f, n), W, H, Fmt::Rgba16f);
            let gray = |n: &str| upload(&gpu, &g.sp(f, n), W, H, Fmt::R32f);
            let flow = upload(&gpu, &g.sp(f, "flow"), W, H, Fmt::Rg32f);
            let (prev_out, prev_y, y) = (rgb("prev_out"), gray("prev_y"), gray("y"));
            let (warped_y, d) = (half_img(&gpu), img(&gpu, Fmt::R16f));
            let mut cmd = gpu.begin().unwrap();
            warp.record(&mut cmd, &prev_out, &prev_y, &y, &flow, &warped_y, &d).unwrap();
            cmd.submit_wait().unwrap();
            let pwy = psnr(&download(&gpu, &warped_y), &sample2(&g.sp(f, "warped_y")));
            let pd = psnr(&download(&gpu, &d), &g.sp(f, "d"));

            // MCTF (re-warping the golden history by the golden flow) + guided clean, from golden x, y, d, rej and
            // sigma
            let (input, gd) = (rgb("in"), upload(&gpu, &g.sp(f, "d"), W, H, Fmt::R16f));
            let (out, pre) = (img(&gpu, Fmt::Rgba16f), img(&gpu, Fmt::Rgba16f));
            let scal = scalars(&gpu, &[sigma[f] as f32]);
            let rej = Golden::band8(&rej_a, f);
            let mut cmd = gpu.begin().unwrap();
            mctf.record(&mut cmd, &input, &y, &prev_out, &flow, &gd, &rej, &look, &scal, 0, &out, &pre).unwrap();
            cmd.submit_wait().unwrap();
            let pm = psnr(&download(&gpu, &out), &g.sp(f, "mctf"));
            let pwt = psnr(&download_alpha(&gpu, &out), &g.sp(f, "w"));
            let pp = psnr(&download(&gpu, &pre), &g.sp(f, "pre"));
            println!(
                "{} f{f:02} (a_max {}, k {}, b {}) FlowWarp: warped_y {pwy:.1}, d {pd:.1} dB | MctfClean: mctf {pm:.1}, w {pwt:.1}, pre {pp:.1} dB",
                g.take, look.a_max, look.eps_k, look.blend
            );
            for v in [pwy, pd, pm, pwt, pp] {
                assert!(v >= MIN_DB, "stage below {MIN_DB} dB");
            }
        }
    }
}

/// The flat-pixel mask, band and per-band exact statistics on the CPU (test reference for BandStats; wy: warped_y at
/// the sample, as FlowWarp keeps it).
fn exact_bands(y: &[f32], wy: &[f32], d: &[f32]) -> [BandResult; 8] {
    let (sw, sh) = ((W / 2) as usize, (H / 2) as usize);
    let ys: Vec<f32> = (0..sh * sw).map(|i| y[(2 * (i / sw)) * W as usize + 2 * (i % sw)]).collect();
    let r101 = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let i = if i < 0 { -i } else { i };
        (if i >= n { 2 * n - 2 - i } else { i }) as usize
    };
    let k: Vec<f64> = {
        let v: Vec<f64> = (0..17).map(|i| (-((i as f64 - 8.0).powi(2)) / 8.0).exp()).collect();
        let s: f64 = v.iter().sum();
        v.iter().map(|x| x / s).collect()
    };
    let mut tmp = vec![0f64; sh * sw];
    for r in 0..sh {
        for c in 0..sw {
            tmp[r * sw + c] = (0..17).map(|j| k[j] * ys[r * sw + r101(c as isize + j as isize - 8, sw)] as f64).sum();
        }
    }
    let mut blur = vec![0f64; sh * sw];
    for r in 0..sh {
        for c in 0..sw {
            blur[r * sw + c] = (0..17).map(|j| k[j] * tmp[r101(r as isize + j as isize - 8, sh) * sw + c]).sum();
        }
    }
    let mut dy: [Vec<f64>; 8] = Default::default();
    let mut dd: [Vec<f64>; 8] = Default::default();
    for r in 0..sh {
        for c in 0..sw {
            let b = |dr: isize, dc: isize| blur[r101(r as isize + dr, sh) * sw + r101(c as isize + dc, sw)];
            let gx = (b(-1, 1) - b(-1, -1)) + 2.0 * (b(0, 1) - b(0, -1)) + (b(1, 1) - b(1, -1));
            let gy = (b(1, -1) - b(-1, -1)) + 2.0 * (b(1, 0) - b(-1, 0)) + (b(1, 1) - b(-1, 1));
            if gx.abs() + gy.abs() < 0.02 {
                let p = 2 * r * W as usize + 2 * c;
                let band = ((y[p] * 8.0) as i32).clamp(0, 7) as usize;
                dy[band].push((y[p] - wy[r * sw + c]) as f64);
                dd[band].push(d[p] as f64);
            }
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
    };
    let mut out = [BandResult { count: 0, s: f64::NAN, dmed: f64::NAN }; 8];
    for b in 0..8 {
        out[b].count = dy[b].len() as u32;
        if out[b].count < MIN_FLAT {
            continue;
        }
        let m = median(&mut dy[b]);
        let mut dev: Vec<f64> = dy[b].iter().map(|v| (v - m).abs()).collect();
        out[b].s = (1.4826 * median(&mut dev) / std::f64::consts::SQRT_2).max(0.0015);
        out[b].dmed = median(&mut dd[b]);
    }
    out
}

/// The largest relative difference; NaN if any is NaN (`f64::max` would drop it).
fn max_rel(a: &[f32; 8], b: &[f32; 8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 / y as f64 - 1.0).abs())
        .fold(0.0, |m, e| if e.is_nan() || e > m { e } else { m })
}

/// BandStats + the CPU update. Inputs: y from Deblock on the golden input (fp32, as the prototype computes it;
/// the stored fp16 y puts y - warped_y on the fp16 lattice, which alone moves the MAD by up to 9 %), warped_y
/// from FlowWarp on the golden history and flow, the golden d. The band statistics are checked against the
/// prototype's (`band_s`, `band_dmed`: np.median and its MAD sigma) and against exact medians of the same inputs.
#[test]
fn band_stats_update() {
    let gpu = Gpu::new().unwrap();
    let st = Deblock::new(&gpu, W, H).unwrap();
    let warp = FlowWarp::new(&gpu, W, H).unwrap();
    let bs = BandStats::new(&gpu, W, H).unwrap();
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    for g in takes() {
        let t = g.f64s("deblock_t");
        let (nb, rb, sb) = (g.f32s("nlf_before"), g.f32s("rej_before"), g.i32s("seen_before"));
        let (na, ra, sa) = (g.f32s("nlf_after"), g.f32s("rej_after"), g.i32s("seen_after"));
        let count = g.i32s("band_count");
        let (proto_s, proto_dmed) = (g.f64s("band_s"), g.f64s("band_dmed"));
        for f in g.later_spatial() {
            let input = upload(&gpu, &g.sp(f, "in"), W, H, Fmt::Rgba16f);
            let (y, _, _) = deblock(&gpu, &st, &input, t[f] as f32);
            let prev_out = upload(&gpu, &g.sp(f, "prev_out"), W, H, Fmt::Rgba16f);
            let prev_y = upload(&gpu, &g.sp(f, "prev_y"), W, H, Fmt::R32f);
            let flow = upload(&gpu, &g.sp(f, "flow"), W, H, Fmt::Rg32f);
            let gd = g.sp(f, "d");
            let d = upload(&gpu, &gd, W, H, Fmt::R16f);
            let (warped_y, d_mine) = (half_img(&gpu), img(&gpu, Fmt::R16f));
            let mut hist = gpu.buffer(HIST_BYTES, Mem::Readback).unwrap();
            let mut cmd = gpu.begin().unwrap();
            warp.record(&mut cmd, &prev_out, &prev_y, &y, &flow, &warped_y, &d_mine).unwrap();
            cmd.timestamp("start");
            bs.record(&mut cmd, &y, &warped_y, &d, &hist).unwrap();
            cmd.timestamp("band_stats");
            let ts = cmd.submit_wait().unwrap();
            let bands = band_results(hist.mapped());
            let before = Calib { nlf: Golden::band8(&nb, f), rej: Golden::band8(&rb, f), seen: Golden::band8(&sb, f) };
            let mut mine = before;
            mine.update(&bands);
            let exact = exact_bands(&download(&gpu, &y), &download(&gpu, &warped_y), &gd);
            let mut ref_cal = before;
            ref_cal.update(&exact);
            let (gn, gr) = (Golden::band8(&na, f), Golden::band8(&ra, f));
            let (en, er) = (max_rel(&mine.nlf, &gn), max_rel(&mine.rej, &gr));
            let (hn, hr) = (max_rel(&mine.nlf, &ref_cal.nlf), max_rel(&mine.rej, &ref_cal.rej));
            let counts: Vec<String> =
                bands.iter().zip(Golden::band8(&count, f - 1)).map(|(b, c)| format!("{}/{c}", b.count)).collect();
            // the band statistics themselves against the prototype's, band by band, relative to the value or to 1e-4
            // (a saturated band has median(d) = 0, which the histogram resolves to its first bin, 5e-7 wide)
            let (ps, pd) = (Golden::band8(&proto_s, f - 1), Golden::band8(&proto_dmed, f - 1));
            let err = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-4);
            let mut ep = 0.0f64;
            for (b, r) in bands.iter().enumerate() {
                assert_eq!(ps[b].is_nan(), r.count < MIN_FLAT, "{} f{f:02} band {b}: updated band", g.take);
                if r.count >= MIN_FLAT {
                    let (es, ed) = (err(r.s, ps[b]), err(r.dmed, pd[b]));
                    assert!(
                        es <= 0.01 && ed <= 0.01,
                        "{} f{f:02} band {b}: s {} vs prototype {}, dmed {} vs {}",
                        g.take,
                        r.s,
                        ps[b],
                        r.dmed,
                        pd[b]
                    );
                    ep = ep.max(es).max(ed);
                }
            }
            println!(
                "{} f{f:02} BandStats: s/dmed vs prototype {:.3} % | vs golden nlf {:.3} %, rej {:.3} % | vs exact median nlf {:.3} %, rej {:.3} % | flat px (mine/golden) {} | {:.3} ms",
                g.take,
                ep * 100.0,
                en * 100.0,
                er * 100.0,
                hn * 100.0,
                hr * 100.0,
                counts.join(" "),
                ts[ts.len() - 1].1
            );
            assert_eq!(mine.seen, Golden::band8(&sa, f), "seen");
            assert!(en <= 0.01 && er <= 0.01, "nlf/rej beyond 1 % of golden");
            assert!(hn <= 0.01 && hr <= 0.01, "histogram statistics beyond 1 % of the exact medians");
            worst = (worst.0.max(ep), worst.1.max(en.max(er)), worst.2.max(hn.max(hr)));
        }
    }
    println!(
        "worst: band s/dmed vs prototype {:.3} %, nlf/rej vs golden {:.3} %, vs exact median {:.3} %",
        worst.0 * 100.0,
        worst.1 * 100.0,
        worst.2 * 100.0
    );
}

#[test]
fn analysis224_and_face_luma() {
    let gpu = Gpu::new().unwrap();
    let an = Analysis224::new(&gpu).unwrap();
    let face = FaceLuma::new(&gpu).unwrap();
    let mut rgb = gpu.buffer(RGB224_BYTES, Mem::Readback).unwrap();
    let mut luma = gpu.buffer(FACE_BYTES, Mem::Readback).unwrap();
    for g in takes() {
        let (an_u8, det) = (g.u8s("an224_u8"), g.u8s("det_luma"));
        for &f in &g.spatial {
            let pre = upload(&gpu, &g.sp(f, "pre"), W, H, Fmt::Rgba16f);
            let input = upload(&gpu, &g.sp(f, "in"), W, H, Fmt::Rgba16f);
            let mut cmd = gpu.begin().unwrap();
            an.record(&mut cmd, &pre, &rgb).unwrap();
            face.record(&mut cmd, &input, &luma).unwrap();
            cmd.submit_wait().unwrap();
            let ga = &an_u8[f * RGB224_BYTES..(f + 1) * RGB224_BYTES];
            let gl = &det[f * FACE_BYTES..(f + 1) * FACE_BYTES];
            let (ma, ml) = (max_abs_u8(rgb.mapped(), ga), max_abs_u8(luma.mapped(), gl));
            let na = rgb.mapped().iter().zip(ga).filter(|(a, b)| a != b).count();
            let nl = luma.mapped().iter().zip(gl).filter(|(a, b)| a != b).count();
            println!(
                "{} f{f:02} Analysis224: max abs {ma} ({na} of {RGB224_BYTES} differ) | FaceLuma: max abs {ml} ({nl} of {FACE_BYTES} differ)",
                g.take
            );
            assert!(ma <= 1 && ml <= 1, "max abs diff above 1");
        }
    }
}

/// Flow quality against the prototype's DIS-medium flow on the spatial frames: endpoint difference, and what
/// matters for the MCTF, the warp residual (on y[::2, ::2], where FlowWarp keeps warped_y) and the resulting blend
/// weight (higher w = more denoising). The golden flow is the gated one (the flow the MCTF warps with; the DIS flow
/// before the gate is not stored), so mine is the engine's flow after `FlowGate` too: against the gated DIS, every
/// noise vector the gate rejects would count as an error of the raw flow.
#[test]
fn flow_quality() {
    let gpu = Gpu::new().unwrap();
    let flow_st = Flow::new(&gpu, W, H).unwrap();
    let (pyr, ppyr) = (flow_st.new_pyramid(&gpu).unwrap(), flow_st.new_pyramid(&gpu).unwrap());
    let gate = FlowGate::new(&gpu, W, H).unwrap();
    let warp = FlowWarp::new(&gpu, W, H).unwrap();
    let mctf = MctfClean::new(&gpu, W, H).unwrap();
    for g in takes() {
        let (rej_a, sigma, nlf_b) = (g.f32s("rej_after"), g.f64s("sigma"), g.f32s("nlf_before"));
        for f in g.later_spatial() {
            let scal = scalars(&gpu, &[sigma[f] as f32]);
            let y8 = upload(
                &gpu,
                &g.u8s(&Golden::spatial_name(f, "y8")).iter().map(|&v| v as f32 / 255.0).collect::<Vec<_>>(),
                W / 2,
                H / 2,
                Fmt::R8u,
            );
            let py8 = upload(
                &gpu,
                &g.u8s(&Golden::spatial_name(f, "prev_y8")).iter().map(|&v| v as f32 / 255.0).collect::<Vec<_>>(),
                W / 2,
                H / 2,
                Fmt::R8u,
            );
            let (fw, fh) = Flow::output_size(W, H);
            let (gw, gh) = FlowGate::output_size(W, H);
            let (raw, mine) = (gpu.image(fw, fh, Fmt::Rg32f).unwrap(), gpu.image(gw, gh, Fmt::Rg32f).unwrap());
            let (half_c, half_p) = (gpu.image(fw, fh, Fmt::R32f).unwrap(), gpu.image(fw, fh, Fmt::R32f).unwrap());
            let mut cmd = gpu.begin().unwrap();
            cmd.timestamp("start");
            flow_st.pyramid(&mut cmd, &py8, &ppyr).unwrap();
            flow_st.pyramid(&mut cmd, &y8, &pyr).unwrap();
            flow_st.record(&mut cmd, &y8, &pyr, &py8, &ppyr, &raw).unwrap();
            cmd.timestamp("flow");
            gate.record_half(&mut cmd, &y8, &half_c).unwrap();
            gate.record_half(&mut cmd, &py8, &half_p).unwrap();
            gate.record(&mut cmd, &raw, &half_p, &half_c, &Golden::band8(&nlf_b, f), &mine).unwrap();
            cmd.timestamp("flow_gate");
            let ts = cmd.submit_wait().unwrap();
            let gflow = g.sp(f, "flow");
            let golden_flow = upload(&gpu, &gflow, W, H, Fmt::Rg32f);
            let mflow = upsample_flow(&download(&gpu, &mine), gw, gh);
            let (prev_out, prev_y, y, input) = (
                upload(&gpu, &g.sp(f, "prev_out"), W, H, Fmt::Rgba16f),
                upload(&gpu, &g.sp(f, "prev_y"), W, H, Fmt::R32f),
                upload(&gpu, &g.sp(f, "y"), W, H, Fmt::R32f),
                upload(&gpu, &g.sp(f, "in"), W, H, Fmt::Rgba16f),
            );
            let gy = g.sp(f, "y");
            let moving: Vec<bool> = gflow.as_chunks::<2>().0.iter().map(|v| v[0].hypot(v[1]) > 2.0).collect();
            let n_mov = moving.iter().filter(|&&m| m).count();
            let epe = mflow
                .as_chunks::<2>()
                .0
                .iter()
                .zip(gflow.as_chunks::<2>().0)
                .map(|(a, b)| ((a[0] - b[0]).hypot(a[1] - b[1])) as f64);
            let (mut epe_all, mut epe_mov) = (0.0, 0.0);
            for (e, &m) in epe.zip(&moving) {
                epe_all += e;
                if m {
                    epe_mov += e;
                }
            }
            let mut res = Vec::new();
            for fl in [&golden_flow, &mine] {
                let (warped_y, d) = (half_img(&gpu), img(&gpu, Fmt::R16f));
                let (out, pre) = (img(&gpu, Fmt::Rgba16f), img(&gpu, Fmt::Rgba16f));
                let mut cmd = gpu.begin().unwrap();
                warp.record(&mut cmd, &prev_out, &prev_y, &y, fl, &warped_y, &d).unwrap();
                let look = DenoiseParams::default();
                mctf.record(
                    &mut cmd,
                    &input,
                    &y,
                    &prev_out,
                    fl,
                    &d,
                    &Golden::band8(&rej_a, f),
                    &look,
                    &scal,
                    0,
                    &out,
                    &pre,
                )
                .unwrap();
                cmd.submit_wait().unwrap();
                let wy = download(&gpu, &warped_y);
                let wv = download_alpha(&gpu, &out);
                let sw = (W / 2) as usize;
                let (mut r_all, mut r_mov, mut n_rmov) = (0.0f64, 0.0f64, 0usize);
                for (i, &v) in wy.iter().enumerate() {
                    let p = 2 * (i / sw) * W as usize + 2 * (i % sw);
                    let r = (v - gy[p]).abs() as f64 * 255.0;
                    r_all += r;
                    if moving[p] {
                        r_mov += r;
                        n_rmov += 1;
                    }
                }
                let (mut w_all, mut w_mov) = (0.0f64, 0.0f64);
                for (i, &v) in wv.iter().enumerate() {
                    w_all += v as f64;
                    if moving[i] {
                        w_mov += v as f64;
                    }
                }
                let m = n_mov.max(1) as f64;
                res.push((r_all / wy.len() as f64, r_mov / n_rmov.max(1) as f64, w_all / wv.len() as f64, w_mov / m));
            }
            let (gr, mr) = (res[0], res[1]);
            println!(
                "{} f{f:02} Flow: EPE vs DIS {:.3} px (moving {:.2} px, {:.2} % of pixels) | |warped_y - y| DN DIS {:.3} / mine {:.3}, moving {:.2} / {:.2} | mean w DIS {:.3} / mine {:.3}, moving {:.3} / {:.3} | {:.3} ms",
                g.take,
                epe_all / gy.len() as f64,
                epe_mov / n_mov.max(1) as f64,
                100.0 * n_mov as f64 / gy.len() as f64,
                gr.0,
                mr.0,
                gr.1,
                mr.1,
                gr.2,
                mr.2,
                gr.3,
                mr.3,
                ts[1].1
            );
        }
    }
}

/// A low-resolution flow (in its own pixels) at full resolution, as FlowWarp samples it.
fn upsample_flow(f: &[f32], fw: u32, fh: u32) -> Vec<f32> {
    let (fw, fh) = (fw as usize, fh as usize);
    let s = fw as f32 / W as f32;
    let at = |x: isize, y: isize, c: usize| {
        f[2 * (y.clamp(0, fh as isize - 1) as usize * fw + x.clamp(0, fw as isize - 1) as usize) + c]
    };
    let mut out = Vec::with_capacity((W * H * 2) as usize);
    for py in 0..H as usize {
        let cy = (py as f32 + 0.5) * s - 0.5;
        let (y0, ay) = (cy.floor() as isize, cy - cy.floor());
        for px in 0..W as usize {
            let cx = (px as f32 + 0.5) * s - 0.5;
            let (x0, ax) = (cx.floor() as isize, cx - cx.floor());
            for c in 0..2 {
                let top = at(x0, y0, c) * (1.0 - ax) + at(x0 + 1, y0, c) * ax;
                let bot = at(x0, y0 + 1, c) * (1.0 - ax) + at(x0 + 1, y0 + 1, c) * ax;
                out.push((top * (1.0 - ay) + bot * ay) / s);
            }
        }
    }
    out
}

/// `box8` of the reference gate: cv2.boxFilter 8x8, normalized, anchor 4 (offsets -4..+3), BORDER_REPLICATE.
fn box8(a: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut rows = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            rows[y * w + x] = (0..8).map(|k| a[y * w + (x + k).saturating_sub(4).min(w - 1)]).sum();
        }
    }
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (0..8).map(|k| rows[(y + k).saturating_sub(4).min(h - 1) * w + x]).sum::<f64>() / 64.0;
        }
    }
    out
}

/// The gate on the CPU (`chains.AdaptiveDenoise._flow`, in f64 with an exact bilinear remap): the keep mask of the raw
/// flow `flow` (480x270, interleaved dx, dy) between the u8 luma `y8` and `prev_y8` (960x540) for the NLF `nlf`.
fn gate_keep(y8: &[u8], prev_y8: &[u8], flow: &[f32], nlf: &[f32]) -> Vec<bool> {
    let (w, h) = ((W / 4) as usize, (H / 4) as usize);
    let half = |a: &[u8]| -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let s: u32 = (0..4).map(|k| a[(2 * y + k / 2) * 2 * w + 2 * x + k % 2] as u32).sum();
                s as f32 * 0.25
            })
            .collect()
    };
    let (c, p) = (half(y8), half(prev_y8));
    let remap = |x: f32, y: f32| -> f32 {
        let (x, y) = (x.clamp(0.0, (w - 1) as f32), y.clamp(0.0, (h - 1) as f32));
        let (xi, yi) = (x.floor() as usize, y.floor() as usize);
        let (ax, ay) = (x - xi as f32, y - yi as f32);
        let (xj, yj) = ((xi + 1).min(w - 1), (yi + 1).min(h - 1));
        let top = p[yi * w + xi] * (1.0 - ax) + p[yi * w + xj] * ax;
        let bot = p[yj * w + xi] * (1.0 - ax) + p[yj * w + xj] * ax;
        top * (1.0 - ay) + bot * ay
    };
    let sq = |a: f32, b: f32| ((a - b) as f64).powi(2);
    let d0: Vec<f64> = (0..w * h).map(|i| sq(c[i], p[i])).collect();
    let df: Vec<f64> =
        (0..w * h).map(|i| sq(c[i], remap((i % w) as f32 + flow[2 * i], (i / w) as f32 + flow[2 * i + 1]))).collect();
    let cd: Vec<f64> = c.iter().map(|&v| v as f64).collect();
    let (ssd0, ssdf, lvl) = (box8(&d0, w, h), box8(&df, w, h), box8(&cd, w, h));
    let table: Vec<f64> = nlf.iter().map(|&n| (n * 255.0 * FLOW_GATE_SCALE) as f64).collect();
    (0..w * h)
        .map(|i| {
            let pos = (lvl[i] / 255.0 * 8.0 - 0.5).clamp(0.0, 7.0);
            let b = (pos as usize).min(6);
            let sig = table[b] + (pos - b as f64) * (table[b + 1] - table[b]);
            (ssd0[i] - ssdf[i]) / (0.177 * 2.0 * sig * sig) > FLOW_GATE_K as f64
        })
        .collect()
}

/// The gated flow the prototype's warp samples, on the CPU: the raw 480x270 flow (interleaved dx, dy) upsampled
/// bilinearly to 960x540 (cv2.resize INTER_LINEAR, 960-pixel units: twice the values), zero where the parent 480 cell
/// is rejected (`keep`).
fn gated_960(raw: &[f32], keep: &[bool]) -> Vec<f32> {
    let (w, h) = ((W / 4) as usize, (H / 4) as usize);
    let at = |x: isize, y: isize, c: usize| {
        raw[2 * (y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize) + c]
    };
    let mut out = vec![0.0; 2 * 4 * w * h];
    for y in 0..2 * h {
        let sy = (y as f32 + 0.5) / 2.0 - 0.5;
        let (y0, ay) = (sy.floor() as isize, sy - sy.floor());
        for x in 0..2 * w {
            if !keep[(y / 2) * w + x / 2] {
                continue;
            }
            let sx = (x as f32 + 0.5) / 2.0 - 0.5;
            let (x0, ax) = (sx.floor() as isize, sx - sx.floor());
            for c in 0..2 {
                let top = at(x0, y0, c) * (1.0 - ax) + at(x0 + 1, y0, c) * ax;
                let bot = at(x0, y0 + 1, c) * (1.0 - ax) + at(x0 + 1, y0 + 1, c) * ax;
                out[2 * (y * 2 * w + x) + c] = 2.0 * (top * (1.0 - ay) + bot * ay);
            }
        }
    }
    out
}

/// `FlowGate` on the spatial frames of every take against the CPU reference on the engine's own raw flow: the gated
/// 960x540 flow is the bilinear 2x upsample of the raw flow (twice the values) where the 480x270 cell is kept and zero
/// where it is not, and the keep decision agrees with the reference (the texture units' 8-bit bilinear weights move
/// the odd borderline patch). The kept fraction is printed next to the prototype's (the golden `flow_keep`: its DIS
/// flow differs from this engine's, so the numbers are close, not equal).
#[test]
fn flow_gate_matches_reference() {
    let gpu = Gpu::new().unwrap();
    let flow_st = Flow::new(&gpu, W, H).unwrap();
    let (pyr, ppyr) = (flow_st.new_pyramid(&gpu).unwrap(), flow_st.new_pyramid(&gpu).unwrap());
    let gate = FlowGate::new(&gpu, W, H).unwrap();
    let (fw, fh) = Flow::output_size(W, H);
    let (gw, gh) = FlowGate::output_size(W, H);
    let n = (fw * fh) as usize;
    let mk = |f: Fmt| gpu.image(fw, fh, f).unwrap();
    let (raw, half_c, half_p) = (mk(Fmt::Rg32f), mk(Fmt::R32f), mk(Fmt::R32f));
    let gated = gpu.image(gw, gh, Fmt::Rg32f).unwrap();
    for g in takes() {
        let (nlf_b, proto_keep) = (g.f32s("nlf_before"), g.f64s("flow_keep"));
        for f in g.later_spatial() {
            let (cur8, prev8) = (g.u8s(&Golden::spatial_name(f, "y8")), g.u8s(&Golden::spatial_name(f, "prev_y8")));
            let up = |a: &[u8]| {
                upload(&gpu, &a.iter().map(|&v| v as f32 / 255.0).collect::<Vec<_>>(), W / 2, H / 2, Fmt::R8u)
            };
            let (y8, py8) = (up(&cur8), up(&prev8));
            let nlf = Golden::band8(&nlf_b, f);
            let mut cmd = gpu.begin().unwrap();
            cmd.timestamp("start");
            flow_st.pyramid(&mut cmd, &py8, &ppyr).unwrap();
            flow_st.pyramid(&mut cmd, &y8, &pyr).unwrap();
            flow_st.record(&mut cmd, &y8, &pyr, &py8, &ppyr, &raw).unwrap();
            cmd.timestamp("flow");
            gate.record_half(&mut cmd, &y8, &half_c).unwrap();
            gate.record_half(&mut cmd, &py8, &half_p).unwrap();
            cmd.timestamp("half_mean");
            gate.record(&mut cmd, &raw, &half_p, &half_c, &nlf, &gated).unwrap();
            cmd.timestamp("flow_gate");
            let ts = cmd.submit_wait().unwrap();
            let (r, o) = (download(&gpu, &raw), download(&gpu, &gated));
            let keep = gate_keep(&cur8, &prev8, &r, &nlf);
            let want = gated_960(&r, &keep);
            let (mut moving, mut disagree, mut kept, mut kept_ref) = (0usize, 0usize, 0usize, 0usize);
            for i in 0..n {
                let (cx, cy) = (i % fw as usize, i / fw as usize);
                let px = [(2 * cy) * gw as usize + 2 * cx, (2 * cy) * gw as usize + 2 * cx + 1];
                let px = [px[0], px[1], px[0] + gw as usize, px[1] + gw as usize];
                let mismatch = px.iter().any(|&p| (0..2).any(|c| (o[2 * p + c] - want[2 * p + c]).abs() > 1e-4));
                kept += px.iter().any(|&p| o[2 * p] != 0.0 || o[2 * p + 1] != 0.0) as usize;
                if r[2 * i] != 0.0 || r[2 * i + 1] != 0.0 {
                    moving += 1;
                    kept_ref += keep[i] as usize;
                    disagree += mismatch as usize;
                } else {
                    assert!(!mismatch || px.iter().any(|&p| want[2 * p] != 0.0), "a zero raw cell differs");
                }
            }
            println!(
                "{} f{f:02} FlowGate: kept {:.1} % of the vectors (reference {:.1} %, prototype's DIS {:.1} %), {disagree} of {moving} nonzero vectors differ from the reference | half_mean {:.3} ms, gate {:.3} ms",
                g.take,
                100.0 * kept as f64 / n as f64,
                100.0 * kept_ref as f64 / moving.max(1) as f64,
                100.0 * proto_keep[f - 1],
                ts[2].1 - ts[1].1,
                ts[3].1 - ts[2].1
            );
            assert!(
                disagree * 1000 <= moving.max(1),
                "{} f{f:02}: {disagree} of {moving} vectors differ from the reference gate",
                g.take
            );
        }
    }
}

/// The gate masks the 960x540 flow, which the warp then upsamples to 1080p (the prototype: DIS's 960x540 flow times
/// the INTER_NEAREST-expanded keep mask, resized bilinearly): at a keep / reject boundary a rejected region must not
/// sample any of the kept side's motion. A constant raw flow of 1 px (480x270 units) over a scene that moves by exactly
/// that on the left half and stands still on the right gives a boundary in every row; the flow the warp samples at 1080p
/// (the gated image upsampled as `FlowWarp` does) is compared with the prototype's order. Masking the 480x270 field
/// and upsampling that instead (the reviewer's case: a boundary pixel gets half a vector) differs by up to 1 px.
#[test]
fn gate_masks_before_the_upsample() {
    let gpu = Gpu::new().unwrap();
    let gate = FlowGate::new(&gpu, W, H).unwrap();
    let (fw, fh) = Flow::output_size(W, H);
    let (gw, gh) = FlowGate::output_size(W, H);
    let (w8, h8) = ((W / 2) as usize, (H / 2) as usize);
    let noise = |x: usize, y: usize| -> u8 {
        let h = ((x as u32).wrapping_mul(73856093) ^ (y as u32).wrapping_mul(19349663)).wrapping_mul(2654435761);
        30 + ((h >> 16) % 191) as u8
    };
    let prev8: Vec<u8> = (0..w8 * h8).map(|i| noise(i % w8, i / w8)).collect();
    // left half: the scene moved by 2 y8 pixels (1 px of the 480x270 level), right half: still
    let cur8: Vec<u8> = (0..w8 * h8).map(|i| noise(i % w8 + if i % w8 < w8 / 2 { 2 } else { 0 }, i / w8)).collect();
    let up = |a: &[u8]| {
        upload(&gpu, &a.iter().map(|&v| v as f32 / 255.0).collect::<Vec<_>>(), w8 as u32, h8 as u32, Fmt::R8u)
    };
    let (y8, py8) = (up(&cur8), up(&prev8));
    let raw_data: Vec<f32> = (0..(fw * fh) as usize).flat_map(|_| [1.0, 0.0]).collect();
    let raw = upload(&gpu, &raw_data, fw, fh, Fmt::Rg32f);
    let (half_c, half_p) = (gpu.image(fw, fh, Fmt::R32f).unwrap(), gpu.image(fw, fh, Fmt::R32f).unwrap());
    let gated = gpu.image(gw, gh, Fmt::Rg32f).unwrap();
    let nlf = [0.006f32; 8];
    let mut cmd = gpu.begin().unwrap();
    gate.record_half(&mut cmd, &y8, &half_c).unwrap();
    gate.record_half(&mut cmd, &py8, &half_p).unwrap();
    gate.record(&mut cmd, &raw, &half_p, &half_c, &nlf, &gated).unwrap();
    cmd.submit_wait().unwrap();

    let keep = gate_keep(&cur8, &prev8, &raw_data, &nlf);
    let (cw, ch) = (fw as usize, fh as usize);
    let boundary = (0..ch * cw).filter(|&i| i % cw + 1 < cw && keep[i] && !keep[i + 1]).count();
    assert!(boundary > ch / 2, "the scene has no keep / reject boundary in most rows ({boundary})");
    let want = upsample_flow(&gated_960(&raw_data, &keep), W / 2, H / 2);
    let old: Vec<f32> =
        raw_data.chunks(2).zip(&keep).flat_map(|(v, &k)| if k { [v[0], v[1]] } else { [0.0, 0.0] }).collect();
    let old_order = upsample_flow(&old, fw, fh);
    let differ = want.iter().zip(&old_order).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(differ > 0.25, "the two orders do not differ here ({differ})");
    let got = upsample_flow(&download(&gpu, &gated), gw, gh);
    let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        "gate boundary: {boundary} boundary rows, mask-then-upsample differs by up to {differ:.2} px, engine vs prototype order {err:.2e} px"
    );
    assert!(err < 1e-3, "the flow the warp samples differs from the prototype's order by {err} px");
}

/// `ScenePercentile` (the p95 of y[::8, ::8]) on the golden deblocked luma against the golden `scene_p95`: the stored
/// luma is fp16 (0.05 % at 0.8, 0.1 % at 0.15), the histogram 0.07 %.
#[test]
fn scene_p95_matches_golden() {
    let gpu = Gpu::new().unwrap();
    let mut st = ScenePercentile::new(&gpu, W, H).unwrap();
    for g in takes() {
        let p95 = g.f64s("scene_p95");
        for &f in &g.spatial {
            let y = upload(&gpu, &g.sp(f, "y"), W, H, Fmt::R32f);
            let mut cmd = gpu.begin().unwrap();
            st.record(&mut cmd, &y).unwrap();
            cmd.submit_wait().unwrap();
            let mine = st.percentile(0.95).unwrap() as f64;
            let err = (mine / p95[f] - 1.0).abs();
            println!(
                "{} f{f:02} ScenePercentile: p95 {mine:.5} vs golden {:.5} ({:.3} %)",
                g.take,
                p95[f],
                err * 100.0
            );
            assert!(err <= 0.002, "{} f{f:02}: scene p95 {mine} vs golden {}", g.take, p95[f]);
        }
    }
}
