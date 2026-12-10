//! The background stage (`Compositor` and the final pass's background variants) against its golden fixtures,
//! `~/.cache/clearvideo/golden-bg/<take>/` (`bench/golden.py --background`; bench/background.py's SPEC), on every take,
//! state and case they hold: the mask state z after every frame (and whether there is one), and on each case's frames
//! the guide, the coefficients (A, B), the final pass's alpha, the low-resolution blur and the composited image.
//!
//! Each state's hand-off is rebuilt from the fixture: the mask of frame j arrives on the frame `mask_from_<state>` names
//! (age 0: the frame's own, `segmentation_timing = "current"`; 1 or more: an earlier frame's), the latest stays in the
//! hand-off through an outage as the engine keeps it, and every frame but the first has its flow. Each case runs its own
//! `Compositor` through all frames (so its state is carried as in the engine). The fixtures are read a frame at a time.
//!
//! `cargo test --release -p cv-post --test background -- --nocapture` prints the difference table.

mod common;

use common::upload;
use cv_gpu::{Fmt, Gpu, Image, Mem};
use cv_post::{Background, Compositor, Edge, Fill, HEIGHT, LO_H, LO_W, MASK_H, MASK_W, Mask, Sharpen, WIDTH};
use half::f16;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

const TAKES: [&str; 3] = ["20261206-143831", "dark-20261208-015240", "multi-synth-a"];
const FLOW: (usize, usize) = (960, 540);

/// The tolerances, as (max, mean) of |engine - fixture| over an array, per kind. Set from the measured differences
/// (2026-12-10, RADV on the 890M; in brackets), with the margin each source of difference needs:
/// - z [0, 0: bit-identical]: the same float32 operations in the same order (`precise`), no division; an EMA, so a
///   difference would not grow.
/// - guide [9.2e-6, 4.3e-8]: the toe's float16 rounding of a texel flips by an ULP on the GPU's pow and division
///   (sharpen.glsl's toe, which the final pass applies too); one flip in a 4x4 block moves the mean by up to 0.587 *
///   2^-11 / 16 = 1.8e-5. Allowed: two such flips.
/// - (A, B), relative to max(|fixture|, 1) [7.8e-5, 4.4e-7]: those guide differences through cov / (var + eps), and
///   the GPU's division. Allowed: 5x.
/// - alpha, both rounded to float16 [1 ULP = 4.9e-4, 2.8e-8]: the coefficients' differences flip the float16
///   rounding. Allowed: 2 float16 ULPs in [0.5, 1).
/// - blur [7.7e-7, 1.7e-8]: BlurDown's alpha weights and the taps' float32 products. Allowed: 5x.
/// - out, both float16 [9.8e-4 = 1 ULP in [1, 2), 3.3e-8]: alpha's and the blur's differences, rounded. Allowed: 2 ULPs.
/// - out as u8 [8.0e-6 of the values, by 1]: those float16 ULPs at a rounding edge. Allowed: 1e-4, by 1.
struct Tol {
    max: f64,
    mean: f64,
}

const Z: Tol = Tol { max: 1e-6, mean: 1e-8 };
const GUIDE: Tol = Tol { max: 4e-5, mean: 2e-7 };
const COEF: Tol = Tol { max: 4e-4, mean: 2e-6 };
const ALPHA: Tol = Tol { max: 2.0 / 2048.0, mean: 2e-7 };
const BLUR: Tol = Tol { max: 4e-6, mean: 1e-7 };
const OUT: Tol = Tol { max: 2.0 / 1024.0, mean: 2e-7 };
const U8_FRACTION: f64 = 1e-4;

/// One take's fixture: index.json and its arrays, read on demand.
struct Fixture {
    root: PathBuf,
    index: Value,
    n: usize,
}

impl Fixture {
    fn load(take: &'static str) -> Fixture {
        let root = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/clearvideo/golden-bg").join(take);
        let text = std::fs::read(root.join("index.json")).unwrap_or_else(|e| {
            panic!(
                "{take}: no background fixture at {} ({e}); render it with bench/golden.py --background",
                root.display()
            )
        });
        let index: Value = serde_json::from_slice(&text).unwrap();
        assert!(
            index["complete"] == Value::Bool(true),
            "{take}: incomplete fixture; re-render with bench/golden.py --background"
        );
        let n = index["frames"].as_u64().unwrap() as usize;
        Fixture { root, index, n }
    }

    fn entry(&self, name: &str) -> Option<&Value> {
        self.index["arrays"].as_array().unwrap().iter().find(|e| e["name"] == name)
    }

    /// The bytes of array `name`, or of its frame `k` for a sequence array (`first_frame` set).
    fn bytes(&self, name: &str, k: Option<usize>) -> Option<(String, Vec<u8>)> {
        let e = self.entry(name)?;
        let dtype = e["dtype"].as_str().unwrap().to_string();
        let size = match dtype.as_str() {
            "uint8" => 1,
            "float16" => 2,
            "float32" | "int32" => 4,
            "float64" => 8,
            d => panic!("{name}: dtype {d}"),
        };
        let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let file = File::open(self.root.join(e["file"].as_str().unwrap())).unwrap();
        let (offset, len) = match k {
            None => (0, shape.iter().product::<usize>() * size),
            Some(k) => {
                let first = e["first_frame"].as_u64().unwrap() as usize;
                let frame = shape[1..].iter().product::<usize>() * size;
                (((k - first) * frame) as u64, frame)
            }
        };
        let mut b = vec![0u8; len];
        file.read_exact_at(&mut b, offset).unwrap();
        Some((dtype, b))
    }

    /// A float array (float16, float32 or float64) as f64, or one frame of it.
    fn f64s(&self, name: &str, k: Option<usize>) -> Option<Vec<f64>> {
        let (dtype, b) = self.bytes(name, k)?;
        Some(match dtype.as_str() {
            "float16" => b.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f64()).collect(),
            "float32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c) as f64).collect(),
            "float64" => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect(),
            "int32" => b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as f64).collect(),
            "uint8" => b.iter().map(|&v| v as f64).collect(),
            d => panic!("{name}: dtype {d}"),
        })
    }

    fn spatial(&self, k: usize, name: &str) -> Option<Vec<f64>> {
        self.f64s(&format!("f{k:02}/{name}"), None)
    }
}

/// RGB (H, W, 3) values as an Rgba16f image, alpha 1.
fn upload_rgb16(gpu: &Gpu, rgb: impl Iterator<Item = f16>) -> Image {
    let mut b = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 8);
    let mut c = 0;
    for v in rgb {
        b.extend(v.to_le_bytes());
        c += 1;
        if c == 3 {
            b.extend(f16::ONE.to_le_bytes());
            c = 0;
        }
    }
    upload(gpu, &b, WIDTH, HEIGHT, Fmt::Rgba16f)
}

/// An image's texels as f32 (every channel; Rgba16f as float16).
fn download(gpu: &Gpu, img: &Image) -> Vec<f32> {
    let f = img.format();
    let mut buf =
        gpu.buffer(img.width() as usize * img.height() as usize * f.bytes_per_pixel(), Mem::Readback).unwrap();
    let mut cmd = gpu.begin().unwrap();
    cmd.copy_image_to_buffer(img, &buf);
    cmd.submit_wait().unwrap();
    match f {
        Fmt::Rgba16f => buf.mapped().as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
        _ => buf.mapped().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
    }
}

/// The first `keep` channels of each texel of `channels`-channel data.
fn keep(v: Vec<f32>, channels: usize, keep: usize) -> Vec<f32> {
    v.chunks(channels).flat_map(|c| c[..keep].iter().copied()).collect()
}

fn f16_round(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

/// |a - b|: (max, mean), with each difference divided by `scale(b)`.
fn diff(a: &[f32], b: &[f64], scale: impl Fn(f64) -> f64) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut max, mut sum) = (0.0f64, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64 - y).abs() / scale(y);
        assert!(d.is_finite(), "a non-finite value: {x} vs {y}");
        max = max.max(d);
        sum += d;
    }
    (max, sum / a.len() as f64)
}

/// The comparisons of one array kind: the worst max and mean over its arrays, and how many there were.
#[derive(Default)]
struct Kind {
    max: f64,
    mean: f64,
    n: usize,
}

/// The comparisons by array kind, and those above their tolerance (checked at the end, after the whole table).
#[derive(Default)]
struct Table {
    kinds: BTreeMap<String, Kind>,
    failed: Vec<String>,
}

impl Table {
    fn add(&mut self, kind: &str, label: &str, (max, mean): (f64, f64), tol: &Tol) {
        println!("  {label:<44} max {max:.3e}  mean {mean:.3e}");
        let k = self.kinds.entry(kind.to_string()).or_default();
        (k.max, k.mean, k.n) = (k.max.max(max), k.mean.max(mean), k.n + 1);
        if max > tol.max || mean > tol.mean {
            self.failed.push(format!("{label}: max {max:e} mean {mean:e} above ({:e}, {:e})", tol.max, tol.mean));
        }
    }
}

/// A case of the fixture: its look's fill, blur step and edge, its state and frames.
struct Case {
    name: String,
    image: bool,
    blur: i8,
    edge: Edge,
    frames: Vec<usize>,
}

/// The mask images of a state's hand-off: the arriving mask goes into the older one.
struct Masks {
    images: [Image; 2],
    cur: usize,
    latest: Option<usize>,
}

/// A state of the fixture as the test runs it: its hand-off's masks, the frame whose mask arrives on each frame
/// (`mask_from_<state>`, -1 none) and its cases, each with its own compositor.
struct State {
    name: String,
    masks: Masks,
    arrivals: Vec<i32>,
    cases: Vec<(Case, Compositor)>,
}

#[test]
fn background_stage_matches_golden() {
    let gpu = Gpu::new().unwrap();
    let sharpen = Sharpen::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut table = Table::default();
    let mut u8_worst = (0.0f64, 0u32);
    for take in TAKES {
        let fx = Fixture::load(take);
        let bg = &fx.index["background"];
        println!("{take}: {} frames, states {:?}", fx.n, bg["states"].as_object().unwrap().keys().collect::<Vec<_>>());
        let picture = {
            let data = std::fs::read(fx.root.join(bg["picture"].as_str().unwrap())).unwrap();
            assert_eq!(data.len(), 16 + WIDTH as usize * HEIGHT as usize * 4, "background.cvbg size");
            let px = &data[16..];
            upload_rgb16(&gpu, px.chunks(4).flat_map(|p| p[..3].iter().map(|&k| f16::from_f32(k as f32 / 255.0))))
        };
        let zero = upload_rgb16(&gpu, std::iter::repeat_n(f16::ZERO, WIDTH as usize * HEIGHT as usize * 3));
        let (sigma, toe_b) = (fx.f64s("sigma", None).unwrap(), fx.f64s("toe_b", None).unwrap());
        // Per state: its mask images and arrivals, and the cases on it (a state without one runs a plain blur).
        let mut states: Vec<State> = Vec::new();
        for (name, _) in bg["states"].as_object().unwrap() {
            let arrivals: Vec<i32> =
                fx.f64s(&format!("mask_from_{name}"), None).unwrap().iter().map(|&v| v as i32).collect();
            let mut cases: Vec<(Case, Compositor)> = bg["cases"]
                .as_object()
                .unwrap()
                .iter()
                .filter(|(_, c)| c["state"] == name.as_str())
                .map(|(case, c)| {
                    let e = &c["edge"];
                    let f = |k: &str| e[k].as_f64().unwrap_or_else(|| panic!("{take} {case}: edge.{k} missing"));
                    let case = Case {
                        name: case.clone(),
                        image: c["look"]["background"] == "image",
                        blur: c["look"]["blur"].as_i64().unwrap_or(0) as i8,
                        edge: Edge {
                            eps: f("eps") as f32,
                            radius: f("r") as u32,
                            lo: f("lo") as f32,
                            k: f("k") as f32,
                        },
                        frames: c["frames"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect(),
                    };
                    (case, Compositor::new(&gpu).unwrap())
                })
                .collect();
            if cases.is_empty() {
                let case = Case { name: name.clone(), image: false, blur: 0, edge: Edge::default(), frames: vec![] };
                cases.push((case, Compositor::new(&gpu).unwrap()));
            }
            let image = || gpu.image(MASK_W, MASK_H, Fmt::R8u).unwrap();
            states.push(State {
                name: name.clone(),
                masks: Masks { images: [image(), image()], cur: 0, latest: None },
                arrivals,
                cases,
            });
        }
        for k in 0..fx.n {
            let flow = (k > 0).then(|| {
                let (_, b) = fx.bytes("flow", Some(k)).unwrap();
                upload(&gpu, &b, FLOW.0 as u32, FLOW.1 as u32, Fmt::Rg32f)
            });
            let facetone = fx.spatial(k, "facetone").map(|v| upload_rgb16(&gpu, v.into_iter().map(f16::from_f64)));
            let (b, s) = (toe_b[k] as f32, sigma[k] as f32);
            for State { name: state, masks, arrivals, cases } in &mut states {
                if arrivals[k] >= 0 {
                    let j = arrivals[k] as usize;
                    masks.cur ^= 1;
                    masks.images[masks.cur] =
                        upload(&gpu, &fx.bytes("mask", Some(j)).unwrap().1, MASK_W, MASK_H, Fmt::R8u);
                    masks.latest = Some(j);
                }
                let mask = masks.latest.map(|j| Mask {
                    image: &masks.images[masks.cur],
                    frame: j as u64,
                    age: (k - j) as u64,
                });
                let z_valid = fx.f64s(&format!("z_{state}_valid"), Some(k)).unwrap()[0] != 0.0;
                for (i, (case, comp)) in cases.iter_mut().enumerate() {
                    let spatial = case.frames.contains(&k);
                    let input = match (&facetone, spatial) {
                        (Some(f), true) => f,
                        _ => &zero,
                    };
                    let handoff = Background {
                        fill: if case.image { Fill::Image(&picture) } else { Fill::Blur },
                        blur: case.blur,
                        mask,
                        previous: None,
                        flow: flow.as_ref(),
                        frame: k as u64,
                        ts_ns: k as u64 * 1_000_000_000 / 30,
                    };
                    comp.run(&gpu, &sharpen, input, b, s, &case.edge, &handoff).unwrap();
                    assert_eq!(comp.has_matte(), z_valid, "{take} {state} frame {k}: mask state validity");
                    if i == 0 && z_valid {
                        let z = download(&gpu, comp.mask_state().unwrap());
                        let want = fx.f64s(&format!("z_{state}"), Some(k)).unwrap();
                        table.add(
                            &format!("z_{state}"),
                            &format!("{take} f{k:02} z_{state}"),
                            diff(&z, &want, |_| 1.0),
                            &Z,
                        );
                    }
                    if !spatial {
                        continue;
                    }
                    let label = |a: &str| format!("{take} f{k:02} {} {a}", case.name);
                    let guide = download(&gpu, comp.guide().unwrap());
                    if z_valid {
                        let want = fx.spatial(k, "guide_lo").unwrap();
                        table.add("guide_lo", &label("guide_lo"), diff(&guide, &want, |_| 1.0), &GUIDE);
                        let coef_name = [format!("coef_{}", case.name), format!("coef_{state}")]
                            .into_iter()
                            .find(|n| fx.entry(&format!("f{k:02}/{n}")).is_some())
                            .unwrap_or_else(|| panic!("{take} f{k:02} {}: no coefficients", case.name));
                        let coef = download(&gpu, comp.coef().unwrap());
                        let want = fx.spatial(k, &coef_name).unwrap();
                        table.add("coef (rel)", &label(&coef_name), diff(&coef, &want, |y| y.abs().max(1.0)), &COEF);
                        let alpha_name = [format!("alpha_{}", case.name), format!("alpha_{state}")]
                            .into_iter()
                            .find(|n| fx.entry(&format!("f{k:02}/{n}")).is_some())
                            .unwrap();
                        let alpha = comp.alpha(&gpu, input, b, &case.edge).unwrap().unwrap();
                        let alpha: Vec<f32> = download(&gpu, &alpha).into_iter().map(f16_round).collect();
                        let want = fx.spatial(k, &alpha_name).unwrap();
                        table.add("alpha", &label(&alpha_name), diff(&alpha, &want, |_| 1.0), &ALPHA);
                    }
                    if let Some(want) = fx.spatial(k, &format!("blur_lo_{}", case.name)) {
                        let blur = download(&gpu, comp.blurred().unwrap());
                        assert_eq!(blur.len(), (LO_W * LO_H * 4) as usize);
                        table.add("blur_lo", &label("blur_lo"), diff(&blur, &want, |_| 1.0), &BLUR);
                    }
                    let out = keep(download(&gpu, sharpen.output()), 4, 3);
                    let want = fx
                        .spatial(k, &format!("out_{}", case.name))
                        .unwrap_or_else(|| panic!("{take} f{k:02}: no out_{}", case.name));
                    table.add("out", &label("out"), diff(&out, &want, |_| 1.0), &OUT);
                    let u8 = |v: f64| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
                    let (mut n, mut worst) = (0usize, 0);
                    for (&x, &y) in out.iter().zip(&want) {
                        let d = (u8(x as f64) - u8(y)).abs();
                        n += (d > 0) as usize;
                        worst = worst.max(d);
                    }
                    let fraction = n as f64 / out.len() as f64;
                    println!("  {:<40} u8: {fraction:.2e} of the values differ, by at most {worst}", label("out"));
                    u8_worst = (u8_worst.0.max(fraction), u8_worst.1.max(worst as u32));
                    if worst > 1 || fraction > U8_FRACTION {
                        table.failed.push(format!("{}: u8 {fraction:e} differ, max {worst}", label("out")));
                    }
                }
            }
        }
    }
    println!("\nworst per array kind (max |diff|, max of the per-array means, arrays compared):");
    for (kind, k) in &table.kinds {
        println!("  {kind:<22} {:.3e}  {:.3e}  {}", k.max, k.mean, k.n);
    }
    println!("  {:<22} {:.3e} of the values differ, by at most {}", "out as u8", u8_worst.0, u8_worst.1);
    assert!(table.failed.is_empty(), "above tolerance:\n{}", table.failed.join("\n"));
}
