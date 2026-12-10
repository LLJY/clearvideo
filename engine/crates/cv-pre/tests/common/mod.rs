//! Golden-fixture loading (the raw format of bench/golden.py) and GPU transfer helpers for the cv-pre tests.
#![allow(dead_code)] // each test binary uses a subset

use cv_gpu::{Buffer, Fmt, Gpu, Image, Mem};
use cv_pre::DenoiseParams;
use half::f16;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;

/// The golden takes; the last is the lights-off one (the flow gate and the face fade are exercised there).
pub const TAKES: [&str; 4] = ["20261206-143831", "20261206-145214", "empty-window", "dark-20261208-015240"];
pub const W: u32 = 1920;
pub const H: u32 = 1080;
/// The denoise look fixtures (`bench/golden.py --look denoise=-2 --frames 20`, and `denoise=2`): one take each.
pub const DENOISE_FIXTURES: [&str; 2] = ["golden-denoise/m2", "golden-denoise/p2"];
pub const DENOISE_TAKE: &str = "20261206-145214";

pub struct Golden {
    pub take: String,
    root: PathBuf,
    pub meta: Value,
    entries: HashMap<String, (String, String)>, // name -> (dtype, file)
    pub frames: usize,
    pub spatial: Vec<usize>,
}

/// The take's fixtures. Every take is required: panics, naming bench/golden.py, when they are not rendered on this
/// machine, incomplete or without spatial frames.
pub fn golden(take: &str) -> Golden {
    golden_in("golden", take)
}

/// The take's fixtures under `~/.cache/clearvideo/<dir>` (`golden`, or a look fixture such as `golden-denoise/m2`).
pub fn golden_in(dir: &str, take: &str) -> Golden {
    let root = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/clearvideo").join(dir).join(take);
    let text = std::fs::read_to_string(root.join("index.json")).unwrap_or_else(|e| {
        panic!("{take}: no golden fixtures at {} ({e}); render them with bench/golden.py", root.display())
    });
    let meta: Value = serde_json::from_str(&text).unwrap();
    assert!(
        meta["complete"] == Value::Bool(true),
        "{take}: golden fixtures incomplete; re-render with bench/golden.py"
    );
    let entries = meta["arrays"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let s = |k: &str| e[k].as_str().unwrap().to_string();
            (s("name"), (s("dtype"), s("file")))
        })
        .collect();
    let frames = meta["frames"].as_u64().unwrap() as usize;
    let spatial: Vec<usize> =
        meta["spatial_frames"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert!(!spatial.is_empty(), "{take}: no spatial frames in the golden fixtures; re-render with bench/golden.py");
    Golden { take: take.to_string(), root, meta, entries, frames, spatial }
}

impl Golden {
    /// The denoise a look fixture (`bench/golden.py --look denoise=N`) was rendered under: the prototype's
    /// `chains.denoise_params` of its steps.
    pub fn denoise(&self) -> DenoiseParams {
        let p = &self.meta["look"]["denoise"];
        let f = |k: &str| {
            p[k].as_f64().unwrap_or_else(|| panic!("{}: not a look fixture (look.denoise.{k})", self.take)) as f32
        };
        DenoiseParams { a_max: f("a_max"), eps_k: f("eps_k"), blend: f("blend") }
    }

    fn raw(&self, name: &str) -> (String, Vec<u8>) {
        let (dtype, file) = self.entries.get(name).unwrap_or_else(|| {
            panic!("{}: no golden array {name}; re-render the fixtures with bench/golden.py", self.take)
        });
        let path = self.root.join(file);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!("{}: cannot read {} ({e}); re-render the fixtures with bench/golden.py", self.take, path.display())
        });
        (dtype.clone(), bytes)
    }

    /// Any float array as f32.
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let (dtype, b) = self.raw(name);
        match dtype.as_str() {
            "float16" => b.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
            "float32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            "float64" => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
            d => panic!("{name}: {d} is not a float array"),
        }
    }

    pub fn f64s(&self, name: &str) -> Vec<f64> {
        let (dtype, b) = self.raw(name);
        match dtype.as_str() {
            "float64" => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect(),
            _ => self.f32s(name).into_iter().map(f64::from).collect(),
        }
    }

    pub fn i32s(&self, name: &str) -> Vec<i32> {
        let (dtype, b) = self.raw(name);
        assert_eq!(dtype, "int32", "{name}");
        b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
    }

    pub fn u8s(&self, name: &str) -> Vec<u8> {
        let (dtype, b) = self.raw(name);
        assert_eq!(dtype, "uint8", "{name}");
        b
    }

    pub fn spatial_name(f: usize, name: &str) -> String {
        format!("f{f:02}/{name}")
    }

    pub fn sp(&self, f: usize, name: &str) -> Vec<f32> {
        self.f32s(&Self::spatial_name(f, name))
    }

    /// The spatial frames with a history (after the first): required, so a test over them cannot pass empty.
    pub fn later_spatial(&self) -> Vec<usize> {
        let v: Vec<usize> = self.spatial.iter().copied().filter(|&f| f > 0).collect();
        assert!(!v.is_empty(), "{}: no spatial frame after frame 0; re-render with bench/golden.py", self.take);
        v
    }

    /// Row `i` of an (N, 8) per-band sequence array.
    pub fn band8<T: Copy + Default>(v: &[T], i: usize) -> [T; 8] {
        let mut out = [T::default(); 8];
        out.copy_from_slice(&v[8 * i..8 * i + 8]);
        out
    }

    pub fn packets(&self) -> Vec<Vec<u8>> {
        let data = std::fs::read(self.root.join(self.meta["mjpeg"].as_str().unwrap())).unwrap();
        let mut out = Vec::new();
        let mut pos = 0;
        for s in self.meta["packet_sizes"].as_array().unwrap() {
            let n = s.as_u64().unwrap() as usize;
            out.push(data[pos..pos + n].to_vec());
            pos += n;
        }
        assert_eq!(out.len(), self.frames, "{}: packet count vs frames; re-render with bench/golden.py", self.take);
        out
    }
}

fn channels(f: Fmt) -> usize {
    match f {
        Fmt::Rgba16f => 3,
        Fmt::Rgba32f => 4,
        Fmt::Rg32f => 2,
        _ => 1,
    }
}

/// Upload `data` (row-major, `channels(f)` values per pixel; R8u takes values in 0..1) into a new image.
pub fn upload(gpu: &Gpu, data: &[f32], w: u32, h: u32, f: Fmt) -> Image {
    let n = (w * h) as usize;
    assert_eq!(data.len(), n * channels(f));
    if f == Fmt::Rgba16f {
        return cv_gpu::upload_rgb(gpu, data, w, h).unwrap();
    }
    let img = gpu.image(w, h, f).unwrap();
    let mut buf = gpu.buffer(n * f.bytes_per_pixel(), Mem::Upload).unwrap();
    let m = buf.mapped_mut();
    for (i, &v) in data.iter().enumerate() {
        match f {
            Fmt::R32f | Fmt::Rg32f | Fmt::Rgba32f => m[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes()),
            Fmt::R16f => m[2 * i..2 * i + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes()),
            Fmt::R8u => m[i] = (v * 255.0).round() as u8,
            Fmt::Rgba16f => unreachable!(),
        }
    }
    let mut cmd = gpu.begin().unwrap();
    cmd.copy_buffer_to_image(&buf, &img);
    cmd.submit_wait().unwrap();
    img
}

/// Download an image as f32 (`channels(f)` values per pixel; R8u as 0..255).
pub fn download(gpu: &Gpu, img: &Image) -> Vec<f32> {
    let f = img.format();
    if f == Fmt::Rgba16f {
        return cv_gpu::download_rgb(gpu, img).unwrap();
    }
    let n = (img.width() * img.height()) as usize;
    let mut buf = gpu.buffer(n * f.bytes_per_pixel(), Mem::Readback).unwrap();
    let mut cmd = gpu.begin().unwrap();
    cmd.copy_image_to_buffer(img, &buf);
    cmd.submit_wait().unwrap();
    let m = buf.mapped();
    match f {
        Fmt::R32f | Fmt::Rg32f | Fmt::Rgba32f => m.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        Fmt::R16f => m.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
        Fmt::R8u => m.iter().map(|&v| v as f32).collect(),
        Fmt::Rgba16f => unreachable!(),
    }
}

/// The alpha channel of an Rgba16f image as f32.
pub fn download_alpha(gpu: &Gpu, img: &Image) -> Vec<f32> {
    assert_eq!(img.format(), Fmt::Rgba16f);
    let n = (img.width() * img.height()) as usize;
    let mut buf = gpu.buffer(n * 8, Mem::Readback).unwrap();
    let mut cmd = gpu.begin().unwrap();
    cmd.copy_image_to_buffer(img, &buf);
    cmd.submit_wait().unwrap();
    buf.mapped().as_chunks::<8>().0.iter().map(|c| f16::from_le_bytes([c[6], c[7]]).to_f32()).collect()
}

/// An Upload buffer holding `vals` (the stages' scalar slots).
pub fn scalars(gpu: &Gpu, vals: &[f32]) -> Buffer {
    let mut b = gpu.buffer(4 * vals.len().max(4), Mem::Upload).unwrap();
    for (c, v) in b.mapped_mut().as_chunks_mut::<4>().0.iter_mut().zip(vals) {
        *c = v.to_le_bytes();
    }
    b
}

/// golden.psnr for float arrays (peak 1.0, MSE over all elements in f64).
pub fn psnr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len() as f64;
    if mse == 0.0 { f64::INFINITY } else { 10.0 * (1.0 / mse).log10() }
}

pub fn max_abs_u8(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y)).max().unwrap_or(0)
}

/// chains.frame_noise between two consecutive u8 RGB outputs (luma via chains.LUMA in f32).
pub fn frame_noise(prev_rgb: &[u8], rgb: &[u8]) -> f64 {
    let luma = |c: &[u8; 3]| c[0] as f32 * 0.2126 + c[1] as f32 * 0.7152 + c[2] as f32 * 0.0722;
    let mut d: Vec<f32> = prev_rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rgb.as_chunks::<3>().0)
        .map(|(a, b)| (luma(b) - luma(a)).abs())
        .collect();
    let n = d.len();
    // np.percentile(d, 90), linear interpolation between order statistics
    let pos = 0.9 * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let (_, &mut a, rest) = d.select_nth_unstable_by(lo, f32::total_cmp);
    let b = if lo + 1 < n { rest.iter().copied().fold(f32::INFINITY, f32::min) } else { a };
    let p90 = a as f64 + (b as f64 - a as f64) * (pos - lo as f64);
    let (mut s, mut c) = (0.0f64, 0usize);
    for &v in &d {
        if v as f64 <= p90 {
            s += v as f64;
            c += 1;
        }
    }
    s / c as f64 * (std::f64::consts::PI / 2.0).sqrt() / std::f64::consts::SQRT_2
}

/// Where the B1 validation artifacts go.
pub fn out_dir() -> PathBuf {
    let d = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/clearvideo/b1");
    std::fs::create_dir_all(&d).unwrap();
    d
}
