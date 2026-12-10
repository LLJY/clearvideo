//! Golden fixtures (bench/golden.py) for the integration tests: `~/.cache/clearvideo/golden/<take>/` (and the look
//! fixture `~/.cache/clearvideo/golden-look/<take>/`), `index.json` plus raw little-endian arrays. Every take is
//! required: a missing or incomplete one fails the test.
#![allow(dead_code)] // each test binary uses a subset

use cv_gpu::{Fmt, Gpu, Image, Mem};
use cv_post::{Birth, FACE_SLOTS, FaceSlot, MASK_H, MASK_W};
use half::f16;
use serde_json::Value;
use std::path::PathBuf;

pub const TAKES: [&str; 3] = ["20261206-143831", "20261206-145214", "empty-window"];
/// The lights-off take: its golden fixtures hold a faded-out face lift (`bench/golden.py`: the scene p95 is below 0.15).
pub const DARK: &str = "dark-20261208-015240";
/// The synthetic multi-face takes (`bench/golden.py --multi`, made by `bench/multiface_synth.py`).
pub const MULTI: [&str; 3] = ["multi-synth-a", "multi-synth-b", "multi-synth-c"];

pub struct Golden {
    pub take: &'static str,
    root: PathBuf,
    arrays: Vec<Value>,
    /// Sequence length N.
    pub n: usize,
    pub spatial: Vec<usize>,
    /// The look fixture's `look` entry of index.json (`Null` for the default-look fixtures).
    pub look: Value,
}

impl Golden {
    /// The take's fixtures. Panics, naming bench/golden.py, when they are not rendered, incomplete or without
    /// spatial frames.
    pub fn load(take: &'static str) -> Golden {
        Golden::load_from(".cache/clearvideo/golden", take, "")
    }

    /// The take's look fixture (`bench/golden.py --look room=-2,face=1,color=2,sharpness=1,warmth=2`).
    pub fn load_look(take: &'static str) -> Golden {
        Golden::load_from(".cache/clearvideo/golden-look", take, " --look room=-2,face=1,color=2,sharpness=1,warmth=2")
    }

    fn load_from(dir: &str, take: &'static str, golden_args: &str) -> Golden {
        let root = PathBuf::from(std::env::var("HOME").unwrap()).join(dir).join(take);
        let bytes = std::fs::read(root.join("index.json")).unwrap_or_else(|e| {
            panic!(
                "{take}: no golden fixtures at {} ({e}); render them with bench/golden.py{golden_args}",
                root.display()
            )
        });
        let index: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            index["complete"] == Value::Bool(true),
            "{take}: golden fixtures incomplete (index.json complete = false); re-render with bench/golden.py{golden_args}"
        );
        let spatial: Vec<usize> =
            index["spatial_frames"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        assert!(
            !spatial.is_empty(),
            "{take}: no spatial frames in the golden fixtures; re-render with bench/golden.py{golden_args}"
        );
        Golden {
            take,
            root,
            arrays: index["arrays"].as_array().unwrap().clone(),
            n: index["frames"].as_u64().unwrap() as usize,
            spatial,
            look: index["look"].clone(),
        }
    }

    fn raw(&self, name: &str) -> (String, Vec<u8>) {
        let e = self.arrays.iter().find(|e| e["name"] == name).unwrap_or_else(|| {
            panic!("{}: no golden array {name}; re-render the fixtures with bench/golden.py", self.take)
        });
        let path = self.root.join(e["file"].as_str().unwrap());
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!("{}: cannot read {} ({e}); re-render the fixtures with bench/golden.py", self.take, path.display())
        });
        (e["dtype"].as_str().unwrap().to_string(), bytes)
    }

    /// Any numeric array as f64, flattened.
    pub fn f64s(&self, name: &str) -> Vec<f64> {
        let (dtype, b) = self.raw(name);
        match dtype.as_str() {
            "float64" => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect(),
            "float32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c) as f64).collect(),
            "float16" => b.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f64()).collect(),
            "int32" => b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as f64).collect(),
            "uint8" => b.iter().map(|&v| v as f64).collect(),
            d => panic!("{name}: unexpected dtype {d}"),
        }
    }

    /// A float32 or float16 array as f32, flattened.
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let (dtype, b) = self.raw(name);
        match dtype.as_str() {
            "float32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            "float16" => b.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
            d => panic!("{name}: expected a float array, got {d}"),
        }
    }

    /// Spatial fixture `f<NN>/<name>`.
    pub fn spatial(&self, frame: usize, name: &str) -> Vec<f32> {
        self.f32s(&format!("f{frame:02}/{name}"))
    }

    /// The face box in use at each frame (the AE primary's), or None.
    pub fn faces(&self) -> Vec<Option<[u32; 4]>> {
        let (present, b) = (self.f64s("face_present"), self.f64s("face_box"));
        (0..self.n).map(|i| (present[i] != 0.0).then(|| [0, 1, 2, 3].map(|k| b[i * 4 + k] as u32))).collect()
    }

    /// The tracker's face slots at every frame (the `mf_*` arrays).
    pub fn multi(&self) -> Multi {
        let a = |name: &str| self.f64s(name);
        Multi {
            present: a("mf_present"),
            id: a("mf_id"),
            rect: a("mf_box"),
            ramp: a("mf_ramp"),
            median: a("mf_median"),
            lg_before: a("mf_lg_before"),
            lg_after: a("mf_lg_after"),
            primary: a("mf_primary"),
        }
    }
}

/// The golden's four face slots per frame, flattened `[frame][slot]` (`[frame][slot][x, y, w, h]` for `rect`).
pub struct Multi {
    present: Vec<f64>,
    id: Vec<f64>,
    rect: Vec<f64>,
    ramp: Vec<f64>,
    pub median: Vec<f64>,
    pub lg_before: Vec<f64>,
    pub lg_after: Vec<f64>,
    /// The primary's slot at each frame, -1 for none.
    pub primary: Vec<f64>,
}

impl Multi {
    pub fn present(&self, f: usize, slot: usize) -> bool {
        self.present[f * FACE_SLOTS + slot] != 0.0
    }

    /// The faces the post-chain gets at frame `f`: a slot whose id differs from the previous frame's was born on it
    /// (`First` for the session's first face, id 1, `Later` for any other).
    pub fn slots(&self, f: usize) -> [Option<FaceSlot>; FACE_SLOTS] {
        std::array::from_fn(|i| {
            let k = f * FACE_SLOTS + i;
            self.present(f, i).then(|| {
                let prev = if f == 0 { 0.0 } else { self.id[k - FACE_SLOTS] };
                let birth = (self.id[k] != prev).then(|| if self.id[k] == 1.0 { Birth::First } else { Birth::Later });
                FaceSlot { rect: [0, 1, 2, 3].map(|c| self.rect[k * 4 + c] as u32), ramp: self.ramp[k], birth }
            })
        })
    }

    /// The slots' log gains before frame `f` (None: not initialized).
    pub fn gains_before(&self, f: usize) -> [Option<f32>; FACE_SLOTS] {
        std::array::from_fn(|i| opt(self.lg_before[f * FACE_SLOTS + i]))
    }

    /// The slots' log gains after frame `f`.
    pub fn gains_after(&self, f: usize) -> [Option<f32>; FACE_SLOTS] {
        std::array::from_fn(|i| opt(self.lg_after[f * FACE_SLOTS + i]))
    }
}

/// One face in slot 0, as the single-face fixtures have it.
pub fn one_face(face: Option<[u32; 4]>) -> [Option<FaceSlot>; FACE_SLOTS] {
    [face.map(FaceSlot::new), None, None, None]
}

/// One gain in slot 0.
pub fn one_gain(v: Option<f32>) -> [Option<f32>; FACE_SLOTS] {
    [v, None, None, None]
}

/// golden.psnr for float images: peak 1, over all elements.
pub fn psnr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len() as f64;
    if mse == 0.0 { f64::INFINITY } else { 10.0 * (1.0 / mse).log10() }
}

/// A golden scalar with NaN meaning "not initialized" as the state's Option.
pub fn opt(v: f64) -> Option<f32> {
    (!v.is_nan()).then_some(v as f32)
}

/// A new image holding `bytes` (its texels, tightly packed).
pub fn upload(gpu: &Gpu, bytes: &[u8], w: u32, h: u32, f: Fmt) -> Image {
    let img = gpu.image(w, h, f).unwrap();
    let mut buf = gpu.buffer(bytes.len(), Mem::Upload).unwrap();
    buf.mapped_mut().copy_from_slice(bytes);
    let mut cmd = gpu.begin().unwrap();
    cmd.copy_buffer_to_image(&buf, &img);
    cmd.submit_wait().unwrap();
    img
}

/// A synthetic person mask (R8u `MASK_W` x `MASK_H`, 255 inside): an upright ellipse, shifted by `dx` mask pixels.
pub fn ellipse_mask(gpu: &Gpu, dx: f32) -> Image {
    let (cx, cy) = (MASK_W as f32 / 2.0 + dx, MASK_H as f32 * 0.6);
    let m: Vec<u8> = (0..MASK_W * MASK_H)
        .map(|i| {
            let (x, y) = ((i % MASK_W) as f32 - cx, (i / MASK_W) as f32 - cy);
            if (x / 120.0).powi(2) + (y / 150.0).powi(2) < 1.0 { 255 } else { 0 }
        })
        .collect();
    upload(gpu, &m, MASK_W, MASK_H, Fmt::R8u)
}

/// A uniform flow (Rg32f 960x540) of (dx, dy).
pub fn uniform_flow(gpu: &Gpu, dx: f32, dy: f32) -> Image {
    let f: Vec<u8> = (0..960 * 540).flat_map(|_| [dx.to_le_bytes(), dy.to_le_bytes()]).flatten().collect();
    upload(gpu, &f, 960, 540, Fmt::Rg32f)
}
