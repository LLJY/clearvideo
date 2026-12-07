//! Golden fixtures (bench/golden.py) for the integration tests: `~/.cache/clearvideo/golden/<take>/` (and the look
//! fixture `~/.cache/clearvideo/golden-look/<take>/`), `index.json` plus raw little-endian arrays. Every take is
//! required: a missing or incomplete one fails the test.
#![allow(dead_code)] // each test binary uses a subset

use half::f16;
use serde_json::Value;
use std::path::PathBuf;

pub const TAKES: [&str; 3] = ["20261206-143831", "20261206-145214", "empty-window"];
/// The lights-off take: its golden fixtures hold a faded-out face lift (`bench/golden.py`: the scene p95 is below 0.15).
pub const DARK: &str = "dark-20261208-015240";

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

    /// The face box in use at each frame, or None.
    pub fn faces(&self) -> Vec<Option<[u32; 4]>> {
        let (present, b) = (self.f64s("face_present"), self.f64s("face_box"));
        (0..self.n).map(|i| (present[i] != 0.0).then(|| [0, 1, 2, 3].map(|k| b[i * 4 + k] as u32))).collect()
    }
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
