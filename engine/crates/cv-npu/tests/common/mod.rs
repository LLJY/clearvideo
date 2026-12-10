//! Helpers shared by the integration tests: the golden fixtures (raw format of `bench/golden.py`), the SVDLUT
//! heads file, the oracle references (`tests/oracle_feat.py`, `tests/oracle_face.py`) and the segmentation references
//! (`npu/tests/test_longpipe.py ref`).
#![allow(dead_code)] // each test binary uses a subset

use std::path::PathBuf;

pub const TAKES: [&str; 3] = ["20261206-143831", "20261206-145214", "empty-window"];

fn cache() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/clearvideo")
}

/// One golden take: `~/.cache/clearvideo/golden/<take>/`, arrays as raw little-endian `<name>.bin`.
pub struct Take {
    pub name: &'static str,
    dir: PathBuf,
    /// N, the number of sequence frames, from index.json.
    pub frames: usize,
}

impl Take {
    /// None (with a message) when the take has not been rendered completely.
    pub fn open(name: &'static str) -> Option<Take> {
        let dir = cache().join("golden").join(name);
        let Ok(text) = std::fs::read_to_string(dir.join("index.json")) else {
            eprintln!("SKIP {name}: no golden fixtures in {} (render them with bench/golden.py)", dir.display());
            return None;
        };
        let index: serde_json::Value = serde_json::from_str(&text).expect("index.json");
        if index["complete"] != true {
            eprintln!("SKIP {name}: golden render incomplete");
            return None;
        }
        let frames = index["frames"].as_u64().expect("frames") as usize;
        Some(Take { name, dir, frames })
    }

    pub fn bytes(&self, name: &str, per_frame: usize) -> Vec<u8> {
        let path = self.dir.join(format!("{name}.bin"));
        let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(data.len(), self.frames * per_frame, "{}: unexpected size", path.display());
        data
    }

    /// A float32 sequence array with `per_frame` values per frame, all N frames.
    pub fn f32(&self, name: &str, per_frame: usize) -> Vec<f32> {
        le_f32(&self.bytes(name, per_frame * 4))
    }
}

/// The bytes of `svdlut_heads.bin` from `$CV_NPU_HEADS_DIR`, else the NPU install. None (with a message) when
/// neither exists.
pub fn heads() -> Option<Vec<u8>> {
    let dir = match std::env::var_os("CV_NPU_HEADS_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => match cv_npu::install_dir() {
            Ok(dir) => dir,
            Err(e) => {
                eprintln!(
                    "SKIP: no svdlut_heads.bin ({e:#}); set CV_NPU_HEADS_DIR to a directory written by \
                     `npu/export_heads.py --out <dir>`"
                );
                return None;
            }
        },
    };
    let path = dir.join(cv_npu::HEADS_FILE);
    Some(std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// The integer oracle's features of the golden `an224_u8` frames of a take, (N, 512) f32, written by
/// `tests/oracle_feat.py`.
pub fn oracle_features(take: &Take) -> Option<Vec<f32>> {
    let path = cache().join("cv-npu").join(format!("oracle_feat_{}.bin", take.name));
    let Ok(data) = std::fs::read(&path) else {
        eprintln!(
            "SKIP {}: {} is missing (run ~/.cache/clearvideo/venv/bin/python engine/crates/cv-npu/tests/oracle_feat.py)",
            take.name,
            path.display()
        );
        return None;
    };
    assert_eq!(data.len(), take.frames * 512 * 4, "{}: unexpected size", path.display());
    Some(le_f32(&data))
}

/// The YuNet references of `tests/oracle_face.py` on B4's frame set: per frame the stretched 640×360 luma, the
/// oracle's int16 heads (NPU output layout) and `yunet_ref.decode` of them.
pub struct FaceRef {
    pub frames: usize,
    pub luma: Vec<u8>,
    pub heads: Vec<i16>,
    /// Per frame: score (-1: no cell above 0), has box (0/1), then the 1080p box x, y, w, h.
    pub decode: Vec<f64>,
}

pub fn oracle_face() -> Option<FaceRef> {
    let dir = cache().join("cv-npu").join("face");
    let read = |name: &str| std::fs::read(dir.join(name)).ok();
    let (Some(luma), Some(heads), Some(decode)) = (read("luma.bin"), read("heads.bin"), read("decode.bin")) else {
        eprintln!(
            "SKIP face: {} is incomplete (run ~/.cache/clearvideo/venv/bin/python engine/crates/cv-npu/tests/oracle_face.py)",
            dir.display()
        );
        return None;
    };
    let frames = luma.len() / (640 * 360);
    assert_eq!(luma.len(), frames * 640 * 360, "luma.bin size");
    assert_eq!(heads.len(), frames * cv_npu::FACE_HEADS_LEN * 2, "heads.bin size");
    assert_eq!(decode.len(), frames * 6 * 8, "decode.bin size");
    Some(FaceRef {
        frames,
        luma,
        heads: heads.as_chunks::<2>().0.iter().map(|&b| i16::from_le_bytes(b)).collect(),
        decode: decode.as_chunks::<8>().0.iter().map(|&b| f64::from_le_bytes(b)).collect(),
    })
}

/// The data of a u8 `.npy` file of the segmentation references (`~/.cache/clearvideo/seg-npu/ref`, format 1 or 2, C
/// order) with `per_frame` bytes per leading index; None (with a message) when missing.
pub fn seg_ref(name: &str, per_frame: usize) -> Option<Vec<u8>> {
    let path = cache().join("seg-npu/ref").join(name);
    let Ok(data) = std::fs::read(&path) else {
        eprintln!("SKIP: {} is missing (run npu/tests/test_longpipe.py ref)", path.display());
        return None;
    };
    assert!(data.starts_with(b"\x93NUMPY"), "{}: not an .npy file", path.display());
    let start = match data[6] {
        1 => 10 + u16::from_le_bytes([data[8], data[9]]) as usize,
        _ => 12 + u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
    };
    let header = std::str::from_utf8(&data[10..start]).unwrap_or_default();
    assert!(header.contains("'|u1'") && header.contains("'fortran_order': False"), "{}: {header}", path.display());
    let body = data[start..].to_vec();
    assert!(body.len().is_multiple_of(per_frame), "{}: {} bytes", path.display(), body.len());
    Some(body)
}

/// The shim's RGBX rows at `pitch` from the network input [3][320][512] (X = 0xA5, ignored; padding 0x5A).
pub fn seg_rgbx(planes: &[u8], pitch: usize) -> Vec<u8> {
    use cv_npu::{SEG_H, SEG_IN_ROW, SEG_W};
    let n = SEG_W * SEG_H;
    let mut out = vec![0x5a; (SEG_H - 1) * pitch + SEG_IN_ROW];
    for i in 0..n {
        let at = (i / SEG_W) * pitch + (i % SEG_W) * 4;
        out[at..at + 4].copy_from_slice(&[planes[i], planes[n + i], planes[2 * n + i], 0xa5]);
    }
    out
}

fn le_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// Max abs difference; panics on a non-finite operand or difference (`f32::max` would silently drop a NaN).
pub fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(i, (x, y))| {
            let d = (x - y).abs();
            assert!(d.is_finite(), "non-finite value at {i}: {x} vs {y}");
            d
        })
        .fold(0.0, f32::max)
}
