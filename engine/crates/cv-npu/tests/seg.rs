//! `Seg` through the shim of the NPU install (`CLEARVIDEO_NPU_DIR` may name a staged build's symlink), on hardware:
//! - `Npu::seg_lib` reports the build's segmentation (shim entry points and design files);
//! - the alpha of every reference frame of three takes equals the integer oracle's (`npu/tests/test_longpipe.py ref`:
//!   `~/.cache/clearvideo/seg-npu/ref/x_<take>.npy` and `alpha_<take>.npy`), at the tight pitch and a padded one;
//! - a call makes no Rust heap allocation;
//! - a handle whose call failed (CVV_NPU_FAULT=timeout at its open) refuses further calls without reaching the NPU,
//!   and a fresh handle is bit-exact again.
//!
//! Skips (with a message) when no NPU build is installed, the build has no segmentation, or the references are
//! missing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;

use cv_npu::{Npu, SEG_ALPHA_BYTES, SEG_H, SEG_IN_ROW, SEG_W, Seg};

const TAKES: [&str; 3] = ["20261206-143831", "20261206-145214", "20261206-235558"];

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: forwards to the system allocator; the counter is a const thread-local without a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The data of a u8 `.npy` file (format 1 or 2, C order) with `per_frame` bytes per leading index; None when missing.
fn npy_u8(name: &str, per_frame: usize) -> Option<Vec<u8>> {
    let path = PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/clearvideo/seg-npu/ref").join(name);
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
fn rgbx(planes: &[u8], pitch: usize) -> Vec<u8> {
    let n = SEG_W * SEG_H;
    let mut out = vec![0x5a; (SEG_H - 1) * pitch + SEG_IN_ROW];
    for i in 0..n {
        let at = (i / SEG_W) * pitch + (i % SEG_W) * 4;
        out[at..at + 4].copy_from_slice(&[planes[i], planes[n + i], planes[2 * n + i], 0xa5]);
    }
    out
}

#[test]
fn seg_on_hardware() {
    if let Err(e) = cv_npu::install_dir() {
        eprintln!("SKIP: {e:#}");
        return;
    }
    let npu = Npu::open().unwrap();
    let lib = match npu.seg_lib() {
        Ok(lib) => lib,
        Err(e) => {
            eprintln!("SKIP: {} has no segmentation: {e:#}", npu.dir().display());
            return;
        }
    };
    println!("NPU build {}", npu.dir().display());
    let frame = 3 * SEG_W * SEG_H;
    let mut refs = Vec::new();
    for take in TAKES {
        let (Some(x), Some(alpha)) =
            (npy_u8(&format!("x_{take}.npy"), frame), npy_u8(&format!("alpha_{take}.npy"), SEG_ALPHA_BYTES))
        else {
            return;
        };
        assert_eq!(x.len() / frame, alpha.len() / SEG_ALPHA_BYTES, "{take}: inputs vs alphas");
        refs.push((take, x, alpha));
    }

    let mut seg = Seg::open(&lib).unwrap();
    let mut alpha = vec![0u8; SEG_ALPHA_BYTES];
    let mut frames = 0;
    for (take, x, want) in &refs {
        let n = x.len() / frame;
        let mut differ = 0;
        for i in 0..n {
            let input = rgbx(&x[i * frame..][..frame], SEG_IN_ROW);
            seg.run(&input, SEG_IN_ROW, &mut alpha).unwrap();
            differ += (alpha[..] != want[i * SEG_ALPHA_BYTES..][..SEG_ALPHA_BYTES]) as usize;
        }
        println!("{take}: {n} frames, {differ} differ from the integer oracle");
        assert_eq!(differ, 0, "{take}: the NPU alpha differs from the oracle's");
        frames += n;
    }
    // A padded row pitch, and no allocation per call.
    let (take, x, want) = &refs[0];
    let padded = rgbx(&x[..frame], SEG_IN_ROW + 256);
    let before = ALLOCATIONS.with(Cell::get);
    for _ in 0..10 {
        alpha.fill(0);
        seg.run(&padded, SEG_IN_ROW + 256, &mut alpha).unwrap();
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    assert!(alpha[..] == want[..SEG_ALPHA_BYTES], "{take} frame 0 at pitch {}", SEG_IN_ROW + 256);
    println!("{frames} frames bit-exact; 10 calls at a padded pitch: bit-exact, {allocations} Rust heap allocations");
    assert_eq!(allocations, 0);
    drop(seg);

    // A failed call poisons the handle; a new one works.
    // SAFETY: this binary runs one test; XRT's threads do not read the environment while no call is in flight.
    unsafe { std::env::set_var("CVV_NPU_FAULT", "timeout") };
    let opened = Seg::open(&lib);
    // SAFETY: as above.
    unsafe { std::env::remove_var("CVV_NPU_FAULT") };
    let mut faulty = opened.unwrap();
    let input = rgbx(&x[..frame], SEG_IN_ROW);
    let first = format!("{:#}", faulty.run(&input, SEG_IN_ROW, &mut alpha).unwrap_err());
    assert!(first.contains("cvv_seg returned"), "{first}");
    let second = format!("{:#}", faulty.run(&input, SEG_IN_ROW, &mut alpha).unwrap_err());
    assert!(second.contains("unusable after an earlier error"), "{second}");
    drop(faulty);
    let mut fresh = Seg::open(&lib).unwrap();
    fresh.run(&input, SEG_IN_ROW, &mut alpha).unwrap();
    assert!(alpha[..] == want[..SEG_ALPHA_BYTES], "a fresh handle after a failure is not bit-exact");
    println!("injected timeout: \"{first}\"; the handle refuses further calls; a fresh one is bit-exact");
}
