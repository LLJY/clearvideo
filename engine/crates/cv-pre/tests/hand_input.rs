//! Byte-exact C2 sampling against bench/gestures.py, including recorded take inputs.
use cv_gpu::{Gpu, Mem, upload_rgb};
use cv_pre::{HAND_INPUT_BYTES, HandCoeffs, HandCrop, HandInput, PALM_INPUT_BYTES};
use serde_json::Value;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    fs,
    path::PathBuf,
    process::Command,
};

thread_local! { static ALLOCS: Cell<u64> = const { Cell::new(0) }; }
struct Counting;
fn count() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}
// SAFETY: forwards unchanged to System; the thread-local counter does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn hand_inputs_equal_python_bytes() {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let dir = std::env::temp_dir().join(format!("cv-hand-input-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let status = Command::new("systemd-run")
        .args(["--user", "--scope", "--quiet", "-p", "MemoryMax=12G", "-p", "MemorySwapMax=0", "--"])
        .arg(home.join(".cache/clearvideo/venv/bin/python"))
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/hand_oracle.py"))
        .arg(&dir)
        .status()
        .unwrap();
    assert!(status.success(), "hand oracle failed");
    let cases: Value = serde_json::from_slice(&fs::read(dir.join("cases.json")).unwrap()).unwrap();
    let gpu = Gpu::new().unwrap();
    let pass = HandInput::new(&gpu).unwrap();
    let mut palm = gpu.buffer(PALM_INPUT_BYTES, Mem::Readback).unwrap();
    let mut out = gpu.buffer(HAND_INPUT_BYTES, Mem::Readback).unwrap();
    let mut second = gpu.buffer(HAND_INPUT_BYTES, Mem::Readback).unwrap();
    for (index, case) in cases.as_array().unwrap().iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let bytes = fs::read(dir.join(format!("{}.src", case["source"].as_str().unwrap()))).unwrap();
        let rgb: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let image =
            upload_rgb(&gpu, &rgb, case["w"].as_u64().unwrap() as u32, case["h"].as_u64().unwrap() as u32).unwrap();
        let coeffs: HandCoeffs = serde_json::from_value(case["coeff"].clone()).unwrap();
        let is_palm = case["palm"].as_bool().unwrap();
        if index == 0 {
            // Cmd retains its resource-list capacity on recycle; reserve the worst sampled frame once.
            let mut cmd = gpu.begin().unwrap();
            pass.record(
                &mut cmd,
                &image,
                Some(&palm),
                &[HandCrop { coeffs, out: &out }, HandCrop { coeffs, out: &second }],
            )
            .unwrap();
            cmd.submit_wait().unwrap();
        }
        // No sample: no dispatch and no writes, even to buffers left over from a previous frame.
        out.mapped_mut().fill(0xa5);
        let mut cmd = gpu.begin().unwrap();
        let before = ALLOCS.with(Cell::get);
        pass.record(&mut cmd, &image, None, &[]).unwrap();
        assert_eq!(ALLOCS.with(Cell::get) - before, 0, "unsampled recording allocates");
        cmd.submit_wait().unwrap();
        assert!(out.mapped().iter().all(|&b| b == 0xa5));
        let mut cmd = gpu.begin().unwrap();
        let crops = [HandCrop { coeffs, out: &out }, HandCrop { coeffs, out: &second }];
        let before = ALLOCS.with(Cell::get);
        pass.record(&mut cmd, &image, is_palm.then_some(&palm), if is_palm { &[] } else { &crops }).unwrap();
        assert_eq!(ALLOCS.with(Cell::get) - before, 0, "sampled recording allocates");
        cmd.submit_wait().unwrap();
        let expected = fs::read(dir.join(format!("{name}.out"))).unwrap();
        let got = if is_palm { palm.mapped() } else { out.mapped() };
        assert_eq!(got.len(), expected.len());
        assert_eq!(got.iter().zip(&expected).position(|(a, b)| a != b), None, "{name}");
        if !is_palm {
            assert_eq!(second.mapped(), expected, "second crop {name}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
