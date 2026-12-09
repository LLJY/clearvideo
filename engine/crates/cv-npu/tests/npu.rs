//! `Npu` through the installed shim, on hardware (one test, so one hardware context at a time):
//! - a handle spent by an (injected) dispatch timeout refuses dispatches, and `Npu::reopen` replaces it from the same
//!   pinned directory; everything below runs on the reopened handle;
//! - `Npu::heads` holds the `svdlut_heads.bin` bytes;
//! - the backbone on the golden `an224_u8` frames of every take equals the integer oracle's features (bit-exact
//!   int32 sums, so identical scaled floats);
//! - the NPU features through `Svdlut::update(…, 0.8)` from a fresh state, against the golden (fp32) tables;
//! - `Npu::face` on B4's frame set (`tests/oracle_face.py`): the heads bit-exact vs the integer oracle, and the
//!   decoded face (box and score) equal to `npu/yunet_ref.py`'s decode of the oracle heads;
//! - no heap allocation in steady state: backbone + update + tables, and face;
//! - backbone and face dispatch p50/p99 at the engine's cadence (backbone 30 Hz, face every third frame).
//!
//! The counting allocator sees Rust allocations on the test thread (asserted 0). The C/C++ `malloc`s are counted
//! and reported (not asserted) when the process is started with an `LD_PRELOAD` library exporting
//! `uint64_t cv_malloc_count(void)` (process-wide count of malloc/calloc/realloc): XRT 2.25 allocates 4 times per
//! dispatch inside `xrt::run::start` (`shim_xdna::cmd_buffer::get_arg_bo_ids` builds a `std::vector` per submit),
//! which neither the shim nor this crate can avoid.
//! Skips when the NPU build is not installed or the oracle references have not been dumped.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::{Duration, Instant};

use common::{FaceRef, Take, max_abs};
use cv_npu::{FACE_HEADS_LEN, FACE_LUMA_LEN, FEATURES, GTAB_LEN, HEADS_FILE, LTAB_LEN, Npu, Svdlut};

const RGB224: usize = 224 * 224 * 3;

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

/// The process-wide C allocation counter of an `LD_PRELOAD`ed `cv_malloc_count`, if present.
fn c_mallocs() -> Option<unsafe extern "C" fn() -> u64> {
    let this = libloading::os::unix::Library::this();
    // SAFETY: the symbol, when present, has exactly this signature (see the module docs).
    let f = unsafe { this.get::<unsafe extern "C" fn() -> u64>(c"cv_malloc_count") }.ok().map(|s| *s);
    std::mem::forget(this);
    f
}

fn percentile(sorted: &[Duration], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize].as_secs_f64() * 1e3
}

/// `Npu::face` on every reference frame: heads bit-exact, the best face equal to `yunet_ref.decode`'s (the multi-face
/// decode puts the old winner first unless it is an empty box or narrower than 40 % of another face).
fn check_face(npu: &mut Npu, refs: &FaceRef) {
    let (mut exact, mut same, mut faces) = (0, 0, 0);
    for i in 0..refs.frames {
        let got =
            npu.face(&refs.luma[i * FACE_LUMA_LEN..][..FACE_LUMA_LEN]).unwrap().first().map(|f| (f.rect, f.score));
        let heads_ok = npu.face_heads()[..] == refs.heads[i * FACE_HEADS_LEN..][..FACE_HEADS_LEN];
        exact += heads_ok as usize;
        let d = &refs.decode[i * 6..][..6];
        let want = (d[1] != 0.0).then(|| ([d[2] as u32, d[3] as u32, d[4] as u32, d[5] as u32], d[0] as f32));
        faces += want.is_some() as usize;
        if got == want {
            same += 1;
        } else {
            println!("face frame {i}: decoded {got:?}, yunet_ref {want:?} (heads bit-exact: {heads_ok})");
        }
    }
    println!(
        "face: {exact}/{n} frames with bit-exact heads, {same}/{n} decoded as yunet_ref ({faces} with a face)",
        n = refs.frames
    );
    assert_eq!(exact, refs.frames, "YuNet heads differ from the oracle");
    assert_eq!(same, refs.frames, "decoded faces differ from yunet_ref.decode");
}

#[test]
fn npu_on_hardware() {
    if let Err(e) = cv_npu::install_dir() {
        eprintln!("SKIP: {e:#}");
        return;
    }
    // A dispatch error spends the handle; `reopen` gives a working one from the same pinned directory, and every
    // check below runs on it. CVV_NPU_FAULT=timeout (read by cvv_npu_open) fails the first handle's dispatches.
    // SAFETY: this binary runs one test, and no thread of the shim exists before the open.
    unsafe { std::env::set_var("CVV_NPU_FAULT", "timeout") };
    let opened = Npu::open();
    // SAFETY: as above; XRT's threads do not read the environment while no call is in flight.
    unsafe { std::env::remove_var("CVV_NPU_FAULT") };
    let mut npu = opened.unwrap();
    let dir = npu.dir().to_path_buf();
    let err = npu.backbone(&vec![0; RGB224]).unwrap_err();
    assert!(format!("{err:#}").contains("CVV_NPU_FAULT"), "{err:#}");
    assert!(npu.face(&vec![0; FACE_LUMA_LEN]).is_err(), "a spent handle must refuse dispatches");
    npu.reopen().unwrap();
    assert_eq!(npu.dir(), dir, "reopen must stay on the pinned version");

    // The heads are the bytes the shim hashed at open (the install is unaltered, so the file still holds them).
    let on_disk = std::fs::read(npu.dir().join(HEADS_FILE)).unwrap();
    assert!(npu.heads() == on_disk.as_slice(), "Npu::heads differs from {HEADS_FILE}");
    let mut svdlut = Svdlut::from_bytes(npu.heads()).unwrap();
    println!("NPU install: {}", npu.dir().display());

    let mut frames: Vec<u8> = Vec::new();
    for name in common::TAKES {
        let Some(take) = Take::open(name) else { continue };
        let Some(oracle) = common::oracle_features(&take) else { continue };
        let rgb = take.bytes("an224_u8", RGB224);
        let (gtab, ltab, bias) = (take.f32("gtab", GTAB_LEN), take.f32("ltab", LTAB_LEN), take.f32("bias", 3));
        let golden_feat = take.f32("feat", FEATURES);
        let (mut worst, mut exact, mut feat_vs_fp32) = (0.0f32, 0, 0.0f32);
        let mut table_err = [0.0f32; 3];
        let mut sq = [0.0f64; 2]; // squared error, gtab+ltab entries
        svdlut.reset();
        for i in 0..take.frames {
            let feat = npu.backbone(&rgb[i * RGB224..][..RGB224]).unwrap();
            let want = &oracle[i * FEATURES..][..FEATURES];
            exact += feat.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()) as usize;
            worst = worst.max(max_abs(&feat, want));
            feat_vs_fp32 = feat_vs_fp32.max(max_abs(&feat, &golden_feat[i * FEATURES..][..FEATURES]));

            svdlut.update(&feat, 0.8);
            let (g, l, b) = svdlut.tables();
            let (gg, gl) = (&gtab[i * GTAB_LEN..][..GTAB_LEN], &ltab[i * LTAB_LEN..][..LTAB_LEN]);
            table_err[0] = table_err[0].max(max_abs(g, gg));
            table_err[1] = table_err[1].max(max_abs(l, gl));
            table_err[2] = table_err[2].max(max_abs(&b, &bias[i * 3..][..3]));
            sq[0] += g.iter().zip(gg).chain(l.iter().zip(gl)).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
            sq[1] += (GTAB_LEN + LTAB_LEN) as f64;
        }
        let rmse = (sq[0] / sq[1]).sqrt();
        println!(
            "{name}: {exact}/{} frames bit-exact vs oracle, max abs {worst:.3e} (vs fp32 features {feat_vs_fp32:.3e}); \
             chain vs golden tables max abs: gtab {:.3e}, ltab {:.3e}, bias {:.3e}, rmse {rmse:.3e}",
            take.frames, table_err[0], table_err[1], table_err[2]
        );
        assert_eq!(exact, take.frames, "{name}: features differ from the oracle (max abs {worst:e})");
        frames.extend_from_slice(&rgb);
    }
    let face = common::oracle_face();
    if let Some(refs) = &face {
        check_face(&mut npu, refs);
    }
    if frames.is_empty() {
        eprintln!("SKIP: no golden takes with oracle features");
        return;
    }
    let n = frames.len() / RGB224;
    let luma = |i: usize| face.as_ref().map(|f| &f.luma[(i % f.frames) * FACE_LUMA_LEN..][..FACE_LUMA_LEN]);

    // Steady state: no allocation in backbone + update + tables, and face, after warm-up.
    let c = c_mallocs();
    let (rust0, c0) = (ALLOCATIONS.with(Cell::get), c.map(|f| unsafe { f() }));
    let mut dispatches = 0;
    for i in 0..n {
        let feat = npu.backbone(&frames[i * RGB224..][..RGB224]).unwrap();
        svdlut.update(&feat, 0.8);
        std::hint::black_box(svdlut.tables());
        dispatches += 2;
        if let Some(l) = luma(i) {
            std::hint::black_box(npu.face(l).unwrap());
            dispatches += 1;
        }
    }
    let rust = ALLOCATIONS.with(Cell::get) - rust0;
    let cpp = c.map(|f| unsafe { f() } - c0.unwrap());
    println!(
        "steady state, {n} frames ({dispatches} dispatches): {rust} Rust heap allocations, C allocations {}",
        cpp.map_or("not measured (no cv_malloc_count preload)".into(), |v| v.to_string())
    );
    assert_eq!(rust, 0);

    // The engine's cadence for 6 s: the backbone at 30 Hz, the face on every third frame; call latency p50/p99/max.
    let period = Duration::from_secs_f64(1.0 / 30.0);
    let (mut times, mut face_times) = (Vec::with_capacity(180), Vec::with_capacity(60));
    let mut next = Instant::now();
    for i in 0..180 {
        next += period;
        let t = Instant::now();
        std::hint::black_box(npu.backbone(&frames[(i % n) * RGB224..][..RGB224]).unwrap());
        times.push(t.elapsed());
        if let Some(l) = luma(i / 3).filter(|_| i % 3 == 0) {
            let t = Instant::now();
            std::hint::black_box(npu.face(l).unwrap());
            face_times.push(t.elapsed());
        }
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    for (what, times) in [("backbone at 30 Hz", &mut times), ("face at 10 Hz", &mut face_times)] {
        if times.is_empty() {
            continue;
        }
        times.sort();
        let (p50, p99, max) = (percentile(times, 0.5), percentile(times, 0.99), percentile(times, 1.0));
        println!("{what}, {} calls: p50 {p50:.2} ms, p99 {p99:.2} ms, max {max:.2} ms", times.len());
        assert!(
            p99 <= 5.0,
            "{what}: call p99 {p99:.2} ms > 5 ms (p50 {p50:.2} ms, max {max:.2} ms); this is wall time, so a live \
             ClearVoice sharing the NPU can inflate it: rerun with ClearVoice idle before treating it as a regression"
        );
    }
}
