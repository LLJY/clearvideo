//! The whole enhancement pipeline (decode, pre-chain, NPU face detection on its cadence and backbone, SVDLUT,
//! post-chain with the face box, rgb24 conversion, the scalar record `run --stats` shares, and the `--record` packet
//! and `--stats` line hand-offs) makes no Rust heap allocation per frame after warm-up, driven by the offline path.
//! A separate test binary, so the counting allocator sees only this test's thread.

use clearvideo::clip;
use clearvideo::face::FACE_EVERY;
use clearvideo::offline::Offline;
use clearvideo::stats::{FrameRecord, Recorder};
use cv_gpu::{Gpu, split_mjpeg};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{BufWriter, sink};
use std::path::PathBuf;

const TAKE: &str = "20261206-143831";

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

#[test]
fn steady_state_frames_do_not_allocate() {
    let path = PathBuf::from(std::env::var_os("HOME").expect("HOME"))
        .join(format!(".cache/clearvideo/golden/{TAKE}/{TAKE}.mjpeg"));
    let data = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; render the golden fixtures with bench/golden.py", path.display()));
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap_or_else(|e| panic!("{e:#}"));
    // The scalar records land in a buffer reserved up front (a few hundred bytes per frame), so writing them does not
    // allocate, and afterwards they show what the measured frames did.
    let (mut rgb, mut json) = (BufWriter::with_capacity(1 << 20, sink()), Vec::with_capacity(1 << 20));
    // `run --record`'s and `run --stats`' hand-offs on the frame thread (the writer threads are not counted: the
    // counter is per thread).
    let tmp = |ext: &str| std::env::temp_dir().join(format!("cv-alloc-test-{}.{ext}", std::process::id()));
    let (clip_path, stats_path) = (tmp("mjpeg"), tmp("jsonl"));
    let clip = clip::create(&clip_path).unwrap();
    let rec = Recorder::create(&stats_path).unwrap();
    let mut frames = packets.iter().enumerate().map(|(i, p)| {
        clip.push(p);
        off.frame(&gpu, i, p, &mut rgb, &mut json).unwrap();
        let t = i as u64 * 33_333_333;
        let f = FrameRecord {
            sequence: i as u32,
            ts_ns: t,
            epoch: 0,
            dequeue_ns: t + 1_000_000,
            write_ns: t + 20_000_000,
            cpu_ms: 1.0,
            yuyv_ms: 0.5,
            record_dropped: Some(clip.dropped()),
        };
        rec.frame(&f, off.pipeline());
    });
    // Warm-up: the pre-chain's first frame takes the short path; command slots and their scratch lists are created
    // on first use.
    frames.by_ref().take(3).for_each(drop);
    let before = ALLOCATIONS.with(Cell::get);
    let n = frames.count();
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    let records: Vec<&str> = std::str::from_utf8(&json).unwrap().lines().skip(3).collect();
    let detections = records.iter().filter(|r| r.contains("\"face_detect\":true")).count();
    let with_face = records.iter().filter(|r| !r.contains("\"face\":null")).count();
    let with_median = records.iter().filter(|r| !r.contains("\"face_median\":null")).count();
    let with_calib = records.iter().filter(|r| r.contains("\"nlf\":[") && r.contains("\"rej\":[")).count();
    println!(
        "{allocations} heap allocations in {n} steady-state offline frames ({TAKE}; {detections} face detections, \
         {with_face} frames with a face box)"
    );
    assert_eq!(records.len(), n);
    assert!(detections >= n / FACE_EVERY as usize && with_face == n, "the measured frames must run the face path");
    assert_eq!((with_median, with_calib), (n, n), "every record carries the face-core median and the calibration");
    assert_eq!(allocations, 0);
    assert_eq!(clip.dropped(), 0);
    assert_eq!(rec.dropped(), 0);
    drop((clip, rec));
    let recorded = std::fs::read(&clip_path).unwrap();
    let stats = std::fs::read_to_string(&stats_path).unwrap();
    std::fs::remove_file(&clip_path).unwrap();
    std::fs::remove_file(&stats_path).unwrap();
    assert!(recorded == packets.concat(), "the recording must hold every packet, in order");
    let lines: Vec<&str> = stats.lines().collect();
    assert_eq!(lines.len(), packets.len(), "the stats file must hold a line per frame");
    assert!(lines.iter().enumerate().all(|(i, l)| l.starts_with(&format!("{{\"seq\":{i},"))), "in order");
    assert!(lines.iter().skip(3).all(|l| l.contains("\"face_detect\":") && l.ends_with('}')), "with the scalars");
}
