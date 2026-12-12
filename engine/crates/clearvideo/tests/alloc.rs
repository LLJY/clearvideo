//! The whole enhancement pipeline (decode, pre-chain, NPU face detection on its cadence and backbone, SVDLUT,
//! post-chain with the face box, rgb24 conversion, the scalar record `run --stats` shares, and the `--record` packet
//! and `--stats` line hand-offs) makes no Rust heap allocation per frame after warm-up, driven by the offline path;
//! nor does it with the background on, blurred or replaced (the segmentation input pass, the mask upload, the
//! segmentation calls, the hand-off, the compositor's passes, its scalars and the `background` status). A separate
//! test binary, so the counting allocator sees only this test's thread and the pipeline's NPU threads; the tests run
//! one at a time, so each sees its own pipeline's.

use clearvideo::clip;
use clearvideo::face::FACE_EVERY;
use clearvideo::look::{BackgroundMode, CVBG_H, CVBG_W, Look, Reactions, Segmentation, SegmentationTiming};
use clearvideo::offline::Offline;
use clearvideo::state::BackgroundState;
use clearvideo::stats::{FrameRecord, Recorder};
use cv_gpu::{Gpu, split_mjpeg};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{BufWriter, sink};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

const TAKE: &str = "20261206-143831";

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// Allocations on the face-detection thread (`cv-face`), which runs YuNet for the frames.
static FACE_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
/// Allocations on the segmentation thread (`cv-seg`), which runs the segmentation calls.
static SEG_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static HAND_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn one_at_a_time() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
    let mut name = [0u8; 16];
    // SAFETY: the calling thread and a buffer of the kernel's 16-byte name limit; this does not allocate.
    unsafe { libc::pthread_getname_np(libc::pthread_self(), name.as_mut_ptr().cast(), name.len()) };
    if name.starts_with(b"cv-face\0") {
        FACE_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    } else if name.starts_with(b"cv-seg\0") {
        SEG_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    } else if name.starts_with(b"cv-hands\0") {
        HAND_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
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
    let _serial = one_at_a_time();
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
    let (before, face_before) = (ALLOCATIONS.with(Cell::get), FACE_ALLOCATIONS.load(Ordering::Relaxed));
    let n = frames.count();
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    let face_allocations = FACE_ALLOCATIONS.load(Ordering::Relaxed) - face_before;
    let records: Vec<&str> = std::str::from_utf8(&json).unwrap().lines().skip(3).collect();
    let detections = records.iter().filter(|r| r.contains("\"face_detect\":true")).count();
    let with_face = records.iter().filter(|r| !r.contains("\"face\":null")).count();
    let with_median = records.iter().filter(|r| !r.contains("\"face_median\":null")).count();
    let with_calib = records.iter().filter(|r| r.contains("\"nlf\":[") && r.contains("\"rej\":[")).count();
    println!(
        "{allocations} heap allocations ({face_allocations} on the face thread) in {n} steady-state offline frames \
         ({TAKE}; {detections} face detections, {with_face} frames with a face box)"
    );
    assert_eq!(records.len(), n);
    assert!(detections >= n / FACE_EVERY as usize && with_face == n, "the measured frames must run the face path");
    assert_eq!((with_median, with_calib), (n, n), "every record carries the face-core median and the calibration");
    assert_eq!((allocations, face_allocations), (0, 0));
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

/// The same with the background on, Blur and then Image, at both rates and both timings, switched live: every measured
/// frame gets the mask its schedule gives (with "previous" timing the previous segmenting frame's, age 1 at the full
/// rate and 1 or 2 at the light one; with "current" a segmenting frame's own, age 0, and 0 or 1 at the light rate) and
/// is composited with a mask state, while the look's edge and blur steps change every few frames (a look change within
/// a mode); neither the frame thread nor the NPU threads allocate. Skips (with a message) when the NPU build cannot
/// segment.
#[test]
fn segmentation_frames_do_not_allocate() {
    let _serial = one_at_a_time();
    let path = PathBuf::from(std::env::var_os("HOME").expect("HOME"))
        .join(format!(".cache/clearvideo/golden/{TAKE}/{TAKE}.mjpeg"));
    let data = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; render the golden fixtures with bench/golden.py", path.display()));
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap_or_else(|e| panic!("{e:#}"));
    if let BackgroundState::Unavailable(reason) = off.pipeline_mut().background_state() {
        eprintln!("SKIP: the NPU build cannot segment: {reason}");
        return;
    }
    // A synthetic picture for Image mode: a gradient.
    let picture = std::env::temp_dir().join(format!("cv-alloc-seg-{}.cvbg", std::process::id()));
    let mut cvbg = b"CVBG\x01\x00\x00\x00".to_vec();
    cvbg.extend(CVBG_W.to_le_bytes());
    cvbg.extend(CVBG_H.to_le_bytes());
    cvbg.extend((0..CVBG_W * CVBG_H).flat_map(|i| [(i % CVBG_W / 8) as u8, (i / CVBG_W / 5) as u8, 128, 255]));
    std::fs::write(&picture, cvbg).unwrap();
    let (mut rgb, mut json) = (BufWriter::with_capacity(1 << 20, sink()), Vec::with_capacity(1 << 20));
    let stats_path = std::env::temp_dir().join(format!("cv-alloc-seg-{}.jsonl", std::process::id()));
    let rec = Recorder::create(&stats_path).unwrap();
    let mut index = 0usize;
    let (full, light) = (Segmentation::Full, Segmentation::Light);
    let (previous, current) = (SegmentationTiming::Previous, SegmentationTiming::Current);
    let settings =
        [(full, previous, &[1][..]), (light, previous, &[1, 2]), (full, current, &[0]), (light, current, &[0, 1])];
    for (mode, (rate, timing, ages)) in
        [BackgroundMode::Blur, BackgroundMode::Image].into_iter().flat_map(|m| settings.map(|s| (m, s)))
    {
        // The looks of this setting: every edge step, with the blur step against it.
        let looks: Vec<Look> = (-2..=2)
            .map(|edge| Look {
                background: mode,
                segmentation: rate,
                segmentation_timing: timing,
                edge,
                blur: -edge,
                background_image: picture.clone(),
                ..Look::default()
            })
            .collect();
        off.pipeline_mut().set_look(&looks[2]);
        off.pipeline_mut().settle();
        let mut frame = |p: &[u8], json: &mut Vec<u8>| {
            if index.is_multiple_of(4) {
                off.pipeline_mut().set_look(&looks[index / 4 % looks.len()]);
            }
            off.frame(&gpu, index, p, &mut rgb, json).unwrap();
            let t = index as u64 * 33_333_333;
            let f = FrameRecord {
                sequence: index as u32,
                ts_ns: t,
                epoch: 0,
                dequeue_ns: t + 1_000_000,
                write_ns: t + 20_000_000,
                cpu_ms: 1.0,
                yuyv_ms: 0.5,
                record_dropped: None,
            };
            rec.frame(&f, off.pipeline());
            assert_eq!(off.pipeline_mut().background_state(), BackgroundState::Available);
            index += 1;
        };
        // Warm-up: the first frames of a setting (a new schedule, its first mask; the compositor's images).
        packets[..3].iter().for_each(|p| frame(p, &mut json));
        let (counted, face_counted, seg_counted) = (
            ALLOCATIONS.with(Cell::get),
            FACE_ALLOCATIONS.load(Ordering::Relaxed),
            SEG_ALLOCATIONS.load(Ordering::Relaxed),
        );
        let measured_from = json.len();
        packets[3..].iter().for_each(|p| frame(p, &mut json));
        let allocations = ALLOCATIONS.with(Cell::get) - counted;
        let face_allocations = FACE_ALLOCATIONS.load(Ordering::Relaxed) - face_counted;
        let seg_allocations = SEG_ALLOCATIONS.load(Ordering::Relaxed) - seg_counted;
        let records: Vec<&str> = std::str::from_utf8(&json[measured_from..]).unwrap().lines().collect();
        let counts: Vec<usize> =
            ages.iter().map(|a| records.iter().filter(|r| r.contains(&format!("\"age\":{a}}}"))).count()).collect();
        let fill = format!("\"fill\":\"{}\"", mode.name());
        let composited = records.iter().filter(|r| r.contains(&fill) && r.contains("\"matte\":true")).count();
        println!(
            "{mode:?} {rate:?} {timing:?}: {allocations} heap allocations ({face_allocations} on the face thread, \
             {seg_allocations} on the segmentation thread) in {} measured frames, with masks of age {ages:?}: {counts:?}",
            records.len()
        );
        let setting = format!("{mode:?} {rate:?} {timing:?}");
        assert_eq!(counts.iter().sum::<usize>(), records.len(), "{setting}: every frame needs a mask of age {ages:?}");
        assert!(counts.iter().all(|&n| n > 0), "{setting}: masks of each age in {ages:?}");
        assert_eq!(composited, records.len(), "{setting}: every measured frame composited with a mask state");
        assert_eq!((allocations, face_allocations, seg_allocations), (0, 0, 0), "{setting}");
    }
    std::fs::remove_file(&picture).unwrap();
    assert_eq!(rec.dropped(), 0);
    drop(rec);
    let stats = std::fs::read_to_string(&stats_path).unwrap();
    std::fs::remove_file(&stats_path).unwrap();
    assert!(stats.lines().skip(1).all(|l| l.contains("\"seg_ms\":") && l.contains("\"background\":")));
}

/// The same through the multi-face takes: zero to four faces, simultaneous mask changes, births, a slot freed and
/// taken by a new face, faces fading out, primary switches and expiry, and the stats lines at their longest. The
/// first half of `multi-synth-c` (up to four faces) is the warm-up; the rest of it and all of `a` and `b` after it (one
/// continuous stream: `b` starts on `a`'s leftovers) are measured.
#[test]
fn multi_face_frames_do_not_allocate() {
    let _serial = one_at_a_time();
    let packets = |take: &str| {
        let path = PathBuf::from(std::env::var_os("HOME").expect("HOME"))
            .join(format!(".cache/clearvideo/golden/{take}/{take}.mjpeg"));
        let data = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{}: {e}; render with bench/golden.py --multi", path.display()));
        split_mjpeg(&data).unwrap().into_iter().map(<[u8]>::to_vec).collect::<Vec<_>>()
    };
    let takes = ["multi-synth-c", "multi-synth-a", "multi-synth-b"].map(packets);
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap_or_else(|e| panic!("{e:#}"));
    let (mut rgb, mut json) = (BufWriter::with_capacity(1 << 20, sink()), Vec::with_capacity(8 << 20));
    let stats_path = std::env::temp_dir().join(format!("cv-alloc-multi-{}.jsonl", std::process::id()));
    let rec = Recorder::create(&stats_path).unwrap();
    let (warm, total) = (takes[0].len() / 2, takes.iter().map(Vec::len).sum::<usize>());
    let mut index = 0usize;
    loop_frames(&takes, &mut index, warm, &gpu, &mut off, &mut rgb, &mut json, &rec);
    let (measured_from, counted) = (json.len(), ALLOCATIONS.with(Cell::get));
    let face_counted = FACE_ALLOCATIONS.load(Ordering::Relaxed);
    loop_frames(&takes, &mut index, total - warm, &gpu, &mut off, &mut rgb, &mut json, &rec);
    let allocations = ALLOCATIONS.with(Cell::get) - counted;
    let face_allocations = FACE_ALLOCATIONS.load(Ordering::Relaxed) - face_counted;
    let text = std::str::from_utf8(&json[measured_from..]).unwrap();
    let records: Vec<&str> = text.lines().collect();
    let faces_in = |r: &str| r.matches("\"slot\":").count();
    let mut by_count = [0usize; 5];
    records.iter().for_each(|r| by_count[faces_in(r)] += 1);
    let slots_used: Vec<bool> = (0..4).map(|s| records.iter().any(|r| r.contains(&format!("\"slot\":{s},")))).collect();
    let (switches, ramping) = (
        records.iter().filter(|r| r.contains("\"primary_switch\":true")).count(),
        records.iter().filter(|r| r.contains("\"state\":\"ramping\"")).count(),
    );
    println!(
        "{allocations} heap allocations ({face_allocations} on the face thread) in {} measured frames: frames with \
         0..4 faces {by_count:?}, slots used {slots_used:?}, {switches} primary switches, {ramping} frames with a \
         fading face",
        records.len()
    );
    assert!(by_count.iter().all(|&n| n > 0), "0 to 4 faces must all occur: {by_count:?}");
    assert!(slots_used.iter().all(|&u| u) && switches > 0 && ramping > 0);
    assert_eq!((allocations, face_allocations), (0, 0));
    let longest = records.iter().map(|r| r.len()).max().unwrap();
    assert_eq!(rec.dropped(), 0, "every stats line fits the spool slot (longest scalar part {longest} bytes)");
    drop(rec);
    let stats = std::fs::read_to_string(&stats_path).unwrap();
    std::fs::remove_file(&stats_path).unwrap();
    assert_eq!(stats.lines().count(), total, "a stats line per frame");
    println!("longest stats line {} bytes", stats.lines().map(str::len).max().unwrap());
}

/// Real gestures cover both sampled and unsampled frames while an effect is active, including palm reacquisition.
#[test]
fn reactions_frames_do_not_allocate() {
    let _serial = one_at_a_time();
    let path =
        PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".local/share/clearvideo/clips/gestures.mjpeg");
    let data = std::fs::read(path).expect("gesture take");
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap();
    off.pipeline_mut().set_look(&Look { reactions: Reactions::On, ..Look::default() });
    off.pipeline_mut().settle();
    assert_eq!(off.pipeline_mut().reactions_state(), BackgroundState::Available);
    let mut json = Vec::with_capacity(16384);
    let mut totals = [0usize; 4];
    let mut allocations = [0u64; 3];
    for (i, jpeg) in packets.iter().enumerate() {
        json.clear();
        let before = [
            ALLOCATIONS.with(Cell::get),
            FACE_ALLOCATIONS.load(Ordering::Relaxed),
            HAND_ALLOCATIONS.load(Ordering::Relaxed),
        ];
        off.frame(&gpu, i, jpeg, &mut sink(), &mut json).unwrap();
        let after = [
            ALLOCATIONS.with(Cell::get),
            FACE_ALLOCATIONS.load(Ordering::Relaxed),
            HAND_ALLOCATIONS.load(Ordering::Relaxed),
        ];
        if i < 3 {
            continue;
        }
        for j in 0..3 {
            allocations[j] += after[j] - before[j];
        }
        let h = off.pipeline().scalars().unwrap().hands.unwrap();
        totals[usize::from(h.sampled)] += 1;
        if h.active > 0 {
            totals[2 + usize::from(h.sampled)] += 1;
        }
    }
    println!(
        "reactions allocations main/face/hands {allocations:?}; unsampled/sampled/active-unsampled/active-sampled {totals:?}"
    );
    assert_eq!(allocations, [0; 3]);
    assert!(totals.iter().all(|&n| n > 0), "must cover each hand/effect path");
    off.pipeline_mut().set_look(&Look::default());
    assert_eq!(off.pipeline_mut().reactions_state(), BackgroundState::Available);
    off.frame(&gpu, packets.len(), packets[0], &mut sink(), &mut sink()).unwrap();
    assert!(off.pipeline().scalars().unwrap().hands.is_none());
}

/// Runs `n` frames of the concatenated `takes` from `*index`.
#[allow(clippy::too_many_arguments)]
fn loop_frames(
    takes: &[Vec<Vec<u8>>],
    index: &mut usize,
    n: usize,
    gpu: &Gpu,
    off: &mut Offline,
    rgb: &mut BufWriter<std::io::Sink>,
    json: &mut Vec<u8>,
    rec: &Recorder,
) {
    for _ in 0..n {
        let (mut at, mut take) = (*index, 0);
        while at >= takes[take].len() {
            at -= takes[take].len();
            take += 1;
        }
        off.frame(gpu, *index, &takes[take][at], rgb, json).unwrap();
        let t = *index as u64 * 33_333_333;
        let f = FrameRecord {
            sequence: *index as u32,
            ts_ns: t,
            epoch: 0,
            dequeue_ns: t + 1_000_000,
            write_ns: t + 20_000_000,
            cpu_ms: 1.0,
            yuyv_ms: 0.5,
            record_dropped: Some(0),
        };
        rec.frame(&f, off.pipeline());
        *index += 1;
    }
}
