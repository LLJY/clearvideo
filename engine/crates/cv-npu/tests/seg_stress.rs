//! Segmentation handles opened and closed while the resident design dispatches, on hardware (ignored: run it alone,
//! behind the hardware lock, with `--ignored --nocapture`, then look for `aie2_` errors in `journalctl -k`).
//!
//! The engine's `cv-seg` thread opens its handle (about 121 ms, a hardware context of its own) and closes it (about
//! 10 ms) outside the NPU link, so either may overlap a resident backbone or YuNet dispatch in the other context;
//! only the segmentation calls hold the link. For [`STRESS`] one thread dispatches the backbone and YuNet back to back
//! on the golden references, each output checked bit-exact against the integer oracle, while the other opens a
//! segmentation handle, runs one call on it holding the link (as the engine does; also checked bit-exact) and closes
//! it, over and over. No call or open may fail and every output must be bit-exact. It reports how many resident
//! dispatches overlapped an open or a close, the dispatch, open and close times, and the resident set size before
//! and after (a leak per handle would show there).

mod common;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use common::{Take, seg_ref, seg_rgbx};
use cv_npu::{FACE_HEADS_LEN, FACE_LUMA_LEN, FEATURES, Npu, SEG_ALPHA_BYTES, SEG_H, SEG_IN_ROW, SEG_W, Seg};

const STRESS: Duration = Duration::from_secs(60);
const RGB224: usize = 224 * 224 * 3;
const SEG_TAKE: &str = "20261206-143831";

/// The process's resident set (VmRSS), in MiB.
fn rss_mib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib: f64 =
        status.lines().find_map(|l| l.strip_prefix("VmRSS:")).unwrap().trim().trim_end_matches(" kB").parse().unwrap();
    kib / 1024.0
}

/// p50 / p99 / max in ms.
fn summary(mut v: Vec<Duration>) -> String {
    if v.is_empty() {
        return "-".into();
    }
    v.sort();
    let at = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize].as_secs_f64() * 1e3;
    format!("{:.2} / {:.2} / {:.2} ms ({} calls)", at(0.5), at(0.99), at(1.0), v.len())
}

#[test]
#[ignore = "hardware stress, 60 s: run alone behind the hardware lock"]
fn seg_open_and_close_beside_resident_dispatches() {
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
    // The resident references: the golden backbone frames with the oracle's features, and YuNet's frames and heads.
    let (mut rgb, mut feat) = (Vec::new(), Vec::new());
    for name in common::TAKES {
        let Some(take) = Take::open(name) else { continue };
        let Some(oracle) = common::oracle_features(&take) else { continue };
        rgb.extend(take.bytes("an224_u8", RGB224));
        feat.extend(oracle);
    }
    let (Some(face), false) = (common::oracle_face(), rgb.is_empty()) else {
        eprintln!("SKIP: the resident references are missing");
        return;
    };
    // The segmentation references: one take's inputs and alphas.
    let frame = 3 * SEG_W * SEG_H;
    let (Some(x), Some(alphas)) =
        (seg_ref(&format!("x_{SEG_TAKE}.npy"), frame), seg_ref(&format!("alpha_{SEG_TAKE}.npy"), SEG_ALPHA_BYTES))
    else {
        return;
    };
    let inputs: Vec<Vec<u8>> = x.chunks(frame).map(|f| seg_rgbx(f, SEG_IN_ROW)).collect();
    println!("NPU build {}; resident set {:.0} MiB", npu.dir().display(), rss_mib());

    let link = Mutex::new(npu);
    let stop = AtomicBool::new(false);
    // An open or a close is in progress (outside the link), and how many resident dispatches overlapped one.
    let (busy, overlapped) = (AtomicBool::new(false), AtomicU32::new(0));
    let failures = Mutex::new(Vec::<String>::new());
    let fail = |what: String| {
        failures.lock().unwrap_or_else(PoisonError::into_inner).push(what);
        stop.store(true, Ordering::SeqCst);
    };
    let rss0 = rss_mib();
    let start = Instant::now();
    let (resident, seg) = std::thread::scope(|s| {
        let resident = s.spawn(|| {
            let (mut backbone, mut yunet) = (Vec::new(), Vec::new());
            let (frames, faces) = (rgb.len() / RGB224, face.frames);
            let mut i = 0;
            while !stop.load(Ordering::SeqCst) {
                let during = busy.load(Ordering::SeqCst);
                let mut npu = link.lock().unwrap();
                let k = i % frames;
                let t = Instant::now();
                match npu.backbone(&rgb[k * RGB224..][..RGB224]) {
                    Ok(f) => {
                        backbone.push(t.elapsed());
                        let want = &feat[k * FEATURES..][..FEATURES];
                        if !f.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()) {
                            fail(format!("backbone call {i} (frame {k}) differs from the oracle"));
                        }
                    }
                    Err(e) => fail(format!("backbone call {i}: {e:#}")),
                }
                let k = i % faces;
                let t = Instant::now();
                match npu.face(&face.luma[k * FACE_LUMA_LEN..][..FACE_LUMA_LEN]) {
                    Ok(_) => {
                        yunet.push(t.elapsed());
                        if npu.face_heads()[..] != face.heads[k * FACE_HEADS_LEN..][..FACE_HEADS_LEN] {
                            fail(format!("YuNet call {i} (frame {k}) differs from the oracle"));
                        }
                    }
                    Err(e) => fail(format!("YuNet call {i}: {e:#}")),
                }
                drop(npu);
                if during || busy.load(Ordering::SeqCst) {
                    overlapped.fetch_add(2, Ordering::Relaxed);
                }
                i += 1;
                // Room for the segmentation call to take the link (std's mutex is not fair).
                std::thread::sleep(Duration::from_micros(200));
            }
            (backbone, yunet)
        });
        let (mut opens, mut closes, mut calls) = (Vec::new(), Vec::new(), Vec::new());
        let mut alpha = vec![0u8; SEG_ALPHA_BYTES];
        let mut cycle = 0;
        while start.elapsed() < STRESS && !stop.load(Ordering::SeqCst) {
            busy.store(true, Ordering::SeqCst);
            let t = Instant::now();
            let opened = Seg::open(&lib);
            busy.store(false, Ordering::SeqCst);
            let mut handle = match opened {
                Ok(h) => h,
                Err(e) => {
                    fail(format!("open {cycle}: {e:#}"));
                    break;
                }
            };
            opens.push(t.elapsed());
            let k = cycle % inputs.len();
            let held = link.lock().unwrap();
            let t = Instant::now();
            let ran = handle.run(&inputs[k], SEG_IN_ROW, &mut alpha);
            calls.push(t.elapsed());
            drop(held);
            match ran {
                Ok(()) if alpha[..] != alphas[k * SEG_ALPHA_BYTES..][..SEG_ALPHA_BYTES] => {
                    fail(format!("segmentation call {cycle} (frame {k}) differs from the oracle"));
                }
                Ok(()) => {}
                Err(e) => fail(format!("segmentation call {cycle}: {e:#}")),
            }
            busy.store(true, Ordering::SeqCst);
            let t = Instant::now();
            drop(handle);
            closes.push(t.elapsed());
            busy.store(false, Ordering::SeqCst);
            cycle += 1;
        }
        stop.store(true, Ordering::SeqCst);
        (resident.join().unwrap(), (opens, calls, closes))
    });
    let (backbone, yunet) = resident;
    let (opens, calls, closes) = seg;
    let n = opens.len();
    println!(
        "{:.1} s: {n} segmentation open/call/close cycles; {} resident dispatches, {} of them overlapping an open or a \
         close",
        start.elapsed().as_secs_f64(),
        backbone.len() + yunet.len(),
        overlapped.load(Ordering::Relaxed)
    );
    println!("  backbone {}", summary(backbone));
    println!("  YuNet    {}", summary(yunet));
    println!("  seg open {}", summary(opens));
    println!("  seg call {}", summary(calls));
    println!("  seg close {}", summary(closes));
    println!("  resident set {rss0:.0} MiB before, {:.0} MiB after", rss_mib());
    let failures = failures.into_inner().unwrap_or_else(PoisonError::into_inner);
    assert!(failures.is_empty(), "{} failures, first: {}", failures.len(), failures[0]);
    assert!(start.elapsed() >= STRESS, "stopped early");
}
