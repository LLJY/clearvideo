//! Per-session frame statistics (fixed-size histograms, so a days-long session costs no memory), the `run --stats`
//! JSONL recorder, and the per-frame scalar fields `run --stats` and `offline` share.

use crate::pipeline::{BackgroundScalars, FaceInfo, Pipeline};
use crate::spool::{Spec, Spool};
use anyhow::Result;
use cv_gpu::Timestamps;
use std::fmt;
use std::io::{self, Write};
use std::ops::Deref;
use std::path::Path;

/// The summary leaves out the first frames of a session (camera AE settling, NPU wake-up, first-use costs).
pub const WARMUP: u64 = 60;

const STEP_MS: f32 = 0.1;
const BUCKETS: usize = 2000;

/// Histogram of durations in 0.1 ms steps up to 200 ms; larger values only raise `max`.
struct Hist {
    buckets: Vec<u32>,
    n: u64,
    max: f32,
}

impl Hist {
    fn new() -> Hist {
        Hist { buckets: vec![0; BUCKETS], n: 0, max: 0.0 }
    }

    fn add(&mut self, ms: f32) {
        let i = ((ms / STEP_MS) as usize).min(BUCKETS - 1);
        self.buckets[i] += 1;
        self.n += 1;
        self.max = self.max.max(ms);
    }

    /// Upper edge of the bucket holding the `p` quantile (the exact maximum for the last bucket).
    fn percentile(&self, p: f64) -> f32 {
        if self.n == 0 {
            return 0.0;
        }
        let want = ((self.n - 1) as f64 * p).round() as u64;
        let mut seen = 0u64;
        for (i, &c) in self.buckets.iter().enumerate() {
            seen += c as u64;
            if seen > want {
                return if i == BUCKETS - 1 { self.max } else { (i + 1) as f32 * STEP_MS };
            }
        }
        self.max
    }

    fn json(&self, w: &mut impl Write) -> io::Result<()> {
        write!(
            w,
            "{{\"p50\":{:.1},\"p99\":{:.1},\"max\":{:.1}}}",
            self.percentile(0.5),
            self.percentile(0.99),
            self.max
        )
    }
}

impl fmt::Display for Hist {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "p50 {:.1} p99 {:.1} max {:.1} ms", self.percentile(0.5), self.percentile(0.99), self.max)
    }
}

/// One streaming session after its `WARMUP` frames: frames written, camera sequence gaps, processing time (dequeue
/// to write complete) and latency (capture timestamp to write complete); with `--record`, the packets of the whole
/// session (warm-up included) left out of the recording, and with `--stats`, the session's lines left out of the
/// stats file.
pub struct Stats {
    /// Frames dequeued, warm-up included.
    received: u64,
    frames: u64,
    gaps: u64,
    skipped: u64,
    /// (camera epoch, sequence) of the last frame.
    last_seq: Option<(u32, u32)>,
    /// Write-complete times (CLOCK_MONOTONIC ns) of the first and last counted frames.
    first_ns: u64,
    last_ns: u64,
    processing: Hist,
    latency: Hist,
    /// Set by `run` when the session ends (None: not recording).
    pub record_dropped: Option<u64>,
    /// Set by `run` when the session ends (None: no `--stats`).
    pub stats_dropped: Option<u64>,
}

impl Default for Stats {
    fn default() -> Stats {
        Stats {
            received: 0,
            frames: 0,
            gaps: 0,
            skipped: 0,
            last_seq: None,
            first_ns: 0,
            last_ns: 0,
            processing: Hist::new(),
            latency: Hist::new(),
            record_dropped: None,
            stats_dropped: None,
        }
    }
}

impl Stats {
    /// A frame was dequeued. A sequence jump other than +1 counts the missing frames; a new camera `epoch` (the
    /// device was reopened, its sequence restarted) only sets a new baseline.
    pub fn sequence(&mut self, seq: u32, epoch: u32) {
        self.received += 1;
        if let Some((last_epoch, last)) = self.last_seq
            && last_epoch == epoch
            && self.counting()
        {
            self.gaps += seq.wrapping_sub(last).wrapping_sub(1) as u64;
        }
        self.last_seq = Some((epoch, seq));
    }

    /// The current frame is past the warm-up.
    fn counting(&self) -> bool {
        self.received > WARMUP
    }

    pub fn skipped(&mut self) {
        if self.counting() {
            self.skipped += 1;
        }
    }

    /// The current frame reached the sink at `write_ns`; it was dequeued at `dequeue_ns` and captured at `ts_ns`.
    pub fn written(&mut self, ts_ns: u64, dequeue_ns: u64, write_ns: u64) {
        if !self.counting() {
            return;
        }
        if self.frames == 0 {
            self.first_ns = write_ns;
        }
        self.frames += 1;
        self.last_ns = write_ns;
        self.processing.add(ms(dequeue_ns, write_ns));
        self.latency.add(ms(ts_ns, write_ns));
    }

    fn seconds(&self) -> f64 {
        self.last_ns.saturating_sub(self.first_ns) as f64 * 1e-9
    }

    /// Frames per second written after the warm-up (intervals between the first and last counted writes).
    fn fps(&self) -> f64 {
        if self.frames < 2 { 0.0 } else { (self.frames - 1) as f64 / self.seconds() }
    }

    fn json(&self, w: &mut impl Write) -> io::Result<()> {
        write!(
            w,
            "{{\"summary\":{{\"warmup\":{WARMUP},\"received\":{},\"frames\":{},\"seconds\":{:.3},\"fps\":{:.3},\
             \"gaps\":{},\"skipped\":{},\"processing_ms\":",
            self.received,
            self.frames,
            self.seconds(),
            self.fps(),
            self.gaps,
            self.skipped
        )?;
        self.processing.json(w)?;
        w.write_all(b",\"latency_ms\":")?;
        self.latency.json(w)?;
        if let Some(d) = self.record_dropped {
            write!(w, ",\"record_dropped\":{d}")?;
        }
        if let Some(d) = self.stats_dropped {
            write!(w, ",\"stats_dropped\":{d}")?;
        }
        w.write_all(b"}}\n")
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} frames after a {WARMUP}-frame warm-up in {:.1} s ({:.2} fps), {} sequence gaps, {} skipped; \
             processing {}; latency {}",
            self.frames,
            self.seconds(),
            self.fps(),
            self.gaps,
            self.skipped,
            self.processing,
            self.latency
        )?;
        if let Some(d) = self.record_dropped {
            write!(f, "; {d} packets dropped from the recording")?;
        }
        if let Some(d) = self.stats_dropped {
            write!(f, "; {d} lines dropped from the stats file")?;
        }
        Ok(())
    }
}

fn ms(from_ns: u64, to_ns: u64) -> f32 {
    to_ns.saturating_sub(from_ns) as f32 * 1e-6
}

/// One written frame's times for the recorder. Times are CLOCK_MONOTONIC ns; `cpu_ms` is this thread's CPU time
/// from dequeue to write complete.
pub struct FrameRecord {
    pub sequence: u32,
    pub ts_ns: u64,
    pub epoch: u32,
    pub dequeue_ns: u64,
    pub write_ns: u64,
    pub cpu_ms: f32,
    /// GPU ms of the YUYV conversion pass: 0 when the post-chain's last pass packed the frame (`post.sharpen`).
    pub yuyv_ms: f32,
    /// With `--record`: packets left out of the recording since the engine started.
    pub record_dropped: Option<u64>,
}

/// The stats ring: a frame line is about 1.2 KB (stage times, scalars); 256 slots hold 8 s of frames.
const SPEC: Spec = Spec { thread: "cv-stats", what: "the stats file", unit: "lines", slots: 256, slot_bytes: 4096 };

/// `run --stats <file.jsonl>`: one JSON object per frame (times, then the [`scalars`]), and a `{"summary": ...}` line
/// when a session ends. Each line is formatted into a slot of a [`Spool`], whose writer thread does the file I/O (and
/// the sync at [`Spool::end_session`]); a line that finds the ring full or is longer than a slot is left out and
/// counted in [`Spool::dropped`]. Writing a line does not allocate.
pub struct Recorder(Spool);

impl Recorder {
    pub fn create(path: &Path) -> Result<Recorder> {
        Spool::create(path.to_path_buf(), &SPEC).map(Recorder)
    }

    fn line(&self, write: impl FnOnce(&mut &mut [u8]) -> io::Result<()>) {
        self.0.push_with(|slot| {
            let cap = slot.len();
            let mut w = slot;
            write(&mut w).ok()?;
            Some(cap - w.len())
        });
    }

    pub fn frame(&self, f: &FrameRecord, pipe: &Pipeline) {
        self.line(|w| Recorder::frame_json(w, f, pipe));
    }

    fn frame_json(w: &mut impl Write, f: &FrameRecord, pipe: &Pipeline) -> io::Result<()> {
        let t = pipe.timings();
        write!(
            w,
            "{{\"seq\":{},\"ts_ns\":{},\"epoch\":{},\"dequeue_ns\":{},\"write_ns\":{},\"processing_ms\":{:.3},\
             \"latency_ms\":{:.3},\"cpu_ms\":{:.3}",
            f.sequence,
            f.ts_ns,
            f.epoch,
            f.dequeue_ns,
            f.write_ns,
            ms(f.dequeue_ns, f.write_ns),
            ms(f.ts_ns, f.write_ns),
            f.cpu_ms
        )?;
        if let Some(d) = f.record_dropped {
            write!(w, ",\"record_dropped\":{d}")?;
        }
        for (key, v) in [("backbone_ms", t.backbone_ms), ("face_ms", t.face_ms), ("seg_ms", t.seg_ms)] {
            match v {
                Some(v) => write!(w, ",\"{key}\":{v:.3}")?,
                None => write!(w, ",\"{key}\":null")?,
            }
        }
        let d = t.decode;
        write!(
            w,
            ",\"gpu\":{{\"decode_submit\":{:.3},\"decode_sync\":{:.3},\"decode\":{:.3}",
            d.submit_ms, d.sync_ms, d.convert_ms
        )?;
        if let Some(pre) = t.pre {
            for (name, ts) in ["pre_a", "pre_b"].into_iter().zip(pre) {
                if let Some(ts) = ts {
                    stages(w, name, ts)?;
                }
            }
        }
        if let Some(p) = t.post {
            write!(
                w,
                ",\"post\":{{\"face_mask\":{:.3},\"face_stat\":{:.3},\"anchor_pct\":{:.3},\"facetone\":{:.3},\
                 \"sharpen\":{:.3}",
                p.face_mask, p.face_stat, p.anchor_pct, p.facetone, p.sharpen
            )?;
            // The background passes, when any ran (the final pass's composite is in `sharpen`).
            let b = p.background;
            if b.total() > 0.0 {
                write!(
                    w,
                    ",\"background\":{{\"mask_state\":{:.3},\"guide_lo\":{:.3},\"guide_ab\":{:.3},\
                     \"blur_down\":{:.3},\"blur_h\":{:.3},\"blur_v\":{:.3}}}",
                    b.mask_state, b.guide_lo, b.guide_ab, b.blur_down, b.blur_h, b.blur_v
                )?;
            }
            w.write_all(b"}")?;
        }
        write!(w, ",\"yuyv\":{:.3}}}", f.yuyv_ms)?;
        scalars(w, pipe)?;
        w.write_all(b"}\n")
    }

    pub fn skipped(&self, sequence: u32, ts_ns: u64, epoch: u32, dequeue_ns: u64) {
        self.line(|w| {
            writeln!(
                w,
                "{{\"seq\":{sequence},\"ts_ns\":{ts_ns},\"epoch\":{epoch},\"dequeue_ns\":{dequeue_ns},\"skipped\":true}}"
            )
        });
    }

    /// Queues the session summary; the file is synced by [`Spool::end_session`] (or closed by [`Spool::finish`]).
    pub fn summary(&self, s: &Stats) {
        self.line(|w| s.json(w));
    }
}

impl Deref for Recorder {
    type Target = Spool;
    fn deref(&self) -> &Spool {
        &self.0
    }
}

/// `,"name":{"label":ms,...}`: each label's GPU time since the previous timestamp of the submission.
fn stages(w: &mut impl Write, name: &str, ts: &Timestamps) -> io::Result<()> {
    write!(w, ",\"{name}\":{{")?;
    for (i, pair) in ts.windows(2).enumerate() {
        let sep = if i == 0 { "" } else { "," };
        write!(w, "{sep}\"{}\":{:.3}", pair[1].0, pair[1].1 - pair[0].1)?;
    }
    w.write_all(b"}")
}

/// The last frame's scalars as JSON fields, each with a leading comma (nothing in the bypass): `sigma` (sigma_med),
/// `scene_p95` (the deblocked luma's p95, sRGB [0, 1]), `face_fade` (the face lift's fade for it: 1 lit, 0 in a
/// near-black scene) and `face_max_gain` (the largest face gain it leaves),
/// `deblock_sigma`, `deblock_t`, `nlf` and `rej` (8 luma bands), `face` (the `[x, y, w, h]` box of the AE primary
/// the post-chain used, or null), `face_detect` (detection ran on this frame), `faces` (every tracked face, see
/// [`faces`]), `primary` (its id) and `primary_switch`, `face_score` (the primary's detection score; null: not run,
/// or not matched), `face_median` (the primary's face-core median, linear luma), `log_gain` (its EMA'd log gain),
/// `exposure` (the EMA-smoothed linear anchor multiplier; null before the first frame), `toe_bp` (ShadowToe's black
/// point), `look` (the tunables in force: anchor target, face target and largest gain, saturation, sharpen amount and
/// the linear warmth gains), `npu_ok` (the tables come from this frame's backbone dispatch), `bias`, `gtab`/`ltab`
/// as {min, max, mean}, and while a background mode is on `background` (see [`background`]).
pub fn scalars(w: &mut impl Write, pipe: &Pipeline) -> io::Result<()> {
    let (Some(s), Some((gtab, ltab, bias))) = (pipe.scalars(), pipe.tables()) else {
        return Ok(());
    };
    write!(w, ",\"sigma\":{},\"deblock_sigma\":{},\"deblock_t\":{}", s.sigma, s.deblock_sigma, s.deblock_t)?;
    write!(w, ",\"scene_p95\":{},\"face_fade\":{},\"face_max_gain\":{}", s.scene_p95, s.face_fade, s.face_max_gain)?;
    for (key, v) in [("nlf", &s.nlf), ("rej", &s.rej)] {
        write!(w, ",\"{key}\":[{}", v[0])?;
        for x in &v[1..] {
            write!(w, ",{x}")?;
        }
        w.write_all(b"]")?;
    }
    match s.face {
        Some([x, y, fw, fh]) => write!(w, ",\"face\":[{x},{y},{fw},{fh}]")?,
        None => w.write_all(b",\"face\":null")?,
    }
    write!(w, ",\"face_detect\":{}", s.detection.is_some())?;
    faces(w, &s.faces, s.primary, s.primary_switch)?;
    let fields = [
        ("face_score", s.detection.flatten()),
        ("face_median", s.face_median),
        ("log_gain", s.primary.and_then(|p| s.post.log_gain[p])),
        ("exposure", s.post.exposure),
        ("toe_bp", s.post.bp),
    ];
    for (key, v) in fields {
        match v {
            Some(v) => write!(w, ",\"{key}\":{v}")?,
            None => write!(w, ",\"{key}\":null")?,
        }
    }
    let l = &s.look;
    write!(
        w,
        ",\"look\":{{\"anchor\":{},\"face\":{},\"face_max_gain\":{},\"saturation\":{},\"sharpen\":{},\"warmth\":[{},{},{}]}}",
        l.anchor_target,
        l.face_target,
        l.face_max_gain,
        l.saturation,
        l.sharpen_amount,
        l.warmth[0],
        l.warmth[1],
        l.warmth[2]
    )?;
    write!(w, ",\"npu_ok\":{},\"bias\":[{},{},{}]", s.npu_ok, bias[0], bias[1], bias[2])?;
    for (key, t) in [("gtab", gtab), ("ltab", ltab)] {
        let (min, max) = t.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let mean = t.iter().map(|&v| v as f64).sum::<f64>() / t.len() as f64;
        write!(w, ",\"{key}\":{{\"min\":{min},\"max\":{max},\"mean\":{mean}}}")?;
    }
    if let Some(b) = &s.background {
        background(w, b)?;
    }
    if let Some(h) = &s.hands {
        hands(w, h)?;
    }
    Ok(())
}

fn hands(w: &mut impl Write, h: &crate::pipeline::HandsScalars) -> io::Result<()> {
    write!(w, ",\"hands\":{{\"sampled\":{},\"search\":{},\"active\":{},\"tracks\":[", h.sampled, h.search, h.active)?;
    for (i, t) in h.tracks.iter().flatten().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"id\":{},\"valid\":{},\"presence\":{}}}", t.id, t.valid, t.presence)?;
    }
    w.write_all(b"],\"crops\":[")?;
    if let Some(plan) = h.plan {
        for (i, crop) in plan.crops().iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{{\"id\":{},\"coeffs\":{:?}}}", crop.id, crop.coeffs)?;
        }
    }
    w.write_all(b"],\"observed_frame\":")?;
    match h.observed_frame {
        Some(frame) => write!(w, "{frame}")?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b",\"faces\":[")?;
    for (i, f) in h.faces.as_slice().iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{:?}", f.rect)?;
    }
    w.write_all(b"],\"observations\":[")?;
    for i in 0..h.observed_plan.map_or(0, |p| p.count) {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"id\":{},\"presence\":", h.observed_plan.unwrap().crops[i].id)?;
        match h.presence[i] {
            Some(v) => write!(w, "{v}")?,
            None => w.write_all(b"null")?,
        }
        w.write_all(b",\"gesture\":")?;
        match h.gesture[i] {
            Some(g) => write!(
                w,
                "\"{}\"",
                match g {
                    crate::hands::Gesture::ThumbsUp => "thumbs_up",
                    crate::hands::Gesture::ThumbsDown => "thumbs_down",
                    crate::hands::Gesture::Peace => "peace",
                    crate::hands::Gesture::Horns => "horns",
                }
            )?,
            None => w.write_all(b"null")?,
        }
        write!(w, ",\"coeffs\":{:?}}}", h.observed_plan.unwrap().crops[i].coeffs)?;
    }
    w.write_all(b"],\"event\":")?;
    match h.event {
        Some(e) => write!(w, "{{\"kind\":\"{}\",\"x\":{},\"y\":{},\"t\":{}}}", e.kind.name(), e.x, e.y, e.t)?,
        None => w.write_all(b"null")?,
    }
    for (key, value) in [("palm_ms", h.palm_ms), ("landmark0_ms", h.landmark_ms[0]), ("landmark1_ms", h.landmark_ms[1])]
    {
        match value {
            Some(v) => write!(w, ",\"{key}\":{v:.3}")?,
            None => write!(w, ",\"{key}\":null")?,
        }
    }
    w.write_all(b"}")
}

/// `,"background":{"fill":"blur","blur":0,"edge":0,"segmentation":"full","timing":"previous","mask":{"frame":N,
/// "age":1},"matte":true}`: what replaced the background (`image` once its picture is in, else `blur`), the blur and
/// edge steps, the segmentation rate and timing, the mask the frame was given (null: none) and whether the frame was
/// composited with a mask state (false: the whole frame was background).
fn background(w: &mut impl Write, b: &BackgroundScalars) -> io::Result<()> {
    write!(
        w,
        ",\"background\":{{\"fill\":\"{}\",\"blur\":{},\"edge\":{},\"segmentation\":\"{}\",\"timing\":\"{}\",\"mask\":",
        b.fill.name(),
        b.blur,
        b.edge,
        b.segmentation.name(),
        b.timing.name()
    )?;
    match b.mask {
        Some((frame, age)) => write!(w, "{{\"frame\":{frame},\"age\":{age}}}")?,
        None => w.write_all(b"null")?,
    }
    write!(w, ",\"matte\":{}}}", b.matte)
}

/// `,"faces":[{...}, ...],"primary":id,"primary_switch":bool`: the tracked faces (at most 4, by slot) with their id,
/// box, state (`tracked`, `held`, `ramping`), gain ramp, face-core median and EMA'd log gain (null: not measured), and
/// the primary's id (null: none). At most about 150 bytes per face.
fn faces(w: &mut impl Write, faces: &[Option<FaceInfo>], primary: Option<usize>, switched: bool) -> io::Result<()> {
    w.write_all(b",\"faces\":[")?;
    for (n, (slot, f)) in faces.iter().enumerate().filter_map(|(i, f)| Some((i, f.as_ref()?))).enumerate() {
        let [x, y, fw, fh] = f.rect;
        write!(
            w,
            "{}{{\"id\":{},\"slot\":{slot},\"box\":[{x},{y},{fw},{fh}],\"state\":\"{}\",\"ramp\":{}",
            if n == 0 { "" } else { "," },
            f.id,
            f.state.name(),
            f.ramp as f32
        )?;
        for (key, v) in [("median", f.median), ("log_gain", f.log_gain)] {
            match v {
                Some(v) => write!(w, ",\"{key}\":{v}")?,
                None => write!(w, ",\"{key}\":null")?,
            }
        }
        w.write_all(b"}")?;
    }
    match primary.and_then(|p| faces[p].as_ref()) {
        Some(f) => write!(w, "],\"primary\":{},\"primary_switch\":{switched}", f.id),
        None => write!(w, "],\"primary\":null,\"primary_switch\":{switched}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_overflow() {
        let mut h = Hist::new();
        for _ in 0..99 {
            h.add(5.0);
        }
        h.add(500.0);
        assert!((h.percentile(0.5) - 5.1).abs() < 1e-3);
        assert_eq!(h.percentile(1.0), 500.0);
        assert_eq!(h.max, 500.0);
    }

    /// A session whose warm-up ran on sequence numbers 0..WARMUP of epoch 0.
    fn warmed_up() -> Stats {
        let mut s = Stats::default();
        for seq in 0..WARMUP as u32 {
            s.sequence(seq * 3, 0);
            s.written(0, 0, 1_000_000_000);
        }
        s
    }

    #[test]
    fn warm_up_frames_are_left_out() {
        let s = warmed_up();
        assert_eq!((s.frames, s.gaps, s.processing.n), (0, 0, 0));
    }

    #[test]
    fn sequence_gaps_count_missing_frames_across_wraparound() {
        let mut s = warmed_up();
        for seq in [10, 11, 14, 15] {
            s.sequence(seq, 1);
        }
        assert_eq!(s.gaps, 2);
        let mut w = warmed_up();
        for seq in [u32::MAX - 1, u32::MAX, 0, 1, 3] {
            w.sequence(seq, 1);
        }
        assert_eq!(w.gaps, 1);
    }

    #[test]
    fn a_reopened_camera_restarts_the_sequence_without_gaps() {
        let mut s = warmed_up();
        for (seq, epoch) in [(500, 1), (501, 1), (0, 2), (1, 2), (3, 2)] {
            s.sequence(seq, epoch);
        }
        assert_eq!(s.gaps, 1);
    }

    #[test]
    fn fps_spans_the_counted_writes() {
        let mut s = warmed_up();
        for i in 0..31u64 {
            s.sequence(1000 + i as u32, 1);
            s.written(0, 0, 2_000_000_000 + i * 33_333_333);
        }
        assert!((s.fps() - 30.0).abs() < 1e-3, "{}", s.fps());
    }

    /// Four faces at their longest (an f32 that decayed to a denormal prints 47 characters) add under 1 KB to a frame
    /// line that is about 1.2 KB without them: it fits the 4096-byte slot of the stats spool (a longer line is dropped).
    #[test]
    fn four_faces_fit_the_spool_slot() {
        let face = |n: u32| {
            Some(FaceInfo {
                id: u32::MAX - n,
                rect: [1920, 1080, 1920, 1080],
                state: crate::face::SlotState::Ramping,
                ramp: 0.123_456_78,
                median: Some(-1e-45),
                log_gain: Some(-1e-45),
            })
        };
        let mut out = Vec::new();
        faces(&mut out, &[face(0), face(1), face(2), face(3)], Some(3), true).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.len() < 1_000, "{} bytes: {text}", text.len());
        assert!(1_800 + text.len() < SPEC.slot_bytes);
        assert!(text.ends_with("\"primary\":4294967292,\"primary_switch\":true"), "{text}");
    }
}
