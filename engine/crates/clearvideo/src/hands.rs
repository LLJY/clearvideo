//! C2's allocation-free hand geometry, decoder, adaptive source-time tracker and trigger.
//! Port of bench/gestures.py; model/world handedness outputs are deliberately unused.

use anyhow::{Result, ensure};
pub use cv_pre::{HandCoeffs, palm_coeffs};
use std::f64::consts::PI;

pub const HOLD_NS: u64 = 500_000_000;
pub const COOLDOWN_NS: u64 = 3_000_000_000;
pub const EXPIRY_NS: u64 = 500_000_000;
const PALM_IDS: [usize; 7] = [0, 5, 9, 13, 17, 1, 2];
const ROI_IDS: [usize; 12] = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];
pub type Points = [[f64; 3]; 21];
pub type Observation<'a> = (u64, &'a Hand);

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn xy(p: [f64; 3]) -> [f64; 2] {
    [p[0], p[1]]
}
fn norm(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(sub(xy(a), xy(b)))
}
fn cosine(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) / (norm(a) * norm(b)).max(1e-12)
}
fn theta(wrist: [f64; 2], middle: [f64; 2]) -> f64 {
    let d = sub(middle, wrist);
    (d[1].atan2(d[0]) + PI / 2.0 + PI).rem_euclid(2.0 * PI) - PI
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Roi {
    pub cx: f64,
    pub cy: f64,
    pub size: f64,
    pub theta: f64,
}
impl Roi {
    pub fn coeffs(self) -> Result<HandCoeffs> {
        let c = self.theta.cos() * (self.size / 224.0);
        let s = self.theta.sin() * (self.size / 224.0);
        let a = [[c, -s, self.cx - (c * 112.0 - s * 112.0)], [s, c, self.cy - (s * 112.0 + c * 112.0)]];
        let mut out = [[0; 3]; 2];
        for (dst, src) in out.iter_mut().flatten().zip(a.into_iter().flatten()) {
            let q = (src * 65536.0 + 0.5).floor();
            ensure!(q.is_finite() && q.abs() <= i32::MAX as f64, "ROI coefficients outside int32 Q16");
            *dst = q as i32;
        }
        Ok(out)
    }
}
fn roi(center: [f64; 2], w: f64, h: f64, theta: f64, scale: f64, shift: f64) -> Roi {
    Roi {
        cx: center[0] - theta.sin() * (shift * h),
        cy: center[1] + theta.cos() * (shift * h),
        size: w.max(h).max(1.0) * scale,
        theta,
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Palm {
    pub bbox: [f64; 4],
    pub keypoints: [[f64; 2]; 7],
    pub score: f64,
}
pub fn roi_from_palm(p: &Palm) -> Roi {
    let [x, y, w, h] = p.bbox;
    roi([x + w / 2.0, y + h / 2.0], w, h, theta(p.keypoints[0], p.keypoints[2]), 2.6, -0.5)
}
pub fn roi_from_landmarks(p: &Points) -> Roi {
    let t = theta(xy(p[0]), xy(p[9]));
    let (c, s) = (t.cos(), t.sin());
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for i in ROI_IDS {
        let local = [p[i][0] * c + p[i][1] * s, -p[i][0] * s + p[i][1] * c];
        for k in 0..2 {
            lo[k] = lo[k].min(local[k]);
            hi[k] = hi[k].max(local[k]);
        }
    }
    let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    roi([mid[0] * c - mid[1] * s, mid[0] * s + mid[1] * c], hi[0] - lo[0], hi[1] - lo[1], t, 2.0, -0.1)
}
fn map(p: [f64; 2], a: HandCoeffs) -> [f64; 2] {
    a.map(|r| p[0] * (r[0] as f64 / 65536.0) + p[1] * (r[1] as f64 / 65536.0) + r[2] as f64 / 65536.0)
}
fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let v = ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0.0)
        * ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0.0);
    v / (a[2] * a[3] + b[2] * b[3] - v).max(1e-12)
}
fn bounds(p: &Points) -> [f64; 4] {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for i in PALM_IDS {
        for k in 0..2 {
            lo[k] = lo[k].min(p[i][k]);
            hi[k] = hi[k].max(p[i][k]);
        }
    }
    [lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]]
}
/// Stable score-first plain NMS, at most two detections. Scratch is stack-owned, never allocated.
/// The two returned slots are packed (Some before None).
pub fn decode_palms(boxes: &[[f32; 18]; 2016], logits: &[f32; 2016], coeffs: HandCoeffs) -> [Option<Palm>; 2] {
    let scores = logits.map(|l| 1.0 / (1.0 + (-f64::from(l).clamp(-100.0, 100.0)).exp()));
    let mut order: [u16; 2016] = std::array::from_fn(|i| i as u16);
    order.sort_unstable_by(|a, b| {
        let (sa, sb) = (scores[*a as usize], scores[*b as usize]);
        sa.is_nan().cmp(&sb.is_nan()).then_with(|| sb.total_cmp(&sa)).then(a.cmp(b))
    });
    let mut found: [Option<Palm>; 2] = [None; 2];
    let mut n = 0;
    for i in order {
        let i = i as usize;
        let b = boxes[i].map(f64::from);
        if scores[i] < 0.6 {
            break;
        }
        if !b.iter().all(|v| v.is_finite()) || b[2] <= 0.0 || b[3] <= 0.0 {
            continue;
        }
        let (cell, grid) = if i < 1152 { (i / 2, 24) } else { ((i - 1152) / 6, 12) };
        // ANCHORS is fp32; its multiplication for keypoints is fp32 too, unlike the box centre.
        let anchor =
            [((cell % grid) as f64 + 0.5) / grid as f64, ((cell / grid) as f64 + 0.5) / grid as f64].map(|v| v as f32);
        let center = [f64::from(anchor[0]) * 192.0 + b[0], f64::from(anchor[1]) * 192.0 + b[1]];
        let lo = map([center[0] - b[2] / 2.0, center[1] - b[3] / 2.0], coeffs);
        let hi = map([center[0] + b[2] / 2.0, center[1] + b[3] / 2.0], coeffs);
        let bbox = [lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]];
        if found.iter().flatten().any(|p| iou(bbox, p.bbox) > 0.3) {
            continue;
        }
        let keypoints = std::array::from_fn(|k| {
            map([b[4 + 2 * k] + f64::from(anchor[0] * 192.0), b[5 + 2 * k] + f64::from(anchor[1] * 192.0)], coeffs)
        });
        found[n] = Some(Palm { bbox, keypoints, score: scores[i] });
        n += 1;
        if n == 2 {
            break;
        }
    }
    found
}
#[derive(Clone, Copy, Debug)]
pub struct Hand {
    pub points: Points,
    pub presence: f64,
}
impl Hand {
    pub fn valid(&self) -> bool {
        self.presence >= 0.8 && self.points.iter().flatten().all(|v| v.is_finite()) && palm_size(&self.points) >= 8.0
    }
}
pub fn decode_landmarks(raw: &[f32; 63], presence: f32, coeffs: HandCoeffs) -> Hand {
    let scale = norm([coeffs[0][0] as f64, coeffs[1][0] as f64]) / 65536.0;
    Hand {
        points: std::array::from_fn(|i| {
            let xy = map([f64::from(raw[3 * i]), f64::from(raw[3 * i + 1])], coeffs);
            [xy[0], xy[1], f64::from(raw[3 * i + 2]) * scale]
        }),
        presence: f64::from(presence),
    }
}
pub fn palm_size(p: &Points) -> f64 {
    distance(p[9], p[0])
}
fn straight(p: &Points, m: usize, threshold: f64) -> bool {
    let a = sub(xy(p[m + 1]), xy(p[m]));
    let b = sub(xy(p[m + 2]), xy(p[m + 1]));
    let c = sub(xy(p[m + 3]), xy(p[m + 2]));
    cosine(a, b) >= threshold && cosine(b, c) >= threshold
}
fn finger_states(p: &Points) -> ([bool; 4], [bool; 4], bool) {
    let s = palm_size(p);
    let mut extended = [false; 4];
    let mut curled = [false; 4];
    for (i, m) in [5, 9, 13, 17].into_iter().enumerate() {
        let dm = distance(p[m + 3], p[m]);
        let dt = distance(p[m + 3], p[0]);
        let dp = distance(p[m + 1], p[0]);
        extended[i] = straight(p, m, 0.65) && dt >= dp + 0.12 * s && dm >= 0.5 * s;
        curled[i] = !extended[i] && (dt <= dp + 0.2 * s || dm <= 0.95 * s);
    }
    // A thumbs-up/down grip bends the thumb at its base; only the IP needs to be extended.
    let thumb = cosine(sub(xy(p[3]), xy(p[2])), sub(xy(p[4]), xy(p[3]))) >= 0.5 && distance(p[4], p[2]) >= 0.45 * s;
    (extended, curled, thumb)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gesture {
    ThumbsUp,
    ThumbsDown,
    Peace,
    Horns,
}
pub fn gesture(p: &Points) -> Option<Gesture> {
    let s = palm_size(p);
    if !p.iter().flatten().all(|v| v.is_finite()) || s < 8.0 {
        return None;
    }
    let (e, c, thumb) = finger_states(p);
    if c.into_iter().filter(|v| *v).count() >= 3 && !e.into_iter().any(|v| v) && thumb {
        let [dx, dy] = sub(xy(p[4]), xy(p[2]));
        if dy.abs() >= 0.4 * s && dx.abs() <= dy.abs() && (p[4][1] - p[3][1]).abs() >= 0.1 * s {
            return Some(if dy < 0.0 { Gesture::ThumbsUp } else { Gesture::ThumbsDown });
        }
    }
    if e[0] && c[1] && c[2] && e[3] && distance(p[8], p[20]) >= 0.25 * s {
        return Some(Gesture::Horns);
    }
    let gap = distance(p[8], p[12]);
    (e[0] && e[1] && c[2] && c[3] && gap >= 0.2 * s && gap <= 2.2 * s).then_some(Gesture::Peace)
}
pub fn heart_lobe(p: &Points) -> bool {
    // The other fingers may follow the arch or tuck into the palm. Only the inner outline matters.
    let s = palm_size(p);
    distance(p[4], p[2]) >= 0.35 * s
        && cosine(sub(xy(p[3]), xy(p[2])), sub(xy(p[4]), xy(p[3]))) >= 0.75
        && p[8][1] - p[6][1] >= 0.04 * s
        && p[4][1] - p[8][1] >= 0.35 * s
}
pub fn heart(a: &Points, b: &Points) -> bool {
    let s = (palm_size(a) + palm_size(b)) / 2.0;
    if s < 8.0 || !heart_lobe(a) || !heart_lobe(b) || distance(a[8], b[8]) > 0.45 * s || distance(a[4], b[4]) > 0.45 * s
    {
        return false;
    }
    let (left, right) = if a[0][0] <= b[0][0] { (a, b) } else { (b, a) };
    let joined = (a[8][0] + b[8][0] + a[4][0] + b[4][0]) / 4.0;
    right[0][0] - left[0][0] >= 0.6 * s && left[0][0] < joined && joined < right[0][0]
}
pub fn palm_center(h: &Hand) -> [f64; 2] {
    let mut sum = [0.0; 2];
    for i in [0, 5, 9, 13, 17] {
        for (k, s) in sum.iter_mut().enumerate() {
            *s += h.points[i][k];
        }
    }
    sum.map(|s| s / 5.0)
}
pub fn face_contains(p: [f64; 2], faces: &[[f64; 4]]) -> bool {
    faces.iter().any(|&[x, y, w, h]| x <= p[0] && p[0] < x + w && y <= p[1] && p[1] < y + h)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactionKind {
    ThumbsUp,
    ThumbsDown,
    Balloons,
    Fireworks,
    Rain,
    Confetti,
    Hearts,
    Lasers,
}
impl ReactionKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ThumbsUp => "thumbs_up",
            Self::ThumbsDown => "thumbs_down",
            Self::Balloons => "balloons",
            Self::Fireworks => "fireworks",
            Self::Rain => "rain",
            Self::Confetti => "confetti",
            Self::Hearts => "hearts",
            Self::Lasers => "lasers",
        }
    }
    fn expected(self) -> Option<Gesture> {
        match self {
            Self::ThumbsUp | Self::Fireworks => Some(Gesture::ThumbsUp),
            Self::ThumbsDown | Self::Rain => Some(Gesture::ThumbsDown),
            Self::Balloons | Self::Confetti => Some(Gesture::Peace),
            Self::Hearts => None,
            Self::Lasers => Some(Gesture::Horns),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HoldKey {
    pub kind: ReactionKind,
    pub ids: [u64; 2],
    pub count: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reaction {
    pub kind: ReactionKind,
    pub x: f64,
    pub y: f64,
    pub t: u64,
}
fn eligible<'a>(hands: &[Observation<'a>]) -> ([Option<Observation<'a>>; 2], usize) {
    let mut out = [None; 2];
    let mut n = 0;
    for &(id, h) in hands {
        if h.valid() && n < 2 {
            out[n] = Some((id, h));
            n += 1;
        }
    }
    if n == 2 && out[0].unwrap().0 > out[1].unwrap().0 {
        out.swap(0, 1);
    }
    (out, n)
}
pub fn candidate(hands: &[Observation<'_>], faces: &[[f64; 4]]) -> Option<(HoldKey, [f64; 2])> {
    let (hands, n) = eligible(hands);
    if n == 2 {
        let (aid, a) = hands[0].unwrap();
        let (bid, b) = hands[1].unwrap();
        let ac = palm_center(a);
        let bc = palm_center(b);
        let anchor = [(ac[0] + bc[0]) / 2.0, (ac[1] + bc[1]) / 2.0];
        let ag = gesture(&a.points);
        let bg = gesture(&b.points);
        let kind = if heart(&a.points, &b.points) {
            Some(ReactionKind::Hearts)
        } else if ag == bg {
            ag.map(|g| match g {
                Gesture::ThumbsUp => ReactionKind::Fireworks,
                Gesture::ThumbsDown => ReactionKind::Rain,
                Gesture::Peace => ReactionKind::Confetti,
                Gesture::Horns => ReactionKind::Lasers,
            })
        } else {
            None
        };
        if let Some(kind) = kind.filter(|_| !face_contains(ac, faces) && !face_contains(bc, faces)) {
            return Some((HoldKey { kind, ids: [aid, bid], count: 2 }, anchor));
        }
    }
    for (id, h) in hands.into_iter().flatten() {
        let anchor = palm_center(h);
        if let Some(g) = gesture(&h.points).filter(|_| !face_contains(anchor, faces)) {
            let kind = match g {
                Gesture::ThumbsUp => ReactionKind::ThumbsUp,
                Gesture::ThumbsDown => ReactionKind::ThumbsDown,
                Gesture::Peace => ReactionKind::Balloons,
                Gesture::Horns => continue,
            };
            return Some((HoldKey { kind, ids: [id, 0], count: 1 }, anchor));
        }
    }
    None
}

fn valid_rate(rate: u32) -> Result<()> {
    ensure!(matches!(rate, 5 | 10 | 15), "rate must be 5, 10 or 15");
    Ok(())
}

#[derive(Debug)]
pub struct Trigger {
    rate: u32,
    pending: Option<HoldKey>,
    last: Option<u64>,
    elapsed: u64,
    misses: u32,
    cooldown_until: u64,
}
impl Trigger {
    pub fn new(rate: u32) -> Result<Self> {
        valid_rate(rate)?;
        Ok(Self { rate, pending: None, last: None, elapsed: 0, misses: 0, cooldown_until: 0 })
    }
    /// Clear only the hold, preserving global cooldown and source-time monotonicity.
    pub fn clear(&mut self) {
        self.pending = None;
        self.elapsed = 0;
        self.misses = 0;
    }
    fn pause(&mut self) -> Option<Reaction> {
        self.misses += 1;
        if self.misses >= 2 {
            self.clear();
        }
        None
    }
    pub fn observe(
        &mut self,
        t: u64,
        hands: &[Observation<'_>],
        faces: &[[f64; 4]],
        valid: bool,
        rate: Option<u32>,
    ) -> Result<Option<Reaction>> {
        if let Some(rate) = rate.filter(|&r| r != self.rate) {
            valid_rate(rate)?;
            self.rate = rate;
            self.clear();
        }
        if let Some(last) = self.last {
            ensure!(t > last, "source timestamps must increase");
            if u128::from(t - last) * u128::from(self.rate) > 1_500_000_000 {
                self.clear();
            }
        }
        let dt = self.last.map_or(0, |last| t - last);
        self.last = Some(t);
        if !valid || t < self.cooldown_until {
            self.clear();
            return Ok(None);
        }
        if let Some(key) = self.pending {
            let mut surviving = 0;
            let mut face_excluded = false;
            let mut changed = false;
            for id in &key.ids[..key.count] {
                if let Some((_, h)) = hands.iter().find(|(i, h)| i == id && h.valid()) {
                    surviving += 1;
                    face_excluded |= face_contains(palm_center(h), faces);
                    changed |= if key.kind == ReactionKind::Hearts {
                        !heart_lobe(&h.points)
                    } else {
                        gesture(&h.points) != key.kind.expected()
                    };
                }
            }
            if changed {
                self.clear();
            } else if surviving != key.count || face_excluded {
                return Ok(self.pause());
            }
        }
        let Some((key, anchor)) = candidate(hands, faces) else {
            self.clear();
            return Ok(None);
        };
        if self.pending != Some(key) {
            self.pending = Some(key);
            self.elapsed = 0;
        } else if self.misses == 0 {
            self.elapsed += dt;
        }
        self.misses = 0;
        if self.elapsed < HOLD_NS {
            return Ok(None);
        }
        self.clear();
        self.cooldown_until = t + COOLDOWN_NS;
        Ok(Some(Reaction { kind: key.kind, x: anchor[0], y: anchor[1], t }))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Track {
    pub id: u64,
    pub roi: Roi,
    pub bbox: [f64; 4],
    pub seen: u64,
    pub presence: f64,
    pub valid: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CropPlan {
    pub id: u64,
    pub coeffs: HandCoeffs,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePlan {
    pub search: bool,
    pub crops: [CropPlan; 2],
    pub count: usize,
}
impl SamplePlan {
    pub fn crops(&self) -> &[CropPlan] {
        &self.crops[..self.count]
    }
}

/// At most two compact tracks and one global hold. `plan` runs on EVERY source frame; `update` only after sampled
/// work completes. Snapshot plan crops before dispatch: newly found palms never get an in-frame crop.
#[derive(Debug)]
pub struct Tracker {
    rate: u32,
    origin: Option<u64>,
    next_index: u64,
    next_search: u64,
    tracks: [Track; 2],
    count: usize,
    next_id: u64,
    last_frame: Option<u64>,
    trigger: Trigger,
}
impl Tracker {
    pub fn new(rate: u32) -> Result<Self> {
        valid_rate(rate)?;
        Ok(Self {
            rate,
            origin: None,
            next_index: 0,
            next_search: 0,
            tracks: [Track::default(); 2],
            count: 0,
            next_id: 1,
            last_frame: None,
            trigger: Trigger::new(rate)?,
        })
    }
    pub fn tracks(&self) -> &[Track] {
        &self.tracks[..self.count]
    }
    pub fn plan(&mut self, t: u64, rate: Option<u32>) -> Result<Option<SamplePlan>> {
        if let Some(last) = self.last_frame {
            ensure!(t > last, "source timestamps must increase");
        }
        self.last_frame = Some(t);
        if let Some(rate) = rate.filter(|&r| r != self.rate) {
            valid_rate(rate)?;
            self.rate = rate;
            self.origin = None;
            self.next_index = 0;
            self.next_search = 0;
            self.trigger.rate = rate;
            self.trigger.clear();
        }
        let origin = *self.origin.get_or_insert(t);
        let mut n = 0;
        for i in 0..self.count {
            if t - self.tracks[i].seen <= EXPIRY_NS {
                self.tracks[n] = self.tracks[i];
                n += 1;
            }
        }
        self.count = n;
        let elapsed = t - origin;
        let landmark_due = u128::from(elapsed) >= u128::from(self.next_index) * 1_000_000_000 / u128::from(self.rate);
        let search_due = u128::from(elapsed) >= u128::from(self.next_search) * 500_000_000;
        if landmark_due {
            self.next_index =
                ((u128::from(elapsed) + 1) * u128::from(self.rate) - 1).div_euclid(1_000_000_000) as u64 + 1;
        }
        let search = if self.count > 0 {
            if !landmark_due {
                return Ok(None);
            }
            self.tracks().iter().any(|h| !h.valid) || (self.count < 2 && search_due)
        } else {
            if !search_due {
                return Ok(None);
            }
            true
        };
        if search {
            self.next_search = elapsed / 500_000_000 + 1;
        }
        let mut crops = [CropPlan::default(); 2];
        for (crop, track) in crops.iter_mut().zip(self.tracks()) {
            *crop = CropPlan { id: track.id, coeffs: track.roi.coeffs()? };
        }
        Ok(Some(SamplePlan { search, crops, count: self.count }))
    }
    /// `palms` are already score-first (decode_palms); absent/invalid old observations become stale immediately.
    pub fn update(
        &mut self,
        t: u64,
        palms: &[Palm],
        observations: &[Observation<'_>],
        faces: &[[f64; 4]],
        outage: bool,
    ) -> Result<Option<Reaction>> {
        if outage {
            self.count = 0;
            return self.trigger.observe(t, &[], faces, false, None);
        }
        let mut hands: [Observation<'_>; 2] = [(0, &EMPTY_HAND); 2];
        let mut n = 0;
        for track in &mut self.tracks[..self.count] {
            let hand = observations.iter().find(|(id, _)| *id == track.id).map(|(_, h)| *h).filter(|h| h.valid());
            track.valid = hand.is_some();
            track.presence = hand.map_or(0.0, |h| h.presence);
            if let Some(h) = hand {
                track.roi = roi_from_landmarks(&h.points);
                track.bbox = bounds(&h.points);
                track.seen = t;
                hands[n] = (track.id, h);
                n += 1;
            }
        }
        let mut matched = [false; 2];
        for palm in palms {
            let mut best: Option<(usize, f64, f64, u64)> = None;
            for (i, h) in self.tracks().iter().enumerate() {
                if matched[i] {
                    continue;
                }
                let overlap = iou(palm.bbox, h.bbox);
                let distance = norm([
                    palm.bbox[0] + palm.bbox[2] / 2.0 - h.bbox[0] - h.bbox[2] / 2.0,
                    palm.bbox[1] + palm.bbox[3] / 2.0 - h.bbox[1] - h.bbox[3] / 2.0,
                ]);
                let side = palm.bbox[2].max(palm.bbox[3]).max(h.bbox[2]).max(h.bbox[3]);
                if (overlap >= 0.1 || distance <= 0.5 * side)
                    && best.is_none_or(|(_, o, d, id)| (-overlap, distance, h.id) < (-o, d, id))
                {
                    best = Some((i, overlap, distance, h.id));
                }
            }
            if let Some((i, _, _, _)) = best {
                let h = &mut self.tracks[i];
                if !h.valid {
                    h.roi = roi_from_palm(palm);
                    h.bbox = palm.bbox;
                }
                matched[i] = true;
            } else if self.count < 2 {
                self.tracks[self.count] = Track {
                    id: self.next_id,
                    roi: roi_from_palm(palm),
                    bbox: palm.bbox,
                    seen: t,
                    presence: 0.0,
                    valid: false,
                };
                matched[self.count] = true;
                self.count += 1;
                self.next_id += 1;
            }
        }
        self.trigger.observe(t, &hands[..n], faces, true, None)
    }
}
const EMPTY_HAND: Hand = Hand { points: [[0.0; 3]; 21], presence: 0.0 };

#[cfg(test)]
mod tests;
