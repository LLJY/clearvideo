//! The face path: the faces in use (detected on every `FACE_EVERY`-th frame, smoothed, held between detections and
//! through misses, up to `FACE_SLOTS` of them, one the AE primary) and the UVC ROI driver that steers the camera's
//! auto exposure to the primary.
//!
//! Detection itself is `Npu::face` on the face input pre submission A writes (`PreChain::submit_a`), called from
//! `Pipeline` on the frames `FaceTracker::due` names; the ROI driver runs from `run` on the primary's box.

use crate::pipeline::{HEIGHT, WIDTH};
use cv_camera::Camera;
use cv_npu::Face;
use cv_post::{Birth, FACE_SLOTS, FaceSlot};
use std::f64::consts::PI;
use std::io::ErrorKind;

/// Face detection runs on every `FACE_EVERY`-th frame (15 Hz at the camera's 30 fps), from the first frame after a
/// reset: the prototype's frames 0, 2, 4, ... (`chains.run_chain`), which the end-to-end metric reproduces.
pub const FACE_EVERY: u32 = 2;
/// The source time (ns) of frame `index` of an offline run: the recording's frames are at 30 fps.
pub fn frame_ns(index: u64) -> u64 {
    index * 1_000_000_000 / 30
}

/// At most one ROI write per 500 ms (2 Hz).
pub const ROI_INTERVAL_NS: u64 = 500_000_000;
/// The ROI follows the face only once the face centre moved by more than this share of the applied rect's width
/// (x) or height (y)...
const ROI_DEAD_ZONE_SHIFT: f32 = 0.15;
/// ... or its width or height changed by more than this share.
const ROI_DEAD_ZONE_SIZE: f32 = 0.2;

// The box filter: `chains.FaceTrack`'s One Euro filter (Casiez et al., CHI 2012), constants and arithmetic the same
// so that the boxes match the prototype's. Time is the fixed period between detections at 30 fps.
/// Seconds between two detections.
const BOX_DT: f64 = FACE_EVERY as f64 / 30.0;
/// Hz, low-pass of the speed estimate.
const BOX_D_CUTOFF: f64 = 1.0;
/// (fc_min Hz, beta s per face width) of the centre (cx, cy) and of the size (w, h).
const BOX_CENTRE: (f64, f64) = (0.5, 15.0);
const BOX_SIZE: (f64, f64) = (0.2, 2.0);
const BOX_PARAMS: [(f64, f64); 4] = [BOX_CENTRE, BOX_CENTRE, BOX_SIZE, BOX_SIZE];
/// A detection farther than this many face widths from the filtered centre restarts the filter.
const BOX_JUMP: f64 = 1.0;

/// The smoothing factor of a low-pass with `cutoff` Hz at `BOX_DT`.
fn alpha(cutoff: f64) -> f64 {
    1.0 / (1.0 + 1.0 / (2.0 * PI * cutoff) / BOX_DT)
}

/// The face box in use, `[x, y, w, h]` in 1080p pixels: a One Euro filter of the detections' (cx, cy, w, h) in f64,
/// the speed in face widths per second (the filtered width is the unit). A miss holds the box. The filter restarts
/// at the detection on the first one, on the first one after a miss, and when a detection is more than `BOX_JUMP`
/// face widths from the filtered centre (another face, or a jump). The box is the filtered size rounded half up to
/// pixels at the filtered top-left corner (rounded half up), clipped to the frame.
#[derive(Debug, Default)]
pub struct FaceTrack {
    /// The filtered (cx, cy, w, h); None until a face was found since the last reset.
    x: Option<[f64; 4]>,
    /// The previous detection, same layout.
    z: [f64; 4],
    /// The filtered speed of each, face widths per second.
    speed: [f64; 4],
    /// The last detection was a miss.
    missed: bool,
    current: Option<[u32; 4]>,
}

impl FaceTrack {
    /// A detection result: a found box moves the filtered box, a miss keeps the last one.
    pub fn observe(&mut self, found: Option<[u32; 4]>) {
        let Some([fx, fy, fw, fh]) = found.map(|b| b.map(f64::from)) else {
            self.missed = true;
            return;
        };
        let z = [fx + fw / 2.0, fy + fh / 2.0, fw, fh];
        let x = match self.x {
            Some(x) if !self.missed && !jumped(&x, &z) => {
                let unit = x[2];
                let mut x = x;
                for (k, (fc_min, beta)) in BOX_PARAMS.into_iter().enumerate() {
                    let raw = (z[k] - self.z[k]) / unit / BOX_DT;
                    self.speed[k] += alpha(BOX_D_CUTOFF) * (raw - self.speed[k]);
                    x[k] += alpha(fc_min + beta * self.speed[k].abs()) * (z[k] - x[k]);
                }
                x
            }
            _ => {
                self.speed = [0.0; 4];
                z
            }
        };
        (self.x, self.z, self.missed) = (Some(x), z, false);
        self.current = Some(round_box(&x));
    }

    /// The box the post-chain uses for this frame (None until a face was found since the last reset).
    pub fn current(&self) -> Option<[u32; 4]> {
        self.current
    }

    /// The last detection was a miss (the box is held).
    pub fn missed(&self) -> bool {
        self.missed
    }

    /// The filtered (cx, cy, w, h) in pixels. Panics before the first detection.
    fn filtered(&self) -> [f64; 4] {
        self.x.expect("a face was found")
    }
}

/// The detection `z` is more than `BOX_JUMP` face widths (the filtered width) from the filtered centre of `x`.
fn jumped(x: &[f64; 4], z: &[f64; 4]) -> bool {
    let (dx, dy) = (z[0] - x[0], z[1] - x[1]);
    let limit = BOX_JUMP * x[2];
    dx * dx + dy * dy > limit * limit
}

/// The filtered (cx, cy, w, h) as pixels, clipped to the frame. The filtered centre is a convex combination of
/// detection centres inside the frame, so the clipped box is never empty.
fn round_box(x: &[f64; 4]) -> [u32; 4] {
    let half_up = |v: f64| (v + 0.5).floor() as i64;
    let [cx, cy, w, h] = *x;
    let (x0, y0) = (half_up(cx - w / 2.0), half_up(cy - h / 2.0));
    let (x1, y1) = (x0 + half_up(w), y0 + half_up(h));
    let (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(WIDTH as i64), y1.min(HEIGHT as i64));
    [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32]
}

/// A face the detector stopped finding keeps its box and gain this long (ns of source time since it was last found)...
pub const HOLD_NS: u64 = 1_000_000_000;
/// ...then its gain ramps linearly to 0 over this long, and its slot frees.
pub const RAMP_NS: u64 = 500_000_000;
/// A challenger must be this much wider than the primary (width ratio 13 / 10, on integer box widths)...
const PRIMARY_RATIO: (u64, u64) = (13, 10);
/// ...detected in every round for this long (source time) to take over.
pub const PRIMARY_NS: u64 = 2_000_000_000;

/// What a tracked face is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Found by the last detection round.
    Tracked,
    /// Missed by it, within `HOLD_NS` of the last time it was found: the box is held.
    Held,
    /// Past the hold: the gain ramps down (`Slot::ramp`) until the slot frees.
    Ramping,
}

impl SlotState {
    pub fn name(self) -> &'static str {
        match self {
            SlotState::Tracked => "tracked",
            SlotState::Held => "held",
            SlotState::Ramping => "ramping",
        }
    }
}

/// One tracked face: a One Euro box filter, the time it was last found and its gain ramp.
#[derive(Debug)]
pub struct Slot {
    id: u32,
    track: FaceTrack,
    last_seen: u64,
    state: SlotState,
    ramp: f64,
    birth: Option<Birth>,
    score: Option<f32>,
}

impl Slot {
    fn new(id: u32, rect: [u32; 4], score: f32, now: u64, birth: Birth) -> Slot {
        let mut track = FaceTrack::default();
        track.observe(Some(rect));
        Slot { id, track, last_seen: now, state: SlotState::Tracked, ramp: 1.0, birth: Some(birth), score: Some(score) }
    }

    /// The track's id: 1, 2, ... in order of birth, never reused.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// The filtered box in use.
    pub fn rect(&self) -> [u32; 4] {
        self.track.current().expect("a slot is born with a box")
    }

    pub fn state(&self) -> SlotState {
        self.state
    }

    /// 1 while the face is found or held, then falling to 0 over `RAMP_NS`.
    pub fn ramp(&self) -> f64 {
        self.ramp
    }

    /// Set on the frame the face was born: how its gain starts.
    pub fn birth(&self) -> Option<Birth> {
        self.birth
    }

    /// The score of the detection the last round matched it with, None if it did not match this frame.
    pub fn score(&self) -> Option<f32> {
        self.score
    }

    /// Whether the face counts for the AE primary: found or held, not fading.
    fn active(&self) -> bool {
        self.state != SlotState::Ramping
    }
}

/// Up to `FACE_SLOTS` tracked faces behind one detection schedule (`due`, every `FACE_EVERY`-th frame), each a
/// [`FaceTrack`] in a slot, and the AE primary among them. The prototype's `chains.FaceTracker`, step for step. Per
/// frame: [`tick`](FaceTracker::tick), then [`observe`](FaceTracker::observe) when `due`, then
/// [`settle`](FaceTracker::settle), then [`advance`](FaceTracker::advance). Fixed arrays, no allocation.
///
/// - Association: the detections (best score first) are matched one to one with the slots, nearest first by the centre
///   distance in units of the slot's filtered width (ties: lowest slot, then detection) while it is at most 1; the
///   slots the last round found go first, the ones that missed it (held or fading: their box is a guess) take what is
///   left, so a face passing over a hidden one is not handed the hidden one's track. A lone detection with a lone slot
///   always matches (the box filter restarts on a jump, as it always did).
/// - Birth: with no slot in use the first unmatched detection takes the lowest free slot at once; the others need a
///   second detection in the next round within one width of it, and a free slot. The first face of a session starts
///   its gain as the single face always did ([`Birth::First`]), every later one from 0 ([`Birth::Later`]).
/// - A slot that missed a round keeps its box (`Held`); `HOLD_NS` after it was last found its gain ramps down and
///   after `RAMP_NS` more the slot frees. Found again before that, it keeps its id and its gain.
/// - Primary: the widest box among the slots not fading (ties: the oldest id); a challenger found by the last round with
///   a box 13/10 as wide as the primary's in every frame for `PRIMARY_NS` takes over; a primary stays the primary while
///   it fades (a face hidden for a moment, as behind someone crossing, comes back as the primary) and gives way to the
///   widest remaining at once when its slot frees. A primary that missed the last round or is fading is not taken over,
///   whatever the challenger's timer says: the timer restarts, counting from the primary's return.
///
/// Time is source time: the frame's capture timestamp live, `frame_index * 1e9 / 30` offline. It stops while the
/// detector is down (`tick`'s `up`), so an NPU outage holds the faces as it always did.
#[derive(Debug, Default)]
pub struct FaceTracker {
    slots: [Option<Slot>; FACE_SLOTS],
    /// Last round's detections no slot took: (centre x, centre y, width).
    pending: [Option<[f64; 3]>; FACE_SLOTS],
    /// Faces born so far this session.
    births: u32,
    /// The detector's clock, ns, and the last frame's time.
    clock: u64,
    prev_ns: Option<u64>,
    primary: Option<usize>,
    /// The primary is a face, not a slot: its id.
    primary_id: Option<u32>,
    /// The challenger's id and the clock when it first qualified.
    challenger: Option<(u32, u64)>,
    switched: bool,
    /// Frames since the last detection round, modulo `FACE_EVERY`.
    phase: u32,
}

impl FaceTracker {
    /// Whether this frame runs detection: the first frame after a reset, then every `FACE_EVERY`-th.
    pub fn due(&self) -> bool {
        self.phase == 0
    }

    /// A new frame at source time `now_ns`; `up`: the detector can run (else the clock stands still). Ages the slots:
    /// held, then fading, then free.
    pub fn tick(&mut self, now_ns: u64, up: bool) {
        if let Some(prev) = self.prev_ns
            && up
        {
            self.clock += now_ns.saturating_sub(prev);
        }
        self.prev_ns = Some(now_ns);
        for slot in &mut self.slots {
            let Some(s) = slot else { continue };
            (s.birth, s.score) = (None, None);
            let dt = self.clock - s.last_seen;
            if dt >= HOLD_NS + RAMP_NS {
                *slot = None;
            } else if dt > HOLD_NS {
                (s.state, s.ramp) = (SlotState::Ramping, 1.0 - (dt - HOLD_NS) as f64 / RAMP_NS as f64);
            } else {
                (s.state, s.ramp) = (if s.track.missed() { SlotState::Held } else { SlotState::Tracked }, 1.0);
            }
        }
    }

    /// A detection round: the faces found (best score first, at most `FACE_SLOTS`; none: a miss).
    pub fn observe(&mut self, faces: &[Face]) {
        let n = faces.len().min(FACE_SLOTS);
        let faces = &faces[..n];
        let centre = |f: &Face| {
            let [x, y, w, h] = f.rect.map(f64::from);
            [x + w / 2.0, y + h / 2.0]
        };
        let z: [[f64; 2]; FACE_SLOTS] = std::array::from_fn(|d| faces.get(d).map_or([0.0; 2], centre));
        // detection -> slot
        let mut matched = [None::<usize>; FACE_SLOTS];
        let mut taken = [false; FACE_SLOTS];
        let live = self.slots.iter().flatten().count();
        if let (1, 1, Some(i)) = (live, n, self.slots.iter().position(Option::is_some)) {
            matched[0] = Some(i);
        } else {
            for held in [false, true] {
                loop {
                    let mut best: Option<(f64, usize, usize)> = None;
                    for (i, slot) in self.slots.iter().enumerate() {
                        let Some(s) = slot.as_ref().filter(|s| !taken[i] && s.track.missed() == held) else { continue };
                        let x = s.track.filtered();
                        let limit = BOX_JUMP * x[2];
                        for (d, z) in z[..n].iter().enumerate().filter(|(d, _)| matched[*d].is_none()) {
                            let (dx, dy) = (z[0] - x[0], z[1] - x[1]);
                            let dist2 = dx * dx + dy * dy;
                            let r = dist2 / (limit * limit);
                            if dist2 <= limit * limit && best.is_none_or(|b| r < b.0) {
                                best = Some((r, i, d));
                            }
                        }
                    }
                    let Some((_, i, d)) = best else { break };
                    (matched[d], taken[i]) = (Some(i), true);
                }
            }
        }
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let Some(s) = slot else { continue };
            match matched.iter().position(|m| *m == Some(i)) {
                None => {
                    s.track.observe(None);
                    if s.state == SlotState::Tracked {
                        s.state = SlotState::Held;
                    }
                }
                Some(d) => {
                    s.track.observe(Some(faces[d].rect));
                    (s.last_seen, s.score, s.state, s.ramp) =
                        (self.clock, Some(faces[d].score), SlotState::Tracked, 1.0);
                }
            }
        }
        // Unmatched detections: the first with no slot in use is born; the others when the next round sees them again.
        let (mut pending, mut np, mut used) = ([None; FACE_SLOTS], 0, [false; FACE_SLOTS]);
        for d in (0..n).filter(|d| matched[*d].is_none()) {
            if self.slots.iter().all(Option::is_none) {
                self.birth(&faces[d]);
                continue;
            }
            let mut near: Option<(f64, usize)> = None;
            for (j, p) in self.pending.iter().enumerate().filter(|(j, _)| !used[*j]) {
                let Some([px, py, pw]) = p else { continue };
                let (dx, dy) = (z[d][0] - px, z[d][1] - py);
                let limit = BOX_JUMP * pw;
                let r = (dx * dx + dy * dy) / (limit * limit);
                if dx * dx + dy * dy <= limit * limit && near.is_none_or(|b| r < b.0) {
                    near = Some((r, j));
                }
            }
            if let Some((_, j)) = near {
                used[j] = true;
            }
            if near.is_some() && self.slots.iter().any(Option::is_none) {
                self.birth(&faces[d]);
            } else {
                pending[np] = Some([z[d][0], z[d][1], f64::from(faces[d].rect[2])]);
                np += 1;
            }
        }
        self.pending = pending;
    }

    fn birth(&mut self, face: &Face) {
        let i = self.slots.iter().position(Option::is_none).expect("a free slot");
        self.births += 1;
        let birth = if self.births == 1 { Birth::First } else { Birth::Later };
        self.slots[i] = Some(Slot::new(self.births, face.rect, face.score, self.clock, birth));
    }

    /// The widest box among the slots `keep` accepts, the oldest among equals.
    fn widest(&self, keep: impl Fn(usize, &Slot) -> bool) -> Option<usize> {
        let key = |i: usize| self.slots[i].as_ref().map(|s| (s.rect()[2], std::cmp::Reverse(s.id)));
        (0..FACE_SLOTS).filter(|&i| self.slots[i].as_ref().is_some_and(|s| keep(i, s))).max_by_key(|&i| key(i))
    }

    /// Picks the AE primary (call after `observe`, every frame).
    pub fn settle(&mut self) {
        let id_of =
            |slots: &[Option<Slot>; FACE_SLOTS], i: Option<usize>| i.and_then(|i| slots[i].as_ref().map(|s| s.id));
        // The primary is a face, not a slot: its slot may have freed and been taken by another.
        let cur = self.primary_id.and_then(|id| self.slots.iter().position(|s| s.as_ref().is_some_and(|s| s.id == id)));
        let mut new = cur;
        match cur.and_then(|c| self.slots[c].as_ref()).map(|s| (s.state, u64::from(s.rect()[2]))) {
            None => {
                self.challenger = None;
                new = self.widest(|_, s| s.active()).or_else(|| self.widest(|_, _| true));
            }
            // A primary that missed the last round or is fading is not taken over, whatever the challenger's timer
            // says: it keeps the primary until its slot frees, and the challenger counts from its return.
            Some((state, _)) if state != SlotState::Tracked => self.challenger = None,
            Some((_, width)) => {
                let rival = self.widest(|i, s| Some(i) != cur && s.state == SlotState::Tracked);
                let wide = rival
                    .and_then(|r| self.slots[r].as_ref())
                    .filter(|c| PRIMARY_RATIO.1 * u64::from(c.rect()[2]) >= PRIMARY_RATIO.0 * width)
                    .map(|c| c.id);
                match (wide, self.challenger) {
                    (Some(id), Some((cid, since))) if id == cid => {
                        if self.clock - since >= PRIMARY_NS {
                            (new, self.challenger) = (rival, None);
                        }
                    }
                    (Some(id), _) => self.challenger = Some((id, self.clock)),
                    (None, _) => self.challenger = None,
                }
            }
        }
        let new_id = id_of(&self.slots, new);
        self.switched = self.primary_id.is_some() && new_id.is_some() && new_id != self.primary_id;
        (self.primary, self.primary_id) = (new, new_id);
    }

    /// Ends the frame.
    pub fn advance(&mut self) {
        self.phase = (self.phase + 1) % FACE_EVERY;
    }

    /// Back to the start of a session: no faces, the first frame runs detection.
    pub fn reset(&mut self) {
        *self = FaceTracker::default();
    }

    pub fn slots(&self) -> &[Option<Slot>; FACE_SLOTS] {
        &self.slots
    }

    /// The AE primary's slot.
    pub fn primary(&self) -> Option<usize> {
        self.primary
    }

    /// The primary's box: what the ROI driver follows.
    pub fn primary_rect(&self) -> Option<[u32; 4]> {
        self.primary.and_then(|p| self.slots[p].as_ref()).map(Slot::rect)
    }

    /// The primary changed to another face on this frame.
    pub fn switched(&self) -> bool {
        self.switched
    }

    /// What the post-chain lifts this frame.
    pub fn post_faces(&self) -> [Option<FaceSlot>; FACE_SLOTS] {
        self.slots.each_ref().map(|s| s.as_ref().map(|s| FaceSlot { rect: s.rect(), ramp: s.ramp, birth: s.birth }))
    }
}

/// Points the camera's ROI auto exposure at the face box (`face_roi`): at most every `ROI_INTERVAL_NS`, and only
/// when the face left a dead zone around the rect last applied. A missing face keeps the current ROI. One driver
/// per open camera (a new camera starts with the full frame; cv-camera reapplies the ROI itself after a reopen).
#[derive(Debug)]
pub struct RoiDriver {
    enabled: bool,
    applied: Option<[u32; 4]>,
    /// Frame timestamp (CLOCK_MONOTONIC ns) of the last write attempt.
    last_ns: Option<u64>,
    failing: bool,
}

impl RoiDriver {
    pub fn new(enabled: bool) -> RoiDriver {
        RoiDriver { enabled, applied: None, last_ns: None, failing: false }
    }

    /// The rect to write at `now_ns` for the face box in use, if any.
    pub fn due(&self, face: Option<[u32; 4]>, now_ns: u64) -> Option<[u32; 4]> {
        let face = face.filter(|_| self.enabled)?;
        if self.last_ns.is_some_and(|t| now_ns.saturating_sub(t) < ROI_INTERVAL_NS) {
            return None;
        }
        match self.applied {
            Some(a) if !left_dead_zone(a, face) => None,
            _ => Some(face),
        }
    }

    /// Writes the ROI when [`RoiDriver::due`]. Failures are logged once per run of failures; a camera without ROI
    /// controls turns the driver off.
    pub fn update(&mut self, cam: &mut Camera, face: Option<[u32; 4]>, now_ns: u64) {
        let Some(rect) = self.due(face, now_ns) else { return };
        self.last_ns = Some(now_ns);
        match cam.set_roi(Some(rect)) {
            Ok(()) => {
                self.applied = Some(rect);
                self.failing = false;
            }
            Err(e) if e.kind() == ErrorKind::Unsupported => {
                eprintln!("clearvideo: {e}; face_roi has no effect on this camera");
                self.enabled = false;
            }
            Err(e) => {
                if !self.failing {
                    eprintln!("clearvideo: setting the camera ROI to {rect:?} failed: {e}");
                }
                self.failing = true;
            }
        }
    }
}

fn left_dead_zone(applied: [u32; 4], face: [u32; 4]) -> bool {
    let [ax, ay, aw, ah] = applied.map(|v| v as f32);
    let [fx, fy, fw, fh] = face.map(|v| v as f32);
    let shift_x = (fx + fw / 2.0 - (ax + aw / 2.0)).abs();
    let shift_y = (fy + fh / 2.0 - (ay + ah / 2.0)).abs();
    shift_x > ROI_DEAD_ZONE_SHIFT * aw
        || shift_y > ROI_DEAD_ZONE_SHIFT * ah
        || (fw / aw - 1.0).abs() > ROI_DEAD_ZONE_SIZE
        || (fh / ah - 1.0).abs() > ROI_DEAD_ZONE_SIZE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prototype's boxes (`chains.FaceTrack` on the same detections): jitter, a miss, re-acquisition, a jump of
    /// more than a face width and a face at the right edge.
    #[test]
    fn the_filtered_box_matches_the_prototype() {
        let seq: [Option<[u32; 4]>; 16] = [
            Some([800, 480, 260, 350]),
            Some([806, 477, 262, 352]),
            Some([812, 483, 258, 349]),
            Some([815, 486, 263, 355]),
            Some([809, 481, 261, 351]),
            None,
            None,
            Some([850, 500, 270, 360]),
            Some([856, 497, 268, 362]),
            Some([860, 503, 272, 358]),
            Some([1400, 500, 270, 360]),
            Some([1404, 498, 272, 361]),
            Some([1660, 100, 300, 400]),
            Some([1664, 96, 302, 402]),
            Some([1640, 90, 300, 404]),
            Some([1650, 95, 298, 401]),
        ];
        let want = [
            [800, 480, 260, 350],
            [803, 479, 260, 350],
            [808, 480, 260, 350],
            [813, 484, 260, 351],
            [812, 483, 260, 351],
            [812, 483, 260, 351],
            [812, 483, 260, 351],
            [850, 500, 270, 360],
            [852, 499, 270, 360],
            [857, 500, 270, 360],
            [1400, 500, 270, 360],
            [1402, 500, 270, 360],
            [1660, 100, 260, 400],
            [1662, 99, 258, 400],
            [1647, 95, 273, 401],
            [1648, 95, 272, 401],
        ];
        let mut t = FaceTrack::default();
        assert_eq!(t.current(), None);
        for (i, (found, want)) in seq.into_iter().zip(want).enumerate() {
            t.observe(found);
            assert_eq!(t.current(), Some(want), "detection {i}");
        }
    }

    #[test]
    fn a_miss_before_any_face_leaves_no_box() {
        let mut t = FaceTrack::default();
        t.observe(None);
        assert_eq!(t.current(), None);
        t.observe(Some([800, 480, 260, 350]));
        assert_eq!(t.current(), Some([800, 480, 260, 350]));
    }

    #[test]
    fn jitter_is_smoothed_and_a_steady_move_is_followed() {
        let mut t = FaceTrack::default();
        let mut at_rest = Vec::new();
        for i in 0..60u32 {
            t.observe(Some([800 + (i % 2) * 6, 480, 260, 350]));
            at_rest.push(t.current().unwrap()[0]);
        }
        // The raw detections alternate by 6 px; the box settles within 2 px of their mean and barely moves.
        assert!(at_rest[30..].iter().all(|&x| x.abs_diff(803) <= 2), "{at_rest:?}");
        for i in 0..60u32 {
            t.observe(Some([800 + 13 * i, 480, 260, 350]));
        }
        // 13 px per detection is 0.05 widths per 1/15 s, 0.75 widths/s: the box trails by under a tenth of a width.
        let lag = (800 + 13 * 59 + 130) as i64 - (t.current().unwrap()[0] + 130) as i64;
        assert!((0..26).contains(&lag), "lag {lag} px");
    }

    #[test]
    fn roi_follows_the_face_at_most_at_2_hz_outside_the_dead_zone() {
        let mut d = RoiDriver::new(true);
        let face = [800, 480, 260, 350];
        assert_eq!(d.due(None, 0), None);
        assert_eq!(d.due(Some(face), 0), Some(face));
        (d.applied, d.last_ns) = (Some(face), Some(0));
        let moved = [800 + 60, 480, 260, 350];
        assert_eq!(d.due(Some(moved), ROI_INTERVAL_NS - 1), None, "faster than 2 Hz");
        assert_eq!(d.due(Some(moved), ROI_INTERVAL_NS), Some(moved));
        let jitter = [800 + 20, 480 - 20, 280, 330];
        assert_eq!(d.due(Some(jitter), 10 * ROI_INTERVAL_NS), None, "inside the dead zone");
        assert_eq!(RoiDriver::new(false).due(Some(face), 0), None, "face_roi off");
    }

    fn face(x: u32, w: u32) -> Face {
        Face { rect: [x, 400, w, w + w / 4], score: 0.9 }
    }

    /// A tracker run at 30 fps from frame 0, the detection rounds on its schedule.
    struct Run {
        t: FaceTracker,
        frame: u64,
    }

    impl Run {
        fn new() -> Run {
            Run { t: FaceTracker::default(), frame: 0 }
        }

        /// One frame; `faces` is the detection round's result if this frame runs one.
        fn step(&mut self, faces: &[Face]) {
            self.t.tick(frame_ns(self.frame), true);
            if self.t.due() {
                self.t.observe(faces);
            }
            self.t.settle();
            self.t.advance();
            self.frame += 1;
        }

        fn steps(&mut self, frames: u32, faces: &[Face]) {
            (0..frames).for_each(|_| self.step(faces));
        }

        /// `frames` steps in which the primary stays face `id` and never switches.
        fn steps_primary(&mut self, frames: u32, faces: &[Face], id: u32) {
            for _ in 0..frames {
                self.step(faces);
                assert!(!self.t.switched() && self.primary_id() == Some(id), "frame {}", self.frame - 1);
            }
        }

        /// Steps until frame `last` is the last one run.
        fn run_to(&mut self, last: u64, faces: &[Face]) {
            while self.frame <= last {
                self.step(faces);
            }
        }

        fn slot(&self, i: usize) -> &Slot {
            self.t.slots[i].as_ref().expect("the slot is in use")
        }

        fn used(&self) -> usize {
            self.t.slots.iter().flatten().count()
        }

        fn primary_id(&self) -> Option<u32> {
            self.t.primary().map(|p| self.slot(p).id())
        }
    }

    #[test]
    fn detection_runs_on_the_first_frame_then_every_face_every() {
        let mut t = FaceTracker::default();
        let mut due = Vec::new();
        for i in 0..7 {
            if t.due() {
                due.push(i);
            }
            t.advance();
        }
        assert_eq!(due, (0..7).step_by(FACE_EVERY as usize).collect::<Vec<_>>());
        t.observe(&[face(800, 260)]);
        t.advance();
        t.reset();
        assert!(t.due() && t.primary().is_none() && t.slots().iter().all(Option::is_none));
    }

    /// Today's single face: the first detection is a box at once (its gain starting as the first face's), a jump of more
    /// than a width re-associates the lone face with the lone track (the filter restarts, the gain stays).
    #[test]
    fn a_lone_face_is_born_at_once_and_a_jump_keeps_its_track() {
        let mut r = Run::new();
        r.step(&[face(800, 260)]);
        assert_eq!(
            (r.slot(0).id(), r.slot(0).birth(), r.slot(0).rect()),
            (1, Some(Birth::First), [800, 400, 260, 325])
        );
        assert_eq!(r.t.post_faces()[0].and_then(|f| f.birth), Some(Birth::First));
        r.step(&[face(800, 260)]);
        assert_eq!(r.slot(0).birth(), None, "the birth flag is for its first frame only");
        r.steps(4, &[face(804, 262)]);
        r.steps(2, &[face(1500, 260)]);
        assert_eq!((r.used(), r.slot(0).id(), r.slot(0).rect()[0]), (1, 1, 1500), "the jump restarts the box filter");
        assert!(r.slot(0).birth().is_none() && !r.t.switched());
    }

    #[test]
    fn association_is_one_to_one_nearest_first_and_ties_go_to_the_lower_slot() {
        let mut r = Run::new();
        r.steps(4, &[face(400, 200), face(700, 200)]);
        assert_eq!((r.slot(0).rect()[0], r.slot(1).rect()[0], r.used()), (400, 700, 2));
        // one detection exactly 150 from both centres (500 and 800): the lower slot takes it
        r.step(&[face(550, 200)]);
        assert_eq!((r.slot(0).state(), r.slot(1).state()), (SlotState::Tracked, SlotState::Held));
        assert!(r.slot(0).score().is_some() && r.slot(1).score().is_none());
        r.step(&[]);
        // detections in the other order: each goes to the track it is nearest to (slot 0 is at ~560, slot 1 at 800)
        r.step(&[face(706, 200), face(404, 200)]);
        assert!(r.slot(0).score().is_some() && r.slot(1).score().is_some());
        assert_eq!(
            (r.slot(0).id(), r.slot(1).id(), r.slot(1).rect()[0]),
            (1, 2, 706),
            "slot 1 restarts after its miss"
        );
        assert!(r.slot(0).rect()[0] < 470);
    }

    #[test]
    fn a_second_face_needs_two_consecutive_detections() {
        let mut r = Run::new();
        r.steps(4, &[face(400, 200)]);
        r.steps(2, &[face(400, 200), face(900, 200)]);
        assert_eq!(r.used(), 1, "seen once");
        r.steps(2, &[face(400, 200)]);
        r.steps(2, &[face(400, 200), face(900, 200)]);
        assert_eq!(r.used(), 1, "a round without it in between starts over");
        r.steps(2, &[face(400, 200), face(1500, 200)]);
        assert_eq!(r.used(), 1, "a sighting more than a width from the last is a new one");
        r.step(&[face(400, 200), face(1504, 200)]);
        assert_eq!((r.used(), r.slot(1).id(), r.slot(1).birth()), (2, 2, Some(Birth::Later)), "the second one");
        assert_eq!(r.t.post_faces()[1].and_then(|f| f.birth), Some(Birth::Later));
    }

    #[test]
    fn a_new_face_waits_for_a_free_slot_and_takes_the_lowest() {
        let mut r = Run::new();
        let four = [face(100, 200), face(500, 200), face(900, 200), face(1300, 200)];
        r.steps(4, &four);
        assert_eq!(r.used(), 4);
        // the last one leaves, another appears where there is no slot: it waits through the hold and the fade
        let other = [face(100, 200), face(500, 200), face(900, 200), face(1700, 200)];
        r.steps(40, &other);
        assert_eq!((r.slot(3).id(), r.slot(3).state()), (4, SlotState::Ramping), "the old face fades in its slot");
        r.steps(8, &other);
        assert_eq!((r.used(), r.slot(3).id(), r.slot(3).rect()[0]), (4, 5, 1700), "born as soon as the slot freed");
    }

    #[test]
    fn a_missed_face_is_held_fades_and_frees_and_reacquiring_keeps_it() {
        let mut r = Run::new();
        r.steps(20, &[face(800, 260)]);
        let last = r.frame - 2; // the last round that found it: frame 18
        let rect = r.slot(0).rect();
        r.run_to(last + 6, &[]);
        assert_eq!((r.slot(0).state(), r.slot(0).ramp(), r.slot(0).rect()), (SlotState::Held, 1.0, rect));
        r.run_to(last + 30, &[]);
        assert_eq!((r.slot(0).state(), r.slot(0).ramp()), (SlotState::Held, 1.0), "1.0 s after: still held");
        r.run_to(last + 31, &[]);
        assert_eq!(r.slot(0).state(), SlotState::Ramping);
        assert!((r.slot(0).ramp() - (1.0 - 1.0 / 30.0 / 0.5)).abs() < 1e-6, "{}", r.slot(0).ramp());
        r.run_to(last + 37, &[]);
        assert!((r.slot(0).ramp() - (1.0 - 7.0 / 30.0 / 0.5)).abs() < 1e-6);
        // found again while fading: the same face, full gain again
        r.step(&[face(800, 260)]);
        assert_eq!((r.slot(0).id(), r.slot(0).state(), r.slot(0).ramp()), (1, SlotState::Tracked, 1.0));
        assert_eq!(r.slot(0).birth(), None, "not a new face");
        let last = r.frame - 1;
        r.run_to(last + 44, &[]);
        assert!(r.slot(0).ramp() < 0.1 && r.slot(0).state() == SlotState::Ramping, "{}", r.slot(0).ramp());
        r.step(&[]);
        assert_eq!((r.used(), r.t.primary()), (0, None), "1.5 s after: the slot is free");
        r.step(&[face(800, 260)]);
        assert_eq!((r.slot(0).id(), r.slot(0).birth()), (2, Some(Birth::Later)), "a new face, its gain from 0");
        assert!(!r.t.switched(), "nothing preceded it: no switch");
    }

    #[test]
    fn the_clock_stands_still_while_the_detector_is_down() {
        let mut r = Run::new();
        r.steps(10, &[face(800, 260)]);
        r.steps(4, &[]);
        assert_eq!(r.slot(0).state(), SlotState::Held);
        for i in 0..600 {
            r.t.tick(frame_ns(r.frame + i), false);
        }
        r.frame += 600;
        assert_eq!((r.slot(0).state(), r.slot(0).ramp()), (SlotState::Held, 1.0), "20 s of outage");
        r.steps(30, &[]);
        assert_eq!(r.slot(0).state(), SlotState::Ramping, "its time resumes where it stopped");
    }

    #[test]
    fn the_primary_is_the_oldest_among_equal_widths() {
        let mut r = Run::new();
        r.steps(4, &[face(400, 200), face(900, 200)]);
        assert_eq!((r.used(), r.primary_id()), (2, Some(1)));
    }

    /// A face 1.3x as wide as the primary, found in every round for 2.0 s, takes over on the frame the 2.0 s are full.
    #[test]
    fn a_challenger_at_1_3x_takes_over_after_2_s() {
        let mut r = Run::new();
        r.steps(2, &[face(400, 200), face(1200, 260)]);
        r.steps(2, &[face(400, 200), face(1200, 260)]);
        assert_eq!((r.used(), r.primary_id()), (2, Some(1)));
        let born = r.frame - 2; // the round that gave the second face its slot; its frame's settle started the timer
        while r.frame < born + 60 {
            r.step(&[face(400, 200), face(1200, 260)]);
            assert!(!r.t.switched(), "frame {}: 1.967 s in", r.frame - 1);
        }
        r.step(&[face(400, 200), face(1200, 260)]);
        assert!(r.t.switched(), "2.0 s");
        assert_eq!(r.primary_id(), Some(2));
        r.steps(60, &[face(400, 200), face(1200, 260)]);
        assert_eq!(r.primary_id(), Some(2), "it stays");
    }

    #[test]
    fn a_challenger_below_1_3x_never_does() {
        for w in [250, 259] {
            let mut r = Run::new();
            for _ in 0..450 {
                r.step(&[face(400, 200), face(1200, w)]);
                assert!(!r.t.switched(), "width {w}");
            }
            assert_eq!((r.used(), r.primary_id()), (2, Some(1)), "width {w}");
        }
    }

    #[test]
    fn a_challenger_that_is_missed_starts_its_2_s_over() {
        let mut r = Run::new();
        let both = [face(400, 200), face(1200, 260)];
        r.steps(4, &both);
        r.steps(46, &both); // 1.5 s since it qualified...
        r.steps(2, &[face(400, 200)]); // ...one round misses it...
        assert_eq!(r.slot(1).state(), SlotState::Held);
        let back = r.frame;
        while r.frame < back + 60 {
            r.step(&both);
            assert!(!r.t.switched(), "frame {}: the timer restarted when it came back", r.frame - 1);
        }
        r.steps(3, &both);
        assert_eq!(r.primary_id(), Some(2));
    }

    /// A challenger's 2 s timer that is already running when the primary goes missing (B at 1.3x qualifies 0.7 s
    /// before A is gone, so its 2 s are full 1.3 s after A's last detection) does not take a primary that is held and
    /// fading: A keeps the primary until its slot frees at 1.5 s, and the hand-over is the slot-freed one.
    #[test]
    fn a_running_challenger_timer_does_not_take_a_fading_primary() {
        let mut r = Run::new();
        let both = [face(300, 200), face(1000, 260)];
        r.steps(4, &both); // B is born in the round of frame 2: its timer starts there and would be full at frame 62
        r.steps_primary(20, &both, 1);
        let (last, only) = (r.frame - 2, [face(1000, 260)]); // A's last round is frame 22
        r.steps_primary((last + 44 - r.frame) as u32 + 1, &only, 1);
        assert_eq!((r.frame - 1, r.slot(0).state()), (last + 44, SlotState::Ramping), "frame 62 is long past");
        r.step(&only);
        assert_eq!((r.used(), r.t.switched(), r.primary_id()), (1, true, Some(2)), "A's slot freed at frame 67");
    }

    /// A primary that misses one round restarts the challenger's timer: B counts its 2 s from A's return.
    #[test]
    fn a_primary_that_misses_a_round_restarts_the_challenger_timer() {
        let mut r = Run::new();
        let both = [face(300, 200), face(1000, 260)];
        r.steps(4, &both); // B's timer starts at frame 2: without the miss it is full at frame 62
        r.steps_primary(44, &both, 1);
        r.steps_primary(2, &[face(1000, 260)], 1); // frames 48-49: A missed (held)
        assert_eq!(r.slot(0).state(), SlotState::Held);
        r.steps_primary(60, &both, 1); // A is found again in the round of frame 50; frames 50-109
        assert_eq!(r.frame, 110);
        r.step(&both);
        assert_eq!((r.t.switched(), r.primary_id()), (true, Some(2)), "2 s after A's return");
    }

    #[test]
    fn a_primary_that_expires_hands_over_to_the_widest_remaining_when_its_slot_frees() {
        let mut r = Run::new();
        let three = [face(300, 300), face(800, 250), face(1300, 200)];
        r.steps(4, &three);
        assert_eq!((r.used(), r.primary_id()), (3, Some(1)));
        let gone = [face(800, 250), face(1300, 200)];
        let last = r.frame - 2;
        r.steps_primary((last + 31 - r.frame) as u32, &gone, 1);
        assert_eq!(r.slot(0).state(), SlotState::Held, "1.0 s after: still held");
        r.steps_primary(1, &gone, 1);
        assert_eq!(r.slot(0).state(), SlotState::Ramping, "fading, and still the primary");
        r.steps_primary((last + 45 - r.frame) as u32, &gone, 1);
        r.step(&gone);
        assert_eq!(r.used(), 2, "1.5 s after: the slot is free");
        assert!(r.t.switched(), "the frame it frees");
        assert_eq!(r.primary_id(), Some(2), "the widest remaining");
        r.steps(60, &gone);
        assert!(!r.t.switched() && r.primary_id() == Some(2));
    }

    /// Someone crossing in front of the primary hides it for a second: its track is held, and then fades. The primary
    /// does not move to the other person for that, and takes the face back when it returns.
    #[test]
    fn a_primary_hidden_for_a_moment_past_its_hold_is_still_the_primary_when_it_returns() {
        let mut r = Run::new();
        let both = [face(300, 300), face(1000, 250)];
        r.steps(4, &both);
        let last = r.frame - 2;
        let other = [face(1000, 250)];
        r.steps_primary((last + 32 - r.frame) as u32, &other, 1);
        assert_eq!((r.slot(0).state(), r.slot(0).ramp() < 1.0), (SlotState::Ramping, true), "hidden 1.1 s");
        r.steps_primary(2, &both, 1);
        assert_eq!((r.slot(0).id(), r.slot(0).state(), r.slot(0).ramp()), (1, SlotState::Tracked, 1.0));
        r.steps_primary(120, &both, 1);
    }

    /// A face walks across another and is the only detection while it hides it: it keeps its own track, the hidden
    /// face keeps its own, and the primary stays with the face it was (the nearest box would have given the walker the
    /// hidden face's track, and with it the primary).
    #[test]
    fn a_face_crossing_a_hidden_one_keeps_its_own_track() {
        let mut r = Run::new();
        r.steps(4, &[face(700, 300), face(1150, 300)]);
        assert_eq!((r.used(), r.primary_id()), (2, Some(1)));
        let mut x = 1150;
        for round in 0..18 {
            x -= 45;
            let faces = [face(700, 300), face(x, 300)];
            r.steps_primary(2, if (1..13).contains(&round) { &faces[1..] } else { &faces[..] }, 1);
        }
        r.steps_primary(20, &[face(700, 300), face(x, 300)], 1);
        assert_eq!(
            ((r.slot(0).id(), r.slot(0).rect()[0]), (r.slot(1).id(), r.slot(1).rect()[0])),
            ((1, 700), (2, 340))
        );
        assert_eq!((r.slot(0).state(), r.slot(1).state()), (SlotState::Tracked, SlotState::Tracked));
    }

    /// A face at the edge of the 40 % rule (or any detection that comes and goes) is absent from some rounds: the hold
    /// keeps its slot and its gain through the gaps, so its lift does not switch on and off.
    #[test]
    fn a_face_that_comes_and_goes_in_the_detections_keeps_its_slot_and_gain() {
        let mut r = Run::new();
        let (p, s) = (face(300, 400), face(1200, 160));
        let (with, without) = ([p, s], [p]);
        // rounds that find it: two in a row to be born, then gaps of up to 12 rounds (0.8 s)
        let seen = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1];
        for (k, &found) in seen.iter().cycle().take(seen.len() * 8).enumerate() {
            r.steps(2, if found == 1 { &with[..] } else { &without[..] });
            if k >= 2 {
                assert_eq!((r.used(), r.slot(1).id(), r.slot(1).ramp()), (2, 2, 1.0), "round {k}");
                assert_ne!(r.slot(1).state(), SlotState::Ramping, "round {k}");
            }
        }
    }

    #[test]
    fn a_lone_primary_that_leaves_ends_with_no_primary_and_no_switch() {
        let mut r = Run::new();
        r.steps(10, &[face(800, 260)]);
        let mut switches = 0;
        for _ in 0..60 {
            r.step(&[]);
            switches += r.t.switched() as u32;
        }
        assert_eq!((r.used(), r.t.primary(), switches), (0, None, 0));
    }
}
