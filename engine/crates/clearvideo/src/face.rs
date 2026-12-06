//! The face path: the face box in use (detected on every `FACE_EVERY`-th frame, smoothed, held between detections
//! and through misses) and the UVC ROI driver that steers the camera's auto exposure to it.
//!
//! Detection itself is `Npu::face` on `PreOut::face_luma`, called from `Pipeline` on the frames `FaceTrack::due`
//! names; the ROI driver runs from `run` on the box in use.

use crate::pipeline::{HEIGHT, WIDTH};
use cv_camera::Camera;
use std::f64::consts::PI;
use std::io::ErrorKind;

/// Face detection runs on every `FACE_EVERY`-th frame (15 Hz at the camera's 30 fps), from the first frame after a
/// reset: the prototype's frames 0, 2, 4, ... (`chains.run_chain`), which the end-to-end metric reproduces.
pub const FACE_EVERY: u32 = 2;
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
    /// Frames since the last detection, modulo `FACE_EVERY`.
    phase: u32,
}

impl FaceTrack {
    /// Whether this frame runs detection: the first frame after a reset, then every `FACE_EVERY`-th.
    pub fn due(&self) -> bool {
        self.phase == 0
    }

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

    /// Ends the frame.
    pub fn advance(&mut self) {
        self.phase = (self.phase + 1) % FACE_EVERY;
    }

    pub fn reset(&mut self) {
        *self = FaceTrack::default();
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

    #[test]
    fn detection_runs_on_the_first_frame_then_every_face_every() {
        let mut t = FaceTrack::default();
        let mut due = Vec::new();
        for i in 0..7 {
            if t.due() {
                due.push(i);
            }
            t.advance();
        }
        assert_eq!(due, (0..7).step_by(FACE_EVERY as usize).collect::<Vec<_>>());
        t.observe(Some([800, 480, 260, 350]));
        t.advance();
        t.reset();
        assert!(t.due() && t.current().is_none());
    }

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
}
