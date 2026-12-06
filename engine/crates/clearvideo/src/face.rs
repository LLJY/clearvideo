//! The face path: the face box in use (detected on every 15th frame, held through misses) and the UVC ROI driver
//! that steers the camera's auto exposure to it.
//!
//! Detection itself is `Npu::face` on `PreOut::face_luma`, called from `Pipeline` on the frames `FaceTrack::due`
//! names; the ROI driver runs from `run` on the box in use.

use cv_camera::Camera;
use std::io::ErrorKind;

/// Face detection runs on every `FACE_EVERY`-th frame (2 Hz at the camera's 30 fps), from the first frame after a
/// reset: the prototype's frames 0, 15, 30, ... (`chains.run_chain`), which the end-to-end metric reproduces.
pub const FACE_EVERY: u32 = 15;
/// At most one ROI write per 500 ms (2 Hz).
pub const ROI_INTERVAL_NS: u64 = 500_000_000;
/// The ROI follows the face only once the face centre moved by more than this share of the applied rect's width
/// (x) or height (y)...
const ROI_DEAD_ZONE_SHIFT: f32 = 0.15;
/// ... or its width or height changed by more than this share.
const ROI_DEAD_ZONE_SIZE: f32 = 0.2;

/// The face box in use, `[x, y, w, h]` in 1080p pixels: the prototype's `face = face_of(f) or face` on its cadence.
#[derive(Debug, Default)]
pub struct FaceTrack {
    current: Option<[u32; 4]>,
    /// Frames since the last detection, modulo `FACE_EVERY`.
    phase: u32,
}

impl FaceTrack {
    /// Whether this frame runs detection: the first frame after a reset, then every `FACE_EVERY`-th.
    pub fn due(&self) -> bool {
        self.phase == 0
    }

    /// A detection result: a found box replaces the box in use, a miss keeps the last one.
    pub fn observe(&mut self, found: Option<[u32; 4]>) {
        if found.is_some() {
            self.current = found;
        }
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
    fn the_box_holds_through_misses_on_the_prototype_cadence() {
        let mut t = FaceTrack::default();
        let mut detections = Vec::new();
        // Frame 0 finds nothing, 15 finds a face, 30 misses it.
        let found = |i: u32| (i == 15).then_some([800 + i, 480, 260, 350]);
        let mut used = Vec::new();
        for i in 0..32 {
            if t.due() {
                detections.push(i);
                t.observe(found(i));
            }
            used.push(t.current().map(|b| b[0]));
            t.advance();
        }
        assert_eq!(detections, [0, 15, 30]);
        assert!(used[..15].iter().all(Option::is_none));
        assert!(used[15..].iter().all(|&b| b == Some(815)), "the box holds through the miss at 30");
        t.reset();
        assert!(t.due() && t.current().is_none());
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
