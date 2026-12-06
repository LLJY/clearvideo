//! `~/.config/clearvideo/look.toml`: the user's live tunables, written by clearvideo-tray, and their mapping to the
//! post-chain's and the pre-chain's parameters.
//!
//! ```toml
//! room = 0        # each value is a step from -2 to 2; 0 is the tuned default
//! face = 0
//! color = 0
//! sharpness = 0
//! warmth = 0
//! denoise = 0
//! ```
//!
//! A missing file or key means 0. An unknown key, a non-integer or a step outside -2..2 makes the file invalid:
//! [`LookFile::reload`] then logs one line and keeps the look it had. The mapping table is the contract's;
//! `bench/chains.py` `LOOK` mirrors it.

use crate::config::xdg_dir;
use anyhow::{Context, Result};
use cv_post::{LookParams, srgb_to_linear};
use cv_pre::DenoiseParams;
use serde::{Deserialize, Deserializer, de::Error};
use std::fmt;
use std::path::{Path, PathBuf};

/// Anchor target (linear-luma p95, darken only; 1.0 never darkens) by `room` step.
const ROOM: [f64; 5] = [0.45, 0.55, 0.669, 0.80, 1.0];
/// FaceTone target (sRGB) by `face` step.
const FACE: [f32; 5] = [0.40, 0.425, 0.45, 0.50, 0.55];
/// Saturation by `color` step.
const COLOR: [f32; 5] = [1.0, 1.1, 1.2, 1.3, 1.4];
/// Unsharp amount by `sharpness` step.
const SHARPNESS: [f32; 5] = [0.0, 0.3, 0.6, 0.8, 1.0];
/// The anchor never darkens by more than this factor (it cannot bind at the default target: p95 <= 1).
const ANCHOR_FLOOR: f64 = 0.4;
/// The face's largest gain never exceeds this (linear light).
const FACE_GAIN_CAP: f64 = 4.0;
/// Tilt of the linear white-balance gains per `warmth` step: (1 + t, 1, 1 - t) with t = step * WARMTH_STEP, then
/// normalised by LUMA . gains so a neutral grey keeps its luma.
const WARMTH_STEP: f64 = 0.035;
/// MCTF history cap a_max (`w = a_max exp(-(d / (4 scale))^2)`) by `denoise` step: more = more of the history stays.
const DENOISE_A_MAX: [f32; 5] = [0.70, 0.78, 0.85, 0.90, 0.93];
/// Luma guided-filter eps factor k (eps = (k sigma)^2) by `denoise` step.
const DENOISE_EPS_K: [f32; 5] = [2.0, 2.5, 3.0, 3.5, 4.0];
/// Luma guided-filter blend base b (beta = min(1, b + 0.4 (1 - w / a_max))) by `denoise` step.
const DENOISE_BLEND: [f32; 5] = [0.25, 0.35, 0.45, 0.55, 0.60];
/// chains.LUMA (BT.709, float32 as the prototype holds it).
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// The six steps, each -2..=2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Look {
    /// Background brightness: the highlight anchor's target (lower = darker room).
    #[serde(deserialize_with = "step")]
    pub room: i8,
    /// The face's target brightness.
    #[serde(deserialize_with = "step")]
    pub face: i8,
    /// Saturation.
    #[serde(deserialize_with = "step")]
    pub color: i8,
    /// Unsharp amount.
    #[serde(deserialize_with = "step")]
    pub sharpness: i8,
    /// White balance: warmer (more red, less blue) above 0, cooler below.
    #[serde(deserialize_with = "step")]
    pub warmth: i8,
    /// Noise reduction: more = cleaner and softer, less = crisper and grainier.
    #[serde(deserialize_with = "step")]
    pub denoise: i8,
}

fn step<'de, D: Deserializer<'de>>(d: D) -> Result<i8, D::Error> {
    let v = i64::deserialize(d)?;
    match i8::try_from(v) {
        Ok(s) if (-2..=2).contains(&s) => Ok(s),
        _ => Err(D::Error::custom(format!("step {v} is outside -2..2"))),
    }
}

/// `table[step + 2]`.
fn at<T: Copy>(table: &[T; 5], step: i8) -> T {
    table[(step + 2) as usize]
}

/// The normalised linear white-balance gains of a `warmth` step; exactly (1, 1, 1) at step 0.
fn warmth_gains(step: i8) -> [f32; 3] {
    if step == 0 {
        return [1.0; 3];
    }
    let t = WARMTH_STEP * step as f64;
    let (r, b) = (1.0 + t, 1.0 - t);
    let norm = LUMA[0] as f64 * r + LUMA[1] as f64 + LUMA[2] as f64 * b;
    [(r / norm) as f32, (1.0 / norm) as f32, (b / norm) as f32]
}

impl Look {
    /// `$XDG_CONFIG_HOME/clearvideo/look.toml`, else `~/.config/clearvideo/look.toml`.
    pub fn default_path() -> Option<PathBuf> {
        xdg_dir("XDG_CONFIG_HOME", ".config").map(|base| base.join("clearvideo/look.toml"))
    }

    /// Parses the file's text.
    pub fn parse(text: &str) -> Result<Look> {
        toml::from_str(text).map_err(Into::into)
    }

    /// Reads `path`: `None` when the file does not exist (the look is then the default), an error when it cannot be
    /// read or is invalid.
    pub fn read(path: &Path) -> Result<Option<Look>> {
        match std::fs::read_to_string(path) {
            Ok(text) => Look::parse(&text).map(Some).with_context(|| format!("parsing {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// The post-chain parameters of these steps. The default look gives `LookParams::default()` exactly.
    pub fn params(&self) -> LookParams {
        let (room, face) = (at(&ROOM, self.room), at(&FACE, self.face));
        // A darker room must not dim the face: its largest gain grows with the anchor's darkening and with the face
        // target (exactly 2.0 at the default look).
        let lin = |v: f32| srgb_to_linear(v) as f64;
        let face_max_gain = (2.0 * (ROOM[2] / room).max(1.0) * lin(face) / lin(FACE[2])).min(FACE_GAIN_CAP);
        LookParams {
            anchor_target: room,
            anchor_floor: ANCHOR_FLOOR,
            face_target: face,
            face_max_gain,
            saturation: at(&COLOR, self.color),
            sharpen_amount: at(&SHARPNESS, self.sharpness),
            warmth: warmth_gains(self.warmth),
        }
    }

    /// The pre-chain parameters of these steps. The default look gives `DenoiseParams::default()` exactly.
    pub fn denoise_params(&self) -> DenoiseParams {
        DenoiseParams {
            a_max: at(&DENOISE_A_MAX, self.denoise),
            eps_k: at(&DENOISE_EPS_K, self.denoise),
            blend: at(&DENOISE_BLEND, self.denoise),
        }
    }
}

impl fmt::Display for Look {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "room {} face {} color {} sharpness {} warmth {} denoise {}",
            self.room, self.face, self.color, self.sharpness, self.warmth, self.denoise
        )
    }
}

/// The engine's look source: the file it re-reads on SIGHUP and the look in force.
pub struct LookFile {
    path: Option<PathBuf>,
    current: Look,
}

impl LookFile {
    /// Nothing is read until the first [`LookFile::reload`]; without a path (no HOME) the look stays the default.
    pub fn new(path: Option<PathBuf>) -> LookFile {
        LookFile { path, current: Look::default() }
    }

    /// Re-reads the file and returns the look to apply, logging one line: the applied look, or why the file was
    /// not used (invalid or unreadable: the previous look stays; missing: the default).
    pub fn reload(&mut self) -> Look {
        let read = match &self.path {
            Some(p) => Look::read(p).map(Option::unwrap_or_default),
            None => Ok(Look::default()),
        };
        match read {
            Ok(look) => {
                self.current = look;
                eprintln!("clearvideo: look {look}");
            }
            Err(e) => eprintln!("clearvideo: {e:#}; keeping look {}", self.current),
        }
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Look> {
        Look::parse(text)
    }

    fn err(text: &str) -> String {
        format!("{:#}", parse(text).unwrap_err())
    }

    /// A fresh directory under the system temp dir.
    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("cv-look-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_full_file_parses() {
        let text =
            "# Written by clearvideo-tray.\nroom = -2\nface = 1\ncolor = 2\nsharpness = -1\nwarmth = 2\ndenoise = -1\n";
        let l = parse(text).unwrap();
        assert_eq!(l, Look { room: -2, face: 1, color: 2, sharpness: -1, warmth: 2, denoise: -1 });
    }

    #[test]
    fn a_file_from_before_denoise_or_warmth_is_still_valid() {
        let before_denoise =
            "# Written by clearvideo-tray.\nroom = -1\nface = 0\ncolor = 2\nsharpness = 1\nwarmth = -2\n";
        assert_eq!(
            parse(before_denoise).unwrap(),
            Look { room: -1, color: 2, sharpness: 1, warmth: -2, denoise: 0, face: 0 }
        );
        let before_warmth = "# Written by clearvideo-tray.\nroom = -1\nface = 0\ncolor = 2\nsharpness = 1\n";
        assert_eq!(parse(before_warmth).unwrap(), Look { room: -1, color: 2, sharpness: 1, ..Look::default() });
    }

    #[test]
    fn missing_keys_and_empty_text_are_the_default() {
        assert_eq!(parse("").unwrap(), Look::default());
        assert_eq!(parse("face = 2\n").unwrap(), Look { face: 2, ..Look::default() });
    }

    #[test]
    fn a_missing_file_is_none_and_the_default_applies() {
        let dir = temp_dir("missing");
        let path = dir.join("look.toml");
        assert_eq!(Look::read(&path).unwrap(), None);
        let mut f = LookFile::new(Some(path));
        assert_eq!(f.reload(), Look::default());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn out_of_range_steps_are_invalid() {
        let bad = ["room = 3\n", "face = -3\n", "color = 128\n", "sharpness = 99999999999\n", "warmth = -3\n"];
        for text in bad.into_iter().chain(["denoise = 3\n", "denoise = -128\n"]) {
            assert!(err(text).contains("outside -2..2"), "{text}: {}", err(text));
        }
    }

    #[test]
    fn an_unknown_key_is_invalid() {
        assert!(err("room = 1\nbrightness = 1\n").contains("unknown field `brightness`"));
    }

    #[test]
    fn non_integers_are_invalid() {
        let bad = [
            "room = 1.0\n",
            "room = 0.5\n",
            "face = \"1\"\n",
            "color = true\n",
            "sharpness = [1]\n",
            "warmth = 0.5\n",
            "denoise = -1.5\n",
            "denoise = false\n",
        ];
        for text in bad {
            assert!(parse(text).is_err(), "{text} parsed");
        }
    }

    #[test]
    fn an_invalid_file_keeps_the_previous_look() {
        let dir = temp_dir("keep");
        let path = dir.join("look.toml");
        let mut f = LookFile::new(Some(path.clone()));
        std::fs::write(&path, "room = -1\ncolor = 2\n").unwrap();
        let first = f.reload();
        assert_eq!(first, Look { room: -1, color: 2, ..Look::default() });
        for bad in ["room = 7\n", "roam = 1\n", "room = \"x\"\n", "room = \n"] {
            std::fs::write(&path, bad).unwrap();
            assert_eq!(f.reload(), first, "{bad}");
        }
        // A deleted file is the default again (a missing file means 0).
        std::fs::remove_file(&path).unwrap();
        assert_eq!(f.reload(), Look::default());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_default_look_is_the_shipped_constants_exactly() {
        assert_eq!(Look::default().params(), LookParams::default());
    }

    #[test]
    fn denoise_steps_map_to_the_contract_table() {
        let p = |denoise| Look { denoise, ..Look::default() }.denoise_params();
        assert_eq!(Look::default().denoise_params(), DenoiseParams::default());
        assert_eq!((p(0).a_max, p(0).eps_k, p(0).blend), (0.85, 3.0, 0.45));
        let table: Vec<(f32, f32, f32)> = (-2..=2).map(|s| (p(s).a_max, p(s).eps_k, p(s).blend)).collect();
        let want = [(0.70, 2.0, 0.25), (0.78, 2.5, 0.35), (0.85, 3.0, 0.45), (0.90, 3.5, 0.55), (0.93, 4.0, 0.60)];
        assert_eq!(table, want);
        // The look moves nothing else: the post-chain parameters of every step are the default's.
        assert!((-2..=2).all(|denoise| Look { denoise, ..Look::default() }.params() == LookParams::default()));
        // And the other steps do not move the denoise.
        let others = Look { room: -2, face: 2, color: 1, sharpness: -1, warmth: 2, denoise: 0 };
        assert_eq!(others.denoise_params(), DenoiseParams::default());
    }

    #[test]
    fn the_log_line_lists_denoise_last() {
        let l = Look { room: -2, face: 1, color: 2, sharpness: -1, warmth: 2, denoise: -1 };
        assert_eq!(l.to_string(), "room -2 face 1 color 2 sharpness -1 warmth 2 denoise -1");
        assert_eq!(Look::default().to_string(), "room 0 face 0 color 0 sharpness 0 warmth 0 denoise 0");
    }

    #[test]
    fn steps_map_to_the_contract_table() {
        let p = |room, face, color, sharpness| Look { room, face, color, sharpness, ..Look::default() }.params();
        let room: Vec<f64> = (-2..=2).map(|s| p(s, 0, 0, 0).anchor_target).collect();
        assert_eq!(room, [0.45, 0.55, 0.669, 0.80, 1.0]);
        let face: Vec<f32> = (-2..=2).map(|s| p(0, s, 0, 0).face_target).collect();
        assert_eq!(face, [0.40, 0.425, 0.45, 0.50, 0.55]);
        let color: Vec<f32> = (-2..=2).map(|s| p(0, 0, s, 0).saturation).collect();
        assert_eq!(color, [1.0, 1.1, 1.2, 1.3, 1.4]);
        let sharp: Vec<f32> = (-2..=2).map(|s| p(0, 0, 0, s).sharpen_amount).collect();
        assert_eq!(sharp, [0.0, 0.3, 0.6, 0.8, 1.0]);
        assert!((-2..=2).all(|s| p(s, s, s, s).anchor_floor == 0.4));
    }

    #[test]
    fn warmth_steps_are_normalised_linear_gains_and_step_0_is_exactly_one() {
        let gains = |warmth| Look { warmth, ..Look::default() }.params().warmth;
        assert_eq!(gains(0), [1.0, 1.0, 1.0]);
        for s in [-2, -1, 1, 2] {
            let g = gains(s);
            // A neutral grey keeps its luma; red and blue tilt opposite ways around the unchanged green.
            let luma: f64 = g.iter().zip(LUMA).map(|(&g, l)| g as f64 * l as f64).sum();
            assert!((luma - 1.0).abs() < 1e-6, "warmth {s}: luma gain {luma}");
            assert_eq!(g[0] > g[1], s > 0, "warmth {s}: {g:?}");
            assert_eq!(g[2] < g[1], s > 0, "warmth {s}: {g:?}");
            assert!((g[0] / g[1] - (1.0 + 0.035 * s as f64) as f32).abs() < 1e-6);
            assert!((g[2] / g[1] - (1.0 - 0.035 * s as f64) as f32).abs() < 1e-6);
        }
        // chains.look_params for warmth = 2 (the golden-look fixture).
        let want = [1.059_586_4f32, 0.990_267_63, 0.920_948_9];
        assert!(gains(2).iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{:?}", gains(2));
    }

    /// min(4, 2 * max(1, 0.669 / room) * lin(face) / lin(0.45)), spelled out in f64 from the sRGB definition.
    fn max_gain(room: f64, face: f64) -> f64 {
        let lin = |v: f64| ((v + 0.055) / 1.055).powf(2.4);
        (2.0 * (0.669 / room).max(1.0) * lin(face) / lin(0.45)).min(4.0)
    }

    #[test]
    fn a_darker_room_does_not_dim_the_face() {
        let gain = |room, face| Look { room, face, ..Look::default() }.params().face_max_gain;
        assert_eq!(gain(0, 0), 2.0);
        // A brighter room never lowers the gain below the face target's own (max(1, ...)).
        assert!((gain(2, 0) - 2.0).abs() < 1e-12);
        assert!(gain(-1, 0) > gain(0, 0) && gain(-2, 0) > gain(-1, 0));
        for (room, face) in [(-2, 0), (-1, -2), (0, 2), (-2, 1), (-2, 2), (1, -1)] {
            let (r, f) = (ROOM[(room + 2) as usize], FACE[(face + 2) as usize] as f64);
            let want = max_gain(r, f);
            assert!(
                (gain(room, face) - want).abs() < 1e-5 * want,
                "room {room} face {face}: {} vs {want}",
                gain(room, face)
            );
        }
        // The cap: the darkest room with the brightest face target.
        assert_eq!(gain(-2, 2), 4.0);
        // The value bench/chains.py look_params gives for room=-2, face=1 (the golden-look fixture).
        assert!((gain(-2, 1) - 3.729472852041388).abs() < 1e-5);
    }
}
