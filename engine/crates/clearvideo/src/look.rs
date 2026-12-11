//! `~/.config/clearvideo/look.toml`: the user's live tunables, written by clearvideo-tray, and their mapping to the
//! post-chain's and the pre-chain's parameters, plus the background settings and the `.cvbg` picture loader.
//!
//! ```toml
//! room = 0                   # each value is a step from -2 to 2; 0 is the tuned default
//! face = 0
//! color = 0
//! sharpness = 0
//! warmth = 0
//! denoise = 0
//! background = "off"         # "off" | "blur" | "image"
//! blur = 0                   # blur strength step -2..2 (Light .. Strong), for "blur" and the image fallback
//! edge = 0                   # the person's edge step -2..2 (Tighter .. Softer), for "blur" and "image"
//! background_image = ""      # absolute path of a .cvbg file, for "image"
//! segmentation = "full"      # "full" = 30 Hz, "light" = 15 Hz
//! segmentation_timing = "previous"  # "previous": a frame gets the previous segmentation's mask; "current": its own
//! reactions = "off"         # "off" | "on"
//! reactions_rate = 10       # integer 5 | 10 | 15 Hz while a hand is tracked; empty search stays at 2 Hz
//! ```
//!
//! A missing file or key means its default (0, "off", "", "full", "previous"). An unknown key, a non-integer step, a
//! step outside -2..2, a `background`, `segmentation` or `segmentation_timing` that is not one of its strings, or a
//! `background_image` that is neither empty nor an absolute path makes the file invalid: [`LookFile::reload`] then
//! logs one line and keeps the look it had. The mapping table is the contract's; `bench/chains.py` `LOOK` mirrors it.

use crate::config::xdg_dir;
use anyhow::{Context, Result, ensure};
use cv_gpu::{Fmt, Gpu, Image, Mem};
use cv_post::{Edge, LookParams, srgb_to_linear};
use cv_pre::DenoiseParams;
use half::f16;
use serde::de::{DeserializeOwned, IntoDeserializer, value};
use serde::{Deserialize, Deserializer, de::Error};
use std::fmt;
use std::fs::File;
use std::io::Read;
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
/// The background matte's edge by `edge` step (Tighter .. Softer; bench/chains.py `LOOK["edge"]`): GuideAB's eps and
/// box radius at 480x270, and the composite's alpha remap clamp((alpha - lo) / (hi - lo), 0, 1) as (lo, hi). Step 0 is
/// the SPEC's guided filter without a remap.
const EDGE: [(f32, u32, f64, f64); 5] =
    [(1e-3, 2, 0.40, 0.90), (1e-3, 2, 0.25, 0.85), (1e-3, 2, 0.0, 1.0), (4e-3, 3, 0.0, 1.0), (1.6e-2, 4, 0.0, 1.0)];
/// chains.LUMA (BT.709, float32 as the prototype holds it).
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// The `.cvbg` picture: "CVBG", u16 LE version 1, u16 LE flags 0, u32 LE width, u32 LE height, then width x height
/// RGBA8 (8-bit sRGB-encoded, A = 255), rows top to bottom, no padding. The tray writes it at 1920x1080.
pub const CVBG_W: u32 = 1920;
pub const CVBG_H: u32 = 1080;
const CVBG_HEADER: usize = 16;
const CVBG_BYTES: usize = CVBG_HEADER + CVBG_W as usize * CVBG_H as usize * 4;

/// `background`: what replaces the background behind the person.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackgroundMode {
    /// No background processing at all (the output is the engine's without the feature).
    #[default]
    Off,
    /// Blurred at the `blur` step.
    Blur,
    /// The `background_image` picture (blur at the `blur` step while it is missing or invalid).
    Image,
}

impl BackgroundMode {
    /// The look.toml value.
    pub fn name(self) -> &'static str {
        match self {
            BackgroundMode::Off => "off",
            BackgroundMode::Blur => "blur",
            BackgroundMode::Image => "image",
        }
    }
}

/// `segmentation`: how often the person mask is computed while a background mode is on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Segmentation {
    /// Every frame (30 Hz).
    #[default]
    Full,
    /// The frames with face detection (15 Hz): half the NPU time.
    Light,
}

impl Segmentation {
    /// The look.toml value.
    pub fn name(self) -> &'static str {
        match self {
            Segmentation::Full => "full",
            Segmentation::Light => "light",
        }
    }
}

/// `segmentation_timing`: which mask a frame that segments is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SegmentationTiming {
    /// The latest mask before this frame's own (one frame old at the full rate): the call overlaps the frame's
    /// post-chain and the next frame takes its result.
    #[default]
    Previous,
    /// Its own (age 0): the frame waits for its call before its post-chain. Frames that do not segment (at the light
    /// rate) keep the latest mask.
    Current,
}

impl SegmentationTiming {
    /// The look.toml value.
    pub fn name(self) -> &'static str {
        match self {
            SegmentationTiming::Previous => "previous",
            SegmentationTiming::Current => "current",
        }
    }
}

/// Whether macOS-style gesture reactions are enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reactions {
    #[default]
    Off,
    On,
}
impl Reactions {
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

/// Validated landmark rate, separate from the -2..2 look steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReactionsRate(u32);
impl Default for ReactionsRate {
    fn default() -> Self {
        Self(10)
    }
}
impl ReactionsRate {
    pub fn hz(self) -> u32 {
        self.0
    }
}
fn reactions_rate<'de, D: Deserializer<'de>>(d: D) -> Result<ReactionsRate, D::Error> {
    let v = i64::deserialize(d)?;
    if matches!(v, 5 | 10 | 15) {
        Ok(ReactionsRate(v as u32))
    } else {
        Err(D::Error::custom(format!("reactions_rate {v} must be 5, 10 or 15")))
    }
}

/// The six steps, each -2..=2, and the background settings.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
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
    #[serde(deserialize_with = "one_of")]
    pub background: BackgroundMode,
    /// Blur strength: Light (-2) .. Strong (2).
    #[serde(deserialize_with = "step")]
    pub blur: i8,
    /// The person's edge: Tighter (-2) .. Softer (2).
    #[serde(deserialize_with = "step")]
    pub edge: i8,
    /// The `.cvbg` picture of `background = "image"`: an absolute path, or empty (none).
    #[serde(deserialize_with = "picture")]
    pub background_image: PathBuf,
    #[serde(deserialize_with = "one_of")]
    pub segmentation: Segmentation,
    #[serde(deserialize_with = "one_of")]
    pub segmentation_timing: SegmentationTiming,
    #[serde(deserialize_with = "one_of")]
    pub reactions: Reactions,
    #[serde(deserialize_with = "reactions_rate")]
    pub reactions_rate: ReactionsRate,
}

fn step<'de, D: Deserializer<'de>>(d: D) -> Result<i8, D::Error> {
    let v = i64::deserialize(d)?;
    match i8::try_from(v) {
        Ok(s) if (-2..=2).contains(&s) => Ok(s),
        _ => Err(D::Error::custom(format!("step {v} is outside -2..2"))),
    }
}

/// `background`, `segmentation` and `segmentation_timing`: exactly one of the enum's names, as a string (the tray's
/// rule). The derived enum form alone also takes a table naming the variant, such as `background = { blur = {} }`.
fn one_of<'de, D: Deserializer<'de>, T: DeserializeOwned>(d: D) -> Result<T, D::Error> {
    let name = String::deserialize(d)?;
    T::deserialize(name.into_deserializer()).map_err(|e: value::Error| D::Error::custom(e))
}

/// `background_image` as the tray writes it: "" or an absolute path.
fn picture<'de, D: Deserializer<'de>>(d: D) -> Result<PathBuf, D::Error> {
    let path = PathBuf::from(String::deserialize(d)?);
    if path.as_os_str().is_empty() || path.is_absolute() {
        Ok(path)
    } else {
        Err(D::Error::custom(format!("background_image {path:?} is neither empty nor an absolute path")))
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

/// The matte's edge of an `edge` step: the remap's k = 1 / (hi - lo) in f64, stored f32 (1 at step 0, exactly).
fn edge(step: i8) -> Edge {
    let (eps, radius, lo, hi) = at(&EDGE, step);
    Edge { eps, radius, lo: lo as f32, k: (1.0 / (hi - lo)) as f32 }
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
            edge: edge(self.edge),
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
            "room {} face {} color {} sharpness {} warmth {} denoise {} background {} blur {} edge {} segmentation {} \
             segmentation_timing {} reactions {} reactions_rate {}",
            self.room,
            self.face,
            self.color,
            self.sharpness,
            self.warmth,
            self.denoise,
            self.background.name(),
            self.blur,
            self.edge,
            self.segmentation.name(),
            self.segmentation_timing.name(),
            self.reactions.name(),
            self.reactions_rate.hz()
        )?;
        if !self.background_image.as_os_str().is_empty() {
            write!(f, " image {}", self.background_image.display())?;
        }
        Ok(())
    }
}

/// The RGBA8 pixels of a `.cvbg` file's bytes, after checking its header and size (1920x1080).
pub fn cvbg_pixels(data: &[u8]) -> Result<&[u8]> {
    ensure!(data.len() >= CVBG_HEADER && data.starts_with(b"CVBG"), "not a .cvbg file");
    let u16_at = |i: usize| u16::from_le_bytes([data[i], data[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
    let (version, flags, w, h) = (u16_at(4), u16_at(6), u32_at(8), u32_at(12));
    ensure!(version == 1, ".cvbg version {version}, expected 1");
    ensure!(flags == 0, ".cvbg flags {flags:#x}, expected 0");
    ensure!((w, h) == (CVBG_W, CVBG_H), "a {w}x{h} .cvbg, expected {CVBG_W}x{CVBG_H}");
    ensure!(data.len() == CVBG_BYTES, "{} bytes, a 1920x1080 .cvbg has {CVBG_BYTES}", data.len());
    Ok(&data[CVBG_HEADER..])
}

/// The bytes of the `.cvbg` file at `path`, which must have exactly the size of a 1920x1080 one: anything else is
/// rejected from its metadata, before it is opened, and at most one byte more than that size is ever read, so a huge,
/// sparse or growing file costs neither memory nor time.
fn read_cvbg(path: &Path) -> Result<Vec<u8>> {
    let len = std::fs::metadata(path)?.len();
    ensure!(len == CVBG_BYTES as u64, "{len} bytes, a 1920x1080 .cvbg has {CVBG_BYTES}");
    let mut data = Vec::with_capacity(CVBG_BYTES + 1);
    File::open(path)?.take(CVBG_BYTES as u64 + 1).read_to_end(&mut data)?;
    Ok(data)
}

/// Reads the `.cvbg` at `path` ([`read_cvbg`]), checks it ([`cvbg_pixels`]) and uploads it as a 1920x1080 Rgba16f
/// image of the sRGB-encoded values k / 255 (exact through the engine's u8 conversion), alpha 1. Allocates (the file,
/// a staging buffer, the image) and waits for the GPU: for a helper thread at a look change, never the frame thread.
pub fn load_cvbg(gpu: &Gpu, path: &Path) -> Result<Image> {
    let data = read_cvbg(path).with_context(|| format!("reading {}", path.display()))?;
    let pixels = cvbg_pixels(&data).with_context(|| path.display().to_string())?;
    let lut: [[u8; 2]; 256] = std::array::from_fn(|k| f16::from_f32(k as f32 / 255.0).to_bits().to_le_bytes());
    let one = f16::ONE.to_bits().to_le_bytes();
    let mut staging = gpu.buffer(CVBG_W as usize * CVBG_H as usize * 8, Mem::Upload)?;
    for (dst, rgba) in staging.mapped_mut().as_chunks_mut::<8>().0.iter_mut().zip(pixels.as_chunks::<4>().0) {
        let [r, g, b, _] = *rgba;
        let [[r0, r1], [g0, g1], [b0, b1]] = [lut[r as usize], lut[g as usize], lut[b as usize]];
        *dst = [r0, r1, g0, g1, b0, b1, one[0], one[1]];
    }
    let img = gpu.image(CVBG_W, CVBG_H, Fmt::Rgba16f)?;
    let mut cmd = gpu.begin()?;
    cmd.copy_buffer_to_image(&staging, &img);
    cmd.submit_wait()?;
    Ok(img)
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
                eprintln!("clearvideo: look {look}");
                self.current = look;
            }
            Err(e) => eprintln!("clearvideo: {e:#}; keeping look {}", self.current),
        }
        self.current.clone()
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
        let text = "# Written by clearvideo-tray.\nroom = -2\nface = 1\ncolor = 2\nsharpness = -1\nwarmth = 2\n\
                    denoise = -1\nbackground = \"image\"\nblur = 2\nedge = -1\n\
                    background_image = \"/home/u/.local/share/clearvideo/backgrounds/0123456789abcdef.cvbg\"\n\
                    segmentation = \"light\"\nsegmentation_timing = \"current\"\n";
        let l = parse(text).unwrap();
        let want = Look {
            room: -2,
            face: 1,
            color: 2,
            sharpness: -1,
            warmth: 2,
            denoise: -1,
            background: BackgroundMode::Image,
            blur: 2,
            edge: -1,
            background_image: "/home/u/.local/share/clearvideo/backgrounds/0123456789abcdef.cvbg".into(),
            segmentation: Segmentation::Light,
            segmentation_timing: SegmentationTiming::Current,
            ..Look::default()
        };
        assert_eq!(l, want);
    }

    #[test]
    fn a_file_from_before_denoise_warmth_or_background_is_still_valid() {
        let before_denoise =
            "# Written by clearvideo-tray.\nroom = -1\nface = 0\ncolor = 2\nsharpness = 1\nwarmth = -2\n";
        assert_eq!(
            parse(before_denoise).unwrap(),
            Look { room: -1, color: 2, sharpness: 1, warmth: -2, ..Look::default() }
        );
        let before_warmth = "# Written by clearvideo-tray.\nroom = -1\nface = 0\ncolor = 2\nsharpness = 1\n";
        assert_eq!(parse(before_warmth).unwrap(), Look { room: -1, color: 2, sharpness: 1, ..Look::default() });
        let l = parse("room = 1\ndenoise = 1\n").unwrap();
        assert_eq!(
            (l.background, l.blur, l.segmentation, l.segmentation_timing),
            (BackgroundMode::Off, 0, Segmentation::Full, SegmentationTiming::Previous)
        );
        assert!(l.background_image.as_os_str().is_empty());
    }

    #[test]
    fn each_background_key_alone_keeps_the_others_default() {
        let blur = parse("background = \"blur\"\n").unwrap();
        assert_eq!(blur, Look { background: BackgroundMode::Blur, ..Look::default() });
        assert_eq!(parse("blur = -2\n").unwrap(), Look { blur: -2, ..Look::default() });
        assert_eq!(parse("segmentation = \"light\"\n").unwrap().segmentation, Segmentation::Light);
        let current = parse("segmentation_timing = \"current\"\n").unwrap();
        assert_eq!(current, Look { segmentation_timing: SegmentationTiming::Current, ..Look::default() });
        let defaults = "background = \"off\"\nsegmentation = \"full\"\nsegmentation_timing = \"previous\"\n";
        assert_eq!(parse(defaults).unwrap(), Look::default());
    }

    #[test]
    fn unknown_background_values_are_invalid() {
        assert!(err("background = \"blurred\"\n").contains("unknown variant `blurred`"));
        assert!(err("segmentation = \"half\"\n").contains("unknown variant `half`"));
        assert!(err("segmentation_timing = \"next\"\n").contains("unknown variant `next`"));
        for text in [
            "background = \"Blur\"\n",
            "background = 1\n",
            "background = \"\"\n",
            "segmentation = true\n",
            "segmentation_timing = \"Current\"\n",
            "segmentation_timing = 0\n",
        ] {
            assert!(parse(text).is_err(), "{text} parsed");
        }
        for text in ["blur = 3\n", "blur = -3\n", "edge = 3\n", "edge = -3\n"] {
            assert!(err(text).contains("outside -2..2"), "{text}: {}", err(text));
        }
        for text in [
            "blur = 1.0\n",
            "blur = \"1\"\n",
            "edge = 0.5\n",
            "background_image = 7\n",
            "background_image = [\"/a\"]\n",
        ] {
            assert!(parse(text).is_err(), "{text} parsed");
        }
    }

    #[test]
    fn background_enum_keys_take_only_their_strings_as_the_tray_does() {
        // The toml crate hands an enum a one-key table naming the variant (empty table or array as its unit), so the
        // derived deserialisation alone takes these; the tray rejects them, and so must the engine.
        for text in [
            "background = { blur = {} }\n",
            "background = { off = [] }\n",
            "segmentation = { light = {} }\n",
            "segmentation = { full = [] }\n",
            "segmentation_timing = { current = {} }\n",
            "segmentation_timing = { previous = [] }\n",
            "background = [\"blur\"]\n",
        ] {
            assert!(err(text).contains("expected a string"), "{text}: {}", err(text));
        }
        // The strings themselves still parse, and an unknown one names the accepted values.
        let all = "background = \"image\"\nsegmentation = \"light\"\nsegmentation_timing = \"current\"\n";
        let l = parse(all).unwrap();
        assert_eq!(
            (l.background, l.segmentation, l.segmentation_timing),
            (BackgroundMode::Image, Segmentation::Light, SegmentationTiming::Current)
        );
        let e = err("background = \"none\"\n");
        assert!(e.contains("unknown variant `none`, expected one of `off`, `blur`, `image`"), "{e}");
    }

    #[test]
    fn background_image_is_empty_or_an_absolute_path() {
        assert_eq!(parse("background_image = \"\"\n").unwrap(), Look::default());
        let abs = parse("background = \"image\"\nbackground_image = \"/tmp/a b/é.cvbg\"\n").unwrap();
        assert_eq!(abs.background_image, PathBuf::from("/tmp/a b/é.cvbg"));
        for path in ["a.cvbg", "./a.cvbg", "../a.cvbg", "~/a.cvbg", " /a.cvbg", "backgrounds/a.cvbg"] {
            let text = format!("background_image = \"{path}\"\n");
            assert!(err(&text).contains("neither empty nor an absolute path"), "{text}: {}", err(&text));
        }
    }

    #[test]
    fn reaction_keys_are_strict_and_default_independently() {
        assert_eq!((parse("").unwrap().reactions, parse("").unwrap().reactions_rate.hz()), (Reactions::Off, 10));
        let on = parse("reactions = \"on\"\n").unwrap();
        assert_eq!((on.reactions, on.reactions_rate.hz()), (Reactions::On, 10));
        for rate in [5, 10, 15] {
            let l = parse(&format!("reactions_rate = {rate}\n")).unwrap();
            assert_eq!((l.reactions, l.reactions_rate.hz()), (Reactions::Off, rate));
            assert!(parse(&format!("room = {rate}\n")).is_err());
        }
        for value in ["0", "-1", "7", "30", "true", "10.0", "\"10\"", "[10]", "{ hz = 10 }"] {
            assert!(parse(&format!("reactions_rate = {value}\n")).is_err(), "{value}");
        }
        for value in ["\"On\"", "\"yes\"", "true", "1", "{ on = {} }", "[\"on\"]"] {
            assert!(parse(&format!("reactions = {value}\n")).is_err(), "{value}");
        }
        assert_eq!(parse("reactions = \"off\"\nreactions_rate = 10\n").unwrap(), Look::default());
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
        for bad in ["room = 7\n", "roam = 1\n", "room = \"x\"\n", "room = \n", "background = \"x\"\n", "blur = 9\n"] {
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
        let others = Look { room: -2, face: 2, color: 1, sharpness: -1, warmth: 2, ..Look::default() };
        assert_eq!(others.denoise_params(), DenoiseParams::default());
    }

    #[test]
    fn edge_steps_map_to_the_contract_table() {
        let e = |edge| Look { edge, ..Look::default() }.params().edge;
        assert_eq!(e(0), Edge::default(), "step 0 is the SPEC's guided filter without a remap");
        let table: Vec<(f32, u32, f32, f32)> = (-2..=2).map(|s| (e(s).eps, e(s).radius, e(s).lo, e(s).k)).collect();
        let k_tight = (1.0 / (0.85 - 0.25)) as f32;
        let want = [
            (1e-3, 2, 0.40, 2.0),
            (1e-3, 2, 0.25, k_tight),
            (1e-3, 2, 0.0, 1.0),
            (4e-3, 3, 0.0, 1.0),
            (1.6e-2, 4, 0.0, 1.0),
        ];
        assert_eq!(table, want);
        // The edge moves nothing else of the look.
        let other = |edge| LookParams { edge: Edge::default(), ..Look { edge, ..Look::default() }.params() };
        assert!((-2..=2).all(|edge| other(edge) == LookParams::default()));
    }

    #[test]
    fn the_log_line_lists_every_setting() {
        let l = Look { room: -2, face: 1, color: 2, sharpness: -1, warmth: 2, denoise: -1, ..Look::default() };
        assert_eq!(
            l.to_string(),
            "room -2 face 1 color 2 sharpness -1 warmth 2 denoise -1 background off blur 0 edge 0 segmentation full \
             segmentation_timing previous reactions off reactions_rate 10"
        );
        let bg = Look {
            background: BackgroundMode::Image,
            blur: -1,
            edge: 2,
            background_image: "/b/c.cvbg".into(),
            segmentation: Segmentation::Light,
            segmentation_timing: SegmentationTiming::Current,
            ..Look::default()
        };
        assert_eq!(
            bg.to_string(),
            "room 0 face 0 color 0 sharpness 0 warmth 0 denoise 0 background image blur -1 edge 2 segmentation light \
             segmentation_timing current reactions off reactions_rate 10 image /b/c.cvbg"
        );
    }

    /// A .cvbg file's bytes: the header fields given, `pixels` bytes of pixel data.
    fn cvbg(magic: &[u8; 4], version: u16, flags: u16, w: u32, h: u32, pixels: usize) -> Vec<u8> {
        let mut d = magic.to_vec();
        d.extend(version.to_le_bytes());
        d.extend(flags.to_le_bytes());
        d.extend(w.to_le_bytes());
        d.extend(h.to_le_bytes());
        d.resize(16 + pixels, 0x5a);
        d
    }

    #[test]
    fn a_cvbg_needs_its_exact_header_and_size() {
        let size = 1920 * 1080 * 4;
        let good = cvbg(b"CVBG", 1, 0, 1920, 1080, size);
        assert_eq!(cvbg_pixels(&good).unwrap().len(), size);
        let bad = [
            (cvbg(b"CVBM", 1, 0, 1920, 1080, size), "not a .cvbg file"),
            (cvbg(b"CVBG", 2, 0, 1920, 1080, size), "version 2"),
            (cvbg(b"CVBG", 1, 1, 1920, 1080, size), "flags 0x1"),
            (cvbg(b"CVBG", 1, 0, 1280, 720, 1280 * 720 * 4), "a 1280x720 .cvbg"),
            (cvbg(b"CVBG", 1, 0, 1080, 1920, size), "a 1080x1920 .cvbg"),
            (cvbg(b"CVBG", 1, 0, 1920, 1080, size - 1), "bytes"),
            (cvbg(b"CVBG", 1, 0, 1920, 1080, size + 4), "bytes"),
            (b"CVBG\x01\x00".to_vec(), "not a .cvbg file"),
            (Vec::new(), "not a .cvbg file"),
        ];
        for (data, want) in bad {
            let e = format!("{:#}", cvbg_pixels(&data).unwrap_err());
            assert!(e.contains(want), "{} bytes: {e}", data.len());
        }
    }

    #[test]
    fn a_cvbg_file_of_another_size_is_rejected_unread() {
        let dir = temp_dir("cvbg-size");
        let path = dir.join("a.cvbg");
        std::fs::write(&path, cvbg(b"CVBG", 1, 0, 1920, 1080, 0)).unwrap();
        let file = File::options().write(true).open(&path).unwrap();
        // A sparse 1 TiB file with a valid header: reading it would exhaust memory long before the size check.
        for len in [1u64 << 40, CVBG_BYTES as u64 + 1, CVBG_BYTES as u64 - 1, 16] {
            file.set_len(len).unwrap();
            let e = format!("{:#}", read_cvbg(&path).unwrap_err());
            assert_eq!(e, format!("{len} bytes, a 1920x1080 .cvbg has 8294416"));
        }
        file.set_len(CVBG_BYTES as u64).unwrap();
        let data = read_cvbg(&path).unwrap();
        assert_eq!(cvbg_pixels(&data).unwrap().len(), 1920 * 1080 * 4);
        std::fs::remove_dir_all(dir).unwrap();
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
