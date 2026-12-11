//! Deterministic 2.5 s reactions, composited in sRGB over the finished frame by the final pass.
//! `bench/reactions.py` specifies geometry, sampling and over order. The CPU emits at most 128 sprites into a
//! reusable upload buffer and bins their indices into 64² tiles; the shader visits only nearby sprites.
//! Atlas CVRA v1: see engine/setup/emoji_atlas.py. Pixels are premultiplied sRGB RGBA8 (not linear light).

use anyhow::{Context, Result, ensure};
use cv_gpu::{Buffer, Gpu, Mem};
use std::path::{Path, PathBuf};

pub const REACTION_DURATION_S: f32 = 2.5;
pub const REACTION_SLOTS: usize = 2;
const MAX_SPRITES: usize = 128;
const SPRITE_WORDS: usize = 16;
const TILE: usize = 64;
const COLS: usize = 1920 / TILE;
const ROWS: usize = 1080_usize.div_ceil(TILE);
const BIN_WORDS: usize = MAX_SPRITES + 1;
const SPRITES_END: usize = MAX_SPRITES * SPRITE_WORDS;
const WORDS: usize = SPRITES_END + COLS * ROWS * BIN_WORDS;
const ATLAS_HEADER: usize = 28;
const ATLAS_TABLE: usize = 4 * 20;
const ATLAS_PIXELS: usize = 512 * 128 * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactionKind {
    ThumbsUp,
    ThumbsDown,
    Fireworks,
    Rain,
    Balloons,
    Confetti,
    Hearts,
}

/// One effect's complete state; the caller advances source-time age, not the compositor's wall clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reaction {
    pub kind: ReactionKind,
    /// 1920x1080 output pixels, origin top left (also for smaller standalone Sharpen tests).
    pub anchor_px: [f32; 2],
    pub age_s: f32,
    pub seed: u32,
}

fn word(data: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
}

fn put(data: &mut [u8], i: usize, v: u32) {
    data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn atlas_pixels(data: &[u8]) -> Result<&[u8]> {
    ensure!(data.len() == ATLAS_HEADER + ATLAS_TABLE + ATLAS_PIXELS, "atlas size is invalid");
    ensure!(&data[..4] == b"CVRA" && (1..6).map(|i| word(data, i)).eq([1, 1, 512, 128, 4]), "atlas header is invalid");
    let payload = &data[ATLAS_HEADER..];
    let hash = payload.iter().fold(2166136261u32, |h, &b| (h ^ b as u32).wrapping_mul(16777619));
    ensure!(hash == word(data, 6), "atlas checksum mismatch");
    for id in 0..4 {
        ensure!(
            (0..5).map(|i| word(payload, id * 5 + i)).eq([id as u32, id as u32 * 128, 0, 128, 128]),
            "atlas glyph table is invalid"
        );
    }
    let pixels = &payload[ATLAS_TABLE..];
    ensure!(
        pixels.as_chunks::<4>().0.iter().all(|p| p[..3].iter().all(|&c| c <= p[3])),
        "atlas pixels are not premultiplied"
    );
    Ok(pixels)
}

fn read_atlas(path: &Path) -> Result<Vec<u8>> {
    // Bound the allocation before reading an optional, untrusted asset.
    use std::io::Read;
    let file = std::fs::File::open(path).with_context(|| format!("{}", path.display()))?;
    let mut bytes = Vec::new();
    file.take((ATLAS_HEADER + ATLAS_TABLE + ATLAS_PIXELS + 1) as u64).read_to_end(&mut bytes)?;
    atlas_pixels(&bytes).with_context(|| format!("{}", path.display()))?;
    Ok(bytes)
}

fn find_atlas() -> Result<PathBuf> {
    let paths = [
        std::env::var_os("CLEARVIDEO_REACTIONS_ATLAS").map(PathBuf::from),
        Some(PathBuf::from("/usr/share/clearvideo/reactions.atlas")),
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/clearvideo/reactions.atlas")),
    ];
    for path in paths.into_iter().flatten() {
        match std::fs::metadata(&path) {
            Ok(_) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e).with_context(|| format!("{}", path.display())),
        }
    }
    anyhow::bail!("reactions.atlas not found (CLEARVIDEO_REACTIONS_ATLAS, /usr/share/clearvideo, ~/.cache/clearvideo)")
}

/// Integer hash, with 16-bit fractions exactly representable in fp32; shared with the numpy oracle.
fn random(seed: u32, i: u32, channel: u32) -> f32 {
    let mut x = seed ^ i.wrapping_mul(0x9e3779b9) ^ channel.wrapping_mul(0x85ebca6b);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    (x & 65535) as f32 / 65536.0
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const COLORS: [[f32; 3]; 6] =
    [[1.0, 0.23, 0.37], [1.0, 0.72, 0.12], [0.24, 0.78, 1.0], [0.66, 0.35, 1.0], [0.24, 1.0, 0.60], [1.0, 0.46, 0.84]];

pub(crate) struct Reactions {
    pub atlas: Buffer,
    pub frame: Buffer,
    pub active: bool,
}

impl Reactions {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let data = read_atlas(&find_atlas()?)?;
        let mut atlas = gpu.buffer(ATLAS_PIXELS, Mem::Upload)?;
        atlas.mapped_mut().copy_from_slice(atlas_pixels(&data)?);
        let mut frame = gpu.buffer(WORDS * 4, Mem::Upload)?;
        frame.mapped_mut().fill(0);
        Ok(Self { atlas, frame, active: false })
    }

    /// Validated before touching the current frame; errors leave the previous state intact.
    pub fn validate(effects: &[Reaction]) -> Result<()> {
        ensure!(effects.len() <= REACTION_SLOTS, "at most two reactions may be active");
        ensure!(
            effects
                .iter()
                .all(|r| r.age_s.is_finite() && r.anchor_px.iter().all(|x| x.is_finite() && x.abs() <= 16384.0)),
            "reaction age/anchor must be finite and anchor within 16384 pixels"
        );
        Ok(())
    }

    pub fn set(&mut self, effects: &[Reaction]) {
        let data = self.frame.mapped_mut();
        for bin in 0..COLS * ROWS {
            put(data, SPRITES_END + bin * BIN_WORDS, 0);
        }
        let mut count = 0;
        // Preserve caller order, then particle order, including overlaps from the same reaction.
        let mut emit = |xy: [f32; 2], size: [f32; 2], color: [f32; 3], opacity: f32, kind: u32, direction: [f32; 2]| {
            if opacity <= 0.0 {
                return;
            }
            assert!(count < MAX_SPRITES);
            let base = count * SPRITE_WORDS;
            for (i, f) in [
                xy[0],
                xy[1],
                size[0],
                size[1],
                color[0],
                color[1],
                color[2],
                opacity,
                direction[0],
                direction[1],
                0.0,
                0.0,
            ]
            .into_iter()
            .enumerate()
            {
                put(data, base + i, f.to_bits());
            }
            put(data, base + 12, kind);
            // Conservative rotated bounds, padded for the analytical one-pixel edge.
            let rx = (direction[0].abs() * size[0] + direction[1].abs() * size[1]) * 0.5 + 1.0;
            let ry = (direction[1].abs() * size[0] + direction[0].abs() * size[1]) * 0.5 + 1.0;
            let x0 = ((xy[0] - rx).floor() as i32).clamp(0, 1920) as usize / TILE;
            let x1 = ((xy[0] + rx).ceil() as i32).clamp(0, 1919) as usize / TILE;
            let y0 = ((xy[1] - ry).floor() as i32).clamp(0, 1080) as usize / TILE;
            let y1 = ((xy[1] + ry).ceil() as i32).clamp(0, 1079) as usize / TILE;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let bin = SPRITES_END + (y * COLS + x) * BIN_WORDS;
                    let n = word(data, bin) as usize;
                    put(data, bin + 1 + n, count as u32);
                    put(data, bin, (n + 1) as u32);
                }
            }
            count += 1;
        };
        for r in effects {
            let t = r.age_s;
            if !(0.0..REACTION_DURATION_S).contains(&t) {
                continue;
            }
            let fade = smooth(t / 0.18) * smooth((REACTION_DURATION_S - t) / 0.65);
            let [ax, ay] = r.anchor_px;
            match r.kind {
                ReactionKind::ThumbsUp | ReactionKind::ThumbsDown => {
                    let e = smooth(t / 0.35);
                    let size = 144.0 * (0.65 + 0.35 * e);
                    let pos = [ax, ay - 42.0 - 110.0 * t];
                    emit(
                        [pos[0] + 3.0, pos[1] + 7.0],
                        [size + 10.0; 2],
                        [0.04, 0.06, 0.12],
                        fade * 0.23,
                        4,
                        [1.0, 0.0],
                    );
                    emit(pos, [size; 2], [0.92, 0.96, 1.0], fade * 0.92, 4, [1.0, 0.0]);
                    emit(
                        pos,
                        [size * 0.82; 2],
                        [1.0; 3],
                        fade,
                        u32::from(r.kind == ReactionKind::ThumbsDown),
                        [1.0, 0.0],
                    );
                }
                ReactionKind::Balloons | ReactionKind::Hearts => {
                    for i in 0..18 {
                        let q = |c| random(r.seed, i, c);
                        let size = 62.0 + 58.0 * q(2);
                        let x = 80.0 + 1760.0 * q(0) + (q(3) - 0.5) * 70.0 * t;
                        let y = 1210.0 + 220.0 * q(1) - (440.0 + 130.0 * q(4)) * t;
                        emit(
                            [x, y],
                            [size; 2],
                            [1.0; 3],
                            fade,
                            if r.kind == ReactionKind::Balloons { 2 } else { 3 },
                            [1.0, 0.0],
                        );
                    }
                }
                ReactionKind::Confetti | ReactionKind::Rain => {
                    for i in 0..64 {
                        let q = |c| random(r.seed, i, c);
                        let x = 1920.0 * q(0) + (q(2) - 0.5) * 160.0 * t;
                        let y = -180.0 - 900.0 * q(1) + (580.0 + 220.0 * q(3)) * t;
                        if r.kind == ReactionKind::Rain {
                            emit([x, y], [2.5, 28.0 + q(4) * 18.0], [0.48, 0.72, 1.0], fade * 0.65, 5, [0.98, 0.2]);
                        } else {
                            let a = (q(4) * 2.0 - 1.0) * 0.9;
                            // Rational unit-circle parametrisation: deterministic rotation without trig.
                            let d = 1.0 + a * a;
                            emit(
                                [x, y],
                                [9.0, 18.0],
                                COLORS[(i as usize + r.seed as usize % 6) % 6],
                                fade,
                                5,
                                [(1.0 - a * a) / d, 2.0 * a / d],
                            );
                        }
                    }
                }
                ReactionKind::Fireworks => {
                    for i in 0..64 {
                        let q = |c| random(r.seed, i, c);
                        let burst = i / 16;
                        let dt = t - burst as f32 * 0.16;
                        if dt < 0.0 {
                            continue;
                        }
                        let a = q(0) * 2.0 - 1.0;
                        let d = 1.0 + a * a;
                        let dx = (1.0 - a * a) / d * if i % 2 == 0 { 1.0 } else { -1.0 };
                        let dy = 2.0 * a / d;
                        let speed = 150.0 + 220.0 * q(1);
                        let travel = speed * dt / (1.0 + 0.7 * dt);
                        let center =
                            [ax + (burst as f32 - 1.5) * 180.0, ay.min(660.0) - 220.0 - (burst % 2) as f32 * 150.0];
                        emit(
                            [center[0] + dx * travel, center[1] + dy * travel + 65.0 * dt * dt],
                            [7.0, 15.0],
                            COLORS[burst as usize % 6],
                            fade * smooth((2.1 - dt) / 0.8),
                            6,
                            [dy, -dx],
                        );
                    }
                }
            }
        }
        self.active = count > 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_inputs_do_not_reach_geometry_or_gpu() {
        let r = Reaction { kind: ReactionKind::Hearts, anchor_px: [960.0, 500.0], age_s: 1.0, seed: 0 };
        assert!(Reactions::validate(&[r; 3]).is_err());
        assert!(Reactions::validate(&[Reaction { age_s: f32::NAN, ..r }]).is_err());
        assert!(Reactions::validate(&[Reaction { anchor_px: [f32::INFINITY, 0.0], ..r }]).is_err());
        assert!(Reactions::validate(&[r; 2]).is_ok());
    }

    #[test]
    fn malformed_or_missing_atlas_is_unavailable() {
        assert!(read_atlas(Path::new("/nonexistent-clearvideo-reactions.atlas")).is_err());
        assert!(atlas_pixels(b"CVRA").is_err());
        let mut data = vec![0; ATLAS_HEADER + ATLAS_TABLE + ATLAS_PIXELS];
        data[..4].copy_from_slice(b"CVRA");
        for (i, n) in [1, 1, 512, 128, 4].into_iter().enumerate() {
            put(&mut data, i + 1, n);
        }
        assert!(atlas_pixels(&data).unwrap_err().to_string().contains("checksum"));
    }
}
