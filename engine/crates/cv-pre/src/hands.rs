//! C2 hand inputs. Caller-owned readback buffers, recorded only when the caller has a sample plan.

use crate::shaders;
use anyhow::{Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Image, Pipeline, Res, push_u32, spirv_words};

pub const PALM_INPUT_BYTES: usize = 192 * 192 * 3;
pub const HAND_INPUT_BYTES: usize = 224 * 224 * 3;
/// Row-major Q16 inverse affine mapping crop edge coordinates to source edge coordinates.
pub type HandCoeffs = [[i32; 3]; 2];

/// Centred square letterbox, with black out-of-frame taps.
pub fn palm_coeffs(width: u32, height: u32) -> HandCoeffs {
    let s = f64::from(width.max(height)) / 192.0;
    let q = |v: f64| (v * 65536.0 + 0.5).floor() as i32;
    [[q(s), 0, q((f64::from(width) - 192.0 * s) / 2.0)], [0, q(s), q((f64::from(height) - 192.0 * s) / 2.0)]]
}

#[derive(Clone, Copy)]
pub struct HandCrop<'a> {
    pub coeffs: HandCoeffs,
    pub out: &'a Buffer,
}

/// Optional sampled-frame work recorded beside the other NPU inputs.
#[derive(Clone, Copy)]
pub struct HandWork<'a> {
    pub pass: &'a HandInput,
    pub palm: Option<&'a Buffer>,
    pub crops: &'a [HandCrop<'a>],
}

pub struct HandInput {
    pipe: Pipeline,
}

impl HandInput {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            pipe: gpu.pipeline(&spirv_words(shaders::HAND_INPUT), &[Bind::StorageImage, Bind::StorageBuffer], 28)?,
        })
    }

    /// Quantize the source's half-float RGB to u8 BEFORE Q8 bilinear sampling. `palm=None` and no crops records
    /// nothing. Submit the caller's command buffer before mapping the outputs. No allocation or submission here.
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        src: &'a Image,
        palm: Option<&'a Buffer>,
        crops: &[HandCrop<'a>],
    ) -> Result<()> {
        ensure!(src.format() == Fmt::Rgba16f, "HandInput needs Rgba16f");
        ensure!(src.width().max(src.height()) <= 32767, "HandInput source exceeds Q16 letterbox range");
        ensure!(crops.len() <= 2, "HandInput supports at most two old tracks");
        ensure!(palm.is_none_or(|b| b.size() >= PALM_INPUT_BYTES), "HandInput palm buffer too small");
        ensure!(crops.iter().all(|c| c.out.size() >= HAND_INPUT_BYTES), "HandInput crop buffer too small");
        if let Some(out) = palm {
            self.crop(cmd, src, out, palm_coeffs(src.width(), src.height()), 192);
        }
        for crop in crops {
            self.crop(cmd, src, crop.out, crop.coeffs, 224);
        }
        Ok(())
    }

    fn crop<'a>(&'a self, cmd: &mut Cmd<'a>, src: &'a Image, out: &'a Buffer, c: HandCoeffs, size: u32) {
        let push =
            [c[0][0] as u32, c[0][1] as u32, c[0][2] as u32, c[1][0] as u32, c[1][1] as u32, c[1][2] as u32, size];
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(src), Res::Buffer(out)],
            push_u32(&push),
            [(size * size / 4).div_ceil(64), 1, 1],
        );
    }
}
