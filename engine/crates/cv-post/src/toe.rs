//! `ShadowToe` (chains.ShadowToe's image part) and `LumaPercentile` (its black-point measurement).
//!
//! The chain applies the toe inside `Sharpen`'s pass; `ShadowToe` is its pass of its own, the stage the golden tests
//! check.

use crate::{check_size, groups, shaders};
use anyhow::{Context, Result};
use cv_gpu::{Bind, Fmt, Gpu, Hist, Image, Pipeline, Res, push_u32, spirv_words};

/// chains.ShadowToe defaults.
pub const TOE_BLACK: f64 = 0.03;
pub const TOE_PIVOT: f64 = 0.4;

/// Pulls the black point `b` down to `TOE_BLACK` with a toe on luma that is identity above `TOE_PIVOT`; RGB is
/// scaled by f(y)/y and clipped. Identity (no clip) when `b <= TOE_BLACK`. Shaders: toe.glsl.
pub struct ShadowToe {
    pipe: Pipeline,
    out: Image,
    w: u32,
    h: u32,
}

impl ShadowToe {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<ShadowToe> {
        Ok(ShadowToe {
            pipe: gpu.pipeline(&spirv_words(shaders::TOE), &[Bind::StorageImage, Bind::StorageImage], 16)?,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            w,
            h,
        })
    }

    /// Whether the toe changes the image for this `b` (`PostState::toe_step`); the shaders skip it otherwise.
    pub fn active(b: f32) -> bool {
        b as f64 > TOE_BLACK
    }

    /// Apply the toe for the black point `b` (`min(bp, 0.6 pivot)`) to `input`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, b: f32) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        let [b, b_eff] = toe_push(b);
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out)],
            push_u32(&[self.w, self.h, b, b_eff]),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
        cmd.submit_wait()?;
        Ok(&self.out)
    }
}

/// The toe's push constants for the black point `b` (toe.glsl): `b` and `b_eff = (b - black) / (1 - b / pivot)^2`,
/// in double precision.
pub(crate) fn toe_push(b: f32) -> [u32; 2] {
    let bd = b as f64;
    let b_eff = ((bd - TOE_BLACK) / (1.0 - bd / TOE_PIVOT).powi(2)) as f32;
    [b.to_bits(), b_eff.to_bits()]
}

/// The 0.5th percentile of `x @ LUMA` over `x[::8, ::8]` (with `linear`, of `to_lin(x) @ LUMA`, the anchor's p95),
/// from a GPU histogram: the stage the golden tests check. The chain counts these histograms in the passes that
/// write or read the image (`FaceTone::toe_percentile`, `SvdlutStats`).
pub struct LumaPercentile {
    pipe: Pipeline,
    hist: Hist,
    w: u32,
    h: u32,
    linear: bool,
}

impl LumaPercentile {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<LumaPercentile> {
        Self::create(gpu, w, h, false)
    }

    pub fn linear(gpu: &Gpu, w: u32, h: u32) -> Result<LumaPercentile> {
        Self::create(gpu, w, h, true)
    }

    fn create(gpu: &Gpu, w: u32, h: u32, linear: bool) -> Result<LumaPercentile> {
        Ok(LumaPercentile {
            pipe: gpu.pipeline(&spirv_words(shaders::LUMA_PCT), &[Bind::StorageImage, Bind::StorageBuffer], 12)?,
            hist: Hist::new(gpu)?,
            w,
            h,
            linear,
        })
    }

    /// The 0.5th luma percentile of `input` (the fused anchor/FaceTone/saturation output, with or without a face).
    pub fn run(&mut self, gpu: &Gpu, input: &Image) -> Result<f32> {
        self.run_quantile(gpu, input, 0.005)
    }

    pub fn run_quantile(&mut self, gpu: &Gpu, input: &Image, q: f64) -> Result<f32> {
        check_size(input, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Buffer(self.hist.buffer())],
            push_u32(&[self.w, self.h, self.linear as u32]),
            [groups(self.w.div_ceil(8), 16), groups(self.h.div_ceil(8), 16), 1],
        );
        cmd.submit_wait()?;
        self.hist.take_quantile(q).context("empty luma histogram")
    }
}
