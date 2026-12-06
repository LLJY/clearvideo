//! `ShadowToe` (chains.ShadowToe's image part) and `LumaPercentile` (its black-point measurement).

use crate::hist::Hist;
use crate::{check_size, groups, shaders};
use anyhow::{Context, Result};
use cv_gpu::{Bind, Cmd, Fmt, Gpu, Image, Pipeline, Res, push_u32, spirv_words};

/// chains.ShadowToe defaults.
pub const TOE_BLACK: f64 = 0.03;
pub const TOE_PIVOT: f64 = 0.4;

/// Pulls the black point `b` down to `TOE_BLACK` with a toe on luma that is identity above `TOE_PIVOT`; RGB is
/// scaled by f(y)/y and clipped. Identity (no clip) when `b <= TOE_BLACK`.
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

    /// Whether the toe changes the image for this `b` (`PostState::toe_step`); the chain skips it otherwise.
    pub fn active(b: f32) -> bool {
        b as f64 > TOE_BLACK
    }

    pub(crate) fn record<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, b: f32) {
        let bd = b as f64;
        let b_eff = ((bd - TOE_BLACK) / (1.0 - bd / TOE_PIVOT).powi(2)) as f32;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out)],
            push_u32(&[self.w, self.h, b.to_bits(), b_eff.to_bits()]),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
    }

    /// Apply the toe for the black point `b` (`min(bp, 0.6 pivot)`) to `input`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, b: f32) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input, b);
        cmd.submit_wait()?;
        Ok(&self.out)
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}

/// The 0.5th percentile of `x @ LUMA` over `x[::8, ::8]`, from a GPU histogram.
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

    pub(crate) fn record<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image) {
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Buffer(self.hist.buffer())],
            push_u32(&[self.w, self.h, self.linear as u32]),
            [groups(self.w.div_ceil(8), 16), groups(self.h.div_ceil(8), 16), 1],
        );
    }

    /// The percentile of the recorded histogram (after the submission completed); resets it.
    pub(crate) fn percentile(&mut self) -> Result<f32> {
        self.percentile_at(0.005)
    }

    pub(crate) fn percentile_at(&mut self, q: f64) -> Result<f32> {
        self.hist.take_quantile(q).context("empty luma histogram")
    }

    /// The 0.5th luma percentile of `input` (the fused anchor/FaceTone/saturation output, with or without a face).
    pub fn run(&mut self, gpu: &Gpu, input: &Image) -> Result<f32> {
        self.run_quantile(gpu, input, 0.005)
    }

    pub fn run_quantile(&mut self, gpu: &Gpu, input: &Image, q: f64) -> Result<f32> {
        check_size(input, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input);
        cmd.submit_wait()?;
        self.percentile_at(q)
    }
}
