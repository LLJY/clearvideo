//! `Sharpen`: chains.AdaptiveSharpen with the pre-chain noise level (shaders/sharpen.comp).

use crate::opencv::{gaussian_kernel, gaussian_ksize};
use crate::{LookParams, check_size, shaders};
use anyhow::Result;
use cv_gpu::{Bind, Cmd, Fmt, Gpu, Image, Pipeline, Res, push_u32, spirv_words};

const BLUR_SIGMA: f64 = 1.2;
/// Taps from the centre outwards; the shader's radius R = 5 (ksize 11 for sigma 1.2).
const RADIUS: usize = 5;
const TILE: u32 = 16;

/// Unsharp mask on the YCrCb luma whose noise floor is `max(1.5 sigma, 1e-3)`, sigma the pre-chain's sigma_med.
pub struct Sharpen {
    pipe: Pipeline,
    taps: [f32; RADIUS + 1],
    out: Image,
    /// Unsharp amount (push constant; `set_amount`).
    amount: f32,
    w: u32,
    h: u32,
}

impl Sharpen {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Sharpen> {
        let n = gaussian_ksize(BLUR_SIGMA);
        assert_eq!(n, 2 * RADIUS + 1, "the shader's blur radius does not match sigma {BLUR_SIGMA}");
        let mut taps = [0.0; RADIUS + 1];
        gaussian_kernel(n, BLUR_SIGMA, |i, v| {
            if i >= RADIUS {
                taps[i - RADIUS] = v;
            }
        });
        Ok(Sharpen {
            pipe: gpu.pipeline(
                &spirv_words(shaders::SHARPEN),
                &[Bind::StorageImage, Bind::StorageImage],
                4 * (4 + RADIUS as u32 + 1),
            )?,
            taps,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            amount: LookParams::default().sharpen_amount,
            w,
            h,
        })
    }

    /// The unsharp amount of the following runs (the look's sharpness); takes effect at once.
    pub fn set_amount(&mut self, amount: f32) {
        self.amount = amount;
    }

    pub(crate) fn record<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, sigma: f32) {
        let thr = (1.5 * sigma as f64).max(1e-3) as f32;
        let mut push = [0u32; 4 + RADIUS + 1];
        push[..4].copy_from_slice(&[self.w, self.h, thr.to_bits(), self.amount.to_bits()]);
        for (p, k) in push[4..].iter_mut().zip(self.taps) {
            *p = k.to_bits();
        }
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out)],
            push_u32(&push),
            [self.w.div_ceil(TILE), self.h.div_ceil(TILE), 1],
        );
    }

    /// Sharpen `input` (the ShadowToe output) with the noise level `sigma`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, sigma: f32) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input, sigma);
        cmd.submit_wait()?;
        Ok(&self.out)
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}
