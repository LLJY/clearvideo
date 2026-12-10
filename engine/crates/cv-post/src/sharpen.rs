//! `Sharpen`: chains.AdaptiveSharpen with the pre-chain noise level, with ShadowToe fused in front of it
//! (shaders/sharpen.glsl): the chain's last pass, which also packs the frame for output. While a background mode is
//! on, its background variants composite the frame over the `Compositor`'s blur or picture.

use crate::compositor::{Backdrop, COMPOSITE_WORDS, Composite};
use crate::opencv::{gaussian_kernel, gaussian_ksize};
use crate::toe::toe_push;
use crate::{LookParams, check_size, shaders};
use anyhow::{Result, ensure};
use cv_gpu::{Bind, Cmd, Fmt, Gpu, Image, PackOut, Pipeline, Res, push_u32, spirv_words};

const BLUR_SIGMA: f64 = 1.2;
/// Taps from the centre outwards; the shader's radius R = 5 (ksize 11 for sigma 1.2).
const RADIUS: usize = 5;
/// The shader's tile, and the pixels one invocation writes along x.
const TILE: u32 = 32;
const RUN: u32 = 4;
/// Push constants: w, h, thr, amount, the taps, the toe's b and b_eff.
const PUSH_WORDS: usize = 4 + RADIUS + 1 + 2;

/// One kind of final pass by output: the Rgba16f image, YUYV, rgb24.
struct Outputs {
    image: Pipeline,
    yuyv: Pipeline,
    rgb8: Pipeline,
}

/// ShadowToe for the black point `b` (`ShadowToe::active`), then an unsharp mask on the YCrCb luma whose noise floor
/// is `max(1.5 sigma, 1e-3)`, sigma the pre-chain's sigma_med; written as the Rgba16f `output` or packed into an
/// output converter's buffer (`PackOut`).
pub struct Sharpen {
    plain: Outputs,
    /// The background variants: composited over the blur, over the picture.
    blur: Outputs,
    picture: Outputs,
    taps: [f32; RADIUS + 1],
    out: Image,
    /// Unsharp amount (push constant; `set_amount`).
    amount: f32,
    w: u32,
    h: u32,
}

impl Sharpen {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Sharpen> {
        ensure!(w.is_multiple_of(RUN), "Sharpen needs a width that is a multiple of {RUN}, got {w}");
        let n = gaussian_ksize(BLUR_SIGMA);
        assert_eq!(n, 2 * RADIUS + 1, "the shader's blur radius does not match sigma {BLUR_SIGMA}");
        let mut taps = [0.0; RADIUS + 1];
        gaussian_kernel(n, BLUR_SIGMA, |i, v| {
            if i >= RADIUS {
                taps[i - RADIUS] = v;
            }
        });
        let pipe = |spirv: &[u8], out: Bind, composite: bool| {
            let (binds, words) = match composite {
                false => (&[Bind::StorageImage, out][..], PUSH_WORDS),
                true => (
                    &[Bind::StorageImage, out, Bind::StorageImage, Bind::StorageImage][..],
                    PUSH_WORDS + COMPOSITE_WORDS,
                ),
            };
            gpu.pipeline(&spirv_words(spirv), binds, 4 * words as u32)
        };
        let outputs = |[image, yuyv, rgb8]: [&[u8]; 3], composite: bool| -> Result<Outputs> {
            Ok(Outputs {
                image: pipe(image, Bind::StorageImage, composite)?,
                yuyv: pipe(yuyv, Bind::StorageBuffer, composite)?,
                rgb8: pipe(rgb8, Bind::StorageBuffer, composite)?,
            })
        };
        use shaders::{SHARPEN, SHARPEN_BLUR, SHARPEN_BLUR_RGB8, SHARPEN_BLUR_YUYV, SHARPEN_RGB8, SHARPEN_YUYV};
        use shaders::{SHARPEN_IMAGE, SHARPEN_IMAGE_RGB8, SHARPEN_IMAGE_YUYV};
        Ok(Sharpen {
            plain: outputs([SHARPEN, SHARPEN_YUYV, SHARPEN_RGB8], false)?,
            blur: outputs([SHARPEN_BLUR, SHARPEN_BLUR_YUYV, SHARPEN_BLUR_RGB8], true)?,
            picture: outputs([SHARPEN_IMAGE, SHARPEN_IMAGE_YUYV, SHARPEN_IMAGE_RGB8], true)?,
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

    /// The toe for `b` and the sharpen of `input` into `out`'s buffer, or the image `output` with None; with
    /// `composite`, composited over the background. `out` must be of this size (`check_out`).
    pub(crate) fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        b: f32,
        sigma: f32,
        out: Option<&'a PackOut<'_>>,
        composite: Option<&Composite<'a>>,
    ) {
        let thr = (1.5 * sigma as f64).max(1e-3) as f32;
        let mut push = [0u32; PUSH_WORDS + COMPOSITE_WORDS];
        push[..4].copy_from_slice(&[self.w, self.h, thr.to_bits(), self.amount.to_bits()]);
        for (p, k) in push[4..].iter_mut().zip(self.taps) {
            *p = k.to_bits();
        }
        push[4 + RADIUS + 1..PUSH_WORDS].copy_from_slice(&toe_push(b));
        let kind = match composite.map(|c| &c.backdrop) {
            None => &self.plain,
            Some(Backdrop::Blurred(_)) => &self.blur,
            Some(Backdrop::Picture(_)) => &self.picture,
        };
        let (pipe, dst) = match out {
            None => (&kind.image, Res::Image(&self.out)),
            Some(o @ PackOut::Yuyv(_)) => (&kind.yuyv, Res::Buffer(o.buffer())),
            Some(o @ PackOut::Rgb8(_)) => (&kind.rgb8, Res::Buffer(o.buffer())),
        };
        let groups = [self.w.div_ceil(TILE), self.h.div_ceil(TILE), 1];
        match composite {
            None => cmd.dispatch(pipe, &[Res::Image(input), dst], push_u32(&push[..PUSH_WORDS]), groups),
            Some(c) => {
                push[PUSH_WORDS..].copy_from_slice(&c.push);
                let (Backdrop::Blurred(backdrop) | Backdrop::Picture(backdrop)) = c.backdrop;
                let res = [Res::Image(input), dst, Res::Image(c.coef), Res::Image(backdrop)];
                cmd.dispatch(pipe, &res, push_u32(&push), groups);
            }
        }
    }

    /// `out` packs frames of this size.
    pub(crate) fn check_out(&self, out: &PackOut) -> Result<()> {
        let (w, h) = out.size();
        ensure!((w, h) == (self.w, self.h), "the output converter packs {w}x{h}, expected {}x{}", self.w, self.h);
        Ok(())
    }

    /// The toe for the black point `b` (none unless `ShadowToe::active(b)`), then the sharpen with the noise level
    /// `sigma`, of `input` (the fused tone output): packed into `out` (read it with `PackOut::packed`), or with None
    /// into `output`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, b: f32, sigma: f32, out: Option<&PackOut>) -> Result<()> {
        check_size(input, self.w, self.h)?;
        if let Some(o) = out {
            self.check_out(o)?;
        }
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input, b, sigma, out, None);
        cmd.submit_wait()?;
        Ok(())
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}
