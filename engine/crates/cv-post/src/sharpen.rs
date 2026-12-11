//! `Sharpen`: chains.AdaptiveSharpen with the pre-chain noise level, with ShadowToe fused in front of it
//! (shaders/sharpen.glsl): the chain's last pass, which also packs the frame for output. While a background mode is
//! on, its background variants composite the frame over the `Compositor`'s blur or picture.

use crate::compositor::{Backdrop, COMPOSITE_WORDS, Composite};
use crate::opencv::{gaussian_kernel, gaussian_ksize};
use crate::reactions::{Reaction, Reactions};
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

struct ReactionOutputs {
    stage: Reactions,
    outputs: [Outputs; 3],
}

/// ShadowToe for the black point `b` (`ShadowToe::active`), then an unsharp mask on the YCrCb luma whose noise floor
/// is `max(1.5 sigma, 1e-3)`, sigma the pre-chain's sigma_med; written as the Rgba16f `output` or packed into an
/// output converter's buffer (`PackOut`).
pub struct Sharpen {
    plain: Outputs,
    /// The background variants: composited over the blur, over the picture.
    blur: Outputs,
    picture: Outputs,
    reactions: std::result::Result<ReactionOutputs, String>,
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
        let pipe = |spirv: &[u8], out: Bind, composite: bool, reactions: bool| {
            let mut binds = [Bind::StorageBuffer; 6];
            binds[0] = Bind::StorageImage;
            binds[1] = out;
            let n = if composite {
                binds[2..4].fill(Bind::StorageImage);
                4
            } else {
                2
            };
            let words = PUSH_WORDS + if composite { COMPOSITE_WORDS } else { 0 };
            gpu.pipeline(&spirv_words(spirv), &binds[..n + if reactions { 2 } else { 0 }], 4 * words as u32)
        };
        let outputs = |[image, yuyv, rgb8]: [&[u8]; 3], composite: bool, reactions: bool| -> Result<Outputs> {
            Ok(Outputs {
                image: pipe(image, Bind::StorageImage, composite, reactions)?,
                yuyv: pipe(yuyv, Bind::StorageBuffer, composite, reactions)?,
                rgb8: pipe(rgb8, Bind::StorageBuffer, composite, reactions)?,
            })
        };
        use shaders::{SHARPEN, SHARPEN_BLUR, SHARPEN_BLUR_RGB8, SHARPEN_BLUR_YUYV, SHARPEN_RGB8, SHARPEN_YUYV};
        use shaders::{SHARPEN_IMAGE, SHARPEN_IMAGE_RGB8, SHARPEN_IMAGE_YUYV};
        let reactions = (|| -> Result<ReactionOutputs> {
            let stage = Reactions::new(gpu)?;
            use shaders::{REACTIONS, REACTIONS_RGB8, REACTIONS_YUYV};
            use shaders::{REACTIONS_BLUR, REACTIONS_BLUR_RGB8, REACTIONS_BLUR_YUYV};
            use shaders::{REACTIONS_IMAGE, REACTIONS_IMAGE_RGB8, REACTIONS_IMAGE_YUYV};
            Ok(ReactionOutputs {
                stage,
                outputs: [
                    outputs([REACTIONS, REACTIONS_YUYV, REACTIONS_RGB8], false, true)?,
                    outputs([REACTIONS_BLUR, REACTIONS_BLUR_YUYV, REACTIONS_BLUR_RGB8], true, true)?,
                    outputs([REACTIONS_IMAGE, REACTIONS_IMAGE_YUYV, REACTIONS_IMAGE_RGB8], true, true)?,
                ],
            })
        })()
        .map_err(|e| format!("{e:#}"));
        Ok(Sharpen {
            plain: outputs([SHARPEN, SHARPEN_YUYV, SHARPEN_RGB8], false, false)?,
            blur: outputs([SHARPEN_BLUR, SHARPEN_BLUR_YUYV, SHARPEN_BLUR_RGB8], true, false)?,
            picture: outputs([SHARPEN_IMAGE, SHARPEN_IMAGE_YUYV, SHARPEN_IMAGE_RGB8], true, false)?,
            reactions,
            taps,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            amount: LookParams::default().sharpen_amount,
            w,
            h,
        })
    }

    /// Atlas/pipeline availability; optional reactions never prevent opening the ordinary post-chain.
    pub fn reactions_available(&self) -> std::result::Result<(), &str> {
        self.reactions.as_ref().map(|_| ()).map_err(String::as_str)
    }

    /// The complete active set for the next frame. This setter and all subsequent runs allocate nothing.
    /// Invalid input leaves the current set intact. Empty input always succeeds, even without an atlas.
    pub fn set_reactions(&mut self, effects: &[Reaction]) -> Result<()> {
        Reactions::validate(effects)?;
        match &mut self.reactions {
            Ok(r) => r.stage.set(effects),
            Err(reason) if !effects.is_empty() => anyhow::bail!("reactions unavailable: {reason}"),
            Err(_) => (),
        }
        Ok(())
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
        let reaction = self.reactions.as_ref().ok().filter(|r| r.stage.active);
        let mode = match composite.map(|c| &c.backdrop) {
            None => 0,
            Some(Backdrop::Blurred(_)) => 1,
            Some(Backdrop::Picture(_)) => 2,
        };
        let kind = match reaction {
            Some(r) => &r.outputs[mode],
            None => [&self.plain, &self.blur, &self.picture][mode],
        };
        let (pipe, dst) = match out {
            None => (&kind.image, Res::Image(&self.out)),
            Some(o @ PackOut::Yuyv(_)) => (&kind.yuyv, Res::Buffer(o.buffer())),
            Some(o @ PackOut::Rgb8(_)) => (&kind.rgb8, Res::Buffer(o.buffer())),
        };
        let groups = [self.w.div_ceil(TILE), self.h.div_ceil(TILE), 1];
        match (composite, reaction) {
            (None, None) => cmd.dispatch(pipe, &[Res::Image(input), dst], push_u32(&push[..PUSH_WORDS]), groups),
            (None, Some(r)) => {
                let res = [Res::Image(input), dst, Res::Buffer(&r.stage.frame), Res::Buffer(&r.stage.atlas)];
                cmd.dispatch(pipe, &res, push_u32(&push[..PUSH_WORDS]), groups);
            }
            (Some(c), r) => {
                push[PUSH_WORDS..].copy_from_slice(&c.push);
                let (Backdrop::Blurred(backdrop) | Backdrop::Picture(backdrop)) = c.backdrop;
                match r {
                    None => cmd.dispatch(
                        pipe,
                        &[Res::Image(input), dst, Res::Image(c.coef), Res::Image(backdrop)],
                        push_u32(&push),
                        groups,
                    ),
                    Some(r) => cmd.dispatch(
                        pipe,
                        &[
                            Res::Image(input),
                            dst,
                            Res::Image(c.coef),
                            Res::Image(backdrop),
                            Res::Buffer(&r.stage.frame),
                            Res::Buffer(&r.stage.atlas),
                        ],
                        push_u32(&push),
                        groups,
                    ),
                }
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
