//! `FaceTone` (chains.FaceTone's image part) and `FaceStat` (its face-core median).

use crate::hist::Hist;
use crate::opencv::{fill_ellipse, gaussian_kernel, gaussian_ksize};
use crate::{LookParams, check_size, groups, put_f32, shaders};
use anyhow::{Context, Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Image, Mem, Pipeline, Res, push_u32, spirv_words};

/// The mask resolution divisor (`s = 8` in chains.FaceTone).
const S: u32 = 8;

/// The YCrCb -> RGB gains of the fused pass for chroma scale `saturation`: (1.403, 0.714) * (0.713 * s) and
/// (0.344, 1.773) * (0.564 * s), for (R from Cr, G from Cr, G from Cb, B from Cb). In float32, grouped the way the
/// driver folds the constants of the unparameterized shader: the default look reproduces its output bit for bit.
fn chroma_gains(saturation: f32) -> [f32; 4] {
    let (cr, cb) = (0.713 * saturation, 0.564 * saturation);
    [1.403 * cr, 0.714 * cr, 0.344 * cb, 1.773 * cb]
}

/// A face box `[x, y, w, h]` must be non-empty and inside the `w x h` frame.
fn check_face(face: [u32; 4], w: u32, h: u32) -> Result<()> {
    let [fx, fy, fw, fh] = face;
    ensure!(
        fw > 0 && fh > 0 && fx.checked_add(fw).is_some_and(|r| r <= w) && fy.checked_add(fh).is_some_and(|b| b <= h),
        "face box {face:?} is empty or outside the {w}x{h} frame"
    );
    Ok(())
}

/// Anchor exposure and face-only gain in linear light under a knee-0.55 shoulder, followed by chroma scaling.
pub struct FaceTone {
    pipe: Pipeline,
    blur: Pipeline,
    norm: Pipeline,
    /// The filled ellipse at 1/8 resolution (f32), rasterized on the CPU when the face box changes.
    raster: Buffer,
    /// The blur kernel taps (f32).
    kernel: Buffer,
    tmp: Buffer,
    /// The blurred, normalized mask the tone shader samples.
    mask: Buffer,
    /// The box `mask` was built for.
    mask_face: Option<[u32; 4]>,
    out: Image,
    w: u32,
    h: u32,
    mw: u32,
    mh: u32,
    max_ksize: usize,
    /// The chroma gains of the fused pass (`set_saturation`).
    chroma: [f32; 4],
    /// Linear white-balance gains (`set_warmth`).
    warmth: [f32; 3],
}

impl FaceTone {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<FaceTone> {
        let (mw, mh) = (w / S, h / S);
        ensure!(mw > 0 && mh > 0, "FaceTone needs a frame of at least {S}x{S}, got {w}x{h}");
        let n = mw as usize * mh as usize * 4;
        // The widest face (w) gives sigma = 0.35 w / 8, so ksize = round(0.35 w + 1) | 1.
        let max_ksize = gaussian_ksize(w as f64 * 0.35 / S as f64);
        Ok(FaceTone {
            pipe: gpu.pipeline(
                &spirv_words(shaders::FACETONE),
                &[Bind::StorageImage, Bind::StorageImage, Bind::StorageBuffer],
                64,
            )?,
            blur: gpu.pipeline(
                &spirv_words(shaders::FACE_MASK_BLUR),
                &[Bind::StorageBuffer, Bind::StorageBuffer, Bind::StorageBuffer],
                16,
            )?,
            norm: gpu.pipeline(&spirv_words(shaders::FACE_MASK_NORM), &[Bind::StorageBuffer], 4)?,
            raster: gpu.buffer(n, Mem::Upload)?,
            kernel: gpu.buffer(max_ksize * 4, Mem::Upload)?,
            tmp: gpu.buffer(n, Mem::Device)?,
            mask: gpu.buffer(n, Mem::Device)?,
            mask_face: None,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            w,
            h,
            mw,
            mh,
            max_ksize,
            chroma: chroma_gains(LookParams::default().saturation),
            warmth: LookParams::default().warmth,
        })
    }

    /// The chroma scale of the following passes (the look's saturation); takes effect at once.
    pub fn set_saturation(&mut self, saturation: f32) {
        self.chroma = chroma_gains(saturation);
    }

    /// The linear white-balance gains applied after the face lift (the look's warmth); take effect at once.
    pub fn set_warmth(&mut self, gains: [f32; 3]) {
        self.warmth = gains;
    }

    /// Build the mask for `face` unless it is the last one built: the ellipse ((fx + fw/2)/8, (fy + fh/2)/8),
    /// axes (int(0.9 fw)/8, int(0.9 fh)/8) rasterized as cv2.ellipse, then on the GPU the Gaussian blur
    /// (sigma = 0.35 fw / 8) and the normalization by its max. Its own small submission; returns its GPU ms (0 when
    /// the mask is reused).
    pub(crate) fn set_face(&mut self, gpu: &Gpu, face: [u32; 4]) -> Result<f32> {
        check_face(face, self.w, self.h)?;
        if self.mask_face == Some(face) {
            return Ok(0.0);
        }
        self.mask_face = None;
        let [fx, fy, fw, fh] = face.map(i64::from);
        let s = S as i64;
        let (mw, mh) = (self.mw as usize, self.mh as usize);
        let raster = self.raster.mapped_mut();
        raster.fill(0);
        fill_ellipse(
            mw as i64,
            mh as i64,
            ((fx + fw / 2) / s, (fy + fh / 2) / s),
            ((fw as f64 * 0.9) as i64 / s, (fh as f64 * 0.9) as i64 / s),
            |y, x0, x1| (x0..=x1).for_each(|x| put_f32(raster, y * mw + x, 1.0)),
        );
        let sigma = fw as f64 * 0.35 / S as f64;
        let ksize = gaussian_ksize(sigma);
        ensure!(ksize <= self.max_ksize, "face mask kernel of {ksize} taps exceeds {}", self.max_ksize);
        let k = self.kernel.mapped_mut();
        gaussian_kernel(ksize, sigma, |i, v| put_f32(k, i, v));

        let n = (mw * mh) as u32;
        let blur_groups = [groups(n, 64), 1, 1];
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        cmd.dispatch(
            &self.blur,
            &[Res::Buffer(&self.raster), Res::Buffer(&self.tmp), Res::Buffer(&self.kernel)],
            push_u32(&[self.mw, self.mh, ksize as u32, 0]),
            blur_groups,
        );
        cmd.dispatch(
            &self.blur,
            &[Res::Buffer(&self.tmp), Res::Buffer(&self.mask), Res::Buffer(&self.kernel)],
            push_u32(&[self.mw, self.mh, ksize as u32, 1]),
            blur_groups,
        );
        cmd.dispatch(&self.norm, &[Res::Buffer(&self.mask)], push_u32(&[n]), [1, 1, 1]);
        cmd.timestamp("face_mask");
        let t = cmd.submit_wait()?;
        self.mask_face = Some(face);
        Ok(t[1].1)
    }

    /// Tone `input` with the mask of the last `set_face`.
    pub(crate) fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        log_gain: f32,
        exposure: f32,
        has_face: bool,
    ) {
        let scale = |m: u32, n: u32| (m as f64 / n as f64) as f32;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out), Res::Buffer(&self.mask)],
            push_u32(&[
                self.w,
                self.h,
                self.mw,
                self.mh,
                log_gain.to_bits(),
                scale(self.mw, self.w).to_bits(),
                scale(self.mh, self.h).to_bits(),
                exposure.to_bits(),
                has_face as u32,
                self.chroma[0].to_bits(),
                self.chroma[1].to_bits(),
                self.chroma[2].to_bits(),
                self.chroma[3].to_bits(),
                self.warmth[0].to_bits(),
                self.warmth[1].to_bits(),
                self.warmth[2].to_bits(),
            ]),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
    }

    /// Tone `input` (the SVDLUT output) for the face box `face` (`[x, y, w, h]`) with `log_gain`.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        input: &Image,
        face: Option<[u32; 4]>,
        log_gain: f32,
        exposure: f32,
    ) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        if let Some(face) = face {
            self.set_face(gpu, face)?;
        }
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input, log_gain, exposure, face.is_some());
        cmd.submit_wait()?;
        Ok(&self.out)
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}

/// The median of the linear-light luma `to_lin(x) @ LUMA` over the face core, the inner 60 %
/// (`[fy + fh/5, fy + 4 fh/5) x [fx + fw/5, fx + 4 fw/5)`), from a GPU histogram.
pub struct FaceStat {
    pipe: Pipeline,
    hist: Hist,
    w: u32,
    h: u32,
}

impl FaceStat {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<FaceStat> {
        Ok(FaceStat {
            pipe: gpu.pipeline(&spirv_words(shaders::FACE_STAT), &[Bind::StorageImage, Bind::StorageBuffer], 16)?,
            hist: Hist::new(gpu)?,
            w,
            h,
        })
    }

    pub(crate) fn record<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, face: [u32; 4]) {
        let [fx, fy, fw, fh] = face;
        let (x0, x1) = ((fx + fw / 5).min(self.w), (fx + 4 * fw / 5).min(self.w));
        let (y0, y1) = ((fy + fh / 5).min(self.h), (fy + 4 * fh / 5).min(self.h));
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Buffer(self.hist.buffer())],
            push_u32(&[x0, y0, x1, y1]),
            [groups(x1.saturating_sub(x0).max(1), 16), groups(y1.saturating_sub(y0).max(1), 16), 1],
        );
    }

    /// The median of the recorded histogram (after the submission completed); resets it.
    pub(crate) fn median(&mut self) -> Result<f32> {
        self.hist.take_quantile(0.5).context("the face core is empty")
    }

    /// The face-core median of `input` (the SVDLUT output) for the face box `face` (`[x, y, w, h]`).
    pub fn run(&mut self, gpu: &Gpu, input: &Image, face: [u32; 4]) -> Result<f32> {
        check_size(input, self.w, self.h)?;
        check_face(face, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input, face);
        cmd.submit_wait()?;
        self.median()
    }
}
