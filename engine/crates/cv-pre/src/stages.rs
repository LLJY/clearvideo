//! The pre-chain stages. Each records its dispatches into a caller's `Cmd` from explicit inputs, outputs and
//! scalars, with no state between calls, so tests feed golden values directly. Scalars the GPU computes inside a
//! frame (the deblock threshold, sigma_med) are read by the shaders from a small storage buffer at a given word
//! index; tests put golden values there.

use crate::calib::{D_BINS, DY_BINS, HIST_BYTES, HIST_E, u_max};
use crate::shaders;
use anyhow::{Context, Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Hist, Image, Mem, Pipeline, Res, push_u32, spirv_words};

const SI: Bind = Bind::StorageImage;
const TX: Bind = Bind::SampledImage;
const SB: Bind = Bind::StorageBuffer;

fn pipe(gpu: &Gpu, spv: &[u8], binds: &[Bind], push_bytes: u32) -> Result<Pipeline> {
    gpu.pipeline(&spirv_words(spv), binds, push_bytes)
}

fn groups(n: u32, local: u32) -> u32 {
    n.div_ceil(local)
}

fn check(img: &Image, w: u32, h: u32, f: Fmt, what: &str) -> Result<()> {
    ensure!(
        img.width() == w && img.height() == h && img.format() == f,
        "{what}: {}x{} {:?}, expected {w}x{h} {f:?}",
        img.width(),
        img.height(),
        img.format()
    );
    Ok(())
}

/// Zero `dst[0..n]` (u32 words).
fn clear<'a>(clear_p: &'a Pipeline, cmd: &mut Cmd<'a>, dst: &'a Buffer, n: u32) {
    cmd.dispatch(clear_p, &[Res::Buffer(dst)], push_u32(&[n]), [groups(n, 256), 1, 1]);
}

/// `chains.deblock_luma` on the OpenCV YCrCb Y of the decoded input, then back to RGB, plus the optical-flow input
/// y8, in one pass over the input. Input: Rgba16f holding the decoder's k/255 values; threshold t =
/// `scal[t_index]`. Outputs: y (R32f, deblocked), y8 (R8u, half size: INTER_AREA of trunc(y * 255)) and, when given,
/// x (Rgba16f: the deblocked RGB). Only the first frame needs x as an image: later, `MctfClean` computes x from the
/// input and y as it reads them.
pub struct Deblock {
    pipe: Pipeline,
    pipe_x: Pipeline,
    w: u32,
    h: u32,
}

impl Deblock {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Deblock> {
        ensure!(w.is_multiple_of(8) && h.is_multiple_of(8), "Deblock needs a multiple of 8 per side, got {w}x{h}");
        Ok(Deblock {
            pipe: pipe(gpu, shaders::DEBLOCK, &[SI, SB, SI, SI], 12)?,
            pipe_x: pipe(gpu, shaders::DEBLOCK_X, &[SI, SB, SI, SI, SI], 12)?,
            w,
            h,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        scal: &'a Buffer,
        t_index: u32,
        y: &'a Image,
        x: Option<&'a Image>,
        y8: &'a Image,
    ) -> Result<()> {
        let (w, h) = (self.w, self.h);
        check(input, w, h, Fmt::Rgba16f, "Deblock input")?;
        check(y, w, h, Fmt::R32f, "Deblock y")?;
        check(y8, w / 2, h / 2, Fmt::R8u, "Deblock y8")?;
        ensure!(scal.size() >= 4 * (t_index as usize + 1), "Deblock: t index {t_index} beyond the scalar buffer");
        let push = [w, h, t_index];
        let groups = [groups(w, 32), groups(h, 32), 1];
        match x {
            Some(x) => {
                check(x, w, h, Fmt::Rgba16f, "Deblock x")?;
                let res = [Res::Image(input), Res::Buffer(scal), Res::Image(y), Res::Image(x), Res::Image(y8)];
                cmd.dispatch(&self.pipe_x, &res, push_u32(&push), groups);
            }
            None => {
                let res = [Res::Image(input), Res::Buffer(scal), Res::Image(y), Res::Image(y8)];
                cmd.dispatch(&self.pipe, &res, push_u32(&push), groups);
            }
        }
        Ok(())
    }
}

/// sigma_med = median of np.interp(Y[::16, ::16], BINS, nlf), exact (sorted on the GPU), on the decoded input's
/// YCrCb Y (`input`: the deblock sigma) or on a luma image (`luma`: the published sigma, on the deblocked y).
/// Writes `out[slot] = sigma_med` and `out[slot + 1] = max(3 sigma_med, 0.01)` (the deblock threshold).
pub struct Sigma {
    on_y: Pipeline,
    on_rgb: Pipeline,
    w: u32,
    h: u32,
}

impl Sigma {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Sigma> {
        ensure!(w.div_ceil(16) * h.div_ceil(16) <= 8192, "Sigma samples at most 8192 points, {w}x{h} has more");
        Ok(Sigma {
            on_y: pipe(gpu, shaders::SIGMA, &[SI, SB], 44)?,
            on_rgb: pipe(gpu, shaders::SIGMA_RGB, &[SI, SB], 44)?,
            w,
            h,
        })
    }

    /// On the decoded input (Rgba16f).
    pub fn input<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        nlf: &[f32; 8],
        out: &'a Buffer,
        slot: u32,
    ) -> Result<()> {
        check(input, self.w, self.h, Fmt::Rgba16f, "Sigma input")?;
        self.record(cmd, &self.on_rgb, input, nlf, out, slot)
    }

    /// On a luma image (R32f).
    pub fn luma<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        y: &'a Image,
        nlf: &[f32; 8],
        out: &'a Buffer,
        slot: u32,
    ) -> Result<()> {
        check(y, self.w, self.h, Fmt::R32f, "Sigma y")?;
        self.record(cmd, &self.on_y, y, nlf, out, slot)
    }

    fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        pipe: &'a Pipeline,
        img: &'a Image,
        nlf: &[f32; 8],
        out: &'a Buffer,
        slot: u32,
    ) -> Result<()> {
        ensure!(out.size() >= 4 * (slot as usize + 2), "Sigma: slot {slot} beyond the output buffer");
        let mut push = [0u32; 11];
        for (p, v) in push.iter_mut().zip(nlf) {
            *p = v.to_bits();
        }
        push[8..].copy_from_slice(&[self.w, self.h, slot]);
        cmd.dispatch(pipe, &[Res::Image(img), Res::Buffer(out)], push_u32(&push), [1, 1, 1]);
        Ok(())
    }
}

/// Pyramid levels of the flow, by halving from the y8 size (960x540 for 1080p): level 0 is y8 itself.
const FLOW_LEVELS: usize = 6;
/// The finest level the patch search runs on; the result is bilinearly upsampled from there.
const FLOW_FINEST: usize = 1;
const FLOW_PATCH: u32 = 8;
const FLOW_STRIDE: u32 = 4;
const FLOW_ITERS: u32 = 8;
/// Tikhonov term on the 8x8 patch Hessian (DN^2): a patch needs gradients of about 1 DN/px to move off its start.
const FLOW_LAMBDA: f32 = 64.0;

struct Level {
    w: u32,
    h: u32,
    nx: u32,
    ny: u32,
}

/// One frame's flow pyramid above y8 (levels 1.., R16f), built by `Flow::pyramid`. Kept for the next frame, whose
/// previous frame it is, as the caller keeps that frame's y8.
pub struct FlowPyramid {
    levels: Vec<Image>,
}

/// Coarse-to-fine optical flow, current -> previous, on half-resolution u8 luma: at each pyramid level a patch
/// inverse search (8x8 mean-normalized patches, stride 4, Gauss-Newton started from the better of zero and the
/// coarser level), then densification by photometric-error-weighted patch votes. Like DIS-medium, the finest
/// searched level is the half of y8 (480x270 for 1080p): the output is the dense flow there (Rg32f,
/// `Flow::output_size`), in that level's pixels; `FlowWarp` upsamples it bilinearly to full resolution. The sample
/// position in the previous frame is p + flow.
pub struct Flow {
    pyr: Pipeline,
    patch: Pipeline,
    densify: Pipeline,
    levels: Vec<Level>,
    /// Dense flow of the searched levels above the finest, `dense[l - FLOW_FINEST - 1]`.
    dense: Vec<Image>,
    patches: Buffer,
    w: u32,
    h: u32,
}

impl Flow {
    /// `w` x `h`: the full-resolution size (y8 is half of it).
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Flow> {
        let mut levels = Vec::with_capacity(FLOW_LEVELS);
        let mut dense = Vec::with_capacity(FLOW_LEVELS - FLOW_FINEST - 1);
        let (mut lw, mut lh) = (w / 2, h / 2);
        for l in 0..FLOW_LEVELS {
            ensure!(lw >= FLOW_PATCH && lh >= FLOW_PATCH, "Flow: {w}x{h} is too small for {FLOW_LEVELS} levels");
            let n = |s: u32| (s - FLOW_PATCH).div_ceil(FLOW_STRIDE) + 1;
            levels.push(Level { w: lw, h: lh, nx: n(lw), ny: n(lh) });
            if l > FLOW_FINEST {
                dense.push(gpu.image(lw, lh, Fmt::Rg32f)?);
            }
            lw /= 2;
            lh /= 2;
        }
        let max_patches = levels[FLOW_FINEST..].iter().map(|l| l.nx * l.ny).max().unwrap_or(1) as usize;
        Ok(Flow {
            pyr: pipe(gpu, shaders::FLOW_PYR, &[TX, SI], 8)?,
            patch: pipe(gpu, shaders::FLOW_PATCH, &[TX, TX, SI, SB], 24)?,
            densify: pipe(gpu, shaders::FLOW_DENSIFY, &[TX, TX, SB, SI], 16)?,
            patches: gpu.buffer(max_patches * 8, Mem::Device)?,
            levels,
            dense,
            w,
            h,
        })
    }

    /// The size of the flow output for a `w` x `h` frame.
    pub fn output_size(w: u32, h: u32) -> (u32, u32) {
        ((w / 2) >> FLOW_FINEST, (h / 2) >> FLOW_FINEST)
    }

    /// Storage for one frame's pyramid.
    pub fn new_pyramid(&self, gpu: &Gpu) -> Result<FlowPyramid> {
        let levels = self.levels[1..].iter().map(|lv| gpu.image(lv.w, lv.h, Fmt::R16f)).collect::<Result<_>>()?;
        Ok(FlowPyramid { levels })
    }

    /// Build `y8`'s pyramid into `pyr`.
    pub fn pyramid<'a>(&'a self, cmd: &mut Cmd<'a>, y8: &'a Image, pyr: &'a FlowPyramid) -> Result<()> {
        check(y8, self.w / 2, self.h / 2, Fmt::R8u, "Flow y8")?;
        for l in 1..FLOW_LEVELS {
            let lv = &self.levels[l];
            let src = if l == 1 { y8 } else { &pyr.levels[l - 2] };
            cmd.dispatch(
                &self.pyr,
                &[Res::Image(src), Res::Image(&pyr.levels[l - 1])],
                push_u32(&[lv.w, lv.h]),
                [groups(lv.w, 16), groups(lv.h, 16), 1],
            );
        }
        Ok(())
    }

    /// The flow from `y8` to `prev_y8`, with their pyramids (`pyramid`, recorded before).
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        y8: &'a Image,
        pyr: &'a FlowPyramid,
        prev_y8: &'a Image,
        prev_pyr: &'a FlowPyramid,
        flow: &'a Image,
    ) -> Result<()> {
        let (w, h) = (self.w, self.h);
        let (fw, fh) = Flow::output_size(w, h);
        check(y8, w / 2, h / 2, Fmt::R8u, "Flow y8")?;
        check(prev_y8, w / 2, h / 2, Fmt::R8u, "Flow prev_y8")?;
        check(flow, fw, fh, Fmt::Rg32f, "Flow output")?;
        let cur = |l: usize| if l == 0 { y8 } else { &pyr.levels[l - 1] };
        let prev = |l: usize| if l == 0 { prev_y8 } else { &prev_pyr.levels[l - 1] };
        let dense = |l: usize| if l == FLOW_FINEST { flow } else { &self.dense[l - FLOW_FINEST - 1] };
        for l in (FLOW_FINEST..FLOW_LEVELS).rev() {
            let lv = &self.levels[l];
            let top = l + 1 == FLOW_LEVELS;
            let coarse = if top { dense(l) } else { dense(l + 1) };
            cmd.dispatch(
                &self.patch,
                &[Res::Image(cur(l)), Res::Image(prev(l)), Res::Image(coarse), Res::Buffer(&self.patches)],
                push_u32(&[lv.w, lv.h, lv.nx, top as u32, FLOW_ITERS, FLOW_LAMBDA.to_bits()]),
                [lv.nx, lv.ny, 1],
            );
            cmd.dispatch(
                &self.densify,
                &[Res::Image(cur(l)), Res::Image(prev(l)), Res::Buffer(&self.patches), Res::Image(dense(l))],
                push_u32(&[lv.w, lv.h, lv.nx, lv.ny]),
                [groups(lv.w, 16), groups(lv.h, 16), 1],
            );
        }
        Ok(())
    }
}

/// The flow: Rg32f, full resolution or a smaller dense flow in its own pixels (`Flow`'s output) with the same aspect.
fn check_flow(flow: &Image, w: u32, h: u32, what: &str) -> Result<()> {
    ensure!(
        flow.format() == Fmt::Rg32f && flow.width() * h == flow.height() * w && flow.width() <= w,
        "{what} flow: {}x{} {:?}, expected Rg32f with the aspect of {w}x{h}",
        flow.width(),
        flow.height(),
        flow.format()
    );
    Ok(())
}

/// Warp the history by the flow (bilinear, border replicate) and the MCTF difference statistic, in one pass:
/// warped_y (R32f, only at the calibration sample y[::2, ::2], the half-size image of `FlowWarp::warped_y_size`:
/// all `BandStats` reads), d = 7x7 Gaussian of |warped . LUMA - y| (R16f). The flow (Rg32f) is either full
/// resolution or a smaller dense flow in its own pixels (`Flow`'s output), upsampled bilinearly and scaled. The
/// warped RGB is not stored: `MctfClean` re-warps the history itself.
pub struct FlowWarp {
    pipe: Pipeline,
    w: u32,
    h: u32,
}

impl FlowWarp {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<FlowWarp> {
        Ok(FlowWarp { pipe: pipe(gpu, shaders::WARP, &[TX, TX, TX, SI, SI, SI], 8)?, w, h })
    }

    /// The size of warped_y for a `w` x `h` frame: y[::2, ::2].
    pub fn warped_y_size(w: u32, h: u32) -> (u32, u32) {
        (w.div_ceil(2), h.div_ceil(2))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        prev_out: &'a Image,
        prev_y: &'a Image,
        y: &'a Image,
        flow: &'a Image,
        warped_y: &'a Image,
        d: &'a Image,
    ) -> Result<()> {
        let (w, h) = (self.w, self.h);
        check(prev_out, w, h, Fmt::Rgba16f, "FlowWarp prev_out")?;
        check(prev_y, w, h, Fmt::R32f, "FlowWarp prev_y")?;
        check(y, w, h, Fmt::R32f, "FlowWarp y")?;
        check_flow(flow, w, h, "FlowWarp")?;
        let (sw, sh) = FlowWarp::warped_y_size(w, h);
        check(warped_y, sw, sh, Fmt::R32f, "FlowWarp warped_y")?;
        check(d, w, h, Fmt::R16f, "FlowWarp d")?;
        cmd.dispatch(
            &self.pipe,
            &[
                Res::Image(flow),
                Res::Image(prev_out),
                Res::Image(prev_y),
                Res::Image(y),
                Res::Image(warped_y),
                Res::Image(d),
            ],
            push_u32(&[w, h]),
            [groups(w, 32), groups(h, 16), 1], // TW x TH of warp.comp
        );
        Ok(())
    }
}

/// The flow significance gate's threshold (`chains.FLOW_GATE_K`: the SSD gain, in chance standard deviations, a vector
/// must reach) and the noise scale (`chains.FLOW_GATE_SCALE`: sigma of the 480x270 luma over the camera's NLF, measured
/// on the dark take). Constants of the engine, not of the look.
pub const FLOW_GATE_K: f32 = 3.0;
pub const FLOW_GATE_SCALE: f32 = 0.7;

/// The flow significance gate (`chains.AdaptiveDenoise._flow`): the optical flow follows the camera's blotchy noise on
/// still areas (DIS: 0.30 px median on a static wall in the dark), and the MCTF would drag the grain along it. A vector
/// of `Flow`'s output (480x270, in that level's pixels) is kept only where, with c and p the float 2x2 means of the
/// current and previous y8 (DN) and pw = p remapped by the flow, z = (SSD8x8(c - p) - SSD8x8(c - pw)) /
/// (0.177 * 2 sigma^2) exceeds `FLOW_GATE_K`; sigma = `FLOW_GATE_SCALE` x the NLF at the patch's level (the NLF
/// before this frame's calibration). Two passes: `record_half` (c, exact in fp32; keep it for the next frame's p) and
/// `record` (the gate, into a separate gated flow: a tile reads its neighbours' vectors).
///
/// The gated flow is what the prototype's warp samples: DIS's 960x540 flow times the keep mask expanded 480 -> 960
/// by INTER_NEAREST, upsampled bilinearly to 1080p. The engine's 480x270 field stands in for DIS's 960x540 output by
/// a bilinear 2x upsample (cv2.resize INTER_LINEAR), so the gated flow is a 960x540 image (`FlowGate::output_size`,
/// in 960-pixel units: twice the 480 values) in which every pixel whose parent 480 cell is rejected is zero, and
/// `FlowWarp` / `MctfClean` upsample it to 1080p themselves. (Masking the 480x270 field and upsampling that gives
/// the pixels at a keep / reject boundary half a vector of the kept side.)
pub struct FlowGate {
    half: Pipeline,
    gate: Pipeline,
    w: u32,
    h: u32,
}

impl FlowGate {
    /// `w` x `h`: the full-resolution size, as `Flow::new`.
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<FlowGate> {
        Ok(FlowGate {
            half: pipe(gpu, shaders::HALF_MEAN, &[TX, SI], 8)?,
            gate: pipe(gpu, shaders::FLOW_GATE, &[TX, TX, TX, SI], 44)?,
            w,
            h,
        })
    }

    /// The 2x2 mean of `y8` in DN as R32f at the flow's size (`Flow::output_size`).
    pub fn record_half<'a>(&'a self, cmd: &mut Cmd<'a>, y8: &'a Image, half: &'a Image) -> Result<()> {
        let (fw, fh) = Flow::output_size(self.w, self.h);
        check(y8, self.w / 2, self.h / 2, Fmt::R8u, "FlowGate y8")?;
        check(half, fw, fh, Fmt::R32f, "FlowGate half")?;
        cmd.dispatch(
            &self.half,
            &[Res::Image(y8), Res::Image(half)],
            push_u32(&[fw, fh]),
            [groups(fw, 16), groups(fh, 16), 1],
        );
        Ok(())
    }

    /// The size of the gated flow for a `w` x `h` frame: y8's, 960x540.
    pub fn output_size(w: u32, h: u32) -> (u32, u32) {
        (w / 2, h / 2)
    }

    /// `flow` (from `Flow`, Rg32f at its size) gated into `gated` (Rg32f at `FlowGate::output_size`); `cur`, `prev`:
    /// `record_half` of this and the previous frame; `nlf`: the calibration's per-band noise sigma before this
    /// frame's update.
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        flow: &'a Image,
        prev: &'a Image,
        cur: &'a Image,
        nlf: &[f32; 8],
        gated: &'a Image,
    ) -> Result<()> {
        let (fw, fh) = Flow::output_size(self.w, self.h);
        check(flow, fw, fh, Fmt::Rg32f, "FlowGate flow")?;
        check(prev, fw, fh, Fmt::R32f, "FlowGate prev")?;
        check(cur, fw, fh, Fmt::R32f, "FlowGate cur")?;
        let (gw, gh) = FlowGate::output_size(self.w, self.h);
        check(gated, gw, gh, Fmt::Rg32f, "FlowGate gated")?;
        let mut push = [0u32; 11];
        for (p, n) in push.iter_mut().zip(nlf) {
            *p = (n * 255.0 * FLOW_GATE_SCALE).to_bits();
        }
        push[8..].copy_from_slice(&[fw, fh, FLOW_GATE_K.to_bits()]);
        cmd.dispatch(
            &self.gate,
            &[Res::Image(flow), Res::Image(prev), Res::Image(cur), Res::Image(gated)],
            push_u32(&push),
            [groups(fw, 16), groups(fh, 16), 1], // T of flow_gate.comp
        );
        Ok(())
    }
}

/// The scene's brightness: a percentile of the deblocked luma y (R32f, sRGB [0, 1]) over y[::8, ::8], numpy's linear
/// method, from a GPU histogram (cv-gpu's `Hist`, as cv-post's percentiles). The face lift fades out with the p95.
pub struct ScenePercentile {
    pipe: Pipeline,
    hist: Hist,
    w: u32,
    h: u32,
}

impl ScenePercentile {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<ScenePercentile> {
        Ok(ScenePercentile { pipe: pipe(gpu, shaders::SCENE_PCT, &[SI, SB], 8)?, hist: Hist::new(gpu)?, w, h })
    }

    pub fn record<'a>(&'a self, cmd: &mut Cmd<'a>, y: &'a Image) -> Result<()> {
        check(y, self.w, self.h, Fmt::R32f, "ScenePercentile y")?;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(y), Res::Buffer(self.hist.buffer())],
            push_u32(&[self.w, self.h]),
            [groups(self.w.div_ceil(8), 16), groups(self.h.div_ceil(8), 16), 1],
        );
        Ok(())
    }

    /// The `q`-quantile of the recorded histogram (after the submission completed); resets it.
    pub fn percentile(&mut self, q: f64) -> Result<f32> {
        self.hist.take_quantile(q).context("empty scene histogram")
    }
}

/// The calibration statistics: on y[::2, ::2], flat pixels (Sobel of a sigma-2 Gaussian < 0.02) count per luma
/// band into histograms of dy_in = y - warped_y (`FlowWarp`'s, at that sample) and of d (layout in `calib`),
/// accumulated straight into the host-readable `out` of `HIST_BYTES`. `calib::band_results` turns them into MAD
/// sigma and median(d).
pub struct BandStats {
    blur_p: Pipeline,
    hist_p: Pipeline,
    clear_p: Pipeline,
    blur: Image,
    w: u32,
    h: u32,
}

impl BandStats {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<BandStats> {
        Ok(BandStats {
            blur_p: pipe(gpu, shaders::BS_BLUR, &[SI, SI], 8)?,
            hist_p: pipe(gpu, shaders::BS_HIST, &[SI, SI, SI, SI, SB], 24)?,
            clear_p: pipe(gpu, shaders::CLEAR, &[SB], 4)?,
            blur: gpu.image(w.div_ceil(2), h.div_ceil(2), Fmt::R32f)?,
            w,
            h,
        })
    }

    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        y: &'a Image,
        warped_y: &'a Image,
        d: &'a Image,
        out: &'a Buffer,
    ) -> Result<()> {
        let (w, h) = (self.w, self.h);
        let (sw, sh) = FlowWarp::warped_y_size(w, h);
        check(y, w, h, Fmt::R32f, "BandStats y")?;
        check(warped_y, sw, sh, Fmt::R32f, "BandStats warped_y")?;
        check(d, w, h, Fmt::R16f, "BandStats d")?;
        ensure!(out.size() >= HIST_BYTES, "BandStats: output buffer below {HIST_BYTES} bytes");
        clear(&self.clear_p, cmd, out, (HIST_BYTES / 4) as u32);
        cmd.dispatch(
            &self.blur_p,
            &[Res::Image(y), Res::Image(&self.blur)],
            push_u32(&[sw, sh]),
            [groups(sw, 16), groups(sh, 16), 1],
        );
        let um = u_max() as f32;
        cmd.dispatch(
            &self.hist_p,
            &[Res::Image(&self.blur), Res::Image(y), Res::Image(warped_y), Res::Image(d), Res::Buffer(out)],
            push_u32(&[sw, sh, DY_BINS as u32, D_BINS as u32, (HIST_E as f32).to_bits(), um.to_bits()]),
            [groups(sw, 16), groups(sh, 16), 1],
        );
        Ok(())
    }
}

/// The look's noise reduction (`bench/chains.py` `denoise_params`), the three numbers of the MCTF and the luma clean
/// that move with it. `Default` is the shipped look, the engine's output before the `denoise` step existed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseParams {
    /// The MCTF history cap: w = a_max exp(-(d / (4 scale))^2).
    pub a_max: f32,
    /// The luma self-guided filter's eps = (eps_k sigma)^2.
    pub eps_k: f32,
    /// The luma blend's base: beta = min(1, blend + 0.4 (1 - w / a_max)).
    pub blend: f32,
}

impl Default for DenoiseParams {
    fn default() -> DenoiseParams {
        DenoiseParams { a_max: 0.85, eps_k: 3.0, blend: 0.45 }
    }
}

/// The motion-compensated temporal blend and the guided-filter clean, in three passes:
///   1. MCTF, per pixel: x = the deblocked RGB from the decoded `input` and the deblocked `y` (what `Deblock` stores
///      as x), warped = the history `prev_out` remapped by the flow (as `FlowWarp`),
///      w = a_max exp(-(d / (4 interp(y, BINS, rej)))^2), blend = x + w (warped - x) → `blend` (Rgba16f: the
///      history, with w in its alpha)
///   2. the chroma guided-filter coefficients of the blend (r 8, eps (6 sigma)^2, sigma = `scal[sigma_index]`)
///   3. the clean: chroma guided by Y with those coefficients, luma self-guided (r 2, eps (k sigma)^2) blended by
///      min(1, b + 0.4 (1 - w / a_max)) → dst (Rgba16f)
///
/// a_max, k and b are the look's `DenoiseParams` (push constants, 0.85, 3 and 0.45 by default). Timestamps labelled
/// `mctf` and `guided_ab` mark the ends of the first two passes.
pub struct MctfClean {
    mctf: Pipeline,
    ab: Pipeline,
    out: Pipeline,
    ab_c: Image,
    w: u32,
    h: u32,
}

impl MctfClean {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<MctfClean> {
        ensure!(w > 8 && h > 8, "MctfClean needs more than 8 pixels per side");
        Ok(MctfClean {
            mctf: pipe(gpu, shaders::MCTF, &[SI, SI, TX, TX, SI, SI], 44)?,
            ab: pipe(gpu, shaders::GUIDED_AB, &[SI, SB, SI], 12)?,
            out: pipe(gpu, shaders::GUIDED_OUT, &[SI, SI, SB, SI], 24)?,
            ab_c: gpu.image(w, h, Fmt::Rgba16f)?,
            w,
            h,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        y: &'a Image,
        prev_out: &'a Image,
        flow: &'a Image,
        d: &'a Image,
        rej: &[f32; 8],
        look: &DenoiseParams,
        scal: &'a Buffer,
        sigma_index: u32,
        blend: &'a Image,
        dst: &'a Image,
    ) -> Result<()> {
        let (w, h) = (self.w, self.h);
        check(input, w, h, Fmt::Rgba16f, "MctfClean input")?;
        check(y, w, h, Fmt::R32f, "MctfClean y")?;
        check(prev_out, w, h, Fmt::Rgba16f, "MctfClean prev_out")?;
        check_flow(flow, w, h, "MctfClean")?;
        check(d, w, h, Fmt::R16f, "MctfClean d")?;
        check(blend, w, h, Fmt::Rgba16f, "MctfClean blend")?;
        check(dst, w, h, Fmt::Rgba16f, "MctfClean output")?;
        ensure!(
            scal.size() >= 4 * (sigma_index as usize + 1),
            "MctfClean: sigma index {sigma_index} beyond the buffer"
        );
        let mut push = [0u32; 11];
        for (p, v) in push.iter_mut().zip(rej) {
            *p = v.to_bits();
        }
        push[8..].copy_from_slice(&[w, h, look.a_max.to_bits()]);
        cmd.dispatch(
            &self.mctf,
            &[
                Res::Image(input),
                Res::Image(y),
                Res::Image(prev_out),
                Res::Image(flow),
                Res::Image(d),
                Res::Image(blend),
            ],
            push_u32(&push),
            [groups(w, 16), groups(h, 16), 1],
        );
        cmd.timestamp("mctf");
        cmd.dispatch(
            &self.ab,
            &[Res::Image(blend), Res::Buffer(scal), Res::Image(&self.ab_c)],
            push_u32(&[w, h, sigma_index]),
            [groups(w, 32), groups(h, 16), 1], // TW x TH of guided_ab.comp
        );
        cmd.timestamp("guided_ab");
        cmd.dispatch(
            &self.out,
            &[Res::Image(blend), Res::Image(&self.ab_c), Res::Buffer(scal), Res::Image(dst)],
            push_u32(&[w, h, sigma_index, look.eps_k.to_bits(), look.blend.to_bits(), look.a_max.to_bits()]),
            [groups(w, 32), groups(h, 16), 1], // TW x TH of guided_out.comp
        );
        Ok(())
    }
}

/// Bytes of the backbone input: 224 x 224 x 3, u8 HWC.
pub const RGB224_BYTES: usize = 224 * 224 * 3;

/// The SVDLUT backbone input: torch bilinear (align_corners=False, no antialias) to 224x224 of the unclipped
/// pre-chain output, clipped and rounded to u8 HWC, written straight into a host-readable buffer.
pub struct Analysis224 {
    pipe: Pipeline,
}

impl Analysis224 {
    pub fn new(gpu: &Gpu) -> Result<Analysis224> {
        Ok(Analysis224 { pipe: pipe(gpu, shaders::AN224, &[SI, SB], 8)? })
    }

    pub fn record<'a>(&'a self, cmd: &mut Cmd<'a>, src: &'a Image, out: &'a Buffer) -> Result<()> {
        ensure!(src.format() == Fmt::Rgba16f, "Analysis224 needs an Rgba16f image");
        ensure!(out.size() >= RGB224_BYTES, "Analysis224: output buffer below {RGB224_BYTES} bytes");
        let n = (224 * 224 / 4) as u32;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(src), Res::Buffer(out)],
            push_u32(&[src.width(), src.height()]),
            [groups(n, 64), 1, 1],
        );
        Ok(())
    }
}

/// The person-segmentation input size: the whole frame stretched to 512 x 320.
pub const SEG_W: u32 = 512;
pub const SEG_H: u32 = 320;
/// Bytes of the segmentation input: SEG_W x SEG_H pixels R, G, B, X (u8), rows of SEG_W * 4 bytes.
pub const SEG_INPUT_BYTES: usize = (SEG_W * SEG_H * 4) as usize;
/// Most source pixels one output pixel covers along an axis (a 3.75 or 3.375 px cell touches at most 5).
const SEG_TAPS: usize = 5;
/// Words per tap entry of `seg_input.comp`: the first source index and the count, then the weights.
const SEG_STRIDE: usize = 1 + SEG_TAPS;

/// OpenCV's `computeResizeAreaTab` for one axis, `ssize` -> `dsize` at cv::resize's scale `1 / (dsize / ssize)`, in
/// f64 as OpenCV computes it: per output index, its first source index and the float32 weights of its consecutive
/// taps (a fractional head, whole pixels, a fractional tail).
fn area_taps(ssize: u32, dsize: u32) -> Result<Vec<(u32, Vec<f32>)>> {
    let scale = 1.0 / (f64::from(dsize) / f64::from(ssize));
    let last = i64::from(ssize) - 1;
    (0..dsize)
        .map(|d| {
            let fs1 = f64::from(d) * scale;
            let fs2 = fs1 + scale;
            let cell = scale.min(f64::from(ssize) - fs1);
            let s2 = (fs2.floor() as i64).min(last);
            let s1 = (fs1.ceil() as i64).min(s2);
            let mut first = s1;
            let mut weights = Vec::with_capacity(SEG_TAPS);
            if s1 as f64 - fs1 > 1e-3 {
                first = s1 - 1;
                weights.push(((s1 as f64 - fs1) / cell) as f32);
            }
            weights.extend((s1..s2).map(|_| (1.0 / cell) as f32));
            if fs2 - s2 as f64 > 1e-3 {
                weights.push(((fs2 - s2 as f64).min(1.0).min(cell) / cell) as f32);
            }
            ensure!(weights.len() <= SEG_TAPS, "{ssize} -> {dsize}: {} taps for output {d}", weights.len());
            Ok((first as u32, weights))
        })
        .collect()
}

/// The person-segmentation input from the unclipped pre-chain output (1920x1080 Rgba16f): OpenCV INTER_AREA to
/// 512x320 (`cv2.resize`, area average with fractional edge weights) of its u8 values `trunc(clip(v, 0, 1) * 255 +
/// 0.5)`, byte-identical to cv2 on the same u8 image, as RGBX (X = 255) rows of 2048 bytes straight into a
/// host-readable buffer (the shim's `cvv_seg` input at its tightest pitch).
pub struct SegInput {
    pipe: Pipeline,
    /// `seg_input.comp`'s tap table (the 512 output columns, then the 320 output rows).
    taps: Buffer,
    w: u32,
    h: u32,
}

impl SegInput {
    /// For a `w` x `h` source.
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<SegInput> {
        ensure!(w >= SEG_W && h >= SEG_H && w < 1 << 16 && h < 1 << 16, "SegInput: cannot downscale {w}x{h}");
        let entries: Vec<(u32, Vec<f32>)> = area_taps(w, SEG_W)?.into_iter().chain(area_taps(h, SEG_H)?).collect();
        let mut taps = gpu.buffer(entries.len() * SEG_STRIDE * 4, Mem::Upload)?;
        let words = taps.mapped_mut().as_chunks_mut::<4>().0;
        for (entry, (first, weights)) in words.as_chunks_mut::<SEG_STRIDE>().0.iter_mut().zip(&entries) {
            entry.fill([0; 4]);
            entry[0] = (first | ((weights.len() as u32) << 16)).to_le_bytes();
            for (word, a) in entry[1..].iter_mut().zip(weights) {
                *word = a.to_bits().to_le_bytes();
            }
        }
        Ok(SegInput { pipe: pipe(gpu, shaders::SEG_INPUT, &[SI, SB, SB], 0)?, taps, w, h })
    }

    pub fn record<'a>(&'a self, cmd: &mut Cmd<'a>, src: &'a Image, out: &'a Buffer) -> Result<()> {
        check(src, self.w, self.h, Fmt::Rgba16f, "SegInput source")?;
        ensure!(out.size() >= SEG_INPUT_BYTES, "SegInput: output buffer below {SEG_INPUT_BYTES} bytes");
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(src), Res::Buffer(&self.taps), Res::Buffer(out)],
            &[],
            [SEG_W / 16, SEG_H / 16, 1], // 16 x 16 of seg_input.comp
        );
        Ok(())
    }
}

pub const FACE_W: u32 = 640;
pub const FACE_H: u32 = 360;
/// Bytes of the face-detection input: 640 x 360 u8.
pub const FACE_BYTES: usize = (FACE_W * FACE_H) as usize;

/// The face-detection input from the decoded frame: OpenCV RGB2GRAY (u8), INTER_AREA to 640x360, stretched by
/// 255 / max(p99.5, 16) (percentile from a GPU histogram), rounded to u8, written straight into a host-readable
/// buffer. The input must be 1920x1080.
pub struct FaceLuma {
    gray_p: Pipeline,
    stretch_p: Pipeline,
    clear_p: Pipeline,
    gray: Buffer,
    hist: Buffer,
}

impl FaceLuma {
    pub fn new(gpu: &Gpu) -> Result<FaceLuma> {
        Ok(FaceLuma {
            gray_p: pipe(gpu, shaders::FACE_GRAY, &[SI, SB, SB], 8)?,
            stretch_p: pipe(gpu, shaders::FACE_STRETCH, &[SB, SB, SB], 4)?,
            clear_p: pipe(gpu, shaders::CLEAR, &[SB], 4)?,
            gray: gpu.buffer(FACE_BYTES, Mem::Device)?,
            hist: gpu.buffer(256 * 4, Mem::Device)?,
        })
    }

    pub fn record<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, out: &'a Buffer) -> Result<()> {
        check(input, 3 * FACE_W, 3 * FACE_H, Fmt::Rgba16f, "FaceLuma input")?;
        ensure!(out.size() >= FACE_BYTES, "FaceLuma: output buffer below {FACE_BYTES} bytes");
        clear(&self.clear_p, cmd, &self.hist, 256);
        cmd.dispatch(
            &self.gray_p,
            &[Res::Image(input), Res::Buffer(&self.gray), Res::Buffer(&self.hist)],
            push_u32(&[FACE_W, FACE_H]),
            [FACE_W / 16, groups(FACE_H, 16), 1],
        );
        let n = FACE_BYTES as u32;
        cmd.dispatch(
            &self.stretch_p,
            &[Res::Buffer(&self.gray), Res::Buffer(&self.hist), Res::Buffer(out)],
            push_u32(&[n]),
            [groups(n / 4, 256), 1, 1],
        );
        Ok(())
    }
}
