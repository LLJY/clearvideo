//! `Compositor`: the background stage, bench/background.py's SPEC (its docstring is the reference; `bench/golden.py
//! --background` holds fixtures of every array named here). While a background mode is on, the post-chain's last
//! submission runs these passes before its final pass:
//! 1. **MaskState** (512x320): the person mask's state z, two R32f images used in turn. A new mask m (one of another
//!    frame than the last one taken in) is blended in, z + 0.5 (m - z) (m alone when there is no state), and the state
//!    is warped by this frame's flow, in one pass: a mask of an earlier frame is blended, then warped with the state;
//!    a mask of this very frame (`age` 0) is blended into the warped state. The CPU half decides whether there is a
//!    state at all: a mask is used for at most [`HOLD_NS`] after its frame's source time, then the whole frame is
//!    background (fail closed) until a new mask arrives; no mask in the hand-off is no state.
//! 2. **GuideLo** (480x270 R32f): the 4x4 means of the final pass's luma.
//! 3. **GuideAB** (480x270 Rg32f): the guided filter's box-averaged coefficients (A, B) of the state resampled to
//!    480x270, at the look's [`Edge`] eps and radius.
//! 4. **BlurDown, BlurH, BlurV** (480x270 Rgba32f, Blur fill only): the 4x4 means of (I w, w), w = (1 - alpha)^2
//!    (1 without a state), then a separable Gaussian of the blur step's sigma / 4.
//! 5. The final pass (`Sharpen`'s background variants): alpha = clamp(A' y + B', 0, 1) from the bilinear (A, B) and
//!    the pixel's luma, remapped by the edge, composites the sharpened frame over the blur (rgb / w) or the picture;
//!    without a state alpha is 0, all background.
//!
//! Steps 2-3 run only with a state. Off runs none of it and the final pass is the unchanged one. The images are
//! allocated on the first frame a background mode is on (its mode change) and freed when it is off; the look (blur
//! step, edge) only changes push constants.

use crate::background::{Background, Fill, MASK_H, MASK_W};
use crate::sharpen::Sharpen;
use crate::toe::toe_push;
use crate::{BLUR_STEPS, Edge, HEIGHT, WIDTH, check_size, groups, shaders};
use anyhow::{Result, ensure};
use cv_gpu::{Bind, Cmd, Fmt, Gpu, Image, Pipeline, Res, Timestamps, push_u32, spirv_words};

/// The guided filter's and the blur's resolution: 1/4 of the frame's.
pub const LO_W: u32 = WIDTH / 4;
pub const LO_H: u32 = HEIGHT / 4;
/// The newest mask is used for at most this long after its frame's source time; then the whole frame is background.
pub const HOLD_NS: u64 = 500_000_000;
/// The blur's Gaussian sigma in 1080p pixels by `blur` step -2..2 (bench/chains.py `LOOK["blur"]`).
pub const BLUR_SIGMA: [f64; 5] = [6.0, 9.0, 13.0, 19.0, 28.0];
/// The largest guided-filter box radius at 480x270 an [`Edge`] may have (guide_ab.comp's halo).
pub const EDGE_MAX_RADIUS: u32 = 4;

/// The weight of a new mask in the state's EMA.
const EMA_A: f32 = 0.5;
/// The pre-chain's flow (`Background::flow`).
const FLOW_W: u32 = 960;
const FLOW_H: u32 = 540;
/// The largest blur radius at 480x270 (blur_h.comp, blur_v.comp): ceil(3 * 28 / 4).
const BLUR_MAX_RADIUS: usize = 21;
/// Source times of this many recent frames are kept, to time a new mask by its frame: at the camera's 30 fps a mask
/// of an older frame is past `HOLD_NS` anyway.
const TIMES: usize = 16;
/// Push constant words of the final pass's background variants beyond `Sharpen`'s own: has_mask, edge lo, edge k.
pub(crate) const COMPOSITE_WORDS: usize = 3;
/// The 1080p passes' workgroup (guide_lo.comp, blur_down.comp): 32x8 pixels, whole 4x4 blocks of the frame.
const PIXEL_GROUP: (u32, u32) = (32, 8);
const _: () = assert!(WIDTH.is_multiple_of(PIXEL_GROUP.0) && HEIGHT.is_multiple_of(PIXEL_GROUP.1));

/// float32 of the quotient, as numpy's `np.float32(a / b)`.
fn ratio(a: u32, b: u32) -> f32 {
    (a as f64 / b as f64) as f32
}

/// The normalised 1-D Gaussian at 480x270 for a 1080p sigma: radius ceil(3 sigma_lo), exp(-t^2 / (2 sigma_lo^2)) / sum
/// in f64 (summed from t = -r up), stored f32 by distance from the centre (background.py `gauss_taps`).
#[derive(Clone, Copy)]
struct Taps {
    radius: u32,
    k: [f32; BLUR_MAX_RADIUS + 1],
}

impl Taps {
    fn new(sigma: f64) -> Taps {
        let s = sigma / 4.0;
        let r = (3.0 * s).ceil() as usize;
        assert!(r <= BLUR_MAX_RADIUS, "blur sigma {sigma}: radius {r} exceeds the shaders' {BLUR_MAX_RADIUS}");
        let e = |t: usize| (-0.5 * (t as f64 / s).powi(2)).exp();
        let sum = (0..=2 * r).fold(0.0, |acc, i| acc + e(i.abs_diff(r)));
        let mut k = [0.0; BLUR_MAX_RADIUS + 1];
        for (t, v) in k.iter_mut().enumerate().take(r + 1) {
            *v = (e(t) / sum) as f32;
        }
        Taps { radius: r as u32, k }
    }

    /// blur_h.comp's and blur_v.comp's push constants: the radius, then the taps.
    fn push(&self) -> [u32; BLUR_MAX_RADIUS + 2] {
        let mut p = [0; BLUR_MAX_RADIUS + 2];
        p[0] = self.radius;
        for (w, k) in p[1..].iter_mut().zip(self.k) {
            *w = k.to_bits();
        }
        p
    }
}

/// MaskState's blend of a frame (mask_state.comp `blend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Blend {
    /// No new mask: T = z.
    Keep = 0,
    /// A new mask and no state before it: m alone.
    First = 1,
    /// A new mask into the state: z + a (m - z).
    Ema = 2,
}

/// A frame's state update: the blend, and whether the new mask is of an earlier frame (`late`: blended, then warped
/// with the state) or of this one (blended into the warped state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Update {
    blend: Blend,
    late: bool,
}

/// The mask state's CPU half (SPEC 1a-b): whether z holds a mask, the source time of the newest mask in it and that
/// mask's frame, and the source times of recent frames.
#[derive(Default)]
struct Track {
    valid: bool,
    t_z: u64,
    newest: Option<u64>,
    times: [Option<(u64, u64)>; TIMES],
}

impl Track {
    /// Frame `frame` at source time `ts`, given the hand-off's mask (its frame and age; None: no mask): the state's
    /// update, None when there is no state after it (the whole frame is background).
    fn step(&mut self, frame: u64, ts: u64, mask: Option<(u64, u64)>) -> Option<Update> {
        self.times[frame as usize % TIMES] = Some((frame, ts));
        let Some((source, age)) = mask else {
            (self.valid, self.newest) = (false, None);
            return None;
        };
        let fresh = |t: u64| ts.saturating_sub(t) <= HOLD_NS;
        self.valid &= fresh(self.t_z);
        let mut blend = Blend::Keep;
        if self.newest != Some(source) {
            let known = self.times[source as usize % TIMES].filter(|&(f, t)| f == source && fresh(t));
            if let Some((_, t)) = known {
                blend = if self.valid { Blend::Ema } else { Blend::First };
                (self.valid, self.t_z, self.newest) = (true, t, Some(source));
            }
        }
        self.valid.then_some(Update { blend, late: age > 0 })
    }
}

/// The stage's images, allocated while a background mode is on.
struct Images {
    /// The state z, the newest in `z[cur]`.
    z: [Image; 2],
    cur: usize,
    guide: Image,
    coef: Image,
    /// BlurDown writes `blur[0]`, BlurH `blur[1]`, BlurV `blur[0]` again.
    blur: [Image; 2],
}

impl Images {
    fn new(gpu: &Gpu) -> Result<Images> {
        let lo = |f| gpu.image(LO_W, LO_H, f);
        let z = || gpu.image(MASK_W, MASK_H, Fmt::R32f);
        Ok(Images {
            z: [z()?, z()?],
            cur: 0,
            guide: lo(Fmt::R32f)?,
            coef: lo(Fmt::Rg32f)?,
            blur: [lo(Fmt::Rgba32f)?, lo(Fmt::Rgba32f)?],
        })
    }
}

/// What the final pass composites over.
pub(crate) enum Backdrop<'a> {
    /// BlurV's blurred (I w, w).
    Blurred(&'a Image),
    /// The picture.
    Picture(&'a Image),
}

/// The final pass's background inputs (`Sharpen::record`).
pub(crate) struct Composite<'a> {
    /// (A, B); not read without a mask state.
    pub coef: &'a Image,
    pub backdrop: Backdrop<'a>,
    /// has_mask, the edge's lo and k.
    pub push: [u32; COMPOSITE_WORDS],
}

/// GPU ms of the background passes in the last frame (0 for a pass that did not run).
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositorTimings {
    pub mask_state: f32,
    pub guide_lo: f32,
    pub guide_ab: f32,
    pub blur_down: f32,
    pub blur_h: f32,
    pub blur_v: f32,
}

impl CompositorTimings {
    pub fn total(&self) -> f32 {
        self.mask_state + self.guide_lo + self.guide_ab + self.blur_down + self.blur_h + self.blur_v
    }

    /// The passes' times from a submission's timestamps, each pass followed by its name's.
    pub(crate) fn read(t: &Timestamps) -> CompositorTimings {
        let mut c = CompositorTimings::default();
        for w in t.windows(2) {
            let pass = match w[1].0 {
                "mask_state" => &mut c.mask_state,
                "guide_lo" => &mut c.guide_lo,
                "guide_ab" => &mut c.guide_ab,
                "blur_down" => &mut c.blur_down,
                "blur_h" => &mut c.blur_h,
                "blur_v" => &mut c.blur_v,
                _ => continue,
            };
            *pass = w[1].1 - w[0].1;
        }
        c
    }
}

/// One frame's passes, from the CPU half: the MaskState update and whether it warps (None: no pass), and whether there
/// is a mask state.
#[derive(Clone, Copy)]
pub(crate) struct Plan {
    update: Option<(Update, bool)>,
    matte: bool,
}

/// The background stage at `WIDTH x HEIGHT` (see the module docs).
pub struct Compositor {
    mask_state: Pipeline,
    guide_lo: Pipeline,
    guide_ab: Pipeline,
    blur_down: Pipeline,
    blur_h: Pipeline,
    blur_v: Pipeline,
    /// By blur step + 2.
    taps: [Taps; 5],
    images: Option<Images>,
    track: Track,
    /// The last frame had a mask state.
    matte: bool,
}

impl Compositor {
    /// The pipelines; the images come with the first frame that has a background.
    pub fn new(gpu: &Gpu) -> Result<Compositor> {
        let pipe = |spirv: &[u8], images: usize, words: usize| {
            gpu.pipeline(&spirv_words(spirv), &[Bind::StorageImage; 4][..images], 4 * words as u32)
        };
        Ok(Compositor {
            mask_state: pipe(shaders::MASK_STATE, 4, 8)?,
            guide_lo: pipe(shaders::GUIDE_LO, 2, 2)?,
            guide_ab: pipe(shaders::GUIDE_AB, 3, 5)?,
            blur_down: pipe(shaders::BLUR_DOWN, 3, 3)?,
            blur_h: pipe(shaders::BLUR_H, 2, BLUR_MAX_RADIUS + 2)?,
            blur_v: pipe(shaders::BLUR_V, 2, BLUR_MAX_RADIUS + 2)?,
            taps: BLUR_SIGMA.map(Taps::new),
            images: None,
            track: Track::default(),
            matte: false,
        })
    }

    /// No mask state any more (a new stream): the next mask starts it afresh.
    pub fn reset(&mut self) {
        self.track = Track::default();
        self.matte = false;
    }

    /// The background is off: the state goes and the images are freed.
    pub fn release(&mut self) {
        self.reset();
        self.images = None;
    }

    /// The CPU half of a frame: checks the hand-off, allocates the images on the first frame with a background,
    /// updates the mask state's bookkeeping and plans the passes.
    pub(crate) fn plan(&mut self, gpu: &Gpu, bg: &Background) -> Result<Plan> {
        if let Some(m) = &bg.mask {
            let i = m.image;
            ensure!(
                (i.width(), i.height(), i.format()) == (MASK_W, MASK_H, Fmt::R8u),
                "the mask is a {}x{} {:?} image, expected R8u {MASK_W}x{MASK_H}",
                i.width(),
                i.height(),
                i.format()
            );
        }
        if let Some(f) = bg.flow {
            ensure!(
                (f.width(), f.height(), f.format()) == (FLOW_W, FLOW_H, Fmt::Rg32f),
                "the flow is a {}x{} {:?} image, expected Rg32f {FLOW_W}x{FLOW_H}",
                f.width(),
                f.height(),
                f.format()
            );
        }
        if let Fill::Image(p) = bg.fill {
            check_size(p, WIDTH, HEIGHT)?;
        }
        ensure!(BLUR_STEPS.contains(&bg.blur), "blur step {} is outside -2..2", bg.blur);
        let im = match &mut self.images {
            Some(im) => im,
            None => self.images.insert(Images::new(gpu)?),
        };
        let update = self.track.step(bg.frame, bg.ts_ns, bg.mask.map(|m| (m.frame, m.age)));
        self.matte = update.is_some();
        let warp = bg.flow.is_some();
        let update = update.filter(|u| u.blend != Blend::Keep || warp).map(|u| (u, warp));
        if update.is_some() {
            im.cur ^= 1;
        }
        Ok(Plan { update, matte: self.matte })
    }

    /// Records the background passes of `plan` (this frame's, [`Compositor::plan`]) on `input` (the final pass's
    /// input, toe `b`) and returns what the final pass composites.
    pub(crate) fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        b: f32,
        edge: &Edge,
        bg: &Background<'a>,
        plan: Plan,
    ) -> Composite<'a> {
        let im = self.images.as_ref().expect("Compositor::plan allocates the images");
        let (z, z_before) = (&im.z[im.cur], &im.z[im.cur ^ 1]);
        if let Some((update, warp)) = plan.update {
            let mask = bg.mask.expect("a mask state comes with a mask").image;
            let push = [
                update.blend as u32,
                warp as u32,
                update.late as u32,
                EMA_A.to_bits(),
                ratio(FLOW_W, MASK_W).to_bits(),
                ratio(FLOW_H, MASK_H).to_bits(),
                ratio(MASK_W, FLOW_W).to_bits(),
                ratio(MASK_H, FLOW_H).to_bits(),
            ];
            // Without the flow its binding takes coef, which the pass does not read then.
            let flow = bg.flow.unwrap_or(&im.coef);
            cmd.dispatch(
                &self.mask_state,
                &[Res::Image(z_before), Res::Image(mask), Res::Image(flow), Res::Image(z)],
                push_u32(&push),
                [groups(MASK_W, 16), groups(MASK_H, 16), 1],
            );
            cmd.timestamp("mask_state");
        }
        let pixel_groups = [WIDTH / PIXEL_GROUP.0, HEIGHT / PIXEL_GROUP.1, 1];
        let toe = toe_push(b);
        if plan.matte {
            cmd.dispatch(&self.guide_lo, &[Res::Image(input), Res::Image(&im.guide)], push_u32(&toe), pixel_groups);
            cmd.timestamp("guide_lo");
            let n = 2 * edge.radius + 1;
            let push = [
                edge.radius,
                ((1.0 / (n * n) as f64) as f32).to_bits(),
                edge.eps.to_bits(),
                ratio(MASK_W, LO_W).to_bits(),
                ratio(MASK_H, LO_H).to_bits(),
            ];
            cmd.dispatch(
                &self.guide_ab,
                &[Res::Image(&im.guide), Res::Image(z), Res::Image(&im.coef)],
                push_u32(&push),
                [groups(LO_W, 16), groups(LO_H, 16), 1],
            );
            cmd.timestamp("guide_ab");
        }
        let backdrop = match bg.fill {
            Fill::Image(picture) => Backdrop::Picture(picture),
            Fill::Blur => {
                let push = [toe[0], toe[1], plan.matte as u32];
                cmd.dispatch(
                    &self.blur_down,
                    &[Res::Image(input), Res::Image(&im.coef), Res::Image(&im.blur[0])],
                    push_u32(&push),
                    pixel_groups,
                );
                cmd.timestamp("blur_down");
                let taps = self.taps[(bg.blur + 2) as usize].push();
                cmd.dispatch(
                    &self.blur_h,
                    &[Res::Image(&im.blur[0]), Res::Image(&im.blur[1])],
                    push_u32(&taps),
                    [groups(LO_W, 64), groups(LO_H, 4), 1],
                );
                cmd.timestamp("blur_h");
                cmd.dispatch(
                    &self.blur_v,
                    &[Res::Image(&im.blur[1]), Res::Image(&im.blur[0])],
                    push_u32(&taps),
                    [groups(LO_W, 16), groups(LO_H, 32), 1],
                );
                cmd.timestamp("blur_v");
                Backdrop::Blurred(&im.blur[0])
            }
        };
        Composite { coef: &im.coef, backdrop, push: [plan.matte as u32, edge.lo.to_bits(), edge.k.to_bits()] }
    }

    /// The stage on its own, as `PostChain` runs it in its last submission: the background passes for `bg` on `input`
    /// (the final pass's input: MafTone's output, toe `b`), then `sharpen`'s final pass (noise level `sigma`)
    /// composited into its output image. The golden tests check the stage this way.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        gpu: &Gpu,
        sharpen: &Sharpen,
        input: &Image,
        b: f32,
        sigma: f32,
        edge: &Edge,
        bg: &Background,
    ) -> Result<CompositorTimings> {
        check_size(input, WIDTH, HEIGHT)?;
        let plan = self.plan(gpu, bg)?;
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        let composite = self.record(&mut cmd, input, b, edge, bg, plan);
        sharpen.record(&mut cmd, input, b, sigma, None, Some(&composite));
        cmd.timestamp("sharpen");
        Ok(CompositorTimings::read(&cmd.submit_wait()?))
    }

    /// The last frame had a mask state (else the whole frame was background).
    pub fn has_matte(&self) -> bool {
        self.matte
    }

    /// The mask state after the last frame (R32f 512x320), None without one.
    pub fn mask_state(&self) -> Option<&Image> {
        self.images.as_ref().filter(|_| self.matte).map(|im| &im.z[im.cur])
    }

    /// The guide (R32f 480x270) and the coefficients (A, B) (Rg32f 480x270) of the last frame with a mask state.
    pub fn guide(&self) -> Option<&Image> {
        self.images.as_ref().map(|im| &im.guide)
    }

    pub fn coef(&self) -> Option<&Image> {
        self.images.as_ref().map(|im| &im.coef)
    }

    /// The blurred (I w, w) of the last frame with the Blur fill (Rgba32f 480x270).
    pub fn blurred(&self) -> Option<&Image> {
        self.images.as_ref().map(|im| &im.blur[0])
    }

    /// The final pass's alpha of the last frame at 1080p (R32f), as the final pass computes it from `input` (toe `b`)
    /// and the frame's coefficients, remapped by `edge`; None without a mask state. For the golden tests: it builds
    /// its pipeline and image on every call.
    pub fn alpha(&self, gpu: &Gpu, input: &Image, b: f32, edge: &Edge) -> Result<Option<Image>> {
        let Some(coef) = self.coef().filter(|_| self.matte) else { return Ok(None) };
        check_size(input, WIDTH, HEIGHT)?;
        let pipe = gpu.pipeline(&spirv_words(shaders::BG_ALPHA), &[Bind::StorageImage; 3], 16)?;
        let out = gpu.image(WIDTH, HEIGHT, Fmt::R32f)?;
        let toe = toe_push(b);
        let push = [toe[0], toe[1], edge.lo.to_bits(), edge.k.to_bits()];
        let mut cmd = gpu.begin()?;
        cmd.dispatch(
            &pipe,
            &[Res::Image(input), Res::Image(coef), Res::Image(&out)],
            push_u32(&push),
            [groups(WIDTH / 4, 8), groups(HEIGHT, 32), 1],
        );
        cmd.submit_wait()?;
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_NS: u64 = 1_000_000_000 / 30;

    /// A mask is new once (blended), then kept; the hold runs from its frame's source time, not from when it arrived,
    /// so a mask that arrives already older than the hold is never taken in (fail closed); no mask in the hand-off
    /// ends the state.
    #[test]
    fn masks_are_taken_in_once_and_held_for_at_most_500_ms() {
        let mut t = Track::default();
        let update = |blend, late| Some(Update { blend, late });
        assert_eq!(t.step(0, 0, None), None);
        assert_eq!(t.step(1, FRAME_NS, Some((0, 1))), update(Blend::First, true));
        assert_eq!(t.step(2, 2 * FRAME_NS, Some((1, 1))), update(Blend::Ema, true));
        // this frame's own mask (age 0)
        assert_eq!(t.step(3, 3 * FRAME_NS, Some((3, 0))), update(Blend::Ema, false));
        // an outage: the last mask (frame 3) is kept 500 ms after frame 3's time, frame 18 is the last
        for f in 4..=18 {
            assert_eq!(t.step(f, f * FRAME_NS, Some((3, f - 3))), update(Blend::Keep, true), "frame {f}");
        }
        assert_eq!(t.step(19, 19 * FRAME_NS, Some((3, 16))), None);
        // a camera stall: frame 20's mask arrives at frame 21, 600 ms later: too old to take in
        assert_eq!(t.step(20, 20 * FRAME_NS, Some((3, 17))), None);
        assert_eq!(t.step(21, 20 * FRAME_NS + 600_000_000, Some((20, 1))), None);
        // then a fresh mask starts a new state
        assert_eq!(t.step(22, 21 * FRAME_NS + 600_000_000, Some((21, 1))), update(Blend::First, true));
        assert_eq!(t.step(23, 22 * FRAME_NS + 600_000_000, None), None);
        assert_eq!(t.step(24, 23 * FRAME_NS + 600_000_000, Some((24, 0))), update(Blend::First, false));
    }
}
