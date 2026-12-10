//! The background hand-off: what the engine gives the post-chain on each frame while background blur or replacement
//! is on. `Option<Background>`: `None` is Off, the default, and Off does no background work anywhere (no
//! segmentation, no mask, no composite), so its output is byte-identical to the engine without the feature.
//!
//! Where the parts come from (`clearvideo::pipeline`):
//! - **Mask.** The NPU segments the 512x320 network input of a frame's pre-chain output (the pre-chain's
//!   `SegInput`, after the frame's resident dispatches, on the NPU worker), and the alpha is copied into one of two R8
//!   images (double-buffered): with `segmentation_timing = "previous"` by the next frame, at the start of its pre
//!   submission B, so the mask is normally one frame old (`age` 1; at the light rate, `segmentation = "light"`, 15 Hz
//!   on the face-detection frames, 1 or 2); with "current" by the frame itself, in a submission of its own after its
//!   segmentation call and before its post-chain (`age` 0; at the light rate 0 or 1). After NPU errors the last valid
//!   mask stays, ageing without bound. The images are written only while no post submission can read them.
//! - **Fill.** Blur at the look's `blur` step, or the user's picture (`.cvbg`, uploaded off the frame thread). Image
//!   mode falls back to `Fill::Blur` while its picture is missing, invalid or still loading.
//! - **Flow.** The pre-chain's gated optical flow of this frame, for warping the mask state onto it.
//!
//! **Fail closed:** while this is `Some`, the background is never shown unprocessed: with `mask` None (no mask yet:
//! the start of a session, an NPU outage, a build without segmentation) the whole frame is background.

use cv_gpu::Image;

/// The person mask's size: the segmentation network's output, the whole 1920x1080 frame stretched (3.75 frame
/// pixels per mask column, 3.375 per mask row, no crop).
pub const MASK_W: u32 = 512;
pub const MASK_H: u32 = 320;

/// The blur strengths (`look.toml` `blur`): -2 (Light) .. 2 (Strong), 0 the default.
pub const BLUR_STEPS: std::ops::RangeInclusive<i8> = -2..=2;

/// What replaces the background.
#[derive(Clone, Copy)]
pub enum Fill<'a> {
    /// The frame itself, blurred at [`Background::blur`].
    Blur,
    /// The user's picture: 1920x1080 `Fmt::Rgba16f`, sRGB-encoded values k / 255 of the 8-bit picture (the decoder's
    /// convention for a camera frame), alpha 1, row 0 at the top.
    Image(&'a Image),
}

/// A person mask.
#[derive(Clone, Copy)]
pub struct Mask<'a> {
    /// `Fmt::R8u`, [`MASK_W`] x [`MASK_H`]: the network's alpha / 255 (1 = person), row 0 at the top. Sampled
    /// (linear, clamp to edge, normalized coordinates) it covers the frame exactly.
    pub image: &'a Image,
    /// The frame (numbered as [`Background::frame`]) whose pre-chain output the mask was computed from.
    pub frame: u64,
    /// `Background::frame - frame`, >= 0 (0: this frame's own mask).
    pub age: u64,
}

/// One frame's background work.
#[derive(Clone, Copy)]
pub struct Background<'a> {
    pub fill: Fill<'a>,
    /// The blur strength step, in [`BLUR_STEPS`]: used by `Fill::Blur` (also the picture's fallback).
    pub blur: i8,
    /// The latest valid mask; None: no mask yet, the whole frame is background. The post-chain keeps its own
    /// temporal state of the masks (`Compositor`): a mask of another frame than the last one it took in is new.
    pub mask: Option<Mask<'a>>,
    /// The mask before `mask` (the other buffer); None when there is none since the background was switched on or the
    /// stream (re)started. The post-chain does not use it: it keeps its own state.
    pub previous: Option<Mask<'a>>,
    /// The pre-chain's gated optical flow of this frame: `Fmt::Rg32f` 960x540, from this frame to the previous one, in
    /// 960x540 pixels (the previous frame's sample position of the pixel centred at p is p + flow, both in 960x540
    /// pixel units; 0 where the flow gate rejected the vector as noise). None on the first frame of a stream. It
    /// spans one frame: a mask of age 2 needs the previous frame's flow too, which is gone.
    pub flow: Option<&'a Image>,
    /// This frame's number: frames since the engine started, the first 0.
    pub frame: u64,
    /// This frame's source time, ns (`Pipeline::process`'s `ts_ns`): a mask is used for at most
    /// [`HOLD_NS`](crate::HOLD_NS) after its frame's.
    pub ts_ns: u64,
}
