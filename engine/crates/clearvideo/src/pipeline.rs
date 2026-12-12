//! The per-frame image path shared by `run` and `offline`: camera JPEG in, final working image out.
//!
//! decode → `PreChain` → NPU face detection on the 640×360 luma (every 2nd frame, 15 Hz: up to four faces, tracked in
//! slots that hold their box between detections and through misses, one of them the AE primary) and backbone on the
//! 224² input → `Svdlut` (heads, EMA 0.8, tables) → `PostChain` with the tables, the faces in use and the pre-chain's
//! sigma. One frame at a time; every buffer is created in `new`.
//!
//! Face detection runs on its own thread: on a detection frame, YuNet starts as soon as pre submission A has written
//! its input and runs while the CPU calibrates and the GPU runs pre submission B; the frame joins it before the
//! backbone (the NPU context takes one call at a time) and before the post-chain needs its boxes.
//!
//! Person segmentation, while `background` is blur or image, runs on a third thread (`cv-seg`). It opens its NPU
//! handle (about 121 ms) when a session's first frame wants it, closes it (about 10 ms) when the background turns
//! off or the session ends, and reopens it with backoff after an error. A frame that segments writes the network
//! input at the end of pre submission B. With `segmentation_timing = "previous"` it starts the call (about 9.5 ms)
//! after its resident dispatches: the call runs while the frame finishes its post-chain, in the time the NPU would
//! idle until the next frame; the next frame joins it before its own pre submission B, which first copies the alpha
//! into the older of two mask images: the mask is one frame late and the frame never waits on it. With "current" the
//! frame waits for its own call and copies the alpha before its post-chain: the mask is its own (age 0), for the
//! call's time on every frame that segments. Every NPU call holds the one `NpuLink`, so segmentation never overlaps
//! YuNet or the backbone; the handle's open and close do not hold it and run beside resident dispatches in the other
//! hardware context, which stay bit-exact through that (`cv-npu`'s `seg_stress` test). The first resident dispatch
//! after a segmentation call reloads the resident design: about 1.9 ms more for the backbone, about 3 ms for YuNet (a
//! single dispatch then nearly 5 ms long). So the backbone is always the one that pays: at the light rate only the
//! detection frames segment; at the full rate a detection frame runs YuNet after its backbone (instead of beside pre
//! submission B), except with "current", which segments between YuNet and the backbone. A change of rate or timing
//! applies on the next frame. The post-chain's hand-off (`cv_post::Background`) carries the latest valid mask, or none
//! (the start, an outage, a build without segmentation: the whole frame is background).
//!
//! Sampled hands inputs are recorded in pre B. The hands thread runs and joins after all this frame's resident
//! work and any segmentation: Off is resident → hands; full/previous and light are resident → segmentation → hands;
//! full/current is YuNet → segmentation → backbone → hands (YuNet may follow the backbone after a foreign context).
//! With previous-mask timing a sampled frame waits for segmentation without consuming its result: the next frame
//! still uploads exactly the same one-frame-late mask. Hands overlap post and the next frame's decode/pre work, joining before its
//! first resident call; after hands, the next detection runs backbone then YuNet so backbone pays the reload.

mod hands;

use crate::face::{FaceTracker, SlotState};
use crate::look::{BackgroundMode, Look, Reactions, Segmentation, SegmentationTiming, load_cvbg};
use crate::signals;
use crate::state::BackgroundState;
use anyhow::{Context, Result, anyhow, ensure};
use cv_gpu::{Buffer, DecodeTimings, Decoder, Fmt, Gpu, Image, Mem, PackOut, Timestamps};
use cv_npu::{FACE_LUMA_LEN, Faces, Npu, SEG_ALPHA_BYTES, SEG_IN_ROW, Seg, SegLib, Svdlut};
use cv_post::{
    Background, FACE_SLOTS, Fill, LookParams, MASK_H, MASK_W, Mask, PostChain, PostParams, PostState, PostTimings,
};
use cv_pre::{HandCrop, HandInput, HandWork, PreChain, RGB224_BYTES, SEG_INPUT_BYTES, SegWork};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const WIDTH: u32 = cv_camera::WIDTH;
pub const HEIGHT: u32 = cv_camera::HEIGHT;
/// EMA of the six SVDLUT parameter tensors (`Enhancer._smooth`).
pub const SVDLUT_EMA: f32 = 0.8;
/// After an NPU error a fresh NPU context is opened after this long, doubling up to `NPU_RETRY_MAX` until a call on
/// one works again (an open alone does not end the outage).
const NPU_RETRY_FIRST: Duration = Duration::from_secs(1);
const NPU_RETRY_MAX: Duration = Duration::from_secs(30);
const NPU_FIX: &str = "reinstall the clearvideo package (or, for a build of your own, run ./build-npu.sh in the \
                       ClearVideo checkout), or set enhance = false (--enhance false) for the bypass";
/// The `background` status in the bypass.
const BYPASS: &str = "the engine runs without enhancement (enhance = false)";

// The network's input pass, the shim and the mask images agree on the mask's size.
const _: () = assert!(
    MASK_W as usize == cv_npu::SEG_W
        && MASK_H as usize == cv_npu::SEG_H
        && SEG_INPUT_BYTES == SEG_IN_ROW * cv_npu::SEG_H
        && SEG_ALPHA_BYTES == (MASK_W * MASK_H) as usize
);

/// Why a frame produced no image.
#[derive(Debug)]
pub enum FrameError {
    /// This frame is unusable (an undecodable JPEG); the next one may be fine.
    Skip(anyhow::Error),
    /// The engine cannot go on (a poisoned GPU, a GPU or NPU failure that cannot be recovered).
    Fatal(anyhow::Error),
}

impl FrameError {
    pub fn into_inner(self) -> anyhow::Error {
        match self {
            FrameError::Skip(e) | FrameError::Fatal(e) => e,
        }
    }
}

/// Costs of the last frame. `pre`, `post` are None in the bypass; an NPU time is None when that dispatch did not run
/// (bypass, not this frame's turn for face detection, or the NPU is down).
pub struct Timings<'a> {
    pub decode: DecodeTimings,
    pub pre: Option<&'a [Option<Timestamps>; 2]>,
    pub post: Option<PostTimings>,
    pub backbone_ms: Option<f32>,
    pub face_ms: Option<f32>,
    /// The segmentation call whose mask this frame uploaded (it ran after the previous frame's backbone).
    pub seg_ms: Option<f32>,
}

/// One tracked face after the last frame (`Scalars::faces`).
#[derive(Clone, Copy, Debug)]
pub struct FaceInfo {
    /// The track's id: 1, 2, ... in order of birth, never reused.
    pub id: u32,
    /// The filtered box the post-chain used.
    pub rect: [u32; 4],
    pub state: SlotState,
    /// 1 while found or held, then falling to 0 as the face fades out.
    pub ramp: f64,
    /// FaceTone's face-core median (linear luma) of this face; None while it fades out.
    pub median: Option<f32>,
    /// This face's EMA'd log gain (before the ramp); None before its first measurement.
    pub log_gain: Option<f32>,
}

/// The background of the last frame (`Scalars::background`, None while it is off).
#[derive(Clone, Copy, Debug)]
pub struct BackgroundScalars {
    /// What replaced the background: `Blur`, or `Image` once its picture is in (blur while it loads, is missing or
    /// is invalid).
    pub fill: BackgroundMode,
    pub blur: i8,
    /// The person's edge step of the look.
    pub edge: i8,
    pub segmentation: Segmentation,
    pub timing: SegmentationTiming,
    /// The mask the frame was given: its source frame and age; None = no mask, the whole frame was background.
    pub mask: Option<(u64, u64)>,
    /// The post-chain composited the frame over the background with a mask state (false: the whole frame was
    /// background: no mask yet, or the newest one older than `cv_post::HOLD_NS`).
    pub matte: bool,
}

/// Hand sampling, observations and the event emitted on this source frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct HandsScalars {
    pub sampled: bool,
    pub plan: Option<crate::hands::SamplePlan>,
    pub observed_frame: Option<u64>,
    pub observed_plan: Option<crate::hands::SamplePlan>,
    pub search: bool,
    pub tracks: [Option<crate::hands::Track>; 2],
    pub faces: Faces,
    pub presence: [Option<f64>; 2],
    pub gesture: [Option<crate::hands::Gesture>; 2],
    pub event: Option<crate::hands::Reaction>,
    pub palm_ms: Option<f32>,
    pub landmark_ms: [Option<f32>; 2],
    pub active: usize,
}

/// The scalar state after the last frame (enhance only).
#[derive(Clone, Copy, Debug)]
pub struct Scalars {
    /// The pre-chain's published sigma_med (the post-chain's sharpen input).
    pub sigma: f32,
    /// The scene's brightness this frame: np.percentile(y[::8, ::8], 95) of the pre-chain's deblocked sRGB luma.
    pub scene_p95: f32,
    /// The face lift's fade for it (1 in a lit scene, 0 in a near-black one) and the largest face gain that leaves
    /// (the look's `face_max_gain` at fade 1, no lift at 0).
    pub face_fade: f64,
    pub face_max_gain: f64,
    /// sigma_med and threshold of this frame's deblock.
    pub deblock_sigma: f32,
    pub deblock_t: f32,
    /// The calibration after this frame: noise sigma and rejection scale per luma band.
    pub nlf: [f32; 8],
    pub rej: [f32; 8],
    /// The AE primary's face box the post-chain used.
    pub face: Option<[u32; 4]>,
    /// Every tracked face by slot: id, box, state, gain ramp, face-core median and EMA'd log gain.
    pub faces: [Option<FaceInfo>; FACE_SLOTS],
    /// The AE primary's slot, and whether it changed to another face on this frame.
    pub primary: Option<usize>,
    pub primary_switch: bool,
    /// This frame's face detection: None = not run (not its turn, or the NPU is down), Some(None) = the primary was
    /// not matched (no face scored >= 0.6, or only others), Some(Some(score)) = the score of its detection.
    pub detection: Option<Option<f32>>,
    /// FaceTone's face-core median (linear luma) of the primary on this frame; None without a primary or while it
    /// fades out.
    pub face_median: Option<f32>,
    /// FaceTone's and ShadowToe's EMA state.
    pub post: PostState,
    /// The look the post-chain used (the tunables in force).
    pub look: LookParams,
    /// The tables come from this frame's backbone dispatch (false: the NPU is down, the last good tables were used).
    pub npu_ok: bool,
    /// The background hand-off of this frame (None: off).
    pub background: Option<BackgroundScalars>,
    pub hands: Option<HandsScalars>,
}

/// MJPEG -> the final frame packed for output (YUYV or rgb24, from the working image before its u8 clip). With
/// `enhance = false` the decoded image is the output (the bypass).
pub struct Pipeline {
    decoder: Decoder,
    enhance: Option<Enhance>,
}

impl Pipeline {
    /// With `enhance`, opens the NPU and runs one backbone dispatch: a missing or broken NPU install fails here,
    /// naming `./build-npu.sh`.
    pub fn new(gpu: &Gpu, enhance: bool) -> Result<Pipeline> {
        let enhance = if enhance { Some(Enhance::new(gpu)?) } else { None };
        Ok(Pipeline { decoder: Decoder::new(gpu, WIDTH, HEIGHT)?, enhance })
    }

    /// Back to the initial stage state (a new stream: the next frame is a first frame, the EMAs start over, no
    /// face, no mask). The last good SVDLUT tables are kept for an NPU outage.
    pub fn reset(&mut self) {
        if let Some(e) = &mut self.enhance {
            if e.hand_pending.take().is_some() {
                let _ = e.hands.as_ref().unwrap().join();
            }
            e.pre.reset();
            e.post.reset();
            e.svdlut.reset();
            e.face.reset();
            e.hand_faces = Faces::default();
            e.drop_masks();
            e.hand_tracker = crate::hands::Tracker::new(e.reactions_rate).expect("validated rate");
            e.effects = hands::Effects::default();
        }
    }

    /// The end of a streaming session: [`Pipeline::reset`], and the segmentation handle closes (on its thread) until
    /// a frame of the next session wants it.
    pub fn end_session(&mut self) {
        self.reset();
        if let Some(e) = &mut self.enhance {
            e.want_seg(false);
            if let Some(hands) = &e.hands {
                hands.want(false);
            }
        }
    }

    /// Switches the pre-chain's noise reduction, the post-chain and the background to `look` from the next frame (no
    /// state is reset; the EMAs ramp, the MCTF history carries over). Image mode's picture loads on a helper thread
    /// (blur until it is in). The bypass has no look to apply.
    pub fn set_look(&mut self, look: &Look) {
        if let Some(e) = &mut self.enhance {
            e.pre.set_denoise(look.denoise_params());
            e.post.set_look(&look.params());
            e.set_background(look);
            if e.reactions_on != (look.reactions == Reactions::On) {
                e.hand_tracker = crate::hands::Tracker::new(look.reactions_rate.hz()).expect("validated rate");
            }
            if look.reactions == Reactions::Off {
                if e.hand_pending.take().is_some() {
                    let _ = e.hands.as_ref().unwrap().join();
                }
                e.effects = hands::Effects::default();
            }
            e.reactions_on = look.reactions == Reactions::On;
            e.reactions_rate = look.reactions_rate.hz();
            if !e.reactions_on
                && let Some(hands) = &e.hands
            {
                hands.want(false);
            }
        }
    }

    /// Waits until the look's background is in force: its picture loaded (or failed) and, with a background mode on,
    /// the segmentation handle open (or its open failed). `offline` calls it after `set_look`, so that a replay does
    /// not depend on how fast they were; `run` never waits for them.
    pub fn settle(&mut self) {
        if let Some(e) = &mut self.enhance {
            e.bg.take_loaded(true);
            if e.reactions_on
                && let Some(hands) = &e.hands
            {
                hands.settle();
            }
            if e.bg.mode != BackgroundMode::Off && e.npu.has_seg() {
                e.npu.open_seg_and_wait();
                e.seg_wanted = true;
            }
        }
    }

    /// Drain the last offline frame's hand work, preserving its source-frame event in the final scalar record.
    pub fn finish_hands(&mut self) -> Result<()> {
        if let Some(e) = &mut self.enhance
            && let Some(pending) = e.hand_pending.take()
        {
            let sample = e.hands.as_ref().unwrap().join()?.ok();
            hands::complete(&mut e.hand_tracker, &mut e.hand_scalars, pending, sample)?;
        }
        Ok(())
    }

    /// The NPU is in an outage: frames are post-processed with the last good tables and face box.
    pub fn npu_down(&self) -> bool {
        self.enhance.as_ref().is_some_and(|e| e.resident_down)
    }

    /// The `background` status file's line: whether this NPU build segments, and whether segmentation is in an
    /// outage. An outage lasts while a background mode is on in a session: once no handle is wanted (the background
    /// off, the session over) segmentation is available again at once, before the segmentation thread has dropped
    /// the outage, so the line the engine publishes as it goes idle is never a stale error. No allocation unless the
    /// outage's message changed.
    pub fn background_state(&mut self) -> BackgroundState<'_> {
        let Some(e) = &mut self.enhance else { return BackgroundState::Unavailable(BYPASS) };
        if let Some(reason) = &e.seg_unavailable {
            return BackgroundState::Unavailable(reason);
        }
        if !e.seg_wanted {
            return BackgroundState::Available;
        }
        e.npu.sync_seg_error(&mut e.seg_error);
        match &e.seg_error.1 {
            Some(error) => BackgroundState::Error(error),
            None => BackgroundState::Available,
        }
    }

    /// The reactions capability or the hands context's isolated outage, using the same three-line status protocol.
    pub fn reactions_state(&mut self) -> BackgroundState<'_> {
        let Some(e) = &mut self.enhance else { return BackgroundState::Unavailable(BYPASS) };
        if let Some(reason) = &e.hands_unavailable {
            return BackgroundState::Unavailable(reason);
        }
        if !e.reactions_on || e.hands.as_ref().is_some_and(|h| !h.wanted()) {
            return BackgroundState::Available;
        }
        if let Some(hands) = &e.hands {
            hands.sync_error(&mut e.hands_error);
        }
        match &e.hands_error.1 {
            Some(error) => BackgroundState::Error(error),
            None => BackgroundState::Available,
        }
    }

    /// Processes one camera JPEG captured at `ts_ns` (source time, ns: the capture timestamp live, the frame index at
    /// 30 fps offline; the face tracker's holds and the primary's 2 s run on it) and packs it into `out`: the
    /// post-chain's last pass writes it, the bypass converts the decoded image. The bytes are valid until `out`'s
    /// converter is used again.
    pub fn process<'o>(
        &mut self,
        gpu: &Gpu,
        jpeg: &[u8],
        ts_ns: u64,
        out: PackOut<'o>,
    ) -> Result<&'o [u8], FrameError> {
        let img = self.decoder.decode(gpu, jpeg).map_err(|e| match gpu.is_poisoned() {
            true => FrameError::Fatal(e.context("the GPU is unusable")),
            false => FrameError::Skip(e),
        })?;
        // The decode's conversion is not waited for: the next submission follows it on the queue.
        let Some(e) = &mut self.enhance else {
            let packed = out.convert(gpu, img).map_err(FrameError::Fatal)?;
            self.decoder.finish().map_err(FrameError::Fatal)?;
            return Ok(packed);
        };
        e.frame(gpu, img, ts_ns, &out).map_err(FrameError::Fatal)?;
        // Done since pre submission A's wait; this only records its GPU time.
        self.decoder.finish().map_err(FrameError::Fatal)?;
        Ok(out.packed())
    }

    pub fn timings(&self) -> Timings<'_> {
        let decode = self.decoder.timings();
        match &self.enhance {
            None => Timings { decode, pre: None, post: None, backbone_ms: None, face_ms: None, seg_ms: None },
            Some(e) => Timings {
                decode,
                pre: Some(e.pre.timestamps()),
                post: Some(e.post.timings()),
                backbone_ms: e.backbone_ms,
                face_ms: e.face_ms,
                seg_ms: e.seg_ms,
            },
        }
    }

    /// The AE primary's face box in use (None in the bypass, or without a face).
    pub fn face(&self) -> Option<[u32; 4]> {
        self.enhance.as_ref().and_then(|e| e.face.primary_rect())
    }

    /// The NPU install directory the engine pinned at start (None in the bypass).
    pub fn npu_dir(&self) -> Option<&Path> {
        self.enhance.as_ref().map(|e| e.npu_dir.as_path())
    }

    pub fn scalars(&self) -> Option<Scalars> {
        let e = self.enhance.as_ref()?;
        let (deblock_sigma, deblock_t) = e.pre.deblock_sigma_t();
        let calib = e.pre.calib();
        let (medians, post) = (e.post.face_medians(), e.post.state());
        let faces = std::array::from_fn(|i| {
            e.face.slots()[i].as_ref().map(|s| FaceInfo {
                id: s.id(),
                rect: s.rect(),
                state: s.state(),
                ramp: s.ramp(),
                median: medians[i],
                log_gain: post.log_gain[i],
            })
        });
        let primary = e.face.primary();
        Some(Scalars {
            sigma: e.sigma,
            scene_p95: e.scene_p95,
            face_fade: e.post.face_fade(),
            face_max_gain: e.post.face_max_gain(),
            deblock_sigma,
            deblock_t,
            nlf: calib.nlf,
            rej: calib.rej,
            face: e.face_used,
            faces,
            primary,
            primary_switch: e.face.switched(),
            detection: e.detection,
            face_median: primary.and_then(|p| medians[p]),
            post,
            look: *e.post.look(),
            npu_ok: e.backbone_ms.is_some(),
            background: e.background.map(|b| BackgroundScalars { matte: e.post.compositor().has_matte(), ..b }),
            hands: e.reactions_on.then_some(e.hand_scalars),
        })
    }

    /// The SVDLUT tables of the last frame: gtab, ltab, bias (None in the bypass).
    pub fn tables(&self) -> Option<(&[f32], &[f32], [f32; 3])> {
        self.enhance.as_ref().map(|e| e.svdlut.tables())
    }

    /// The last frame's pre-chain output (`offline --dump-seg`).
    pub fn pre_output(&self) -> Option<&Image> {
        self.enhance.as_ref().map(|e| e.pre.output())
    }

    /// `read` of the segmentation input the last frame wrote (`SEG_INPUT_BYTES`), once its call has read it too;
    /// None when the last frame did not segment (`offline --dump-seg`).
    pub fn seg_input<T>(&self, read: impl FnOnce(&[u8]) -> T) -> Option<T> {
        let e = self.enhance.as_ref().filter(|e| e.seg_ran)?;
        Some(read(e.npu.seg_input().mapped()))
    }

    /// Read the sampled hand inputs after inference has joined (`offline --dump-hands`).
    pub fn hand_inputs<T>(&self, read: impl FnOnce(&[u8], [&[u8]; 2]) -> T) -> Option<T> {
        let e = self.enhance.as_ref().filter(|e| e.hand_scalars.sampled)?;
        let mut input = e.hands.as_ref()?.input();
        let hands::Inputs { palm, crops: [a, b] } = &mut *input;
        Some(read(palm.mapped(), [a.mapped(), b.mapped()]))
    }

    /// The latest valid mask image (R8u 512x320) and the frame it was computed from (`offline --dump-seg`).
    pub fn mask(&self) -> Option<(&Image, u64)> {
        let (mask, _) = self.enhance.as_ref()?.masks.latest(0);
        mask.map(|m| (m.image, m.frame))
    }
}

struct Enhance {
    /// For the background picture's loader thread.
    gpu: Gpu,
    pre: PreChain,
    post: PostChain,
    svdlut: Svdlut,
    npu: NpuWorker,
    /// The NPU install directory pinned at open.
    npu_dir: PathBuf,
    face: FaceTracker,
    /// `svdlut` holds tables from a successful dispatch. Never cleared: a reset only restarts the EMA, and the
    /// tables stay the last good ones for an NPU outage.
    tables: bool,
    sigma: f32,
    scene_p95: f32,
    face_used: Option<[u32; 4]>,
    detection: Option<Option<f32>>,
    backbone_ms: Option<f32>,
    face_ms: Option<f32>,
    bg: BgState,
    masks: Masks,
    /// Why this NPU build cannot segment (for the whole run); None: it can.
    seg_unavailable: Option<String>,
    /// The segmentation outage's message as last copied from the `cv-seg` thread, with its generation.
    seg_error: (u64, Option<String>),
    /// The number of the next frame: frames processed so far.
    frames: u64,
    /// What the segmentation thread was last asked for: an open handle.
    seg_wanted: bool,
    /// A segmentation call was started and not joined yet.
    seg_pending: bool,
    /// The NPU's last call was segmentation: the next resident dispatch reloads the resident design.
    seg_before: bool,
    /// The last frame wrote the segmentation input (and started its call).
    seg_ran: bool,
    seg_ms: Option<f32>,
    background: Option<BackgroundScalars>,
    hands: Option<hands::Worker>,
    hands_unavailable: Option<String>,
    hands_error: (u64, Option<String>),
    reactions_on: bool,
    reactions_rate: u32,
    hand_input: HandInput,
    hand_tracker: crate::hands::Tracker,
    hand_scalars: HandsScalars,
    hand_faces: Faces,
    hand_pending: Option<hands::Pending>,
    resident_down: bool,
    effects: hands::Effects,
}

impl Enhance {
    fn new(gpu: &Gpu) -> Result<Enhance> {
        let (link, svdlut) = NpuLink::open()?;
        let npu_dir = link.npu.dir().to_path_buf();
        let (seg, seg_unavailable) = match link.npu.seg_lib() {
            Ok(lib) => (Some(SegShared::new(gpu, lib)?), None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };
        let post = PostChain::new(gpu)?;
        let npu = NpuWorker::new(link, gpu.buffer(FACE_LUMA_LEN, Mem::Readback)?, seg)?;
        let (hands, hands_unavailable) =
            match post.reactions_available().map_err(|e| anyhow!("{e}")).and_then(|()| npu.link().npu.hands_lib()) {
                Ok(lib) => (Some(hands::Worker::new(gpu, lib, npu.shared.link.clone())?), None),
                Err(e) => (None, Some(format!("{e:#}"))),
            };
        Ok(Enhance {
            gpu: gpu.clone(),
            pre: PreChain::new(gpu)?,
            post,
            svdlut,
            npu,
            npu_dir,
            face: FaceTracker::default(),
            tables: false,
            sigma: 0.0,
            scene_p95: 1.0,
            face_used: None,
            detection: None,
            backbone_ms: None,
            face_ms: None,
            bg: BgState::default(),
            masks: Masks::new(gpu)?,
            seg_unavailable,
            seg_error: (0, None),
            frames: 0,
            seg_wanted: false,
            seg_pending: false,
            seg_before: false,
            seg_ran: false,
            seg_ms: None,
            background: None,
            hands,
            hands_unavailable,
            hands_error: (0, None),
            reactions_on: false,
            reactions_rate: 10,
            hand_input: HandInput::new(gpu)?,
            hand_tracker: crate::hands::Tracker::new(10)?,
            hand_scalars: HandsScalars::default(),
            hand_faces: Faces::default(),
            hand_pending: None,
            resident_down: false,
            effects: hands::Effects::default(),
        })
    }

    /// The background part of a look change.
    fn set_background(&mut self, look: &Look) {
        let bg = &mut self.bg;
        (bg.mode, bg.blur, bg.edge, bg.rate, bg.timing) =
            (look.background, look.blur, look.edge, look.segmentation, look.segmentation_timing);
        match bg.mode {
            BackgroundMode::Off => {
                bg.picture = None;
                bg.loading = None;
                self.drop_masks();
                self.want_seg(false);
            }
            BackgroundMode::Blur => {
                bg.picture = None;
                bg.loading = None;
            }
            BackgroundMode::Image => bg.request(&self.gpu, &look.background_image),
        }
        if let (true, Some(reason)) = (self.bg.mode != BackgroundMode::Off, &self.seg_unavailable) {
            eprintln!(
                "clearvideo: background {} without person segmentation ({reason}): the whole frame is background",
                self.bg.mode.name()
            );
        }
    }

    /// Asks the segmentation thread to open (or close) its handle, if that changes anything.
    fn want_seg(&mut self, want: bool) {
        if want != self.seg_wanted && self.npu.has_seg() {
            self.npu.want_seg(want);
            self.seg_wanted = want;
        }
    }

    /// No mask is valid any more (a new stream, the background off); a call in flight is joined and dropped.
    fn drop_masks(&mut self) {
        if std::mem::take(&mut self.seg_pending) {
            // Its result is not used; a wedged call fails the next frame that starts one.
            let _ = self.npu.join_seg();
        }
        self.masks.clear();
    }

    fn frame(&mut self, gpu: &Gpu, input: &Image, ts_ns: u64, out: &PackOut) -> Result<()> {
        let frame = self.frames;
        self.frames += 1;
        self.bg.take_loaded(false);
        if let Some(hands) = &self.hands {
            hands.want(self.reactions_on);
        }
        let seg_on = self.bg.mode != BackgroundMode::Off && self.npu.has_seg();
        self.want_seg(seg_on);
        self.hand_scalars = HandsScalars::default();
        // The prototype's `tracker.observe(faces_of(f))` before the stages run: this frame already uses the new boxes.
        self.face.tick(ts_ns, !self.resident_down);
        let detect = self.face.due();
        // YuNet overlaps submission B, unless the NPU's last call was segmentation: the first resident dispatch after
        // one reloads the resident design, which costs YuNet about 3 ms (a single dispatch of nearly 5 ms) and the
        // backbone about 1.9 ms, so YuNet then follows the backbone.
        let after_seg = std::mem::take(&mut self.seg_before);
        let face_early = detect && !after_seg;
        // The face input only on a detection frame.
        let luma = self.npu.luma();
        let pre = self.pre.submit_a(gpu, input, detect.then_some(&*luma))?;
        drop(luma);
        let deferred = self.hand_pending.take();
        let mut hand_plan = if deferred.is_none() && self.reactions_on && self.hands.is_some() {
            self.hand_tracker.plan(ts_ns, Some(self.reactions_rate))?
        } else {
            None
        };
        let mut hand_work = hand_plan.filter(|_| self.hands.as_ref().unwrap().ready());
        if face_early {
            self.npu.start_face(self.tables);
        }
        // The previous frame's segmentation call ("previous" timing): its mask is this frame's (one frame late),
        // uploaded first thing in submission B.
        self.seg_ms = None;
        let mut fresh = None;
        if std::mem::take(&mut self.seg_pending) {
            let (source, result) = self.npu.join_seg()?;
            if let Ok(ms) = result {
                self.seg_ms = Some(ms);
                fresh = seg_on.then_some(source);
            }
        }
        // This frame's segmentation: every frame (full) or the frames with face detection (light: the next frame's
        // backbone pays the reload, never YuNet), once the handle is open. Its input is the last pass of submission B.
        self.seg_ran = seg_on && (self.bg.rate == Segmentation::Full || detect) && self.npu.seg_ready();
        // "current" at the full rate segments before the backbone, which pays the reload right away: the next frame's
        // YuNet then overlaps submission B again instead of following the backbone, on the frame's critical path.
        let seg_first =
            self.seg_ran && self.bg.timing == SegmentationTiming::Current && self.bg.rate == Segmentation::Full;
        let seg_input = self.seg_ran.then(|| self.npu.seg_input());
        let alpha = fresh.map(|_| self.npu.seg_alpha());
        let hand_buffers = hand_work.map(|_| self.hands.as_ref().unwrap().input());
        let crops = hand_buffers.as_ref().map(|b| {
            std::array::from_fn::<_, 2, _>(|i| HandCrop {
                coeffs: hand_work.unwrap().crops[i].coeffs,
                out: &b.crops[i],
            })
        });
        let hands = hand_work.map(|p| HandWork {
            pass: &self.hand_input,
            palm: p.search.then(|| &hand_buffers.as_ref().unwrap().palm),
            crops: &crops.as_ref().unwrap()[..p.count],
        });
        let work =
            SegWork { input: seg_input.as_deref(), mask: alpha.as_deref().map(|a| (a, self.masks.next())), hands };
        let pre = pre.submit_b(gpu, work);
        drop((seg_input, alpha, hand_buffers));
        // Joined whatever submission B did: a face job never outlives its frame.
        let found = if face_early { self.npu.join_face() } else { Ok(None) };
        let pre = pre?;
        if let Some(pending) = deferred {
            let sample = self.hands.as_ref().unwrap().join()?.ok();
            hands::complete(&mut self.hand_tracker, &mut self.hand_scalars, pending, sample)?;
            hand_plan = self.hand_tracker.plan(ts_ns, Some(self.reactions_rate))?;
            hand_work = hand_plan.filter(|_| self.hands.as_ref().unwrap().ready());
            // Normally the frame after a sample is unsampled. A source gap or rate change can make it due: only
            // then does it need a separate input submission, after the old result has supplied its new ROIs.
            if let Some(plan) = hand_work {
                let buffers = self.hands.as_ref().unwrap().input();
                let crops = std::array::from_fn::<_, 2, _>(|i| HandCrop {
                    coeffs: plan.crops[i].coeffs,
                    out: &buffers.crops[i],
                });
                let mut cmd = gpu.begin()?;
                self.hand_input.record(
                    &mut cmd,
                    pre.image,
                    plan.search.then_some(&buffers.palm),
                    &crops[..plan.count],
                )?;
                cmd.submit_wait()?;
            }
        }
        if let Some(source) = fresh {
            self.masks.uploaded(source);
        }
        if seg_first && let Some(ms) = segment_now(gpu, &self.npu, &mut self.masks, frame)? {
            self.seg_ms = Some(ms);
        }
        self.backbone_ms = None;
        let backbone = self.npu.link().dispatch(self.tables, |npu| npu.backbone(pre.rgb224))?;
        // A detection frame after a segmentation call: YuNet now, while the CPU folds the tables.
        let face_late = detect && !face_early;
        if face_late {
            self.npu.start_face(self.tables);
        }
        if let Some((feat, ms)) = backbone {
            self.svdlut.update(&feat, SVDLUT_EMA);
            self.tables = true;
            self.backbone_ms = Some(ms);
        }
        let found = if face_late { self.npu.join_face() } else { found };
        self.face_ms = None;
        let mut ran = false;
        if let Some((faces, ms)) = found? {
            self.face.observe(faces.as_slice());
            self.hand_faces = faces;
            (ran, self.face_ms) = (true, Some(ms));
        }
        self.face.settle();
        self.resident_down = self.npu.link().down;
        // The primary's detection score, if this round matched it.
        self.detection = ran.then(|| self.face.primary().and_then(|p| self.face.slots()[p].as_ref()?.score()));
        // Any other frame that segments does so after its resident dispatches, on cv-seg: "previous" lets the call run
        // while this frame finishes (the next one joins it), "current" waits for it.
        if self.seg_ran && !seg_first {
            self.seg_before = true;
            match self.bg.timing {
                SegmentationTiming::Previous => {
                    self.npu.start_seg(frame);
                    self.seg_pending = true;
                }
                SegmentationTiming::Current => {
                    if let Some(ms) = segment_now(gpu, &self.npu, &mut self.masks, frame)? {
                        self.seg_ms = Some(ms);
                    }
                }
            }
        }
        if let Some(plan) = hand_plan {
            let pending = hands::Pending { frame, t: ts_ns, plan, faces: self.hand_faces };
            self.hand_scalars.sampled = hand_work.is_some();
            self.hand_scalars.plan = Some(plan);
            self.hand_scalars.search = plan.search;
            if hand_work.is_some() {
                // Preserve previous-mask timing: wait for the foreign call, not its next-frame mask upload.
                if self.seg_pending {
                    self.npu.wait_seg()?;
                }
                self.seg_before = true;
                self.hands.as_ref().unwrap().start(plan);
                self.hand_pending = Some(pending);
            } else {
                hands::complete(&mut self.hand_tracker, &mut self.hand_scalars, pending, None)?;
            }
        }
        let (effects, count) = self.effects.frame(ts_ns, self.hand_scalars.event);
        self.hand_scalars.active = count;
        self.post.set_reactions(&effects[..count])?;
        let background = handoff(&self.bg, &self.masks, frame, ts_ns, pre.flow);
        self.background = background.as_ref().map(|b| BackgroundScalars {
            fill: match b.fill {
                Fill::Blur => BackgroundMode::Blur,
                Fill::Image(_) => BackgroundMode::Image,
            },
            blur: b.blur,
            edge: self.bg.edge,
            segmentation: self.bg.rate,
            timing: self.bg.timing,
            mask: b.mask.map(|m| (m.frame, m.age)),
            matte: false,
        });
        self.sigma = pre.sigma;
        self.scene_p95 = pre.scene_p95;
        self.face_used = self.face.primary_rect();
        let faces = self.face.post_faces();
        self.face.advance();
        let (gtab, ltab, bias) = self.svdlut.tables();
        let params = PostParams { gtab, ltab, bias, faces, sigma: pre.sigma, scene_p95: pre.scene_p95, background };
        self.post.run_packed(gpu, pre.image, &params, out)
    }
}

/// The post-chain's background hand-off for frame `frame` at source time `ts_ns` (None: off).
fn handoff<'a>(
    bg: &'a BgState,
    masks: &'a Masks,
    frame: u64,
    ts_ns: u64,
    flow: Option<&'a Image>,
) -> Option<Background<'a>> {
    if bg.mode == BackgroundMode::Off {
        return None;
    }
    let fill = match (bg.mode, &bg.picture) {
        (BackgroundMode::Image, Some((_, picture))) => Fill::Image(picture),
        _ => Fill::Blur,
    };
    let (mask, previous) = masks.latest(frame);
    Some(Background { fill, blur: bg.blur, mask, previous, flow, frame, ts_ns })
}

/// `segmentation_timing = "current"`: segments frame `frame`'s input and waits for it, then copies the alpha into the
/// older mask image in a submission of its own: the latest mask is then the frame's own. Its wall ms, or None when the
/// call failed (the masks stay as they were; the segmentation thread logged it).
fn segment_now(gpu: &Gpu, npu: &NpuWorker, masks: &mut Masks, frame: u64) -> Result<Option<f32>> {
    npu.start_seg(frame);
    let (source, result) = npu.join_seg()?;
    let Ok(ms) = result else { return Ok(None) };
    let alpha = npu.seg_alpha();
    let mut cmd = gpu.begin()?;
    cmd.copy_buffer_to_image(&alpha, masks.next());
    cmd.submit_wait()?;
    masks.uploaded(source);
    Ok(Some(ms))
}

/// The background settings in force and image mode's picture.
#[derive(Default)]
struct BgState {
    mode: BackgroundMode,
    blur: i8,
    /// The look's edge step (the post-chain has its parameters through `LookParams::edge`).
    edge: i8,
    rate: Segmentation,
    timing: SegmentationTiming,
    /// Image mode's picture and its path, once loaded.
    picture: Option<(PathBuf, Image)>,
    /// A picture loading on a helper thread (`cv-bg`): its path and the thread.
    loading: Option<(PathBuf, JoinHandle<Result<Image>>)>,
}

impl BgState {
    /// Image mode's picture is `path`: kept if it is the one shown or loading, else loaded and uploaded on a helper
    /// thread, while the picture shown stays until the new one is in. No picture (blur), logged, when `path` is empty
    /// or the thread cannot start.
    fn request(&mut self, gpu: &Gpu, path: &Path) {
        if self.picture.as_ref().is_some_and(|(p, _)| p == path) {
            self.loading = None;
            return;
        }
        if self.loading.as_ref().is_some_and(|(p, _)| p == path) {
            return;
        }
        let started = if path.as_os_str().is_empty() {
            Err(anyhow!("background_image is not set"))
        } else {
            let (gpu, file) = (gpu.clone(), path.to_path_buf());
            // The loader inherits the blocked signals, as do the threads the GPU driver starts on it.
            signals::blocked(|| std::thread::Builder::new().name("cv-bg".into()).spawn(move || load_cvbg(&gpu, &file)))
                .context("could not start the background picture loader")
        };
        match started {
            Ok(thread) => self.loading = Some((path.to_path_buf(), thread)),
            Err(e) => self.fall_back(path, &e),
        }
    }

    /// Takes in a finished load (the frame thread, every frame: nothing to do and no allocation unless one finished);
    /// `wait`: one still running is waited for.
    fn take_loaded(&mut self, wait: bool) {
        if !self.loading.as_ref().is_some_and(|(_, thread)| wait || thread.is_finished()) {
            return;
        }
        let (path, thread) = self.loading.take().expect("checked above");
        match thread.join() {
            Ok(Ok(picture)) => {
                eprintln!("clearvideo: background image {}", path.display());
                self.picture = Some((path, picture));
            }
            Ok(Err(e)) => self.fall_back(&path, &e),
            Err(_) => self.fall_back(&path, &anyhow!("the picture loader panicked")),
        }
    }

    /// The picture is unusable: blur at the current strength, logged.
    fn fall_back(&mut self, path: &Path, e: &anyhow::Error) {
        eprintln!("clearvideo: background image \"{}\": {e:#}; using blur {}", path.display(), self.blur);
        self.picture = None;
        self.loading = None;
    }
}

/// The person masks: two R8u 512x320 images, double-buffered (a new mask goes into the older one, so the latest and
/// the one before stay readable), with the frame each was computed from.
struct Masks {
    images: [Image; 2],
    /// The source frame of each image's mask; None: no valid mask in it.
    frames: [Option<u64>; 2],
    /// The image of the latest mask.
    cur: usize,
}

impl Masks {
    fn new(gpu: &Gpu) -> Result<Masks> {
        let image = || gpu.image(MASK_W, MASK_H, Fmt::R8u);
        Ok(Masks { images: [image()?, image()?], frames: [None; 2], cur: 0 })
    }

    /// The image the next mask is uploaded into: the older one.
    fn next(&self) -> &Image {
        &self.images[self.cur ^ 1]
    }

    /// The mask of frame `source` is in [`Masks::next`]: it becomes the latest.
    fn uploaded(&mut self, source: u64) {
        self.cur ^= 1;
        self.frames[self.cur] = Some(source);
    }

    fn clear(&mut self) {
        self.frames = [None; 2];
    }

    /// The latest valid mask and the one before it, as frame `now` sees them.
    fn latest(&self, now: u64) -> (Option<Mask<'_>>, Option<Mask<'_>>) {
        let mask = |i: usize| {
            self.frames[i].map(|frame| Mask { image: &self.images[i], frame, age: now.saturating_sub(frame) })
        };
        match mask(self.cur) {
            Some(latest) => (Some(latest), mask(self.cur ^ 1)),
            None => (None, None),
        }
    }
}

/// The NPU with its failure policy: before the first good tables an error is fatal; after them, the first error of
/// an outage is logged, the frame keeps the last tables and face box, and a fresh hardware context is opened with
/// backoff. The NPU stays on the shim and install directory it was opened with: a newer install takes effect on the
/// next engine start.
struct NpuLink {
    npu: Npu,
    /// In an outage (logged): the last dispatch failed and the context is reopened at `retry_at`.
    down: bool,
    retry_at: Instant,
    backoff: Duration,
}

impl NpuLink {
    /// Opens the NPU, loads the SVDLUT heads it verified and runs one dispatch of each network.
    fn open() -> Result<(NpuLink, Svdlut)> {
        let mut npu = Npu::open().with_context(|| format!("the NPU is not usable; {NPU_FIX}"))?;
        let svdlut =
            Svdlut::from_bytes(npu.heads()).with_context(|| format!("the NPU install is incomplete; {NPU_FIX}"))?;
        npu.backbone(&vec![0; RGB224_BYTES]).with_context(|| format!("the first NPU dispatch failed; {NPU_FIX}"))?;
        npu.face(&vec![0; FACE_LUMA_LEN]).with_context(|| format!("the first NPU face dispatch failed; {NPU_FIX}"))?;
        let link = NpuLink { npu, down: false, retry_at: Instant::now(), backoff: NPU_RETRY_FIRST };
        Ok((link, svdlut))
    }

    /// Runs `call` on the NPU and returns its result with its wall ms, or None while the NPU is down (the caller
    /// keeps its tables and face box). `have_tables`: a good backbone dispatch happened before, so an error is
    /// survivable.
    fn dispatch<T>(&mut self, have_tables: bool, call: impl FnOnce(&mut Npu) -> Result<T>) -> Result<Option<(T, f32)>> {
        if self.down {
            if Instant::now() < self.retry_at {
                return Ok(None);
            }
            // XRT may start threads; they must not take the signals the engine thread waits on.
            if signals::blocked(|| self.npu.reopen()).is_err() {
                self.retry_later();
                return Ok(None);
            }
        }
        let t0 = Instant::now();
        match call(&mut self.npu) {
            Ok(v) => {
                let ms = t0.elapsed().as_secs_f32() * 1e3;
                if self.down {
                    eprintln!("clearvideo: the NPU is back");
                    self.down = false;
                    self.backoff = NPU_RETRY_FIRST;
                }
                Ok(Some((v, ms)))
            }
            Err(e) if !have_tables => Err(e.context(format!("the first NPU dispatches failed; {NPU_FIX}"))),
            Err(e) => {
                if !self.down {
                    eprintln!(
                        "clearvideo: {e:#}; posting with the last good tables and face box, reopening the NPU with \
                         backoff"
                    );
                    self.down = true;
                }
                self.retry_later();
                Ok(None)
            }
        }
    }

    fn retry_later(&mut self) {
        self.retry_at = Instant::now() + self.backoff;
        self.backoff = (self.backoff * 2).min(NPU_RETRY_MAX);
    }

    /// One segmentation call on `seg` while this link is held, so that it never overlaps YuNet or the backbone: its
    /// wall ms. A failure is the segmentation handle's alone (the resident design's policy is untouched).
    fn segment(&mut self, seg: &mut Seg, input: &[u8], alpha: &mut [u8]) -> Result<f32> {
        let t0 = Instant::now();
        seg.run(input, SEG_IN_ROW, alpha)?;
        Ok(t0.elapsed().as_secs_f32() * 1e3)
    }
}

/// How long a frame waits for its face job, or for a segmentation call. The shim bounds every call (a hung dispatch
/// returns within about 10 s, once the driver ended the run), and a reopen before it takes well under a second: a job
/// still running after this is a wedged NPU thread, and the frame fails.
const JOIN_TIMEOUT: Duration = Duration::from_secs(15);

/// The NPU on three threads: the frame thread runs the backbone, the face thread YuNet, the segmentation thread (with
/// a build that has it) person segmentation. All go through the one `NpuLink` (one context and its failure policy for
/// the resident design; the segmentation handle is the segmentation thread's own); the frame thread starts a face
/// job only after pre submission A wrote the face input, and a segmentation job only after pre submission B wrote its
/// input, and joins each before the next use of that input (or of the alpha), so no buffer is ever touched by two
/// threads at once. Fixed resources, nothing allocated per frame.
struct NpuWorker {
    shared: Arc<NpuShared>,
    thread: Option<JoinHandle<()>>,
    seg_thread: Option<JoinHandle<()>>,
}

struct NpuShared {
    link: Arc<Mutex<NpuLink>>,
    /// The face-detection input (`FACE_LUMA_LEN` bytes, host-readable): pre submission A writes it, a face job reads
    /// it.
    luma: Mutex<Buffer>,
    job: Mutex<FaceJob>,
    /// Notified on every change of `job`.
    changed: Condvar,
    /// None: this NPU build cannot segment.
    seg: Option<SegShared>,
}

enum FaceJob {
    Idle,
    /// YuNet on `luma`; `have_tables` as for `NpuLink::dispatch`.
    Run {
        have_tables: bool,
    },
    /// What `NpuLink::dispatch` returned for the job.
    Done(Result<Option<(Faces, f32)>>),
    /// The face thread ends (after the job in progress).
    Exit,
}

/// The segmentation side of `NpuShared`.
struct SegShared {
    lib: SegLib,
    /// The network input (`SEG_INPUT_BYTES`, host-readable, rows of `SEG_IN_ROW`): pre submission B writes it, a job
    /// reads it.
    input: Mutex<Buffer>,
    /// The alpha (`SEG_ALPHA_BYTES`, host-written): a job writes it, the next frame's pre submission B uploads it
    /// ("previous" timing) or the frame that segmented does ("current").
    alpha: Mutex<Buffer>,
    state: Mutex<SegState>,
    /// Notified on every change of `state`.
    changed: Condvar,
}

struct SegState {
    /// The frame thread wants an open handle (a background mode is on in a session).
    want: bool,
    /// A handle is open: jobs can run.
    ready: bool,
    /// Opens attempted so far.
    attempts: u64,
    /// The outage being retried with backoff: the last open or call error; None: none.
    error: Option<String>,
    /// Bumped on every change of `error`, so the frame thread copies it only then.
    error_gen: u64,
    job: SegJob,
    /// The segmentation thread ends (after the job in progress), closing its handle.
    exit: bool,
}

enum SegJob {
    Idle,
    /// Segment the input of frame `frame`.
    Run {
        frame: u64,
    },
    /// The call's wall ms, or its error.
    Done {
        frame: u64,
        result: Result<f32>,
    },
}

impl SegShared {
    fn new(gpu: &Gpu, lib: SegLib) -> Result<SegShared> {
        Ok(SegShared {
            lib,
            input: Mutex::new(gpu.buffer(SEG_INPUT_BYTES, Mem::Readback)?),
            alpha: Mutex::new(gpu.buffer(SEG_ALPHA_BYTES, Mem::Upload)?),
            state: Mutex::new(SegState {
                want: false,
                ready: false,
                attempts: 0,
                error: None,
                error_gen: 0,
                job: SegJob::Idle,
                exit: false,
            }),
            changed: Condvar::new(),
        })
    }

    fn state(&self) -> MutexGuard<'_, SegState> {
        self.state.lock().unwrap()
    }
}

impl SegState {
    /// An open or a call failed: the outage's message (the first of an outage is logged).
    fn failed(&mut self, e: &anyhow::Error) {
        if self.error.is_none() {
            eprintln!(
                "clearvideo: {e:#}; the whole frame is background until NPU segmentation works again, retrying with \
                 backoff"
            );
        }
        self.error = Some(format!("{e:#}"));
        self.error_gen += 1;
    }

    /// No outage any more (a call worked, or none is wanted).
    fn recovered(&mut self) {
        if self.error.take().is_some() {
            self.error_gen += 1;
        }
    }
}

impl NpuWorker {
    fn new(link: NpuLink, luma: Buffer, seg: Option<SegShared>) -> Result<NpuWorker> {
        let has_seg = seg.is_some();
        let shared = Arc::new(NpuShared {
            link: Arc::new(Mutex::new(link)),
            luma: Mutex::new(luma),
            job: Mutex::new(FaceJob::Idle),
            changed: Condvar::new(),
            seg,
        });
        // They inherit the blocked signals, as do the XRT threads an open or reopen on them starts: the signals stay
        // the frame thread's.
        let spawn = |name: &str, serve: fn(&NpuShared)| {
            let shared = shared.clone();
            signals::blocked(|| std::thread::Builder::new().name(name.into()).spawn(move || serve(&shared)))
                .with_context(|| format!("could not start the {name} thread"))
        };
        let thread = spawn("cv-face", NpuShared::serve)?;
        let seg_thread = if has_seg { Some(spawn("cv-seg", NpuShared::serve_seg)?) } else { None };
        Ok(NpuWorker { shared, thread: Some(thread), seg_thread })
    }

    fn link(&self) -> MutexGuard<'_, NpuLink> {
        self.shared.link.lock().unwrap()
    }

    fn luma(&self) -> MutexGuard<'_, Buffer> {
        self.shared.luma.lock().unwrap()
    }

    /// Starts YuNet on the face input in `luma`.
    fn start_face(&self, have_tables: bool) {
        *self.shared.job.lock().unwrap() = FaceJob::Run { have_tables };
        self.shared.changed.notify_all();
    }

    /// Waits for the job `start_face` started: its faces and wall ms, None while the NPU is down.
    fn join_face(&self) -> Result<Option<(Faces, f32)>> {
        let job = self.shared.job.lock().unwrap();
        let (mut job, wait) =
            self.shared.changed.wait_timeout_while(job, JOIN_TIMEOUT, |j| matches!(j, FaceJob::Run { .. })).unwrap();
        ensure!(!wait.timed_out(), "NPU face detection did not return within {JOIN_TIMEOUT:?}");
        match std::mem::replace(&mut *job, FaceJob::Idle) {
            FaceJob::Done(found) => found,
            _ => unreachable!("join_face without start_face"),
        }
    }

    fn has_seg(&self) -> bool {
        self.shared.seg.is_some()
    }

    fn seg(&self) -> &SegShared {
        self.shared.seg.as_ref().expect("only called with segmentation")
    }

    /// Asks the segmentation thread for an open handle (`true`) or none.
    fn want_seg(&self, want: bool) {
        self.seg().state().want = want;
        self.seg().changed.notify_all();
    }

    /// Asks for an open handle and waits until one is open or an attempt failed.
    fn open_seg_and_wait(&self) {
        let seg = self.seg();
        let mut state = seg.state();
        let attempts = state.attempts;
        state.want = true;
        seg.changed.notify_all();
        drop(seg.changed.wait_while(state, |s| !s.ready && s.attempts == attempts).unwrap());
    }

    fn seg_ready(&self) -> bool {
        self.seg().state().ready
    }

    /// Copies the segmentation outage's message into `copy` (generation, message) if it changed since.
    fn sync_seg_error(&self, copy: &mut (u64, Option<String>)) {
        let Some(seg) = &self.shared.seg else { return };
        let state = seg.state();
        if state.error_gen != copy.0 {
            *copy = (state.error_gen, state.error.clone());
        }
    }

    fn seg_input(&self) -> MutexGuard<'_, Buffer> {
        self.seg().input.lock().unwrap()
    }

    fn seg_alpha(&self) -> MutexGuard<'_, Buffer> {
        self.seg().alpha.lock().unwrap()
    }

    /// Starts segmenting frame `frame`'s input.
    fn start_seg(&self, frame: u64) {
        self.seg().state().job = SegJob::Run { frame };
        self.seg().changed.notify_all();
    }

    /// Waits for the call `start_seg` started: its frame, and its wall ms or error (the segmentation thread logged
    /// the outage and reopens with backoff).
    fn wait_seg(&self) -> Result<()> {
        let seg = self.seg();
        let (_state, wait) =
            seg.changed.wait_timeout_while(seg.state(), JOIN_TIMEOUT, |s| matches!(s.job, SegJob::Run { .. })).unwrap();
        ensure!(!wait.timed_out(), "NPU segmentation did not return within {JOIN_TIMEOUT:?}");
        Ok(())
    }

    fn join_seg(&self) -> Result<(u64, Result<f32>)> {
        let seg = self.seg();
        let (mut state, wait) =
            seg.changed.wait_timeout_while(seg.state(), JOIN_TIMEOUT, |s| matches!(s.job, SegJob::Run { .. })).unwrap();
        ensure!(!wait.timed_out(), "NPU segmentation did not return within {JOIN_TIMEOUT:?}");
        match std::mem::replace(&mut state.job, SegJob::Idle) {
            SegJob::Done { frame, result } => Ok((frame, result)),
            _ => unreachable!("join_seg without start_seg"),
        }
    }
}

impl Drop for NpuWorker {
    /// Ends the face thread and joins it, unless a job is still running (after a join timed out): that one may never
    /// return, and the exit must not wait for it. The segmentation thread finishes a call in progress (bounded by the
    /// shim), closes its handle and is joined, unless that call is wedged.
    fn drop(&mut self) {
        let running =
            matches!(std::mem::replace(&mut *self.shared.job.lock().unwrap(), FaceJob::Exit), FaceJob::Run { .. });
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take()
            && !running
        {
            let _ = thread.join();
        }
        let Some(seg) = &self.shared.seg else { return };
        let (mut state, wait) =
            seg.changed.wait_timeout_while(seg.state(), JOIN_TIMEOUT, |s| matches!(s.job, SegJob::Run { .. })).unwrap();
        state.exit = true;
        drop(state);
        seg.changed.notify_all();
        if let Some(thread) = self.seg_thread.take()
            && !wait.timed_out()
        {
            let _ = thread.join();
        }
    }
}

impl NpuShared {
    /// The face thread: one YuNet call per job, until `Exit`.
    fn serve(&self) {
        let mut job = self.job.lock().unwrap();
        loop {
            job = self.changed.wait_while(job, |j| matches!(j, FaceJob::Idle | FaceJob::Done(_))).unwrap();
            let FaceJob::Run { have_tables } = *job else { return };
            drop(job);
            let found = {
                let mut luma = self.luma.lock().unwrap();
                self.link.lock().unwrap().dispatch(have_tables, |npu| npu.face(luma.mapped()))
            };
            job = self.job.lock().unwrap();
            if matches!(*job, FaceJob::Exit) {
                return;
            }
            *job = FaceJob::Done(found);
            self.changed.notify_all();
        }
    }

    /// The segmentation thread: owns the handle (opened while wanted, after a failure once its backoff passed;
    /// closed when no longer wanted or poisoned) and runs one call per job holding the link, until `exit`. Only a call
    /// that works ends an outage and its backoff: a handle that opens but fails every call is reopened 1, 2, 4 .. 30 s
    /// apart, so its failing calls (each holding the link) stay rare.
    fn serve_seg(&self) {
        let seg = self.seg.as_ref().expect("cv-seg runs only with segmentation");
        let mut handle: Option<Seg> = None;
        let (mut retry_at, mut backoff) = (Instant::now(), NPU_RETRY_FIRST);
        let mut state = seg.state();
        while !state.exit {
            if let SegJob::Run { frame } = state.job {
                drop(state);
                let result = match handle.as_mut() {
                    Some(h) => {
                        let (mut input, mut alpha) = (seg.input.lock().unwrap(), seg.alpha.lock().unwrap());
                        self.link.lock().unwrap().segment(h, input.mapped(), alpha.mapped_mut())
                    }
                    None => Err(anyhow!("NPU segmentation has no open handle")),
                };
                if result.is_err() {
                    // Poisoned: closed now, reopened after the backoff.
                    handle = None;
                }
                state = seg.state();
                match &result {
                    Ok(_) => {
                        if state.error.is_some() {
                            eprintln!("clearvideo: NPU segmentation is back");
                        }
                        state.recovered();
                        backoff = NPU_RETRY_FIRST;
                    }
                    Err(e) => {
                        state.failed(e);
                        retry_at = Instant::now() + backoff;
                        backoff = (backoff * 2).min(NPU_RETRY_MAX);
                    }
                }
                state.ready = handle.is_some();
                state.job = SegJob::Done { frame, result };
                seg.changed.notify_all();
            } else if state.want && handle.is_none() {
                let now = Instant::now();
                if now < retry_at {
                    state = seg.changed.wait_timeout(state, retry_at - now).unwrap().0;
                    continue;
                }
                drop(state);
                let opened = Seg::open(&seg.lib);
                state = seg.state();
                state.attempts += 1;
                match opened {
                    Ok(h) => {
                        handle = Some(h);
                        state.ready = true;
                    }
                    Err(e) => {
                        state.failed(&e);
                        retry_at = Instant::now() + backoff;
                        backoff = (backoff * 2).min(NPU_RETRY_MAX);
                    }
                }
                seg.changed.notify_all();
            } else if !state.want && handle.is_some() {
                state.ready = false;
                drop(state);
                handle = None;
                state = seg.state();
            } else if !state.want && state.error.is_some() {
                // Nothing to retry while no handle is wanted.
                state.recovered();
                (retry_at, backoff) = (Instant::now(), NPU_RETRY_FIRST);
            } else {
                state = seg.changed.wait(state).unwrap();
            }
        }
        drop(state);
        drop(handle);
    }
}
