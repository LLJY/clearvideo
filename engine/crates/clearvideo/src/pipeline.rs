//! The per-frame image path shared by `run` and `offline`: camera JPEG in, final working image out.
//!
//! decode → `PreChain` → NPU face detection on the 640×360 luma (every 2nd frame, 15 Hz: up to four faces, tracked in
//! slots that hold their box between detections and through misses, one of them the AE primary) and backbone on the
//! 224² input → `Svdlut` (heads, EMA 0.8, tables) → `PostChain` with the tables, the faces in use and the pre-chain's
//! sigma. One frame at a time; every buffer is created in `new`.

use crate::face::{FaceTracker, SlotState};
use crate::look::Look;
use crate::signals;
use anyhow::{Context, Result};
use cv_gpu::{DecodeTimings, Decoder, Gpu, Image, PackOut, Timestamps};
use cv_npu::{FACE_LUMA_LEN, Npu, Svdlut};
use cv_post::{FACE_SLOTS, LookParams, PostChain, PostParams, PostState, PostTimings};
use cv_pre::{PreChain, RGB224_BYTES};
use std::path::Path;
use std::time::{Duration, Instant};

pub const WIDTH: u32 = cv_camera::WIDTH;
pub const HEIGHT: u32 = cv_camera::HEIGHT;
/// EMA of the six SVDLUT parameter tensors (`Enhancer._smooth`).
pub const SVDLUT_EMA: f32 = 0.8;
/// After an NPU error a fresh NPU context is opened after this long, doubling up to `NPU_RETRY_MAX`.
const NPU_RETRY_FIRST: Duration = Duration::from_secs(1);
const NPU_RETRY_MAX: Duration = Duration::from_secs(30);
const NPU_FIX: &str = "build and install the NPU design with ./build-npu.sh (in the ClearVideo checkout), or set \
                       enhance = false (--enhance false) for the bypass";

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
    /// face). The last good SVDLUT tables are kept for an NPU outage.
    pub fn reset(&mut self) {
        if let Some(e) = &mut self.enhance {
            e.pre.reset();
            e.post.reset();
            e.svdlut.reset();
            e.face.reset();
        }
    }

    /// Switches the pre-chain's noise reduction and the post-chain to `look` from the next frame (no state is reset;
    /// the EMAs ramp, the MCTF history carries over). The bypass has no look to apply.
    pub fn set_look(&mut self, look: &Look) {
        if let Some(e) = &mut self.enhance {
            e.pre.set_denoise(look.denoise_params());
            e.post.set_look(&look.params());
        }
    }

    /// The NPU is in an outage: frames are post-processed with the last good tables and face box.
    pub fn npu_down(&self) -> bool {
        self.enhance.as_ref().is_some_and(|e| e.npu.down)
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
        match &mut self.enhance {
            None => out.convert(gpu, img).map_err(FrameError::Fatal),
            Some(e) => {
                e.frame(gpu, img, ts_ns, &out).map_err(FrameError::Fatal)?;
                Ok(out.packed())
            }
        }
    }

    pub fn timings(&self) -> Timings<'_> {
        let decode = self.decoder.timings();
        match &self.enhance {
            None => Timings { decode, pre: None, post: None, backbone_ms: None, face_ms: None },
            Some(e) => Timings {
                decode,
                pre: Some(e.pre.timestamps()),
                post: Some(e.post.timings()),
                backbone_ms: e.backbone_ms,
                face_ms: e.face_ms,
            },
        }
    }

    /// The AE primary's face box in use (None in the bypass, or without a face).
    pub fn face(&self) -> Option<[u32; 4]> {
        self.enhance.as_ref().and_then(|e| e.face.primary_rect())
    }

    /// The NPU install directory the engine pinned at start (None in the bypass).
    pub fn npu_dir(&self) -> Option<&Path> {
        self.enhance.as_ref().map(|e| e.npu.npu.dir())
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
        })
    }

    /// The SVDLUT tables of the last frame: gtab, ltab, bias (None in the bypass).
    pub fn tables(&self) -> Option<(&[f32], &[f32], [f32; 3])> {
        self.enhance.as_ref().map(|e| e.svdlut.tables())
    }
}

struct Enhance {
    pre: PreChain,
    post: PostChain,
    svdlut: Svdlut,
    npu: NpuLink,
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
}

impl Enhance {
    fn new(gpu: &Gpu) -> Result<Enhance> {
        let (npu, svdlut) = NpuLink::open()?;
        Ok(Enhance {
            pre: PreChain::new(gpu)?,
            post: PostChain::new(gpu)?,
            svdlut,
            npu,
            face: FaceTracker::default(),
            tables: false,
            sigma: 0.0,
            scene_p95: 1.0,
            face_used: None,
            detection: None,
            backbone_ms: None,
            face_ms: None,
        })
    }

    fn frame(&mut self, gpu: &Gpu, input: &Image, ts_ns: u64, out: &PackOut) -> Result<()> {
        let pre = self.pre.run(gpu, input)?;
        // The prototype's `tracker.observe(faces_of(f))` before the stages run: this frame already uses the new boxes.
        self.face.tick(ts_ns, !self.npu.down);
        self.face_ms = None;
        let mut ran = false;
        if self.face.due()
            && let Some((faces, ms)) = self.npu.dispatch(self.tables, |npu| npu.face(pre.face_luma))?
        {
            self.face.observe(faces.as_slice());
            (ran, self.face_ms) = (true, Some(ms));
        }
        self.face.settle();
        // The primary's detection score, if this round matched it.
        self.detection = ran.then(|| self.face.primary().and_then(|p| self.face.slots()[p].as_ref()?.score()));
        self.backbone_ms = None;
        if let Some((feat, ms)) = self.npu.dispatch(self.tables, |npu| npu.backbone(pre.rgb224))? {
            self.svdlut.update(&feat, SVDLUT_EMA);
            self.tables = true;
            self.backbone_ms = Some(ms);
        }
        self.sigma = pre.sigma;
        self.scene_p95 = pre.scene_p95;
        self.face_used = self.face.primary_rect();
        let faces = self.face.post_faces();
        self.face.advance();
        let (gtab, ltab, bias) = self.svdlut.tables();
        let params = PostParams { gtab, ltab, bias, faces, sigma: pre.sigma, scene_p95: pre.scene_p95 };
        self.post.run_packed(gpu, pre.image, &params, out)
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
}
