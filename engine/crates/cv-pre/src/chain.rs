//! `PreChain`: `AdaptiveDenoise` (bench/chains.py) per frame, plus the NPU inputs.

use crate::calib::{Calib, HIST_BYTES, band_results};
use crate::stages::{
    Analysis224, BandStats, Deblock, DenoiseParams, FACE_BYTES, FaceLuma, Flow, FlowGate, FlowPyramid, FlowWarp,
    MctfClean, RGB224_BYTES, ScenePercentile, Sigma,
};
use anyhow::{Result, ensure};
use cv_gpu::{Buffer, Fmt, Gpu, Image, Mem, Timestamps};

/// Word slots of the scalar buffer the shaders write and read.
const SIGMA_DEBLOCK: u32 = 0; // + 1: the deblock threshold t
const SIGMA_PUBLISHED: u32 = 2; // + 1: unused threshold
/// The scene brightness the face lift fades out with: the p95 of the deblocked luma at stride 8.
const SCENE_QUANTILE: f64 = 0.95;

/// One frame's pre-chain results. Valid until the next `run`.
pub struct PreOut<'a> {
    /// Pre-chain output, unclipped (Rgba16f).
    pub image: &'a Image,
    /// 224 * 224 * 3 u8 HWC: the backbone input.
    pub rgb224: &'a [u8],
    /// 640 * 360 u8: the stretched face-detection input, from the decoded input.
    pub face_luma: &'a [u8],
    /// sigma_med after this frame's calibration (the first frame: the deblock sigma).
    pub sigma: f32,
    /// np.percentile(y[::8, ::8], 95) of the deblocked luma y (sRGB [0, 1]), on every frame including the first: the
    /// scene's brightness, for the face lift's fade in very dark scenes.
    pub scene_p95: f32,
}

/// The pre-chain: owns the calibration state, the history (MCTF blend before the guided clean, deblocked y, y8 with
/// its flow pyramid and the gate's half-resolution luma, double-buffered so nothing is copied or rebuilt) and every
/// intermediate image.
///
/// Per frame, two submissions: deblock, the scene p95, face luma, the half-resolution luma, y8's flow pyramid, flow,
/// the flow significance gate, warp and band statistics; then, after the CPU calibration update from the band
/// histograms, MCTF, guided clean and the 224² backbone input. The warp and the MCTF use the gated flow. The first
/// frame (after `new` or `reset`) only deblocks, builds its pyramid and returns x.
pub struct PreChain {
    w: u32,
    h: u32,
    deblock: Deblock,
    sigma_st: Sigma,
    flow: Flow,
    gate: FlowGate,
    scene: ScenePercentile,
    warp: FlowWarp,
    bands: BandStats,
    mctf: MctfClean,
    an224: Analysis224,
    face: FaceLuma,

    calib: Calib,
    denoise: DenoiseParams,
    first: bool,
    /// Index of this frame's slot in the double-buffered history images; the other one is the history.
    cur: usize,
    y: [Image; 2],
    y8: [Image; 2],
    /// The flow pyramid of each y8.
    pyr: [FlowPyramid; 2],
    blend: [Image; 2],
    /// The 2x2 mean of y8 in DN (R32f, the flow's size), the gate's c and p.
    half: [Image; 2],
    flow_img: Image,
    /// `flow_img` after the significance gate, at 960x540: what the warp and the MCTF read.
    flow_gated: Image,
    /// At the calibration sample y[::2, ::2] only.
    warped_y: Image,
    d: Image,
    pre: Image,
    scal: Buffer,
    hist: Buffer,
    rgb224: Buffer,
    face_luma: Buffer,

    deblock_sigma: f32,
    deblock_t: f32,
    ts: [Option<Timestamps>; 2],
}

impl PreChain {
    /// A 1920x1080 pre-chain (the face-detection input needs exactly 3x 640x360).
    pub fn new(gpu: &Gpu) -> Result<PreChain> {
        PreChain::with_size(gpu, 1920, 1080)
    }

    fn with_size(gpu: &Gpu, w: u32, h: u32) -> Result<PreChain> {
        let img = |f: Fmt| gpu.image(w, h, f);
        let half = || gpu.image(w / 2, h / 2, Fmt::R8u);
        let (fw, fh) = Flow::output_size(w, h);
        let (gw, gh) = FlowGate::output_size(w, h);
        let (sw, sh) = FlowWarp::warped_y_size(w, h);
        let flow = Flow::new(gpu, w, h)?;
        Ok(PreChain {
            w,
            h,
            deblock: Deblock::new(gpu, w, h)?,
            sigma_st: Sigma::new(gpu, w, h)?,
            pyr: [flow.new_pyramid(gpu)?, flow.new_pyramid(gpu)?],
            flow,
            gate: FlowGate::new(gpu, w, h)?,
            scene: ScenePercentile::new(gpu, w, h)?,
            warp: FlowWarp::new(gpu, w, h)?,
            bands: BandStats::new(gpu, w, h)?,
            mctf: MctfClean::new(gpu, w, h)?,
            an224: Analysis224::new(gpu)?,
            face: FaceLuma::new(gpu)?,
            calib: Calib::default(),
            denoise: DenoiseParams::default(),
            first: true,
            cur: 0,
            y: [img(Fmt::R32f)?, img(Fmt::R32f)?],
            y8: [half()?, half()?],
            half: [gpu.image(fw, fh, Fmt::R32f)?, gpu.image(fw, fh, Fmt::R32f)?],
            blend: [img(Fmt::Rgba16f)?, img(Fmt::Rgba16f)?],
            flow_img: gpu.image(fw, fh, Fmt::Rg32f)?,
            flow_gated: gpu.image(gw, gh, Fmt::Rg32f)?,
            warped_y: gpu.image(sw, sh, Fmt::R32f)?,
            d: img(Fmt::R16f)?,
            pre: img(Fmt::Rgba16f)?,
            scal: gpu.buffer(16, Mem::Readback)?,
            hist: gpu.buffer(HIST_BYTES, Mem::Readback)?,
            rgb224: gpu.buffer(RGB224_BYTES, Mem::Readback)?,
            face_luma: gpu.buffer(FACE_BYTES, Mem::Readback)?,
            deblock_sigma: 0.0,
            deblock_t: 0.0,
            ts: [None, None],
        })
    }

    /// Switches the denoise to `look` from the next frame (the state is kept, `reset` does not undo it). The default
    /// is `DenoiseParams::default()`, the shipped look.
    pub fn set_denoise(&mut self, look: DenoiseParams) {
        self.denoise = look;
    }

    /// Back to the initial state: the next frame is a first frame, the calibration starts over.
    pub fn reset(&mut self) {
        self.calib = Calib::default();
        self.first = true;
    }

    pub fn run(&mut self, gpu: &Gpu, input: &Image) -> Result<PreOut<'_>> {
        ensure!(
            input.width() == self.w && input.height() == self.h && input.format() == Fmt::Rgba16f,
            "PreChain input: {}x{} {:?}, expected {}x{} Rgba16f",
            input.width(),
            input.height(),
            input.format(),
            self.w,
            self.h
        );
        let (c, p) = (self.cur, self.cur ^ 1);
        let first = self.first;
        // The first frame's x is its own history (prev_out = x): deblock writes it straight into the history slot.
        // Later frames have no x image: the MCTF computes x from the input and y.
        let x = first.then_some(&self.blend[c]);

        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        self.sigma_st.input(&mut cmd, input, &self.calib.nlf, &self.scal, SIGMA_DEBLOCK)?;
        cmd.timestamp("sigma");
        self.deblock.record(&mut cmd, input, &self.scal, SIGMA_DEBLOCK + 1, &self.y[c], x, &self.y8[c])?;
        cmd.timestamp("deblock");
        self.scene.record(&mut cmd, &self.y[c])?;
        cmd.timestamp("scene_p95");
        self.face.record(&mut cmd, input, &self.face_luma)?;
        cmd.timestamp("face_luma");
        self.gate.record_half(&mut cmd, &self.y8[c], &self.half[c])?;
        cmd.timestamp("half_mean");
        // Every frame's pyramid, the first's too: the next frame's previous pyramid.
        self.flow.pyramid(&mut cmd, &self.y8[c], &self.pyr[c])?;
        if first {
            self.an224.record(&mut cmd, &self.blend[c], &self.rgb224)?;
            cmd.timestamp("analysis224");
            self.ts = [Some(cmd.submit_wait()?), None];
            let (sigma, t) = self.read_scalar(SIGMA_DEBLOCK);
            (self.deblock_sigma, self.deblock_t) = (sigma, t);
            let scene_p95 = self.scene.percentile(SCENE_QUANTILE)?;
            self.first = false;
            self.cur = p;
            return Ok(PreOut {
                image: &self.blend[c],
                rgb224: self.rgb224.mapped(),
                face_luma: self.face_luma.mapped(),
                sigma,
                scene_p95,
            });
        }
        self.flow.record(&mut cmd, &self.y8[c], &self.pyr[c], &self.y8[p], &self.pyr[p], &self.flow_img)?;
        cmd.timestamp("flow");
        // The NLF before this frame's calibration (the update below).
        self.gate.record(&mut cmd, &self.flow_img, &self.half[p], &self.half[c], &self.calib.nlf, &self.flow_gated)?;
        cmd.timestamp("flow_gate");
        self.warp.record(
            &mut cmd,
            &self.blend[p],
            &self.y[p],
            &self.y[c],
            &self.flow_gated,
            &self.warped_y,
            &self.d,
        )?;
        cmd.timestamp("flow_warp");
        self.bands.record(&mut cmd, &self.y[c], &self.warped_y, &self.d, &self.hist)?;
        cmd.timestamp("band_stats");
        let t1 = cmd.submit_wait()?;
        let scene_p95 = self.scene.percentile(SCENE_QUANTILE)?;

        let bands = band_results(self.hist.mapped());
        self.calib.update(&bands);
        (self.deblock_sigma, self.deblock_t) = self.read_scalar(SIGMA_DEBLOCK);

        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        self.sigma_st.luma(&mut cmd, &self.y[c], &self.calib.nlf, &self.scal, SIGMA_PUBLISHED)?;
        cmd.timestamp("sigma");
        self.mctf.record(
            &mut cmd,
            input,
            &self.y[c],
            &self.blend[p],
            &self.flow_gated,
            &self.d,
            &self.calib.rej,
            &self.denoise,
            &self.scal,
            SIGMA_PUBLISHED,
            &self.blend[c],
            &self.pre,
        )?;
        cmd.timestamp("guided_out");
        self.an224.record(&mut cmd, &self.pre, &self.rgb224)?;
        cmd.timestamp("analysis224");
        self.ts = [Some(t1), Some(cmd.submit_wait()?)];
        let sigma = self.read_scalar(SIGMA_PUBLISHED).0;
        self.cur = p;
        Ok(PreOut {
            image: &self.pre,
            rgb224: self.rgb224.mapped(),
            face_luma: self.face_luma.mapped(),
            sigma,
            scene_p95,
        })
    }

    fn read_scalar(&mut self, slot: u32) -> (f32, f32) {
        let m = self.scal.mapped();
        let at = |i: usize| f32::from_le_bytes(m[4 * i..4 * i + 4].try_into().unwrap());
        (at(slot as usize), at(slot as usize + 1))
    }

    /// The calibration state after the last frame.
    pub fn calib(&self) -> &Calib {
        &self.calib
    }

    /// The deblock sigma_med (NLF before the last frame's calibration) and threshold t of the last frame.
    pub fn deblock_sigma_t(&self) -> (f32, f32) {
        (self.deblock_sigma, self.deblock_t)
    }

    /// GPU timestamps of the last frame's submissions (the first frame has one).
    pub fn timestamps(&self) -> &[Option<Timestamps>; 2] {
        &self.ts
    }
}
