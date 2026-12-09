#!/usr/bin/env python3
"""Golden fixtures for the ClearVideo engine: every stage's inputs, outputs and scalar
state of the shipped chain (bench/chains.py) on the recorded takes. The engine's ports
(cv-pre, cv-post, cv-npu, the NPU oracle) are tested against these.

    P=~/.cache/clearvideo/venv/bin/python
    $P bench/golden.py [--take X] [--force]   render the fixtures (2 passes, ~8 min per take)
    $P bench/golden.py --check [--take X]     frame-30 metrics per take, from the stored arrays
    $P bench/golden.py --look room=-2,face=1,color=2,sharpness=1,warmth=2 [--take X] [--frames N] [--out DIR] [--force]
                                              one small non-default-look fixture (see "Look fixture")
    $P bench/golden.py --look denoise=-2 --frames 20      the pre-chain look fixtures (also denoise=2), same options

    import golden; g = golden.load("20261206-143831")      # numpy only; no cv2/torch import
    g.seq("feat")                 (N, 512) float32 memmap        g.spatial(10, "flow")  (H, W, 2) memmap
    g["f10/flow"]                 same, by full name             g.packets()            list of JPEG bytes
    golden.psnr(a, b), golden.max_abs(a, b), golden.metrics(frames_u8, face)

Setup (every take): clip `tuned_flat`, source frames START=5 .. 5+N-1 (the dark take `dark-20261208-015240`:
STARTS, frames 300-359, inside its still segment), fresh state, shipped chain,
face detection on processed frames 0, 2, 4, ... (chains.FACE_EVERY, 15 Hz; the face box is `chains.FaceTrack`'s
smoothed box and holds in between).
**N = min(60, frames available after the first frame)**: the recordings hold 60 / 74 / 61 frames, so N is 55 for
`20261206-143831`, 60 for `20261206-145214` and 56 for `empty-window`; the dark take has 1231, so N is 60.
Always read N from index.json.

Layout, `~/.cache/clearvideo/golden/<take>/` (regenerable; never commit):
    <take>.mjpeg     the N JPEG packets of those frames, concatenated, byte-exact copies of the .mkv packets
                     (ffmpeg -c:v copy). ffmpeg-decoding it to rgb24 equals `chains.read_frames` (verified at
                     render time). Each packet is a baseline 4:2:2 JPEG (SOI, DQT, ... with DHT tables, no JFIF
                     APP0). Packet boundaries: `packet_sizes`
    index.json       {take, chain, clip, start, frames (=N), width, height, spatial_frames, motion_frame,
                      mjpeg, packet_sizes, complete, metrics30, pre_noise_mean, arrays: [...]}
                      arrays[i] = {name, dtype, shape, file, first_frame | frame}; `complete` is false until
                      the render has finished (arrays may still be missing).
    <name>.bin       raw little-endian row-major (C order) array, no header, the file names are the array names
                     with "/" replaced by "." (seq/<name> is `<name>.bin`; f10/flow is `f10.flow.bin`)

dtype names are numpy's: uint8, int32, float16 (IEEE half), float32, float64. NaN = "not available" (no face,
state not initialised, band skipped). Python-float scalars are float64; per-band state arrays are float32,
as in the prototype.

Colour: working images are sRGB-encoded float RGB, **not clipped** between stages, row-major H x W x 3, H=1080,
W=1920, channel order R, G, B. Single-channel images are H x W. Pixel (x, y) is [y, x].

== Sequence arrays (all N frames; first axis = frame) =============================================
Row r of an array with first_frame = f is processed frame f + r; the ones with first_frame = 1 are the arrays
frame 0 does not have (it has no history, flow or calibration), so they have N-1 rows.
"before" = state at the start of the frame, "after" = at its end.

Pre-chain (AdaptiveDenoise; B1's state semantics):
    deblock_sigma   (N,)    f8  sigma_med from the NLF *before* this frame's calibration (the deblock sigma)
    deblock_t       (N,)    f8  max(3 * deblock_sigma, 0.01)
    sigma           (N,)    f8  the published sigma_med (NLF after calibration; frame 0: = deblock_sigma)
    nlf_before, rej_before, nlf_after, rej_after   (N, 8) f4   noise-level / rejection scale per luma band
    seen_before, seen_after                         (N, 8) i4   calibration counters
                    ("after" includes the interpolation of never-seen bands; frame 0: after = before)
    band_count      (N-1, 8) i4  flat pixels per luma band in the calibration sample (updates when >= 2000)
    band_s          (N-1, 8) f8  s = max(1.4826*MAD/sqrt(2), 0.0015) of y - warped_y, NaN where skipped
    band_dmed       (N-1, 8) f8  median(d) over the band's flat pixels (before the clip to [0.8, 2] * nlf), NaN skipped
    flow_mag_mean   (N-1,)  f8  mean |flow| in pixels (1080p) of the gated flow, the motion-frame criterion
    flow_keep       (N-1,)  f8  fraction of the 480x270 flow vectors the significance gate kept (chains.AdaptiveDenoise._flow)
    scene_p95       (N,)    f8  np.percentile(y[::8, ::8], 95) of the deblocked luma (sRGB [0, 1]), on every frame: the
                                brightness the face lift fades out with
    pre_noise       (N-1,)  f8  frame_noise between consecutive pre outputs, each converted to u8 as run_chain
                                converts the final output ((clip(x,0,1)*255+0.5) -> u8, luma via LUMA)

Backbone (enhance_lut.SVDLUT, PPR10K retoucher enhance_lut.SHIPPED_RETOUCHER, ResNet-18):
    an224_f32       (N,224,224,3) f4  the backbone input: bilinear, align_corners=False, antialias=False,
                                      from the unclipped pre output; **HWC** (torch's tensor is CHW)
    an224_u8        (N,224,224,3) u1  the NPU transport: (clip(an224_f32,0,1)*255+0.5) truncated, HWC
    feat            (N,512)   f4      backbone output (fc = Identity)
    pred_lut (N,3,3,33,33)  pred_lw (N,3,3)  pred_lb (N,3)  pred_grid (N,6,3,17,17)  pred_gw (N,2,9)  pred_gb (N,2,3)
                    f4  the six tensors `_predict` returns, before the EMA
    ema_lut, ema_lw, ema_lb, ema_grid, ema_gw, ema_gb   same shapes: after `_smooth` (EMA 0.8; frame 0 = pred_*)
    gtab            (N,3,3,17,17) f4  [c][k][v][u]: k 0=(x,y) 1=(x,ch) 2=(y,ch); axes [second][first]; folded from ema_*
    ltab            (N,3,3,33,33) f4  [c][pair][v][u]: pair rg, rb, gb (=lut * lw); the tensors of `_transform`
    bias            (N,3)     f4      lb + sum of gb per colour
                    The tables are computed here by calling SVDLUT's `_analysis`, `backbone`, `_head`, `_smooth`
                    and the folding of `_transform`; the render asserts that `_transform` fed with them reproduces
                    the chain's SVDLUT output bit-exactly on every frame.

Post-chain scalars:
    face_present    (N,)  u1    a face box is in use (the prototype's `face`: `chains.FaceTrack` fed with the detection of
                                frames 0, 2, 4, ...: a One Euro filter, held between detections and through misses)
    face_box        (N,4) i4    x, y, w, h in 1080p, the filtered box rounded and clipped; 0 when absent
    face_core_median (N,) f8    median of the linear-light luma of the face core (inner 60%); NaN without a face
    anchor_p95, anchor_k_raw, anchor_k_before, anchor_k_after  (N,) f8  linear-luma p95 and exposure EMA
    log_gain_before, log_gain_after   (N,) f8   FaceTone's EMA'd log gain; NaN = uninitialised (no face yet)
    toe_pct         (N,)  f8    0.5th percentile of the luma at stride 8 of the fused anchor / face-tone / saturation output
                                (with or without a face; this frame's measurement)
    toe_bp_before, toe_bp_after (N,) f8   ShadowToe's EMA'd black point (NaN before frame 0)
    toe_b           (N,)  f8    min(bp_after, 0.6 * pivot); the toe is active iff toe_active (b > 0.03)
    toe_active      (N,)  u1
    sharp_thr       (N,)  f8    AdaptiveSharpen threshold max(1.5 * sigma, 1e-3)
    face_fade       (N,)  f8    the face lift's fade, smoothstep((scene_p95 - 0.15) / 0.25): the largest gain is
                                exp(log(max_gain) * face_fade); 1 in a lit scene, below 0.05 in the dark take

Face detection (runs on the *decoded input*, every frame here, not only at 15 Hz; the `det_*` arrays are the raw
detections, the face box in use is `face_box`):
    det_gray        (N,360,640) u1  cv2 RGB2GRAY, INTER_AREA to 640x360
    det_stretch     (N,)        f4  255 / max(p99.5 of det_gray, 16), the stretch factor (float32 multiply)
    det_luma        (N,360,640) u1  min(det_gray * det_stretch, 255) rounded half up: B1's FaceLuma reference
                                    (extra to the plan; the YuNet input itself is the unrounded float)
    yunet_cls_{8,16,32}   (N,6400|1600|400,1) f4   raw ORT outputs (landmarks excluded; the graph applies its sigmoids)
    yunet_obj_{8,16,32}   (N,6400|1600|400,1) f4
    yunet_bbox_{8,16,32}  (N,6400|1600|400,4) f4
    det_found       (N,)  u1    best score >= 0.6
    det_box         (N,4) i4    1080p x, y, w, h of camera_probe.detect_face; 0 if not found
    det_score       (N,)  f8    detect_face's score (rounded to 3 decimals)
    det_raw         (N,5) f8    best score over the three strides (unrounded), centre x, y, width, height in
                                640x360 pixels; NaN boxes when no anchor scored > 0
    (the YuNet input is the 1x3x640x640 tensor: det_gray stretched, replicated into 3 channels, zero below row 360)

Output metrics (final u8 output of every frame, exactly run_chain's):
    out_face_luma   (N,)  f8   mean luma of the face core in the final u8 frame, with this frame's face; NaN without
    out_clipped_pct (N,)  f8   % of pixels with max(R,G,B) >= 254
    out_p           (N,3) f8   p1, p50, p99 of luma[::4, ::4]
    out_noise       (N-1,) f8  frame_noise between consecutive final outputs
    `metrics30` in index.json = golden.metrics(first 30 outputs, face of frame 29); `--check` re-derives it from these.

== Spatial fixtures (4 processed frames per take: 0, 1, 10 and the highest-motion frame) ===========
Names `f<NN>/<name>`, NN = the processed frame, zero padded. `motion_frame` = the frame with the largest
flow_mag_mean, or the next largest if that is 0, 1 or 10 (rendered: 9 / 54 / 31). Only take 20261206-145214 has real
motion there (the ceiling fan: mean |flow| 8 px, p99 117 px); on the other two the mean is 0.3-0.6 px. All float16
unless stated; full resolution.
    RGB (H,W,3):  in        decoded input / 255 (what the first stage sees)
                  x         deblocked RGB
                  prev_out  history: the previous MCTF blend (before the guided clean)          [frame >= 1]
                  warped    prev_out warped by the flow (bilinear, border replicate)               [frame >= 1]
                  mctf      x + w * (warped - x), before the guided clean                           [frame >= 1]
                  pre       the pre-chain output = SVDLUT's input (frame 0: = x)
                  svdlut    SVDLUT output (clamped to [0,1])
                  facetone  fused anchor, face-only gain and saturation output
                  toe       ShadowToe output (= facetone when the toe is inactive)
                  final     AdaptiveSharpen output, the float image before the final u8 conversion
    Gray (H,W):   y         deblocked luma (OpenCV YCrCb Y, [0,1]); float32 (the calibration's flat-pixel statistics
                            are sensitive to a half-precision lattice: with the gated flow most of a still scene
                            warps by exactly zero, so prev_y must be the exact history)
                  prev_y    history luma (deblocked y of the previous frame), float32               [frame >= 1]
                  warped_y  prev_y warped by the flow, float32                                      [frame >= 1]
                  d         7x7 Gaussian of |warped @ LUMA - y|, float16                            [frame >= 1]
                  w         0.85 * exp(-(d / (4 * scale))^2) MCTF weight                            [frame >= 1]
    uint8 (H/2,W/2): y8     INTER_AREA half-resolution of trunc(y * 255): the optical-flow input
                  prev_y8   the previous frame's y8                                                 [frame >= 1]
    float32 (H,W,2): flow   (dx, dy) in 1080p pixels, current -> previous: the sample position in the
                            previous frame is (x + dx, y + dy); DIS gated by the significance test (vectors the
                            motion does not explain better than chance are zero)  [frame >= 1]
Frame 0 has none of the [frame >= 1] arrays; the temporal-stage tests skip it.

== Look fixture ===================================================================================
`--look room=R,face=F,color=C,sharpness=S,warmth=W,denoise=D` (steps -2..2, missing = 0; chains.LOOK) renders the
same chain with `AdaptiveDenoise(look=look)`, `MafTone(look)` and `AdaptiveSharpen(look=look)` into
`~/.cache/clearvideo/golden-look/<take>/` (default take `20261206-145214`, 10 frames: the frames are the take's first
ones, so everything above holds with N = 10, face detection on frames 0, 2, ... and the box filter as above). Layout
and arrays are the same, except that only frames 0, 1 and N-1 have spatial fixtures, there is no `motion_frame`, and
the spatial arrays are those of the chain the look moves: for the post-chain steps (all but `denoise`) `pre`, `svdlut`,
`facetone`, `toe`, `final`; for a non-zero `denoise` the pre-chain's `in`, `x`, `prev_out`, `warped`, `mctf`, `pre`,
`y`, `prev_y`, `warped_y`, `d`, `w`, `y8`, `prev_y8`, `flow` (as above). index.json adds
`look`: {"steps": {room, face, color, sharpness, warmth, denoise}, "params": chains.look_params(steps), "denoise":
chains.denoise_params(steps)}: the anchor target and floor, the face target and its largest gain, the saturation, the
sharpen amount and the linear white-balance gains, and the MCTF history cap a_max, the luma eps factor k (eps = (k
sigma)^2) and the blend base b the engine has to derive from the steps.
The anchor, face-gain and toe EMAs and the pre-chain's calibration start fresh at frame 0 and run under that look
throughout. A look that moves only `denoise` goes to `~/.cache/clearvideo/golden-denoise/<m|p><|step|>/<take>/` by
default (m2 = -2, p2 = +2): the engine's cv-pre tests read those two, rendered with `--frames 20` so that the
calibration after frame 10 is compared too.
"""
import argparse
import functools
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

GOLDEN = Path.home() / ".cache/clearvideo/golden"
GOLDEN_LOOK = Path.home() / ".cache/clearvideo/golden-look"
LOOK_TAKE, LOOK_FRAMES = "20261206-145214", 10
LOOK_SPATIAL = ("pre", "svdlut", "facetone", "toe", "final")
PRE_SPATIAL = ("in", "x", "prev_out", "warped", "mctf", "pre", "y", "prev_y", "warped_y", "d", "w", "y8", "prev_y8", "flow")
GOLDEN_DENOISE = Path.home() / ".cache/clearvideo/golden-denoise"
CLIPS = Path.home() / ".local/share/clearvideo/clips"
DARK = "dark-20261208-015240"
TAKES = ("20261206-143831", "20261206-145214", "empty-window", DARK)
# The synthetic multi-face takes (bench/multiface_synth.py): their `events.json` names the frames and the spatial window.
MULTI = ("multi-synth-a", "multi-synth-b", "multi-synth-c")
MULTI_SPATIAL = ("pre", "final")
CLIP, START, FRAMES = "tuned_flat", 5, 60
# The dark take is rendered from the middle of its still segment (it is still 0-15 s; the head moves 15-30 s), source frames 300-359
# (10-12 s): its first seconds hold the camera's exposure settling. Every other take starts at START.
STARTS = {DARK: 300}
SPATIAL_FIXED = (0, 1, 10)
W, H = 1920, 1080
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# name, dtype, per-frame shape, first_frame
_PRE = [("deblock_sigma", "float64", (), 0), ("deblock_t", "float64", (), 0), ("sigma", "float64", (), 0)]
_PRE += [(f"{n}_{w}", dt, (8,), 0) for w in ("before", "after")
         for n, dt in (("nlf", "float32"), ("rej", "float32"), ("seen", "int32"))]
_PRE += [("band_count", "int32", (8,), 1), ("band_s", "float64", (8,), 1), ("band_dmed", "float64", (8,), 1),
         ("flow_mag_mean", "float64", (), 1), ("flow_keep", "float64", (), 1), ("pre_noise", "float64", (), 1),
         ("scene_p95", "float64", (), 0)]
_PRED = (("lut", (3, 3, 33, 33)), ("lw", (3, 3)), ("lb", (3,)), ("grid", (6, 3, 17, 17)), ("gw", (2, 9)), ("gb", (2, 3)))
_BACKBONE = [("an224_f32", "float32", (224, 224, 3), 0), ("an224_u8", "uint8", (224, 224, 3), 0),
             ("feat", "float32", (512,), 0)]
_BACKBONE += [(f"{p}_{n}", "float32", s, 0) for p in ("pred", "ema") for n, s in _PRED]
_BACKBONE += [("gtab", "float32", (3, 3, 17, 17), 0), ("ltab", "float32", (3, 3, 33, 33), 0), ("bias", "float32", (3,), 0)]
_POST = [("face_present", "uint8", (), 0), ("face_box", "int32", (4,), 0), ("face_core_median", "float64", (), 0),
         ("anchor_p95", "float64", (), 0), ("anchor_k_raw", "float64", (), 0),
         ("anchor_k_before", "float64", (), 0), ("anchor_k_after", "float64", (), 0),
         ("log_gain_before", "float64", (), 0), ("log_gain_after", "float64", (), 0), ("toe_pct", "float64", (), 0),
         ("toe_bp_before", "float64", (), 0), ("toe_bp_after", "float64", (), 0), ("toe_b", "float64", (), 0),
         ("toe_active", "uint8", (), 0), ("sharp_thr", "float64", (), 0), ("face_fade", "float64", (), 0)]
_YUNET = {8: 6400, 16: 1600, 32: 400}
_DET = [("det_gray", "uint8", (360, 640), 0), ("det_stretch", "float32", (), 0), ("det_luma", "uint8", (360, 640), 0)]
_DET += [(f"yunet_{k}_{s}", "float32", (n, c), 0) for s, n in _YUNET.items() for k, c in (("cls", 1), ("obj", 1), ("bbox", 4))]
_DET += [("det_found", "uint8", (), 0), ("det_box", "int32", (4,), 0), ("det_score", "float64", (), 0),
         ("det_raw", "float64", (5,), 0)]
_OUT = [("out_face_luma", "float64", (), 0), ("out_clipped_pct", "float64", (), 0), ("out_p", "float64", (3,), 0),
        ("out_noise", "float64", (), 1)]
# the multi-face arrays, (N, 4) per slot (chains.FACE_SLOTS): det_* are this frame's detection (every frame), mf_* the
# tracker's slots as the post-chain used them
_MF = [("det_count", "uint8", (), 0), ("det_above", "int32", (), 0), ("det_faces_box", "int32", (4, 4), 0),
       ("det_faces_score", "float64", (4,), 0),
       ("mf_present", "uint8", (4,), 0), ("mf_id", "int32", (4,), 0), ("mf_box", "int32", (4, 4), 0),
       ("mf_state", "uint8", (4,), 0), ("mf_ramp", "float64", (4,), 0), ("mf_score", "float64", (4,), 0),
       ("mf_median", "float64", (4,), 0), ("mf_lg_before", "float64", (4,), 0), ("mf_lg_after", "float64", (4,), 0),
       ("mf_primary", "int32", (), 0), ("mf_primary_id", "int32", (), 0), ("mf_switch", "uint8", (), 0),
       ("mf_out_luma", "float64", (4,), 0)]
SEQ = {n: (dt, shape, ff) for n, dt, shape, ff in _PRE + _BACKBONE + _POST + _DET + _OUT + _MF}

# name, dtype, shape, needs history (absent on frame 0)
_RGB, _GRAY, _HALF = (H, W, 3), (H, W), (H // 2, W // 2)
SPATIAL = [("in", "float16", _RGB, False), ("x", "float16", _RGB, False), ("prev_out", "float16", _RGB, True),
           ("warped", "float16", _RGB, True), ("mctf", "float16", _RGB, True), ("pre", "float16", _RGB, False),
           ("svdlut", "float16", _RGB, False), ("facetone", "float16", _RGB, False), ("toe", "float16", _RGB, False),
           ("final", "float16", _RGB, False), ("y", "float32", _GRAY, False), ("prev_y", "float32", _GRAY, True),
           ("warped_y", "float32", _GRAY, True), ("d", "float16", _GRAY, True), ("w", "float16", _GRAY, True),
           ("y8", "uint8", _HALF, False), ("prev_y8", "uint8", _HALF, True), ("flow", "float32", (H, W, 2), True)]


# --- loader and comparators (numpy only) ----------------------------------------------------------
def _file(name):
    return name.replace("/", ".") + ".bin"


class Golden:
    """One take's fixtures. Arrays are read-only memmaps."""

    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / "index.json").read_text())
        self.entries = {e["name"]: e for e in self.meta["arrays"]}
        self.n = self.meta["frames"]
        self.spatial_frames = self.meta["spatial_frames"]

    def __contains__(self, name):
        return name in self.entries

    def __getitem__(self, name):
        e = self.entries[name]
        return np.memmap(self.root / e["file"], dtype=e["dtype"], mode="r", shape=tuple(e["shape"]))

    def seq(self, name):
        return self[name]

    def spatial(self, frame, name):
        return self[f"f{frame:02d}/{name}"]

    def face(self, i):
        """The face box in use at processed frame i as (x, y, w, h), or None: the AE primary's."""
        return tuple(int(v) for v in self.seq("face_box")[i]) if self.seq("face_present")[i] else None

    def faces(self, i):
        """The tracker's slots at processed frame i: [{slot, id, box, state, ramp, median, lg_after, out_luma}] for the
        slots in use, and the primary's slot (None without one)."""
        s = {k: self.seq(k)[i] for k in ("mf_present", "mf_id", "mf_box", "mf_state", "mf_ramp", "mf_median",
                                         "mf_lg_after", "mf_out_luma", "mf_primary")}
        return [{"slot": k, "id": int(s["mf_id"][k]), "box": tuple(int(v) for v in s["mf_box"][k]),
                 "state": int(s["mf_state"][k]), "ramp": float(s["mf_ramp"][k]), "median": float(s["mf_median"][k]),
                 "lg_after": float(s["mf_lg_after"][k]), "out_luma": float(s["mf_out_luma"][k])}
                for k in range(4) if s["mf_present"][k]], (int(s["mf_primary"]) if s["mf_primary"] >= 0 else None)

    def packets(self):
        data = (self.root / self.meta["mjpeg"]).read_bytes()
        out, pos = [], 0
        for size in self.meta["packet_sizes"]:
            out.append(data[pos:pos + size])
            pos += size
        return out

    def decode(self):
        """All N frames, ffmpeg-decoded from the .mjpeg to rgb24: (N, H, W, 3) uint8."""
        raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(self.root / self.meta["mjpeg"]),
                              "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def load(take):
    """take: a take name or a path to its golden directory."""
    p = Path(take)
    return Golden(p if p.is_dir() else GOLDEN / take)


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def psnr(a, b, peak=None):
    """PSNR in dB over all elements; peak defaults to 255 for uint8 inputs and 1.0 otherwise."""
    if peak is None:
        peak = 255.0 if np.asarray(a).dtype == np.uint8 and np.asarray(b).dtype == np.uint8 else 1.0
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(peak * peak / mse))


def _frame_noise(prev_y, y):
    """chains.frame_noise (temporal noise between two consecutive outputs, DN)."""
    d = np.abs(y - prev_y).ravel()
    d = d[d <= np.percentile(d, 90)]
    return float(d.mean() * np.sqrt(np.pi / 2) / np.sqrt(2))


def _core_mean(lum, face):
    """Mean of `lum` over the face core, the inner 60 % of the box."""
    fx, fy, fw, fh = face
    return float(lum[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5].mean())


def _stats(out, lum, face):
    """Clipped %, p1/p50/p99 and face luma of one u8 output (run_chain's metric code, unrounded)."""
    s = {"clipped_hi_pct": float((out.max(axis=2) >= 254).mean() * 100),
         "p1_p50_p99": [float(v) for v in np.percentile(lum[::4, ::4], (1, 50, 99))], "face_luma": float("nan")}
    if face is not None:
        fx, fy, fw, fh = face
        s["face_luma"] = float(lum[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5].mean())
    return s


def _report(n, noise, s, face):
    m = {"frames": n, "temporal_noise_dn": round(float(np.mean(noise)), 2),
         "clipped_hi_pct": round(s["clipped_hi_pct"], 2), "p1_p50_p99": [round(v, 1) for v in s["p1_p50_p99"]]}
    if face is not None:
        m["face"] = [int(v) for v in face]
        m["face_luma"] = round(s["face_luma"], 1)
    return m


def metrics(frames_u8, face):
    """run_chain's metrics over u8 RGB output frames (a sequence of H x W x 3): noise = mean frame_noise over
    consecutive frames; face luma (core = inner 60% of `face`, None = no face), clipped % and p1/p50/p99 from the
    last frame. Same keys and rounding as chains.run_chain's dict (minus caption, clip, cpu_s_per_frame)."""
    noise, prev_y = [], None
    for f in frames_u8:
        y = f @ LUMA
        if prev_y is not None:
            noise.append(_frame_noise(prev_y, y))
        prev_y = y
    return _report(len(frames_u8), noise, _stats(frames_u8[-1], prev_y, face), face)


def metrics_stored(g, n=30):
    """The metrics over the first n golden outputs, from the per-frame arrays (the outputs themselves are not stored)."""
    face = g.face(n - 1)
    s = {"clipped_hi_pct": float(g.seq("out_clipped_pct")[n - 1]), "p1_p50_p99": [float(v) for v in g.seq("out_p")[n - 1]],
         "face_luma": float(g.seq("out_face_luma")[n - 1])}
    return _report(n, g.seq("out_noise")[:n - 1], s, face)


# --- rendering (needs cv2, torch, onnxruntime: the venv) --------------------------------------------
@functools.cache
def _proto():
    sys.path.insert(0, str(Path(__file__).parent))
    import camera_probe as cp
    import chains
    import enhance_lut as el
    import cv2
    import torch
    return cv2, cp, chains, el, torch


def detect(small):
    """camera_probe.detect_faces on a 640x360 gray frame, keeping the raw outputs. Returns (record, faces): the faces
    as [((x, y, w, h), score rounded to 3 decimals)], best first. `det_found`, `det_box` and `det_score` are the best
    face's (`camera_probe.detect_face`); `det_raw` is the best cell whatever its score."""
    cp = _proto()[1]
    g = small.astype(np.float32)
    stretch = 255 / max(float(np.percentile(g, 99.5)), 16.0)
    g *= stretch
    out = cp.yunet_outputs(small)
    faces, info = cp.decode_faces(out, *small.shape)
    score, cell = info["best"], info["best_cell"]
    box = None
    if cell is not None:
        st, i = cell
        r, c = divmod(i, 640 // st)
        b = out[f"bbox_{st}"][0, i]
        box = ((c + b[0]) * st, (r + b[1]) * st, np.exp(b[2]) * st, np.exp(b[3]) * st)
    best = faces[0] if faces else None
    rec = {"det_gray": small, "det_stretch": np.float32(stretch),
           "det_luma": (np.minimum(g, 255) + 0.5).astype(np.uint8),
           "det_raw": [score, *(box if box else [np.nan] * 4)], "det_found": best is not None,
           "det_score": round(best[1] if best else score, 3), "det_box": list(best[0]) if best else [0, 0, 0, 0],
           "det_count": len(faces), "det_above": info["above"],
           "det_faces_box": [list(f[0]) for f in faces] + [[0] * 4] * (4 - len(faces)),
           "det_faces_score": [f[1] for f in faces] + [0.0] * (4 - len(faces))}
    for st in _YUNET:
        for k in ("cls", "obj", "bbox"):
            rec[f"yunet_{k}_{st}"] = out[f"{k}_{st}"][0]
    found = [(f[0], round(f[1], 3)) for f in faces]
    assert (found[0] if found else (None, round(score, 3))) == cp.detect_face(small), "detect() diverged from detect_face"
    return rec, found


def _heads(e, feat):
    """enhance_lut.SVDLUT._predict after the backbone: the six predicted tensors from the 512 features."""
    el = _proto()[3]
    n_svd = 2 * el._LUT_V * el._LUT_SV + el._LUT_SV
    svd = e._head("gen_2d_lut", "basis_luts_bank", feat).view(-1, n_svd)
    u = svd[:, : el._LUT_V * el._LUT_SV].view(-1, el._LUT_V, el._LUT_SV)
    s = svd[:, el._LUT_V * el._LUT_SV: (el._LUT_V + 1) * el._LUT_SV]
    v = svd[:, (el._LUT_V + 1) * el._LUT_SV:].view(-1, el._LUT_SV, el._LUT_V)
    torch = _proto()[4]
    lut = torch.bmm(u * s.unsqueeze(1), v).view(3, 3, el._LUT_V, el._LUT_V)
    lw = e._head("gen_2d_lut_weight_bias", "basis_luts_bank", feat).view(3, 4)
    grid = e._head("gen_2d_bilateral", "basis_grids_bank", feat).view(3 * el._GRID_PER_CH, 3, el._GRID_V, el._GRID_V)
    gw = e._head("gen_2d_grid_weight_bias", "basis_luts_bank", feat).view(el._GRID_PER_CH, 4 * 3)
    return lut, lw[:, :3], lw[:, 3], grid, gw[:, :9], gw[:, 9:]


def _fold(params):
    """The weight folding at the top of enhance_lut.SVDLUT._transform: (gtab, ltab, bias)."""
    el = _proto()[3]
    lut, lw, lb, grid, gw, gb = params
    gtab = (gw.reshape(3 * el._GRID_PER_CH, 3, 1, 1) * grid).view(3, el._GRID_PER_CH, 3, el._GRID_V, el._GRID_V).sum(1)
    return gtab, lut * lw.unsqueeze(-1).unsqueeze(-1), lb + gb.reshape(3, el._GRID_PER_CH).sum(1)


def _recompose(e, t, gtab, ltab, bias):
    """`_transform` fed with already folded tables (unit weights, grid slot 0 = gtab, slot 1 = 0), clamped."""
    torch = _proto()[4]
    grid = torch.zeros(6, 3, *gtab.shape[-2:])
    grid[0::2] = gtab
    return e._transform(t, (ltab, torch.ones(3, 3), bias, grid, torch.ones(2, 9), torch.zeros(2, 3))).clamp_(0, 1)


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _nan(v):
    return float("nan") if v is None else float(v)


def run_pass(frames, capture=(), out=None, recompose=False, label="", look=None, keep_finals=0):
    """One run of the chain over `frames` (N, H, W, 3 u8). Returns (sequence arrays, final u8 frames or None).
    Frames in `capture` write their spatial fixtures to `out` (a Writer). `look`: steps for AdaptiveDenoise, MafTone
    and AdaptiveSharpen (None: the default look, the chain exactly as `chains.CHAINS` builds it)."""
    cv2, cp, chains, el, torch = _proto()
    stages = chains.build_stages(chains.SHIPPED_CHAIN, look)
    assert [type(s).__name__ for s in stages] == ["AdaptiveDenoise", "Model", "MafTone", "ShadowToe", "AdaptiveSharpen"]
    den, model, tone, toe, sharp = stages
    e = model.e
    seq, face, prev_y, prev_pre_y, prev_after, finals = defaultdict(list), None, None, None, None, []
    tracker = chains.FaceTracker()
    t0 = time.time()
    for i, f in enumerate(frames):
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
        det, faces = detect(small)
        tracker.tick(chains.frame_ns(i))
        if i % chains.FACE_EVERY == 0:
            tracker.observe(faces)
        tracker.settle()
        face = tracker.face
        taps = {}
        ctx = {"face": face, "slots": tracker.slots, "primary": tracker.primary, "taps": taps}
        inp = f.astype(np.float32) / 255
        x = inp
        outs = []
        for s in stages:
            x = s(x, ctx)
            outs.append(x)
        pre, svd, fto, toe_o, fin = outs
        rec = dict(det)
        rec.update(face_present=face is not None, face_box=list(face or (0, 0, 0, 0)),
                   face_core_median=_nan(taps.get("face_core_median")),
                   anchor_p95=taps["anchor_p95"], anchor_k_raw=taps["anchor_k_raw"],
                   anchor_k_before=_nan(taps["anchor_k_before"]), anchor_k_after=taps["anchor_k_after"],
                   log_gain_before=_nan(taps["face_log_gain_before"]), log_gain_after=_nan(taps["face_log_gain_after"]),
                   toe_pct=taps["toe_pct"], toe_bp_before=_nan(taps["toe_bp_before"]), toe_bp_after=taps["toe_bp_after"],
                   toe_b=taps["toe_b"], toe_active=taps["toe_active"], sharp_thr=taps["sharp_thr"],
                   deblock_sigma=taps["pre_sigma_deblock"], deblock_t=taps["pre_deblock_t"], sigma=taps["pre_sigma"],
                   scene_p95=ctx["scene_p95"], face_fade=taps["face_fade"])
        rec.update(mf_present=[s is not None for s in tracker.slots], mf_id=[s.id if s else 0 for s in tracker.slots],
                   mf_box=[list(s.box) if s else [0] * 4 for s in tracker.slots],
                   mf_state=[s.state if s else chains.FREE for s in tracker.slots],
                   mf_ramp=[s.ramp if s else float("nan") for s in tracker.slots],
                   mf_score=[_nan(s.score) if s else float("nan") for s in tracker.slots],
                   mf_median=[_nan(v) for v in taps["mf_median"]], mf_lg_before=[_nan(v) for v in taps["mf_lg_before"]],
                   mf_lg_after=[_nan(v) for v in taps["mf_lg_after"]],
                   mf_primary=-1 if tracker.primary is None else tracker.primary,
                   mf_primary_id=tracker.primary_id or 0, mf_switch=tracker.switched)
        for w in ("before", "after"):
            for n in ("nlf", "rej", "seen"):
                rec[f"{n}_{w}"] = taps[f"pre_{n}_{w}"]
        if i:
            rec.update(band_count=taps["pre_band_count"], band_s=taps["pre_band_s"], band_dmed=taps["pre_band_dmed"],
                       flow_mag_mean=float(np.hypot(taps["pre_flow"][..., 0], taps["pre_flow"][..., 1]).mean()),
                       flow_keep=taps["pre_flow_keep"])
        # backbone and tables
        t = torch.from_numpy(np.ascontiguousarray(pre.transpose(2, 0, 1)))[None]
        with torch.inference_mode():
            an = el._analysis(t, e.size, e.antialias)
            an_hwc = an[0].permute(1, 2, 0).numpy()
            assert np.array_equal(an_hwc, taps["svdlut_an224"])
            feat = e.backbone(an).flatten(1)
            before = _heads(e, feat)
            assert all(torch.equal(a, b) for a, b in zip(before, e._predict(t))), "heads diverged from _predict"
            ema = model.ema
            after = before if prev_after is None else tuple(ema * p0 + (1 - ema) * p for p0, p in zip(prev_after, before))
            assert all(torch.equal(a, b) for a, b in zip(after, e._prev)), "EMA diverged from SVDLUT._smooth"
            gtab, ltab, bias = _fold(after)
            if recompose:
                rc = _recompose(e, t, gtab, ltab, bias)[0].numpy().transpose(1, 2, 0)
                assert np.array_equal(rc, svd), f"recomposed SVDLUT output differs by {max_abs(rc, svd):.3g}"
        prev_after = after
        rec.update(an224_f32=an_hwc, an224_u8=_u8(an_hwc), feat=feat[0].numpy(), gtab=gtab.numpy(), ltab=ltab.numpy(),
                   bias=bias.numpy())
        for p, tensors in (("pred", before), ("ema", after)):
            for (n, _), tt in zip(_PRED, tensors):
                rec[f"{p}_{n}"] = tt.contiguous().numpy()
        # outputs and metrics
        pre_y = _u8(pre) @ LUMA
        if prev_pre_y is not None:
            rec["pre_noise"] = _frame_noise(prev_pre_y, pre_y)
        prev_pre_y = pre_y
        out_u8 = _u8(fin)
        y = out_u8 @ LUMA
        st = _stats(out_u8, y, face)
        rec.update(out_face_luma=st["face_luma"], out_clipped_pct=st["clipped_hi_pct"], out_p=st["p1_p50_p99"])
        rec["mf_out_luma"] = [_core_mean(y, s.box) if s else float("nan") for s in tracker.slots]
        if prev_y is not None:
            rec["out_noise"] = _frame_noise(prev_y, y)
        prev_y = y
        if recompose or len(finals) < keep_finals:
            finals.append(out_u8)
        for name, v in rec.items():
            seq[name].append(np.asarray(v, SEQ[name][0]))
        if i in capture:
            out.spatial(i, {"in": inp, "x": taps["pre_x"], "pre": pre, "svdlut": svd, "facetone": fto, "toe": toe_o,
                            "final": fin, "y": taps["pre_y"], "y8": taps["pre_y8"],
                            **({k: taps[f"pre_{k}"] for k in ("prev_out", "warped", "mctf", "prev_y", "warped_y", "d", "w",
                                                              "prev_y8", "flow")} if i else {})})
        print(f"{label} pass frame {i + 1}/{len(frames)}  {time.time() - t0:6.1f}s  "
              f"{'face ' + str(face) if face else 'no face'}", file=sys.stderr, flush=True)
    stacked = {n: np.stack(v) for n, v in seq.items()}
    for n, (dt, shape, ff) in SEQ.items():
        assert stacked[n].shape == (len(frames) - ff, *shape) and stacked[n].dtype == dt, (n, stacked[n].shape)
    return stacked, finals or None


class Writer:
    """Raw array files plus the index.json entries of one take. `names`: only these spatial arrays (None: all)."""

    def __init__(self, root, names=None):
        self.root, self.names, self.entries = root, names, []

    def _add(self, name, arr, **extra):
        arr = np.ascontiguousarray(arr)
        assert arr.dtype.byteorder in "=|<" and sys.byteorder == "little"
        arr.tofile(self.root / _file(name))
        self.entries.append({"name": name, "dtype": arr.dtype.name, "shape": list(arr.shape), "file": _file(name), **extra})

    def seq(self, name, arr):
        self._add(name, arr, first_frame=SEQ[name][2])

    def spatial(self, frame, arrays):
        for name, dt, shape, hist in SPATIAL:
            if self.names is not None and name not in self.names:
                continue
            if name in arrays:
                a = np.asarray(arrays[name]).astype(dt)
                assert a.shape == shape, (name, a.shape)
                self._add(f"f{frame:02d}/{name}", a, frame=frame)
            else:
                assert hist and frame == 0, (name, frame)


def _planned(n, spatial_frames, names=None):
    """index.json's `arrays` before anything is written: shapes follow from N and the spatial frames."""
    out = [{"name": k, "dtype": dt, "shape": [n - ff, *shape], "file": _file(k), "first_frame": ff}
           for k, (dt, shape, ff) in SEQ.items()]
    for fr in spatial_frames:
        out += [{"name": f"f{fr:02d}/{k}", "dtype": dt, "shape": list(shape), "file": _file(f"f{fr:02d}/{k}"), "frame": fr}
                for k, dt, shape, hist in SPATIAL if (fr or not hist) and (names is None or k in names)]
    return out


def _packet_sizes(src):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=size", "-of", "csv=p=0",
                        str(src)], capture_output=True, text=True, check=True)
    return [int(s) for s in r.stdout.split()]


def _mismatch(a, b):
    return sorted(n for n in a if not np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == "f"))


def render(take, root=GOLDEN, frames_wanted=FRAMES, force=False, look=None):
    cv2, cp, chains, el, torch = _proto()
    d = root / take
    if (d / "index.json").exists() and json.loads((d / "index.json").read_text()).get("complete") and not force:
        print(f"{take}: complete, skipped (--force to re-render)", file=sys.stderr)
        return
    d.mkdir(parents=True, exist_ok=True)
    start = 0 if take in MULTI else STARTS.get(take, START)
    src = CLIPS / take / f"{CLIP}.mkv"
    if take in MULTI:
        frames_wanted = json.loads((CLIPS / take / "events.json").read_text())["frames"]
    frames = chains.read_frames(src, start, frames_wanted)
    n = len(frames)
    sizes = _packet_sizes(src)[start:start + n]
    assert len(sizes) == n and n > (1 if look is not None else max(SPATIAL_FIXED)), f"{take}: {n} frames after frame {start}"
    mjpeg = d / f"{take}.mjpeg"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-c:v", "copy", "-bsf:v",
                    f"noise=drop=lt(n\\,{start})+gt(n\\,{start + n - 1})", "-f", "mjpeg", str(mjpeg)], check=True)
    data = mjpeg.read_bytes()
    assert len(data) == sum(sizes)
    pos = 0
    for s in sizes:
        assert data[pos:pos + 2] == b"\xff\xd8" and data[pos + s - 2:pos + s] == b"\xff\xd9"
        pos += s
    g_dec = np.frombuffer(subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(mjpeg), "-fps_mode", "passthrough", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout, np.uint8).reshape(-1, H, W, 3)
    assert np.array_equal(g_dec, frames), "ffmpeg-decoded .mjpeg differs from chains.read_frames"
    del g_dec
    meta = {"take": take, "chain": chains.SHIPPED_CHAIN, "clip": CLIP, "start": start, "frames": n, "width": W, "height": H,
            "mjpeg": mjpeg.name, "packet_sizes": sizes, "complete": False}
    if look is not None:
        meta["look"] = {"steps": look, "params": chains.look_params(look), "denoise": chains.denoise_params(look)}

    t0 = time.time()
    wr = None
    if take in MULTI:
        # one pass (a take is long): sequence data everywhere, spatial fixtures on the manifest's window only
        ev = json.loads((CLIPS / take / "events.json").read_text())
        spatial = [f for lo, hi in ev["golden"]["spatial"] for f in range(lo, hi)]
        names = MULTI_SPATIAL
        meta.update(events=ev, spatial_frames=spatial, arrays=_planned(n, spatial, names))
        (d / "index.json").write_text(json.dumps(meta, indent=1))
        wr = Writer(d, names)
        seq2, finals = run_pass(frames, set(spatial), wr, label=f"{take} 1/1", look=look, keep_finals=30)
    else:
        # pass 1: sequence data and the motion of every frame -> which frames get spatial fixtures
        seq1, _ = run_pass(frames, label=f"{take} 1/2", look=look)
        if look is None:
            mag = seq1["flow_mag_mean"]  # row r = frame r + 1
            motion = next(int(r) + 1 for r in np.argsort(-mag, kind="stable") if int(r) + 1 not in SPATIAL_FIXED)
            spatial, names = sorted({*SPATIAL_FIXED, motion}), None
            meta.update(motion_frame=motion)
            note = f"motion frame {motion} (|flow| {mag[motion - 1]:.2f} px)"
        else:
            spatial, names, note = sorted({0, 1, n - 1}), look_spatial(look), f"look {look}"
        meta.update(spatial_frames=spatial, arrays=_planned(n, spatial, names))
        (d / "index.json").write_text(json.dumps(meta, indent=1))  # schema is readable while pass 2 renders
        print(f"{take}: pass 1 {time.time() - t0:.0f}s, {note}, spatial {spatial}", file=sys.stderr, flush=True)

        # pass 2: the same run again, now writing the spatial fixtures and checking the recomposed SVDLUT output
        wr = Writer(d, names)
        seq2, finals = run_pass(frames, set(spatial), wr, recompose=True, label=f"{take} 2/2", look=look)
        bad = _mismatch(seq1, seq2)
        assert not bad, f"{take}: the two passes differ in {bad}: not deterministic"
    for k in SEQ:
        wr.seq(k, seq2[k])
    k30 = min(30, n)
    face30 = tuple(int(v) for v in seq2["face_box"][k30 - 1]) if seq2["face_present"][k30 - 1] else None
    meta.update(metrics30=metrics(finals[:k30], face30), pre_noise_mean=float(np.mean(seq2["pre_noise"])))
    order = {e["name"]: i for i, e in enumerate(meta["arrays"])}
    entries = sorted(wr.entries, key=lambda e: order[e["name"]])
    assert entries == meta["arrays"], "the written arrays differ from the planned index"
    (d / "index.json").write_text(json.dumps({**meta, "arrays": entries, "complete": True}, indent=1))
    stored = metrics_stored(load(d), k30)
    assert stored == meta["metrics30"], f"stored arrays give {stored}, metrics() gives {meta['metrics30']}"
    print(f"{take}: done in {time.time() - t0:.0f}s, metrics{k30} {meta['metrics30']}, "
          f"pre noise {meta['pre_noise_mean']:.3f}", file=sys.stderr, flush=True)


def check(take, root=GOLDEN):
    g = load(root / take)
    for e in g.meta["arrays"]:
        size = (root / take / e["file"]).stat().st_size
        assert size == int(np.prod(e["shape"])) * np.dtype(e["dtype"]).itemsize, f"{e['file']}: size {size}"
    m = metrics_stored(g, min(30, g.n))
    ok = m == g.meta["metrics30"]
    print(f"{take}: frames={g.n} {m}  pre_noise={g.meta['pre_noise_mean']:.3f}  "
          f"{'matches metrics() on the outputs' if ok else 'MISMATCH ' + str(g.meta['metrics30'])}")
    return ok


def look_spatial(look):
    """The spatial arrays of a look fixture: the post-chain's for any step but `denoise` (and for a look that moves
    nothing), the pre-chain's for a non-zero `denoise`."""
    pre = look.get("denoise", 0) != 0
    post = any(v != 0 for k, v in look.items() if k != "denoise") or not pre
    return tuple(n for n, *_ in SPATIAL if (post and n in LOOK_SPATIAL) or (pre and n in PRE_SPATIAL))


def look_root(look):
    """Where a look fixture goes by default: golden-denoise/<m|p><|step|> for a look that moves only `denoise`."""
    step = look.get("denoise", 0)
    if step and all(v == 0 for k, v in look.items() if k != "denoise"):
        return GOLDEN_DENOISE / f"{'m' if step < 0 else 'p'}{abs(step)}"
    return GOLDEN_LOOK


def parse_look(text):
    """'room=-2,face=1' -> {'room': -2, 'face': 1} (validated by chains.look_params at render time)."""
    try:
        return {k: int(v) for k, v in (kv.split("=") for kv in text.split(",") if kv)}
    except ValueError:
        raise SystemExit(f"--look {text!r}: expected key=step pairs, e.g. room=-2,face=1,color=2,sharpness=1,denoise=1")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--take", help="one take name (default: all four; with --look: " + LOOK_TAKE + ")")
    ap.add_argument("--multi", action="store_true", help="the synthetic multi-face takes " + ", ".join(MULTI) + " instead")
    ap.add_argument("--check", action="store_true", help="print the frame-30 metrics per take from the stored arrays")
    ap.add_argument("--force", action="store_true", help="re-render a complete take")
    ap.add_argument("--frames", type=int, help=f"processed frames per take (default {FRAMES}; with --look {LOOK_FRAMES})")
    ap.add_argument("--out", type=Path, help=f"fixture root (default {GOLDEN}; with --look {GOLDEN_LOOK}, "
                    f"or {GOLDEN_DENOISE}/<m|p><step> when only denoise moves)")
    ap.add_argument("--look", type=parse_look, metavar="STEPS",
                    help="render the look fixture: room=R,face=F,color=C,sharpness=S,warmth=W,denoise=D, steps -2..2")
    a = ap.parse_args()
    look = a.look
    take = a.take or (LOOK_TAKE if look is not None else None)
    takes = [take] if take else list(MULTI if a.multi else TAKES)
    out = a.out or (look_root(look) if look is not None else GOLDEN)
    frames = a.frames or (LOOK_FRAMES if look is not None else FRAMES)
    if a.check:
        sys.exit(0 if all([check(t, out) for t in takes]) else 1)
    for t in takes:
        render(t, out, frames, a.force, look)


if __name__ == "__main__":
    main()
