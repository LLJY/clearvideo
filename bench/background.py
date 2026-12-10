#!/usr/bin/env python3
"""Background blur and replacement: the prototype of cv-post's background stage (look keys `background`, `blur`,
`background_image`, `segmentation`, `segmentation_timing`, `edge`; `chains.Background` runs it in the chain), the
.cvbg reader, and the review material. The spec below is what the GPU implementation must compute; the functions are
its reference, and bench/golden.py --background holds fixtures of every array it names.

    P=~/.cache/clearvideo/venv/bin/python
    $P bench/background.py review [--only blur,image,edge,timing,rate,failclosed]   review material -> REVIEW (~25 min)
    $P bench/background.py dump                                               only the chain runs it renders from
    $P bench/background.py cvbg SRC.png DST.cvbg                              cover-fit any image into a .cvbg

SPEC. fp32 arithmetic unless stated. Images row-major, texel (x, y) centred at (x + 0.5, y + 0.5) in its own pixels.
`bilinear(T, x, y)`: T's texels sampled at continuous texel coordinates (texel centres at integers), the coordinates
clamped to [0, w - 1] x [0, h - 1], x0 = floor(x), fx = x - x0, x1 = min(x0 + 1, w - 1) (y likewise), result
mix(mix(T00, T10, fx), mix(T01, T11, fx), fy); computed in the shader from texelFetch (`sample`, not the sampler: its
8-bit weights would not match). `resample(T -> w' x h')`: bilinear at x = (x' + 0.5) w / w' - 0.5 (`resample`).
Off is not a stage: no pass below runs, the final pass is unchanged.

Inputs (where they come from in the engine):
  pre    cv-pre's output (Rgba16f 1080p): the network input is the INTER_AREA 512x320 of round(255 clip(pre)) as u8
         RGBX (`seg_input`, the frame cache's definition; cvv_seg's input contract).
  m      cvv_seg's u8 alpha, 512x320 (255 = person): upload as R8_UINT, m = float(u8) / 255.
  flow   cv-pre FlowGate's gated flow, Rg32f 960x540 in its own pixels, current -> previous (the MCTF's: zero where
         the gate rejected). The post-chain needs this frame's, so it outlives cv-pre's frame.
  F      the final pass's input: MafTone's fused output (Rgba16f 1080p). I = fp16(toe(F)) with the toe's b and b_eff
         of this frame (identity when b <= 0.03): exactly what sharpen.glsl's `toed` loads.
  sigma, thr, amount  the sharpen's, as today.  y(c) = 0.299 c.r + 0.587 c.g + 0.114 c.b (sharpen.glsl `luma`).
  P      the picture (Image mode): the .cvbg's RGB / 255 (an Rgba8 UNORM texture, values used sRGB-encoded as is).

Per frame (frame i at source time t_i; all passes go into cv-post's submission 3, before the final pass; ~0.5 ms
[estimate from the bytes moved, not measured]):
 1. MaskState, 512x320, R32f ping-pong z (+ CPU bookkeeping: valid, t_z). `segmentation` "full": the network runs on
    every frame; "light": on the face-detection frames (the FaceTracker's phase 0: i % 2 == 0, frames 0, 2, 4, ... from
    the session start; offline from frame 0), so the resident design's reload after a segmentation call falls on the
    backbone, never on YuNet. `segmentation_timing` (TIMING):
    "previous" (default): the mask of frame i reaches the state on frame i + 1 (the network runs after the pre-chain
    of frame i, off the critical path; its result is ready before frame i + 1's post-chain); "current": on frame i
    itself (the frame waits for its own mask). On frame i, with d the flow of frame i:
      d(x, y) = bilinear(flow, (x + 0.5) * 960 / 512 - 0.5, (y + 0.5) * 540 / 320 - 0.5) * (512 / 960, 320 / 540)
      a. if valid and t_i - t_z > HOLD_NS (500 ms): valid = false (fail closed: the newest mask is too old).
      "previous":
      b. if a mask arrived (from frame j = i - 1): T = m if not valid, else z + EMA_A (m - z) (per texel, EMA_A =
         0.5); valid = true, t_z = t_j. Else T = z.
      c. if valid: z'(x, y) = bilinear(T, x + d.x, y + d.y) (frame 0 has no flow: z' = T). One pass: the 4 texels
         of T are blended in b before the bilinear mix, in that order.
      "current":
      b. if valid: z_w(x, y) = bilinear(z, x + d.x, y + d.y) (frame 0: z_w = z); else no z_w.
      c. if this frame's mask m arrived: z' = m if not valid, else z_w + EMA_A (m - z_w) (m unwarped); valid = true,
         t_z = t_i. Else z' = z_w (at 15 Hz the frames without a mask keep warping z). One pass as well.
    Not valid: no mask (startup: cvv_seg_open takes ~121 ms, an NPU outage, a poisoned handle): every pass below
    takes alpha = 0, and the frame is all background.
 2. GuideLo, 480x270 R32f: g = the mean of the 16 values y(I) of the texel's 4 x 4 block (sum / 16).
 3. GuideAB, 480x270: p = resample(z' -> 480x270). With box(.) = the mean over the (2r + 1)^2 window, edge texels
    replicated: (mg, mp, mgp, mgg) = box(g, p, g p, g g); a = (mgp - mg mp) / (mgg - mg mg + eps); b = mp - a mg. Then
    (A, B) = box(a, b), Rg32f (two box passes: halo 2r texels in one tiled pass). (eps, r) by the look's `edge` step
    (LOOK["edge"]): -2..2 = (1e-3, 2), (1e-3, 2), (1e-3, 2), (4e-3, 3), (1.6e-2, 4); r <= 4.
 4. BlurDown (Blur mode, and Image mode without a usable picture), 480x270 Rgba32f: per texel the mean of the 16
    full-resolution (I w, w), w = (1 - alpha)^2 with alpha = clamp(A' y(I) + B', 0, 1), (A', B') = bilinear((A, B),
    (px + 0.5) / 4 - 0.5, (py + 0.5) / 4 - 0.5) at the full-resolution pixel (px, py); w = 1 without a mask.
 5. BlurH, BlurV, 480x270 Rgba32f: the separable Gaussian of sigma_lo = sigma / 4, sigma = LOOK["blur"][step + 2] =
    6, 9, 13, 19, 28 (1080p px, steps -2..2): taps k[t] = exp(-t^2 / (2 sigma_lo^2)) / sum, |t| <= R = ceil(3
    sigma_lo) = 5, 7, 10, 15, 21 (float64 on the CPU at a look change, stored fp32); taps outside the image are
    skipped (zero), no renormalisation: w carries it. Rows first, then columns, each sum t = -R .. R in order.
 6. The final pass (sharpen.glsl, after `o[j]` = the sharpened fg): alpha as in 4 (A', B' bilinear at the pixel, y of
    the pixel's own I), then the edge's choke alpha' = clamp((alpha - lo) k, 0, 1), k = fp32(1 / (hi - lo)) (float64
    on the CPU), (lo, hi) by the `edge` step: -2..2 = (0.40, 0.90), (0.25, 0.85), (0, 1), (0, 1), (0, 1); (0, 1) is
    no remap (skip it). The choke is the composite's alone: BlurDown's weights take the unchoked alpha. bg = Blur:
    u = bilinear(blurred, (px + 0.5) / 4 - 0.5, ...), bg = u.rgb / max(u.a, 1e-12); Image: P at the pixel.
    out = bg + alpha' (fg - bg); no mask: out = bg. Then packed as today (YUYV or rgb24).
Constants: SEG 512x320, FLOW 960x540, LO = 4 (480x270), EMA_A 0.5, the edge's (eps, r, lo, hi) (step 0: 1e-3, 2, 0,
1), W_FLOOR 1e-12, HOLD_NS 5e8, blur sigmas (6, 9, 13, 19, 28). Memory, allocated at the mode change (never per frame):
z 2 x 640 KB, mask 160 KB, guide 518 KB, (a, b) and (A, B) 2 x 1 MB, blur 2 x 2.1 MB, the picture 8.3 MB.
Tolerances the golden tests can hold (fp32 vs numpy fp32; the reductions' order differs): z 1e-5, coefficients
1e-4 relative, alpha 2e-3 (fp16-stored in the fixture), out 2 fp16 ULP; the u8 output +-1 on < 0.1 % of pixels.

Fail closed: the look turning Blur/Image on opens the network on a helper thread; until its first mask arrives
(SEG_READY ~ 4 frames + 1) the frame is all background (the blur of the whole frame, or the picture alone). A missing
or invalid .cvbg (read_cvbg's checks) logs one line and runs the blur at the `blur` step instead. NPU outage: the
last mask keeps being warped by the flow for HOLD_NS, then all background until a new mask arrives.

Measured (seg_eval stages `upsample`, `bleed`, `timing`; seg/upsample.txt, bleed.txt, timing.txt): the 1/4-resolution
luma-guided filter beats seg_eval's full-resolution colour one against the teacher (lit F@3 0.776 vs 0.712, hair
F@3 0.974 vs 0.944, dark F@3 0.484 vs 0.436; IoU +0.004 lit, +0.001 dark) and equals the colour guide at 1/4 within
0.002 (4 box channels instead of 13); the pre-chain's image as the guide is within 0.015 of the final pass's. The
(1 - alpha)^2 weights keep the person's share of the blurred background within 40 px of the person at 2.1 % mean /
6.9 % p99 at the default step (a plain blur: 6.9 % / 29 %; (1 - alpha): 2.9 % / 10.1 %).
Timing, on the dark take's moving frames (62, median 3.5 px/frame along the contour) against the network's own
same-frame mask (IoU drop, F@3, mean contour distance): one frame late, not warped: 0.059, 0.27, 11.1 px; warped:
0.037, 0.54, 6.9 px; the same frame under the plain EMA: 0.024, 0.53, 4.3 px. On the teacher's 30 consecutive frames
the warped ones are the closest to it (IoU 0.871 at 30 Hz, 0.878 at 15 Hz, vs 0.852 for the raw same-frame mask). At
15 Hz, warped: 0.053, 0.49, 9.9 px (held with the EMA: 0.088, 0.19, 16.9 px; held raw: 0.056, 0.35, 10.5 px; these
15 Hz numbers and rate_30_vs_15.mp4 have the network on the odd frames, before the light rate moved to the detection
frames: the same cadence, half a period later). The EMA halves the flicker of a still edge (dark 5.9 -> 3.4 %, lit
3.7 -> 2.4 %).
Edge (seg_eval `edge`, seg/edge.txt; the lit hair, within 8 px of the teacher's contour): the background's alpha
outside (the fringe) / the person's 1 - alpha inside / the transition width per contour px, steps -2..2: 3.6 / 9.3 /
6.6, 8.1 / 5.5 / 7.1, 18.8 / 9.9 / 19.8, 20.4 / 13.3 / 29.1, 25.2 / 20.5 / 44.0; IoU vs the teacher 0.938-0.939
throughout; the blur's bleed 1.8 % (steps -2..0), 2.4 %, 3.2 %. eps alone widens little (1.6e-2: 27 px): the soft steps
also widen the box.
"""
import argparse
import contextlib
import io
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "npu"))
import chains  # noqa: E402  (frame times, the face detector's cadence, the shipped chain for the review)

W, H = 1920, 1080
SEG_W, SEG_H = 512, 320  # the network's input and output (Longpipe medium)
FLOW_W, FLOW_H = 960, 540  # the pre-chain's gated flow (current -> previous, in its own pixels)
LO = 4  # the working resolution of the guided filter and the blur: 1/4 of 1080p
LO_W, LO_H = W // LO, H // LO
EMA_A = 0.5  # weight of a new mask in the low-res temporal filter z' = z + a (m - z)
GF_R = 2  # guided-filter box radius at LO (5 x 5 = 20 x 20 px at 1080p: r = 8 there)
GF_EPS = 1e-3  # guided-filter eps (the guide is sRGB-encoded [0, 1])
W_FLOOR = 1e-12  # the normalised blur's weight floor (only reached where the background is fully hidden)
HOLD_NS = 500_000_000  # the latest mask is used for at most this long after its frame; then all is background
QNET = Path.home() / ".cache/clearvideo/npu-build/longpipe_q.npz"
REVIEW = Path.home() / ".local/share/clearvideo/clips/blur-review"
CLIPS = Path.home() / ".local/share/clearvideo/clips"


# --- .cvbg ----------------------------------------------------------------------------------------------------------
class CvbgError(ValueError):
    pass


CVBG_HEADER = struct.Struct("<4sHHII")


def read_cvbg(path):
    """The picture of a .cvbg file as (H, W, 3) uint8 sRGB. Validates what the engine validates: an absolute path,
    the header (magic, version 1, flags 0, 1920 x 1080) and the size; A is ignored. Raises CvbgError or OSError."""
    p = Path(path)
    if not p.is_absolute():
        raise CvbgError(f"{str(path)!r} is not an absolute path")
    data = p.read_bytes()
    if len(data) < CVBG_HEADER.size:
        raise CvbgError(f"{p}: {len(data)} bytes, shorter than the header")
    magic, version, flags, w, h = CVBG_HEADER.unpack_from(data)
    if magic != b"CVBG" or version != 1 or flags != 0 or (w, h) != (W, H):
        raise CvbgError(f"{p}: header {magic!r} v{version} flags {flags} {w}x{h}, expected b'CVBG' v1 flags 0 {W}x{H}")
    if len(data) != CVBG_HEADER.size + w * h * 4:
        raise CvbgError(f"{p}: {len(data)} bytes, expected {CVBG_HEADER.size + w * h * 4}")
    return np.frombuffer(data, np.uint8, offset=CVBG_HEADER.size).reshape(h, w, 4)[..., :3]


def write_cvbg(path, rgb):
    """Writes an (H, W, 3) uint8 sRGB picture as a .cvbg (A = 255)."""
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8, (rgb.shape, rgb.dtype)
    rgba = np.concatenate([rgb, np.full((H, W, 1), 255, np.uint8)], -1)
    Path(path).write_bytes(CVBG_HEADER.pack(b"CVBG", 1, 0, W, H) + rgba.tobytes())


def cover_fit(rgb):
    """Scale to fill 1920 x 1080 and centre crop (what the tray does), area-averaged when shrinking."""
    h, w = rgb.shape[:2]
    s = max(W / w, H / h)
    nw, nh = max(W, round(w * s)), max(H, round(h * s))
    out = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x0, y0 = (nw - W) // 2, (nh - H) // 2
    return np.ascontiguousarray(out[y0:y0 + H, x0:x0 + W])


# --- the network input and the oracle -------------------------------------------------------------------------------
def seg_input(pre):
    """The network input from the pre-chain output (float RGB, unclipped): round(255 v) to u8 at 1080p, then the
    INTER_AREA downscale to 512 x 320 (the frame cache's `pre_NNNN.png` through `longpipe.to_input_u8`). (H, W, 3) u8."""
    u8 = (np.clip(pre, 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.resize(u8, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)


class Oracle:
    """The integer Longpipe (npu/longpipe.py QNet with the local calibration): bit-identical to the NPU's cvv_seg."""

    def __init__(self, path=QNET):
        import longpipe
        self.q = longpipe.load_qnet(path)

    def __call__(self, seg_in):
        """(320, 512, 3) u8 -> (320, 512) u8 alpha, 255 = person."""
        return self.q.forward(np.ascontiguousarray(seg_in.transpose(2, 0, 1)))["tail"][0].astype(np.uint8)


_ORACLE = None


def _oracle_init():
    global _ORACLE
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _ORACLE = Oracle()


def _oracle_job(job):
    path, k = job
    return k, _ORACLE(np.load(path, mmap_mode="r")[k])


def oracle_all(seg_in_path, threads=6, log=None):
    """The oracle's mask of every network input in the .npy `seg_in_path` (N, 320, 512, 3) u8, in `threads` spawned
    processes (a fork deadlocks in cv2/torch): (N, 320, 512) u8."""
    import multiprocessing as mp
    n = len(np.load(seg_in_path, mmap_mode="r"))
    out = np.empty((n, SEG_H, SEG_W), np.uint8)
    with mp.get_context("spawn").Pool(threads, initializer=_oracle_init) as pool:
        for done, (k, m) in enumerate(pool.imap_unordered(_oracle_job, [(str(seg_in_path), k) for k in range(n)], 4)):
            out[k] = m
            if log and done % 100 == 0:
                log(f"oracle {done + 1}/{n}")
    return out


# --- sampling -------------------------------------------------------------------------------------------------------
F32 = np.float32


def _lerp(a, b, f):
    return a + f * (b - a)


def _axis(n_in, n_out):
    """Bilinear taps of a half-pixel-centred resize along one axis: source position (i + 0.5) * n_in / n_out - 0.5,
    clamped to [0, n_in - 1]; (i0, i1, f)."""
    x = (np.arange(n_out, dtype=F32) + F32(0.5)) * F32(n_in / n_out) - F32(0.5)
    x = np.clip(x, F32(0), F32(n_in - 1))
    i0 = np.floor(x)
    f = x - i0
    i0 = i0.astype(np.int32)
    return i0, np.minimum(i0 + 1, n_in - 1), f


def resample(img, out_w, out_h):
    """Bilinear resize with half-pixel centres and clamped edges (separable: x, then y), float32."""
    h, w = img.shape[:2]
    i0, i1, fx = _axis(w, out_w)
    j0, j1, fy = _axis(h, out_h)
    rows = _lerp(img[:, i0], img[:, i1], fx.reshape((1, -1) + (1,) * (img.ndim - 2)))
    return _lerp(rows[j0], rows[j1], fy.reshape((-1,) + (1,) * (img.ndim - 1)))


def sample(img, x, y):
    """Bilinear sample of img (h, w[, c]) at pixel coordinates x, y (texel centres at integers), the coordinate clamped
    to [0, w - 1] x [0, h - 1] (= clamp-to-edge): mix(mix(t00, t10, fx), mix(t01, t11, fx), fy), float32."""
    h, w = img.shape[:2]
    x = np.clip(x.astype(F32), F32(0), F32(w - 1))
    y = np.clip(y.astype(F32), F32(0), F32(h - 1))
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.astype(np.int32), y0.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = _lerp(img[y0, x0], img[y0, x1], fx)
    return _lerp(top, _lerp(img[y1, x0], img[y1, x1], fx), fy)


# --- the low-res mask state: temporal filter, latency, motion compensation -------------------------------------------
_GX, _GY = np.meshgrid(np.arange(SEG_W, dtype=F32), np.arange(SEG_H, dtype=F32))
_FX = (_GX + F32(0.5)) * F32(FLOW_W / SEG_W) - F32(0.5)  # the mask's texel centres in the flow's pixels
_FY = (_GY + F32(0.5)) * F32(FLOW_H / SEG_H) - F32(0.5)


def flow_at_mask(flow):
    """The gated flow (540, 960, 2) float32 in its own pixels, current -> previous, sampled at the mask's texel centres
    and scaled to mask pixels: (320, 512, 2)."""
    f = sample(flow, _FX, _FY)
    return np.stack([f[..., 0] * F32(SEG_W / FLOW_W), f[..., 1] * F32(SEG_H / FLOW_H)], -1)


def warp(z, d):
    """z (320, 512) sampled at (x + dx, y + dy): the previous frame's mask brought to the current frame."""
    return sample(z, _GX + d[..., 0], _GY + d[..., 1])


class MaskTrack:
    """The mask in use, at the network's resolution (320 x 512 float32, [0, 1]), or None (no valid mask: the whole
    frame is background).

    Per frame, `step(now_ns, mask, mask_ns, d)`: `mask` is the u8 network output that arrived this frame (None if
    none did), computed on the frame at source time `mask_ns`; `d` this frame's flow at the mask's texels
    (`flow_at_mask`, None on the first frame).
    1. A state whose newest mask is older than `hold_ns` (now_ns - mask time) is dropped (fail closed).
    2. late (the mask is the previous frame's): blend, then warp. Same-frame: warp, then blend.
       blend: z = m (no state) or z + a (m - z), m = u8 / 255.   warp (if `warp_on` and d): z = warp(z, d).
    With `late` and `warp_on` the two are one pass: z(x) = a m(x + d) + (1 - a) z(x + d)."""

    def __init__(self, late=True, warp_on=True, a=EMA_A, hold_ns=HOLD_NS):
        self.late, self.warp_on, self.a, self.hold_ns = late, warp_on, F32(a), hold_ns
        self.z = self.t = None

    def _blend(self, mask, mask_ns):
        if mask is None:
            return
        m = mask.astype(F32) / F32(255)
        self.z = m if self.z is None else self.z + self.a * (m - self.z)
        self.t = mask_ns

    def _warp(self, d):
        if self.warp_on and d is not None and self.z is not None:
            self.z = warp(self.z, d)

    def step(self, now_ns, mask=None, mask_ns=None, d=None):
        if self.z is not None and now_ns - self.t > self.hold_ns:
            self.z = self.t = None
        if self.late:
            self._blend(mask, mask_ns)
            self._warp(d)
        else:
            self._warp(d)
            self._blend(mask, mask_ns)
        return self.z


class Feed:
    """The network's schedule and its masks' way to the MaskTrack, as the engine runs them. `due(i)`: the network runs
    on processed frame i: every frame at `rate` "full" (30 Hz), the face-detection frames at "light" (15 Hz,
    i % chains.FACE_EVERY == 0, the frames `run_chain` detects on). `step(i, mask, d)` with the network's output for
    frame i if it ran (else None): a late mask reaches the track on the next frame, a same-frame one at once. Returns
    the mask state (MaskTrack.step)."""

    def __init__(self, rate, late, warp_on, a=EMA_A, hold_ns=HOLD_NS):
        self.rate, self.track, self.pending = rate, MaskTrack(late, warp_on, a, hold_ns), None

    def due(self, i):
        return self.rate == "full" or i % chains.FACE_EVERY == 0

    def step(self, i, mask, d):
        now = chains.frame_ns(i)
        arrived, self.pending = self.pending, None
        if mask is not None:
            if self.track.late:
                self.pending = (mask, now)
            else:
                arrived = (mask, now)
        return self.track.step(now, *(arrived or (None, None)), d)


# The mask's timing per look `segmentation_timing` (Feed's arguments), at either rate: "previous" (the default) is one
# frame late (the network runs off the frame's critical path, while the next frame decodes), "current" waits for the
# frame's own mask; both warp the state by the pre-chain's flow every frame.
TIMING = {"previous": dict(late=True, warp_on=True), "current": dict(late=False, warp_on=True)}


def simulate(masks, flows, has_flow, i0, variants, n, ready=0, outage=()):
    """The mask states of `variants` (name -> Feed arguments (rate, late, warp_on, a)) over frames k = 0..n-1 (processed
    frame i0 + k), given the network's output for every frame (masks[k] u8) and the flow at the mask's texels (flows[k],
    where has_flow[k]). The network runs from frame `ready` on, never on the frames in `outage`. Yields (k, {name: z
    or None}, flow or None)."""
    feeds = {v: Feed(*args) for v, args in variants.items()}
    for k in range(n):
        i = i0 + k
        flow = np.asarray(flows[k]) if has_flow[k] else None
        runs = k >= ready and k not in outage
        yield k, {v: f.step(i, np.asarray(masks[k]) if runs and f.due(i) else None, flow) for v, f in feeds.items()}, flow


# --- the mask at 1080p: fast guided filter ----------------------------------------------------------------------------
def mean4(img):
    """4 x 4 means of a full-resolution image (H, W[, C]) float32: (LO_H, LO_W[, C])."""
    c = img.shape[2] if img.ndim == 3 else 1
    return img.reshape(LO_H, LO, LO_W, LO, c).mean((1, 3), dtype=F32).reshape((LO_H, LO_W) + img.shape[2:])


def luma(img):
    """BT.601 luma in float32, R 0.299 + G 0.587 + B 0.114 in that order (the sharpen's `luma`)."""
    return img[..., 0] * F32(0.299) + img[..., 1] * F32(0.587) + img[..., 2] * F32(0.114)


def box(a, r=GF_R):
    """Mean over the (2r + 1)^2 window, edges replicated: the 2r + 1 horizontal taps summed left to right, then the
    vertical ones top to bottom, times 1 / (2r + 1)^2. float32, any trailing channels."""
    n = 2 * r + 1
    h, w = a.shape[:2]
    p = np.pad(a, ((r, r), (r, r)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    rows = p[:, 0:w].copy()
    for k in range(1, n):
        rows += p[:, k:k + w]
    out = rows[0:h].copy()
    for k in range(1, n):
        out += rows[k:k + h]
    return out * F32(1 / (n * n))


def gf_coeffs(p, g, r=GF_R, eps=GF_EPS):
    """Guided filter (He et al.) at LO with a luma guide: p (LO_H, LO_W) the mask, g (LO_H, LO_W) the guide. Means
    m = box(g, p, g p, g g); a = (m_gp - m_g m_p) / (m_gg - m_g m_g + eps), b = m_p - a m_g; returns box(a, b) as
    (LO_H, LO_W, 2) = (A, B): alpha = A y + B at full resolution."""
    m = box(np.stack([g, p, g * p, g * g], -1), r)
    a = (m[..., 2] - m[..., 0] * m[..., 1]) / (m[..., 3] - m[..., 0] * m[..., 0] + F32(eps))
    return box(np.stack([a, m[..., 1] - a * m[..., 0]], -1), r)


def alpha_full(coef, y):
    """alpha = clamp(A y + B, 0, 1) at full resolution, A and B bilinearly upsampled from LO. (H, W) float32."""
    c = resample(coef, W, H)
    return np.clip(c[..., 0] * y + c[..., 1], F32(0), F32(1))


def remap(alpha, lo, hi):
    """The edge's choke, in the final composite only: clamp((alpha - lo) k, 0, 1), k = fp32(1 / (hi - lo)) (computed
    in float64); (0, 1) is the identity and is skipped; None (no mask) stays None."""
    if alpha is None or (lo, hi) == (0.0, 1.0):
        return alpha
    return np.clip((alpha - F32(lo)) * F32(1 / (hi - lo)), F32(0), F32(1))


def matte(z, img, eps=GF_EPS, r=GF_R):
    """The 1080p alpha of a mask state z (320 x 512) on the final pass's image `img` (H, W, 3), before the edge's
    remap (the blur's weights use it as it is); None -> None. `eps`, `r`: the guided filter's, by the look's `edge`."""
    if z is None:
        return None
    y = luma(img)
    return alpha_full(gf_coeffs(resample(z, LO_W, LO_H), mean4(y), r, eps), y)


# --- the background ---------------------------------------------------------------------------------------------------
def gauss_taps(sigma_lo):
    """The normalised 1-D Gaussian at LO: radius ceil(3 sigma), exp(-t^2 / (2 sigma^2)) / sum, computed in float64,
    stored float32."""
    r = math.ceil(3 * sigma_lo)
    t = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma_lo) ** 2)
    return (k / k.sum()).astype(F32)


def premult_lo(img, alpha):
    """The blur's input at LO: 4 x 4 means of (I w, w), w = (1 - alpha)^2 (all 1 without a mask). (LO_H, LO_W, 4)."""
    w = np.ones((H, W), F32) if alpha is None else (F32(1) - alpha) * (F32(1) - alpha)
    return mean4(np.concatenate([img * w[..., None], w[..., None]], -1))


def blur_lo(p, sigma_lo):
    """Separable Gaussian at LO, rows then columns, taps beyond the image skipped (zero: a normalised convolution
    needs no border rule)."""
    k = gauss_taps(sigma_lo)
    r = len(k) // 2
    h, w = p.shape[:2]
    q = np.pad(p, ((0, 0), (r, r), (0, 0)))
    rows = k[0] * q[:, 0:w]
    for t in range(1, 2 * r + 1):
        rows += k[t] * q[:, t:t + w]
    q = np.pad(rows, ((r, r), (0, 0), (0, 0)))
    out = k[0] * q[0:h]
    for t in range(1, 2 * r + 1):
        out += k[t] * q[t:t + h]
    return out


def unpremult(q):
    """The full-resolution blurred background from the blurred (I w, w) at LO: bilinear upsample, rgb / max(w, floor)."""
    u = resample(q, W, H)
    return u[..., :3] / np.maximum(u[..., 3:], F32(W_FLOOR))


def blur_background(img, alpha, sigma):
    """The mask-aware blur of `img` (the final pass's image) with Gaussian sigma (1080p pixels): a normalised
    convolution whose weights (1 - alpha)^2 leave the person out, so nothing of the person bleeds or halos."""
    return unpremult(blur_lo(premult_lo(img, alpha), sigma / LO))


def composite(fg, alpha, bg):
    """alpha fg + (1 - alpha) bg = bg + alpha (fg - bg); no mask: bg."""
    return bg if alpha is None else bg + alpha[..., None] * (fg - bg)


def leak(alpha, sigma, power):
    """How much of the blurred background is the person, per pixel: blur(w alpha) / blur(w) with w = (1 - alpha)^power
    (power 0: a plain blur; the stage's is 2). The background's colour error is that times |person - background|."""
    w = np.ones_like(alpha) if power == 0 else (F32(1) - alpha) ** power
    q = blur_lo(mean4(np.stack([w * alpha, w], -1)), sigma / LO)
    u = resample(q, W, H)
    return u[..., 0] / np.maximum(u[..., 1], F32(W_FLOOR))


# --- review material ------------------------------------------------------------------------------------------------
DUMP = Path.home() / ".cache/clearvideo/blur/review"  # the chain's outputs the review renders from (regenerable)
# name -> (take, first source frame, end): the shipped chain runs over them from fresh state
DUMPS = {"lit": ("20261207-012544", 0, 46), "dark": ("dark-20261208-015240", 405, 900),
         "synth": ("multi-synth-a", 20, 320)}
DARK_STILL, DARK_MOTION = 15, (15, 495)  # the dark dump's still frame (source 420) and the motion section (420-899)
LIT_FRAME, SYNTH_MOTION = 40, (0, 300)  # the lit dump's sheet frame; the synthetic take: B enters, crosses, leaves
SEG_READY = 4  # frames before the engine's network is open (cvv_seg_open, ~121 ms after the mode turns on)
OUTAGE = 20  # the fail-closed sheet's NPU outage: no mask from this frame on


def u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def read_stream(clip, start, stop):
    """Decoded rgb24 frames start..stop-1 of a clip, one at a time."""
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "3", "-i", str(clip), "-fps_mode",
                          "passthrough", "-vf", f"select=gte(n\\,{start})", "-frames:v", str(stop - start), "-f",
                          "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    try:
        while (b := p.stdout.read(W * H * 3)) and len(b) == W * H * 3:
            yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def dump(name):
    """The shipped chain (default look, face detection on frames 0, 2, ... as `chains.run_chain`) over DUMPS[name]:
    per frame u8 of the final pass's image (AdaptiveSharpen's input) and of the Off output, the network input, the
    gated flow at the mask's texels; then the oracle's masks. -> DUMP/<name>/ post_in.npy final.npy (N,H,W,3) u8,
    seg_in.npy, flow.npy (N,320,512,2) f32, mask.npy (N,320,512) u8, index.json {take, start, stop, has_flow, faces}."""
    from numpy.lib.format import open_memmap
    take, start, stop = DUMPS[name]
    d, n = DUMP / name, stop - start
    if (d / "index.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    post_in, final = (open_memmap(d / f"{k}.npy", "w+", np.uint8, (n, H, W, 3)) for k in ("post_in", "final"))
    seg_in = open_memmap(d / "seg_in.npy", "w+", np.uint8, (n, SEG_H, SEG_W, 3))
    flow = open_memmap(d / "flow.npy", "w+", np.float32, (n, SEG_H, SEG_W, 2))
    stages, tracker, has_flow, faces = chains.build_stages(chains.SHIPPED_CHAIN), chains.FaceTracker(), [], []
    for k, f in enumerate(read_stream(CLIPS / take / "tuned_flat.mkv", start, stop)):
        tracker.tick(chains.frame_ns(k))
        if k % chains.FACE_EVERY == 0:
            tracker.observe(chains.faces_of(f))
        tracker.settle()
        ctx = {"face": tracker.face, "slots": tracker.slots, "primary": tracker.primary}
        x = f.astype(np.float32) / 255
        for s in stages:
            x = s(x, ctx)
        post_in[k], final[k], seg_in[k] = u8(ctx["post_in"]), u8(x), seg_input(ctx["pre"])
        has_flow.append(ctx["flow"] is not None)
        flow[k] = flow_at_mask(ctx["flow"]) if has_flow[-1] else 0
        faces.append(list(tracker.face) if tracker.face else None)
        if k % 50 == 0:
            print(f"dump {name}: {k + 1}/{n}", file=sys.stderr, flush=True)
    assert len(has_flow) == n, (name, len(has_flow))
    for a in (post_in, final, seg_in, flow):
        a.flush()
    np.save(d / "mask.npy", oracle_all(d / "seg_in.npy", log=lambda s: print(f"dump {name}: {s}", file=sys.stderr)))
    (d / "index.json").write_text(json.dumps(dict(take=take, start=start, stop=stop, has_flow=has_flow, faces=faces)))


def load_dump(name):
    d = DUMP / name
    meta = json.loads((d / "index.json").read_text())
    meta.update({k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("post_in", "final", "flow", "mask")})
    return meta


def frame_of(dm, k):
    """(guide, fg) float32 of dump frame k: the final pass's image and the Off output."""
    return dm["post_in"][k].astype(F32) / F32(255), dm["final"][k].astype(F32) / F32(255)


def render(dm, k, z, mode, sigma=None, image=None, edge=None):
    """The background stage's u8 output for dump frame k and mask state z: mode "blur" (sigma), "image" (float
    picture), "plain" (a blur that is not mask-aware, for comparison) or "off"; `edge`: (eps, r, lo, hi), None = step 0."""
    guide, fg = frame_of(dm, k)
    if mode == "off":
        return u8(fg)
    eps, r, lo, hi = edge or chains.LOOK["edge"][2]
    raw = matte(z, guide, eps, r)
    alpha = remap(raw, lo, hi)
    if mode == "image":
        return u8(composite(fg, alpha, image))
    return u8(composite(fg, alpha, blur_background(guide, None if mode == "plain" else raw, sigma)))


def label(img, text, org=(10, 28), scale=0.75):
    for col, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    return img


def crop(img, c, w, h):
    x0, y0 = int(np.clip(c[0] - w // 2, 0, W - w)), int(np.clip(c[1] - h // 2, 0, H - h))
    return np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])


def crop_centres(face, alpha):
    """1:1 crop centres: the top of the head (hair), the left shoulder, the right arm where it meets the background
    near the bottom of the frame (no recorded take shows the hands)."""
    fx, fy, fw, fh = face
    cols = np.flatnonzero(alpha[H - 120] > 0.5)
    return {"hair": (fx + fw / 2, fy - 0.1 * fh), "left shoulder": (fx - 0.55 * fw, fy + 1.3 * fh),
            "right arm": ((cols[-1] if len(cols) else fx + 2 * fw) - 60, H - 180)}


def save(img, name):
    REVIEW.mkdir(parents=True, exist_ok=True)
    p = REVIEW / name
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(f"{p}: {img.shape[1]}x{img.shape[0]}, {p.stat().st_size / 1e6:.1f} MB", file=sys.stderr)


def sheet_blur():
    """blur_<lit|dark>.png: Off, the 5 strengths and a plain (not mask-aware) blur at the default step; per row the frame
    and 1:1 crops of the hair, the shoulder and the arm."""
    for name, k in (("lit", LIT_FRAME), ("dark", DARK_STILL)):
        dm = load_dump(name)
        z = dm["mask"][k].astype(F32) / F32(255)
        alpha = matte(z, frame_of(dm, k)[0])
        cc = crop_centres(dm["faces"][k], alpha)
        rows = [("Off", "off", None)] + [(f"blur {s:+d}: sigma {sg:g} px", "blur", sg)
                                          for s, sg in zip(range(-2, 3), chains.LOOK["blur"])]
        rows.append((f"plain blur (not mask-aware), sigma {chains.LOOK['blur'][2]:g} px", "plain", chains.LOOK["blur"][2]))
        out = []
        for text, mode, sg in rows:
            img = render(dm, k, z, mode, sg)
            cells = [label(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), text)]
            cells += [label(crop(img, c, 360, 360), part, (8, 24), 0.6) for part, c in cc.items()]
            out.append(np.hstack(cells))
        save(np.vstack(out), f"blur_{name}.png")


def make_backgrounds():
    """The three generated test pictures (H, W, 3) u8, procedural and seeded (no outside image): a dithered gradient,
    a blurred synthetic interior (window, bookshelf, plant, lamp), a high-detail mosaic with 1 px grout and letters."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    t = (0.65 * xx / W + 0.35 * yy / H)[..., None]
    grad = (1 - t) * np.array([28, 92, 120], F32) + t * np.array([236, 170, 120], F32)
    grad *= (1 - 0.25 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2))[..., None]
    gradient = np.clip(grad + rng.uniform(-0.5, 0.5, grad.shape), 0, 255).astype(np.uint8)  # dithered: no banding

    room = np.zeros((H, W, 3), np.uint8)
    room[:] = (196, 178, 152)  # wall
    cv2.rectangle(room, (0, 820), (W, H), (122, 84, 52), -1)  # floor
    for x in range(0, W, 90):
        cv2.line(room, (x, 820), (x - 120, H), (104, 70, 42), 3)
    cv2.rectangle(room, (120, 140), (700, 640), (235, 242, 250), -1)  # window
    cv2.rectangle(room, (120, 140), (700, 640), (240, 240, 236), 18)
    cv2.line(room, (410, 140), (410, 640), (240, 240, 236), 12)
    cv2.line(room, (120, 390), (700, 390), (240, 240, 236), 12)
    cv2.rectangle(room, (1250, 160), (1800, 820), (92, 64, 44), -1)  # bookshelf
    for sy in range(200, 800, 150):
        cv2.rectangle(room, (1270, sy + 120), (1780, sy + 132), (70, 48, 32), -1)
        x = 1280
        while x < 1760:
            bw = int(rng.integers(14, 34))
            cv2.rectangle(room, (x, sy + int(rng.integers(10, 40))), (x + bw, sy + 118),
                          tuple(int(v) for v in rng.integers(40, 220, 3)), -1)
            x += bw + 2
    cv2.ellipse(room, (980, 760), (90, 60), 0, 0, 360, (150, 90, 60), -1)  # plant pot and leaves
    for _ in range(40):
        a = rng.uniform(0, 2 * np.pi)
        cv2.ellipse(room, (int(980 + 120 * np.cos(a)), int(600 + 120 * np.sin(a) - 40)), (60, 18),
                    float(np.degrees(a)), 0, 360, (int(rng.integers(40, 90)), int(rng.integers(110, 170)), 60), -1)
    cv2.circle(room, (860, 300), 70, (255, 236, 180), -1)  # lamp
    interior = cv2.GaussianBlur(room, (0, 0), 7)

    mosaic = np.zeros((H, W, 3), np.uint8)
    y = 0
    while y < H:
        th, x = int(rng.integers(8, 26)), 0
        while x < W:
            tw = int(rng.integers(8, 30))
            mosaic[y:y + th, x:x + tw] = rng.integers(30, 250, 3)
            mosaic[y:y + th, x:x + 1] = mosaic[y:y + 1, x:x + tw] = 245  # 1 px grout
            x += tw
        y += th
    for _ in range(60):
        cv2.putText(mosaic, "".join(rng.choice(list("ABCDEFGHKMNPRSTWXYZ"), 4)), (int(rng.integers(0, W - 200)),
                    int(rng.integers(40, H))), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.6, 1.6)), (12, 12, 12), 2,
                    cv2.LINE_AA)
    return {"gradient": gradient, "interior": interior, "mosaic": mosaic}


def write_backgrounds():
    """make_backgrounds as .cvbg (read back and compared) and .png in REVIEW/backgrounds/."""
    out = make_backgrounds()
    (REVIEW / "backgrounds").mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        write_cvbg(REVIEW / "backgrounds" / f"{k}.cvbg", v)
        assert np.array_equal(read_cvbg(REVIEW / "backgrounds" / f"{k}.cvbg"), v)
        cv2.imwrite(str(REVIEW / "backgrounds" / f"{k}.png"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
    return out


def sheet_image():
    """image.png: the three test pictures behind the lit and the dark frame, with 1:1 crops of the hair and shoulder."""
    bgs = write_backgrounds()
    out = []
    for bname, pic in bgs.items():
        cells = []
        for name, k in (("lit", LIT_FRAME), ("dark", DARK_STILL)):
            dm = load_dump(name)
            z = dm["mask"][k].astype(F32) / F32(255)
            img = render(dm, k, z, "image", image=pic.astype(F32) / F32(255))
            cc = crop_centres(dm["faces"][k], matte(z, frame_of(dm, k)[0]))
            cells += [label(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), f"{bname} ({name})"),
                      label(crop(img, cc["hair"], 360, 360), "hair", (8, 24), 0.6),
                      label(crop(img, cc["left shoulder"], 360, 360), "left shoulder", (8, 24), 0.6)]
        out.append(np.hstack(cells))
    save(np.vstack(out), "image.png")


def _video_chunk(job):
    """Renders the video frames k0..k1-1 (worker): the top row the variants' frames at 640 x 360, the bottom row their
    1:1 640 x 720 crops around centres[k - k0]; the default blur."""
    name, variants, k0, k1, centres, note = job
    cv2.setNumThreads(1)
    dm, sigma = load_dump(name), chains.LOOK["blur"][2]
    tiles = []
    for k, zs, _ in simulate(dm["mask"], dm["flow"], dm["has_flow"], 0, {v: a for v, (_, a) in variants.items()}, k1):
        if k < k0:
            continue
        top, bottom = [], []
        for v, (text, _) in variants.items():
            img = render(dm, k, zs[v], "blur", sigma)
            top.append(label(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), text, (8, 24), 0.55))
            bottom.append(crop(img, centres[k - k0], 640, 720))
        tile = np.vstack([np.hstack(top), np.hstack(bottom)])
        tiles.append(label(tile, f"{note}  source frame {dm['start'] + k}", (8, 1068), 0.55))
    return tiles


def mover_centres(name, span, person):
    """The crop centre per dump frame: the scripted face centre of `person` in a multi-synth take's events.json (its
    path keys interpolated linearly in time, held between spans), 0.9 face widths below it."""
    dm = load_dump(name)
    spans = json.loads((CLIPS / dm["take"] / "events.json").read_text())["people"][person]["spans"]
    keys = [p for s in spans for p in s["path"]]
    t = (dm["start"] + np.arange(*span)) / 30
    x, y, w = (np.interp(t, [p[0] for p in keys], [p[i] for p in keys]) for i in (1, 2, 3))
    return list(zip(x, y + 0.9 * w))


def video(out, name, variants, span, note, centres=None):
    """An mp4 (30 fps, x264 crf 23) of `variants` ({key: (label, Feed arguments)}) side by side over dump frames span;
    the crops follow `centres` (one per frame; default: the median face)."""
    dm = load_dump(name)
    k0, k1 = span
    if centres is None:
        fx, fy, fw, fh = np.median(np.array([f for f in dm["faces"][k0:k1] if f]), 0)
        centres = [(fx + fw / 2, fy + 0.9 * fh)] * (k1 - k0)
    jobs = [(name, variants, a, min(a + 30, k1), centres[a - k0:min(a + 30, k1) - k0], note) for a in range(k0, k1, 30)]
    REVIEW.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                           "-pix_fmt", "yuv420p", "-threads", "2", str(REVIEW / out)], stdin=subprocess.PIPE)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(5) as pool:
        for tiles in pool.imap(_video_chunk, jobs):
            for t in tiles:
                ff.stdin.write(t.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"{REVIEW / out}: {(k1 - k0) / 30:.1f} s, {(REVIEW / out).stat().st_size / 1e6:.1f} MB", file=sys.stderr)


def videos_timing():
    """timing_dark.mp4, timing_synth.mp4: the mask's timing variants (a) same frame, (b) one frame late, (c) one frame
    late and warped, each with the EMA, on the dark take's motion section and the synthetic take's crossings."""
    v = {"a": ("(a) same frame + EMA", ("full", False, False, EMA_A)),
         "b": ("(b) 1 frame late + EMA", ("full", True, False, EMA_A)),
         "c": ("(c) 1 frame late + EMA, warped by the flow", ("full", True, True, EMA_A))}
    video("timing_dark.mp4", "dark", v, DARK_MOTION, "dark take, motion section, blur 0")
    video("timing_synth.mp4", "synth", v, SYNTH_MOTION, "multi-synth-a (synthetic composite), blur 0; crops follow B",
          mover_centres("synth", SYNTH_MOTION, "B"))


def feed_args(rate, timing="previous"):
    """The Feed arguments of the stage at `rate` and `timing` (look `segmentation_timing`): (rate, late, warp_on, a)."""
    return rate, TIMING[timing]["late"], TIMING[timing]["warp_on"], EMA_A


def video_rate():
    """rate_30_vs_15.mp4: 30 Hz as shipped against 15 Hz held and 15 Hz warped, on the dark take's motion section."""
    t = TIMING["previous"]
    v = {"full": ("30 Hz: " + ("1 frame late" if t["late"] else "same frame") + " + EMA" + (", warped" if t["warp_on"] else ""),
                  feed_args("full")),
         "hold": ("15 Hz: 1 frame late + EMA, held", ("light", True, False, EMA_A)),
         "warp": ("15 Hz: 1 frame late + EMA, warped", ("light", True, True, EMA_A))}
    video("rate_30_vs_15.mp4", "dark", v, DARK_MOTION, "dark take, motion section, blur 0")


def sheet_failclosed():
    """failclosed.png: what the stage shows with no mask. Rows: startup in Blur and in Image mode (the network opens
    SEG_READY frames after the mode turns on; its first mask arrives a frame later), an NPU outage from frame OUTAGE on
    (the last mask is held for HOLD_NS, warped, then the whole frame is background), and an Image mode whose file is
    missing (the stage falls back to the blur)."""
    dm = load_dump("lit")
    sigma = chains.LOOK["blur"][2]
    pic = make_backgrounds()["interior"].astype(F32) / F32(255)
    feed = {"z": feed_args("full")}
    last = OUTAGE + math.ceil(HOLD_NS * 30 / 1e9) + 2
    start = list(simulate(dm["mask"], dm["flow"], dm["has_flow"], 0, feed, 7, ready=SEG_READY))
    outage = list(simulate(dm["mask"], dm["flow"], dm["has_flow"], 0, feed, last, outage=range(OUTAGE, last)))
    th = lambda img, text: label(cv2.resize(img, (384, 216), interpolation=cv2.INTER_AREA), text, (6, 20), 0.45)  # noqa: E731

    def note(z, k):
        return f"frame {k}: " + ("no mask, all background" if z is None else "mask")

    rows = [[th(render(dm, k, zs["z"], "blur", sigma), "blur " + note(zs["z"], k)) for k, zs, _ in start],
            [th(render(dm, k, zs["z"], "image", image=pic), "image " + note(zs["z"], k)) for k, zs, _ in start]]
    keep = [OUTAGE - 1, OUTAGE, OUTAGE + 1, OUTAGE + 8, last - 3, last - 2, last - 1]
    rows.append([th(render(dm, k, outage[k][1]["z"], "blur", sigma), "outage " + note(outage[k][1]["z"], k)) for k in keep])
    log = io.StringIO()
    with contextlib.redirect_stderr(log):  # the stage itself: its fallback and its log line
        stage = chains.Background({"background": "image", "background_image": "/nonexistent/background.cvbg"})
    assert stage.image is None
    panel = np.zeros((216, 6 * 384, 3), np.uint8)
    for j, t in enumerate(["The stage, Image mode with a missing file, logs:", log.getvalue().strip(),
                           "and composites over the blur at the look's `blur` step (left)."]):
        label(panel, t, (10, 40 + 34 * j), 0.6)
    rows.append([th(render(dm, LIT_FRAME, dm["mask"][LIT_FRAME].astype(F32) / F32(255), "blur", sigma),
                    "image file missing: the blur"), panel])
    save(np.vstack([np.hstack(r) for r in rows]), "failclosed.png")


EDGE_LABELS = ("Tighter", "Tight", "Default", "Soft", "Softer")
EDGE_FLAT = {"lit": (24, 34, 70), "dark": (205, 208, 212)}  # a picture that contrasts with each room's own background


def sheet_edge():
    """edge.png: the 5 `edge` steps in Image mode over a flat picture that contrasts with the room (dark navy behind the
    lit frame, light grey behind the dark one: a fringe of the original background shows most there); per row the lit
    frame and 1:1 crops of the hair and the left shoulder of the lit and the dark frame."""
    rows = []
    for step, edge in zip(range(-2, 3), chains.LOOK["edge"]):
        cells = []
        for name, k in (("lit", LIT_FRAME), ("dark", DARK_STILL)):
            dm = load_dump(name)
            z = dm["mask"][k].astype(F32) / F32(255)
            pic = np.broadcast_to(np.array(EDGE_FLAT[name], F32) / F32(255), (H, W, 3))
            img = render(dm, k, z, "image", image=pic, edge=edge)
            cc = crop_centres(dm["faces"][k], matte(z, frame_of(dm, k)[0]))
            if name == "lit":
                text = f"edge {step:+d} {EDGE_LABELS[step + 2]}: eps {edge[0]:g} r {edge[1]} lo {edge[2]:g} hi {edge[3]:g}"
                cells.append(label(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), text, (8, 24), 0.5))
            cells += [label(crop(img, cc[part], 360, 360), f"{name} {part}", (8, 24), 0.6)
                      for part in ("hair", "left shoulder")]
        rows.append(np.hstack(cells))
    save(np.vstack(rows), "edge.png")


REVIEWS = {"blur": sheet_blur, "image": sheet_image, "edge": sheet_edge, "timing": videos_timing, "rate": video_rate,
           "failclosed": sheet_failclosed}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help=f"the review material -> {REVIEW}")
    r.add_argument("--only", help="comma list of " + ",".join(REVIEWS))
    sub.add_parser("dump", help=f"only the chain runs the review renders from -> {DUMP}")
    c = sub.add_parser("cvbg", help="cover-fit an image into a .cvbg")
    c.add_argument("src", type=Path)
    c.add_argument("dst", type=Path)
    a = ap.parse_args()
    if a.cmd == "cvbg":
        img = cv2.imread(str(a.src), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"{a.src}: not an image OpenCV reads")
        write_cvbg(a.dst, cover_fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        return
    for name in DUMPS:
        dump(name)
    if a.cmd == "review":
        for k in (a.only.split(",") if a.only else REVIEWS):
            REVIEWS[k]()


if __name__ == "__main__":
    main()
