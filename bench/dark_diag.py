#!/usr/bin/env python3
"""Diagnosis of the two ultra-dark artifacts on a lights-off take (the face "ghost" and the "dancing" grain), with
prototype fixes measured against the shipped chain. Nothing here changes `chains.py` or any engine code: the shipped
stages are subclassed / their flow object replaced inside this script (`Flow`, `DiagDenoise`, `MafToneX`).

    ~/.cache/clearvideo/venv/bin/python bench/dark_diag.py <command> [...]

Commands (each writes a json/npz under <take>/diag/work/; `assemble` builds the deliverables from them):
    selftest                          the replicas equal the shipped chain bit for bit on a few frames
    scale                             noise at the flow's resolution (480x270) vs the NLF's (1080p)
    snr                               face input SNR (NLF-based and direct) on the dark take and the 4 comparison takes
    stages <look> <still|motion>      A: the shipped chain stage by stage (contrast / colour / texture per stage)
    ghostexp <take> <look> <variant>  A: experiments (i) SNR-capped face lift, (ii) others
    swirl <seg> <look> <flow> [--k K] B: flow shipped / zero / gated on a segment of the dark take
    litdim <take> <flow> <look>       B: the gate on a lit / dim take
    assemble                          ghost_sheet.png, swirl.mp4, metrics.json

Run under `nice -n 15 env OMP_NUM_THREADS=4`. The dark take must have a tuned_flat.mkv (ffmpeg -f mjpeg -framerate 30
-i take.mjpeg -c copy tuned_flat.mkv)."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import chains as C  # noqa: E402

W, H = C.W, C.H
LUMA = C.LUMA
DARK = C.CLIPS / "dark-20261208-015240"
DIAG = DARK / "diag"
WORK = DIAG / "work"
COMPARE = {"lit_143831": "20261206-143831", "dim_145214": "20261206-145214", "dark_235558": "20261206-235558",
           "lit_012544": "20261207-012544"}
USER_LOOK = {"room": -1, "face": 0, "color": 1, "sharpness": 2, "warmth": 1, "denoise": -1}
LOOKS = {"default": {}, "user": USER_LOOK, "user_dn1": {**USER_LOOK, "denoise": 1}, "user_dn2": {**USER_LOOK, "denoise": 2}}  # the last two: the swirl probe's stronger MCTF

# Segments of the dark take (source frame indices; the take is 30 fps): still 0-15 s, head movement 15-30 s (the big
# movement is at 18-21 s, from the frame-difference energy), still again. A run starts cold, so each starts ~30 frames
# before the frames it measures.
SEG = {"still": dict(start=100, n=330, measure_from=280, video_from=130),    # runs 100..429; video 130..429 (10 s), measures 280..429
       "motion": dict(start=450, n=330, measure_from=480, video_from=480)}   # runs 450..779; measures and videos 480..779 (10 s)
FAST_ENERGY = 0.35   # frame-difference energy (mean |dY| of 240x135 luma) above which a frame is "fast motion"
SIGMA_SCALE = 0.7    # sigma at 480x270 / sigma of the NLF (1080p); measured by `scale` on the dark take (white noise: 0.25)
BRIGHT = 4.0         # linear-light gain of the brightened copies (sheet, video)
GRAIN_FRAMES = 150  # frames of a swirl run (from its measure_from) whose grain coherence is measured
CROP = (500, 280, 800, 600)  # x, y, w, h of the swirl video panels (1:1)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def jdump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def brighten(img, gain=BRIGHT):
    """Fixed linear-light gain on an sRGB image (u8 or float [0,1]) -> u8; clips."""
    x = img.astype(np.float32) / 255 if img.dtype == np.uint8 else img.astype(np.float32)
    return to_u8(C.to_srgb(C.to_lin(x) * gain))


def iter_frames(clip, start, n):
    """The frames start..start+n-1 of a take clip as uint8 RGB, streamed (chains.read_frames, without holding them)."""
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(clip), "-fps_mode", "passthrough",
                          "-vf", f"select=gte(n\\,{start})", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-"], stdout=subprocess.PIPE)
    size = W * H * 3
    try:
        for _ in range(n):
            buf = p.stdout.read(size)
            if len(buf) < size:
                return
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        p.kill()
        p.wait()


def n_frames(clip):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(clip)], capture_output=True, text=True)
    return int(out.stdout.strip().strip(","))


def motion_energy(take=DARK):
    """Per frame mean |dY| of the 240x135 luma (the frame-difference energy: noise floor ~0.23 on the dark take)."""
    f = WORK / "motion_energy.npy"
    if take == DARK and f.exists():
        return np.load(f)
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(take / "tuned_flat.mkv"), "-vf",
                          "scale=240:135:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True,
                         check=True).stdout
    e = np.abs(np.diff(np.frombuffer(raw, np.uint8).reshape(-1, 135, 240).astype(np.float32), axis=0)).mean((1, 2))
    e = np.concatenate([[e[0]], e])
    if take == DARK:
        WORK.mkdir(parents=True, exist_ok=True)
        np.save(f, e)
    return e


def core_box(face):
    """The face core as FaceTone sees it: (y0, y1, x0, x1)."""
    fx, fy, fw, fh = face
    return fy + fh // 5, fy + 4 * fh // 5, fx + fw // 5, fx + 4 * fw // 5


def outside(face, pad=0.5, step=1):
    """bool (H/step, W/step): True outside the face box grown by pad * its size on every side (the "static background")."""
    m = np.ones((H // step, W // step), bool)
    if face is not None:
        fx, fy, fw, fh = face
        x0, x1 = max(0, int((fx - pad * fw) // step)), min(W // step, int(math.ceil((fx + fw * (1 + pad)) / step)))
        y0, y1 = max(0, int((fy - pad * fh) // step)), min(H // step, int(math.ceil((fy + fh * (1 + pad)) / step)))
        m[y0:y1, x0:x1] = False
    return m


# --------------------------------------------------------------------------------------------------------------------
# The flow: shipped DIS, zero, or DIS gated by the significance of the patch SSD gain (`DiagDenoise._flow`; the shipped gate is now
# `chains.AdaptiveDenoise._flow`, k = 3, scale 0.7, which this reproduces in mode "gate")
class Flow:
    """`calc(y8, prev_y8, None)` as cv2's DIS, returning the flow `AdaptiveDenoise` warps with (960x540 pixel units,
    current -> previous). mode "dis": as shipped; "zero": no motion; "gate": a vector is kept only where, at 480x270,
    z = (SSD8x8(zero motion) - SSD8x8(flow)) / (0.177 * 2 sigma^2) > k.

    The 480x270 image is the 2x2 mean of y8 (DN), the flow is y8's flow area-averaged to 480x270 and halved (pixel units
    there), the SSD is the mean over the 8x8 patch centred on each pixel (boxFilter), the pixel's level is the patch mean / 255.
    0.177 = sqrt(2/64): the std of the mean of 64 squared differences of variance 2 sigma^2 (white noise).
    sigma (DN at 480x270) = scale x the NLF at that level (scale a number: the ratio of the noise at 480x270 to the NLF's) or
    scale == "auto": an NLF measured at 480x270 itself, with the shipped estimator (`_calibrate`: 1.4826 MAD / sqrt 2 of the
    frame difference over flat pixels per band, running mean then EMA 0.9, unseen bands interpolated) on c - p with no flow
    (flat pixels do not depend on it).
    scale == "emp": the chance spread is not predicted from sigma but measured: per band, 1.4826 MAD of the zero-motion SSD8x8
    over flat static patches (flat as for "auto"; running mean then EMA 0.9, unseen bands interpolated), so noise correlation
    (fewer independent samples per patch than 64) is included; sigma is then only reported (sqrt(spread / 0.354)).
    `z` (the statistic) is computed in "dis" mode too, for the null distribution; `keep` only in "gate" mode."""
    Q = (W // 4, H // 4)
    BINS = C.AdaptiveDenoise.BINS

    def __init__(self, mode="dis", k=3.0, scale=SIGMA_SCALE):
        self.mode, self.k, self.scale = mode, k, scale
        self.auto, self.emp = scale == "auto", scale == "emp"
        self.spr_c, self.seen_s = np.full(8, 0.177 * 2 * (0.006 * 255 * 0.7) ** 2, np.float32), np.zeros(8, np.int32)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if mode != "zero" else None
        self.owner = None  # the AdaptiveDenoise whose NLF gives sigma
        self.gx, self.gy = np.meshgrid(np.arange(self.Q[0], dtype=np.float32), np.arange(self.Q[1], dtype=np.float32))
        self.raw = self.keep = self.out = self.z = None
        self.ssd0 = self.ssdf = self.sig = None
        self.nlf_c, self.seen_c = np.full(8, 0.006 * 255 * 0.7, np.float32), np.zeros(8, np.int32)

    @staticmethod
    def half(y8):
        """The 480x270 luma: the 2x2 mean of the 960x540 u8 luma (float32, DN)."""
        h, w = y8.shape
        return y8.astype(np.float32).reshape(h // 2, 2, w // 2, 2).mean((1, 3))

    def update_sigma(self, c, p):
        d = c - p
        blur = cv2.GaussianBlur(c / 255, (0, 0), 1)
        flat = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1)) < 0.02
        idx = np.minimum((c / 255 * 8).astype(np.int32), 7)
        for b in range(8):
            m = flat & (idx == b)
            if m.sum() < 500:
                continue
            sel = d[m]
            s = max(1.4826 * float(np.median(np.abs(sel - np.median(sel)))) / np.sqrt(2), 0.0015 * 255 * 0.5)
            self.nlf_c[b] += max(0.1, 1 / (self.seen_c[b] + 1)) * (s - self.nlf_c[b])
            self.seen_c[b] += 1
        ok = self.seen_c > 0
        if ok.any() and not ok.all():
            self.nlf_c[~ok] = np.interp(self.BINS[~ok], self.BINS[ok], self.nlf_c[ok])

    def update_spread(self, c, ssd0):
        blur = cv2.GaussianBlur(c / 255, (0, 0), 1)
        flat = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1)) < 0.02
        idx = np.minimum((c / 255 * 8).astype(np.int32), 7)
        for b in range(8):
            m = flat & (idx == b)
            if m.sum() < 500:
                continue
            sel = ssd0[m]
            s = 1.4826 * float(np.median(np.abs(sel - np.median(sel))))
            self.spr_c[b] += max(0.1, 1 / (self.seen_s[b] + 1)) * (max(s, 1e-3) - self.spr_c[b])
            self.seen_s[b] += 1
        ok = self.seen_s > 0
        if ok.any() and not ok.all():
            self.spr_c[~ok] = np.interp(self.BINS[~ok], self.BINS[ok], self.spr_c[ok])

    def gate(self, y8, prev_y8, raw):
        c, p = self.half(y8), self.half(prev_y8)
        if self.auto:
            self.update_sigma(c, p)
        f = cv2.resize(raw, self.Q, interpolation=cv2.INTER_AREA) * 0.5
        pw = cv2.remap(p, self.gx + f[..., 0], self.gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        box = lambda a: cv2.boxFilter(a, -1, (8, 8), normalize=True, borderType=cv2.BORDER_REPLICATE)  # noqa: E731
        ssd0, ssdf = box((c - p) ** 2), box((c - pw) ** 2)
        lvl = box(c) / 255
        if self.emp:
            self.update_spread(c, ssd0)
            spread = np.interp(lvl, self.BINS, self.spr_c).astype(np.float32)
            sig = np.sqrt(spread / 0.354)
        else:
            table = self.nlf_c if self.auto else self.owner.nlf * 255 * self.scale
            sig = np.interp(lvl, self.BINS, table).astype(np.float32)
            spread = 0.177 * 2 * sig ** 2
        self.ssd0, self.ssdf, self.sig = ssd0, ssdf, sig
        self.z = (ssd0 - ssdf) / spread
        return self.z > self.k

    def calc(self, y8, prev_y8, _):
        if self.mode == "zero":
            self.raw, self.keep, self.z = None, None, None
            self.out = np.zeros((y8.shape[0], y8.shape[1], 2), np.float32)
            return self.out
        self.raw = self.dis.calc(y8, prev_y8, None)
        keep = self.gate(y8, prev_y8, self.raw)
        if self.mode == "dis":
            self.keep, self.out = None, self.raw
        else:
            self.keep = keep
            self.out = self.raw * cv2.resize(keep.astype(np.float32), (y8.shape[1], y8.shape[0]),
                                             interpolation=cv2.INTER_NEAREST)[..., None]
        return self.out


def bandpass(z, lo=1.0, hi=4.0):
    """Difference of Gaussians (sigma lo - sigma hi), the band that holds a face's fine detail at 1080p."""
    return cv2.GaussianBlur(z, (0, 0), lo) - cv2.GaussianBlur(z, (0, 0), hi)


def detail_snr_of(y, warped_y, face, margin=16):
    """The face's detail SNR in one frame: the band-pass (sigma 1 - 4) std of the face core (signal + noise, DN) against that
    of the noise, taken from the flow-compensated frame difference (y - warped previous y) / sqrt 2 on the same core.
    detail = sqrt(max(var_core - var_noise, 0)); returns (detail / noise, detail DN, noise DN)."""
    y0, y1, x0, x1 = core_box(face)
    ys, xs = slice(max(0, y0 - margin), y1 + margin), slice(max(0, x0 - margin), x1 + margin)
    a, d = y[ys, xs] * 255, (y[ys, xs] - warped_y[ys, xs]) * 255
    c = (slice(y0 - ys.start, y1 - ys.start), slice(x0 - xs.start, x1 - xs.start))
    v_tot, v_noise = float(bandpass(a)[c].var()), float(bandpass(d)[c].var()) / 2
    detail = math.sqrt(max(v_tot - v_noise, 0.0))
    return detail / max(math.sqrt(v_noise), 1e-6), detail, math.sqrt(v_noise)


class DiagDenoise(C.AdaptiveDenoise):
    """The shipped pre-chain with a swappable flow, publishing the face input SNR in ctx: the face-core median of the
    deblocked input luma over the NLF at that level (`face_level`, `face_sigma`, `face_snr`), and the face's detail SNR
    (`detail_snr_raw` of the frame, `detail_snr` its EMA 0.9: `detail_snr_of`)."""

    def __init__(self, look=None, flow="dis", k=3.0, scale=SIGMA_SCALE):
        super().__init__(look=look)
        self.flow = Flow(flow, k, scale)
        self.flow.owner = self
        self.dsnr = None

    def _flow(self, y8, prev_y8):
        """The diagnosis' own flow (`Flow`: dis / zero / gate), instead of the shipped gate of `AdaptiveDenoise`."""
        out = self.flow.calc(y8, prev_y8, None)
        keep = self.flow.keep   # None (dis, zero): every vector kept, for the tap the shipped chain publishes
        self.flow_keep = np.ones((H // 4, W // 4), bool) if keep is None else keep
        return out

    def __call__(self, x, ctx):
        out = super().__call__(x, ctx)
        face, taps = ctx.get("face"), ctx["taps"]
        if face is not None and taps.get("pre_y") is not None:
            y0, y1, x0, x1 = core_box(face)
            level = float(np.median(taps["pre_y"][y0:y1, x0:x1]))
            sigma = float(np.interp(level, self.BINS, self.nlf))
            ctx.update(face_level=level, face_sigma=sigma, face_snr=level / sigma,
                       bg_level=float(np.median(taps["pre_y"][::4, ::4][outside(face, 0.5, 4)])),
                       p95_in=float(np.percentile(taps["pre_y"][::8, ::8], 95)))
            if taps.get("pre_warped_y") is not None:
                raw, detail, noise = detail_snr_of(taps["pre_y"], taps["pre_warped_y"], face)
                self.dsnr = raw if self.dsnr is None else 0.9 * self.dsnr + 0.1 * raw
                ctx.update(detail_snr_raw=raw, detail_snr=self.dsnr, detail_dn=detail, detail_noise_dn=noise)
        return out


# --------------------------------------------------------------------------------------------------------------------
# The post stages with taps and the experiments' knobs
class FaceToneX(C.FaceTone):
    """chains.FaceTone, same arithmetic, with an optional fade of the largest gain: fade=(key, s0, s1): max_gain' =
    exp(log(max_gain) * smoothstep((ctx[key] - s0) / (s1 - s0))), key "face_snr" (face-core level / NLF) or "detail_snr"."""

    def __init__(self, *a, fade=None, **kw):
        super().__init__(*a, **kw)
        self.fade = fade

    def __call__(self, x, ctx):
        face = ctx.get("face")
        if face is None:
            return x
        lin = C.to_lin(x)
        fx, fy, fw, fh = face
        core = lin[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5] @ LUMA
        med = float(np.median(core))
        max_gain = self.max_gain
        ctx["face_fade"] = 1.0
        if self.fade is not None and ctx.get(self.fade[0]) is not None:
            key, s0, s1 = self.fade
            ctx["face_fade"] = fade = smoothstep((ctx[key] - s0) / (s1 - s0))
            max_gain = math.exp(math.log(self.max_gain) * fade)
        g = np.log(np.clip(self.target_lin / max(med, 1e-4), self.min_gain, max_gain))
        self.log_gain = g if self.log_gain is None else self.ema * self.log_gain + (1 - self.ema) * g
        ctx["face_core_median"], ctx["face_log_gain"], ctx["face_max_gain_eff"] = med, self.log_gain, max_gain
        s = 8
        m = np.zeros((H // s, W // s), np.float32)
        cv2.ellipse(m, ((fx + fw // 2) // s, (fy + fh // 2) // s), (int(fw * 0.9) // s, int(fh * 0.9) // s),
                    0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), fw * 0.35 / s)
        m = cv2.resize(m / max(float(m.max()), 1e-6), (W, H))
        gain = np.exp(self.log_gain * (self.global_share + (1 - self.global_share) * m))
        l_in = lin @ LUMA
        l_out = l_in * gain
        knee = 0.55
        sh = np.where(l_out > knee, knee + (1 - knee) * (1 - np.exp(-(l_out - knee) / (1 - knee))), l_out)
        l_fin = np.maximum(np.minimum(l_out, sh), np.minimum(l_in, l_out))
        return C.to_srgb(lin * (l_fin / np.maximum(l_in, 1e-5))[..., None])


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class ToeX(C.ShadowToe):
    """chains.ShadowToe, same arithmetic, with an optional limit on how far the face may stand above its surround after the toe:
    cap=(R_lo, R_hi, key, s0, s1): R = R_lo * (R_hi / R_lo) ** smoothstep((ctx[key] - s0) / (s1 - s0)) (the limit, as a linear-
    luma ratio, is R_lo at low SNR and R_hi at high SNR), face = median of the face core, surround = median of the ring between
    0.1 and 0.5 face sizes outside the face box (both of the toe's input luma). The toe's strength b_eff is scaled by the largest
    m in [0, 1] (bisection) for which face / surround after the toe is <= R (m = 1 when it already is); m is smoothed (EMA 0.9)."""

    def __init__(self, *a, cap=None, **kw):
        super().__init__(*a, **kw)
        self.cap, self.m = cap, 1.0

    def curve(self, y, b_eff):
        return np.maximum(y - b_eff * np.maximum(1 - y / self.pivot, 0) ** 2, 0)

    def __call__(self, x, ctx):
        y = x @ LUMA
        bp = float(np.percentile(y[::8, ::8], 0.5))
        self.bp = bp if self.bp is None else self.ema * self.bp + (1 - self.ema) * bp
        b = min(self.bp, 0.6 * self.pivot)
        ctx["toe_bp"], ctx["toe_b"] = self.bp, b
        if b <= self.black:
            return x
        b_eff = (b - self.black) / (1 - b / self.pivot) ** 2
        face = ctx.get("face")
        if self.cap is not None and face is not None:
            r_lo, r_hi, key, s0, s1 = self.cap
            fade = smoothstep((ctx[key] - s0) / (s1 - s0)) if ctx.get(key) is not None else 1.0
            limit = r_lo * (r_hi / r_lo) ** fade
            y0, y1, x0, x1 = core_box(face)
            ring = outside(face, 0.1, 4) & ~outside(face, 0.5, 4)  # between the face box grown by 0.1 and by 0.5
            yf, ys = float(np.median(y[y0:y1, x0:x1])), float(np.median(y[::4, ::4][ring]))
            lin = lambda v: float(C.to_lin(np.float32(v)))  # noqa: E731
            ratio = lambda m: lin(self.curve(yf, m * b_eff)) / max(lin(self.curve(ys, m * b_eff)), 1e-6)  # noqa: E731
            if ratio(1.0) <= limit:
                m = 1.0
            else:
                lo, hi = 0.0, 1.0
                for _ in range(14):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if ratio(mid) <= limit else (lo, mid)
                m = lo
            self.m = 0.9 * self.m + 0.1 * m
            b_eff *= self.m
            ctx.update(toe_limit=limit, toe_m=self.m, toe_m_raw=m, toe_ratio_before=ratio(1.0))
        f = self.curve(y, b_eff)
        return np.clip(x * (f / np.maximum(y, 1e-4))[..., None], 0, 1)


class MafToneX(C.MafTone):
    """chains.MafTone, same arithmetic, exposing its inner stages (ctx s_anchor, s_face) and taking FaceToneX's `fade`."""

    def __init__(self, look=None, fade=None):
        super().__init__(look)
        p = C.look_params(look)
        self.face = FaceToneX(target=p["face_target"], max_gain=p["face_max_gain"], min_gain=1.0, global_share=0.0,
                              fade=fade)

    def __call__(self, x, ctx):
        lin = C.to_lin(x)
        p95 = float(np.percentile(lin[::8, ::8] @ LUMA, 95))
        k = float(np.clip(self.target / max(p95, 1e-4), C.ANCHOR_FLOOR, 1.0))
        self.k = k if self.k is None else 0.9 * self.k + 0.1 * k
        ctx["anchor_k"] = self.k
        ctx["s_anchor"] = a = C.to_srgb(lin * self.k)
        x = ctx["s_face"] = self.face(a, ctx)
        if self.warm is not None:
            x = C.to_srgb(C.to_lin(x) * self.warm)
        ycc = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2YCrCb)
        ycc[..., 1:] = 0.5 + (ycc[..., 1:] - 0.5) * self.sat
        return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)


class Pipe:
    """The shipped chain (AdaptiveDenoise, SVDLUT, MafTone, ShadowToe, AdaptiveSharpen), one frame at a time, returning
    every stage's output: cam, pre, svdlut, anchor, facelift, maf (warmth + colour), toe, final. full=False: pre only.
    `fade` (FaceToneX) and `toe_cap` (ToeX) are the experiments; None = shipped."""
    STAGES = ("cam", "pre", "svdlut", "anchor", "facelift", "maf", "toe", "final")

    def __init__(self, look=None, flow="dis", k=3.0, full=True, scale=SIGMA_SCALE, fade=None, toe_cap=None):
        self.pre = DiagDenoise(look, flow, k, scale)
        self.full = full
        if full:
            self.svd, self.maf = C.SVDLUT_SHIPPED(), MafToneX(look, fade)
            self.toe, self.sharp = ToeX(cap=toe_cap), C.AdaptiveSharpen(look=look)

    def __call__(self, x, ctx):
        o = {"cam": x, "pre": self.pre(x, ctx)}
        if self.full:
            o["svdlut"] = self.svd(o["pre"], ctx)
            o["maf"] = self.maf(o["svdlut"], ctx)
            o["anchor"], o["facelift"] = ctx["s_anchor"], ctx["s_face"]
            o["toe"] = self.toe(o["maf"], ctx)
            o["final"] = self.sharp(o["toe"], ctx)
        return o


def run(clip, start, n, pipe, cb):
    """chains.run_chain's loop (the face tracked on every FACE_EVERY-th frame), calling cb(i, src, frame_u8, x, ctx, outs)."""
    track, face = C.FaceTrack(), None
    for i, f in enumerate(iter_frames(clip, start, n)):
        if i % C.FACE_EVERY == 0:
            face = track.update(C.face_of(f))
        x = f.astype(np.float32) / 255
        ctx = {"face": face, "taps": {}}
        outs = pipe(x, ctx)
        cb(i, start + i, f, x, ctx, outs)


# --------------------------------------------------------------------------------------------------------------------
def cmd_selftest(a):
    look = USER_LOOK
    take = DARK / "tuned_flat.mkv"
    ref_stages = C.build_stages(C.SHIPPED_CHAIN, look)
    pipe = Pipe(look)
    ref, got = [], []
    track, face = C.FaceTrack(), None
    for i, f in enumerate(iter_frames(take, 200, 10)):
        if i % C.FACE_EVERY == 0:
            face = track.update(C.face_of(f))
        x = f.astype(np.float32) / 255
        r, ctx = x, {"face": face}
        for s in ref_stages:
            r = s(r, ctx)
        ref.append(r)
        got.append(pipe(x, {"face": face, "taps": {}})["final"])
    d = [float(np.abs(r - g).max()) for r, g in zip(ref, got)]
    log("max |shipped - replica| per frame:", d)
    out = {"max_abs_diff_per_frame": d, "frames": len(d), "equal": max(d) == 0.0}
    jdump(WORK / "selftest.json", out)
    print(json.dumps(out))



class Welford:
    """Running per-pixel mean and variance (float64) of a stack of same-shaped arrays."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, None, None

    def add(self, x):
        x = x.astype(np.float64)
        if self.n == 0:
            self.mean, self.m2 = np.zeros_like(x), np.zeros_like(x)
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def std(self):
        return np.sqrt(self.m2 / max(self.n - 1, 1))


def all_takes():
    return {"dark_015240": DARK, **{k: C.CLIPS / v for k, v in COMPARE.items()}}


def take_span(name):
    """(start, n, [first frame whose statistics count]) of the run used for a take's still-noise numbers: the dark take's
    still segment, a comparison take's whole recording (60-82 frames) from frame 5."""
    if name.startswith("dark_0152"):
        return 100, 300, 160
    total = n_frames(all_takes()[name] / "tuned_flat.mkv")
    return 5, total - 5, 20


def still_window(name, length=30):
    """The `length` consecutive source frames of the least frame-difference energy in the take's measured span."""
    start, n, first = take_span(name)
    e = motion_energy(all_takes()[name])
    lo, hi = first, start + n
    best = min(range(lo, hi - length + 1), key=lambda s: float(e[s + 1:s + length].mean()))
    return best, length, float(e[best + 1:best + length].mean())


def band_of(level):
    return np.minimum((np.asarray(level) * 8).astype(np.int32), 7)


def cmd_scale(a):
    """Noise at the flow's resolution (the 480x270 2x2 mean of y8) against the NLF's (1080p luma), from the temporal std of
    static background pixels over a still window of each take, and the chance spread of the 8x8 patch SSD at 480x270."""
    out = {}
    for name, d in all_takes().items():
        s, n, e = still_window(name, 40)
        wf = {k: Welford() for k in ("y", "y8", "c")}
        union, prev_c, ssd, d2all = None, None, [], []
        for i, f in enumerate(iter_frames(d / "tuned_flat.mkv", s, n)):
            x = f.astype(np.float32) / 255
            y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)[..., 0]
            y8 = cv2.resize((y * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            c = Flow.half(y8)
            if i % 5 == 0:
                det = C.face_of(f)
                m = outside(det, 0.5, 4)
                union = m if union is None else union & m
            wf["y"].add(y * 255), wf["y8"].add(y8), wf["c"].add(c)
            if prev_c is not None:
                d2 = (c - prev_c) ** 2
                ssd.append(cv2.boxFilter(d2, -1, (8, 8), normalize=True, borderType=cv2.BORDER_REPLICATE)[4::8, 4::8])
                d2all.append(d2[::4, ::4])
            prev_c = c
        bg = union
        sd = {k: (w.std()[::4, ::4] if k == "y" else w.std()[::2, ::2] if k == "y8" else w.std()) for k, w in wf.items()}
        med = {k: float(np.median(v[bg])) for k, v in sd.items()}
        ssd = np.stack(ssd)[:, bg[4::8, 4::8]]
        v = float(np.stack(d2all)[:, bg[::4, ::4]].mean())  # mean squared difference of consecutive frames = 2 sigma^2
        band = band_of(wf["c"].mean / 255)
        per_band = {int(b): float(np.median(sd["y"][bg & (band == b)])) for b in range(8) if (bg & (band == b)).sum() > 2000}
        out[name] = dict(window=[s, n], energy=e, bg_px=int(bg.sum()), sigma_y_dn=med["y"], sigma_y8_dn=med["y8"],
                         sigma_c_dn=med["c"], c_over_y=med["c"] / med["y"], y8_over_y=med["y8"] / med["y"],
                         white_c_over_y=0.25, ssd_mean=float(ssd.mean()), ssd_std=float(ssd.std()),
                         ssd_std_over_mean=float(ssd.std() / ssd.mean()), white_ssd_std_over_mean=0.177,
                         n_eff_patch=float(2 / (ssd.std() / ssd.mean()) ** 2), pair_diff_var_over_2sigma2=v / (2 * med["c"] ** 2),
                         sigma_y_dn_per_band=per_band)
        log(name, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in out[name].items()}))
    jdump(WORK / "scale.json", out)
    print(json.dumps(out))


# --------------------------------------------------------------------------------------------------------------------
# B. swirl
def _parab(v0, v1, v2):
    den = v0 - 2 * v1 + v2
    return 0.0 if den >= 0 else float(np.clip(0.5 * (v0 - v2) / den, -0.5, 0.5))


def grain_stats(rp, rc, bg, dis, raw_p=None, raw_c=None, T=32, R=4, thr=0.25):
    """How the grain of a signal moves between two consecutive frames. rp, rc: the signal's residual (the frame minus its temporal mean
    over the window, high-passed with sigma 2: the grain, without the static scene), 960x540 float, over the static background `bg`
    (bool 540x960). A white (independent) grain has ncc ~ 0 at every shift; a grain the temporal filter carries along has a high
    NCC at the shift it moved by.
    ncc0 / nccmax: median over 32x32 tiles of the normalised cross-correlation (tile of rc against rp) at zero shift / at the best
      shift within +-4 px (pure noise: nccmax ~ 0.1 from the 81 shifts); ncc_found: fraction of tiles with nccmax > thr (a grain
      pattern persisted); ncc_shift: median |best shift| of those tiles (px at 960x540, sub-pixel by parabola); ncc_moving: fraction of
      all tiles with nccmax > thr and shift >= 0.5 px (the grain moved); ncc_shift_coh: sum |vector sum| / sum |vector| over 3x3-tile
      neighbourhoods of the found shifts (1: every neighbourhood moves one way);
    oflow_*: DIS flow rc -> rp (both scaled to u8, std 25 around 128) on bg: |F| median / p90 (px at 960x540) and oflow_coh =
      sum_cells |sum F| / sum_cells sum |F| over 20x20-px cells (DIS is smooth: ~0.9 even on noise, read it relative to the input);
    oraw_*: the same DIS flow on the signals themselves (raw_c -> raw_p, the 960x540 frames, rounded to u8 as a viewer gets them): the
      flow between consecutive outputs; oraw_med / oraw_p90 / oraw_coh as above."""
    g = 25.0 / max(float(rc[bg].std()), 1e-6)
    u8 = lambda a: np.clip(128 + g * a + 0.5, 0, 255).astype(np.uint8)  # noqa: E731
    F = dis.calc(u8(rc), u8(rp), None)
    m = np.hypot(F[..., 0], F[..., 1])
    out = {"oflow_med": float(np.median(m[bg])), "oflow_p90": float(np.percentile(m[bg], 90))}
    cell = 20
    sv = F.reshape(27, cell, 48, cell, 2).sum((1, 3))
    sm = m.reshape(27, cell, 48, cell).sum((1, 3))
    bgc = bg.reshape(27, cell, 48, cell).mean((1, 3)) > 0.99
    out["oflow_coh"] = float(np.hypot(sv[..., 0], sv[..., 1])[bgc].sum() / max(float(sm[bgc].sum()), 1e-9))
    if raw_c is not None:
        r8 = lambda a: np.clip(a + 0.5, 0, 255).astype(np.uint8)  # noqa: E731
        F2 = dis.calc(r8(raw_c), r8(raw_p), None)
        m2 = np.hypot(F2[..., 0], F2[..., 1])
        sv2 = F2.reshape(27, cell, 48, cell, 2).sum((1, 3))
        sm2 = m2.reshape(27, cell, 48, cell).sum((1, 3))
        out.update(oraw_med=float(np.median(m2[bg])), oraw_p90=float(np.percentile(m2[bg], 90)),
                   oraw_coh=float(np.hypot(sv2[..., 0], sv2[..., 1])[bgc].sum() / max(float(sm2[bgc].sum()), 1e-9)))
    ys, xs = list(range(R, 540 - T - R + 1, T)), list(range(R, 960 - T - R + 1, T))
    S, rho0, rhom = np.zeros((len(ys), len(xs), 2)), [], []
    ok = np.zeros((len(ys), len(xs)), bool)
    for j, ty in enumerate(ys):
        for i, tx in enumerate(xs):
            if not bg[ty:ty + T, tx:tx + T].all():
                continue
            res = np.nan_to_num(cv2.matchTemplate(rp[ty - R:ty + T + R, tx - R:tx + T + R],
                                                  rc[ty:ty + T, tx:tx + T], cv2.TM_CCOEFF_NORMED))
            iy, ix = np.unravel_index(int(res.argmax()), res.shape)
            rho0.append(float(res[R, R]))
            rhom.append(float(res[iy, ix]))
            if res[iy, ix] > thr:
                dy = iy - R + (_parab(res[iy - 1, ix], res[iy, ix], res[iy + 1, ix]) if 0 < iy < 2 * R else 0.0)
                dx = ix - R + (_parab(res[iy, ix - 1], res[iy, ix], res[iy, ix + 1]) if 0 < ix < 2 * R else 0.0)
                S[j, i], ok[j, i] = (dx, dy), True
    mag = np.hypot(S[..., 0], S[..., 1])
    out["ncc0"], out["nccmax"] = float(np.median(rho0)), float(np.median(rhom))
    out["ncc_found"] = float(ok.sum() / max(len(rhom), 1))
    out["ncc_shift"] = float(np.median(mag[ok])) if ok.any() else 0.0
    out["ncc_moving"] = float(((mag >= 0.5) & ok).sum() / max(len(rhom), 1))
    b3 = lambda a: cv2.boxFilter(a, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)  # noqa: E731
    num = np.hypot(b3(S[..., 0]), b3(S[..., 1]))
    out["ncc_shift_coh"] = float(num.sum() / max(float(b3(mag).sum()), 1e-9))
    return out


def face_region_metrics(y_in, y_out, face, pad=0.35):
    """Smear / ghost of the pre-chain output around the face, in DN: ghost_rms = RMS of the low-pass (sigma 3) of
    (output - current input) over the face box grown by `pad` (history of a face that has moved is a low-frequency
    difference; denoised grain is not); edge_ratio = mean gradient of the sigma-2.5 smoothed output / input there (< 1: smear)."""
    fx, fy, fw, fh = face
    x0, x1 = max(0, int(fx - pad * fw)), min(W, int(fx + (1 + pad) * fw))
    y0, y1 = max(0, int(fy - pad * fh)), min(H, int(fy + (1 + pad) * fh))
    a, b = y_in[y0:y1, x0:x1], y_out[y0:y1, x0:x1]
    low = cv2.GaussianBlur(b - a, (0, 0), 3)

    def grad(z):
        g = cv2.GaussianBlur(z, (0, 0), 2.5)
        return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
    return {"ghost_rms": float(np.sqrt((low ** 2).mean())), "edge_ratio": grad(b) / max(grad(a), 1e-9)}


def hist_summary(v):
    v = np.asarray(v, np.float64)
    return {"mean": float(v.mean()), "p50": float(np.median(v)), "p95": float(np.percentile(v, 95))}


class SwirlProbe:
    """Per-frame collector for one run of Pipe: the flow on the static background (`bg`, outside the face box grown by 0.5),
    the temporal std of the input / pre-chain output / final output per pixel on that background (Welford over the measured
    frames), the coherence of the grain's motion between consecutive frames (`grain_stats`), the NLF the calibration reached,
    the face region's smear / ghost, and the crops of the final output for the video."""

    def __init__(self, pipe, measure_from, video_from=None, energy=None):
        self.pipe, self.mf, self.vf, self.energy = pipe, measure_from, video_from, energy
        self.names = ("in", "pre") + (("final",) if pipe.full else ())
        self.wf = {n: Welford() for n in self.names}
        self.blob = {n: Welford() for n in self.names}
        self.prev, self.rows, self.crops, self.nlf_trace = {}, [], [], []
        self.union = np.ones((H // 4, W // 4), bool)
        self.dis_out = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.small = {n: [] for n in self.names}

    def __call__(self, i, src, f, x, ctx, outs):
        pre, taps, face = self.pipe.pre, ctx["taps"], ctx["face"]
        if src % 10 == 0:
            self.nlf_trace.append(dict(src=src, nlf=pre.nlf.copy(), sigma=ctx.get("sigma"), seen=pre.seen.copy()))
        fin_u8 = to_u8(outs["final"]) if self.pipe.full else None
        if self.vf is not None and src >= self.vf and fin_u8 is not None:
            cx, cy, cw, ch = CROP
            self.crops.append(fin_u8[cy:cy + ch, cx:cx + cw].copy())
        if src < self.mf or "pre_y" not in taps:
            return
        bg4 = outside(face, 0.5, 4)
        self.union &= bg4
        sig = {"in": taps["pre_y"] * 255, "pre": outs["pre"] @ LUMA * 255}
        if fin_u8 is not None:
            sig["final"] = (fin_u8 @ LUMA).astype(np.float32)
        row = {"src": src, "fast": bool(self.energy is not None and self.energy[src] > FAST_ENERGY)}
        # flow, 1080p px, on the 270x480 grid
        fl = pre.flow
        used = np.hypot(*np.moveaxis(taps["pre_flow"][::4, ::4], -1, 0))
        row["flow_used"] = hist_summary(used[bg4])
        if fl.raw is not None:
            dis = np.hypot(*np.moveaxis(fl.raw[::2, ::2], -1, 0)) * 2
            row["flow_dis"] = hist_summary(dis[bg4])
        if fl.keep is not None:
            row["keep_bg"] = float(fl.keep[bg4].mean())
        if fl.z is not None:  # the gate statistic on the static background: its null distribution (a flow found on noise)
            zb = fl.z[bg4]
            row["z"] = {"p50": float(np.median(zb)), "p90": float(np.percentile(zb, 90)), "p99": float(np.percentile(zb, 99)),
                        "p999": float(np.percentile(zb, 99.9)), "sigma_c_dn": float(np.median(fl.sig[bg4])),
                        "ssd0_dn2": float(np.median(fl.ssd0[bg4])), **{f"gt{k}": float((zb > k).mean()) for k in (1, 2, 3, 5, 8)}}
        if face is not None:
            y0, y1, x0, x1 = (v // 4 for v in core_box(face))
            row["flow_used_face"] = float(used[y0:y1, x0:x1].mean())
            if fl.raw is not None:
                row["flow_dis_face"] = float(dis[y0:y1, x0:x1].mean())
            if fl.keep is not None:
                row["keep_face"] = float(fl.keep[y0:y1, x0:x1].mean())
            row["face"] = {"pre": face_region_metrics(sig["in"], sig["pre"], face)}
        row["snr"] = ctx.get("face_snr")
        small = {}
        for n, s in sig.items():
            self.wf[n].add(s)
            self.blob[n].add(cv2.resize(s, (W // 8, H // 8), interpolation=cv2.INTER_AREA))
            if len(self.rows) < GRAIN_FRAMES:
                self.small[n].append(cv2.resize(s, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
        self.rows.append(row)

    def finalize(self):
        rows, pre = self.rows, self.pipe.pre
        ok = self.union
        out = {"frames": len(rows), "fast_frames": sum(r["fast"] for r in rows), "bg_px_4x": int(ok.sum())}
        med = lambda key, rs=rows: float(np.median([r[key] for r in rs if r.get(key) is not None]))  # noqa: E731
        if rows and rows[0].get("flow_dis"):
            out["flow_dis_bg"] = {k: float(np.median([r["flow_dis"][k] for r in rows])) for k in ("mean", "p50", "p95")}
        out["flow_used_bg"] = {k: float(np.median([r["flow_used"][k] for r in rows])) for k in ("mean", "p50", "p95")}
        if rows and "keep_bg" in rows[0]:
            out["keep_bg"] = med("keep_bg")
        if rows and "z" in rows[0]:
            out["z_bg"] = {k: float(np.median([r["z"][k] for r in rows])) for k in rows[0]["z"]}
            out["z_bg_max_p999"] = float(max(r["z"]["p999"] for r in rows))
            if pre.flow.auto:
                out["flow_nlf_c_dn"] = pre.flow.nlf_c
        out["face_snr"] = {"median": med("snr"), "min": float(min(r["snr"] for r in rows if r["snr"])),
                           "max": float(max(r["snr"] for r in rows if r["snr"]))} if any(r["snr"] for r in rows) else None
        out["temporal_std_bg"], out["blob_temporal_std_bg"] = {}, {}
        for n in self.names:
            full, blob = self.wf[n].std()[::4, ::4], self.blob[n].std()
            out["temporal_std_bg"][n] = float(np.median(full[ok]))
            out["blob_temporal_std_bg"][n] = float(np.median(blob[ok[::2, ::2]]))
        bg540 = cv2.resize(ok.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST) > 0
        out["grain"] = {}
        for n in self.names:
            st = np.stack(self.small[n])
            res = st - st.mean(0)
            res = np.stack([r - cv2.GaussianBlur(r, (0, 0), 2) for r in res])
            gs = [grain_stats(res[t - 1], res[t], bg540, self.dis_out, st[t - 1], st[t]) for t in range(1, len(res))]
            out["grain"][n] = {k: float(np.median([g[k] for g in gs])) for k in gs[0]}
            out["grain"][n]["residual_std"] = float(res[:, bg540].std())
        out["nlf_final"] = {"nlf": pre.nlf, "rej": pre.rej, "seen": pre.seen, "nlf0_dn": float(pre.nlf[0] * 255),
                            "sigma_dn": float(np.median(np.interp(self.wf["in"].mean[::16, ::16] / 255, pre.BINS, pre.nlf)) * 255)}
        out["nlf_trace"] = self.nlf_trace
        # the moving face (fast frames only when there are some)
        sel = [r for r in rows if r["fast"]] or rows
        out["face_pre"] = {k: float(np.median([r["face"]["pre"][k] for r in sel if "face" in r])) for k in ("ghost_rms", "edge_ratio")}
        out["face_pre_all"] = {k: float(np.median([r["face"]["pre"][k] for r in rows if "face" in r])) for k in ("ghost_rms", "edge_ratio")}
        for key in ("flow_used_face", "flow_dis_face", "keep_face"):
            if any(key in r for r in sel):
                out[key + "_fast"] = med(key, [r for r in sel if key in r])
        return out


def tag_of(flow, k, scale=SIGMA_SCALE):
    """File tag of a run: dis / zero / gate<k>, with `_auto` / `_emp` for the other sigma modes (the default scale adds nothing)."""
    return flow if flow != "gate" else f"gate{k:g}" + (f"_{scale}" if isinstance(scale, str) else "" if scale == SIGMA_SCALE else f"_s{scale:g}")


def cmd_swirl(a):
    seg = SEG[a.seg]
    look = LOOKS[a.look]
    full = not a.pre_only
    tag = tag_of(a.flow, a.k, a.scale)
    name = f"swirl_{a.seg}_{a.look}_{tag}_{'full' if full else 'pre'}"
    energy = motion_energy()
    pipe = Pipe(look, flow=a.flow, k=a.k, full=full, scale=a.scale)
    probe = SwirlProbe(pipe, seg["measure_from"], seg["video_from"] if (full and a.crops) else None, energy)
    t0 = time.time()
    run(DARK / "tuned_flat.mkv", seg["start"], seg["n"], pipe, probe)
    res = probe.finalize()
    res.update(seg=a.seg, look=a.look, flow=a.flow, k=a.k, scale=a.scale, full=full, seconds=time.time() - t0, **{
        "start": seg["start"], "n": seg["n"], "measure_from": seg["measure_from"]})
    jdump(WORK / f"{name}.json", res)
    if probe.crops:
        np.save(WORK / f"crops_{a.seg}_{a.look}_{tag}.npy", np.stack(probe.crops))
    log(name, "done", round(res["seconds"]), "s")
    print(json.dumps({k: v for k, v in res.items() if k != "nlf_trace"}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def cmd_snr(a):
    """Face input SNR on the dark take and the comparison takes. Per take the pre-chain runs on the take (the dark take: frames
    100..400), tapping the deblocked input luma `pre_y` (sRGB-encoded Y, [0,1]):
      level = face-core median of pre_y, sigma_nlf = the prototype's NLF at that level, snr_nlf = level / sigma_nlf (per frame;
      median over the frames once the NLF has seen >= 20 frames);
      direct: over the take's quietest 30-frame window (`still_window`) the per-pixel temporal std of pre_y on the face core
      (the core of the window's median box), median over the core's pixels; snr_direct = level / that. Also the NLF's own
      estimator (1.4826 MAD of the frame differences / sqrt 2) on the same pixels, and the std of the frame difference / sqrt 2."""
    out = {}
    for name, d in all_takes().items():
        start, n, first = take_span(name)
        ws, wl, we = still_window(name, 30)
        pipe = Pipe({}, flow="dis", full=False)
        rows, stack, boxes = [], [], []

        def cb(i, src, f, x, ctx, outs, rows=rows, stack=stack, boxes=boxes, ws=ws, wl=wl, pipe=pipe):
            if ctx.get("face_snr") is None:
                return
            nlf, level = pipe.pre.nlf, ctx["face_level"]
            band = int(band_of(level))
            py = ctx["taps"]["pre_y"]
            rows.append(dict(src=src, level=level, sigma=ctx["face_sigma"], snr=ctx["face_snr"], band=band,
                             seen=int(pipe.pre.seen[band]), black=float(np.percentile(py[::8, ::8], 0.5)),
                             bg=float(np.median(py[::4, ::4][outside(ctx["face"], 0.5, 4)])),
                             dsnr_raw=ctx.get("detail_snr_raw"), dsnr=ctx.get("detail_snr"), detail_dn=ctx.get("detail_dn"),
                             detail_noise_dn=ctx.get("detail_noise_dn"), bg_level=ctx["bg_level"], p95=ctx["p95_in"]))
            if ws <= src < ws + wl:
                stack.append(ctx["taps"]["pre_y"].copy())
                boxes.append(ctx["face"])

        run(d / "tuned_flat.mkv", start, n, pipe, cb)
        ok = [r for r in rows if r["src"] >= first]
        box = tuple(int(np.median([b[k] for b in boxes])) for k in range(4))
        y0, y1, x0, x1 = core_box(box)
        st = np.stack(stack)[:, y0:y1, x0:x1].astype(np.float64)
        mean, sd = st.mean(0), st.std(0, ddof=1)
        diff = np.diff(st, axis=0)
        hp = lambda a: np.stack([cv2.GaussianBlur(z, (0, 0), 1.0) - cv2.GaussianBlur(z, (0, 0), 4.0) for z in a])  # noqa: E731
        hp_frame, hp_noise = float(hp(st).std()), float((hp(diff) / np.sqrt(2)).std())  # band-pass std: frame / its temporal noise
        hp_mean = float(hp(st.mean(0, keepdims=True)).std())  # the same on the 30-frame mean (noise / sqrt(30))
        detail = float(np.sqrt(max(hp_frame ** 2 - hp_noise ** 2, 0.0)))
        level = float(np.median(mean))
        direct = float(np.median(sd))
        mad = float(1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2))
        sig_nlf = float(np.median([r["sigma"] for r in ok]))
        res = dict(window=[ws, wl], window_energy=we, run=[start, n], frames_counted=len(ok), box=box, core_px=int((y1 - y0) * (x1 - x0)),
                   level=level, level_dn=level * 255, nlf_sigma=sig_nlf, nlf_sigma_dn=sig_nlf * 255,
                   nlf_band=int(band_of(level)), nlf_band_seen=int(ok[-1]["seen"]), nlf_seen_all=pipe.pre.seen,
                   snr_nlf=float(np.median([r["snr"] for r in ok])),
                   snr_nlf_min=float(min(r["snr"] for r in ok)), snr_nlf_max=float(max(r["snr"] for r in ok)),
                   direct_sigma=direct, direct_sigma_dn=direct * 255, direct_sigma_diff_mad=mad, direct_sigma_diff_mad_dn=mad * 255,
                   direct_sigma_diff_std=float(diff.std() / np.sqrt(2)),
                   snr_direct=level / direct, nlf_over_direct=sig_nlf / direct,
                   level_median_over_frames=float(np.median([r["level"] for r in ok])),
                   black_p05=float(np.median([r["black"] for r in ok])), bg_level=float(np.median([r["bg"] for r in ok])),
                   snr_over_black=float(np.median([(r["level"] - r["black"]) / r["sigma"] for r in ok])),
                   snr_over_bg=float(np.median([(r["level"] - r["bg"]) / r["sigma"] for r in ok])),
                   bandpass_std_frame=hp_frame, bandpass_std_noise=hp_noise, bandpass_std_mean=hp_mean,
                   detail_dn=detail * 255, detail_snr=detail / hp_noise, detail_over_level=detail / level,
                   detail_snr_frame=dict(zip(("p10", "p50", "p90", "min", "max"), (float(v) for v in np.percentile(
                       [r["dsnr_raw"] for r in ok if r["dsnr_raw"] is not None], (10, 50, 90, 0, 100))))),
                   detail_snr_ema=dict(zip(("p10", "p50", "p90", "min", "max"), (float(v) for v in np.percentile(
                       [r["dsnr"] for r in ok if r["dsnr"] is not None], (10, 50, 90, 0, 100))))),
                   frame_detail_dn=float(np.median([r["detail_dn"] for r in ok if r["detail_dn"] is not None])),
                   frame_noise_dn=float(np.median([r["detail_noise_dn"] for r in ok if r["detail_noise_dn"] is not None])),
                   bg_level_dn=float(np.median([r["bg_level"] for r in ok]) * 255), p95_dn=float(np.median([r["p95"] for r in ok]) * 255),
                   face_over_bg=float(np.median([r["level"] / r["bg_level"] for r in ok])),
                   level_dn_min=float(min(r["level"] for r in ok) * 255), level_dn_max=float(max(r["level"] for r in ok) * 255),
                   bg_dn_min=float(min(r["bg_level"] for r in ok) * 255), bg_dn_max=float(max(r["bg_level"] for r in ok) * 255))
        out[name] = res
        log(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "nlf_seen_all"}))
    jdump(WORK / "snr.json", out)
    print(json.dumps({k: {kk: v[kk] for kk in ("level", "nlf_sigma", "snr_nlf", "direct_sigma", "snr_direct")} for k, v in out.items()}, indent=1))


# --------------------------------------------------------------------------------------------------------------------
# A. ghost: the shipped chain stage by stage
def tex_hp(y255, sigma_lo=1.0, sigma_hi=4.0):
    """Band-pass of a luma image (DN, float32): Gaussian sigma_lo minus sigma_hi."""
    return cv2.GaussianBlur(y255, (0, 0), sigma_lo) - cv2.GaussianBlur(y255, (0, 0), sigma_hi)


def stage_metrics(img, face, fixed=None):
    """One stage output (float sRGB [0,1] 1080p) -> the face core and the static background (outside the face box grown by 0.5):
    linear luma median (lin), 8-bit luma median (y8 = 255 * median of the encoded luma), YCrCb chroma median hypot(Cr-128,
    Cb-128) of the u8 image (chroma8; chroma_rel = chroma8 / y8), texture = std of the band-pass (sigma 1 - 4) of the
    encoded luma over the core in DN (hp_dn) and in the linear light relative to the core's mean (hp_lin_rel: gain invariant)."""
    y0, y1, x0, x1 = core_box(face)
    u8 = to_u8(img)
    yenc = (u8 @ LUMA)
    lin = C.to_lin(img) @ LUMA
    bg = outside(face, 0.5, 4)
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    chroma = np.hypot(ycc[..., 1] - 128, ycc[..., 2] - 128)
    m = 16
    ys, xs = slice(max(0, y0 - m), y1 + m), slice(max(0, x0 - m), x1 + m)
    hp = tex_hp(yenc[ys, xs])[y0 - ys.start:y0 - ys.start + (y1 - y0), x0 - xs.start:x0 - xs.start + (x1 - x0)]
    hpl = tex_hp(lin[ys, xs] * 255)[y0 - ys.start:y0 - ys.start + (y1 - y0), x0 - xs.start:x0 - xs.start + (x1 - x0)]
    fl, bl = float(np.median(lin[y0:y1, x0:x1])), float(np.median(lin[::4, ::4][bg]))
    fy, by = float(np.median(yenc[y0:y1, x0:x1])), float(np.median(yenc[::4, ::4][bg]))
    fc, bc = float(np.median(chroma[y0:y1, x0:x1])), float(np.median(chroma[::4, ::4][bg]))
    mm = (u8.max(2).astype(np.float32) - u8.min(2)) / 255  # (max - min) of the RGB, the screenshot's chroma measure
    fm = float(np.median(mm[y0:y1, x0:x1]))
    ring = outside(face, 0.5, 4) ^ outside(face, 0.1, 4)  # between the face box grown by 0.1 and by 0.5: where the lift's feather lands
    rl = float(np.median(lin[::4, ::4][ring]))
    return dict(face_lin=fl, bg_lin=bl, ratio_lin=fl / max(bl, 1e-6), face_y8=fy, bg_y8=by, face_chroma8=fc, bg_chroma8=bc,
                ring_lin=rl, ring_over_bg=rl / max(bl, 1e-6), face_over_ring=fl / max(rl, 1e-6),
                face_chroma_rel=fc / max(fy, 1.0), hp_dn=float(hp.std()), hp_rel_enc=float(hp.std() / max(fy, 1.0)),
                hp_lin_rel=float(hpl.std() / max(fl * 255, 1e-3)), face_maxmin=fm, face_maxmin_rel=fm / max(fy / 255, 1e-3),
                core_enc=yenc[slice(*core_box(fixed or face)[:2]), slice(*core_box(fixed or face)[2:])].astype(np.float32))


def window_detail(stack):
    """stack: (T, h, w) encoded luma of a stage on the face core over T consecutive frames of a still segment. The band-pass
    (sigma 1 - 4) std of a frame (signal + noise) and of the frame difference / sqrt 2 (noise): detail = sqrt(frame^2 - noise^2)
    in DN, detail_snr = detail / noise, and the detail relative to the core mean (gain invariant)."""
    st = stack.astype(np.float32)
    hp = np.stack([tex_hp(z) for z in st])
    hp_frame = float(hp.std())
    hp_noise = float((hp[1:] - hp[:-1]).std() / np.sqrt(2))
    detail = float(np.sqrt(max(hp_frame ** 2 - hp_noise ** 2, 0.0)))
    mean = float(st.mean())
    return dict(bandpass_frame_dn=hp_frame, bandpass_noise_dn=hp_noise, detail_dn=detail, detail_snr=detail / max(hp_noise, 1e-6),
                detail_rel=detail / max(mean, 1.0), noise_rel=hp_noise / max(mean, 1.0), temporal_sigma_dn=float(np.median(st.std(0, ddof=1))))


def sheet_tiles(outs, face, size=320):
    """The images for the ghost sheet of one frame: per stage a size x size 1:1 crop centred on the face (u8), and a 480x270 thumbnail."""
    fx, fy, fw, fh = face
    cx, cy, h = fx + fw // 2, fy + fh // 2, size // 2
    x0, y0 = int(np.clip(cx - h, 0, W - size)), int(np.clip(cy - h, 0, H - size))
    crops = {n: to_u8(o)[y0:y0 + size, x0:x0 + size] for n, o in outs.items()}
    thumbs = {n: cv2.resize(to_u8(o), (480, 270), interpolation=cv2.INTER_AREA) for n, o in outs.items()}
    return crops, thumbs


def cmd_stages(a):
    """The shipped chain on the dark take under a look, per stage: `stage_metrics` per measured frame (median over frames), the
    temporal detail of the face core over the last 30 frames of the run (still) and the images of the sheet. Writes
    work/stages_<look>_<seg>.json and .npz."""
    seg, look = a.seg, LOOKS[a.look]
    energy = motion_energy()
    start, n = (100, 230) if seg == "still" else (450, 200)
    pipe = Pipe(look)
    per_frame, stacks, snap = [], {s: [] for s in Pipe.STAGES}, {}
    fixed = None
    if seg == "still":  # one fixed core box for the temporal detail stack: the median of the engine's boxes over the window
        boxes = [json.loads(l)["face"] for l in open(DARK / "stats.jsonl") if l.startswith('{"seq"')]
        win = [b for b in boxes[start + n - 30:start + n] if b]
        fixed = tuple(int(np.median([b[k] for b in win])) for k in range(4))

    def cb(i, src, f, x, ctx, outs):
        face = ctx["face"]
        if face is None:
            return
        if seg == "still":
            measure = i >= n - 30
        else:  # the fast head movement: frames of high frame-difference energy; plus every 5th frame of the slow part
            measure = (energy[src] > FAST_ENERGY) or (i % 5 == 0 and i >= 30)
        if not measure:
            return
        row = {"src": src, "fast": bool(energy[src] > FAST_ENERGY), "energy": float(energy[src]), "face": face,
               "stages": {}}
        for s in Pipe.STAGES:
            m = stage_metrics(outs[s], face, fixed)
            if seg == "still":
                stacks[s].append(m["core_enc"])
            m.pop("core_enc")
            row["stages"][s] = m
        row["ctx"] = {k: ctx.get(k) for k in ("face_snr", "face_level", "face_sigma", "face_core_median", "face_log_gain",
                                              "face_max_gain_eff", "anchor_k", "sigma", "detail_snr", "detail_snr_raw", "toe_m")}
        per_frame.append(row)
        if seg == "still" and i == n - 1 or seg == "motion" and row["fast"] and energy[src] == max(
                energy[e] for e in range(src - 4, src + 5)) and energy[src] > 0.5:
            snap["crops"], snap["thumbs"] = sheet_tiles(outs, face)
            snap["src"], snap["face"] = src, face

    t0 = time.time()
    run(DARK / "tuned_flat.mkv", start, n, pipe, cb)
    res = {"look": a.look, "seg": seg, "start": start, "n": n, "frames_measured": len(per_frame), "seconds": time.time() - t0}
    med = lambda rows, f: float(np.median([f(r) for r in rows]))  # noqa: E731
    sel = [r for r in per_frame if r["fast"]] if seg == "motion" else per_frame
    res["frames_in_stats"] = len(sel)
    res["stages"] = {s: {k: med(sel, lambda r, s=s, k=k: r["stages"][s][k]) for k in sel[0]["stages"][s]} for s in Pipe.STAGES}
    res["ctx"] = {k: med(sel, lambda r, k=k: r["ctx"][k]) for k in sel[0]["ctx"] if sel[0]["ctx"][k] is not None}
    if seg == "still":
        res["detail"] = {s: window_detail(np.stack(stacks[s])) for s in Pipe.STAGES}
    # how the contrast builds: log2 of the face / background (linear luma) ratio, the step each stage adds
    names, lr = list(Pipe.STAGES), [math.log2(res["stages"][s]["ratio_lin"]) for s in Pipe.STAGES]
    res["contrast_log2"] = {"ratio_log2": dict(zip(names, lr)), "step_log2": {names[i]: lr[i] - lr[i - 1] for i in range(1, len(names))},
                            "total_log2": lr[-1] - lr[0]}
    jdump(WORK / f"stages_{a.look}_{seg}.json", res)
    if snap:
        arrs = {f"crop_{n}": c for n, c in snap["crops"].items()}
        arrs.update({f"thumb_{n}": t for n, t in snap["thumbs"].items()})
        np.savez_compressed(WORK / f"stages_{a.look}_{seg}.npz", src=snap["src"], face=np.array(snap["face"]), **arrs)
    log("stages", a.look, seg, "done", round(res["seconds"]), "s")
    print(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


class Pair:
    """Two Pipes run in lockstep on the same frames (own ctx each): a = shipped flow, c = the gate."""

    def __init__(self, look, k, full=True, scale=SIGMA_SCALE):
        self.a, self.c = Pipe(look, flow="dis", full=full), Pipe(look, flow="gate", k=k, full=full, scale=scale)

    def __call__(self, x, ctx):
        ctx_c = {"face": ctx["face"], "taps": {}}
        o = {"a": self.a(x, ctx), "c": self.c(x, ctx_c)}
        ctx["c"] = ctx_c
        return o


def cmd_litdim(a):
    """(a) shipped DIS flow vs (c) the gate on a comparison take, the full chain on all its frames (from frame 5): the flow
    change (whole frame, 1080p px: mean |F_a - F_c|, fraction of pixels whose vector moved by > 0.5 px; kept fraction of the
    vectors DIS found larger than 0.25 px) and the output change (|out_a - out_c| in DN of the final u8 frame, over the frames
    after the first 20: mean, p99, max, PSNR; the same for the pre-chain output), the NLF of both, and one frame pair for a look."""
    d = all_takes()[a.take]
    look = LOOKS[a.look]
    pair = Pair(look, a.k, scale=a.scale)
    rows, keep_img = [], {}
    nf = n_frames(d / "tuned_flat.mkv") - 5

    def cb(i, src, f, x, ctx, outs):
        ca = ctx["taps"]
        cc = ctx["c"]["taps"]
        if "pre_flow" not in ca:
            return
        fa, fc = ca["pre_flow"], cc["pre_flow"]     # 1080p px (the 960x540 DIS flow, resized and doubled)
        ma, mc = np.hypot(fa[..., 0], fa[..., 1]), np.hypot(fc[..., 0], fc[..., 1])
        dmag = np.hypot(fa[..., 0] - fc[..., 0], fa[..., 1] - fc[..., 1])
        moving = ma > 0.25
        pa, pc = [to_u8(outs[s]["pre"]).astype(np.float32) for s in ("a", "c")]
        fa8, fc8 = [to_u8(outs[s]["final"]).astype(np.float32) for s in ("a", "c")]
        dp, df = np.abs(pa - pc), np.abs(fa8 - fc8)
        mse = float(((fa8 - fc8) ** 2).mean())
        rows.append(dict(src=src, flow_dis_mean=float(ma.mean()), flow_used_mean=float(mc.mean()), flow_dis_p99=float(np.percentile(ma, 99)),
                         dflow_mean=float(dmag.mean()), dflow_gt05=float((dmag > 0.5).mean()),
                         keep_of_moving=float((mc[moving] > 0).mean()) if moving.any() else None,
                         pre_absdiff_mean=float(dp.mean()), pre_absdiff_p99=float(np.percentile(dp, 99)),
                         final_absdiff_mean=float(df.mean()), final_absdiff_p99=float(np.percentile(df, 99)),
                         final_absdiff_max=float(df.max()), final_psnr=float(10 * np.log10(255 ** 2 / max(mse, 1e-9))),
                         nlf_a=pair.a.pre.nlf.copy(), nlf_c=pair.c.pre.nlf.copy(), keep=float(pair.c.pre.flow.keep.mean()),
                         snr=ctx.get("face_snr")))
        if i == nf - 1 or i == nf // 2:
            fx, fy, fw, fh = ctx["face"]
            x0, y0 = int(np.clip(fx + fw // 2 - 400, 0, W - 800)), int(np.clip(fy + fh // 2 - 300, 0, H - 600))
            keep_img[i] = [to_u8(outs[s]["final"])[y0:y0 + 600, x0:x0 + 800] for s in ("a", "c")]

    run(d / "tuned_flat.mkv", 5, nf, pair, cb)
    late = [r for r in rows if r["src"] >= 25] or rows
    mean = lambda key, rs=late: float(np.mean([r[key] for r in rs if r.get(key) is not None]))  # noqa: E731
    res = {"take": a.take, "look": a.look, "k": a.k, "scale": a.scale, "frames": len(rows), "frames_stats": len(late)}
    for key in ("flow_dis_mean", "flow_used_mean", "flow_dis_p99", "dflow_mean", "dflow_gt05", "keep_of_moving", "keep",
                "pre_absdiff_mean", "pre_absdiff_p99", "final_absdiff_mean", "final_absdiff_p99"):
        res[key] = mean(key)
    res["final_absdiff_max"] = float(max(r["final_absdiff_max"] for r in late))
    res["final_psnr_min"] = float(min(r["final_psnr"] for r in late))
    res["final_psnr_median"] = float(np.median([r["final_psnr"] for r in late]))
    res["nlf_a"], res["nlf_c"] = rows[-1]["nlf_a"], rows[-1]["nlf_c"]
    res["face_snr_median"] = float(np.median([r["snr"] for r in rows if r["snr"]]))
    jdump(WORK / f"litdim_{a.take}_{a.look}_{tag_of('gate', a.k, a.scale)}.json", res)
    for i, (ia, ic) in keep_img.items():
        cv2.imwrite(str(WORK / f"litdim_{a.take}_{a.look}_{tag_of('gate', a.k, a.scale)}_f{i}.png"),
                    cv2.cvtColor(np.concatenate([ia, ic, np.clip(np.abs(ia.astype(np.int16) - ic) * 8, 0, 255).astype(np.uint8)], 1), cv2.COLOR_RGB2BGR))
    print(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def cmd_noise(a):
    """Structure of the camera noise on a still window of each take (the pre-chain's input luma, no deblock, 1080p, DN):
    N = frame - the window's temporal mean on the static background M (outside every detected face box grown by 0.5, pixels whose
    temporal std is < 3x the median, not clipped).
      sigma_tot       rms of N (corrected n/(n-1)): the per-pixel temporal std, what a viewer sees;
      sigma_diff      std of consecutive differences / sqrt 2: the innovation the NLF measures; r_t = temporal lag-1 autocorrelation
                      (sigma_diff = sigma_tot sqrt(1 - r_t));
      r_x[l], r_y[l]  spatial autocorrelation of N at lag l = 1..8 px along x / y; width_x/_y = 1 + 2 sum r (integral scale, px);
      hp_ratio        std(N - gauss_2(N)) / std(N): white noise 0.99, blotchy noise << 1;
      block8_ratio    8 x std(mean of N over 8x8 blocks) / sigma_tot: 1 for white noise, > 1 correlated; n_eff_8x8 = 64 / ratio^2 =
                      the independent samples in a patch (white: 64) and chance_std_over_white = ratio (std of an 8x8 mean-square vs the
                      white-noise prediction, to first order);
      c_over_y        sigma at 480x270 (2x2 mean) / sigma_tot (white: 0.5; the gate's `scale` is c_over_y x NLF-sigma ratio).
    Also the whole-frame luma percentiles (p5 / p50 / p95 / p99) of each take and of empty-window (camera input, DN)."""
    out = {}
    for name in list(all_takes()) + ["empty_window"]:
        d = C.CLIPS / "empty-window" if name == "empty_window" else all_takes()[name]
        s, n = (5, 40) if name == "empty_window" else still_window(name, 40)[:2]
        ys, boxes = [], []
        for i, f in enumerate(iter_frames(d / "tuned_flat.mkv", s, n)):
            if name != "empty_window" and i % 5 == 0:
                boxes.append(C.face_of(f))
            ys.append(cv2.cvtColor(f.astype(np.float32) / 255, cv2.COLOR_RGB2YCrCb)[..., 0] * 255)
        Y = np.stack(ys)
        res = {"window": [s, len(Y)], "frame_luma_dn": dict(zip(("p5", "p50", "p95", "p99"), (float(v) for v in np.percentile(Y[::4, ::8, ::8], (5, 50, 95, 99)))))}
        if name != "empty_window":
            M = np.ones((H, W), bool)
            for b in boxes:
                M &= outside(b, 0.5, 1)
            mean = Y.mean(0)
            sd = Y.std(0, ddof=1)
            M &= (sd < 3 * np.median(sd[M])) & (mean > 2) & (mean < 250)
            N = Y - mean
            k = len(Y) / (len(Y) - 1)
            s_tot = float(np.sqrt(k * (N[:, M] ** 2).mean()))
            dif = (Y[1:] - Y[:-1])[:, M]
            r_t = float(np.mean(N[:-1][:, M] * N[1:][:, M]) / np.mean(N[:, M] ** 2))
            r_x, r_y = [], []
            for l in range(1, 9):
                mx, my = M[:, :-l] & M[:, l:], M[:-l] & M[l:]
                r_x.append(float((N[:, :, :-l] * N[:, :, l:])[:, mx].mean() / np.mean(N[:, M] ** 2)))
                r_y.append(float((N[:, :-l] * N[:, l:])[:, my].mean() / np.mean(N[:, M] ** 2)))
            hp = np.stack([z - cv2.GaussianBlur(z, (0, 0), 2) for z in N])
            hb = H // 8 * 8
            blocks = N[:, :hb, :W].reshape(len(N), hb // 8, 8, W // 8, 8).mean((2, 4))
            bm = M[:hb].reshape(hb // 8, 8, W // 8, 8).all((1, 3))
            ratio = float(8 * np.sqrt(k) * blocks[:, bm].std() / s_tot)
            half = N[:, :H // 2 * 2, :].reshape(len(N), H // 2, 2, W // 2, 2).mean((2, 4))
            hm = M[:H // 2 * 2].reshape(H // 2, 2, W // 2, 2).all((1, 3))
            res.update(bg_px=int(M.sum()), sigma_tot=s_tot, sigma_median_pixel=float(np.median(sd[M])), sigma_diff=float(dif.std() / np.sqrt(2)),
                       sigma_diff_mad=float(1.4826 * np.median(np.abs(dif - np.median(dif))) / np.sqrt(2)),
                       r_t=r_t, sigma_diff_over_tot=float(dif.std() / np.sqrt(2) / s_tot), r_x=r_x, r_y=r_y,
                       width_x=1 + 2 * sum(r_x), width_y=1 + 2 * sum(r_y),
                       hp_ratio=float(hp[:, M].std() / N[:, M].std()), block8_ratio=ratio, n_eff_8x8=64 / ratio ** 2,
                       c_over_y=float(np.sqrt(k) * half[:, hm].std() / s_tot))
        out[name] = res
        log(name, json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in res.items() if kk not in ("r_x", "r_y")}))
    jdump(WORK / "noise.json", out)


# --------------------------------------------------------------------------------------------------------------------
# A. ghost: experiments. The pre-chain and SVDLUT do not depend on the face-lift / toe variants, so they run once per frame.
DEFAULT_VARIANTS = {
    "base": {},                                                               # shipped
    "fade_nlf": dict(fade=("face_snr", 30.0, 45.0)),                          # (i) as briefed: face-core level / NLF (control: does not separate)
    "fade_detail": dict(fade=("detail_snr", 2.5, 3.5)),                       # (i) face detail SNR (band-pass signal / noise on the face core)
    "fade_face": dict(fade=("face_level", 0.11, 0.17)),                       # (i) absolute face level in the pre-chain input (sRGB Y)
    "fade_p95": dict(fade=("p95_in", 0.15, 0.40)),                            # (i) scene brightness: p95 of the pre-chain input luma
    "cap3": dict(toe=(3.0, 3.0, "detail_snr", 0.0, 1.0)),                     # (ii) face / surround <= 3 after the toe, always
    "fade_p95+cap3": dict(fade=("p95_in", 0.15, 0.40), toe=(3.0, 1e3, "p95_in", 0.15, 0.40)),
    "fade_detail+cap3": dict(fade=("detail_snr", 2.5, 3.5), toe=(3.0, 1e3, "detail_snr", 2.5, 3.5)),
}


class Multi:
    """One pre-chain + SVDLUT, several (MafTone, ShadowToe, AdaptiveSharpen) tails. Each variant: dict(fade=..., toe=...)."""

    def __init__(self, look, variants):
        self.pre, self.svd = DiagDenoise(look), C.SVDLUT_SHIPPED()
        self.v = {n: (MafToneX(look, fade=cfg.get("fade")), ToeX(cap=cfg.get("toe")), C.AdaptiveSharpen(look=look))
                  for n, cfg in variants.items()}

    def __call__(self, x, ctx):
        pre = self.pre(x, ctx)
        o = {"cam": x, "pre": pre, "svdlut": self.svd(pre, ctx), "v": {}}
        for n, (maf, toe, sh) in self.v.items():
            c = dict(ctx)
            m = maf(o["svdlut"], c)
            t = toe(m, c)
            o["v"][n] = dict(anchor=c["s_anchor"], facelift=c["s_face"], maf=m, toe=t, final=sh(t, c), ctx=c)
        return o


def parse_variants(text):
    if not text:
        return DEFAULT_VARIANTS
    return {n: {k: tuple(v) for k, v in cfg.items()} for n, cfg in json.loads(text).items()}


def cmd_ghostexp(a):
    """The experiments on a take: every variant of `DEFAULT_VARIANTS` (or --variants JSON) on the same frames. Dark take:
    seg still (frames 100..330, stats on the last 30) or motion (450..650, stats on the fast frames); comparison takes: all
    frames from 5 (stats on every 3rd frame from the 25th). Per variant: the final output's face / surround metrics
    (`stage_metrics`), the face lift's ratio, the per-frame fade / max gain / toe scale, the temporal detail (still), and the
    images (face crop 384 px, 480x270 thumbnail) of the last still / peak-motion frame."""
    dark = a.take.startswith("dark_0152")
    d = all_takes()[a.take]
    look = LOOKS[a.look]
    variants = parse_variants(a.variants)
    energy = motion_energy(d)
    if dark:
        start, n = (100, 230) if a.seg == "still" else (450, 200)
    else:
        start, n = 5, n_frames(d / "tuned_flat.mkv") - 5
    multi = Multi(look, variants)
    fixed = None
    if dark and a.seg == "still":
        boxes = [json.loads(l)["face"] for l in open(DARK / "stats.jsonl") if l.startswith('{"seq"')]
        win = [b for b in boxes[start + n - 30:start + n] if b]
        fixed = tuple(int(np.median([b[k] for b in win])) for k in range(4))
    rows, stacks, snap = [], {v: [] for v in variants}, {}
    shared = ("cam", "pre", "svdlut")

    def cb(i, src, f, x, ctx, outs):
        face = ctx["face"]
        trace = dict(src=src, face=face, **{k: ctx.get(k) for k in ("face_snr", "detail_snr", "bg_level", "face_level", "p95_in")})
        trace["v"] = {v: {k: o["ctx"].get(k) for k in ("face_fade", "face_max_gain_eff", "face_log_gain", "toe_m", "toe_limit", "toe_ratio_before")}
                      for v, o in outs["v"].items()}
        if face is not None:
            if dark and a.seg == "still":
                measure = i >= n - 30
            elif dark:
                measure = energy[src] > FAST_ENERGY
            else:
                measure = src >= 25 and i % 3 == 0
            if measure:
                m = {s: stage_metrics(outs[s], face, fixed) for s in shared}
                m["v"] = {}
                for v, o in outs["v"].items():
                    m["v"][v] = {s: stage_metrics(o[s], face, fixed) for s in ("facelift", "final")}
                    if dark and a.seg == "still":
                        stacks[v].append(m["v"][v]["final"]["core_enc"])
                    for s in m["v"][v].values():
                        s.pop("core_enc")
                for s in shared:
                    m[s].pop("core_enc")
                trace["m"] = m
            last = i == n - 1
            peak = (not (dark and a.seg == "still")) and dark and energy[src] > 0.5 and energy[src] == max(energy[e] for e in range(src - 4, src + 5))
            if last and (not dark or a.seg == "still") or peak:
                fx, fy, fw, fh = face
                size = 384
                x0, y0 = int(np.clip(fx + fw // 2 - size // 2, 0, W - size)), int(np.clip(fy + fh // 2 - size // 2, 0, H - size))
                snap.clear()
                snap.update(src=src, face=np.array(face))
                for s in shared:
                    snap[f"crop_{s}"] = to_u8(outs[s])[y0:y0 + size, x0:x0 + size]
                    snap[f"thumb_{s}"] = cv2.resize(to_u8(outs[s]), (480, 270), interpolation=cv2.INTER_AREA)
                for v, o in outs["v"].items():
                    snap[f"crop_{v}"] = to_u8(o["final"])[y0:y0 + size, x0:x0 + size]
                    snap[f"thumb_{v}"] = cv2.resize(to_u8(o["final"]), (480, 270), interpolation=cv2.INTER_AREA)
        rows.append(trace)

    t0 = time.time()
    run(d / "tuned_flat.mkv", start, n, multi, cb)
    meas = [r for r in rows if "m" in r]
    med = lambda f: float(np.median([f(r) for r in meas]))  # noqa: E731
    res = {"take": a.take, "look": a.look, "seg": a.seg if dark else "all", "start": start, "n": n, "frames_measured": len(meas),
           "variants": {k: {kk: list(vv) if isinstance(vv, tuple) else vv for kk, vv in c.items()} for k, c in variants.items()},
           "seconds": time.time() - t0,
           "inputs": {k: float(np.median([r[k] for r in rows if r.get(k) is not None])) for k in ("face_snr", "detail_snr", "bg_level", "face_level", "p95_in")},
           "shared": {s: {k: med(lambda r, s=s, k=k: r["m"][s][k]) for k in meas[0]["m"][s]} for s in shared}, "v": {}}
    for v in variants:
        e = {}
        for s in ("facelift", "final"):
            e[s] = {k: med(lambda r, v=v, s=s, k=k: r["m"]["v"][v][s][k]) for k in meas[0]["m"]["v"][v][s]}
        e["trace_median"] = {k: float(np.median([r["v"][v][k] for r in rows if r["v"][v].get(k) is not None]))
                             for k in ("face_fade", "face_max_gain_eff", "toe_m", "toe_limit", "toe_ratio_before")
                             if any(r["v"][v].get(k) is not None for r in rows)}
        e["fade_range"] = [float(min(r["v"][v]["face_fade"] for r in rows if r["v"][v].get("face_fade") is not None)),
                           float(max(r["v"][v]["face_fade"] for r in rows if r["v"][v].get("face_fade") is not None))]
        if stacks[v]:
            e["detail"] = window_detail(np.stack(stacks[v]))
        res["v"][v] = e
    res["trace"] = [{"src": r["src"], "face_snr": r["face_snr"], "detail_snr": r["detail_snr"], "bg_level": r["bg_level"],
                     "fade": {v: r["v"][v].get("face_fade") for v in variants},
                     "toe_m": {v: r["v"][v].get("toe_m") for v in variants}} for r in rows[::5]]
    tag = f"{a.take}_{a.look}_{res['seg']}{('_' + a.tag) if a.tag else ''}"
    jdump(WORK / f"ghostexp_{tag}.json", res)
    np.savez_compressed(WORK / f"ghostexp_{tag}.npz", **snap)
    log("ghostexp", tag, "done", round(res["seconds"]), "s")
    print(json.dumps({v: {s: {k: round(res["v"][v][s][k], 4) for k in ("ratio_lin", "face_y8", "bg_y8", "face_chroma_rel", "hp_lin_rel", "face_maxmin")}
                          for s in ("facelift", "final")} for v in variants}, indent=1))



# --------------------------------------------------------------------------------------------------------------------
# B. the flow field itself on the static background
def cmd_flowdyn(a):
    """Dynamics of the shipped DIS flow on the static background (pre-chain, no experiment): is it a coherent, persistent, rotating field
    (a swirl), or independent jitter? The flow (1080p px) is averaged over 24x24-px cells, cells with any pixel inside the face box grown by 0.5
    dropped. Over the measured frames:
      rms           rms |F| per cell (px);
      lag[l]        temporal correlation sum F_t . F_{t+l} / sum |F_t|^2, l = 1..5 (0: a fresh vector every frame, 1: the same vector);
      drift10       rms of the sum of 10 consecutive vectors / (sqrt 10 rms): 1 = random walk, > 1 persistent drift (a flow that carries
                    the grain the same way for many frames), 0.3 = the sign flips from frame to frame;
      corr_len_px   distance at which the spatial correlation of F_x (at the same frame) falls below 1/e (cells, 24 px);
      curl_over_div rms of (dFy/dx - dFx/dy) / rms of (dFx/dx + dFy/dy) over the cell grid: ~1 for an irrotational-agnostic random field, > 1 rotating;
      (the flow AdaptiveDenoise warps with: the shipped DIS, or with --k the gated one: most cells are then 0).
    --take dark_015240 (frames 100.. of the still segment) or a comparison take (frames 5..)."""
    d = all_takes()[a.take]
    start, n, first = (100, 200, 160) if a.take.startswith("dark_0152") else (5, n_frames(d / "tuned_flat.mkv") - 5, 25)
    pipe = Pipe(LOOKS[a.look], flow="gate" if a.k else "dis", k=a.k or 3.0, full=False, scale=a.scale)
    cells, boxes = [], []
    cs = 24

    def cb(i, src, f, x, ctx, outs):
        fl = pipe.pre.flow
        if src < first or fl.raw is None:
            return
        f1 = cv2.resize(fl.out * 2, (W // cs, H // cs), interpolation=cv2.INTER_AREA)  # 80 x 45 cells, 1080p px
        m = outside(ctx["face"], 0.5, cs)
        cells.append(f1)
        boxes.append(m)

    run(d / "tuned_flat.mkv", start, n, pipe, cb)
    F = np.stack(cells)
    M = np.logical_and.reduce(np.stack(boxes))
    mag = np.hypot(F[..., 0], F[..., 1])
    res = {"take": a.take, "frames": len(F), "cells": int(M.sum()), "rms": float(np.sqrt((mag[:, M] ** 2).mean())), "median": float(np.median(mag[:, M]))}
    lag = {}
    for l in range(1, 6):
        num = (F[:-l][:, M] * F[l:][:, M]).sum()
        lag[l] = float(num / (F[:-l][:, M] ** 2).sum())
    res["lag"] = lag
    s10 = np.stack([F[t:t + 10].sum(0) for t in range(0, len(F) - 10, 5)])
    res["drift10"] = float(np.sqrt((s10[:, M] ** 2).sum(-1).mean()) / (np.sqrt(10) * res["rms"]))
    fx = F[..., 0]
    rho = []
    for dx in range(1, 12):
        mm = M[:, dx:] & M[:, :-dx]
        rho.append(float((fx[:, :, dx:] * fx[:, :, :-dx])[:, mm].mean() / (fx[:, M] ** 2).mean()))
    res["spatial_rho_x"] = rho
    below = [i for i, r in enumerate(rho) if r < 1 / np.e]
    res["corr_len_px"] = (below[0] + 1) * cs if below else None
    dFy_dx, dFx_dy = np.gradient(F[..., 1], axis=2), np.gradient(F[..., 0], axis=1)
    dFx_dx, dFy_dy = np.gradient(F[..., 0], axis=2), np.gradient(F[..., 1], axis=1)
    Mi = M[1:-1, 1:-1]
    curl, div = (dFy_dx - dFx_dy)[:, 1:-1, 1:-1][:, Mi], (dFx_dx + dFy_dy)[:, 1:-1, 1:-1][:, Mi]
    res["curl_over_div"] = float(np.sqrt((curl ** 2).mean()) / np.sqrt((div ** 2).mean()))
    tag = f"{a.take}_{a.look}" + (f"_gate{a.k:g}" if a.k else "")
    jdump(WORK / f"flowdyn_{tag}.json", res)
    print(json.dumps(res))



# --------------------------------------------------------------------------------------------------------------------
# Regression: the candidate fixes on every capture
REG_TAKES = {"lit_143831": "20261206-143831", "dim_145214": "20261206-145214", "dark_235558": "20261206-235558",
             "lit_012544": "20261207-012544", "empty_window": "empty-window"}
E2E = dict(face_luma=3.0, p1=3.0, clipped_pp=0.5, noise_x=1.2)   # engine/crates/clearvideo/tools/e2e.py `checks`


class Tails:
    """The regression's three chains in lockstep on one frame stream (own SVDLUT each, the shipped chain's state is never shared):
    A shipped (DIS flow, shipped tail); B the gate (`gate_k`, `gate_scale`), shipped tail; C the gate + the ghost fix (`fix`: dict(fade=..., toe=...))."""

    def __init__(self, look, gate_k, gate_scale, fix):
        self.a = Pipe(look)
        self.b = Pipe(look, flow="gate", k=gate_k, scale=gate_scale)
        self.c_maf, self.c_toe, self.c_sharp = MafToneX(look, fade=fix.get("fade")), ToeX(cap=fix.get("toe")), C.AdaptiveSharpen(look=look)

    def __call__(self, x, ctx):
        ca, cb_ = {"face": ctx["face"], "taps": {}}, {"face": ctx["face"], "taps": {}}
        oa, ob = self.a(x, ca), self.b(x, cb_)
        cc = dict(cb_)
        cc["taps"] = {}
        m = self.c_maf(ob["svdlut"], cc)
        oc = {"final": self.c_sharp(self.c_toe(m, cc), cc)}
        ctx.update(a=ca, b=cb_, c=cc)
        return {"a": oa, "b": ob, "c": oc}


def e2e_checks(m, ref):
    """e2e.py's thresholds with the shipped chain's metrics as the reference: (name, value, reference, limit, pass) rows."""
    rows = []
    if "face_luma" in ref:
        ok = m.get("face_luma") is not None and abs(m["face_luma"] - ref["face_luma"]) <= E2E["face_luma"]
        rows.append(("face luma", m.get("face_luma"), ref["face_luma"], "+-3 DN", bool(ok)))
    rows.append(("p1", m["p1_p50_p99"][0], ref["p1_p50_p99"][0], "+-3", bool(abs(m["p1_p50_p99"][0] - ref["p1_p50_p99"][0]) <= E2E["p1"])))
    rows.append(("clipped %", m["clipped_hi_pct"], ref["clipped_hi_pct"], "<= ref + 0.5", bool(m["clipped_hi_pct"] <= ref["clipped_hi_pct"] + E2E["clipped_pp"])))
    rows.append(("noise DN", m["temporal_noise_dn"], ref["temporal_noise_dn"], "<= 1.2x", bool(m["temporal_noise_dn"] <= E2E["noise_x"] * ref["temporal_noise_dn"])))
    return rows


def cmd_regress(a):
    """One take, one look: the shipped chain (A), the gate (B) and the gate + ghost fix (C) over the first N=30 outputs from source frame 5
    (what chains.run_chain / e2e.py use). Per variant `golden.metrics` (face luma / p1 / clipped % from the last output, mean frame noise)
    and the e2e thresholds against A; A vs B and A vs C: mean / max |dRGB| and the % of pixels whose largest channel difference is > 2 DN
    (last output; the mean over the 30 outputs of the mean too), the gate's kept-vector fractions, the face gain."""
    import golden
    d = REG_TAKES[a.take]
    clip = C.CLIPS / d / "tuned_flat.mkv"
    fix = parse_variants(a.fix)[a.fix_name] if a.fix_name != "none" else {}
    look = LOOKS[a.look]
    pipe = Tails(look, a.k, a.scale, fix)
    outs = {"a": [], "b": [], "c": []}
    rows, faces = [], []

    def cb(i, src, f, x, ctx, o):
        face = ctx["face"]
        faces.append(face)
        fin = {v: to_u8(o[v]["final"]) for v in outs}
        for v in outs:
            outs[v].append(fin[v])
        ta, tb = ctx["a"]["taps"], ctx["b"]["taps"]
        row = {"src": src}
        for v in ("b", "c"):
            dd = np.abs(fin["a"].astype(np.int16) - fin[v])
            row[f"mad_{v}"] = float(dd.mean())
        if "pre_flow" in ta:
            fa, fb = ta["pre_flow"], tb["pre_flow"]
            ma, mb = np.hypot(fa[..., 0], fa[..., 1]), np.hypot(fb[..., 0], fb[..., 1])
            mov = ma > 0.25
            row.update(flow_a=float(ma.mean()), flow_b=float(mb.mean()), dflow=float(np.hypot(fa[..., 0] - fb[..., 0], fa[..., 1] - fb[..., 1]).mean()),
                       keep_all=float(pipe.b.pre.flow.keep.mean()),
                       keep_of_moving=float((mb[mov] > 0).mean()) if mov.any() else None, moving_frac=float(mov.mean()),
                       flow_a_p99=float(np.percentile(ma, 99)), flow_b_p99=float(np.percentile(mb, 99)))
        for v, c in (("a", ctx["a"]), ("c", ctx["c"])):
            row[f"gain_{v}"] = float(np.exp(c["face_log_gain"])) if c.get("face_log_gain") is not None else None
            row[f"maxgain_{v}"] = c.get("face_max_gain_eff")
            row[f"fade_{v}"] = c.get("face_fade")
        row["inputs"] = {k: ctx["a"].get(k) for k in ("face_snr", "detail_snr", "face_level", "bg_level", "p95_in")}
        rows.append(row)

    t0 = time.time()
    run(clip, 5, a.n, pipe, cb)
    face = faces[-1]
    res = {"take": a.take, "look": a.look, "frames": len(rows), "face": face, "k": a.k, "scale": a.scale, "fix_name": a.fix_name, "fix": fix,
           "seconds": time.time() - t0, "metrics": {v: golden.metrics(np.stack(outs[v]), face) for v in outs}}
    for v in ("b", "c"):
        res[f"e2e_{v}"] = e2e_checks(res["metrics"][v], res["metrics"]["a"])
        res[f"e2e_{v}_pass"] = all(r[4] for r in res[f"e2e_{v}"])
        dd = np.abs(outs["a"][-1].astype(np.int16) - outs[v][-1])
        res[f"diff_{v}"] = dict(mean_abs=float(dd.mean()), max_abs=int(dd.max()), pct_gt2=float((dd.max(2) > 2).mean() * 100),
                                mean_abs_over_frames=float(np.mean([r[f"mad_{v}"] for r in rows])),
                                face_luma_change=(res["metrics"][v].get("face_luma", np.nan) - res["metrics"]["a"].get("face_luma", np.nan)))
        y = (outs["a"][-1] @ LUMA - outs[v][-1] @ LUMA)
        blk = np.abs(cv2.resize(y.astype(np.float32), (W // 16, H // 16), interpolation=cv2.INTER_AREA))  # structural difference: the 16x16-block means
        res[f"diff_{v}"]["block16_max"] = float(blk.max())
        res[f"diff_{v}"]["block16_p999"] = float(np.percentile(blk, 99.9))
    late = [r for r in rows if r["src"] >= 15 and "flow_a" in r] or [r for r in rows if "flow_a" in r]
    mean = lambda k, rs=late: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if any(r.get(k) is not None for r in rs) else None  # noqa: E731
    res["gate"] = {k: mean(k) for k in ("flow_a", "flow_b", "dflow", "keep_all", "keep_of_moving", "moving_frac", "flow_a_p99", "flow_b_p99")}
    res["face_gain"] = {k: mean(k, rows[-10:]) for k in ("gain_a", "gain_c", "maxgain_a", "maxgain_c", "fade_c")}
    res["inputs"] = rows[-1]["inputs"]
    res["nlf_a"], res["nlf_b"] = pipe.a.pre.nlf, pipe.b.pre.nlf
    tag = f"{a.take}_{a.look}"
    jdump(WORK / f"regress_{tag}.json", res)
    np.savez_compressed(WORK / f"regress_{tag}.npz", a=outs["a"][-1], b=outs["b"][-1], c=outs["c"][-1])
    log("regress", tag, "done", round(res["seconds"]), "s")
    print(json.dumps({k: res[k] for k in ("take", "look", "e2e_b_pass", "e2e_c_pass", "diff_b", "diff_c", "gate", "face_gain")}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def cmd_regsheet(a):
    """regression_sheet.png: a row per (take, look): shipped | fixed (gate + ghost fix) | |shipped - fixed| x4 | |shipped - gate only| x4,
    640x360 thumbnails of the last (30th) output, under a header strip with the numbers. A row is flagged VISIBLE when the 16x16-block mean
    of the luma difference shipped - fixed reaches 2 DN somewhere (a structural change a viewer can see, not grain)."""
    out = []
    for take in REG_TAKES:
        for look in ("default", "user"):
            z, j = WORK / f"regress_{take}_{look}.npz", load_json(f"regress_{take}_{look}.json")
            if j is None:
                continue
            im = {k: np.load(z)[k] for k in "abc"}
            th = lambda x: cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA)  # noqa: E731
            dif = lambda v: np.clip(np.abs(im["a"].astype(np.int16) - im[v]).astype(np.float32) * 4, 0, 255).astype(np.uint8)  # noqa: E731
            vis = j["diff_c"]["block16_max"] >= 2.0
            ma, mc = j["metrics"]["a"], j["metrics"]["c"]
            head = np.zeros((54, 2560, 3), np.uint8)
            if vis:
                head[:] = (90, 0, 0)
            put_text(head, [f"{take} | look {look} | face luma {ma.get('face_luma')} -> {mc.get('face_luma')}  p1 {ma['p1_p50_p99'][0]} -> {mc['p1_p50_p99'][0]}  "
                            f"clip {ma['clipped_hi_pct']} -> {mc['clipped_hi_pct']}  noise {ma['temporal_noise_dn']} -> {mc['temporal_noise_dn']}  e2e {'pass' if j['e2e_c_pass'] else 'FAIL'}  "
                            f"|  mean|d| {j['diff_c']['mean_abs']:.2f}  >2DN {j['diff_c']['pct_gt2']:.1f}%  block16 max {j['diff_c']['block16_max']:.2f} DN  "
                            f"{'** VISIBLE DIFFERENCE **' if vis else 'no visible difference'}",
                            "columns: shipped | fixed (gate k=%g + %s) | |shipped - fixed| x4 | |shipped - gate only| x4" % (j["k"], j["fix_name"])], (8, 20), 0.55)
            out.append(head)
            out.append(np.concatenate([th(im["a"]), th(im["c"]), th(dif("c")), th(dif("b"))], 1))
    cv2.imwrite(str(DIAG / "regression_sheet.png"), cv2.cvtColor(np.concatenate(out, 0), cv2.COLOR_RGB2BGR))



def cmd_diffswirl(a):
    """Structure of the frame-to-frame change of the final output on the static wall above the head (the top 120 rows of the swirl
    video's crop, 800 px wide, 1:1): D = Y(t+1) - Y(t) (8-bit luma). tot = std D; lf = std of D low-passed with a Gaussian sigma 3 (the
    coherent, blob-scale change: a wavy "swirl" pattern; independent per-pixel grain has lf / tot ~ 0.1); lf_ratio = lf / tot. Over every
    saved crops_<seg>_user_<tag>.npy (the final outputs of the swirl runs): mean over the frame pairs."""
    out = {}
    for p in sorted(WORK.glob("crops_*_user_*.npy")):
        seg, tag = p.stem[len("crops_"):].split("_user_")
        c = np.load(p, mmap_mode="r")
        y = np.stack([np.asarray(c[i, :120]).astype(np.float32) @ LUMA for i in range(len(c))])
        dlt = y[1:] - y[:-1]
        lf = np.stack([cv2.GaussianBlur(z, (0, 0), 3) for z in dlt])
        mid = np.stack([cv2.GaussianBlur(z, (0, 0), 1.5) - cv2.GaussianBlur(z, (0, 0), 5) for z in dlt])  # 7-30 px wavelengths
        out[f"{seg}_{tag}"] = dict(frames=len(c), tot=float(dlt.std()), lf=float(lf.std()), lf_ratio=float(lf.std() / dlt.std()),
                                   mid=float(mid.std()), mid_ratio=float(mid.std() / dlt.std()),
                                   level=float(y.mean()), temporal_std=float(np.median(y.std(0, ddof=1))))
        log(seg, tag, {k: round(v, 3) for k, v in out[f"{seg}_{tag}"].items()})
    jdump(WORK / "diffswirl.json", out)


# Deliverables
GAIN = {"cam": 8.0, "pre": 8.0}   # linear-light display gain of the brightened rows per stage column (4 elsewhere)
SHEET_STAGES = ("cam", "pre", "svdlut", "anchor", "facelift", "toe", "final")


def put_text(img, lines, org=(8, 20), scale=0.5):
    for i, t in enumerate(lines):
        o = (org[0], org[1] + i * int(28 * scale + 8))
        cv2.putText(img, t, o, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, o, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def load_json(name):
    p = WORK / name
    return json.loads(p.read_text()) if p.exists() else None


def stage_gain(s):
    return GAIN.get(s, 4.0)


def cmd_sheet(a):
    """ghost_sheet.png: per (look, segment) block four rows of the stage columns (camera input, after pre, SVDLUT, anchor, face lift,
    toe, sharpen = final): 320 px 1:1 face crops, 480x270 full-frame thumbnails (scaled to 320x180), then both brightened by a fixed linear-light
    gain per column (x8 camera / pre, x4 after; stated on the sheet; clips at white). Labels: face / background 8-bit luma, ratio."""
    blocks = []
    for look in ("default", "user"):
        for seg in ("still", "motion"):
            z = WORK / f"stages_{look}_{seg}.npz"
            if not z.exists():
                continue
            d, m = np.load(z), load_json(f"stages_{look}_{seg}.json")
            rows = [[], [], [], []]
            for s in SHEET_STAGES:
                st = m["stages"][s]
                crop = d[f"crop_{s}"]
                thumb = cv2.resize(d[f"thumb_{s}"], (320, 180), interpolation=cv2.INTER_AREA)
                lab = [s, f"face {st['face_y8']:.0f} bg {st['bg_y8']:.0f}  lin x{st['ratio_lin']:.2f}"]
                rows[0].append(put_text(crop.copy(), lab))
                t = np.zeros((320, 320, 3), np.uint8)
                t[70:250] = thumb
                rows[1].append(t)
                rows[2].append(put_text(brighten(crop, stage_gain(s)), [f"{s} x{stage_gain(s):g} linear"]))
                t = np.zeros((320, 320, 3), np.uint8)
                t[70:250] = brighten(thumb, stage_gain(s))
                rows[3].append(t)
            head = np.zeros((40, 320 * len(SHEET_STAGES), 3), np.uint8)
            fr = f"src {int(d['src'])}" + (" (peak head movement)" if seg == "motion" else " (still)")
            put_text(head, [f"look {look} {LOOKS[look] or '{}'} | {seg} | {fr} | rows: crop, thumbnail, brightened crop, brightened thumbnail"], (8, 26), 0.6)
            blocks.append(np.concatenate([head] + [np.concatenate(r, 1) for r in rows], 0))
    sheet = np.concatenate(blocks, 0)
    cv2.imwrite(str(DIAG / "ghost_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    log("ghost_sheet.png", sheet.shape)


def cmd_expsheet(a):
    """ghost_experiments.png: per (take, look, seg) of the ghostexp runs: columns svdlut, then the variants (final output), rows crop / thumbnail /
    brightened crop (x4) / brightened thumbnail."""
    blocks = []
    for z in sorted(WORK.glob("ghostexp_*.npz")):
        d, m = np.load(z), load_json(z.stem + ".json")
        names = ["svdlut"] + list(m["variants"])
        cols = [[], [], [], []]
        for v in names:
            crop, thumb = d[f"crop_{v}"], cv2.resize(d[f"thumb_{v}"], (384, 216), interpolation=cv2.INTER_AREA)
            fin = m["shared"]["svdlut"] if v == "svdlut" else m["v"][v]["final"]
            lab = [v, f"face {fin['face_y8']:.0f} bg {fin['bg_y8']:.0f}  x{fin['ratio_lin']:.2f}"]
            cols[0].append(put_text(crop.copy(), lab))
            t = np.zeros((384, 384, 3), np.uint8)
            t[84:300] = thumb
            cols[1].append(t)
            cols[2].append(put_text(brighten(crop, 4.0), [f"{v} x4 linear"]))
            t = np.zeros((384, 384, 3), np.uint8)
            t[84:300] = brighten(thumb, 4.0)
            cols[3].append(t)
        head = np.zeros((40, 384 * len(names), 3), np.uint8)
        put_text(head, [f"{m['take']} | look {m['look']} | {m['seg']} | src {int(d['src'])} | inputs " + " ".join(f"{k} {v:.3g}" for k, v in m['inputs'].items())], (8, 26), 0.55)
        blocks.append(np.concatenate([head] + [np.concatenate(c, 1) for c in cols], 0))
    w = max(b.shape[1] for b in blocks)
    blocks = [np.pad(b, ((0, 0), (0, w - b.shape[1]), (0, 0))) for b in blocks]
    cv2.imwrite(str(DIAG / "ghost_experiments.png"), cv2.cvtColor(np.concatenate(blocks, 0), cv2.COLOR_RGB2BGR))


def cmd_video(a):
    """swirl.mp4: (a) shipped | (b) zero flow | (c) gate k=a.k, the final output, CROP at 1:1, all brightened by the same x4 linear gain,
    10 s of the still segment (frames 130..429) then 10 s of the motion segment (480..779). libx264 crf 18 yuv420p."""
    tag_c = tag_of("gate", a.k, a.scale)
    out = DIAG / "swirl.mp4"
    cw, ch = CROP[2], CROP[3]
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * cw}x{ch}",
                          "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                         stdin=subprocess.PIPE)
    for seg in ("still", "motion"):
        arrs = [np.load(WORK / f"crops_{seg}_user_{t}.npy", mmap_mode="r") for t in ("dis", "zero", tag_c)]
        for i in range(min(len(x) for x in arrs)):
            panels = []
            for x, name in zip(arrs, ("(a) shipped flow (DIS)", "(b) flow forced to zero", f"(c) gated, k={a.k:g}")):
                panels.append(put_text(brighten(np.asarray(x[i]), BRIGHT), [name, f"{seg} segment, x{BRIGHT:g} linear brightening"], (10, 26), 0.7))
            p.stdin.write(np.concatenate(panels, 1).tobytes())
    p.stdin.close()
    p.wait()
    log("swirl.mp4", out.stat().st_size)


def cmd_assemble(a):
    """Everything under work/ -> diag/metrics.json (the numbers), plus the sheet(s) and the video when their inputs exist."""
    m = {"take": str(DARK), "frames": n_frames(DARK / "tuned_flat.mkv"),
         "look_user": USER_LOOK, "look_default": {}, "constants": dict(SIGMA_SCALE=SIGMA_SCALE, FAST_ENERGY=FAST_ENERGY, BRIGHT=BRIGHT,
                                                                         GAIN=GAIN, SEG=SEG, CROP=CROP)}
    for name in ("selftest", "scale", "snr", "noise"):
        m[name] = load_json(name + ".json")
    m["stages"] = {f"{l}_{s}": load_json(f"stages_{l}_{s}.json") for l in ("default", "user") for s in SEG}
    m["ghostexp"] = {p.stem[len("ghostexp_"):]: json.loads(p.read_text()) for p in sorted(WORK.glob("ghostexp_*.json"))}
    m["swirl"] = {p.stem[len("swirl_"):]: json.loads(p.read_text()) for p in sorted(WORK.glob("swirl_*.json"))}
    m["litdim"] = {p.stem[len("litdim_"):]: json.loads(p.read_text()) for p in sorted(WORK.glob("litdim_*.json"))}
    m["regress"] = {p.stem[len("regress_"):]: json.loads(p.read_text()) for p in sorted(WORK.glob("regress_*.json"))}
    m["flowdyn"] = {p.stem[len("flowdyn_"):]: json.loads(p.read_text()) for p in sorted(WORK.glob("flowdyn_*.json"))}
    m["diffswirl"] = load_json("diffswirl.json")
    for extra in sorted(WORK.glob("extra_*.json")):
        m[extra.stem] = json.loads(extra.read_text())
    jdump(DIAG / "metrics.json", m)
    if (WORK / "stages_user_still.npz").exists():
        cmd_sheet(a)
    if list(WORK.glob("ghostexp_*.npz")):
        cmd_expsheet(a)
    if (WORK / f"crops_still_user_{tag_of('gate', a.k, a.scale)}.npy").exists():
        cmd_video(a)


def scale_arg(s):
    return s if s in ("auto", "emp") else float(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest").set_defaults(fn=cmd_selftest)
    sub.add_parser("scale").set_defaults(fn=cmd_scale)
    sub.add_parser("snr").set_defaults(fn=cmd_snr)
    sub.add_parser("noise").set_defaults(fn=cmd_noise)
    p = sub.add_parser("flowdyn")
    p.add_argument("take", choices=list(all_takes()))
    p.add_argument("look", choices=LOOKS)
    p.add_argument("--k", type=float, default=0.0, help="0: the shipped flow; else the gate at this k")
    p.add_argument("--scale", type=scale_arg, default=SIGMA_SCALE)
    p.set_defaults(fn=cmd_flowdyn)
    p = sub.add_parser("regress")
    p.add_argument("take", choices=list(REG_TAKES))
    p.add_argument("look", choices=LOOKS)
    p.add_argument("--k", type=float, default=3.0)
    p.add_argument("--scale", type=scale_arg, default=SIGMA_SCALE)
    p.add_argument("--fix-name", default="none", help="a name of DEFAULT_VARIANTS (or of --fix), 'none': the gate alone")
    p.add_argument("--fix", help="JSON variants as for ghostexp")
    p.add_argument("-n", type=int, default=30)
    p.set_defaults(fn=cmd_regress)
    sub.add_parser("regsheet").set_defaults(fn=cmd_regsheet)
    sub.add_parser("diffswirl").set_defaults(fn=cmd_diffswirl)
    p = sub.add_parser("assemble")
    p.add_argument("--k", type=float, default=3.0, help="the chosen k of the video's panel (c)")
    p.add_argument("--scale", type=scale_arg, default=SIGMA_SCALE)
    p.set_defaults(fn=cmd_assemble)
    p = sub.add_parser("ghostexp")
    p.add_argument("take", choices=list(all_takes()))
    p.add_argument("look", choices=LOOKS)
    p.add_argument("--seg", choices=SEG, default="still")
    p.add_argument("--variants", help="JSON {name: {fade: [key, s0, s1], toe: [r_lo, r_hi, key, s0, s1]}} instead of DEFAULT_VARIANTS")
    p.add_argument("--tag", default="")
    p.set_defaults(fn=cmd_ghostexp)
    p = sub.add_parser("stages")
    p.add_argument("look", choices=LOOKS)
    p.add_argument("seg", choices=SEG)
    p.set_defaults(fn=cmd_stages)
    p = sub.add_parser("litdim")
    p.add_argument("take", choices=[t for t in COMPARE if t.startswith(("lit", "dim"))])
    p.add_argument("look", choices=LOOKS)
    p.add_argument("--k", type=float, default=3.0)
    p.add_argument("--scale", type=scale_arg, default=SIGMA_SCALE, help="number, auto or emp (see Flow)")
    p.set_defaults(fn=cmd_litdim)
    p = sub.add_parser("swirl")
    p.add_argument("seg", choices=SEG)
    p.add_argument("look", choices=LOOKS)
    p.add_argument("flow", choices=("dis", "zero", "gate"))
    p.add_argument("--k", type=float, default=3.0)
    p.add_argument("--scale", type=scale_arg, default=SIGMA_SCALE, help="number, auto or emp (see Flow)")
    p.add_argument("--pre-only", action="store_true")
    p.add_argument("--crops", action="store_true", help="keep the final output's video crops")
    p.set_defaults(fn=cmd_swirl)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
