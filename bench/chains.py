#!/usr/bin/env python3
"""Run candidate enhancement chains over a recorded take (bench/capture.py) and
write comparison sheets. A CPU prototype for judging *quality*: the stages are
stand-ins for the GPU shaders / NPU models of the real pipeline, so the
timings say nothing about the runtime design.

    ~/.cache/clearvideo/venv/bin/python bench/chains.py [take_dir] [--frames N] [--only 12_pp_light,...]
        [--clip slow_flat]            feed the processing chains from another camera configuration
        [--sheet 0_stock,12_pp_light] build pick_* sheets from just these outputs

Takes default to the newest in ~/.local/share/clearvideo/clips. Writes to
~/.cache/clearvideo/samples/<take>/ (regenerable): grid.png (last frame of every
chain), face.png (1:1 crops around the face), grid.mp4 (all frames, for flicker
and ghosting), <chain>.json metrics, summary.json. Shipped chain: SHIPPED_CHAIN (14_maf).
"""
import argparse
import importlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import camera_probe as cp  # noqa: E402

CLIPS = Path.home() / ".local/share/clearvideo/clips"
SAMPLES = Path.home() / ".cache/clearvideo/samples"
W, H = 1920, 1080
TILE = (640, 360)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def read_frames(clip, start, n):
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(clip), "-fps_mode",
                          "passthrough", "-vf", f"select=gte(n\\,{start})", "-frames:v", str(n),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def face_of(rgb_u8):
    small = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
    return cp.detect_face(small)[0]


def faces_of(rgb_u8):
    """Every face (up to 4) of a frame as [((x, y, w, h), score)], best first: `camera_probe.detect_faces`."""
    small = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
    return cp.detect_faces(small)[0]


FACE_EVERY = 2  # YuNet runs on every FACE_EVERY-th processed frame (15 Hz at the camera's 30 fps), first frame included

# The face box in use is a One Euro filter (Casiez, Roussel, Vogel, CHI 2012) of the detections, so the lit ellipse
# does not shimmer with the detector's jitter. Per coordinate: cutoff = fc_min + beta * |speed|, the speed in face
# widths per second (the filtered width is the unit, so nothing depends on the distance to the camera), fc_min in Hz.
# Centre (cx, cy) and size (w, h) are filtered separately; the size follows far more slowly. It updates on detection
# frames only, with the fixed period of FACE_EVERY frames at 30 fps (not the frame timestamps: golden renders and
# offline runs have none); between detections the box is held.
BOX_DT = FACE_EVERY / 30
BOX_D_CUTOFF = 1.0  # Hz, low-pass of the speed estimate
BOX_CENTRE = (0.5, 15.0)  # (fc_min Hz, beta s per face width)
BOX_SIZE = (0.2, 2.0)
BOX_JUMP = 1.0  # a detection farther than this many face widths from the filtered centre restarts the filter


class FaceTrack:
    """The face box in use: `update(detection)` once per detection, then the box `(x, y, w, h)` in 1080p pixels.

    The detection (a `face_of` box, or None for a miss) is filtered in float64 as (cx, cy, w, h); the speed is the
    low-passed difference of consecutive detections. A miss holds the last box. The filter restarts at the
    detection on the first one, on the first one after a miss, and when a detection is more than BOX_JUMP face
    widths from the filtered centre (another face, or a jump). The box is the filtered size rounded half up to
    pixels at the filtered top-left corner (rounded half up), clipped to the frame. Only + - * / and comparisons are
    used, so the engine's f64 port (`face.rs`) gives the same boxes."""

    def __init__(self, centre=BOX_CENTRE, size=BOX_SIZE):
        self.params = (centre, centre, size, size)
        self.x = None  # filtered (cx, cy, w, h)
        self.z = None  # the previous detection, same layout
        self.speed = [0.0] * 4  # filtered speed of each, face widths per second
        self.missed = False
        self.box = None

    @staticmethod
    def _alpha(cutoff):
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff) / BOX_DT)

    def update(self, det):
        if det is None:
            self.missed = True
            return self.box
        fx, fy, fw, fh = det
        z = [fx + fw / 2, fy + fh / 2, float(fw), float(fh)]
        x = self.x
        restart = x is None or self.missed
        if not restart:
            unit = x[2]  # one face width
            dx, dy = z[0] - x[0], z[1] - x[1]
            restart = dx * dx + dy * dy > BOX_JUMP * unit * (BOX_JUMP * unit)
        if restart:
            self.x, self.speed = list(z), [0.0] * 4
        else:
            for k, (fc_min, beta) in enumerate(self.params):
                raw = (z[k] - self.z[k]) / unit / BOX_DT
                self.speed[k] += self._alpha(BOX_D_CUTOFF) * (raw - self.speed[k])
                x[k] += self._alpha(fc_min + beta * abs(self.speed[k])) * (z[k] - x[k])
        self.z, self.missed = z, False
        cx, cy, w, h = self.x
        x0, y0 = math.floor(cx - w / 2 + 0.5), math.floor(cy - h / 2 + 0.5)
        x1, y1 = x0 + math.floor(w + 0.5), y0 + math.floor(h + 0.5)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        self.box = (x0, y0, x1 - x0, y1 - y0)
        return self.box


# The tracker for several faces: FACE_SLOTS slots, each a FaceTrack, one detection scheduler (FACE_EVERY) for all. The
# engine's `face.rs` is the same logic in the same order of operations, and the test of both is golden.py's multi-face
# fixture. Time is source time in ns: the frame's capture timestamp live, `frame_index * 1e9 // 30` offline; it stops
# while the detector is down.
FACE_SLOTS = 4
FACE_HOLD_NS = 1_000_000_000  # a face the detector stopped finding keeps its box and gain this long...
FACE_RAMP_NS = 500_000_000  # ...then its gain ramps linearly to 0 over this long and the slot frees
PRIMARY_RATIO = (13, 10)  # a challenger must be at least 13/10 as wide as the primary (box widths, integers)...
PRIMARY_NS = 2_000_000_000  # ...continuously this long to take over
FREE, TRACKED, HELD, RAMPING = 0, 1, 2, 3  # slot states: no face, detected in the last round, missed but in its hold, fading


def frame_ns(i):
    """Source time of processed frame i of an offline run (30 fps)."""
    return i * 1_000_000_000 // 30


class Slot:
    """One tracked face. `birth` is "first" (the session's first track: its gain starts as FaceTone's first does) or
    "later" (its gain starts at 0 and ramps by the EMA) on the frame it was born, else None."""

    def __init__(self, ident, box, now):
        self.id, self.track, self.last_seen = ident, FaceTrack(), now
        self.track.update(box)
        self.missed, self.state, self.ramp, self.birth, self.score = False, TRACKED, 1.0, None, None

    @property
    def box(self):
        return self.track.box


class FaceTracker:
    """Up to FACE_SLOTS faces. Per frame: `tick(now_ns, up)`, then `observe(faces)` on detection frames (`due`), then
    `settle()`; `slots`, `primary` (the slot of the AE primary) and `switched` describe the frame.

    - Association: the detections (best score first) are matched one to one with the live slots, nearest first by the
      centre distance in units of the slot's filtered width (ties: slot, then detection), while it is at most 1; the
      slots the last round found go first, the ones that missed it (held or fading: their box is a guess) take what is
      left, so a face passing over a hidden one is not handed the hidden one's track. A lone detection with a lone slot
      always matches (FaceTrack restarts on a jump, as it always did).
    - Birth: with no live slot the first unmatched detection takes a slot at once; the others need a second detection
      within one width of it in the next round. The slot is the lowest free one.
    - A slot that missed a round holds its box; FACE_HOLD_NS after its last match its gain ramps down and after
      FACE_RAMP_NS more it frees. Reacquired before that, it keeps its gain (and restarts its filter, as after any miss).
    - Primary: the widest box among the slots not fading (ties: the oldest); a challenger (detected in the last round)
      at least PRIMARY_RATIO wider for PRIMARY_NS in a row takes over; a primary stays the primary while it fades (a
      face hidden for a moment, as behind someone crossing, comes back as the primary) and gives way to the widest
      remaining at once when its slot frees. A primary that missed the last round or is fading is not taken over, whatever
      the challenger's timer says: the timer restarts, counting from the primary's return."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.slots, self.pending = [None] * FACE_SLOTS, []
        self.next_id, self.born_any = 1, False
        self.eff, self.prev_ns = 0, None
        self.primary_id, self.primary = None, None
        self.challenger = None  # (id, since)
        self.switched = False

    def tick(self, now_ns, up=True):
        """A new frame at source time now_ns; `up`: the detector can run (else the clock stands still)."""
        if self.prev_ns is not None and up:
            self.eff += now_ns - self.prev_ns
        self.prev_ns = now_ns
        for i, s in enumerate(self.slots):
            if s is None:
                continue
            s.birth, s.score = None, None
            dt = self.eff - s.last_seen
            if dt >= FACE_HOLD_NS + FACE_RAMP_NS:
                self.slots[i] = None
            elif dt > FACE_HOLD_NS:
                s.state, s.ramp = RAMPING, 1.0 - (dt - FACE_HOLD_NS) / FACE_RAMP_NS
            else:
                s.state, s.ramp = (HELD if s.missed else TRACKED), 1.0

    def observe(self, faces):
        """A detection round: `faces` = [((x, y, w, h), score)], best first, at most FACE_SLOTS."""
        live = [i for i, s in enumerate(self.slots) if s]
        z = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b, _ in faces]
        matched = {}  # detection -> slot
        if len(live) == 1 and len(faces) == 1:
            matched[0] = live[0]
        else:
            for stage_missed in (False, True):  # the slots the last round found first, then the ones that missed it
                while True:
                    best = None
                    for i in live:
                        if i in matched.values() or self.slots[i].missed != stage_missed:
                            continue
                        cx, cy, unit = *self.slots[i].track.x[:2], self.slots[i].track.x[2]
                        limit = BOX_JUMP * unit
                        for d, (zx, zy) in enumerate(z):
                            if d in matched:
                                continue
                            dx, dy = zx - cx, zy - cy
                            dist2 = dx * dx + dy * dy
                            if dist2 <= limit * limit:
                                r = dist2 / (limit * limit)
                                if best is None or r < best[0]:
                                    best = (r, i, d)
                    if best is None:
                        break
                    matched[best[2]] = best[1]
        for i in live:
            s = self.slots[i]
            d = next((d for d, k in matched.items() if k == i), None)
            if d is None:
                s.track.update(None)
                s.state = HELD if s.state == TRACKED else s.state
                s.missed = True
                continue
            s.track.update(faces[d][0])
            s.last_seen, s.missed, s.score = self.eff, False, faces[d][1]
            s.state, s.ramp = TRACKED, 1.0
        pending, used = [], set()
        for d, (box, score) in enumerate(faces):
            if d in matched:
                continue
            if not any(self.slots):
                self._birth(box, score)
                continue
            near = None
            for j, (px, py, pw) in enumerate(self.pending):
                if j in used:
                    continue
                dx, dy = z[d][0] - px, z[d][1] - py
                if dx * dx + dy * dy <= (BOX_JUMP * pw) * (BOX_JUMP * pw):
                    r = (dx * dx + dy * dy) / ((BOX_JUMP * pw) * (BOX_JUMP * pw))
                    if near is None or r < near[0]:
                        near = (r, j)
            if near is not None and None in self.slots:
                used.add(near[1])
                self._birth(box, score)
            else:
                if near is not None:
                    used.add(near[1])
                pending.append((z[d][0], z[d][1], float(box[2])))
        self.pending = pending

    def _birth(self, box, score):
        i = self.slots.index(None)
        s = self.slots[i] = Slot(self.next_id, box, self.eff)
        s.score, s.birth = score, "later" if self.born_any else "first"
        self.next_id += 1
        self.born_any = True

    def settle(self):
        """Picks the primary (call after `observe`, every frame)."""
        live = [i for i, s in enumerate(self.slots) if s]
        active = [i for i in live if self.slots[i].state in (TRACKED, HELD)]

        def widest(idx):  # the widest box, the oldest among equals
            return min(idx, key=lambda i: (-self.slots[i].box[2], self.slots[i].id))

        cur = next((i for i in live if self.slots[i].id == self.primary_id), None)
        new = cur
        if cur is None:
            self.challenger = None
            if active:
                new = widest(active)
            elif live:
                new = widest(live)
        elif self.slots[cur].state != TRACKED:  # held or fading: no takeover; it hands over when its slot frees
            self.challenger = None
        else:
            rivals = [i for i in live if i != cur and self.slots[i].state == TRACKED]  # a missed round resets the timer
            c = widest(rivals) if rivals else None
            if c is not None and PRIMARY_RATIO[1] * self.slots[c].box[2] >= PRIMARY_RATIO[0] * self.slots[cur].box[2]:
                if self.challenger is None or self.challenger[0] != self.slots[c].id:
                    self.challenger = (self.slots[c].id, self.eff)
                elif self.eff - self.challenger[1] >= PRIMARY_NS:
                    new, self.challenger = c, None
            else:
                self.challenger = None
        self.switched = self.primary_id is not None and new is not None and self.slots[new].id != self.primary_id
        self.primary = new
        self.primary_id = None if new is None else self.slots[new].id

    @property
    def face(self):
        """The primary's box, or None."""
        return None if self.primary is None else self.slots[self.primary].box


# --- stages: callable(x float32 HxWx3 sRGB [0,1], ctx) -> same --------------
class TemporalDenoise:
    """Causal motion-compensated recursive filter, the prototype of the GPU MCTF:
    warp the previous *output* onto the current frame with optical flow and blend
    it in where the warp agrees with the current frame (rejects motion/occlusion)."""

    def __init__(self, strength=0.7, sigma=0.035):
        self.strength, self.sigma = strength, sigma
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        self.grid = (gx, gy)
        self.prev = self.prev_y = None

    def __call__(self, x, ctx):
        y = cv2.resize((x @ LUMA * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        if self.prev is None:
            self.prev, self.prev_y = x, y
            return x
        flow = cv2.resize(self.dis.calc(y, self.prev_y, None), (W, H)) * 2  # current -> previous
        warped = cv2.remap(self.prev, self.grid[0] + flow[..., 0], self.grid[1] + flow[..., 1],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = cv2.GaussianBlur(np.abs(warped - x).mean(axis=2), (7, 7), 0)
        w = self.strength * np.exp(-((d / self.sigma) ** 2))
        out = x + w[..., None] * (warped - x)
        self.prev, self.prev_y = out, y
        return out


class SpatialClean:
    """Edge-aware chroma denoise guided by luma, plus a light luma smoothing that
    takes the edge off MJPEG blocking and the camera's residual grain."""

    def __call__(self, x, ctx):
        ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
        y = ycc[..., :1].copy()
        ycc[..., 1:] = cv2.ximgproc.guidedFilter(y, ycc[..., 1:], 8, 0.02 ** 2)
        smooth = cv2.ximgproc.guidedFilter(y, y, 2, 0.012 ** 2)[..., None]
        ycc[..., :1] = 0.4 * y + 0.6 * smooth
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def smoothstep(t):
    """t*t*(3 - 2t) with t clipped to [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class FaceTone:
    """Face-priority exposure in linear light: a gain that brings the face to a
    skin target, applied fully on the face and partly on the rest (feathered),
    with a shoulder that only compresses what the gain pushed up, so existing
    highlights are left as they are. The gain is smoothed over time."""

    def __init__(self, target=0.47, max_gain=2.0, min_gain=1 / 1.5, global_share=0.3, ema=0.85, fade=None):
        self.target_lin = float(to_lin(np.float32(target)))
        self.max_gain, self.min_gain, self.global_share, self.ema = max_gain, min_gain, global_share, ema
        self.fade = fade  # (s0, s1): the largest gain fades out as ctx["scene_p95"] falls from s1 to s0; None: never
        self.log_gain = None
        self.slot_gain = [None] * FACE_SLOTS  # the tracker slots' EMA'd log gains (`_slots`)

    def _fade(self, ctx):
        """(fade, the largest gain after it)."""
        fade, max_gain = 1.0, self.max_gain
        if self.fade is not None:
            # a very dark scene: the lift (and the toe after it) would only glow around the head; no lift at fade 0
            if ctx.get("scene_p95") is not None:
                fade = smoothstep((ctx["scene_p95"] - self.fade[0]) / (self.fade[1] - self.fade[0]))
            max_gain = math.exp(math.log(self.max_gain) * fade)
        return fade, max_gain

    @staticmethod
    def _mask(face):
        """The face's lit ellipse, feathered and normalized to a max of 1, at full resolution."""
        fx, fy, fw, fh = face
        s = 8  # mask at 1/8 resolution
        m = np.zeros((H // s, W // s), np.float32)
        cv2.ellipse(m, ((fx + fw // 2) // s, (fy + fh // 2) // s), (int(fw * 0.9) // s, int(fh * 0.9) // s),
                    0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), fw * 0.35 / s)
        return cv2.resize(m / max(float(m.max()), 1e-6), (W, H))

    @staticmethod
    def _shoulder(lin, gain):
        l_in = lin @ LUMA
        l_out = l_in * gain
        knee = 0.55
        sh = np.where(l_out > knee, knee + (1 - knee) * (1 - np.exp(-(l_out - knee) / (1 - knee))), l_out)
        l_fin = np.maximum(np.minimum(l_out, sh), np.minimum(l_in, l_out))
        return to_srgb(lin * (l_fin / np.maximum(l_in, 1e-5))[..., None])

    def __call__(self, x, ctx):
        if "slots" in ctx:
            return self._slots(x, ctx)
        taps = ctx.get("taps")
        lin = to_lin(x)
        face = ctx.get("face")
        if taps is not None:
            taps["face_log_gain_before"] = taps["face_log_gain_after"] = self.log_gain
        fade, max_gain = self._fade(ctx)
        if taps is not None:
            taps["face_fade"] = fade
        if face is None:
            return x
        fx, fy, fw, fh = face
        core = lin[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5] @ LUMA
        med = float(np.median(core))
        g = np.log(np.clip(self.target_lin / max(med, 1e-4), self.min_gain, max_gain))
        self.log_gain = g if self.log_gain is None else self.ema * self.log_gain + (1 - self.ema) * g
        if taps is not None:
            taps["face_core_median"] = med
            taps["face_log_gain_after"] = self.log_gain
            taps["face_max_gain_eff"] = max_gain
        gain = np.exp(self.log_gain * (self.global_share + (1 - self.global_share) * self._mask(face)))
        return self._shoulder(lin, gain)

    def _slots(self, x, ctx):
        """Every tracked face gets its own gain: ctx["slots"] is the tracker's FACE_SLOTS entries (None, or an object
        with box, ramp and birth: `Slot`) and ctx["primary"] the AE primary's index. Per slot, as the single face above:
        the core median of the face (each frame, but not while it fades: ramp < 1), the gain target with the cap faded
        before the EMA, the EMA (a slot born "first" starts as the single face does, one born "later" from 0, a free
        slot's gain is dropped); the gain applied is the EMA times the ramp. The image gain is exp(max over faces of
        gain_i * mask_i) with each face's own normalized mask, so a lone face is the single face's expression, and
        the shoulder follows once. The scalar taps are the primary's, the `mf_*` taps hold all slots (None: free, or no
        measurement)."""
        taps = ctx.get("taps")
        lin = to_lin(x)
        slots, primary = ctx["slots"], ctx.get("primary")
        before = list(self.slot_gain)
        fade, max_gain = self._fade(ctx)
        meds = [None] * FACE_SLOTS
        for i, s in enumerate(slots):
            if s is None:
                self.slot_gain[i] = None
                continue
            if s.birth is not None:
                self.slot_gain[i] = None if s.birth == "first" else 0.0
            if s.ramp < 1.0:
                continue
            fx, fy, fw, fh = s.box
            core = lin[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5] @ LUMA
            meds[i] = float(np.median(core))
            g = np.log(np.clip(self.target_lin / max(meds[i], 1e-4), self.min_gain, max_gain))
            lg = self.slot_gain[i]
            self.slot_gain[i] = g if lg is None else self.ema * lg + (1 - self.ema) * g
        if taps is not None:
            at = lambda v: None if primary is None else v[primary]  # noqa: E731
            taps["face_fade"], taps["face_max_gain_eff"] = fade, max_gain
            taps["face_log_gain_before"], taps["face_log_gain_after"] = at(before), at(self.slot_gain)
            if primary is not None:
                taps["face_core_median"] = meds[primary]
            taps.update(mf_median=meds, mf_lg_before=before, mf_lg_after=list(self.slot_gain))
        self.log_gain = None if primary is None else self.slot_gain[primary]
        acc = None
        for s, lg in zip(slots, self.slot_gain):
            if s is None or lg is None:
                continue
            lg = lg * s.ramp if s.ramp < 1.0 else lg
            t = lg * (self.global_share + (1 - self.global_share) * self._mask(s.box))
            acc = t if acc is None else np.maximum(acc, t)
        if acc is None:
            return x
        return self._shoulder(lin, np.exp(acc))


# The look: the user's live tunables, one step -2..2 each (0 = the tuned default). The engine's look.rs mirrors this
# table; `MafTone`, `AdaptiveSharpen`, `AdaptiveDenoise` and `Background` take a `look` dict ({"room": -2, "face": 1,
# "background": "blur", ...}, missing = the default).
LOOK = {
    "room": (0.45, 0.55, 0.669, 0.80, 1.0),  # highlight anchor target: linear-luma p95, darken only (1.0 = off)
    "face": (0.40, 0.425, 0.45, 0.50, 0.55),  # FaceTone target, sRGB
    "color": (1.0, 1.1, 1.2, 1.3, 1.4),  # saturation
    "sharpness": (0.0, 0.3, 0.6, 0.8, 1.0),  # unsharp amount
    "warmth": (-0.07, -0.035, 0.0, 0.035, 0.07),  # white-balance tilt t: linear gains (1 + t, 1, 1 - t), see look_params
    # noise reduction, (a_max, k, b) per step, see denoise_params; the shipped step is the middle one
    "denoise": ((0.70, 2.0, 0.25), (0.78, 2.5, 0.35), (0.85, 3.0, 0.45), (0.90, 3.5, 0.55), (0.93, 4.0, 0.60)),
    "blur": (6.0, 9.0, 13.0, 19.0, 28.0),  # background blur (Light .. Strong): Gaussian sigma in 1080p pixels, background.py
    # the background's edge (Tighter .. Softer), (eps, r, lo, hi): the guided filter's eps and box radius (at 1/4
    # resolution), and the composite's choke clamp((alpha - lo) / (hi - lo), 0, 1); step 0 = today's (no remap). background.py
    "edge": ((1e-3, 2, 0.40, 0.90), (1e-3, 2, 0.25, 0.85), (1e-3, 2, 0.0, 1.0), (4e-3, 3, 0.0, 1.0), (1.6e-2, 4, 0.0, 1.0)),
}
# The look's keys that are not steps: a choice (the first is the default) or a path ("" by default). `background`: Off
# (the chain unchanged), Blur, Image (`background_image`, a .cvbg; missing or invalid falls back to the blur at the
# `blur` step); `segmentation`: the person mask at 30 Hz ("full") or 15 Hz ("light"); `segmentation_timing`: the mask
# of the previous frame, warped to this one ("previous"), or the frame waits for its own ("current"): background.TIMING.
LOOK_CHOICES = {"background": ("off", "blur", "image"), "segmentation": ("full", "light"),
                "segmentation_timing": ("previous", "current")}
LOOK_PATHS = ("background_image",)
ANCHOR_FLOOR = 0.4  # the anchor never darkens by more than this factor (cannot bind at the default target)
FACE_FADE_P95 = (0.15, 0.40)  # MafTone's face lift fades out as the pre-chain's scene p95 (sRGB luma) falls through this range
FLOW_GATE_K = 3.0  # AdaptiveDenoise keeps a flow vector only where the motion explains the patch better than chance by this many sigma
FLOW_GATE_SCALE = 0.7  # the noise sigma of the 480x270 luma over the NLF (the camera's, at 1080p), measured on the dark take


def look_value(look, key):
    """LOOK[key] at the step `look` holds for it (0 when absent); the value itself for a LOOK_CHOICES key (default: the
    first choice) or a LOOK_PATHS key (default ""). Unknown keys, non-integer or out-of-range steps, unknown choices and
    non-string paths are errors, like the engine's look.toml."""
    look = look or {}
    known = set(LOOK) | set(LOOK_CHOICES) | set(LOOK_PATHS)
    if not set(look) <= known:
        raise ValueError(f"unknown look keys {sorted(set(look) - known)}")
    if key in LOOK_CHOICES:
        value = look.get(key, LOOK_CHOICES[key][0])
        if not isinstance(value, str) or value not in LOOK_CHOICES[key]:
            raise ValueError(f"look {key} = {value!r}: expected one of {', '.join(LOOK_CHOICES[key])}")
        return value
    if key in LOOK_PATHS:
        value = look.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"look {key} = {value!r}: expected a path string")
        return value
    step = look.get(key, 0)
    if isinstance(step, bool) or not isinstance(step, int) or not -2 <= step <= 2:
        raise ValueError(f"look {key} = {step!r}: expected an integer from -2 to 2")
    return LOOK[key][step + 2]


def look_params(look=None):
    """The resolved parameters of a look (what the engine hands cv-post). The face's largest gain follows the room
    target, so a darker room does not dim the face: min(4, 2 * max(1, 0.669 / room) * lin(face) / lin(0.45)).
    `warmth_gains`: the linear (r, g, b) gains (1 + t, 1, 1 - t) normalised by LUMA . (r, g, b), so a neutral grey
    keeps its luma; exactly (1, 1, 1) at step 0, where MafTone skips the stage."""
    room, face, tilt = look_value(look, "room"), look_value(look, "face"), look_value(look, "warmth")
    lin = lambda v: float(to_lin(np.float32(v)))  # noqa: E731
    max_gain = min(4.0, 2.0 * max(1.0, LOOK["room"][2] / room) * lin(face) / lin(LOOK["face"][2]))
    gains = [1.0, 1.0, 1.0]
    if tilt != 0.0:
        r, b = 1 + tilt, 1 - tilt
        norm = float(LUMA[0]) * r + float(LUMA[1]) + float(LUMA[2]) * b
        gains = [r / norm, 1 / norm, b / norm]
    return dict(anchor_target=room, anchor_floor=ANCHOR_FLOOR, face_target=face, face_max_gain=max_gain,
                saturation=look_value(look, "color"), sharpen_amount=look_value(look, "sharpness"), warmth_gains=gains)


def denoise_params(look=None):
    """The pre-chain's resolved parameters of a look (what the engine hands cv-pre), `AdaptiveDenoise`'s: the MCTF
    history cap `a_max` (w = a_max exp(-(d / (4 scale))^2)), the luma self-guided filter's eps factor `eps_k` (eps =
    (eps_k sigma)^2) and its blend base `blend` (beta = min(1, blend + 0.4 (1 - w / a_max))). The chroma guided filter
    ((6 sigma)^2) and the noise-level and rejection-scale updates do not depend on the look (the rejection statistic
    reads the history, which does)."""
    a_max, eps_k, blend = look_value(look, "denoise")
    return dict(a_max=a_max, eps_k=eps_k, blend=blend)


class MafTone:
    """Darken highlights in linear light, lift the face, warm or cool the white balance (linear light, after the
    face lift), then restore chroma. `look` sets the anchor target (room), the face target and its largest gain
    (face), the saturation (color) and the white balance (warmth)."""

    def __init__(self, look=None):
        p = look_params(look)
        self.target, self.sat = p["anchor_target"], p["saturation"]
        self.k = None
        self.warm = None if p["warmth_gains"] == [1.0, 1.0, 1.0] else np.array(p["warmth_gains"], np.float32)
        self.face = FaceTone(target=p["face_target"], max_gain=p["face_max_gain"], min_gain=1.0, global_share=0.0,
                             fade=FACE_FADE_P95)

    def __call__(self, x, ctx):
        lin = to_lin(x)
        p95 = float(np.percentile(lin[::8, ::8] @ LUMA, 95))
        k = float(np.clip(self.target / max(p95, 1e-4), ANCHOR_FLOOR, 1.0))
        taps = ctx.get("taps")
        if taps is not None:
            taps.update(anchor_p95=p95, anchor_k_raw=k, anchor_k_before=self.k)
        self.k = k if self.k is None else 0.9 * self.k + 0.1 * k
        if taps is not None:
            taps["anchor_k_after"] = self.k
        x = self.face(to_srgb(lin * self.k), ctx)
        if self.warm is not None:
            x = to_srgb(to_lin(x) * self.warm)
        ycc = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2YCrCb)
        ycc[..., 1:] = 0.5 + (ycc[..., 1:] - 0.5) * self.sat
        return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)


class Sharpen:
    """Unsharp mask on luma after denoising, with a soft threshold so leftover
    noise is not amplified."""

    def __init__(self, amount=0.7, sigma=1.2, thresh=0.006):
        self.amount, self.sigma, self.thresh = amount, sigma, thresh

    def __call__(self, x, ctx):
        ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
        y = ycc[..., 0]
        detail = y - cv2.GaussianBlur(y, (0, 0), self.sigma)
        k = np.clip((np.abs(detail) - self.thresh) / self.thresh, 0, 1)
        ycc[..., 0] = y + self.amount * detail * k
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)

class ToneRestore:
    """Undo the deliberately flat capture (contrast 22, saturation 54) in float:
    temporally smoothed black point, edge-aware local contrast ("clarity",
    guided-filter base so window edges don't halo) and a saturation lift."""

    def __init__(self, black=0.015, clarity=0.35, sat=1.15, ema=0.9):
        self.black, self.clarity, self.sat, self.ema = black, clarity, sat, ema
        self.bp = None

    def __call__(self, x, ctx):
        ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
        y = ycc[..., 0]
        bp = float(np.percentile(y[::8, ::8], 0.5))
        self.bp = bp if self.bp is None else self.ema * self.bp + (1 - self.ema) * bp
        y = np.clip((y - self.bp) / (1 - self.bp) * (1 - self.black) + self.black, 0, 1)
        small = cv2.resize(y, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        base = cv2.resize(cv2.ximgproc.guidedFilter(small, small, 24, 0.04 ** 2), (W, H))
        mid = 4 * y * (1 - y)  # leave shadows and highlights alone
        ycc[..., 0] = y + self.clarity * mid * (y - base)
        ycc[..., 1:] = 0.5 + (ycc[..., 1:] - 0.5) * self.sat
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


# --- generalizable pre-chain for SVDLUT: no per-scene constants --------------
def deblock_luma(y, t):
    """In-place H.264-style weak filter across the 8x8 MJPEG luma grid: where the
    step across a block edge is below t and both sides are flat, spread it over
    four pixels. Steps on real edges or textured sides are left alone."""
    for a in (y, y.T):  # vertical block edges, then horizontal (y.T is a writable view)
        n = a.shape[1] // 8 - 1
        sl = [np.s_[:, o:o + 8 * n:8] for o in (6, 7, 8, 9)]  # p1, p0 | q0, q1 at x = 8k
        p1, p0, q0, q1 = (a[s].copy() for s in sl)
        d = q0 - p0
        m = ((np.abs(d) < t) & (np.abs(p1 - p0) < t / 2) & (np.abs(q1 - q0) < t / 2)) * d
        a[sl[0]] = p1 + m / 8
        a[sl[1]] = p0 + 3 * m / 8
        a[sl[2]] = q0 - 3 * m / 8
        a[sl[3]] = q1 - m / 8


class AdaptiveDenoise:
    """Noise-adaptive denoise front-end for SVDLUT. No per-scene constants: every
    threshold is a multiple of a statistic measured from the stream itself, so
    one setting covers a sunny room and lights-off.

    1. MJPEG deblock where the block-edge step is below ~3 sigma (noise level
       function, NLF: temporal noise sigma per luma band, from flat pixels of the
       current vs motion-compensated previous *input* frame).
    2. Motion-compensated recursive temporal filter. The rejection statistic is
       the blurred |warped previous output - current| difference; its scale is
       calibrated on itself (per-band median over flat pixels, the static mode),
       so JPEG requantisation and warp mismatch don't read as motion. The scale
       is clamped to [0.8, 2] sigma so a panning frame can't make it lax.
    3. Guided-filter spatial clean, eps from the NLF: chroma everywhere (4:2:2
       blotches), luma more where the temporal filter had to reject history."""

    BINS = (np.arange(8, dtype=np.float32) + 0.5) / 8

    def __init__(self, a_max=None, c=4.0, ema=0.9, look=None):
        p = denoise_params(look)
        self.a_max = p["a_max"] if a_max is None else a_max
        self.eps_k, self.blend, self.c, self.ema = p["eps_k"], p["blend"], c, ema
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.gate_grid = np.meshgrid(np.arange(W // 4, dtype=np.float32), np.arange(H // 4, dtype=np.float32))
        self.flow_keep = None
        self.grid = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        self.nlf = np.full(8, 0.006, np.float32)   # sigma of one frame, per luma band
        self.rej = np.full(8, 0.006, np.float32)   # static-mode scale of the rejection statistic
        self.seen = np.zeros(8, np.int32)
        self.prev_out = self.prev_y = self.prev_y8 = None

    def _warp(self, img, flow):
        return cv2.remap(img, self.grid[0] + flow[..., 0], self.grid[1] + flow[..., 1],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _flow(self, y8, prev_y8):
        """The optical flow the MCTF warps with (960x540 pixel units, current -> previous): DIS-medium, each vector kept
        only where it explains the frame clearly better than chance. DIS follows the camera's blotchy noise on still
        areas (0.30 px median on a static wall, in the dark) and the MCTF would drag the grain along it. At 480x270
        (c, p: the 2x2 means of y8 and prev_y8 in DN; f: the flow there, in that level's pixels; pw: p remapped by f):
        z = (SSD8x8(c - p) - SSD8x8(c - pw)) / (0.177 * 2 sigma^2), kept where z > FLOW_GATE_K. 0.177 = sqrt(2/64) is the
        std of the mean of 64 squared differences of variance 2 sigma^2; sigma (DN) = FLOW_GATE_SCALE x the NLF at the
        patch's level, the NLF before this frame's calibration. Sets `flow_keep`, the kept mask (480x270)."""
        raw = self.dis.calc(y8, prev_y8, None)
        h, w = y8.shape
        c, p = (a.astype(np.float32).reshape(h // 2, 2, w // 2, 2).mean((1, 3)) for a in (y8, prev_y8))
        f = cv2.resize(raw, (W // 4, H // 4), interpolation=cv2.INTER_AREA) * 0.5
        pw = cv2.remap(p, self.gate_grid[0] + f[..., 0], self.gate_grid[1] + f[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        box = lambda a: cv2.boxFilter(a, -1, (8, 8), normalize=True, borderType=cv2.BORDER_REPLICATE)  # noqa: E731
        ssd0, ssdf = box((c - p) ** 2), box((c - pw) ** 2)
        sig = np.interp(box(c) / 255, self.BINS, self.nlf * 255 * FLOW_GATE_SCALE).astype(np.float32)
        self.flow_keep = (ssd0 - ssdf) / (0.177 * 2 * sig ** 2) > FLOW_GATE_K
        return raw * cv2.resize(self.flow_keep.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)[..., None]

    def _calibrate(self, y, dy_in, d_rej, taps=None):
        """Per-band robust update of the NLF (from the input difference) and of the
        rejection scale (from the statistic itself), on flat pixels only."""
        ys, di, dr = y[::2, ::2], dy_in[::2, ::2], d_rej[::2, ::2]
        blur = cv2.GaussianBlur(ys, (0, 0), 2)
        flat = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1)) < 0.02
        idx = np.minimum((ys * 8).astype(np.int32), 7)
        if taps is not None:  # flat pixels per band, the band's MAD sigma and median(d)
            count, s_tap, dmed_tap = np.zeros(8, np.int32), np.full(8, np.nan), np.full(8, np.nan)
        for b in range(8):
            m = flat & (idx == b)
            n = m.sum()
            if taps is not None:
                count[b] = n
            if n < 2000:
                continue
            sel = di[m]
            s = max(1.4826 * float(np.median(np.abs(sel - np.median(sel)))) / np.sqrt(2), 0.0015)
            k = max(1 - self.ema, 1 / (self.seen[b] + 1))  # running mean first, then EMA
            self.nlf[b] += k * (s - self.nlf[b])
            dmed = np.median(dr[m])
            r = float(np.clip(dmed, 0.8 * self.nlf[b], 2 * self.nlf[b]))
            self.rej[b] += k * (r - self.rej[b])
            self.seen[b] += 1
            if taps is not None:
                s_tap[b], dmed_tap[b] = s, dmed
        ok = self.seen > 0  # bands never observed: interpolate from their neighbours
        if ok.any() and not ok.all():
            for arr in (self.nlf, self.rej):
                arr[~ok] = np.interp(self.BINS[~ok], self.BINS[ok], arr[ok])
        if taps is not None:
            taps.update(pre_band_count=count, pre_band_s=s_tap, pre_band_dmed=dmed_tap)

    def _tap_state(self, taps, when):
        taps.update({f"pre_nlf_{when}": self.nlf.copy(), f"pre_rej_{when}": self.rej.copy(),
                     f"pre_seen_{when}": self.seen.copy()})

    def __call__(self, x, ctx):
        taps = ctx.get("taps")
        if taps is not None:
            self._tap_state(taps, "before")
        ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
        y = ycc[..., 0]
        s_med = float(np.median(np.interp(y[::16, ::16], self.BINS, self.nlf)))
        t_deblock = max(3 * s_med, 0.01)
        deblock_luma(y, t_deblock)
        ctx["scene_p95"] = float(np.percentile(y[::8, ::8], 95))  # the scene's brightness, for the face lift (MafTone)
        x = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        y8 = cv2.resize((y * 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        if taps is not None:
            taps.update(pre_sigma_deblock=s_med, pre_deblock_t=t_deblock, pre_x=x, pre_y=y, pre_y8=y8)
        if self.prev_out is None:
            self.prev_out, self.prev_y, self.prev_y8 = x, y.copy(), y8
            ctx["sigma"] = s_med
            if taps is not None:
                taps["pre_sigma"] = s_med
                self._tap_state(taps, "after")
            ctx["pre"], ctx["flow"] = x, None  # for Background: the pre-chain output, no flow on the first frame
            return x
        if taps is not None:
            taps.update(pre_prev_out=self.prev_out, pre_prev_y=self.prev_y, pre_prev_y8=self.prev_y8)
        gated = self._flow(y8, self.prev_y8)  # 960x540, in its own pixels: Background warps the mask with it
        ctx["flow"] = gated
        flow = cv2.resize(gated, (W, H)) * 2  # current -> previous
        warped = self._warp(self.prev_out, flow)
        d = cv2.GaussianBlur(np.abs(warped @ LUMA - y), (7, 7), 0)
        warped_y = self._warp(self.prev_y, flow)
        self._calibrate(y, y - warped_y, d, taps)
        scale = np.interp(y, self.BINS, self.rej).astype(np.float32)
        w = self.a_max * np.exp(-((d / (self.c * scale)) ** 2))
        out = x + w[..., None] * (warped - x)
        self.prev_out, self.prev_y, self.prev_y8 = out, y.copy(), y8

        s_med = float(np.median(np.interp(y[::16, ::16], self.BINS, self.nlf)))
        ctx["sigma"] = s_med  # camera noise level, for later stages
        if taps is not None:
            taps.update(pre_flow=flow, pre_flow_keep=float(self.flow_keep.mean()), pre_warped=warped,
                        pre_warped_y=warped_y, pre_d=d, pre_w=w, pre_mctf=out,
                        pre_sigma=s_med)
            self._tap_state(taps, "after")
        o = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
        yo = o[..., :1].copy()
        o[..., 1:] = cv2.ximgproc.guidedFilter(yo, o[..., 1:], 8, (6 * s_med) ** 2)
        smooth = cv2.ximgproc.guidedFilter(yo, yo, 2, (self.eps_k * s_med) ** 2)[..., None]
        beta = np.minimum(self.blend + 0.4 * (1 - w / self.a_max), 1)
        o[..., :1] = yo + beta[..., None] * (smooth - yo)
        pre = cv2.cvtColor(o, cv2.COLOR_YCrCb2RGB)
        ctx["pre"] = pre
        return pre

class Unflatten:
    """Pre-SVDLUT: SVDLUT was trained on camera-default renderings, not on a
    deliberately flat capture. Remove the lifted black point (per-frame 0.5th
    percentile, smoothed, capped) and restore the saturation the flat setting
    took off (64 -> 54). White is left where it is: the headroom the flat
    capture bought for the window is SVDLUT's to use."""

    def __init__(self, sat=64 / 54, cap=0.15, ema=0.9):
        self.sat, self.cap, self.ema, self.bp = sat, cap, ema, None

    def __call__(self, x, ctx):
        bp = min(float(np.percentile(x[::8, ::8] @ LUMA, 0.5)), self.cap)
        self.bp = bp if self.bp is None else self.ema * self.bp + (1 - self.ema) * bp
        ycc = cv2.cvtColor(np.clip((x - self.bp) / (1 - self.bp), 0, 1), cv2.COLOR_RGB2YCrCb)
        ycc[..., 1:] = 0.5 + (ycc[..., 1:] - 0.5) * self.sat
        return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)



class ShadowToe:
    """Post-SVDLUT: SVDLUT re-exposes the face by itself (measured: face output
    100-113 for input gains 0.5-3x), but it keeps the flat capture's lifted
    blacks. Pull the measured black point (0.5th percentile, smoothed) down to
    `black` with a toe on luma that is identity above `pivot`, so the face and
    midtones don't move: f(y) = y - b_eff * (1 - y/pivot)^2 below the pivot.
    RGB is scaled by f(y)/y, which keeps hue; a per-channel toe pulls the
    lowest channel down hardest and turns skin orange."""

    def __init__(self, black=0.03, pivot=0.4, ema=0.9):
        self.black, self.pivot, self.ema, self.bp = black, pivot, ema, None

    def __call__(self, x, ctx):
        taps = ctx.get("taps")
        y = x @ LUMA
        bp = float(np.percentile(y[::8, ::8], 0.5))
        if taps is not None:
            taps["toe_bp_before"] = self.bp
        self.bp = bp if self.bp is None else self.ema * self.bp + (1 - self.ema) * bp
        b = min(self.bp, 0.6 * self.pivot)
        if taps is not None:
            taps.update(toe_pct=bp, toe_bp_after=self.bp, toe_b=b, toe_active=b > self.black)
        return self.apply(x, b)

    def apply(self, x, b):
        """The toe at black point b (the EMA'd one, capped): identity when b <= black."""
        if b <= self.black:
            return x
        y = x @ LUMA
        b_eff = (b - self.black) / (1 - b / self.pivot) ** 2
        f = np.maximum(y - b_eff * np.maximum(1 - y / self.pivot, 0) ** 2, 0)
        return np.clip(x * (f / np.maximum(y, 1e-4))[..., None], 0, 1)


class AdaptiveSharpen:
    """Unsharp mask on luma whose noise floor is a multiple of the camera noise
    level measured by AdaptiveDenoise (ctx["sigma"]); without it, of an
    Immerkaer estimate on its own input. Edges sharpen, leftover grain does not."""

    K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)

    def __init__(self, amount=None, sigma=1.2, k=1.5, look=None):
        self.amount = look_value(look, "sharpness") if amount is None else amount
        self.sigma, self.k = sigma, k

    def __call__(self, x, ctx):
        ctx["post_in"] = x  # the final pass's image: Background's guide and blur source
        ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
        y = ycc[..., 0]
        noise = ctx.get("sigma")
        if noise is None:
            noise = 1.3 * float(np.sqrt(np.pi / 2) * np.mean(np.abs(cv2.filter2D(y, -1, self.K))) / 6)
        thr = max(self.k * noise, 1e-3)
        if ctx.get("taps") is not None:
            ctx["taps"].update(sharp_noise=noise, sharp_thr=thr)
        detail = y - cv2.GaussianBlur(y, (0, 0), self.sigma)
        ycc[..., 0] = y + self.amount * detail * np.clip((np.abs(detail) - thr) / thr, 0, 1)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


class Background:
    """The background (look `background` "blur" or "image"), after AdaptiveSharpen: the final output pass composites
    the sharpened image over the blurred one or the picture. bench/background.py holds the algorithm and its GPU spec;
    this drives it per frame. The network runs on the pre-chain output (ctx["pre"]) of every frame (`segmentation`
    "full", 30 Hz) or of the face-detection frames ("light", 15 Hz: frames 0, 2, 4, ...); its mask reaches the stage
    as `background.TIMING[segmentation_timing]` says, warped by the pre-chain's gated flow (ctx["flow"]).
    AdaptiveSharpen's input (ctx["post_in"]) is the guide and the blur source. No mask (before the first one arrives):
    the whole frame is background. A missing or invalid image falls back to the blur at the `blur` step (logged once).
    `oracle`: the network (default: the integer oracle, `background.Oracle`). The startup delay and an outage:
    background.simulate."""

    def __init__(self, look=None, oracle=None):
        import background as bg
        mode = look_value(look, "background")
        assert mode != "off", "Off has no background stage"
        self.bg, self.oracle = bg, oracle
        self.sigma, self.rate = look_value(look, "blur"), look_value(look, "segmentation")
        self.edge = look_value(look, "edge")
        self.image = None
        if mode == "image":
            try:
                self.image = bg.read_cvbg(look_value(look, "background_image")).astype(np.float32) / np.float32(255)
            except (OSError, bg.CvbgError) as e:
                print(f"background image unusable ({e}); using the blur", file=sys.stderr)
        self.feed, self.i = bg.Feed(self.rate, **bg.TIMING[look_value(look, "segmentation_timing")]), 0

    def __call__(self, x, ctx):
        i, bg = self.i, self.bg
        self.i += 1
        mask = None
        if self.feed.due(i):
            if self.oracle is None:
                self.oracle = bg.Oracle()
            mask = self.oracle(bg.seg_input(ctx["pre"]))
        flow = ctx["flow"]
        z = self.feed.step(i, mask, None if flow is None else bg.flow_at_mask(flow))
        guide = ctx["post_in"]
        eps, r, lo, hi = self.edge
        raw = bg.matte(z, guide, eps, r)  # the blur's weights; the edge's remap is the composite's alone
        back = self.image if self.image is not None else bg.blur_background(guide, raw, self.sigma)
        return bg.composite(x, bg.remap(raw, lo, hi), back)


class Model:
    """A pretrained enhancer from enhance_lut.py / enhance_pix.py. ema smooths the
    predicted parameters of LUT/grid models across frames."""

    def __init__(self, name, ema=0.8):
        import torch
        self.torch = torch
        mod = "enhance_lut" if name.startswith(("lut3d", "svdlut")) else "enhance_pix"
        self.e = importlib.import_module(mod).ENHANCERS[name]()
        self.ema = ema

    def __call__(self, x, ctx):
        taps = ctx.get("taps")
        t = self.torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        with self.torch.inference_mode():
            if taps is not None and hasattr(self.e, "backbone"):  # SVDLUT: the tensor the backbone sees
                an = importlib.import_module("enhance_lut")._analysis(t, self.e.size, self.e.antialias)
                taps["svdlut_an224"] = an[0].permute(1, 2, 0).numpy()
            y = self.e(t, ema=self.ema)
        return y[0].numpy().transpose(1, 2, 0)


def SVDLUT_SHIPPED():
    """SVDLUT PPR10K with the shipped retoucher (`enhance_lut.SVDLUT_SHIPPED`)."""
    return Model(importlib.import_module("enhance_lut").SVDLUT_SHIPPED)


# post-SVDLUT fix-ups, identical for every pre-chain: lift-only face exposure,
# hue-preserving shadow toe (no-op when blacks are already dark), noise-floored sharpen
POST = (lambda: FaceTone(target=0.45, max_gain=1.5, min_gain=1.0), ShadowToe, AdaptiveSharpen)


SHIPPED_CHAIN = "14_maf"


CHAINS = {  # name -> (camera configuration clip, stage factories, caption)
    "0_stock": ("stock", [], "camera defaults"),
    "1_cam_tuned": ("tuned", [], "sharp 0, 30 fps lock, face ROI"),
    "2_cam_flat": ("tuned_flat", [], "tuned + contrast 22, sat 54"),
    "2b_cam_slow": ("slow_flat", [], "flat, dynamic fps on (camera's long exposure)"),
    "3_classical": ("tuned_flat", [TemporalDenoise, SpatialClean, ToneRestore, FaceTone, Sharpen],
                    "MCTF + clean + tone restore + face tone + sharpen"),
    "4_lut3d": ("tuned_flat", [TemporalDenoise, SpatialClean, lambda: Model("lut3d_fivek"), Sharpen],
                "MCTF + clean + 3D-LUT (FiveK) + sharpen"),
    "5_svdlut_portrait": ("tuned_flat", [TemporalDenoise, SpatialClean, lambda: Model("svdlut_ppr10k_a"),
                                         Sharpen], "MCTF + clean + SVDLUT PPR10K + sharpen"),
    "5b_svdlut_b": ("tuned_flat", [TemporalDenoise, SpatialClean, lambda: Model("svdlut_ppr10k_b"),
                                   Sharpen], "5 with retoucher b"),
    "5c_svdlut_c": ("tuned_flat", [TemporalDenoise, SpatialClean, lambda: Model("svdlut_ppr10k_c"),
                                   Sharpen], "5 with retoucher c"),
    "6_svdlut_face": ("tuned_flat", [TemporalDenoise, SpatialClean, lambda: Model("svdlut_ppr10k_a"),
                                     FaceTone, Sharpen], "5 + face tone"),
    "7_lptn": ("tuned_flat", [lambda: Model("lptn_fivek")], "LPTN FiveK, single network"),
    "8_mobileie": ("tuned_flat", [lambda: Model("mobileie_lolv2")], "MobileIE LOLv2, single network"),
    "9_mobileie_v1": ("tuned_flat", [lambda: Model("mobileie_lolv1")], "MobileIE LOLv1, single network"),
    "10_pre": ("tuned_flat", [AdaptiveDenoise], "adaptive denoise alone (SVDLUT's input)"),
    "12_pp_light": ("tuned_flat", [AdaptiveDenoise, SVDLUT_SHIPPED, *POST], "pre A: denoise | SVDLUT c | post"),
    "13_pp_unflat": ("tuned_flat", [AdaptiveDenoise, Unflatten, SVDLUT_SHIPPED, *POST],
                     "pre B: denoise + unflatten | SVDLUT c | post"),
    SHIPPED_CHAIN: ("tuned_flat", [AdaptiveDenoise, SVDLUT_SHIPPED, MafTone, ShadowToe, AdaptiveSharpen],
                    "SVDLUT c | anchor | face-only lift | sat 1.2"),
}


LOOK_STAGES = (AdaptiveDenoise, MafTone, AdaptiveSharpen)  # the stages that take the look


def build_stages(name, look=None):
    """The stages of chain `name`, the look-aware ones (`LOOK_STAGES`) under `look` (None: the default look), and the
    Background stage last when the look turns it on (it needs AdaptiveDenoise and AdaptiveSharpen)."""
    stages = [f(look=look) if f in LOOK_STAGES else f() for f in CHAINS[name][1]]
    if look_value(look, "background") != "off":
        if not {AdaptiveDenoise, AdaptiveSharpen} <= set(CHAINS[name][1]):
            raise ValueError(f"{name}: the background needs AdaptiveDenoise and AdaptiveSharpen")
        stages.append(Background(look))
    return stages


def frame_noise(prev_y, y):
    """Temporal noise/flicker between two consecutive outputs (DN), estimator as in camera_probe."""
    d = np.abs(y - prev_y).ravel()
    d = d[d <= np.percentile(d, 90)]
    return float(d.mean() * np.sqrt(np.pi / 2) / np.sqrt(2))


def run_chain(name, take, start, n, clip_override=None, look=None):
    """clip_override feeds a processing chain from another camera configuration; `look`: the steps its look-aware
    stages run under (see LOOK)."""
    clip, factories, caption = CHAINS[name]
    if clip_override and factories:
        clip = clip_override
    src = take / f"{clip}.mkv"
    if not src.exists():
        raise FileNotFoundError(src)
    frames = read_frames(src, start, n)
    stages = build_stages(name, look)
    tracker = FaceTracker()
    tiles, noise, prev_y, t_cpu = [], [], None, 0.0
    for i, f in enumerate(frames):
        tracker.tick(frame_ns(i))
        if i % FACE_EVERY == 0:
            tracker.observe(faces_of(f))
        tracker.settle()
        face = tracker.face
        x = f.astype(np.float32) / 255
        # one per frame, shared by the stages (denoise publishes sigma); `face` is the primary's box
        ctx = {"face": face, "slots": tracker.slots, "primary": tracker.primary}
        c0 = time.process_time()
        for s in stages:
            x = s(x, ctx)
        t_cpu += time.process_time() - c0
        out = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
        y = out @ LUMA
        if prev_y is not None:
            noise.append(frame_noise(prev_y, y))
        prev_y = y
        tiles.append(cv2.resize(out, TILE, interpolation=cv2.INTER_AREA))
    lum = out @ LUMA
    m = {"caption": caption, "clip": clip, "frames": len(frames),
         "cpu_s_per_frame": round(t_cpu / len(frames), 2),
         "temporal_noise_dn": round(float(np.mean(noise)), 2),
         "clipped_hi_pct": round(float((out.max(axis=2) >= 254).mean() * 100), 2),
         "p1_p50_p99": [round(float(v), 1) for v in np.percentile(lum[::4, ::4], (1, 50, 99))]}
    if face:
        fx, fy, fw, fh = face
        m["face"] = face
        m["face_luma"] = round(float(lum[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5].mean()), 1)
    return out, tiles, m


def label(img, text, sub=""):
    for t, org, scale in ((text, (12, 30), 0.8), (sub, (12, 58), 0.55)):
        if t:
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def grid(imgs, cols):
    h, w = imgs[0].shape[:2]
    rows = -(-len(imgs) // cols)
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take", nargs="?", type=Path)
    ap.add_argument("--frames", type=int, default=45)
    ap.add_argument("--start", type=int, default=5)
    ap.add_argument("--only")
    ap.add_argument("--clip", help="feed processing chains from this configuration (outputs named name@clip)")
    ap.add_argument("--sheet", help="comma list: build pick_* sheets from just these outputs")
    a = ap.parse_args()
    take = a.take or sorted(p for p in CLIPS.iterdir() if p.is_dir() and p.name[0].isdigit())[-1]
    out_dir = SAMPLES / take.name
    out_dir.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(CHAINS)

    for name in names:
        key = f"{name}@{a.clip}" if a.clip and CHAINS[name][1] else name
        try:
            out, tiles, m = run_chain(name, take, a.start, a.frames, a.clip)
        except (ImportError, KeyError, FileNotFoundError) as e:
            print(f"{key}: skipped ({e})", file=sys.stderr)
            continue
        cv2.imwrite(str(out_dir / f"{key}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        np.save(out_dir / f"{key}.tiles.npy", np.stack(tiles))
        (out_dir / f"{key}.json").write_text(json.dumps(m))
        print(f"{key}: {m}", file=sys.stderr)

    # sheets from everything rendered so far for this take (lets --only/--clip fill in chains)
    done = sorted(p.stem for p in out_dir.glob("*.json") if p.stem != "summary")
    prefix = ""
    if a.sheet:
        done, prefix = [n for n in a.sheet.split(",") if n in done], "pick_"
    metas = {n: json.loads((out_dir / f"{n}.json").read_text()) for n in done}
    fulls = {n: cv2.cvtColor(cv2.imread(str(out_dir / f"{n}.png")), cv2.COLOR_BGR2RGB) for n in done}

    def sub(n):
        m = metas[n]
        return f"face {m.get('face_luma', '-')}  noise {m['temporal_noise_dn']}  clip {m['clipped_hi_pct']}%"

    still = grid([label(cv2.resize(fulls[n], TILE, interpolation=cv2.INTER_AREA), n, sub(n)) for n in done], 3)
    cv2.imwrite(str(out_dir / f"{prefix}grid.png"), cv2.cvtColor(still, cv2.COLOR_RGB2BGR))

    crops = []
    for n in done:
        fx, fy, fw, fh = metas[n].get("face") or (W // 2 - 200, H // 2 - 200, 400, 400)
        cx, cy, half = fx + fw // 2, fy + fh // 2, 240
        x0, y0 = int(np.clip(cx - half, 0, W - 2 * half)), int(np.clip(cy - half, 0, H - 2 * half))
        crops.append(label(fulls[n][y0:y0 + 2 * half, x0:x0 + 2 * half].copy(), n, sub(n)))
    cv2.imwrite(str(out_dir / f"{prefix}face.png"), cv2.cvtColor(grid(crops, 3), cv2.COLOR_RGB2BGR))

    seqs = {n: np.load(out_dir / f"{n}.tiles.npy") for n in done}
    nf = min(len(s) for s in seqs.values())
    vid = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-s", f"{TILE[0] * 3}x{TILE[1] * (-(-len(done) // 3))}",
                            "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                            str(out_dir / f"{prefix}grid.mp4")], stdin=subprocess.PIPE)
    for i in range(nf):
        vid.stdin.write(grid([label(seqs[n][i].copy(), n) for n in done], 3).tobytes())
    vid.stdin.close()
    vid.wait()
    (out_dir / f"{prefix}summary.json").write_text(json.dumps(metas, indent=1))
    print(json.dumps(metas, indent=1))
    print(out_dir)


if __name__ == "__main__":
    main()
