#!/usr/bin/env python3
"""SPEC / fp32 oracle for ClearVideo reactions (C0/C2). No camera or NPU access.

    gestures.py run [TAKE.mjpeg | IMAGE_DIR] --limit 300
    gestures.py build [--take gestures.mjpeg] [--block-seconds 2] [--limit 300]
    gestures.py golden SOURCE [--out DIR] [--limit 300]

Source: 1920x1080 sRGB pre output, stored as rgba16f in the engine. Quantize
that half-float lattice first: trunc(255*clip(float32(pre),0,1)+0.5), as
cv-pre/seg_input.comp. RGB HWC throughout. Directory images are independent
still observations (no temporal holds); video runs the shipped AdaptiveDenoise
on EVERY decoded frame, before sampling. Latest YuNet boxes come from decoded
frames at chains.FACE_EVERY, not the denoised image. All timestamps, including
Reaction.t, are integer SOURCE nanoseconds, never wall time.

Sampling ABI: six row-major signed int32 Q16 coefficients map crop EDGE
coordinates to source EDGE coordinates. Quantization is floor(v*65536+0.5),
including negative values. For output (x,y), evaluate at (x+.5,y+.5): integer
X = floor((a*(2*x+1)+b*(2*y+1))/2)+c-32768 (Y likewise).
Floor-divide X by 65536 for the left texel. Q8 fraction = (remainder+128)//256
(can equal 256); four weights are products of the two Q8 axis weights.
Sum u8*weight in uint32, then (sum+32768)//65536. Each out-of-frame TAP is
black (PAD=0), not clamped. Geometry is float64; only the Q16 matrix crosses
the CPU/GPU boundary. Decode coordinates use that SAME quantized matrix.
Palm letterbox: uniform max(width,height)/192 scale, centred, black padding.

Models: opencv_zoo 48b10fa505aeb51fbd127fc60a5c660040e823b7, pinned by setup.sh.
Both take NHWC float32 u8/255. Palm outputs (2016,18) deltas and (2016,1)
logits: sigmoid, threshold .6; stable score-descending plain NMS at IoU > .3,
not weighted NMS; retain at most 2. Anchors: stride 8 (24x24, 2 per cell),
three merged stride-16 layers (12x12, 6 per cell), fixed unit size; centres
(x+.5)/grid, row/column/anchor order. Raw deltas are in 192-pixel units.
Landmark outputs in graph order: 63 crop-pixel xyz, presence probability,
handedness (unused), 63 world xyz (retained but unused). Presence >= .8.
Z scales by source-pixels/crop-pixel; it does not receive XY translation.

ROI conventions: MediaPipe palm_detection_detection_to_roi.pbtxt (2.6 square
long, local shift_y=-.5), hand_landmark_landmarks_to_roi.pbtxt (2.0 square
long, shift_y=-.1), under mediapipe/modules/hand_landmark in
https://github.com/google-ai-edge/mediapipe . Rotation aligns wrist->middle
MCP with crop -Y: theta=atan2(dy,dx)+pi/2 (C2 explicitly uses middle MCP,
not the upstream calculator's weighted proximal-joint direction). Tracked
bounds enclose MediaPipe's 12 proximal landmarks [0,1,2,3,5,6,9,10,13,14,17,18]
in that rotated coordinate system, NOT the fingertips: see
mediapipe/modules/hand_landmark/calculators/hand_landmarks_to_rect_calculator.cc.
Shift uses the unexpanded local
height, before square-long and scale. This single-affine sampler deliberately
replaces OpenCV Zoo's multistage, clipped, integer crop/rotate/resize path.

Tracking: <=2 monotonically numbered tracks. At each source frame, expire when
age since last valid landmark (or creation) >500 ms. Geometrically rejected,
missing, low-presence or nonfinite observations mark the track invalid (stored
presence=0), regardless of its raw presence score. Snapshot all old ROIs;
run palm and old crops independently; only then decode/update. A new palm at
k is first landmarked at k+1. Valid old landmarks keep their id and update ROI.
Associate palms greedily score-first to unmatched tracks: palm-box IoU >=.1
OR centre distance <=.5*max(box side lengths); best IoU, then distance, then
id. A matched valid track retains its landmark ROI; a stale one gets the palm
ROI. Unmatched palms fill empty slots only. A palm match is not presence and
does not extend expiry. Missing/low/nonfinite landmarks invalidate that track
for this sample; stale landmarks NEVER vote. Outage clears all tracks/holds.
Schedule: source-time origin is the first frame (reset on rate change). Palm
search deadlines are origin+n*500000000 ns. Landmark deadlines are
origin+floor(n*1e9/rate) ns, advanced even when no track exists. No tracks:
search on the first frame at/after a search deadline, no work between them.
With tracks: samples at landmark deadlines; a <2-track search runs on the
first such sample at/after a search deadline. At 15 Hz this means samples
0,8,15,23,... of its landmark grid (0,.5333,1,1.5333,... seconds). A stale
track overrides this search throttle: search on each landmark sample until
reacquired/expired, even with two tracks. Search deadlines advance only when
search runs (even if two valid tracks previously suppressed it). Skip missed
deadlines, never burst. A newly acquired palm waits for the NEXT landmark
deadline; no crop is produced in the search frame.
Raw .mjpeg has no timestamps: use the recording's fixed 30 Hz, floor(i*1e9/30).
Other containers use their source PTS. Rate is 5/10/15;
change restarts the schedule and clears holds (not cooldown). Nonmonotonic
source time is rejected. A gap >1.5 sample periods clears pending holds.

Rules (image XY, unmirrored; reflection invariant). Palm size s=|wrist-middle
MCP|, >=8 px. A finger is straight if MCP/PIP/DIP and PIP/DIP/tip cosines
>=.65, tip is >=.12s farther from wrist than PIP, MCP-tip >=.5s. Curled:
not extended AND (tip-wrist <= PIP-wrist+.2s OR MCP-tip <=.95s).
Thumb extended: IP cosine >=.5, tip-MCP >=.45s; its base may bend.
Thumbs up/down require >=3 fingers curled and none extended, thumb tip-IP
vertical displacement >=.1s, tip-MCP >=.4s vertically, and |dx| <=|dy|
(reject sideways/curled thumb). Peace: index and middle straight, ring/pinky
curled, tips separated >=.2s and <=2.2s; thumb position is unrestricted.
No rule for open palm, fist or pointing.
Horns: index and pinky extended, tips >=.25s apart, middle/ring curled.
Only a pair triggers lasers. The thumb may be tucked or extended.
Heart: TWO hands. The outer fingers can follow the arch or tuck in.
The inner outline requires thumb MCP-tip >=.35s and its IP
joint cosine >=.75 (the MCP may bend to form the bottom V); index PIP is
>=.04s above its tip (bent lobe), tip >=.35s above thumb tip; paired index tips
and thumb tips each <=.45*mean(s) apart, wrists >=.6*mean(s) apart and on
opposite outer sides of the joined tips. Thus one-hand hearts cannot vote.
Palm centre = mean(wrist, index/middle/ring/pinky MCP). Single-hand candidates
are excluded iff that centre is inside a latest YuNet [x,y,w,h] face box
(left/top inclusive, right/bottom exclusive). TWO-hand candidates require both
palm centres outside the face boxes, so hands may frame a face. Their midpoint
is the event anchor, not a face-exclusion point. Precedence: heart, two peace,
two up, two down, two horns, then single up/down/peace by lowest track id.
One global hold key=(kind, participating ids): >=500 ms accumulated source
time emits Reaction(kind,x,y,t), then global cooldown for 3 s. Time accrues
only between consecutive valid observations of the same key. One missing,
geometrically invalid, low-presence or face-excluded participating observation
pauses the hold; the interval into AND out of that invalid observation adds
zero time. Two consecutive invalid observations clear it. A valid participating
hand changing gesture (including neutral) clears it immediately; a surviving
single-hand fallback does not replace a paused two-hand hold. For a heart,
each surviving hand must still form a heart lobe. Candidate changes restart
at zero. An invalid nonparticipant never resets another hand's hold. Explicit
valid=False means NPU outage and clears immediately, as do rate changes and
source gaps >1.5 landmark periods. Cooldown observations do not pre-charge.

Calibration/evaluation: alternating 2-second source-time blocks (0,2,4,...
calibration, 1,3,5,... evaluation), CLI-overridable with --block-seconds. The
recorded take has no separate complete second sequence. These disjoint blocks
cover the gesture windows in both sets: i2 measures integer-vs-fp32 fidelity,
NOT model generalisation, so temporal adjacency is intentional and acceptable.
Missing take is allowed: build uses no_gesture only. Each still is run twice
(palm then landmarks) with fresh state, so unrelated images never manufacture
holds. Hidden/checkpoint directories are pruned before image selection; still
split uses SHA256(file bytes) parity, so duplicates cannot cross the split.
Raw arrays and JSON indexes live ONLY in ~/.cache.
"""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

W, H, PAD, Q = 1920, 1080, 0, 65536
PALM_THRESHOLD, PRESENCE_THRESHOLD = .6, .8
HOLD_NS, COOLDOWN_NS, EXPIRY_NS = 500_000_000, 3_000_000_000, 500_000_000
CACHE = Path.home() / '.cache/clearvideo'
MODELS = CACHE / 'models/hands'
HAGRID = CACHE / 'datasets/hagrid'
TAKE = Path.home() / '.local/share/clearvideo/clips/gestures.mjpeg'
PALM_FILE = 'palm_detection_mediapipe_2023feb.onnx'
HAND_FILE = 'handpose_estimation_mediapipe_2023feb.onnx'
PALM_IDS = [0, 5, 9, 13, 17, 1, 2]
ROI_IDS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]


def source_u8(pre):
    """Rgba16f source's RGB quantization, before any sampling."""
    return (np.clip(np.asarray(pre, np.float16).astype(np.float32)[..., :3], 0, 1) * 255 + .5).astype(np.uint8)


def q16(matrix):
    a = np.floor(np.asarray(matrix, np.float64).reshape(2, 3) * Q + .5)
    if not np.isfinite(a).all() or (np.abs(a) > np.iinfo(np.int32).max).any():
        raise ValueError('ROI coefficients outside int32 Q16')
    return a.astype(np.int32)


def letterbox_coeffs(width=W, height=H):
    s = max(width, height) / 192
    return q16([[s, 0, (width - 192 * s) / 2], [0, s, (height - 192 * s) / 2]])


def _sample(src, coeffs, size):
    src = np.asarray(src)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError('source must be RGB HWC uint8')
    a = np.asarray(coeffs)
    if a.shape != (2, 3) or a.dtype != np.int32:
        raise ValueError('coefficients must be (2,3) int32 Q16')
    a = a.astype(np.int64)
    y, x = np.mgrid[:size, :size]
    pos = [(r[0] * (2*x+1) + r[1] * (2*y+1)) // 2 + r[2] - Q//2 for r in a]
    ix, iy = [p // Q for p in pos]
    fx, fy = [((p % Q) + 128) // 256 for p in pos]
    out = np.zeros((size, size, 3), np.int64)
    h, w = src.shape[:2]
    for dx, wx in ((0, 256-fx), (1, fx)):
        for dy, wy in ((0, 256-fy), (1, fy)):
            xx, yy = ix+dx, iy+dy
            valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            taps = src[np.clip(yy, 0, h-1), np.clip(xx, 0, w-1)]
            out += np.where(valid[..., None], taps, PAD) * (wx*wy)[..., None]
    return ((out + 32768) // Q).astype(np.uint8)


def palm_input(src_u8, coeffs):
    return _sample(src_u8, coeffs, 192)


def crop224(src_u8, coeffs):
    return _sample(src_u8, coeffs, 224)


def map_points(xy, coeffs):
    """Continuous edge coordinates; model pixel coordinates use this convention."""
    a = np.asarray(coeffs, np.float64) / Q
    return np.asarray(xy) @ a[:, :2].T + a[:, 2]


@dataclass
class Roi:
    cx: float
    cy: float
    size: float
    theta: float

    def coeffs(self):
        c, s = math.cos(self.theta), math.sin(self.theta)
        r = np.array([[c, -s], [s, c]]) * (self.size / 224)
        return q16(np.column_stack((r, [self.cx, self.cy] - r @ [112, 112])))


def _theta(wrist, middle):
    d = np.asarray(middle)[:2] - np.asarray(wrist)[:2]
    return (math.atan2(d[1], d[0]) + math.pi/2 + math.pi) % (2*math.pi) - math.pi


def _roi(center, width, height, theta, scale, shift):
    c, s = math.cos(theta), math.sin(theta)
    center = np.asarray(center) + np.array([-s, c]) * (shift*height)
    return Roi(float(center[0]), float(center[1]), max(float(width), float(height), 1.)*scale, theta)


def roi_from_palm(palm):
    theta = _theta(palm.keypoints[0], palm.keypoints[2])
    x, y, w, h = palm.box
    return _roi([x+w/2, y+h/2], w, h, theta, 2.6, -.5)


def roi_from_landmarks(points):
    p = np.asarray(points)[:, :2]
    theta = _theta(p[0], p[9])
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    local = p[ROI_IDS] @ rot
    lo, hi = local.min(0), local.max(0)
    return _roi((lo+hi)/2 @ rot.T, *(hi-lo), theta, 2., -.1)


def anchors():
    return np.asarray([((x+.5)/n, (y+.5)/n) for n, repeats in ((24, 2), (12, 6))
                       for y in range(n) for x in range(n) for _ in range(repeats)], np.float32)


ANCHORS = anchors()


def bounds(points):
    p = np.asarray(points)[:, :2]
    lo, hi = p.min(0), p.max(0)
    return np.r_[lo, hi-lo]


def intersection(a, b):
    return float(np.maximum(0, np.minimum(np.asarray(a)[:2]+a[2:], np.asarray(b)[:2]+b[2:]) -
                            np.maximum(np.asarray(a)[:2], np.asarray(b)[:2])).prod())


def iou(a, b):
    v = intersection(a, b)
    return v / max(float(a[2]*a[3] + b[2]*b[3] - v), 1e-12)


@dataclass
class Palm:
    box: np.ndarray
    keypoints: np.ndarray
    score: float


def decode_palms(boxes, logits, coeffs, threshold=PALM_THRESHOLD):
    b = np.asarray(boxes).reshape(2016, 18).astype(np.float64)
    scores = 1 / (1 + np.exp(-np.clip(np.asarray(logits, np.float64).reshape(2016), -100, 100)))
    order = np.argsort(-scores, kind='stable')
    found = []
    for i in order:
        if scores[i] < threshold:
            break
        if not np.isfinite(b[i]).all() or (b[i, 2:4] <= 0).any():
            continue
        center = ANCHORS[i].astype(np.float64)*192 + b[i, :2]
        corners = map_points([center-b[i, 2:4]/2, center+b[i, 2:4]/2], coeffs)
        box = np.r_[corners[0], corners[1]-corners[0]]
        if any(iou(box, p.box) > .3 for p in found):
            continue
        pts = map_points(b[i, 4:].reshape(7, 2)+ANCHORS[i]*192, coeffs)
        found.append(Palm(box, pts, float(scores[i])))
        if len(found) == 2:
            break
    return found


@dataclass
class Hand:
    points: np.ndarray
    presence: float

    @property
    def valid(self):
        return self.presence >= PRESENCE_THRESHOLD and np.isfinite(self.points).all() and palm_size(self.points) >= 8


def decode_landmarks(raw, presence, coeffs):
    p = np.asarray(raw, np.float64).reshape(21, 3).copy()
    p[:, :2] = map_points(p[:, :2], coeffs)
    p[:, 2] *= np.linalg.norm(np.asarray(coeffs, np.float64)[:, 0]) / Q
    return Hand(p, float(np.asarray(presence).reshape(-1)[0]))


def palm_size(p):
    return float(np.linalg.norm(p[9, :2]-p[0, :2]))


def _cos(a, b):
    return float(a @ b / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-12))


def _straight(p, ids, cosine):
    a, b, c, d = p[ids, :2]
    return _cos(b-a, c-b) >= cosine and _cos(c-b, d-c) >= cosine


def finger_states(p):
    s = palm_size(p)
    extended, curled = [], []
    for m in (5, 9, 13, 17):
        dm = np.linalg.norm(p[m+3, :2]-p[m, :2])
        dt = np.linalg.norm(p[m+3, :2]-p[0, :2])
        dp = np.linalg.norm(p[m+1, :2]-p[0, :2])
        extended.append(_straight(p, [m, m+1, m+2, m+3], .65) and dt >= dp+.12*s and dm >= .5*s)
        curled.append(not extended[-1] and (dt <= dp+.2*s or dm <= .95*s))
    thumb = (_cos(p[3, :2]-p[2, :2], p[4, :2]-p[3, :2]) >= .5 and
             np.linalg.norm(p[4, :2]-p[2, :2]) >= .45*s)
    return extended, curled, thumb


def gesture(points):
    p = np.asarray(points)
    s = palm_size(p)
    if not np.isfinite(p).all() or s < 8:
        return None
    extended, curled, thumb = finger_states(p)
    if sum(curled) >= 3 and not any(extended) and thumb:
        dx, dy = p[4, :2]-p[2, :2]
        if abs(dy) >= .4*s and abs(dx) <= abs(dy) and abs(p[4, 1]-p[3, 1]) >= .1*s:
            return 'thumbs_up' if dy < 0 else 'thumbs_down'
    if extended[0] and curled[1] and curled[2] and extended[3] and np.linalg.norm(p[8, :2]-p[20, :2]) >= .25*s:
        return 'horns'
    gap = np.linalg.norm(p[8, :2]-p[12, :2])
    if extended[0] and extended[1] and curled[2] and curled[3] and .2*s <= gap <= 2.2*s:
        return 'peace'
    return None


def heart_lobe(p):
    s = palm_size(p)
    thumb = (np.linalg.norm(p[4, :2]-p[2, :2]) >= .35*s and
             _cos(p[3, :2]-p[2, :2], p[4, :2]-p[3, :2]) >= .75)
    return bool(thumb and p[8, 1]-p[6, 1] >= .04*s and p[4, 1]-p[8, 1] >= .35*s)


def heart(a, b):
    s = (palm_size(a)+palm_size(b))/2
    if s < 8 or not all(heart_lobe(p) for p in (a, b)):
        return False
    if np.linalg.norm(a[8, :2]-b[8, :2]) > .45*s or np.linalg.norm(a[4, :2]-b[4, :2]) > .45*s:
        return False
    left, right = sorted((a, b), key=lambda p: p[0, 0])
    joined = (a[8, 0]+b[8, 0]+a[4, 0]+b[4, 0])/4
    return bool(right[0, 0]-left[0, 0] >= .6*s and left[0, 0] < joined < right[0, 0])


@dataclass
class Reaction:
    kind: str
    x: float
    y: float
    t: int


def palm_center(hand):
    return hand.points[[0, 5, 9, 13, 17], :2].mean(0)


def face_contains(point, faces):
    x, y = point
    return any(fx <= x < fx+fw and fy <= y < fy+fh for fx, fy, fw, fh in faces)


def candidate(hands, faces=()):
    """hands: [(track id, Hand)]; invalid observations cannot vote."""
    eligible = [(i, h) for i, h in sorted(hands) if h.valid]
    if len(eligible) == 2:
        classes = [gesture(h.points) for _, h in eligible]
        kind = 'hearts' if heart(*(h.points for _, h in eligible)) else (
            {'peace': 'confetti', 'thumbs_up': 'fireworks', 'thumbs_down': 'rain', 'horns': 'lasers'}.get(classes[0])
            if classes[0] == classes[1] else None)
        anchor = np.mean([palm_center(h) for _, h in eligible], axis=0)
        if kind and not any(face_contains(palm_center(h), faces) for _, h in eligible):
            return (kind, tuple(i for i, _ in eligible)), anchor
    for ident, hand in eligible:
        cls = gesture(hand.points)
        anchor = palm_center(hand)
        if cls and cls != 'horns' and not face_contains(anchor, faces):
            kind = {'peace': 'balloons', 'thumbs_up': 'thumbs_up', 'thumbs_down': 'thumbs_down'}[cls]
            return (kind, (ident,)), anchor
    return None


class Trigger:
    def __init__(self, rate=10):
        if rate not in (5, 10, 15):
            raise ValueError('rate must be 5, 10 or 15')
        self.rate = rate
        self.pending = self.last = None
        self.elapsed = self.misses = 0
        self.cooldown_until = -1

    def clear(self):
        self.pending = None
        self.elapsed = self.misses = 0

    def pause(self):
        self.misses += 1
        if self.misses >= 2:
            self.clear()
        return []

    def observe(self, t, hands, faces=(), valid=True, rate=None):
        if rate is not None and rate != self.rate:
            if rate not in (5, 10, 15):
                raise ValueError('rate must be 5, 10 or 15')
            self.rate = rate
            self.clear()
        if self.last is not None and t <= self.last:
            raise ValueError('source timestamps must increase')
        if self.last is not None and (t-self.last)*self.rate > 1_500_000_000:
            self.clear()
        dt = 0 if self.last is None else t-self.last
        self.last = t
        if not valid or t < self.cooldown_until:
            self.clear()
            return []
        observed = {i: h for i, h in hands if h.valid}
        if self.pending is not None:
            kind, ids = self.pending
            surviving = [observed[i] for i in ids if i in observed]
            expected = {'thumbs_up': 'thumbs_up', 'fireworks': 'thumbs_up', 'thumbs_down': 'thumbs_down',
                        'rain': 'thumbs_down', 'balloons': 'peace', 'confetti': 'peace', 'lasers': 'horns'}
            changed = any(not heart_lobe(h.points) if kind == 'hearts' else gesture(h.points) != expected[kind]
                          for h in surviving)
            if changed:
                self.clear()
            elif len(surviving) != len(ids):
                return self.pause()
            elif any(face_contains(palm_center(h), faces) for h in surviving):
                return self.pause()
        c = candidate(list(observed.items()), faces)
        if c is None:
            self.clear()
            return []
        key, anchor = c
        if key != self.pending:
            self.pending, self.elapsed = key, 0
        elif self.misses == 0:
            self.elapsed += dt
        self.misses = 0
        if self.elapsed < HOLD_NS:
            return []
        self.clear()
        self.cooldown_until = t+COOLDOWN_NS
        return [Reaction(key[0], float(anchor[0]), float(anchor[1]), t)]


@dataclass
class Track:
    id: int
    roi: Roi
    box: np.ndarray
    seen: int
    presence: float = 0.
    valid: bool = False


class Tracker:
    def __init__(self, rate=10):
        if rate not in (5, 10, 15):
            raise ValueError('rate must be 5, 10 or 15')
        self.rate, self.origin, self.next_index, self.next_search = rate, None, 0, 0
        self.tracks, self.next_id, self.last_frame = [], 1, None
        self.trigger = Trigger(rate)

    def plan(self, t, rate=None):
        """None if not due, otherwise (search, [(id, Q16 matrix)])."""
        if self.last_frame is not None and t <= self.last_frame:
            raise ValueError('source timestamps must increase')
        self.last_frame = t
        if rate is not None and rate != self.rate:
            if rate not in (5, 10, 15):
                raise ValueError('rate must be 5, 10 or 15')
            self.rate, self.origin, self.next_index, self.next_search = rate, None, 0, 0
            self.trigger.rate = rate
            self.trigger.clear()
        if self.origin is None:
            self.origin = t
        self.tracks = [h for h in self.tracks if t-h.seen <= EXPIRY_NS]
        elapsed = t-self.origin
        landmark_due = elapsed >= self.next_index*1_000_000_000//self.rate
        search_due = elapsed >= self.next_search*500_000_000
        if landmark_due:
            self.next_index = ((elapsed+1)*self.rate-1)//1_000_000_000+1
        if self.tracks:
            if not landmark_due:
                return None
            search = any(not h.valid for h in self.tracks) or (len(self.tracks) < 2 and search_due)
        else:
            if not search_due:
                return None
            search = True
        if search:
            self.next_search = elapsed//500_000_000+1
        return search, [(h.id, h.roi.coeffs()) for h in self.tracks]

    def update(self, t, palms, observations, faces=(), outage=False):
        """observations maps every dispatched old id to Hand, or None on failure."""
        if outage:
            self.tracks.clear()
            return self.trigger.observe(t, [], valid=False)
        hands = []
        for track in self.tracks:
            hand = observations.get(track.id)
            track.valid = hand is not None and hand.valid
            track.presence = hand.presence if track.valid else 0.
            if not track.valid:
                continue
            track.roi, track.box, track.seen = roi_from_landmarks(hand.points), bounds(hand.points[PALM_IDS]), t
            hands.append((track.id, hand))
        matched = set()
        for palm in palms:
            options = []
            for h in self.tracks:
                if h.id in matched:
                    continue
                overlap = iou(palm.box, h.box)
                distance = np.linalg.norm(palm.box[:2]+palm.box[2:]/2-h.box[:2]-h.box[2:]/2)
                if overlap >= .1 or distance <= .5*max(*palm.box[2:], *h.box[2:]):
                    options.append((-overlap, distance, h.id, h))
            if options:
                h = min(options, key=lambda x: x[:3])[3]
                if not h.valid:
                    h.roi, h.box = roi_from_palm(palm), palm.box
                matched.add(h.id)
            elif len(self.tracks) < 2:
                h = Track(self.next_id, roi_from_palm(palm), palm.box, t)
                self.next_id += 1
                self.tracks.append(h)
                matched.add(h.id)
        return self.trigger.observe(t, hands, faces)


class Oracle:
    def __init__(self, models=MODELS):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.palm = ort.InferenceSession(str(models/PALM_FILE), options, providers=['CPUExecutionProvider'])
        self.hand = ort.InferenceSession(str(models/HAND_FILE), options, providers=['CPUExecutionProvider'])

    @staticmethod
    def infer(session, image):
        return session.run(None, {session.get_inputs()[0].name: image[None].astype(np.float32)/255})

    def sample(self, src, t, tracker, plan, faces=()):
        search, crops = plan
        pc = letterbox_coeffs(*src.shape[1::-1])
        arrays, observations, palms = {}, {}, []
        if search:
            inp = palm_input(src, pc)
            raw = self.infer(self.palm, inp)
            boxes = next(a for a in raw if a.size == 2016*18)
            logits = next(a for a in raw if a.size == 2016)
            arrays.update(palm_coeffs=pc, palm_input=inp, palm_boxes=boxes.astype(np.float32),
                          palm_scores=logits.astype(np.float32))
            palms = decode_palms(boxes, logits, pc)
        for ident, coeff in crops:
            inp = crop224(src, coeff)
            raw = self.infer(self.hand, inp)
            observations[ident] = decode_landmarks(raw[0], raw[1], coeff)
            arrays.update({f'hand{ident}_coeffs': coeff, f'hand{ident}_input': inp,
                           **{f'hand{ident}_raw{i}': a.astype(np.float32) for i, a in enumerate(raw)}})
        events = tracker.update(t, palms, observations, faces)
        decoded = {'palms': [dict(box=p.box.tolist(), keypoints=p.keypoints.tolist(), score=p.score) for p in palms],
                   'hands': [dict(id=i, points=h.points.tolist(), presence=h.presence) for i, h in observations.items()],
                   'events': [asdict(e) for e in events]}
        return arrays, decoded


def _video_times(source):
    timing = ['-framerate', '30'] if Path(source).suffix == '.mjpeg' else []
    r = subprocess.run(['ffprobe', '-v', 'error', *timing, '-select_streams', 'v:0', '-show_frames', '-show_entries',
                        'frame=best_effort_timestamp_time', '-of', 'json', str(source)], capture_output=True,
                       text=True, check=True)
    rows = json.loads(r.stdout)['frames']
    if timing:
        return [i*1_000_000_000//30 for i in range(len(rows))]
    return [int(round(float(f['best_effort_timestamp_time'])*1e9)) for f in rows]


def frames(source, rate=10, limit=None, tracker=None):
    """Yield (timestamp, source_u8, latest faces, independent-still name or tracker plan)."""
    import cv2
    import chains
    import camera_probe as cp
    cv2.setNumThreads(6)
    # Same YuNet input/decode as camera_probe, with a local non-spinning session.
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    face_session = ort.InferenceSession(str(cp.YUNET), options, providers=['CPUExecutionProvider'])
    def detect_faces(rgb):
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.float32)
        gray *= 255 / max(float(np.percentile(gray, 99.5)), 16.)
        inp = np.zeros((1, 3, 640, 640), np.float32)
        inp[0, :, :360] = np.minimum(gray, 255)
        raw = face_session.run(None, {face_session.get_inputs()[0].name: inp})
        found, _ = cp.decode_faces(dict(zip((o.name for o in face_session.get_outputs()), raw)))
        return [f[0] for f in found]

    source = Path(source)
    if source.is_dir():
        den = chains.AdaptiveDenoise()
        paths = image_paths(source)
        for i, path in enumerate(paths[:limit]):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise ValueError(f'cannot decode {path}')
            h, w = bgr.shape[:2]
            scale = min(W/w, H/h)
            nw, nh = round(w*scale), round(h*scale)
            rgb = np.zeros((H, W, 3), np.uint8)
            x, y = (W-nw)//2, (H-nh)//2
            rgb[y:y+nh, x:x+nw] = cv2.cvtColor(cv2.resize(bgr, (nw, nh)), cv2.COLOR_BGR2RGB)
            faces = detect_faces(rgb)
            den.prev_out = den.prev_y = den.prev_y8 = None  # each unrelated still starts the shipped pre-chain fresh
            pre = den(rgb.astype(np.float32)/255, {})
            yield round(i*1e9/rate), source_u8(pre), faces, str(path.relative_to(source))
        return
    times = _video_times(source)
    den = chains.AdaptiveDenoise()
    faces, sampled = [], 0
    schedule = tracker or Tracker(rate)
    timing = ['-framerate', '30'] if source.suffix == '.mjpeg' else []
    p = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', *timing, '-i', str(source), '-fps_mode',
                          'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    try:
        for i, t in enumerate(times):
            data = bytearray(W*H*3)
            view = memoryview(data)
            while view:
                n = p.stdout.readinto(view)
                if not n:
                    raise ValueError('truncated ffmpeg RGB frame (take must be 1920x1080)')
                view = view[n:]
            rgb = np.frombuffer(data, np.uint8).reshape(H, W, 3)
            if i % chains.FACE_EVERY == 0:
                faces = detect_faces(rgb)
            pre = den(rgb.astype(np.float32)/255, {})
            plan = schedule.plan(t)
            if plan is not None:
                yield t, source_u8(pre), faces, plan
                sampled += 1
                if limit is not None and sampled >= limit:
                    break
    finally:
        p.kill()  # ffmpeg blocks forever on an undrained pipe after SIGTERM.
        p.stdout.close()
        p.wait()


def run(source, rate=10, limit=None, oracle=None):
    """Stream oracle records; independent stills get a search and a later crop sample."""
    oracle = oracle or Oracle()
    tracker = Tracker(rate)
    for t, src, faces, still in frames(source, rate, limit, tracker):
        if isinstance(still, str):
            tracker = Tracker(rate)
            for k in range(2):
                now = t+round(k*1e9/rate)
                plan = tracker.plan(now)
                if plan is not None:
                    arrays, decoded = oracle.sample(src, now, tracker, plan, faces)
                    yield dict(t=now, still=still, pass_index=k, faces=faces, arrays=arrays, **decoded)
        else:
            arrays, decoded = oracle.sample(src, t, tracker, still, faces)
            yield dict(t=t, still=None, faces=faces, arrays=arrays, **decoded)


def image_paths(source):
    """Prune hidden/checkpoint trees before choosing the deterministic image limit."""
    import os
    paths = []
    for root, dirs, files in os.walk(source):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and 'checkpoint' not in d.lower())
        paths.extend(Path(root)/name for name in files if not name.startswith('.') and
                     Path(name).suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'))
    return sorted(paths)


def content_id(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def calibration_subset(t, block_ns=2_000_000_000):
    """Disjoint source-time blocks, for quantization fidelity rather than generalisation."""
    return 'calibration' if (t//block_ns) % 2 == 0 else 'evaluation'


def fixture_records(root, source, rate):
    """Reuse a completed oracle fixture without rerunning the temporal pre-chain."""
    root = Path(root)
    meta = json.loads((root/'index.json').read_text())
    if not meta['complete'] or meta['source'] != str(Path(source).resolve()) or meta['rate'] != rate:
        raise ValueError('fixture must be complete and match the source and sample rate')
    entries = {}
    for e in meta['arrays']:
        frame, name = e['name'].split('/', 1)
        entries.setdefault(int(frame[1:]), {})[name] = e
    for k, record in enumerate(meta['samples']):
        arrays = {name: np.memmap(root/e['file'], dtype=e['dtype'], mode='r', shape=tuple(e['shape']))
                  for name, e in entries.get(k, {}).items()}
        yield dict(record, arrays=arrays)


def build_set(take=TAKE, negatives=HAGRID, out=CACHE/'hands-calib', block_seconds=2., rate=10, limit=300, fixture=None):
    """Raw u8 inputs, fp32 outputs and Q16 geometry, with disjoint calibration/evaluation manifests.

    Alternating 2-second blocks cover every recorded gesture window in both sets.
    The take has no second complete pass; these gates measure quantization fidelity
    against fp32, not model generalisation. HaGRID negatives use disjoint content-hash
    halves, with both a still's search and crop observations always in the same set.
    """
    import golden
    if not math.isfinite(block_seconds) or block_seconds < 1e-9:
        raise ValueError('--block-seconds must be a positive duration of at least 1 ns')
    block_ns = round(block_seconds*1e9)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    if Path(take).exists():
        sources.append((Path(take), True))
    if Path(negatives).is_dir():
        sources.append((Path(negatives), False))
    oracle, entries = Oracle(), []
    for source, video in sources:
        records = fixture_records(fixture, source, rate) if fixture is not None and video else run(
            source, rate, None if video else limit, oracle)
        origin = None
        for record in records:
            if origin is None:
                origin = record['t']
            digest = None if video else content_id(source/record['still'])
            subset = calibration_subset(record['t']-origin, block_ns) if video else (
                'calibration' if int(digest[:2], 16) % 2 == 0 else 'evaluation')
            prefix = f'{source.stem}_{len(entries):06d}'
            root = out/subset/prefix
            root.mkdir(parents=True, exist_ok=True)
            writer = golden.Writer(root)
            for name, arr in record.pop('arrays').items():
                writer._add(name, arr)
            meta = dict(source=str(source), subset=subset, complete=True, arrays=writer.entries, **record)
            (root/'index.json').write_text(json.dumps(meta))
            entries.append(dict(path=str(root.relative_to(out)), subset=subset, source=str(source), t=record['t'],
                                still=record.get('still'), content_id=digest, pass_index=record.get('pass_index')))
    if not entries:
        raise ValueError('no take or no_gesture images found')
    (out/'index.json').write_text(json.dumps(dict(complete=True, rate=rate, block_ns=block_ns, samples=entries)))
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('command', choices=('run', 'build', 'golden'))
    ap.add_argument('source', nargs='?', type=Path, default=HAGRID)
    ap.add_argument('--rate', type=int, choices=(5, 10, 15), default=10)
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--take', type=Path, default=TAKE)
    ap.add_argument('--negatives', type=Path, default=HAGRID)
    ap.add_argument('--block-seconds', type=float, default=2., help='alternating calibration/evaluation block duration')
    ap.add_argument('--from-golden', type=Path, help='reuse completed take fixture when building calibration data')
    ap.add_argument('--force', action='store_true', help='regenerate a complete golden fixture')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    if a.command == 'build':
        records = build_set(a.take, a.negatives, a.out or CACHE/'hands-calib', a.block_seconds, a.rate, a.limit, a.from_golden)
        print(json.dumps(dict(samples=len(records))))
    elif a.command == 'golden':
        import golden
        golden.render_gestures(a.source, a.out or golden.GOLDEN_GESTURES, force=a.force, rate=a.rate, limit=a.limit)
    else:
        totals = dict(samples=0, palms=0, hands=0, valid_hands=0, reactions=0)
        for record in run(a.source, a.rate, a.limit):
            totals['samples'] += 1
            totals['palms'] += len(record['palms'])
            totals['hands'] += len(record['hands'])
            totals['valid_hands'] += sum(h['presence'] >= PRESENCE_THRESHOLD for h in record['hands'])
            for event in record['events']:
                print(json.dumps(event), flush=True)
                totals['reactions'] += 1
        print(json.dumps(totals), file=sys.stderr)


if __name__ == '__main__':
    main()
