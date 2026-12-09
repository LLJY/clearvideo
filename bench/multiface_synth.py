#!/usr/bin/env python3
"""Synthetic multi-face takes: the user's own captures composited into one another (there is no second person).

    P=~/.cache/clearvideo/venv/bin/python
    $P bench/multiface_synth.py [--take a|b|c] [--verify]

Three takes of 29 s together go to ~/.local/share/clearvideo/clips/multi-synth-<a|b|c>/ with `tuned_flat.mkv`,
`take.mjpeg` (the packets), `PROVENANCE.txt` and `events.json`:

    a (12 s)  unequal brightness (a dim person), entry, a brief miss (0.7 s), a crossing in front of the primary that
              hides it for 1.0 s (it keeps its track and the primary), exit
    b (9 s)   an empty start, a sustained miss (2.0 s: the face ramps out, its slot frees, the person returns as a
              new face), a small still face at 0.39 / 0.40 / 0.41 of the widest (the 40 % rule)
    c (10 s)  a challenger at 1.25x of the primary for 3.4 s (no switch), then at 1.36x (the primary changes after 2 s),
              up to a fifth face (4 slots), the primary leaving (the widest remaining takes over once its slot frees)

The base is the `empty-window` take (ping-pong looped); each person is a face-and-shoulders cut-out (a feathered
head-and-shoulders alpha) of another take (ping-pong looped too, or one frozen frame: a "photo" whose detection does
not jitter, for the width ratios), pasted at a scripted path and size. Every frame is JPEG-encoded like the camera
(PIL quality 69, 4:2:2), concatenated to take.mjpeg; tuned_flat.mkv is `ffmpeg -f mjpeg -framerate 30 -i take.mjpeg -c
copy`, so the engine and the prototype read packets, not the composite images.

`events.json` is the manifest: per take the frames, the people (source, path), `intervals` (the faces expected to be
detected, by name, where nothing hides or clips them; `free` frames are intervals where nothing is expected: entry,
exit, miss, overlap; `settle_s`: how long into the interval the engine may take to track them all), the expected
primary switches and no-switch spans, `boundary` (faces placed at the edge of a rule, where the NPU's boxes differ
from ORT's: what the end-to-end check excuses of them, and why), the widths measured on the frozen faces and the golden
windows (`golden.spatial`). Expectations, not "every face is detected": an occluded or hidden face is not expected.
`--verify` runs YuNet (ORT) on the decoded take and the tracker (chains.FaceTracker) and reports every deviation from
the manifest.
"""
import argparse
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import chains as C  # noqa: E402

CLIPS = C.CLIPS
W, H, FPS = C.W, C.H, 30
BASE = "empty-window"
SOURCES = {"lit": "20261206-145214", "dim": "20261206-235558", "eve": "20261207-012544", "day": "20261206-143831"}


def pingpong(i, n):
    j = i % (2 * n - 2)
    return j if j < n else 2 * n - 2 - j


class Source:
    """A person: the frames of a take, the face box of its middle frame and a head-and-shoulders cut-out around it."""

    def __init__(self, name, flip=False):
        frames = C.read_frames(CLIPS / SOURCES[name] / "tuned_flat.mkv", 0, 200)
        if flip:
            frames = frames[:, :, ::-1]
        self.n = len(frames)
        faces = C.faces_of(frames[self.n // 2])
        assert faces, f"{name}: no face in the middle frame"
        (fx, fy, fw, fh), _ = faces[0]
        self.fw, self.fh = fw, fh
        cx, cy = fx + fw // 2, fy + fh // 2
        x0, x1 = max(0, int(cx - 1.6 * fw)), min(W, int(cx + 1.6 * fw))
        y0, y1 = max(0, int(cy - 1.1 * fh)), min(H, int(cy + 2.6 * fh))
        self.crops = np.ascontiguousarray(frames[:, y0:y1, x0:x1])
        self.centre = (cx - x0, cy - y0)  # the face centre in the crop
        a = np.zeros(self.crops.shape[1:3], np.float32)
        cv2.ellipse(a, self.centre, (int(0.78 * fw), int(0.95 * fh)), 0, 0, 360, 1.0, -1)
        cv2.ellipse(a, (self.centre[0], self.centre[1] + int(1.9 * fh)), (int(1.55 * fw), int(1.0 * fh)), 0, 0, 360, 1.0, -1)
        self.alpha = cv2.GaussianBlur(a, (0, 0), 0.07 * fw)
        self.cache = {}

    def layer(self, frame, scale):
        """(crop, alpha) of source frame `frame` scaled by `scale` (cached per size) and the face centre in it."""
        key = (frame, round(scale, 4))
        if key not in self.cache:
            if len(self.cache) > 400:
                self.cache.clear()
            h, w = self.crops.shape[1:3]
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            self.cache[key] = (cv2.resize(self.crops[frame], size, interpolation=cv2.INTER_AREA),
                               cv2.resize(self.alpha, size, interpolation=cv2.INTER_AREA))
        crop, alpha = self.cache[key]
        return crop, alpha, (self.centre[0] * crop.shape[1] / self.crops.shape[2], self.centre[1] * crop.shape[0] / self.crops.shape[1])


def paste(img, src, frame, scale, cx, cy, gain):
    """Alpha-composites `src`'s cut-out onto img (in place) with its face centre at (cx, cy), clipped to the frame."""
    crop, alpha, (fx, fy) = src.layer(frame, scale)
    ox, oy = round(cx - fx), round(cy - fy)
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(W, ox + crop.shape[1]), min(H, oy + crop.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - oy:y1 - oy, x0 - ox:x1 - ox, None]
    c = crop[y0 - oy:y1 - oy, x0 - ox:x1 - ox].astype(np.float32) * gain
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(roi + (c - roi) * a + 0.5, 0, 255).astype(np.uint8)


def encode(img):
    """One frame as the camera: baseline JPEG, quality 69, 4:2:2."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=69, subsampling=1)
    return buf.getvalue()


def detect_boxes(img, width_rule=True):
    """The faces ORT YuNet finds in a JPEG-roundtripped frame: [((x, y, w, h), score)]; without the 40 % rule the
    narrow ones too."""
    rgb = np.asarray(Image.open(io.BytesIO(encode(img))).convert("RGB"))
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)
    faces, _ = C.cp.decode_faces(C.cp.yunet_outputs(small), width_rule=width_rule, limit=C.cp.FACE_MAX if width_rule else 64)
    return [(f[0], round(f[1], 3)) for f in faces]


# --- the scripts ---------------------------------------------------------------------------------------------------
# A person: {src, flip, gain, segs}; each seg is {keys: [(t s, face centre x, y in 1080p, width)], frozen}: the person is
# visible from the first key to the last (a hidden span is the gap between two segs), keys interpolate linearly. A width
# is the face box width YuNet should report (px), or ("rel", person, ratio): ratio times the width measured on that
# person's first frozen face. `frozen`: one frame of the source for the whole segment (a "photo": its detection does
# not jitter, so the width ratios hold); else the source plays ping-pong.
def seg(keys, frozen=False, sample=None):
    """`sample`: the span (s) a frozen face's width is measured on (default: its keys after the settling time)."""
    return {"keys": keys, "frozen": frozen, "sample": sample}


def rel(person, ratio):
    return ("rel", person, ratio)


SCRIPTS = {
    "a": {
        "seconds": 12.0,
        "people": {
            "A": {"src": "lit", "gain": 1.0, "segs": [seg([(0.0, 700, 520, 300), (12.0, 740, 510, 300)])]},
            "B": {"src": "dim", "gain": 0.75, "segs": [
                seg([(1.4, 2250, 560, 280), (2.6, 1350, 560, 280), (4.0, 1350, 560, 280)]),  # enters; hidden 0.7 s
                seg([(4.7, 1350, 560, 280), (5.4, 1350, 560, 280), (7.6, 330, 560, 280),  # crosses A (overlap ~6.4-7.1 s)
                     (8.6, 330, 560, 280), (9.6, -250, 560, 280)]),  # and leaves to the left
            ]},
        },
        # B enters from the right and is born (~1.9 s), its gain ramping up from 0; B left at 9.6 s, its slot holds 1.0 s
        # and fades from ~10.3 s (a strong lift fading out), freeing at ~10.8 s
        "golden": [(50, 80), (300, 335)],
        # B is 0.93 of A's width: nobody takes over. B walks in front of A (6.2-7.2 s) and is the only face the detector
        # sees; A is hidden for 1.0 s, so its hold runs out as it comes back. Each keeps its own track and A the primary
        "expect": {"switches": [],
                   "no_switch": [[0.0, 12.0, "B is 0.93 of A's width; B crossing in front of A keeps its track and A the primary"]]},
    },
    "b": {
        "seconds": 9.0,
        "people": {
            "A": {"src": "lit", "gain": 1.0, "segs": [
                seg([(1.0, 960, 520, 460), (3.5, 960, 520, 460)]),  # live; then 2.0 s of an empty room
                seg([(5.5, 960, 520, 460), (9.0, 960, 520, 460)], frozen=True),  # back, as a frozen face
            ]},
            "S": {"src": "eve", "gain": 1.0, "segs": [  # a small frozen face at 0.39, 0.40 and 0.41 of A's width
                seg([(6.0, 1500, 560, rel("A", 0.39)), (7.0, 1500, 560, rel("A", 0.39))], frozen=True),
                seg([(7.0, 1500, 560, rel("A", 0.40)), (8.0, 1500, 560, rel("A", 0.40))], frozen=True),
                seg([(8.0, 1500, 560, rel("A", 0.41)), (9.0, 1500, 560, rel("A", 0.41))], frozen=True),
            ]},
        },
        "golden": [(120, 172)],  # A held from 4.0 s, fading from 4.5 s, its slot frees at 5.0 s; A is born again at 5.5 s
        # A is the only primary; its slot frees ~5.0 s, A returns at 5.5 s as a new face (not a switch: nothing preceded)
        "expect": {"switches": [], "no_switch": [[0.0, 9.0, "one primary at a time; S is 0.4 of A's width"]]},
        # S sits where the 40 % rule cuts. YuNet on the NPU (int8) boxes a small still face about 12 % wider than ORT
        # does and the big one about 2 % narrower: S is 0.445-0.47 of A there when ORT says 0.39-0.41, so it is kept from
        # its first frame (ORT keeps it from 7.0 s), and its box, so its core median, is bigger: its lift comes out
        # about 8 % lower in luma (9 DN at 124)
        "boundary": {"S": {"luma_dn": 12.0, "why": "the NPU boxes S ~12 % wider than ORT: the 40 % rule keeps it earlier "
                                                   "and its lift is ~9 DN lower (the box's median is ~14 % brighter)"}},
    },
    "c": {
        "seconds": 10.0,
        "people": {
            "P1": {"src": "day", "gain": 1.0, "segs": [seg([(0.0, 600, 500, 300), (10.0, 600, 500, 300)], frozen=True, sample=(3.6, 7.5))]},
            "P2": {"src": "eve", "gain": 1.0, "segs": [  # 1.27x (1.19-1.27 as the others change P1's width), then 1.36x of P1; leaves at 8.0 s
                seg([(0.6, 1300, 520, rel("P1", 1.27)), (4.0, 1300, 520, rel("P1", 1.27)),
                     (4.3, 1300, 520, rel("P1", 1.36)), (8.0, 1300, 520, rel("P1", 1.36))], frozen=True)]},
            "P3": {"src": "lit", "gain": 0.6, "segs": [seg([(2.0, 280, 800, 200), (10.0, 280, 800, 200)], frozen=True)]},
            "P4": {"src": "dim", "gain": 1.0, "segs": [seg([(2.6, 900, 820, 200), (10.0, 900, 820, 200)], frozen=True)]},
            "P5": {"src": "eve", "flip": True, "gain": 0.25,
                   "segs": [seg([(3.2, 1650, 800, 200), (10.0, 1650, 800, 200)], frozen=True)]},
        },
        "golden": [(176, 200)],  # around the primary's switch (frame 188)
        # P2 is 1.19-1.27x of P1 until 4.0 s (no switch), then 1.36x: it is 1.3x of the filtered width from ~4.3 s and
        # takes over 2 s later; it leaves at 8.0 s, its slot holds it 1.0 s and fades it 0.5 s, and when the slot frees
        # (~9.5 s) the widest remaining (P1) takes over
        "expect": {"switches": [{"to": "P2", "t": [6.0, 6.8], "why": "1.36x for more than 2 s"},
                                {"from": "P2", "to": "P1", "t": [9.2, 9.8], "why": "the primary's slot freed (1.5 s: hold and fade)"}],
                   "no_switch": [[0.0, 6.0, "P2 at 1.19-1.27x of P1"]]},
    },
}


def interp(keys, t):
    """(cx, cy, w) of a seg's keys at time t."""
    for (t0, *a), (t1, *b) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return tuple(x + (y - x) * f for x, y in zip(a, b))
    raise ValueError(t)


class Take:
    """One script resolved: sources loaded, frozen faces calibrated (widths and ratios measured by YuNet)."""

    def __init__(self, name):
        self.name, self.script = name, SCRIPTS[name]
        self.n = round(self.script["seconds"] * FPS)
        self.base = C.read_frames(CLIPS / BASE / "tuned_flat.mkv", 0, 200)
        self.people = self.script["people"]
        self.sources = {p: Source(d["src"], d.get("flip", False)) for p, d in self.people.items()}
        # the frozen faces' (person, width spec) -> scale and the width YuNet reports for it, in the take's own frames
        self.specs = list(dict.fromkeys((p, k[3]) for p, d in self.people.items() for s in d["segs"] if s["frozen"]
                                        for k in s["keys"]))
        self.scale = {(p, sp): (sp if not isinstance(sp, tuple) else 200) / self.sources[p].fw for p, sp in self.specs}
        self.measured = {(p, sp): float(sp) if not isinstance(sp, tuple) else 0.0 for p, sp in self.specs}
        self.calibrate()

    def want(self, spec):
        """The width a spec asks for: a number, or the ratio of the reference's measured width (0.40 lands just above
        2/5, where the 40 % rule keeps a face)."""
        if not isinstance(spec, tuple):
            return spec
        _, ref, ratio = spec
        ref_w = next(self.measured[q, sp] for q, sp in self.specs if q == ref and not isinstance(sp, tuple))
        return int(np.ceil(0.402 * ref_w)) if ratio == 0.40 else round(ratio * ref_w)

    def sample_times(self, p, spec):
        """Frames of the first segment that holds `spec`, after the settling time, to measure its width on."""
        for s in self.people[p]["segs"]:
            ts = [k[0] for k in s["keys"] if k[3] == spec]
            if s["frozen"] and ts:
                lo, hi = s["sample"] or (ts[0] + SETTLE, ts[-1] - 0.05)
                return [lo + (hi - lo) * k / 5 for k in range(6)]
        raise ValueError((p, spec))

    def measure(self, p, spec):
        """The median width YuNet reports for the face at the sample times, in the composed take frames."""
        ws = []
        for t in self.sample_times(p, spec):
            s, (cx, cy, _, _) = self.state(p, t)
            near = [f for f in detect_boxes(self.frame(round(t * FPS)), width_rule=False) if abs(f[0][0] + f[0][2] / 2 - cx) < 0.3 * f[0][2]]
            assert near, f"{p} {spec}: no face at {t:.2f} s"
            ws.append(near[0][0][2])
        return float(np.median(ws))

    def calibrate(self):
        for it in range(5):  # a spec's widths follow its scale; iterate (the references first) until the medians settle
            for p, spec in self.specs:
                if it == 0 and isinstance(spec, tuple):
                    self.scale[p, spec] = self.want(spec) / self.sources[p].fw
                m = self.measure(p, spec)
                self.measured[p, spec] = m
                self.scale[p, spec] *= self.want(spec) / m
        for p, spec in self.specs:
            self.measured[p, spec] = self.measure(p, spec)

    def key_values(self, p, s):
        """A segment's keys as (t, cx, cy, scale, detected width)."""
        if not s["frozen"]:
            return [(t, cx, cy, sp / self.sources[p].fw, sp) for t, cx, cy, sp in s["keys"]]
        return [(t, cx, cy, self.scale[p, sp], self.measured[p, sp]) for t, cx, cy, sp in s["keys"]]

    def state(self, p, t):
        """(segment, (cx, cy, scale, detected width)) of a person at time t, None when hidden."""
        for s in self.people[p]["segs"]:
            if s["keys"][0][0] <= t < s["keys"][-1][0]:
                return s, interp(self.key_values(p, s), t)
        return None

    def frame(self, f):
        img = self.base[pingpong(f, len(self.base))].copy()
        for p, d in self.people.items():
            st = self.state(p, f / FPS)
            if st is not None:
                s, (cx, cy, scale, _) = st
                src = self.sources[p]
                paste(img, src, src.n // 2 if s["frozen"] else pingpong(f, src.n), scale, cx, cy, d["gain"])
        return img

    def face_box(self, p, t):
        """The face box a person should have at t (centre, detected width and a 1.24 aspect), None when hidden."""
        st = self.state(p, t)
        if st is None:
            return None
        s, (cx, cy, _, w) = st
        return (cx - w / 2, cy - 0.62 * w, w, 1.24 * w)

    def expected(self):
        """Per frame: ({visible: faces expected detected}, {unconstrained: may or may not be}, {dropped: seen but narrower
        than 40 % of the widest}). A face is unconstrained within SETTLE s of appearing, while it touches the frame edge
        and while its box overlaps another's (IoU > 0.1); beyond four faces the cap leaves the choice open."""
        out = []
        for f in range(self.n):
            t = f / FPS
            boxes = {p: self.face_box(p, t) for p in self.people}
            on = {p: b for p, b in boxes.items() if b is not None}
            vis, free, dropped, cap = set(), set(), set(), False
            widest = max((b[2] for b in on.values()), default=0)
            for p, b in on.items():
                born = max(s["keys"][0][0] for s in self.people[p]["segs"] if s["keys"][0][0] <= t)
                inside = b[0] >= 12 and b[1] >= 12 and b[0] + b[2] <= W - 12 and b[1] + b[3] <= H - 12
                hit = any(iou(grow(b), grow(o)) > 0 for q, o in on.items() if q != p)
                if not inside or hit or t - born < SETTLE:
                    free.add(p)
                elif 5 * b[2] < 2 * widest:
                    dropped.add(p)
                else:
                    vis.add(p)
            if len(vis) + len(free) > 4:  # a fifth face: which four of them the detector keeps is up to it
                cap = True
                vis, free = vis | free, set()
            out.append((vis, free, dropped, cap))
        return out


SETTLE = 0.4  # s after a face appears before it is expected to be detected
TRACKED_AFTER = 0.5  # s into an interval before the engine tracks all its faces: two detection rounds to be born
SLOT_WAIT = 1.5  # s a face the detector stopped finding keeps its slot (1.0 s hold, 0.5 s fade): a fifth face waits for it


def grow(b, k=1.25):
    """The box scaled by k about its centre (the cut-out's shoulders reach beyond the face box)."""
    return (b[0] - (k - 1) * b[2] / 2, b[1] - (k - 1) * b[3] / 2, k * b[2], k * b[3])


def iou(a, b):
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih)


def intervals(take):
    """The manifest's intervals: runs of frames with the same expectation."""
    runs, last = [], None
    for f, (vis, free, dropped, cap) in enumerate(take.expected()):
        key = (sorted(vis), sorted(free), sorted(dropped), cap)
        if key != last:
            runs.append({"frames": [f, f + 1], "t": [round(f / FPS, 3), 0], "detected": [] if cap else sorted(vis),
                         "any_four_of": sorted(vis) if cap else [], "unconstrained": sorted(free),
                         "narrower_than_40pct": sorted(dropped)})
            last = key
        runs[-1]["frames"][1] = f + 1
        runs[-1]["t"][1] = round((f + 1) / FPS, 3)
    for r in runs:
        r["expect_detected_count"] = 4 if r["any_four_of"] else (None if r["unconstrained"] else len(r["detected"]))
        r["settle_s"] = TRACKED_AFTER + (SLOT_WAIT if r["any_four_of"] else 0.0)
    return runs


def render(name, out_dir):
    take = Take(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out_dir / "take.mjpeg", "wb") as fh:
        for f in range(take.n):
            fh.write(encode(take.frame(f)))
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "mjpeg", "-framerate", str(FPS), "-i",
                    str(out_dir / "take.mjpeg"), "-c", "copy", str(out_dir / "tuned_flat.mkv")], check=True)
    people = {p: {"source": SOURCES[d["src"]], "flip": d.get("flip", False), "gain": d["gain"],
                  "spans": [{"t": [s["keys"][0][0], s["keys"][-1][0]], "frozen": s["frozen"],
                             "path": [[t, cx, cy, round(dw, 1)] for t, cx, cy, sc, dw in take.key_values(p, s)]}
                            for s in d["segs"]]} for p, d in take.people.items()}
    events = {"take": f"multi-synth-{name}", "frames": take.n, "fps": FPS, "seconds": take.script["seconds"],
              "base": BASE, "people": people, "intervals": intervals(take), "golden": {"spatial": [list(r) for r in take.script["golden"]]},
              "expect": take.script["expect"], "boundary": take.script.get("boundary", {}),
              "calibration": {f"{p} {sp}": {"scale": round(take.scale[p, sp], 5), "detected_width_median": take.measured[p, sp]}
                              for (p, sp) in take.specs}}
    (out_dir / "events.json").write_text(json.dumps(events, indent=1, default=str))
    (out_dir / "PROVENANCE.txt").write_text(PROVENANCE.format(name=name, sources=", ".join(f"{k}={v}" for k, v in SOURCES.items()),
                                                              n=take.n, s=take.script["seconds"]))
    print(f"{name}: {take.n} frames in {time.time() - t0:.0f} s -> {out_dir}", file=sys.stderr)


PROVENANCE = """multi-synth-{name}: SYNTHETIC multi-face take, {n} frames ({s} s at 30 fps), made by bench/multiface_synth.py.
There is no second person: the base is the user's `empty-window` take (no person, ping-pong looped), and every face is a
head-and-shoulders cut-out (feathered alpha) of the user's own other takes ({sources}), scaled, dimmed and pasted on a
scripted path (events.json: people, intervals, expected primary). Not a camera recording: the compositing, not the room,
makes the seams. Each frame is JPEG-encoded like the camera (PIL quality 69, 4:2:2) and concatenated to take.mjpeg;
tuned_flat.mkv is `ffmpeg -f mjpeg -framerate 30 -i take.mjpeg -c copy`. Test data only; regenerate with
`bench/multiface_synth.py --take {name}`.
"""


def decode(path):
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def verify(name, d):
    """YuNet (ORT) on the decoded take and the tracker on its detections, against events.json. Prints deviations."""
    ev = json.loads((d / "events.json").read_text())
    frames = decode(d / "tuned_flat.mkv")
    assert len(frames) == ev["frames"]
    people = ev["people"]

    def face_at(p, t):  # the scripted box at t
        for s in people[p]["spans"]:
            if s["t"][0] <= t < s["t"][1]:
                k = s["path"]
                for (t0, x0, y0, w0), (t1, x1, y1, w1) in zip(k, k[1:]):
                    if t0 <= t <= t1:
                        f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, w0 + (w1 - w0) * f
        return None

    tracker, bad, det_log, widths = C.FaceTracker(), [], [], {}
    prim, switches, tracked, slotlog = [], [], [], []
    for f, img in enumerate(frames):
        faces = C.faces_of(img)
        det_log.append(faces)
        tracker.tick(C.frame_ns(f))
        if f % C.FACE_EVERY == 0:
            tracker.observe(faces)
        tracker.settle()
        prim.append(tracker.primary_id)
        tracked.append(sum(s is not None for s in tracker.slots))
        slotlog.append([(s.id, s.state, s.box[2]) if s else None for s in tracker.slots])
        if tracker.switched:
            switches.append((f, tracker.primary_id))
    names = {}  # tracker id -> person, by position at birth
    for iv in ev["intervals"]:
        a, b = iv["frames"]
        for f in range(a, b):
            boxes = [bx for bx, _ in det_log[f]]
            exp = iv["detected"]
            if iv["expect_detected_count"] is not None and len(boxes) != iv["expect_detected_count"]:
                bad.append((f, f"{len(boxes)} faces detected, expected {exp}"))
            for p in exp:
                c = face_at(p, f / FPS)
                match = [bx for bx in boxes if c and abs(bx[0] + bx[2] / 2 - c[0]) < 0.35 * c[2]]
                if not match:
                    bad.append((f, f"{p} not detected at {c}"))
                else:
                    widths.setdefault(p, []).append(match[0][2])
    ex = ev["expect"]
    for lo, hi, why in ex["no_switch"]:
        bad += [(f, f"primary switch inside a no-switch span ({why})") for f, _ in switches if lo <= f / FPS < hi]
    for e in ex["switches"]:
        if not any(e["t"][0] <= f / FPS < e["t"][1] for f, _ in switches):
            bad.append((int(e["t"][0] * FPS), f"no primary switch in {e['t']} s ({e['why']})"))
    if len(switches) != len(ex["switches"]):
        bad.append((0, f"{len(switches)} primary switches {switches}, expected {len(ex['switches'])}"))
    print(f"{name}: {len(frames)} frames; deviations from the manifest: {len(bad)}")
    for f, msg in bad[:40]:
        print(f"   frame {f} ({f / FPS:.2f} s): {msg}")
    print("   detected widths per person (min, median, max):",
          {p: (min(w), int(np.median(w)), max(w)) for p, w in widths.items()})
    print("   tracked faces by second:", [max(tracked[i:i + FPS]) for i in range(0, len(tracked), FPS)])
    for i in range(0, len(frames), FPS // 2):
        print(f"   t={i / FPS:4.1f}s slots (id, state, width):", slotlog[i])
    print("   primary switches (frame, new id):", switches, " primary id at each second:", [prim[i] for i in range(0, len(prim), FPS)])
    return ev, bad, widths, switches, prim


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--take", choices=sorted(SCRIPTS), action="append")
    ap.add_argument("--verify", action="store_true", help="only verify the takes on disk against their manifests")
    a = ap.parse_args()
    for name in a.take or sorted(SCRIPTS):
        d = CLIPS / f"multi-synth-{name}"
        if not a.verify:
            render(name, d)
        verify(name, d)


if __name__ == "__main__":
    main()
