#!/usr/bin/env python3
"""The prototype's multi-face rules as scripted cases, the mirror of the ones in `engine/crates/clearvideo/src/face.rs`
and `engine/crates/cv-npu/src/npu.rs` (the engine's tests run the same scripts on the same frames).

    ~/.cache/clearvideo/venv/bin/python bench/test_face_tracker.py      (or: pytest bench/test_face_tracker.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import camera_probe as cp  # noqa: E402
import chains as C  # noqa: E402


def face(x, w):
    return ((x, 400, w, w + w // 4), 0.9)


class Run:
    """A tracker run at 30 fps from frame 0, the detection rounds on its schedule (`chains.FACE_EVERY`)."""

    def __init__(self):
        self.t, self.frame = C.FaceTracker(), 0

    def step(self, faces):
        self.t.tick(C.frame_ns(self.frame))
        if self.frame % C.FACE_EVERY == 0:
            self.t.observe(faces)
        self.t.settle()
        self.frame += 1

    def steps(self, n, faces, primary=None):
        """`n` frames; with `primary`, that face id stays the primary and never switches in any of them."""
        for _ in range(n):
            self.step(faces)
            if primary is not None:
                assert not self.t.switched and self.t.primary_id == primary, f"frame {self.frame - 1}"

    def slot(self, i):
        return self.t.slots[i]


def test_a_running_challenger_timer_does_not_take_a_fading_primary():
    r = Run()
    both = [face(300, 200), face(1000, 260)]
    r.steps(4, both)  # B (1.3x) is born in the round of frame 2: its timer starts there and would be full at frame 62
    r.steps(20, both, 1)
    last, only = r.frame - 2, [face(1000, 260)]  # A's last round is frame 22
    r.steps(last + 44 - r.frame + 1, only, 1)
    assert (r.frame - 1, r.slot(0).state) == (last + 44, C.RAMPING)  # frame 62 is long past, A is fading
    r.step(only)
    assert (sum(s is not None for s in r.t.slots), r.t.switched, r.t.primary_id) == (1, True, 2)  # A's slot freed


def test_a_primary_that_misses_a_round_restarts_the_challenger_timer():
    r = Run()
    both = [face(300, 200), face(1000, 260)]
    r.steps(4, both)  # B's timer starts at frame 2: without the miss it is full at frame 62
    r.steps(44, both, 1)
    r.steps(2, [face(1000, 260)], 1)  # frames 48-49: A missed (held)
    assert r.slot(0).state == C.HELD
    r.steps(60, both, 1)  # A is found again in the round of frame 50; frames 50-109
    assert r.frame == 110
    r.step(both)
    assert (r.t.switched, r.t.primary_id) == (True, 2)  # 2 s after A's return


def test_a_face_crossing_a_hidden_one_keeps_its_own_track():
    r = Run()
    r.steps(4, [face(700, 300), face(1150, 300)])
    x = 1150
    for rnd in range(18):
        x -= 45
        faces = [face(700, 300), face(x, 300)]
        r.steps(2, faces[1:] if 1 <= rnd < 13 else faces, 1)
    r.steps(20, [face(700, 300), face(x, 300)], 1)
    assert [(s.id, s.box[0]) for s in r.t.slots[:2]] == [(1, 700), (2, 340)]


def test_a_primary_hidden_past_its_hold_is_still_the_primary_when_it_returns():
    r = Run()
    both = [face(300, 300), face(1000, 250)]
    r.steps(4, both)
    last = r.frame - 2
    r.steps(last + 32 - r.frame, [face(1000, 250)], 1)
    assert r.slot(0).state == C.RAMPING and r.slot(0).ramp < 1.0
    r.steps(2, both, 1)
    assert (r.slot(0).id, r.slot(0).state, r.slot(0).ramp) == (1, C.TRACKED, 1.0)


def _heads():
    """YuNet outputs with every cell empty (score 0)."""
    out = {}
    for st in (8, 16, 32):
        n = (640 // st) ** 2
        out[f"cls_{st}"], out[f"obj_{st}"] = np.zeros((1, n, 1), np.float32), np.zeros((1, n, 1), np.float32)
        out[f"bbox_{st}"] = np.zeros((1, n, 4), np.float32)
    return out


def test_a_box_with_an_empty_face_core_is_no_face():
    """Stride 8, row 45: centre y 360, height 0.76 px, so [1078, 1079) in 1080p: nothing to measure. It is dropped even
    where it outscores the real face (the engine's `decode_boxes_with_an_empty_core_are_dropped`)."""
    out = _heads()
    i = 20 * 80 + 40
    out["cls_8"][0, i, 0] = out["obj_8"][0, i, 0] = 0.9
    out["bbox_8"][0, i] = (0, 0, 1, 1)
    i = 45 * 80 + 10
    out["cls_8"][0, i, 0] = out["obj_8"][0, i, 0] = 0.95
    out["bbox_8"][0, i] = (0, 0, 1, np.log(0.095))
    faces, _ = cp.decode_faces(out)
    assert len(faces) == 1 and not cp._core_empty(faces[0][0]), faces
    _, box = cp._face_box((10 * 8, 45 * 8, np.exp(1) * 8, 0.76), 360, 640)
    assert box[3] == 1 and cp._core_empty(box)
    assert cp._core_empty((1200, 1078, 200, 1)) and cp._core_empty((0, 0, 1, 300)) and not cp._core_empty((0, 0, 2, 2))


if __name__ == "__main__":
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_")):
        fn()
        print("ok", name)
