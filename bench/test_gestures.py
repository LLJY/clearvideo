"""Hermetic C2 contract tests: procedural RGB and synthetic landmarks only."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import gestures as g


def hand(kind='thumbs_up', x=500):
    p = np.zeros((21, 3), np.float64)
    p[0, :2] = [0, 100]
    for m, xx in zip((5, 9, 13, 17), (-35, 0, 30, 55)):
        p[m:m+4, :2] = [[xx, 0], [xx, -30], [xx+5, -5], [xx+5, 15]]
    p[1:5, :2] = [[-60, 20], [-60, -20], [-60, -60], [-60, -100]]
    if kind == 'thumbs_down':
        p[1:5, 1] = [10, 50, 90, 130]
    elif kind in ('peace', 'pointing', 'open', 'fist', 'heart'):
        p[1:5, :2] = [[-60, 20], [-70, 0], [-40, 5], [-30, 20]]
        if kind in ('peace', 'pointing', 'open'):
            for m in ((5, 9) if kind == 'peace' else (5,) if kind == 'pointing' else (5, 9, 13, 17)):
                xx = p[m, 0]
                p[m:m+4, :2] = [[xx, 0], [xx, -50], [xx, -85], [xx, -120]]
    if kind == 'heart':
        p[1:5, :2] = [[-15, 20], [0, 20], [25, 20], [65, 20]]
        p[5:9, :2] = [[-35, 0], [5, -80], [40, -70], [65, -50]]
    p[:, 0] += x
    p[:, 1] += 500
    return g.Hand(p, 1.)


@pytest.mark.parametrize('kind', ['thumbs_up', 'thumbs_down', 'peace'])
@pytest.mark.parametrize('scale', [.25, 1, 2])
@pytest.mark.parametrize('mirror', [-1, 1])
def test_gestures(kind, scale, mirror):
    p = hand(kind).points
    p[:, 0] *= mirror
    p *= scale
    assert g.gesture(p) == kind


@pytest.mark.parametrize('kind', ['open', 'fist', 'pointing', 'heart'])
def test_near_misses(kind):
    h = hand(kind)
    assert g.gesture(h.points) is None
    assert g.candidate([(1, h)]) is None


def test_curled_and_sideways_thumb():
    p = hand().points
    p[4, :2] = p[2, :2]+[5, 5]
    assert g.gesture(p) is None
    p = hand().points
    p[1:5, :2] = [[400, 500], [440, 500], [480, 500], [520, 500]]
    assert g.gesture(p) is None


@pytest.mark.parametrize('kind,effect', [('thumbs_up', 'fireworks'), ('thumbs_down', 'rain'), ('peace', 'confetti')])
def test_two_hands(kind, effect):
    c = g.candidate([(2, hand(kind, 900)), (1, hand(kind))])
    assert c[0] == (effect, (1, 2))


def test_heart_allows_mcp_bend_but_not_curled_thumb():
    a = hand('heart', 500)
    a.points[1, :2] = a.points[2, :2]+[0, 40]
    b = g.Hand(a.points.copy(), 1.)
    b.points[:, 0] = 1130-b.points[:, 0]
    assert g.heart(a.points, b.points)
    a.points[4, :2] = a.points[2, :2]+[1, 1]
    assert not g.heart(a.points, b.points)


def test_heart_and_near_misses():
    a = hand('heart', 500)
    b = g.Hand(a.points.copy(), 1.)
    b.points[:, 0] = 1130-b.points[:, 0]
    assert g.heart(a.points, b.points)
    assert g.candidate([(1, a), (2, b)])[0][0] == 'hearts'
    b.points[:, 0] += 50
    assert not g.heart(a.points, b.points)
    assert g.candidate([(1, a)]) is None
    assert not g.heart(hand().points, hand(x=900).points)


@pytest.mark.parametrize('rate', [5, 10, 15])
@pytest.mark.parametrize('count,effect', [(1, 'thumbs_up'), (2, 'fireworks')])
def test_hold_and_cooldown(rate, count, effect):
    trigger = g.Trigger(rate)
    hands = [(i+1, hand(x=500+i*400)) for i in range(count)]
    events = []
    for i in range(rate*5):
        events += trigger.observe(round(i*1e9/rate), hands)
    assert [e.kind for e in events] == [effect, effect]
    assert events[0].t >= g.HOLD_NS
    assert events[0].t < g.HOLD_NS+math.ceil(1e9/rate)
    assert events[1].t >= events[0].t+g.COOLDOWN_NS+g.HOLD_NS


@pytest.mark.parametrize('rate', [5, 10, 15])
@pytest.mark.parametrize('mode', ['invalid', 'face', 'outage', 'rate', 'gap', 'identity'])
def test_hold_clearing(rate, mode):
    tr = g.Trigger(rate)
    hands = [(1, hand())]
    dt = math.ceil(1e9/rate)
    for i in range(math.ceil(.4*rate)):
        assert not tr.observe(i*dt, hands)
    t = math.ceil(.4*rate)*dt
    if mode == 'face':
        assert not tr.observe(t, hands, faces=[[400, 350, 300, 300]])
    elif mode in ('invalid', 'outage'):
        assert not tr.observe(t, hands, valid=False)
    elif mode == 'rate':
        assert not tr.observe(t, hands, rate=5 if rate != 5 else 10)
    elif mode == 'identity':
        assert not tr.observe(t, [(2, hand())])
    else:
        t += 2*dt
        assert not tr.observe(t, hands)
    assert not tr.observe(t+dt, hands)


def test_face_any_overlap_and_precedence():
    hands = [(1, hand()), (2, hand(x=900))]
    assert g.candidate(hands)[0][0] == 'fireworks'
    assert g.candidate(hands, [[440, 400, 1, 1]])[0] == ('thumbs_up', (2,))
    assert g.candidate([(2, hand('peace')), (1, hand())])[0] == ('thumbs_up', (1,))


def test_face_excluded_hand_does_not_disable_other_hand():
    trigger = g.Trigger()
    hands = [(1, hand()), (2, hand(x=900))]
    events = []
    for i in range(7):
        events += trigger.observe(i*100_000_000, hands, [[440, 400, 1, 1]])
    assert [e.kind for e in events] == ['thumbs_up']
    assert events[0].x > 800


def palm(x=500):
    p = hand(x=x).points
    return g.Palm(g.bounds(p[g.PALM_IDS]), p[g.PALM_IDS, :2], .9)


def test_pipeline_and_stale_search():
    tr = g.Tracker()
    assert tr.plan(0) == (True, [])
    assert not tr.update(0, [palm(), palm(1000)], {})
    search, crops = tr.plan(100_000_000)
    assert search and len(crops) == 2
    assert [i for i, _ in crops] == [1, 2]
    tr.update(100_000_000, [], {1: hand(), 2: hand(x=1000)})
    assert not tr.plan(200_000_000)[0]
    tr.update(200_000_000, [], {1: g.Hand(hand().points, .1), 2: g.Hand(hand(x=1000).points, .1)})
    assert tr.plan(300_000_000)[0]  # two live tracks are NOT evidence search can stop
    assert len(tr.tracks) == 2
    tr.update(300_000_000, [palm(), palm(1000)], {})
    assert [h.id for h in tr.tracks] == [1, 2]
    assert tr.plan(700_000_000) == (True, [])


def test_outage_and_rate_schedule():
    tr = g.Tracker()
    tr.plan(0)
    tr.update(0, [palm()], {})
    assert tr.plan(10_000_000) is None
    assert tr.plan(70_000_000, rate=15) is not None
    tr.update(70_000_000, [], {}, outage=True)
    assert not tr.tracks and tr.trigger.pending is None
    assert tr.plan(71_000_000) is None
    assert tr.plan(137_000_000) == (True, [])
    with pytest.raises(ValueError):
        tr.plan(1)


def test_association_preserves_ids_and_valid_roi():
    tr = g.Tracker()
    tr.plan(0)
    tr.update(0, [palm(), palm(1000)], {})
    tr.plan(100_000_000)
    tr.update(100_000_000, [palm(1000), palm()], {1: hand(), 2: hand(x=1000)})
    assert [t.id for t in tr.tracks] == [1, 2]
    assert tr.tracks[0].roi == g.roi_from_landmarks(hand().points)


def test_anchors_and_decode():
    a = g.anchors()
    assert a.shape == (2016, 2)
    np.testing.assert_allclose(a[0], [.5/24, .5/24])
    np.testing.assert_allclose(a[1152], [.5/12, .5/12])
    np.testing.assert_array_equal(a[1152:1158], np.repeat(a[1152:1153], 6, axis=0))
    boxes = np.zeros((2016, 18), np.float32)
    logits = np.full(2016, -100., np.float32)
    boxes[:2, 2:4] = [20, 30]
    logits[:2] = [2., 1.]
    found = g.decode_palms(boxes, logits, g.letterbox_coeffs())
    assert len(found) == 1  # duplicated anchor removed by plain NMS
    np.testing.assert_allclose(found[0].box[2:], [200, 300])
    assert found[0].score == pytest.approx(1/(1+math.exp(-2)))


def float_reference(src, coeff, n):
    # Independent scalar-coordinate float bilinear; deliberately no Q8 helper.
    a = coeff.astype(np.float64)/65536
    y, x = np.mgrid[:n, :n]
    pos = np.stack([x+.5, y+.5, np.ones_like(x)], -1) @ a.T - .5
    lo = np.floor(pos).astype(int)
    f = pos-lo
    out = np.zeros((n, n, 3), np.float64)
    for dy in (0, 1):
        for dx in (0, 1):
            xx, yy = lo[..., 0]+dx, lo[..., 1]+dy
            mask = (xx >= 0) & (xx < src.shape[1]) & (yy >= 0) & (yy < src.shape[0])
            out[mask] += (src[yy[mask], xx[mask]] * ((f[..., 0] if dx else 1-f[..., 0]) *
                          (f[..., 1] if dy else 1-f[..., 1]))[mask, None])
    return np.floor(out+.5).astype(np.uint8)


@pytest.mark.parametrize('theta', [0, .31, -1.2, math.pi/2])
@pytest.mark.parametrize('center', [(100.13, 90.27), (-1.25, 0), (199.5, 179.5)])
def test_fixed_sampling(theta, center):
    src = np.random.default_rng(5).integers(0, 256, (180, 200, 3), dtype=np.uint8)
    coeff = g.Roi(*center, 180.375, theta).coeffs()
    actual = g.crop224(src, coeff)
    ref = float_reference(src, coeff, 224)
    assert np.abs(actual.astype(int)-ref.astype(int)).max() <= 1


@pytest.mark.parametrize('rate', [5, 10, 15])
def test_source_cadence_does_not_drift(rate):
    tracker = g.Tracker(rate)
    sampled = [i for i in range(300) if tracker.plan(i*1_000_000_000//30) is not None]
    assert sampled == list(range(0, 300, 30//rate))


def test_sampling_integer_centres_and_boundary_rounding():
    src = np.zeros((224, 224, 3), np.uint8)
    src[:, 1::2] = 255
    np.testing.assert_array_equal(g.crop224(src, g.q16([[1, 0, 0], [0, 1, 0]])), src)
    coeff = g.q16([[1, 0, -.5], [0, 1, 0]])
    out = g.crop224(src, coeff)
    assert np.all(out[:, 1:] == 128) and np.all(out[:, 0] == 0)
    tiny = np.full((1, 1, 3), 255, np.uint8)
    assert np.all(g.crop224(tiny, g.q16([[1, 0, .5], [0, 1, .5]]))[0, 0] == 64)


def test_letterbox_and_quantization():
    coeff = g.letterbox_coeffs()
    np.testing.assert_array_equal(coeff, g.q16([[10, 0, 0], [0, 10, -420]]))
    np.testing.assert_allclose(g.map_points([[0, 42], [192, 150]], coeff), [[0, 0], [1920, 1080]])
    src = np.full((1080, 1920, 3), 73, np.uint8)
    out = g.palm_input(src, coeff)
    assert np.all(out[:42] == 0) and np.all(out[42:150] == 73) and np.all(out[150:] == 0)
    pre = np.array([[[-.1, .5, 1.1]]], np.float32)
    np.testing.assert_array_equal(g.source_u8(pre), [[[0, 128, 255]]])


def test_roi_and_landmark_mapping():
    p = palm()
    roi = g.roi_from_palm(p)
    assert roi.size == pytest.approx(max(p.box[2:])*2.6)
    assert roi.theta == pytest.approx(0)
    assert roi.cy == pytest.approx(p.box[1])
    coeff = g.Roi(500, 600, 448, .3).coeffs()
    raw = np.tile([112., 112., 10.], (21, 1))
    h = g.decode_landmarks(raw, [.9], coeff)
    np.testing.assert_allclose(h.points[0, :2], [500, 600], atol=.002)
    assert h.points[0, 2] == pytest.approx(20, abs=.001)
    tracked = g.roi_from_landmarks(hand().points)
    assert tracked.theta == pytest.approx(0)
    local = hand().points[g.ROI_IDS, :2]
    assert tracked.size == pytest.approx(np.ptp(local, axis=0).max()*2)


def test_tracked_roi_does_not_expand_with_fingertips():
    p = hand('peace').points
    original = g.roi_from_landmarks(p)
    p[[4, 8, 12, 16, 20], 1] -= 150
    assert g.roi_from_landmarks(p) == original


def test_disjoint_calibration_blocks():
    assert g.calibration_subset(0) == 'calibration'
    assert g.calibration_subset(1_999_999_999) == 'calibration'
    assert g.calibration_subset(2_000_000_000) == 'evaluation'
    assert g.calibration_subset(3_999_999_999) == 'evaluation'
    assert g.calibration_subset(4_000_000_000) == 'calibration'
    assert g.calibration_subset(3_000_000_000, 3_000_000_000) == 'evaluation'


def test_invalid_nonparticipant_does_not_reset_valid_hold():
    tr = g.Tracker()
    tr.plan(0)
    tr.update(0, [palm(), palm(1000)], {})
    events = []
    for i in range(1, 8):
        t = i*100_000_000
        tr.plan(t)
        events += tr.update(t, [], {1: hand(), 2: g.Hand(hand(x=1000).points, .01)})
    assert [e.kind for e in events] == ['thumbs_up']
    assert events[0].t == 600_000_000
