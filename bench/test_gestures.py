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
    elif kind in ('peace', 'pointing', 'open', 'fist', 'heart', 'horns'):
        p[1:5, :2] = [[-60, 20], [-70, 0], [-40, 5], [-30, 20]]
        fingers = {'peace': (5, 9), 'pointing': (5,), 'open': (5, 9, 13, 17), 'horns': (5, 17)}
        if kind in fingers:
            for m in fingers[kind]:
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
    for h in (a, b):
        for i, m in enumerate((9, 13, 17), 1):
            h.points[m+1:m+4] = h.points[6:9] - [0, 12*i, 0]
    a.points[6, 1] = a.points[8, 1] - 6
    b.points[:, 0] += 40
    assert g.heart(a.points, b.points)
    b.points[:, 0] += 10
    assert not g.heart(a.points, b.points)
    assert g.candidate([(1, a)]) is None
    assert not g.heart(hand().points, hand(x=900).points)


@pytest.mark.parametrize('rate', [5, 10, 15])
def test_lasers_require_both_horns(rate):
    pair = [(1, hand('horns')), (2, hand('horns', 900))]
    assert g.candidate(pair[:1]) is None
    faces = [(600, 400, 200, 200)]
    assert g.candidate(pair, faces)[0] == ('lasers', (1, 2))
    center = g.palm_center(pair[0][1])
    assert g.candidate(pair, [[center[0]-1, center[1]-1, 2, 2]]) is None
    trigger = g.Trigger(rate)
    events = [e for i in range(rate+1) for e in trigger.observe(i*1_000_000_000//rate, pair, faces)]
    assert [e.kind for e in events] == ['lasers']


@pytest.mark.parametrize('kind', ['peace', 'horns'])
@pytest.mark.parametrize('mirror', [-1, 1])
def test_relaxed_finger_bends_and_thumb_position(kind, mirror):
    p = hand(kind).points
    for m in ((5, 9) if kind == 'peace' else (5, 17)):
        x, y = p[m, :2]
        p[m+1:m+4, :2] = [[x, y-35], [x+25, y-58], [x+40, y-74]]
    for m in ((13, 17) if kind == 'peace' else (9, 13)):
        x, y = p[m, :2]
        p[m+1:m+4, :2] = [[x, y-38], [x+16, y-70], [x+34, y-58]]
    p[1:5] = hand().points[1:5]  # an extended thumb must not prevent peace/horns
    p[:, 0] *= mirror
    assert g.gesture(p) == kind


@pytest.mark.parametrize('kind', ['thumbs_up', 'thumbs_down'])
@pytest.mark.parametrize('mirror', [-1, 1])
def test_tilted_thumb_with_a_bent_base(kind, mirror):
    p = hand(kind).points
    p[1:5, :2] = np.array([[-80, 55], [-60, 50], [-50, 75], [-25, 100]])+[500, 500]
    if kind == 'thumbs_up':
        p[1:5, 1] = 1100-p[1:5, 1]
    p[:, 0] *= mirror
    assert g.gesture(p) == kind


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
@pytest.mark.parametrize('mode', ['outage', 'rate', 'gap', 'identity', 'gesture'])
def test_hold_clearing(rate, mode):
    tr = g.Trigger(rate)
    hands = [(1, hand())]
    dt = math.ceil(1e9/rate)
    for i in range(math.ceil(.4*rate)):
        assert not tr.observe(i*dt, hands)
    t = math.ceil(.4*rate)*dt
    if mode == 'outage':
        assert not tr.observe(t, hands, valid=False)
    elif mode == 'gesture':
        assert not tr.observe(t, [(1, hand('fist'))])
    elif mode == 'rate':
        assert not tr.observe(t, hands, rate=5 if rate != 5 else 10)
    elif mode == 'identity':
        assert not tr.observe(t, [(2, hand())])
    else:
        t += 2*dt
        assert not tr.observe(t, hands)
    assert not tr.observe(t+dt, hands)


def test_face_exclusion_checks_hands_not_the_space_between_them():
    hands = [(1, hand()), (2, hand(x=900))]
    assert g.candidate(hands)[0][0] == 'fireworks'
    # A fingertip overlap is not a palm-centre overlap.
    assert g.candidate(hands[:1], [[440, 400, 1, 1]])[0] == ('thumbs_up', (1,))
    a, b = [g.palm_center(h) for _, h in hands]
    single_face = [[a[0]-1, a[1]-1, 2, 2]]
    assert g.candidate(hands[:1], single_face) is None
    assert g.candidate(hands, single_face)[0] == ('thumbs_up', (2,))
    midpoint = (a+b)/2
    mid_face = [[midpoint[0]-1, midpoint[1]-1, 2, 2]]
    assert g.candidate(hands, mid_face)[0] == ('fireworks', (1, 2))
    assert g.candidate([(2, hand('peace')), (1, hand())])[0] == ('thumbs_up', (1,))
    assert g.face_contains(a, [[*a, 1, 1]])
    assert not g.face_contains(a+[1, 0], [[*a, 1, 1]])


def test_face_excluded_hand_does_not_disable_other_hand():
    trigger = g.Trigger()
    hands = [(1, hand()), (2, hand('peace', x=900))]
    a = g.palm_center(hands[0][1])
    events = []
    for i in range(7):
        events += trigger.observe(i*100_000_000, hands, [[a[0]-1, a[1]-1, 2, 2]])
    assert [e.kind for e in events] == ['balloons']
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
    assert tr.plan(700_000_000) == (True, [])  # first frame after the missed .5 s search deadline
    assert tr.plan(1_000_000_000) == (True, [])


def test_outage_and_rate_schedule():
    tr = g.Tracker()
    tr.plan(0)
    tr.update(0, [palm()], {})
    assert tr.plan(10_000_000) is None
    assert tr.plan(70_000_000, rate=15) is not None
    tr.update(70_000_000, [], {}, outage=True)
    assert not tr.tracks and tr.trigger.pending is None
    assert tr.plan(71_000_000) is None
    assert tr.plan(137_000_000) is None
    assert tr.plan(570_000_000) == (True, [])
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


@pytest.mark.parametrize('count', [1, 2])
def test_rejected_geometry_reacquires_matching_palm(count):
    tracker = g.Tracker()
    tracker.plan(0)
    tracker.update(0, [palm(500+i*500) for i in range(count)], {})
    tracker.plan(100_000_000)
    tracker.update(100_000_000, [], {i+1: hand(x=500+i*500) for i in range(count)})
    tiny = hand()
    tiny.points[9, :2] = tiny.points[0, :2]+[2, 0]
    fresh = palm(510)
    tracker.plan(200_000_000)
    tracker.update(200_000_000, [fresh], {1: tiny, **({2: hand(x=1000)} if count == 2 else {})})
    assert not tracker.tracks[0].valid
    assert tracker.tracks[0].presence == 0
    assert tracker.tracks[0].roi == g.roi_from_palm(fresh)
    assert tracker.plan(300_000_000)[0]  # neither the high raw score nor two occupied slots stop search


@pytest.mark.parametrize('rate', [5, 10, 15])
def test_empty_search_is_two_hz(rate):
    tracker = g.Tracker(rate)
    sampled = [i for i in range(300) if tracker.plan(i*1_000_000_000//30) is not None]
    assert sampled == list(range(0, 300, 15))


@pytest.mark.parametrize('rate', [5, 10, 15])
@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('gap', ['missing', 'low_presence', 'face'])
def test_one_invalid_observation_pauses_hold(rate, count, gap):
    trigger = g.Trigger(rate)
    hands = [(i+1, hand(x=500+i*500)) for i in range(count)]
    times = [i*1_000_000_000//rate for i in range(rate*2)]
    for t in times[:2]:
        assert not trigger.observe(t, hands)
    before = trigger.elapsed
    if gap == 'missing':
        invalid, faces = hands[1:], []
    elif gap == 'low_presence':
        invalid, faces = [(1, g.Hand(hands[0][1].points, .1)), *hands[1:]], []
    else:
        center = g.palm_center(hands[0][1])
        invalid, faces = hands, [[center[0]-1, center[1]-1, 2, 2]]
    assert not trigger.observe(times[2], invalid, faces)
    assert trigger.elapsed == before and trigger.misses == 1
    assert not trigger.observe(times[3], hands)
    assert trigger.elapsed == before  # neither interval adjoining the invalid sample counts
    events = []
    for t in times[4:]:
        events += trigger.observe(t, hands)
    assert events[0].kind == ('thumbs_up' if count == 1 else 'fireworks')
    assert events[0].t >= g.HOLD_NS+2*(1_000_000_000//rate)


@pytest.mark.parametrize('rate', [5, 10, 15])
def test_two_invalid_observations_clear_hold(rate):
    trigger = g.Trigger(rate)
    hands = [(1, hand())]
    dt = math.ceil(1e9/rate)
    trigger.observe(0, hands)
    trigger.observe(dt, hands)
    trigger.observe(2*dt, [])
    assert trigger.pending is not None
    trigger.observe(3*dt, [])
    assert trigger.pending is None and trigger.elapsed == 0
    assert not trigger.observe(4*dt, hands)
    assert trigger.elapsed == 0


def test_hidden_images_are_pruned_and_duplicate_content_stays_together(tmp_path):
    for directory in ['visible', '.hidden/nested', 'visible/.ipynb_checkpoints', 'checkpoints/nested']:
        (tmp_path/directory).mkdir(parents=True)
        (tmp_path/directory/'a.png').write_bytes(b'synthetic image bytes')
    duplicate = tmp_path/'visible/b.png'
    duplicate.write_bytes(b'synthetic image bytes')
    paths = g.image_paths(tmp_path)
    assert paths == [tmp_path/'visible/a.png', duplicate]
    assert g.content_id(paths[0]) == g.content_id(paths[1])


@pytest.mark.parametrize('change', ['rate', 'limit', 'source'])
def test_golden_cache_rejects_mismatched_request(tmp_path, change):
    import json
    import golden
    source = tmp_path/'a'/'take.mjpeg'
    source.parent.mkdir()
    source.write_bytes(b'synthetic MJPEG source')
    root = tmp_path/'fixtures'
    target = root/source.stem
    target.mkdir(parents=True)
    meta = dict(complete=True, source=str(source.resolve()), source_size=source.stat().st_size,
                source_mtime_ns=source.stat().st_mtime_ns, rate=10, limit=2)
    (target/'index.json').write_text(json.dumps(meta))
    assert golden.render_gestures(source, root, rate=10, limit=2) == target
    rate, limit = (15 if change == 'rate' else 10), (1 if change == 'limit' else 2)
    if change == 'source':
        source = tmp_path/'b'/'take.mjpeg'
        source.parent.mkdir()
        source.write_bytes(b'synthetic MJPEG source')
    with pytest.raises(ValueError, match='--force'):
        golden.render_gestures(source, root, rate=rate, limit=limit)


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
    sampled, search = [], []
    for i in range(300):
        t = i*1_000_000_000//30
        plan = tracker.plan(t)
        if plan is not None:
            sampled.append(i)
            if plan[0]:
                search.append(i)
            tracker.update(t, [palm()] if i == 0 else [], {1: hand()})
    assert sampled == list(range(0, 300, 30//rate))
    # First landmark is stale after acquisition; normal 2 Hz search follows it.
    expected = [0, 30//rate] + [math.ceil((k*.5)*rate)*(30//rate) for k in range(1, 20)]
    assert search == expected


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
