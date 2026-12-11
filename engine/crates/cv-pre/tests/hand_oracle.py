"""Runtime-only images; C2 oracle outputs never enter the repository."""
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'bench'))
import gestures as g

out = Path(sys.argv[1])
cases = []

def source(name, pre):
    pre = np.asarray(pre, np.float16).astype(np.float32)
    pre.tofile(out / (name + '.src'))
    return pre

def case(name, src_name, pre, coeff, palm=False, expected=None):
    actual = (g.palm_input if palm else g.crop224)(g.source_u8(pre), coeff)
    if expected is not None:
        np.testing.assert_array_equal(actual, expected)
    actual.tofile(out / (name + '.out'))
    cases.append(dict(name=name, source=src_name, w=pre.shape[1], h=pre.shape[0], coeff=coeff.tolist(), palm=palm))

pre = source('synthetic', np.random.default_rng(5).uniform(-.1, 1.1, (180, 200, 3)))
for theta in (0, .31, -1.2, math.pi/2):
    for center in ((100.13, 90.27), (-1.25, 0), (199.5, 179.5)):
        case('case' + str(len(cases)), 'synthetic', pre, g.Roi(*center, 180.375, theta).coeffs())
case('letterbox', 'synthetic', pre, g.letterbox_coeffs(200, 180), palm=True)
for coeff in ([[1, 0, 0], [0, 1, 0]], [[1, 0, -.5], [0, 1, 0]],
              [[1, 0, 127/65536], [0, 1, 128/65536]],
              [[1, 0, 65408/65536], [0, 1, 65409/65536]]):
    case('case' + str(len(cases)), 'synthetic', pre, g.q16(coeff))
for v in (-2147483648, 2147483647):
    case('extreme' + str(v), 'synthetic', pre, np.full((2, 3), v, np.int32))
tiny = source('tiny', np.ones((1, 1, 3)))
case('quarter', 'tiny', tiny, g.q16([[1, 0, .5], [0, 1, .5]]))

# Recreate the first three sampled frames of the take with its shipped temporal pre-chain,
# feeding decoded observations back (no model inference). Check recorded bytes as well as the live sampler.
root = Path.home() / '.cache/clearvideo/golden-gestures/gestures'
index = json.loads((root / 'index.json').read_text())
assert index['complete']
tracker = g.Tracker(index['rate'])
stream = g.frames(index['source'], rate=index['rate'], limit=3, tracker=tracker)
try:
    for k, (t, rgb, faces, plan) in enumerate(stream):
        record = index['samples'][k]
        assert t == record['t']
        name = 'take' + str(k)
        pre = source(name, rgb.astype(np.float32) / 255)
        for entry in index['arrays']:
            if entry['frame'] != k or not entry['name'].endswith('_coeffs'):
                continue
            coeff = np.fromfile(root / entry['file'], np.int32).reshape(2, 3)
            expected = np.fromfile(root / entry['file'].replace('_coeffs', '_input'), np.uint8)
            palm = entry['name'].endswith('/palm_coeffs')
            size = 192 if palm else 224
            case(name + entry['name'].split('/')[-1], name, pre, coeff, palm, expected.reshape(size, size, 3))
        palms = [g.Palm(np.array(p['box']), np.array(p['keypoints']), p['score']) for p in record['palms']]
        hands = {h['id']: g.Hand(np.array(h['points']), h['presence']) for h in record['hands']}
        tracker.update(t, palms, hands, record['faces'])
finally:
    stream.close()
(out / 'cases.json').write_text(json.dumps(cases))
