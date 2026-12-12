#!/usr/bin/env python3
"""Compare offline --dump-hands against independently scheduled integer Python inference.

Use the same look rate for --rate. --records is the offline output's .jsonl and --inputs is its --dump-hands DIR.
The engine supplies only the pre-chain's quantized source and latest YuNet boxes; Python independently plans,
samples that source, runs npu/hands.py's integer models, tracks and triggers. No engine model output is reused.
Generated sources and model inputs stay outside the repository.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / 'bench'), str(ROOT / 'npu')]
import numpy as np
import torch
import gestures as G
from hands import QNet


def compare(records, inputs, build, rate):
    torch.set_num_threads(6)
    tracker = G.Tracker(rate)
    palm, hand = [QNet.load(model, build) for model in ('palm', 'landmark')]
    events, samples, searches, crops_count = [], 0, 0, 0
    completed = {r['hands']['observed_frame']: r['hands'] for r in records if r['hands']['observed_frame'] is not None}
    max_anchor_error = 0.
    for record in records:
        frame = record['frame']
        t = frame * 1_000_000_000 // 30
        plan = tracker.plan(t)
        engine = record['hands']
        assert engine['sampled'] == (plan is not None), f'frame {frame}: sample schedule differs'
        if plan is None:
            continue
        observed = completed[frame]
        search, crops = plan
        assert engine['search'] == search, f'frame {frame}: search schedule differs'
        src = np.fromfile(inputs / f'pre_{frame:06}.rgb', np.uint8).reshape(G.H, G.W, 3)
        palms, observations = [], {}
        if search:
            coeff = G.letterbox_coeffs()
            image = G.palm_input(src, coeff)
            gpu = np.fromfile(inputs / f'palm_{frame:06}.rgb', np.uint8).reshape(image.shape)
            assert np.array_equal(image, gpu), f'frame {frame}: palm preprocessing differs'
            raw = palm.outputs(palm.forward(image))
            boxes = next(a for a in raw if a.size == 2016 * 18)
            logits = next(a for a in raw if a.size == 2016)
            palms = G.decode_palms(boxes, logits, coeff)
            searches += 1
        assert len(crops) == len(engine['crops']), f'frame {frame}: crop count differs'
        for i, (ident, coeff) in enumerate(crops):
            got = observed['observations'][i]
            assert engine['crops'][i] == {k: got[k] for k in ('id', 'coeffs')}, f'frame {frame}: dispatched crop differs'
            assert got['id'] == ident, f'frame {frame}: track id differs'
            assert np.array_equal(coeff, got['coeffs']), f'frame {frame}: Q16 crop coefficients differ'
            image = G.crop224(src, coeff)
            gpu = np.fromfile(inputs / f'crop_{frame:06}_{i}.rgb', np.uint8).reshape(image.shape)
            assert np.array_equal(image, gpu), f'frame {frame}: landmark preprocessing differs'
            raw = hand.outputs(hand.forward(image))
            observations[ident] = G.decode_landmarks(raw[0], raw[1], coeff)
            assert abs(observations[ident].presence - got['presence']) < 1e-6, f'frame {frame}: presence differs'
            assert G.gesture(observations[ident].points) == got['gesture'], f'frame {frame}: gesture differs'
            crops_count += 1
        faces = observed['faces']
        emitted = tracker.update(t, palms, observations, faces)
        expected = [] if observed['event'] is None else [observed['event']]
        assert len(emitted) == len(expected), f'frame {frame}: events differ: Python {emitted}, engine {expected}'
        for a, b in zip(emitted, expected):
            a = asdict(a)
            assert (a['kind'], a['t']) == (b['kind'], b['t']), f'frame {frame}: kind/time differs'
            error = max(abs(a['x'] - b['x']), abs(a['y'] - b['y']))
            assert error <= 1., f'frame {frame}: anchor error {error} px'
            max_anchor_error = max(max_anchor_error, error)
            events.append(dict(frame=frame, **a))
        assert [h.id for h in tracker.tracks] == [h['id'] for h in observed['tracks']], f'frame {frame}: tracks differ'
        samples += 1
        if samples % 50 == 0:
            print(f'{samples} samples, frame {frame}, {len(events)} events', flush=True)
    return dict(frames=len(records), samples=samples, searches=searches, crops=crops_count,
                events=events, max_anchor_error_px=max_anchor_error, passed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--build', type=Path, required=True, help='directory holding hands_{palm,landmark}_q.npz')
    p.add_argument('--rate', type=int, choices=(5, 10, 15), default=10)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    records = [json.loads(line) for line in args.records.read_text().splitlines()]
    result = compare(records, args.inputs, args.build, args.rate)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
