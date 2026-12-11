#!/usr/bin/env python3
"""Frozen MediaPipe hand models: fp32 tensor reference, A12W12 integer oracle and held-out fidelity gates.

Activations are S12, U11 after Clip, S16 palm heads; weights S12 per output channel. Conv->Add->PReLU/Clip is
fused without an intermediate rounding. A positive and negative fixed-point numerator each combine convolution
and skip terms in int64; select by the positive numerator's sign, RNE once, then saturate. Biases use RNE too.
Palm half_pixel x2 Resize retains the signed separable numerator until one RNE /16; its scale is unchanged.
Landmark host GAP sums integers in int64 then multiplies by float32(scale / 49); Gemms use original float32
weights/biases, separately rounded float32 multiply and add in increasing input-channel order, then bias;
scalar sigmoid uses float64 exp and division, finally cast to float32.
Transport and crops come from bench/gestures.py; images are RGB u8 divided by 255 (no [-1,1] normalization).
All generated data stays under ~/.cache/clearvideo; calibrate is safe to rerun after an atomic dataset replacement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'bench'))
import oracle as O
import gestures as G

CACHE = Path.home() / '.cache/clearvideo'
BUILD = CACHE / 'npu-build'
DATA = CACHE / 'hands-calib'
FILES = {'palm': G.PALM_FILE, 'landmark': G.HAND_FILE}
HASHES = {'palm': '78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c',
          'landmark': 'db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c'}


def resize2_q(x):
    """Half_pixel, edge-clamped x2; signed numerator, no intermediate rounding."""
    def up(a, axis):
        n = a.shape[axis]
        i = np.arange(2*n)
        lo = (i-1)//2
        wt = np.where(i % 2, 3, 1)
        shape = [1]*a.ndim
        shape[axis] = 2*n
        return np.take(a, np.clip(lo, 0, n-1), axis)*wt.reshape(shape) + np.take(
            a, np.clip(lo+1, 0, n-1), axis)*(4-wt).reshape(shape)
    return O.round_shift(up(up(np.asarray(x, np.int64), -2), -1), 4)


def record_arrays(root):
    meta = json.loads((root / 'index.json').read_text())
    return {a['name']: np.fromfile(root / a['file'], dtype=a['dtype']).reshape(a['shape']) for a in meta['arrays']}


def records(data, subset):
    index = json.loads((data / 'index.json').read_text())
    if not index.get('complete'):
        raise ValueError(f'incomplete dataset: {data}')
    return [data / r['path'] for r in index['samples'] if r['subset'] == subset]


def inputs(arrays, model):
    if model == 'palm':
        return [('palm', arrays['palm_input'])] if 'palm_input' in arrays else []
    return [(k[:-6], v) for k, v in arrays.items() if k.startswith('hand') and k.endswith('_input')]


@dataclass
class Layer:
    start: int
    end: int
    x: str
    out: str
    skip: str | None = None
    act: str = ''
    slope: np.ndarray | None = None


class Graph:
    def __init__(self, model):
        import onnx
        from onnx import helper, numpy_helper, shape_inference
        self.model = model
        path = G.MODELS / FILES[model]
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[model]:
            raise ValueError(f'model hash mismatch: {path}')
        self.proto = shape_inference.infer_shapes(onnx.load(path), strict_mode=True)
        self.nodes = list(self.proto.graph.node)
        self.params = {v.name: numpy_helper.to_array(v) for v in self.proto.graph.initializer}
        self.attrs = [{a.name: helper.get_attribute_value(a) for a in n.attribute} for n in self.nodes]
        self.shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in
                       [*self.proto.graph.input, *self.proto.graph.value_info, *self.proto.graph.output]}
        self.outputs = [v.name for v in self.proto.graph.output]
        self.input = self.proto.graph.input[0].name
        users = {}
        for i, n in enumerate(self.nodes):
            for x in n.input:
                users.setdefault(x, []).append(i)
        self.layers, self.covered = {}, set()
        for i, n in enumerate(self.nodes):
            if n.op_type != 'Conv':
                continue
            l = Layer(i, i, n.input[0], n.output[0])
            u = users.get(l.out, [])
            if len(u) == 1 and self.nodes[u[0]].op_type == 'Add':
                add = self.nodes[u[0]]
                l.skip = next(x for x in add.input if x != l.out)
                l.end, l.out = u[0], add.output[0]
                u = users.get(l.out, [])
            if len(u) == 1 and self.nodes[u[0]].op_type in ('PRelu', 'Clip'):
                a = self.nodes[u[0]]
                l.act = a.op_type
                if l.act == 'PRelu':
                    l.slope = self.params[a.input[1]].reshape(-1)
                l.end, l.out = u[0], a.output[0]
            self.layers[l.end] = l
            self.covered.add(i)
            if l.skip is not None:
                self.covered.add(users[n.output[0]][0])
            self.covered.add(l.end)

    def op(self, i, t):
        import torch
        import torch.nn.functional as F
        n, a = self.nodes[i], self.attrs[i]
        xs = [t.get(k, self.params.get(k)) for k in n.input]
        x = xs[0]
        kind = n.op_type
        if kind == 'Conv':
            p = a.get('pads', [0]*4)
            xt = torch.from_numpy(np.ascontiguousarray(x))
            w = torch.from_numpy(np.array(xs[1], copy=True))
            y = F.conv2d(F.pad(xt, (p[1], p[3], p[0], p[2])), w,
                         torch.from_numpy(np.array(xs[2], copy=True)), a['strides'][0], groups=a.get('group', 1))
            return y.numpy()
        if kind == 'PRelu': return np.where(x >= 0, x, x*xs[1])
        if kind == 'Clip': return np.clip(x, xs[1], xs[2])
        if kind == 'Add': return x + xs[1]
        if kind == 'MaxPool':
            return F.max_pool2d(torch.from_numpy(np.ascontiguousarray(x)), 2, 2).numpy()
        if kind == 'Pad':
            pads = xs[1]
            return np.pad(x, tuple(zip(pads[:x.ndim], pads[x.ndim:])))
        if kind == 'Resize': return F.interpolate(torch.from_numpy(np.ascontiguousarray(x)), scale_factor=2,
                                                  mode='bilinear', align_corners=False).numpy()
        if kind == 'Transpose': return x.transpose(a['perm'])
        if kind == 'Reshape': return x.reshape(xs[1])
        if kind == 'Concat': return np.concatenate(xs, axis=a['axis'])
        if kind == 'GlobalAveragePool': return np.mean(x, axis=(-2, -1), keepdims=True, dtype=np.float32)
        if kind == 'Squeeze': return np.squeeze(x, axis=tuple(xs[1]))
        if kind == 'Gemm': return (x @ xs[1] + xs[2]).astype(np.float32)
        if kind == 'Sigmoid': return (1/(1+np.exp(-x.astype(np.float64)))).astype(np.float32)
        raise ValueError(f'unhandled node {i}: {kind}')

    def fp32(self, image):
        t = {self.input: image[None].astype(np.float32)/255}
        for i, n in enumerate(self.nodes):
            t[n.output[0]] = self.op(i, t)
        return t

    def ort(self, image):
        import onnxruntime as ort
        from onnx import helper, TensorProto
        import copy
        net = copy.deepcopy(self.proto)
        del net.graph.output[:]
        for n in self.nodes:
            net.graph.output.append(helper.make_tensor_value_info(n.output[0], TensorProto.FLOAT, self.shapes[n.output[0]]))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 6
        so.add_session_config_entry('session.intra_op.allow_spinning', '0')
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s = ort.InferenceSession(net.SerializeToString(), so, providers=['CPUExecutionProvider'])
        return dict(zip((n.output[0] for n in self.nodes), s.run(None, {self.input: image[None].astype(np.float32)/255})))


def host_gemm(x, weight, bias):
    """Deterministic f32 dot: each product and addition rounds before the next input channel."""
    x = np.asarray(x, np.float32).reshape(-1)
    out = np.zeros(weight.shape[1], np.float32)
    for k in range(x.size):
        out += x[k] * weight[k]
    return (out + bias).reshape(1, -1)


class QNet:
    def __init__(self, graph, scales, layers, meta):
        self.graph, self.scales, self.layers, self.meta = graph, scales, layers, meta

    def save(self, path):
        arrays = {f'{i}_{k}': v for i, p in self.layers.items() for k, v in p.items()}
        arrays['meta'] = np.array(json.dumps(dict(scales=self.scales, calibration=self.meta, model=self.graph.model)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, model, build=BUILD):
        with np.load(build / f'hands_{model}_q.npz', allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            layers = {}
            for k in z.files:
                if k != 'meta':
                    i, p = k.split('_', 1)
                    layers.setdefault(int(i), {})[p] = z[k].copy()
        return cls(Graph(model), meta['scales'], layers, meta['calibration'])

    def forward(self, image):
        g = self.graph
        t = {g.input: image[None]}
        for i, n in enumerate(g.nodes):
            out = n.output[0]
            if i in g.layers:
                l, p = g.layers[i], self.layers[i]
                a = g.attrs[l.start]
                pad = a.get('pads', [0]*4)
                x = np.pad(t[l.x][0], ((0, 0), (pad[0], pad[2]), (pad[1], pad[3])))
                acc = O.conv_acc(x, p['w'], a['strides'][0], 0, a.get('group', 1)) + p['bias'][:, None, None]
                pos = acc*p['mult'][:, None, None]
                neg = acc*p['negative'][:, None, None]
                if l.skip is not None:
                    sk = t[l.skip][0].astype(np.int64)
                    pos += sk*p['skip'][:, None, None]
                    neg += sk*p['skip_negative'][:, None, None]
                y = O.round_shift(np.where(pos < 0, neg, pos), int(p['shift']))
                lo, hi = int(p['lo']), int(p['hi'])
                dtype = np.uint8 if lo == 0 and hi <= 255 else np.int16 if hi > 127 else np.int8
                t[l.out] = np.clip(y, lo, hi).astype(dtype)[None]
                continue
            if i in g.covered:
                continue
            x = t[n.input[0]]
            kind = n.op_type
            if kind == 'Resize':
                t[out] = resize2_q(x).astype(x.dtype)
            elif kind == 'Add':
                p = self.layers[i]
                y = x.astype(np.int64)*p['mult'] + t[n.input[1]].astype(np.int64)*p['skip']
                bits = self.meta['activation_bits']
                t[out] = np.clip(O.round_shift(y, int(p['shift'])), -2**(bits-1), 2**(bits-1)-1).astype(
                    np.int8 if bits == 8 else np.int16)
            elif kind == 'GlobalAveragePool':
                t[out] = (x.sum(axis=(-2, -1), keepdims=True, dtype=np.int64).astype(np.float32)*
                          np.float32(self.scales[n.input[0]]/49))
            elif kind == 'Gemm':
                t[out] = host_gemm(x, g.params[n.input[1]], g.params[n.input[2]])
            elif kind == 'Sigmoid':
                t[out] = np.array([[1.0 / (1.0 + math.exp(-float(x.reshape(-1)[0])))]], np.float32)
            elif kind == 'Squeeze':
                t[out] = g.op(i, t)
            elif kind == 'MaxPool':
                # No conversion to floating point: channel-wise maximum over the four exact integers.
                t[out] = np.maximum.reduce([x[..., dy::2, dx::2] for dy in range(2) for dx in range(2)])
            else:
                t[out] = g.op(i, t)
        return t

    def outputs(self, trace):
        if self.graph.model == 'landmark':
            return [trace[k] for k in self.graph.outputs]
        return [trace[k].astype(np.float32)*np.float32(self.scales[k]) for k in self.graph.outputs]


def fixed(values):
    top = max(float(np.max(np.abs(v))) for v in values)
    shift = min(31, max(1, int(np.floor(np.log2(2**22/max(top, 1e-30))))))
    return shift, [np.rint(np.asarray(v)*2**shift).astype(np.int64) for v in values]


def quantize_weights(w, b, sx, sy, bits):
    """Per-channel S(bits) weights and accumulator-unit biases, including constant-only channels."""
    wmax = 2**(bits-1)-1
    # A zero-weight channel may still have nonzero bias: its scale must represent that constant.
    sw = np.maximum(np.max(np.abs(w), axis=(1, 2, 3))/wmax,
                    np.maximum(np.abs(b)/(sx*2**20), sy/(sx*2**26)))
    wq = np.rint(w/sw[:, None, None, None]).clip(-wmax, wmax).astype(np.int8 if bits == 8 else np.int16)
    unit = sx*sw
    return wq, np.rint(b/unit).astype(np.int64), unit


def calibrate(g, dataset, pct=99.99, activation_bits=12, weight_bits=12):
    ranges, count = {}, 0
    for root in dataset:
        for _, image in inputs(record_arrays(root), g.model):
            t = g.fp32(image)
            for k, x in t.items():
                ranges[k] = max(ranges.get(k, 1e-12), float(np.percentile(np.abs(x), pct)))
            count += 1
        if count and count % 50 == 0:
            print(f'{g.model}: {count} calibration inputs', flush=True)
    if not count: raise ValueError(f'no {g.model} calibration inputs')
    scale, params = {g.input: 1/255}, {}
    # The two stride heads must share their output unit before concatenation.
    heads = {'boxes': [], 'scores': []}
    for i, l in g.layers.items():
        if g.model == 'palm' and l.start in (98, 101, 116, 120):
            heads['boxes' if l.start in (98, 116) else 'scores'].append(l.out)
    for group in heads.values():
        for k in group: ranges[k] = max(ranges[n] for n in group)
    for i, n in enumerate(g.nodes):
        out, kind = n.output[0], n.op_type
        if i in g.layers:
            l = g.layers[i]
            cn = g.nodes[l.start]
            w, b = (g.params[k].astype(np.float64) for k in cn.input[1:])
            signed = (-2**(activation_bits-1), 2**(activation_bits-1)-1)
            lo, hi = ((0, 255 if activation_bits == 8 else signed[1]) if l.act == 'Clip' else
                      (-32768, 32767) if l.start in (98, 101, 116, 120) and g.model == 'palm' else signed)
            sy = (min(6., ranges[l.out])/hi if lo == 0 else ranges[l.out]/hi)
            scale[l.out] = sy
            wq, bias, unit = quantize_weights(w, b, scale[l.x], sy, weight_bits)
            slope = l.slope.astype(np.float64) if l.slope is not None else np.ones(len(b))
            sm = scale[l.skip]/sy if l.skip else 0.
            shift, vals = fixed([unit/sy, unit/sy*slope, np.broadcast_to(sm, b.shape), sm*slope])
            params[i] = dict(w=wq, bias=bias, mult=vals[0], negative=vals[1],
                             skip=vals[2], skip_negative=vals[3], shift=np.array(shift), lo=np.array(lo), hi=np.array(hi))
        elif i not in g.covered:
            if kind == 'Add':
                scale[out] = ranges[out]/(2**(activation_bits-1)-1)
                shift, vals = fixed([scale[n.input[0]]/scale[out], scale[n.input[1]]/scale[out]])
                params[i] = dict(shift=np.array(shift), mult=vals[0], skip=vals[1])
            elif kind == 'Concat':
                assert scale[n.input[0]] == scale[n.input[1]], 'head scale mismatch'
                scale[out] = scale[n.input[0]]
            elif kind not in ('GlobalAveragePool', 'Gemm', 'Sigmoid', 'Squeeze'):
                scale[out] = scale[n.input[0]]
    return QNet(g, scale, params, dict(inputs=count, percentile=pct, model_sha256=HASHES[g.model],
                                     activation_bits=activation_bits, weight_bits=weight_bits))


def check(args):
    for model in ('palm', 'landmark'):
        g = Graph(model)
        image = next(x for root in records(args.data, 'calibration') for _, x in inputs(record_arrays(root), model))
        ref, got = g.ort(image), g.fp32(image)
        worst = 0.
        for i, n in enumerate(g.nodes):
            x, y = ref[n.output[0]], got[n.output[0]]
            err = float(np.max(np.abs(x-y)))
            worst = max(worst, err)
            print(f'{model} {i:3d} {n.op_type:18s} max_abs {err:.8g}')
            if not np.allclose(x, y, atol=1e-3, rtol=1e-4):
                raise AssertionError(f'{model} node {i}: fp32 tensor mismatch ({err})')
        print(f'{model}: every tensor passes; worst abs {worst:.8g}', flush=True)


def quality(args):
    nets = {m: QNet.load(m, args.build) for m in FILES}
    found = matched = extra = hands = agrees = 0
    error = distance = relative_error = 0.
    for root in records(args.data, 'evaluation'):
        arrays = record_arrays(root)
        for model, q in nets.items():
            for name, image in inputs(arrays, model):
                out = q.outputs(q.forward(image))
                if model == 'palm':
                    pc = arrays['palm_coeffs']
                    ref = G.decode_palms(arrays['palm_boxes'], arrays['palm_scores'], pc)
                    got = G.decode_palms(out[0], out[1], pc)
                    # Maximum-cardinality bipartite matching, not greedy IoU assignment.
                    edges = [[j for j, r in enumerate(ref) if G.iou(p.box, r.box) >= .5] for p in got]
                    owners = {}
                    def match(i, seen):
                        for j in edges[i]:
                            if j in seen: continue
                            seen.add(j)
                            if j not in owners or match(owners[j], seen):
                                owners[j] = i
                                return True
                        return False
                    n = sum(match(i, set()) for i in range(len(got)))
                    found += len(ref); matched += n; extra += len(got)-n
                else:
                    ref = arrays[name+'_raw0'].reshape(21, 3)
                    got = out[0].reshape(21, 3)
                    point_error = float(np.linalg.norm(got-ref, axis=1).mean())
                    palm_distance = G.palm_size(ref)
                    error += point_error
                    distance += palm_distance
                    relative_error += point_error / max(palm_distance, 1e-30)
                    coeffs = arrays[name+'_coeffs']
                    ref_points = G.decode_landmarks(ref, 1., coeffs).points
                    got_points = G.decode_landmarks(got, 1., coeffs).points
                    agrees += G.gesture(got_points) == G.gesture(ref_points)
                    hands += 1
    result = dict(fp32_palms=found, matched=matched, extra=extra, recall=matched/max(found, 1),
                  extra_fraction=extra/max(found, 1), hands=hands, mean_error_px=error/max(hands, 1),
                  mean_palm_px=distance/max(hands, 1), relative_landmark_error=relative_error/max(hands, 1),
                  gesture_agreement=agrees/max(hands, 1))
    result['pass'] = bool(found and hands and result['recall'] >= .95 and result['extra_fraction'] <= .02 and
                          result['relative_landmark_error'] <= .02 and result['gesture_agreement'] >= .98)
    print(json.dumps(result, indent=2), flush=True)
    if not result['pass']: sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('check', 'calibrate', 'quality'))
    ap.add_argument('--data', type=Path, default=DATA)
    ap.add_argument('--build', type=Path, default=BUILD)
    ap.add_argument('--percentile', type=float, default=99.99)
    ap.add_argument('--activation-bits', type=int, choices=(8, 12, 16), default=12)
    ap.add_argument('--weight-bits', type=int, choices=(8, 12, 16), default=12)
    args = ap.parse_args()
    if args.command == 'check': check(args)
    elif args.command == 'quality': quality(args)
    else:
        dataset = records(args.data, 'calibration')
        for model in FILES:
            q = calibrate(Graph(model), dataset, args.percentile, args.activation_bits, args.weight_bits)
            path = args.build / f'hands_{model}_q.npz'
            q.save(path)
            print(f'{model}: {q.meta["inputs"]} inputs -> {path}', flush=True)


if __name__ == '__main__':
    main()
