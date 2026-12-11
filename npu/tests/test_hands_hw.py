#!/usr/bin/env python3
"""Hardware comparisons for the staged hands shim. Private oracle records stay in the cache."""
from __future__ import annotations
import argparse
import ctypes as C
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hands as H
import install


class Hands:
    def __init__(self, directory):
        self.directory = install.pin(directory)
        self.lib = C.CDLL(str(self.directory / 'libcv_video_npu.so'))
        self.lib.cvv_hands_open.argtypes = [C.c_char_p, C.c_char_p, C.c_size_t]
        self.lib.cvv_hands_open.restype = C.c_void_p
        self.lib.cvv_hands_palm.argtypes = [C.c_void_p] * 4
        self.lib.cvv_hands_landmark.argtypes = [C.c_void_p] * 6
        self.lib.cvv_hands_error.argtypes = [C.c_void_p]
        self.lib.cvv_hands_error.restype = C.c_char_p
        self.lib.cvv_hands_close.argtypes = [C.c_void_p]
        err = C.create_string_buffer(512)
        self.handle = self.lib.cvv_hands_open(str(self.directory).encode(), err, len(err))
        if not self.handle:
            raise RuntimeError(err.value.decode())
        self.boxes = np.empty((1, 2016, 18), np.int16)
        self.scores = np.empty((1, 2016, 1), np.int16)
        self.outputs = [np.empty((1, n), np.float32) for n in (63, 1, 1, 63)]

    @staticmethod
    def ptr(a):
        return C.c_void_p(a.ctypes.data)

    def palm(self, x):
        rc = self.lib.cvv_hands_palm(self.handle, self.ptr(x), self.ptr(self.boxes), self.ptr(self.scores))
        if rc:
            raise RuntimeError(self.lib.cvv_hands_error(self.handle).decode())
        return self.boxes, self.scores

    def landmark(self, x):
        rc = self.lib.cvv_hands_landmark(self.handle, self.ptr(x), *(self.ptr(o) for o in self.outputs))
        if rc:
            raise RuntimeError(self.lib.cvv_hands_error(self.handle).decode())
        return self.outputs

    def close(self):
        self.lib.cvv_hands_close(self.handle)


def reference(model, image):
    q = H.QNet.load(model)
    t = q.forward(image)
    return [t[name].astype(np.int16) for name in q.graph.outputs] if model == 'palm' else q.outputs(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('reference', 'verify'))
    ap.add_argument('dir', type=Path, nargs='?')
    a = ap.parse_args()
    out = H.CACHE / 'hands-npu' / 'evaluation-ref'
    if a.command == 'reference':
        out.mkdir(parents=True, exist_ok=True)
        nets = {m: H.QNet.load(m) for m in H.FILES}
        count = 0
        for root in H.records(H.DATA, 'evaluation'):
            arrays = H.record_arrays(root)
            for model, q in nets.items():
                for name, image in H.inputs(arrays, model):
                    trace = q.forward(image)
                    vals = [trace[n].astype(np.int16) for n in q.graph.outputs] if model == 'palm' else q.outputs(trace)
                    np.savez(out / f'{root.name}-{name}.npz', image=image, model=model, **{f'out{i}': v for i, v in enumerate(vals)})
                    count += 1
            if count % 100 == 0:
                print(count, flush=True)
        print(f'{count} references', flush=True)
        return
    if a.dir is None:
        ap.error('verify requires a staged directory')
    h = Hands(a.dir)
    files = sorted(out.glob('*.npz'))
    if not files:
        raise ValueError(f'no oracle records in {out}; run reference')
    bad = {'palm': 0, 'landmark': 0}
    count = dict.fromkeys(bad, 0)
    try:
        for path in files:
            with np.load(path) as z:
                model = str(z['model'])
                outputs = h.palm(z['image']) if model == 'palm' else h.landmark(z['image'])
                count[model] += 1
                if any(not np.array_equal(v, z[f'out{i}']) for i, v in enumerate(outputs)):
                    bad[model] += 1
                    print(f'mismatch {path.name}', flush=True)
    finally:
        h.close()
    print(f'counts {count}, mismatches {bad}', flush=True)
    if any(bad.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
