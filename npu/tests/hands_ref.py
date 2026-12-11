#!/usr/bin/env python3
"""Generate private integer-oracle records for the Rust hardware test."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hands as H

OUT = H.CACHE / 'hands-npu' / 'rust-ref'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for model in H.FILES:
        q = H.QNet.load(model)
        for root in H.records(H.DATA, 'evaluation'):
            found = H.inputs(H.record_arrays(root), model)
            if found:
                image = found[0][1]
                break
        else:
            raise ValueError(f'no {model} evaluation input')
        trace = q.forward(image)
        image.tofile(OUT / f'{model}-input.bin')
        values = [trace[k].astype('<i2') for k in q.graph.outputs] if model == 'palm' else q.outputs(trace)
        for i, value in enumerate(values):
            np.asarray(value, dtype='<i2' if model == 'palm' else '<f4').tofile(OUT / f'{model}-{i}.bin')
        print(f'{model}: {root}', flush=True)


if __name__ == '__main__':
    main()
