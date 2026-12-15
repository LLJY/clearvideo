#!/usr/bin/env python3
"""Make a fixed-shape copy of RVM's ONNX model, so the Intel NPU can compile it.

The upstream rvm_mobilenetv3_fp32.onnx takes `downsample_ratio` as an input tensor and uses it in shape math
(ShapeOf/Cast/Concat/Expand). The NPU compiler needs every dimension to have a static upper bound, so this script:

  1. replaces the `downsample_ratio` input with a constant 0.25,
  2. fixes the input shapes to 1x3x320x512 and the four recurrent states,
  3. runs onnx-simplifier to fold the shape math.

The result computes the same alpha as the dynamic model (max difference ~1e-7).

    npu/export_rvm_static.py --in rvm_mobilenetv3_fp32.onnx --out seg/rvm_static.onnx
"""
import argparse

import numpy as np
import onnx
from onnx import numpy_helper
from onnxsim import simplify

SHAPES = {
    "src": [1, 3, 320, 512],
    "r1i": [1, 16, 40, 64],
    "r2i": [1, 20, 20, 32],
    "r3i": [1, 40, 10, 16],
    "r4i": [1, 64, 5, 8],
}
RATIO = 0.25


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, help="the upstream dynamic RVM ONNX model")
    ap.add_argument("--out", dest="dst", required=True, help="where to write the fixed-shape model")
    args = ap.parse_args()

    model = onnx.load(args.src)
    graph = model.graph

    # 1. downsample_ratio becomes a constant.
    graph.initializer.append(numpy_helper.from_array(np.array([RATIO], dtype=np.float32), name="downsample_ratio_const"))
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "downsample_ratio":
                node.input[i] = "downsample_ratio_const"
    keep = [i for i in graph.input if i.name != "downsample_ratio"]
    del graph.input[:]
    graph.input.extend(keep)

    # 2. fixed input shapes.
    for i in graph.input:
        if i.name in SHAPES:
            dims = i.type.tensor_type.shape.dim
            for k, v in enumerate(SHAPES[i.name]):
                dims[k].dim_value = v
                dims[k].dim_param = ""

    # 3. fold the shape math.
    static, ok = simplify(model, overwrite_input_shapes=SHAPES, dynamic_input_shape=False)
    if not ok:
        raise SystemExit("onnx-simplifier could not make the model static")
    onnx.save(static, args.dst)


if __name__ == "__main__":
    main()
