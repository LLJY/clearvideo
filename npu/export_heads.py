#!/usr/bin/env python3
"""Export the heads of the shipped SVDLUT PPR10K retoucher (`bench/enhance_lut.SVDLUT_SHIPPED`: every non-backbone
tensor of the checkpoint, the ones `bench/enhance_lut.SVDLUT.heads` holds) to `<out>/svdlut_heads.bin` for the Rust
`cv_npu::Svdlut`.

    ~/.cache/clearvideo/venv/bin/python npu/export_heads.py --out <dir> [--ckpt <checkpoint.pth>]

Format of `svdlut_heads.bin` (all little-endian):
    offset 0   8 bytes   magic  b"CVSVDLUT"
    offset 8   u32       format version, 1
    offset 12  u32       n = number of f32 values that follow (118698)
    offset 16  n x f32   the tensors below, in this order, each contiguous row-major (C order, last index fastest)

    #   checkpoint key                                         shape
    0   gen_2d_lut.weights_generator.weight                    (10, 512)
    1   gen_2d_lut.weights_generator.bias                      (10,)
    2   gen_2d_lut.basis_luts_bank.weight                      (4824, 10)
    3   gen_2d_lut.basis_luts_bank.bias                        (4824,)
    4   gen_2d_lut_weight_bias.weights_generator.weight        (10, 512)
    5   gen_2d_lut_weight_bias.weights_generator.bias          (10,)
    6   gen_2d_lut_weight_bias.basis_luts_bank.weight          (12, 10)
    7   gen_2d_lut_weight_bias.basis_luts_bank.bias            (12,)
    8   gen_2d_bilateral.weights_generator.weight              (8, 512)
    9   gen_2d_bilateral.weights_generator.bias                (8,)
    10  gen_2d_bilateral.basis_grids_bank.weight               (5202, 8)
    11  gen_2d_bilateral.basis_grids_bank.bias                 (5202,)
    12  gen_2d_grid_weight_bias.weights_generator.weight       (8, 512)
    13  gen_2d_grid_weight_bias.weights_generator.bias         (8,)
    14  gen_2d_grid_weight_bias.basis_luts_bank.weight         (24, 8)
    15  gen_2d_grid_weight_bias.basis_luts_bank.bias           (24,)

The file is written to a temporary name, fsynced and renamed, so a reader never sees a partial file.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from enhance_lut import SVDLUT_SHIPPED_CKPT  # noqa: E402

MAGIC = b"CVSVDLUT"
VERSION = 1
CKPT = SVDLUT_SHIPPED_CKPT
NAME = "svdlut_heads.bin"

# (head prefix, bank name, generator rows, bank rows); generator input is the 512 backbone features.
HEADS = (
    ("gen_2d_lut", "basis_luts_bank", 10, 4824),
    ("gen_2d_lut_weight_bias", "basis_luts_bank", 10, 12),
    ("gen_2d_bilateral", "basis_grids_bank", 8, 5202),
    ("gen_2d_grid_weight_bias", "basis_luts_bank", 8, 24),
)


def layout() -> list[tuple[str, tuple[int, ...]]]:
    out = []
    for prefix, bank, rank, rows in HEADS:
        out += [(f"{prefix}.weights_generator.weight", (rank, 512)), (f"{prefix}.weights_generator.bias", (rank,)),
                (f"{prefix}.{bank}.weight", (rows, rank)), (f"{prefix}.{bank}.bias", (rows,))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="output directory (created if missing)")
    ap.add_argument("--ckpt", type=Path, default=CKPT, help=f"SVDLUT checkpoint (default {CKPT})")
    a = ap.parse_args()

    import torch

    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    heads = {k: v for k, v in sd.items() if not k.startswith("backbone.")}
    spec = layout()
    if set(heads) != {k for k, _ in spec}:
        sys.exit(f"{a.ckpt}: head keys differ from the expected layout: {sorted(set(heads) ^ {k for k, _ in spec})}")
    arrays = []
    for key, shape in spec:
        t = heads[key]
        if tuple(t.shape) != shape or t.dtype != torch.float32:
            sys.exit(f"{a.ckpt}: {key} is {tuple(t.shape)} {t.dtype}, expected {shape} float32")
        arrays.append(t.contiguous().numpy().astype("<f4", copy=False).ravel())
    data = np.concatenate(arrays)

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / NAME
    tmp = path.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(np.array([VERSION, data.size], "<u4").tobytes())
        f.write(data.tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(a.out, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    print(f"{path}: {data.size} f32, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
