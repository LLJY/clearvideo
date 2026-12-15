#!/usr/bin/env python3
"""Export the shipped SVDLUT backbone (ResNet-18, PPR10K retoucher c) to ONNX for the CPU/OpenVINO backend.

    cpu-venv/bin/python npu/export_resnet_onnx.py --out resnet18_svdlut.onnx [--ckpt ppr10K_c.pth]

Input: x float32 [1, 3, 224, 224] RGB in [0, 1] (NCHW). Output: feat float32 [1, 512].
The checkpoint's `backbone.model.*` tensors are torchvision resnet18's state dict with fc = Identity.
"""
import argparse
from pathlib import Path

import torch
import torchvision


def main() -> None:
    ckpt_default = Path.home() / ".cache/clearvideo/weights/svdlut/ppr10K_c.pth"
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=ckpt_default)
    a = ap.parse_args()

    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    net = torchvision.models.resnet18(weights=None)
    net.fc = torch.nn.Identity()
    net.load_state_dict({k.removeprefix("backbone.model."): v for k, v in sd.items() if k.startswith("backbone.")})
    net.eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".onnx.tmp")
    torch.onnx.export(
        net,
        (torch.zeros(1, 3, 224, 224),),
        str(tmp),
        input_names=["x"],
        output_names=["feat"],
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
    )
    tmp.replace(a.out)
    print(f"{a.out}: ResNet-18 backbone exported")


if __name__ == "__main__":
    main()
