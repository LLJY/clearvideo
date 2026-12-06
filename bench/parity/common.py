"""Shared paths for the parity checks: the ports in bench/enhance_lut.py against
the upstream PyTorch code running with its own C++ kernels on CPU.

Upstream clones live in ~/.cache/clearvideo/src (bench/setup.sh), the compiled
kernels in ~/.cache/clearvideo/parity-build (build.py). The C++ sources here are
upstream's CPU kernels (Apache-2.0):
  tri3d/  Image-Adaptive-3DLUT trilinear_cpp, with data<float> -> data_ptr<float>
          so it builds against current torch
  svd/    SVDLUT kernel_code/bilateral_slicing_LUTTransform CPU path (cpu.cpp) and
          a minimal pybind module (bind.cpp)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
SRC = Path.home() / ".cache/clearvideo/src"
BUILD = Path.home() / ".cache/clearvideo/parity-build"

sys.path.insert(0, str(BENCH))
