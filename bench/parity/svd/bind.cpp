// Adapted from SVDLUT (https://github.com/WontaeaeKim/SVDLUT, commit 4759030),
// kernel_code/bilateral_slicing_LUTTransform/src/bilateral2D_slicing_LUTTransform.cpp: only the CPU forward
// binding is kept. Licensed under the Apache License 2.0 (../LICENSE-Apache-2.0); used only by the parity tests.
#include <torch/extension.h>
void TriLinearCPU2DSliceAndLUTTransformForwardLaucher(const torch::Tensor &grid, const torch::Tensor &input, const torch::Tensor &grid_weights, const torch::Tensor &grid_bias,
  const torch::Tensor &lut, const torch::Tensor &lut_weights, const torch::Tensor &lut_bias, torch::Tensor output);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tri_forward", &TriLinearCPU2DSliceAndLUTTransformForwardLaucher, "cpu fwd");
}
