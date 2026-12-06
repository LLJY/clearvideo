//===- addup.cc -- YuNet's neck: out = clip(rne((a * ma + up2(b) * mb) >> shift)), all u8 -------------------===//
//
// a: [C/8][ROWS][W][8], b: [C/8][ROWS/2][W/2][8] (nearest x2: out[y][x] sees b[y/2][x/2], ONNX Resize asymmetric
// floor), stored after a at a 64-byte aligned offset. Compile-time: CVK_W (a multiple of 16), CVK_ROWS (even),
// CVK_C, CVK_SHIFT, CVK_MA, CVK_MB, CVK_SYMBOL. The weights buffer is unused.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

#ifndef CVK_SYMBOL
#define CVK_SYMBOL cvk_addup
#endif

constexpr int W = CVK_W, ROWS = CVK_ROWS, C = CVK_C;
constexpr int PB = W / 8, CBN = C / 8;
constexpr int A_BYTES = CBN * ROWS * W * 8;
constexpr int B_OFF = (A_BYTES + 63) & ~63;

extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict, uint8_t *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  const uint8_t *a = in;
  const uint8_t *b = in + B_OFF;
  alignas(64) uint8_t up[64];
  const aie::vector<int32, 64> bias = aie::zeros<int32, 64>();
  const aie::vector<int32, 64> mult = aie::broadcast<int32, 64>(CVK_MA);
  for (int cb = 0; cb < CBN; cb++)
    for (int y = 0; y < ROWS; y++)
      for (int pb = 0; pb < PB; pb++) {
        // pixels 4*pb .. 4*pb+3 of the half-resolution row, each twice (8 bytes a pixel)
        const uint64_t *src = (const uint64_t *)(b + ((cb * (ROWS / 2) + y / 2) * (W / 2) + pb * 4) * 8);
        uint64_t *dst = (uint64_t *)up;
        for (int j = 0; j < 4; j++) {
          dst[2 * j] = src[j];
          dst[2 * j + 1] = src[j];
        }
        aie::vector<uint8, 64> va = aie::load_v<64>(a + ((cb * ROWS + y) * W + pb * 8) * 8);
        aie::vector<int32, 32> a0, a1;
        cvk::widen_u8(va, a0, a1);
        aie::vector<int32, 64> a32 = aie::concat(a0, a1);
        aie::vector<uint8, 64> r = cvk::requant<uint8, true>(a32, bias, mult, CVK_SHIFT, aie::load_v<64>(up), CVK_MB);
        aie::store_v(out + ((cb * ROWS + y) * W + pb * 8) * 8, r);
      }
}
