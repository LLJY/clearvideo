//===- maxpool.cc -- max pooling, stride 2, window 2 (no padding) or 3 (zero padded by the caller) ----------===//
//
// Works on the quantized values (max commutes with the monotone quantizer); the zero padding equals -inf padding
// because the inputs are >= 0 (u8; s8 inputs are only used with CVK_K=2). Compile-time: CVK_W (multiple of 8),
// CVK_ROWS, CVK_C, CVK_K (2|3), CVK_T (uint8_t | int8_t), CVK_SYMBOL.
// In: [C/8][IN_ROWS][2][PLANE][8], every row split into its even then odd columns (as the stride-2 conv):
//   K=3: IN_ROWS = 2*ROWS+1, PLANE = W+1 (padded: one zero row above, one zero pixel left)
//   K=2: IN_ROWS = 2*ROWS,   PLANE = W
// Out: [C/8][ROWS][W][8].
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

#ifndef CVK_SYMBOL
#define CVK_SYMBOL cvk_maxpool
#endif

constexpr int W = CVK_W, ROWS = CVK_ROWS, C = CVK_C, K = CVK_K;
constexpr int PB = W / 8, CBN = C / 8;
constexpr int IN_ROWS = K == 3 ? 2 * ROWS + 1 : 2 * ROWS;
constexpr int PLANE = K == 3 ? W + 1 : W;

extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict, uint8_t *__restrict out) {
  using T = CVK_T;
  const T *x = (const T *)in;
  for (int cb = 0; cb < CBN; cb++)
    for (int y = 0; y < ROWS; y++)
      for (int pb = 0; pb < PB; pb++) {
        aie::vector<T, 64> m;
        for (int dy = 0; dy < K; dy++)
          for (int dx = 0; dx < K; dx++) {
            aie::vector<T, 64> a = aie::load_unaligned_v<64>(
                x + ((cb * IN_ROWS + 2 * y + dy) * 2 * PLANE + (dx & 1) * PLANE + pb * 8 + (dx >> 1)) * 8);
            m = (dy == 0 && dx == 0) ? a : aie::max(m, a);
          }
        aie::store_v((T *)out + ((cb * ROWS + y) * W + pb * 8) * 8, m);
      }
}
