//===- dwconv3x3.cc -- depthwise 3x3 convolution, stride 1, input already zero padded -----------------------===//
//
// CVK_ROWS output rows of CVK_W pixels (a multiple of 8) of CVK_C channels. Compile-time: CVK_W, CVK_ROWS, CVK_C,
// CVK_IN_T (uint8_t | int8_t), CVK_OUT_T (uint8_t | int8_t | int16_t), CVK_SHIFT, CVK_SYMBOL.
// In: [C/8][ROWS+2][W+2][8] (one zero row above and below, one zero pixel left and right). Out: [C/8][ROWS][W][8].
// Weights: [C/8][9][8 px][8 c] s8 (the eight taps of a block repeated for the 8 pixels of a tile), then per C/8
// block int32 bias[64], mult[64]. The channels of one block are independent lanes, so this is an elementwise MAC
// (no matrix unit): the kernel is bound by the vector MAC rate, not by the 8x8x8 mmul. Tiles are processed in
// groups of up to 4 that share each tap's weight vector.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

#ifndef CVK_SYMBOL
#define CVK_SYMBOL cvk_dwconv3x3
#endif

constexpr int W = CVK_W, ROWS = CVK_ROWS, C = CVK_C;
constexpr int PB = W / 8, CBN = C / 8, TILES = ROWS * PB;
constexpr int ROW_PIX = W + 2;

using TIn = CVK_IN_T;
using TOut = CVK_OUT_T;

template <int G>
static inline void tile_group(int cb, int t0, const TIn *__restrict x, const int8_t *__restrict w, aie::vector<int32, 64> bias,
                              aie::vector<int32, 64> mult, TOut *__restrict out) {
  const TIn *base[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    const int t = t0 + n;
    base[n] = x + ((cb * (ROWS + 2) + t / PB) * ROW_PIX + (t % PB) * 8) * 8;
  }
  aie::accum<acc32, 64> acc[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++)
    acc[n] = aie::zeros<acc32, 64>();
  AIE_LOOP_UNROLL_FULL
  for (int tap = 0; tap < 9; tap++) {
    aie::vector<int8, 64> wv = aie::load_v<64>(w + (cb * 9 + tap) * 64);
    const int off = ((tap / 3) * ROW_PIX + tap % 3) * 8;
    AIE_LOOP_UNROLL_FULL
    for (int n = 0; n < G; n++)
      acc[n] = aie::mac(acc[n], aie::vector<TIn, 64>(aie::load_unaligned_v<64>(base[n] + off)), wv);
  }
  const aie::vector<uint8, 64> nosk = aie::zeros<uint8, 64>();
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    aie::vector<int32, 64> s32 = acc[n].template to_vector<int32>(0);
    aie::vector<TOut, 64> r = cvk::requant<TOut, false>(s32, bias, mult, CVK_SHIFT, nosk, 0);
    aie::store_v(out + ((cb * TILES) + t0 + n) * 64, r);
  }
}

extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict wblob, uint8_t *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);

  const int8_t *w = (const int8_t *)wblob;
  const int32_t *aux = (const int32_t *)(wblob + CBN * 9 * 64);
  for (int cb = 0; cb < CBN; cb++) {
    aie::vector<int32, 64> bias = aie::load_v<64>(aux + cb * 128);
    aie::vector<int32, 64> mult = aie::load_v<64>(aux + cb * 128 + 64);
    int t0 = 0;
    for (; t0 + 4 <= TILES; t0 += 4)
      tile_group<4>(cb, t0, (const TIn *)in, w, bias, mult, (TOut *)out);
    if constexpr (TILES % 4 == 3)
      tile_group<3>(cb, TILES - 3, (const TIn *)in, w, bias, mult, (TOut *)out);
    if constexpr (TILES % 4 == 2)
      tile_group<2>(cb, TILES - 2, (const TIn *)in, w, bias, mult, (TOut *)out);
    if constexpr (TILES % 4 == 1)
      tile_group<1>(cb, TILES - 1, (const TIn *)in, w, bias, mult, (TOut *)out);
  }
}
