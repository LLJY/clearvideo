//===- conv1x1.cc -- 1x1 convolution (also the ResNet stem as a GEMM over im2col'd pixels) -------------------===//
//
// One row of CVK_W pixels: in [IC/8][W][8], out [OC/8][W][8]. Compile-time: CVK_W (multiple of 8), CVK_IC,
// CVK_OC (multiples of 8), CVK_IN_T (uint8_t | int8_t), CVK_OUT_T (uint8_t | int8_t | int16_t), CVK_SHIFT,
// optionally CVK_SKIP with CVK_SKIP_MULT (a u8 residual tensor of the output's shape, stored after the input and
// added before the shift), CVK_SYMBOL. Weights blob: [OC/8][IC/8][8 ic][8 oc] s8, then per OC/8 block int32
// bias[64], mult[64]. Pixel tiles are processed in groups of up to 4 that share each weight vector.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

#ifndef CVK_SYMBOL
#define CVK_SYMBOL cvk_conv1x1
#endif
#ifndef CVK_SKIP
#define CVK_SKIP 0
#endif
#ifndef CVK_SKIP_MULT
#define CVK_SKIP_MULT 0
#endif

constexpr int W = CVK_W, IC = CVK_IC, OC = CVK_OC;
constexpr int PB = W / 8, ICB = IC / 8, OCB = OC / 8;

using TIn = CVK_IN_T;
using TOut = CVK_OUT_T;
using MMUL = aie::mmul<8, 8, 8, TIn, int8>;

template <int G>
static inline void tile_group(int ob, int pb, const TIn *__restrict in, const int8_t *__restrict w,
                              aie::vector<int32, 64> bias, aie::vector<int32, 64> mult, const uint8_t *__restrict skip,
                              TOut *__restrict out) {
  MMUL acc[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++)
    acc[n] = MMUL();
  const TIn *a = in + pb * 64;
  const int8_t *b = w + ob * ICB * 64;
  // The software-pipelined loop miscompiles for 2 or 3 trips (measured: IC 16 and 24 are wrong for G = 2, bit-exact
  // at 1 and from 4 trips on), so short channel counts are unrolled instead.
  if constexpr (ICB < 4) {
    AIE_LOOP_UNROLL_FULL
    for (int ib = 0; ib < ICB; ib++) {
      aie::vector<int8, 64> bw = aie::load_v<64>(b + ib * 64);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++)
        acc[n].mac(aie::load_v<64>(a + ib * W * 8 + n * 64), bw);
    }
  } else {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_NO_UNROLL
    for (int ib = 0; ib < ICB; ib++) {
      aie::vector<int8, 64> bw = aie::load_v<64>(b + ib * 64);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++)
        acc[n].mac(aie::load_v<64>(a + ib * W * 8 + n * 64), bw);
    }
  }
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    aie::vector<int32, 64> s32 = acc[n].template to_vector<int32>(0);
    aie::vector<uint8, 64> sk = aie::zeros<uint8, 64>();
    if (CVK_SKIP)
      sk = aie::load_v<64>(skip + ob * W * 8 + (pb + n) * 64);
    aie::vector<TOut, 64> r = cvk::requant<TOut, CVK_SKIP != 0>(s32, bias, mult, CVK_SHIFT, sk, CVK_SKIP_MULT);
    aie::store_v(out + ob * W * 8 + (pb + n) * 64, r);
  }
}

extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict wblob, uint8_t *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  const uint8_t *skip = in + IC * W; // the residual operand follows the input

  const int8_t *w = (const int8_t *)wblob;
  const int32_t *aux = (const int32_t *)(wblob + OCB * ICB * 64);
  for (int ob = 0; ob < OCB; ob++) {
    aie::vector<int32, 64> bias = aie::load_v<64>(aux + ob * 128);
    aie::vector<int32, 64> mult = aie::load_v<64>(aux + ob * 128 + 64);
    int pb = 0;
    for (; pb + 4 <= PB; pb += 4)
      tile_group<4>(ob, pb, (const TIn *)in, w, bias, mult, skip, (TOut *)out);
    if constexpr (PB % 4 == 3)
      tile_group<3>(ob, PB - 3, (const TIn *)in, w, bias, mult, skip, (TOut *)out);
    if constexpr (PB % 4 == 2)
      tile_group<2>(ob, PB - 2, (const TIn *)in, w, bias, mult, skip, (TOut *)out);
    if constexpr (PB % 4 == 1)
      tile_group<1>(ob, PB - 1, (const TIn *)in, w, bias, mult, skip, (TOut *)out);
  }
}
