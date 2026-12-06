//===- avgpool.cc -- global average pooling's int32 sums (the host multiplies by scale / (H*W)) -------------===//
//
// In: u8 [C/8][NPIX][8], NPIX = CVK_NPIX a multiple of 8 whose pixels beyond the real H*W are zero (49 -> 56 for
// ResNet's 7x7). Out: int32 [C/8][8]. Compile-time: CVK_NPIX, CVK_C, CVK_SYMBOL. The weights buffer is unused.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

#ifndef CVK_SYMBOL
#define CVK_SYMBOL cvk_avgpool
#endif

constexpr int NPIX = CVK_NPIX, C = CVK_C;
constexpr int CBN = C / 8;

extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict, uint8_t *__restrict out) {
  int32_t *o = (int32_t *)out;
  for (int cb = 0; cb < CBN; cb++) {
    aie::vector<int32, 64> s = aie::zeros<int32, 64>();
    for (int t = 0; t < NPIX / 8; t++) {
      aie::vector<int32, 32> lo, hi;
      cvk::widen_u8(aie::load_v<64>(in + (cb * NPIX + t * 8) * 8), lo, hi);
      s = aie::add(s, aie::concat(lo, hi));
    }
    alignas(64) int32_t tmp[64];
    aie::store_v(tmp, s);
    for (int n = 0; n < 8; n++) {
      int32_t acc = 0;
      for (int m = 0; m < 8; m++)
        acc += tmp[m * 8 + n];
      o[cb * 8 + n] = acc;
    }
  }
}
