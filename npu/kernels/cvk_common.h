//===- cvk_common.h -- ClearVideo integer kernels: shared layouts and the requantize epilogue --------------===//
//
// Activations are [C/8][H][W][8] bytes (channel blocks of 8 interleaved per pixel), u8 or s8 (s16 for YuNet's
// head outputs). Weights are [OC/8][IC/8][tap][8 ic][8 oc] s8, the B operand of an 8x8x8 mmul. Per output channel
// block the aux array holds bias[8] and mult[8], each pre-replicated for the 8 pixels of an accumulator
// (int32 [64] twice). Arithmetic is the oracle's (npu/oracle.py `requant`):
//
//   y = clip(rne_shift((acc + bias[c]) * mult[c] [+ skip * skip_mult], SHIFT), lo, hi)
//
// rne_shift is the round-half-to-even right shift (conv_even), the clip is the saturation of the output type.
//
//===------------------------------------------------------------------------------------------------------===//
#pragma once

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

namespace cvk {

constexpr int PIX = 8; // pixels per accumulator tile (mmul M)
constexpr int CB = 8;  // channels per block (mmul K and N)
constexpr int TILE = PIX * CB;

template <typename T> using vec = aie::vector<T, TILE>;

// 64 u8 lanes -> 32+32 int32 lanes (zero extended)
static inline void widen_u8(const aie::vector<uint8, TILE> &v, aie::vector<int32, 32> &lo, aie::vector<int32, 32> &hi) {
  aie::vector<uint16, TILE> w = aie::unpack(v);
  aie::vector<uint32, 32> a = aie::unpack(w.template extract<32>(0));
  aie::vector<uint32, 32> b = aie::unpack(w.template extract<32>(1));
  lo = a.template cast_to<int32>();
  hi = b.template cast_to<int32>();
}

// Requantize one 8x8 tile. `acc` is the exact int32 sum; bias and mult are the tile-replicated aux vectors.
// SKIP: add skip[tile] * skip_mult (a u8 residual operand) before the shift.
template <typename TOut, bool SKIP>
static inline aie::vector<TOut, TILE> requant(const aie::vector<int32, TILE> &acc, const aie::vector<int32, TILE> &bias,
                                              const aie::vector<int32, TILE> &mult, int shift,
                                              const aie::vector<uint8, TILE> &skip, int32_t skip_mult) {
  aie::vector<int32, TILE> a = aie::add(acc, bias);
  aie::vector<int32, 32> a0 = a.template extract<32>(0), a1 = a.template extract<32>(1);
  aie::accum<acc64, 32> p0 = aie::mul(a0, mult.template extract<32>(0));
  aie::accum<acc64, 32> p1 = aie::mul(a1, mult.template extract<32>(1));
  if constexpr (SKIP) {
    aie::vector<int32, 32> s0, s1;
    widen_u8(skip, s0, s1);
    aie::vector<int32, 32> m = aie::broadcast<int32, 32>(skip_mult);
    p0 = aie::mac(p0, s0, m);
    p1 = aie::mac(p1, s1, m);
  }
  aie::vector<TOut, 32> r0 = p0.template to_vector<TOut>(shift);
  aie::vector<TOut, 32> r1 = p1.template to_vector<TOut>(shift);
  return aie::concat(r0, r1);
}

} // namespace cvk
