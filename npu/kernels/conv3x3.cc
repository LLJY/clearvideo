//===- conv3x3.cc -- dense 3x3 convolution, stride 1 or 2, input already zero padded ----------------------===//
//
// CVK_ROWS output rows of CVK_W pixels per call (CVK_W a multiple of 8). Compile-time: CVK_W, CVK_ROWS, CVK_IC,
// CVK_OC, CVK_STRIDE (1|2), CVK_IN_T, CVK_OUT_T, CVK_SHIFT, optionally CVK_SKIP + CVK_SKIP_MULT (a u8 residual of the
// output's shape, 64-byte aligned after the input), CVK_SYMBOL.
//
// Input layouts (the caller zero-pads: one row above and below, one pixel left and right):
//   stride 1: [IC/8][ROWS+2][W+2][8]
//   stride 2: [IC/8][2*ROWS+1][2][W+1][8]  every padded row holds the even padded columns, then the odd ones
// Tap (dy, dx) of output pixel x reads padded column x+dx (stride 1) or the plane dx%2 at index x+dx/2 (stride 2).
// Weights: [OC/8][IC/8][9][8 ic][8 oc] s8, then per OC/8 block int32 bias[64], mult[64]. Out: [OC/8][ROWS][W][8].
//
// Weight-streaming mode (CVK_PART=1), for layers whose weights do not fit the tile: one call handles one block of
// 8 output channels and CVK_IC input channels (a chunk of the layer's IC), and the sums of the chunks carry in an
// int32 buffer. ABI: f(in, w, aux, part, out, ob). CVK_FROM_ACC: start from part[ob] instead of zero; CVK_TO_ACC:
// store the sums to part[ob] instead of requantizing to out[ob]; aux holds the bias/mult tiles of all blocks
// (ob selects the 512-byte entry). The sums are exact int32, so any chunking gives the single-shot result.
//
// Tap-expanded input (CVK_TAPX=1): the three horizontal taps of every padded row come as three aligned copies,
// [IC/8][IN_ROWS][3][W][8], copy dx holding the pixels the tap reads (stride 1: padded column x+dx; stride 2: plane
// dx%2 at index x+dx/2). Every vector load is then 64-byte aligned, which the plain layout cannot offer for dx != 0
// (the unaligned load costs about three times as much). The producer's DMA writes the copies; the kernel is
// otherwise identical and bit-exact with the plain layout.
//
// CVK_VALID_W (default W): when the real row is narrower than the tile row (ResNet's 7-pixel layer 4 runs as W=8),
// the output pixels at x >= VALID_W are written as zero, so the next layer reads them as its zero padding.
//
// Pixel tiles (8 pixels x 8 channels) are processed in groups of up to 4 that share each weight vector.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

#ifndef CVK_SYMBOL
#define CVK_SYMBOL cvk_conv3x3
#endif
#ifndef CVK_SKIP
#define CVK_SKIP 0
#endif
#ifndef CVK_SKIP_MULT
#define CVK_SKIP_MULT 0
#endif
#ifndef CVK_VALID_W
#define CVK_VALID_W CVK_W
#endif
#ifndef CVK_PART
#define CVK_PART 0
#endif
#ifndef CVK_TAPX
#define CVK_TAPX 0
#endif
#ifndef CVK_FROM_ACC
#define CVK_FROM_ACC 0
#endif
#ifndef CVK_TO_ACC
#define CVK_TO_ACC 0
#endif

constexpr int W = CVK_W, ROWS = CVK_ROWS, IC = CVK_IC, OC = CVK_OC, STRIDE = CVK_STRIDE;
constexpr int PB = W / 8, ICB = IC / 8, OCB = OC / 8;
constexpr int TILES = ROWS * PB;
constexpr int IN_ROWS = STRIDE == 1 ? ROWS + 2 : 2 * ROWS + 1;
constexpr int PLANE = STRIDE == 1 ? W + 2 : W + 1; // pixels per padded row (per parity plane for stride 2)
constexpr int ROW_PIX = STRIDE == 1 ? PLANE : 2 * PLANE;
constexpr int IN_BLK = CVK_TAPX ? IN_ROWS * 3 * W * 8 : IN_ROWS * ROW_PIX * 8; // elements of one 8-channel block
constexpr int IN_BYTES = ICB * IN_BLK;
constexpr int SKIP_OFF = (IN_BYTES + 63) & ~63;
constexpr int TILE_ELEMS = 64;

using TIn = CVK_IN_T;
using TOut = CVK_OUT_T;
using MMUL = aie::mmul<8, 8, 8, TIn, int8>;

// element offset (in TIn) of tap (dy, dx) relative to the tile's first pixel of input-channel block 0
constexpr int tap_off(int tap) {
  if (CVK_TAPX)
    return ((tap / 3) * 3 + tap % 3) * W * 8;
  return STRIDE == 1 ? ((tap / 3) * ROW_PIX + tap % 3) * 8
                     : ((tap / 3) * ROW_PIX + ((tap % 3) & 1) * PLANE + ((tap % 3) >> 1)) * 8;
}

// G tiles starting at flat tile index t0 (tile t = row t / PB, pixel block t % PB).
template <int G>
static inline void tile_group(int t0, const TIn *__restrict x, const int8_t *__restrict wb, const int32_t *__restrict aux,
                              int32_t *__restrict part, const uint8_t *__restrict skip, TOut *__restrict out, int ob) {
  const TIn *base[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    const int t = t0 + n, y = t / PB, pb = t % PB;
    if (CVK_TAPX)
      base[n] = x + (y * STRIDE * 3 * W + pb * 8) * 8;
    else
      base[n] = STRIDE == 1 ? x + (y * ROW_PIX + pb * 8) * 8 : x + ((2 * y) * ROW_PIX + pb * 8) * 8;
  }
  MMUL acc[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    if (CVK_FROM_ACC) {
      aie::accum<acc32, 64> carried;
      carried.from_vector(aie::load_v<64>(part + (t0 + n) * TILE_ELEMS), 0);
      acc[n] = carried;
    } else {
      acc[n] = MMUL();
    }
  }
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_NO_UNROLL
  for (int ib = 0; ib < ICB; ib++) {
    const int8_t *wi = wb + ib * 9 * 64;
    const int in_blk = ib * IN_BLK;
    AIE_LOOP_UNROLL_FULL
    for (int tap = 0; tap < 9; tap++) {
      aie::vector<int8, 64> bw = aie::load_v<64>(wi + tap * 64);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++)
        acc[n].mac(CVK_TAPX ? aie::load_v<64>(base[n] + in_blk + tap_off(tap))
                            : aie::load_unaligned_v<64>(base[n] + in_blk + tap_off(tap)), bw);
    }
  }
  if (CVK_TO_ACC) {
    AIE_LOOP_UNROLL_FULL
    for (int n = 0; n < G; n++)
      aie::store_v(part + (t0 + n) * TILE_ELEMS, acc[n].template to_vector<int32>(0));
    return;
  }
  aie::vector<int32, 64> bias = aie::load_v<64>(aux + ob * 128);
  aie::vector<int32, 64> mult = aie::load_v<64>(aux + ob * 128 + 64);
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    aie::vector<int32, 64> s32 = acc[n].template to_vector<int32>(0);
    aie::vector<uint8, 64> sk = aie::zeros<uint8, 64>();
    if (CVK_SKIP)
      sk = aie::load_v<64>(skip + ((ob * TILES) + t0 + n) * TILE_ELEMS);
    aie::vector<TOut, 64> r = cvk::requant<TOut, CVK_SKIP != 0>(s32, bias, mult, CVK_SHIFT, sk, CVK_SKIP_MULT);
    TOut *o = out + ((ob * TILES) + t0 + n) * TILE_ELEMS;
    aie::store_v(o, r);
    if constexpr (CVK_VALID_W < W) {
      const int x0 = ((t0 + n) % PB) * 8;
      for (int p = 0; p < 8; p++)
        if (x0 + p >= CVK_VALID_W)
          for (int k = 0; k < (int)sizeof(TOut); k++) // 8 channels of TOut = sizeof(TOut) 64-bit words
            ((uint64_t *)(o + p * 8))[k] = 0;
    }
  }
}

static inline void block(const TIn *x, const int8_t *wb, const int32_t *aux, int32_t *part, const uint8_t *skip,
                         TOut *out, int ob) {
  int t0 = 0;
  for (; t0 + 4 <= TILES; t0 += 4)
    tile_group<4>(t0, x, wb, aux, part, skip, out, ob);
  if constexpr (TILES % 4 == 3)
    tile_group<3>(TILES - 3, x, wb, aux, part, skip, out, ob);
  if constexpr (TILES % 4 == 2)
    tile_group<2>(TILES - 2, x, wb, aux, part, skip, out, ob);
  if constexpr (TILES % 4 == 1)
    tile_group<1>(TILES - 1, x, wb, aux, part, skip, out, ob);
}

#if CVK_PART
extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict w, const uint8_t *__restrict aux,
                           uint8_t *__restrict part, uint8_t *__restrict out, int32_t ob) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  static_assert(OCB == 1, "the streaming mode handles one 8-channel block per call");
  block((const TIn *)in, (const int8_t *)w, (const int32_t *)aux, (int32_t *)part + ob * TILES * TILE_ELEMS,
        in + SKIP_OFF, (TOut *)out, ob);
}
#else
extern "C" void CVK_SYMBOL(const uint8_t *__restrict in, const uint8_t *__restrict wblob, uint8_t *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  const int8_t *w = (const int8_t *)wblob;
  const int32_t *aux = (const int32_t *)(wblob + OCB * ICB * 9 * 64);
  for (int ob = 0; ob < OCB; ob++)
    block((const TIn *)in, w + ob * ICB * 9 * 64, aux, nullptr, in + SKIP_OFF, (TOut *)out, ob);
}
#endif
