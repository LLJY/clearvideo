//===- yunet_rows.cc -- YuNet's row-streamed kernels (B4) ------------------------------------------------===//
//
// One build per kernel kind, chosen by YN_PW / YN_DW / YN_CONV0 / YN_POOL / YN_ADDUP / YN_COPY, exported as
// YN_SYMBOL. Every kernel works on image rows in the library's activation layout, [C/8][W][8] bytes (s16 for the head
// outputs), W a multiple of 8. Shapes, shifts and row indices are runtime arguments, so one build serves every
// layer of a core. Arithmetic is the oracle's `requant` (cvk_common.h), bit-exact with npu/oracle.py. Buffers are
// bare pointers: npu/yunet.py declares every buffer argument as 64 bytes and passes views at their offsets.
//
// Rings: a buffer of `ns` row slots, row r at slot r % ns (ns = 0: the buffer holds the one row at offset 0).
// Pixels at x >= wv (the valid width, when the stored row is wider) are written as zero, so the next layer reads
// them as its zero padding.
//
// Parameter blobs (npu/yunet.py `pack_layer`): weights as npu/kernels/pack.py lays them out, then per 8-channel
// block int32 bias[8], mult[8] (64 bytes, replicated over the 8 pixels of a tile in registers).
//
//   YN_PW=<ICB> 1x1 conv, u8 in, s8 out: f(in, w, out, W, OCB, shift, wv, irow, ins, orow, ons)
//               in row [ICB][W][8]; w [OCB][ICB][8 ic][8 oc] + aux; out row [OCB][W][8]. ICB is compile-time:
//               a software-pipelined input-channel loop of 2 or 3 trips miscompiles (conv1x1.cc), so short
//               loops are unrolled.
//   YN_DW       depthwise 3x3 stride 1, s8 in, u8 (YN_OUT16=0) or s16 (YN_OUT16=1) out:
//               f(ring, w, out, y, h, ns, W, CB, shift, wv, orow, ons): output row y of an h-row tensor from
//               ring rows y-1, y, y+1 (ns >= 3; the kernel zeroes the slot of a padding row -1 or h itself);
//               w [CB][9][8 ic][8 oc] diagonal tiles (the matrix unit runs the depthwise taps) + aux.
//   YN_CONV0    Conv_0, 1 -> 16 channels, 3x3 stride 2 pad 1, on 640-pixel gray rows, u8 -> u8:
//               f(prev, cur, w, out, scratch, shift, mode, ob0, nob): output row y from prev = input row 2y-1 and
//               cur = rows 2y, 2y+1 (one 1280-byte element). mode bit 0: prev holds data, bit 1: cur holds data
//               (else zero rows: the padding below the 360 sent rows). Afterwards prev holds row 2y+1.
//               Output channel blocks ob0 .. ob0+nob-1, out [nob][320][8]. w [16 oc][9][64] (each weight
//               replicated over 64 lanes) + aux of 2 blocks. scratch 1600 bytes.
//   YN_POOL     2x2 max pool stride 2, u8: f(a, b, out, W, CB, wvo): a, b = input rows 2y, 2y+1, [CB][W][8];
//               out [CB][WO][8], WO = W/2 rounded up to a multiple of 8, zero from wvo on.
//   YN_ADDUP    the neck add, out = clip(rne(a * ma + up2(b) * mb, shift)) u8: f(a, b, out, W, CB, shift, ma, mb);
//               a [CB][W][8], b [CB][WB][8] with WB = W/2 rounded up to a multiple of 8.
//   YN_COPY     f(src, dst, n): n bytes, a multiple of 64.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

using v64i32 = aie::vector<int32, 64>;
using v64u8 = aie::vector<uint8, 64>;
using v64i8 = aie::vector<int8, 64>;

// int32 bias[8] (or mult[8]) -> 64 lanes, pixel-major as an 8x8 accumulator tile
static inline v64i32 rep8(const int32_t *p) {
  aie::vector<int32, 8> v = aie::load_v<8>(p);
  aie::vector<int32, 16> a = aie::concat(v, v);
  aie::vector<int32, 32> b = aie::concat(a, a);
  return aie::concat(b, b);
}

static inline int slot(int row, int ns, int bytes) { return ns ? (row % ns) * bytes : 0; }

// zero the pixels at x >= wv of the row's last tile, which starts at pixel x0 (sizeof(T) 64-bit words a pixel)
template <typename T> static inline void zero_tail(T *tile, int x0, int wv) {
  for (int p = 0; p < 8; p++)
    if (x0 + p >= wv)
      for (int k = 0; k < (int)sizeof(T); k++)
        ((uint64_t *)(tile + p * 8))[k] = 0;
}

static inline void init_modes() {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
}

#if defined(YN_PW)
//===-- 1x1 convolution ---------------------------------------------------------------------------------===//
constexpr int ICB = YN_PW;
using MMUL = aie::mmul<8, 8, 8, uint8, int8>;

template <int G>
static inline void pw_group(int pb, int W, const uint8_t *__restrict a, const int8_t *__restrict b, const v64i32 &bias,
                            const v64i32 &mult, int shift, int8_t *__restrict o) {
  MMUL acc[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++)
    acc[n] = MMUL();
  a += pb * 64;
  if constexpr (ICB < 4) {
    AIE_LOOP_UNROLL_FULL
    for (int ib = 0; ib < ICB; ib++) {
      v64i8 bw = aie::load_v<64>(b + ib * 64);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++)
        acc[n].mac(aie::load_v<64>(a + ib * W * 8 + n * 64), bw);
    }
  } else {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_NO_UNROLL
    for (int ib = 0; ib < ICB; ib++) {
      v64i8 bw = aie::load_v<64>(b + ib * 64);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++)
        acc[n].mac(aie::load_v<64>(a + ib * W * 8 + n * 64), bw);
    }
  }
  const v64u8 nosk = aie::zeros<uint8, 64>();
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++)
    aie::store_v(o + (pb + n) * 64,
                 cvk::requant<int8, false>(acc[n].template to_vector<int32>(0), bias, mult, shift, nosk, 0));
}

extern "C" void YN_SYMBOL(const uint8_t *__restrict inb, const uint8_t *__restrict wb, uint8_t *__restrict outb,
                          int32_t W, int32_t OCB, int32_t shift, int32_t wv, int32_t irow, int32_t ins, int32_t orow,
                          int32_t ons) {
  init_modes();
  const uint8_t *in = inb + slot(irow, ins, ICB * W * 8);
  int8_t *out = (int8_t *)(outb + slot(orow, ons, OCB * W * 8));
  const int8_t *w = (const int8_t *)wb;
  const int32_t *aux = (const int32_t *)(wb + OCB * ICB * 64);
  const int PB = W / 8;
  for (int ob = 0; ob < OCB; ob++) {
    const v64i32 bias = rep8(aux + ob * 16), mult = rep8(aux + ob * 16 + 8);
    const int8_t *b = w + ob * ICB * 64;
    int8_t *o = out + ob * W * 8;
    int pb = 0;
    for (; pb + 4 <= PB; pb += 4)
      pw_group<4>(pb, W, in, b, bias, mult, shift, o);
    const int rem = PB - pb;
    if (rem == 3)
      pw_group<3>(pb, W, in, b, bias, mult, shift, o);
    else if (rem == 2)
      pw_group<2>(pb, W, in, b, bias, mult, shift, o);
    else if (rem == 1)
      pw_group<1>(pb, W, in, b, bias, mult, shift, o);
    if (wv < W)
      zero_tail(o + (PB - 1) * 64, W - 8, wv);
  }
}

#elif defined(YN_DW)
//===-- depthwise 3x3 -----------------------------------------------------------------------------------===//
#if YN_OUT16
using TOut = int16;
#else
using TOut = uint8;
#endif

// One output tile from the previous, current and next 8-pixel vectors of the three rows. Each tap is an 8x8x8
// matrix product with a diagonal weight tile (the depthwise weights of the block's 8 channels on the diagonal):
// the matrix unit does in one instruction what takes several elementwise vector MACs.
using DWMUL = aie::mmul<8, 8, 8, int8, int8>;
static inline v64i32 dw_acc(const v64i8 *pv, const v64i8 *c, const v64i8 *n, const v64i8 *wt) {
  DWMUL acc;
  acc.mul(aie::shuffle_up_fill(c[0], pv[0], 8), wt[0]);
  acc.mac(c[0], wt[1]);
  acc.mac(aie::shuffle_down_fill(c[0], n[0], 8), wt[2]);
  AIE_LOOP_UNROLL_FULL
  for (int k = 1; k < 3; k++) {
    acc.mac(aie::shuffle_up_fill(c[k], pv[k], 8), wt[3 * k]);
    acc.mac(c[k], wt[3 * k + 1]);
    acc.mac(aie::shuffle_down_fill(c[k], n[k], 8), wt[3 * k + 2]);
  }
  return acc.template to_vector<int32>(0);
}

extern "C" void YN_SYMBOL(uint8_t *__restrict ring, const uint8_t *__restrict wb, uint8_t *__restrict outb,
                          int32_t y, int32_t h, int32_t ns, int32_t W, int32_t CB, int32_t shift, int32_t wv,
                          int32_t orow, int32_t ons) {
  init_modes();
  const int row_bytes = CB * W * 8;
  // The zero padding rows -1 and h live in the slots of rows ns-1 and h-ns, which the caller has not filled yet
  // (row 0 is computed before row ns-1 arrives) or no longer needs (row h-1 is the last one computed).
  if (y == 0 || y == h - 1) {
    uint8_t *zs = ring + (y == 0 ? (ns - 1) : (h % ns)) * row_bytes;
    for (int i = 0; i < row_bytes; i += 64)
      aie::store_v(zs + i, aie::zeros<uint8, 64>());
  }
  const int8_t *rt = (const int8_t *)ring + ((y + ns - 1) % ns) * row_bytes;
  const int8_t *rm = (const int8_t *)ring + (y % ns) * row_bytes;
  const int8_t *rb = (const int8_t *)ring + ((y + 1) % ns) * row_bytes;
  const int8_t *w = (const int8_t *)wb;
  const int32_t *aux = (const int32_t *)(wb + CB * 9 * 64);
  TOut *out = (TOut *)(outb + slot(orow, ons, CB * W * 8 * (int)sizeof(TOut)));
  const int PB = W / 8;
  const v64u8 nosk = aie::zeros<uint8, 64>();
  for (int cb = 0; cb < CB; cb++) {
    const v64i32 bias = rep8(aux + cb * 16), mult = rep8(aux + cb * 16 + 8);
    v64i8 wt[9];
    for (int t = 0; t < 9; t++)
      wt[t] = aie::load_v<64>(w + (cb * 9 + t) * 64);
    const int base = cb * W * 8;
    TOut *o = out + base;
    const int8_t *p[3] = {rt + base, rm + base, rb + base};
    v64i8 pv[3], c[3], n[3];
    AIE_LOOP_UNROLL_FULL
    for (int k = 0; k < 3; k++) {
      pv[k] = aie::zeros<int8, 64>();
      c[k] = aie::load_v<64>(p[k]);
    }
    // sliding window: each tile loads only the next vector of each row
    AIE_PREPARE_FOR_PIPELINING
    for (int pb = 0; pb < PB - 1; pb++) {
      AIE_LOOP_UNROLL_FULL
      for (int k = 0; k < 3; k++)
        n[k] = aie::load_v<64>(p[k] + (pb + 1) * 64);
      aie::store_v(o + pb * 64, cvk::requant<TOut, false>(dw_acc(pv, c, n, wt), bias, mult, shift, nosk, 0));
      AIE_LOOP_UNROLL_FULL
      for (int k = 0; k < 3; k++) {
        pv[k] = c[k];
        c[k] = n[k];
      }
    }
    AIE_LOOP_UNROLL_FULL
    for (int k = 0; k < 3; k++)
      n[k] = aie::zeros<int8, 64>();
    aie::store_v(o + (PB - 1) * 64, cvk::requant<TOut, false>(dw_acc(pv, c, n, wt), bias, mult, shift, nosk, 0));
    if (wv < W)
      zero_tail(o + (PB - 1) * 64, W - 8, wv);
  }
}

#elif defined(YN_CONV0)
//===-- Conv_0: 1 -> 16 channels, 3x3 stride 2 --------------------------------------------------------===//
// Lanes are 64 output pixels; each tap is a scalar weight replicated over the lanes. Per chunk of 64 output pixels:
// the 9 tap vectors (input columns 2x-1, 2x, 2x+1 of the three rows), one plane per output channel, then an
// 8-channel transpose into the [C/8][320][8] layout.
constexpr int IN_W = 640, OUT_W = 320, CHUNK = 64;

extern "C" void YN_SYMBOL(uint8_t *__restrict prev, const uint8_t *__restrict cur, const uint8_t *__restrict wb,
                          uint8_t *__restrict out, uint8_t *__restrict scratch, int32_t shift, int32_t mode, int32_t ob0,
                          int32_t nob) {
  init_modes();
  const int8_t *w = (const int8_t *)wb;
  const int32_t *aux = (const int32_t *)(wb + 16 * 9 * 64);
  v64u8 *taps = (v64u8 *)scratch;     // [9]
  uint8_t *planes = scratch + 9 * 64; // [8][64]
  const v64u8 z = aie::zeros<uint8, 64>();
  const uint8_t *rows[3] = {prev, cur, cur + IN_W};
  const bool valid[3] = {(mode & 1) != 0, (mode & 2) != 0, (mode & 2) != 0};
  v64u8 odd_prev[3] = {z, z, z};
  for (int c = 0; c < OUT_W / CHUNK; c++) {
    for (int k = 0; k < 3; k++) {
      v64u8 ev = z, od = z;
      if (valid[k]) {
        const uint8_t *p = rows[k] + 2 * CHUNK * c;
        auto [e, o] = aie::interleave_unzip(aie::load_v<64>(p), aie::load_v<64>(p + 64), 1);
        ev = e;
        od = o;
      }
      taps[3 * k] = aie::shuffle_up_fill(od, odd_prev[k], 1); // column 2x-1
      taps[3 * k + 1] = ev;                                   // column 2x
      taps[3 * k + 2] = od;                                   // column 2x+1
      odd_prev[k] = od;
    }
    for (int b = 0; b < nob; b++) {
      const int ob = ob0 + b;
      for (int j = 0; j < 8; j++) {
        const int oc = ob * 8 + j;
        aie::accum<acc32, 64> acc = aie::zeros<acc32, 64>();
        AIE_LOOP_UNROLL_FULL
        for (int t = 0; t < 9; t++)
          acc = aie::mac(acc, taps[t], aie::load_v<64>(w + (oc * 9 + t) * 64));
        const v64i32 bias = aie::broadcast<int32, 64>(aux[ob * 16 + j]);
        const v64i32 mult = aie::broadcast<int32, 64>(aux[ob * 16 + 8 + j]);
        aie::store_v(planes + j * 64,
                     cvk::requant<uint8, false>(acc.template to_vector<int32>(0), bias, mult, shift, z, 0));
      }
      // planes [8 c][64 px] -> [64 px][8 c]
      auto [a0, a1] = aie::interleave_zip(aie::load_v<64>(planes + 0 * 64), aie::load_v<64>(planes + 1 * 64), 1);
      auto [b0, b1] = aie::interleave_zip(aie::load_v<64>(planes + 2 * 64), aie::load_v<64>(planes + 3 * 64), 1);
      auto [c0, c1] = aie::interleave_zip(aie::load_v<64>(planes + 4 * 64), aie::load_v<64>(planes + 5 * 64), 1);
      auto [d0, d1] = aie::interleave_zip(aie::load_v<64>(planes + 6 * 64), aie::load_v<64>(planes + 7 * 64), 1);
      auto [e0, e1] = aie::interleave_zip(a0, b0, 2); // channels 0-3 of pixels 0-15, 16-31
      auto [e2, e3] = aie::interleave_zip(a1, b1, 2); // pixels 32-47, 48-63
      auto [f0, f1] = aie::interleave_zip(c0, d0, 2); // channels 4-7
      auto [f2, f3] = aie::interleave_zip(c1, d1, 2);
      auto [g0, g1] = aie::interleave_zip(e0, f0, 4); // pixels 0-7, 8-15
      auto [g2, g3] = aie::interleave_zip(e1, f1, 4);
      auto [g4, g5] = aie::interleave_zip(e2, f2, 4);
      auto [g6, g7] = aie::interleave_zip(e3, f3, 4);
      uint8_t *dst = out + (b * OUT_W + c * CHUNK) * 8;
      aie::store_v(dst + 0 * 64, g0);
      aie::store_v(dst + 1 * 64, g1);
      aie::store_v(dst + 2 * 64, g2);
      aie::store_v(dst + 3 * 64, g3);
      aie::store_v(dst + 4 * 64, g4);
      aie::store_v(dst + 5 * 64, g5);
      aie::store_v(dst + 6 * 64, g6);
      aie::store_v(dst + 7 * 64, g7);
    }
  }
  for (int i = 0; i < IN_W; i += 64)
    aie::store_v(prev + i, (mode & 2) ? aie::load_v<64>(cur + IN_W + i) : z);
}

#elif defined(YN_POOL)
//===-- 2x2 max pool ------------------------------------------------------------------------------------===//
extern "C" void YN_SYMBOL(const uint8_t *__restrict ra, const uint8_t *__restrict rb, uint8_t *__restrict out,
                          int32_t W, int32_t CB, int32_t wvo) {
  const int PB = W / 8;
  const int WO = ((W / 2 + 7) / 8) * 8;
  for (int cb = 0; cb < CB; cb++) {
    const uint8_t *a = ra + cb * W * 8, *b = rb + cb * W * 8;
    uint8_t *o = out + cb * WO * 8;
    for (int pb = 0; pb < PB; pb += 2) {
      v64u8 m0 = aie::max(aie::load_v<64>(a + pb * 64), aie::load_v<64>(b + pb * 64));
      v64u8 m1 = pb + 1 < PB ? aie::max(aie::load_v<64>(a + pb * 64 + 64), aie::load_v<64>(b + pb * 64 + 64))
                             : aie::zeros<uint8, 64>();
      auto [ev, od] = aie::interleave_unzip(m0, m1, 8);
      aie::store_v(o + pb * 32, aie::max(ev, od));
    }
    if (wvo < WO)
      zero_tail(o + (WO - 8) * 8, WO - 8, wvo);
  }
}

#elif defined(YN_ADDUP)
//===-- the neck add with nearest x2 upsampling -------------------------------------------------------===//
extern "C" void YN_SYMBOL(const uint8_t *__restrict a, const uint8_t *__restrict b, uint8_t *__restrict out,
                          int32_t W, int32_t CB, int32_t shift, int32_t ma, int32_t mb) {
  init_modes();
  const int PB = W / 8;
  const int WB = ((W / 2 + 7) / 8) * 8;
  const v64i32 bias = aie::zeros<int32, 64>();
  const v64i32 mult = aie::broadcast<int32, 64>(ma);
  for (int cb = 0; cb < CB; cb++) {
    const uint8_t *pa = a + cb * W * 8, *pb_ = b + cb * WB * 8;
    uint8_t *o = out + cb * W * 8;
    for (int pb = 0; pb < PB; pb += 2) {
      v64u8 bv = aie::load_v<64>(pb_ + pb * 32);
      auto [lo, hi] = aie::interleave_zip(bv, bv, 8);
      aie::vector<int32, 32> x0, x1;
      cvk::widen_u8(aie::load_v<64>(pa + pb * 64), x0, x1);
      aie::store_v(o + pb * 64, cvk::requant<uint8, true>(aie::concat(x0, x1), bias, mult, shift, lo, mb));
      if (pb + 1 < PB) {
        cvk::widen_u8(aie::load_v<64>(pa + pb * 64 + 64), x0, x1);
        aie::store_v(o + pb * 64 + 64, cvk::requant<uint8, true>(aie::concat(x0, x1), bias, mult, shift, hi, mb));
      }
    }
  }
}
#elif defined(YN_COPY)
//===-- row copy --------------------------------------------------------------------------------------===//
extern "C" void YN_SYMBOL(const uint8_t *__restrict src, uint8_t *__restrict dst, int32_t n) {
  for (int i = 0; i < n; i += 64)
    aie::store_v(dst + i, aie::load_v<64>(src + i));
}

#else
#error "define YN_PW, YN_DW, YN_CONV0, YN_POOL, YN_ADDUP or YN_COPY"
#endif
