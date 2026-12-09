//===- rn18.cc -- ResNet-18 backbone kernels (B3): one table-driven object that every backbone core runs ---===//
//
// The backbone (npu/resnet18.py) runs layer by layer. Each core walks its op table: one op is one pass of one
// layer over a band of output rows (the core's column owns a row range of every layer, the core one group of
// output channel blocks). For op `op` the core program takes `nact` activation objects (rn_act copies each into the
// arena), `nw` weight slots (rn_w convolves the pass with each and requantizes after a block's last input-channel
// chunk) and emits `nout` output objects (rn_out). The table entry (E int32 fields, `Field`) holds every shape,
// offset and count, so one build serves every layer and core.
//
// DDR activations are row-major blocked: row y = [C/8][W][8] bytes; the network input is RGBX (4 bytes a pixel,
// the host's copy of rgb224). The arena holds, per op:
//   IN     the pass's input rows (`slot` = one input row), zero padded, laid out so that every vector load of a
//          convolution is 64-byte aligned (a vector V = 8 pixels x 8 channels; PB = Wk / 8 vectors a row):
//            C3S1  [ICB][V 0, slot rows of PITCH V, V 0]   PITCH = PB, + 1 zero V when W = Wk (otherwise the row's
//                  last pixel is zero padding already): tap dx 1 of a tile is its V, dx 0 and dx 2 are shuffles of
//                  it with the V before and after (the zero pixel of the neighbouring padding)
//            C3S2  [ICB][V 0, slot rows of [E: PB V][O: PB V], V 0]   E holds the even input pixels, O the odd
//                  ones: dx 1 reads E, dx 2 O, dx 0 O shuffled one pixel up (the V before O[0] is E's last, whose
//                  last pixel is zero padding: Wout < Wk for every stride-2 layer)
//            C1S2  [slot][ICB][Wk][8]            pixel x holds input pixel 2x (slots: the even input rows only)
//            STEM  [slot][STEM_LEAD + 4 W + pad] RGBX row; pair q = the 8 bytes at 8q, the pixels 2q-4, 2q-3 (the
//                  7x7/2 stem is a 7-row x 4-pair stride-(2,1) convolution over pairs: pair 8 pb + kq is a shuffle
//                  of two aligned V)
//            MAXP  [slot][2 blocks][2][Wk+1][8]  this core's two channel blocks, even then odd padded columns
//          A 3x3 layer's column reads its input rows once: a pass after the first carries the rows it shares with
//          the previous one over to its first slots (F_CARRY rows from slot F_CFROM).
//   STAGE  [row][block][Wk][8] the requantized outputs (u8, s8 for a downsample)
//   KEEP   [row][block][Wk][8] at the top of the arena: the output of a layer that is a later layer's residual,
//          kept for the column's whole band through the layers in between. The residual's consumer reads it as
//          its SKIP operand and overwrites it in place as its STAGE (F_SKIP_OFF, F_STAGE_OFF point into it).
//   PART   [tile][64] int32 sums carried across input-channel chunks (one block at a time); one group's sums when
//          a block has a single chunk
//   FEAT   int32 [blocks][8] the global average pool sums of the last layer (fused into its epilogue)
//
// The convolutions run over the pass's tiles of 8 output pixels x 8 channels (row y, pixel block pb, row-major)
// four at a time, sharing each weight vector; a group past the last tile repeats it, and the repeats are dropped.
//
// Weight slot (SLOT_W + 64 bytes): [ICBc][taps][8 ic][8 oc] s8 (npu/kernels/pack.py order; the stem's taps are
// [ky][pair], its 8 lanes pixel-major RGBX), zero padded to SLOT_W, then int32 bias[8], mult[8] of the slot's
// output block. Arithmetic: npu/oracle.py `requant`, as cvk_common.h with a runtime shift and a u8 or s8 residual.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

namespace {

enum Field {
  F_KIND, F_NACT, F_NW, F_NOUT, F_R, F_SLOT0, F_WIN, F_WK, F_WOUT,
  F_ICB, F_NBC, F_BLK0, F_NCHUNK, F_ICBC, F_SHIFT, F_SKIPM, F_FLAGS, F_IN_OFF, F_IN_ROW,
  F_SKIP_OFF, F_STAGE_OFF, F_PART_OFF, F_ZERO, F_FEAT_OFF, F_IBS, F_ROWSTEP, F_NROWS, F_PB, F_LEAD, F_CARRY, F_CFROM,
  E = 32
};
enum Kind { STEM = 0, MAXP = 1, C3S1 = 2, C3S2 = 3, C1S2 = 4 };
enum Flag { FL_OUT_S8 = 1, FL_SKIP = 2, FL_SKIP_S8 = 4, FL_AVG = 8, FL_AVG_FIRST = 16, FL_KEEP = 32 };

constexpr int SLOT_W = 4608;   // weight bytes of a slot; bias[8], mult[8] follow
constexpr int STEM_LEAD = 16;  // bytes before pixel 0 of a stem row
constexpr int RGBX_ROW = 896;  // 224 pixels x 4 bytes
constexpr int V = 64;          // bytes of a vector: 8 pixels x 8 channels
constexpr int C3_ICBC = 8;     // input-channel blocks of a 3x3 weight slot

using MMUL = aie::mmul<8, 8, 8, uint8, int8>;
using v64i32 = aie::vector<int32, 64>;
using v64u8 = aie::vector<uint8, 64>;
using v64i8 = aie::vector<int8, 64>;

// bytes (a multiple of 8) from src to dst, both 8-byte aligned
__attribute__((noinline)) void copy_bytes(uint8_t *__restrict d, const uint8_t *__restrict s, int bytes) {
  int i = 0;
  for (; i + 64 <= bytes; i += 64)
    aie::store_unaligned_v(d + i, aie::load_unaligned_v<64>(s + i, 8), 8);
  for (; i < bytes; i += 8)
    *(uint64_t *)(d + i) = *(const uint64_t *)(s + i);
}

// npx pixels of 8 bytes: the even ones to ev, the odd ones to od (each contiguous)
__attribute__((noinline)) void split_px(uint8_t *__restrict ev, uint8_t *__restrict od, const uint8_t *__restrict s,
                                        int npx) {
  int x = 0;
  for (; x + 16 <= npx; x += 16) {
    v64u8 a = aie::load_unaligned_v<64>(s + x * 8, 8), b = aie::load_unaligned_v<64>(s + x * 8 + 64, 8);
    aie::store_unaligned_v(ev + x * 4, aie::concat(aie::filter_even(a, 8), aie::filter_even(b, 8)), 8);
    aie::store_unaligned_v(od + x * 4, aie::concat(aie::filter_odd(a, 8), aie::filter_odd(b, 8)), 8);
  }
  for (; x < npx; x++)
    *(uint64_t *)((x & 1 ? od : ev) + (x >> 1) * 8) = *(const uint64_t *)(s + x * 8);
}

// v with its pixels n..7 cleared (n in 1..8)
static inline v64u8 first_px(v64u8 v, int n) {
  const v64u8 z = aie::zeros<uint8, 64>();
  const int s = 64 - 8 * n;
  return aie::shuffle_down_fill(aie::shuffle_up_fill(v, z, s), z, s);
}

// nb blocks of w pixels (8 bytes each; source block stride sb) into 64-byte aligned blocks of whole vectors at d
// (stride db), the pixels past w of a block's last vector zero. The last block's partial vector is copied pixel by
// pixel, so nothing past the source is read; its pixels past w keep their (zero padding) value.
__attribute__((noinline)) void put_blocks(uint8_t *__restrict d, int db, const uint8_t *__restrict s, int sb, int nb,
                                          int w) {
  const int nv = w >> 3, rem = w & 7;
  for (int b = 0; b < nb; b++) {
    const uint8_t *sp = s + b * sb;
    uint8_t *dp = d + b * db;
    for (int v = 0; v < nv; v++)
      aie::store_v(dp + v * 64, aie::load_unaligned_v<64>(sp + v * 64, 8));
    if (rem == 0)
      continue;
    if (b < nb - 1)
      aie::store_v(dp + nv * 64, first_px(aie::load_unaligned_v<64>(sp + nv * 64, 8), rem));
    else
      for (int p = 0; p < rem; p++)
        ((uint64_t *)(dp + nv * 64))[p] = ((const uint64_t *)(sp + nv * 64))[p];
  }
}

// nb blocks of w pixels from 64-byte aligned blocks of whole vectors at s (stride sb) to d (8-byte aligned, block
// stride db). A partial vector spills into the next block, which is written after it; the last block's is copied
// pixel by pixel, so nothing past its w pixels is written.
__attribute__((noinline)) void get_blocks(uint8_t *__restrict d, int db, const uint8_t *__restrict s, int sb, int nb,
                                          int w) {
  const int nv = w >> 3, rem = w & 7;
  for (int b = 0; b < nb; b++) {
    const uint8_t *sp = s + b * sb;
    uint8_t *dp = d + b * db;
    for (int v = 0; v < nv; v++)
      aie::store_unaligned_v(dp + v * 64, aie::load_v<64>(sp + v * 64), 8);
    if (rem == 0)
      continue;
    if (b < nb - 1)
      aie::store_unaligned_v(dp + nv * 64, aie::load_v<64>(sp + nv * 64), 8);
    else
      for (int p = 0; p < rem; p++)
        ((uint64_t *)(dp + nv * 64))[p] = ((const uint64_t *)(sp + nv * 64))[p];
  }
}

// nb blocks of w (even) pixels (source block stride sb): the even pixels to the E plane at d, the odd ones to the O
// plane op bytes after it, w / 16 rounded up vectors each (blocks of planes at stride db), the pixels past w / 2
// zero. The last block's last vectors are filled pixel by pixel, so nothing past the source is read.
__attribute__((noinline)) void split_blocks(uint8_t *__restrict d, int db, int op, const uint8_t *__restrict s, int sb,
                                            int nb, int w) {
  const int half = w >> 1, nv = (half + 7) >> 3;
  for (int b = 0; b < nb; b++) {
    const uint8_t *sp = s + b * sb;
    uint8_t *ev = d + b * db, *od = ev + op;
    for (int k = 0; k < nv; k++) {
      const int n = half - 8 * k < 8 ? half - 8 * k : 8;
      if (b == nb - 1 && 16 * k + 16 > w) {
        for (int p = 0; p < n; p++) {
          ((uint64_t *)(ev + k * 64))[p] = ((const uint64_t *)(sp + k * 128))[2 * p];
          ((uint64_t *)(od + k * 64))[p] = ((const uint64_t *)(sp + k * 128))[2 * p + 1];
        }
        continue;
      }
      const v64u8 a = aie::load_unaligned_v<64>(sp + k * 128, 8), c = aie::load_unaligned_v<64>(sp + k * 128 + 64, 8);
      v64u8 e = aie::concat(aie::filter_even(a, 8), aie::filter_even(c, 8));
      v64u8 o = aie::concat(aie::filter_odd(a, 8), aie::filter_odd(c, 8));
      if (n < 8) {
        e = first_px(e, n);
        o = first_px(o, n);
      }
      aie::store_v(ev + k * 64, e);
      aie::store_v(od + k * 64, o);
    }
  }
}

static inline void zero64(uint8_t *d, int bytes) {
  const v64u8 z = aie::zeros<uint8, 64>();
  for (int i = 0; i < bytes; i += 64)
    aie::store_v(d + i, z);
}

// int32 v[8] -> 64 lanes, pixel-major as an 8x8 accumulator tile
static inline v64i32 rep8(const int32_t *p) {
  aie::vector<int32, 8> v = aie::load_v<8>(p);
  aie::vector<int32, 16> a = aie::concat(v, v);
  aie::vector<int32, 32> b = aie::concat(a, a);
  return aie::concat(b, b);
}

// y = clip(rne((acc + bias) * mult [+ skip * skm], shift)); SK: 0 none, 1 u8 residual, 2 s8 residual
template <typename TOut, int SK>
static inline aie::vector<TOut, 64> requant(v64i32 acc, v64i32 bias, v64i32 mult, int shift, const uint8_t *skip,
                                            int32_t skm) {
  v64i32 a = aie::add(acc, bias);
  aie::accum<acc64, 32> p0 = aie::mul(a.template extract<32>(0), mult.template extract<32>(0));
  aie::accum<acc64, 32> p1 = aie::mul(a.template extract<32>(1), mult.template extract<32>(1));
  if constexpr (SK != 0) {
    aie::vector<int32, 32> s0, s1;
    if constexpr (SK == 1) {
      cvk::widen_u8(aie::load_v<64>(skip), s0, s1);
    } else {
      aie::vector<int16, 64> w = aie::unpack(aie::load_v<64>((const int8_t *)skip));
      s0 = aie::unpack(w.template extract<32>(0));
      s1 = aie::unpack(w.template extract<32>(1));
    }
    aie::vector<int32, 32> m = aie::broadcast<int32, 32>(skm);
    p0 = aie::mac(p0, s0, m);
    p1 = aie::mac(p1, s1, m);
  }
  return aie::concat(p0.template to_vector<TOut>(shift), p1.template to_vector<TOut>(shift));
}

// The G accumulators of a group: the sums of the previous input-channel chunks, or zero.
template <int G = 4>
static inline void acc_init(MMUL *acc, const int32_t *sums, bool from) {
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    if (from) {
      aie::accum<acc32, 64> c;
      c.from_vector(aie::load_v<64>(sums + n * 64), 0);
      acc[n] = c;
    } else {
      acc[n] = MMUL();
    }
  }
}

template <int G = 4>
static inline void acc_store(const MMUL *acc, int32_t *sums) {
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++)
    aie::store_v(sums + n * 64, acc[n].template to_vector<int32>(0));
}

// 3x3 convolution of G tiles over one weight slot's C3_ICBC input blocks. b[n]: tile n's V of tap row dy = 0 in
// the chunk's first block; ibs: bytes between blocks; rb: bytes between input rows; op: bytes from E to O (stride 2).
template <int STRIDE, int G>
static void conv3(const uint8_t *const *b, const int8_t *__restrict w, int ibs, int rb, int op, int32_t *sums,
                  bool from) {
  MMUL acc[G];
  acc_init<G>(acc, sums, from);
  AIE_LOOP_NO_UNROLL
  for (int ib = 0; ib < C3_ICBC; ib++) {
    const int8_t *wi = w + ib * 9 * V;
    AIE_LOOP_UNROLL_FULL
    for (int dy = 0; dy < 3; dy++) {
      const v64i8 w0 = aie::load_v<64>(wi + (3 * dy) * V), w1 = aie::load_v<64>(wi + (3 * dy + 1) * V),
                  w2 = aie::load_v<64>(wi + (3 * dy + 2) * V);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++) {
        const uint8_t *p = b[n] + ib * ibs + dy * rb;
        const v64u8 m = aie::load_v<64>(p);
        v64u8 x0, x2;
        if constexpr (STRIDE == 1) {
          x0 = aie::shuffle_up_fill(m, aie::load_v<64>(p - V), 8);
          x2 = aie::shuffle_down_fill(m, aie::load_v<64>(p + V), 8);
        } else {
          x2 = aie::load_v<64>(p + op);
          x0 = aie::shuffle_up_fill(x2, aie::load_v<64>(p + op - V), 8);
        }
        acc[n].mac(x0, w0);
        acc[n].mac(m, w1);
        acc[n].mac(x2, w2);
      }
    }
  }
  acc_store<G>(acc, sums);
}

// 1x1 convolution of four tiles over icbc input blocks.
static void conv1(const uint8_t *const *b, const int8_t *__restrict w, int icbc, int ibs, int32_t *sums) {
  MMUL acc[4];
  acc_init(acc, sums, false);
  AIE_LOOP_NO_UNROLL
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int ib = 0; ib < icbc; ib++) {
    const v64i8 wv = aie::load_v<64>(w + ib * V);
    AIE_LOOP_UNROLL_FULL
    for (int n = 0; n < 4; n++)
      acc[n].mac(aie::load_v<64>(b[n] + ib * ibs), wv);
  }
  acc_store(acc, sums);
}

// The stem's 7 rows x 4 pairs of four tiles: pair 8 pb + kq is V[pb] shuffled kq pairs down, filled from V[pb + 1].
static void stem(const uint8_t *const *b, const int8_t *__restrict w, int rb, int32_t *sums) {
  MMUL acc[4];
  acc_init(acc, sums, false);
  AIE_LOOP_NO_UNROLL
  for (int ky = 0; ky < 7; ky++) {
    const int8_t *wk = w + ky * 4 * V;
    const v64i8 w0 = aie::load_v<64>(wk), w1 = aie::load_v<64>(wk + V), w2 = aie::load_v<64>(wk + 2 * V),
                w3 = aie::load_v<64>(wk + 3 * V);
    AIE_LOOP_UNROLL_FULL
    for (int n = 0; n < 4; n++) {
      const uint8_t *p = b[n] + ky * rb;
      const v64u8 v0 = aie::load_v<64>(p), v1 = aie::load_v<64>(p + V);
      acc[n].mac(v0, w0);
      acc[n].mac(aie::shuffle_down_fill(v0, v1, 8), w1);
      acc[n].mac(aie::shuffle_down_fill(v0, v1, 16), w2);
      acc[n].mac(aie::shuffle_down_fill(v0, v1, 24), w3);
    }
  }
  acc_store(acc, sums);
}

// Requantizes the group's first nv tiles (rows ty, pixel blocks tp) of block bl into the stage rows (the repeats of
// the pass's last tile are dropped: with a kept residual the stage overwrites the skip operand in place).
template <typename TOut, int SK>
__attribute__((noinline)) void requant_group(const int32_t *t, uint8_t *ar, const int32_t *sums, const int32_t *aux,
                                             int bl, const int *ty, const int *tp, int nv) {
  const v64i32 bias = rep8(aux), mult = rep8(aux + 8);
  const int sh = t[F_SHIFT], skm = t[F_SKIPM], nbc = t[F_NBC], wk = t[F_WK];
  uint8_t *stage = ar + t[F_STAGE_OFF];
  const uint8_t *skip = ar + t[F_SKIP_OFF];
  AIE_LOOP_NO_UNROLL
  for (int n = 0; n < nv; n++) {
    const int idx = ((ty[n] * nbc + bl) * wk + tp[n] * 8) * 8;
    aie::store_v((TOut *)(stage + idx),
                 requant<TOut, SK>(aie::load_v<64>(sums + n * 64), bias, mult, sh, skip + idx, skm));
  }
}

// The group's first nv tiles into the stage rows, and their valid pixels into the last layer's pooled sums.
static void finish(const int32_t *t, uint8_t *ar, const int32_t *sums, const int32_t *aux, int bl, const int *ty,
                   const int *tp, int nv) {
  const int fl = t[F_FLAGS];
  if (fl & FL_OUT_S8)
    requant_group<int8, 0>(t, ar, sums, aux, bl, ty, tp, nv);
  else if (!(fl & FL_SKIP))
    requant_group<uint8, 0>(t, ar, sums, aux, bl, ty, tp, nv);
  else if (fl & FL_SKIP_S8)
    requant_group<uint8, 2>(t, ar, sums, aux, bl, ty, tp, nv);
  else
    requant_group<uint8, 1>(t, ar, sums, aux, bl, ty, tp, nv);
  if (!(fl & FL_AVG))
    return;
  int32_t *feat = (int32_t *)(ar + t[F_FEAT_OFF]) + bl * 8;
  const int nbc = t[F_NBC], wk = t[F_WK];
  for (int n = 0; n < nv; n++) {
    const uint8_t *st = ar + t[F_STAGE_OFF] + ((ty[n] * nbc + bl) * wk + tp[n] * 8) * 8;
    const int valid = t[F_WOUT] - tp[n] * 8;
    for (int px = 0; px < 8 && px < valid; px++)
      for (int c = 0; c < 8; c++)
        feat[c] += st[px * 8 + c];
  }
}

// One weight slot: block `bl` of this core, input-channel chunk `k`, over every output tile of the pass.
static void conv_slot(const int32_t *t, uint8_t *ar, const int8_t *w, int bl, int k) {
  const int kind = t[F_KIND], pbn = t[F_PB], ntile = t[F_R] * pbn, nchunk = t[F_NCHUNK];
  const int ibs = t[F_IBS], rb = t[F_IN_ROW], ystep = rb * t[F_ROWSTEP];
  const bool from = k > 0, last = k == nchunk - 1;
  const uint8_t *in = ar + t[F_IN_OFF] + t[F_LEAD] + k * t[F_ICBC] * ibs;
  int32_t *part = (int32_t *)(ar + t[F_PART_OFF]);
  const int32_t *aux = (const int32_t *)(w + SLOT_W);
  int y = 0, pb = 0;
  for (int t0 = 0; t0 < ntile;) {
    // four tiles a group; a 3x3 stride-1 pass's last one or two tiles run as a group of two
    const int g = kind == C3S1 && ntile - t0 <= 2 ? 2 : 4;
    const uint8_t *b[4];
    int ty[4], tp[4];
    AIE_LOOP_UNROLL_FULL
    for (int n = 0; n < 4; n++) {
      ty[n] = y;
      tp[n] = pb;
      b[n] = in + y * ystep + pb * V;
      if (n + 1 < g && t0 + n + 1 < ntile && ++pb == pbn) {
        pb = 0;
        y++;
      }
    }
    if (t0 + g < ntile && ++pb == pbn) { // the next group's first tile
      pb = 0;
      y++;
    }
    int32_t *sums = nchunk > 1 ? part + t0 * 64 : part;
    switch (kind) {
    case STEM:
      stem(b, w, rb, sums);
      break;
    case C3S1:
      if (g == 2)
        conv3<1, 2>(b, w, ibs, rb, 0, sums, from);
      else
        conv3<1, 4>(b, w, ibs, rb, 0, sums, from);
      break;
    case C3S2:
      conv3<2, 4>(b, w, ibs, rb, pbn * V, sums, from);
      break;
    default: // C1S2
      conv1(b, w, t[F_ICBC], ibs, sums);
      break;
    }
    if (last)
      finish(t, ar, sums, aux, bl, ty, tp, ntile - t0 < g ? ntile - t0 : g);
    t0 += g;
  }
}

// Output row r of the max pool into out, and (FL_KEEP) into its keep row, the next layers' residual.
static void maxpool_row(const int32_t *t, uint8_t *ar, uint8_t *out, int r) {
  const int wk = t[F_WK], in_row = t[F_IN_ROW], ibs = t[F_IBS];
  const uint8_t *in = ar + t[F_IN_OFF] + 2 * r * in_row;
  uint8_t *keep = t[F_FLAGS] & FL_KEEP ? ar + t[F_STAGE_OFF] + r * 2 * wk * 8 : out;
  for (int bl = 0; bl < 2; bl++)
    for (int pb = 0; pb < (wk >> 3); pb++) {
      v64u8 m = aie::zeros<uint8, 64>();
      for (int dy = 0; dy < 3; dy++)
        for (int dx = 0; dx < 3; dx++)
          m = aie::max(m, aie::load_unaligned_v<64>(
                              in + dy * in_row + bl * ibs + (dx & 1) * (wk + 1) * 8 + (pb * 8 + (dx >> 1)) * 8, 8));
      aie::store_v(out + (bl * wk + pb * 8) * 8, m);
      aie::store_v(keep + (bl * wk + pb * 8) * 8, m);
    }
}

// A 3x3 layer's pass after the first: the input rows it shares with the previous pass (`carry` of them, from slot
// `from`) move to slots 0.. of every block's plane, and the rest of each plane is zeroed for the new rows.
static void carry_rows(const int32_t *t, uint8_t *in) {
  const int ibs = t[F_IBS], rb = t[F_IN_ROW], lead = t[F_LEAD], carry = t[F_CARRY], from = t[F_CFROM];
  for (int ib = 0; ib < t[F_ICB]; ib++) {
    uint8_t *pl = in + ib * ibs + lead;
    for (int i = 0; i < carry * rb; i += V)
      aie::store_v(pl + i, aie::load_v<64>(pl + from * rb + i));
    zero64(pl + carry * rb, ibs - lead - carry * rb);
  }
}

// one input row of the max pool's blocks: padded column x+1 holds pixel x, even padded columns first
static inline void put_s2(uint8_t *d, const uint8_t *s, int win, int wk) {
  split_px(d + (wk + 1) * 8, d + 8, s, win); // pixel 2i -> odd plane i; pixel 2i+1 -> even plane i+1
}

#ifdef RN_PROFILE
// Measurement only (npu/tests/test_resnet18.py profile, built with -DRN_PROFILE): per op, P_N int32 past the pooled
// sums: the core timer at the start of the first and the end of the last call of each phase (activation, weight,
// output), and at the start of the last weight call (its duration times the slot count is the convolution's busy
// time). Reading the timer costs hundreds of cycles, so only those calls read it. rn_prof emits a dispatch's records.
enum Prof { P_A0, P_A1, P_W0, P_WL, P_W1, P_O0, P_O1, P_N };
static inline int32_t cycles() { return read_tm(0x340F8); } // the core module's Timer_Low
static inline int32_t *prof_rec(const uint8_t *ar, const int32_t *tab, int op) {
  return (int32_t *)(ar + tab[F_FEAT_OFF] + 512) + op * P_N;
}
struct ProfScope {
  int32_t *p;
  int f_end;
  ProfScope(const uint8_t *ar, const int32_t *tab, int op, int s, int n, int f_first, int f_last, int f_end)
      : p(prof_rec(ar, tab, op)), f_end(s == n - 1 ? f_end : -1) {
    if (s == 0 || (f_last >= 0 && s == n - 1)) {
      const int32_t c = cycles();
      if (s == 0)
        p[f_first] = c;
      if (f_last >= 0 && s == n - 1)
        p[f_last] = c;
    }
  }
  ~ProfScope() {
    if (f_end >= 0)
      p[f_end] = cycles();
  }
};
#define PROFILE(count, f_first, f_last, f_end)                                                                      \
  ProfScope prof_scope(ar, tab, op, s, tab[op * E + count], f_first, f_last, f_end)
#else
#define PROFILE(count, f_first, f_last, f_end)
#endif

} // namespace

extern "C" {

// Activation object `s` of op `op`: input rows.
void rn_act(const uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t op, int32_t s) {
  PROFILE(F_NACT, P_A0, -1, P_A1);
  const int32_t *t = tab + op * E;
  const int kind = t[F_KIND], ibs = t[F_IBS], in_row = t[F_IN_ROW], wk = t[F_WK], win = t[F_WIN];
  uint8_t *in = ar + t[F_IN_OFF];
  if (s == 0) {
    if (t[F_CARRY])
      carry_rows(t, in);
    else
      zero64(in, t[F_ZERO]);
    if (t[F_FLAGS] & FL_AVG_FIRST)
      zero64(ar + t[F_FEAT_OFF], t[F_NBC] * 32);
  }
  switch (kind) {
  case STEM: { // 4 RGBX rows an object
    const int n = t[F_NROWS] - 4 * s;
    for (int k = 0; k < 4 && k < n; k++)
      copy_bytes(in + (t[F_SLOT0] + 4 * s + k) * in_row + STEM_LEAD, obj + k * RGBX_ROW, RGBX_ROW);
    break;
  }
  case MAXP: { // input rows arrive as two objects (channel blocks 0-3, 4-7); this core's two blocks are in one
    const int blk0 = t[F_BLK0];
    if ((s & 1) != (blk0 >> 2))
      break;
    uint8_t *d = in + (t[F_SLOT0] + (s >> 1)) * in_row;
    for (int bl = 0; bl < 2; bl++)
      put_s2(d + bl * ibs, obj + ((blk0 & 3) + bl) * win * 8, win, wk);
    break;
  }
  case C3S1: // the row into its slot of every block's plane
    put_blocks(in + t[F_LEAD] + (t[F_SLOT0] + s) * in_row, ibs, obj, win * 8, t[F_ICB], win);
    break;
  case C3S2: // the row's even pixels to E, its odd ones to O
    split_blocks(in + t[F_LEAD] + (t[F_SLOT0] + s) * in_row, ibs, t[F_PB] * V, obj, win * 8, t[F_ICB], win);
    break;
  case C1S2: { // two even input rows an object, each only its even pixels
    const int wo = t[F_WOUT], half = t[F_ICB] * wo * 8;
    for (int h = 0; h < 2 && 2 * s + h < t[F_R]; h++)
      put_blocks(in + (2 * s + h) * in_row, ibs, obj + h * half, wo * 8, t[F_ICB], wo);
    break;
  }
  }
}

// Weight slot `s` of op `op`: block s / nchunk of this core, input-channel chunk s % nchunk (nchunk a power of 2).
void rn_w(const uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t op, int32_t s) {
  PROFILE(F_NW, P_W0, P_WL, P_W1);
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  const int32_t *t = tab + op * E;
  const int nchunk = t[F_NCHUNK];
  conv_slot(t, ar, (const int8_t *)obj, s >> __builtin_ctz(nchunk), s & (nchunk - 1));
}

// Output object `s` of op `op`: one output row of this core's blocks (the stem: one block's row; the last layer:
// its average-pool sums). The max pool computes its row here (and keeps it for the residual).
void rn_out(uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t op, int32_t s) {
  PROFILE(F_NOUT, P_O0, -1, P_O1);
  const int32_t *t = tab + op * E;
  const int kind = t[F_KIND], wk = t[F_WK], wo = t[F_WOUT], nbc = t[F_NBC];
  if (kind == MAXP) {
    maxpool_row(t, ar, obj, s);
    return;
  }
  if (t[F_FLAGS] & FL_AVG) {
    copy_bytes(obj, ar + t[F_FEAT_OFF], nbc * 32);
    return;
  }
  const uint8_t *st = ar + t[F_STAGE_OFF];
  if (kind == STEM) { // object s: row s / 2, block s % 2 (the core's blocks j and j + 4)
    get_blocks(obj, 0, st + ((s >> 1) * 2 + (s & 1)) * wk * 8, 0, 1, wo);
    return;
  }
  get_blocks(obj, wo * 8, st + s * nbc * wk * 8, wk * 8, nbc, wo);
}

#ifdef RN_PROFILE
// The profile records of ops [first, end) into one output object (896 bytes, zero padded).
void rn_prof(uint8_t *__restrict obj, const uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t first,
             int32_t end) {
  int32_t *o = (int32_t *)obj;
  const int32_t *p = prof_rec(ar, tab, first);
  const int n = (end - first) * P_N;
  for (int i = 0; i < 224; i++)
    o[i] = i < n ? p[i] : 0;
}
#endif

} // extern "C"
