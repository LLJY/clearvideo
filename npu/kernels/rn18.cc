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
//   IN     the pass's input rows in the layout the convolution reads, zero padded (`slot` = one input row):
//            C3S1  [slot][ICB][Wk+2][8]          padded column x+1 holds pixel x
//            C3S2  [slot][ICB][2][Wk+1][8]       even then odd padded columns (A2's stride-2 layout)
//            C1S2  [slot][ICB][Wk][8]            pixel x holds input pixel 2x (slots: the even input rows only)
//            STEM  [slot][STEM_LEAD + 4 W + pad]  RGBX row; pair q = 8 bytes at 8q + STEM_LEAD - 16, the
//                  pixels 2q-4, 2q-3 (the 7x7/2 stem is a 7-row x 4-pair stride-(2,1) convolution over pairs)
//            MAXP  [slot][2 blocks][2][Wk+1][8]  this core's two channel blocks, as C3S2
//   SKIP   [row][block][Wk][8] the residual operand of this core's blocks (u8 or s8)
//   STAGE  [row][block][Wk][8] the requantized outputs (u8, s8 for a downsample)
//   PART   [tile][64] int32 sums carried across input-channel chunks (one block at a time)
//   FEAT   int32 [blocks][8] the global average pool sums of the last layer (fused into its epilogue)
//
// Weight slot (SLOT_W + 64 bytes): [ICBc][taps][8 ic][8 oc] s8 (npu/kernels/pack.py order; the stem's taps are
// [ky][pair], its 8 lanes pixel-major RGBX), zero padded to SLOT_W, then int32 bias[8], mult[8] of the slot's
// output block. Arithmetic: npu/oracle.py `requant`, as cvk_common.h with a runtime shift and a u8 or s8 residual.
//
//===------------------------------------------------------------------------------------------------------===//
#include "cvk_common.h"

namespace {

enum Field {
  F_KIND, F_NACT, F_NW, F_NOUT, F_NIN, F_R, F_SLOT0, F_WIN, F_WK, F_WOUT,
  F_ICB, F_NBC, F_BLK0, F_NCHUNK, F_ICBC, F_SHIFT, F_SKIPM, F_FLAGS, F_IN_OFF, F_IN_ROW,
  F_SKIP_OFF, F_STAGE_OFF, F_PART_OFF, F_ZERO, F_FEAT_OFF, F_IBS, F_ROWSTEP, F_NROWS,
  E = 32
};
enum Kind { STEM = 0, MAXP = 1, C3S1 = 2, C3S2 = 3, C1S2 = 4 };
enum Flag { FL_OUT_S8 = 1, FL_SKIP = 2, FL_SKIP_S8 = 4, FL_AVG = 8, FL_AVG_FIRST = 16 };

constexpr int ACT = 3584;      // activation object bytes
constexpr int SLOT_W = 4608;   // weight bytes of a slot; bias[8], mult[8] follow
constexpr int STEM_LEAD = 64;  // bytes before pixel 0 of a stem row
constexpr int RGBX_ROW = 896;  // 224 pixels x 4 bytes

using MMUL = aie::mmul<8, 8, 8, uint8, int8>;
using v64i32 = aie::vector<int32, 64>;
using v64u8 = aie::vector<uint8, 64>;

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

struct Pass {
  const int32_t *t;
  uint8_t *ar;
  const uint8_t *in0; // the chunk's first input block
  int in_row, rowstep, pb_n, wk, bl, ibs, icbc, d1, d2;
  bool from, to;
  int32_t *part;
  v64i32 bias, mult;
};

static void finish_tile(const Pass &p, v64i32 s32, int tt) {
  const int32_t *t = p.t;
  const int r = tt / p.pb_n, pb = tt % p.pb_n;
  const int idx = ((r * t[F_NBC] + p.bl) * p.wk + pb * 8) * 8;
  uint8_t *st = p.ar + t[F_STAGE_OFF] + idx;
  const uint8_t *sk = p.ar + t[F_SKIP_OFF] + idx;
  const int fl = t[F_FLAGS], sh = t[F_SHIFT], skm = t[F_SKIPM];
  if (fl & FL_OUT_S8) {
    aie::store_v((int8_t *)st, requant<int8, 0>(s32, p.bias, p.mult, sh, sk, skm));
    return;
  }
  v64u8 y;
  if (!(fl & FL_SKIP))
    y = requant<uint8, 0>(s32, p.bias, p.mult, sh, sk, skm);
  else if (fl & FL_SKIP_S8)
    y = requant<uint8, 2>(s32, p.bias, p.mult, sh, sk, skm);
  else
    y = requant<uint8, 1>(s32, p.bias, p.mult, sh, sk, skm);
  aie::store_v(st, y);
  if (fl & FL_AVG) {
    int32_t *feat = (int32_t *)(p.ar + t[F_FEAT_OFF]) + p.bl * 8;
    const int valid = t[F_WOUT] - pb * 8;
    for (int px = 0; px < 8 && px < valid; px++)
      for (int c = 0; c < 8; c++)
        feat[c] += st[px * 8 + c];
  }
}

template <int KIND, int G>
static inline void tile_group(const Pass &p, int t0, const int8_t *__restrict w) {
  const uint8_t *b[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    const int tt = t0 + n, r = tt / p.pb_n, pb = tt % p.pb_n;
    b[n] = p.in0 + r * p.rowstep * p.in_row + pb * 64;
  }
  MMUL acc[G];
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    if (p.from) {
      aie::accum<acc32, 64> c;
      c.from_vector(aie::load_v<64>(p.part + (t0 + n) * 64), 0);
      acc[n] = c;
    } else {
      acc[n] = MMUL();
    }
  }
  const int R = p.in_row;
  if constexpr (KIND == STEM) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_NO_UNROLL
    for (int ky = 0; ky < 7; ky++) {
      AIE_LOOP_UNROLL_FULL
      for (int kq = 0; kq < 4; kq++) {
        aie::vector<int8, 64> bw = aie::load_v<64>(w + (ky * 4 + kq) * 64);
        AIE_LOOP_UNROLL_FULL
        for (int n = 0; n < G; n++)
          acc[n].mac(aie::load_unaligned_v<64>(b[n] + ky * R + kq * 8, 8), bw);
      }
    }
  } else if constexpr (KIND == C1S2) {
    const int ibs = p.ibs;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_NO_UNROLL
    for (int ib = 0; ib < p.icbc; ib++) {
      aie::vector<int8, 64> bw = aie::load_v<64>(w + ib * 64);
      AIE_LOOP_UNROLL_FULL
      for (int n = 0; n < G; n++)
        acc[n].mac(aie::load_v<64>(b[n] + ib * ibs), bw);
    }
  } else { // C3S1, C3S2: tap dx reads at d[dx] (stride 1: 0, 8, 16; stride 2: even plane, odd plane, even + 1)
    const int ibs = p.ibs, d1 = p.d1, d2 = p.d2;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_NO_UNROLL
    for (int ib = 0; ib < p.icbc; ib++) {
      const int8_t *wi = w + ib * 9 * 64;
      AIE_LOOP_UNROLL_FULL
      for (int tap = 0; tap < 9; tap++) {
        const int dy = tap / 3, dx = tap % 3;
        const int off = ib * ibs + dy * R + (dx == 0 ? 0 : dx == 1 ? d1 : d2);
        aie::vector<int8, 64> bw = aie::load_v<64>(wi + tap * 64);
        AIE_LOOP_UNROLL_FULL
        for (int n = 0; n < G; n++)
          acc[n].mac(aie::load_unaligned_v<64>(b[n] + off, 8), bw);
      }
    }
  }
  AIE_LOOP_UNROLL_FULL
  for (int n = 0; n < G; n++) {
    v64i32 s32 = acc[n].template to_vector<int32>(0);
    if (p.to)
      aie::store_v(p.part + (t0 + n) * 64, s32);
    else
      finish_tile(p, s32, t0 + n);
  }
}

template <int KIND>
static void conv_tiles(const Pass &p, const int8_t *w) {
  const int T = p.t[F_R] * p.pb_n;
  int t0 = 0;
  for (; t0 + 4 <= T; t0 += 4)
    tile_group<KIND, 4>(p, t0, w);
  for (; t0 < T; t0++)
    tile_group<KIND, 1>(p, t0, w);
}

// One weight slot: block `bl` of this core, input-channel chunk `k`, over every output row of the pass.
static void conv_slot(const int32_t *t, uint8_t *ar, const int8_t *w, int bl, int k) {
  Pass p;
  p.t = t;
  p.ar = ar;
  p.in_row = t[F_IN_ROW];
  p.ibs = t[F_IBS];
  p.icbc = t[F_ICBC];
  p.in0 = ar + t[F_IN_OFF] + k * p.icbc * p.ibs;
  p.rowstep = t[F_ROWSTEP];
  p.wk = t[F_WK];
  p.pb_n = p.wk >> 3;
  p.d1 = t[F_KIND] == C3S2 ? (p.wk + 1) * 8 : 8;
  p.d2 = t[F_KIND] == C3S2 ? 8 : 16;
  p.bl = bl;
  p.from = k > 0;
  p.to = k < t[F_NCHUNK] - 1;
  p.part = (int32_t *)(ar + t[F_PART_OFF]);
  p.bias = rep8((const int32_t *)(w + SLOT_W));
  p.mult = rep8((const int32_t *)(w + SLOT_W) + 8);
  switch (t[F_KIND]) {
  case STEM:
    p.in0 = ar + t[F_IN_OFF] + STEM_LEAD - 16;
    conv_tiles<STEM>(p, w);
    break;
  case C3S1:
  case C3S2:
    conv_tiles<C3S1>(p, w);
    break;
  case C1S2:
    conv_tiles<C1S2>(p, w);
    break;
  }
}

static void maxpool_row(const int32_t *t, const uint8_t *ar, uint8_t *out, int r) {
  const int wk = t[F_WK], in_row = t[F_IN_ROW], ibs = t[F_IBS];
  const uint8_t *in = ar + t[F_IN_OFF] + 2 * r * in_row;
  for (int bl = 0; bl < 2; bl++)
    for (int pb = 0; pb < (wk >> 3); pb++) {
      v64u8 m = aie::zeros<uint8, 64>();
      for (int dy = 0; dy < 3; dy++)
        for (int dx = 0; dx < 3; dx++)
          m = aie::max(m, aie::load_unaligned_v<64>(
                              in + dy * in_row + bl * ibs + (dx & 1) * (wk + 1) * 8 + (pb * 8 + (dx >> 1)) * 8, 8));
      aie::store_v(out + (bl * wk + pb * 8) * 8, m);
    }
}

// one input row of a stride-2 layer's blocks: padded column x+1 holds pixel x, even padded columns first
static inline void put_s2(uint8_t *d, const uint8_t *s, int win, int wk) {
  split_px(d + (wk + 1) * 8, d + 8, s, win); // pixel 2i -> odd plane i; pixel 2i+1 -> even plane i+1
}

#ifdef RN_PROFILE
// Measurement only (npu/tests/test_resnet18.py profile, built with -DRN_PROFILE): per op, P_N int32 past the pooled
// sums: the core timer at the start of the first and the end of the last call of each phase (activation, weight,
// output), and at the start of the last weight call (its duration times the slot count is the convolution's busy
// time). Reading the timer costs hundreds of cycles, so only those calls read it. rn_prof emits a dispatch's records.
enum Prof { P_A0, P_A1, P_W0, P_WL, P_W1, P_O0, P_O1, P_N = 8 };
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

// Activation object `s` of op `op`: input rows, else a residual row.
void rn_act(const uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t op, int32_t s) {
  PROFILE(F_NACT, P_A0, -1, P_A1);
  const int32_t *t = tab + op * E;
  const int kind = t[F_KIND], ibs = t[F_IBS], in_row = t[F_IN_ROW], wk = t[F_WK], win = t[F_WIN];
  if (s == 0) {
    zero64(ar + t[F_IN_OFF], t[F_ZERO]);
    if (t[F_FLAGS] & FL_AVG_FIRST)
      zero64(ar + t[F_FEAT_OFF], t[F_NBC] * 32);
  }
  if (s >= t[F_NIN]) { // residual row of this core's blocks
    const int r = s - t[F_NIN], nbc = t[F_NBC], wo = t[F_WOUT];
    for (int bl = 0; bl < nbc; bl++)
      copy_bytes(ar + t[F_SKIP_OFF] + (r * nbc + bl) * wk * 8, obj + (t[F_BLK0] + bl) * wo * 8, wo * 8);
    return;
  }
  uint8_t *in = ar + t[F_IN_OFF];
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
  case C3S1: {
    uint8_t *d = in + (t[F_SLOT0] + s) * in_row + 8;
    for (int ib = 0; ib < t[F_ICB]; ib++)
      copy_bytes(d + ib * ibs, obj + ib * win * 8, win * 8);
    break;
  }
  case C3S2: {
    uint8_t *d = in + (t[F_SLOT0] + s) * in_row;
    for (int ib = 0; ib < t[F_ICB]; ib++)
      put_s2(d + ib * ibs, obj + ib * win * 8, win, wk);
    break;
  }
  case C1S2: { // two even input rows an object, each only its even pixels
    const int wo = t[F_WOUT], half = t[F_ICB] * wo * 8;
    for (int h = 0; h < 2 && 2 * s + h < t[F_R]; h++) {
      uint8_t *d = in + (2 * s + h) * in_row;
      for (int ib = 0; ib < t[F_ICB]; ib++)
        copy_bytes(d + ib * ibs, obj + h * half + ib * wo * 8, wo * 8);
    }
    break;
  }
  }
}

// Weight slot `s` of op `op`: block s / nchunk of this core, input-channel chunk s % nchunk.
void rn_w(const uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t op, int32_t s) {
  PROFILE(F_NW, P_W0, P_WL, P_W1);
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  const int32_t *t = tab + op * E;
  const int nchunk = t[F_NCHUNK];
  conv_slot(t, ar, (const int8_t *)obj, s / nchunk, s % nchunk);
}

// Output object `s` of op `op`: one output row of this core's blocks (the stem: one block's row; the last layer:
// its average-pool sums).
void rn_out(uint8_t *__restrict obj, const uint8_t *__restrict ar, const int32_t *__restrict tab, int32_t op, int32_t s) {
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
    copy_bytes(obj, st + ((s >> 1) * 2 + (s & 1)) * wk * 8, wo * 8);
    return;
  }
  for (int bl = 0; bl < nbc; bl++)
    copy_bytes(obj + bl * wo * 8, st + (s * nbc + bl) * wk * 8, wo * 8);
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
