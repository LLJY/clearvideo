//===- lp.cc -- Longpipe medium kernels: the object handlers every segmentation core runs ------------------------===//
//
// npu/lp_plan.py is the specification (its docstring and `CoreModel`, which this file mirrors object by object);
// npu/lp_design.py is the core program that calls these four functions in this order for every op of a dispatch:
//
//   lp_ctrl  the op's control object (int32 fields, lp_fields.h) -> ctl, which the core program reads its counts from
//   lp_act   `nact` activation objects (2048 B of the pass's input stream): scatter this core's share into the arena
//   lp_w     `nw` weight slots: convolve the pass with each (K_MM), requantize after a block's last input chunk
//   lp_out   `nout` output objects (1024 B each) from the stage; the first one of a K_RS op computes the resize
//
// Arena (npu/lp_plan.py `in_geometry`): IN [ib][slot][position][8 x int16] the input rows, every row a multiple of 4
// pixels = 64 bytes (one vector holds a tile of 4 pixels x 8 channels), the 3x3 / 5x5 taps shifts of aligned vectors;
// SKIP the residual operand, STAGE the requantized outputs [row][block][pixel][8], PART the int32 sums
// [slice][tile][32] carried across input chunks (a resize's scratch).
//
// Arithmetic: int16 activations x two int8 weight slices (w = hi 2^6 + lo) on the 4x8x8 matrix unit, int32 sums, then
//   y = clip(rne_S((2^6 acc_hi + acc_lo + bias) mult [+ skip skip_mult]), lo, hi)       (npu/oracle.py `requant`)
// with 2^6 acc_hi + acc_lo + bias formed in int32 (npu/lp_plan.py `pack_slots` proves it fits for every input) and the
// product in 64 bits. Resize: (v + 8) >> 4 of the separable (1, 3) / (3, 1) sums.
//
//===------------------------------------------------------------------------------------------------------===//
#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "lp_fields.h"

namespace {

using MM = aie::mmul<4, 8, 8, int16, int8>;
using v32i16 = aie::vector<int16, 32>;
using v32i32 = aie::vector<int32, 32>;
using v64i8 = aie::vector<int8, 64>;

constexpr int NF = F_COUNT;       // ctl[NF] = column, ctl[NF + 1] = core row (j): the core's identity
constexpr int PXB = LP_PXB;       // bytes of a pixel (8 x int16)
constexpr int NJ = LP_NJ;

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int clampi(int v, int lo, int hi) { return imax(lo, imin(hi, v)); }

// bytes (a multiple of 64) from src to dst, both 64-byte aligned
static inline void copy64(uint8_t *__restrict d, const uint8_t *__restrict s, int bytes) {
  for (int i = 0; i < bytes; i += 64)
    aie::store_v(d + i, aie::load_v<64>(s + i));
}

// bytes (a multiple of 16) from src to dst, both 16-byte aligned
__attribute__((noinline)) static void copy16(uint8_t *__restrict d, const uint8_t *__restrict s, int bytes) {
  int i = 0;
  for (; i + 64 <= bytes; i += 64)
    aie::store_unaligned_v(d + i, aie::load_unaligned_v<64>(s + i, 16), 16);
  for (; i < bytes; i += 16)
    aie::store_v((int16_t *)(d + i), aie::load_v<8>((const int16_t *)(s + i)));
}

__attribute__((noinline)) static void zero16(uint8_t *d, int bytes) {
  int i = 0;
  const aie::vector<int16, 32> z = aie::zeros<int16, 32>();
  for (; i + 64 <= bytes; i += 64)
    aie::store_unaligned_v((int16_t *)(d + i), z, 16);
  for (; i < bytes; i += 16)
    aie::store_v((int16_t *)(d + i), aie::zeros<int16, 8>());
}

// What this core's pass reads and writes, from its control fields and its identity.
struct Geo {
  int col, j, rs, y0g, ya, ob0, px0, xa, xb, x00;
};

// x00: the source column of IN position 0 (a stride-1 row's position 0 is the core's first output pixel, a stride-2
// row's the first column its first pixel reads, a resize row's the first column it keeps)
static inline Geo geo(const int32_t *t) {
  Geo g;
  g.col = t[NF];
  g.j = t[NF + 1];
  g.rs = t[F_KIND] == LP_K_RS;
  g.y0g = g.col * t[F_RPC] + t[F_Y0];
  g.ya = ((g.y0g * t[F_YMUL]) >> t[F_YSH]) - t[F_PT];
  const int split = t[F_SPLIT];
  g.ob0 = split ? 0 : g.j * t[F_NB];
  g.px0 = split ? g.j * t[F_NPX] : 0;
  if (g.rs) {
    g.xa = imax((g.px0 >> 1) - 1, 0);
    g.xb = imin(((g.px0 + t[F_NPX]) >> 1) + 1, t[F_WIN]);
    g.x00 = g.xa;
  } else {
    const int c0 = g.px0 * t[F_STRIDE] - t[F_PL];
    g.xa = imax(c0, 0);
    g.xb = imin((g.px0 + t[F_NPX] - 1) * t[F_STRIDE] - t[F_PL] + t[F_K], t[F_WIN]);
    g.x00 = t[F_STRIDE] == 2 ? c0 : g.px0;
  }
  return g;
}

// ---- activations ------------------------------------------------------------------------------------------
// The stream of an op is its segments' rows, each row the four areas' bytes [area][block][pixel][8 x int16]. One
// activation object (2048 B) is a run of that stream; this core keeps its share of it: a residual segment's own area,
// a depthwise or resize op's own blocks, the pixels [xa, xb) of its window.
struct ActSeg {
  int kind, nba, npxa, split, ib0, ch0, dslot, cs, bytes;
  int lo_bl[NJ], hi_bl[NJ];    // the area's kept blocks [lo, hi)
};

static ActSeg aseg[3];
static int a_nseg, a_j, a_xa, a_xb, a_x00, a_stride, a_ps, a_ibs, a_rowb, a_nslot, a_nb, a_npx, a_dw, a_ob0;
static uint8_t *a_in, *a_skip;
// The cursor of the stream: segment, row, area, block, byte in the block's row of the area, bytes left in the segment.
static int st_g, st_left, st_row, st_a, st_bl, st_c0;

static void act_setup(const int32_t *t, uint8_t *ar) {
  const Geo g = geo(t);
  zero16(ar + t[F_IN_OFF] - t[F_LEAD], t[F_ZERO]);
  a_nseg = t[F_NSEG];
  a_j = g.j;
  a_xa = g.xa;
  a_xb = g.xb;
  a_x00 = g.x00;
  a_stride = g.rs ? 1 : t[F_STRIDE];
  a_ps = t[F_PS];
  a_ibs = t[F_IBS];
  a_rowb = t[F_ROWB];
  a_nslot = t[F_NSLOT];
  a_nb = t[F_NB];
  a_npx = t[F_NPX];
  a_dw = t[F_DW];
  a_ob0 = g.ob0;
  a_in = ar + t[F_IN_OFF];
  a_skip = ar + t[F_SKIP_OFF];
  for (int i = 0; i < a_nseg; i++) {
    const int sb = F_S0_KIND + i * SG_N;
    ActSeg &S = aseg[i];
    S.kind = t[sb + SG_KIND];
    S.nba = t[sb + SG_NBA];
    S.npxa = t[sb + SG_NPXA];
    S.split = t[sb + SG_SPLIT];
    S.ib0 = t[sb + SG_IB0];
    S.ch0 = t[sb + SG_CH0];
    S.bytes = t[sb + SG_BYTES];
    S.cs = __builtin_ctz(S.npxa * PXB);
    S.dslot = g.rs ? 0 : clampi(g.ya, 0, t[F_HIN] - t[sb + SG_NR]) - g.ya;
    for (int a = 0; a < NJ; a++) {
      int lo = 0, hi = S.nba;
      if (S.kind == 1) {
        hi = a == g.j ? S.nba : 0;
      } else if (a_dw) {
        const int b0 = S.split ? 0 : a * S.nba;   // the area's first block
        lo = clampi(g.ob0 - b0, 0, S.nba);
        hi = clampi(g.ob0 + a_nb - b0, 0, S.nba);
      }
      if (S.kind == 0 && S.split && (a * S.npxa >= g.xb || (a + 1) * S.npxa <= g.xa))
        hi = lo;
      S.lo_bl[a] = lo;
      S.hi_bl[a] = hi;
    }
  }
  st_g = 0;
  st_left = aseg[0].bytes;
  st_row = st_a = st_bl = st_c0 = 0;
}

// An X row (512 RGBX pixels): widened to int16 into lanes ch0.. of the pixels of block ib0.
static void x_row(const ActSeg &S, int row, const uint8_t *obj) {
  const int slot = row + S.dslot;
  if (slot < 0 || slot >= a_nslot)
    return;
  uint8_t *dst0 = a_in + S.ib0 * a_ibs + slot * a_rowb + S.ch0 * 2;
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (int x = a_xa; x < a_xb; x++) {
    const uint32_t v = *(const uint32_t *)(obj + x * 4);
    const int c = x - a_x00;
    const int p = a_stride == 2 ? (c & 1) * a_ps + (c >> 1) : c;
    int32_t *d = (int32_t *)(dst0 + p * PXB);
    d[0] = (int32_t)((v & 0xFFu) | ((v << 8) & 0xFF0000u));
    d[1] = (int32_t)(((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u));
  }
}

// n pixels of a tensor chunk at source columns [lo, hi) (src: the pixel lo) to block row dst of IN (position of lo)
static inline void put_px(uint8_t *plane, const uint8_t *src, int lo, int hi) {
  if (a_stride == 2) {
    for (int x = lo; x < hi; x++) {
      const int c = x - a_x00;
      aie::store_v((int16_t *)(plane + (((c & 1) * a_ps + (c >> 1)) << 4)), aie::load_v<8>((const int16_t *)(src + ((x - lo) << 4))));
    }
    return;
  }
  uint8_t *dp = plane + (lo - a_x00) * PXB;
  const int bytes = (hi - lo) << 4;
  if ((((uintptr_t)dp | (uintptr_t)src | (uintptr_t)bytes) & 63) == 0)
    copy64(dp, src, bytes);
  else
    copy16(dp, src, bytes);
}

static void copy_span(const ActSeg &S, int a, int row, int off, int m, const uint8_t *src) {
  if (S.kind == 1) { // residual: this core's area, contiguous in SKIP
    const int area = S.nba << S.cs;
    uint8_t *d = a_skip + row * area + off;
    if ((((uintptr_t)d | (uintptr_t)src | (uintptr_t)m) & 63) == 0)
      copy64(d, src, m);
    else
      copy16(d, src, m);
    return;
  }
  const int slot = row + S.dslot;
  if (slot < 0 || slot >= a_nslot)
    return;
  const int chunk = 1 << S.cs;
  const int ibase = (a_dw ? -a_ob0 : S.ib0) + (S.split ? 0 : a * S.nba);
  const int xbase = S.split ? a * S.npxa : 0;
  uint8_t *row0 = a_in + slot * a_rowb;
  while (m > 0) {
    const int bl = off >> S.cs, c0 = off & (chunk - 1), n = imin(m, chunk - c0);
    const int xf = xbase + (c0 >> 4);
    const int lo = imax(xf, a_xa), hi = imin(xf + (n >> 4), a_xb);
    if (lo < hi)
      put_px(row0 + (ibase + bl) * a_ibs, src + ((lo - xf) << 4), lo, hi);
    src += n;
    off += n;
    m -= n;
  }
}

// ---- weights / compute ------------------------------------------------------------------------------------
// The sums of a pass are [slice][tile][32] int32 (a tile: 4 pixels x 8 channels). A single-chunk op keeps a batch of
// tiles in BSUM; a multi-chunk op's chunks accumulate in place in its PART region, which the last chunk's epilogue reads.
constexpr int BATCH = 8; // tiles per batch
alignas(64) static int32_t bsum[2 * BATCH * 32];
alignas(64) static int32_t rep[64]; // the block's bias[32], mult[32]: its 8 channels' values for each of 4 pixels

static inline void acc_load(MM &m, const int32_t *p) { m = MM(aie::load_v<32>(p)); }

static inline void acc_init(MM &ah0, MM &ah1, MM &al0, MM &al1, const int32_t *ih, const int32_t *il) {
  if (ih) { // a later chunk continues the sums of the earlier ones
    acc_load(ah0, ih);
    acc_load(ah1, ih + 32);
    acc_load(al0, il);
    acc_load(al1, il + 32);
  }
}

static inline void acc_store(MM &ah0, MM &ah1, MM &al0, MM &al1, int32_t *oh, int32_t *ol) {
  aie::store_v(oh, ah0.template to_vector<int32>(0));
  aie::store_v(oh + 32, ah1.template to_vector<int32>(0));
  aie::store_v(ol, al0.template to_vector<int32>(0));
  aie::store_v(ol + 32, al1.template to_vector<int32>(0));
}

#define LP_MAC4(a0, a1, bh, bl)                                                                                     \
  ah0.mac(a0, bh);                                                                                                  \
  al0.mac(a0, bl);                                                                                                  \
  ah1.mac(a1, bh);                                                                                                  \
  al1.mac(a1, bl)

// The sums of a tile pair (tiles t, t + 1 of 4 pixels) over nib input blocks, continuing ih / il (hi / lo sums of the
// two tiles) when given, into oh / ol. p: tile t of row slot 0 of the first block (int16 elements), ibs / rowb:
// elements between blocks / rows, ps: elements between a stride-2 row's planes; wh / wl: the pair's hi / lo weight
// slices [ib][tap][8 ic][8 oc].
using MacFn = void (*)(const int16_t *p, int ibs, int rowb, int ps, int nib, const int8_t *wh, const int8_t *wl,
                       const int32_t *ih, const int32_t *il, int32_t *oh, int32_t *ol);

// 1x1
static void mac1(const int16_t *p, int ibs, int, int, int nib, const int8_t *wh, const int8_t *wl, const int32_t *ih,
                 const int32_t *il, int32_t *oh, int32_t *ol) {
  MM ah0, al0, ah1, al1;
  acc_init(ah0, ah1, al0, al1, ih, il);
  for (int ib = 0; ib < nib; ib++) {
    const v32i16 a0 = aie::load_v<32>(p + ib * ibs), a1 = aie::load_v<32>(p + ib * ibs + 32);
    const v64i8 bh = aie::load_v<64>(wh + ib * 64), bl = aie::load_v<64>(wl + ib * 64);
    LP_MAC4(a0, a1, bh, bl);
  }
  acc_store(ah0, ah1, al0, al1, oh, ol);
}

// One input row of a tile pair, KxK stride 1: tap dx of a tile is the tile's vector shifted by dx - K / 2 pixels,
// from its neighbours
template <int K>
static inline void row_s1(MM &ah0, MM &al0, MM &ah1, MM &al1, const int16_t *r, const int8_t *th, const int8_t *tl) {
  constexpr int PL = (K - 1) / 2;
  const v32i16 vm = aie::load_v<32>(r - 32), v0 = aie::load_v<32>(r), v1 = aie::load_v<32>(r + 32),
               v2 = aie::load_v<32>(r + 64);
  AIE_LOOP_UNROLL_FULL
  for (int dx = 0; dx < K; dx++) {
    const int s = (dx - PL) * 8;
    v32i16 a0 = v0, a1 = v1;
    if (s < 0) {
      a0 = aie::shuffle_up_fill(v0, vm, -s);
      a1 = aie::shuffle_up_fill(v1, v0, -s);
    } else if (s > 0) {
      a0 = aie::shuffle_down_fill(v0, v1, s);
      a1 = aie::shuffle_down_fill(v1, v2, s);
    }
    const v64i8 bh = aie::load_v<64>(th + dx * 64), bl = aie::load_v<64>(tl + dx * 64);
    LP_MAC4(a0, a1, bh, bl);
  }
}

// One input row of a tile pair, KxK stride 2: tap dx reads plane dx & 1 (the even source columns, the odd ones),
// shifted by dx / 2 pixels
template <int K>
static inline void row_s2(MM &ah0, MM &al0, MM &ah1, MM &al1, const int16_t *r, int ps, const int8_t *th,
                          const int8_t *tl) {
  AIE_LOOP_UNROLL_FULL
  for (int dx = 0; dx < K; dx++) {
    const int16_t *q = r + (dx & 1) * ps;
    const int s = (dx >> 1) * 8;
    const v32i16 x0 = aie::load_v<32>(q), x1 = aie::load_v<32>(q + 32);
    v32i16 a0 = x0, a1 = x1;
    if (s > 0) {
      const v32i16 x2 = aie::load_v<32>(q + 64);
      a0 = aie::shuffle_down_fill(x0, x1, s);
      a1 = aie::shuffle_down_fill(x1, x2, s);
    }
    const v64i8 bh = aie::load_v<64>(th + dx * 64), bl = aie::load_v<64>(tl + dx * 64);
    LP_MAC4(a0, a1, bh, bl);
  }
}

// KxK: the 3x3's rows are unrolled, the 5x5's (the depthwise ones: one block) looped
template <int K, int S>
static void mac_k(const int16_t *p, int ibs, int rowb, int ps, int nib, const int8_t *wh, const int8_t *wl,
                  const int32_t *ih, const int32_t *il, int32_t *oh, int32_t *ol) {
  MM ah0, al0, ah1, al1;
  acc_init(ah0, ah1, al0, al1, ih, il);
  AIE_LOOP_NO_UNROLL
  for (int ib = 0; ib < nib; ib++) {
    const int16_t *pb = p + ib * ibs;
    const int8_t *bh = wh + ib * K * K * 64, *bl = wl + ib * K * K * 64;
    if constexpr (K == 3) {
      AIE_LOOP_UNROLL_FULL
      for (int dy = 0; dy < 3; dy++) {
        if constexpr (S == 1)
          row_s1<K>(ah0, al0, ah1, al1, pb + dy * rowb, bh + dy * K * 64, bl + dy * K * 64);
        else
          row_s2<K>(ah0, al0, ah1, al1, pb + dy * rowb, ps, bh + dy * K * 64, bl + dy * K * 64);
      }
    } else {
      AIE_LOOP_NO_UNROLL
      for (int dy = 0; dy < K; dy++) {
        if constexpr (S == 1)
          row_s1<K>(ah0, al0, ah1, al1, pb + dy * rowb, bh + dy * K * 64, bl + dy * K * 64);
        else
          row_s2<K>(ah0, al0, ah1, al1, pb + dy * rowb, ps, bh + dy * K * 64, bl + dy * K * 64);
      }
    }
  }
  acc_store(ah0, ah1, al0, al1, oh, ol);
}

// y = clip(rne_S(mult (2^6 hi + lo + bias) [+ skipm sk]), lo, hi) of nt tiles: hi / lo [tile][32] int32 sums, dst / sk
// [tile][32] int16. WIDE: the sum in 64 bits (the int32 one could overflow).
template <bool SKIP, bool WIDE>
static void epi(const int32_t *__restrict hi, const int32_t *__restrict lo, int16_t *__restrict dst,
                const int16_t *__restrict sk, int nt, int shift, int vlo, int vhi, int skipm) {
  const v32i32 bias = aie::load_v<32>(rep), mult = aie::load_v<32>(rep + 32);
  const v32i16 lov = aie::broadcast<int16, 32>((int16_t)vlo), hiv = aie::broadcast<int16, 32>((int16_t)vhi);
  const v32i32 smv = aie::broadcast<int32, 32>(skipm);
  AIE_LOOP_MIN_ITERATION_COUNT(2)
  for (int i = 0; i < nt; i++) {
    const v32i32 vh = aie::load_v<32>(hi + 32 * i), vl = aie::load_v<32>(lo + 32 * i);
    aie::accum<acc64, 32> p;
    if constexpr (WIDE) { // 2^6 mult acc_hi + mult (acc_lo + bias) in 64 bits
      p = aie::mul(vh, aie::upshift(mult, 6));
      p = aie::mac(p, aie::add(vl, bias), mult);
    } else {
      p = aie::mul(aie::add(aie::add(aie::upshift(vh, 6), vl), bias), mult);
    }
    if constexpr (SKIP)
      p = aie::mac(p, aie::unpack(aie::load_v<32>(sk + 32 * i)), smv);
    v32i16 y = p.template to_vector<int16>(shift);
    aie::store_v(dst + 32 * i, aie::max(aie::min(y, hiv), lov));
  }
}

// The head: channel 0 of each pixel through the alpha table, nt tiles of 4 u8 pixels
static void epi_alpha(const int32_t *__restrict hi, const int32_t *__restrict lo, uint8_t *__restrict dst,
                      const uint8_t *__restrict lut, int nt, int shift, int vlo, int vhi) {
  const v32i32 bias = aie::load_v<32>(rep), mult = aie::load_v<32>(rep + 32);
  const v32i16 lov = aie::broadcast<int16, 32>((int16_t)vlo), hiv = aie::broadcast<int16, 32>((int16_t)vhi);
  for (int i = 0; i < nt; i++) {
    const v32i32 vh = aie::load_v<32>(hi + 32 * i), vl = aie::load_v<32>(lo + 32 * i);
    aie::accum<acc64, 32> p = aie::mul(aie::add(aie::add(aie::upshift(vh, 6), vl), bias), mult);
    const v32i16 y = aie::max(aie::min(p.template to_vector<int16>(shift), hiv), lov);
    for (int m = 0; m < 4; m++)
      dst[4 * i + m] = lut[y.get(m * 8) + 128];
  }
}

// One weight slot: output block group `s / nchunk` (nob blocks), input chunk `s % nchunk`, over every tile pair of
// the pass; after a block's last chunk its requantized outputs go to the stage.
static void conv_slot(const int32_t *t, uint8_t *ar, const uint8_t *wb, int s) {
  const int nchunk = t[F_NCHUNK], icbc = t[F_ICBC], nob = t[F_NOB], K = t[F_K], stride = t[F_STRIDE], dw = t[F_DW];
  const int R = t[F_R], npx = t[F_NPX], nb = t[F_NB], tpn = npx >> 2;
  const int grp = s / nchunk, kc = s - grp * nchunk;
  const int n = icbc * K * K;
  const int ibs = t[F_IBS] >> 1, rowb = t[F_ROWB] >> 1, ps = t[F_PS] << 3;
  const int16_t *in = (const int16_t *)(ar + t[F_IN_OFF]);
  const int slice = nob * n * 64;
  const uint8_t *lut = wb + LP_LUT_AT;
  const int shift = t[F_SHIFT], flags = t[F_FLAGS], vlo = t[F_LO], vhi = t[F_HI], skipm = t[F_SKIPM];
  const bool skip = t[F_S0_KIND + (t[F_NSEG] - 1) * SG_N + SG_KIND] == 1, alpha = (flags & LP_FL_ALPHA) != 0;
  const bool last = kc == nchunk - 1, wide = (flags & LP_FL_WIDE) != 0;
  const MacFn mac = K == 1 ? mac1 : K == 3 ? (stride == 1 ? mac_k<3, 1> : mac_k<3, 2>) : (stride == 1 ? mac_k<5, 1> : mac_k<5, 2>);
  int32_t *part = (int32_t *)(ar + t[F_PART_OFF]);
  int16_t *stage = (int16_t *)(ar + t[F_STAGE_OFF]);
  const int16_t *skp = (const int16_t *)(ar + t[F_SKIP_OFF]);
  const int plen = R * tpn * 32;
  for (int bl = 0; bl < nob; bl++) {
    const int blk = grp * nob + bl;
    if (blk >= nb)
      break;
    const int8_t *wh = (const int8_t *)wb + bl * n * 64, *wl = wh + slice;
    const int32_t *aux = (const int32_t *)(wb + LP_SLOT_W + bl * 64);
    const aie::vector<int32, 8> b8 = aie::load_v<8>(aux), m8 = aie::load_v<8>(aux + 8);
    const aie::vector<int32, 16> b16 = aie::concat(b8, b8), m16 = aie::concat(m8, m8);
    aie::store_v(rep, aie::concat(b16, b16));
    aie::store_v(rep + 32, aie::concat(m16, m16));
    const int16_t *inb = in + (dw ? blk : kc * icbc) * ibs;
    for (int rr = 0; rr < R; rr++) {
      const int16_t *row = inb + rr * stride * rowb;
      for (int tile = 0, nt; tile < tpn; tile += nt) {
        nt = imin(BATCH, tpn - tile);
        int32_t *oh = nchunk == 1 ? bsum : part + (rr * tpn + tile) * 32;
        int32_t *ol = nchunk == 1 ? bsum + BATCH * 32 : oh + plen;
#ifndef LP_PROF_NOMAC
        for (int u = 0; u < nt; u += 2)
          mac(row + (tile + u) * 32, ibs, rowb, ps, icbc, wh, wl, kc ? oh + u * 32 : nullptr, kc ? ol + u * 32 : nullptr,
              oh + u * 32, ol + u * 32);
#endif
#ifndef LP_PROF_NOEPI
        if (!last)
          continue;
        const int off = ((rr * nb + blk) * npx + tile * 4) * 8;
        if (alpha)
          epi_alpha(oh, ol, ar + t[F_STAGE_OFF] + rr * npx + tile * 4, lut, nt, shift, vlo, vhi);
        else if (wide)
          skip ? epi<true, true>(oh, ol, stage + off, skp + off, nt, shift, vlo, vhi, skipm)
               : epi<false, true>(oh, ol, stage + off, skp + off, nt, shift, vlo, vhi, skipm);
        else
          skip ? epi<true, false>(oh, ol, stage + off, skp + off, nt, shift, vlo, vhi, skipm)
               : epi<false, false>(oh, ol, stage + off, skp + off, nt, shift, vlo, vhi, skipm);
#endif
      }
    }
  }
}

// ---- resize -----------------------------------------------------------------------------------------------
static void resize(const int32_t *t, uint8_t *ar) {
  aie::set_rounding(aie::rounding_mode::floor);
  aie::set_saturation(aie::saturation_mode::saturate);
  const Geo g = geo(t);
  const int R = t[F_R], nb = t[F_NB], npx = t[F_NPX], hin = t[F_HIN], nr = t[F_NSLOT];
  const int n = g.xb - g.xa;
  const int base = clampi(g.ya, 0, hin - nr);
  const int delta = (g.px0 >> 1) - g.xa;
  const int rowb16 = t[F_ROWB] >> 1, ibs16 = t[F_IBS] >> 1;
  const int16_t *in = (const int16_t *)(ar + t[F_IN_OFF]);
  int16_t *vt = (int16_t *)(ar + t[F_PART_OFF]); // the vertical sums of one output row: [1 + k] = source column xa + k
  int16_t *stage = (int16_t *)(ar + t[F_STAGE_OFF]);
  aie::accum<acc32, 32> init;
  init.from_vector(aie::broadcast<int32, 32>(8), 0);
  for (int ib = 0; ib < nb; ib++) {
    for (int r = 0; r < R; r++) {
      const int Y = g.y0g + r, i = Y >> 1, odd = Y & 1;
      const int ra = clampi(odd ? i : i - 1, 0, hin - 1) - base, rb = clampi(odd ? i + 1 : i, 0, hin - 1) - base;
      const int wa = odd ? 3 : 1, wb = 4 - wa;
      const int16_t *A = in + ib * ibs16 + ra * rowb16, *B = in + ib * ibs16 + rb * rowb16;
      for (int k = 0; k < n; k += 4) {
        aie::accum<acc32, 32> acc = aie::mul(aie::load_unaligned_v<32>(A + k * 8, 8), (int16_t)wa);
        acc = aie::mac(acc, aie::load_unaligned_v<32>(B + k * 8, 8), (int16_t)wb);
        aie::store_unaligned_v(vt + (1 + k) * 8, acc.template to_vector<int16>(0), 8);
      }
      aie::store_v(vt, aie::load_v<8>(vt + 8));
      aie::store_v(vt + (n + 1) * 8, aie::load_v<8>(vt + n * 8));
      int16_t *dst = stage + (r * nb + ib) * npx * 8;
      for (int m = 0; m < (npx >> 1); m += 4) {
        const int ii = m + delta;
        const v32i16 prev = aie::load_unaligned_v<32>(vt + ii * 8, 8);
        const v32i16 cur = aie::load_unaligned_v<32>(vt + (ii + 1) * 8, 8);
        const v32i16 nxt = aie::load_unaligned_v<32>(vt + (ii + 2) * 8, 8);
        aie::accum<acc32, 32> e = aie::mac(aie::mac(init, cur, (int16_t)3), prev, (int16_t)1);
        aie::accum<acc32, 32> o = aie::mac(aie::mac(init, cur, (int16_t)3), nxt, (int16_t)1);
        const v32i16 ev = e.template to_vector<int16>(4), od = o.template to_vector<int16>(4);
        auto [lo, hi] = aie::interleave_zip(ev, od, 8);
        aie::store_unaligned_v(dst + 2 * m * 8, lo, 8);
        aie::store_unaligned_v(dst + (2 * m + 4) * 8, hi, 8);
      }
    }
  }
}

} // namespace

extern "C" {

void lp_ctrl(const uint8_t *__restrict obj, int32_t *__restrict ctl) {
  const int32_t *o = (const int32_t *)obj;
  for (int i = 0; i < NF; i++)
    ctl[i] = o[i];
}

void lp_act(const uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict t, int32_t s) {
  if (s == 0)
    act_setup(t, ar);
  int pos = 0;
  while (pos < LP_G_A && st_g < a_nseg) {
    const ActSeg &S = aseg[st_g];
    int adv;
    if (S.kind == 2) { // an X row is one object
      x_row(S, st_row, obj + pos);
      adv = LP_X_ROW;
      st_row++;
    } else {
      const int chunk = 1 << S.cs, area = S.nba << S.cs;
      const int room = imin(LP_G_A - pos, st_left);
      const int off = (st_bl << S.cs) + st_c0;
      const int lo = S.lo_bl[st_a] << S.cs, hi = S.hi_bl[st_a] << S.cs;
      if (off < lo || off >= hi) { // not this core's: on to its first kept block, or the area's end
        adv = imin(room, (off < lo ? lo : area) - off);
      } else {
        adv = imin(room, hi - off);
        copy_span(S, st_a, st_row, off, adv, obj + pos);
      }
      const int noff = off + adv;
      if (noff == area) {
        st_bl = st_c0 = 0;
        if (++st_a == NJ) {
          st_a = 0;
          st_row++;
        }
      } else {
        st_bl = noff >> S.cs;
        st_c0 = noff & (chunk - 1);
      }
    }
    pos += adv;
    st_left -= adv;
    if (st_left == 0) {
      st_g++;
      st_row = st_a = st_bl = st_c0 = 0;
      if (st_g < a_nseg)
        st_left = aseg[st_g].bytes;
    }
  }
}

void lp_w(const uint8_t *__restrict wb, uint8_t *__restrict ar, const int32_t *__restrict t, int32_t s) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  conv_slot(t, ar, wb, s);
}

void lp_out(uint8_t *__restrict obj, uint8_t *__restrict ar, const int32_t *__restrict t, int32_t s) {
  if (s == 0 && t[F_KIND] == LP_K_RS)
    resize(t, ar);
  const uint8_t *st = ar + t[F_STAGE_OFF];
  if (t[F_FLAGS] & LP_FL_ALPHA) {
    copy16(obj, st + s * LP_G_O, LP_G_O);
    return;
  }
  const int nk = t[F_NK], r = s / nk, kk = s - r * nk, area = t[F_AREA];
  copy16(obj, st + r * area + kk * LP_G_O, imin(LP_G_O, area - kk * LP_G_O));
}

#ifdef LP_PROFILE
// Measurement only (npu/tests/test_longpipe.py profile): the core program laps a stopwatch (the core module's Timer_Low)
// at every boundary between a wait on a stream (the lock acquire) and the kernel call behind it; lp_lap adds the
// cycles since the previous lap to a field of the op's record. The records are PR_N int32 per op (lp_plan.py
// PROF_FIELDS) at the arena's end (past LP_ARENA), then the previous lap's timer value at PR_LAST; the dispatch's
// closing control object (lp_plan.py prof_ctrl) drains them through lp_out. A first wait (s == 0) is also added to
// the field PR_FIRST above it.
enum Prof { PR_N = 16, PR_FIRST = 8, PR_LAST = 384 };
static inline int32_t cycles() { return read_tm(0x340F8); }

void lp_lap(uint8_t *__restrict ar, int32_t op, int32_t field, int32_t s) {
  int32_t *prof = (int32_t *)(ar + LP_ARENA);
  const int32_t now = cycles();
  int32_t *r = prof + op * PR_N + field;
  const int32_t d = now - prof[PR_LAST];
  r[0] += d;
  r[PR_FIRST] += s == 0 ? d : 0;
  prof[PR_LAST] = now;
}

// T0 (the start of an op: its record zeroed first, and for op 0 the stopwatch started) or T1 (the end): the timer
// into the field
void lp_mark(uint8_t *__restrict ar, int32_t op, int32_t field) {
  int32_t *prof = (int32_t *)(ar + LP_ARENA);
  int32_t *r = prof + op * PR_N;
  const int32_t now = cycles();
  if (field == 0) {
    for (int i = 0; i < PR_N; i++)
      r[i] = 0;
    if (op == 0)
      prof[PR_LAST] = now;
  }
  r[field] = now;
}
#endif

} // extern "C"
