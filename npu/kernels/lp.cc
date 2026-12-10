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
// Arena (npu/lp_plan.py): IN [ib][slot][position][8 x int16] the input rows in the layout the convolution reads (stride 1:
// position = x - x0, stride 2: even then odd plane), SKIP the residual operand, STAGE the requantized outputs
// [row][block][pixel][8], PART the int32 sums [slice][tile][32] carried across input chunks.
//
// Arithmetic: int16 activations x two int8 weight slices (w = hi 2^6 + lo) on the 4x8x8 matrix unit, int32 sums, then
//   y = clip(rne_S((2^6 acc_hi + acc_lo + bias) mult [+ skip skip_mult]), lo, hi)       (npu/oracle.py `requant`)
// as 2^6 mult acc_hi + mult (acc_lo + bias) in 64 bits. Resize: (v + 8) >> 4 of the separable (1, 3) / (3, 1) sums.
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

// n pixels (16 bytes each), both pointers 16-byte aligned
static inline void copy_px(int16_t *__restrict d, const int16_t *__restrict s, int n) {
  for (int i = 0; i < n; i++)
    aie::store_v(d + i * 8, aie::load_v<8>(s + i * 8));
}

// bytes (a multiple of 16) from src to dst, both 16-byte aligned
static void copy16(uint8_t *__restrict d, const uint8_t *__restrict s, int bytes) {
  int i = 0;
  for (; i + 64 <= bytes; i += 64)
    aie::store_unaligned_v(d + i, aie::load_unaligned_v<64>(s + i, 16), 16);
  for (; i < bytes; i += 16)
    aie::store_v((int16_t *)(d + i), aie::load_v<8>((const int16_t *)(s + i)));
}

static void zero16(uint8_t *d, int bytes) {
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
    g.x00 = g.px0 * t[F_STRIDE] - t[F_PL];
    g.xa = imax(g.x00, 0);
    g.xb = imin((g.px0 + t[F_NPX] - 1) * t[F_STRIDE] - t[F_PL] + t[F_K], t[F_WIN]);
  }
  return g;
}

// IN position of source column x
static inline int posx(const int32_t *t, const Geo &g, int x) {
  const int c = x - g.x00;
  if (!g.rs && t[F_STRIDE] == 2)
    return (c & 1) * t[F_PS] + (c >> 1);
  return c;
}

// IN slot of source row `row` of segment sb's stream, or -1
static inline int slot_of(const int32_t *t, const Geo &g, int sb, int row) {
  const int slot = g.rs ? row : clampi(g.ya, 0, t[F_HIN] - t[sb + SG_NR]) + row - g.ya;
  return (slot >= 0 && slot < t[F_NSLOT]) ? slot : -1;
}

// ---- activations ------------------------------------------------------------------------------------------
// The cursor of the stream: segment, row, area, block, byte in the block's row of the area.
static int st_g, st_left, st_row, st_a, st_bl, st_c0;

static void copy_run(const int32_t *t, const Geo &g, uint8_t *ar, int sb, int row, int a, int bl, int px,
                     const uint8_t *data, int npix) {
  if (t[sb + SG_KIND] == 1) { // residual: only this core's area
    if (a == g.j)
      copy_px((int16_t *)(ar + t[F_SKIP_OFF] + ((row * t[F_NB] + bl) * t[F_NPX] + px) * PXB), (const int16_t *)data, npix);
    return;
  }
  const int slot = slot_of(t, g, sb, row);
  if (slot < 0)
    return;
  const int split = t[sb + SG_SPLIT];
  const int b = (split ? 0 : a * t[sb + SG_NBA]) + bl;
  const int xf = (split ? a * t[sb + SG_NPXA] : 0) + px;
  int ib;
  if (t[F_DW]) {
    if (b < g.ob0 || b >= g.ob0 + t[F_NB])
      return;
    ib = b - g.ob0;
  } else {
    ib = t[sb + SG_IB0] + b;
  }
  const int lo = imax(xf, g.xa), hi = imin(xf + npix, g.xb);
  if (lo >= hi)
    return;
  int16_t *row_p = (int16_t *)(ar + t[F_IN_OFF] + ib * t[F_IBS] + slot * t[F_ROWB]);
  const int16_t *src = (const int16_t *)data + (lo - xf) * 8;
  if (g.rs || t[F_STRIDE] == 1) {
    copy_px(row_p + (lo - g.x00) * 8, src, hi - lo);
  } else {
    const int ps = t[F_PS];
    for (int x = lo; x < hi; x++) {
      const int c = x - g.x00;
      aie::store_v(row_p + ((c & 1) * ps + (c >> 1)) * 8, aie::load_v<8>(src + (x - lo) * 8));
    }
  }
}

// An X row (512 RGBX pixels): widened to int16 into lanes ch0.. of the pixels of block ib0.
static void x_row(const int32_t *t, const Geo &g, uint8_t *ar, int sb, int row, const uint8_t *obj) {
  const int slot = slot_of(t, g, sb, row);
  if (slot < 0)
    return;
  uint8_t *dst0 = ar + t[F_IN_OFF] + t[sb + SG_IB0] * t[F_IBS] + slot * t[F_ROWB] + t[sb + SG_CH0] * 2;
  for (int x = g.xa; x < g.xb; x++) {
    const uint8_t *q = obj + x * 4;
    int32_t *d = (int32_t *)(dst0 + posx(t, g, x) * PXB);
    d[0] = q[0] | ((int32_t)q[1] << 16);
    d[1] = q[2] | ((int32_t)q[3] << 16);
  }
}

// ---- weights / compute ------------------------------------------------------------------------------------
alignas(64) static int32_t rep_bias[32], rep_mult[32], rep_m64[32];
static int32_t aoff[40]; // int16 offset of (ib, tap) from a tile's first pixel

// One tile pair (8 pixels) x one output block: the sums over every (ib, tap), then the requantized outputs.
template <bool SKIP, bool ALPHA>
static inline void tile_pair(const int32_t *t, uint8_t *ar, const int16_t *p0, const int8_t *wh, const int8_t *wl, int n,
                             int kc, int nchunk, int rr, int tp, int blk, const uint8_t *lut) {
  MM ah0, al0, ah1, al1;
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(1)
#ifdef LP_PROF_NOMAC // measurement only: no matrix work (the epilogue alone), see the profile section
  for (int i = 0; i < 0 * n; i++) {
#else
  for (int i = 0; i < n; i++) {
#endif
    const int16_t *p = p0 + aoff[i];
    const v32i16 a0 = aie::load_unaligned_v<32>(p, 8);
    const v32i16 a1 = aie::load_unaligned_v<32>(p + 32, 8);
    const v64i8 bh = aie::load_v<64>(wh + i * 64);
    const v64i8 bl = aie::load_v<64>(wl + i * 64);
    ah0.mac(a0, bh);
    al0.mac(a0, bl);
    ah1.mac(a1, bh);
    al1.mac(a1, bl);
  }
#ifdef LP_PROF_NOEPI // measurement only: the sums narrowed and stored to the stage, no requantization
  {
    const int nb0 = t[F_NB], npx0 = t[F_NPX];
    const v32i16 v0 = aie::add(ah0.template to_vector<int16>(0), al0.template to_vector<int16>(0));
    const v32i16 v1 = aie::add(ah1.template to_vector<int16>(0), al1.template to_vector<int16>(0));
    if constexpr (ALPHA) {
      uint8_t *st8 = ar + t[F_STAGE_OFF] + rr * npx0 + tp * 4;
      for (int m = 0; m < 4; m++) {
        st8[m] = v0.get(m * 8);
        st8[m + 4] = v1.get(m * 8);
      }
    } else {
      int16_t *dst = (int16_t *)(ar + t[F_STAGE_OFF]) + ((rr * nb0 + blk) * npx0 + tp * 4) * 8;
      aie::store_unaligned_v(dst, v0, 8);
      aie::store_unaligned_v(dst + 32, v1, 8);
    }
    return;
  }
#endif
  const int npx = t[F_NPX], nb = t[F_NB], tpn = npx >> 2, R = t[F_R];
  const int shift = t[F_SHIFT];
  const v32i32 bias = aie::load_v<32>(rep_bias), mult = aie::load_v<32>(rep_mult), m64 = aie::load_v<32>(rep_m64);
  const v32i16 lov = aie::broadcast<int16, 32>((int16_t)t[F_LO]), hiv = aie::broadcast<int16, 32>((int16_t)t[F_HI]);
  MM *ah[2] = {&ah0, &ah1}, *al[2] = {&al0, &al1};
  for (int q = 0; q < 2; q++) {
    const int tp1 = tp + q;
    v32i32 vh = ah[q]->template to_vector<int32>(0), vl = al[q]->template to_vector<int32>(0);
    int32_t *part = (int32_t *)(ar + t[F_PART_OFF]) + (rr * tpn + tp1) * 32;
    if (kc > 0) {
      vh = aie::add(vh, aie::load_v<32>(part));
      vl = aie::add(vl, aie::load_v<32>(part + R * tpn * 32));
    }
    if (kc < nchunk - 1) {
      aie::store_v(part, vh);
      aie::store_v(part + R * tpn * 32, vl);
      continue;
    }
    aie::accum<acc64, 32> p = aie::mul(vh, m64);
    p = aie::mac(p, aie::add(vl, bias), mult);
    if constexpr (SKIP) {
      const v32i16 sk = aie::load_unaligned_v<32>((const int16_t *)(ar + t[F_SKIP_OFF]) + ((rr * nb + blk) * npx + tp1 * 4) * 8, 8);
      const v32i32 sk32 = aie::unpack(sk);
      p = aie::mac(p, sk32, aie::broadcast<int32, 32>(t[F_SKIPM]));
    }
    v32i16 y = p.template to_vector<int16>(shift);
    y = aie::max(aie::min(y, hiv), lov);
    if constexpr (ALPHA) {
      uint8_t *st8 = ar + t[F_STAGE_OFF] + rr * npx + tp1 * 4;
      for (int m = 0; m < 4; m++)
        st8[m] = lut[y.get(m * 8) + 128];
    } else {
      aie::store_unaligned_v((int16_t *)(ar + t[F_STAGE_OFF]) + ((rr * nb + blk) * npx + tp1 * 4) * 8, y, 8);
    }
  }
}

template <bool SKIP, bool ALPHA>
static void conv_slot(const int32_t *t, uint8_t *ar, const uint8_t *wb, int s) {
  const int nchunk = t[F_NCHUNK], icbc = t[F_ICBC], nob = t[F_NOB], K = t[F_K], taps = K * K;
  const int grp = s / nchunk, kc = s - grp * nchunk;
  const int R = t[F_R], npx = t[F_NPX], nb = t[F_NB], stride = t[F_STRIDE], dw = t[F_DW];
  const int tpn = npx >> 2, n = icbc * taps;
  const int rowb16 = t[F_ROWB] >> 1, ibs16 = t[F_IBS] >> 1, ps = t[F_PS];
  for (int ib = 0; ib < icbc; ib++)
    for (int dy = 0; dy < K; dy++)
      for (int dx = 0; dx < K; dx++)
        aoff[(ib * K + dy) * K + dx] = ib * ibs16 + dy * rowb16 + (stride == 1 ? dx * 8 : ((dx & 1) * ps + (dx >> 1)) * 8);
  const int16_t *in = (const int16_t *)(ar + t[F_IN_OFF]);
  const int8_t *w0 = (const int8_t *)wb;
  const int slice = nob * n * 64;
  const uint8_t *lut = wb + LP_LUT_AT;
  for (int bl = 0; bl < nob; bl++) {
    const int blk = grp * nob + bl;
    if (blk >= nb)
      break;
    const int32_t *aux = (const int32_t *)(wb + LP_SLOT_W + bl * 64);
    for (int c = 0; c < 8; c++)
      for (int r = 0; r < 4; r++) {
        rep_bias[r * 8 + c] = aux[c];
        rep_mult[r * 8 + c] = aux[8 + c];
        rep_m64[r * 8 + c] = aux[8 + c] << 6;
      }
    const int8_t *wh = w0 + bl * n * 64, *wl = wh + slice;
    const int16_t *inb = in + (dw ? blk : kc * icbc) * ibs16;
    for (int rr = 0; rr < R; rr++) {
      const int16_t *row = inb + rr * stride * rowb16;
      for (int tp = 0; tp < tpn; tp += 2)
        tile_pair<SKIP, ALPHA>(t, ar, row + tp * 32, wh, wl, n, kc, nchunk, rr, tp, blk, lut);
    }
  }
}

// ---- resize -----------------------------------------------------------------------------------------------
alignas(64) static int16_t vt[(80 + 8) * 8]; // the vertical sums of one output row: [1 + k] = source column xa + k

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
  const Geo g = geo(t);
  const int nseg = t[F_NSEG];
  if (s == 0) {
    zero16(ar + t[F_IN_OFF], t[F_ZERO]);
    st_g = 0;
    st_left = t[(int)F_S0_KIND + (int)SG_BYTES];
    st_row = st_a = st_bl = st_c0 = 0;
  }
  int pos = 0;
  while (pos < LP_G_A && st_g < nseg) {
    const int sb = F_S0_KIND + st_g * SG_N;
    if (t[sb + SG_KIND] == 2) {
      x_row(t, g, ar, sb, st_row, obj + pos);
      pos += LP_X_ROW;
      st_left -= LP_X_ROW;
      st_row++;
    } else {
      const int chunk = t[sb + SG_NPXA] * PXB;
      const int m = imin(imin(LP_G_A - pos, st_left), chunk - st_c0);
      copy_run(t, g, ar, sb, st_row, st_a, st_bl, st_c0 / PXB, obj + pos, m / PXB);
      pos += m;
      st_left -= m;
      st_c0 += m;
      if (st_c0 == chunk) {
        st_c0 = 0;
        if (++st_bl == t[sb + SG_NBA]) {
          st_bl = 0;
          if (++st_a == NJ) {
            st_a = 0;
            st_row++;
          }
        }
      }
    }
    if (st_left == 0) {
      st_g++;
      st_row = st_a = st_bl = st_c0 = 0;
      if (st_g < nseg)
        st_left = t[F_S0_KIND + st_g * SG_N + SG_BYTES];
    }
  }
}

void lp_w(const uint8_t *__restrict wb, uint8_t *__restrict ar, const int32_t *__restrict t, int32_t s) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  const bool skip = t[F_S0_KIND + (t[F_NSEG] - 1) * SG_N + SG_KIND] == 1;
  if (t[F_FLAGS] & LP_FL_ALPHA)
    conv_slot<false, true>(t, ar, wb, s);
  else if (skip)
    conv_slot<true, false>(t, ar, wb, s);
  else
    conv_slot<false, false>(t, ar, wb, s);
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
enum Prof { PR_N = 16, PR_FIRST = 8, PR_LAST = 768 };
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
