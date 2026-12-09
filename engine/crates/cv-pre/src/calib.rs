//! CPU side of the calibration (`AdaptiveDenoise._calibrate`): per-band robust statistics from the `BandStats`
//! histograms, and the NLF / rejection-scale update.

use std::sync::LazyLock;

/// Histogram layout shared with `shaders/bs_hist.comp`: per band, `DY_BINS` bins of `dy_in = y - warped_y` uniform in
/// `asinh(v / HIST_E)` over `[-u_max, u_max]`, then per band `D_BINS` bins of `d` over `[0, u_max]`, where
/// `u_max = asinh(HIST_RANGE / HIST_E)`. Bins are 5e-7 wide at zero and 0.44 % of the value from ~1e-3 on, so the
/// median and MAD from the binned order statistics stay well inside the 1 % budget at every noise level.
pub const DY_BINS: usize = 4096;
pub const D_BINS: usize = 2048;
pub const HIST_E: f64 = 1.0 / 8192.0;
pub const HIST_RANGE: f64 = 0.5;
/// Bytes of the histogram readback (u32 counts).
pub const HIST_BYTES: usize = 8 * (DY_BINS + D_BINS) * 4;

/// A band updates only with at least this many flat pixels in the calibration sample.
pub const MIN_FLAT: u32 = 2000;

pub(crate) fn u_max() -> f64 {
    (HIST_RANGE / HIST_E).asinh()
}

/// `(u0, du)` of the dy and the d histograms: bin i spans `HIST_E * sinh(u0 + [i, i + 1] * du)`.
fn axes() -> ((f64, f64), (f64, f64)) {
    let um = u_max();
    ((-um, 2.0 * um / DY_BINS as f64), (0.0, um / D_BINS as f64))
}

/// The bin edges of the dy and the d histograms, computed once: the statistics look them up between pre submissions
/// A and B, on the frame's critical path.
static EDGES: LazyLock<([f64; DY_BINS + 1], [f64; D_BINS + 1])> = LazyLock::new(|| {
    let (dy, d) = axes();
    (edges(dy), edges(d))
});

fn edges<const N: usize>((u0, du): (f64, f64)) -> [f64; N] {
    std::array::from_fn(|i| HIST_E * (u0 + i as f64 * du).sinh())
}

/// The calibration statistics of one luma band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandResult {
    /// Flat pixels in the band.
    pub count: u32,
    /// `max(1.4826 * MAD(dy_in) / sqrt(2), 0.0015)`; NaN when `count < MIN_FLAT`.
    pub s: f64,
    /// `median(d)`; NaN when `count < MIN_FLAT`.
    pub dmed: f64,
}

/// One histogram with `asinh` bins: counts, their prefix sums, the bin edges and their mapping. The `c` values of a
/// bin are taken as evenly spread over it, the j-th at fraction `(j + 0.5) / c` of its width, so every order
/// statistic has a value.
struct Hist<'a> {
    counts: &'a [[u8; 4]],
    prefix: &'a [u64],
    /// `edges[i]`: the lower edge of bin i, `HIST_E * sinh(u0 + i * du)`; one more than the bins.
    edges: &'a [f64],
    u0: f64,
    du: f64,
}

impl Hist<'_> {
    fn count(&self, i: usize) -> f64 {
        u32::from_le_bytes(self.counts[i]) as f64
    }

    fn edge(&self, i: usize) -> f64 {
        self.edges[i]
    }

    fn total(&self) -> u64 {
        self.prefix[self.counts.len()]
    }

    /// The k-th smallest value (0-based, `k < total`).
    fn order_stat(&self, k: u64) -> f64 {
        // the bin holding it: the first whose prefix sum passes k
        let i = self.prefix[1..].partition_point(|&p| p <= k);
        let (lo, hi) = (self.edge(i), self.edge(i + 1));
        lo + ((k - self.prefix[i]) as f64 + 0.5) / self.count(i) * (hi - lo)
    }

    /// `np.median`: the mean of the two middle order statistics (the middle one for an odd count).
    fn median(&self) -> f64 {
        let n = self.total();
        0.5 * (self.order_stat((n - 1) / 2) + self.order_stat(n / 2))
    }

    /// The number of values <= v.
    fn count_le(&self, v: f64) -> u64 {
        let n = self.counts.len();
        let x = ((v / HIST_E).asinh() - self.u0) / self.du;
        if x < 0.0 {
            return 0;
        }
        if x >= n as f64 {
            return self.total();
        }
        let i = x as usize;
        let (lo, hi, c) = (self.edge(i), self.edge(i + 1), self.count(i));
        self.prefix[i] + ((v - lo) / (hi - lo) * c + 0.5).floor().clamp(0.0, c) as u64
    }

    /// `np.median(np.abs(v - m))`: the mean of the two middle order statistics of `|v - m|`, the k-th being the
    /// least t with `#{|v - m| <= t} > k`, by bisection.
    fn mad(&self, m: f64) -> f64 {
        let dev = |k: u64| {
            let (mut lo, mut hi) = (0.0f64, 2.0 * HIST_RANGE);
            for _ in 0..64 {
                let t = 0.5 * (lo + hi);
                if self.count_le(m + t) - self.count_le(m - t) > k {
                    hi = t;
                } else {
                    lo = t;
                }
            }
            hi
        };
        let n = self.total();
        let (a, b) = ((n - 1) / 2, n / 2);
        let da = dev(a);
        if a == b { da } else { 0.5 * (da + dev(b)) }
    }
}

fn prefix_sums(counts: &[[u8; 4]], out: &mut [u64]) {
    out[0] = 0;
    for (i, c) in counts.iter().enumerate() {
        out[i + 1] = out[i] + u32::from_le_bytes(*c) as u64;
    }
}

/// Per-band count, MAD sigma and median(d) from the `BandStats` readback (`HIST_BYTES`). No allocation.
pub fn band_results(hist: &[u8]) -> [BandResult; 8] {
    assert!(hist.len() >= HIST_BYTES, "band histogram readback is {} bytes, expected {HIST_BYTES}", hist.len());
    let words = hist.as_chunks::<4>().0;
    let (dy_all, d_all) = words[..8 * (DY_BINS + D_BINS)].split_at(8 * DY_BINS);
    let ((dy_u0, dy_du), (d_u0, d_du)) = axes();
    let (dy_edges, d_edges) = &*EDGES;
    let mut prefix_dy = [0u64; DY_BINS + 1];
    let mut prefix_d = [0u64; D_BINS + 1];
    let mut out = [BandResult { count: 0, s: f64::NAN, dmed: f64::NAN }; 8];
    for (b, r) in out.iter_mut().enumerate() {
        let dy_counts = &dy_all[b * DY_BINS..(b + 1) * DY_BINS];
        prefix_sums(dy_counts, &mut prefix_dy);
        let dy = Hist { counts: dy_counts, prefix: &prefix_dy, edges: dy_edges, u0: dy_u0, du: dy_du };
        r.count = dy.total() as u32;
        if r.count < MIN_FLAT {
            continue;
        }
        let mad = dy.mad(dy.median());
        r.s = (1.4826 * mad / std::f64::consts::SQRT_2).max(0.0015);

        let d_counts = &d_all[b * D_BINS..(b + 1) * D_BINS];
        prefix_sums(d_counts, &mut prefix_d);
        let d = Hist { counts: d_counts, prefix: &prefix_d, edges: d_edges, u0: d_u0, du: d_du };
        r.dmed = d.median();
    }
    out
}

/// The luma band centres `AdaptiveDenoise.BINS`.
const BINS: [f64; 8] = [0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375];

/// `AdaptiveDenoise`'s calibration state: NLF (noise sigma per luma band), the rejection scale and the update
/// counters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calib {
    pub nlf: [f32; 8],
    pub rej: [f32; 8],
    pub seen: [i32; 8],
}

impl Default for Calib {
    fn default() -> Calib {
        Calib { nlf: [0.006; 8], rej: [0.006; 8], seen: [0; 8] }
    }
}

impl Calib {
    /// One frame's update (`_calibrate` after its statistics): running mean, then EMA 0.9, of s into nlf and of
    /// clip(median(d), 0.8 nlf, 2 nlf) into rej, for bands with enough flat pixels; then never-seen bands are
    /// interpolated from the seen ones (edge-clamped).
    pub fn update(&mut self, bands: &[BandResult; 8]) {
        for (b, r) in bands.iter().enumerate() {
            if r.count < MIN_FLAT {
                continue;
            }
            let k = (1.0 - 0.9f64).max(1.0 / (self.seen[b] as f64 + 1.0));
            let nlf = self.nlf[b] as f64;
            self.nlf[b] = (nlf + k * (r.s - nlf)) as f32;
            let nlf = self.nlf[b] as f64;
            let rej = self.rej[b] as f64;
            self.rej[b] = (rej + k * (r.dmed.clamp(0.8 * nlf, 2.0 * nlf) - rej)) as f32;
            self.seen[b] += 1;
        }
        let ok = self.seen.map(|s| s > 0);
        if ok.iter().any(|&o| o) && !ok.iter().all(|&o| o) {
            for arr in [&mut self.nlf, &mut self.rej] {
                let src = *arr;
                for b in (0..8).filter(|&b| !ok[b]) {
                    arr[b] = interp_seen(BINS[b], &ok, &src) as f32;
                }
            }
        }
    }
}

/// np.interp(x, BINS[ok], v[ok]).
fn interp_seen(x: f64, ok: &[bool; 8], v: &[f32; 8]) -> f64 {
    let mut prev: Option<usize> = None;
    for b in (0..8).filter(|&b| ok[b]) {
        if BINS[b] >= x {
            return match prev {
                None => v[b] as f64,
                Some(a) => {
                    let (va, vb) = (v[a] as f64, v[b] as f64);
                    va + (x - BINS[a]) * (vb - va) / (BINS[b] - BINS[a])
                }
            };
        }
        prev = Some(b);
    }
    v[prev.expect("at least one band is seen")] as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bin_dy(v: f64) -> usize {
        let um = u_max();
        (((v / HIST_E).asinh() + um) * (DY_BINS as f64 / (2.0 * um))).floor().clamp(0.0, DY_BINS as f64 - 1.0) as usize
    }

    fn bin_d(v: f64) -> usize {
        ((v / HIST_E).asinh() * (D_BINS as f64 / u_max())).floor().clamp(0.0, D_BINS as f64 - 1.0) as usize
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
    }

    fn xorshift(mut seed: u64) -> impl FnMut() -> f64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// ~N(mean, sigma) from the sum of 6 uniforms.
    fn gauss(rnd: &mut impl FnMut() -> f64, mean: f64, sigma: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| mean + sigma * 1.41 * ((0..6).map(|_| rnd()).sum::<f64>() - 3.0)).collect()
    }

    /// `band_results` of `dy` and `d` counted into band 3 against numpy's statistics (`np.median`, the prototype's
    /// MAD sigma): the larger relative error of s and median(d), asserted below `tol`.
    fn check(what: &str, dy: &[f64], d: &[f64], tol: f64) -> f64 {
        let mut hist = vec![0u8; HIST_BYTES];
        let words = hist.as_chunks_mut::<4>().0;
        let idx =
            dy.iter().map(|&v| 3 * DY_BINS + bin_dy(v)).chain(d.iter().map(|&v| 8 * DY_BINS + 3 * D_BINS + bin_d(v)));
        for w in idx {
            words[w] = (u32::from_le_bytes(words[w]) + 1).to_le_bytes();
        }
        let r = band_results(&hist)[3];
        let m = median(&mut dy.to_vec());
        let mut dev: Vec<f64> = dy.iter().map(|v| (v - m).abs()).collect();
        let s = (1.4826 * median(&mut dev) / std::f64::consts::SQRT_2).max(0.0015);
        let dm = median(&mut d.to_vec());
        assert_eq!(r.count as usize, dy.len(), "{what}");
        let (es, ed) = ((r.s / s - 1.0).abs(), (r.dmed / dm - 1.0).abs());
        println!(
            "{what}: s {:.6} vs {s:.6} ({:.3} %), dmed {:.6} vs {dm:.6} ({:.3} %)",
            r.s,
            es * 100.0,
            r.dmed,
            ed * 100.0
        );
        assert!(es < tol && ed < tol, "{what}: s {} vs {s}, dmed {} vs {dm}", r.s, r.dmed);
        es.max(ed)
    }

    /// The histogram statistics against exact medians, on Gaussian-like samples at the noise levels the takes
    /// span (s from the 0.0015 floor up to 0.03), with an offset median and a skewed d.
    #[test]
    fn histogram_median_and_mad_within_budget() {
        let mut rnd = xorshift(0x9e3779b97f4a7c15);
        let mut worst = 0.0f64;
        for (i, &sigma) in [0.0012, 0.003, 0.006, 0.012, 0.03].iter().enumerate() {
            let n = 3000 + 20000 * i;
            let dy = gauss(&mut rnd, 0.2 * sigma, sigma, n);
            let d: Vec<f64> = (0..n).map(|_| sigma * (0.5 + 2.0 * rnd() * rnd())).collect();
            worst = worst.max(check(&format!("sigma {sigma}"), &dy, &d, 0.003));
        }
        println!("worst relative error of the histogram statistics: {:.4} %", worst * 100.0);
    }

    /// Samples whose middle order statistics straddle an empty stretch of bins, for the median and for the MAD,
    /// at even and odd counts: numpy averages the two middle values (or takes the middle one).
    #[test]
    fn histogram_statistics_across_gaps() {
        let mut rnd = xorshift(0x2545f4914f6cdd1d);
        let r = &mut rnd;
        let cat = |parts: &[Vec<f64>]| parts.concat();
        let worst = [
            check(
                "equal clusters at -0.01 / +0.01 (median 0, MAD 0.01)",
                &cat(&[vec![-0.01; 1500], vec![0.01; 1500]]),
                &cat(&[vec![0.002; 1500], vec![0.01; 1500]]),
                0.01,
            ),
            check(
                "clusters at -0.006 / +0.004, even n",
                &cat(&[gauss(r, -0.006, 0.0008, 1500), gauss(r, 0.004, 0.0008, 1500)]),
                &cat(&[gauss(r, 0.002, 0.0002, 1500), gauss(r, 0.012, 0.001, 1500)]),
                0.01,
            ),
            check(
                "clusters at -0.006 / +0.004, odd n",
                &cat(&[gauss(r, -0.006, 0.0008, 1501), gauss(r, 0.004, 0.0008, 1500)]),
                &cat(&[gauss(r, 0.002, 0.0002, 1501), gauss(r, 0.012, 0.001, 1500)]),
                0.01,
            ),
            check(
                "deviation gap: half at 0, a quarter each at -0.02 / +0.02, even n",
                &cat(&[gauss(r, 0.0, 0.0003, 1000), gauss(r, -0.02, 0.001, 500), gauss(r, 0.02, 0.001, 500)]),
                &gauss(r, 0.004, 0.0005, 2000),
                0.01,
            ),
            check(
                "deviation gap, odd n: the MAD is the widest central deviation",
                &cat(&[gauss(r, 0.0, 0.002, 1001), gauss(r, -0.02, 0.001, 500), gauss(r, 0.02, 0.001, 500)]),
                &gauss(r, 0.004, 0.0005, 2001),
                0.01,
            ),
        ]
        .into_iter()
        .fold(0.0, f64::max);
        println!("worst relative error across gaps: {:.4} %", worst * 100.0);
    }

    #[test]
    fn unseen_bands_interpolate_edge_clamped() {
        let mut c = Calib::default();
        let mut bands = [BandResult { count: 0, s: f64::NAN, dmed: f64::NAN }; 8];
        bands[2] = BandResult { count: 5000, s: 0.002, dmed: 0.003 };
        bands[5] = BandResult { count: 5000, s: 0.008, dmed: 0.001 };
        c.update(&bands);
        assert_eq!(c.seen, [0, 0, 1, 0, 0, 1, 0, 0]);
        assert_eq!(c.nlf[0], 0.002);
        assert_eq!(c.nlf[7], 0.008);
        assert!((c.nlf[3] - 0.004).abs() < 1e-7 && (c.nlf[4] - 0.006).abs() < 1e-7);
        // rej: clip(0.001, 0.8 * 0.008, 2 * 0.008) = 0.0064 on band 5
        assert!((c.rej[5] - 0.0064).abs() < 1e-7 && c.rej[2] == 0.003);
    }
}
