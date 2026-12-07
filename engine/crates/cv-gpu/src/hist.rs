//! The log-binned luma histogram the engine's GPU percentiles read back (FaceStat, LumaPercentile in cv-post, the scene
//! p95 of cv-pre): 8192 bins, 512 per octave from 2^-16 up to 1 (0.14 % wide: a value in [0, 1] is resolved to 0.07 %,
//! values >= 1 land in the last bin), and numpy's linear-method quantile of it. The shaders bin with `hist_bin` (cv-post
//! `shaders/common.glsl`, cv-pre `shaders/hist.glsl`: the same three constants and formula as `bin` in the tests).

use crate::{Buffer, Gpu, Mem};
use anyhow::Result;

const BINS: usize = 8192;
const PER_OCTAVE: f64 = 512.0;
const MIN_LOG2: f64 = -16.0;

/// A `BINS`-entry u32 histogram the shaders fill with atomics straight in a `Readback` buffer. It is zero between
/// frames: `take_quantile` clears it after reading.
pub struct Hist {
    buf: Buffer,
}

impl Hist {
    pub fn new(gpu: &Gpu) -> Result<Hist> {
        let mut buf = gpu.buffer(BINS * 4, Mem::Readback)?;
        buf.mapped_mut().fill(0);
        Ok(Hist { buf })
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buf
    }

    /// The `q`-quantile of the counted samples (`quantile`). Clears the histogram. `None` if it is empty.
    pub fn take_quantile(&mut self, q: f64) -> Option<f32> {
        let out = quantile(self.buf.mapped().as_chunks::<4>().0, q);
        self.buf.mapped_mut().fill(0);
        out.map(|v| v as f32)
    }
}

/// The `q`-quantile of the samples counted in `counts` with numpy's default (linear) method: rank `r = q (n - 1)`,
/// linear between the order statistics `floor(r)` and `ceil(r)`, wherever they sit. The `c` samples of one bin are
/// taken as evenly spread over it in the log domain (bin width 0.14 %), the j-th at fraction `(j + 0.5) / c`.
/// `None` if it is empty.
fn quantile(counts: &[[u8; 4]], q: f64) -> Option<f64> {
    let n: u64 = counts.iter().map(|c| u32::from_le_bytes(*c) as u64).sum();
    if n == 0 {
        return None;
    }
    let rank = q * (n - 1) as f64;
    let ks = [rank.floor() as u64, (rank.ceil() as u64).min(n - 1)];
    let mut v = [0.0f64; 2];
    let (mut found, mut below) = (0, 0u64);
    for (i, c) in counts.iter().enumerate() {
        let c = u32::from_le_bytes(*c) as u64;
        while found < 2 && ks[found] < below + c {
            let t = ((ks[found] - below) as f64 + 0.5) / c as f64;
            v[found] = ((i as f64 + t) / PER_OCTAVE + MIN_LOG2).exp2();
            found += 1;
        }
        if found == 2 {
            break;
        }
        below += c;
    }
    Some(v[0] + (rank - ks[0] as f64) * (v[1] - v[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `hist_bin` of shaders/common.glsl.
    fn bin(v: f64) -> usize {
        ((v.max(1e-30).log2() - MIN_LOG2) * PER_OCTAVE).floor().clamp(0.0, (BINS - 1) as f64) as usize
    }

    /// np.percentile(v, 100 q), linear.
    fn exact(v: &mut [f64], q: f64) -> f64 {
        v.sort_by(f64::total_cmp);
        let r = q * (v.len() - 1) as f64;
        let (a, b) = (v[r.floor() as usize], v[r.ceil() as usize]);
        a + (r - r.floor()) * (b - a)
    }

    fn rel_error(v: &[f64], q: f64) -> f64 {
        let mut counts = vec![[0u8; 4]; BINS];
        for &x in v {
            let c = &mut counts[bin(x)];
            *c = (u32::from_le_bytes(*c) + 1).to_le_bytes();
        }
        let (got, want) = (quantile(&counts, q).unwrap(), exact(&mut v.to_vec(), q));
        let e = (got / want - 1.0).abs();
        println!("q {q}: {got:.6} vs numpy {want:.6} ({:.4} %)", e * 100.0);
        e
    }

    /// The rank straddles empty bins: a face core split between two lumas (FaceStat's median), a few dark pixels
    /// below the bulk (LumaPercentile's 0.5th percentile), at even and odd counts; then a smooth spread.
    #[test]
    fn quantiles_across_gaps_match_numpy() {
        let split = |a: f64, na: usize, b: f64, nb: usize| [vec![a; na], vec![b; nb]].concat();
        for (v, q) in [
            (split(0.02, 1000, 0.8, 1000), 0.5), // numpy 0.41
            (split(0.02, 1000, 0.8, 1001), 0.5), // the 0.8 cluster's first sample
            (split(0.001, 6, 0.3, 1095), 0.005), // rank 5.5: numpy 0.1505
            (split(0.001, 3, 0.3, 1098), 0.002), // rank 2.2: numpy 0.0608
        ] {
            assert!(rel_error(&v, q) < 0.005);
        }
        let mut seed = 0x9e3779b97f4a7c15u64;
        let smooth: Vec<f64> = (0..20001)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                0.01 + 0.5 * ((seed >> 11) as f64 / (1u64 << 53) as f64).powi(2)
            })
            .collect();
        for q in [0.005, 0.5] {
            assert!(rel_error(&smooth, q) < 0.005);
        }
    }
}
