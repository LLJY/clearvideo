//! SVDLUT PPR10K-a on the CPU: heads, rank-8 LUT reconstruction, EMA and table folding.
//!
//! # `svdlut_heads.bin` (written by `npu/export_heads.py`)
//!
//! All little-endian:
//!
//! | offset | type | content |
//! |---|---|---|
//! | 0 | 8 bytes | magic `CVSVDLUT` |
//! | 8 | u32 | format version, 1 |
//! | 12 | u32 | n, the number of f32 values that follow (118698) |
//! | 16 | n × f32 | the 16 checkpoint tensors below, in this order, each row-major |
//!
//! For each head, in the order `gen_2d_lut` (bank `basis_luts_bank`, rank 10, 4824 rows),
//! `gen_2d_lut_weight_bias` (`basis_luts_bank`, 10, 12), `gen_2d_bilateral` (`basis_grids_bank`, 8, 5202),
//! `gen_2d_grid_weight_bias` (`basis_luts_bank`, 8, 24): `weights_generator.weight` (rank, 512),
//! `weights_generator.bias` (rank), `<bank>.weight` (rows, rank), `<bank>.bias` (rows).
//!
//! # Math (`enhance_lut.SVDLUT._predict`, `Enhancer._smooth`, `SVDLUT._transform`)
//!
//! Each head is two linear layers: `bank(generator(feat))`. Then:
//! - `lut` (3, 3, 33, 33): the `gen_2d_lut` output is 9 blocks of `u` (33, 8), `s` (8), `v` (8, 33);
//!   `lut = (u · diag(s)) v` per block.
//! - `lw` (3, 3), `lb` (3): `gen_2d_lut_weight_bias` viewed (3, 4), columns 0..3 and 3.
//! - `grid` (6, 3, 17, 17): `gen_2d_bilateral`.
//! - `gw` (2, 9), `gb` (2, 3): `gen_2d_grid_weight_bias` viewed (2, 12), columns 0..9 and 9..12.
//! - EMA on these six tensors: `p = ema · p_prev + (1 − ema) · p_new`; the first call (or `ema <= 0`) takes
//!   `p_new` as is.
//! - Folding, with `gw` and `gb` read flat as the upstream kernel does:
//!   `gtab[c][k] = gw[3(2c)+k] · grid[2c][k] + gw[3(2c+1)+k] · grid[2c+1][k]` (3, 3, 17, 17),
//!   `ltab[c][p] = lut[c][p] · lw[c][p]` (3, 3, 33, 33), `bias[c] = lb[c] + (gb[2c] + gb[2c+1])`.
//!
//! Dot products accumulate in f64 and round once; every other operation is the f32 operation torch runs,
//! in the same order.

use anyhow::{Context, Result, ensure};

/// Backbone feature count.
pub const FEATURES: usize = 512;
/// The heads file in an NPU version directory; [`crate::Npu::heads`] holds the bytes the shim verified.
pub const HEADS_FILE: &str = "svdlut_heads.bin";

const LUT_V: usize = 33;
const LUT_SV: usize = 8;
const GRID_V: usize = 17;
const GRID_PER_CH: usize = 2;
const SVD_BLOCK: usize = 2 * LUT_V * LUT_SV + LUT_SV;
const LUT_PLANE: usize = LUT_V * LUT_V;
const GRID_PLANE: usize = GRID_V * GRID_V;
const LUT_LEN: usize = 9 * LUT_PLANE;
const GRID_LEN: usize = 3 * GRID_PER_CH * 3 * GRID_PLANE;
/// Folded grid table length: [c=3][k=3][v=17][u=17].
pub const GTAB_LEN: usize = 9 * GRID_PLANE;
/// Folded LUT table length: [c=3][pair=3][v=33][u=33].
pub const LTAB_LEN: usize = LUT_LEN;

const MAGIC: &[u8; 8] = b"CVSVDLUT";
const VERSION: u32 = 1;
/// (rank, rows) of the heads lut, lut weights, grid, grid weights.
const SHAPES: [(usize, usize); 4] = [(10, 9 * SVD_BLOCK), (10, 12), (8, GRID_LEN), (8, 24)];
const MAX_RANK: usize = 10;

/// `bank(generator(feat))`, two `F.linear` layers.
struct Head {
    gen_w: Box<[f32]>,
    gen_b: Box<[f32]>,
    bank_w: Box<[f32]>,
    bank_b: Box<[f32]>,
}

fn affine(w: &[f32], x: &[f32], b: f32) -> f32 {
    let acc = w.iter().zip(x).fold(0.0f64, |acc, (&w, &x)| acc + w as f64 * x as f64);
    (acc + b as f64) as f32
}

impl Head {
    fn run(&self, feat: &[f32; FEATURES], out: &mut [f32]) {
        let rank = self.gen_b.len();
        let mut hidden = [0.0f32; MAX_RANK];
        for (r, h) in hidden[..rank].iter_mut().enumerate() {
            *h = affine(&self.gen_w[r * FEATURES..][..FEATURES], feat, self.gen_b[r]);
        }
        for (o, y) in out.iter_mut().enumerate() {
            *y = affine(&self.bank_w[o * rank..][..rank], &hidden[..rank], self.bank_b[o]);
        }
    }
}

/// The six tensors `SVDLUT._predict` returns, row-major with the shapes of the golden `pred_*` arrays.
pub struct Params {
    /// (3 colours, 3 pairs rg/rb/gb, 33, 33)
    pub lut: Box<[f32]>,
    /// (3, 3)
    pub lw: [f32; 9],
    /// (3,)
    pub lb: [f32; 3],
    /// (6, 3, 17, 17)
    pub grid: Box<[f32]>,
    /// (2, 9)
    pub gw: [f32; 18],
    /// (2, 3)
    pub gb: [f32; 6],
}

impl Params {
    fn zeroed() -> Params {
        Params {
            lut: vec![0.0; LUT_LEN].into(),
            lw: [0.0; 9],
            lb: [0.0; 3],
            grid: vec![0.0; GRID_LEN].into(),
            gw: [0.0; 18],
            gb: [0.0; 6],
        }
    }

    fn tensors(&self) -> [&[f32]; 6] {
        [&self.lut, &self.lw, &self.lb, &self.grid, &self.gw, &self.gb]
    }

    fn tensors_mut(&mut self) -> [&mut [f32]; 6] {
        [&mut self.lut, &mut self.lw, &mut self.lb, &mut self.grid, &mut self.gw, &mut self.gb]
    }
}

/// SVDLUT heads, EMA state and folded tables. Every buffer is allocated in [`Svdlut::from_bytes`];
/// [`Svdlut::update`] and [`Svdlut::tables`] never allocate.
pub struct Svdlut {
    heads: [Head; 4],
    svd: Box<[f32]>,
    pred: Params,
    smooth: Params,
    primed: bool,
    gtab: Box<[f32]>,
    ltab: Box<[f32]>,
    bias: [f32; 3],
}

impl Svdlut {
    /// Parses the bytes of `svdlut_heads.bin` (format above): on the engine, [`crate::Npu::heads`], the bytes the
    /// shim's integrity check covered.
    pub fn from_bytes(heads: &[u8]) -> Result<Svdlut> {
        let heads = parse(heads).context("not a valid SVDLUT heads file")?;
        Ok(Svdlut {
            heads,
            svd: vec![0.0; 9 * SVD_BLOCK].into(),
            pred: Params::zeroed(),
            smooth: Params::zeroed(),
            primed: false,
            gtab: vec![0.0; GTAB_LEN].into(),
            ltab: vec![0.0; LTAB_LEN].into(),
            bias: [0.0; 3],
        })
    }

    /// Heads and reconstruction on `feat`, then the EMA (the first call after `from_bytes`/`reset` initializes it),
    /// then the folding into [`Svdlut::tables`].
    pub fn update(&mut self, feat: &[f32; FEATURES], ema: f32) {
        self.predict(feat);
        if ema > 0.0 && self.primed {
            let (a, b) = (ema, 1.0 - ema);
            for (s, p) in self.smooth.tensors_mut().into_iter().zip(self.pred.tensors()) {
                for (s, &p) in s.iter_mut().zip(p) {
                    *s = a * *s + b * p;
                }
            }
        } else {
            for (s, p) in self.smooth.tensors_mut().into_iter().zip(self.pred.tensors()) {
                s.copy_from_slice(p);
            }
        }
        self.primed = true;
        self.fold();
    }

    /// The folded tables of the last [`Svdlut::update`]: gtab `[c=3][k=3][v=17][u=17]`
    /// (k 0=(x,y) 1=(x,ch) 2=(y,ch)), ltab `[c=3][pair=3][v=33][u=33]` (pairs rg, rb, gb), bias per colour.
    /// Axes are [second][first], as `cv-post`'s `PostParams` expects. All zero before the first update.
    pub fn tables(&self) -> (&[f32], &[f32], [f32; 3]) {
        (&self.gtab, &self.ltab, self.bias)
    }

    /// The tensors predicted by the last [`Svdlut::update`], before the EMA.
    pub fn predicted(&self) -> &Params {
        &self.pred
    }

    /// Forgets the EMA state: the next [`Svdlut::update`] starts afresh.
    pub fn reset(&mut self) {
        self.primed = false;
    }

    /// `SVDLUT._predict` after the backbone.
    fn predict(&mut self, feat: &[f32; FEATURES]) {
        let [lut_head, lw_head, grid_head, gw_head] = &self.heads;
        let p = &mut self.pred;

        lut_head.run(feat, &mut self.svd);
        for (block, lut) in self.svd.as_chunks::<SVD_BLOCK>().0.iter().zip(p.lut.as_chunks_mut::<LUT_PLANE>().0) {
            let (u, rest) = block.split_at(LUT_V * LUT_SV);
            let (s, v) = rest.split_at(LUT_SV);
            for (u, row) in u.as_chunks::<LUT_SV>().0.iter().zip(lut.as_chunks_mut::<LUT_V>().0) {
                // torch: (u * s) rounded to f32, then the bmm with v.
                let us: [f32; LUT_SV] = std::array::from_fn(|k| u[k] * s[k]);
                for (j, out) in row.iter_mut().enumerate() {
                    *out = us.iter().enumerate().fold(0.0f64, |acc, (k, &a)| acc + a as f64 * v[k * LUT_V + j] as f64)
                        as f32;
                }
            }
        }

        let mut lw = [0.0f32; 12];
        lw_head.run(feat, &mut lw);
        for c in 0..3 {
            p.lw[c * 3..][..3].copy_from_slice(&lw[c * 4..][..3]);
            p.lb[c] = lw[c * 4 + 3];
        }

        grid_head.run(feat, &mut p.grid);

        let mut gw = [0.0f32; 24];
        gw_head.run(feat, &mut gw);
        for i in 0..GRID_PER_CH {
            p.gw[i * 9..][..9].copy_from_slice(&gw[i * 12..][..9]);
            p.gb[i * 3..][..3].copy_from_slice(&gw[i * 12 + 9..][..3]);
        }
    }

    /// The weight folding at the top of `SVDLUT._transform`, from the smoothed parameters.
    fn fold(&mut self) {
        let s = &self.smooth;
        for c in 0..3 {
            let (j0, j1) = (GRID_PER_CH * c, GRID_PER_CH * c + 1);
            for k in 0..3 {
                let (w0, w1) = (s.gw[3 * j0 + k], s.gw[3 * j1 + k]);
                let g0 = &s.grid[(j0 * 3 + k) * GRID_PLANE..][..GRID_PLANE];
                let g1 = &s.grid[(j1 * 3 + k) * GRID_PLANE..][..GRID_PLANE];
                let out = &mut self.gtab[(c * 3 + k) * GRID_PLANE..][..GRID_PLANE];
                for ((o, &a), &b) in out.iter_mut().zip(g0).zip(g1) {
                    *o = w0 * a + w1 * b;
                }
            }
            self.bias[c] = s.lb[c] + (s.gb[2 * c] + s.gb[2 * c + 1]);
        }
        let tables = self.ltab.as_chunks_mut::<LUT_PLANE>().0.iter_mut().zip(s.lut.as_chunks::<LUT_PLANE>().0);
        for ((out, lut), &w) in tables.zip(&s.lw) {
            for (o, &l) in out.iter_mut().zip(lut) {
                *o = l * w;
            }
        }
    }
}

fn parse(bytes: &[u8]) -> Result<[Head; 4]> {
    let n_expected: usize = SHAPES.iter().map(|&(rank, rows)| rank * FEATURES + rank + rows * rank + rows).sum();
    ensure!(bytes.len() >= 16 && &bytes[..8] == MAGIC, "bad magic");
    let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    ensure!(word(8) == VERSION, "format version {}, expected {VERSION}", word(8));
    let n = word(12) as usize;
    ensure!(n == n_expected, "{n} values, expected {n_expected}");
    ensure!(bytes.len() == 16 + 4 * n, "{} bytes, expected {}", bytes.len(), 16 + 4 * n);
    let mut values = bytes[16..].as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b));
    let mut take = |len: usize| -> Box<[f32]> { values.by_ref().take(len).collect() };
    Ok(SHAPES.map(|(rank, rows)| Head {
        gen_w: take(rank * FEATURES),
        gen_b: take(rank),
        bank_w: take(rows * rank),
        bank_b: take(rows),
    }))
}
