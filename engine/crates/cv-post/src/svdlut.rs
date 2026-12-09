//! The SVDLUT, enhance_lut.SVDLUT._transform plus its relu and clamp (shaders/svdlut.glsl): a frame's tables
//! (`SvdlutTables`), the chain's histograms of its output (`SvdlutStats`), and `SvdlutApply`, its pass of its own (the
//! stage the golden tests check). The chain has no SVDLUT image: the passes that read its output apply it themselves.

use crate::tone::face_core;
use crate::{FACE_SLOTS, GTAB_LEN, LTAB_LEN, check_size, groups, put_f32, shaders};
use anyhow::{Context, Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Hist, Image, Mem, Pipeline, Res, push_u32, spirv_words};

const LV2: usize = 33 * 33;
/// Upload layout (std430 `Tables` in the shaders): bias as a vec4, ltab as `[pair][v][u]` vec4 of the three colours,
/// then gtab as given.
const LT_OFFSET: usize = 16;
const GT_OFFSET: usize = LT_OFFSET + 3 * LV2 * 16;
const TABLE_BYTES: usize = GT_OFFSET + GTAB_LEN * 4;

/// A frame's tables in the upload buffer the shaders read.
pub(crate) struct SvdlutTables {
    buf: Buffer,
}

impl SvdlutTables {
    pub(crate) fn new(gpu: &Gpu) -> Result<SvdlutTables> {
        Ok(SvdlutTables { buf: gpu.buffer(TABLE_BYTES, Mem::Upload)? })
    }

    /// Write the folded tables (the `PostParams` layouts) into the mapped upload buffer.
    pub(crate) fn set(&mut self, gtab: &[f32], ltab: &[f32], bias: [f32; 3]) -> Result<()> {
        ensure!(gtab.len() == GTAB_LEN, "gtab has {} floats, expected {GTAB_LEN} ([3][3][17][17])", gtab.len());
        ensure!(ltab.len() == LTAB_LEN, "ltab has {} floats, expected {LTAB_LEN} ([3][3][33][33])", ltab.len());
        let m = self.buf.mapped_mut();
        for (i, v) in bias.into_iter().chain([0.0]).enumerate() {
            put_f32(m, i, v);
        }
        let lt = &mut m[LT_OFFSET..GT_OFFSET];
        for pair in 0..3 {
            for vu in 0..LV2 {
                let o = (pair * LV2 + vu) * 4;
                for c in 0..3 {
                    put_f32(lt, o + c, ltab[(c * 3 + pair) * LV2 + vu]);
                }
                put_f32(lt, o + 3, 0.0);
            }
        }
        let gt = &mut m[GT_OFFSET..];
        for (i, &v) in gtab.iter().enumerate() {
            put_f32(gt, i, v);
        }
        Ok(())
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buf
    }
}

/// The SVDLUT as a pass of its own, writing its output image.
pub struct SvdlutApply {
    pipe: Pipeline,
    tables: SvdlutTables,
    out: Image,
    w: u32,
    h: u32,
}

impl SvdlutApply {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<SvdlutApply> {
        Ok(SvdlutApply {
            pipe: gpu.pipeline(
                &spirv_words(shaders::SVDLUT),
                &[Bind::StorageImage, Bind::StorageImage, Bind::StorageBuffer],
                8,
            )?,
            tables: SvdlutTables::new(gpu)?,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            w,
            h,
        })
    }

    /// Apply the tables (`gtab` `[c][k][v][u]`, `ltab` `[c][pair][v][u]`, see `PostParams`) to `input`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, gtab: &[f32], ltab: &[f32], bias: [f32; 3]) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        self.tables.set(gtab, ltab, bias)?;
        let mut cmd = gpu.begin()?;
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out), Res::Buffer(self.tables.buffer())],
            push_u32(&[self.w, self.h]),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
        cmd.submit_wait()?;
        Ok(&self.out)
    }
}

/// The linear-luma histograms the chain takes of the SVDLUT output, applying the tables to the pre-chain output in the
/// pass (shaders/svdlut_hist.comp): the highlight anchor's p95 over the frame at stride 8 (what `LumaPercentile::linear`
/// takes of the SVDLUT image) and each face slot's face-core median (what `FaceStat` takes).
pub(crate) struct SvdlutStats {
    pipe: Pipeline,
    anchor: Hist,
    face: [Hist; FACE_SLOTS],
    w: u32,
    h: u32,
}

impl SvdlutStats {
    pub(crate) fn new(gpu: &Gpu, w: u32, h: u32) -> Result<SvdlutStats> {
        Ok(SvdlutStats {
            pipe: gpu.pipeline(
                &spirv_words(shaders::SVDLUT_HIST),
                &[Bind::StorageImage, Bind::StorageBuffer, Bind::StorageBuffer],
                28,
            )?,
            anchor: Hist::new(gpu)?,
            face: [Hist::new(gpu)?, Hist::new(gpu)?, Hist::new(gpu)?, Hist::new(gpu)?],
            w,
            h,
        })
    }

    /// Count the box `[x0, y0, x1, y1]` (x1, y1 exclusive) of `input` with `tables` applied, every `stride` pixels.
    fn record<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        hist: &'a Hist,
        [x0, y0, x1, y1]: [u32; 4],
        stride: u32,
    ) {
        let n = |a: u32, b: u32| groups(b.saturating_sub(a).div_ceil(stride).max(1), 16);
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Buffer(hist.buffer()), Res::Buffer(tables.buffer())],
            push_u32(&[self.w, self.h, x0, y0, x1, y1, stride]),
            [n(x0, x1), n(y0, y1), 1],
        );
    }

    /// The anchor's histogram of `input` (the pre-chain output) under `tables`.
    pub(crate) fn record_anchor<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image, tables: &'a SvdlutTables) {
        self.record(cmd, input, tables, &self.anchor, [0, 0, self.w, self.h], 8);
    }

    /// Face slot `slot`'s histogram of the core of `face` (`[x, y, w, h]`) in `input` under `tables`.
    pub(crate) fn record_face<'a>(
        &'a self,
        cmd: &mut Cmd<'a>,
        input: &'a Image,
        tables: &'a SvdlutTables,
        slot: usize,
        face: [u32; 4],
    ) {
        self.record(cmd, input, tables, &self.face[slot], face_core(face, self.w, self.h), 1);
    }

    /// The p95 of the anchor's histogram (after the submission completed); resets it.
    pub(crate) fn anchor_p95(&mut self) -> Result<f32> {
        self.anchor.take_quantile(0.95).context("empty luma histogram")
    }

    /// The median of face slot `slot`'s histogram (after the submission completed); resets it.
    pub(crate) fn face_median(&mut self, slot: usize) -> Result<f32> {
        self.face[slot].take_quantile(0.5).context("the face core is empty")
    }
}
