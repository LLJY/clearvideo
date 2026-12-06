//! `SvdlutApply`: enhance_lut.SVDLUT._transform plus its relu and clamp (shaders/svdlut.comp).

use crate::{GTAB_LEN, LTAB_LEN, check_size, groups, put_f32, shaders};
use anyhow::{Result, ensure};
use cv_gpu::{Bind, Buffer, Cmd, Fmt, Gpu, Image, Mem, Pipeline, Res, push_u32, spirv_words};

const LV2: usize = 33 * 33;
/// Upload layout (std430 `Tables` in the shader): bias as a vec4, ltab as `[pair][v][u]` vec4 of the three colours,
/// then gtab as given.
const LT_OFFSET: usize = 16;
const GT_OFFSET: usize = LT_OFFSET + 3 * LV2 * 16;
const TABLE_BYTES: usize = GT_OFFSET + GTAB_LEN * 4;

pub struct SvdlutApply {
    pipe: Pipeline,
    tables: Buffer,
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
            tables: gpu.buffer(TABLE_BYTES, Mem::Upload)?,
            out: gpu.image(w, h, Fmt::Rgba16f)?,
            w,
            h,
        })
    }

    /// Write the folded tables (the `PostParams` layouts) into the mapped upload buffer the shader reads.
    pub(crate) fn set_tables(&mut self, gtab: &[f32], ltab: &[f32], bias: [f32; 3]) -> Result<()> {
        ensure!(gtab.len() == GTAB_LEN, "gtab has {} floats, expected {GTAB_LEN} ([3][3][17][17])", gtab.len());
        ensure!(ltab.len() == LTAB_LEN, "ltab has {} floats, expected {LTAB_LEN} ([3][3][33][33])", ltab.len());
        let m = self.tables.mapped_mut();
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

    pub(crate) fn record<'a>(&'a self, cmd: &mut Cmd<'a>, input: &'a Image) {
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(input), Res::Image(&self.out), Res::Buffer(&self.tables)],
            push_u32(&[self.w, self.h]),
            [groups(self.w, 16), groups(self.h, 16), 1],
        );
    }

    /// Apply the tables (`gtab` `[c][k][v][u]`, `ltab` `[c][pair][v][u]`, see `PostParams`) to `input`.
    pub fn run(&mut self, gpu: &Gpu, input: &Image, gtab: &[f32], ltab: &[f32], bias: [f32; 3]) -> Result<&Image> {
        check_size(input, self.w, self.h)?;
        self.set_tables(gtab, ltab, bias)?;
        let mut cmd = gpu.begin()?;
        self.record(&mut cmd, input);
        cmd.submit_wait()?;
        Ok(&self.out)
    }

    pub fn output(&self) -> &Image {
        &self.out
    }
}
