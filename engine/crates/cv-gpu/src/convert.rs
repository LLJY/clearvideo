//! Working image -> packed output formats (YUYV for the loopback, rgb24 for offline output), and host transfers.
//!
//! A frame's producer can pack it in its own last pass instead (cv-post's sharpen): it writes the converter's buffer
//! through [`PackOut`] in the converter's layout, which saves this module's pass and a submission.

use crate::cmd::check_same_size;
use crate::resources::{Bind, Buffer, Fmt, Image, Mem, Pipeline, Res, push_u32, spirv_words};
use crate::{Gpu, shaders};
use anyhow::{Result, ensure};
use half::f16;

fn groups(n: u32, local: u32) -> u32 {
    n.div_ceil(local)
}

/// Rgba16f image -> packed YUYV 4:2:2 (bytes Y0 U Y1 V), BT.601 limited range, into a host-readable buffer.
pub struct YuyvOut {
    pipe: Pipeline,
    out: Buffer,
    w: u32,
    h: u32,
    gpu_ms: f32,
}

impl YuyvOut {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<YuyvOut> {
        ensure!(w.is_multiple_of(2) && h > 0, "YUYV needs an even width, got {w}x{h}");
        Ok(YuyvOut {
            pipe: gpu.pipeline(&spirv_words(shaders::RGBA_TO_YUYV), &[Bind::StorageImage, Bind::StorageBuffer], 8)?,
            out: gpu.buffer(w as usize * h as usize * 2, Mem::Readback)?,
            w,
            h,
            gpu_ms: 0.0,
        })
    }

    /// Convert `img` (w x h, Rgba16f); the returned `w * h * 2` bytes are valid until the next call.
    pub fn convert(&mut self, gpu: &Gpu, img: &Image) -> Result<&[u8]> {
        ensure!(img.format() == Fmt::Rgba16f, "YuyvOut needs an Rgba16f image");
        check_same_size(img, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(img), Res::Buffer(&self.out)],
            push_u32(&[self.w, self.h]),
            [groups(self.w / 2, 16), groups(self.h, 16), 1],
        );
        cmd.timestamp("yuyv");
        self.gpu_ms = cmd.submit_wait()?[1].1;
        Ok(self.out.mapped())
    }

    /// GPU time of the last `convert`.
    pub fn gpu_ms(&self) -> f32 {
        self.gpu_ms
    }
}

/// Rgba16f image -> rgb24 bytes, the final u8 conversion `trunc(clip(x, 0, 1) * 255 + 0.5)`.
pub struct Rgb8Out {
    pipe: Pipeline,
    out: Buffer,
    w: u32,
    h: u32,
    gpu_ms: f32,
}

impl Rgb8Out {
    pub fn new(gpu: &Gpu, w: u32, h: u32) -> Result<Rgb8Out> {
        ensure!(w.is_multiple_of(4) && h > 0, "rgb24 output needs a width that is a multiple of 4, got {w}x{h}");
        Ok(Rgb8Out {
            pipe: gpu.pipeline(&spirv_words(shaders::RGBA_TO_RGB8), &[Bind::StorageImage, Bind::StorageBuffer], 8)?,
            out: gpu.buffer(w as usize * h as usize * 3, Mem::Readback)?,
            w,
            h,
            gpu_ms: 0.0,
        })
    }

    /// Convert `img`; the returned `w * h * 3` bytes (HWC) are valid until the next call.
    pub fn convert(&mut self, gpu: &Gpu, img: &Image) -> Result<&[u8]> {
        ensure!(img.format() == Fmt::Rgba16f, "Rgb8Out needs an Rgba16f image");
        check_same_size(img, self.w, self.h)?;
        let mut cmd = gpu.begin()?;
        cmd.timestamp("start");
        cmd.dispatch(
            &self.pipe,
            &[Res::Image(img), Res::Buffer(&self.out)],
            push_u32(&[self.w, self.h]),
            [groups(self.w / 4, 16), groups(self.h, 16), 1],
        );
        cmd.timestamp("rgb8");
        self.gpu_ms = cmd.submit_wait()?[1].1;
        Ok(self.out.mapped())
    }

    pub fn gpu_ms(&self) -> f32 {
        self.gpu_ms
    }
}

/// The converter a frame ends in, for a producer that packs the frame in its own last pass: that pass writes
/// `buffer` in the converter's layout (the bytes its shader would write), and `packed` reads the frame once the
/// producer's submission completed. `convert` is the converter's own pass, for a frame no such producer made.
pub enum PackOut<'o> {
    Yuyv(&'o mut YuyvOut),
    Rgb8(&'o mut Rgb8Out),
}

impl<'o> PackOut<'o> {
    /// The frame size the converter packs.
    pub fn size(&self) -> (u32, u32) {
        match self {
            PackOut::Yuyv(c) => (c.w, c.h),
            PackOut::Rgb8(c) => (c.w, c.h),
        }
    }

    /// The host-readable buffer the frame is packed into.
    pub fn buffer(&self) -> &Buffer {
        match self {
            PackOut::Yuyv(c) => &c.out,
            PackOut::Rgb8(c) => &c.out,
        }
    }

    /// The frame a producer packed into `buffer`, after its submission completed. The converter ran no pass of its
    /// own: its `gpu_ms` is 0 until its next `convert`.
    pub fn packed(self) -> &'o [u8] {
        match self {
            PackOut::Yuyv(c) => {
                c.gpu_ms = 0.0;
                c.out.mapped()
            }
            PackOut::Rgb8(c) => {
                c.gpu_ms = 0.0;
                c.out.mapped()
            }
        }
    }

    /// Pack `img` with the converter's own pass (`YuyvOut::convert`, `Rgb8Out::convert`).
    pub fn convert(self, gpu: &Gpu, img: &Image) -> Result<&'o [u8]> {
        match self {
            PackOut::Yuyv(c) => c.convert(gpu, img),
            PackOut::Rgb8(c) => c.convert(gpu, img),
        }
    }
}

/// Upload float RGB (`w * h * 3`, row-major HWC, sRGB-encoded values, 1.0 = white) as an Rgba16f image with
/// alpha 1. For tests and golden inputs.
pub fn upload_rgb(gpu: &Gpu, rgb: &[f32], w: u32, h: u32) -> Result<Image> {
    let n = w as usize * h as usize;
    ensure!(rgb.len() == n * 3, "upload_rgb: {} floats for {w}x{h}x3", rgb.len());
    let img = gpu.image(w, h, Fmt::Rgba16f)?;
    let mut buf = gpu.buffer(n * 8, Mem::Upload)?;
    let one = f16::from_f32(1.0).to_bits();
    for (dst, src) in buf.mapped_mut().as_chunks_mut::<8>().0.iter_mut().zip(rgb.as_chunks::<3>().0) {
        for (d, v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(*src) {
            *d = f16::from_f32(v).to_bits().to_le_bytes();
        }
        dst[6..8].copy_from_slice(&one.to_le_bytes());
    }
    let mut cmd = gpu.begin()?;
    cmd.copy_buffer_to_image(&buf, &img);
    cmd.submit_wait()?;
    Ok(img)
}

/// Read an Rgba16f image back as float RGB (`w * h * 3`), the inverse of `upload_rgb`.
pub fn download_rgb(gpu: &Gpu, img: &Image) -> Result<Vec<f32>> {
    ensure!(img.format() == Fmt::Rgba16f, "download_rgb needs an Rgba16f image");
    let n = img.width() as usize * img.height() as usize;
    let mut buf = gpu.buffer(n * 8, Mem::Readback)?;
    let mut cmd = gpu.begin()?;
    cmd.copy_image_to_buffer(img, &buf);
    cmd.submit_wait()?;
    let mut out = Vec::with_capacity(n * 3);
    for px in buf.mapped().as_chunks::<8>().0 {
        for c in &px.as_chunks::<2>().0[..3] {
            out.push(f16::from_bits(u16::from_le_bytes(*c)).to_f32());
        }
    }
    Ok(out)
}
