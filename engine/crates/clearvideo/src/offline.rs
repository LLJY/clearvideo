//! `clearvideo offline`: run recorded MJPEG packets (a golden take, or a `run --record` clip) through the pipeline
//! `run` uses and write the final frames plus the per-frame scalars `run --stats` records.
//!
//! The input is one continuous take from a fresh state: a packet `run --record` dropped (`record_dropped`), a camera
//! reopen or a new streaming session inside a clip is just the next frame here, so the replay's frame count is the
//! recording's (received − record_dropped) and its stage state runs on across those boundaries. The look's
//! background is in force from the first frame (its picture loaded, the segmentation handle open), so a replay does
//! not depend on how fast those were.

use crate::face::frame_ns;
use crate::look::Look;
use crate::pipeline::{HEIGHT, Pipeline, WIDTH};
use crate::stats;
use anyhow::{Context, Result};
use cv_gpu::{Buffer, Gpu, Mem, PackOut, Rgb8Out, download_rgb, split_mjpeg};
use cv_post::{MASK_H, MASK_W};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The scalars file written next to `output`: `<output>` with the extension `.jsonl`.
pub fn scalars_path(output: &Path) -> PathBuf {
    output.with_extension("jsonl")
}

/// Writes one raw rgb24 `1920x1080` frame per JPEG in `input` to `output`: the final output after the u8 conversion
/// (`clip(x, 0, 1) * 255 + 0.5`, truncated), before YUYV. The per-frame scalars go to [`scalars_path`]. `look` is
/// the look in force for the whole take (the default look unless `--look` names a file: `offline` never reads the
/// user's look.toml by itself, so a replay is the same whatever the tray last wrote). `dump`: [`SegDump`]'s
/// directory and frame count.
pub fn offline(
    enhance: bool,
    look: &Look,
    input: &Path,
    output: &Path,
    dump: Option<(&Path, usize)>,
    dump_hands: Option<&Path>,
) -> Result<()> {
    let data = std::fs::read(input).with_context(|| format!("reading {}", input.display()))?;
    let jpegs = split_mjpeg(&data).with_context(|| format!("splitting {}", input.display()))?;
    let gpu = Gpu::new()?;
    let mut off = Offline::new(&gpu, enhance)?;
    off.pipe.set_look(look);
    off.pipe.settle();
    eprintln!("clearvideo: look {look}");
    let mut dump = dump.map(|(dir, frames)| SegDump::new(&gpu, dir, frames)).transpose()?;
    if let Some(dir) = dump_hands {
        std::fs::create_dir_all(dir)?;
    }
    let create = |p: &Path| File::create(p).with_context(|| format!("creating {}", p.display()));
    let json_path = scalars_path(output);
    let mut out = BufWriter::with_capacity(1 << 20, create(output)?);
    let mut json = BufWriter::new(create(&json_path)?);
    for (i, jpeg) in jpegs.iter().enumerate() {
        off.frame_inner(&gpu, i, jpeg, &mut out, &mut json, i + 1 == jpegs.len())
            .with_context(|| format!("frame {i}"))?;
        if let Some(dir) = dump_hands {
            dump_hand_frame(&gpu, i, &off.pipe, dir)?;
        }
        if let Some(d) = &mut dump {
            d.frame(&gpu, i, &off.pipe).with_context(|| format!("dumping frame {i}"))?;
        }
    }
    for (w, p) in [(out, output), (json, json_path.as_path())] {
        w.into_inner()
            .map_err(|e| e.into_error())
            .and_then(|f| if f.metadata()?.is_file() { f.sync_all() } else { Ok(()) })
            .with_context(|| format!("writing {}", p.display()))?;
    }
    eprintln!("clearvideo: {} frames -> {}, scalars -> {}", jpegs.len(), output.display(), json_path.display());
    Ok(())
}

/// The offline pipeline: `Pipeline` plus the rgb24 conversion.
pub struct Offline {
    pipe: Pipeline,
    rgb: Rgb8Out,
}

impl Offline {
    pub fn new(gpu: &Gpu, enhance: bool) -> Result<Offline> {
        Ok(Offline { pipe: Pipeline::new(gpu, enhance)?, rgb: Rgb8Out::new(gpu, WIDTH, HEIGHT)? })
    }

    /// The pipeline, for a `run --stats` record of the last frame.
    pub fn pipeline(&self) -> &Pipeline {
        &self.pipe
    }

    /// The pipeline, to set its look.
    pub fn pipeline_mut(&mut self) -> &mut Pipeline {
        &mut self.pipe
    }

    /// Processes frame `index`: its rgb24 bytes go to `rgb`, one JSON line to `json`: `{"frame"}` plus
    /// [`stats::scalars`].
    pub fn frame(
        &mut self,
        gpu: &Gpu,
        index: usize,
        jpeg: &[u8],
        rgb: &mut impl Write,
        json: &mut impl Write,
    ) -> Result<()> {
        self.frame_inner(gpu, index, jpeg, rgb, json, false)
    }

    fn frame_inner(
        &mut self,
        gpu: &Gpu,
        index: usize,
        jpeg: &[u8],
        rgb: &mut impl Write,
        json: &mut impl Write,
        finish: bool,
    ) -> Result<()> {
        let start = std::time::Instant::now();
        let out = PackOut::Rgb8(&mut self.rgb);
        rgb.write_all(self.pipe.process(gpu, jpeg, frame_ns(index as u64), out).map_err(|e| e.into_inner())?)?;
        if finish {
            self.pipe.finish_hands()?;
        }
        let processing_ms = start.elapsed().as_secs_f64() * 1e3;
        write!(
            json,
            "{{\"frame\":{index},\"processing_ms\":{processing_ms:.6},\"sharpen_ms\":{:.6}",
            self.pipe.timings().post.map_or(0.0, |p| p.sharpen)
        )?;
        stats::scalars(json, &self.pipe)?;
        json.write_all(b"}\n")?;
        Ok(())
    }
}

fn dump_hand_frame(gpu: &Gpu, index: usize, pipe: &Pipeline, dir: &Path) -> Result<()> {
    let Some(h) = pipe.scalars().and_then(|s| s.hands).filter(|h| h.sampled) else { return Ok(()) };
    let plan = h.plan.expect("sampled frame has a plan");
    let pre = download_rgb(gpu, pipe.pre_output().expect("hands need enhancement"))?;
    let rgb: Vec<u8> = pre.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    std::fs::write(dir.join(format!("pre_{index:06}.rgb")), rgb)?;
    pipe.hand_inputs(|palm, crops| -> Result<()> {
        if plan.search {
            std::fs::write(dir.join(format!("palm_{index:06}.rgb")), palm)?;
        }
        for (i, bytes) in crops.iter().enumerate().take(plan.count) {
            std::fs::write(dir.join(format!("crop_{index:06}_{i}.rgb")), bytes)?;
        }
        Ok(())
    })
    .expect("sampled inputs exist")
}

/// `offline --dump-seg DIR`: the engine's person-segmentation data of the first `frames` frames, to check them against
/// `cv2.resize` and the integer oracle (`npu/longpipe.py` `QNet`). In `DIR`, by frame number N:
/// - `input_NNNNNN.rgbx`: the network input frame N's pre submission B wrote (512x320 RGBX, 655,360 bytes), on the
///   frames that segment;
/// - `pre_NNNNNN.rgb`: frame N's pre-chain output, the input pass's source, as rgb24 1920x1080 of
///   `trunc(clip(v, 0, 1) * 255 + 0.5)` (the pass's u8 values), on the same frames;
/// - `mask_NNNNNN.u8`: the mask computed from frame N's input (320 rows of 512 u8), read back from the mask image
///   the post-chain is given, after the frame that uploaded it.
///
/// It allocates and waits for each segmentation call: a debugging aid, not for timing.
pub struct SegDump {
    dir: PathBuf,
    frames: usize,
    mask: Buffer,
    /// The source frame of the last mask written.
    last_mask: Option<u64>,
}

impl SegDump {
    pub fn new(gpu: &Gpu, dir: &Path, frames: usize) -> Result<SegDump> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let mask = gpu.buffer((MASK_W * MASK_H) as usize, Mem::Readback)?;
        Ok(SegDump { dir: dir.to_path_buf(), frames, mask, last_mask: None })
    }

    /// After frame `index`: its input and pre-chain output if it segmented, and a mask it uploaded.
    pub fn frame(&mut self, gpu: &Gpu, index: usize, pipe: &Pipeline) -> Result<()> {
        let write = |name: String, bytes: &[u8]| {
            let path = self.dir.join(name);
            std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))
        };
        if index < self.frames
            && let Some(input) = pipe.seg_input(<[u8]>::to_vec)
        {
            write(format!("input_{index:06}.rgbx"), &input)?;
            let pre = download_rgb(gpu, pipe.pre_output().expect("segmentation runs only when enhancing"))?;
            let u8s: Vec<u8> = pre.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
            write(format!("pre_{index:06}.rgb"), &u8s)?;
        }
        if let Some((image, source)) = pipe.mask()
            && self.last_mask != Some(source)
            && source < self.frames as u64
        {
            let mut cmd = gpu.begin()?;
            cmd.copy_image_to_buffer(image, &self.mask);
            cmd.submit_wait()?;
            write(format!("mask_{source:06}.u8"), self.mask.mapped())?;
            self.last_mask = Some(source);
        }
        Ok(())
    }
}
