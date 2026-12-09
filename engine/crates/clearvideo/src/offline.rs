//! `clearvideo offline`: run recorded MJPEG packets (a golden take, or a `run --record` clip) through the pipeline
//! `run` uses and write the final frames plus the per-frame scalars `run --stats` records.
//!
//! The input is one continuous take from a fresh state: a packet `run --record` dropped (`record_dropped`), a camera
//! reopen or a new streaming session inside a clip is just the next frame here, so the replay's frame count is the
//! recording's (received − record_dropped) and its stage state runs on across those boundaries.

use crate::face::frame_ns;
use crate::look::Look;
use crate::pipeline::{HEIGHT, Pipeline, WIDTH};
use crate::stats;
use anyhow::{Context, Result};
use cv_gpu::{Gpu, PackOut, Rgb8Out, split_mjpeg};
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
/// user's look.toml by itself, so a replay is the same whatever the tray last wrote).
pub fn offline(enhance: bool, look: &Look, input: &Path, output: &Path) -> Result<()> {
    let data = std::fs::read(input).with_context(|| format!("reading {}", input.display()))?;
    let jpegs = split_mjpeg(&data).with_context(|| format!("splitting {}", input.display()))?;
    let gpu = Gpu::new()?;
    let mut off = Offline::new(&gpu, enhance)?;
    off.pipe.set_look(look);
    eprintln!("clearvideo: look {look}");
    let create = |p: &Path| File::create(p).with_context(|| format!("creating {}", p.display()));
    let json_path = scalars_path(output);
    let mut out = BufWriter::with_capacity(1 << 20, create(output)?);
    let mut json = BufWriter::new(create(&json_path)?);
    for (i, jpeg) in jpegs.iter().enumerate() {
        off.frame(&gpu, i, jpeg, &mut out, &mut json).with_context(|| format!("frame {i}"))?;
    }
    for (w, p) in [(out, output), (json, json_path.as_path())] {
        w.into_inner()
            .map_err(|e| e.into_error())
            .and_then(|f| f.sync_all())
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
        let out = PackOut::Rgb8(&mut self.rgb);
        rgb.write_all(self.pipe.process(gpu, jpeg, frame_ns(index as u64), out).map_err(|e| e.into_inner())?)?;
        write!(json, "{{\"frame\":{index}")?;
        stats::scalars(json, &self.pipe)?;
        json.write_all(b"}\n")?;
        Ok(())
    }
}
