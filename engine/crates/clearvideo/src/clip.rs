//! `run --record`: every camera JPEG packet, as dequeued, appended to an `.mjpeg` file (packets back to back, what
//! `offline --input` reads).
//!
//! The frame thread hands each packet to a [`Spool`] ([`Spool::push`]), whose writer thread does the file I/O. A
//! packet left out of the recording (ring full, larger than a slot, after a failed write, still buffered at exit) is
//! counted in [`Spool::dropped`]. `offline` treats a clip as one continuous take, so a dropped packet is just a
//! missing frame in the replay (as is a camera reopen or a new streaming session within one recording).

use crate::config::clips_dir;
use crate::spool::{Spec, Spool};
use anyhow::{Context, Result};
use std::path::Path;

/// 2 s of camera frames, in slots of the largest packet recorded (the camera's 1080p packets are about 0.36 MB).
const SPEC: Spec = Spec { thread: "cv-record", what: "the recording", unit: "packets", slots: 60, slot_bytes: 1 << 20 };

/// Creates (or replaces) the recording `path`; a bare file name goes to [`clips_dir`] (created if missing).
pub fn create(path: &Path) -> Result<Spool> {
    let path = if path.parent().is_some_and(|p| p.as_os_str().is_empty()) {
        let dir = clips_dir()?;
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        dir.join(path)
    } else {
        path.to_path_buf()
    };
    Spool::create(path, &SPEC)
}
