//! ClearVideo: camera -> enhancement -> v4l2loopback "ClearVideo".

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use clearvideo::config::Config;
use clearvideo::look::Look;
use clearvideo::{notify, offline, run, signals};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Config file (default: ~/.config/clearvideo/config.toml; defaults apply if that file is missing).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Override `enhance` from the config.
    #[arg(long, global = true, value_name = "BOOL")]
    enhance: Option<bool>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Publish the camera on the loopback device while an application is reading it. The NPU build is the one
    /// present at start (the user's ./build-npu.sh install, else the package's); a newer one is used from the next
    /// restart.
    Run {
        /// Record per-frame timings and scalars (sigma, nlf/rej, face box and detection, face-core median, log
        /// gain, toe black point, tables) to this JSONL file, plus a summary line (after a 60-frame warm-up) when
        /// each streaming session ends. A writer thread does the file I/O; a line that finds its 8 s buffer full is
        /// left out of the file (counted as `stats_dropped` in the summary), never out of the stream.
        #[arg(long, value_name = "FILE")]
        stats: Option<PathBuf>,
        /// Save every camera JPEG packet, as dequeued, to this .mjpeg file (replaced if it exists), for replay
        /// with `offline --input`. A bare file name goes to ~/.local/share/clearvideo/clips/. A writer thread does
        /// the file I/O; a packet that finds its 2 s buffer full is left out of the recording (counted as
        /// `record_dropped` in the stats), never out of the stream.
        #[arg(long, value_name = "FILE.mjpeg")]
        record: Option<PathBuf>,
    },
    /// Process an .mjpeg file (JPEG packets back to back) into raw rgb24 1920x1080 frames, with the per-frame
    /// scalars in <OUTPUT>.jsonl.
    Offline {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Apply the look in this look.toml (see the tray's tunables) to the whole take; the file must exist.
        /// Without it the default look applies: `offline` never reads ~/.config/clearvideo/look.toml itself.
        #[arg(long, value_name = "FILE")]
        look: Option<PathBuf>,
        /// Debugging: also write the engine's person-segmentation inputs, the masks computed from them and the
        /// pre-chain outputs they came from into this directory (with a background mode in --look), to check them
        /// against cv2 and the NPU's integer oracle.
        #[arg(long, value_name = "DIR")]
        dump_seg: Option<PathBuf>,
        /// Debugging: sampled pre outputs and hand inputs for the integer parity driver.
        #[arg(long, value_name = "DIR")]
        dump_hands: Option<PathBuf>,
        /// With --dump-seg: only the first N frames (default: all).
        #[arg(long, value_name = "N", requires = "dump_seg")]
        dump_frames: Option<usize>,
    },
}

fn main() -> Result<()> {
    // First, before anything can take a SIGHUP's default action (terminate): the tray signals the engine freely.
    signals::hold_hup();
    // Same constraint (still single-threaded): takes $NOTIFY_SOCKET out of the environment for `notify::ready`.
    notify::init();
    let cli = Cli::parse();
    let mut cfg = Config::load(cli.config.as_deref())?;
    if let Some(e) = cli.enhance {
        cfg.enhance = e;
    }
    match cli.command {
        Command::Run { stats, record } => run::run(&cfg, stats.as_deref(), record.as_deref()),
        Command::Offline { input, output, look, dump_seg, dump_frames, dump_hands } => {
            let look = match look {
                Some(path) => Look::read(&path)?.with_context(|| format!("--look {}: no such file", path.display()))?,
                None => Look::default(),
            };
            let dump = dump_seg.as_deref().map(|dir| (dir, dump_frames.unwrap_or(usize::MAX)));
            offline::offline(cfg.enhance, &look, &input, &output, dump, dump_hands.as_deref())
        }
    }
}
