//! The NPU side of ClearVideo and the CPU half of SVDLUT.
//!
//! - [`Npu`]: the resident NPU design (ResNet-18 backbone of SVDLUT PPR10K-a, YuNet face detection) through the host shim
//!   `libcv_video_npu.so`, which `build-npu.sh` installs in a versioned directory behind the
//!   `~/.local/lib/clearvideo/npu` symlink. A process pins one version (a lease the garbage collection respects); the
//!   shim is dlopened once from it and never unloaded.
//! - [`Svdlut`]: the SVDLUT heads on the 512 backbone features, the rank-8 SVD LUT reconstruction, the
//!   parameter EMA and the folding into the tables `cv-post`'s `SvdlutApply` reads, exactly as
//!   `bench/enhance_lut.py` (`SVDLUT._predict`, `Enhancer._smooth`, the top of `SVDLUT._transform`).

mod npu;
mod svdlut;

pub use npu::{FACE_HEADS_LEN, FACE_LUMA_LEN, Face, Faces, HEAD_OFFSETS, MAX_FACES, Npu, install_dir};
pub use svdlut::{FEATURES, GTAB_LEN, HEADS_FILE, LTAB_LEN, Params, Svdlut};
