//! Person segmentation (Longpipe medium, 512×320, `npu/lp_design.py`) through the shim's optional entry points
//! (`npu/host/cv_video_npu.h`):
//!
//! ```c
//! void *cvv_seg_open(const char *dir, char *err, size_t err_len);  /* ~121 ms, ~39 MB, its own hardware context */
//! int   cvv_seg(void *h, const uint8_t *rgbx, size_t pitch, uint8_t *alpha);  /* ~9.5 ms: 4 dispatches */
//! const char *cvv_seg_error(void *h);  /* the handle's last error message, "" if none */
//! void  cvv_seg_close(void *h);  /* ~10 ms */
//! ```
//!
//! [`crate::Npu::seg_lib`] says whether a build segments: its shim exports them and its version directory holds the
//! design files ([`SEG_FILES`]). A shim from before segmentation lacks them: background blur and replacement are
//! unavailable, never fatal. Errors follow the resident handle's rules: after a call returns < 0 the handle is
//! poisoned, so [`Seg`] refuses further calls, and its owner opens a new one (with backoff). The caller serializes
//! [`Seg::run`] with the resident design's dispatches (the engine holds its NPU link across the call); the first
//! resident dispatch after a segmentation call reloads the resident design (about 2 ms more).

use std::ffi::{CStr, CString, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use anyhow::{Result, bail};
use libloading::os::unix::Library;

use crate::npu::{CloseFn, ErrorFn, OpenFn, open_handle};

/// The network's input and output size: the whole 1080p frame stretched to 512×320.
pub const SEG_W: usize = 512;
pub const SEG_H: usize = 320;
/// Bytes of an input row at the tightest pitch: [`SEG_W`] pixels R, G, B, X.
pub const SEG_IN_ROW: usize = SEG_W * 4;
/// Bytes of the alpha [`Seg::run`] writes: [`SEG_H`] rows of [`SEG_W`] u8.
pub const SEG_ALPHA_BYTES: usize = SEG_W * SEG_H;
/// The segmentation design's files in a version directory, which `build-npu.sh` installs with it: their presence
/// (and the shim's `cvv_seg_*`) is what makes segmentation available.
pub const SEG_FILES: [&str; 2] = ["seg/longpipe.xclbin", "seg/longpipe.weights"];

type SegFn = unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u8) -> c_int;

#[derive(Clone, Copy)]
pub(crate) struct SegFns {
    open: OpenFn,
    seg: SegFn,
    error: ErrorFn,
    close: CloseFn,
}

impl SegFns {
    /// The four entry points of the shim `library`, or None when one is missing (a shim from before segmentation).
    ///
    /// # Safety
    /// `library` is the ClearVideo shim: these symbols, where present, are its functions with these signatures.
    pub(crate) unsafe fn resolve(library: &Library) -> Option<SegFns> {
        // SAFETY: per the contract above (cv_video_npu.h).
        unsafe {
            Some(SegFns {
                open: *library.get::<OpenFn>(c"cvv_seg_open").ok()?,
                seg: *library.get::<SegFn>(c"cvv_seg").ok()?,
                error: *library.get::<ErrorFn>(c"cvv_seg_error").ok()?,
                close: *library.get::<CloseFn>(c"cvv_seg_close").ok()?,
            })
        }
    }
}

/// The segmentation entry points of a loaded shim and the pinned version directory to open them on
/// ([`crate::Npu::seg_lib`]). Usable on any thread; the shim stays loaded for the life of the process.
#[derive(Clone)]
pub struct SegLib {
    fns: SegFns,
    dir: PathBuf,
    dir_c: CString,
}

impl SegLib {
    pub(crate) fn new(fns: SegFns, dir: &Path, dir_c: &CStr) -> SegLib {
        SegLib { fns, dir: dir.to_path_buf(), dir_c: dir_c.to_owned() }
    }
}

/// One segmentation handle: a hardware context of its own on the segmentation design of the pinned directory,
/// closed on drop (about 10 ms).
pub struct Seg {
    fns: SegFns,
    handle: NonNull<c_void>,
    failed: bool,
}

// SAFETY: the shim handle has no thread affinity; `&mut self` serializes every call on it.
unsafe impl Send for Seg {}

impl Seg {
    /// Opens a handle: about 121 ms and 39 MB of buffers, so off the frame thread. Fails when the build has no
    /// segmentation design or its segmentation artifacts are not the ones the shim was built with.
    pub fn open(lib: &SegLib) -> Result<Seg> {
        let handle = open_handle(lib.fns.open, &lib.dir_c, &lib.dir, "NPU segmentation open")?;
        Ok(Seg { fns: lib.fns, handle, failed: false })
    }

    /// The alpha of one frame. `rgbx`: [`SEG_H`] rows of [`SEG_W`] pixels R, G, B, X (u8, X ignored), row r at
    /// `r * pitch`, `pitch >= SEG_IN_ROW`: the INTER_AREA downscale of the pre-chain output, `round(255 v)`, no
    /// mean/std. `alpha` receives [`SEG_ALPHA_BYTES`], `[SEG_H][SEG_W]` row-major, 255 = person, bit-exact with
    /// `npu/longpipe.py`'s integer oracle; it is written only when the call succeeds. After an error the handle is
    /// poisoned: every later call fails without reaching the NPU, and the owner opens a new one. No allocation on
    /// success.
    pub fn run(&mut self, rgbx: &[u8], pitch: usize, alpha: &mut [u8]) -> Result<()> {
        assert!(pitch >= SEG_IN_ROW, "the segmentation input pitch {pitch} is below {SEG_IN_ROW} bytes");
        assert!(rgbx.len() >= (SEG_H - 1) * pitch + SEG_IN_ROW, "the segmentation input is below 320 rows");
        assert!(alpha.len() >= SEG_ALPHA_BYTES, "the segmentation alpha is below {SEG_ALPHA_BYTES} bytes");
        if self.failed {
            bail!("the NPU segmentation handle is unusable after an earlier error; open a new one");
        }
        let h = self.handle.as_ptr();
        // SAFETY: the handle is live; the shim reads 320 rows at `pitch` inside `rgbx` (asserted) and writes
        // SEG_ALPHA_BYTES into `alpha` (asserted); it keeps no reference to either after returning.
        let status = unsafe { (self.fns.seg)(h, rgbx.as_ptr(), pitch, alpha.as_mut_ptr()) };
        if status == 0 {
            return Ok(());
        }
        self.failed = true;
        // SAFETY: the handle is live; the message is NUL-terminated and valid until the next call on it.
        let reason = unsafe { CStr::from_ptr((self.fns.error)(h)) }.to_string_lossy();
        bail!("NPU segmentation failed (cvv_seg returned {status}): {reason}")
    }
}

impl Drop for Seg {
    fn drop(&mut self) {
        // SAFETY: the handle came from cvv_seg_open and is closed exactly once (the shim keeps a leaked one).
        unsafe { (self.fns.close)(self.handle.as_ptr()) }
    }
}
