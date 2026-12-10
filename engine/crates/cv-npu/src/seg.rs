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

use anyhow::{Result, bail, ensure};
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
    /// `npu/longpipe.py`'s integer oracle; it is written only when the call succeeds. Buffers too small for that (or a
    /// pitch whose last row lies beyond the address space) are an error that never reaches the shim and leaves the
    /// handle usable. After a call error the handle is poisoned: every later call fails without reaching the NPU, and
    /// the owner opens a new one. No allocation on success.
    pub fn run(&mut self, rgbx: &[u8], pitch: usize, alpha: &mut [u8]) -> Result<()> {
        let needed = (SEG_H - 1).checked_mul(pitch).and_then(|rows| rows.checked_add(SEG_IN_ROW));
        ensure!(
            pitch >= SEG_IN_ROW && needed.is_some_and(|n| rgbx.len() >= n),
            "the segmentation input ({} bytes) does not hold {SEG_H} rows of {SEG_IN_ROW} bytes at pitch {pitch}",
            rgbx.len()
        );
        ensure!(alpha.len() >= SEG_ALPHA_BYTES, "the segmentation alpha is below {SEG_ALPHA_BYTES} bytes");
        if self.failed {
            bail!("the NPU segmentation handle is unusable after an earlier error; open a new one");
        }
        let h = self.handle.as_ptr();
        // SAFETY: the handle is live; the shim reads 320 rows at `pitch` inside `rgbx` (checked above, without
        // overflow) and writes SEG_ALPHA_BYTES into `alpha` (checked); it keeps no reference to either after returning.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static SHIM_CALLS: Cell<u32> = const { Cell::new(0) };
    }

    unsafe extern "C" fn open(_: *const std::ffi::c_char, _: *mut std::ffi::c_char, _: usize) -> *mut c_void {
        unreachable!("the test builds its handle")
    }
    unsafe extern "C" fn seg(_: *mut c_void, _: *const u8, _: usize, _: *mut u8) -> c_int {
        SHIM_CALLS.with(|c| c.set(c.get() + 1));
        0
    }
    unsafe extern "C" fn error(_: *mut c_void) -> *const std::ffi::c_char {
        c"".as_ptr()
    }
    unsafe extern "C" fn close(_: *mut c_void) {}

    /// A handle on a stand-in shim whose `cvv_seg` only counts its calls (it touches no memory).
    fn fake() -> Seg {
        Seg { fns: SegFns { open, seg, error, close }, handle: NonNull::dangling(), failed: false }
    }

    #[test]
    fn a_pitch_beyond_the_address_space_is_an_error_before_the_shim() {
        // 319⁻¹ mod 2^usize by Newton's iteration (x <- x (2 - 319 x) doubles the correct low bits: 1 -> 64).
        let mut inv = 1usize;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2usize.wrapping_sub((SEG_H - 1).wrapping_mul(inv)));
        }
        // The pitch whose last row ends exactly at the wrap: unchecked, (SEG_H - 1) * pitch + SEG_IN_ROW is 0.
        let pitch = inv.wrapping_mul(SEG_IN_ROW.wrapping_neg());
        assert_eq!((SEG_H - 1).wrapping_mul(pitch).wrapping_add(SEG_IN_ROW), 0);
        let mut seg = fake();
        let mut alpha = vec![0u8; SEG_ALPHA_BYTES];
        let input = vec![0u8; SEG_H * SEG_IN_ROW];
        for (len, pitch) in [(0, pitch), (input.len(), pitch), (input.len(), usize::MAX), (input.len(), 1 << 60)] {
            let e = format!("{:#}", seg.run(&input[..len], pitch, &mut alpha).unwrap_err());
            assert!(e.contains("does not hold 320 rows"), "{len} bytes at pitch {pitch}: {e}");
        }
        let e = format!("{:#}", seg.run(&input, SEG_IN_ROW - 1, &mut alpha).unwrap_err());
        assert!(e.contains("does not hold 320 rows"), "{e}");
        let e = format!("{:#}", seg.run(&input[..input.len() - 1], SEG_IN_ROW, &mut alpha).unwrap_err());
        assert!(e.contains("does not hold 320 rows"), "{e}");
        let e = format!("{:#}", seg.run(&input, SEG_IN_ROW, &mut alpha[..SEG_ALPHA_BYTES - 1]).unwrap_err());
        assert!(e.contains("alpha is below"), "{e}");
        assert_eq!(SHIM_CALLS.with(Cell::get), 0, "a call with too small buffers reached the shim");
        // The rejected calls left the handle usable: the tight buffers go through.
        seg.run(&input, SEG_IN_ROW, &mut alpha).unwrap();
        let padded = vec![0u8; (SEG_H - 1) * (SEG_IN_ROW + 64) + SEG_IN_ROW];
        seg.run(&padded, SEG_IN_ROW + 64, &mut alpha).unwrap();
        assert_eq!(SHIM_CALLS.with(Cell::get), 2);
    }
}
