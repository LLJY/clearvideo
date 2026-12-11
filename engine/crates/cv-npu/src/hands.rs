//! Optional hand detector and landmark model through the pinned NPU shim.
use std::ffi::{CStr, CString, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use crate::npu::{CloseFn, ErrorFn, OpenFn, open_handle};
use anyhow::{Result, bail, ensure};
use libloading::os::unix::Library;

pub const PALM_INPUT_BYTES: usize = 192 * 192 * 3;
pub const LANDMARK_INPUT_BYTES: usize = 224 * 224 * 3;
pub const PALM_ANCHORS: usize = 2016;
pub const PALM_BOX_VALUES: usize = PALM_ANCHORS * 18;
pub const HANDS_FILES: [&str; 3] = ["hands/hands.xclbin", "hands/hands.weights", "hands/hands-heads.bin"];

type PalmFn = unsafe extern "C" fn(*mut c_void, *const u8, *mut i16, *mut i16) -> c_int;
type LandmarkFn = unsafe extern "C" fn(*mut c_void, *const u8, *mut f32, *mut f32, *mut f32, *mut f32) -> c_int;
type ScalesFn = unsafe extern "C" fn() -> *const f32;

#[derive(Clone, Copy)]
pub(crate) struct HandsFns {
    open: OpenFn,
    palm: PalmFn,
    landmark: LandmarkFn,
    scales: ScalesFn,
    error: ErrorFn,
    close: CloseFn,
}
impl HandsFns {
    /// # Safety
    /// The library is the ClearVideo shim and any exported symbols follow its C ABI.
    pub(crate) unsafe fn resolve(lib: &Library) -> Option<Self> {
        unsafe {
            Some(Self {
                open: *lib.get(c"cvv_hands_open").ok()?,
                palm: *lib.get(c"cvv_hands_palm").ok()?,
                landmark: *lib.get(c"cvv_hands_landmark").ok()?,
                scales: *lib.get(c"cvv_hands_scales").ok()?,
                error: *lib.get(c"cvv_hands_error").ok()?,
                close: *lib.get(c"cvv_hands_close").ok()?,
            })
        }
    }
}

#[derive(Clone)]
pub struct HandsLib {
    fns: HandsFns,
    dir: PathBuf,
    dir_c: CString,
}
impl HandsLib {
    pub(crate) fn new(fns: HandsFns, dir: &Path, dir_c: &CStr) -> Self {
        Self { fns, dir: dir.to_path_buf(), dir_c: dir_c.to_owned() }
    }
    /// Palm box and logit dequantization scales, respectively.
    pub fn scales(&self) -> [f32; 2] {
        // SAFETY: the shim returns a static two-element array for the lifetime of the process.
        unsafe { std::slice::from_raw_parts((self.fns.scales)(), 2).try_into().expect("two scales") }
    }
}

/// One separate context. The caller serializes dispatches with resident and segmentation contexts.
pub struct Hands {
    fns: HandsFns,
    handle: NonNull<c_void>,
    failed: bool,
}
// SAFETY: the shim has no thread affinity; mutable access serializes calls.
unsafe impl Send for Hands {}

/// Landmark model outputs in crop coordinates and world coordinates.
#[derive(Clone, Debug)]
pub struct LandmarkOutput {
    pub points: [f32; 63],
    pub presence: f32,
    pub handedness: f32,
    pub world: [f32; 63],
}
impl Default for LandmarkOutput {
    fn default() -> Self {
        Self { points: [0.0; 63], presence: 0.0, handedness: 0.0, world: [0.0; 63] }
    }
}
impl Hands {
    pub fn open(lib: &HandsLib) -> Result<Self> {
        let handle = open_handle(lib.fns.open, &lib.dir_c, &lib.dir, "NPU hands open")?;
        Ok(Self { fns: lib.fns, handle, failed: false })
    }
    fn check(&mut self, status: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        self.failed = true;
        // SAFETY: the handle is live and its message remains valid until the next call.
        let reason = unsafe { CStr::from_ptr((self.fns.error)(self.handle.as_ptr())) }.to_string_lossy();
        bail!("NPU hands failed ({status}): {reason}")
    }
    pub fn palm(&mut self, rgb: &[u8], boxes: &mut [i16], logits: &mut [i16]) -> Result<()> {
        ensure!(
            rgb.len() == PALM_INPUT_BYTES && boxes.len() >= PALM_BOX_VALUES && logits.len() >= PALM_ANCHORS,
            "invalid palm input or output buffer size"
        );
        ensure!(!self.failed, "the NPU hands handle is unusable after an earlier error");
        // SAFETY: the live handle and all buffer lengths match the shim's ABI.
        let rc =
            unsafe { (self.fns.palm)(self.handle.as_ptr(), rgb.as_ptr(), boxes.as_mut_ptr(), logits.as_mut_ptr()) };
        self.check(rc)
    }
    pub fn landmark(&mut self, rgb: &[u8], out: &mut LandmarkOutput) -> Result<()> {
        ensure!(rgb.len() == LANDMARK_INPUT_BYTES, "invalid landmark input buffer size");
        ensure!(!self.failed, "the NPU hands handle is unusable after an earlier error");
        // SAFETY: the live handle and all buffer lengths match the shim's ABI.
        let rc = unsafe {
            (self.fns.landmark)(
                self.handle.as_ptr(),
                rgb.as_ptr(),
                out.points.as_mut_ptr(),
                &mut out.presence,
                &mut out.handedness,
                out.world.as_mut_ptr(),
            )
        };
        self.check(rc)
    }
}
impl Drop for Hands {
    fn drop(&mut self) {
        // SAFETY: the handle was opened once and is closed once.
        unsafe { (self.fns.close)(self.handle.as_ptr()) }
    }
}
