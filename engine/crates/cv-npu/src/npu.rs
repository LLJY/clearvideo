//! The resident NPU design through the host shim's C ABI (`npu/host/cv_video_npu.h`):
//!
//! ```c
//! void *cvv_npu_open(const char *dir, char *err, size_t err_len);  /* verifies the artifact hash */
//! int   cvv_backbone(void *h, const uint8_t *rgb224, float feat[512]);
//! int   cvv_face(void *h, const uint8_t *luma640x360, int16_t *heads, size_t n);  /* n = 67200 */
//! const float *cvv_face_scales(void);  /* the 3 x 6 head scales of this build */
//! const uint8_t *cvv_npu_heads(void *h, size_t *len);  /* the svdlut_heads.bin bytes the open hashed */
//! const char *cvv_npu_error(void *h);  /* the handle's last error message, "" if none */
//! void  cvv_npu_close(void *h);
//! ```
//!
//! Calls return 0 on success and < 0 on error; after an error the handle is only valid for
//! `cvv_npu_error` and `cvv_npu_close`, so [`Npu`] refuses further dispatches until [`Npu::reopen`].
//!
//! # The install and its leases (shared with `build-npu.sh`)
//!
//! The NPU build comes from the user's install whenever there is one, else from the package's,
//! `/usr/lib/clearvideo/npu`: only pacman changes that, so it is opened as is, without the lock and lease below.
//!
//! `~/.local/lib/clearvideo/npu` is a symlink to a version directory `npu-<id>` beside it. `build-npu.sh` publishes,
//! activates (swaps the symlink) and garbage-collects versions holding the install lock `.npu.lock` (beside the
//! symlink) exclusively. [`Npu::open`] holds it shared only while it resolves the symlink and takes the version's
//! lease: a shared `flock` on `<version>/.lease`, held (its descriptor never closed) for the life of the process, as
//! the shim stays loaded. The garbage collection deletes a version only while it holds that lease exclusively.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::mem::ManuallyDrop;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, bail};
use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

use crate::hands::{HANDS_FILES, HandsFns, HandsLib};
use crate::seg::{SEG_FILES, SegFns, SegLib};
use crate::svdlut::FEATURES;

const LIBRARY: &str = "libcv_video_npu.so";
/// The lease file in a version directory (written by `build-npu.sh`).
const LEASE: &str = ".lease";
/// The NPU build the clearvideo package installs.
const PACKAGED: &str = "/usr/lib/clearvideo/npu";
/// How often [`Npu::open`] resolves the symlink again when the version it resolved to vanished before its lease.
const PIN_ATTEMPTS: usize = 3;
const ERROR_LEN: usize = 512;
const RGB224_LEN: usize = 224 * 224 * 3;

/// Bytes of [`Npu::face`]'s input: the 640×360 stretched gray, u8, row-major.
pub const FACE_LUMA_LEN: usize = 640 * 360;
/// int16 values of YuNet's heads ([`Npu::face_heads`]): per stride 8, 16, 32 a `[g][g][8]` array (g = 80, 40, 20),
/// at [`HEAD_OFFSETS`]; channels cls, obj, dx, dy, log w, log h, 0, 0.
pub const FACE_HEADS_LEN: usize = 67_200;
/// Element offset of each stride's heads in [`Npu::face_heads`].
pub const HEAD_OFFSETS: [usize; 3] = [0, 51_200, 64_000];
const STRIDES: [usize; 3] = [8, 16, 32];
const FACE_THRESHOLD: f64 = 0.6;
/// Faces [`Npu::face`] returns at most.
pub const MAX_FACES: usize = 4;
/// Candidate cells the decode keeps for the NMS: the highest scores.
const SCRATCH: usize = 64;
/// A candidate overlapping a better one by more than this IoU is dropped.
const NMS_IOU: f64 = 0.3;
const FRAME: (f64, f64) = (640.0, 360.0);
const TO_1080P: f64 = 3.0;

pub(crate) type OpenFn = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> *mut c_void;
type BackboneFn = unsafe extern "C" fn(*mut c_void, *const u8, *mut f32) -> c_int;
type FaceFn = unsafe extern "C" fn(*mut c_void, *const u8, *mut i16, usize) -> c_int;
type ScalesFn = unsafe extern "C" fn() -> *const f32;
type HeadsFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> *const u8;
pub(crate) type ErrorFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
pub(crate) type CloseFn = unsafe extern "C" fn(*mut c_void);

/// The install symlink, `~/.local/lib/clearvideo/npu`; a non-empty `$CLEARVIDEO_NPU_DIR` moves it, as for
/// `build-npu.sh` and `npu/tests/install.py` (an empty one is unset). It must name the symlink, never a version
/// directory: the install lock and the leases are derived from the symlink's name and its directory.
fn install_link() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("CLEARVIDEO_NPU_DIR").filter(|dir| !dir.is_empty()) {
        let link = PathBuf::from(dir);
        if !link.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
            bail!(
                "CLEARVIDEO_NPU_DIR={} is not the install symlink to a version directory (as for build-npu.sh)",
                link.display()
            );
        }
        return Ok(link);
    }
    let home = std::env::var_os("HOME").ok_or_else(|| anyhow!("HOME is not set"))?;
    Ok(PathBuf::from(home).join(".local/lib/clearvideo/npu"))
}

/// Where the NPU build is opened from.
#[derive(Debug, PartialEq)]
enum Source {
    /// The user's install symlink (`build-npu.sh`), pinned with a lease.
    User(PathBuf),
    /// The package's directory, opened as is.
    Packaged(PathBuf),
}

/// The user's install whenever its symlink `link` exists (it overrides the package's), else the package's
/// directory `packaged` if it holds the shim; with neither, the user's, whose error says what to install.
fn source(link: PathBuf, packaged: &Path) -> Source {
    if link.symlink_metadata().is_err() && packaged.join(LIBRARY).is_file() {
        Source::Packaged(packaged.to_path_buf())
    } else {
        Source::User(link)
    }
}

fn located() -> Result<Source> {
    Ok(source(install_link()?, Path::new(PACKAGED)))
}

/// Why the user's install symlink `link` gives no NPU build.
fn missing(link: &Path) -> String {
    if link.symlink_metadata().is_ok() {
        format!(
            "{} does not lead to an NPU build: run ./build-npu.sh again, or delete it to use the package's {PACKAGED}",
            link.display()
        )
    } else {
        format!(
            "the ClearVideo NPU build is not installed: reinstall the clearvideo package ({PACKAGED}) or run \
                 ./build-npu.sh"
        )
    }
}

/// The version directory the engine would open right now (canonical), holding the shim: the user's install, else the
/// package's. For tools and tests: it takes no lease, so a user's version may change or go any time; [`Npu::open`]
/// pins one.
pub fn install_dir() -> Result<PathBuf> {
    match located()? {
        Source::Packaged(dir) => Ok(dir),
        Source::User(link) => std::fs::canonicalize(&link)
            .ok()
            .filter(|dir| dir.join(LIBRARY).is_file())
            .ok_or_else(|| anyhow!(missing(&link))),
    }
}

/// Resolves the install symlink `link` to its canonical version directory and takes that version's lease (shared)
/// for the life of the process, under the install lock (shared), so that no publish, activation or garbage
/// collection of `build-npu.sh` runs in between. A version that vanished between the resolve and the lease is
/// resolved again.
fn pin(link: &Path) -> Result<PathBuf> {
    let name = link.file_name().ok_or_else(|| anyhow!("{} has no file name", link.display()))?;
    let lock_path = link.with_file_name(format!(".{}.lock", name.to_string_lossy()));
    let lock = OpenOptions::new()
        .append(true)
        .create(true)
        .open(&lock_path)
        .with_context(|| format!("could not open the NPU install lock {}", lock_path.display()))?;
    lock.lock_shared().with_context(|| format!("could not lock {}", lock_path.display()))?;
    for _ in 0..PIN_ATTEMPTS {
        let dir = std::fs::canonicalize(link).with_context(|| missing(link))?;
        let lease_path = dir.join(LEASE);
        let lease = match File::open(&lease_path) {
            Ok(lease) => lease,
            Err(e) if e.kind() == ErrorKind::NotFound && !dir.exists() => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("could not open the version lease {} (rerun ./build-npu.sh)", lease_path.display())
                });
            }
        };
        lease.lock_shared().with_context(|| format!("could not lock {}", lease_path.display()))?;
        if lease.metadata().with_context(|| format!("could not stat {}", lease_path.display()))?.nlink() == 0 {
            continue; // deleted (with its directory) before the lease was taken
        }
        // Held for the life of the process, as the shim loaded from `dir` is never unloaded.
        std::mem::forget(lease);
        return Ok(dir);
    }
    bail!("the NPU install {} kept changing while it was opened", link.display())
}

fn c_path(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_encoded_bytes()).with_context(|| format!("{} contains a NUL byte", path.display()))
}

/// The shim's entry points.
struct Shim {
    open: OpenFn,
    backbone: BackboneFn,
    face: FaceFn,
    face_scales: ScalesFn,
    heads: HeadsFn,
    error: ErrorFn,
    close: CloseFn,
    /// `cvv_seg_*`; None for a shim from before segmentation (background unavailable).
    seg: Option<SegFns>,
    hands: Option<HandsFns>,
}

impl Shim {
    /// dlopens the shim at `path` and resolves its functions. XRT does not support unloading, so the library's
    /// destructor is suppressed as soon as it is loaded: it stays mapped for the life of the process even when a
    /// lookup fails.
    fn load(path: &Path) -> Result<Shim> {
        // SAFETY: the shim's initializers only set up its private XRT (loaded through its RPATH $ORIGIN/lib).
        let library = unsafe { Library::open(Some(path), RTLD_NOW | RTLD_LOCAL) }
            .with_context(|| format!("could not load {}", path.display()))?;
        let library = ManuallyDrop::new(library);
        // SAFETY: these are the shim's extern "C" functions with exactly these signatures (cv_video_npu.h).
        unsafe {
            Ok(Shim {
                open: *library.get::<OpenFn>(c"cvv_npu_open").context("the NPU shim lacks cvv_npu_open")?,
                backbone: *library.get::<BackboneFn>(c"cvv_backbone").context("the NPU shim lacks cvv_backbone")?,
                face: *library.get::<FaceFn>(c"cvv_face").context("the NPU shim lacks cvv_face")?,
                face_scales: *library
                    .get::<ScalesFn>(c"cvv_face_scales")
                    .context("the NPU shim lacks cvv_face_scales")?,
                heads: *library.get::<HeadsFn>(c"cvv_npu_heads").context("the NPU shim lacks cvv_npu_heads")?,
                error: *library.get::<ErrorFn>(c"cvv_npu_error").context("the NPU shim lacks cvv_npu_error")?,
                close: *library.get::<CloseFn>(c"cvv_npu_close").context("the NPU shim lacks cvv_npu_close")?,
                seg: SegFns::resolve(&library),
                hands: HandsFns::resolve(&library),
            })
        }
    }
}

/// A new handle from a `cvv_*_open` entry point on the design in `dir` (the shim verifies the artifact hash); `what`
/// names the open in the error.
pub(crate) fn open_handle(open: OpenFn, dir: &CStr, shown: &Path, what: &str) -> Result<NonNull<c_void>> {
    let mut error = [0 as c_char; ERROR_LEN];
    // SAFETY: dir and error outlive the call, and error's length is passed.
    let handle = unsafe { open(dir.as_ptr(), error.as_mut_ptr(), ERROR_LEN) };
    NonNull::new(handle).ok_or_else(|| {
        error[ERROR_LEN - 1] = 0;
        // SAFETY: NUL-terminated within the buffer (the last byte forced to NUL above).
        let reason = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow!("{what} failed ({}): {reason}", shown.display())
    })
}

/// One hardware context on the NPU with the resident design loaded, from one pinned version directory.
pub struct Npu {
    shim: Shim,
    dir: PathBuf,
    dir_c: CString,
    /// None after a failed [`Npu::reopen`].
    handle: Option<NonNull<c_void>>,
    failed: bool,
    svdlut_heads: Box<[u8]>,
    heads: Box<[i16; FACE_HEADS_LEN]>,
    scales: [[f32; 6]; 3],
}

// SAFETY: the shim handle has no thread affinity; `&mut self` serializes every call on it.
unsafe impl Send for Npu {}

impl Npu {
    /// Opens the user's install, else the package's (see the module docs). The user's: takes the install lock
    /// (shared), resolves `~/.local/lib/clearvideo/npu` once to its canonical version directory, takes that version's
    /// shared lease for the process lifetime and releases the install lock. Then dlopens the shim from that directory
    /// and opens a hardware context (the shim verifies the artifact hash).
    pub fn open() -> Result<Npu> {
        let dir = match located()? {
            Source::User(link) => pin(&link)?,
            Source::Packaged(dir) => dir,
        };
        let shim = Shim::load(&dir.join(LIBRARY))?;
        let dir_c = c_path(&dir)?;
        let handle = open_handle(shim.open, &dir_c, &dir, "NPU open")?;
        // SAFETY: cvv_face_scales returns 18 floats in static storage of the never-unloaded shim.
        let flat = unsafe { std::slice::from_raw_parts((shim.face_scales)(), 18) };
        let scales = std::array::from_fn(|k| std::array::from_fn(|c| flat[6 * k + c]));
        let mut len = 0;
        // SAFETY: the handle is live; the shim returns its heads buffer, `len` bytes valid until the handle closes,
        // copied here before anything else can close it.
        let svdlut_heads = unsafe { std::slice::from_raw_parts((shim.heads)(handle.as_ptr(), &mut len), len) }.into();
        let heads = vec![0; FACE_HEADS_LEN].into_boxed_slice().try_into().expect("FACE_HEADS_LEN values");
        Ok(Npu { shim, dir, dir_c, handle: Some(handle), failed: false, svdlut_heads, heads, scales })
    }

    /// A fresh hardware context through the already-loaded shim and the same pinned directory, after an error
    /// spent the old one. Never re-resolves the symlink, never dlopens again, so a newer install is ignored.
    /// The old handle is closed first; if the open fails, every dispatch fails until a reopen succeeds.
    pub fn reopen(&mut self) -> Result<()> {
        if let Some(handle) = self.handle.take() {
            // SAFETY: the handle came from cvv_npu_open and is closed exactly once (taken out above).
            unsafe { (self.shim.close)(handle.as_ptr()) }
        }
        self.handle = Some(open_handle(self.shim.open, &self.dir_c, &self.dir, "NPU open")?);
        self.failed = false;
        Ok(())
    }

    /// The canonical directory this NPU was opened from (a user's version holds its lease).
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The `svdlut_heads.bin` bytes the shim hashed at open (exactly what the integrity check covered), for
    /// [`crate::Svdlut::from_bytes`]. Copied at [`Npu::open`]; unchanged by [`Npu::reopen`].
    pub fn heads(&self) -> &[u8] {
        &self.svdlut_heads
    }

    /// The segmentation entry points of this shim on the pinned directory, for [`crate::Seg::open`] (on any thread),
    /// if the build has segmentation: the shim exports `cvv_seg_*` and the directory holds the segmentation design
    /// files ([`SEG_FILES`]). Decided from the loaded shim and the files alone (no hardware context); the error is
    /// the reason it has not, for the whole run (background blur and replacement are unavailable).
    pub fn seg_lib(&self) -> Result<SegLib> {
        let fns = self.shim.seg.ok_or_else(|| anyhow!("the NPU shim has no segmentation (rerun ./build-npu.sh)"))?;
        if let Some(missing) = SEG_FILES.iter().find(|f| !self.dir.join(f).is_file()) {
            bail!("the NPU build has no {missing} (rerun ./build-npu.sh)");
        }
        Ok(SegLib::new(fns, &self.dir, &self.dir_c))
    }

    /// Hand inference entry points on this pinned build, or the reason reactions are unavailable.
    pub fn hands_lib(&self) -> Result<HandsLib> {
        let fns = self.shim.hands.ok_or_else(|| anyhow!("the NPU shim has no hand design (rerun ./build-npu.sh)"))?;
        if let Some(missing) = HANDS_FILES.iter().find(|f| !self.dir.join(f).is_file()) {
            bail!("the NPU build has no {missing} (rerun ./build-npu.sh)");
        }
        Ok(HandsLib::new(fns, &self.dir, &self.dir_c))
    }

    /// ResNet-18 backbone of SVDLUT PPR10K-a on a 224×224 RGB u8 HWC image: the 512 features.
    /// After an error the handle is spent: every later call fails until [`Npu::reopen`].
    pub fn backbone(&mut self, rgb224: &[u8]) -> Result<[f32; FEATURES]> {
        assert_eq!(rgb224.len(), RGB224_LEN, "rgb224 must be 224*224*3 bytes");
        let handle = self.live()?;
        let mut feat = [0.0f32; FEATURES];
        // SAFETY: the handle is live; the shim reads RGB224_LEN bytes and writes FEATURES floats.
        let status = unsafe { (self.shim.backbone)(handle, rgb224.as_ptr(), feat.as_mut_ptr()) };
        self.check(handle, "cvv_backbone", status)?;
        Ok(feat)
    }

    /// YuNet on the 640×360 stretched gray (`PreOut::face_luma`, [`FACE_LUMA_LEN`] bytes): the faces in it, up to
    /// [`MAX_FACES`], best score first, empty when no cell scores ≥ 0.6. The decode is `camera_probe.decode_faces`
    /// on the integer heads: per cell score √(σ(cls)·σ(obj)) in f64 on the f32-scaled logits, the 64 best cells
    /// (score, then stride 8, 16, 32, then row-major cell), both corners of the box clamped to the 640×360 frame,
    /// ×3, truncated; a box without width or height is dropped; greedy NMS at IoU > 0.3 on the clamped boxes; faces
    /// narrower than 40 % of the widest survivor are dropped; the four best remain. No allocation.
    /// After an error the handle is spent, as for [`Npu::backbone`].
    pub fn face(&mut self, face_luma: &[u8]) -> Result<Faces> {
        assert_eq!(face_luma.len(), FACE_LUMA_LEN, "face_luma must be 640*360 bytes");
        let handle = self.live()?;
        // SAFETY: the handle is live; the shim reads FACE_LUMA_LEN bytes and writes FACE_HEADS_LEN int16s.
        let status = unsafe { (self.shim.face)(handle, face_luma.as_ptr(), self.heads.as_mut_ptr(), FACE_HEADS_LEN) };
        self.check(handle, "cvv_face", status)?;
        Ok(decode(&self.heads, &self.scales))
    }

    /// The raw int16 heads of the last successful [`Npu::face`] (layout at [`FACE_HEADS_LEN`]).
    pub fn face_heads(&self) -> &[i16; FACE_HEADS_LEN] {
        &self.heads
    }

    fn live(&self) -> Result<*mut c_void> {
        match self.handle {
            Some(handle) if !self.failed => Ok(handle.as_ptr()),
            Some(_) => bail!("the NPU handle is unusable after an earlier error; reopen it"),
            None => bail!("the NPU has no hardware context (the last reopen failed); reopen it"),
        }
    }

    fn check(&mut self, handle: *mut c_void, call: &str, status: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        self.failed = true;
        // SAFETY: the handle is live; the message is NUL-terminated and valid until the next call on it.
        let reason = unsafe { CStr::from_ptr((self.shim.error)(handle)) }.to_string_lossy();
        bail!("NPU dispatch failed ({call} returned {status}): {reason}")
    }
}

impl Drop for Npu {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            // SAFETY: the handle came from cvv_npu_open and is closed exactly once.
            unsafe { (self.shim.close)(handle.as_ptr()) }
        }
    }
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// One detected face: the 1080p box `[x, y, w, h]` and the cell's score.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Face {
    pub rect: [u32; 4],
    pub score: f32,
}

/// The faces of one detection, best score first: at most [`MAX_FACES`], in a fixed array (no allocation).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Faces {
    faces: [Face; MAX_FACES],
    len: usize,
}

impl Faces {
    pub fn as_slice(&self) -> &[Face] {
        &self.faces[..self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The best-scoring face.
    pub fn first(&self) -> Option<&Face> {
        self.as_slice().first()
    }

    fn push(&mut self, face: Face) {
        self.faces[self.len] = face;
        self.len += 1;
    }
}

/// A candidate cell: its score and where it is (stride index, row-major cell).
#[derive(Clone, Copy, Default)]
struct Candidate {
    score: f64,
    stride: usize,
    cell: usize,
}

/// A candidate's box: the 1080p rect and the clipped corners `[x0, y0, x1, y1]` in 640×360 pixels (the NMS's boxes).
#[derive(Clone, Copy, Default)]
struct Boxed {
    rect: [u32; 4],
    clip: [f64; 4],
    score: f64,
}

/// Whether two clipped boxes overlap with an IoU above [`NMS_IOU`].
fn overlap_above_limit(a: &[f64; 4], b: &[f64; 4]) -> bool {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    inter / union > NMS_IOU
}

/// A face narrower than 2/5 of the widest kept one is dropped (integer widths: exactly 2/5 stays).
fn too_narrow(width: u32, widest: u32) -> bool {
    5 * u64::from(width) < 2 * u64::from(widest)
}

/// Whether the face core of a box (the inner 60 %, `[fy + fh/5, fy + 4 fh/5) x [fx + fw/5, fx + 4 fw/5)` in integer
/// pixels, as `FaceStat` measures it) has no pixel: a box under 2 px wide or high. Nothing can be measured on it, and a
/// tracked face whose core is empty stops the frame loop.
fn core_is_empty(rect: &[u32; 4]) -> bool {
    rect[2] / 5 >= 4 * rect[2] / 5 || rect[3] / 5 >= 4 * rect[3] / 5
}

/// The box of `c` as `yunet_ref.decode` has it, with both corners clamped to the frame (so a box leaving it is cut,
/// not moved); None when its face core is empty (no width or height left, or one pixel of it).
fn cell_box(heads: &[i16; FACE_HEADS_LEN], scales: &[[f32; 6]; 3], c: &Candidate) -> Option<Boxed> {
    let k = c.stride;
    let (s, g) = (STRIDES[k] as f64, 640 / STRIDES[k]);
    let cell = &heads[HEAD_OFFSETS[k] + 8 * c.cell..][..8];
    let v = |i: usize| f64::from(f32::from(cell[i]) * scales[k][i]);
    let (cx, cy) = (((c.cell % g) as f64 + v(2)) * s, ((c.cell / g) as f64 + v(3)) * s);
    let (w, h) = (v(4).exp() * s, v(5).exp() * s);
    let (x0, x1) = ((cx - w / 2.0).clamp(0.0, FRAME.0), (cx + w / 2.0).clamp(0.0, FRAME.0));
    let (y0, y1) = ((cy - h / 2.0).clamp(0.0, FRAME.1), (cy + h / 2.0).clamp(0.0, FRAME.1));
    // Truncation as Python's int(); every operand is in [0, 1920] or [0, 1080] after the clamps.
    let px = |v: f64| (v * TO_1080P) as u32;
    let rect = [px(x0), px(y0), px(x1 - x0), px(y1 - y0)];
    (!core_is_empty(&rect)).then_some(Boxed { rect, clip: [x0, y0, x1, y1], score: c.score })
}

/// The faces of the heads (`camera_probe.decode_faces` on the integer heads): every cell scoring `threshold` or more
/// is a candidate (the score is `sqrt(σ(cls) σ(obj))` in f64 on the f32-scaled logits, as the oracle has it); the
/// [`SCRATCH`] best are kept, ordered by score, then stride 8, 16, 32, then row-major cell. Candidates whose box has an
/// empty face core ([`core_is_empty`], after clamping both corners to the frame) are dropped, a greedy NMS drops the
/// ones whose IoU with a better survivor is above [`NMS_IOU`], faces narrower than 2/5 of the widest survivor go, and
/// the [`MAX_FACES`] best remain. Fixed arrays only: no allocation.
fn decode_at(heads: &[i16; FACE_HEADS_LEN], scales: &[[f32; 6]; 3], threshold: f64) -> Faces {
    let mut cands = [Candidate::default(); SCRATCH];
    let mut n = 0;
    for k in 0..3 {
        let g = 640 / STRIDES[k];
        for (cell, v) in heads[HEAD_OFFSETS[k]..][..g * g * 8].as_chunks::<8>().0.iter().enumerate() {
            let v = |c: usize| f64::from(f32::from(v[c]) * scales[k][c]);
            let score = (sigmoid(v(0)) * sigmoid(v(1))).sqrt();
            // Not above the worst of a full scratch: later in the order than everything in it, so out.
            if score < threshold || (n == SCRATCH && score <= cands[SCRATCH - 1].score) {
                continue;
            }
            let mut at = n.min(SCRATCH - 1);
            n = (n + 1).min(SCRATCH);
            while at > 0 && cands[at - 1].score < score {
                cands[at] = cands[at - 1];
                at -= 1;
            }
            cands[at] = Candidate { score, stride: k, cell };
        }
    }
    let mut kept = [Boxed::default(); SCRATCH];
    let mut nk = 0;
    for c in &cands[..n] {
        let Some(b) = cell_box(heads, scales, c) else { continue };
        if !kept[..nk].iter().any(|k| overlap_above_limit(&k.clip, &b.clip)) {
            kept[nk] = b;
            nk += 1;
        }
    }
    let widest = kept[..nk].iter().map(|b| b.rect[2]).max().unwrap_or(0);
    let mut faces = Faces::default();
    for b in kept[..nk].iter().filter(|b| !too_narrow(b.rect[2], widest)).take(MAX_FACES) {
        faces.push(Face { rect: b.rect, score: b.score as f32 });
    }
    faces
}

fn decode(heads: &[i16; FACE_HEADS_LEN], scales: &[[f32; 6]; 3]) -> Faces {
    decode_at(heads, scales, FACE_THRESHOLD)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::TryLockError;

    fn mapped(path: &Path) -> bool {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines().any(|line| line.ends_with(path.to_str().unwrap()))
    }

    /// A library without the `cvv_*` symbols fails to load as a shim and stays mapped (never dlclosed).
    #[test]
    fn failed_lookup_keeps_library_loaded() {
        let candidates = ["libz.so.1", "libbz2.so.1", "liblzma.so.5", "libzstd.so.1"];
        let dirs = ["/usr/lib", "/usr/lib64", "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu"];
        let Some(path) = candidates
            .iter()
            .flat_map(|lib| dirs.iter().map(move |dir| Path::new(dir).join(lib)))
            .filter_map(|path| std::fs::canonicalize(path).ok())
            .find(|path| !mapped(path))
        else {
            eprintln!("SKIP: no unmapped system library to dlopen");
            return;
        };
        let err = Shim::load(&path).err().expect("a library without cvv_* symbols must not load as the shim");
        assert!(format!("{err:#}").contains("lacks cvv_npu_open"), "{err:#}");
        assert!(mapped(&path), "{} was unloaded after the failed lookup", path.display());
    }

    /// A scratch install: `<tmp>/npu-a`, `<tmp>/npu-b` (each with a lease file unless `lease` is false) and the
    /// symlink `<tmp>/npu -> npu-a`.
    fn scratch_install(test: &str, lease: bool) -> PathBuf {
        let root = std::env::temp_dir().join(format!("cv-npu-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for version in ["npu-a", "npu-b"] {
            std::fs::create_dir_all(root.join(version)).unwrap();
            if lease {
                File::create(root.join(version).join(LEASE)).unwrap();
            }
        }
        std::os::unix::fs::symlink("npu-a", root.join("npu")).unwrap();
        root.canonicalize().unwrap()
    }

    /// Whether `build-npu.sh --gc` could take `path`'s lock exclusively (`flock -xn`).
    fn exclusive(path: &Path) -> bool {
        match File::open(path).unwrap().try_lock() {
            Ok(()) => true,
            Err(TryLockError::WouldBlock) => false,
            Err(TryLockError::Error(e)) => panic!("{}: {e}", path.display()),
        }
    }

    /// The pinned version's lease stays held after `pin` returns (so the garbage collection cannot take it), and the
    /// install lock is released.
    #[test]
    fn pin_holds_the_lease_and_releases_the_install_lock() {
        let root = scratch_install("lease", true);
        assert_eq!(pin(&root.join("npu")).unwrap(), root.join("npu-a"));
        assert!(!exclusive(&root.join("npu-a").join(LEASE)), "the pinned version's lease must stay held");
        assert!(exclusive(&root.join("npu-b").join(LEASE)), "only the pinned version is leased");
        assert!(exclusive(&root.join(".npu.lock")), "the install lock must be released after the pin");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `pin` resolves the symlink only under the install lock: an activation holding it exclusively finishes first,
    /// and the pin then gets the new version.
    #[test]
    fn pin_waits_for_an_activation_holding_the_install_lock() {
        let root = scratch_install("activate", true);
        let lock = OpenOptions::new().append(true).create(true).open(root.join(".npu.lock")).unwrap();
        lock.lock().unwrap();
        let link = root.join("npu");
        let pinning = std::thread::spawn(move || pin(&link));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!pinning.is_finished(), "pin must wait for the install lock");
        std::os::unix::fs::symlink("npu-b", root.join("npu.link")).unwrap();
        std::fs::rename(root.join("npu.link"), root.join("npu")).unwrap();
        lock.unlock().unwrap();
        assert_eq!(pinning.join().unwrap().unwrap(), root.join("npu-b"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A version directory without a lease file (an older build) is refused, not used unleased.
    #[test]
    fn pin_refuses_a_version_without_a_lease() {
        let root = scratch_install("nolease", false);
        let err = pin(&root.join("npu")).unwrap_err();
        assert!(format!("{err:#}").contains("rerun ./build-npu.sh"), "{err:#}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The user's install overrides the package's whenever its symlink exists, and the package's directory counts only
    /// while it holds the shim.
    #[test]
    fn the_users_install_overrides_the_packages() {
        let root = scratch_install("source", true);
        let packaged = root.join("packaged");
        std::fs::create_dir_all(&packaged).unwrap();
        let (link, none) = (root.join("npu"), root.join("none"));
        assert_eq!(source(none.clone(), &packaged), Source::User(none.clone()), "a package without the shim");
        File::create(packaged.join(LIBRARY)).unwrap();
        assert_eq!(source(link.clone(), &packaged), Source::User(link));
        assert_eq!(source(none, &packaged), Source::Packaged(packaged));
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn set(heads: &mut [i16; FACE_HEADS_LEN], k: usize, r: usize, c: usize, v: [i16; 6]) {
        let at = HEAD_OFFSETS[k] + 8 * (r * (640 / STRIDES[k]) + c);
        heads[at..at + 6].copy_from_slice(&v);
    }

    /// Scores σ(logit) for the first two channels, box offsets and log sizes in quarters.
    const SCALES: [[f32; 6]; 3] = [[1.0, 1.0, 0.25, 0.25, 0.25, 0.25]; 3];

    fn zero_heads() -> Box<[i16; FACE_HEADS_LEN]> {
        Box::new([0i16; FACE_HEADS_LEN]) // σ(0) = 0.5 everywhere: no candidate
    }

    fn rects(f: &Faces) -> Vec<[u32; 4]> {
        f.as_slice().iter().map(|f| f.rect).collect()
    }

    /// Ties between strides go to the earlier one, a box leaving the frame is clipped, and a score below 0.6 is
    /// no face (the decode's edge cases; its agreement with `yunet_ref.decode` is checked on hardware).
    #[test]
    fn decode_ties_clip_and_threshold() {
        let mut heads = zero_heads();
        // stride 8, cell (r 2, c 0): logits 3, 3; centre (0 + 0.5, 2 + 0.5) * 8 = (4, 20); size e^1 * 8 = 21.7
        set(&mut heads, 0, 2, 0, [3, 3, 2, 2, 4, 4]);
        // stride 16, an equal score: the earlier stride is first
        set(&mut heads, 1, 5, 5, [3, 3, 0, 0, 0, 0]);
        let faces = decode(&heads, &SCALES);
        let sig = 1.0 / (1.0 + (-3.0f64).exp());
        assert!((f64::from(faces.first().unwrap().score) - sig).abs() < 1e-6, "{faces:?} vs {sig}");
        let half = 1f64.exp() * 8.0 / 2.0;
        let (y0, y1) = (20.0 - half, 20.0 + half);
        let want = [0, (y0 * 3.0) as u32, ((4.0 + half) * 3.0) as u32, ((y1 - y0) * 3.0) as u32];
        assert_eq!(rects(&faces), [want, [216, 216, 48, 48]], "x0 clipped at 0; stride 8 before 16 at equal scores");
        // a strictly better stride-32 cell comes first: centre (0, 0), size 32, clipped to [0, 16)
        set(&mut heads, 2, 0, 0, [4, 4, 0, 0, 0, 0]);
        assert_eq!(rects(&decode(&heads, &SCALES)), [[0, 0, 48, 48], want, [216, 216, 48, 48]]);
        // below 0.6: no face
        assert!(decode(&zero_heads(), &SCALES).is_empty());
    }

    /// A cell scoring exactly the threshold is a candidate (`>=`), one an ulp below is not.
    #[test]
    fn decode_threshold_is_inclusive() {
        let mut heads = zero_heads();
        set(&mut heads, 0, 20, 20, [1, 1, 0, 0, 4, 4]);
        let score = (sigmoid(1.0) * sigmoid(1.0)).sqrt();
        assert_eq!(decode_at(&heads, &SCALES, score).len(), 1);
        assert_eq!(decode_at(&heads, &SCALES, f64::from_bits(score.to_bits() + 1)).len(), 0);
    }

    /// A box wholly below the 640×360 frame (stride 8, row 50, column 1, zero regressions: centre (8, 400), size 8)
    /// clamps to an empty box, which is no face, even where it scores best: the next candidate is the face.
    #[test]
    fn decode_empty_boxes_are_dropped() {
        let scales = [[1.0; 6]; 3];
        let mut heads = zero_heads();
        set(&mut heads, 0, 50, 1, [4, 4, 0, 0, 0, 0]);
        assert!(decode(&heads, &scales).is_empty());
        // the same anchor one cell inside the frame (row 44: centre y 352, box [348, 356]), with a lower score
        set(&mut heads, 0, 44, 1, [3, 3, 0, 0, 0, 0]);
        assert_eq!(rects(&decode(&heads, &scales)), [[12, 1044, 24, 24]]);
    }

    /// A box the frame clips to one pixel of height (stride 8, row 45: centre y 360, height 0.76 px, so [1078, 1079)
    /// in 1080p) has an empty face core: measuring it would fail the frame once a tracker made it a face. It is no
    /// face, even where it outscores the real one, and what is left is the face.
    #[test]
    fn decode_boxes_with_an_empty_core_are_dropped() {
        let mut heads = zero_heads();
        set(&mut heads, 0, 20, 40, [4, 4, 0, 0, 4, 4]);
        set(&mut heads, 0, 45, 10, [5, 5, 0, 0, 4, -9]);
        let clipped = cell_box(&heads, &SCALES, &Candidate { score: 1.0, stride: 0, cell: 45 * 80 + 10 });
        assert!(clipped.is_none(), "a 65 x 1 px box has no core");
        let faces = decode(&heads, &SCALES);
        assert_eq!(faces.len(), 1);
        assert!(faces.as_slice().iter().all(|f| !core_is_empty(&f.rect)), "{faces:?}");
        assert!(
            core_is_empty(&[1200, 1078, 200, 1]) && core_is_empty(&[0, 0, 1, 300]) && !core_is_empty(&[0, 0, 2, 2])
        );
    }

    /// The NMS keeps the better of two boxes with IoU > 0.3 (one cell apart: 0.46), whichever it is, and a box that
    /// only overlaps a dropped one stays (two cells apart: 0.15).
    #[test]
    fn decode_nms_keeps_the_better_of_overlapping_boxes() {
        let x = |c: usize| ((c as f64 * 8.0 - 1f64.exp() * 4.0).max(0.0) * 3.0) as u32;
        let xs = |f: &Faces| f.as_slice().iter().map(|f| f.rect[0]).collect::<Vec<_>>();
        let mut heads = zero_heads();
        set(&mut heads, 0, 20, 10, [4, 4, 0, 0, 4, 4]);
        set(&mut heads, 0, 20, 11, [3, 3, 0, 0, 4, 4]);
        set(&mut heads, 0, 20, 12, [2, 2, 0, 0, 4, 4]);
        let faces = decode(&heads, &SCALES);
        assert_eq!(xs(&faces), [x(10), x(12)]);
        assert!(faces.as_slice()[0].score > faces.as_slice()[1].score);
        // the middle one the best: it drops both neighbours
        set(&mut heads, 0, 20, 11, [5, 5, 0, 0, 4, 4]);
        assert_eq!(xs(&decode(&heads, &SCALES)), [x(11)]);
    }

    #[test]
    fn the_width_rule_keeps_exactly_two_fifths() {
        assert!(
            !too_narrow(40, 100) && too_narrow(39, 100) && !too_narrow(2, 5) && too_narrow(1, 5) && !too_narrow(0, 0)
        );
        // A stride-32 face of 96 px and a stride-8 one whose log size sweeps across 0.4 of it: kept iff the rule holds.
        let scales = [[1.0, 1.0, 0.25, 0.01, 0.01, 0.25]; 3];
        let width = |heads: &[i16; FACE_HEADS_LEN], k: usize, r: usize, c: usize| {
            let cand = Candidate { score: 1.0, stride: k, cell: r * (640 / STRIDES[k]) + c };
            cell_box(heads, &scales, &cand).unwrap().rect[2]
        };
        let (mut kept, mut dropped) = (0, 0);
        for log_w in 40..52 {
            let mut heads = zero_heads();
            set(&mut heads, 2, 5, 10, [4, 4, 0, 0, 0, 4]);
            set(&mut heads, 0, 40, 5, [3, 3, 0, 0, log_w, 4]);
            let (wide, narrow) = (width(&heads, 2, 5, 10), width(&heads, 0, 40, 5));
            let faces = decode(&heads, &scales);
            assert_eq!(wide, 96);
            assert_eq!(faces.len() == 2, !too_narrow(narrow, wide), "{narrow} px of {wide}: {faces:?}");
            assert_eq!(faces.len() == 2, 5 * narrow >= 2 * wide);
            (kept, dropped) = (kept + (faces.len() == 2) as u32, dropped + (faces.len() == 1) as u32);
        }
        assert!(kept > 0 && dropped > 0, "the sweep must cross the boundary: {kept} kept, {dropped} dropped");
    }

    /// Five separate faces: the four best scores, best first.
    #[test]
    fn decode_returns_the_four_best_of_five() {
        let mut heads = zero_heads();
        for (i, logit) in [3, 6, 4, 2, 5].into_iter().enumerate() {
            set(&mut heads, 0, 20, 8 + 8 * i, [logit, logit, 0, 0, 4, 4]);
        }
        let faces = decode(&heads, &SCALES);
        let x: Vec<u32> = faces.as_slice().iter().map(|f| f.rect[0]).collect();
        let at = |c: usize| ((c as f64 * 8.0 - 1f64.exp() * 4.0) * 3.0) as u32;
        assert_eq!(x, [at(16), at(40), at(24), at(8)], "logits 6, 5, 4, 3; the 2 is out");
        assert!(faces.as_slice().windows(2).all(|w| w[0].score > w[1].score));
    }

    /// Only the 64 best candidates reach the NMS: 64 cells around one big face outscore a second face, which the
    /// scratch drops; one that outscores the 64th is kept.
    #[test]
    fn decode_scratch_holds_the_64_best_candidates() {
        let scales = [[0.001, 0.001, 0.25, 0.25, 0.25, 0.25]; 3];
        let heads_with = |far: i16| {
            let mut heads = zero_heads();
            // a 13 x 13 neighbourhood of 160 px faces (log size 3): every cell overlaps the centre one by > 0.3
            let cells = (-6i32..=6).flat_map(|dr| (-6i32..=6).map(move |dc| (dr, dc)));
            for (i, (dr, dc)) in cells.take(64).enumerate() {
                let logit = 4000 - 10 * i as i16;
                set(&mut heads, 0, (20 + dr) as usize, (40 + dc) as usize, [logit, logit, 0, 0, 12, 12]);
            }
            // the best of them, the centre cell, is not the first in the loop: make it the top score
            set(&mut heads, 0, 20, 40, [4500, 4500, 0, 0, 12, 12]);
            set(&mut heads, 0, 5, 5, [far, far, 0, 0, 12, 12]);
            heads
        };
        // the 64th of the neighbourhood scores 4000 - 630: the far face at 3000 is below it
        assert_eq!(decode(&heads_with(3000), &scales).len(), 1, "the scratch left the far face out");
        assert_eq!(decode(&heads_with(3900), &scales).len(), 2, "a face above the 64th is a candidate");
    }
}
