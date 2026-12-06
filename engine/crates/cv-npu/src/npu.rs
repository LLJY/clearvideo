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

use crate::svdlut::FEATURES;

const LIBRARY: &str = "libcv_video_npu.so";
/// The lease file in a version directory (written by `build-npu.sh`).
const LEASE: &str = ".lease";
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
const FRAME: (f64, f64) = (640.0, 360.0);
const TO_1080P: f64 = 3.0;

type OpenFn = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> *mut c_void;
type BackboneFn = unsafe extern "C" fn(*mut c_void, *const u8, *mut f32) -> c_int;
type FaceFn = unsafe extern "C" fn(*mut c_void, *const u8, *mut i16, usize) -> c_int;
type ScalesFn = unsafe extern "C" fn() -> *const f32;
type HeadsFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> *const u8;
type ErrorFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type CloseFn = unsafe extern "C" fn(*mut c_void);

/// The install symlink, `~/.local/lib/clearvideo/npu`.
fn install_link() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").ok_or_else(|| anyhow!("HOME is not set"))?;
    Ok(PathBuf::from(home).join(".local/lib/clearvideo/npu"))
}

/// The version directory `~/.local/lib/clearvideo/npu` resolves to right now (canonical), if it holds the shim.
/// For tools and tests: it takes no lease, so the version may change or go any time; [`Npu::open`] pins one.
pub fn install_dir() -> Result<PathBuf> {
    std::fs::canonicalize(install_link()?).ok().filter(|dir| dir.join(LIBRARY).is_file()).ok_or_else(|| {
        anyhow!("the ClearVideo NPU build is not installed in ~/.local/lib/clearvideo/npu (run ./build-npu.sh)")
    })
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
        let dir = std::fs::canonicalize(link).with_context(|| {
            format!("the ClearVideo NPU build is not installed in {} (run ./build-npu.sh)", link.display())
        })?;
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
            })
        }
    }

    /// A new handle on the design in `dir` (the shim verifies the artifact hash).
    fn open_handle(&self, dir: &CStr, shown: &Path) -> Result<NonNull<c_void>> {
        let mut error = [0 as c_char; ERROR_LEN];
        // SAFETY: dir and error outlive the call, and error's length is passed.
        let handle = unsafe { (self.open)(dir.as_ptr(), error.as_mut_ptr(), ERROR_LEN) };
        NonNull::new(handle).ok_or_else(|| {
            error[ERROR_LEN - 1] = 0;
            // SAFETY: NUL-terminated within the buffer (the last byte forced to NUL above).
            let reason = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            anyhow!("NPU open failed ({}): {reason}", shown.display())
        })
    }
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
    /// Takes the install lock (shared), resolves `~/.local/lib/clearvideo/npu` once to its canonical version
    /// directory, takes that version's shared lease for the process lifetime, releases the install lock, then
    /// dlopens the shim from that directory and opens a hardware context (the shim verifies the artifact hash).
    pub fn open() -> Result<Npu> {
        let dir = pin(&install_link()?)?;
        let shim = Shim::load(&dir.join(LIBRARY))?;
        let dir_c = c_path(&dir)?;
        let handle = shim.open_handle(&dir_c, &dir)?;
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
        self.handle = Some(self.shim.open_handle(&self.dir_c, &self.dir)?);
        self.failed = false;
        Ok(())
    }

    /// The canonical version directory this NPU was opened from and holds the lease of.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The `svdlut_heads.bin` bytes the shim hashed at open (exactly what the integrity check covered), for
    /// [`crate::Svdlut::from_bytes`]. Copied at [`Npu::open`]; unchanged by [`Npu::reopen`].
    pub fn heads(&self) -> &[u8] {
        &self.svdlut_heads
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

    /// YuNet on the 640×360 stretched gray (`PreOut::face_luma`, [`FACE_LUMA_LEN`] bytes): the best face's 1080p
    /// box `[x, y, w, h]` and its score, or None when no cell scores ≥ 0.6 or the box is empty. The decode is
    /// `npu/yunet_ref.py`'s (`camera_probe.detect_face`): score √(σ(cls)·σ(obj)), the first maximum per stride, a
    /// later stride only if strictly better; both corners of the box clamped to the 640×360 frame, ×3, truncated;
    /// a box without width or height is no face. No allocation.
    /// After an error the handle is spent, as for [`Npu::backbone`].
    pub fn face(&mut self, face_luma: &[u8]) -> Result<Option<([u32; 4], f32)>> {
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

/// `yunet_ref.decode` on the heads: the best face's 1080p box and score, None below the threshold. Unlike
/// `yunet_ref`, which bounds each corner on one side only, both corners are clamped to the frame, and an empty box
/// is no face.
fn decode(heads: &[i16; FACE_HEADS_LEN], scales: &[[f32; 6]; 3]) -> Option<([u32; 4], f32)> {
    // (score, stride index, cell), the cell's values in float32 as the oracle scales them, then in f64
    let mut best: Option<(f64, usize, usize)> = None;
    for k in 0..3 {
        let g = 640 / STRIDES[k];
        let (mut top, mut at) = (f64::NEG_INFINITY, 0);
        for (i, cell) in heads[HEAD_OFFSETS[k]..][..g * g * 8].as_chunks::<8>().0.iter().enumerate() {
            let v = |c: usize| f64::from(f32::from(cell[c]) * scales[k][c]);
            let score = (sigmoid(v(0)) * sigmoid(v(1))).sqrt();
            if score > top {
                (top, at) = (score, i);
            }
        }
        if top > best.map_or(0.0, |b| b.0) {
            best = Some((top, k, at));
        }
    }
    let (score, k, at) = best?;
    if score < FACE_THRESHOLD {
        return None;
    }
    let (s, g) = (STRIDES[k] as f64, 640 / STRIDES[k]);
    let cell = &heads[HEAD_OFFSETS[k] + 8 * at..][..8];
    let v = |c: usize| f64::from(f32::from(cell[c]) * scales[k][c]);
    let (cx, cy) = (((at % g) as f64 + v(2)) * s, ((at / g) as f64 + v(3)) * s);
    let (w, h) = (v(4).exp() * s, v(5).exp() * s);
    let (x0, x1) = ((cx - w / 2.0).clamp(0.0, FRAME.0), (cx + w / 2.0).clamp(0.0, FRAME.0));
    let (y0, y1) = ((cy - h / 2.0).clamp(0.0, FRAME.1), (cy + h / 2.0).clamp(0.0, FRAME.1));
    // Truncation as Python's int(); every operand is in [0, 1920] or [0, 1080] after the clamps.
    let px = |v: f64| (v * TO_1080P) as u32;
    let b = [px(x0), px(y0), px(x1 - x0), px(y1 - y0)];
    (b[2] > 0 && b[3] > 0).then_some((b, score as f32))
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

    fn set(heads: &mut [i16; FACE_HEADS_LEN], k: usize, r: usize, c: usize, v: [i16; 6]) {
        let at = HEAD_OFFSETS[k] + 8 * (r * (640 / STRIDES[k]) + c);
        heads[at..at + 6].copy_from_slice(&v);
    }

    /// Ties between strides go to the earlier one, a box leaving the frame is clipped, and a score below 0.6 is
    /// no face (the decode's edge cases; its agreement with `yunet_ref.decode` is checked on hardware).
    #[test]
    fn decode_ties_clip_and_threshold() {
        let scales = [[1.0, 1.0, 0.25, 0.25, 0.25, 0.25]; 3];
        let mut heads = Box::new([0i16; FACE_HEADS_LEN]);
        // stride 8, cell (r 2, c 0): logits 3, 3; centre (0 + 0.5, 2 + 0.5) * 8 = (4, 20); size e^1 * 8 = 21.7
        set(&mut heads, 0, 2, 0, [3, 3, 2, 2, 4, 4]);
        // stride 16, an equal score: the earlier stride stays
        set(&mut heads, 1, 5, 5, [3, 3, 0, 0, 0, 0]);
        let (b, score) = decode(&heads, &scales).unwrap();
        let sig = 1.0 / (1.0 + (-3.0f64).exp());
        assert!((f64::from(score) - sig).abs() < 1e-6, "{score} vs {sig}");
        let half = 1f64.exp() * 8.0 / 2.0;
        let (y0, y1) = (20.0 - half, 20.0 + half);
        let want = [0, (y0 * 3.0) as u32, ((4.0 + half) * 3.0) as u32, ((y1 - y0) * 3.0) as u32];
        assert_eq!(b, want, "x0 clipped at 0");
        // a strictly better stride-32 cell wins: centre (0, 0), size 32, clipped to [0, 16)
        set(&mut heads, 2, 0, 0, [4, 4, 0, 0, 0, 0]);
        assert_eq!(decode(&heads, &scales).unwrap().0, [0, 0, 48, 48]);
        // below 0.6: no face
        let low = Box::new([0i16; FACE_HEADS_LEN]); // σ(0) = 0.5 everywhere
        assert_eq!(decode(&low, &scales), None);
    }

    /// A box wholly below the 640×360 frame (stride 8, row 50, column 1, zero regressions: centre (8, 400), size 8)
    /// clamps to an empty box, which is no face; bounding each corner on one side only gave `[12, 1188, 24, 0]`.
    #[test]
    fn decode_box_outside_the_frame_is_no_face() {
        let scales = [[1.0; 6]; 3];
        let mut heads = Box::new([0i16; FACE_HEADS_LEN]);
        set(&mut heads, 0, 50, 1, [3, 3, 0, 0, 0, 0]);
        assert_eq!(decode(&heads, &scales), None);
        // the same anchor one cell inside the frame (row 44: centre y 352, box [348, 356]) is a face
        set(&mut heads, 0, 44, 1, [4, 4, 0, 0, 0, 0]);
        assert_eq!(decode(&heads, &scales).unwrap().0, [12, 1044, 24, 24]);
    }
}
