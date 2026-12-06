//! V4L2 MJPEG capture for the Framework webcam: 1920x1080@30, mmap streaming, the `tuned_flat` control set, the UVC
//! region-of-interest controls, and restoration of every control the camera changed.
//!
//! Controls are restored on `Drop` and on SIGINT/SIGTERM (see [`install_signal_handlers`]). The camera is a
//! process-wide singleton: the restore state lives in statics so the signal handler can reach it.

mod restore;
mod v4l2;

pub use restore::{install_signal_handlers, shutdown_requested};

use std::ffi::CString;
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::{Duration, Instant};
use v4l2::Rect;

pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;
pub const FPS: u32 = 30;
const BUFFERS: u32 = 4;
/// A wait for a frame lasts at most this long, so `next_frame_epoch` asks its `keep_going` at least this often while
/// the camera delivers nothing.
const POLL_SLICE_MS: i32 = 200;
/// The reopen backoff sleeps in slices this long, checking for a signal and asking `keep_going` between them.
const RECOVER_SLICE: Duration = Duration::from_millis(50);
/// A connected camera that delivers no good frame (nothing, or only error-flagged or empty buffers) for this long
/// counts as lost: it is closed and reopened as after ENODEV.
#[cfg(not(test))]
const NO_GOOD_FRAME: Duration = Duration::from_secs(5);
#[cfg(test)]
const NO_GOOD_FRAME: Duration = Duration::from_millis(100);
/// UVC `region_of_interest_auto_ctrls` bit 0: auto exposure follows the ROI rect.
const ROI_AUTO_EXPOSURE: u32 = 1;

static OPEN: AtomicBool = AtomicBool::new(false);

pub struct Frame<'a> {
    pub jpeg: &'a [u8],
    pub sequence: u32,
    /// CLOCK_MONOTONIC, nanoseconds (the driver's timestamp flag is checked).
    pub ts_ns: u64,
}

struct Map {
    ptr: *mut u8,
    len: usize,
}

/// One open, streaming device. Dropping it stops streaming and unmaps the buffers.
struct Stream {
    fd: RawFd,
    maps: Vec<Map>,
    streaming: bool,
}

// SAFETY: the mappings are owned by the stream and only touched through `&mut`/`&` borrows of it.
unsafe impl Send for Stream {}

impl Stream {
    fn open(dev: &Path) -> io::Result<Stream> {
        let path = CString::new(dev.as_os_str().as_bytes()).map_err(|_| io::ErrorKind::InvalidInput)?;
        // SAFETY: valid NUL-terminated path.
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut s = Stream { fd, maps: Vec::new(), streaming: false };
        s.configure()?;
        Ok(s)
    }

    fn configure(&mut self) -> io::Result<()> {
        let fd = self.fd;
        // SAFETY: plain integers and byte arrays.
        let mut cap: v4l2::Capability = unsafe { std::mem::zeroed() };
        v4l2::ioctl(fd, v4l2::VIDIOC_QUERYCAP, &mut cap)?;
        let caps = if cap.capabilities & v4l2::CAP_DEVICE_CAPS != 0 { cap.device_caps } else { cap.capabilities };
        if caps & v4l2::CAP_VIDEO_CAPTURE == 0 || caps & v4l2::CAP_STREAMING == 0 {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "not a V4L2 streaming capture device"));
        }

        let mut fmt = v4l2::Format::capture(v4l2::PixFormat {
            width: WIDTH,
            height: HEIGHT,
            pixelformat: v4l2::PIX_FMT_MJPEG,
            field: v4l2::FIELD_NONE,
            ..Default::default()
        });
        v4l2::ioctl(fd, v4l2::VIDIOC_S_FMT, &mut fmt)?;
        let p = fmt.pix;
        if (p.width, p.height, p.pixelformat) != (WIDTH, HEIGHT, v4l2::PIX_FMT_MJPEG) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "camera gave {}x{} fourcc {:#x} instead of MJPEG {WIDTH}x{HEIGHT}",
                    p.width, p.height, p.pixelformat
                ),
            ));
        }

        let mut parm = v4l2::StreamParm::capture_fps(FPS);
        v4l2::ioctl(fd, v4l2::VIDIOC_S_PARM, &mut parm)?;
        if parm.numerator == 0 || parm.denominator != FPS * parm.numerator {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("camera frame interval is {}/{} s, not 1/{FPS}", parm.numerator, parm.denominator),
            ));
        }

        let mut req = v4l2::RequestBuffers {
            count: BUFFERS,
            type_: v4l2::BUF_TYPE_VIDEO_CAPTURE,
            memory: v4l2::MEMORY_MMAP,
            capabilities: 0,
            flags: 0,
            reserved: [0; 3],
        };
        v4l2::ioctl(fd, v4l2::VIDIOC_REQBUFS, &mut req)?;
        if req.count < 2 {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "driver granted fewer than 2 capture buffers"));
        }
        for index in 0..req.count {
            let mut b = v4l2::Buffer::capture_mmap(index);
            v4l2::ioctl(fd, v4l2::VIDIOC_QUERYBUF, &mut b)?;
            // SAFETY: mapping the driver-provided offset/length of this fd.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    b.length as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    b.m_offset as libc::off_t,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            self.maps.push(Map { ptr: ptr as *mut u8, len: b.length as usize });
        }
        for index in 0..req.count {
            v4l2::ioctl(fd, v4l2::VIDIOC_QBUF, &mut v4l2::Buffer::capture_mmap(index))?;
        }
        let mut ty = v4l2::BUF_TYPE_VIDEO_CAPTURE as i32;
        v4l2::ioctl(fd, v4l2::VIDIOC_STREAMON, &mut ty)?;
        self.streaming = true;
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.streaming {
            let mut ty = v4l2::BUF_TYPE_VIDEO_CAPTURE as i32;
            let _ = v4l2::ioctl(self.fd, v4l2::VIDIOC_STREAMOFF, &mut ty);
        }
        for m in &self.maps {
            // SAFETY: each map came from a successful mmap of `len` bytes.
            unsafe { libc::munmap(m.ptr as *mut libc::c_void, m.len) };
        }
        // SAFETY: we own the fd.
        unsafe { libc::close(self.fd) };
    }
}

/// An open camera streaming MJPEG with the `tuned_flat` controls applied.
pub struct Camera {
    dev: PathBuf,
    /// `None` while the device is lost: the old stream is closed before recovery reopens it.
    stream: Option<Stream>,
    /// Buffer handed out by the last `next_frame`; re-queued on the next call.
    held: Option<u32>,
    roi: Option<[u32; 4]>,
    roi_supported: bool,
    epoch: u32,
}

impl Camera {
    /// Open `dev` as MJPEG 1920x1080@30 with 4 mmap buffers, save the current values of the controls `tuned_flat`
    /// changes (sharpness 0, exposure_dynamic_framerate 0, contrast 22, saturation 54, ROI off with the full
    /// frame), and apply it. Installs the SIGINT/SIGTERM handlers.
    pub fn open(dev: &Path) -> io::Result<Camera> {
        Camera::open_with(dev, Stream::open)
    }

    fn open_with(dev: &Path, open_stream: impl FnOnce(&Path) -> io::Result<Stream>) -> io::Result<Camera> {
        if OPEN.swap(true, SeqCst) {
            return Err(io::Error::new(io::ErrorKind::ResourceBusy, "a Camera is already open in this process"));
        }
        install_signal_handlers();
        restore::set_frame_size(WIDTH, HEIGHT);
        let stream = match open_stream(dev) {
            Ok(s) => s,
            Err(e) => {
                OPEN.store(false, SeqCst);
                return Err(e);
            }
        };
        let mut cam = Camera {
            dev: dev.to_path_buf(),
            stream: Some(stream),
            held: None,
            roi: None,
            roi_supported: false,
            epoch: 0,
        };
        // From here `Drop` restores whatever was changed and releases the singleton.
        cam.save_controls()?;
        cam.apply_tuned_flat()?;
        // The signal handler restores through this fd; it only gets it once `tuned_flat` is fully applied, so a
        // signal can never restore and then see a tuned value written after it.
        restore::set_fd(cam.fd()?);
        Ok(cam)
    }

    pub fn device(&self) -> &Path {
        &self.dev
    }

    /// Number of times the device was lost (ENODEV/EIO) and reopened. Stage state that depends on frame
    /// continuity must be reset when this changes.
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The most recent ROI rectangle set (None = full frame, auto off).
    pub fn roi(&self) -> Option<[u32; 4]> {
        self.roi
    }

    fn fd(&self) -> io::Result<RawFd> {
        match &self.stream {
            Some(s) => Ok(s.fd),
            None => Err(io::Error::new(io::ErrorKind::NotConnected, "the camera is lost and not reopened yet")),
        }
    }

    /// Save the camera's current control values: the originals that `Drop` (or the signal handler) restores,
    /// once. Only called by `open`; a reopened device keeps these.
    fn save_controls(&mut self) -> io::Result<()> {
        let fd = self.fd()?;
        let mut saved = [0; 4];
        for (s, (id, _)) in saved.iter_mut().zip(restore::TUNED) {
            *s = v4l2::get_ctrl(fd, id)?;
        }
        let roi = match (v4l2::get_roi_rect(fd), v4l2::get_roi_auto(fd)) {
            (Ok(r), Ok(a)) => Some((r, a)),
            (Err(e), _) | (_, Err(e)) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTTY)) => None,
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        self.roi_supported = roi.is_some();
        restore::arm(saved, roi);
        Ok(())
    }

    fn apply_tuned_flat(&mut self) -> io::Result<()> {
        for (id, v) in restore::TUNED {
            v4l2::set_ctrl(self.fd()?, id, v)?;
        }
        if self.roi_supported {
            self.set_roi(self.roi)?;
        }
        Ok(())
    }

    /// Set the UVC region of interest that auto exposure meters on, in 1080p pixels `[x, y, w, h]`; `None` is the
    /// full frame with ROI auto off. A real rect is always written before the auto bit: the firmware rejects the
    /// driver's 1x1 placeholder with ERANGE while auto is on.
    pub fn set_roi(&mut self, rect: Option<[u32; 4]>) -> io::Result<()> {
        if !self.roi_supported {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "the camera has no ROI controls"));
        }
        let (r, auto) = match rect {
            Some([x, y, w, h]) => {
                if w == 0
                    || h == 0
                    || x.checked_add(w).is_none_or(|e| e > WIDTH)
                    || y.checked_add(h).is_none_or(|e| e > HEIGHT)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("ROI [{x}, {y}, {w}, {h}] is empty or outside {WIDTH}x{HEIGHT}"),
                    ));
                }
                (Rect { left: x as i32, top: y as i32, width: w, height: h }, ROI_AUTO_EXPOSURE)
            }
            None => (Rect { left: 0, top: 0, width: WIDTH, height: HEIGHT }, 0),
        };
        let fd = self.fd()?;
        v4l2::set_roi_rect(fd, r)?;
        v4l2::set_roi_auto(fd, auto)?;
        self.roi = rect;
        Ok(())
    }

    /// Next frame. If the device vanishes or errors (ENODEV/EIO: suspend re-enumeration, privacy switch), or
    /// delivers no good frame for 5 s, the stream is closed and reopened with backoff, and `tuned_flat` and the
    /// ROI are reapplied (see [`Camera::epoch`]). Returns `Interrupted` after SIGINT/SIGTERM. The frame is valid
    /// until the next call.
    pub fn next_frame(&mut self) -> io::Result<Frame<'_>> {
        self.next_frame_epoch(|| Ok(true)).map(|(f, _)| f)
    }

    /// [`Camera::next_frame`] plus the epoch the frame belongs to (the frame borrows the camera, so
    /// [`Camera::epoch`] cannot be read while it is alive). `keep_going` is asked before every retry: after each
    /// discarded buffer or 200 ms without one while connected, and before every reopen attempt and every
    /// `RECOVER_SLICE` of the backoff while lost.
    /// `Ok(false)` ends the call with `NotConnected` (a lost camera stays closed and the next call resumes
    /// recovery), and its error is returned as is.
    pub fn next_frame_epoch(
        &mut self,
        mut keep_going: impl FnMut() -> io::Result<bool>,
    ) -> io::Result<(Frame<'_>, u32)> {
        let mut deadline = Instant::now() + NO_GOOD_FRAME;
        let (index, len, sequence, ts_ns) = loop {
            if shutdown_requested() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "SIGINT/SIGTERM"));
            }
            if self.stream.is_none() {
                self.recover(&mut keep_going)?;
                deadline = Instant::now() + NO_GOOD_FRAME;
            }
            match self.dequeue() {
                Ok(Some(b)) => break b,
                Ok(None) if Instant::now() >= deadline => {
                    self.close_lost(&format_args!("no good frame for {} s", NO_GOOD_FRAME.as_secs_f32()))
                }
                Ok(None) => {}
                Err(e) if is_lost(&e) => self.close_lost(&e),
                Err(e) => return Err(e),
            }
            if !keep_going()? {
                return Err(io::Error::new(io::ErrorKind::NotConnected, "waiting for a camera frame cancelled"));
            }
        };
        let stream = self.stream.as_ref().expect("a buffer was just dequeued from the stream");
        let m = &stream.maps[index as usize];
        // SAFETY: the driver filled `len` <= map length bytes; the buffer stays dequeued until the next call.
        let jpeg = unsafe { std::slice::from_raw_parts(m.ptr, len) };
        Ok((Frame { jpeg, sequence, ts_ns }, self.epoch))
    }

    /// Re-queue the held buffer, wait up to `POLL_SLICE_MS` for a frame and dequeue it. `None` = nothing usable yet
    /// (the wait timed out or was interrupted, or a driver-flagged bad or empty frame was dropped).
    fn dequeue(&mut self) -> io::Result<Option<(u32, usize, u32, u64)>> {
        let fd = self.fd()?;
        if let Some(i) = self.held.take() {
            v4l2::ioctl(fd, v4l2::VIDIOC_QBUF, &mut v4l2::Buffer::capture_mmap(i))?;
        }
        if !v4l2::poll_in(fd, POLL_SLICE_MS)? {
            return Ok(None);
        }
        let mut b = v4l2::Buffer::capture_mmap(0);
        match v4l2::ioctl(fd, v4l2::VIDIOC_DQBUF, &mut b) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => return Ok(None),
            Err(e) => return Err(e),
        }
        if b.flags & v4l2::BUF_FLAG_TIMESTAMP_MASK != v4l2::BUF_FLAG_TIMESTAMP_MONOTONIC {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("driver timestamps are not CLOCK_MONOTONIC (buffer flags {:#x})", b.flags),
            ));
        }
        if b.flags & v4l2::BUF_FLAG_ERROR != 0 || b.bytesused == 0 {
            v4l2::ioctl(fd, v4l2::VIDIOC_QBUF, &mut v4l2::Buffer::capture_mmap(b.index))?;
            return Ok(None);
        }
        self.held = Some(b.index);
        let ts_ns = b.timestamp.sec as u64 * 1_000_000_000 + b.timestamp.usec as u64 * 1000;
        let len = self.stream.as_ref().map_or(0, |s| s.maps[b.index as usize].len);
        Ok(Some((b.index, (b.bytesused as usize).min(len), b.sequence, ts_ns)))
    }

    /// Stop, unmap and close the lost stream now: after EIO without a disconnect the old fd still owns the
    /// capture buffers, and a new open could not configure the device (EBUSY) while it lives.
    fn close_lost(&mut self, why: &dyn std::fmt::Display) {
        eprintln!("cv-camera: {}: {why}; reopening", self.dev.display());
        // The signal handler must not touch the fd being closed.
        restore::clear_fd();
        self.held = None;
        self.stream = None;
    }

    /// Reopen the lost device with exponential backoff (100 ms .. 2 s), asking `keep_going` before every attempt
    /// and every `RECOVER_SLICE` of the backoff, so a consumer leaving ends a long backoff promptly. The originally
    /// saved control values are kept for the final restore.
    fn recover(&mut self, keep_going: &mut impl FnMut() -> io::Result<bool>) -> io::Result<()> {
        let mut delay = Duration::from_millis(100);
        loop {
            let mut left = delay;
            loop {
                if shutdown_requested() {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "SIGINT/SIGTERM"));
                }
                if !keep_going()? {
                    return Err(io::Error::new(io::ErrorKind::NotConnected, "camera lost; recovery cancelled"));
                }
                if left.is_zero() {
                    break;
                }
                let slice = left.min(RECOVER_SLICE);
                std::thread::sleep(slice);
                left -= slice;
            }
            match Stream::open(&self.dev) {
                Ok(s) => {
                    self.stream = Some(s);
                    match self.apply_tuned_flat() {
                        Ok(()) => {
                            restore::set_fd(self.fd()?);
                            self.epoch += 1;
                            eprintln!("cv-camera: {} reopened (epoch {})", self.dev.display(), self.epoch);
                            return Ok(());
                        }
                        Err(e) => {
                            eprintln!("cv-camera: reapplying controls failed: {e}");
                            self.stream = None;
                        }
                    }
                }
                Err(e) => eprintln!("cv-camera: reopen failed: {e}"),
            }
            delay = (delay * 2).min(Duration::from_secs(2));
        }
    }
}

fn is_lost(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ENODEV | libc::EIO))
}

impl Drop for Camera {
    fn drop(&mut self) {
        // Detach the signal handler, then restore the saved controls: on the stream's fd, or, while the device is
        // lost, on a control-only open of it if it is back. This runs even if the handler already restored: it may
        // have interrupted `set_roi`, which then wrote a tuned value after it.
        restore::clear_fd();
        match &self.stream {
            Some(s) => restore::restore_saved(s.fd),
            None => {
                let control = OpenOptions::new().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&self.dev);
                if let Ok(f) = control {
                    restore::restore_saved(f.as_raw_fd());
                }
            }
        }
        restore::disarm();
        OPEN.store(false, SeqCst);
        // `stream` drops after this body: streamoff, unmap, close.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use v4l2::fake;

    /// Serializes the tests that touch the process-wide camera state (the singleton flag, the restore statics).
    static CAMERA_STATE: Mutex<()> = Mutex::new(());

    #[test]
    fn recovery_can_be_cancelled_and_resumed() {
        let _state = CAMERA_STATE.lock().unwrap();
        // A camera whose device is lost and does not come back.
        let mut cam = Camera {
            dev: PathBuf::from("/nonexistent/video"),
            stream: None,
            held: None,
            roi: None,
            roi_supported: false,
            epoch: 0,
        };
        let mut asked = 0;
        let err = cam
            .next_frame_epoch(|| {
                asked += 1;
                Ok(asked < 3)
            })
            .err()
            .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::NotConnected);
        assert_eq!(asked, 3, "the cancelling answer ends recovery");
        assert_eq!(cam.epoch(), 0);
        // The next call resumes recovery; an error from the demand check ends it as is.
        let err = cam.next_frame_epoch(|| Err(io::Error::other("demand check failed"))).err().unwrap();
        assert_eq!(err.to_string(), "demand check failed");
    }

    #[test]
    fn demand_dropping_mid_backoff_ends_recovery_within_one_slice() {
        let _state = CAMERA_STATE.lock().unwrap();
        // A fake camera lost for good: every reopen of its path fails, so the backoff grows (100, 200, 400, 800 ms).
        let mut cam = open_fake();
        cam.close_lost(&"test");
        let start = Instant::now();
        // Demand drops 100 ms into the 800 ms backoff that follows the third failed reopen (at about 700 ms).
        let gone = Duration::from_millis(800);
        let err = cam.next_frame_epoch(|| Ok(start.elapsed() < gone)).err().unwrap();
        let late = start.elapsed() - gone;
        assert_eq!(err.to_string(), "camera lost; recovery cancelled");
        assert!(late < RECOVER_SLICE + Duration::from_millis(50), "recovery ended {late:?} after the demand dropped");
    }

    fn open_fake() -> Camera {
        Camera::open_with(Path::new("/fake/video"), |_| Ok(Stream { fd: fake::FD, maps: Vec::new(), streaming: false }))
            .unwrap()
    }

    #[test]
    fn a_connected_camera_discarding_bad_buffers_asks_before_every_retry() {
        let _state = CAMERA_STATE.lock().unwrap();
        // Connected, but every buffer is error-flagged or empty: the last consumer leaving must still end the wait.
        let mut cam = open_fake();
        let mut asked = 0;
        let err = cam
            .next_frame_epoch(|| {
                asked += 1;
                Ok(asked < 3)
            })
            .err()
            .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::NotConnected);
        assert_eq!(asked, 3, "two discarded buffers, then the cancelling answer");
        assert!(cam.stream.is_some(), "a cancelled wait leaves the connected camera open");
        assert_eq!(cam.epoch(), 0);
    }

    #[test]
    fn a_connected_camera_without_good_frames_counts_as_lost() {
        let _state = CAMERA_STATE.lock().unwrap();
        let mut cam = open_fake();
        let start = Instant::now();
        let err = cam.next_frame_epoch(|| Ok(start.elapsed() < NO_GOOD_FRAME * 10)).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::NotConnected);
        assert_eq!(err.to_string(), "camera lost; recovery cancelled", "the stall must end in recovery");
        assert!(cam.stream.is_none());
    }

    #[test]
    fn signal_between_roi_writes_still_ends_restored() {
        let _state = CAMERA_STATE.lock().unwrap();
        let originals = [3, 1, 32, 64];
        let roi = Rect { left: 16, top: 16, width: 640, height: 360 };
        for ((id, _), v) in restore::TUNED.iter().zip(originals) {
            v4l2::set_ctrl(fake::FD, *id, v).unwrap();
        }
        v4l2::set_roi_rect(fake::FD, roi).unwrap();
        v4l2::set_roi_auto(fake::FD, 0).unwrap();

        let mut cam = Camera::open_with(Path::new("/fake/video"), |_| {
            Ok(Stream { fd: fake::FD, maps: Vec::new(), streaming: false })
        })
        .unwrap();
        // SIGINT lands between the rect write and the auto write: the handler restores, then `set_roi` resumes and
        // turns ROI auto back on.
        *fake::AFTER_ROI_RECT_WRITE.lock().unwrap() = Some(restore::restore_from_handler);
        cam.set_roi(Some([100, 100, 200, 200])).unwrap();
        assert!(fake::AFTER_ROI_RECT_WRITE.lock().unwrap().is_none(), "the simulated signal did not fire");
        assert_eq!(v4l2::get_roi_auto(fake::FD).unwrap(), ROI_AUTO_EXPOSURE);
        drop(cam);

        let now: Vec<i32> = restore::TUNED.iter().map(|(id, _)| v4l2::get_ctrl(fake::FD, *id).unwrap()).collect();
        assert_eq!(now, originals);
        assert_eq!(v4l2::get_roi_rect(fake::FD).unwrap(), roi);
        assert_eq!(v4l2::get_roi_auto(fake::FD).unwrap(), 0);
    }
}
