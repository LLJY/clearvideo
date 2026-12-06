//! Raw V4L2 structures and ioctls (x86_64 Linux layouts), just what the camera needs.

use std::io;
use std::mem::size_of;
use std::os::fd::RawFd;

const _: () = assert!(size_of::<usize>() == 8, "the V4L2 layouts below are the 64-bit ones");

const fn ioc(dir: u32, nr: u32, size: usize) -> libc::Ioctl {
    ((dir << 30) | ((size as u32) << 16) | ((b'V' as u32) << 8) | nr) as libc::Ioctl
}
const R: u32 = 2;
const W: u32 = 1;
const RW: u32 = 3;

pub const VIDIOC_QUERYCAP: libc::Ioctl = ioc(R, 0, size_of::<Capability>());
pub const VIDIOC_S_FMT: libc::Ioctl = ioc(RW, 5, size_of::<Format>());
pub const VIDIOC_REQBUFS: libc::Ioctl = ioc(RW, 8, size_of::<RequestBuffers>());
pub const VIDIOC_QUERYBUF: libc::Ioctl = ioc(RW, 9, size_of::<Buffer>());
pub const VIDIOC_QBUF: libc::Ioctl = ioc(RW, 15, size_of::<Buffer>());
pub const VIDIOC_DQBUF: libc::Ioctl = ioc(RW, 17, size_of::<Buffer>());
pub const VIDIOC_STREAMON: libc::Ioctl = ioc(W, 18, size_of::<i32>());
pub const VIDIOC_STREAMOFF: libc::Ioctl = ioc(W, 19, size_of::<i32>());
pub const VIDIOC_S_PARM: libc::Ioctl = ioc(RW, 22, size_of::<StreamParm>());
pub const VIDIOC_G_CTRL: libc::Ioctl = ioc(RW, 27, size_of::<Control>());
pub const VIDIOC_S_CTRL: libc::Ioctl = ioc(RW, 28, size_of::<Control>());
pub const VIDIOC_G_EXT_CTRLS: libc::Ioctl = ioc(RW, 71, size_of::<ExtControls>());
pub const VIDIOC_S_EXT_CTRLS: libc::Ioctl = ioc(RW, 72, size_of::<ExtControls>());

pub const BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
pub const MEMORY_MMAP: u32 = 1;
pub const FIELD_NONE: u32 = 1;
pub const CAP_VIDEO_CAPTURE: u32 = 0x1;
pub const CAP_STREAMING: u32 = 0x0400_0000;
pub const CAP_DEVICE_CAPS: u32 = 0x8000_0000;
pub const PIX_FMT_MJPEG: u32 = u32::from_le_bytes(*b"MJPG");

pub const BUF_FLAG_ERROR: u32 = 0x40;
pub const BUF_FLAG_TIMESTAMP_MASK: u32 = 0xe000;
pub const BUF_FLAG_TIMESTAMP_MONOTONIC: u32 = 0x2000;

pub const CID_CONTRAST: u32 = 0x0098_0901;
pub const CID_SATURATION: u32 = 0x0098_0902;
pub const CID_SHARPNESS: u32 = 0x0098_091b;
pub const CID_EXPOSURE_AUTO_PRIORITY: u32 = 0x009a_0903; // "exposure_dynamic_framerate"
pub const CID_ROI_RECT: u32 = 0x0098_1AE1;
pub const CID_ROI_AUTO: u32 = 0x0098_1AE2;

pub const WHICH_CUR: u32 = 0;

#[repr(C)]
pub struct Capability {
    pub driver: [u8; 16],
    pub card: [u8; 32],
    pub bus_info: [u8; 32],
    pub version: u32,
    pub capabilities: u32,
    pub device_caps: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PixFormat {
    pub width: u32,
    pub height: u32,
    pub pixelformat: u32,
    pub field: u32,
    pub bytesperline: u32,
    pub sizeimage: u32,
    pub colorspace: u32,
    pub priv_: u32,
    pub flags: u32,
    pub ycbcr_enc: u32,
    pub quantization: u32,
    pub xfer_func: u32,
}

#[repr(C)]
pub struct Format {
    pub type_: u32,
    _pad: u32,
    pub pix: PixFormat,
    _rest: [u8; 152],
}

impl Format {
    pub fn capture(pix: PixFormat) -> Format {
        Format { type_: BUF_TYPE_VIDEO_CAPTURE, _pad: 0, pix, _rest: [0; 152] }
    }
}

#[repr(C)]
pub struct StreamParm {
    pub type_: u32,
    pub capability: u32,
    pub capturemode: u32,
    pub numerator: u32,
    pub denominator: u32,
    pub extendedmode: u32,
    pub readbuffers: u32,
    _rest: [u32; 44],
}

impl StreamParm {
    pub fn capture_fps(fps: u32) -> StreamParm {
        StreamParm {
            type_: BUF_TYPE_VIDEO_CAPTURE,
            capability: 0,
            capturemode: 0,
            numerator: 1,
            denominator: fps,
            extendedmode: 0,
            readbuffers: 0,
            _rest: [0; 44],
        }
    }
}

#[repr(C)]
pub struct RequestBuffers {
    pub count: u32,
    pub type_: u32,
    pub memory: u32,
    pub capabilities: u32,
    pub flags: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Timeval {
    pub sec: i64,
    pub usec: i64,
}

#[repr(C)]
pub struct Buffer {
    pub index: u32,
    pub type_: u32,
    pub bytesused: u32,
    pub flags: u32,
    pub field: u32,
    pub timestamp: Timeval,
    pub timecode: [u32; 4],
    pub sequence: u32,
    pub memory: u32,
    pub m_offset: u64, // union m: offset for MMAP
    pub length: u32,
    pub reserved2: u32,
    pub request_fd: i32,
}

impl Buffer {
    pub fn zeroed() -> Buffer {
        // SAFETY: plain integers only.
        unsafe { std::mem::zeroed() }
    }
    pub fn capture_mmap(index: u32) -> Buffer {
        let mut b = Buffer::zeroed();
        b.index = index;
        b.type_ = BUF_TYPE_VIDEO_CAPTURE;
        b.memory = MEMORY_MMAP;
        b
    }
}

#[repr(C)]
pub struct Control {
    pub id: u32,
    pub value: i32,
}

#[repr(C, packed)]
pub struct ExtControl {
    pub id: u32,
    pub size: u32,
    pub reserved2: u32,
    /// Union: `value` in the low 32 bits, or a user pointer.
    pub val: u64,
}

#[repr(C)]
pub struct ExtControls {
    pub which: u32,
    pub count: u32,
    pub error_idx: u32,
    pub request_fd: i32,
    pub reserved: u32,
    pub controls: *mut ExtControl,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

const _: () = {
    assert!(size_of::<Capability>() == 104);
    assert!(size_of::<Format>() == 208);
    assert!(size_of::<StreamParm>() == 204);
    assert!(size_of::<RequestBuffers>() == 20);
    assert!(size_of::<Buffer>() == 88);
    assert!(size_of::<Control>() == 8);
    assert!(size_of::<ExtControl>() == 20);
    assert!(size_of::<ExtControls>() == 32);
    assert!(size_of::<Rect>() == 16);
};

pub fn ioctl<T>(fd: RawFd, req: libc::Ioctl, arg: &mut T) -> io::Result<()> {
    #[cfg(test)]
    if fd == fake::FD {
        return if fake::ioctl(req, arg as *mut T as *mut libc::c_void) {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(libc::EINVAL))
        };
    }
    loop {
        // SAFETY: `arg` is a live, correctly sized repr(C) struct for `req`.
        let r = unsafe { libc::ioctl(fd, req, arg as *mut T) };
        if r >= 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINTR) {
            return Err(e);
        }
    }
}

/// Async-signal-safe (no allocation, no EINTR loop) variant used by the signal handler.
pub fn ioctl_raw<T>(fd: RawFd, req: libc::Ioctl, arg: &mut T) -> bool {
    #[cfg(test)]
    if fd == fake::FD {
        return fake::ioctl(req, arg as *mut T as *mut libc::c_void);
    }
    // SAFETY: as in `ioctl`.
    unsafe { libc::ioctl(fd, req, arg as *mut T) >= 0 }
}

/// Waits up to `timeout_ms` for a filled buffer on `fd`: `Ok(true)` one is ready, `Ok(false)` the wait timed out or
/// a signal interrupted it. A wakeup without `POLLIN` (hang-up, error) is ENODEV: the device is gone.
pub fn poll_in(fd: RawFd, timeout_ms: i32) -> io::Result<bool> {
    #[cfg(test)]
    if fd == fake::FD {
        return Ok(true);
    }
    let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    // SAFETY: one valid pollfd.
    let n = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if n < 0 {
        let e = io::Error::last_os_error();
        return if e.raw_os_error() == Some(libc::EINTR) { Ok(false) } else { Err(e) };
    }
    if n == 0 {
        return Ok(false);
    }
    if pfd.revents & libc::POLLIN == 0 {
        return Err(io::Error::from_raw_os_error(libc::ENODEV));
    }
    Ok(true)
}

pub fn get_ctrl(fd: RawFd, id: u32) -> io::Result<i32> {
    let mut c = Control { id, value: 0 };
    ioctl(fd, VIDIOC_G_CTRL, &mut c)?;
    Ok(c.value)
}

pub fn set_ctrl(fd: RawFd, id: u32, value: i32) -> io::Result<()> {
    ioctl(fd, VIDIOC_S_CTRL, &mut Control { id, value })
}

fn ext(fd: RawFd, req: libc::Ioctl, c: &mut ExtControl) -> bool {
    let mut cs = ExtControls { which: WHICH_CUR, count: 1, error_idx: 0, request_fd: 0, reserved: 0, controls: c };
    ioctl_raw(fd, req, &mut cs)
}

fn ext_checked(fd: RawFd, req: libc::Ioctl, c: &mut ExtControl) -> io::Result<()> {
    let mut cs = ExtControls { which: WHICH_CUR, count: 1, error_idx: 0, request_fd: 0, reserved: 0, controls: c };
    ioctl(fd, req, &mut cs)
}

pub fn get_roi_rect(fd: RawFd) -> io::Result<Rect> {
    let mut r = Rect { left: 0, top: 0, width: 0, height: 0 };
    let mut c = ExtControl { id: CID_ROI_RECT, size: 16, reserved2: 0, val: &mut r as *mut Rect as u64 };
    ext_checked(fd, VIDIOC_G_EXT_CTRLS, &mut c)?;
    Ok(r)
}

pub fn get_roi_auto(fd: RawFd) -> io::Result<u32> {
    let mut c = ExtControl { id: CID_ROI_AUTO, size: 0, reserved2: 0, val: 0 };
    ext_checked(fd, VIDIOC_G_EXT_CTRLS, &mut c)?;
    let v = c.val;
    Ok(v as u32)
}

pub fn set_roi_rect(fd: RawFd, rect: Rect) -> io::Result<()> {
    let mut r = rect;
    let mut c = ExtControl { id: CID_ROI_RECT, size: 16, reserved2: 0, val: &mut r as *mut Rect as u64 };
    ext_checked(fd, VIDIOC_S_EXT_CTRLS, &mut c)
}

pub fn set_roi_auto(fd: RawFd, auto: u32) -> io::Result<()> {
    let mut c = ExtControl { id: CID_ROI_AUTO, size: 0, reserved2: 0, val: auto as u64 };
    ext_checked(fd, VIDIOC_S_EXT_CTRLS, &mut c)
}

/// Signal-handler variants: no allocation, errors reduced to a bool.
pub fn set_ctrl_raw(fd: RawFd, id: u32, value: i32) -> bool {
    ioctl_raw(fd, VIDIOC_S_CTRL, &mut Control { id, value })
}

pub fn set_roi_rect_raw(fd: RawFd, rect: Rect) -> bool {
    let mut r = rect;
    let mut c = ExtControl { id: CID_ROI_RECT, size: 16, reserved2: 0, val: &mut r as *mut Rect as u64 };
    ext(fd, VIDIOC_S_EXT_CTRLS, &mut c)
}

pub fn set_roi_auto_raw(fd: RawFd, auto: u32) -> bool {
    let mut c = ExtControl { id: CID_ROI_AUTO, size: 0, reserved2: 0, val: auto as u64 };
    ext(fd, VIDIOC_S_EXT_CTRLS, &mut c)
}

/// A fake camera for the unit tests: `ioctl`/`ioctl_raw` on [`fake::FD`] read and write these controls instead of
/// a device, [`poll_in`] is always ready, and `VIDIOC_DQBUF` only ever yields bad buffers (alternately flagged
/// `BUF_FLAG_ERROR` and empty).
#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicI32, AtomicU32, Ordering::SeqCst};

    /// Above the kernel's limit for fd numbers (`fs.nr_open`), so never a real fd.
    pub const FD: RawFd = RawFd::MAX;

    static CTRLS: [(u32, AtomicI32); 4] = [
        (CID_SHARPNESS, AtomicI32::new(0)),
        (CID_EXPOSURE_AUTO_PRIORITY, AtomicI32::new(0)),
        (CID_CONTRAST, AtomicI32::new(0)),
        (CID_SATURATION, AtomicI32::new(0)),
    ];
    static ROI_RECT: [AtomicI32; 4] = [const { AtomicI32::new(0) }; 4];
    static ROI_AUTO: AtomicU32 = AtomicU32::new(0);
    static DEQUEUED: AtomicU32 = AtomicU32::new(0);
    /// Called once, right after the next ROI rect write (e.g. to simulate a signal arriving there).
    pub static AFTER_ROI_RECT_WRITE: Mutex<Option<fn()>> = Mutex::new(None);

    pub fn ioctl(req: libc::Ioctl, arg: *mut libc::c_void) -> bool {
        // SAFETY: the callers pass the structure `req` names.
        unsafe {
            match req {
                VIDIOC_G_CTRL | VIDIOC_S_CTRL => {
                    let c = &mut *(arg as *mut Control);
                    let Some((_, v)) = CTRLS.iter().find(|(id, _)| *id == c.id) else { return false };
                    if req == VIDIOC_S_CTRL {
                        v.store(c.value, SeqCst);
                    } else {
                        c.value = v.load(SeqCst);
                    }
                }
                VIDIOC_G_EXT_CTRLS | VIDIOC_S_EXT_CTRLS => {
                    let c = &mut *(*(arg as *mut ExtControls)).controls;
                    let set = req == VIDIOC_S_EXT_CTRLS;
                    match c.id {
                        CID_ROI_RECT => {
                            let r = &mut *(c.val as *mut Rect);
                            if set {
                                for (s, v) in ROI_RECT.iter().zip([r.left, r.top, r.width as i32, r.height as i32]) {
                                    s.store(v, SeqCst);
                                }
                                let hook = AFTER_ROI_RECT_WRITE.lock().unwrap().take();
                                if let Some(f) = hook {
                                    f();
                                }
                            } else {
                                let [left, top, width, height] = ROI_RECT.each_ref().map(|s| s.load(SeqCst));
                                *r = Rect { left, top, width: width as u32, height: height as u32 };
                            }
                        }
                        CID_ROI_AUTO if set => ROI_AUTO.store(c.val as u32, SeqCst),
                        CID_ROI_AUTO => c.val = ROI_AUTO.load(SeqCst) as u64,
                        _ => return false,
                    }
                }
                VIDIOC_DQBUF => {
                    let b = &mut *(arg as *mut Buffer);
                    let error = DEQUEUED.fetch_add(1, SeqCst).is_multiple_of(2);
                    b.index = 0;
                    b.flags = BUF_FLAG_TIMESTAMP_MONOTONIC | if error { BUF_FLAG_ERROR } else { 0 };
                    b.bytesused = if error { 4096 } else { 0 };
                }
                _ => {}
            }
        }
        true
    }
}
