//! Raw V4L2 ABI: the structs and ioctl numbers used by the loopback sink, and the only `unsafe` in the
//! crate (`ioctl` and `poll_pri`, both thin wrappers over libc).
//!
//! Layouts follow `linux/videodev2.h` on LP64 Linux; the unit tests pin sizes and request numbers to
//! values printed by a C program compiled against the installed header.

use std::io;
use std::os::fd::RawFd;

pub const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;
pub const V4L2_PIX_FMT_YUYV: u32 = u32::from_le_bytes(*b"YUYV");
pub const V4L2_FIELD_NONE: u32 = 1;
pub const V4L2_COLORSPACE_SMPTE170M: u32 = 1;
pub const V4L2_QUANTIZATION_DEFAULT: u32 = 0;
pub const V4L2_QUANTIZATION_LIM_RANGE: u32 = 2;
pub const V4L2_YCBCR_ENC_DEFAULT: u32 = 0;
pub const V4L2_YCBCR_ENC_601: u32 = 1;
pub const V4L2_XFER_FUNC_DEFAULT: u32 = 0;
pub const V4L2_XFER_FUNC_709: u32 = 1;

pub const V4L2_EVENT_PRIVATE_START: u32 = 0x0800_0000;
pub const V4L2_EVENT_SUB_FL_SEND_INITIAL: u32 = 1;
/// v4l2loopback 0.15.4 `V4L2LOOPBACK_EVENT_BASE + V4L2LOOPBACK_EVENT_OFFSET + 1`.
pub const V4L2_EVENT_PRI_CLIENT_USAGE: u32 = V4L2_EVENT_PRIVATE_START + 0x08E0_0000 + 1;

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

/// `struct v4l2_format`: the kernel union is 8-byte aligned, so `pix` sits at offset 8.
#[repr(C, align(8))]
pub struct Format {
    pub type_: u32,
    _pad: u32,
    pub pix: PixFormat,
    _union_tail: [u8; 152],
}

impl Format {
    pub fn output(pix: PixFormat) -> Format {
        Format { type_: V4L2_BUF_TYPE_VIDEO_OUTPUT, _pad: 0, pix, _union_tail: [0; 152] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Fract {
    pub numerator: u32,
    pub denominator: u32,
}

/// `struct v4l2_streamparm` with the `v4l2_outputparm` arm of the union.
#[repr(C)]
pub struct StreamParm {
    pub type_: u32,
    pub capability: u32,
    pub outputmode: u32,
    pub timeperframe: Fract,
    pub writebuffers: u32,
    _union_tail: [u8; 180],
}

impl StreamParm {
    pub fn output(timeperframe: Fract) -> StreamParm {
        StreamParm {
            type_: V4L2_BUF_TYPE_VIDEO_OUTPUT,
            capability: 0,
            outputmode: 0,
            timeperframe,
            writebuffers: 0,
            _union_tail: [0; 180],
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub struct EventSubscription {
    pub type_: u32,
    pub id: u32,
    pub flags: u32,
    reserved: [u32; 5],
}

impl EventSubscription {
    pub fn new(type_: u32, flags: u32) -> EventSubscription {
        EventSubscription { type_, id: 0, flags, ..Default::default() }
    }
}

/// `struct v4l2_event`; `u` is the 64-byte payload union at offset 8. For
/// `V4L2_EVENT_PRI_CLIENT_USAGE` it holds `struct v4l2_event_client_usage { __u32 count; }`.
#[repr(C, align(8))]
#[derive(Default)]
pub struct Event {
    pub type_: u32,
    _pad: u32,
    pub u: [u32; 16],
    pub pending: u32,
    pub sequence: u32,
    pub timestamp: [i64; 2],
    pub id: u32,
    reserved: [u32; 8],
}

const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

const fn ioc(dir: u32, nr: u32, size: usize) -> libc::Ioctl {
    ((dir << 30) | ((size as u32) << 16) | ((b'V' as u32) << 8) | nr) as libc::Ioctl
}

pub const VIDIOC_S_FMT: libc::Ioctl = ioc(IOC_READ | IOC_WRITE, 5, size_of::<Format>());
pub const VIDIOC_S_PARM: libc::Ioctl = ioc(IOC_READ | IOC_WRITE, 22, size_of::<StreamParm>());
pub const VIDIOC_DQEVENT: libc::Ioctl = ioc(IOC_READ, 89, size_of::<Event>());
pub const VIDIOC_SUBSCRIBE_EVENT: libc::Ioctl = ioc(IOC_WRITE, 90, size_of::<EventSubscription>());

/// `ioctl(fd, request, arg)` retried on `EINTR`.
pub fn ioctl<T>(fd: RawFd, request: libc::Ioctl, arg: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: `arg` is a valid exclusive reference to a `repr(C)` struct whose size is the one
        // encoded in `request`; the kernel reads/writes at most that many bytes.
        let r = unsafe { libc::ioctl(fd, request, std::ptr::from_mut(arg)) };
        if r >= 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Waits up to `timeout_ms` (-1 = forever) for `POLLPRI` on `fd`; true when an event is pending.
pub fn poll_pri(fd: RawFd, timeout_ms: i32) -> io::Result<bool> {
    let mut pfd = libc::pollfd { fd, events: libc::POLLPRI, revents: 0 };
    loop {
        // SAFETY: `pfd` is one valid pollfd and the count passed is 1.
        let r = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if r >= 0 {
            return Ok(pfd.revents & libc::POLLPRI != 0);
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    // Printed by a C program built against /usr/include/linux/videodev2.h (x86_64).
    #[test]
    fn abi_matches_kernel_header() {
        assert_eq!(size_of::<Format>(), 208);
        assert_eq!(size_of::<PixFormat>(), 48);
        assert_eq!(size_of::<StreamParm>(), 204);
        assert_eq!(size_of::<Event>(), 136);
        assert_eq!(size_of::<EventSubscription>(), 32);
        assert_eq!(offset_of!(Format, pix), 8);
        assert_eq!(offset_of!(PixFormat, colorspace), 24);
        assert_eq!(offset_of!(PixFormat, ycbcr_enc), 36);
        assert_eq!(offset_of!(PixFormat, quantization), 40);
        assert_eq!(offset_of!(PixFormat, xfer_func), 44);
        assert_eq!(offset_of!(StreamParm, timeperframe), 12);
        assert_eq!(offset_of!(Event, u), 8);
        assert_eq!(offset_of!(Event, pending), 72);
        assert_eq!(offset_of!(Event, timestamp), 80);
        assert_eq!(offset_of!(Event, id), 96);
        assert_eq!(VIDIOC_S_FMT, 0xc0d0_5605);
        assert_eq!(VIDIOC_S_PARM, 0xc0cc_5616);
        assert_eq!(VIDIOC_DQEVENT, 0x8088_5659);
        assert_eq!(VIDIOC_SUBSCRIBE_EVENT, 0x4020_565a);
        assert_eq!(V4L2_PIX_FMT_YUYV, 0x5659_5559);
    }

    #[test]
    fn client_usage_event_number() {
        assert_eq!(V4L2_EVENT_PRI_CLIENT_USAGE, 0x10e0_0001);
    }
}
