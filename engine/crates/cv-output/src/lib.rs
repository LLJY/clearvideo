//! v4l2loopback sink for the ClearVideo camera.
//!
//! The engine attaches to the loopback device as its OUTPUT (producer) side and stays attached while
//! idle: with `exclusive_caps=1` applications only see the capture node while a producer is attached.
//! Frames are written with plain `write()`; the kernel copies them into its own buffer.
//!
//! Consumer demand comes from the v4l2loopback private event `V4L2_EVENT_PRI_CLIENT_USAGE`, whose
//! payload `count` is 1 while a capture client is streaming and 0 otherwise (v4l2loopback 0.15.4,
//! `client_usage_queue_event`). [`Loopback::demand_fd`] becomes `POLLPRI`-readable when the state
//! changes and [`Loopback::consumers_active`] reads the latest one.

mod sys;

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::Duration;

use sys::{
    Event, EventSubscription, Format, Fract, PixFormat, StreamParm, V4L2_COLORSPACE_SMPTE170M,
    V4L2_EVENT_PRI_CLIENT_USAGE, V4L2_EVENT_SUB_FL_SEND_INITIAL, V4L2_FIELD_NONE, V4L2_PIX_FMT_YUYV,
    V4L2_QUANTIZATION_DEFAULT, V4L2_QUANTIZATION_LIM_RANGE, V4L2_XFER_FUNC_709, V4L2_XFER_FUNC_DEFAULT,
    V4L2_YCBCR_ENC_601, V4L2_YCBCR_ENC_DEFAULT,
};

const SYSFS_V4L: &str = "/sys/class/video4linux";

/// A v4l2loopback device opened as a YUYV producer.
pub struct Loopback {
    file: File,
    frame_len: usize,
    active: bool,
    /// One limited-range black frame, kept for [`Loopback::write_black`] so a session end allocates nothing.
    black: Vec<u8>,
}

impl Loopback {
    /// Opens the `/dev/videoN` whose sysfs name equals `card_label`, configures it as a `w`×`h` YUYV
    /// output at `fps`, subscribes to client-usage events and writes one black frame.
    pub fn open(card_label: &str, w: u32, h: u32, fps: u32) -> io::Result<Loopback> {
        if w == 0 || h == 0 || !w.is_multiple_of(2) || fps == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid output geometry {w}x{h}@{fps} (YUYV needs a non-zero even width)"),
            ));
        }
        let nr = find_device(Path::new(SYSFS_V4L), card_label)?;
        let path = format!("/dev/video{nr}");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            // VIDIOC_DQEVENT blocks on an empty queue unless the fd is O_NONBLOCK (then ENOENT);
            // v4l2loopback's write() never sleeps, so frames are unaffected.
            .custom_flags(libc::O_NONBLOCK)
            .open(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
        let fd = file.as_raw_fd();
        let frame_len = w as usize * h as usize * 2;

        let mut fmt = Format::output(PixFormat {
            width: w,
            height: h,
            pixelformat: V4L2_PIX_FMT_YUYV,
            field: V4L2_FIELD_NONE,
            colorspace: V4L2_COLORSPACE_SMPTE170M,
            quantization: V4L2_QUANTIZATION_LIM_RANGE,
            ..PixFormat::default()
        });
        sys::ioctl(fd, sys::VIDIOC_S_FMT, &mut fmt)?;
        check_negotiated(&path, w, h, &fmt.pix)?;

        let mut parm = StreamParm::output(Fract { numerator: 1, denominator: fps });
        sys::ioctl(fd, sys::VIDIOC_S_PARM, &mut parm)?;

        let mut sub = EventSubscription::new(V4L2_EVENT_PRI_CLIENT_USAGE, V4L2_EVENT_SUB_FL_SEND_INITIAL);
        sys::ioctl(fd, sys::VIDIOC_SUBSCRIBE_EVENT, &mut sub)?;

        let mut lb = Loopback { file, frame_len, active: false, black: black_frame(frame_len) };
        lb.write_black()?;
        lb.consumers_active()?;
        Ok(lb)
    }

    /// Writes one frame of exactly `w * h * 2` bytes (YUYV).
    pub fn write_frame(&mut self, yuyv: &[u8]) -> io::Result<()> {
        write_one_frame(&mut self.file, yuyv, self.frame_len)
    }

    /// Writes one black frame. v4l2loopback keeps the last frame written and hands it to the next reader as its first
    /// one, so the end of a session must replace the last camera image with this one.
    pub fn write_black(&mut self) -> io::Result<()> {
        write_one_frame(&mut self.file, &self.black, self.frame_len)
    }

    /// File descriptor that polls `POLLPRI` when a client-usage event is pending.
    pub fn demand_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    /// Waits up to `timeout` (rounded up to whole milliseconds; `None` = forever) for a pending
    /// client-usage event.
    pub fn wait_demand(&self, timeout: Option<Duration>) -> io::Result<bool> {
        let ms = timeout.map_or(-1, |t| t.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as i32);
        sys::poll_pri(self.demand_fd(), ms)
    }

    /// Drains pending events and returns whether a capture client is currently streaming.
    pub fn consumers_active(&mut self) -> io::Result<bool> {
        let fd = self.file.as_raw_fd();
        loop {
            let mut ev = Event::default();
            match sys::ioctl(fd, sys::VIDIOC_DQEVENT, &mut ev) {
                Ok(()) => {
                    if ev.type_ == V4L2_EVENT_PRI_CLIENT_USAGE {
                        self.active = ev.u[0] != 0;
                    }
                    if ev.pending == 0 {
                        return Ok(self.active);
                    }
                }
                Err(e) if e.raw_os_error() == Some(libc::ENOENT) => return Ok(self.active),
                Err(e) => return Err(e),
            }
        }
    }
}

/// One `write` is one frame; a short count would shift every following frame, so it is an error.
fn write_one_frame(file: &mut File, yuyv: &[u8], frame_len: usize) -> io::Result<()> {
    if yuyv.len() != frame_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame is {} bytes, expected {frame_len}", yuyv.len()),
        ));
    }
    let n = file.write(yuyv)?;
    if n != yuyv.len() {
        return Err(io::Error::new(io::ErrorKind::WriteZero, format!("short frame write: {n} of {}", yuyv.len())));
    }
    Ok(())
}

/// Limited-range black: Y=16, U=V=128, i.e. the YUYV macropixel `16 128 16 128`.
fn black_frame(len: usize) -> Vec<u8> {
    [16u8, 128].repeat(len / 2)
}

/// Lowest `N` such that `<sysfs>/videoN/name` equals `label`.
fn find_device(sysfs: &Path, label: &str) -> io::Result<u32> {
    let mut found: Option<u32> = None;
    for entry in fs::read_dir(sysfs)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(nr) = file_name.to_str().and_then(|n| n.strip_prefix("video")).and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(name) = fs::read_to_string(entry.path().join("name")) else { continue };
        if name.trim_end_matches('\n') == label && found.is_none_or(|f| nr < f) {
            found = Some(nr);
        }
    }
    found.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "no video4linux device named {label:?}; run sudo clearvideo-setup-camera (in a checkout: \
                 sudo engine/setup/loopback/install.sh)"
            ),
        )
    })
}

/// Verifies the format the driver settled on is exactly what the engine produces: `w`×`h` YUYV with
/// BT.601 limited-range colour metadata. With `keep_format` (or another owner) v4l2loopback ignores
/// the requested format and returns the existing one, so S_FMT success alone proves nothing.
/// `DEFAULT` quantization / encoding / transfer map to limited / 601 / 709 for SMPTE 170M.
fn check_negotiated(path: &str, w: u32, h: u32, got: &PixFormat) -> io::Result<()> {
    let geometry_ok = got.width == w
        && got.height == h
        && got.pixelformat == V4L2_PIX_FMT_YUYV
        && got.sizeimage as usize == w as usize * h as usize * 2;
    if !geometry_ok {
        return Err(io::Error::other(format!(
            "{path}: driver refused {w}x{h} YUYV (got {}x{} fourcc {:#x} sizeimage {})",
            got.width, got.height, got.pixelformat, got.sizeimage
        )));
    }
    let colour_ok = got.colorspace == V4L2_COLORSPACE_SMPTE170M
        && matches!(got.quantization, V4L2_QUANTIZATION_DEFAULT | V4L2_QUANTIZATION_LIM_RANGE)
        && matches!(got.ycbcr_enc, V4L2_YCBCR_ENC_DEFAULT | V4L2_YCBCR_ENC_601)
        && matches!(got.xfer_func, V4L2_XFER_FUNC_DEFAULT | V4L2_XFER_FUNC_709);
    if !colour_ok {
        return Err(io::Error::other(format!(
            "{path}: device keeps a format with other colour metadata (colorspace {}, quantization {}, ycbcr_enc {}, xfer_func {}); \
             expected SMPTE 170M, limited range, BT.601, Rec. 709 (or defaults). Unload and reload v4l2loopback (a keep_format control or \
             another client holding the device pins the old format)",
            got.colorspace, got.quantization, got.ycbcr_enc, got.xfer_func
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_sysfs(entries: &[(&str, &str)]) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "cv-output-sysfs-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        for (dir, name) in entries {
            fs::create_dir_all(root.join(dir)).unwrap();
            fs::write(root.join(dir).join("name"), name).unwrap();
        }
        root
    }

    #[test]
    fn finds_exact_label_not_prefix_or_neighbour() {
        let root = fake_sysfs(&[
            ("video0", "Laptop Webcam Module (2nd Gen): Laptop W\n"),
            ("video41", "ClearVideo2\n"),
            ("video42", "ClearVideo\n"),
            ("video43", "ClearVideo\n"),
            ("v4l-subdev0", "ClearVideo\n"),
        ]);
        assert_eq!(find_device(&root, "ClearVideo").unwrap(), 42);
        assert_eq!(find_device(&root, "ClearVideo2").unwrap(), 41);
        let err = find_device(&root, "Clear").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn video_numbers_compare_numerically() {
        let root = fake_sysfs(&[("video100", "ClearVideo\n"), ("video9", "ClearVideo\n")]);
        assert_eq!(find_device(&root, "ClearVideo").unwrap(), 9);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn black_frame_is_limited_range_black() {
        let f = black_frame(8);
        assert_eq!(f, [16, 128, 16, 128, 16, 128, 16, 128]);
    }

    #[test]
    fn write_black_replaces_the_last_frame_with_one_whole_black_frame() {
        let path = std::env::temp_dir().join(format!("cv-output-black-{}.yuyv", std::process::id()));
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        let mut lb = Loopback { file, frame_len: 8, active: false, black: black_frame(8) };
        lb.write_frame(&[200; 8]).unwrap();
        lb.write_black().unwrap();
        lb.write_black().unwrap();
        let written = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        // Three whole frames, the camera image first, then one black frame per call.
        assert_eq!(&written[..8], [200; 8]);
        assert_eq!(&written[8..], [16, 128, 16, 128, 16, 128, 16, 128, 16, 128, 16, 128, 16, 128, 16, 128]);
        assert_eq!(lb.write_frame(&[0; 7]).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn rejects_odd_width_before_touching_the_device() {
        let err = Loopback::open("ClearVideo", 1919, 1080, 30).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    fn pix(colorspace: u32, quantization: u32, ycbcr_enc: u32, xfer_func: u32) -> PixFormat {
        PixFormat {
            width: 1920,
            height: 1080,
            pixelformat: V4L2_PIX_FMT_YUYV,
            field: V4L2_FIELD_NONE,
            bytesperline: 3840,
            sizeimage: 1920 * 1080 * 2,
            colorspace,
            quantization,
            ycbcr_enc,
            xfer_func,
            ..PixFormat::default()
        }
    }

    #[test]
    fn accepts_explicit_and_default_601_limited_metadata() {
        for (q, e, x) in [(2, 1, 1), (0, 0, 0), (2, 0, 0), (0, 1, 1)] {
            check_negotiated("t", 1920, 1080, &pix(1, q, e, x)).unwrap_or_else(|err| panic!("({q},{e},{x}): {err}"));
        }
    }

    #[test]
    fn rejects_kept_format_with_other_colour_metadata() {
        // colorspace sRGB(8) is what the driver substitutes for DEFAULT; full range (1); Rec. 709 matrix (2); sRGB transfer (2).
        for (c, q, e, x) in [(8, 2, 1, 1), (0, 0, 0, 0), (1, 1, 1, 1), (1, 2, 2, 1), (1, 2, 1, 2)] {
            let err = check_negotiated("t", 1920, 1080, &pix(c, q, e, x)).unwrap_err();
            assert!(err.to_string().contains("colour metadata"), "({c},{q},{e},{x}): {err}");
        }
    }

    #[test]
    fn rejects_kept_format_with_other_geometry() {
        let mut p = pix(1, 2, 1, 1);
        p.width = 1280;
        assert!(check_negotiated("t", 1920, 1080, &p).unwrap_err().to_string().contains("refused"));
        let mut p = pix(1, 2, 1, 1);
        p.pixelformat = u32::from_le_bytes(*b"NV12");
        assert!(check_negotiated("t", 1920, 1080, &p).unwrap_err().to_string().contains("refused"));
    }
}
