//! systemd readiness notification (`Type=notify`): `READY=1` once `run` is initialised, `STOPPING=1` when it takes a
//! shutdown signal. Datagrams to `$NOTIFY_SOCKET`, so no libsystemd. Without that variable (manual runs, `offline`)
//! both are no-ops; a failed send is logged once and ignored, never fatal.
//!
//! [`init`] must run first thing in `main`, while the process is single-threaded: it takes the socket address out of
//! the environment, so no child process (ffmpeg, vainfo, ...) inherits it and talks to systemd as the service. The
//! sends come much later, after Vulkan and XRT have started threads, where unsetting a variable would race their
//! `getenv`; so they use the address `init` kept.

use std::ffi::{OsStr, OsString};
use std::io::{self, ErrorKind};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// `$NOTIFY_SOCKET` as `init` found it (`None`: unset or empty).
static SOCKET: OnceLock<Option<OsString>> = OnceLock::new();
/// Set by the first failed send, which is the only one logged.
static LOGGED: AtomicBool = AtomicBool::new(false);

/// Moves `$NOTIFY_SOCKET` from the environment into this module. Call it before any thread exists; without it
/// [`ready`] and [`stopping`] do nothing. Idempotent.
pub fn init() {
    SOCKET.get_or_init(|| {
        let socket = std::env::var_os("NOTIFY_SOCKET");
        if socket.is_some() {
            // SAFETY: `init` runs first in `main`, before the process starts any thread (it is called before argument
            // parsing, Vulkan, XRT or the writer threads), so nothing can read the environment concurrently.
            unsafe { std::env::remove_var("NOTIFY_SOCKET") };
        }
        socket.filter(|s| !s.is_empty())
    });
}

/// `READY=1`: start-up is complete (the unit turns `active`).
pub fn ready() {
    notify("READY=1");
}

/// `STOPPING=1`: the service has begun to shut down.
pub fn stopping() {
    notify("STOPPING=1");
}

fn notify(msg: &str) {
    let Some(Some(socket)) = SOCKET.get() else { return };
    if let Err(e) = send(socket, msg)
        && !LOGGED.swap(true, Ordering::Relaxed)
    {
        eprintln!("clearvideo: sending {msg} to systemd failed ({e}); not retried, not fatal");
    }
}

/// One datagram to `socket`: an absolute path, or `@name` for the Linux abstract namespace (what systemd sets).
fn send(socket: &OsStr, msg: &str) -> io::Result<()> {
    let sock = UnixDatagram::unbound()?;
    match socket.as_bytes().split_first() {
        Some((b'@', name)) => sock.send_to_addr(msg.as_bytes(), &SocketAddr::from_abstract_name(name)?)?,
        Some((b'/', _)) => sock.send_to(msg.as_bytes(), Path::new(socket))?,
        _ => return Err(io::Error::new(ErrorKind::InvalidInput, format!("unsupported NOTIFY_SOCKET {socket:?}"))),
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn recv(sock: &UnixDatagram) -> String {
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut buf = [0u8; 64];
        let n = sock.recv(&mut buf).expect("no datagram arrived");
        String::from_utf8(buf[..n].to_vec()).unwrap()
    }

    #[test]
    fn a_path_socket_gets_the_message() {
        let path = std::env::temp_dir().join(format!("clearvideo-notify-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let server = UnixDatagram::bind(&path).unwrap();
        let sent = send(path.as_os_str(), "READY=1");
        std::fs::remove_file(&path).unwrap();
        sent.unwrap();
        assert_eq!(recv(&server), "READY=1");
    }

    #[test]
    fn an_abstract_socket_gets_the_message() {
        // The name is exactly what follows the `@`: no NUL padding, as systemd and sd_notify(3) count it.
        let name = format!("clearvideo-notify-test-{}", std::process::id());
        let server = UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(&name).unwrap()).unwrap();
        send(OsStr::new(&format!("@{name}")), "STOPPING=1").unwrap();
        assert_eq!(recv(&server), "STOPPING=1");
    }

    #[test]
    fn an_address_that_is_neither_a_path_nor_abstract_is_an_error_not_a_panic() {
        assert_eq!(send(OsStr::new("relative.sock"), "READY=1").unwrap_err().kind(), ErrorKind::InvalidInput);
        assert!(send(OsStr::new("/nonexistent-dir/notify"), "READY=1").is_err());
    }
}
