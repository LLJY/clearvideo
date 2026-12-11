//! The engine's one-line status files for clearvideo-tray, in `$XDG_RUNTIME_DIR/clearvideo/`.
//!
//! `state` ([`State`]):
//! - `idle`: running, no consumer, camera closed;
//! - `streaming`: a consumer is attached;
//! - `error <short message>`: a failure (NPU down, camera unopenable, a fatal error on the way out).
//!
//! `background` ([`BackgroundState`]), whether background blur and replacement can work. An engine with background
//! support writes it at every start, once the NPU is open and before it reports READY=1 to systemd (before any
//! stream), so the tray reads an active unit without the file as an engine that predates background support:
//! - `available`: the NPU build has person segmentation (the shim exports `cvv_seg_*` and the design files are
//!   there: decided when the engine loads the shim at start, without opening a segmentation handle), and no
//!   segmentation error is being retried;
//! - `unavailable <reason>`: it has not, or the engine runs without enhancement (decided at start, for the whole run):
//!   the tray greys out Blur and Image;
//! - `error <reason>`: opening or running segmentation failed and is retried with backoff; meanwhile a background
//!   mode treats the whole frame as background. `available` again once a segmentation call works (a handle that
//!   opens is not enough), or as soon as no segmentation is wanted (the background off, or no stream).
//!
//! Each is written atomically (a temp file, then rename) and only when its line changes, so asking for the current
//! state every frame costs a comparison and no allocation. Removed on a clean exit; a fatal exit leaves its last
//! lines for the tray.

use std::fmt::{self, Write as _};
use std::fs;
use std::io::Write;
use std::path::PathBuf;

/// Longest message kept (bytes, cut at a character boundary).
const MAX_MESSAGE: usize = 120;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State<'a> {
    Idle,
    Streaming,
    Error(&'a str),
}

/// The `background` file's line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackgroundState<'a> {
    Available,
    Unavailable(&'a str),
    Error(&'a str),
}

/// `prefix` and the message as one line: bounded to `MAX_MESSAGE` bytes, control characters (newlines) as spaces.
fn with_message(f: &mut fmt::Formatter<'_>, prefix: &str, msg: &str) -> fmt::Result {
    f.write_str(prefix)?;
    let mut room = MAX_MESSAGE;
    for c in msg.trim().chars() {
        if c.len_utf8() > room {
            break;
        }
        room -= c.len_utf8();
        f.write_char(if c.is_control() { ' ' } else { c })?;
    }
    Ok(())
}

/// The `state` file's line.
impl fmt::Display for State<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            State::Idle => f.write_str("idle"),
            State::Streaming => f.write_str("streaming"),
            State::Error(msg) => with_message(f, "error ", msg),
        }
    }
}

impl fmt::Display for BackgroundState<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackgroundState::Available => f.write_str("available"),
            BackgroundState::Unavailable(reason) => with_message(f, "unavailable ", reason),
            BackgroundState::Error(reason) => with_message(f, "error ", reason),
        }
    }
}

/// Whether `state` renders as exactly `line`, compared as it is formatted: no allocation.
fn renders_as(state: &impl fmt::Display, line: &str) -> bool {
    struct Rest<'a>(Option<&'a str>);
    impl fmt::Write for Rest<'_> {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            self.0 = self.0.and_then(|rest| rest.strip_prefix(s));
            Ok(())
        }
    }
    let mut rest = Rest(Some(line));
    let _ = write!(rest, "{state}");
    rest.0 == Some("")
}

/// One status file.
pub struct StateFile {
    /// None: no runtime directory, nothing is written.
    path: Option<PathBuf>,
    /// The line last written (or attempted).
    last: Option<String>,
}

/// `$XDG_RUNTIME_DIR/clearvideo/<name>` (None without `XDG_RUNTIME_DIR`).
fn runtime_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(|d| PathBuf::from(d).join("clearvideo").join(name))
}

impl StateFile {
    /// `$XDG_RUNTIME_DIR/clearvideo/state` (None without `XDG_RUNTIME_DIR`).
    pub fn default_path() -> Option<PathBuf> {
        runtime_path("state")
    }

    /// `$XDG_RUNTIME_DIR/clearvideo/background` (None without `XDG_RUNTIME_DIR`).
    pub fn background_path() -> Option<PathBuf> {
        runtime_path("background")
    }

    /// `$XDG_RUNTIME_DIR/clearvideo/reactions` (None without `XDG_RUNTIME_DIR`).
    pub fn reactions_path() -> Option<PathBuf> {
        runtime_path("reactions")
    }

    pub fn new(path: Option<PathBuf>) -> StateFile {
        StateFile { path, last: None }
    }

    /// Publishes `state`'s line ([`State`], [`BackgroundState`]) unless it is the one already published (no
    /// allocation then). A failed write is logged once and not retried until the line changes: a status file never
    /// stops the engine.
    pub fn set(&mut self, state: impl fmt::Display) {
        if self.path.is_none() || self.last.as_deref().is_some_and(|l| renders_as(&state, l)) {
            return;
        }
        let line = self.last.insert(state.to_string());
        if let Err(e) = write(self.path.as_ref().expect("checked above"), line) {
            eprintln!("clearvideo: cannot write the status file {}: {e}", self.path.as_ref().unwrap().display());
        }
    }

    /// Clean exit: the file goes away (a missing file means "no engine running").
    pub fn remove(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
        self.last = None;
    }
}

fn write(path: &std::path::Path, line: &str) -> std::io::Result<()> {
    fs::create_dir_all(path.parent().expect("a status file has a directory"))?;
    let tmp = path.with_extension("tmp");
    let mut f = fs::File::create(&tmp)?;
    writeln!(f, "{line}")?;
    drop(f);
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("cv-state-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn read(path: &std::path::Path) -> String {
        fs::read_to_string(path).unwrap()
    }

    #[test]
    fn transitions_are_written_one_line_each_and_the_directory_is_created() {
        let d = dir("transitions");
        let path = d.join("run/clearvideo/state");
        let mut s = StateFile::new(Some(path.clone()));
        assert!(!path.exists(), "nothing is written before the first state");
        for (state, line) in [
            (State::Idle, "idle\n"),
            (State::Streaming, "streaming\n"),
            (State::Error("NPU unavailable"), "error NPU unavailable\n"),
            (State::Streaming, "streaming\n"),
            (State::Idle, "idle\n"),
        ] {
            s.set(state);
            assert_eq!(read(&path), line);
        }
        let leftovers: Vec<_> = fs::read_dir(path.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(leftovers, ["state"], "the temp file is renamed away");
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn an_unchanged_state_is_not_rewritten() {
        let d = dir("dedupe");
        let path = d.join("state");
        let mut s = StateFile::new(Some(path.clone()));
        for state in [State::Streaming, State::Error("camera: busy"), State::Idle] {
            s.set(state);
            let inode = fs::metadata(&path).unwrap().ino();
            for _ in 0..3 {
                s.set(state);
            }
            assert_eq!(fs::metadata(&path).unwrap().ino(), inode, "{state:?} rewritten");
        }
        // Another message is a transition.
        s.set(State::Error("a"));
        let inode = fs::metadata(&path).unwrap().ino();
        s.set(State::Error("b"));
        assert_ne!(fs::metadata(&path).unwrap().ino(), inode);
        assert_eq!(read(&path), "error b\n");
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn an_error_message_is_one_bounded_line() {
        let d = dir("message");
        let path = d.join("state");
        let mut s = StateFile::new(Some(path.clone()));
        s.set(State::Error("first line\nsecond\tline\r\n"));
        assert_eq!(read(&path), "error first line second line\n");
        let long = "é".repeat(200);
        s.set(State::Error(&long));
        let line = read(&path);
        assert!(line.starts_with("error é") && line.ends_with("é\n"), "{line}");
        assert!(line.trim_end().len() <= "error ".len() + MAX_MESSAGE);
        // The same long message again is still the current state.
        let inode = fs::metadata(&path).unwrap().ino();
        s.set(State::Error(&long));
        assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn remove_deletes_the_file_and_a_later_state_writes_it_again() {
        let d = dir("remove");
        let path = d.join("state");
        let mut s = StateFile::new(Some(path.clone()));
        s.set(State::Idle);
        s.remove();
        assert!(!path.exists());
        s.remove(); // already gone
        s.set(State::Idle);
        assert_eq!(read(&path), "idle\n");
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn without_a_path_or_with_an_unwritable_one_nothing_breaks() {
        let mut none = StateFile::new(None);
        none.set(State::Streaming);
        none.remove();
        // A regular file where the directory should be.
        let d = dir("unwritable");
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("blocker"), "x").unwrap();
        let mut s = StateFile::new(Some(d.join("blocker/state")));
        s.set(State::Idle);
        s.set(State::Idle);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn capability_files_have_three_lines_and_are_written_on_change_only() {
        for name in ["background", "reactions"] {
            let d = dir(name);
            let path = d.join(name);
            let mut s = StateFile::new(Some(path.clone()));
            for (state, line) in [
                (BackgroundState::Available, "available\n"),
                (
                    BackgroundState::Error("NPU segmentation open failed:\nbusy"),
                    "error NPU segmentation open failed: busy\n",
                ),
                (BackgroundState::Available, "available\n"),
                (
                    BackgroundState::Unavailable("the NPU build has no seg/longpipe.xclbin"),
                    "unavailable the NPU build has no seg/longpipe.xclbin\n",
                ),
            ] {
                s.set(state);
                assert_eq!(read(&path), line);
                let inode = fs::metadata(&path).unwrap().ino();
                s.set(state);
                assert_eq!(fs::metadata(&path).unwrap().ino(), inode, "{state:?} rewritten");
            }
            // A message that only shares a prefix with the last line is a change.
            s.set(BackgroundState::Unavailable("the NPU build"));
            assert_eq!(read(&path), "unavailable the NPU build\n");
            s.remove();
            assert!(!path.exists());
            fs::remove_dir_all(d).unwrap();
        }
    }
}
