//! `$XDG_RUNTIME_DIR/clearvideo/state`: the engine's state for clearvideo-tray, one line:
//!
//! - `idle`: running, no consumer, camera closed;
//! - `streaming`: a consumer is attached;
//! - `error <short message>`: a failure (NPU down, camera unopenable, a fatal error on the way out).
//!
//! Written atomically (a temp file, then rename) and only when the state changes, so asking for the current state
//! every frame costs a comparison. Removed on a clean exit; a fatal exit leaves its `error` line for the tray.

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

pub struct StateFile {
    /// None: no runtime directory, nothing is written.
    path: Option<PathBuf>,
    /// The state last written (or attempted).
    last: Option<Owned>,
}

#[derive(PartialEq, Eq)]
enum Owned {
    Idle,
    Streaming,
    Error(String),
}

impl Owned {
    fn is(&self, state: State<'_>) -> bool {
        match (self, state) {
            (Owned::Idle, State::Idle) | (Owned::Streaming, State::Streaming) => true,
            (Owned::Error(m), State::Error(n)) => m == n,
            _ => false,
        }
    }
}

impl StateFile {
    /// `$XDG_RUNTIME_DIR/clearvideo/state` (None without `XDG_RUNTIME_DIR`).
    pub fn default_path() -> Option<PathBuf> {
        std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()).map(|d| PathBuf::from(d).join("clearvideo/state"))
    }

    pub fn new(path: Option<PathBuf>) -> StateFile {
        StateFile { path, last: None }
    }

    /// Publishes `state` unless it is the one already published (no allocation then). A failed write is logged once
    /// and not retried until the state changes: the state file never stops the engine.
    pub fn set(&mut self, state: State<'_>) {
        if self.path.is_none() || self.last.as_ref().is_some_and(|l| l.is(state)) {
            return;
        }
        self.last = Some(match state {
            State::Idle => Owned::Idle,
            State::Streaming => Owned::Streaming,
            State::Error(m) => Owned::Error(m.to_owned()),
        });
        if let Err(e) = self.write(&line(state)) {
            eprintln!("clearvideo: cannot write the state file {}: {e}", self.path.as_ref().unwrap().display());
        }
    }

    fn write(&self, line: &str) -> std::io::Result<()> {
        let path = self.path.as_ref().expect("checked by set");
        fs::create_dir_all(path.parent().expect("the state file has a directory"))?;
        let tmp = path.with_extension("tmp");
        let mut f = fs::File::create(&tmp)?;
        writeln!(f, "{line}")?;
        drop(f);
        fs::rename(&tmp, path).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
    }

    /// Clean exit: the file goes away (a missing file means "no engine running").
    pub fn remove(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
        self.last = None;
    }
}

/// The file's line for `state`: one line, an error message bounded to `MAX_MESSAGE` bytes with control characters
/// (newlines) turned into spaces.
fn line(state: State<'_>) -> String {
    match state {
        State::Idle => "idle".into(),
        State::Streaming => "streaming".into(),
        State::Error(msg) => {
            let mut out = String::from("error ");
            let mut room = MAX_MESSAGE;
            for c in msg.trim().chars() {
                if c.len_utf8() > room {
                    break;
                }
                room -= c.len_utf8();
                out.push(if c.is_control() { ' ' } else { c });
            }
            out
        }
    }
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
}
