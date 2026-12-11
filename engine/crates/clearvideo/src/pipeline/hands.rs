//! Optional hands context: its lifecycle and failures never change the resident or segmentation contexts.
use super::*;
use cv_npu::{Hands, HandsLib};

pub(super) struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

struct Shared {
    lib: HandsLib,
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    want: bool,
    ready: bool,
    attempts: u64,
    error: Option<String>,
    generation: u64,
    exit: bool,
}

impl Worker {
    pub fn new(lib: HandsLib) -> Result<Self> {
        let shared = Arc::new(Shared {
            lib,
            state: Mutex::new(State {
                want: false, ready: false, attempts: 0, error: None, generation: 0, exit: false,
            }),
            changed: Condvar::new(),
        });
        let work = shared.clone();
        let thread = signals::blocked(|| std::thread::Builder::new().name("cv-hands".into()).spawn(move || work.serve()))
            .context("could not start the hands thread")?;
        Ok(Self { shared, thread: Some(thread) })
    }

    pub fn want(&self, want: bool) {
        self.shared.state.lock().unwrap().want = want;
        self.shared.changed.notify_all();
    }

    pub fn settle(&self) {
        let mut s = self.shared.state.lock().unwrap();
        let attempts = s.attempts;
        s.want = true;
        self.shared.changed.notify_all();
        drop(self.shared.changed.wait_while(s, |s| !s.ready && s.attempts == attempts).unwrap());
    }

    pub fn sync_error(&self, copy: &mut (u64, Option<String>)) {
        let s = self.shared.state.lock().unwrap();
        if copy.0 != s.generation {
            *copy = (s.generation, s.error.clone());
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().exit = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Shared {
    fn serve(&self) {
        let mut handle: Option<Hands> = None;
        let (mut retry_at, mut backoff) = (Instant::now(), NPU_RETRY_FIRST);
        let mut s = self.state.lock().unwrap();
        while !s.exit {
            if s.want && handle.is_none() {
                let now = Instant::now();
                if now < retry_at {
                    s = self.changed.wait_timeout(s, retry_at - now).unwrap().0;
                    continue;
                }
                drop(s);
                let opened = Hands::open(&self.lib);
                s = self.state.lock().unwrap();
                s.attempts += 1;
                match opened {
                    Ok(h) => { handle = Some(h); s.ready = true; }
                    Err(e) => {
                        s.error = Some(format!("{e:#}"));
                        s.generation += 1;
                        retry_at = Instant::now() + backoff;
                        backoff = (backoff * 2).min(NPU_RETRY_MAX);
                    }
                }
                self.changed.notify_all();
            } else if !s.want {
                s.ready = false;
                drop(s);
                handle = None;
                s = self.state.lock().unwrap();
                if s.error.take().is_some() { s.generation += 1; }
                (retry_at, backoff) = (Instant::now(), NPU_RETRY_FIRST);
                if !s.want && !s.exit { s = self.changed.wait(s).unwrap(); }
            } else {
                s = self.changed.wait(s).unwrap();
            }
        }
    }
}
