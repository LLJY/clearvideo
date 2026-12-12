//! Optional hands context: its lifecycle and failures never change the resident or segmentation contexts.
use super::*;
use crate::hands::{Hand, Palm, SamplePlan, decode_landmarks, decode_palms, palm_coeffs};
use cv_npu::{Hands, HandsLib, LandmarkOutput, PALM_ANCHORS, PALM_BOX_VALUES};
use cv_pre::{HAND_INPUT_BYTES, PALM_INPUT_BYTES};

pub(super) struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

pub(super) struct Inputs {
    pub palm: Buffer,
    pub crops: [Buffer; 2],
}

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub palms: [Option<Palm>; 2],
    pub hands: [Option<Hand>; 2],
    pub palm_ms: Option<f32>,
    pub landmark_ms: [Option<f32>; 2],
}

struct Shared {
    lib: HandsLib,
    link: Arc<Mutex<NpuLink>>,
    input: Mutex<Inputs>,
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    want: bool,
    ready: bool,
    attempts: u64,
    error: Option<String>,
    generation: u64,
    job: Job,
    result: Option<Result<Sample>>,
    exit: bool,
}

enum Job {
    Idle,
    Run(SamplePlan),
    Done,
}

impl Worker {
    pub fn new(gpu: &Gpu, lib: HandsLib, link: Arc<Mutex<NpuLink>>) -> Result<Self> {
        let shared = Arc::new(Shared {
            lib,
            link,
            input: Mutex::new(Inputs {
                palm: gpu.buffer(PALM_INPUT_BYTES, Mem::Readback)?,
                crops: [gpu.buffer(HAND_INPUT_BYTES, Mem::Readback)?, gpu.buffer(HAND_INPUT_BYTES, Mem::Readback)?],
            }),
            state: Mutex::new(State {
                want: false,
                ready: false,
                attempts: 0,
                error: None,
                generation: 0,
                job: Job::Idle,
                result: None,
                exit: false,
            }),
            changed: Condvar::new(),
        });
        let work = shared.clone();
        let thread =
            signals::blocked(|| std::thread::Builder::new().name("cv-hands".into()).spawn(move || work.serve()))
                .context("could not start the hands thread")?;
        Ok(Self { shared, thread: Some(thread) })
    }

    pub fn want(&self, want: bool) {
        let mut s = self.shared.state.lock().unwrap();
        if s.want != want {
            s.want = want;
            self.shared.changed.notify_all();
        }
    }

    pub fn ready(&self) -> bool {
        self.shared.state.lock().unwrap().ready
    }
    pub fn wanted(&self) -> bool {
        self.shared.state.lock().unwrap().want
    }
    pub fn input(&self) -> MutexGuard<'_, Inputs> {
        self.shared.input.lock().unwrap()
    }

    pub fn start(&self, plan: SamplePlan) {
        self.shared.state.lock().unwrap().job = Job::Run(plan);
        self.shared.changed.notify_all();
    }

    pub fn join(&self) -> Result<Result<Sample>> {
        let s = self.shared.state.lock().unwrap();
        let (mut s, wait) =
            self.shared.changed.wait_timeout_while(s, JOIN_TIMEOUT, |s| matches!(s.job, Job::Run(_))).unwrap();
        ensure!(!wait.timed_out(), "NPU hands did not return within {JOIN_TIMEOUT:?}");
        match std::mem::replace(&mut s.job, Job::Idle) {
            Job::Done => Ok(s.result.take().expect("completed job has a result")),
            _ => unreachable!("sample waits for its job"),
        }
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
        let mut s = self.shared.state.lock().unwrap();
        let running = matches!(s.job, Job::Run(_));
        s.exit = true;
        drop(s);
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take()
            && !running
        {
            let _ = thread.join();
        }
    }
}

impl Shared {
    fn serve(&self) {
        let mut handle: Option<Hands> = None;
        let (mut retry_at, mut backoff) = (Instant::now(), NPU_RETRY_FIRST);
        let mut boxes = vec![0i16; PALM_BOX_VALUES];
        let mut logits = [0i16; PALM_ANCHORS];
        let mut fboxes = Box::new([[0f32; 18]; PALM_ANCHORS]);
        let mut flogits = [0f32; PALM_ANCHORS];
        let scales = self.lib.scales();
        let mut raw = LandmarkOutput::default();
        let mut s = self.state.lock().unwrap();
        while !s.exit {
            if let Job::Run(plan) = s.job {
                drop(s);
                let result = (|| -> Result<Sample> {
                    let h = handle.as_mut().context("NPU hands has no open handle")?;
                    let mut input = self.input.lock().unwrap();
                    // One lock across the whole sample; no foreign dispatch can split its palm/crop sequence.
                    let _link = self.link.lock().unwrap();
                    let mut sample = Sample::default();
                    if plan.search {
                        let t = Instant::now();
                        h.palm(input.palm.mapped(), &mut boxes, &mut logits)?;
                        sample.palm_ms = Some(t.elapsed().as_secs_f32() * 1e3);
                        for (dst, src) in fboxes.iter_mut().flatten().zip(&boxes) {
                            *dst = f32::from(*src) * scales[0];
                        }
                        for (dst, src) in flogits.iter_mut().zip(&logits) {
                            *dst = f32::from(*src) * scales[1];
                        }
                        sample.palms = decode_palms(&fboxes, &flogits, palm_coeffs(WIDTH, HEIGHT));
                    }
                    for (i, crop) in plan.crops().iter().enumerate() {
                        let t = Instant::now();
                        h.landmark(input.crops[i].mapped(), &mut raw)?;
                        sample.landmark_ms[i] = Some(t.elapsed().as_secs_f32() * 1e3);
                        sample.hands[i] = Some(decode_landmarks(&raw.points, raw.presence, crop.coeffs));
                    }
                    Ok(sample)
                })();
                if result.is_err() {
                    handle = None;
                }
                s = self.state.lock().unwrap();
                match &result {
                    Ok(_) => {
                        if s.error.take().is_some() {
                            s.generation += 1;
                        }
                        backoff = NPU_RETRY_FIRST;
                    }
                    Err(e) => {
                        s.failed(e);
                        retry_at = Instant::now() + backoff;
                        backoff = (backoff * 2).min(NPU_RETRY_MAX);
                    }
                }
                s.ready = handle.is_some();
                s.result = Some(result);
                s.job = Job::Done;
                self.changed.notify_all();
            } else if s.want && handle.is_none() {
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
                    Ok(h) => {
                        handle = Some(h);
                        s.ready = true;
                    }
                    Err(e) => {
                        s.failed(&e);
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
                if s.error.take().is_some() {
                    s.generation += 1;
                }
                (retry_at, backoff) = (Instant::now(), NPU_RETRY_FIRST);
                if !s.want && !s.exit {
                    s = self.changed.wait(s).unwrap();
                }
            } else {
                s = self.changed.wait(s).unwrap();
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Pending {
    pub frame: u64,
    pub t: u64,
    pub plan: SamplePlan,
    pub faces: Faces,
}

pub(super) fn complete(
    tracker: &mut crate::hands::Tracker,
    scalars: &mut HandsScalars,
    pending: Pending,
    sample: Option<Sample>,
) -> Result<()> {
    let Pending { frame, t, plan, faces } = pending;
    scalars.observed_frame = Some(frame);
    scalars.observed_plan = Some(plan);
    scalars.faces = faces;
    let mut rects = [[0.0; 4]; FACE_SLOTS];
    for (dst, face) in rects.iter_mut().zip(faces.as_slice()) {
        *dst = face.rect.map(f64::from);
    }
    if let Some(s) = sample {
        let mut palms = [Palm::default(); 2];
        let mut n = 0;
        for palm in s.palms.into_iter().flatten() {
            palms[n] = palm;
            n += 1;
        }
        let empty = Hand { points: [[0.0; 3]; 21], presence: 0.0 };
        let mut obs = [(0, &empty); 2];
        let mut m = 0;
        for (i, hand) in s.hands.iter().enumerate() {
            if let Some(hand) = hand {
                obs[m] = (plan.crops[i].id, hand);
                m += 1;
                scalars.presence[i] = Some(hand.presence);
                scalars.gesture[i] = crate::hands::gesture(&hand.points);
            }
        }
        scalars.event = tracker.update(t, &palms[..n], &obs[..m], &rects[..faces.len()], false)?;
        scalars.palm_ms = s.palm_ms;
        scalars.landmark_ms = s.landmark_ms;
    } else {
        tracker.update(t, &[], &[], &rects[..faces.len()], true)?;
    }
    scalars.tracks = [None; 2];
    for (dst, src) in scalars.tracks.iter_mut().zip(tracker.tracks()) {
        *dst = Some(*src);
    }
    Ok(())
}

/// Fixed slots, source-time age, and an event-derived seed: replay never depends on worker or wall-clock timing.
#[derive(Default)]
pub(super) struct Effects([Option<crate::hands::Reaction>; cv_post::REACTION_SLOTS]);

impl Effects {
    pub fn frame(&mut self, t: u64, event: Option<crate::hands::Reaction>) -> ([cv_post::Reaction; 2], usize) {
        for slot in &mut self.0 {
            if slot.is_some_and(|e| t.saturating_sub(e.t) as f64 * 1e-9 >= f64::from(cv_post::REACTION_DURATION_S)) {
                *slot = None;
            }
        }
        if let Some(event) = event {
            let slot = self
                .0
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| usize::from(self.0[1].unwrap().t < self.0[0].unwrap().t));
            self.0[slot] = Some(event);
        }
        let mut out =
            [cv_post::Reaction { kind: cv_post::ReactionKind::ThumbsUp, anchor_px: [0.0; 2], age_s: 0.0, seed: 0 }; 2];
        let mut n = 0;
        for e in self.0.iter().flatten() {
            use crate::hands::ReactionKind as H;
            use cv_post::ReactionKind as P;
            let kind = match e.kind {
                H::ThumbsUp => P::ThumbsUp,
                H::ThumbsDown => P::ThumbsDown,
                H::Balloons => P::Balloons,
                H::Fireworks => P::Fireworks,
                H::Rain => P::Rain,
                H::Confetti => P::Confetti,
                H::Hearts => P::Hearts,
                H::Lasers => P::Lasers,
            };
            let mut seed = e.t ^ ((e.kind as u64) << 56);
            seed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            seed = (seed ^ (seed >> 27)).wrapping_mul(0x94d049bb133111eb);
            out[n] = cv_post::Reaction {
                kind,
                anchor_px: [e.x as f32, e.y as f32],
                age_s: t.saturating_sub(e.t) as f32 * 1e-9,
                seed: (seed ^ (seed >> 31)) as u32,
            };
            n += 1;
        }
        (out, n)
    }
}

impl State {
    fn failed(&mut self, error: &anyhow::Error) {
        if self.error.is_none() {
            eprintln!("clearvideo: {error:#}; reactions paused, retrying hands with backoff");
        }
        self.error = Some(format!("{error:#}"));
        self.generation += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hands::{Reaction, ReactionKind};

    #[test]
    fn look_reload_does_not_open_hands_outside_a_session() {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let data = std::fs::read(home.join(".cache/clearvideo/golden/20261206-143831/20261206-143831.mjpeg")).unwrap();
        let packets = cv_gpu::split_mjpeg(&data).unwrap();
        let gpu = Gpu::new().unwrap();
        let mut pipe = Pipeline::new(&gpu, true).unwrap();
        let look = Look { reactions: Reactions::On, ..Look::default() };
        pipe.set_look(&look);
        {
            let worker = pipe.enhance.as_ref().unwrap().hands.as_ref().expect("staged hands and atlas");
            let state = worker.shared.state.lock().unwrap();
            assert!(!state.want && !state.ready, "startup look must leave the hands context closed");
            assert_eq!(state.attempts, 0, "startup look must not attempt an open");
        }
        let mut rgb = cv_gpu::Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
        pipe.process(&gpu, packets[0], 0, PackOut::Rgb8(&mut rgb)).unwrap();
        let attempts = {
            let worker = pipe.enhance.as_ref().unwrap().hands.as_ref().unwrap();
            let state = worker.shared.state.lock().unwrap();
            assert!(state.want, "the first frame must request hands activation");
            let (state, wait) = worker.shared.changed.wait_timeout_while(state, JOIN_TIMEOUT, |s| !s.ready).unwrap();
            assert!(!wait.timed_out(), "first-frame activation must open hands");
            assert!(state.attempts > 0);
            state.attempts
        };
        pipe.end_session();
        pipe.set_look(&look);
        {
            let worker = pipe.enhance.as_ref().unwrap().hands.as_ref().unwrap();
            let state = worker.shared.state.lock().unwrap();
            assert!(!state.want, "idle SIGHUP must not reactivate hands");
            let (state, _) =
                worker.shared.changed.wait_timeout_while(state, Duration::from_secs(1), |s| s.ready).unwrap();
            assert!(!state.ready && !state.want, "the ended session must leave hands closed");
            assert_eq!(state.attempts, attempts, "idle SIGHUP must not reopen hands");
        }
        pipe.set_look(&look);
        let worker = pipe.enhance.as_ref().unwrap().hands.as_ref().unwrap();
        let state = worker.shared.state.lock().unwrap();
        assert!(!state.want && !state.ready, "further idle reloads must keep hands closed");
        assert_eq!(state.attempts, attempts);
    }

    /// Run under quiet.sh and the hardware lock: bounded unpaced offline replays at every supported rate.
    #[test]
    #[ignore = "serial hardware timing gate"]
    fn profile_hands_pipeline() {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let data = std::fs::read(home.join(".local/share/clearvideo/clips/gestures.mjpeg")).unwrap();
        let packets = cv_gpu::split_mjpeg(&data).unwrap();
        // The parity replay has no tracks throughout 2221..2445. Align the slice to the 2 Hz search grid.
        let idle = &packets[2235..2415];
        let gpu = Gpu::new().unwrap();
        let modes = [("off", 0), ("5hz", 5), ("10hz", 10), ("15hz", 15), ("two", 10), ("idle_off", 0), ("idle_on", 10)];
        let mut medians = [0.0; 7];
        let selected = std::env::var("CLEARVIDEO_TIMING_CASES").unwrap_or_default();
        for ((mode, rate), median) in modes.into_iter().zip(&mut medians) {
            if !selected.is_empty() && !selected.split(',').any(|case| case == mode) {
                continue;
            }
            let mut pipe = Pipeline::new(&gpu, true).unwrap();
            let mut look =
                Look { reactions: if rate == 0 { Reactions::Off } else { Reactions::On }, ..Look::default() };
            if rate > 0 {
                look.reactions_rate =
                    toml::from_str::<Look>(&format!("reactions_rate = {rate}")).unwrap().reactions_rate;
            }
            pipe.set_look(&look);
            pipe.settle();
            let mut rgb = cv_gpu::Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
            let mut groups: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::with_capacity(300));
            let mut sharpen: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(300));
            let source = if mode.starts_with("idle") { idle } else { &packets };
            let mut previous_sample = false;
            for i in 0..300 {
                let jpeg = source[i % source.len()];
                let t = crate::face::frame_ns(i as u64);
                if mode == "two" && i >= 30 {
                    let e = pipe.enhance.as_mut().unwrap();
                    e.effects = Effects::default();
                    for kind in [ReactionKind::Hearts, ReactionKind::Confetti] {
                        e.effects.frame(t, Some(Reaction { kind, x: 960.0, y: 540.0, t: t - 500_000_000 }));
                    }
                }
                let start = Instant::now();
                pipe.process(&gpu, jpeg, t, PackOut::Rgb8(&mut rgb)).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let h = pipe.enhance.as_ref().unwrap().hand_scalars;
                let after_sample = previous_sample;
                previous_sample = h.sampled;
                if i < 30 {
                    continue;
                }
                if mode.starts_with("idle") {
                    assert!(pipe.enhance.as_ref().unwrap().hand_tracker.tracks().is_empty());
                }
                groups[6 + usize::from(!after_sample)].push(ms);
                groups[0].push(ms);
                groups[1 + usize::from(h.sampled)].push(ms);
                if h.search && h.plan.is_some_and(|p| p.count == 2) {
                    groups[3].push(ms);
                }
                if h.active > 0 {
                    groups[3 + h.active].push(ms);
                }
                sharpen[h.active].push(f64::from(pipe.timings().post.unwrap().sharpen));
            }
            for (name, values) in
                ["all", "unsampled", "sampled", "reacquire", "effect1", "effect2", "after_sample", "other"]
                    .into_iter()
                    .zip(&mut groups)
            {
                if values.is_empty() {
                    continue;
                }
                values.sort_by(f64::total_cmp);
                let p50 = values[values.len() / 2];
                let p99 = values[(values.len() * 99 / 100).min(values.len() - 1)];
                println!("TIMING mode={mode} {name} n={} p50={p50:.6} p99={p99:.6} ms", values.len());
                if name == "all" {
                    *median = p50;
                }
                assert!(p99 < 33.0, "{mode}/{name} p99 {p99} ms");
            }
            for (active, values) in sharpen.iter_mut().enumerate() {
                if values.is_empty() {
                    continue;
                }
                values.sort_by(f64::total_cmp);
                println!(
                    "GPU mode={mode} effects={active} n={} p50={:.6} p99={:.6} ms",
                    values.len(),
                    values[values.len() / 2],
                    values[(values.len() * 99 / 100).min(values.len() - 1)]
                );
            }
        }
        println!(
            "TIMING 10hz p50 delta={:.6} ms; idle delta={:.6} ms",
            medians[2] - medians[0],
            medians[6] - medians[5]
        );
        if medians[0] > 0.0 && medians[2] > 0.0 {
            assert!(medians[2] - medians[0] <= 0.6, "10 Hz p50 regression: {medians:?}");
        }
        if medians[5] > 0.0 && medians[6] > 0.0 {
            assert!(medians[6] - medians[5] <= 0.1, "idle search p50 regression: {medians:?}");
        }
    }

    #[test]
    fn effects_age_expire_and_keep_their_seed_when_slots_change() {
        let event = Reaction { kind: ReactionKind::Hearts, x: 123.25, y: 456.5, t: 1_000_000_000 };
        let mut effects = Effects::default();
        let (first, n) = effects.frame(event.t, Some(event));
        assert_eq!(n, 1);
        assert_eq!(first[0].anchor_px, [123.25, 456.5]);
        let (aged, n) = effects.frame(event.t + 500_000_000, None);
        assert_eq!(n, 1);
        assert_eq!((aged[0].age_s, aged[0].seed), (0.5, first[0].seed));
        let second = Reaction { t: event.t + 1_000_000_000, ..event };
        assert_eq!(effects.frame(second.t, Some(second)).1, 2);
        let (survivor, n) = effects.frame(event.t + 2_500_000_000, None);
        assert_eq!(n, 1);
        assert_eq!(survivor[0].age_s, 1.5);
        let mut replay = Effects::default();
        assert_eq!(replay.frame(second.t, Some(second)).0[0].seed, survivor[0].seed);
        assert_eq!(effects.frame(second.t + 2_500_000_000, None).1, 0);
    }
}
