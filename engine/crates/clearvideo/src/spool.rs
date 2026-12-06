//! A file written through a pre-allocated ring of slots and a writer thread: how `run --record` and `run --stats`
//! keep file I/O (page-cache writeback throttling, a busy disk, a sync) off the frame thread.
//!
//! The frame thread fills a free slot ([`Spool::push`], [`Spool::push_with`]); it never touches the file and never
//! allocates. An item that finds every slot busy, does not fit a slot, comes with or after a failed write, or is
//! still queued when the engine exits is left out of the file, never out of the stream, and counted in
//! [`Spool::dropped`]. A failed write cuts the file back to the last whole item, so what was written stays readable.

use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// At engine exit the writer gets this long to write the backlog; whatever is left is dropped and counted.
pub const EXIT_DRAIN: Duration = Duration::from_millis(500);
/// ... and the engine waits at most this much longer for it to finish (a write, sync or close in progress is not
/// waited out).
const EXIT_GRACE: Duration = Duration::from_millis(300);

/// A spool's ring size, and its names for the writer thread and the messages.
pub struct Spec {
    pub thread: &'static str,
    /// The file in messages: "the recording".
    pub what: &'static str,
    /// Its items in messages: "packets".
    pub unit: &'static str,
    pub slots: usize,
    pub slot_bytes: usize,
}

/// The writer's file; tests stand in a full disk.
trait Sink: Send + 'static {
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()>;
    fn truncate(&mut self, len: u64) -> io::Result<()>;
    fn sync(&mut self) -> io::Result<()>;
}

impl Sink for File {
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        Write::write_all(self, buf)
    }
    fn truncate(&mut self, len: u64) -> io::Result<()> {
        self.set_len(len)
    }
    fn sync(&mut self) -> io::Result<()> {
        self.sync_data()
    }
}

struct Ring {
    free: Vec<Box<[u8]>>,
    /// Filled slots in file order, with their item lengths.
    queued: VecDeque<(Box<[u8]>, usize)>,
    /// A session ended: sync the file once the queue is written.
    sync: bool,
    /// The engine is exiting: write until this instant, then drop the rest.
    stop: Option<Instant>,
    /// The writer takes nothing more (a write failed, or it is exiting): every push is dropped and counted.
    closed: bool,
    /// The writer has closed the file and is returning.
    done: bool,
}

struct Shared {
    ring: Mutex<Ring>,
    wake: Condvar,
    dropped: AtomicU64,
}

impl Shared {
    /// The writer logs its own failure; a panic in either thread must not take the other down with a poisoned lock.
    fn lock(&self) -> MutexGuard<'_, Ring> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct Spool {
    shared: Arc<Shared>,
    path: PathBuf,
    spec: &'static Spec,
    writer: Option<JoinHandle<()>>,
}

impl Spool {
    /// Creates (or replaces) `path`, allocates the ring and starts the writer thread.
    pub fn create(path: PathBuf, spec: &'static Spec) -> Result<Spool> {
        let file = File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        Spool::start(file, path, spec)
    }

    fn start(out: impl Sink, path: PathBuf, spec: &'static Spec) -> Result<Spool> {
        let ring = Ring {
            free: (0..spec.slots).map(|_| vec![0u8; spec.slot_bytes].into_boxed_slice()).collect(),
            queued: VecDeque::with_capacity(spec.slots),
            sync: false,
            stop: None,
            closed: false,
            done: false,
        };
        let shared = Arc::new(Shared { ring: Mutex::new(ring), wake: Condvar::new(), dropped: AtomicU64::new(0) });
        let writer = {
            let (shared, path) = (shared.clone(), path.clone());
            std::thread::Builder::new()
                .name(spec.thread.into())
                .spawn(move || write_loop(&shared, out, &path, spec))
                .with_context(|| format!("starting the {} thread", spec.thread))?
        };
        Ok(Spool { shared, path, spec, writer: Some(writer) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Items left out of the file so far.
    pub fn dropped(&self) -> u64 {
        self.shared.dropped.load(Relaxed)
    }

    /// Queues a copy of `item`, unless it is larger than a slot. Never blocks on the file and never allocates.
    pub fn push(&self, item: &[u8]) {
        if item.len() > self.spec.slot_bytes {
            self.shared.dropped.fetch_add(1, Relaxed);
            return;
        }
        self.push_with(|slot| {
            slot[..item.len()].copy_from_slice(item);
            Some(item.len())
        });
    }

    /// Queues the first `n` bytes of a free slot, `fill` returning `Some(n)`; `None` (the item did not fit) drops
    /// it and keeps the slot. `fill` runs without the lock. Never blocks on the file and never allocates.
    pub fn push_with(&self, fill: impl FnOnce(&mut [u8]) -> Option<usize>) {
        let mut ring = self.shared.lock();
        let slot = if ring.closed { None } else { ring.free.pop() };
        drop(ring);
        let Some(mut slot) = slot else {
            self.shared.dropped.fetch_add(1, Relaxed);
            return;
        };
        let len = fill(&mut slot);
        let mut ring = self.shared.lock();
        // The writer may have closed while `fill` ran.
        match len {
            Some(len) if !ring.closed => {
                ring.queued.push_back((slot, len));
                drop(ring);
                // `finish` may wait on the same condvar.
                self.shared.wake.notify_all();
            }
            _ => {
                ring.free.push(slot);
                drop(ring);
                self.shared.dropped.fetch_add(1, Relaxed);
            }
        }
    }

    /// A streaming session ended: the writer syncs the file once it has written what is queued.
    pub fn end_session(&self) {
        self.shared.lock().sync = true;
        self.shared.wake.notify_all();
    }

    /// Engine exit: the writer writes the backlog until `drain_until` (or the deadline of an earlier call), drops
    /// the rest and closes the file, so [`Spool::dropped`] is final once this returns true. Waits at most
    /// `EXIT_GRACE` past the deadline; false: the writer is still busy (a stalled write, sync or close) and is left
    /// to finish on its own.
    pub fn finish(&self, drain_until: Instant) -> bool {
        let mut ring = self.shared.lock();
        let deadline = *ring.stop.get_or_insert(drain_until) + EXIT_GRACE;
        self.shared.wake.notify_all();
        while !ring.done {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            ring = self.shared.wake.wait_timeout(ring, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }
}

impl Drop for Spool {
    /// [`Spool::finish`] with `EXIT_DRAIN`, so a shutdown stays prompt; written data is in the page cache either way.
    fn drop(&mut self) {
        if !self.finish(Instant::now() + EXIT_DRAIN) {
            eprintln!(
                "clearvideo: the writer of {} is still busy; exiting without waiting for it",
                self.path.display()
            );
            return;
        }
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

fn write_loop(shared: &Shared, mut out: impl Sink, path: &Path, spec: &Spec) {
    // Bytes of the items written whole: a failed write cuts the file back to this.
    let mut whole = 0u64;
    let mut ring = shared.lock();
    // The error that ended the loop, and whether an item went down with it.
    let failure = loop {
        if ring.stop.is_some_and(|stop| Instant::now() >= stop) {
            break None;
        }
        if let Some((slot, len)) = ring.queued.pop_front() {
            drop(ring);
            let written = out.write_all(&slot[..len]);
            ring = shared.lock();
            ring.free.push(slot);
            match written {
                Ok(()) => whole += len as u64,
                Err(e) => break Some((e, true)),
            }
            continue;
        }
        if ring.stop.is_some() {
            break None;
        }
        if ring.sync {
            ring.sync = false;
            drop(ring);
            let synced = out.sync();
            ring = shared.lock();
            if let Err(e) = synced {
                break Some((e, false));
            }
            continue;
        }
        ring = shared.wake.wait(ring).unwrap_or_else(|e| e.into_inner());
    };
    ring.closed = true;
    let left = ring.queued.len();
    while let Some((slot, _)) = ring.queued.pop_front() {
        ring.free.push(slot);
    }
    drop(ring);
    let item_lost = failure.as_ref().is_some_and(|f| f.1);
    shared.dropped.fetch_add(left as u64 + item_lost as u64, Relaxed);
    match failure {
        Some((e, _)) => {
            eprintln!(
                "clearvideo: writing {} failed: {e}; {} stops here, streaming goes on",
                path.display(),
                spec.what
            );
            if item_lost && let Err(e) = out.truncate(whole) {
                eprintln!("clearvideo: cutting {} back to its last whole {}: {e}", path.display(), spec.unit);
            }
        }
        None if left > 0 => {
            eprintln!("clearvideo: exiting: {left} buffered {} not written to {}", spec.unit, path.display())
        }
        None => {}
    }
    // Closed before `done`, outside the lock: a close that stalls (an NFS flush) is cut short by `finish`'s timeout
    // instead of holding up a join.
    drop(out);
    shared.lock().done = true;
    shared.wake.notify_all();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    const SMALL: Spec =
        Spec { thread: "cv-spool-test", what: "the test file", unit: "items", slots: 4, slot_bytes: 64 };

    /// A disk with `room` bytes: a write that does not fit writes what fits, then fails with ENOSPC. With a gate,
    /// every write first waits for a token.
    struct Disk {
        data: Arc<Mutex<Vec<u8>>>,
        room: usize,
        gate: Option<mpsc::Receiver<()>>,
    }

    impl Sink for Disk {
        fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
            if let Some(g) = &self.gate {
                let _ = g.recv();
            }
            let mut data = self.data.lock().unwrap();
            let n = buf.len().min(self.room - data.len());
            data.extend_from_slice(&buf[..n]);
            if n < buf.len() {
                return Err(io::Error::from_raw_os_error(libc::ENOSPC));
            }
            Ok(())
        }
        fn truncate(&mut self, len: u64) -> io::Result<()> {
            self.data.lock().unwrap().truncate(len as usize);
            Ok(())
        }
        fn sync(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn disk(room: usize, gate: Option<mpsc::Receiver<()>>) -> (Spool, Arc<Mutex<Vec<u8>>>) {
        let data = Arc::new(Mutex::new(Vec::new()));
        let spool = Spool::start(Disk { data: data.clone(), room, gate }, PathBuf::from("/test/disk"), &SMALL).unwrap();
        (spool, data)
    }

    fn item(i: u8, len: usize) -> Vec<u8> {
        vec![i; len]
    }

    fn wait_done(spool: &Spool) {
        while !spool.shared.lock().done {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn items_reach_the_file_in_order_and_whole() {
        const FILE: Spec =
            Spec { thread: "cv-spool-test", what: "the test file", unit: "items", slots: 8, slot_bytes: 1 << 14 };
        let dir = std::env::temp_dir().join(format!("cv-spool-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("order.bin");
        let spool = Spool::create(path.clone(), &FILE).unwrap();
        let items: Vec<Vec<u8>> = (0..200u8).map(|i| item(i, 1000 + i as usize * 37)).collect();
        for p in &items {
            spool.push(p);
            // Keep the backlog below a full ring, so nothing is dropped.
            while spool.shared.lock().queued.len() >= FILE.slots / 2 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        spool.end_session();
        drop(spool);
        assert_eq!(std::fs::read(&path).unwrap(), items.concat());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_full_ring_drops_and_counts() {
        let (spool, data) = disk(usize::MAX, None);
        // Every slot busy, as a writer stalled in writeback leaves the ring.
        let busy = std::mem::take(&mut spool.shared.lock().free);
        spool.push(&item(1, 10));
        assert_eq!(spool.dropped(), 1);
        spool.shared.lock().free = busy;
        spool.push(&item(2, 10));
        assert!(spool.finish(Instant::now() + EXIT_DRAIN));
        assert_eq!(*data.lock().unwrap(), item(2, 10), "only the item that got a slot is written");
    }

    #[test]
    fn items_that_do_not_fit_keep_the_ring_capacity() {
        let (spool, data) = disk(usize::MAX, None);
        for _ in 0..2 * SMALL.slots {
            spool.push(&item(1, SMALL.slot_bytes + 1));
            spool.push_with(|_| None);
        }
        assert_eq!(spool.dropped(), 4 * SMALL.slots as u64);
        assert_eq!(spool.shared.lock().free.len(), SMALL.slots, "no slot lost to a dropped item");
        spool.push(&item(2, SMALL.slot_bytes));
        assert!(spool.finish(Instant::now() + EXIT_DRAIN));
        assert_eq!(*data.lock().unwrap(), item(2, SMALL.slot_bytes));
    }

    #[test]
    fn a_failed_write_cuts_the_file_back_and_counts_every_lost_item() {
        let (tx, rx) = mpsc::channel();
        let (spool, data) = disk(100, Some(rx));
        for i in 1..=4 {
            spool.push(&item(i, 60));
        }
        assert_eq!(spool.dropped(), 0);
        // Item 1 fits; item 2 gets 40 of its 60 bytes in, then ENOSPC.
        tx.send(()).unwrap();
        tx.send(()).unwrap();
        wait_done(&spool);
        assert_eq!(*data.lock().unwrap(), item(1, 60), "the file ends with the last whole item");
        assert_eq!(spool.dropped(), 3, "the failed item and the two queued behind it");
        spool.push(&item(5, 10));
        assert_eq!(spool.dropped(), 4, "and every later one");
        assert_eq!(spool.shared.lock().free.len(), SMALL.slots);
    }

    #[test]
    fn an_item_filled_while_the_writer_fails_is_counted() {
        let (tx, rx) = mpsc::channel();
        let (spool, _data) = disk(0, Some(rx));
        spool.push(&item(1, 10));
        spool.push_with(|slot| {
            // Item 1's write fails while this one is being filled.
            tx.send(()).unwrap();
            wait_done(&spool);
            slot[0] = 2;
            Some(1)
        });
        assert_eq!(spool.dropped(), 2);
        assert!(spool.shared.lock().queued.is_empty());
    }

    #[test]
    fn a_stalled_close_does_not_hold_up_the_exit() {
        /// A file whose close blocks until a token arrives (an NFS flush).
        struct SlowClose(mpsc::Receiver<()>);
        impl Sink for SlowClose {
            fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
                Ok(())
            }
            fn truncate(&mut self, _: u64) -> io::Result<()> {
                Ok(())
            }
            fn sync(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Drop for SlowClose {
            fn drop(&mut self) {
                let _ = self.0.recv_timeout(Duration::from_secs(10));
            }
        }
        let (tx, rx) = mpsc::channel();
        let spool = Spool::start(SlowClose(rx), PathBuf::from("/test/nfs"), &SMALL).unwrap();
        let start = Instant::now();
        assert!(!spool.finish(start), "the writer is still closing the file");
        assert!(start.elapsed() < EXIT_GRACE + Duration::from_millis(200), "{:?}", start.elapsed());
        tx.send(()).unwrap();
        wait_done(&spool);
    }
}
