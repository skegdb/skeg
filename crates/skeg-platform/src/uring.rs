// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `io_uring` batch-read backend behind a portable seam.
//!
//! Worth having: on Linux x86 (EPYC, kernel 6.8) a cold batch of 800 reads
//! costs 3.5 us per read against `pread`'s 100 us. On cached pages `pread`
//! wins by 2x to 5x, so this is a cold-read optimisation, not a general one.
//!
//! Worth gating: unlike a SIMD kernel, where a bug means a wrong number from
//! a pure function, correctness here depends on sequencing the compiler
//! cannot check - build the SQE, make it visible, submit, wait, drain the
//! CQE, and only *then* reuse or drop the buffer it pointed at. Getting it
//! wrong hangs a ring, drops a completion, or lets Rust reuse a buffer the
//! kernel is still writing into.
//!
//! Two bounds on that:
//!
//! 1. **The seam.** [`BatchReader`] has two implementations.
//!    [`BlockingBatchReader`] (one `pread` per request) is always available
//!    and is what every current caller gets. `UringBatchReader` exists only
//!    behind the `uring` feature, off by default.
//! 2. **The probe.** Even with the feature on, [`best_batch_reader`] opens a
//!    real ring and registers a `register::Probe` for `IORING_OP_READ`,
//!    falling back to [`BlockingBatchReader`] on any failure: old kernel, no
//!    permission, `io_uring_disabled` sysctl, seccomp.
//!
//! Not wired into any vLog read path yet, so turning it on for real traffic
//! stays a separate, reviewable decision.

use std::fs::File;
use std::io;
use std::sync::Arc;

use crate::file::pread_sync_into;

/// Batch reader: given `(offset, size)` pairs, return their bytes in the
/// same order. `results[i].len()` may be less than `reqs[i].1` at EOF,
/// matching [`PlatformFile::pread`](crate::PlatformFile::pread)'s
/// short-read semantics.
pub trait BatchReader: Send + Sync {
    /// # Errors
    ///
    /// Returns an IO error if any underlying read fails.
    fn read_many(&self, reqs: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>>;
}

/// One `pread` per request. Always available: the default, and the
/// fallback whenever the `io_uring` backend can't be used.
pub struct BlockingBatchReader {
    file: Arc<File>,
}

impl BlockingBatchReader {
    #[must_use]
    pub fn new(file: Arc<File>) -> Self {
        Self { file }
    }
}

impl BatchReader for BlockingBatchReader {
    fn read_many(&self, reqs: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        read_blocking(&self.file, reqs)
    }
}

fn read_blocking(file: &File, reqs: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
    reqs.iter()
        .map(|&(offset, size)| {
            let mut buf = vec![0u8; size];
            let n = pread_sync_into(file, offset, &mut buf)?;
            buf.truncate(n);
            Ok(buf)
        })
        .collect()
}

/// Construct the best available [`BatchReader`] for `file`.
///
/// With the `uring` feature enabled on Linux, this opens a ring and probes
/// for `IORING_OP_READ` support; on success it returns an
/// `UringBatchReader`, on any failure it falls back to
/// [`BlockingBatchReader`]. Without the feature (or on any other platform)
/// it always returns [`BlockingBatchReader`].
#[must_use]
pub fn best_batch_reader(file: Arc<File>) -> Box<dyn BatchReader> {
    #[cfg(all(target_os = "linux", feature = "uring"))]
    {
        if let Some(reader) = UringBatchReader::probe(Arc::clone(&file)) {
            return Box::new(reader);
        }
    }
    Box::new(BlockingBatchReader::new(file))
}

/// One read handed to a ring: from `offset` of the reader's file into
/// `len` bytes at `ptr`, answered with `user_data`.
#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sqe {
    pub(crate) offset: u64,
    pub(crate) ptr: *mut u8,
    pub(crate) len: u32,
    pub(crate) user_data: u64,
}

/// What [`Batches`] needs of a ring: the real one on Linux, a scripted one
/// in tests.
#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
pub(crate) trait Ring {
    /// Queue `sqe`; `false` when the submission queue is full.
    ///
    /// # Safety
    ///
    /// `sqe.ptr .. sqe.ptr + sqe.len` must stay valid, and untouched by the
    /// caller, until the completion carrying `sqe.user_data` is popped.
    unsafe fn push(&mut self, sqe: Sqe) -> bool;
    /// Queued entries the kernel has not consumed yet.
    fn queued(&mut self) -> usize;
    /// Submit what is queued, then wait until `want` completions are ready.
    ///
    /// # Errors
    ///
    /// `io_uring_enter`'s error.
    fn enter(&mut self, want: usize) -> io::Result<()>;
    /// The next ready completion: its `user_data` and result.
    fn pop(&mut self) -> Option<(u64, i32)>;
}

/// `io_uring_enter`s in a row with no progress (no completion popped, no
/// entry consumed) before the ring is given up. EINTR, EAGAIN and EBUSY are
/// retried up to this; any other error gives the ring up at once.
#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
const RETRIES_WITHOUT_PROGRESS: u32 = 1024;

/// The batches of one ring.
///
/// Every batch ends with the ring as it found it: each entry it pushed
/// consumed by the kernel and its completion popped by this batch, the first
/// error kept as the batch's answer while the others are still waited for.
/// Only then are its buffers freed. If the ring cannot get there (an
/// `io_uring_enter` error other than a retried one, or retries without
/// progress), the kernel may still hold the buffers: they are kept for the
/// life of the process, the ring is never entered again nor closed, and
/// later batches read with `pread`.
#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
pub(crate) struct Batches<R: Ring> {
    ring: std::mem::ManuallyDrop<R>,
    /// Requests per submission: the ring's depth.
    depth: usize,
    /// Buffers of a batch the ring could not settle.
    abandoned: Vec<Vec<u8>>,
}

#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
impl<R: Ring> Drop for Batches<R> {
    fn drop(&mut self) {
        if self.abandoned.is_empty() {
            // SAFETY: dropped once, here; nothing of it is in the kernel.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.ring) };
        } else {
            std::mem::forget(std::mem::take(&mut self.abandoned));
        }
    }
}

/// How a chunk ended: settled, with its first error if any; or given up.
#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
enum Settled {
    Done(Option<io::Error>),
    GivenUp(io::Error),
}

#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
impl<R: Ring> Batches<R> {
    pub(crate) fn new(ring: R, depth: usize) -> Self {
        Self {
            ring: std::mem::ManuallyDrop::new(ring),
            depth,
            abandoned: Vec::new(),
        }
    }

    /// Buffers kept from a batch the ring could not settle.
    #[cfg(test)]
    pub(crate) fn abandoned(&self) -> &[Vec<u8>] {
        &self.abandoned
    }

    #[cfg(test)]
    pub(crate) fn ring(&mut self) -> &mut R {
        &mut self.ring
    }

    pub(crate) fn read(&mut self, file: &File, reqs: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        // Lengths go to the kernel as u32: refuse before allocating.
        if reqs.iter().any(|&(_, size)| u32::try_from(size).is_err()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "io_uring: a read over u32::MAX bytes",
            ));
        }
        if !self.abandoned.is_empty() {
            return read_blocking(file, reqs);
        }
        let mut bufs: Vec<Vec<u8>> = reqs.iter().map(|&(_, size)| vec![0u8; size]).collect();
        let mut first_err = None;
        for (reqs, bufs) in reqs.chunks(self.depth).zip(bufs.chunks_mut(self.depth)) {
            match self.settle(reqs, bufs) {
                Settled::Done(err) => first_err = first_err.or(err),
                Settled::GivenUp(err) => {
                    // Only this chunk's buffers can be in the kernel.
                    self.abandoned.append(&mut bufs_of(bufs));
                    return Err(first_err.unwrap_or(err));
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(bufs),
        }
    }

    /// Push one chunk, then wait until every entry pushed for it is consumed
    /// and every completion popped. `bufs[i]` ends truncated to what was read.
    fn settle(&mut self, reqs: &[(u64, usize)], bufs: &mut [Vec<u8>]) -> Settled {
        let n = reqs.len();
        let mut filled = vec![0usize; n];
        let mut done = vec![false; n];
        let (mut pushed, mut reaped) = (0usize, 0usize);
        let mut first_err: Option<io::Error> = None;
        // Read `buf[i]` from `filled[i]` on. A full queue cannot happen: the
        // chunk fits the ring and the ring holds nothing else.
        let push = |ring: &mut R, i: usize, filled: usize, bufs: &mut [Vec<u8>]| -> bool {
            #[allow(clippy::cast_possible_truncation)] // checked in `read`
            let sqe = Sqe {
                offset: reqs[i].0 + filled as u64,
                ptr: bufs[i][filled..].as_mut_ptr(),
                len: (bufs[i].len() - filled) as u32,
                user_data: i as u64,
            };
            // SAFETY: `bufs` outlives this settle, or is kept for ever when
            // it is given up; it is not touched until the completion is popped.
            unsafe { ring.push(sqe) }
        };
        for (i, done) in done.iter_mut().enumerate() {
            if push(&mut self.ring, i, 0, bufs) {
                pushed += 1;
            } else {
                *done = true;
                first_err
                    .get_or_insert_with(|| io::Error::other("io_uring: submission queue full"));
            }
        }
        let mut stalls = 0u32;
        let mut last_queued = usize::MAX;
        while reaped < pushed {
            if let Some((user_data, res)) = self.ring.pop() {
                stalls = 0;
                let i = usize::try_from(user_data).unwrap_or(usize::MAX);
                if i >= n || done[i] {
                    first_err.get_or_insert_with(|| {
                        io::Error::other("io_uring: a completion not of this batch")
                    });
                    continue;
                }
                reaped += 1;
                if res < 0 {
                    done[i] = true;
                    first_err.get_or_insert_with(|| io::Error::from_raw_os_error(-res));
                    continue;
                }
                #[allow(clippy::cast_sign_loss)]
                let got = res as usize;
                filled[i] += got;
                if got == 0 || filled[i] == bufs[i].len() {
                    done[i] = true;
                } else if push(&mut self.ring, i, filled[i], bufs) {
                    // A short read that is not the end: read the rest.
                    pushed += 1;
                } else {
                    done[i] = true;
                    first_err
                        .get_or_insert_with(|| io::Error::other("io_uring: submission queue full"));
                }
                continue;
            }
            let queued = self.ring.queued();
            if queued < last_queued {
                stalls = 0;
            }
            last_queued = queued;
            // Wait only for entries the kernel already has: waiting for one
            // it may not take would never end.
            let in_kernel = pushed - reaped - queued;
            stalls += 1;
            match self.ring.enter(in_kernel) {
                Ok(()) if stalls <= RETRIES_WITHOUT_PROGRESS => {}
                Ok(()) => return Settled::GivenUp(io::Error::other("io_uring: no progress")),
                Err(e)
                    if stalls <= RETRIES_WITHOUT_PROGRESS
                        && matches!(
                            e.raw_os_error(),
                            Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                        ) => {}
                Err(e) => return Settled::GivenUp(e),
            }
        }
        for (buf, n) in bufs.iter_mut().zip(filled) {
            buf.truncate(n);
        }
        Settled::Done(first_err)
    }
}

/// A chunk's buffers, moved out to be kept.
#[cfg(any(test, all(target_os = "linux", feature = "uring")))]
fn bufs_of(bufs: &mut [Vec<u8>]) -> Vec<Vec<u8>> {
    bufs.iter_mut().map(std::mem::take).collect()
}

#[cfg(all(target_os = "linux", feature = "uring"))]
mod linux_uring {
    use super::{BatchReader, Batches, Ring, Sqe, io};
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    use std::sync::Arc;

    use std::sync::Mutex;

    use io_uring::{IoUring, opcode, types};

    /// Ring depth. Batches larger than this are submitted in chunks of this
    /// size rather than growing the ring, so one reader serves any batch.
    const RING_DEPTH: u32 = 1024;

    /// The kernel's ring, reading one file.
    pub(crate) struct Uring {
        ring: IoUring,
        fd: types::Fd,
    }

    impl Ring for Uring {
        unsafe fn push(&mut self, sqe: Sqe) -> bool {
            let entry = opcode::Read::new(self.fd, sqe.ptr, sqe.len)
                .offset(sqe.offset)
                .build()
                .user_data(sqe.user_data);
            // SAFETY: the caller keeps the buffer valid until the completion
            // is popped (`Ring::push`'s contract).
            unsafe { self.ring.submission().push(&entry).is_ok() }
        }

        fn queued(&mut self) -> usize {
            self.ring.submission().len()
        }

        fn enter(&mut self, want: usize) -> io::Result<()> {
            self.ring.submit_and_wait(want).map(drop)
        }

        fn pop(&mut self) -> Option<(u64, i32)> {
            self.ring
                .completion()
                .next()
                .map(|cqe| (cqe.user_data(), cqe.result()))
        }
    }

    /// `io_uring`-backed [`BatchReader`]: one ring submission covering every
    /// request in a `read_many` call (instead of one `spawn_blocking`/`pread`
    /// per request), one `io_uring_enter` wait for all of them to complete.
    ///
    /// The ring is created once and reused. Creating one per call costs an
    /// `io_uring_setup` plus two mmaps and two munmaps, which on a warm page
    /// cache is several times the cost of the `pread` it replaces.
    ///
    /// A request over `u32::MAX` bytes is refused (`InvalidInput`), where
    /// [`BlockingBatchReader`](super::BlockingBatchReader) would read it.
    pub struct UringBatchReader {
        file: Arc<File>,
        /// `IoUring` is not `Sync`, and `BatchReader` hands out `&self` from
        /// many threads, so submissions serialise here. Batches are large and
        /// the ring is only held while filling and draining it.
        batches: Mutex<Batches<Uring>>,
    }

    impl UringBatchReader {
        /// Probe whether this kernel actually supports the one opcode this
        /// backend needs (`IORING_OP_READ`). Returns `None` on any failure
        /// (ring creation, probing, or the probe reporting the opcode
        /// unsupported), so the caller can fall back silently.
        #[must_use]
        pub fn probe(file: Arc<File>) -> Option<Self> {
            let ring: IoUring = IoUring::new(RING_DEPTH).ok()?;
            let mut probe = io_uring::Probe::new();
            ring.submitter().register_probe(&mut probe).ok()?;
            if !probe.is_supported(opcode::Read::CODE) {
                return None;
            }
            let fd = types::Fd(file.as_raw_fd());
            Some(Self {
                file,
                batches: Mutex::new(Batches::new(Uring { ring, fd }, RING_DEPTH as usize)),
            })
        }
    }

    impl BatchReader for UringBatchReader {
        fn read_many(&self, reqs: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
            self.batches
                .lock()
                .map_err(|_| io::Error::other("io_uring ring mutex poisoned"))?
                .read(&self.file, reqs)
        }
    }
}

#[cfg(all(target_os = "linux", feature = "uring"))]
pub use linux_uring::UringBatchReader;

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_file(dir: &TempDir, name: &str, data: &[u8]) -> Arc<File> {
        let path = dir.path().join(name);
        std::fs::write(&path, data).unwrap();
        Arc::new(File::open(&path).unwrap())
    }

    #[test]
    fn blocking_reader_reads_requests_in_order() {
        let dir = TempDir::new().unwrap();
        let data: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        let file = write_file(&dir, "batch.bin", &data);
        let reader = BlockingBatchReader::new(file);

        let reqs = [(0u64, 16usize), (128, 32), (4000, 96)];
        let results = reader.read_many(&reqs).unwrap();

        assert_eq!(results.len(), 3);
        assert_eq!(results[0], data[0..16]);
        assert_eq!(results[1], data[128..160]);
        assert_eq!(results[2], data[4000..4096]);
    }

    #[test]
    fn blocking_reader_empty_request_list_is_noop() {
        let dir = TempDir::new().unwrap();
        let file = write_file(&dir, "empty.bin", b"data");
        let reader = BlockingBatchReader::new(file);
        assert_eq!(reader.read_many(&[]).unwrap(), Vec::<Vec<u8>>::new());
    }

    #[test]
    fn blocking_reader_short_read_at_eof() {
        let dir = TempDir::new().unwrap();
        let file = write_file(&dir, "short.bin", &[0xAAu8; 64]);
        let reader = BlockingBatchReader::new(file);
        let results = reader.read_many(&[(32, 64)]).unwrap(); // only 32 bytes available
        assert_eq!(results[0].len(), 32);
    }

    #[test]
    fn best_batch_reader_returns_a_working_reader() {
        // Portable smoke test: whichever backend this platform/feature
        // combination selects, it must round-trip real bytes correctly.
        let dir = TempDir::new().unwrap();
        let data = b"best_batch_reader smoke test payload";
        let file = write_file(&dir, "best.bin", data);
        let reader = best_batch_reader(file);
        let results = reader.read_many(&[(0, data.len())]).unwrap();
        assert_eq!(results[0], data);
    }

    /// The batch controller against a scripted ring: every way the kernel
    /// may answer, on any platform. Evidence about `Batches`, not about
    /// Linux.
    mod controller {
        use super::super::{Batches, Ring, Sqe};
        use std::collections::{BTreeMap, VecDeque};
        use std::fs::File;
        use std::io;
        use tempfile::TempDir;

        /// Faults per trace at most: an interrupted or refused enter, a
        /// partial submission, a ring that fails for good.
        const FAULTS: usize = 2;
        const MAX_CHOICES: usize = 28;
        const FAULT: [&str; 4] = ["intr", "eagain", "partial", "fail"];

        struct Pruned;

        /// The kernel's choices: named ones from a script first, then the
        /// replayed prefix of a depth-first search, then the first option.
        struct Chooser {
            script: VecDeque<&'static str>,
            prefix: Vec<usize>,
            trace: Vec<usize>,
            branches: Vec<usize>,
            faults: usize,
            log: Vec<String>,
        }

        impl Chooser {
            fn new(script: &[&'static str], prefix: Vec<usize>) -> Self {
                Self {
                    script: script.iter().copied().collect(),
                    prefix,
                    trace: vec![],
                    branches: vec![],
                    faults: 0,
                    log: vec![],
                }
            }

            fn pick(&mut self, label: &str, mut options: Vec<String>) -> Result<String, Pruned> {
                if self.faults >= FAULTS {
                    options.retain(|o| !FAULT.contains(&o.as_str()));
                }
                // A scripted choice is taken where it is offered; until then
                // the search decides.
                let scripted = self
                    .script
                    .front()
                    .and_then(|name| options.iter().position(|o| format!("{label}={o}") == *name));
                let choice = if let Some(at) = scripted {
                    self.script.pop_front();
                    options[at].clone()
                } else {
                    if self.trace.len() >= MAX_CHOICES {
                        return Err(Pruned);
                    }
                    let i = self.trace.len();
                    let c = self.prefix.get(i).copied().unwrap_or(0);
                    self.branches.push(options.len());
                    self.trace.push(c);
                    options[c].clone()
                };
                self.faults += usize::from(FAULT.contains(&choice.as_str()));
                self.log.push(format!("{label}={choice}"));
                Ok(choice)
            }
        }

        /// A ring whose kernel is a chooser. Entries are tagged with the call
        /// that pushed them; it never writes for a call that has returned.
        struct FakeRing {
            data: Vec<u8>,
            depth: usize,
            call: u32,
            sq: VecDeque<(Sqe, u32)>,
            inflight: Vec<(Sqe, u32)>,
            cq: VecDeque<(u64, i32, u32)>,
            broken: bool,
            ch: Chooser,
            pruned: bool,
            found: BTreeMap<&'static str, String>,
        }

        impl FakeRing {
            fn new(data: &[u8], depth: usize, ch: Chooser) -> Self {
                Self {
                    data: data.to_vec(),
                    depth,
                    call: 0,
                    sq: VecDeque::new(),
                    inflight: vec![],
                    cq: VecDeque::new(),
                    broken: false,
                    ch,
                    pruned: false,
                    found: BTreeMap::new(),
                }
            }

            fn found(&mut self, kind: &'static str) {
                let log = self.ch.log.join(" ");
                self.found.entry(kind).or_insert(log);
            }

            fn pick(&mut self, label: &str, options: Vec<String>) -> Option<String> {
                if let Ok(c) = self.ch.pick(label, options) {
                    Some(c)
                } else {
                    self.pruned = true;
                    None
                }
            }

            /// Complete in-flight entry `j` with `how`.
            fn complete(&mut self, j: usize, how: &str) {
                let (sqe, call) = self.inflight.remove(j);
                if call != self.call {
                    // A call that returned: its buffer may be gone.
                    self.found("UAF");
                    self.cq.push_back((sqe.user_data, 0, call));
                    return;
                }
                let start = usize::try_from(sqe.offset)
                    .unwrap_or(usize::MAX)
                    .min(self.data.len());
                let avail = (self.data.len() - start).min(sqe.len as usize);
                let res = match how {
                    "err" => -libc::EINVAL,
                    "short" => i32::try_from(avail / 2).unwrap(),
                    _ => i32::try_from(avail).unwrap(),
                };
                if res > 0 {
                    // SAFETY: the entry belongs to the running call, whose
                    // buffer is alive until its completion is popped.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.data[start..].as_ptr(),
                            sqe.ptr,
                            res as usize,
                        )
                    };
                }
                self.cq.push_back((sqe.user_data, res, call));
            }
        }

        impl Ring for FakeRing {
            unsafe fn push(&mut self, sqe: Sqe) -> bool {
                if self.sq.len() >= self.depth {
                    return false;
                }
                self.sq.push_back((sqe, self.call));
                true
            }

            fn queued(&mut self) -> usize {
                self.sq.len()
            }

            fn enter(&mut self, want: usize) -> io::Result<()> {
                if self.broken || self.pruned {
                    return Err(io::Error::from_raw_os_error(libc::EBADF));
                }
                if !self.sq.is_empty() {
                    let mut options: Vec<String> = vec!["all".into()];
                    if self.sq.len() > 1 {
                        options.push("partial".into());
                    }
                    options.extend(["eagain".into(), "fail".into()]);
                    match self.pick("enter", options).as_deref() {
                        None => return Err(io::Error::from_raw_os_error(libc::EBADF)),
                        Some("eagain") => return Err(io::Error::from_raw_os_error(libc::EAGAIN)),
                        Some("fail") => {
                            self.broken = true;
                            return Err(io::Error::from_raw_os_error(libc::EBADF));
                        }
                        Some(how) => {
                            let k = if how == "all" { self.sq.len() } else { 1 };
                            let taken: Vec<_> = self.sq.drain(..k).collect();
                            self.inflight.extend(taken);
                        }
                    }
                }
                while self.cq.len() < want {
                    if self.inflight.is_empty() {
                        self.found("HANG");
                        return Err(io::Error::other("fake: would wait for ever"));
                    }
                    let mut options: Vec<String> = (0..self.inflight.len())
                        .map(|j| format!("done{j}"))
                        .collect();
                    options.extend(["intr".into(), "fail".into()]);
                    let Some(ev) = self.pick("wait", options) else {
                        return Err(io::Error::from_raw_os_error(libc::EBADF));
                    };
                    if ev == "intr" {
                        return Err(io::Error::from_raw_os_error(libc::EINTR));
                    }
                    if ev == "fail" {
                        self.broken = true;
                        return Err(io::Error::from_raw_os_error(libc::EBADF));
                    }
                    let j: usize = ev[4..].parse().unwrap();
                    let mut how: Vec<String> = vec!["full".into(), "err".into()];
                    if self.inflight[j].0.len >= 2 {
                        how.push("short".into());
                    }
                    let Some(how) = self.pick("res", how) else {
                        return Err(io::Error::from_raw_os_error(libc::EBADF));
                    };
                    self.complete(j, &how);
                }
                Ok(())
            }

            fn pop(&mut self) -> Option<(u64, i32)> {
                let (user_data, res, call) = self.cq.pop_front()?;
                if call != self.call {
                    self.found("STALE");
                }
                Some((user_data, res))
            }
        }

        fn data() -> Vec<u8> {
            (0..64u8).map(|i| i.wrapping_mul(37)).collect()
        }

        fn file_of(dir: &TempDir, data: &[u8]) -> File {
            let path = dir.path().join("data.bin");
            std::fs::write(&path, data).unwrap();
            File::open(path).unwrap()
        }

        /// One call, then the checks a return owes: the right bytes when it
        /// succeeds, and nothing of the call left in the ring unless its
        /// buffers were kept.
        fn call(
            b: &mut Batches<FakeRing>,
            file: &File,
            reqs: &[(u64, usize)],
        ) -> io::Result<Vec<Vec<u8>>> {
            b.ring().call += 1;
            let out = b.read(file, reqs);
            let data = b.ring().data.clone();
            if let Ok(got) = &out {
                let want: Vec<Vec<u8>> = reqs
                    .iter()
                    .map(|&(o, n)| {
                        let s = (o as usize).min(data.len());
                        data[s..(s + n).min(data.len())].to_vec()
                    })
                    .collect();
                if *got != want {
                    b.ring().found("WRONG");
                }
            }
            let now = b.ring().call;
            let kept: Vec<(usize, usize)> = b
                .abandoned()
                .iter()
                .map(|v| (v.as_ptr() as usize, v.capacity()))
                .collect();
            let ring = b.ring();
            // Only a ring that failed for good is given up.
            if !kept.is_empty() && !ring.broken && !ring.pruned {
                ring.found("GAVE_UP");
            }
            let pending: Vec<Sqe> = ring
                .sq
                .iter()
                .chain(ring.inflight.iter())
                .filter(|(_, c)| *c == now)
                .map(|(s, _)| *s)
                .collect();
            let left_cqe = ring.cq.iter().any(|(_, _, c)| *c == now);
            let unkept = pending.iter().any(|s| {
                !kept
                    .iter()
                    .any(|&(p, n)| (s.ptr as usize) >= p && (s.ptr as usize) < p + n.max(1))
            });
            // A ring given up is never entered again: completions left in it
            // write nothing; entries left in it must point into kept buffers.
            if (left_cqe && kept.is_empty()) || unkept {
                ring.found("LEFT");
            }
            out
        }

        /// Two calls on one ring of depth 2: two requests, then one.
        fn two_calls(file: &File, ch: Chooser) -> FakeRing {
            let mut b = Batches::new(FakeRing::new(&data(), 2, ch), 2);
            let _ = call(&mut b, file, &[(0, 8), (8, 8)]);
            let _ = call(&mut b, file, &[(16, 8)]);
            end(b)
        }

        /// What the kernel will still do once the test is over.
        fn end(mut b: Batches<FakeRing>) -> FakeRing {
            let kept: Vec<(usize, usize)> = b
                .abandoned()
                .iter()
                .map(|v| (v.as_ptr() as usize, v.capacity()))
                .collect();
            let ring = b.ring();
            ring.call += 1;
            let unkept = ring.sq.iter().chain(ring.inflight.iter()).any(|(s, _)| {
                !kept
                    .iter()
                    .any(|&(p, n)| (s.ptr as usize) >= p && (s.ptr as usize) < p + n.max(1))
            });
            if unkept {
                ring.found("UAF");
            }
            let found = std::mem::take(&mut ring.found);
            let pruned = ring.pruned;
            let ch = std::mem::replace(&mut ring.ch, Chooser::new(&[], vec![]));
            std::mem::forget(b);
            let mut out = FakeRing::new(&[], 0, ch);
            out.found = found;
            out.pruned = pruned;
            out
        }

        /// Every schedule of the bounded search: kind -> (traces, first trace).
        fn explore() -> (usize, usize, BTreeMap<&'static str, (usize, String)>) {
            let dir = TempDir::new().unwrap();
            let file = file_of(&dir, &data());
            let (mut traces, mut pruned, mut seen) = (0, 0, BTreeMap::new());
            let mut stack = vec![vec![]];
            while let Some(prefix) = stack.pop() {
                let ring = two_calls(&file, Chooser::new(&[], prefix.clone()));
                traces += 1;
                pruned += usize::from(ring.pruned);
                for (kind, log) in ring.found {
                    seen.entry(kind).or_insert((0, log)).0 += 1;
                }
                for i in prefix.len()..ring.ch.trace.len() {
                    for alt in 1..ring.ch.branches[i] {
                        let mut next = ring.ch.trace[..i].to_vec();
                        next.push(alt);
                        stack.push(next);
                    }
                }
            }
            (traces, pruned, seen)
        }

        /// The two calls with `script`'s choices: what went wrong, and the
        /// choices never offered.
        fn scripted(
            script: &[&'static str],
        ) -> (BTreeMap<&'static str, String>, Vec<&'static str>) {
            let dir = TempDir::new().unwrap();
            let ring = two_calls(&file_of(&dir, &data()), Chooser::new(script, vec![]));
            (ring.found, ring.ch.script.into_iter().collect())
        }

        #[test]
        fn every_schedule_leaves_the_ring_quiescent() {
            let (traces, pruned, seen) = explore();
            assert!(traces > 100, "the search reached {traces} schedules");
            assert!(
                seen.is_empty(),
                "{traces} schedules, {pruned} pruned: {seen:#?}"
            );
        }

        #[test]
        fn a_partial_submission_is_waited_for_no_further_than_submitted() {
            let (found, unplayed) = scripted(&["enter=partial"]);
            assert!(found.is_empty(), "{found:#?}");
            assert!(unplayed.is_empty(), "never offered: {unplayed:?}");
        }

        #[test]
        fn an_interrupted_or_refused_enter_with_reads_pending_is_retried() {
            for script in [
                &["enter=all", "wait=intr"][..],
                &["enter=partial", "enter=eagain"][..],
            ] {
                let (found, unplayed) = scripted(script);
                assert!(found.is_empty(), "{script:?}: {found:#?}");
                assert!(unplayed.is_empty(), "never offered: {unplayed:?}");
            }
        }

        #[test]
        fn completions_out_of_order_land_in_their_own_slots() {
            let (found, unplayed) = scripted(&[
                "enter=all",
                "wait=done1",
                "res=full",
                "wait=done0",
                "res=full",
            ]);
            assert!(found.is_empty(), "{found:#?}");
            assert!(unplayed.is_empty(), "never offered: {unplayed:?}");
        }

        #[test]
        fn an_error_followed_by_good_completions_settles_them_all() {
            let (found, unplayed) = scripted(&[
                "enter=all",
                "wait=done0",
                "res=err",
                "wait=done0",
                "res=full",
            ]);
            assert!(found.is_empty(), "{found:#?}");
            assert!(unplayed.is_empty(), "never offered: {unplayed:?}");
        }

        #[test]
        fn a_ring_that_fails_while_recovering_keeps_the_buffers() {
            let (found, unplayed) = scripted(&["enter=all", "wait=intr", "wait=fail"]);
            assert!(found.is_empty(), "{found:#?}");
            assert!(unplayed.is_empty(), "never offered: {unplayed:?}");
        }

        #[test]
        fn a_short_read_is_finished() {
            let (found, unplayed) = scripted(&["enter=all", "wait=done0", "res=short"]);
            assert!(found.is_empty(), "{found:#?}");
            assert!(unplayed.is_empty(), "never offered: {unplayed:?}");
        }

        /// Five requests through a ring of depth 2: an error in the first
        /// chunk, an interrupted wait in the second; the next call is exact.
        #[test]
        fn a_batch_over_the_depth_settles_every_chunk() {
            let dir = TempDir::new().unwrap();
            let data = data();
            let file = file_of(&dir, &data);
            let ch = Chooser::new(
                &[
                    "enter=all",
                    "wait=done0",
                    "res=err",
                    "wait=done0",
                    "res=full",
                    "enter=all",
                    "wait=intr",
                ],
                vec![],
            );
            let mut b = Batches::new(FakeRing::new(&data, 2, ch), 2);
            assert!(call(&mut b, &file, &[(0, 8), (8, 8), (16, 8), (24, 8), (32, 8)]).is_err());
            assert_eq!(
                call(&mut b, &file, &[(40, 8)]).unwrap(),
                vec![data[40..48].to_vec()]
            );
            let found = end(b).found;
            assert!(found.is_empty(), "{found:#?}");
        }

        /// A request over `u32::MAX` bytes is refused before any buffer is
        /// allocated or any entry pushed.
        #[test]
        fn an_oversized_request_is_refused_before_anything_is_allocated() {
            let dir = TempDir::new().unwrap();
            let data = data();
            let file = file_of(&dir, &data);
            let mut b = Batches::new(FakeRing::new(&data, 2, Chooser::new(&[], vec![])), 2);
            let err = b
                .read(&file, &[(0, 8), (0, u32::MAX as usize + 1)])
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert!(
                b.ring().sq.is_empty() && b.ring().inflight.is_empty(),
                "nothing pushed"
            );
            std::mem::forget(b);
        }
    }

    #[cfg(all(target_os = "linux", feature = "uring"))]
    mod uring_only {
        use super::*;

        #[test]
        fn uring_reader_matches_blocking_reader() {
            let dir = TempDir::new().unwrap();
            let data: Vec<u8> = (0u8..=255).cycle().take(8192).collect();
            let file_a = write_file(&dir, "uring_a.bin", &data);
            let file_b = write_file(&dir, "uring_b.bin", &data);

            let Some(uring_reader) = UringBatchReader::probe(file_a) else {
                // This kernel/sandbox doesn't support io_uring - the whole
                // point of the probe is to make that a silent no-op for
                // the production path; the same must hold for the test.
                return;
            };
            let blocking_reader = BlockingBatchReader::new(file_b);

            let reqs = [(0u64, 100usize), (500, 250), (8000, 192), (0, 8192)];
            let uring_results = uring_reader.read_many(&reqs).unwrap();
            let blocking_results = blocking_reader.read_many(&reqs).unwrap();
            assert_eq!(uring_results, blocking_results);
        }

        #[test]
        fn uring_reader_short_read_at_eof_matches_blocking() {
            let dir = TempDir::new().unwrap();
            let data = [0xAAu8; 64];
            let file_a = write_file(&dir, "uring_short_a.bin", &data);
            let file_b = write_file(&dir, "uring_short_b.bin", &data);

            let Some(uring_reader) = UringBatchReader::probe(file_a) else {
                return;
            };
            let blocking_reader = BlockingBatchReader::new(file_b);

            let reqs = [(32u64, 64usize)]; // only 32 bytes available past offset 32
            let uring_results = uring_reader.read_many(&reqs).unwrap();
            let blocking_results = blocking_reader.read_many(&reqs).unwrap();
            assert_eq!(uring_results, blocking_results);
        }

        use std::io::Write;
        use std::os::unix::io::FromRawFd;
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        /// A ring, or `None` where io_uring is unavailable. With
        /// `SKEG_URING_REQUIRED` set (the Linux gate sets it) a missing ring
        /// fails the test instead of skipping it.
        fn ring_for(file: Arc<File>) -> Option<UringBatchReader> {
            let reader = UringBatchReader::probe(file);
            assert!(
                reader.is_some() || std::env::var_os("SKEG_URING_REQUIRED").is_none(),
                "io_uring required but unavailable"
            );
            reader
        }

        fn pipe() -> (Arc<File>, File) {
            let mut fds = [0; 2];
            assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
            // SAFETY: both descriptors were just created and are owned here.
            unsafe {
                (
                    Arc::new(File::from_raw_fd(fds[0])),
                    File::from_raw_fd(fds[1]),
                )
            }
        }

        /// Whether thread `tid` of this process is inside `io_uring_enter`.
        fn in_uring_enter(tid: i64) -> bool {
            std::fs::read_to_string(format!("/proc/self/task/{tid}/syscall")).is_ok_and(|s| {
                s.split_whitespace().next() == Some(&libc::SYS_io_uring_enter.to_string())
            })
        }

        /// `read_many` on its own thread: the thread's id and pthread, and
        /// where its result arrives.
        type Call = (
            i64,
            libc::pthread_t,
            mpsc::Receiver<io::Result<Vec<Vec<u8>>>>,
        );

        fn spawn_read(reader: &Arc<UringBatchReader>, reqs: Vec<(u64, usize)>) -> Call {
            let (id_tx, id_rx) = mpsc::channel();
            let (out_tx, out_rx) = mpsc::channel();
            let reader = Arc::clone(reader);
            std::thread::spawn(move || {
                // SAFETY: plain syscalls on the calling thread.
                id_tx
                    .send(unsafe { (libc::syscall(libc::SYS_gettid), libc::pthread_self()) })
                    .unwrap();
                let _ = out_tx.send(reader.read_many(&reqs));
            });
            let (tid, pthread) = id_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("the reader thread started");
            (tid, pthread, out_rx)
        }

        /// Until the call returned (`Some`) or its thread waits in
        /// `io_uring_enter` (`None`), within a deadline.
        fn returned_or_waiting(call: &Call) -> Option<io::Result<Vec<Vec<u8>>>> {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok(out) = call.2.try_recv() {
                    return Some(out);
                }
                if in_uring_enter(call.0) {
                    return None;
                }
                assert!(
                    Instant::now() < deadline,
                    "the call neither returned nor waited"
                );
                std::thread::yield_now();
            }
        }

        static USR1_HANDLED: AtomicU32 = AtomicU32::new(0);

        extern "C" fn on_usr1(_: libc::c_int) {
            USR1_HANDLED.fetch_add(1, Ordering::SeqCst);
        }

        /// A signal interrupts the wait while the read is in the kernel: the
        /// call goes on waiting and returns the bytes the read gets.
        #[test]
        fn an_interrupted_wait_still_returns_the_reads_bytes() {
            // SAFETY: installs a handler that only bumps an atomic; no
            // SA_RESTART, so the wait sees EINTR.
            unsafe {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = on_usr1 as extern "C" fn(libc::c_int) as usize;
                libc::sigemptyset(&mut sa.sa_mask);
                assert_eq!(libc::sigaction(libc::SIGUSR1, &sa, std::ptr::null_mut()), 0);
            }
            let (read_end, mut write_end) = pipe();
            let Some(reader) = ring_for(read_end) else {
                return;
            };
            let reader = Arc::new(reader);
            let call = spawn_read(&reader, vec![(0, 8)]);
            assert!(
                returned_or_waiting(&call).is_none(),
                "returned before any byte was written"
            );

            let handled = USR1_HANDLED.load(Ordering::SeqCst);
            // SAFETY: the thread is alive: it has not returned.
            assert_eq!(unsafe { libc::pthread_kill(call.1, libc::SIGUSR1) }, 0);
            let deadline = Instant::now() + Duration::from_secs(5);
            while USR1_HANDLED.load(Ordering::SeqCst) == handled {
                assert!(Instant::now() < deadline, "the signal was never handled");
                std::thread::yield_now();
            }
            if let Some(out) = returned_or_waiting(&call) {
                // Its read may still be in the kernel: end it with EOF, which
                // writes nothing, before failing.
                drop(write_end);
                panic!("returned while its read was in flight: {out:?}");
            }
            write_end.write_all(b"abcdefgh").unwrap();
            let out = call
                .2
                .recv_timeout(Duration::from_secs(5))
                .expect("the call returned");
            assert_eq!(out.unwrap(), vec![b"abcdefgh".to_vec()]);

            // Nothing of that call is left in the ring: the next one gets its own bytes.
            write_end.write_all(b"12345678").unwrap();
            assert_eq!(
                reader.read_many(&[(0, 8)]).unwrap(),
                vec![b"12345678".to_vec()]
            );
        }

        /// A failed read leaves nothing behind: the next batches, one over
        /// the ring's depth too, get exactly their own bytes.
        #[test]
        fn after_a_failed_read_the_next_batch_gets_exactly_its_bytes() {
            let dir = TempDir::new().unwrap();
            let data: Vec<u8> = (0..65_536u32).map(|i| (i * 7 % 251) as u8).collect();
            let file = write_file(&dir, "after_error.bin", &data);
            let Some(reader) = ring_for(file) else { return };
            // Offset -2 as the kernel reads it: EINVAL.
            let bad = u64::MAX - 1;
            let bytes = |reqs: &[(u64, usize)]| -> Vec<Vec<u8>> {
                reqs.iter()
                    .map(|&(o, n)| data[o as usize..o as usize + n].to_vec())
                    .collect()
            };

            let a: Vec<(u64, usize)> = std::iter::once((bad, 8))
                .chain((0..15).map(|i| (i * 8, 8)))
                .collect();
            assert!(reader.read_many(&a).is_err());
            let b = [(16u64, 8usize)];
            assert_eq!(
                reader.read_many(&b).unwrap(),
                bytes(&b),
                "a small batch after a failed one"
            );

            let big_a: Vec<(u64, usize)> = (0..1500u64)
                .map(|i| {
                    if i == 0 || i == 1100 {
                        (bad, 8)
                    } else {
                        (i * 8 % 60_000, 8)
                    }
                })
                .collect();
            assert!(reader.read_many(&big_a).is_err());
            let big_b: Vec<(u64, usize)> = (0..1500u64).map(|i| (i * 16 % 60_000, 16)).collect();
            assert_eq!(
                reader.read_many(&big_b).unwrap(),
                bytes(&big_b),
                "a batch over the ring's depth"
            );
        }

        /// A short read that is not the end goes on until the bytes asked
        /// for, as the blocking reader does; a real end stops it.
        #[test]
        fn a_short_read_goes_on_until_the_end() {
            let (read_end, mut write_end) = pipe();
            let Some(reader) = ring_for(read_end) else {
                return;
            };
            let reader = Arc::new(reader);
            write_end.write_all(b"abcd").unwrap();
            let call = spawn_read(&reader, vec![(0, 8)]);
            if let Some(out) = returned_or_waiting(&call) {
                drop(write_end);
                panic!("returned after a short read that was not the end: {out:?}");
            }
            write_end.write_all(b"efgh").unwrap();
            let out = call
                .2
                .recv_timeout(Duration::from_secs(5))
                .expect("the call returned");
            assert_eq!(out.unwrap(), vec![b"abcdefgh".to_vec()]);

            write_end.write_all(b"xyz").unwrap();
            drop(write_end);
            assert_eq!(
                reader.read_many(&[(0, 8)]).unwrap(),
                vec![b"xyz".to_vec()],
                "a real end"
            );
        }

        #[test]
        fn uring_reader_empty_request_list_is_noop() {
            let dir = TempDir::new().unwrap();
            let file = write_file(&dir, "uring_empty.bin", b"data");
            let Some(uring_reader) = UringBatchReader::probe(file) else {
                return;
            };
            assert_eq!(uring_reader.read_many(&[]).unwrap(), Vec::<Vec<u8>>::new());
        }
    }
}
