// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `skeg convert`: offline conversion of a store this build refuses to write
//! into a new store it can. Guarantees:
//!
//! - **Source held before and while it is read.** Every shard's existing
//!   lock file is opened (never created) and locked exclusively, all before
//!   any other source file is opened, all released if one fails. Before that
//!   the only access is listing the root and opening the lock files. Every
//!   file read afterwards borrows the locks and cannot outlive them.
//! - **Every shard or a refusal.** An entry named like a shard that is not a
//!   plain shard directory (a link, a file, another spelling of the number,
//!   a gap, a count other than `LAYOUT` declares) refuses the source. A
//!   skipped shard would be an unlocked shard.
//! - **Anchored reads only.** Source files are opened read-only, as regular
//!   files, beneath the root, one component at a time, no link followed: by
//!   path through [`SourceLocks::open`], or by the digest's walk through the
//!   same `skeg_platform::Dir` opens.
//!
//! A file cannot outlive the locks it was opened under. This compiles:
//!
//! ```no_run
//! # fn f(root: &std::path::Path) -> std::io::Result<()> {
//! let locks = skeg_server::convert::lock_source(root)?;
//! let file = locks.open(std::path::Path::new("shard-0/vindexes.registry"))?;
//! let _ = file.metadata();
//! drop(locks);
//! # Ok(()) }
//! ```
//!
//! and this does not:
//!
//! ```compile_fail
//! # fn f(root: &std::path::Path) -> std::io::Result<()> {
//! let locks = skeg_server::convert::lock_source(root)?;
//! let file = locks.open(std::path::Path::new("shard-0/vindexes.registry"))?;
//! drop(locks);
//! let _ = file.metadata();
//! # Ok(()) }
//! ```

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use skeg_platform::{Dir, ExclusiveDirLock, LOCK_FILE};

/// Every shard of a source, locked exclusively: the precondition of reading
/// any of it.
#[derive(Debug)]
pub struct SourceLocks {
    /// The root as it was named, for messages and the test probe.
    named: PathBuf,
    root: Dir,
    /// Each shard's directory as it was opened to be locked, and its lock:
    /// whatever its name comes to name later, this is the shard read.
    shards: Vec<(usize, Dir, ExclusiveDirLock)>,
}

/// A file of the source, open for reading for as long as the locks it was
/// opened under are held - it borrows them.
#[derive(Debug)]
pub struct SourceFile<'a> {
    file: File,
    _locks: PhantomData<&'a SourceLocks>,
}

impl Read for SourceFile<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.file.read(buf)
    }
}

impl Seek for SourceFile<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

impl SourceFile<'_> {
    /// Fill `buf` from `offset` without moving the file position.
    ///
    /// # Errors
    /// The read's error, or a file that ends first.
    pub fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.file, buf, offset)
    }

    /// Metadata from the descriptor.
    ///
    /// # Errors
    /// The `fstat` error.
    pub fn metadata(&self) -> io::Result<std::fs::Metadata> {
        self.file.metadata()
    }
}

fn refused(root: &Path, what: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "{} is not a source this build converts: {what}",
            root.display()
        ),
    )
}

/// Lock every shard of the store at `root`.
///
/// # Errors
/// No shard in the root, an entry named like a shard that is not a plain
/// shard directory, a gap in the numbering, a `LAYOUT` counting other
/// shards, a shard without its lock file (nothing is created in its place),
/// a shard another process holds, or an error listing the root.
pub fn lock_source(root: &Path) -> io::Result<SourceLocks> {
    lock_store(root, std::time::Duration::ZERO)
}

/// [`lock_source`] for a store this process has just closed, a destination
/// or a test's fixture: a shard's lock on its way out is waited for, as the
/// engine's own reopens wait. A process spawned while the destination was open inherits its
/// descriptors, and holds its locks until it execs.
///
/// # Errors
/// As [`lock_source`]; a shard is held elsewhere once the wait has passed.
pub(crate) fn lock_reopened(root: &Path) -> io::Result<SourceLocks> {
    lock_store(root, REOPEN_WAIT)
}

/// How long a store this process has just closed is waited for.
pub(crate) const REOPEN_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

/// Every shard of `root` locked, each lock waited for until `wait` has passed.
fn lock_store(root: &Path, wait: std::time::Duration) -> io::Result<SourceLocks> {
    const LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(2);
    let dir = Dir::open(root)?;
    #[cfg(test)]
    root_opened(root);
    let mut ids = Vec::new();
    // Listed from the root held, not by its path again: what is enumerated
    // is what is then locked and read.
    for (name, kind) in dir.entries()? {
        let Some(number) = name.to_str().and_then(|n| n.strip_prefix("shard-")) else {
            if name.as_encoded_bytes().starts_with(b"shard-") {
                return Err(refused(
                    root,
                    format!("{} is not a shard's name", name.display()),
                ));
            }
            continue;
        };
        // The one spelling the store writes: no sign, no leading zero.
        let id = number
            .parse::<usize>()
            .ok()
            .filter(|id| id.to_string() == number)
            .ok_or_else(|| refused(root, format!("shard-{number} is not a shard's name")))?;
        if kind != skeg_platform::Kind::Dir {
            return Err(refused(root, format!("shard-{id} is not a directory")));
        }
        ids.push(id);
    }
    if ids.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("{} holds no shard: it is not a store", root.display()),
        ));
    }
    ids.sort_unstable();
    if let Some(gap) = ids.iter().enumerate().find(|(i, id)| i != *id) {
        return Err(refused(
            root,
            format!("its shards stop being numbered in order at shard-{}", gap.0),
        ));
    }
    // Taken in order and kept in `shards`: a failure returns early and drops
    // the ones already held, releasing them.
    let mut shards = Vec::with_capacity(ids.len());
    for id in ids {
        let held = dir
            .subdir(std::ffi::OsStr::new(&format!("shard-{id}")))
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("shard-{id} of {} cannot be opened: {e}", root.display()),
                )
            })?;
        let deadline = std::time::Instant::now() + wait;
        let lock = loop {
            let tried = held
                .open_beneath(Path::new(LOCK_FILE))
                .and_then(ExclusiveDirLock::lock_existing);
            #[cfg(test)]
            if tried
                .as_ref()
                .is_err_and(|e| e.kind() == io::ErrorKind::WouldBlock)
            {
                probe(&SHARD_BUSY, root);
            }
            match tried {
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(LOCK_POLL);
                }
                other => break other,
            }
        }
        .map_err(|e| {
            let why = match e.kind() {
                io::ErrorKind::NotFound => {
                    "has no lock file: a store skeg opened always has one, and without it \
                     nothing keeps a writer out"
                }
                io::ErrorKind::WouldBlock => "is open by another process",
                _ => "cannot be locked",
            };
            io::Error::new(
                e.kind(),
                format!("shard-{id} of {} {why}: {e}", root.display()),
            )
        })?;
        #[cfg(test)]
        record(root, SourceEvent::Locked(id));
        shards.push((id, held, lock));
    }
    let locks = SourceLocks {
        named: root.to_path_buf(),
        root: dir,
        shards,
    };
    // A store that declares its shard count is held to it; one from before
    // the manifest declares nothing.
    match locks.open(Path::new("LAYOUT")) {
        Ok(f) => {
            // One byte past the encoding: enough to tell a file of the wrong
            // size, never more than that read before it is validated.
            let mut bytes = Vec::new();
            f.take(crate::layout_manifest::ENCODED_LEN as u64 + 1)
                .read_to_end(&mut bytes)?;
            let declared = crate::layout_manifest::LayoutManifest::decode(&bytes, root)?
                .shard_count()
                .get();
            if declared != locks.shards.len() {
                return Err(refused(
                    root,
                    format!(
                        "its LAYOUT declares {declared} shards and it holds {}",
                        locks.shards.len()
                    ),
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    Ok(locks)
}

impl SourceLocks {
    /// The shards held, by id, listed without building a list.
    pub fn shards(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.shards.iter().map(|(id, _, _)| *id)
    }

    /// Shards held, counted without building the list.
    pub(crate) fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// The path of shard `id` as the source was named, and a handle on the
    /// lock held on it, for a reader that opens the shard by path.
    #[cfg(test)]
    pub(crate) fn shard_held(&self, id: usize) -> io::Result<(PathBuf, skeg_platform::DirLock)> {
        let (_, _, lock) = self
            .shards
            .iter()
            .find(|(s, _, _)| *s == id)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("shard-{id} is not held"))
            })?;
        let path = self.named.join(format!("shard-{id}"));
        let shared = lock.shared_for_dir(&path)?;
        Ok((path, shared))
    }

    /// Shard `id`'s directory as held open for locking (not reopened by
    /// name), a handle on its lock (proven to be the one found beneath that
    /// directory), and its path for messages.
    pub(crate) fn shard_dir(
        &self,
        id: usize,
    ) -> io::Result<(&Dir, skeg_platform::DirLock, PathBuf)> {
        let (_, dir, lock) = self
            .shards
            .iter()
            .find(|(s, _, _)| *s == id)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("shard-{id} is not held"))
            })?;
        let shared = lock.shared_beneath(dir)?;
        Ok((dir, shared, self.named.join(format!("shard-{id}"))))
    }

    /// Open the regular file at `rel` (plain, beneath the root) for reading.
    ///
    /// # Errors
    /// `rel` not relative and plain, a link on the way, not a regular file,
    /// or the open's error.
    pub fn open(&self, rel: &Path) -> io::Result<SourceFile<'_>> {
        #[cfg(test)]
        record(&self.named, SourceEvent::Opened(rel.to_path_buf()));
        let file = self.root.open_beneath(rel).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("{} beneath {}: {e}", rel.display(), self.named.display()),
            )
        })?;
        Ok(SourceFile {
            file,
            _locks: PhantomData,
        })
    }
}

/// What a conversion did to its source, in order, for the tests to check
/// that nothing was opened before the last lock.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SourceEvent {
    Locked(usize),
    Opened(PathBuf),
}

/// Test probe: run once by the next `lock_source` of a root named `path`,
/// right after the root is opened and before anything else.
#[cfg(test)]
pub(crate) type RootProbe = (PathBuf, Box<dyn FnOnce() + Send>);
#[cfg(test)]
pub(crate) static ROOT_OPENED: parking_lot::Mutex<Vec<RootProbe>> =
    parking_lot::Mutex::new(Vec::new());

/// Test probe: run once by the next read of a source named `path`, right
/// after its keys are classified and before its values are read.
#[cfg(test)]
pub(crate) static CLASSIFIED: parking_lot::Mutex<Vec<RootProbe>> =
    parking_lot::Mutex::new(Vec::new());

/// Test probe: run once by the next lock of a root named `path` that finds
/// a shard held, before it waits or gives up.
#[cfg(test)]
pub(crate) static SHARD_BUSY: parking_lot::Mutex<Vec<RootProbe>> =
    parking_lot::Mutex::new(Vec::new());

/// Set in the child [`alone_in_a_child`] runs a test in.
#[cfg(test)]
pub(crate) const ALONE: &str = "SKEG_TEST_ALONE";

/// The test at `test` - the calling test's path - run alone in a child of
/// its own: no other test there spawns a process that would keep a lock
/// this process has just released, so a public entry, which refuses a held
/// store at once, can be called right after the test closed the store.
/// True in the parent once the child passed; false in the child, where the
/// test goes on.
#[cfg(test)]
pub(crate) fn alone_in_a_child(test: &str) -> bool {
    alone_within(test, ALONE_LIMIT)
}

/// How long a test alone in its child has, its output collected.
#[cfg(test)]
pub(crate) const ALONE_LIMIT: std::time::Duration = std::time::Duration::from_secs(600);

/// [`alone_in_a_child`] within `limit`: the child's run and its output both,
/// its group killed and gone however it ends (`crate::test_child::run_within`).
#[cfg(test)]
pub(crate) fn alone_within(test: &str, limit: std::time::Duration) -> bool {
    if std::env::var_os(ALONE).is_some() {
        return false;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(ALONE, "1");
    let (code, stdout, stderr, _) = crate::test_child::run_within(child, limit);
    println!("{stdout}");
    // The child's panic first: its stdout ends in a listing of its own.
    assert!(
        code == 0 && stdout.contains("1 passed"),
        "{test} in its child:\n{stderr}\n{stdout}"
    );
    true
}

#[cfg(test)]
fn root_opened(root: &Path) {
    probe(&ROOT_OPENED, root);
}

#[cfg(test)]
pub(crate) fn classified(root: &Path) {
    probe(&CLASSIFIED, root);
}

#[cfg(test)]
fn probe(probes: &parking_lot::Mutex<Vec<RootProbe>>, root: &Path) {
    let probe = {
        let mut probes = probes.lock();
        let i = probes.iter().position(|(p, _)| p == root);
        i.map(|i| probes.remove(i).1)
    };
    if let Some(probe) = probe {
        probe();
    }
}

#[cfg(test)]
pub(crate) static SOURCE_EVENTS: parking_lot::Mutex<Vec<(PathBuf, SourceEvent)>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
thread_local! {
    /// Off while a test measures this thread's allocations: the record of
    /// every test's events is not the measured code's memory.
    static RECORDING: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Sections that turn the record off on every thread: a measure of the
/// whole process, whose run records from threads it does not own.
#[cfg(test)]
static UNRECORDED_EVERYWHERE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn record(root: &Path, event: SourceEvent) {
    if RECORDING.with(std::cell::Cell::get)
        && UNRECORDED_EVERYWHERE.load(std::sync::atomic::Ordering::Acquire) == 0
    {
        SOURCE_EVENTS.lock().push((root.to_path_buf(), event));
    }
}

/// Whether this thread's source events are recorded.
#[cfg(test)]
pub(crate) fn recording() -> bool {
    RECORDING.with(std::cell::Cell::get)
}

/// `f` with this thread's source events unrecorded.
#[cfg(test)]
pub(crate) fn unrecorded<R>(f: impl FnOnce() -> R) -> R {
    /// Recording back as it was however the call ends, unwinding included:
    /// a section inside another leaves it off.
    struct Resume(bool);
    impl Drop for Resume {
        fn drop(&mut self) {
            let was = self.0;
            let _ = RECORDING.try_with(|r| r.set(was));
        }
    }
    let _resume = Resume(RECORDING.with(|r| r.replace(false)));
    f()
}

/// `f` with the source events of every thread unrecorded; as before however
/// the call ends, unwinding included.
#[cfg(test)]
pub(crate) fn unrecorded_everywhere<R>(f: impl FnOnce() -> R) -> R {
    use std::sync::atomic::Ordering;
    struct Resume;
    impl Drop for Resume {
        fn drop(&mut self) {
            UNRECORDED_EVERYWHERE.fetch_sub(1, Ordering::AcqRel);
        }
    }
    UNRECORDED_EVERYWHERE.fetch_add(1, Ordering::AcqRel);
    let _resume = Resume;
    f()
}

#[cfg(test)]
pub(crate) fn events_of(root: &Path) -> Vec<SourceEvent> {
    SOURCE_EVENTS
        .lock()
        .iter()
        .filter(|(r, _)| r == root)
        .map(|(_, e)| e.clone())
        .collect()
}

pub(crate) mod budget;
mod copy;
mod declare;
mod destination;
mod digest;
/// The most converted writes past the shards' admission at once: what a
/// conversion's flush finds written meanwhile.
pub(crate) use copy::WRITES_IN_FLIGHT;
mod classify;
pub(crate) mod diagnostics;
pub(crate) mod fold;
mod kv_stream;
mod run;
pub(crate) mod source072;
pub(crate) mod source_kv;
pub(crate) mod spill;
#[cfg(test)]
pub(crate) mod test_store;
mod trace;
pub(crate) mod writer;

pub use budget::{CONVERSION_PROMISE_STEP, CONVERSION_QUERY_CACHE_BYTES, DEFAULT_BUDGET};
pub use copy::{Carried, Converted, CurrentCarried, PrefixedKeys, RoutedCarried};
pub use declare::{CheckedFile, DeclareError, DeclareOutcome, DeclareReached, declare, headline};
pub use destination::{
    Destination, DestinationError, Reached, check_destination, create_destination,
};
pub use digest::{Change, SourceDigest, differences};
pub use run::{
    DestinationState, LISTING_FIRST, LISTING_SECOND, NotDecided, Outcome, Phase, Report,
    SourceCheck, run, run_with,
};

/// A converted destination preallocates every shard's segments: tests that
/// make one take turns, so the disk holds one at a time.
#[cfg(test)]
pub(crate) static DESTINATIONS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
mod tests;

#[cfg(test)]
mod memory_tests;

#[cfg(test)]
mod flush_estimate_tests;
#[cfg(test)]
mod open_bound_tests;

#[cfg(test)]
mod reopen_tests;
