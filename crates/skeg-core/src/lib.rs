// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! `skeg-core` - vLog, index, compaction, cache, group commit.

pub mod backup;
pub mod cache;
/// Where maintenance spends a poll.
///
/// A poll that did not hand the executor back was doing something, and the
/// engine's counters only say WHICH kinds of work it touched - not how much of
/// the poll each one took. These are the synchronous stretches inside it,
/// timed separately so a stall can be read as "half of it was walking records
/// and a third was copying" instead of "a scan happened somewhere in it".
///
/// The sections are DISJOINT: entering one while another is running is a bug,
/// not a nesting to be unpicked later, because the same nanoseconds would be
/// counted twice and the shares would add up past the poll. What no section
/// claims is residue, and residue is not evidence about any of them.
///
/// Per thread for attribution, and process-wide only as an aggregate: a
/// maintenance on another shard finishing its own work between two readings
/// would otherwise land in this poll's share. Two clock reads per section
/// entered, and the sections are whole walks and whole copies, not records.
///
/// They measure elapsed time, which includes any moment the thread spent
/// descheduled. They are not CPU measurements.
pub mod sections {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// One kind of synchronous work inside a maintenance poll.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Section {
        /// Walking the records of a window: decode and the index lookups that
        /// decide what each one is.
        Walk = 0,
        /// Copying a record out of a window, to hand to the append path.
        Copy = 1,
        /// Pointing the index at a relocated record.
        Index = 2,
        /// Letting a window's buffer go.
        Release = 3,
        /// Reading a record's header and key out of the window, to decide and
        /// to repoint with.
        Decode = 4,
        /// Counting the record bytes a window holds, for the receipt.
        Count = 5,
    }

    const COUNT: usize = 6;

    thread_local! {
        static HERE: [Cell<u64>; COUNT] = const { [const { Cell::new(0) }; COUNT] };
        /// The section this thread is inside, if any. Sections are disjoint,
        /// so this is how one notices it has stopped being true.
        static INSIDE: Cell<Option<Section>> = const { Cell::new(None) };
    }
    static EVERYWHERE: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

    /// Nanoseconds this thread has spent in `section`. The number to attribute
    /// a poll with: the poll ran here.
    #[must_use]
    pub fn nanos_on_this_thread(section: Section) -> u64 {
        HERE.with(|here| here[section as usize].get())
    }

    /// Nanoseconds every thread has spent in `section`. An aggregate, not an
    /// attribution.
    #[must_use]
    pub fn nanos_everywhere(section: Section) -> u64 {
        EVERYWHERE[section as usize].load(Ordering::Acquire)
    }

    /// Run `work` as `section`, counting how long it took.
    pub(crate) fn timed<T>(section: Section, work: impl FnOnce() -> T) -> T {
        let _inside = Inside::enter(section);
        work()
    }

    /// The section a thread is in, and the one it goes back to.
    ///
    /// A guard rather than a pair of statements: `work` can panic, and a
    /// thread left marked as being inside a section would make every later
    /// section on it look like an overlap - the assertion would fire on
    /// innocent code, and the first thing anyone would do is delete it.
    struct Inside {
        outer: Option<Section>,
        section: Section,
        at: std::time::Instant,
    }

    impl Inside {
        fn enter(section: Section) -> Self {
            let outer = INSIDE.with(|inside| inside.replace(Some(section)));
            debug_assert!(
                outer.is_none(),
                "{section:?} started inside {outer:?}: sections must not overlap, or \
                 the same nanoseconds are counted twice"
            );
            Self {
                outer,
                section,
                at: std::time::Instant::now(),
            }
        }
    }

    impl Drop for Inside {
        fn drop(&mut self) {
            let took = self.at.elapsed().as_nanos() as u64;
            HERE.with(|here| {
                let slot = &here[self.section as usize];
                slot.set(slot.get() + took);
            });
            EVERYWHERE[self.section as usize].fetch_add(took, Ordering::AcqRel);
            INSIDE.with(|inside| inside.set(self.outer));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A section whose work panics leaves the thread free of it.
        #[test]
        fn a_panic_does_not_leave_the_thread_inside_a_section() {
            let panicked = std::panic::catch_unwind(|| {
                timed(Section::Walk, || panic!("the work went wrong"));
            });
            assert!(panicked.is_err(), "the panic has to reach the caller");
            assert_eq!(
                INSIDE.with(Cell::get),
                None,
                "the thread is still marked as being inside a section"
            );
            // And the next section is not taken for an overlap.
            timed(Section::Copy, || ());
        }
    }
}

/// Run `walk` as [`sections::Section::Walk`].
pub(crate) fn scanning<T>(walk: impl FnOnce() -> T) -> T {
    sections::timed(sections::Section::Walk, walk)
}

#[cfg(test)]
mod section_tests {
    /// One thread's walk is not another thread's. A poll is attributed with
    /// the thread it ran on, and a maintenance finishing elsewhere between two
    /// readings would otherwise be charged to it - enough, on a short poll, to
    /// claim more than the whole poll was spent walking.
    #[test]
    fn a_walk_on_another_thread_is_not_charged_to_this_one() {
        use super::sections::Section;
        let here_before = super::sections::nanos_on_this_thread(Section::Walk);
        let everywhere_before = super::sections::nanos_everywhere(Section::Walk);
        std::thread::spawn(|| {
            super::scanning(|| std::thread::sleep(std::time::Duration::from_millis(20)));
        })
        .join()
        .unwrap();
        assert_eq!(
            super::sections::nanos_on_this_thread(Section::Walk),
            here_before,
            "another thread's walk landed in this thread's attribution"
        );
        assert!(
            super::sections::nanos_everywhere(Section::Walk) >= everywhere_before + 15_000_000,
            "the aggregate has to have seen it"
        );
    }

    /// And this thread's walk is counted where it happened.
    #[test]
    fn a_walk_here_is_counted_here() {
        use super::sections::Section;
        let before = super::sections::nanos_on_this_thread(Section::Walk);
        super::scanning(|| std::thread::sleep(std::time::Duration::from_millis(10)));
        assert!(
            super::sections::nanos_on_this_thread(Section::Walk) >= before + 8_000_000,
            "a walk on this thread was not attributed to it"
        );
    }
}

pub(crate) mod commit_trigger;
pub(crate) mod compaction_budget;
pub mod counter;
pub(crate) mod dir_lock_retry;
pub mod failpoint;
pub mod group_commit;
pub mod index;
pub mod keyspace;
pub mod partition;
pub mod record;
pub mod segment;
mod segment_lookup;
pub(crate) mod shared_committer;
pub mod snapshot;
pub mod verify;
pub mod vlog;
pub mod window;

pub use cache::S3Fifo;
pub use group_commit::Durability;
pub use index::{Index, IndexEntry};
pub use record::{Record, RecordKind};
pub use vlog::{
    BoundedGet, ScanCredit, ScanLoan, SharedTenantDisk, SnapshotLag, TenantView, VLog,
    new_shared_disk,
};

pub type Result<T> = std::result::Result<T, Error>;

/// Errors produced by skeg-core operations.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("CRC mismatch: computed {expected:#010x}, stored {got:#010x}")]
    CrcMismatch { expected: u32, got: u32 },

    #[error("invalid record: {msg}")]
    InvalidRecord { msg: &'static str },

    #[error("unknown record kind: {kind:#04x}")]
    UnknownKind { kind: u8 },

    /// A segment read to an unreadable record with bytes written after it:
    /// what it holds past `offset` is not known, so nothing may be decided or
    /// deleted on what was read before it.
    #[error("segment {segment} unreadable at byte {offset}, with data after it")]
    SegmentUnreadable { segment: u16, offset: u64 },

    #[error("tenant disk quota exceeded")]
    DiskQuota,
}

/// A counting allocator, for the tests that have to know what a structure
/// really asked the allocator for rather than what a formula says it did.
///
/// Per thread, because the test binary runs tests in parallel and a process
/// counter would be everyone's. The thread-local is const-initialised so the
/// counter itself never allocates on first touch, which would recurse.
/// The crate denies `unsafe_code`; a global allocator cannot be written without
/// it. This module exists only under `cfg(test)`, never ships, and its methods
/// forward to `System` unchanged.
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) mod counting_allocator {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicIsize, Ordering};

    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        /// The highest `LIVE` has been since the last reset. A measurement
        /// taken after the fact sees what a window KEPT, and a window that
        /// allocated a gigabyte and freed it before returning looks identical
        /// to one that allocated nothing.
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }

    pub struct Counting;

    // SAFETY: every method forwards to `System` unchanged and only adds
    // bookkeeping in a `Cell` that allocates nothing, so the allocator's
    // contract is `System`'s.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let pointer = unsafe { System.alloc(layout) };
            if !pointer.is_null() {
                add(layout.size() as isize);
            }
            pointer
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            add(-(layout.size() as isize));
            unsafe { System.dealloc(pointer, layout) };
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let moved = unsafe { System.realloc(pointer, layout, new_size) };
            if !moved.is_null() {
                add(new_size as isize - layout.size() as isize);
            }
            moved
        }
    }

    /// The same two numbers for the whole process.
    ///
    /// Per-thread is the sharper instrument when the work stays on one thread:
    /// it excludes every other test in a parallel run. But maintenance reads
    /// on a blocking pool and writes through a committer thread, and a buffer
    /// allocated here and freed there would look, to a per-thread counter,
    /// like memory that never came back. Work that crosses threads is measured
    /// process-wide, and the tests that do it say so by running alone.
    static GLOBAL_LIVE: AtomicIsize = AtomicIsize::new(0);
    static GLOBAL_PEAK: AtomicIsize = AtomicIsize::new(0);

    fn add(delta: isize) {
        let now = GLOBAL_LIVE.fetch_add(delta, Ordering::Relaxed) + delta;
        GLOBAL_PEAK.fetch_max(now, Ordering::Relaxed);
        // A thread that has already destroyed its locals is past counting.
        let _ = LIVE.try_with(|live| {
            let now = live.get() + delta;
            live.set(now);
            let _ = PEAK.try_with(|peak| {
                if now > peak.get() {
                    peak.set(now);
                }
            });
        });
    }

    /// Bytes this thread has allocated and not freed, as the allocator saw it.
    #[must_use]
    pub fn live_bytes() -> isize {
        LIVE.with(Cell::get)
    }

    /// Start a window: the peak follows what is live from here on.
    pub fn reset_peak() {
        let live = LIVE.with(Cell::get);
        PEAK.with(|peak| peak.set(live));
    }

    /// Bytes this PROCESS has allocated and not freed.
    #[must_use]
    pub fn global_live_bytes() -> isize {
        GLOBAL_LIVE.load(Ordering::Relaxed)
    }

    /// Start a process-wide window.
    pub fn reset_global_peak() {
        GLOBAL_PEAK.store(GLOBAL_LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    /// The highest process-wide live total since [`reset_global_peak`].
    #[must_use]
    pub fn global_peak_bytes() -> isize {
        GLOBAL_PEAK.load(Ordering::Relaxed)
    }

    /// The highest live total seen since [`reset_peak`].
    #[must_use]
    pub fn peak_bytes() -> isize {
        PEAK.with(Cell::get)
    }

    #[test]
    fn allocator_peak_remembers_storage_freed_before_the_result() {
        let before = live_bytes();
        reset_peak();
        let scratch = std::hint::black_box(vec![0u8; 128 * 1024]);
        drop(scratch);
        let result = std::hint::black_box(vec![0u8; 16 * 1024]);
        let peak = peak_bytes();
        let after = live_bytes();
        assert_eq!(peak - before, 128 * 1024);
        assert_eq!(after - before, 16 * 1024);
        // Resetting the window must discard the previous high-water mark.
        reset_peak();
        assert_eq!(peak_bytes(), after);
        drop(result);
    }

    #[test]
    fn allocator_peak_equal_to_final_does_not_mean_no_temporary_storage() {
        let before = live_bytes();
        reset_peak();
        let scratch = std::hint::black_box(vec![0u8; 16 * 1024]);
        assert_eq!(live_bytes() - before, 16 * 1024);
        drop(scratch);
        assert_eq!(live_bytes(), before);
        let result = std::hint::black_box(vec![0u8; 128 * 1024]);
        assert_eq!(peak_bytes(), live_bytes());
        assert_eq!(live_bytes() - before, 128 * 1024);
        drop(result);
    }
}

#[cfg(test)]
#[global_allocator]
static COUNTING: counting_allocator::Counting = counting_allocator::Counting;
