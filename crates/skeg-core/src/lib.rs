#![deny(unsafe_code)]

//! `skeg-core` - vLog, index, compaction, cache, group commit.

pub mod cache;
pub(crate) mod compaction_budget;
pub mod failpoint;
pub mod group_commit;
pub mod index;
pub mod record;
pub mod segment;
pub(crate) mod shared_committer;
pub mod snapshot;
pub mod vlog;

pub use cache::S3Fifo;
pub use group_commit::Durability;
pub use index::{Index, IndexEntry};
pub use record::{Record, RecordKind};
pub use vlog::{BoundedGet, SharedTenantDisk, TenantView, VLog, new_shared_disk};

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
