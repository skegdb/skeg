// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]
// Quantizer hot loops use explicit indexing because the inner kernels
// stride multiple buffers in lockstep; rewriting with enumerate hurts
// codegen for the NEON path.
#![allow(clippy::needless_range_loop)]
// Bench scaffolds and a few large-arity tuning functions get flagged
// for too_many_arguments. Refactoring to config structs would only add
// boilerplate without improving call sites.
#![allow(clippy::too_many_arguments)]
// `Box<dyn Fn(&[...]) -> Vec<...>>` style aliases in the quant trait
// are clearer than typedefs in context.
#![allow(clippy::type_complexity)]

//! `skeg-vector` - the vector tier.
//!
//! The flat-scan tier: [`FlatIndex`] holds vectors at f32 precision
//! and, for the int8 and binary kinds, a compact [`QuantizedVectors`] form
//! that a brute-force scan walks fast. A search scans the quantized proxy for
//! a candidate set, then re-ranks survivors with exact f32 cosine.
//!
//! The Vamana graph is layered on top of the same vector storage.

// RSS benches only (`--features bench-jemalloc`): the server's allocator, so a
// bench that measures resident memory measures the same allocator production
// runs. Never on in a normal build of this library.
#[cfg(all(test, feature = "bench-jemalloc"))]
#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;
/// The allocator this test binary links, under the same `cfg` as the
/// `#[global_allocator]` it names: a build that installs one declares it.
#[cfg(all(test, feature = "bench-jemalloc"))]
pub(crate) const ALLOCATOR: &str = "jemalloc";

/// The server's jemalloc tuning, so an RSS bench measures the configuration
/// production runs and not jemalloc's defaults (`skeg-server/src/main.rs`).
#[cfg(all(test, feature = "bench-jemalloc"))]
#[allow(non_upper_case_globals, unsafe_code)]
#[unsafe(export_name = "_rjem_malloc_conf")]
pub static malloc_conf: Option<&'static core::ffi::c_char> = Some(unsafe {
    &*if cfg!(target_os = "macos") {
        c"dirty_decay_ms:1000,muzzy_decay_ms:0"
    } else {
        c"background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0"
    }
    .as_ptr()
});

mod balance;
pub mod contract;
pub mod failpoint;
mod flat;
pub mod fold_load;
mod ivf_router;
mod quant;
pub mod query_cache;
mod source;
mod space;
mod tq1_control;
mod turboquant;
mod vamana;
mod visited;

#[cfg(test)]
mod contract_engine_tests;
#[cfg(test)]
mod exclude_tests;

/// Which physical copy of a vector id is the live one.
///
/// A vector id can exist in more than one place at once - two shards during a
/// reshard, a base row and a delta row during a fold, a boundary replica - and
/// "newest wins" cannot rest on WHERE a copy sits: a higher LSM layer, a lower
/// shard number, the order a map happened to be iterated in. Position is not
/// identity. A copy that moves keeps its position and loses its history, and
/// the engine would then have no way to tell the value a write replaced from
/// the value that replaced it.
///
/// This is that fact, carried with the row: monotone per `(index, id)`,
/// allocated by whoever performs a user write, and CARRIED unchanged by
/// anything that only relocates a row (a reshard move, a boundary replica, a
/// fold). Higher wins. Ties fall back to the positional rule, so a store
/// where nothing has been versioned is ordered by position alone.
///
/// [`LEGACY`](VectorVersion::LEGACY) - zero - is what every row written without
/// a version carries. It loses against every real version and ties with
/// itself, which is what makes the upgrade a no-op on data at rest.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct VectorVersion(u64);

impl VectorVersion {
    /// The version of a row written before versions existed. Loses against
    /// every allocated version; ties with itself.
    pub const LEGACY: Self = Self(0);

    /// A version from its raw counter value.
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    /// The raw counter value. For encoding and for the shard-side allocator.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// True for a row that predates versioning.
    #[must_use]
    pub const fn is_legacy(self) -> bool {
        self.0 == 0
    }

    /// The next version after this one. Saturating: an allocator that has
    /// issued 2^64 versions for one id has other problems, and wrapping to
    /// zero would turn every later row into a legacy one.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl std::fmt::Display for VectorVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// A row the caller rules out of a search, asked with its id and the version
/// the index holds for it. An excluded row is treated as a tombstone is: it
/// never enters the answer and takes no re-rank read or top-k slot. A graph
/// walk may still pass through it, so excluding rows narrows the answer
/// without promising the walk finds what lies past them.
pub type Exclude<'a> = &'a dyn Fn(u64, VectorVersion) -> bool;

pub use balance::{balanced_kmeans, nearest_centroid};
pub use flat::FlatIndex;
pub use ivf_router::{IvfRouter, centroids_admitted};
pub use quant::{
    MAX_VECTOR_DIM, QuantKind, QuantizedVectors, QueryCode, TQ1_HYBRID_MIN_DIM, Tq1ProxyMode,
    tq1_proxy_mode_for,
};
pub use query_cache::{
    Credit, DEFAULT_QUERY_CACHE_BYTES, QueryCacheGovernor, QueryCacheStats,
    install_query_cache_budget, process_query_cache,
};
pub use source::{InMemoryVectorSource, MmapVectorSource, VectorSource};
pub use space::{BuildMetric, Space};
pub use tq1_control::{SHADOW_EVERY, Tq1ProxyController};
pub use turboquant::{FastRotation, Rotation, TurboQuant1, TurboQuant2, TurboQuant4};
pub use vamana::{
    ConsolidateBuilt, ConsolidateJob, ConsolidatePace, DeletePatchBuilt, DeletePatchJob,
    DiskVamanaIndex, EntryCache, FinishOutcome, FinishResult, FlushBuilt, FlushJob, IndexMemory,
    IvfBuilt, IvfJob, LiveSample, LiveWindow, MAX_L_BUILD, MAX_L_SEARCH, MaintenanceKind,
    MergeBlocked, PayloadRef, PhysicalRows, Placement, RecodeJob, Recoded, RunMergeBuilt,
    RunMergeJob, RunsMergePlan, SearchPlan, SearchStats, SpeedAlreadySet, VamanaConfig,
    VamanaIndex, build_phase_times_ns, delta_log_records_versions, insert_record_bytes,
    reset_build_phase_times, run_vacuum_debt, set_speed_enabled,
};
pub use vamana::{
    DEFAULT_SPEED_WINDOW, DEFAULT_VACUUM_GARBAGE, configured_thread_cap, consolidate_threads,
    install_consolidate_threads, install_max_maintenance_threads, install_return_freed_memory,
    install_speed_window, install_vacuum_garbage, max_maintenance_threads, serving_threads,
    speed_window,
};
pub use vamana::{
    create_scratch_bytes, entry_cache_bytes, index_fixed_heap_bytes, install_entry_cache,
    open_heap_bound, open_heap_bound_for, row_cache_bound,
};
pub use visited::VisitedBitset;

/// The same counting allocator `skeg-core` installs for its own tests.
///
/// A claim that a query holds ten candidates and not a hundred thousand is
/// not a claim that can be read off the code: it is a measurement, and this
/// is what measures it here.
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) mod counting_allocator {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        /// Everything this thread has ever allocated, freed or not. A peak
        /// cannot see a buffer that was released before the next one was
        /// taken, so a copy made where one already ended is invisible to it
        /// and plain in this.
        static TOTAL: Cell<usize> = const { Cell::new(0) };
        /// How many allocations this thread has made. A cost paid once per
        /// row shows in this whatever the row's size.
        static COUNT: Cell<usize> = const { Cell::new(0) };
        /// The highest `LIVE` has been since the last reset. A measurement
        /// taken after the fact sees what a window KEPT, and a window that
        /// allocated a gigabyte and freed it before returning looks identical
        /// to one that allocated nothing.
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }

    #[cfg_attr(any(skeg_rerank_bench, feature = "bench-jemalloc"), allow(dead_code))]
    pub struct Counting;

    // SAFETY: every method forwards to `System` unchanged and only adds
    // bookkeeping in a `Cell` that allocates nothing, so the allocator's
    // contract is `System`'s.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let pointer = unsafe { System.alloc(layout) };
            if !pointer.is_null() {
                let _ = COUNT.try_with(|count| count.set(count.get() + 1));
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

    #[cfg_attr(any(skeg_rerank_bench, feature = "bench-jemalloc"), allow(dead_code))]
    fn add(delta: isize) {
        if delta > 0 {
            let _ = TOTAL.try_with(|total| total.set(total.get() + delta as usize));
        }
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

    /// Bytes this thread has ever allocated, whether or not they were freed.
    #[must_use]
    pub fn total_bytes() -> usize {
        TOTAL.with(Cell::get)
    }

    /// How many allocations this thread has made.
    #[must_use]
    pub fn allocations() -> usize {
        COUNT.with(Cell::get)
    }

    /// Start a window: the peak follows what is live from here on.
    pub fn reset_peak() {
        let live = LIVE.with(Cell::get);
        PEAK.with(|peak| peak.set(live));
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

#[cfg(all(test, not(skeg_rerank_bench), not(feature = "bench-jemalloc")))]
#[global_allocator]
static COUNTING: counting_allocator::Counting = counting_allocator::Counting;
#[cfg(all(test, not(skeg_rerank_bench), not(feature = "bench-jemalloc")))]
pub(crate) const ALLOCATOR: &str = "system/counting";
#[cfg(all(test, skeg_rerank_bench, not(feature = "bench-jemalloc")))]
pub(crate) const ALLOCATOR: &str = "system";

/// One line a bench prints before measuring memory, and its runner checks
/// before comparing that memory with the server's.
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) fn allocator_identity() -> String {
    #[cfg(feature = "bench-jemalloc")]
    // SAFETY: `malloc_conf` points at a NUL-terminated C string literal.
    let conf = unsafe { std::ffi::CStr::from_ptr(malloc_conf.expect("jemalloc tuning")) }
        .to_string_lossy()
        .into_owned();
    #[cfg(not(feature = "bench-jemalloc"))]
    let conf = String::from("-");
    format!(
        "allocator={ALLOCATOR} bench-jemalloc={} failpoints={} malloc_conf={conf}",
        cfg!(feature = "bench-jemalloc"),
        cfg!(feature = "failpoints")
    )
}

#[cfg(test)]
mod allocator_identity_tests {
    use super::{ALLOCATOR, allocator_identity, counting_allocator};

    #[test]
    fn the_declared_allocator_is_the_linked_one() {
        let line = allocator_identity();
        assert!(
            line.starts_with(&format!("allocator={ALLOCATOR} ")),
            "{line}"
        );
        // Only the counting allocator sees this allocation.
        let before = counting_allocator::live_bytes();
        let v = std::hint::black_box(vec![0u8; 4096]);
        let counted = counting_allocator::live_bytes() - before == 4096;
        drop(v);
        assert_eq!(counted, ALLOCATOR == "system/counting", "{line}");
        assert_eq!(
            line.contains("malloc_conf=background_thread:true"),
            ALLOCATOR == "jemalloc" && !cfg!(target_os = "macos"),
            "{line}"
        );
        assert_eq!(
            line.contains("dirty_decay_ms:1000"),
            ALLOCATOR == "jemalloc",
            "{line}"
        );
    }
}
