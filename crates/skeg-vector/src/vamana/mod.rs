// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The Vamana graph index (DiskANN-style ANN).
//!
//! Vamana builds a single directed graph over `N` points where every node has
//! at most `R` out-edges, navigable from one entry point (the medoid). It is
//! the algorithmic core of the vector tier beyond flat scan.
//!
//! Reference: the `DiskANN` paper (Subramanya et al., 2019).
//!
//! # Where things live
//!
//! | module | subject |
//! |---|---|
//! | [`build`] | making a graph: greedy walk, robust prune, concurrent insert, connectivity repair |
//! | [`format`] | the files a segment owns, with their magics and headers |
//! | [`wal`] | the delta WAL: framing, the two on-disk formats, replay |
//! | [`search`] | the read path: walk, filtered and adaptive variants, range queries, traces |
//! | [`ivf`] | the segment's side of the IVF router and its attribute column |
//! | [`lsm`] | flush, run merge, fold and delete-patch, with their off-thread begin/finish pairs |
//! | this file | the types, open and recovery, and the write path |
//!
//! `DiskVamanaIndex`'s inherent impl is deliberately spread across several of
//! these: Rust allows that within a crate, and it costs no indirection - the
//! methods in `search.rs` are the same methods on the same type. The split
//! introduced no trait, no wrapper and no dynamic dispatch of its own; the
//! `&dyn VectorSource` and `&dyn Fn` parameters in these signatures are the
//! ones the code already had.
//!
//! # Two things that surprise a reader
//!
//! **`Node` and `MAX_R` stayed here**, even though the algorithms using them
//! moved out. They are used about equally by this file and by [`build`], so
//! they are shared vocabulary and belong where both can see them without
//! importing. Distances and query preparation are not here at all: every one
//! goes through [`crate::Space`].
//!
//! The segment filenames in [`format`] stayed for the stronger reason: 18 of
//! the 26 items there are still called from this file, so that module is
//! substrate for the whole lifecycle rather than a layer beneath it.
//!
//! **This module requires POSIX**, in two places rather than one. Both
//! [`format`] and this file read through `std::os::unix::fs::FileExt`
//! (`read_exact_at`), which the monolith imported once for everybody and which
//! the split now declares in each file that uses it. The tests additionally
//! use `PermissionsExt` to make a directory unwritable. So a Windows port
//! would have to answer positioned reads twice and the test fixtures once -
//! not the single import an earlier draft of this note claimed.

mod build;
mod format;
mod fsx;
mod ivf;
mod lsm;
mod open_bound;
mod sized_table;
mod walk;
pub use open_bound::{open_heap_bound, open_heap_bound_for};
pub use recode::{RecodeJob, Recoded};
#[cfg(test)]
mod base_protocol_trace;
#[cfg(test)]
mod ivf_protocol_tests;
mod precedence;
mod reclaim;
mod recode;
mod search;
pub mod stats;
mod wal;

pub use build::{build_phase_times_ns, reset_build_phase_times};

use build::{
    BUILD_BACKEDGE_NS, BUILD_PRUNE_NS, BUILD_WALK_NS, BuildScratch, SearchList, approximate_medoid,
    build_disk_graph, build_disk_graph_until, build_patched_graph, disk_build_config,
    greedy_search, init_random_graph, patch_connectivity, patch_graph, run_pass_parallel,
};

use format::{
    BASE_ID_FILE, FORMAT_VERSION, GRAPH_FILE, GRAPH_MAGIC, HEADER_LEN, TIER_CACHE_FILE,
    TIER_CACHE_HEADER, TIER_CHUNK_BYTES, TIER_CHUNK_ROWS, TIER_FILE, VEC_MAGIC,
    VECTOR_WRITE_BUFFER_BYTES, VECTORS_FILE, read_tier, read_tier_cache, read_versions,
    save_segment, write_tier, write_tier_cache,
};

use crate::contract::{IndexContract, RerankSpec};
use sized_table::SizedTable;
pub use stats::{EntryCache, SearchPlan, SearchStats};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;
use wal::{
    DELTA_LOG_FILE, DeltaWalFormat, DeltaWalOp, decode_wal, encode_wal_record, write_framed_wal,
};
pub use wal::{PayloadRef, delta_log_records_versions, insert_record_bytes};

use ahash::{AHashMap, AHashSet};
use parking_lot::Mutex;
use smallvec::SmallVec;

use crate::Space;
use crate::VectorVersion;
use crate::ivf_router::{IvfRouter, KMEANS_PARTS};
use crate::quant::{MAX_VECTOR_DIM, QuantKind, QuantizedVectors, Tq1ProxyMode};
use crate::query_cache::{Credit, QueryCacheGovernor};
use crate::source::{
    InMemoryVectorSource, MmapVectorSource, SHARED_ROW_BYTES, SharedRow, SharedVectorSource,
    VectorSource,
};
use crate::tq1_control::Tq1ProxyController;
use crate::visited::VisitedBitset;

/// Internal dense vector id (0..n).
pub type VecId = u32;

/// Maximum out-degree the `Node` can physically hold.
const MAX_R: usize = 64;

/// Largest candidate list the graph builder may allocate per in-flight point.
/// It has the same memory shape as a query beam, so it shares that ceiling.
pub const MAX_L_BUILD: usize = MAX_L_SEARCH;

/// The largest search list length an index may be created with or opened
/// at. `L` sizes the walk's candidate list, a `SmallVec::with_capacity(L + 1)`
/// per segment per search; a request-side clamp bounded what a query could
/// ask for, but an index's own `L`, persisted in its header, bypassed it:
/// `VSEARCH` with `l_search = 0` takes the header's value, and a header of
/// `u32::MAX` sized a beam of tens of GiB on the first search. One ceiling,
/// here, checked on the create's argument and on the header at open,
/// because the header is persisted input too.
pub const MAX_L_SEARCH: usize = 8_192;

/// The one check behind [`MAX_L_SEARCH`]: a create's argument, a header at
/// open, a search override, a build's config and a save all go through
/// here, so no path can build, persist or walk with an `L` another path
/// would refuse. `zero_means_default` admits `0` where it stands for the
/// index's own `L` (a search override); everywhere else `0` is no list.
fn check_l_search(l_search: usize, zero_means_default: bool) -> io::Result<()> {
    if (l_search == 0 && !zero_means_default) || l_search > MAX_L_SEARCH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("l_search must be between 1 and {MAX_L_SEARCH}, got {l_search}"),
        ));
    }
    Ok(())
}

// -- graph node ----------------------------------------------------------------

/// One graph node: a bounded out-edge list.
///
/// `#[repr(C)]` + `Pod` guarantee the in-memory layout matches the
/// `graph.vmn` file layout exactly (one little-endian `u32` for `degree`
/// then `MAX_R` little-endian `u32` neighbour ids = 260 bytes per Node on
/// little-endian targets). This lets `--graph-mmap` reinterpret the
/// mmap'd file bytes as `&[Node]` via `bytemuck::cast_slice` without copy.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Node {
    degree: u32,
    neighbors: [VecId; MAX_R],
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("degree", &self.degree)
            .finish()
    }
}

impl Node {
    fn new() -> Self {
        Self {
            degree: 0,
            neighbors: [0; MAX_R],
        }
    }

    fn slice(&self) -> &[VecId] {
        // Clamp instead of slicing blind: on the mmap path these bytes come
        // straight from a file that another process (or a torn write) can
        // make say anything, and `panic = "abort"` turns an out-of-range
        // slice into a dead server. Open-time validation rejects such a file;
        // this is the belt under that brace, and it also keeps `check` - the
        // very tool you reach for WHEN a file is corrupt - panic-free.
        let n = (self.degree as usize).min(MAX_R);
        &self.neighbors[..n]
    }

    #[allow(clippy::cast_possible_truncation)] // n <= MAX_R = 64
    fn set(&mut self, ids: &[VecId]) {
        let n = ids.len().min(MAX_R);
        self.neighbors[..n].copy_from_slice(&ids[..n]);
        self.degree = n as u32;
    }

    fn has(&self, id: VecId) -> bool {
        self.slice().contains(&id)
    }

    /// Append `id` if there is room and it is not already present.
    fn try_push(&mut self, id: VecId, max_degree: usize) -> bool {
        if self.has(id) {
            return true;
        }
        if (self.degree as usize) < max_degree {
            self.neighbors[self.degree as usize] = id;
            self.degree += 1;
            true
        } else {
            false
        }
    }
}

// -- search list ---------------------------------------------------------------

// -- greedy search -------------------------------------------------------------

/// Early-termination policy for the greedy walk. When the top-`k` of the
/// search list does not
/// change for `window` consecutive expansions, the walk stops short of
/// `list_size`. The list-size cap stays as the hard upper bound; this only
/// trims the tail when convergence has already happened.
///
/// Search paths (`VamanaIndex::search`, `DiskVamanaIndex::search_with_l`)
/// opt in. The build path (`insert_point_concurrent`) does NOT: a truncated
/// walk would shrink the candidate pool fed to `robust_prune` and degrade
/// the graph quality.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EarlyTerm {
    pub k: usize,
    pub window: usize,
}

/// Module-level switch for the opt-in early-termination behaviour. Set
/// once (typically by the binary at startup) and cached for the process
/// lifetime; subsequent calls to [`set_speed_enabled`] are silently
/// ignored. If the binary never sets the flag, the value is initialised
/// from the `SKEG_SPEED` environment variable on first read.
static SPEED_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Error returned by [`set_speed_enabled`] when the flag was already latched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeedAlreadySet;

impl std::fmt::Display for SpeedAlreadySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SPEED_FLAG already latched")
    }
}

impl std::error::Error for SpeedAlreadySet {}

/// Programmatic toggle for `--speed`. Call once from the server binary
/// before any search runs (`Server::bind*` is the natural point). The
/// value is latched on first read; calls after that point have no
/// effect and return [`SpeedAlreadySet`] so the caller can log a warning.
///
/// # Errors
///
/// Returns [`SpeedAlreadySet`] if the flag has already been read or set.
pub fn set_speed_enabled(enable: bool) -> Result<(), SpeedAlreadySet> {
    SPEED_FLAG.set(enable).map_err(|_| SpeedAlreadySet)
}

/// Default of [`speed_window`].
pub const DEFAULT_SPEED_WINDOW: usize = 5;

/// The speed window in force: installed once, or read at the first search.
static SPEED_WINDOW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Set the process's speed window (`search.speed_window`), once, before the
/// first search. `Err` with the window already in force when they differ.
/// Without it the first search reads `SKEG_SPEED_WINDOW` (at least 1, else
/// the default), as before.
pub fn install_speed_window(window: usize) -> Result<(), usize> {
    match *SPEED_WINDOW.get_or_init(|| window) {
        held if held == window => Ok(()),
        held => Err(held),
    }
}

/// Stability window for the early-terminated walk: stop after this many
/// consecutive expansions leave the top-`k` signature unchanged. The recall
/// vs walk-time knob: 5 measured -1,4pt recall for walk/3 at 150k mxbai;
/// wider windows trade time back for recall.
pub fn speed_window() -> usize {
    *SPEED_WINDOW.get_or_init(|| {
        std::env::var("SKEG_SPEED_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&w| w >= 1)
            .unwrap_or(DEFAULT_SPEED_WINDOW)
    })
}

/// Opt-in early-termination toggle. Trades 0.3-0.7% recall@10 /
/// 1.3-2.8% recall@100 for +40-60% QPS (dual-distribution gate
/// 2026-05-21). Off by default. The CLI sets the flag via
/// [`set_speed_enabled`]; `SKEG_SPEED` env var is a fallback for tests
/// and ad-hoc invocations that have no Rust API access (e.g. running a
/// bench harness against an externally built server).
fn speed_enabled() -> bool {
    *SPEED_FLAG.get_or_init(|| {
        matches!(
            std::env::var("SKEG_SPEED").as_deref(),
            Ok("1" | "true" | "on")
        )
    })
}

/// Hash the top-`k` ids from the (distance-sorted) search list. The hash
/// is intentionally weak (mul-add over u64): cheap to compute per iteration,
/// and collisions are tolerable because a false-positive stability claim
/// triggers at most one more iteration before the next signature.
fn top_k_signature(list: &SearchList, k: usize) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325; // FNV offset
    for (_, id) in list.iter().take(k) {
        h = h.wrapping_mul(0x100000001B3).wrapping_add(u64::from(id));
    }
    h
}

// -- robust prune --------------------------------------------------------------

// -- build ---------------------------------------------------------------------

/// Tunables for [`VamanaIndex::build`].
#[derive(Debug, Clone, Copy)]
pub struct VamanaConfig {
    /// Max out-degree `R`, in `1..=64` to fit the node representation.
    pub r: usize,
    /// Search-list size during the build. 64 is validated recall- and
    /// latency-neutral vs 125 across 100d-3072d and 60k-1.18M (8
    /// datasets), at ~2.5x faster builds: 125 is over-provisioned. Values
    /// must be in `1..=`[`MAX_L_BUILD`].
    pub l_build: usize,
    /// Search-list size at query time, in `1..=`[`MAX_L_SEARCH`].
    pub l_search: usize,
    /// Positive, finite pruning relaxation for pass 1 (aggressive, ~1.0).
    pub alpha1: f32,
    /// Positive, finite pruning relaxation for pass 2 (relaxed, ~1.2).
    pub alpha2: f32,
    /// Positive sample size for the approximate medoid.
    pub medoid_sample: usize,
    /// RNG seed - the build is deterministic given the seed.
    pub seed: u64,
    /// The space edges are chosen in.
    pub space: Space,
}

impl Default for VamanaConfig {
    fn default() -> Self {
        Self {
            r: 64,
            l_build: 64,
            l_search: 100,
            alpha1: 1.0,
            alpha2: 1.2,
            medoid_sample: 1000,
            seed: 0x42,
            space: Space::Cosine,
        }
    }
}

/// Validate every build knob before a builder allocates graph scratch or
/// indexes its medoid sample.
fn check_build_config(config: &VamanaConfig) -> io::Result<()> {
    check_l_search(config.l_search, false)?;
    if !(1..=MAX_R).contains(&config.r) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("r must be between 1 and {MAX_R}, got {}", config.r),
        ));
    }
    if !(1..=MAX_L_BUILD).contains(&config.l_build) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "l_build must be between 1 and {MAX_L_BUILD}, got {}",
                config.l_build
            ),
        ));
    }
    if config.medoid_sample == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "medoid_sample must be positive",
        ));
    }
    for (name, alpha) in [("alpha1", config.alpha1), ("alpha2", config.alpha2)] {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name} must be positive and finite, got {alpha:?}"),
            ));
        }
    }
    Ok(())
}

/// Build config for `DiskVamana`'s internal rebuilds (flush, consolidate). The
/// Opt-in adaptive rerank (efficiency knob, off by default). In best-by-proxy
/// order, skip a candidate's disk read when its proxy-estimated cosine plus a
/// per-vector `RaBitQ` bound `C*sqrt(1-g^2)` (g = code reconstruction quality, 1/scale)
/// can't beat the current k-th exact cosine. Measured +20-100% QPS at ~0 recall
/// loss on the median; it does NOT cut the 1M p99 tail (hard queries have nothing
/// to prune), so it stays opt-in, not a serving default. Env
/// `SKEG_TQ1_ADAPTIVE_RR=on`, coefficient from `SKEG_ADAPTIVE_MARGIN` (default 0.02).
fn adaptive_rr() -> Option<f32> {
    static M: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        matches!(
            std::env::var("SKEG_TQ1_ADAPTIVE_RR").ok().as_deref(),
            Some("on" | "1" | "true")
        )
        .then(|| {
            std::env::var("SKEG_ADAPTIVE_MARGIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.02f32)
        })
    })
}

/// How far the re-rank stop of tq2 and tq4 goes: the exact reads end at the
/// first candidate that cannot reach the current k-th exact cosine even this
/// many standard deviations of the estimates' error above its own estimate.
/// The error is measured on the rows the query itself has read, so nothing is
/// calibrated or stored. Replayed on seven embedding sets, 4 lost at most
/// 0.0004 of recall@10 and read 18 to 80 rows of 80, fewest where the codes
/// are most precise.
const STOP_SPREADS: f32 = 4.0;

/// The re-rank stop on every tq2 and tq4 index, whatever its contract says
/// (`SKEG_TQ24_ADAPTIVE_RR=1`), for a benchmark.
fn adaptive_rr_tq24() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        matches!(
            std::env::var("SKEG_TQ24_ADAPTIVE_RR").ok().as_deref(),
            Some("on" | "1" | "true")
        )
    })
}

/// Diagnostic: rank by the quantized proxy alone, no f32 rerank (blog-comparable).
fn no_rerank() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("SKEG_TQ1_NO_RERANK").ok().as_deref(),
            Some("on" | "1" | "true")
        )
    })
}

// -- build profiling -----------------------------------------------------------
//
// Cumulative nanoseconds per build phase, summed across worker threads. Each
// worker accumulates into its `BuildScratch` (no contention) and flushes to
// these atomics when the scratch is dropped (a handful of times per build).

impl Drop for BuildScratch {
    fn drop(&mut self) {
        BUILD_WALK_NS.fetch_add(self.walk_ns, Ordering::Relaxed);
        BUILD_PRUNE_NS.fetch_add(self.prune_ns, Ordering::Relaxed);
        BUILD_BACKEDGE_NS.fetch_add(self.backedge_ns, Ordering::Relaxed);
    }
}

/// Whether a build from nothing compares 8-bit codes of its rows, held in
/// memory, instead of the rows. Same recall on seven embedding models and in
/// every space, and no vector read again once the codes are made.
/// `SKEG_BUILD_INT8_WALK=0` goes back to the rows.
fn build_codes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SKEG_BUILD_INT8_WALK").is_ok_and(|v| v == "0"))
}

/// Heap of a graph build over `n` rows: the editable graph, the row maps, the
/// pass order, connectivity repair and each row's norm, per worker two visited
/// sets with a candidate list (a walk can expand every row), and the rows'
/// codes when it compares those, for rows of dimension `coded`.
fn build_bytes(n: u64, coded: Option<usize>) -> u64 {
    let locked = std::mem::size_of::<Mutex<Node>>() as u64;
    let codes = coded.map_or(0, |dim| (dim + crate::space::CODED_ROW_BYTES) as u64);
    let worker = (n / 2)
        .saturating_add(n.saturating_add(MAX_R as u64 + 1).saturating_mul(8))
        .saturating_add(64);
    n.saturating_mul(locked + 4 + 4 + 22 + 8 + codes)
        .saturating_add(open_workers().saturating_mul(worker))
}

// -- public index --------------------------------------------------------------

/// A Vamana graph index. The graph lives in RAM; the f32 vectors are drawn
/// from a [`VectorSource`] - an owned `Vec` or a memory-mapped file.
pub struct VamanaIndex {
    dim: usize,
    n: u32,
    vectors: Box<dyn VectorSource>,
    ids: Vec<u64>,
    nodes: Vec<Node>,
    medoid: VecId,
    r: usize,
    l_search: usize,
    space: Space,
}

impl VamanaIndex {
    /// Build a Vamana index over `n` row-major f32 vectors held in memory,
    /// each labelled by the matching entry of `ids`. A thin wrapper over
    /// [`build_from_source`](Self::build_from_source).
    ///
    /// # Panics
    ///
    /// Panics if `dim` is outside `1..=`[`MAX_VECTOR_DIM`], if
    /// `vectors.len()` is not `ids.len() * dim`, if `ids` is empty, or if a
    /// [`VamanaConfig`] bound is invalid ([`try_build`](Self::try_build)
    /// returns the bounded configuration errors instead).
    #[must_use]
    pub fn build(vectors: Vec<f32>, ids: Vec<u64>, dim: usize, config: &VamanaConfig) -> Self {
        Self::try_build(vectors, ids, dim, config).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`build`](Self::build) that returns the configuration error instead
    /// of panicking. Bounds are checked before graph storage is built, so an
    /// index this crate builds is always one it will
    /// [`open`](DiskVamanaIndex::open).
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a [`VamanaConfig`] field or `dim` is outside its
    /// documented bounds.
    ///
    /// # Panics
    ///
    /// Panics if `dim == 0`, if `vectors.len()` is not `ids.len() * dim`, or if
    /// `ids` is empty.
    pub fn try_build(
        vectors: Vec<f32>,
        ids: Vec<u64>,
        dim: usize,
        config: &VamanaConfig,
    ) -> io::Result<Self> {
        check_build_config(config)?;
        let source = InMemoryVectorSource::new(vectors, dim);
        Self::try_build_from_source_with_metric(Box::new(source), None, ids, config)
    }

    /// Build a Vamana index, drawing the f32 vectors from `source`. The source
    /// is kept by the index so [`save`](Self::save) and [`search`](Self::search)
    /// can read vectors after the build, without ever copying the dataset into
    /// the heap when `source` is memory-mapped.
    ///
    /// # Panics
    ///
    /// Panics if `ids` is empty, if `source.len()` does not equal `ids.len()`,
    /// if the source dimension is outside `1..=`[`MAX_VECTOR_DIM`], or if a
    /// [`VamanaConfig`] bound is invalid.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // a >4-billion-vector index is out of scope
    pub fn build_from_source(
        vectors: Box<dyn VectorSource>,
        ids: Vec<u64>,
        config: &VamanaConfig,
    ) -> Self {
        Self::build_from_source_with_metric(vectors, None, ids, config)
    }

    /// Like [`build_from_source`](Self::build_from_source) but the graph is
    /// constructed using distances from `metric` (when `Some`) rather than the
    /// stored `vectors`. `metric` must have the same length/order as `vectors`.
    /// The index still holds `vectors` for `save`/rerank; only edge selection
    /// uses `metric`; passing `None` reproduces the exact-f32 build.
    ///
    /// # Panics
    ///
    /// Panics if `ids` is empty, if the sources' lengths differ from
    /// `ids.len()`, if the source dimension is outside
    /// `1..=`[`MAX_VECTOR_DIM`], or if a [`VamanaConfig`] bound is invalid.
    #[must_use]
    pub fn build_from_source_with_metric(
        vectors: Box<dyn VectorSource>,
        metric: Option<Box<dyn VectorSource>>,
        ids: Vec<u64>,
        config: &VamanaConfig,
    ) -> Self {
        Self::try_build_from_source_with_metric(vectors, metric, ids, config)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`build_from_source_with_metric`](Self::build_from_source_with_metric)
    /// that returns the configuration error instead of panicking; the root
    /// every build goes through.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a [`VamanaConfig`] field or the source dimension is
    /// outside its documented bounds.
    ///
    /// # Panics
    ///
    /// Panics if `ids` is empty or `source.len()` does not equal `ids.len()`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn try_build_from_source_with_metric(
        vectors: Box<dyn VectorSource>,
        metric: Option<Box<dyn VectorSource>>,
        ids: Vec<u64>,
        config: &VamanaConfig,
    ) -> io::Result<Self> {
        static NEVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        Ok(
            Self::build_source_until(vectors, metric, ids, config, &NEVER)?
                .expect("a build nothing can stop finishes"),
        )
    }

    /// [`try_build`](Self::try_build) that gives up once `stop` is set,
    /// answering `None`. Panics where `try_build` does.
    pub(super) fn build_until(
        rows: Box<dyn VectorSource>,
        ids: Vec<u64>,
        config: &VamanaConfig,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Option<Self> {
        Self::build_source_until(rows, None, ids, config, stop).unwrap_or_else(|e| panic!("{e}"))
    }

    fn build_source_until(
        vectors: Box<dyn VectorSource>,
        metric: Option<Box<dyn VectorSource>>,
        ids: Vec<u64>,
        config: &VamanaConfig,
        stop: &std::sync::atomic::AtomicBool,
    ) -> io::Result<Option<Self>> {
        check_build_config(config)?;
        assert!(!ids.is_empty(), "Vamana needs at least one vector");
        assert_eq!(vectors.len(), ids.len(), "source/ids length mismatch");
        if let Some(m) = &metric {
            assert_eq!(m.len(), ids.len(), "metric/ids length mismatch");
        }
        let dim = vectors.dim();
        QuantKind::F32
            .validate_dim(dim)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let n = ids.len() as u32;
        // Edge selection reads `metric_src`; the index keeps `vectors` for rerank.
        let metric_src: &dyn VectorSource = metric.as_deref().unwrap_or(&*vectors);

        // Both passes run in parallel across the rayon pool; the graph is a
        // Vec<Mutex<Node>> for the duration of the build, then unwrapped.
        let mut graph: Vec<Mutex<Node>> = (0..n).map(|_| Mutex::new(Node::new())).collect();
        init_random_graph(
            graph.iter_mut().map(Mutex::get_mut),
            n,
            config.r,
            config.seed,
        );
        let space = config.space;
        let build_metric = &if build_codes_enabled() {
            space.coded_build_metric(metric_src, n)
        } else {
            space.build_metric(metric_src, n)
        };
        let medoid = approximate_medoid(
            metric_src,
            n,
            config.medoid_sample,
            config.seed,
            build_metric,
        );

        run_pass_parallel(
            &graph,
            metric_src,
            n,
            medoid,
            config.alpha1,
            config.r,
            config.l_build,
            config.seed,
            build_metric,
            stop,
        );
        run_pass_parallel(
            &graph,
            metric_src,
            n,
            medoid,
            config.alpha2,
            config.r,
            config.l_build,
            config.seed.wrapping_add(1),
            build_metric,
            stop,
        );
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }
        let mut nodes: Vec<Node> = graph.into_iter().map(Mutex::into_inner).collect();
        patch_connectivity(&mut nodes, metric_src, n, medoid, config.r, build_metric);
        drop(metric);

        Ok(Some(Self {
            dim,
            n,
            vectors,
            ids,
            nodes,
            medoid,
            r: config.r,
            l_search: config.l_search,
            space,
        }))
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of indexed vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n as usize
    }

    /// True if the index holds no vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Bytes held in RAM: the vector source's heap (zero for a memory-mapped
    /// source) plus ids and graph nodes.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.vectors.heap_bytes()
            + self.ids.len() * std::mem::size_of::<u64>()
            + self.nodes.len() * std::mem::size_of::<Node>()
    }

    /// Graph entry point (the approximate medoid). Used by an external walk
    /// that drives the graph with its own proxy distance (the PQ-tier gate).
    #[must_use]
    pub fn medoid(&self) -> VecId {
        self.medoid
    }

    /// Out-edges of node `id`. Used by an external walk that drives the graph
    /// with its own proxy distance (the PQ-tier gate).
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn neighbors(&self, id: VecId) -> &[VecId] {
        self.nodes[id as usize].slice()
    }

    /// Approximate top-`k` `(id, cosine)` for `query`, highest cosine first. A
    /// `k` above the row count is clamped before any search list is sized.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    #[must_use]
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(u64, f32)> {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if self.n == 0 || k == 0 {
            return Vec::new();
        }
        let k = k.min(self.n as usize);
        let list_size = self.l_search.max(k);
        let mut visited = VisitedBitset::new(self.n as usize);
        let mut seen = VisitedBitset::new(self.n as usize);
        // Track top-(k*4) in the signature, not top-k: candidates just below
        // the top-k can still reshuffle while the head is stable. Mirrors
        // the disk path which gates on the re-rank pool (also k*4).
        let sig_k = k.saturating_mul(4).max(32).min(list_size);
        let early = speed_enabled().then_some(EarlyTerm {
            k: sig_k,
            window: speed_window(),
        });
        let list = greedy_search(
            &[self.medoid],
            list_size,
            early,
            |id| self.space.distance(query, self.vectors.row(id)),
            |id| self.nodes[id as usize].slice().iter().copied().collect(),
            None, // in-RAM search: no filter admission
            &mut visited,
            &mut seen,
            None,
        );
        list.iter()
            .take(k)
            .map(|(d, id)| (self.ids[id as usize], self.space.score_of(d)))
            .collect()
    }

    /// Serialise the index to `dir`: `graph.vmn` (graph + ids) and
    /// `vectors.bin` (f32 vectors). The directory is created if missing.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the directory or files cannot be written.
    pub fn save(&self, dir: &Path) -> io::Result<()> {
        // Every constructor checks this; the header is the only place the
        // value outlives the process, so the writer checks it too, before
        // it creates anything.
        check_l_search(self.l_search, false)?;
        fsx::create_dir_all(dir)?;
        // Write into the live base slot (or dir itself for the legacy flat
        // layout), so `save` and `open` agree on where the base lives.
        let dir = &base_dir(dir)?;
        fsx::create_dir_all(dir)?;
        self.write_vectors(dir)?;
        self.write_graph(dir)
    }

    /// Write the f32 rows into `dir`, which must already exist.
    pub(super) fn write_vectors(&self, dir: &Path) -> io::Result<()> {
        write_vectors_bin(&dir.join(VECTORS_FILE), &*self.vectors)
    }

    /// Write the files beside the rows into `dir`, which must already exist: a
    /// maintenance build writes into the staging directory its job owns, and
    /// if that directory is gone - the index was dropped - the build fails
    /// instead of recreating it wherever the path now points.
    pub(super) fn write_graph(&self, dir: &Path) -> io::Result<()> {
        check_l_search(self.l_search, false)?;
        write_graph_vmn(
            &dir.join(GRAPH_FILE),
            self.n,
            self.dim,
            self.medoid,
            self.r,
            self.l_search,
            &self.ids,
            &self.nodes,
        )?;
        fsx::write(&dir.join(BASE_ID_FILE), &rand::random::<[u8; 16]>())?;
        if self.space != Space::Cosine {
            fsx::write(
                &dir.join(format::EDGE_SPACE_FILE),
                self.space.name().as_bytes(),
            )?;
        }
        Ok(())
    }
}

// -- on-disk format ------------------------------------------------------------
//
// graph.vmn   : 64-byte header, then n u64 ids, then n nodes
//               (each: degree u32 + MAX_R neighbour u32s).
// vectors.bin : 64-byte header, then n*dim f32 row-major.
//
// The graph and an int8 tier-1 quantisation live in RAM; the f32 vectors stay
// on disk and are read (one positioned `read_exact_at` per candidate) only to
// re-rank the survivors of the graph walk.

#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn write_graph_vmn(
    path: &Path,
    n: u32,
    dim: usize,
    medoid: VecId,
    r: usize,
    l_search: usize,
    ids: &[u64],
    nodes: &[Node],
) -> io::Result<()> {
    let mut f = BufWriter::new(fsx::create(path)?);
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..4].copy_from_slice(&GRAPH_MAGIC.to_le_bytes());
    hdr[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    hdr[8..12].copy_from_slice(&n.to_le_bytes());
    hdr[12..16].copy_from_slice(&(dim as u32).to_le_bytes());
    hdr[16..20].copy_from_slice(&medoid.to_le_bytes());
    hdr[20..24].copy_from_slice(&(r as u32).to_le_bytes());
    hdr[24..28].copy_from_slice(&(l_search as u32).to_le_bytes());
    f.write_all(&hdr)?;
    for &id in ids {
        f.write_all(&id.to_le_bytes())?;
    }
    for node in nodes {
        f.write_all(&node.degree.to_le_bytes())?;
        for &nb in &node.neighbors {
            f.write_all(&nb.to_le_bytes())?;
        }
    }
    f.flush()
}

#[allow(clippy::cast_possible_truncation)]
fn write_vectors_bin(path: &Path, source: &dyn VectorSource) -> io::Result<()> {
    let n = source.len();
    let mut f = start_vectors_bin(path, n, source.dim())?;
    // One row at a time: an mmap source never materialises the whole dataset.
    for id in 0..n as u32 {
        f.write_all(bytemuck::cast_slice(source.row(id)))?;
    }
    f.flush()
}

/// A `vectors.bin` of `n` rows with its header written: the rows follow, each
/// `dim` little-endian f32.
fn start_vectors_bin(path: &Path, n: usize, dim: usize) -> io::Result<BufWriter<fsx::FsFile>> {
    let (n, dim) = (n as u32, dim as u32);
    let mut f = BufWriter::with_capacity(VECTOR_WRITE_BUFFER_BYTES, fsx::create(path)?);
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..4].copy_from_slice(&VEC_MAGIC.to_le_bytes());
    hdr[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    hdr[8..12].copy_from_slice(&n.to_le_bytes());
    hdr[12..16].copy_from_slice(&dim.to_le_bytes());
    f.write_all(&hdr)?;
    Ok(f)
}

/// The rows of a finished `vectors.bin`, read where they are: a rebuild holds
/// none of them on the heap, and the kernel takes their pages back under
/// pressure.
fn map_vectors_bin(path: &Path, n: usize, dim: usize) -> io::Result<Box<dyn VectorSource>> {
    let rows = MmapVectorSource::open(path, HEADER_LEN, n, dim)?;
    Ok(Box::new(rows))
}

fn read_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Rows in one [`NodeBlock`]. Their links number at most `NODE_BLOCK * MAX_R`,
/// which a `u16` holds.
const NODE_BLOCK: usize = 256;
const _: () = assert!(NODE_BLOCK * MAX_R <= u16::MAX as usize);

/// Where up to [`NODE_BLOCK`] consecutive rows have their out-edges.
#[derive(Debug)]
struct NodeBlock {
    /// Where the block's first row starts in the graph's links.
    start: usize,
    /// Where each row's links end, counted from `start`; they begin where the
    /// previous row's end.
    ends: [u16; NODE_BLOCK],
}

/// A graph on the heap with every out-edge list at its own length, where the
/// file gives each row room for `MAX_R` links.
#[derive(Debug)]
struct CompactNodes {
    blocks: Vec<NodeBlock>,
    /// Every row's links in one allocation. jemalloc returns a large one to
    /// the system as soon as it is freed, and keeps small ones for a while:
    /// with one per block, a replaced graph stayed resident beside the new.
    links: Vec<VecId>,
}

impl CompactNodes {
    /// The graph of `n` rows with `link_count` links in all; `fill` hands every
    /// row's links over, in row order.
    fn build(
        n: usize,
        link_count: usize,
        fill: impl FnOnce(&mut dyn FnMut(&[VecId])) -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut blocks: Vec<NodeBlock> = Vec::with_capacity(n.div_ceil(NODE_BLOCK));
        let mut links: Vec<VecId> = Vec::with_capacity(link_count);
        let mut rows = 0;
        fill(&mut |row| {
            let at = rows % NODE_BLOCK;
            if at == 0 {
                blocks.push(NodeBlock {
                    start: links.len(),
                    ends: [0; NODE_BLOCK],
                });
            }
            links.extend_from_slice(row);
            let block = blocks.last_mut().expect("pushed at the block's first row");
            #[allow(clippy::cast_possible_truncation)] // asserted at NODE_BLOCK
            {
                block.ends[at] = (links.len() - block.start) as u16;
            }
            rows += 1;
        })?;
        debug_assert_eq!((rows, links.len()), (n, link_count));
        Ok(Self { blocks, links })
    }

    #[inline]
    fn neighbors(&self, row: usize) -> &[VecId] {
        let block = &self.blocks[row / NODE_BLOCK];
        let at = row % NODE_BLOCK;
        let start = if at == 0 { 0 } else { block.ends[at - 1] };
        &self.links[block.start + start as usize..block.start + block.ends[at] as usize]
    }

    fn heap_bytes(&self) -> u64 {
        (self.blocks.capacity() * std::mem::size_of::<NodeBlock>()
            + self.links.capacity() * std::mem::size_of::<VecId>()) as u64
    }
}

/// Where a segment's graph lives. `Owned` is the default: read from
/// `graph.vmn` at open and kept compact on the heap. `Mapped` is the
/// `--graph-mmap` path: the file's own fixed-size records, read in place, whose
/// pages the kernel can reclaim under memory pressure.
#[derive(Debug)]
enum NodeBacking {
    Owned(CompactNodes),
    Mapped {
        file: skeg_platform::MappedFile,
        /// Byte offset into the mmap where the Node array starts (= header
        /// + ids region).
        offset: usize,
        /// Node count - validated against the graph header at open.
        count: usize,
    },
}

impl NodeBacking {
    /// The out-edges of `row`.
    #[inline]
    fn neighbors(&self, row: usize) -> &[VecId] {
        match self {
            Self::Owned(nodes) => nodes.neighbors(row),
            Self::Mapped {
                file,
                offset,
                count,
            } => {
                let n_bytes = *count * std::mem::size_of::<Node>();
                let bytes = &file.as_bytes()[*offset..*offset + n_bytes];
                bytemuck::cast_slice::<u8, Node>(bytes)[row].slice()
            }
        }
    }

    /// The graph's bytes, split by where they live: heap for `Owned`, mapped
    /// for a file view the kernel can reclaim.
    fn heap_mapped_bytes(&self) -> (u64, u64) {
        match self {
            Self::Owned(nodes) => (nodes.heap_bytes(), 0),
            Self::Mapped { count, .. } => (0, (*count * std::mem::size_of::<Node>()) as u64),
        }
    }
}

/// A Vamana index served from disk: the immutable main graph and an int8
/// tier-1 quantisation are held in RAM, the full-precision f32 vectors stay
/// in `vectors.bin`. Live inserts land in an in-RAM `delta` (a small flat
/// buffer); a search merges a graph walk over the main with a flat scan of
/// the delta. `consolidate` folds the delta back into a fresh on-disk graph.
/// An immutable on-disk Vamana segment: the graph, its in-RAM quantized tier,
/// the external-id mapping, and the f32 `vectors.bin` it re-ranks against. The
/// index holds one base segment today; the LSM design folds streaming writes
/// into additional segments (runs) without ever mutating an existing one.
struct Segment {
    main_n: u32,
    nodes: Arc<NodeBacking>,
    ids: Vec<u64>,
    /// [`VectorVersion`] per row, parallel to `ids`. All zeros for a segment
    /// written before the column existed.
    versions: Vec<u64>,
    id_to_main_row: AHashMap<u64, VecId>,
    medoid: VecId,
    /// The space the edges were built in. The codes are the index's, whatever
    /// this is.
    edges: Space,
    quant: QuantizedVectors,
    vectors_file: File,
    /// Re-rank row cache: the p99 at rest is dominated by cold positioned
    /// reads of candidate rows, and popular rows (hubs, dense regions) recur
    /// across queries. Segments are immutable - a fold replaces them
    /// wholesale - so the cache dies with its segment and can never serve a
    /// stale row. `None` when the budget is zero.
    row_cache: Option<std::sync::Mutex<RowSlotCache>>,
    /// The generation id this segment was opened with. A router built from
    /// this segment is bound to this id, never to whatever the directory
    /// holds when the router is published.
    id: BaseId,
    /// Asked to map its `TurboQuant` codes, this segment holds them on the heap
    /// instead: its tier cache could not be written (a failed write, or a
    /// read-only open that rebuilt it in memory). Taken once by whoever
    /// reports it, see [`DiskVamanaIndex::take_code_fallbacks`].
    codes_fallback: std::sync::atomic::AtomicBool,
}

/// A base generation's id as the segment was opened with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BaseId {
    Known([u8; 16]),
    /// Written before generation ids existed: minted on first need.
    Absent,
    /// Present but not a valid id. Never minted over, never bound to.
    Unreadable,
}

/// Direct-mapped sketch -> seed-rows cache, 4096 slots, overwrite eviction.
struct EntrySlotCache {
    slots: Vec<Option<(u16, SmallVec<[VecId; 8]>)>>,
    /// The base epoch the rows are rows of: read under any other, the cache
    /// is empty.
    epoch: u64,
}

impl EntrySlotCache {
    const SLOTS: usize = 4096;
    /// What one cache holds, from its layout: its slots at their inline size.
    /// A slot never spills, its seeds taken eight at most.
    const BYTES: usize = Self::SLOTS * std::mem::size_of::<Option<(u16, SmallVec<[VecId; 8]>)>>();

    fn new() -> Self {
        Self {
            slots: vec![None; Self::SLOTS],
            epoch: 0,
        }
    }

    /// What this cache costs. Fixed-size (4,096 slots) regardless of dim or
    /// population, at the INLINE size of each slot: a `SmallVec<[VecId; 8]>`
    /// holds up to eight seeds without allocating, and a walk that seeds more
    /// than that spills onto the heap this does not count - conservative, not
    /// exact, and stated as such rather than measured per query.
    fn heap_bytes(&self) -> u64 {
        (self.slots.len() * std::mem::size_of::<Option<(u16, SmallVec<[VecId; 8]>)>>()) as u64
    }

    fn get(&self, sketch: u16, epoch: u64) -> Option<SmallVec<[VecId; 8]>> {
        if epoch != self.epoch {
            return None;
        }
        match &self.slots[sketch as usize % self.slots.len()] {
            Some((s, rows)) if *s == sketch => Some(rows.clone()),
            _ => None,
        }
    }

    fn put(&mut self, sketch: u16, rows: SmallVec<[VecId; 8]>, epoch: u64) {
        if epoch != self.epoch {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.epoch = epoch;
        }
        let n = self.slots.len();
        self.slots[sketch as usize % n] = Some((sketch, rows));
    }
}

/// 16-bit sign sketch of a query, dimension-agnostic: every coordinate's
/// sign folds (xor) into one of 16 bits, so two queries share a slot only
/// when their broad sign structure matches. Identical queries always
/// collide into the same slot; near-duplicates usually do.
fn query_sketch(q: &[f32]) -> u16 {
    let mut key = 0u16;
    for (i, &x) in q.iter().enumerate() {
        key ^= u16::from(x > 0.0) << (i & 15);
    }
    key
}

/// The build width of a disk index whose contract names no other. 48, not
/// the in-RAM 64: the `l_build` sweep (`benches/l_build_sweep.rs`, mxbai 100k
/// tq2) held recall@10 (0.994 vs 0.9955) for a build ~24% shorter, and the
/// build is ~90% of a consolidate.
pub(crate) const DEFAULT_L_BUILD: usize = 48;

/// The rerank budget of a disk index whose contract names no other: `k * 8`
/// f32 reads, never fewer than 64.
pub(crate) const DEFAULT_RERANK: RerankSpec = RerankSpec {
    mult: 8,
    floor: 64,
    stop: false,
};

/// A positive integer from the environment variable `name`, read once.
fn env_override(cell: &'static std::sync::OnceLock<Option<usize>>, name: &str) -> Option<usize> {
    *cell.get_or_init(|| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
    })
}

/// The per-shard f32 re-rank budget never drops below `floor`, the index's
/// own unless `SKEG_RERANK_FLOOR` overrides it for a benchmark. Guards small
/// `k`, where `k * mult` alone would be tiny.
fn rerank_floor(floor: u32) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    env_override(&V, "SKEG_RERANK_FLOOR").unwrap_or(floor as usize)
}

/// The per-shard f32 re-rank budget as a multiple of `k`: `mult`, the
/// index's own, unless `SKEG_RERANK_MULT` overrides it for a benchmark.
///
/// Kept as a knob, NOT as a tuning suggestion: measured on the real
/// semantically-resharded corpus, dropping it to 2 costs 3.1 points of
/// recall, because the reshard concentrates a query's top-k into one or two
/// shards and a per-shard budget then starves the shard holding the answers.
/// On a uniformly-placed synthetic corpus the same change measured -0.0002,
/// which is exactly why the knob exists: to re-gate on the shape at hand.
fn rerank_mult(mult: u32) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    env_override(&V, "SKEG_RERANK_MULT").unwrap_or(mult as usize)
}

static ENTRY_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn entry_cache_enabled() -> bool {
    *ENTRY_CACHE.get_or_init(|| !std::env::var("SKEG_ENTRY_CACHE").is_ok_and(|v| v == "0"))
}

/// Whether this process's indexes keep a base entry cache. Once, before any
/// index is made or opened: a process that searches nothing (a conversion)
/// says no, and its indexes neither allocate the cache nor count it.
///
/// # Errors
///
/// The choice already in force, when one was made or used before.
pub fn install_entry_cache(on: bool) -> Result<(), bool> {
    ENTRY_CACHE.set(on).map_err(|_| entry_cache_enabled())
}

/// The bytes an index's base entry cache holds, from its layout; zero
/// under `SKEG_ENTRY_CACHE=0`. What the index allocates when it is made or
/// opened, for a holder to promise first.
#[must_use]
pub fn entry_cache_bytes() -> usize {
    if entry_cache_enabled() {
        EntrySlotCache::BYTES
    } else {
        0
    }
}

/// What making an empty index allocates and frees again: the writer of its
/// vectors file, the writer of its graph (a `BufWriter`'s default 8 KiB),
/// and 4 KiB for the paths and headers around them. For a holder to promise
/// before, beside [`entry_cache_bytes`].
#[must_use]
pub fn create_scratch_bytes() -> usize {
    format::VECTOR_WRITE_BUFFER_BYTES + (8 << 10) + (4 << 10)
}

fn new_entry_cache() -> Option<std::sync::Mutex<EntrySlotCache>> {
    entry_cache_enabled().then(|| std::sync::Mutex::new(EntrySlotCache::new()))
}

/// The base of a vindex (`graph.vmn` + `vectors.bin` + `tier.cache.bin`) lives
/// in a generation slot `g0`/`g1`, and a single `CURRENT` pointer file names
/// the live slot. A consolidate builds the new base in the OTHER slot, fsyncs
/// it, then flips `CURRENT` with one atomic rename - so a crash mid-swap
/// leaves the old base whole under the old pointer, never a torn mix of two
/// generations' files. Indexes written before this scheme have no
/// `CURRENT` and keep their base flat in the vindex dir; that stays readable.
const CURRENT_FILE: &str = "CURRENT";

#[cfg(test)]
thread_local! {
    /// The delta log's length at this thread's last successful `sync_wal`:
    /// what a crash test keeps of the log.
    pub(crate) static WAL_SYNCED_LEN: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Run-debt ratio at which SEARCH stops
/// trusting the short beam on them and scans them exactly on the proxy.
///
/// Runs are walked with a deliberately short beam so latency stays flat as
/// they accumulate. That assumption holds while runs are a small tail of the
/// index - and it fails badly when they are not: the churn gate measured
/// recall dropping from 0.9925 to 0.7180 as the live set migrated into run
/// graphs.
///
/// The trigger is MASS, not count. A count cannot see the case that matters:
/// one merged run holding 40k of 60k live rows is a single run - "healthy" by
/// any count - with two thirds of the corpus behind a beam of 40. Above this
/// ratio, run segments switch to a full proxy scan: exact with respect to the
/// proxy (the re-rank keeps its own budget), which removes precisely the
/// misses the beam was causing, and pays in latency instead of in recall.
///
/// NOTE what the ratio is and is not: run rows include stale, shadowed and
/// tombstoned copies, so it measures PHYSICAL run debt and can exceed 1.0.
/// It is deliberately a conservative signal - it fires early when the runs
/// carry garbage - and it is NOT the live fraction sitting in runs.
const RUN_DEBT_FALLBACK: f32 = 0.25;

/// A vacuum must reclaim at least this many rows to be worth a rewrite: a
/// ratio alone would fire on a tiny run holding three dead rows.
const VACUUM_MIN_ROWS: usize = 4_096;

/// Run debt at which a SINGLE run is worth rewriting on its own (a vacuum).
/// Below two runs a merge has nothing to combine, but a lone run holding
/// several times the live count is pure ballast: it costs disk, it costs the
/// fallback scan that reads it, and nothing else will ever clean it.
///
/// The fraction of a run's PHYSICAL rows that must be garbage - dead,
/// tombstoned or superseded - before rewriting it is worth the write.
///
/// It is garbage over physical, deliberately NOT `run_rows / live_rows`.
/// That other ratio is AMPLIFICATION: a perfectly clean run holding every
/// live row scores 1.0 on it. Triggering a vacuum at "ratio >= 1.0" therefore
/// rewrote clean runs, left the ratio at 1.0, and rewrote them again on the
/// next tick - an infinite rewrite loop that this code shipped with for
/// about twenty minutes and whose symptoms (merges tripled, RSS climbing
/// 89 -> 117 MB while idle) were nearly reported as a measurement.
///
/// Clean run: `garbage_ratio` 0.0. Half stale: 0.5. The number means what it
/// says, and a vacuum that runs drives it down. At 0 a run is vacuumed once
/// it holds `VACUUM_MIN_ROWS` (4096) dead rows, whatever its size.
pub fn run_vacuum_debt() -> f32 {
    *VACUUM_GARBAGE.get_or_init(|| {
        std::env::var("SKEG_VACUUM_GARBAGE")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(valid_vacuum_garbage)
            .unwrap_or(DEFAULT_VACUUM_GARBAGE)
    })
}

/// Default of [`run_vacuum_debt`].
pub const DEFAULT_VACUUM_GARBAGE: f32 = 0.25;

/// The vacuum ratio in force: installed once, or read at the first use.
static VACUUM_GARBAGE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

fn valid_vacuum_garbage(ratio: &f32) -> bool {
    (0.0..=1.0).contains(ratio)
}

/// Set the process's vacuum ratio (`maintenance.vacuum_garbage`, 0 to 1),
/// once, before the first maintenance. `Err` with the ratio already in force
/// when they differ, or with `ratio` itself when it is out of range. Without
/// it the first use reads `SKEG_VACUUM_GARBAGE` (out of range: the default).
pub fn install_vacuum_garbage(ratio: f32) -> Result<(), f32> {
    if !valid_vacuum_garbage(&ratio) {
        return Err(ratio);
    }
    match *VACUUM_GARBAGE.get_or_init(|| ratio) {
        held if held == ratio => Ok(()),
        held => Err(held),
    }
}

/// Which generation slot holds the live base. There are exactly two, and
/// `CURRENT` names one of them.
///
/// A type rather than a `u8` because this pointer had THREE readers that did
/// not agree: `base_dir` interpolated the file's contents into a path without
/// looking at them (so `../..` escaped the index directory), `current_slot`
/// parsed and validated, and `install_base_generation` read an unparseable
/// file as "legacy layout" and wrote slot 0 - while `base_dir` was pointing
/// somewhere else entirely. A slot that can only be constructed by parsing
/// makes that disagreement unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slot {
    G0,
    G1,
}

impl Slot {
    /// The slot an install writes into: never the live one. The whole point
    /// of the two slots is that a fold never overwrites the base being served.
    fn other(self) -> Self {
        match self {
            Self::G0 => Self::G1,
            Self::G1 => Self::G0,
        }
    }

    /// The subdirectory name, and the only place it is spelled.
    fn dir_name(self) -> &'static str {
        match self {
            Self::G0 => "g0",
            Self::G1 => "g1",
        }
    }

    /// What goes in `CURRENT`. Unchanged from the original format.
    fn as_str(self) -> &'static str {
        match self {
            Self::G0 => "0",
            Self::G1 => "1",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "0" => Some(Self::G0),
            "1" => Some(Self::G1),
            _ => None,
        }
    }
}

impl std::fmt::Display for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.dir_name())
    }
}

/// The live slot, or `None` for a legacy flat layout.
///
/// The ONE parser. `None` means the file is absent, which is a real and
/// supported state: stores written before generation slots existed keep their
/// base flat. A file that EXISTS but names no slot is an error - guessing
/// which generation is live is how a store gets served from the half-written
/// one.
fn current_slot(dir: &Path) -> io::Result<Option<Slot>> {
    let path = dir.join(CURRENT_FILE);
    let raw = match skeg_platform::read_small_file(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    Slot::parse(&raw).map(Some).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} names {raw:?}, which is not a generation slot: refusing to \
                 guess which base is live",
                path.display()
            ),
        )
    })
}

/// The directory holding the LIVE base files for `dir`: `dir/gN` per the
/// `CURRENT` pointer, or `dir` itself for a legacy flat layout.
fn base_dir(dir: &Path) -> io::Result<std::path::PathBuf> {
    Ok(match current_slot(dir)? {
        Some(slot) => dir.join(slot.dir_name()),
        None => dir.to_path_buf(),
    })
}

/// Atomically point `CURRENT` at `slot`: write a temp file, fsync it, rename
/// over `CURRENT`, fsync the directory so the rename is durable.
fn set_current_slot(dir: &Path, slot: Slot) -> io::Result<()> {
    match publish_current(dir, slot)? {
        None => Ok(()),
        Some(e) => Err(e),
    }
}

/// `fsx::sync_dir(dir)`, refused with `refused` when `fp` is armed.
#[cfg_attr(not(any(test, feature = "failpoints")), allow(unused_variables))]
pub(super) fn sync_dir_behind(
    fp: crate::failpoint::WriteFailpoint,
    dir: &Path,
    refused: &'static str,
) -> io::Result<()> {
    crate::fp!(fp, Err(io::Error::other(refused)));
    fsx::sync_dir(dir)
}

/// [`set_current_slot`] with its commit point made explicit. `Err` means
/// `CURRENT` still names the old slot; `Ok(Some(e))` means the rename landed
/// (the new slot IS the live base for any reader and any reopen) and a
/// later step failed, so the flip is not certified durable.
fn publish_current(dir: &Path, slot: Slot) -> io::Result<Option<io::Error>> {
    let tmp = dir.join("CURRENT.tmp");
    fsx::write(&tmp, slot.as_str().as_bytes())?;
    fsx::sync_file(&tmp)?;
    fsx::rename(&tmp, &dir.join(CURRENT_FILE))?;
    let synced = sync_dir_behind(
        crate::failpoint::WriteFailpoint::BaseCurrentDirSync,
        dir,
        "failpoint: directory sync after CURRENT refused",
    );
    Ok(synced.err())
}

/// How far an install got once `CURRENT` names the new base.
#[derive(Debug)]
pub(super) enum Installed {
    /// `CURRENT` is durable: the new base replaces the old one for a crash
    /// too. `cleanup` is a failure reclaiming what it superseded.
    Certified { cleanup: Option<io::Error> },
    /// `CURRENT` names the new base but its directory sync failed: a crash
    /// may still come back to the old base. Nothing the old base needs may
    /// be retired, and no operation it needs may leave the WAL, until the
    /// base is certified.
    Uncertified(io::Error),
}

impl Installed {
    /// The error to report, of either kind.
    pub(super) fn error(self) -> Option<io::Error> {
        match self {
            Self::Certified { cleanup } => cleanup,
            Self::Uncertified(e) => Some(e),
        }
    }
}

/// Install `built_tmp` (a directory holding the new base files) as the live
/// base for `dir`, atomically: fsync its files, rename it into the inactive
/// slot, flip `CURRENT`, then remove the old slot (or the legacy flat files).
/// The caller's already-open fds into `built_tmp` follow the inode across the
/// rename.
fn install_base_generation(dir: &Path, built_tmp: &Path) -> io::Result<Installed> {
    // Durability: every file in the new base, and the directory entries that
    // name them, must be on disk before the directory can become live.
    sync_files(built_tmp)?;
    fsx::sync_dir(built_tmp)?;
    // Certify the CURRENT in place before touching the other slot: after an
    // install whose CURRENT was not certified, that other slot is the
    // generation a crash would still fall back to.
    fsx::sync_dir(dir)?;
    let old = current_slot(dir)?;
    // Never the live slot: `other()` is the only way to name the target, so an
    // install cannot overwrite the base that is being served.
    let next = old.map_or(Slot::G0, Slot::other);
    let slot_dir = dir.join(next.dir_name());
    gone(fsx::remove_dir_all(&slot_dir))?; // a torn prior attempt, if any
    fsx::rename(built_tmp, &slot_dir)?;
    fsx::sync_dir(dir)?;
    // THE COMMIT. Before it the old base is live and an error is a plain
    // failure; from it on the new base is live, and every later failure is
    // reported to a caller that must adopt the new base regardless.
    if let Some(e) = publish_current(dir, next)? {
        // CURRENT names the new base but may not survive a crash, and the old
        // generation is what a crash falls back to: it stays, and the next
        // install reclaims it once a CURRENT is certified.
        return Ok(Installed::Uncertified(e));
    }
    let mut post: Option<io::Error> = None;
    let mut note = |r: io::Result<()>| {
        if let Err(e) = r
            && post.is_none()
        {
            post = Some(e);
        }
    };
    // Reclaim what the new base supersedes, now that CURRENT is certified. A
    // crash before this leaves a dead slot the next install overwrites; never
    // the live one.
    if let Some(s) = old {
        note(gone(fsx::remove_dir_all(&dir.join(s.dir_name()))));
    }
    // Flat base files are dead once there is a CURRENT. Checked on every
    // install, not only the first: an install that could not certify its
    // CURRENT leaves them in place.
    for f in [
        GRAPH_FILE,
        VECTORS_FILE,
        TIER_CACHE_FILE,
        BASE_ID_FILE,
        format::EDGE_SPACE_FILE,
        format::ATTR_FILE,
        format::ATTR_TMP_FILE,
    ] {
        note(gone(fsx::remove_file(&dir.join(f))));
    }
    // A router sidecar at the index level is dead once there is a CURRENT:
    // it describes the flat base, or is a legacy file beside the slots that
    // an open only reports.
    note(gone(fsx::remove_file(&ivf::sidecar_path(dir))));
    note(fsx::sync_dir(dir));
    Ok(Installed::Certified { cleanup: post })
}

/// How many times [`DiskVamanaIndex::current`] asked the runs, on this
/// thread: the layers below the answer must not be asked at all.
#[cfg(all(test, not(feature = "bench-jemalloc")))]
mod run_probes {
    use std::cell::Cell;
    thread_local!(static N: Cell<u64> = const { Cell::new(0) });
    pub(super) fn hit() {
        N.with(|n| n.set(n.get() + 1));
    }
    pub(super) fn take() -> u64 {
        N.with(|n| n.replace(0))
    }
}

/// Where the current copy of an id is, as [`DiskVamanaIndex::current`]
/// resolves it.
enum Current<'a> {
    /// The delta, or the rows an in-flight flush holds.
    Mem(&'a [f32]),
    /// `(segment, row)`: 0 = base, 1.. = runs.
    Row(usize, VecId),
}

/// A removal whose target is already absent has done its job.
fn gone(r: io::Result<()>) -> io::Result<()> {
    match r {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        r => r,
    }
}

/// Marker written (and fsynced) inside a run directory once every file of
/// the run is durable and the run is installed: only marked runs reopen.
const RUN_OK_FILE: &str = "run.ok";

/// Written into the directory of a base by the fold that built it: the
/// sequence number below which every run is folded into that base. A run under
/// it is not a layer, whether or not its marker could be retired, because the
/// base holds a copy of each of its rows at least as new.
const FOLD_FLOOR_FILE: &str = "fold.floor";

/// The fold floor of the base in `base_dir`; `0` for a base no fold wrote.
fn read_fold_floor(base_dir: &Path) -> io::Result<u64> {
    match std::fs::read(base_dir.join(FOLD_FLOOR_FILE)) {
        Ok(bytes) => <[u8; 8]>::try_from(bytes.as_slice())
            .map(u64::from_le_bytes)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{FOLD_FLOOR_FILE} in {} is not 8 bytes", base_dir.display()),
                )
            }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    }
}

/// Open one segment directory (the base, or a `run-N`): parse and validate
/// `graph.vmn`, open `vectors.bin`, build or reload the quantised tier.
/// Returns the segment plus the `(dim, l_search)` its header declares.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
/// `r`, or a failure in its place when a test armed `fp`: the failure then
/// takes the same path a real one would.
fn injected<T>(fp: crate::failpoint::WriteFailpoint, r: io::Result<T>) -> io::Result<T> {
    #[cfg(any(test, feature = "failpoints"))]
    if crate::failpoint::armed(fp) {
        return Err(io::Error::other(format!("failpoint: {fp:?}")));
    }
    #[cfg(not(any(test, feature = "failpoints")))]
    let _ = fp;
    r
}

/// The runs a reopen serves: `run-N` directories with their `run.ok`. One
/// without the marker predates its `flush_finish`, the WAL still covers its
/// rows, and a writable open removes it. One under `floor` was folded into the
/// base, whatever its marker says: it is not served, and it is left where it
/// is. The base that folded it may not be the one a later crash comes back to,
/// and only a fold that has certified its `CURRENT` retires such a run. Every read here that fails fails the open: a run that cannot be
/// seen is not a run that is absent, and its rows may already be gone from the
/// WAL.
fn reopen_runs(dir: &Path, read_only: bool, floor: u64) -> io::Result<Vec<u64>> {
    use crate::failpoint::WriteFailpoint::{ReopenRunEntry, ReopenRunListing};
    let listing =
        |e: io::Error| io::Error::new(e.kind(), format!("listing runs of {}: {e}", dir.display()));
    let mut seqs = Vec::new();
    for entry in injected(ReopenRunListing, std::fs::read_dir(dir)).map_err(listing)? {
        let entry = injected(ReopenRunEntry, entry).map_err(listing)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(seq) = name
            .strip_prefix("run-")
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        if seq < floor {
            continue;
        }
        let marker = entry.path().join(RUN_OK_FILE);
        let certified = marker
            .try_exists()
            .map_err(|e| io::Error::new(e.kind(), format!("checking {}: {e}", marker.display())))?;
        if certified {
            seqs.push(seq);
        } else if !read_only {
            let _ = std::fs::remove_dir_all(entry.path()); // WAL-covered
        }
    }
    Ok(seqs)
}

/// The buffers of the writers of a segment's graph and rows files.
const SAVE_BUFFERS: u64 = (8 << 10) + (1 << 20);

/// Each thread of a pool a build or an open runs on: its crossbeam-epoch
/// participant and the bags of frees it defers (4.5 KiB and up to 6 KiB
/// seen), the epoch's shared state once, and its random number generator;
/// they outlive the work until the epoch advances.
const POOL_THREAD: u64 = 16 << 10;

/// The threads a build or an open may run at once: the larger of the cores
/// and the global pool, which encodes.
fn open_workers() -> u64 {
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .max(rayon::current_num_threads()) as u64
}

/// The bytes of a hash table holding `rows` entries of `slot` bytes each.
fn hash_table_bytes(rows: u64, slot: usize) -> u64 {
    let buckets = match rows {
        0 => 0,
        1..=3 => 4,
        4..=7 => 8,
        r => r
            .saturating_mul(8)
            .div_ceil(7)
            .checked_next_power_of_two()
            .unwrap_or(u64::MAX),
    };
    sized_table::table_bytes(usize::try_from(buckets).unwrap_or(usize::MAX), slot) as u64
}

/// What a split tier keeps for each row beside its code and scale: two f32
/// for L2, one for dot. Counted whatever the space, which the callers do not
/// know: over by eight bytes a row for cosine.
fn split_row_bytes(bits: u8) -> u64 {
    if matches!(bits, 2 | 4) { 8 } else { 0 }
}

/// Rows of `vectors.bin` read at a time to make a segment's codes, of `n`.
fn tier_chunk_rows(n: usize, dim: usize) -> usize {
    TIER_CHUNK_ROWS
        .min(TIER_CHUNK_BYTES.div_ceil(dim.max(1) * 4))
        .min(n.max(1))
}

/// What the tier of a segment of `n` rows at `dim` holds while the segment
/// opens: its codes, and the scratch of building them from `vectors.bin`
/// (the read chunk; `TurboQuant`'s encode chunk, per-row outputs and
/// per-worker vectors, codes and scales three times while its cache is
/// written, the 1-bit opt-ins' sample and f32 copy; PQ's training sample,
/// codebooks and per-worker scratch).
fn tier_open_bytes(n: u64, dim: usize, tier: QuantKind, workers: u64) -> u64 {
    let d = dim as u64;
    let mul = |a: u64, b: u64| a.saturating_mul(b);
    let all = usize::try_from(n).unwrap_or(usize::MAX);
    let chunk = mul(tier_chunk_rows(all, dim) as u64, mul(4, d)).saturating_add(mul(8, d));
    match tier {
        QuantKind::Pq { m, k } => {
            let (m, k) = (m as u64, k as u64);
            let sample = n.min(50_000);
            let sub = d / m.max(1);
            mul(2, mul(sample, mul(4, d)))
                .saturating_add(mul(4, mul(k, d)))
                .saturating_add(mul(
                    workers,
                    mul(8, mul(k, sub))
                        .saturating_add(mul(4, sample))
                        .saturating_add(mul(4, k)),
                ))
                .saturating_add(mul(n, m))
                .saturating_add(chunk)
        }
        QuantKind::TurboQuant { bits } => {
            let rot = crate::quant::tq_code_dim(dim, bits) as u64;
            let padded = rot.checked_next_power_of_two().unwrap_or(u64::MAX);
            let code = mul(rot, u64::from(bits)) / 8;
            let rows = crate::quant::tq_chunk_rows(all, dim) as u64;
            let mut t = mul(rows, mul(4, d))
                .saturating_add(mul(rows, code.saturating_add(32)))
                .saturating_add(
                    mul(3, mul(n, code.saturating_add(4 + split_row_bytes(bits))))
                        .saturating_add(88),
                )
                .saturating_add(mul(
                    workers,
                    mul(4, d)
                        .saturating_add(mul(8, padded))
                        .saturating_add(code),
                ))
                .saturating_add(chunk);
            // The 1-bit calibration opt-ins: a sample and a buffer of rows,
            // and a full f32 copy.
            let sample = crate::quant::tq1_sample_rows(all) as u64;
            if bits == 1 && sample > 0 {
                t = t
                    .saturating_add(mul(2, mul(sample, mul(4, d))))
                    .saturating_add(mul(n, mul(4, d)));
            }
            t
        }
        QuantKind::Int8 | QuantKind::F32 | QuantKind::Binary => mul(n, d).saturating_add(chunk),
    }
}

/// What opening a segment of `n` rows at `dim` holds at its peak, what it
/// keeps included: its graph file read whole (`graph_file` bytes), the ids,
/// the graph, the id map, the versions read and kept, and the tier. Its
/// row cache is paid from the query cache's own budget, not here.
fn segment_open_bytes(n: u64, dim: usize, tier: QuantKind, graph_file: u64, workers: u64) -> u64 {
    let node = std::mem::size_of::<Node>() as u64;
    let mul = |a: u64, b: u64| a.saturating_mul(b);
    graph_file
        .saturating_add(mul(n, 8))
        .saturating_add(mul(n, node))
        .saturating_add(hash_table_bytes(n, 16))
        .saturating_add(mul(n, 16))
        .saturating_add(tier_open_bytes(n, dim, tier, workers))
}

/// What an open segment of `n` rows at `dim` keeps: ids, graph, codes, id
/// map and versions.
fn segment_kept_bytes(n: u64, dim: usize, tier: QuantKind) -> u64 {
    let node = std::mem::size_of::<Node>() as u64;
    let mul = |a: u64, b: u64| a.saturating_mul(b);
    let codes = match tier {
        QuantKind::Pq { m, .. } => mul(n, m as u64),
        QuantKind::TurboQuant { bits } => mul(
            n,
            (mul(crate::quant::tq_code_dim(dim, bits) as u64, u64::from(bits)) / 8)
                .saturating_add(4 + split_row_bytes(bits)),
        ),
        QuantKind::Int8 | QuantKind::F32 | QuantKind::Binary => mul(n, dim as u64),
    };
    mul(n, 8)
        .saturating_add(mul(n, node))
        .saturating_add(codes)
        .saturating_add(hash_table_bytes(n, 16))
        .saturating_add(mul(n, 8))
}

/// `graph.vmn` as `open_segment` reads it.
enum GraphFile {
    Mapped(skeg_platform::MappedFile),
    Owned(File),
}

/// Bytes of `graph.vmn` an owned open reads at a time.
const GRAPH_READ_BLOCK: usize = 64 * 1024;

/// Hand `each` the `count` records of `len` bytes that start at `offset`,
/// read a block of whole records at a time.
fn for_each_record(
    file: &File,
    offset: u64,
    count: usize,
    len: usize,
    mut each: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let per_block = (GRAPH_READ_BLOCK / len).max(1);
    let mut buf = vec![0u8; per_block.min(count) * len];
    let mut done = 0;
    while done < count {
        let k = per_block.min(count - done);
        let block = &mut buf[..k * len];
        file.read_exact_at(block, offset + (done * len) as u64)?;
        for record in block.chunks_exact(len) {
            each(record)?;
        }
        done += k;
    }
    Ok(())
}

fn open_segment(
    dir: &Path,
    tier: QuantKind,
    mmap_tier: bool,
    mmap_graph: bool,
    cache_writable: bool,
    space: Space,
) -> io::Result<(Segment, usize, usize)> {
    // graph.vmn
    // The live base files live in dir's current generation slot (or dir
    // itself for a legacy flat layout).
    let bdir = base_dir(dir)?;
    // A mapped graph is read through the mapping the walk keeps. An owned
    // one is read a block of records at a time straight into the ids and
    // the nodes: the file never sits whole on the heap.
    let graph_path = bdir.join(GRAPH_FILE);
    let graph = if mmap_graph {
        GraphFile::Mapped(skeg_platform::MappedFile::open(&graph_path)?)
    } else {
        GraphFile::Owned(File::open(&graph_path)?)
    };
    let graph_len = match &graph {
        GraphFile::Mapped(m) => m.len() as u64,
        GraphFile::Owned(f) => f.metadata()?.len(),
    };
    let mut head = [0u8; HEADER_LEN];
    if graph_len >= HEADER_LEN as u64 {
        match &graph {
            GraphFile::Mapped(m) => head.copy_from_slice(&m.as_bytes()[..HEADER_LEN]),
            GraphFile::Owned(f) => f.read_exact_at(&mut head, 0)?,
        }
    }
    if graph_len < HEADER_LEN as u64
        || read_u32(&head, 0) != GRAPH_MAGIC
        || read_u32(&head, 4) != FORMAT_VERSION
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad graph.vmn header",
        ));
    }
    let n = read_u32(&head, 8);
    let dim = read_u32(&head, 12) as usize;
    // The header is persisted input: a zero dimension there is corrupt
    // data, said as such, before the tier is even consulted.
    if dim == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt graph.vmn: dim is 0",
        ));
    }
    if dim > MAX_VECTOR_DIM {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corrupt graph.vmn: dim {dim} exceeds the engine limit {MAX_VECTOR_DIM}"),
        ));
    }
    // The tier is the caller's argument and the dimension is the file's:
    // a pair the quantizer cannot take is refused here, the one place
    // every `open_with_tier*` goes through, before any tier cache is read
    // or written and before any streaming build: a `bits` this build lacks,
    // or tq1 over a dimension not divisible by 8, is an error here and not a
    // panic deeper in the quantizer.
    tier.validate_dim(dim).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("cannot open a {dim}-dim index with tier {tier:?}: {e}"),
        )
    })?;
    let medoid = read_u32(&head, 16);
    let l_search = read_u32(&head, 24) as usize;
    if let Err(e) = check_l_search(l_search, false) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corrupt graph.vmn: {e}; refusing to size a search beam from it"),
        ));
    }

    // Every field below is read straight off disk. Validate up front so a
    // truncated or crafted file becomes a clean `InvalidData`, not an
    // out-of-bounds slice/index panic that (panic=abort) kills the process
    // on open or on the first search. The mmap path already checks its
    // length; the owned path did not.
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "corrupt graph.vmn");
    let node_len = std::mem::size_of::<Node>();
    let need = (n as usize)
        .checked_mul(8)
        .and_then(|ids| {
            (n as usize)
                .checked_mul(node_len)
                .and_then(|nd| ids.checked_add(nd))
        })
        .and_then(|body| body.checked_add(HEADER_LEN))
        .ok_or_else(bad)?;
    if graph_len < need as u64 {
        return Err(bad());
    }
    if n != 0 && medoid >= n {
        return Err(bad());
    }

    let nodes_offset = HEADER_LEN + n as usize * 8;
    let id_of = |r: &[u8]| u64::from_le_bytes(r.try_into().expect("8-byte record"));
    let ids: Vec<u64> = match &graph {
        GraphFile::Mapped(m) => m.as_bytes()[HEADER_LEN..nodes_offset]
            .chunks_exact(8)
            .map(id_of)
            .collect(),
        GraphFile::Owned(f) => {
            let mut ids = Vec::with_capacity(n as usize);
            for_each_record(f, HEADER_LEN as u64, n as usize, 8, |r| {
                ids.push(id_of(r));
                Ok(())
            })?;
            ids
        }
    };
    debug_assert_eq!(
        node_len,
        4 + MAX_R * 4,
        "Node layout drifted from file format"
    );
    let nodes = match graph {
        // Whole-file mmap, cast the Node region as `&[Node]` on access.
        // Skip the per-Node parsing - the file IS the in-memory layout
        // (Node is `#[repr(C)] + Pod`, little-endian u32 fields).
        GraphFile::Mapped(file) => {
            // Sanity-check the mapped region covers all `n` nodes.
            let need = nodes_offset + (n as usize) * node_len;
            if file.len() < need {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "graph.vmn truncated: nodes region beyond file length",
                ));
            }
            // Greedy walk follows arbitrary out-edges - access is random
            // across the Node array. `MADV_RANDOM` tells the kernel to
            // skip read-ahead for pages we won't touch. The call is a
            // hint, so a failure (sandbox, unusual fs) is only logged.
            if let Err(e) = file.advise_random() {
                tracing::debug!("graph mmap MADV_RANDOM failed: {e}");
            }
            // Same structural validation the owned path performs, once at open:
            // a degree past MAX_R or a neighbour past `n` is a corrupt file, and
            // skipping this pass here would make the mmap route accept graphs
            // the in-RAM route refuses - the walk would then read
            // whatever those bytes point at. O(n) over already-mapped pages.
            {
                let bytes: &[u8] = &file;
                for row in 0..n as usize {
                    let base = nodes_offset + row * node_len;
                    let degree = read_u32(bytes, base) as usize;
                    if degree > MAX_R {
                        return Err(bad());
                    }
                    for k in 0..degree {
                        if read_u32(bytes, base + 4 + k * 4) >= n {
                            return Err(bad());
                        }
                    }
                }
            }
            NodeBacking::Mapped {
                file,
                offset: nodes_offset,
                count: n as usize,
            }
        }
        GraphFile::Owned(f) => {
            // A first pass for the room the links take, so that they are
            // allocated once.
            let mut link_count = 0;
            for_each_record(&f, nodes_offset as u64, n as usize, node_len, |r| {
                let degree = read_u32(r, 0) as usize;
                // A corrupt degree would read past the record.
                if degree > MAX_R {
                    return Err(bad());
                }
                link_count += degree;
                Ok(())
            })?;
            NodeBacking::Owned(CompactNodes::build(n as usize, link_count, |push| {
                for_each_record(&f, nodes_offset as u64, n as usize, node_len, |r| {
                    let degree = (read_u32(r, 0) as usize).min(MAX_R);
                    let mut links = [0u32; MAX_R];
                    for (k, link) in links[..degree].iter_mut().enumerate() {
                        *link = read_u32(r, 4 + k * 4);
                    }
                    // A walk indexes the graph and the ids by these.
                    if links[..degree].iter().any(|&nb| nb >= n) {
                        return Err(bad());
                    }
                    push(&links[..degree]);
                    Ok(())
                })
            })?)
        }
    };

    // vectors.bin: verify header, stream f32 to build the int8 tier.
    let vectors_file = File::open(bdir.join(VECTORS_FILE))?;
    let mut vhdr = [0u8; HEADER_LEN];
    vectors_file.read_exact_at(&mut vhdr, 0)?;
    if read_u32(&vhdr, 0) != VEC_MAGIC || read_u32(&vhdr, 4) != FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad vectors.bin header",
        ));
    }
    if read_u32(&vhdr, 8) != n || read_u32(&vhdr, 12) as usize != dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "graph.vmn and vectors.bin disagree on n/dim",
        ));
    }

    // Build the tier from vectors prepared by the index's space (so its
    // proxy tracks the ordering the graph was built with). The file
    // is read in fixed chunks and quantised on the fly: peak open-path RAM
    // is one chunk plus the int8 tier, never a transient the size of the
    // f32 set (at 1M x 1024 that balloon was ~8 GiB and inflated serve RSS
    // long after the buffers were freed).
    let n_usize = n as usize;
    let read_rows = |emit: &mut dyn FnMut(&[f32])| -> io::Result<()> {
        let chunk = tier_chunk_rows(n_usize, dim);
        let mut buf = vec![0u8; chunk * dim * 4];
        let mut row = vec![0f32; dim];
        let mut done = 0usize;
        while done < n_usize {
            let rows = chunk.min(n_usize - done);
            let span = &mut buf[..rows * dim * 4];
            vectors_file.read_exact_at(span, HEADER_LEN as u64 + (done * dim * 4) as u64)?;
            for chunk in span.chunks_exact(dim * 4) {
                for (slot, c) in row.iter_mut().zip(chunk.chunks_exact(4)) {
                    *slot = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                space.prepare_in_place(&mut row);
                emit(&row);
            }
            done += rows;
        }
        Ok(())
    };
    // Fast path: a valid cached tier skips streaming and re-quantising the
    // whole of vectors.bin. The fingerprint ties the file to THIS index
    // (n, dim, tier, and the source's length + mtime), because size alone
    // would accept a cache built from different vectors of the same shape.
    let cache_path = bdir.join(TIER_CACHE_FILE);
    let src_meta = std::fs::metadata(bdir.join(VECTORS_FILE)).ok();
    let fingerprint = |meta: Option<&std::fs::Metadata>| -> (u64, u64) {
        match meta {
            Some(m) => (
                m.len(),
                m.modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos() as u64),
            ),
            None => (0, 0),
        }
    };
    let (src_len, src_mtime) = fingerprint(src_meta.as_ref());
    let tier_tag = u32::from(tier.to_wire().unwrap_or(0)) | space.code_cache_tag();
    // Under dot and L2 a 2- or 4-bit tier keeps each row's component along
    // the segment's mean exact (see `build_turboquant_split_streaming`); its
    // cache is bound to the space by the tag and read back the same way.
    let split = space != Space::Cosine && matches!(tier, QuantKind::TurboQuant { bits: 2 | 4 });
    let cached = if let QuantKind::TurboQuant { bits } = tier {
        read_tier_cache(&cache_path, n, dim, tier_tag, src_len, src_mtime)
            .and_then(|body| QuantizedVectors::from_tier_payload(&body, dim, bits, n_usize))
            .and_then(|q| if split { q.into_split(space) } else { Some(q) })
    } else {
        None
    };

    let cache_was_valid = cached.is_some();
    let mut quant = match cached {
        Some(q) => q,
        None => match tier {
            QuantKind::Int8 => QuantizedVectors::build_int8_streaming(n_usize, dim, read_rows)?,
            QuantKind::Pq { m, k } => {
                QuantizedVectors::build_pq_streaming(n_usize, dim, m, k, read_rows)?
            }
            QuantKind::TurboQuant { bits } if split => {
                QuantizedVectors::build_turboquant_split_streaming(
                    n_usize, dim, bits, space, read_rows,
                )?
            }
            QuantKind::TurboQuant { bits } => {
                QuantizedVectors::build_turboquant_streaming(n_usize, dim, bits, read_rows)?
            }
            QuantKind::F32 | QuantKind::Binary => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "disk tier supports Int8, Pq, or TurboQuant only",
                ));
            }
        },
    };
    // Persist for the next open. Best-effort: a read-only directory or a
    // full disk must not stop the index from opening, it only means the
    // next open pays the rebuild again.
    // A stale cache must be replaced only by a writable open. In serve mode
    // we retain the rebuilt codes in memory: opening a replica must not turn
    // a cache miss into a persistent write.
    let cache_ready = if matches!(tier, QuantKind::TurboQuant { .. }) && !cache_was_valid {
        if cache_writable {
            quant.tier_payload().is_some_and(|body| {
                write_tier_cache(&cache_path, n, dim, tier_tag, src_len, src_mtime, &body).is_ok()
            })
        } else {
            false
        }
    } else {
        cache_was_valid
    };
    // TurboQuant tier only, opt-in. The cache is a framed file; map its
    // payload after the validated header instead of overwriting that header
    // with raw codes. A read-only cache miss deliberately remains owned.
    // Asked for, possible for this tier, and something to map, yet not
    // mapped: what the server must say.
    let codes_fallback = mmap_tier
        && matches!(tier, QuantKind::TurboQuant { .. })
        && !cache_ready
        && quant.code_bytes().0 > 0;
    if mmap_tier && cache_ready {
        let (payload_len, codes_offset) = quant.tier_payload_code_window().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "TurboQuant cache layout overflow",
            )
        })?;
        let payload_offset = TIER_CACHE_HEADER.checked_add(codes_offset).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "TurboQuant cache offset overflow",
            )
        })?;
        let file_len = TIER_CACHE_HEADER.checked_add(payload_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "TurboQuant cache size overflow")
        })?;
        quant.swap_turboquant_codes_to_mmap(&cache_path, payload_offset, file_len)?;
    }

    let id_to_main_row: AHashMap<u64, VecId> = ids
        .iter()
        .enumerate()
        .map(|(row, &id)| (id, row as VecId))
        .collect();
    let row_cache = new_row_cache(dim, n as usize, crate::query_cache::process_query_cache());
    #[cfg(any(test, feature = "failpoints"))]
    if let Some(cache) = &row_cache {
        let cache = cache.lock().expect("row cache poisoned");
        crate::query_cache::probe::label(
            &cache.table,
            format!(
                "table dir={} dim={dim} rows={n} slots={}",
                bdir.display(),
                cache.slots.len()
            ),
        );
    }
    Ok((
        Segment {
            main_n: n,
            nodes: Arc::new(nodes),
            versions: read_versions(&bdir, n as usize)?,
            ids,
            id_to_main_row,
            medoid,
            edges: format::read_edge_space(&bdir)?,
            quant,
            vectors_file,
            row_cache,
            id: match ivf::base_generation_id(&bdir) {
                Ok(Some(id)) => BaseId::Known(id),
                Ok(None) => BaseId::Absent,
                Err(_) => BaseId::Unreadable,
            },
            codes_fallback: std::sync::atomic::AtomicBool::new(codes_fallback),
        },
        dim,
        l_search,
    ))
}

mod row_cache_admission;
pub use row_cache_admission::row_cache_bound;

/// A row as a cache shares it: the vector and the credit its bytes hold.
/// The cache and its readers hold the same `Arc`, so the credit returns when
/// the last of them drops it, not when its slot is overwritten. A row read
/// without being cached carries no credit.
struct CachedRow {
    v: Vec<f32>,
    credit: Option<Credit>,
}

impl std::ops::Deref for CachedRow {
    type Target = Vec<f32>;

    fn deref(&self) -> &Vec<f32> {
        &self.v
    }
}

impl CachedRow {
    fn charged(&self) -> u64 {
        self.credit.as_ref().map_or(0, Credit::bytes)
    }
}

/// One-probe direct-mapped row cache: slot = row % capacity, eviction is
/// overwrite. No recency bookkeeping on purpose - the hit pattern this
/// exists for is hub rows recurring across queries, which a direct map
/// captures, and the miss path is exactly one probe over the disk read it
/// was already going to do.
///
/// Its bytes come from the process query-cache budget: the table's when it
/// is made, each row's before the row is allocated.
struct RowSlotCache {
    slots: Vec<row_cache_admission::RowCacheSlot>,
    governor: Arc<QueryCacheGovernor>,
    /// The table's bytes, held as long as the table.
    table: Credit,
    /// What the rows in the slots hold now.
    held: u64,
}

impl RowSlotCache {
    /// A cache of as many slots as `budget_bytes` pays for at `dim`, or `None`
    /// when not one row fits, or when the governor refuses the table.
    ///
    /// The count is what the budget pays for and nothing more: a floor under
    /// it - sixteen rows, as this had - is a floor under the MEMORY too, and
    /// at a large dimension it walks straight through the ceiling. A
    /// configured mebibyte bought 4,194,816 bytes at dimension 65,536,
    /// because sixteen rows of that size is what sixteen rows cost.
    ///
    /// A budget too small for a single row buys no cache rather than one
    /// slot of any size: the caller asked for a ceiling, and a cache that
    /// cannot hold a row under it is not a smaller cache, it is none.
    fn new(budget_bytes: usize, dim: usize, governor: &Arc<QueryCacheGovernor>) -> Option<Self> {
        let n = row_cache_admission::row_cache_slots(budget_bytes, dim);
        if n == 0 {
            return None;
        }
        let Some(table) = row_cache_admission::table_bytes(n)
            .and_then(|b| QueryCacheGovernor::try_reserve(governor, b as u64))
        else {
            governor.skipped_table();
            return None;
        };
        Some(Self {
            slots: vec![None; n],
            governor: Arc::clone(governor),
            table,
            held: 0,
        })
    }

    /// The bytes this cache holds from the budget: its table and the rows in
    /// its slots. A row a reader still holds after its eviction is charged
    /// to the budget but no longer here.
    fn heap_bytes(&self) -> u64 {
        self.table.bytes() + self.held
    }

    /// The row, SHARED rather than copied: the caller borrows it to compute
    /// one cosine, and a copy of four kilobytes for that was most of what a
    /// hit cost. What the cache holds and what the reader holds are then the
    /// same bytes, so a row outlives its eviction until the last reader is
    /// done with it, and so does its credit.
    fn get(&self, row: VecId) -> Option<Arc<CachedRow>> {
        match &self.slots[row as usize % self.slots.len()] {
            Some((r, v)) if *r == row => Some(Arc::clone(v)),
            _ => None,
        }
    }

    fn put(&mut self, row: VecId, v: Arc<CachedRow>) {
        let n = self.slots.len();
        self.held += v.charged();
        if let Some((old, gone)) = self.slots[row as usize % n].replace((row, v)) {
            self.held -= gone.charged();
            if old != row {
                self.governor.overwrite();
            }
        }
    }

    /// The bytes of the rows held now. Rows a reader still holds after their
    /// eviction are not here.
    #[cfg(test)]
    fn occupied_bytes(&self) -> u64 {
        self.held
    }
}

#[cfg(test)]
mod cache_bench;
#[cfg(test)]
mod open_segment_tests;
#[cfg(test)]
mod query_cache_tests;
#[cfg(test)]
mod reopen_certification_tests;
#[cfg(test)]
mod row_cache_tests;
#[cfg(test)]
mod stale_run_tests;

#[cfg(test)]
mod phase_cost;

#[cfg(test)]
mod crash_model;
// The filtered-search probe is left out of a `bench-jemalloc` build: its hooks
// sit on the timed path.
#[cfg(all(test, not(feature = "bench-jemalloc")))]
mod filtered_trace;
// Used only by the filtered-search probe's fixtures.
#[cfg(all(test, not(feature = "bench-jemalloc")))]
mod ref_model;

/// The row out of its shared handle, copying it only if someone else still
/// holds it - which, for a read that no cache kept, is nobody.
fn owned(row: Arc<CachedRow>) -> Vec<f32> {
    Arc::try_unwrap(row).map_or_else(|shared| shared.v.clone(), |row| row.v)
}

/// The segment's cache: what the governor's budget pays for, but never more
/// slots than the segment has rows.
///
/// A slot per row is already every row this segment can ever be asked for, so
/// anything past that is memory that can only stay empty - and a configured
/// size far beyond the corpus asked for an allocation the process cannot
/// make, which aborts it at open rather than serving anything.
fn new_row_cache(
    dim: usize,
    rows: usize,
    governor: &Arc<QueryCacheGovernor>,
) -> Option<std::sync::Mutex<RowSlotCache>> {
    let budget = usize::try_from(governor.stats().limit).unwrap_or(usize::MAX);
    let all_rows = row_cache_admission::budget_for_rows(rows, dim);
    RowSlotCache::new(budget.min(all_rows), dim, governor).map(std::sync::Mutex::new)
}

/// A maintenance job's staging directory, removed when the guard goes: on a
/// failed or abandoned build, on a refused finish, or - finding it already
/// renamed into place - after a successful one. Travels with the job and its
/// built result, so the directory is owned exactly as long as the work is.
struct BuildDirGuard {
    path: PathBuf,
}

impl BuildDirGuard {
    /// A staging directory for one job: a fresh, uniquely named directory
    /// under `index_dir`, created exclusively. It belongs to the job that
    /// holds this guard and to nothing else: no other build names it, no
    /// cleanup but this guard's removes it, and a build that finds it gone
    /// fails instead of recreating it.
    fn create(index_dir: &Path, kind: &str) -> io::Result<Self> {
        loop {
            let path = index_dir.join(format!("{kind}-{:016x}", rand::random::<u64>()));
            match fsx::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Check that `index_dir` is the directory this job's staging was
    /// created in, and mark the start of the build.
    fn start(&self, index_dir: &Path) -> io::Result<&Path> {
        if self.path.parent() != Some(index_dir) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "job staged in {} built for {}",
                    self.path.display(),
                    index_dir.display()
                ),
            ));
        }
        crate::build_stage!(crate::failpoint::BuildStage::StagingPrepared, &self.path);
        Ok(&self.path)
    }
}

impl Drop for BuildDirGuard {
    fn drop(&mut self) {
        if let Err(e) = fsx::remove_dir_all(&self.path)
            && e.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(
                "failed to remove incomplete maintenance directory {}: {e}",
                self.path.display()
            );
        }
    }
}

/// The snapshot a background consolidate builds from. Produced by
/// [`DiskVamanaIndex::consolidate_begin`] (short, exclusive), consumed by
/// [`ConsolidateJob::build`] on any thread (long, no lock on the index),
/// finished by [`DiskVamanaIndex::consolidate_finish`] (short, exclusive).
/// Owns everything it needs: the surviving vectors, ids, and the WAL offset
/// separating pre-snapshot records (folded) from post-snapshot ones (replayed).
/// The base graph as it stood at `begin`, captured only when the fold will
/// reuse it instead of rebuilding from scratch: the served graph itself, shared
/// because a segment never changes, and the old medoid, both in the OLD base row
/// space. Liveness per old row is not captured here; `build` derives it from
/// the survivor list it already holds.
struct PatchBase {
    adj: Arc<NodeBacking>,
    rows: usize,
    medoid: VecId,
    /// Compare codes of the rows, as a build from nothing does, instead of
    /// reading the rows at random.
    coded: bool,
}

/// Which route `consolidate_begin` picks for the coming fold.
///
/// The full rebuild costs O(live) greedy searches and is the reason a fold at
/// scale takes minutes; the patched route keeps the surviving base edges and
/// only inserts what is new, so its cost tracks what changed. The full route
/// stays for the regimes where reuse loses, and both bounds are measured, not
/// guessed:
///
/// - an empty base, or new mass above base size: nothing left worth reusing;
/// - a base whose DEAD fraction is high. This one bit in production before it
///   was guarded: a demo workload that had rewritten ~39% of the base ids took
///   the patched route and spent 407-475s per shard, slower than the full
///   rebuild would have been. With R=64 nearly every surviving row touches a
///   dead neighbour once the dead fraction is large (1-(1-f)^64 saturates
///   fast), the verbatim fast path never fires, and every row pays the O(R^2)
///   bridge+re-prune. The delete-patch verdict measured the same cliff: 10,6x
///   at 1% dead, 0,3x at 40%, crossover at 20-25%. The guard sits at 20%,
///   inside the winning region.
///
/// `SKEG_PATCH_FOLD=off|force` overrides for A/B runs.
fn patch_fold_route(new_rows: usize, base_live: usize, base_rows: usize) -> bool {
    match std::env::var("SKEG_PATCH_FOLD").as_deref() {
        Ok("off") => return false,
        Ok("force") => return base_live > 0,
        _ => {}
    }
    route_from_shape(new_rows, base_live, base_rows)
}

/// The route decision itself, env-free so tests can pin the boundary cases.
fn route_from_shape(new_rows: usize, base_live: usize, base_rows: usize) -> bool {
    if base_live == 0 {
        return false;
    }
    let base_dead = base_rows.saturating_sub(base_live);
    // dead/base_rows <= 20%, in integers.
    base_dead * 5 <= base_rows && new_rows <= base_live
}

pub struct ConsolidateJob {
    lease: Arc<JobLease>,
    /// The flush reservation whose rows this fold's snapshot holds, if any:
    /// revoked when the fold commits.
    covered_flush: Option<u64>,
    staging: BuildDirGuard,
    /// Newest layer: the delta captured directly at `begin` (no flush, no graph
    /// build on the caller), its rows shared with it. Paired with `delta_ids`.
    delta_rows: Vec<SharedRow>,
    delta_ids: Vec<u64>,
    /// The version of each `delta_ids` row, in the same order.
    delta_versions: Vec<u64>,
    /// Base/run survivors, read OFF-THREAD in `build` from `seg_files`.
    /// `(id, seg_index, row, version)`; `seg_index` 0 = base, 1.. = runs.
    survivors: Vec<(u64, usize, u32, u64)>,
    /// Duplicated `vectors.bin` handles [base, run0, run1, ...]. `try_clone`
    /// dups the fd (O(1)); the reads happen off the caller in `build`. A
    /// concurrent consolidate/flush may rename these files, but an open fd keeps
    /// the inode, so the snapshot stays readable.
    seg_files: Vec<File>,
    dim: usize,
    /// The index's own `L`, written into the header of what this builds.
    l_search: usize,
    space: Space,
    /// The index's build width, from its contract.
    pub(crate) l_build: usize,
    tier: QuantKind,
    placement: Placement,
    run_seq_high: u64,
    wal_epoch: u64,
    wal_offset: u64,
    /// `Some` when this fold will keep the base edges and insert only the new
    /// rows; `None` for the from-scratch rebuild.
    patch: Option<PatchBase>,
}

/// The output of [`ConsolidateJob::build`]: a freshly built base segment,
/// already OPENED off-thread (graph parsed + quant tier built), plus its sidecar
/// dir for the file rename. [`DiskVamanaIndex::consolidate_finish`] swaps the
/// segment in without a reopen, so the O(live) tier rebuild never lands on the
/// shard thread.
pub struct ConsolidateBuilt {
    lease: Arc<JobLease>,
    covered_flush: Option<u64>,
    base: Segment,
    staging: BuildDirGuard,
    /// The base file the job read, kept open: the identity `finish` checks
    /// the live base against before touching anything.
    base_file: File,
    run_seq_high: u64,
    wal_epoch: u64,
    wal_offset: u64,
    /// Which route built this: `true` when the base edges were reused. Read by
    /// the correctness tests so they cannot silently pass against the wrong
    /// route, and worth reporting either way.
    patched: bool,
}

impl ConsolidateJob {
    /// Build the consolidated graph. CPU-heavy; run it on a background thread.
    /// Writes into `<index dir>/consolidating/`, never touching the files the
    /// live index serves from.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing the sidecar files fails.
    pub fn build(self, index_dir: &Path) -> io::Result<ConsolidateBuilt> {
        self.build_with_threads(index_dir, ConsolidatePace::Serving)
    }

    /// Build, saying how much of the machine the rebuild may take.
    ///
    /// The two cases are genuinely different and the engine knows which it is
    /// in. A fold triggered because writes went quiet has nothing to protect:
    /// there is no traffic, and finishing sooner is strictly better. A fold
    /// triggered by churn is running against live queries, and every core it
    /// takes is one they do not get.
    ///
    /// Measured on 223.135 real vectors, searches running throughout:
    ///
    /// ```text
    ///   threads   search p50   search p99   consolidate
    ///      6        72,3 ms     237,0 ms      ~25,8 s
    ///      4        61,8 ms     175,3 ms      ~25,6 s
    ///      2        42,4 ms     103,0 ms      ~31,0 s
    /// ```
    ///
    /// The build barely speeds up with more threads, so the extra ones buy
    /// little and cost the tail a lot. Which is only true while something is
    /// querying: idle, the same threads are free.
    ///
    /// # Errors
    ///
    /// Returns an error on I/O failure while reading vectors or writing the
    /// rebuilt graph.
    pub fn build_with_threads(
        self,
        index_dir: &Path,
        pace: ConsolidatePace,
    ) -> io::Result<ConsolidateBuilt> {
        self.build_with_thread_cap(index_dir, consolidate_thread_cap(pace))
    }

    /// Build on at most `cap` threads, `None` for every core: for a caller
    /// that weighs the load itself.
    ///
    /// # Errors
    ///
    /// As [`build_with_threads`](Self::build_with_threads).
    pub fn build_with_thread_cap(
        self,
        index_dir: &Path,
        cap: Option<usize>,
    ) -> io::Result<ConsolidateBuilt> {
        let phase_start = std::time::Instant::now();
        let Self {
            lease,
            covered_flush,
            staging,
            delta_rows,
            delta_ids,
            delta_versions,
            survivors,
            seg_files,
            dim,
            l_search,
            space,
            l_build,
            tier,
            placement,
            run_seq_high,
            wal_epoch,
            wal_offset,
            patch,
        } = self;
        let tmp = staging.start(index_dir)?.to_path_buf();
        let base_file = seg_files[0].try_clone()?;
        let (rows, ids, versions, base_origin) = assemble_fold_rows(
            &tmp.join(VECTORS_FILE),
            delta_rows,
            &delta_ids,
            &delta_versions,
            survivors,
            &seg_files,
            dim,
        )?;
        drop((delta_ids, delta_versions));
        let t_read = phase_start.elapsed();
        let cfg = disk_build_config(l_search, space, l_build);
        // Cap the build's rayon parallelism. The consolidate runs off the request
        // path on a background thread, but `build_disk_graph` fans out over the
        // GLOBAL rayon pool (all cores), so while it runs it starves the
        // foreground - streaming inserts and queries - of every core, collapsing
        // sustained ingest throughput (measured: churn drops ~10x during a fold).
        // Confine it to a bounded pool so the foreground keeps making progress.
        let was_patched = patch.is_some();
        #[cfg(any(test, feature = "failpoints"))]
        let staged = tmp.clone();
        let build = move || {
            #[cfg(any(test, feature = "failpoints"))]
            crate::build_stage!(crate::failpoint::BuildStage::GraphBuilding, &staged);
            match patch {
                // Keep the surviving base edges, insert only what is new.
                Some(pb) => build_patched_graph(pb, rows, ids, &base_origin, &cfg),
                None => build_disk_graph(rows, ids, &cfg),
            }
        };
        let pool = rebuild_pool(cap);
        let rebuilt = on_pool(pool.as_ref(), build);
        let t_graph = phase_start.elapsed();
        // Opened HERE, still off-thread: the O(live) quant-tier build happens
        // now, not on the shard thread in finish. The vectors.bin fd survives
        // the finish rename (inode), so the segment stays valid after the file
        // moves into place.
        let base = save_over_vectors_and_open(
            pool.as_ref(),
            rebuilt,
            &tmp,
            &versions,
            space,
            tier,
            placement,
        )?;
        // Where a fold's seconds actually go. Without this the only lever anyone
        // can reason about is the graph build, which may not be the biggest part.
        tracing::info!(
            "consolidate phases ({}): read {:?}, graph {:?}, save+tier {:?}, total {:?}",
            if was_patched { "patched" } else { "full" },
            t_read,
            t_graph - t_read,
            phase_start.elapsed() - t_graph,
            phase_start.elapsed(),
        );
        Ok(ConsolidateBuilt {
            lease,
            covered_flush,
            base,
            staging,
            base_file,
            run_seq_high,
            wal_epoch,
            wal_offset,
            patched: was_patched,
        })
    }
}

/// The rows a fold builds from, in id order (near neighbours land at nearby
/// rows, so the re-rank stays cache-local): the delta's as the fold's
/// begin found them, the base's and runs' read from their `vectors.bin`.
/// Writes them to `path`, the new base's `vectors.bin`, and returns that file
/// mapped, the ids, versions, and for each row the base row it came from
/// (`u32::MAX` for a row new to the base).
///
/// Takes the delta's rows by value: past this, one overwritten in the delta
/// is freed there and then.
fn assemble_fold_rows(
    path: &Path,
    delta_rows: Vec<SharedRow>,
    delta_ids: &[u64],
    delta_versions: &[u64],
    survivors: Vec<(u64, usize, u32, u64)>,
    seg_files: &[File],
    dim: usize,
) -> io::Result<(Box<dyn VectorSource>, Vec<u64>, Vec<u64>, Vec<u32>)> {
    enum Src {
        Delta(usize),
        Seg(usize, u32),
    }
    let total = delta_ids.len() + survivors.len();
    let mut items: Vec<(u64, Src, u64)> = Vec::with_capacity(total);
    for (i, &id) in delta_ids.iter().enumerate() {
        items.push((id, Src::Delta(i), delta_versions[i]));
    }
    for (id, seg, row, version) in survivors {
        items.push((id, Src::Seg(seg, row), version));
    }
    items.sort_unstable_by_key(|&(id, _, _)| id);
    let mut file = start_vectors_bin(path, total, dim)?;
    let mut ids: Vec<u64> = Vec::with_capacity(total);
    let mut versions: Vec<u64> = Vec::with_capacity(total);
    let mut base_origin: Vec<u32> = Vec::with_capacity(total);
    let mut buf = vec![0u8; dim * 4];
    for (id, src, version) in items {
        match src {
            Src::Delta(i) => {
                file.write_all(bytemuck::cast_slice(&delta_rows[i]))?;
                base_origin.push(u32::MAX);
            }
            Src::Seg(seg, row) => {
                let off = HEADER_LEN as u64 + u64::from(row) * dim as u64 * 4;
                seg_files[seg].read_exact_at(&mut buf, off)?;
                file.write_all(&buf)?;
                base_origin.push(if seg == 0 { row } else { u32::MAX });
            }
        }
        ids.push(id);
        versions.push(version);
    }
    file.flush()?;
    Ok((
        map_vectors_bin(path, total, dim)?,
        ids,
        versions,
        base_origin,
    ))
}

/// The pool one rebuild runs on, with the threads it took of those all
/// rebuilds share.
struct RebuildPool {
    pool: Option<rayon::ThreadPool>,
    _taken: Option<TakenThreads>,
}

impl RebuildPool {
    /// `None` is every core.
    fn as_ref(&self) -> Option<&rayon::ThreadPool> {
        self.pool.as_ref()
    }
}

/// Threads taken out of a shared count, given back on drop.
struct TakenThreads {
    count: &'static std::sync::atomic::AtomicUsize,
    threads: usize,
}

impl TakenThreads {
    /// Up to `want` of the threads `max` leaves free. Never fewer than one,
    /// even with none free: a flush that waited for a fold would hold up
    /// writes.
    fn take(count: &'static std::sync::atomic::AtomicUsize, max: usize, want: usize) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        let grant = |taken: usize| want.min(max.saturating_sub(taken)).max(1);
        let (Ok(taken) | Err(taken)) =
            count.try_update(Relaxed, Relaxed, |taken| Some(taken + grant(taken)));
        Self {
            count,
            threads: grant(taken),
        }
    }
}

impl Drop for TakenThreads {
    fn drop(&mut self) {
        self.count
            .fetch_sub(self.threads, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The pool a rebuild runs on: `cap` threads, or `None` for every core, out
/// of what [`max_maintenance_threads`] leaves free when it is set.
fn rebuild_pool(cap: Option<usize>) -> RebuildPool {
    static TAKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let taken = max_maintenance_threads().map(|max| {
        let cores = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        TakenThreads::take(&TAKEN, max, cap.unwrap_or(cores))
    });
    let pool = taken
        .as_ref()
        .map(|t| t.threads)
        .or(cap)
        .and_then(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok());
    #[cfg(any(test, feature = "failpoints"))]
    if let Some(pool) = &pool {
        crate::failpoint::REBUILD_POOL_THREADS.store(
            pool.current_num_threads(),
            std::sync::atomic::Ordering::SeqCst,
        );
    }
    RebuildPool {
        pool,
        _taken: taken,
    }
}

/// Save a rebuilt graph in `dir` and open it, the one way every rebuild does.
///
/// On the rebuild's pool: opening encodes the segment's tier, and that encode
/// fans out like the graph build. As a segment, never as an index: opening the
/// directory as one would start a write-ahead log in it, published with the
/// segment. The built graph is freed before the open reads it back, so the
/// two are never held together.
fn save_and_open(
    pool: Option<&rayon::ThreadPool>,
    graph: VamanaIndex,
    dir: &Path,
    versions: &[u64],
    space: Space,
    tier: QuantKind,
    placement: Placement,
) -> io::Result<Segment> {
    save_segment(&graph, dir, versions)?;
    drop(graph);
    return_freed_memory();
    open_built(pool, dir, space, tier, placement)
}

/// Returns freed memory to the system, see [`install_return_freed_memory`].
static RETURN_FREED: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Give the engine the allocator's way to return freed memory to the system,
/// once. A flush, a consolidate, a merge and a delete patch call it on their
/// own thread between freeing the graph they built and loading the new one: an
/// allocator that keeps freed pages for a while would hold both. `Err` when
/// one is already installed.
pub fn install_return_freed_memory(f: fn()) -> Result<(), fn()> {
    RETURN_FREED.set(f)
}

fn return_freed_memory() {
    if let Some(return_freed) = RETURN_FREED.get() {
        return_freed();
    }
}

/// [`save_and_open`] for a graph built from the `vectors.bin` already in
/// `dir`.
fn save_over_vectors_and_open(
    pool: Option<&rayon::ThreadPool>,
    graph: VamanaIndex,
    dir: &Path,
    versions: &[u64],
    space: Space,
    tier: QuantKind,
    placement: Placement,
) -> io::Result<Segment> {
    format::save_segment_over_vectors(&graph, dir, versions)?;
    drop(graph);
    return_freed_memory();
    open_built(pool, dir, space, tier, placement)
}

fn open_built(
    pool: Option<&rayon::ThreadPool>,
    dir: &Path,
    space: Space,
    tier: QuantKind,
    placement: Placement,
) -> io::Result<Segment> {
    on_pool(pool, || {
        open_segment(
            dir,
            tier,
            placement.mmap_tier,
            placement.mmap_graph,
            true,
            space,
        )
    })
    .and_then(|(segment, _, _)| {
        sync_files(dir)?;
        Ok(segment)
    })
}

/// Sync the content of every file in `dir`. A rebuild does it before its
/// finish, which syncs them again under the index's lock: by then there is
/// little left to write, and searches do not wait for the disk.
fn sync_files(dir: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file() {
            fsx::sync_file(&path)?;
        }
    }
    Ok(())
}

/// Run `f` on a rebuild's `pool`, or right here when it may take every core.
fn on_pool<R: Send>(pool: Option<&rayon::ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// How much of the machine a rebuild may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsolidatePace {
    /// Something is querying: leave the machine room to answer.
    Serving,
    /// Writes went quiet and this fold was triggered by that quiet. There is
    /// nothing to protect, and a shorter fold is a shorter window in which
    /// traffic could return and find the machine busy.
    Idle,
}

/// The threads a rebuild takes while serving, once installed:
/// `None` is `auto`.
static CONSOLIDATE_THREADS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

/// Set the process's rebuild threads while serving
/// (`maintenance.consolidate_threads`), once, before the first rebuild:
/// `None` for `auto` (a quarter of the cores, at least one), `Some(n)` for
/// at most `n` threads, where 0, or `n` at or past the cores, is no cap.
/// `Err` with the setting already installed when they differ. Without it
/// each rebuild reads `SKEG_CONSOLIDATE_THREADS` (a count; anything else is
/// `auto`), as before.
pub fn install_consolidate_threads(threads: Option<usize>) -> Result<(), Option<usize>> {
    match *CONSOLIDATE_THREADS.get_or_init(|| threads) {
        held if held == threads => Ok(()),
        held => Err(held),
    }
}

/// The threads all rebuilds may take together, once installed.
static MAX_MAINTENANCE_THREADS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

/// Set the threads the process's rebuilds may take together
/// (`maintenance.max_threads`), once, before the first rebuild: `None` for no
/// limit, as without it. A rebuild that finds none free takes one, so more
/// rebuilds at once than `max` take one each. `Err` with the setting already
/// installed when they differ.
pub fn install_max_maintenance_threads(max: Option<usize>) -> Result<(), Option<usize>> {
    match *MAX_MAINTENANCE_THREADS.get_or_init(|| max) {
        held if held == max => Ok(()),
        held => Err(held),
    }
}

/// The threads all rebuilds may take together: `None` is no limit.
pub fn max_maintenance_threads() -> Option<usize> {
    MAX_MAINTENANCE_THREADS.get().copied().flatten()
}

/// The rebuild threads in force while serving: `None` is `auto`.
pub fn consolidate_threads() -> Option<usize> {
    match CONSOLIDATE_THREADS.get() {
        Some(installed) => *installed,
        None => std::env::var("SKEG_CONSOLIDATE_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok()),
    }
}

/// The thread cap a serving rebuild takes now, `None` for every core: what
/// [`ConsolidatePace::Serving`] builds on.
pub fn serving_threads() -> Option<usize> {
    consolidate_thread_cap(ConsolidatePace::Serving)
}

/// The rebuild threads the operator set, as a cap: `None` when unset, 0, or
/// at or past the cores, none of which caps anything.
pub fn configured_thread_cap() -> Option<usize> {
    let avail = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    configured_cap(consolidate_threads(), avail)
}

fn configured_cap(threads: Option<usize>, avail: usize) -> Option<usize> {
    threads.filter(|&n| n >= 1 && n < avail)
}

/// Rayon thread cap for a rebuild, or `None` to use every core. An idle one
/// takes every core; a serving one [`consolidate_threads`].
fn consolidate_thread_cap(pace: ConsolidatePace) -> Option<usize> {
    let avail = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    match pace {
        ConsolidatePace::Idle => None,
        ConsolidatePace::Serving => serving_thread_cap(consolidate_threads(), avail),
    }
}

/// The cap a serving rebuild takes out of `avail` cores.
fn serving_thread_cap(threads: Option<usize>, avail: usize) -> Option<usize> {
    /// Cores a rebuild takes while queries are being served, out of every 4.
    /// Low on purpose: the build scales poorly with threads, so the ones above
    /// this buy little build speed and cost the query tail a lot.
    const SERVING_NUM: usize = 1;
    const SERVING_DEN: usize = 4;
    let n = threads.unwrap_or_else(|| (avail * SERVING_NUM / SERVING_DEN).max(1));
    (n >= 1 && n < avail).then_some(n)
}

#[cfg(test)]
mod thread_cap_tests {
    use super::serving_thread_cap as cap;

    /// Rebuilds share the maximum: each takes what is free, up to what it
    /// wants, one when nothing is, and gives it back when it ends.
    #[test]
    fn rebuilds_share_the_maximum_and_none_waits() {
        use super::TakenThreads;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static TAKEN: AtomicUsize = AtomicUsize::new(0);
        let take = |want| TakenThreads::take(&TAKEN, 6, want);
        let first = take(4);
        assert_eq!(first.threads, 4, "less than the maximum: what it wants");
        let second = take(4);
        assert_eq!(second.threads, 2, "what the first left");
        let third = take(4);
        assert_eq!(third.threads, 1, "none free: one, without waiting");
        drop(first);
        let fourth = take(16);
        assert_eq!(fourth.threads, 3, "the third is still counted");
        drop((second, third, fourth));
        assert_eq!(TAKEN.load(Ordering::SeqCst), 0);
        assert_eq!(take(16).threads, 6);
    }

    /// Only a count from one to below the cores is the operator's cap: unset,
    /// 0 and every core or more cap nothing, `auto` included.
    #[test]
    fn a_configured_count_caps_only_between_one_and_the_cores() {
        use super::configured_cap as set;
        assert_eq!(set(None, 8), None);
        assert_eq!(set(Some(0), 8), None);
        assert_eq!(set(Some(1), 8), Some(1));
        assert_eq!(set(Some(7), 8), Some(7));
        assert_eq!(set(Some(8), 8), None);
        assert_eq!(set(Some(9), 8), None);
    }

    #[test]
    fn auto_takes_a_quarter_and_zero_or_every_core_is_no_cap() {
        assert_eq!(cap(None, 16), Some(4));
        assert_eq!(cap(None, 2), Some(1));
        assert_eq!(cap(None, 1), None);
        assert_eq!(cap(Some(3), 8), Some(3));
        assert_eq!(cap(Some(0), 8), None);
        assert_eq!(cap(Some(8), 8), None);
        assert_eq!(cap(Some(100), 8), None);
    }
}

/// The serving cap over every configured count and every core count, where
/// the test above takes samples. A cap of zero would reach rayon as a pool of
/// zero threads, which rayon reads as every core: the limit gone without a
/// word.
#[cfg(kani)]
mod thread_cap_proofs {
    use super::serving_thread_cap as cap;

    #[kani::proof]
    fn a_serving_cap_is_one_thread_at_least_and_fewer_than_the_cores() {
        let threads: Option<usize> = kani::any();
        let avail: usize = kani::any();
        if let Some(n) = cap(threads, avail) {
            assert!(n >= 1 && n < avail);
        }
    }

    /// A configured count below the cores is taken as it is; zero, or the
    /// cores or more, is no cap.
    #[kani::proof]
    fn a_configured_count_is_taken_or_is_no_cap() {
        let n: usize = kani::any();
        let avail: usize = kani::any();
        assert_eq!(cap(Some(n), avail), (n >= 1 && n < avail).then_some(n));
    }

    /// Auto is a quarter of the cores, one at least, and no cap when that is
    /// every core.
    #[kani::proof]
    fn auto_is_a_quarter_of_the_cores() {
        let avail: usize = kani::any();
        let quarter = (avail / 4).max(1);
        assert_eq!(cap(None, avail), (quarter < avail).then_some(quarter));
    }
}

/// The physical rows an index answers for on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalRows {
    /// Rows of the base and the served runs, live or not: the occupancy
    /// writes are admitted against. A runs merge in flight is not in it until
    /// its finish swaps its run for the ones it took, which hold at least as
    /// many rows.
    pub served: usize,
    /// Rows of runs out of the served set whose retirement is not certified:
    /// a cleanup's residue, owned by no job. `None` when a pending run's ids
    /// are unknown.
    pub pending: Option<usize>,
    /// Those runs.
    pub pending_runs: usize,
}

/// A bounded runs merge, chosen from what the index holds before anything
/// is allocated per row: the runs it takes, their rows, and the heap a
/// caller reserves before [`DiskVamanaIndex::merge_runs_begin_planned`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunsMergePlan {
    seqs: Vec<u64>,
    rows: usize,
    vacuum: bool,
    pressure: bool,
    bytes: u64,
}

impl RunsMergePlan {
    /// The physical rows of the runs taken.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The runs taken.
    #[must_use]
    pub fn runs(&self) -> usize {
        self.seqs.len()
    }

    /// One run rewritten without its dead rows.
    #[must_use]
    pub fn is_vacuum(&self) -> bool {
        self.vacuum
    }

    /// The heap to reserve before the begin, its snapshot included
    /// ([`DiskVamanaIndex::rewrite_working_set_bytes`] of [`Self::rows`]).
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Why no bounded runs merge can be planned now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeBlocked {
    /// Runs out of the served set wait for their retirement. No new copies
    /// are made until [`DiskVamanaIndex::retry_retirements`] certifies them.
    PendingRetirements { runs: usize },
    /// A heavy job of this index holds its slot.
    JobInFlight,
}

/// Snapshot for a background runs-only merge. Holds the live vectors folded out
/// of the runs it takes; an off-thread [`RunMergeJob::build`] turns them
/// into one replacement run. Unlike [`ConsolidateJob`] it never touches the base
/// or the WAL: runs are immutable, so the merge is a read-only fold whose result
/// the search precedence (delta > newer runs > this merged run > base) slots in
/// correctly. Cheap (O(runs), not O(live-set)), so it can run often enough to
/// keep the run count bounded under fast churn.
pub struct RunMergeJob {
    lease: Arc<JobLease>,
    /// Set for a vacuum: the run generation it cleans, recorded when the
    /// vacuum commits so a failed one can be retried.
    vacuum_of: Option<u64>,
    /// The runs being merged, as `(seq, identity of the vectors file)`: the
    /// finish checks they are still the first runs of the index.
    sources: Vec<(u64, (u64, u64))>,
    staging: BuildDirGuard,
    /// (`seg_index`, row) survivor locations, id-sorted; read OFF-THREAD in build
    /// from the duped fds. `seg_index` parallels `seg_files`.
    survivors: Vec<(usize, u32)>,
    ids: Vec<u64>,
    /// Version per row of `ids`, carried into the merged run's column.
    versions: Vec<u64>,
    /// Duped vectors.bin fds for the folded runs (O(1) each at begin).
    seg_files: Vec<File>,
    dim: usize,
    /// The index's own `L`, written into the header of what this builds.
    l_search: usize,
    space: Space,
    /// The index's build width, from its contract.
    pub(crate) l_build: usize,
    tier: QuantKind,
    placement: Placement,
    merged_seq: u64,
    /// Reuse route: the largest non-flat run donates its graph (adjacency
    /// copy + medoid); only the other runs' rows get inserted. `None` falls
    /// back to the from-scratch build (no worthy donor).
    patch: Option<PatchBase>,
    /// Which run index in `survivors` is the donor (its rows keep their edges).
    donor_seg: usize,
}

/// Output of [`RunMergeJob::build`]: the merged run already OPENED off-thread
/// (graph + quant tier built), ready for [`DiskVamanaIndex::merge_runs_finish`]
/// to splice in without a reopen on the shard thread.
pub struct RunMergeBuilt {
    lease: Arc<JobLease>,
    vacuum_of: Option<u64>,
    sources: Vec<(u64, (u64, u64))>,
    /// Where the merged run was built; `finish` renames it.
    staging: BuildDirGuard,
    /// `None` when no row of the merged runs survives: the finish only
    /// retires them.
    merged: Option<Segment>,
    merged_seq: u64,
}

impl RunMergeJob {
    /// Build the merged run graph. CPU-bounded but O(runs), far cheaper than a
    /// full consolidate; run it on a background thread. Writes `run-<seq>` under
    /// the index dir, never touching the files the live index serves from.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing the run fails.
    pub fn build(self, index_dir: &Path) -> io::Result<RunMergeBuilt> {
        let Self {
            lease,
            vacuum_of,
            sources,
            staging,
            survivors,
            ids,
            versions,
            seg_files,
            dim,
            l_search,
            space,
            l_build,
            tier,
            placement,
            merged_seq,
            patch,
            donor_seg,
        } = self;
        let dir = staging.start(index_dir)?.to_path_buf();
        if survivors.is_empty() {
            return Ok(RunMergeBuilt {
                lease,
                vacuum_of,
                sources,
                staging,
                merged: None,
                merged_seq,
            });
        }
        // Copy survivor vectors OFF-THREAD from the duped run fds into the
        // merged run's file.
        let (path, n) = (dir.join(VECTORS_FILE), survivors.len());
        let mut file = start_vectors_bin(&path, n, dim)?;
        // Per merged row: the donor-run row it came from (keeps its edges), or
        // u32::MAX (inserted fresh). Same contract as the patched consolidate.
        let mut base_origin: Vec<u32> = Vec::with_capacity(survivors.len());
        let mut buf = vec![0u8; dim * 4];
        for (seg, row) in survivors {
            let off = HEADER_LEN as u64 + u64::from(row) * dim as u64 * 4;
            seg_files[seg].read_exact_at(&mut buf, off)?;
            file.write_all(&buf)?;
            base_origin.push(if seg == donor_seg { row } else { u32::MAX });
        }
        file.flush()?;
        drop(file);
        let rows = map_vectors_bin(&path, n, dim)?;
        let cfg = disk_build_config(l_search, space, l_build);
        // Always cautious: these two are O(runs) and short, and the window
        // they would open by taking the machine is not worth the seconds saved.
        let build = move || match patch {
            Some(pb) => build_patched_graph(pb, rows, ids, &base_origin, &cfg),
            None => build_disk_graph(rows, ids, &cfg),
        };
        let pool = rebuild_pool(consolidate_thread_cap(ConsolidatePace::Serving));
        let rebuilt = on_pool(pool.as_ref(), build);
        // Opened HERE, off-thread: the quant-tier build for the merged run
        // happens now, not on the shard thread in finish.
        let merged = save_over_vectors_and_open(
            pool.as_ref(),
            rebuilt,
            &dir,
            &versions,
            space,
            tier,
            placement,
        )?;
        Ok(RunMergeBuilt {
            lease,
            vacuum_of,
            sources,
            staging,
            merged: Some(merged),
            merged_seq,
        })
    }
}

/// Snapshot for an OFF-THREAD flush of the delta into a run. `flush_begin` moves
/// the delta aside (into the index's `flushing` staging buffer, still searched)
/// and hands the vectors here; `build` builds the run graph + opens it, all off
/// the caller; `flush_finish` splices the run and clears the staging. The delta
/// batch never blocks the caller on a graph build.
/// What a `*_finish` did, when "it failed" stops being one answer.
///
/// Every maintenance job has a COMMIT POINT - the atomic rename that publishes
/// a new base generation, the marker that makes a run survive a reopen, the
/// splice that makes it live in memory. Before it, a failure publishes
/// nothing: reads see the index as it was. Files the job left on disk (a run
/// named but not marked, or marked but not served) are the engine's to recover
/// or retire; the caller has nothing to undo. After it, the change is visible
/// and the work is done; what can still fail is reclaiming what it replaced,
/// and that is reported beside the commit, never as the job failing.
#[derive(Debug)]
#[must_use = "a cleanup failure has to be reported, not dropped"]
pub enum FinishOutcome {
    /// Applied, with nothing left behind.
    Committed,
    /// Committed and visible; a step AFTER that point failed. What remains is
    /// garbage to reclaim, never work to retry or undo.
    CommittedCleanupFailed(io::Error),
}

impl FinishOutcome {
    /// Panic unless the job left nothing behind.
    ///
    /// For callers that have arranged for cleanup to be impossible - almost
    /// always a test. Written as an assertion rather than `let _ =` on
    /// purpose: discarding the outcome silences exactly the signal this type
    /// exists to give, and a test that quietly tolerates a cleanup failure
    /// stops noticing when one appears.
    pub fn expect_clean(self) {
        if let Self::CommittedCleanupFailed(e) = self {
            panic!("the job committed but left something behind: {e}");
        }
    }

    /// The cleanup error, if there was one.
    #[must_use]
    pub fn cleanup_error(&self) -> Option<&io::Error> {
        match self {
            Self::Committed => None,
            Self::CommittedCleanupFailed(e) => Some(e),
        }
    }
}

/// A `*_finish` result. `Err` means the job failed BEFORE its commit point:
/// nothing is published.
pub type FinishResult = io::Result<FinishOutcome>;

/// The reservation of a slot of an index by one maintenance job: the flush
/// buffer, or the heavy slot (consolidate, delete patch, runs-merge).
///
/// The job, and then its built result, hold the only strong reference; the
/// index keeps a weak one with the id. A live reference means the job is in
/// flight, whatever the buffers hold; a dead one means it was dropped without
/// finishing. Ids come from one process-wide counter, so a result from
/// before a reopen never matches a reservation made after it.
struct JobLease {
    id: u64,
    /// Set when what the job builds can no longer be published: a fold that
    /// took a flush's rows has committed. The build checks it and stops.
    superseded: std::sync::atomic::AtomicBool,
}

static NEXT_JOB_LEASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl JobLease {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            id: NEXT_JOB_LEASE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            superseded: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

pub struct FlushJob {
    lease: Arc<JobLease>,
    staging: BuildDirGuard,
    /// The rows, shared with the index's staging that serves them meanwhile.
    rows: Vec<SharedRow>,
    ids: Vec<u64>,
    /// Version per row of `ids`, carried into the run's version column.
    versions: Vec<u64>,
    /// What the WAL keeps once these rows are in a run.
    rest: Option<WalRest>,
    dim: usize,
    /// The index's own `L`, written into the header of what this builds.
    l_search: usize,
    space: Space,
    /// The index's build width, from its contract.
    pub(crate) l_build: usize,
    tier: QuantKind,
    placement: Placement,
    seq: u64,
}

/// The WAL a flush of part of the delta leaves, as its begin found it: the
/// job writes it, and the finish adds only the records appended since.
struct WalRest {
    ops: Vec<wal::DeltaWalOp>,
    since: WalMark,
}

/// A place in the WAL: valid while the file is the one it was taken in.
#[derive(Clone, Copy)]
struct WalMark {
    epoch: u64,
    offset: u64,
    records: usize,
}

/// Output of [`FlushJob::build`]: the run already opened off-thread, ready for
/// [`DiskVamanaIndex::flush_finish`] to splice in.
pub struct FlushBuilt {
    lease: Arc<JobLease>,
    run: Segment,
    /// What the run's codes are: see [`DiskVamanaIndex::recode_finish`].
    space: Space,
    tier: QuantKind,
    seq: u64,
    /// Where the run was built; `finish` renames it to `run-{seq}`.
    staging: BuildDirGuard,
    /// The WAL written beside the run holds this many records, and lacks
    /// those from the mark on.
    rest: Option<(usize, WalMark)>,
}

/// Snapshot for an OFF-THREAD IVF-router rebuild. `ivf_begin` dups the base
/// vectors fd (O(1)); `build` reads them and runs k-means off the caller;
/// `ivf_finish` swaps the router in under a short lock. The k-means (O(live))
/// no longer runs on the shard thread.
pub struct IvfJob {
    seg_file: File,
    n: u32,
    dim: usize,
    n_cells: usize,
    iters: usize,
    space: Space,
}

/// Output of [`IvfJob::build`]: the built router, ready for
/// [`DiskVamanaIndex::ivf_finish`] to install.
pub struct IvfBuilt {
    router: IvfRouter,
    /// The base file the rows were read from, HELD until this is consumed or
    /// dropped. `ivf_finish` refuses a router built from a base the index no
    /// longer has, and identifies that base by `(device, inode)`.
    ///
    /// Not a counter: a consolidate replaces the whole index in place
    /// (`*self = open(..)`), so anything kept in memory starts again from
    /// whatever an open sets it to. Not a length either: a rebuilt base can
    /// have the same row count and different rows underneath it. And not a
    /// remembered pair of numbers: an inode names a file only while someone
    /// keeps it open, so a job that let its handle go could be compared
    /// against a number the kernel had already handed to a new file. This is
    /// the handle that keeps the comparison meaningful.
    base_file: File,
}

impl IvfJob {
    /// Run k-means over the base vectors, read where they are in their file:
    /// none of them is copied to the heap. Off the caller.
    ///
    /// # Errors
    ///
    /// I/O error if the base vectors cannot be mapped.
    pub fn build(self) -> io::Result<IvfBuilt> {
        let Self {
            seg_file,
            n,
            dim,
            n_cells,
            iters,
            space,
        } = self;
        let rows = MmapVectorSource::from_file(&seg_file, HEADER_LEN, n as usize, dim)?;
        let n_cells = if n_cells == 0 {
            IvfRouter::cells_for(n as usize)
        } else {
            n_cells
        };
        let pool = rebuild_pool(configured_thread_cap());
        let router = on_pool(pool.as_ref(), || {
            IvfRouter::build_from(|r| rows.row(r as u32), n, dim, n_cells, iters, space)
        });
        Ok(IvfBuilt {
            router,
            base_file: seg_file,
        })
    }
}

impl FlushJob {
    /// Build the run graph and open it - off the caller's thread.
    ///
    /// # Errors
    ///
    /// I/O error if writing or opening the run fails.
    pub fn build(self, index_dir: &Path) -> io::Result<FlushBuilt> {
        let Self {
            lease,
            staging,
            rows,
            ids,
            versions,
            rest,
            dim,
            l_search,
            space,
            l_build,
            tier,
            placement,
            seq,
        } = self;
        let dir = staging.start(index_dir)?.to_path_buf();
        let cfg = disk_build_config(l_search, space, l_build);
        // Always cautious: these two are O(runs) and short, and the window
        // they would open by taking the machine is not worth the seconds saved.
        let stop = &lease.superseded;
        let pool = rebuild_pool(consolidate_thread_cap(ConsolidatePace::Serving));
        let rebuilt = on_pool(pool.as_ref(), || {
            let rows = Box::new(SharedVectorSource::new(rows, dim));
            build_disk_graph_until(rows, ids, &cfg, stop)
        });
        // Stopped: the fold that took these rows has published them, and
        // revoked this reservation.
        let Some(rebuilt) = rebuilt else {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "flush stopped: a fold published its rows",
            ));
        };
        let run = save_and_open(
            pool.as_ref(),
            rebuilt,
            &dir,
            &versions,
            space,
            tier,
            placement,
        )?;
        // Last: what the graph took while it was built is free by now.
        let rest = rest
            .map(|WalRest { ops, since }| {
                let log = dir.join(DELTA_LOG_FILE);
                wal::write_framed_wal(&log, &ops)?;
                fsx::sync_file(&log)?;
                Ok::<_, io::Error>((ops.len(), since))
            })
            .transpose()?;
        Ok(FlushBuilt {
            lease,
            rest,
            run,
            space,
            tier,
            seq,
            staging,
        })
    }
}

/// Snapshot for a background delete-patch of the base graph. Removes the base
/// rows that are dead at `begin` (tombstoned, or shadowed by a newer copy in a
/// run) by re-pruning only the nodes that pointed at a removed node - the
/// `FreshDiskANN` lazy-deletion rule - instead of rebuilding the whole graph
/// from scratch. Cost is O(#nodes touching a deleted node), not O(live-set), so
/// it reclaims dead base rows far cheaper than a full consolidate. Runs are left
/// intact: the insert side is handled by a run-merge / flush, not here.
pub struct DeletePatchJob {
    lease: Arc<JobLease>,
    staging: BuildDirGuard,
    /// Duped base `vectors.bin` fd: the O(live) row reads happen OFF-THREAD in
    /// `build`, not on the caller. `n_rows` rows, row-major.
    seg_file: File,
    n_rows: usize,
    /// Base id by old row.
    ids: Vec<u64>,
    /// Base version by old row; the survivors keep theirs through the patch.
    versions: Vec<u64>,
    /// Base adjacency by old row: the served graph, shared.
    adj: Arc<NodeBacking>,
    /// old row -> removed at this patch.
    dead: Vec<bool>,
    /// Old-row medoid.
    medoid: VecId,
    dim: usize,
    l_search: usize,
    /// The space of the codes.
    space: Space,
    /// The space of the edges, which the patch prunes them in.
    edges: Space,
    /// The index's build width, from its contract.
    pub(crate) l_build: usize,
    tier: QuantKind,
    placement: Placement,
}

/// Output of [`DeletePatchJob::build`]: the patched base graph in a sidecar
/// dir, ready for [`DiskVamanaIndex::delete_patch_finish`] to swap in.
pub struct DeletePatchBuilt {
    lease: Arc<JobLease>,
    base: Segment,
    staging: BuildDirGuard,
    /// The base file the job read, kept open (see [`ConsolidateBuilt`]).
    base_file: File,
}

impl DeletePatchJob {
    /// Apply the delete-patch. CPU-bounded but O(affected), far cheaper than a
    /// full consolidate's greedy rebuild; run it on a background thread. Writes
    /// into `<index dir>/patching/`, never touching the served files.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing the sidecar files fails.
    pub fn build(self, index_dir: &Path) -> io::Result<DeletePatchBuilt> {
        let Self {
            lease,
            staging,
            seg_file,
            n_rows,
            ids,
            versions,
            adj,
            dead,
            medoid,
            dim,
            l_search,
            space,
            edges,
            l_build,
            tier,
            placement,
        } = self;
        let tmp = staging.start(index_dir)?.to_path_buf();
        let base_file = seg_file.try_clone()?;
        // The O(live) copy of the survivors, OFF-THREAD.
        let old = MmapVectorSource::from_file(&seg_file, HEADER_LEN, n_rows, dim)?;
        let (path, live) = (tmp.join(VECTORS_FILE), dead.iter().filter(|&&d| !d).count());
        let mut file = start_vectors_bin(&path, live, dim)?;
        for (row, _) in dead.iter().enumerate().filter(|&(_, &d)| !d) {
            file.write_all(bytemuck::cast_slice(old.row(row as u32)))?;
        }
        file.flush()?;
        drop(file);
        let new = map_vectors_bin(&path, live, dim)?;
        let cfg = disk_build_config(l_search, edges, l_build);
        // Same rayon cap as the consolidate: keep a background patch from
        // starving the foreground of every core while it runs.
        let pool = rebuild_pool(consolidate_thread_cap(ConsolidatePace::Serving));
        let patched = on_pool(pool.as_ref(), || {
            patch_graph(Box::new(old), new, ids, adj, &dead, medoid, l_search, &cfg)
        });
        // `patch_graph` keeps the survivors in old-row order, so filtering the
        // column the same way is what keeps the two aligned.
        let kept: Vec<u64> = versions
            .iter()
            .zip(&dead)
            .filter(|&(_, &d)| !d)
            .map(|(&v, _)| v)
            .collect();
        // Opened HERE, off-thread: the O(live) tier rebuild happens off the
        // shard thread, not in finish.
        let base = save_over_vectors_and_open(
            pool.as_ref(),
            patched,
            &tmp,
            &kept,
            space,
            tier,
            placement,
        )?;
        Ok(DeletePatchBuilt {
            lease,
            base,
            staging,
            base_file,
        })
    }
}

/// Where a `live_window` (of a disk or a flat index) stopped in its walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveWindow {
    /// Positions in the walk, dead and repeated rows included.
    pub len: usize,
    /// The position after the window's last visit.
    pub next: usize,
    /// The layers' sizes the walk was read over: a window read over others
    /// does not continue this one.
    pub shape: u64,
}

/// The sizes of a walk's layers, folded into one value.
pub(crate) fn layer_shape(sizes: impl IntoIterator<Item = usize>) -> u64 {
    sizes.into_iter().fold(0xcbf2_9ce4_8422_2325u64, |h, n| {
        (h ^ n as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// What [`DiskVamanaIndex::sample_live_ids_with_versions`] returns: the ids
/// found and the number of ids the walk examined to find them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSample {
    pub ids: Vec<(u64, VectorVersion)>,
    pub visited: usize,
}

/// Where [`DiskVamanaIndex::write_stamp`] values come from: one sequence
/// for the process, so no value is ever handed out twice.
static WRITE_STAMPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_write_stamp() -> u64 {
    WRITE_STAMPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Where a disk index keeps its graph and its `TurboQuant` codes: on the heap,
/// or mapped from their files, which the kernel can page out. A property of
/// the index, applied to every segment it opens, writes or rebuilds, so that
/// no maintenance job silently brings a mapped index back onto the heap.
/// Codes of a tier with no mapped form stay on the heap whatever this says.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Placement {
    pub mmap_tier: bool,
    pub mmap_graph: bool,
}

pub struct DiskVamanaIndex {
    dim: usize,
    l_search: usize,
    /// The space results are reranked, scored and merged in, from its
    /// contract. Nothing in the index's files depends on it.
    space: Space,
    /// The space the graph and the codes on disk are built in, and the walk
    /// selects candidates in: `space`, unless the contract names another.
    graph_space: Space,
    /// Whether a consolidate's rows can stay in the file cache.
    rows_stay_cached: bool,
    /// The width the graph builds of this index use, from its contract.
    l_build: usize,
    /// The f32 rerank budget of a search, from its contract.
    rerank: RerankSpec,
    /// The size its row caches have for themselves, from its contract.
    cache_mib: Option<u32>,
    /// What its row caches reserve from: the process budget, or the part of
    /// it that `cache_mib` gives.
    cache_budget: Arc<QueryCacheGovernor>,
    /// The immutable base segment. Future LSM runs join it as more segments.
    base: Segment,
    /// Semantic entry cache of the base: query sketch -> the base rows where
    /// similar queries landed, used as extra walk seeds so a repeated or
    /// similar query starts near its answer instead of at the medoid. A seed
    /// moves where the walk starts, and with the beam bounded that can change
    /// what a search returns, for better or worse. The base's alone - no run
    /// is seeded from it - and carried by id to each new base, a deleted or
    /// dropped id left behind, so a fold never leaves a stale row in it.
    /// `None` under `SKEG_ENTRY_CACHE=0`.
    entry_cache: Option<std::sync::Mutex<EntrySlotCache>>,
    /// Bumped by every base installed: the entry cache's rows are rows of the
    /// base of its epoch only.
    base_epoch: u64,
    /// Additional immutable LSM runs, searched alongside `base`. Streaming
    /// writes flush from the delta into runs; `consolidate` folds them back.
    runs: Vec<Segment>,
    /// The dir seq (`run-<seq>`) backing each entry of `runs`, kept parallel so
    /// a runs-only merge can delete exactly the dirs it folded. Flush appends,
    /// the merge rewrites the front, discard/consolidate clears.
    run_dirs: Vec<u64>,
    /// Tier-1 quantiser, kept so a `flush` builds runs with the same tier as
    /// the base (and so `consolidate` reopens with it).
    tier: QuantKind,
    /// Where every segment of this index is kept: see [`Placement`].
    placement: Placement,
    /// Runs an inline flush published without their marker: a reopen takes
    /// their rows from the WAL, so the WAL keeps them until they are marked.
    unmarked_runs: Vec<u64>,
    /// Monotonic run-directory counter, so flushed run dirs never collide.
    run_seq: u64,
    /// `run_seq` at the last vacuum: one rewrite per generation of runs,
    /// never a loop if a metric fails to drop.
    last_vacuum_seq: u64,
    dir: PathBuf,
    /// Streaming inserts since open / last consolidation: external id -> f32.
    delta: SizedTable<u64, SharedRow>,
    /// The version of each `delta` row, kept beside it rather than inside it
    /// so the f32 buffers stay contiguous `Vec<f32>` values the fold and the
    /// flat scan can hand out by slice.
    ///
    /// INVARIANT: the same key set as `delta`. Every mutation of either goes
    /// through `apply_insert` / `apply_delete`, which touch both.
    delta_ver: SizedTable<u64, u64>,
    /// What the newest WAL record for a row said about its payload blob.
    ///
    /// Only rows the WAL still covers are in here - the delta and, during an
    /// off-thread flush, its staging buffer. A row folded into a segment loses
    /// its reference, because the record that carried it is gone and no
    /// segment column holds one. That is the honest reach of
    /// [`payload_ref_of`](DiskVamanaIndex::payload_ref_of): it answers about
    /// the recent past, which is exactly the window a recovery has to
    /// reconcile.
    ///
    /// Entries only exist for a record that said something. `Unchanged` -
    /// every record written before the field meant anything, and every write
    /// that makes no claim about the payload - is the ABSENCE of an entry.
    payload_refs: SizedTable<u64, PayloadRef>,
    /// Staging buffer for an in-flight OFF-THREAD flush: the delta entries moved
    /// aside by `flush_begin` while their run is built off-thread. Searched with
    /// precedence `delta > flushing > runs > base`, so the batch stays visible
    /// during the build; `flush_finish` clears it once the run is spliced in.
    /// Empty except during an off-thread flush.
    flushing: SizedTable<u64, SharedRow>,
    /// Versions of the `flushing` rows. Same key set, same reason as
    /// `delta_ver`: a row moved aside by a flush must not lose its version on
    /// the way into a run.
    flushing_ver: SizedTable<u64, u64>,
    /// Bumped every time the WAL is REPLACED rather than appended to.
    ///
    /// A background fold captures a byte offset into the WAL at `begin` and
    /// slices the suffix at `finish`. A flush that completes in between calls
    /// `compact_wal`, which rewrites the file from scratch - so that offset
    /// then indexes into a different file, and the slice is meaningless. This
    /// counter is how `finish` can tell.
    wal_epoch: u64,
    /// When true (default), `insert` flushes the delta into a run inline once it
    /// fills. A server turns this off and flushes off-thread instead.
    auto_flush: bool,
    /// The error of an inline flush that failed after an insert's commit.
    /// While held, no insert flushes inline, whatever `auto_flush` says; only
    /// an explicit flush that finishes `Committed`, or the caller reopening
    /// the index, clears it. The rebuild inside a synchronous fold carries it.
    flush_fault: Option<io::Error>,
    /// Tombstoned external ids (covers both main and delta), each with the
    /// version of the delete that created it.
    ///
    /// The version is what keeps a straggler from resurrecting the row: an
    /// insert older than the tombstone is dropped rather than applied. It is
    /// LOST at a fold, which drops the tombstone along with the rows it
    /// masked, so there is then nothing left for a straggler to lose against.
    /// Accepted: the stripe lock on the shard side is what stops a straggler
    /// arriving that late, and persisting a tombstone version would mean
    /// keeping every delete for ever.
    tombstones: SizedTable<u64, u64>,
    live_count: usize,
    /// Append-only log of delta mutations, replayed on `open` so streaming
    /// inserts/deletes survive a restart. `consolidate` truncates it.
    delta_log: File,
    /// Records currently represented by `delta_log`, including superseded
    /// updates to the same id. Delta cardinality alone cannot measure this:
    /// a bounded key set can keep appending forever without growing `delta`.
    wal_records: usize,
    /// Where the complete records of `delta_log` end: the offset a failed
    /// append is rolled back to.
    wal_len: u64,
    /// A failed append left bytes past `wal_len` that the rollback could not
    /// remove. Every later append is refused: it would land after them.
    wal_unrolled: bool,
    /// The WAL was replaced and the sync of the directory that makes the
    /// rename durable has not succeeded: the name a recovery would find may
    /// still be the old file. No append is admitted and no `sync_wal` succeeds
    /// until it has.
    wal_rename_pending: std::sync::atomic::AtomicBool,
    /// When this object last changed logically: a value from
    /// [`next_write_stamp`], taken at open and at every insert and delete.
    /// Values never repeat in a process, so two equal readings mean the same
    /// object with no write between them - which the record count cannot
    /// say, since maintenance lowers it and writes raise it again, nor
    /// across a reopen, which starts it from what the files hold.
    write_stamp: u64,
    /// Encoding used by `delta_log`.
    wal_format: DeltaWalFormat,
    /// Whether `CURRENT` named a generation slot when this index opened: the
    /// layout 0.8 builds write, not the flat base of earlier ones. Fixed at
    /// the open; an install later does not change it.
    opened_from_slot: bool,
    /// Online tq1 proxy controller, `None` unless enabled via
    /// [`enable_tq1_controller`](Self::enable_tq1_controller). Behind a mutex
    /// because `search` is `&self`; only touched on shadow queries.
    // Box the whole tq1 runtime (mutex + counter) so this cold state
    // stays off DiskVamanaIndex as one pointer - else the pthread mutex inline
    // bloats skeg-server's VectorBackend enum past large_enum_variant.
    tq1: Box<Tq1Runtime>,
    /// Coarse IVF router: the "cells" branch of hybrid filtered search (sparse /
    /// medium filters). `None` until built via [`build_ivf`](Self::build_ivf).
    /// Boxed to keep `DiskVamanaIndex` small (`VectorBackend` `large_enum_variant`).
    ivf: Option<Box<IvfRouter>>,
    /// What the last open did with the persisted router, and why.
    ivf_verdict: ivf::IvfSidecarVerdict,
    /// The index directory as it was opened, kept open so its identity
    /// cannot be reused: a publish checks the path still names it.
    dir_handle: File,
    /// The flush job holding `flushing`, if any: its reservation's id and a
    /// weak reference that dies when the job and its result are dropped.
    flush_slot: Option<(u64, std::sync::Weak<JobLease>)>,
    /// The heavy maintenance job in flight (consolidate, delete patch or
    /// runs-merge), if any. One at a time: each replaces what the others
    /// read.
    heavy_slot: Option<(u64, std::sync::Weak<JobLease>)>,
    /// The ids of the delta rows a background consolidate took at its
    /// begin and that no write has touched since, with that job's lease.
    /// While the job lives, a flush leaves these rows in the delta - the
    /// fold publishes them as it took them - and the fold's finish drops
    /// any replayed copy of them. An insert of an id after the begin takes
    /// it out: the row is then newer than what the fold took, whatever
    /// versions say (legacy rows all carry version 0). A delete needs
    /// nothing here: it takes the row out of the delta itself, and only
    /// inserts are dropped from the replay. Stale once
    /// the lease is gone: a failed or dropped fold publishes nothing, and
    /// the rows are flushed as any others.
    fold_covered: Option<(std::sync::Weak<JobLease>, AHashSet<u64>)>,
    /// The leases of the jobs that share rows of the delta or the staging.
    row_jobs: Vec<std::sync::Weak<JobLease>>,
    /// Rows that left the delta or the staging while such a job still held
    /// them: in memory until it ends, and counted until none lives.
    shed: usize,
    /// Runs a recovery could bring back although they are not served: out
    /// of the served set with their retirement not certified, or published
    /// by a finish that failed before adopting them. Their ids keep the
    /// tombstones that mask them. Retried until certified. `None` for a run
    /// whose ids are not known (found on disk, never loaded): it keeps every
    /// tombstone. With `runs`, the one record of the layers; the reclamation
    /// decisions in [`reclaim`] read it and nothing else.
    retiring: Vec<reclaim::Pending>,
    /// The last install renamed `CURRENT` without certifying it: a crash may
    /// still come back to the previous base. Until a directory sync
    /// certifies it, retirements, WAL rewrites and tombstone pruning wait.
    base_uncertified: bool,
    /// Optional u64 attribute per BASE row (index = base row), for range-filtered
    /// search ([`search_range`](Self::search_range)). `None` unless
    /// [`set_attr`](Self::set_attr) was called. Covers base rows only; streaming
    /// (delta/run) inserts are not range-filterable until the next consolidate.
    attr: Option<Vec<u64>>,
}

/// A maintenance operation whose transient heap must be admitted before its
/// snapshot is materialised.
///
/// Kept in the engine rather than inferred from server labels: the engine owns
/// the job shapes and is the only layer that can conservatively account for
/// their vectors, graphs, quantisation and parallel scratch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaintenanceKind {
    Flush,
    RunsMerge,
    DeletePatch,
    Consolidate,
    Ivf,
}

/// What an index holds on the heap whatever its rows, dim or tier, beside
/// the structures its resident bytes size one by one: its boxed tq1 runtime
/// and the small allocations of its making. Measured at 174 B (int8) and
/// 270 B (`TurboQuant`) at every dim from 4 to 3072, plus up to 256 B the
/// first index made in a process allocates once. A bound with room, kept
/// out of `resident_bytes`, which estimates and never exceeds the heap: a
/// holder promises it beside that estimate, for as long as the index lives.
const INDEX_FIXED_HEAP: usize = 768;

/// `INDEX_FIXED_HEAP`: what a holder promises for an index beside its
/// resident bytes.
pub fn index_fixed_heap_bytes() -> usize {
    INDEX_FIXED_HEAP
}

/// Cold per-index tq1 online-controller state, kept behind a single `Box` on
/// `DiskVamanaIndex`. `ctl` is `None` unless
/// [`enable_tq1_controller`](DiskVamanaIndex::enable_tq1_controller) is called.
#[derive(Default)]
struct Tq1Runtime {
    ctl: std::sync::Mutex<Option<Tq1ProxyController>>,
    ctr: std::sync::atomic::AtomicU64,
}

/// What an index accounts for, split truthfully by where the bytes live:
/// HEAP that the process can only give back by dropping the index, and
/// MAPPED file views the kernel can reclaim under pressure without this
/// process doing anything. Estimated from the structures this index owns,
/// not measured RSS or page residency - a mapped byte counted here may or
/// may not be resident right now, and counting both columns as one number
/// would blur exactly that distinction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexMemory {
    /// The f32 rows a flat index scores and re-ranks with. Zero on disk, where
    /// they stay in the files.
    pub vectors_heap: u64,
    pub graph_heap: u64,
    pub graph_mapped: u64,
    pub quant_heap: u64,
    pub quant_mapped: u64,
    /// The code buffers within `quant_heap` / `quant_mapped`, without the
    /// tables that stay on the heap regardless: what tells whether a tier's
    /// codes are mapped.
    pub codes_heap: u64,
    pub codes_mapped: u64,
    pub ids_versions_maps_heap: u64,
    pub mutable_heap: u64,
    pub query_cache_heap: u64,
    /// The IVF router and everything attached to it: centroids, the
    /// row -> cell column, the per-cell member lists, the zone map. Not a
    /// query cache: nothing evicts it, it lives as long as the base it
    /// describes, and an admission decision that did not see it would admit
    /// against memory already committed.
    pub router_heap: u64,
}

impl IndexMemory {
    /// Heap this index will not give back on its own: what admission needs
    /// to see. Does not include `query_cache_heap` on purpose - query caches
    /// are admitted and released through their own process budget
    /// ([`crate::QueryCacheGovernor`]), not through vector-index admission,
    /// and summing them here would double-count against that budget.
    #[must_use]
    pub fn estimated_heap_bytes(&self) -> u64 {
        self.vectors_heap
            + self.graph_heap
            + self.quant_heap
            + self.ids_versions_maps_heap
            + self.mutable_heap
            + self.router_heap
    }

    /// Mapped bytes: not owned RAM, reclaimable by the kernel, reported
    /// separately because a byte here is not a byte `estimated_heap_bytes`
    /// should also be charged for.
    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.graph_mapped + self.quant_mapped
    }
}

/// Keeps the `take` best candidates by proxy score (higher is closer), the
/// lower key winning a tie. The proxy is a small integer, so ties at the
/// cut are common; without the key the survivors would depend on the
/// order the candidates arrived in, and two paths gathering the same rows
/// differently would re-rank different sets.
fn keep_best<T: Ord>(cand: &mut Vec<(i32, T)>, take: usize) {
    if cand.len() > take {
        cand.select_nth_unstable_by(take, |a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cand.truncate(take);
    }
}

impl DiskVamanaIndex {
    /// L0 (delta) size that triggers a flush into a navigable run. Small, so a
    /// flush is a cheap few-thousand-vector bulk build and the brute-forced
    /// delta search never grows large.
    pub(crate) const FLUSH: usize = 4096;

    /// Upper bound on the additional heap of one rewrite of `rows` rows into a
    /// segment: its begin, the build, the save, the reopen of the result and
    /// the finish. Zero for no rows.
    ///
    /// The rows themselves are never counted: a rewrite copies them from file
    /// to file and reads them mapped. Their codes are, which a build from
    /// nothing compares them by. The largest of six phases:
    /// - the begin: the newest copy of each id in hash tables grown by
    ///   doubling, and the list made of them;
    /// - the copy: that list, the one sorted by id, and the columns;
    /// - the build: the columns, the editable graph, the row maps, the pass
    ///   order, connectivity repair, each row's norm, and per worker two
    ///   visited sets with a candidate list (a walk can expand every row);
    /// - the save: the editable graph, the versions and the writers' buffers;
    /// - the reopen, the editable graph gone: the segment and the scratch of
    ///   its codes;
    /// - the finish, the segment kept: the writes made meanwhile, read back
    ///   from the WAL and written to the new one.
    #[must_use]
    pub fn rewrite_working_set_bytes(&self, rows: usize) -> u64 {
        self.rewrite_bytes(rows, true)
    }

    /// [`rewrite_working_set_bytes`](Self::rewrite_working_set_bytes) of a
    /// build that holds codes of its rows, or of one that reads the rows.
    pub(super) fn rewrite_bytes(&self, rows: usize, coded: bool) -> u64 {
        // The allocator's own slack.
        const FIXED: u64 = 8 * 1024 * 1024;
        if rows == 0 {
            return 0;
        }
        let n = rows as u64;
        let d = self.dim as u64;
        let locked = std::mem::size_of::<parking_lot::Mutex<Node>>() as u64;
        let survivor = std::mem::size_of::<(u64, usize, u32, u64)>() as u64;
        let workers = open_workers();
        let mul = |a: u64, b: u64| a.saturating_mul(b);

        let tables = hash_table_bytes(n, 8).saturating_add(hash_table_bytes(
            n,
            std::mem::size_of::<(u64, (usize, u32, u64))>(),
        ));
        let begin = tables
            .saturating_add(tables / 2)
            .saturating_add(mul(n, 3 * survivor));
        // Ids, versions, and the row each came from.
        let columns = mul(n, 24);
        let copy = columns.saturating_add(mul(n, 2 * survivor + 40));
        let build = columns.saturating_add(build_bytes(n, coded.then_some(self.dim)));
        let save = columns
            .saturating_add(mul(n, locked + 8))
            .saturating_add(SAVE_BUFFERS);
        let reopen = columns
            .saturating_add(segment_open_bytes(
                n,
                self.dim,
                self.tier,
                2 * GRAPH_READ_BLOCK as u64,
                workers,
            ))
            .saturating_add(entry_cache_bytes() as u64);
        // Past two flushes' worth of writes the WAL has been rewritten to what
        // the delta holds.
        let written = n.min(2 * Self::FLUSH as u64);
        let op = std::mem::size_of::<wal::DeltaWalOp>() as u64;
        let record = wal::insert_record_bytes(self.dim).map_or(u64::MAX, |r| r as u64);
        let finish = segment_kept_bytes(n, self.dim, self.tier).saturating_add(mul(
            written,
            op.saturating_add(mul(4, d)).saturating_add(mul(2, record)),
        ));

        begin
            .max(copy)
            .max(build)
            .max(save)
            .max(reopen)
            .max(finish)
            .saturating_add(mul(workers, POOL_THREAD))
            .saturating_add(FIXED)
    }

    /// Bytes of vectors the next consolidate reads at random, over and over:
    /// none when it compares codes of its rows.
    #[must_use]
    pub fn consolidate_read_bytes(&self) -> u64 {
        if self.consolidate_is_coded() {
            return 0;
        }
        (self.len() as u64).saturating_mul(4 * self.dim as u64)
    }

    /// Whether the rows of a consolidate can stay in the file cache while it
    /// runs; `true` until told otherwise. Without that room it holds codes of
    /// them instead, which its estimate then counts. Set before the estimate
    /// and the begin, under one lock.
    pub fn set_rows_stay_cached(&mut self, stay: bool) {
        self.rows_stay_cached = stay;
    }

    /// Whether the next consolidate compares codes of its rows: one that may
    /// build its graph from nothing, and one whose rows cannot stay cached.
    /// Only one sure to keep the base's edges, which compares few rows, reads
    /// them from their file.
    pub(super) fn consolidate_is_coded(&self) -> bool {
        if !self.rows_stay_cached || self.base.edges != self.graph_space {
            return true;
        }
        // The begin's route on counts no better than its own: an id in two
        // layers counts twice, as a new row and as a dead one of the base.
        let newer = (self.runs.iter().flat_map(|run| &run.ids))
            .chain(self.delta.keys())
            .chain(self.flushing.keys());
        let (mut new_rows, mut dead) = (0, 0);
        for id in newer {
            new_rows += 1;
            dead += usize::from(self.base.id_to_main_row.contains_key(id));
        }
        dead += (self.tombstones.keys())
            .filter(|id| self.base.id_to_main_row.contains_key(id))
            .count();
        let live = self.main_len().saturating_sub(dead);
        !patch_fold_route(new_rows, live, self.main_len())
    }

    /// Upper bound for the additional heap used by one maintenance job of
    /// `kind`, including its `begin` snapshot. Saturating arithmetic turns an
    /// unrepresentable shape into an unreservable `u64::MAX`, never a small
    /// estimate.
    #[must_use]
    pub fn maintenance_working_set_bytes(&self, kind: MaintenanceKind) -> u64 {
        const FIXED: u64 = 8 * 1024 * 1024;
        let unflushed = self.delta.len().saturating_add(self.flushing.len());

        match kind {
            // Counted whether or not a flush is in flight: the job holding
            // the reservation can be dropped on another thread with no lock
            // of this index, and the next begin then flushes its rows with
            // the delta. The estimate is taken before that begin, so it has to
            // cover them; while the flush really is in flight the begin
            // returns nothing and the credit goes back unused.
            MaintenanceKind::Flush if unflushed == 0 => 0,
            MaintenanceKind::Flush => self
                .flush_working_set_bytes(unflushed, unflushed, 0)
                .saturating_add(FIXED),
            MaintenanceKind::RunsMerge => self.rewrite_working_set_bytes(self.run_rows()),
            // Both prune tombstones at their finish, against a set of the
            // pending runs' ids built for it: ~32 bytes per id of hash table.
            MaintenanceKind::DeletePatch => {
                // The ids newer layers hold, in a table grown by doubling.
                let newer = hash_table_bytes(self.run_rows().saturating_add(unflushed) as u64, 8);
                self.rewrite_bytes(self.main_len(), false)
                    .saturating_add(newer.saturating_add(newer / 2))
                    .saturating_add(self.pending_prune_bytes())
            }
            // The fold shares the delta's rows, which the index counts while
            // it lives. It also keeps the set of their ids.
            MaintenanceKind::Consolidate => self
                .rewrite_bytes(
                    self.main_len()
                        .saturating_add(self.run_rows())
                        .saturating_add(unflushed),
                    self.consolidate_is_coded(),
                )
                .saturating_add(
                    (unflushed as u64).saturating_mul(std::mem::size_of::<SharedRow>() as u64),
                )
                .saturating_add(hash_table_bytes(unflushed as u64, 8))
                .saturating_add(self.pending_prune_bytes()),
            MaintenanceKind::Ivf => {
                let rows = self.main_len();
                if rows == 0 {
                    return 0;
                }
                let cells = IvfRouter::cells_for(rows).min(rows) as u64;
                // One accumulator per part, their sum, the centroids and two
                // copies of them in the sidecar; per row, its cell in each of
                // those and the member lists made at the install.
                let tables = KMEANS_PARTS as u64 + 4;
                let table = cells.saturating_mul(self.dim as u64 + 1).saturating_mul(4);
                FIXED
                    .saturating_add(table.saturating_mul(tables))
                    .saturating_add((rows as u64).saturating_mul(32))
            }
        }
    }
    /// Heap of the vectors not flushed yet and not being flushed.
    #[must_use]
    pub fn delta_vector_bytes(&self) -> u64 {
        (self.delta.len() as u64).saturating_mul(self.dim as u64 * 4)
    }

    /// Whether a flush, a merge, a patch or a fold of this index is running.
    #[must_use]
    pub fn job_in_flight(&self) -> bool {
        self.flush_in_flight()
            || self
                .heavy_slot
                .as_ref()
                .is_some_and(|(_, lease)| lease.strong_count() > 0)
    }

    /// Upper bound on the heap one flush of at most `limit` rows
    /// ([`Self::flush_begin_at_most`]) adds, from what it allocates and how
    /// long each lives, the delta holding at most `written` rows at its
    /// finish and at most `past` tombstones and payload references written
    /// after this estimate. `limit` bounds the rows the begin takes, the
    /// rows a dropped job gives back included; the delta's rows themselves
    /// are already resident and are not counted again.
    ///
    /// The largest of four phases:
    /// - the build: the job's references to its rows, ids and versions (and,
    ///   when the begin takes part of the delta, the list of their ids, the
    ///   staging tables, grown by doubling, and the records of the WAL it
    ///   leaves, held through every phase), with the graph, the pass
    ///   order, connectivity repair, and per worker two visited sets with
    ///   their dirty lists and a candidate list (a walk can expand every
    ///   row);
    /// - the save: the same references, the built graph, the writers' buffers
    ///   and the version column's bytes;
    /// - the reopen, the built graph gone: the graph file read by blocks, the
    ///   ids, the graph, the id map, the versions read and kept, the live-id
    ///   set, the entry-slot cache, the read chunk, and the tier's codes and
    ///   their scratch (int8: codes; `TurboQuant`: encode chunk, per-row
    ///   outputs and per-worker vectors, codes and scales three times while
    ///   the tier cache is written; the 1-bit opt-ins' sample and f32 copy);
    /// - the finish, the run kept (its ids, graph, codes, id map and
    ///   versions): the WAL rewritten from the delta left and
    ///   the tombstones (an op each, through a buffer), the payload
    ///   references' table rebuilt, the ids kept on a failed mark.
    ///
    /// And, through all of them, the build pool's threads' own state.
    /// Workers are the larger of the cores and the global pool, which
    /// encodes. Saturating: an unrepresentable shape is an unreservable
    /// `u64::MAX`.
    #[must_use]
    pub fn flush_working_set_bytes(&self, limit: usize, written: usize, past: usize) -> u64 {
        let total = self.delta.len().saturating_add(self.flushing.len());
        self.flush_bytes(total, limit, written, past)
    }

    /// [`flush_working_set_bytes`](Self::flush_working_set_bytes) of `rows`
    /// rows, be they in the delta yet or not.
    #[must_use]
    pub fn flush_working_set_bytes_of(&self, rows: usize) -> u64 {
        self.flush_bytes(rows, rows, rows, 0)
    }

    fn flush_bytes(&self, total: usize, limit: usize, written: usize, past: usize) -> u64 {
        let n = total.min(limit) as u64;
        if n == 0 {
            return 0;
        }
        let locked = std::mem::size_of::<parking_lot::Mutex<Node>>() as u64;
        let workers = open_workers();
        let table = hash_table_bytes;
        let mul = |a: u64, b: u64| a.saturating_mul(b);

        let mut held = mul(n, 16 + 16);
        if total > limit || self.fold_covered.is_some() {
            let tables =
                table(n, std::mem::size_of::<(u64, Vec<f32>)>()).saturating_add(table(n, 16));
            held = held
                .saturating_add(mul(n, 8))
                .saturating_add(tables.saturating_add(tables / 2));
        }
        let op = std::mem::size_of::<wal::DeltaWalOp>() as u64;
        let dead = self.tombstones.len().saturating_add(past) as u64;
        if total.max(written) > limit || self.fold_covered.is_some() {
            held = held.saturating_add(mul((total.max(written) as u64).saturating_add(dead), op));
        }

        let build = build_bytes(n, Some(self.dim));

        // The reopen, the built graph gone: a segment's open, and the live-id
        // set and the entry-slot cache an index's open adds.
        let reopen =
            segment_open_bytes(n, self.dim, self.tier, 2 * GRAPH_READ_BLOCK as u64, workers)
                .saturating_add(table(n, 8))
                .saturating_add(entry_cache_bytes() as u64);

        let left = (total.saturating_sub(n as usize)).max(written) as u64;
        // The WAL's records: an op each, sharing its vector with the delta,
        // the buffer they are written through, and one being encoded.
        let record = wal::insert_record_bytes(self.dim).map_or(u64::MAX, |r| r as u64);
        let finish = mul(left, op)
            .saturating_add(mul(dead, op))
            .saturating_add(wal::WAL_WRITE_BUFFER as u64)
            .saturating_add(record.saturating_mul(2))
            .saturating_add((self.payload_refs.heap_bytes() as u64).max(table(
                self.payload_refs.len().saturating_add(past) as u64,
                std::mem::size_of::<(u64, PayloadRef)>(),
            )))
            .saturating_add(mul(n, 8));
        // The graph file's and the rows file's writers, and the version
        // column's bytes.
        let save = mul(n, locked)
            .saturating_add(SAVE_BUFFERS)
            .saturating_add(mul(n, 8));

        // What the run keeps past its reopen.
        let kept = segment_kept_bytes(n, self.dim, self.tier);
        let pool = mul(workers, POOL_THREAD);

        held.saturating_add(build.max(save).max(reopen))
            .max(kept.saturating_add(finish))
            .saturating_add(pool)
    }

    /// Open an index previously written by [`VamanaIndex::save`]. The graph is
    /// loaded into RAM; `vectors.bin` is streamed once to build the int8
    /// tier-1 quantisation, then left on disk.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the files are missing, truncated, or carry a
    /// bad magic/version.
    ///
    /// # Panics
    ///
    /// Panics if the two files disagree on `n` or `dim`.
    #[allow(clippy::cast_possible_truncation)] // row < n, and n was read as a u32
    pub fn open(dir: &Path) -> io::Result<Self> {
        Self::open_with_tier(dir, read_tier(dir)?)
    }

    /// Like [`open`](Self::open) but with an explicit tier-1 quantisation:
    /// `QuantKind::Int8` (default) or `QuantKind::Pq { m, k }`. The tier is
    /// rebuilt from `vectors.bin` at open and is deterministic, so no codebook
    /// is persisted on disk.
    ///
    /// # Errors
    ///
    /// I/O errors as [`open`](Self::open); rejects `F32` and `Binary` (the
    /// disk-graph walk needs an int8 or PQ proxy).
    ///
    /// # Panics
    ///
    /// Panics if the two files disagree on `n` or `dim`.
    #[allow(clippy::cast_possible_truncation)] // row < n, and n was read as a u32
    pub fn open_with_tier(dir: &Path, tier: QuantKind) -> io::Result<Self> {
        Self::open_with_tier_mmap(dir, tier, false)
    }

    /// Like [`open_with_tier`](Self::open_with_tier) but with an opt-in
    /// memory-mapped `TurboQuant` tier. With `mmap_tier == true` the tier
    /// codes are persisted to `tier.cache.bin` after build and the in-RAM
    /// `Vec<u8>` is replaced by a memory-mapped view of that file: the OS
    /// page cache decides which pages stay resident, freeing anonymous
    /// memory under pressure. `int8` and `pq` tiers are unaffected by
    /// this flag for now; the experiment runs on `TurboQuant` only.
    ///
    /// # Errors
    ///
    /// As [`open_with_tier`](Self::open_with_tier), plus any I/O error from
    /// the optional `tier.cache.bin` write/mmap.
    ///
    /// # Panics
    ///
    /// Panics if the two files disagree on `n` or `dim`.
    pub fn open_with_tier_mmap(dir: &Path, tier: QuantKind, mmap_tier: bool) -> io::Result<Self> {
        Self::open_with_tier_full(dir, tier, mmap_tier, false)
    }

    /// Like [`open_with_tier_mmap`](Self::open_with_tier_mmap) plus an
    /// opt-in `mmap_graph` flag: open `graph.vmn` as a `MappedFile` and
    /// reinterpret the Node region as `&[Node]` (Node is `#[repr(C)] + Pod`,
    /// file layout = in-memory layout). The OS page cache can then reclaim
    /// graph pages under memory pressure - the same property as
    /// `mmap_tier`, extended to the larger graph buffer (~260 MB at 1M
    /// dim=1024 vs ~26 MB tier).
    ///
    /// Combined with `mmap_tier`, the whole index becomes paginable under
    /// pressure with zero penalty in steady state.
    ///
    /// # Errors
    ///
    /// As [`open_with_tier`](Self::open_with_tier), plus I/O errors from
    /// any of the optional mmap paths.
    ///
    /// # Panics
    ///
    /// Panics if the two files disagree on `n` or `dim`.
    #[allow(clippy::cast_possible_truncation)] // row < n, and n was read as a u32
    pub fn open_with_tier_full(
        dir: &Path,
        tier: QuantKind,
        mmap_tier: bool,
        mmap_graph: bool,
    ) -> io::Result<Self> {
        Self::open_with_tier_full_mode(dir, tier, mmap_tier, mmap_graph, false, Space::Cosine)
    }

    /// Open a disk index without creating or refreshing persistent tier
    /// caches. Intended for a serve replica: a cache miss is rebuilt in RAM.
    pub fn open_with_tier_full_read_only(
        dir: &Path,
        tier: QuantKind,
        mmap_tier: bool,
        mmap_graph: bool,
    ) -> io::Result<Self> {
        Self::open_with_tier_full_mode(dir, tier, mmap_tier, mmap_graph, true, Space::Cosine)
    }

    /// A writable open under `placement`: what every rebuild and reopen of
    /// an index uses, so the index keeps its placement through them.
    pub(crate) fn open_placed(
        dir: &Path,
        tier: QuantKind,
        placement: Placement,
        space: Space,
    ) -> io::Result<Self> {
        Self::open_with_tier_full_mode(
            dir,
            tier,
            placement.mmap_tier,
            placement.mmap_graph,
            false,
            space,
        )
    }

    /// Open the index at `dir` under `contract`: its codes are built in the
    /// contract's space, and its builds and searches take the contract's
    /// parameters. `read_only` opens as
    /// [`open_with_tier_full_read_only`](Self::open_with_tier_full_read_only)
    /// does.
    ///
    /// # Errors
    ///
    /// As [`open_with_tier_full`](Self::open_with_tier_full), and as
    /// [`apply_contract`](Self::apply_contract) when `contract` does not
    /// describe the index.
    pub fn open_with_contract(
        dir: &Path,
        contract: &IndexContract,
        placement: Placement,
        read_only: bool,
    ) -> io::Result<Self> {
        let mut idx = Self::open_with_tier_full_mode(
            dir,
            contract.code,
            placement.mmap_tier,
            placement.mmap_graph,
            read_only,
            contract.graph.space,
        )?;
        idx.apply_contract(contract)?;
        Ok(idx)
    }

    /// How many of this index's segments, asked to map their `TurboQuant`
    /// codes, hold them on the heap and have not been reported yet. Each is
    /// counted once: the caller that takes it says so.
    #[must_use]
    pub fn take_code_fallbacks(&self) -> usize {
        std::iter::once(&self.base)
            .chain(self.runs.iter())
            .filter(|seg| {
                seg.codes_fallback
                    .swap(false, std::sync::atomic::Ordering::Relaxed)
            })
            .count()
    }

    /// Where this index keeps its graph and codes: see [`Placement`].
    #[must_use]
    pub fn placement(&self) -> Placement {
        self.placement
    }

    #[allow(clippy::cast_possible_truncation)] // row < n, and n was read as a u32
    fn open_with_tier_full_mode(
        dir: &Path,
        tier: QuantKind,
        mmap_tier: bool,
        mmap_graph: bool,
        read_only: bool,
        graph_space: Space,
    ) -> io::Result<Self> {
        let opened_from_slot = current_slot(dir)?.is_some();
        // A `CURRENT` renamed by a process that died before certifying it may
        // still be lost to a power cut, and the base it would bring back needs
        // the WAL records and the runs this open is about to repair, retire,
        // compact or outlive. The directory is made durable before any of that;
        // an open that cannot is refused. A read-only open changes nothing and
        // certifies nothing.
        if !read_only {
            fsx::sync_dir(dir)?;
        }
        let (base, dim, l_search) =
            open_segment(dir, tier, mmap_tier, mmap_graph, !read_only, graph_space)?;

        // Reopen the durable runs. A run directory with a `run.ok` marker was
        // fully written and fsynced before the WAL was compacted past it: it
        // reopens as a run. One without the marker predates its own
        // `flush_finish` (or predates markers entirely) - the WAL still
        // covers its rows, so it is deleted and its contents come back
        // through the replay below. Deleting EVERY run and replaying
        // everything-since-the-last-fold into the delta would cost far more:
        // measured on the demo, a restart puts 218k rows (900 MB) back into
        // RAM as a flat-scanned delta.
        let floor = read_fold_floor(&base_dir(dir)?)?;
        let mut run_seqs = reopen_runs(dir, read_only, floor)?;
        run_seqs.sort_unstable();
        let mut runs: Vec<Segment> = Vec::with_capacity(run_seqs.len());
        for &seq in &run_seqs {
            let (seg, rdim, _) = open_segment(
                &dir.join(format!("run-{seq}")),
                tier,
                mmap_tier,
                mmap_graph,
                !read_only,
                graph_space,
            )?;
            if rdim != dim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("run-{seq} dim {rdim} != base dim {dim}"),
                ));
            }
            runs.push(seg);
        }
        // Never under the floor: a run numbered below it would be taken for
        // one the fold absorbed.
        let run_seq_next = run_seqs.last().map_or(0, |&s| s + 1).max(floor);
        // Live ids = the union across base and runs (a run row can shadow a
        // base row; it is still one live id).
        let mut live_ids: AHashSet<u64> = base.id_to_main_row.keys().copied().collect();
        for run in &runs {
            live_ids.extend(run.id_to_main_row.keys().copied());
        }
        let live_count = live_ids.len();
        drop(live_ids);

        // Replay the delta WAL: streaming inserts/deletes since the last
        // consolidation that have not yet been folded into the graph.
        let log_path = dir.join(DELTA_LOG_FILE);
        // Only an absent WAL is an empty one, and only where an index may
        // have none (a base saved without ever being opened for writing). A
        // WAL that exists and cannot be read holds rows nobody else has.
        //
        // Read through the handle that will append, so the bytes judged here
        // and the file cut below are the same file.
        let mut delta_log = if read_only {
            std::fs::OpenOptions::new().read(true).open(&log_path)?
        } else {
            std::fs::OpenOptions::new()
                .read(true)
                .create(true)
                .append(true)
                .open(&log_path)?
        };
        let mut wal = Vec::new();
        io::Read::read_to_end(&mut delta_log, &mut wal)?;
        let (wal_format, wal_ops, wal_end) = decode_wal(&wal, dim)?;
        let wal_records = wal_ops.len();
        // An incomplete final record is cut before this index may append:
        // a record written after it would be read as its missing bytes, and
        // the next recovery would fail. The cut is synced first, so no append
        // can reach the disk ahead of it. A read-only open reads the complete
        // records and leaves the file alone.
        if !read_only && wal_end < wal.len() {
            crate::fp!(
                crate::failpoint::WriteFailpoint::DeltaWalRepair,
                Err(io::Error::other("failpoint: delta WAL tail cut refused"))
            );
            delta_log.set_len(wal_end as u64)?;
            Self::wal_barrier(
                &delta_log,
                crate::failpoint::WriteFailpoint::DeltaWalRepairSync,
            )?;
        }
        #[cfg(any(test, feature = "failpoints"))]
        crate::failpoint::checkpoint(crate::failpoint::AtCheckpoint {
            point: crate::failpoint::ReopenCheckpoint::WalDecoded,
            dir: dir.to_path_buf(),
            read_only,
            wal_bytes: wal.len(),
            wal_ops: wal_records,
        });

        let mut index = Self {
            dim,
            l_search,
            space: graph_space,
            graph_space,
            rows_stay_cached: true,
            l_build: DEFAULT_L_BUILD,
            rerank: DEFAULT_RERANK,
            cache_mib: None,
            cache_budget: Arc::clone(crate::query_cache::process_query_cache()),
            base,
            entry_cache: new_entry_cache(),
            base_epoch: 0,
            runs,
            run_dirs: run_seqs,
            tier,
            placement: Placement {
                mmap_tier,
                mmap_graph,
            },
            run_seq: run_seq_next,
            last_vacuum_seq: u64::MAX,
            unmarked_runs: Vec::new(),
            dir: dir.to_path_buf(),
            delta: SizedTable::new(),
            delta_ver: SizedTable::new(),
            payload_refs: SizedTable::new(),
            flushing: SizedTable::new(),
            flushing_ver: SizedTable::new(),
            wal_epoch: 0,
            auto_flush: true,
            flush_fault: None,
            tombstones: SizedTable::new(),
            live_count,
            delta_log,
            wal_records,
            wal_len: wal_end as u64,
            wal_unrolled: false,
            wal_rename_pending: std::sync::atomic::AtomicBool::new(false),
            write_stamp: next_write_stamp(),
            wal_format,
            opened_from_slot,
            tq1: Box::default(),
            ivf: None,
            ivf_verdict: ivf::IvfSidecarVerdict::Absent,
            dir_handle: File::open(dir)?,
            flush_slot: None,
            heavy_slot: None,
            fold_covered: None,
            row_jobs: Vec::new(),
            shed: 0,
            retiring: Vec::new(),
            base_uncertified: false,
            attr: None,
        };
        index.replay_wal_ops(wal_ops);
        #[cfg(any(test, feature = "failpoints"))]
        crate::failpoint::checkpoint(crate::failpoint::AtCheckpoint {
            point: crate::failpoint::ReopenCheckpoint::WalReplayed,
            dir: dir.to_path_buf(),
            read_only,
            wal_bytes: wal.len(),
            wal_ops: wal_records,
        });
        index.load_attr();
        index.load_ivf(); // rebuilds the zone-map if attr is present
        Ok(index)
    }

    /// Apply decoded WAL operations to the in-memory delta state.
    fn replay_wal_ops(&mut self, ops: Vec<DeltaWalOp>) {
        for op in ops {
            match op {
                DeltaWalOp::Insert {
                    id,
                    version,
                    payload_ref,
                    vector,
                } => {
                    self.apply_insert(id, version, payload_ref, vector);
                }
                DeltaWalOp::Delete { id, version } => {
                    self.apply_delete(id, version);
                }
            }
        }
    }

    /// The newest version this index knows for `id` across every in-RAM layer,
    /// as a raw counter. `0` for a row it has never seen, or one written
    /// before versions existed.
    fn known_version(&self, id: u64) -> u64 {
        let mut v = 0u64;
        if let Some(&d) = self.delta_ver.get(&id) {
            v = v.max(d);
        }
        if let Some(&d) = self.flushing_ver.get(&id) {
            v = v.max(d);
        }
        if let Some(&d) = self.tombstones.get(&id) {
            v = v.max(d);
        }
        // And the persisted layers. Same lookups `is_live` already does on
        // this path, so this costs one array index more, not another probe.
        for run in &self.runs {
            if let Some(&row) = run.id_to_main_row.get(&id) {
                v = v.max(run.versions[row as usize]);
            }
        }
        if let Some(&row) = self.base.id_to_main_row.get(&id) {
            v = v.max(self.base.versions[row as usize]);
        }
        v
    }

    /// Apply an insert to the in-RAM delta (no WAL write).
    ///
    /// A write OLDER than what this index already knows for the row is
    /// DROPPED. That is the whole invariant: a copy that only relocates a row
    /// carries the version it read, so it cannot land on top of a user write
    /// that replaced the row while it was in flight. Equal versions apply,
    /// which is what keeps legacy (version 0) stores on last-write-wins.
    fn apply_insert(
        &mut self,
        id: u64,
        version: VectorVersion,
        payload_ref: PayloadRef,
        vector: SharedRow,
    ) {
        if version.get() < self.known_version(id) {
            return;
        }
        let was_live = self.is_live(id);
        self.tombstones.remove(&id);
        let old = self.delta.insert(id, vector);
        self.shed(old);
        self.delta_ver.insert(id, version.get());
        // A DROPPED write must not leave its claim behind, which is why this
        // sits after the staleness guard and not beside the append.
        match payload_ref {
            PayloadRef::Unchanged => self.payload_refs.remove(&id),
            other => self.payload_refs.insert(id, other),
        };
        if !was_live {
            self.live_count += 1;
        }
    }

    /// Note rows taken out of the delta or the staging: the ones a job still
    /// shares stay in memory.
    fn shed(&mut self, rows: impl IntoIterator<Item = SharedRow>) {
        self.shed += rows
            .into_iter()
            .filter(|r| Arc::strong_count(r) > 1)
            .count();
    }

    /// Empty the delta, noting the rows a job still shares.
    fn clear_delta(&mut self) {
        let rows = std::mem::take(&mut self.delta);
        self.shed(rows.into_iter().map(|(_, row)| row));
        self.delta_ver.clear();
    }

    /// A job whose lease is `lease` begins to share rows of this index.
    fn share_rows(&mut self, lease: &Arc<JobLease>) {
        self.row_jobs.retain(|job| job.strong_count() > 0);
        if self.row_jobs.is_empty() {
            self.shed = 0;
        }
        self.row_jobs.push(Arc::downgrade(lease));
    }

    /// Rows no table holds any more and a job in flight may.
    fn shed_rows(&self) -> usize {
        if self.row_jobs.iter().any(|job| job.strong_count() > 0) {
            self.shed
        } else {
            0
        }
    }

    /// Apply a delete to the in-RAM state (no WAL write). Returns prior liveness.
    ///
    /// A delete older than the row's known version is dropped, same rule and
    /// same reason as an insert: it is the far side of a move whose row has
    /// already been written again.
    fn apply_delete(&mut self, id: u64, version: VectorVersion) -> bool {
        if version.get() < self.known_version(id) {
            return false;
        }
        let was_live = self.is_live(id);
        let old = self.delta.remove(&id);
        self.shed(old);
        self.delta_ver.remove(&id);
        self.payload_refs.remove(&id);
        // Drop from the flush staging too, so a deleted id in an in-flight flush
        // is not flat-scanned as live (the run copy is tombstone-masked).
        let old = self.flushing.remove(&id);
        self.shed(old);
        self.flushing_ver.remove(&id);
        self.tombstones.insert(id, version.get());
        if was_live {
            self.live_count -= 1;
        }
        was_live
    }

    /// Create an empty on-disk index: an empty graph plus an empty vectors
    /// file. Every insert lands in the delta until the first
    /// [`consolidate`](Self::consolidate) folds it into a real graph.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` if `dim` is outside
    /// `1..=`[`MAX_VECTOR_DIM`] or `l_search` is invalid; otherwise returns an
    /// I/O error if the directory or files cannot be written.
    pub fn create_empty(dir: &Path, dim: usize, l_search: usize) -> io::Result<Self> {
        Self::create_empty_with_tier(dir, dim, l_search, QuantKind::Int8)
    }

    /// Like [`create_empty`](Self::create_empty) but pins the RW tier-1 quantiser
    /// (persisted in `tier.kind`, so every later `open`/`consolidate` rebuilds it).
    /// `Int8` (default) or `TurboQuant { bits }` for sub-int8 RAM on live writes;
    /// `Pq` is rejected here (it needs a trained codebook, so it stays serve-only).
    ///
    /// # Errors
    ///
    /// `InvalidInput` if `dim` is outside `1..=`[`MAX_VECTOR_DIM`] or is not
    /// packable by `tier`; otherwise I/O errors writing the initial files.
    pub fn create_empty_with_tier(
        dir: &Path,
        dim: usize,
        l_search: usize,
        tier: QuantKind,
    ) -> io::Result<Self> {
        Self::create_empty_placed(dir, dim, l_search, tier, Placement::default())
    }

    /// [`create_empty_with_tier`](Self::create_empty_with_tier), the index
    /// kept under `placement` from its first segment on.
    ///
    /// # Errors
    ///
    /// As [`create_empty_with_tier`](Self::create_empty_with_tier).
    pub fn create_empty_placed(
        dir: &Path,
        dim: usize,
        l_search: usize,
        tier: QuantKind,
        placement: Placement,
    ) -> io::Result<Self> {
        Self::create_empty_in_space(dir, dim, l_search, tier, placement, Space::Cosine)
    }

    /// An empty index under `contract`, kept under `placement`: its code,
    /// its `L` and its space are the contract's, and so are the parameters
    /// its builds and searches take.
    ///
    /// # Errors
    ///
    /// As [`create_empty_placed`](Self::create_empty_placed), and
    /// `InvalidInput` when this build does not serve `contract`.
    pub fn create_empty_with_contract(
        dir: &Path,
        dim: usize,
        contract: &IndexContract,
        placement: Placement,
    ) -> io::Result<Self> {
        contract
            .supported()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let mut idx = Self::create_empty_in_space(
            dir,
            dim,
            contract.search.l as usize,
            contract.code,
            placement,
            contract.graph.space,
        )?;
        idx.apply_contract(contract)?;
        Ok(idx)
    }

    fn create_empty_in_space(
        dir: &Path,
        dim: usize,
        l_search: usize,
        tier: QuantKind,
        placement: Placement,
        space: Space,
    ) -> io::Result<Self> {
        check_l_search(l_search, false)?;
        if dim == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "dim must be positive",
            ));
        }
        if !matches!(tier, QuantKind::Int8 | QuantKind::TurboQuant { .. }) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "RW disk tier must be int8 or turboquant; pq/f32/binary are not \
                 incrementally rebuildable here",
            ));
        }
        // The tier has to be able to PACK this dimension. `QuantKind` already
        // answers that with a `Result` and a message naming the divisor, two
        // hundred lines away in the same crate - but nothing on this path asked
        // it, so an unpackable dim reached a deeper `assert_eq!` instead. Under
        // `panic = "abort"` that is the process, not an error.
        //
        // The RESP surface validates before it gets here, so this is not
        // reachable from a client. Benches, bulk loads and any embedded use of
        // the library are, and an assertion is not an answer for them either.
        tier.validate_dim(dim)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // A directory that already holds an index is not free space. Creating
        // over it would write an empty graph, vectors, CURRENT and WAL on top
        // of whatever is there, so any caller that "creates" when it cannot
        // tell whether the index exists (an embedder keyed on its own sidecar,
        // a retry after a partial open) would wipe live data.
        // The tier file and the CURRENT pointer are the first and last things
        // a create writes; either one present means an index, or the remains
        // of one, and only the caller can decide what to do with that.
        if dir.join(TIER_FILE).exists() || dir.join(CURRENT_FILE).exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "{} already holds an index: open it, or remove the directory to recreate",
                    dir.display()
                ),
            ));
        }
        // Every file made durable, then every directory holding one, up to
        // the one that holds this index's own name: the caller commits the
        // index to its catalogue next, and a catalogue naming an index a
        // crash could have left half-made is a store that does not open.
        fsx::create_dir_all(dir)?;
        write_tier(dir, tier)?;
        fsx::sync_file(&dir.join(TIER_FILE))?;
        // The base starts in the first generation slot; CURRENT points at it. A
        // consolidate later builds the other and flips the pointer atomically.
        //
        // Named through the type, not spelled out: the slot's directory name is
        // `Slot`'s to own, and a second copy of it here would be a fact stated
        // twice with nothing tying the two together. That is exactly how the
        // cleanup below came to look for `gg0` - it rebuilt the name by hand
        // from a `Display` that already carried the `g`.
        let g0 = dir.join(Slot::G0.dir_name());
        fsx::create_dir_all(&g0)?;
        write_graph_vmn(&g0.join(GRAPH_FILE), 0, dim, 0, MAX_R, l_search, &[], &[])?;
        fsx::sync_file(&g0.join(GRAPH_FILE))?;
        write_vectors_bin(
            &g0.join(VECTORS_FILE),
            &InMemoryVectorSource::new(Vec::new(), dim),
        )?;
        fsx::sync_file(&g0.join(VECTORS_FILE))?;
        fsx::sync_dir(&g0)?;
        set_current_slot(dir, Slot::G0)?;
        write_framed_wal(&dir.join(DELTA_LOG_FILE), &[])?;
        fsx::sync_file(&dir.join(DELTA_LOG_FILE))?;
        fsx::sync_dir(dir)?;
        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fsx::sync_dir(parent)?;
        }
        Self::open_placed(dir, read_tier(dir)?, placement, space)
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The search list length this index walks with (`L`); what
    /// `SKEG.VINDEX.INFO` reports as `l`.
    #[must_use]
    pub fn l_search(&self) -> usize {
        self.l_search
    }

    /// Walk every query from the medoid alone, not from where earlier ones
    /// landed, so a search depends on nothing but the index.
    #[cfg(test)]
    pub(crate) fn forget_entries(&mut self) {
        self.entry_cache = None;
    }

    /// The configuration every graph build of this index runs with.
    pub(crate) fn build_config(&self) -> VamanaConfig {
        disk_build_config(self.l_search, self.graph_space, self.l_build)
    }

    /// Takes the scoring space, the `L`, the build width and the rerank
    /// budget of `contract`, which must describe this index's files: its
    /// graph's space and its code, in a combination this build serves. The
    /// parameters are not persisted here; whoever opens the index applies its
    /// contract again. The `L` in the graph header is the one its last build
    /// ran with, and gives way to the contract's.
    ///
    /// # Errors
    ///
    /// `InvalidInput`, naming the field, if `contract` does not describe
    /// this index or is not served.
    pub fn apply_contract(&mut self, contract: &IndexContract) -> io::Result<()> {
        let refuse = |why: String| Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        contract
            .supported()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        if contract.graph.space != self.graph_space {
            return refuse(format!(
                "the contract names graph space {:?}, the index's graph is in {:?}",
                contract.graph.space, self.graph_space
            ));
        }
        if contract.code != self.tier {
            return refuse(format!(
                "the contract names code {:?}, the index is {:?}",
                contract.code, self.tier
            ));
        }
        self.space = contract.space;
        self.l_search = contract.search.l as usize;
        self.l_build = contract.graph.l_build as usize;
        self.rerank = contract.rerank;
        if self.cache_mib != contract.cache_mib {
            self.cache_mib = contract.cache_mib;
            let process = crate::query_cache::process_query_cache();
            self.cache_budget = match self.cache_mib {
                Some(mib) => QueryCacheGovernor::index_part(process, mib),
                None => Arc::clone(process),
            };
            let (dim, budget) = (self.dim, &self.cache_budget);
            for seg in std::iter::once(&mut self.base).chain(self.runs.iter_mut()) {
                // The old table goes first, so its bytes can pay for the new.
                seg.row_cache = None;
                seg.row_cache = new_row_cache(dim, seg.ids.len(), budget);
            }
        }
        Ok(())
    }

    /// Give a segment about to be served its cache: from the part this index
    /// has, or from the process budget if that had no room when the segment
    /// was opened. The segments it replaces give theirs back first.
    fn take_into_cache(&self, seg: &mut Segment) {
        if self.cache_mib.is_some() || seg.row_cache.is_none() {
            seg.row_cache = None;
            seg.row_cache = new_row_cache(self.dim, seg.ids.len(), &self.cache_budget);
        }
    }

    /// The list length a search walks the base segment with: the request's
    /// `l_search`, or this index's own `L` when the request passes `0`.
    #[must_use]
    pub fn effective_l_search(&self, l_search: usize) -> usize {
        if l_search == 0 {
            self.l_search
        } else {
            l_search
        }
    }

    /// The graph's maximum out-degree (`R`), a build-time constant of this
    /// format; what `SKEG.VINDEX.INFO` reports as `r`.
    #[must_use]
    pub fn max_degree(&self) -> usize {
        MAX_R
    }

    /// Number of live vectors (main + delta, minus tombstones).
    #[must_use]
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// True if the index holds no live vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Number of vectors in the in-RAM delta buffer (consolidation trigger).
    #[must_use]
    pub fn delta_len(&self) -> usize {
        self.delta.len()
    }

    /// The base's, each run's and the delta's rows as `(id, version)`, for
    /// tests that check which copies a sequence of jobs left. Not built
    /// outside tests and the failpoints feature.
    #[cfg(any(test, feature = "failpoints"))]
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn layers_for_tests(&self) -> (Vec<(u64, u64)>, Vec<Vec<(u64, u64)>>, Vec<(u64, u64)>) {
        let rows = |s: &Segment| {
            s.ids
                .iter()
                .copied()
                .zip(s.versions.iter().copied())
                .collect::<Vec<_>>()
        };
        let delta = self
            .delta
            .keys()
            .map(|&id| (id, self.delta_ver.get(&id).copied().unwrap_or(0)))
            .collect();
        (
            rows(&self.base),
            self.runs.iter().map(rows).collect(),
            delta,
        )
    }

    /// Number of mutation records in the recoverable delta WAL.
    ///
    /// Unlike [`Self::delta_len`], this grows when the same bounded set of ids
    /// is overwritten repeatedly. Server maintenance uses it to prevent an
    /// update-heavy workload from growing the WAL without bound.
    #[must_use]
    pub fn wal_records(&self) -> usize {
        self.wal_records
    }

    /// An insert of `id` after a background fold's begin: the fold's copy is
    /// no longer the row's latest, so the id is no longer covered by it.
    fn uncover(&mut self, id: u64) {
        if let Some((_, covered)) = &mut self.fold_covered {
            covered.remove(&id);
        }
    }

    /// When this object last changed logically; see the field. Equal across
    /// two readings = no insert or delete in between, on the same object.
    #[must_use]
    pub fn write_stamp(&self) -> u64 {
        self.write_stamp
    }

    /// Whether the delta log records row versions. A log in a format older
    /// than V3 does not: a write logged in it replays at version 0, below
    /// the version it replaced.
    #[must_use]
    pub fn records_versions(&self) -> bool {
        self.wal_format == DeltaWalFormat::V3Versioned
    }

    /// Whether `CURRENT` named a generation slot when this index opened (the
    /// layout 0.8 builds write), rather than a flat base.
    #[must_use]
    pub fn opened_from_slot(&self) -> bool {
        self.opened_from_slot
    }

    /// Number of vectors in the consolidated main graph.
    #[must_use]
    pub fn main_len(&self) -> usize {
        self.base.main_n as usize
    }

    /// Number of flushed LSM runs currently searched alongside the base.
    /// Each run adds a (shallow) graph walk per query, so a growing count is
    /// the signal that a consolidate is due.
    #[must_use]
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Total rows across all flushed runs. With the off-thread flush the delta
    /// stays small (flushed at `FLUSH`), so this - not `delta_len` - is what a
    /// server watches to decide when a full consolidate (fold runs into base +
    /// truncate the WAL) is due.
    #[must_use]
    pub fn run_rows(&self) -> usize {
        self.runs.iter().map(|r| r.main_n as usize).sum()
    }

    /// Live tombstones (deleted ids not yet reclaimed). A cheap gate for the
    /// delete-patch trigger: `tombstone_count() / main_len()` approximates the
    /// dead fraction of the base without the O(base) scan `delete_patch_begin`
    /// does. Over-counts slightly (it also covers tombstoned run/delta ids), so
    /// it is a trigger heuristic, not an exact base-dead count.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.len()
    }

    /// Base rows that are dead: tombstoned, or rewritten by a newer copy in a
    /// run, the delta or flush staging - the rule `delete_patch_begin` reclaims
    /// by - each counted once. What the maintenance ladder reads as the dead
    /// part of the base. Allocates nothing: a row is counted in the first
    /// layer that names it (tombstones, the runs in order, the delta, flush
    /// staging) and skipped in the later ones. O(entries x layers) lookups in
    /// maps the index already holds; no scan of the base.
    #[must_use]
    pub fn base_dead_count(&self) -> usize {
        let in_base = |id: &u64| self.base.id_to_main_row.contains_key(id);
        let tombstoned = |id: &u64| self.tombstones.contains_key(id);
        let in_runs = |id: &u64, before: usize| {
            self.runs[..before]
                .iter()
                .any(|r| r.id_to_main_row.contains_key(id))
        };
        let mut dead = self.tombstones.keys().filter(|id| in_base(id)).count();
        for (k, run) in self.runs.iter().enumerate() {
            dead += run
                .ids
                .iter()
                .filter(|id| in_base(id) && !tombstoned(id) && !in_runs(id, k))
                .count();
        }
        let earlier = |id: &u64| tombstoned(id) || in_runs(id, self.runs.len());
        dead += self
            .delta
            .keys()
            .filter(|id| in_base(id) && !earlier(id))
            .count();
        dead += self
            .flushing
            .keys()
            .filter(|id| in_base(id) && !earlier(id) && !self.delta.contains_key(id))
            .count();
        dead
    }

    /// Graph entry point (the approximate medoid). Used by an external walk
    /// that drives the graph with its own proxy distance (the PQ-tier gate).
    #[must_use]
    pub fn medoid(&self) -> VecId {
        self.base.medoid
    }

    /// Out-edges of node `id`. Used by an external walk that drives the graph
    /// with its own proxy distance (the PQ-tier gate).
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn neighbors(&self, id: VecId) -> &[VecId] {
        self.base.nodes.neighbors(id as usize)
    }

    /// Bytes held in RAM: graph + ids + int8 tier + the (small) f32 delta.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        // BOTH buffers. `flush_begin` does `flushing = take(&mut delta)`, so
        // counting only `delta` makes this number DROP at the exact moment the
        // process is holding the most: the staging copy is still resident, is
        // still searched, and is not freed until `flush_finish`. An operator
        // watching for a memory problem saw it go down when it went up, and a
        // budget derived from it would admit against memory already committed.
        //
        // O(1), not a walk of the delta: every row in either buffer is
        // exactly `dim` floats (`insert` refuses any other length), so the
        // sum over the rows is the row count times one row's size. This is
        // read at every release of the server's write lock on the index,
        // where walking a delta at the flush threshold would cost about
        // 10 us per insert and grow with the delta.
        //
        // Heap only, by capacity: a mapped graph or tier is not this
        // process's heap, and a table holds its buckets whatever its length.
        // Every term is O(1) per structure, O(segments) in all.
        let seg_bytes = |s: &Segment| {
            s.nodes.heap_mapped_bytes().0 as usize + s.quant.heap_mapped_bytes().0 as usize
        };
        seg_bytes(&self.base)
            + self.runs.iter().map(seg_bytes).sum::<usize>()
            + self.mutable_heap()
            + self.maps_heap()
            + self.ivf.as_ref().map_or(0, |r| r.heap_bytes())
            + self
                .entry_cache
                .as_ref()
                .map_or(0, |_| EntrySlotCache::BYTES)
            + self.own_heap()
    }

    /// What the index's own fields hold beside its rows and segments: the
    /// slots of its run list and their directory numbers, its directory's
    /// path, and the ids a fold in flight covers.
    fn own_heap(&self) -> usize {
        self.runs.capacity() * std::mem::size_of::<Segment>()
            + self.run_dirs.capacity() * std::mem::size_of::<u64>()
            + self.dir.capacity()
            + self.fold_covered.as_ref().map_or(0, |(_, ids)| {
                sized_table::table_bytes(
                    sized_table::buckets_for(ids.capacity()),
                    std::mem::size_of::<u64>(),
                )
            })
    }

    /// The mutable rows' heap: the delta's and the staging's vectors, the
    /// ones a job keeps after they left either, and the tables, versions and
    /// payload references at the buckets each holds, deleted slots included.
    fn mutable_heap(&self) -> usize {
        let row = self.dim * std::mem::size_of::<f32>() + SHARED_ROW_BYTES;
        let vectors = (self.delta.len() + self.flushing.len() + self.shed_rows()) * row;
        vectors
            + self.delta.heap_bytes()
            + self.flushing.heap_bytes()
            + self.delta_ver.heap_bytes()
            + self.flushing_ver.heap_bytes()
            + self.payload_refs.heap_bytes()
    }

    /// The per-row columns and maps beside the rows: tombstones, the pending
    /// retirements, the attribute column, and every segment's ids, versions
    /// and id map, at their capacity.
    fn maps_heap(&self) -> usize {
        let segments: usize = std::iter::once(&self.base)
            .chain(self.runs.iter())
            .map(|s| {
                // Built whole and never removed from: its capacity gives its
                // buckets exactly.
                (s.ids.capacity() + s.versions.capacity()) * std::mem::size_of::<u64>()
                    + sized_table::table_bytes(
                        sized_table::buckets_for(s.id_to_main_row.capacity()),
                        std::mem::size_of::<(u64, VecId)>(),
                    )
            })
            .sum();
        segments
            + self.tombstones.heap_bytes()
            + self.retiring_heap_bytes()
            + self.attr.as_ref().map_or(0, |a| a.capacity() * 8)
    }

    /// Each per-row and per-segment structure: its name, length and
    /// capacity (for the caches, their heap twice). For a measurement that
    /// sets what a structure holds against the credit covering it; it only
    /// reads.
    #[doc(hidden)]
    pub fn census(&self) -> Vec<(&'static str, usize, usize)> {
        let mut v = vec![
            (
                "payload_refs",
                self.payload_refs.len(),
                self.payload_refs.capacity(),
            ),
            ("delta", self.delta.len(), self.delta.capacity()),
            ("delta_ver", self.delta_ver.len(), self.delta_ver.capacity()),
            ("flushing", self.flushing.len(), self.flushing.capacity()),
            (
                "flushing_ver",
                self.flushing_ver.len(),
                self.flushing_ver.capacity(),
            ),
            (
                "tombstones",
                self.tombstones.len(),
                self.tombstones.capacity(),
            ),
            ("runs", self.runs.len(), self.runs.capacity()),
        ];
        let (mut ids, mut versions, mut map, mut row_cache) = ((0, 0), (0, 0), (0, 0), 0);
        let entry_cache = self.entry_cache.as_ref().map_or(0, |c| {
            c.lock().expect("entry cache poisoned").heap_bytes() as usize
        });
        for seg in std::iter::once(&self.base).chain(self.runs.iter()) {
            ids = (ids.0 + seg.ids.len(), ids.1 + seg.ids.capacity());
            versions = (
                versions.0 + seg.versions.len(),
                versions.1 + seg.versions.capacity(),
            );
            map = (
                map.0 + seg.id_to_main_row.len(),
                map.1 + seg.id_to_main_row.capacity(),
            );
            if let Some(c) = &seg.row_cache {
                row_cache += c.lock().expect("row cache poisoned").heap_bytes() as usize;
            }
        }
        v.extend([
            ("segment_ids", ids.0, ids.1),
            ("segment_versions", versions.0, versions.1),
            ("segment_id_to_main_row", map.0, map.1),
            ("row_cache_heap", row_cache, row_cache),
            ("entry_cache_heap", entry_cache, entry_cache),
        ]);
        v
    }

    /// [`resident_bytes`](Self::resident_bytes), truthfully split by where
    /// each byte lives instead of folded into one number. The graph and the
    /// quantised tier are heap by default and mapped only under
    /// `--graph-mmap`/`--tier-mmap`; this reports whichever backing each
    /// segment actually has, not the backing this index started with.
    ///
    /// Also corrects an omission `resident_bytes` had: `versions` is counted
    /// here and was not there.
    #[must_use]
    pub fn memory_breakdown(&self) -> IndexMemory {
        let mut mem = IndexMemory {
            mutable_heap: self.mutable_heap() as u64,
            // The router owns its member lists, so it is counted once here
            // whoever else holds a reference to them. The attribute column is
            // a per-row column like the id and version ones, and is counted
            // with those, as `resident_bytes` counts them.
            router_heap: self.ivf.as_ref().map_or(0, |r| r.heap_bytes()) as u64,
            ids_versions_maps_heap: self.maps_heap() as u64,
            ..IndexMemory::default()
        };
        for seg in std::iter::once(&self.base).chain(self.runs.iter()) {
            let (g_heap, g_mapped) = seg.nodes.heap_mapped_bytes();
            let (q_heap, q_mapped) = seg.quant.heap_mapped_bytes();
            mem.graph_heap += g_heap;
            mem.graph_mapped += g_mapped;
            mem.quant_heap += q_heap;
            mem.quant_mapped += q_mapped;
            let (c_heap, c_mapped) = seg.quant.code_bytes();
            mem.codes_heap += c_heap;
            mem.codes_mapped += c_mapped;
            if let Some(cache) = &seg.row_cache {
                mem.query_cache_heap += cache.lock().expect("row cache poisoned").heap_bytes();
            }
        }
        if let Some(cache) = &self.entry_cache {
            mem.query_cache_heap += cache.lock().expect("entry cache poisoned").heap_bytes();
        }
        mem
    }

    /// The temporary set a pruning builds from the pending runs' ids.
    fn pending_prune_bytes(&self) -> u64 {
        const PER_ID: u64 = 32;
        let ids: usize = self
            .retiring
            .iter()
            .map(|(_, ids)| ids.as_ref().map_or(0, Vec::len))
            .sum();
        (ids as u64).saturating_mul(PER_ID)
    }

    /// Heap owned by the pending retirements: the list and the id copies of
    /// runs that left the served set. Not counted with the runs they came
    /// from: those are dropped, and a run still served that is also pending
    /// really is held twice.
    fn retiring_heap_bytes(&self) -> usize {
        self.retiring.capacity() * std::mem::size_of::<reclaim::Pending>()
            + self
                .retiring
                .iter()
                .map(|(_, ids)| {
                    ids.as_ref()
                        .map_or(0, |v| v.capacity() * std::mem::size_of::<u64>())
                })
                .sum::<usize>()
    }

    /// True if `id` currently resolves to a live vector.
    fn is_live(&self, id: u64) -> bool {
        !self.tombstones.contains_key(&id)
            && (self.delta.contains_key(&id)
                || self.flushing.contains_key(&id)
                || self.base.id_to_main_row.contains_key(&id)
                || self.runs.iter().any(|r| r.id_to_main_row.contains_key(&id)))
    }

    /// True if `id` is a live (non-tombstoned) vector in this index. Cheap,
    /// in-memory; used by the server's per-tenant vector quota to tell an
    /// insert from an overwrite without touching disk.
    #[must_use]
    pub fn contains(&self, id: u64) -> bool {
        self.is_live(id)
    }

    /// Every live (non-tombstoned) vector id: main ids plus streaming-delta
    /// ids, minus tombstones. Used to reclaim per-id sidecar state (e.g.
    /// payload blobs) when the whole index is dropped. In-memory, no disk read.
    #[must_use]
    pub fn live_ids(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self
            .base
            .ids
            .iter()
            .copied()
            .chain(self.runs.iter().flat_map(|r| r.ids.iter().copied()))
            .chain(self.delta.keys().copied())
            .chain(self.flushing.keys().copied())
            .filter(|id| !self.tombstones.contains_key(id))
            .collect();
        // A delta overwrite of a main id appears in both sources; dedup.
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Exact top-`k` `(id, cosine)` over just the candidate `ids`, the
    /// brute-force path a filtered search takes once a predicate has narrowed
    /// the corpus. Full-precision f32 cosine (one disk read per main-resident
    /// id), so the result is exact. Non-live or unknown ids are skipped.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if reading a stored vector fails.
    pub fn score_ids(&self, query: &[f32], ids: &[u64], k: usize) -> io::Result<Vec<(u64, f32)>> {
        let mut scored: Vec<(u64, f32)> = Vec::new();
        for &id in ids {
            if let Some(v) = self.get(id)? {
                scored.push((id, self.space.similarity(query, &v)));
            }
        }
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        Ok(scored)
    }

    /// Score an explicit id set with the in-RAM quantized proxy, then f32-rerank
    /// the top `rerank` survivors. Unlike [`score_ids`](Self::score_ids) (exact
    /// f32 scan = one disk read per id) this reads only `rerank` vectors from
    /// disk regardless of `|ids|`, so it scales to large matching sets (broad
    /// filters): the proxy scan is in-RAM and NEON-fast, the disk cost is bounded.
    /// Recall is the proxy's ranking into the rerank window - the same model as
    /// the ANN walk, without the navigation. `rerank` is the disk-read budget
    /// (e.g. `k*8`).
    ///
    /// # Errors
    ///
    /// I/O error if a re-rank read from `vectors.bin` fails.
    /// Score base rows the caller already holds, skipping the external-id
    /// round trip. The IVF route hands back ROWS; turning them into ids only
    /// for `score_ids_quantized` to hash them back into rows would cost, as
    /// measured, 163ns per row against a ~40ns scoring kernel: that hash would
    /// be the single biggest term in filtered search.
    ///
    /// Only valid in the folded steady state (no tombstones, delta or runs) -
    /// the caller checks, because outside it a base row can be shadowed by a
    /// newer copy and only the id path knows that.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a re-rank read fails.
    fn score_base_rows_quantized(
        &self,
        query: &[f32],
        rows: &[VecId],
        k: usize,
        rerank: usize,
    ) -> io::Result<(Vec<(u64, f32)>, SearchStats)> {
        let mut stats = SearchStats {
            plan: SearchPlan::ExactScan,
            candidates: rows.len() as u64,
            rerank_budget: rerank.max(k) as u64,
            ..SearchStats::default()
        };
        let phase_t0 = Instant::now();
        let base_code = self.base.quant.quantize_query(query);
        let mut cand: Vec<(i32, VecId)> = Vec::with_capacity(rows.len());
        for &row in rows {
            let p = self.base.quant.proxy_rescore(row as usize, &base_code);
            cand.push((p, row));
        }
        stats.resolved_base = rows.len() as u64;
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        if filtered_trace::active() {
            for &row in rows {
                let seen = self.trace_row(0, row)?;
                filtered_trace::record(|t| t.resolved.push(seen));
            }
            let ids: Vec<u64> = cand
                .iter()
                .map(|&(_, row)| self.base.ids[row as usize])
                .collect();
            filtered_trace::record(|t| {
                t.events.push(filtered_trace::Event::Resolve);
                t.disk_before = ids;
            });
        }
        stats.score_ns = phase_t0.elapsed().as_nanos() as u64;
        let phase_t0 = Instant::now();
        keep_best(&mut cand, rerank.max(k));
        stats.rerank_reads = cand.len() as u64;
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::KeepBest);
            t.keep = rerank.max(k);
            t.disk_after = cand
                .iter()
                .map(|&(_, row)| self.base.ids[row as usize])
                .collect();
        });
        let mut scored: Vec<(f32, u64)> = Vec::with_capacity(cand.len());
        for (_p, row) in cand {
            let v = self.read_vector(&self.base, row)?;
            scored.push((
                self.space.similarity(query, &v),
                self.base.ids[row as usize],
            ));
        }
        stats.rerank_ns = phase_t0.elapsed().as_nanos() as u64;
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::Finalists);
            t.f32_scored = scored.iter().map(|&(s, id)| (id, s)).collect();
        });
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(k);
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::Output);
            t.output = scored.iter().map(|&(s, id)| (id, s)).collect();
        });
        Ok((scored.into_iter().map(|(s, id)| (id, s)).collect(), stats))
    }

    pub fn score_ids_quantized(
        &self,
        query: &[f32],
        ids: &[u64],
        k: usize,
        rerank: usize,
    ) -> io::Result<Vec<(u64, f32)>> {
        let (hits, stats) = self.score_ids_quantized_stats(query, ids, k, rerank)?;
        if let Some(stats) = stats {
            stats.record();
        }
        Ok(hits)
    }

    /// [`score_ids_quantized`](Self::score_ids_quantized) with the
    /// [`SearchStats`] of the scan, NOT yet published: the caller that
    /// composes a plan around it (the hybrid router) adds its own phases
    /// and records once. `None` only when there was nothing to do: a `k`
    /// of zero, or no `ids`; ids the index does not hold are looked up and
    /// report zero candidates.
    fn score_ids_quantized_stats(
        &self,
        query: &[f32],
        ids: &[u64],
        k: usize,
        rerank: usize,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        if k == 0 || ids.is_empty() {
            return Ok((Vec::new(), None));
        }
        let mut stats = SearchStats {
            plan: SearchPlan::ExactScan,
            rerank_budget: rerank.max(k) as u64,
            ..SearchStats::default()
        };
        let phase_t0 = Instant::now();
        // Per-segment query code; proxy_rescore gives the asym-quality ordering.
        let base_code = self.base.quant.quantize_query(query);
        let run_codes: Vec<_> = self
            .runs
            .iter()
            .map(|r| r.quant.quantize_query(query))
            .collect();
        // (proxy score, seg_idx: 0=base / 1.. = run, row). Delta ids are f32 in
        // RAM already, so they go straight to the finalist list.
        let mut cand: Vec<(i32, (usize, VecId))> = Vec::new();
        let mut scored: Vec<(f32, u64)> = Vec::new();
        // Fast path for the folded steady state (no tombstones, no delta, no
        // runs - exactly where a big filtered scan lands after consolidate):
        // one hash lookup per id instead of four. The id set comes from
        // Filter::evaluate sorted and unique, so the dedup set is only needed
        // when newer locations could shadow (measured 212ns/id on the demo
        // storm against a 40ns scoring kernel - the loop, not the math).
        if self.folded() {
            cand.reserve(ids.len());
            for &id in ids {
                if let Some(&row) = self.base.id_to_main_row.get(&id) {
                    let p = self.base.quant.proxy_rescore(row as usize, &base_code);
                    cand.push((p, (0, row)));
                    stats.resolved_base += 1;
                } else {
                    stats.resolved_none += 1;
                }
                #[cfg(all(test, not(feature = "bench-jemalloc")))]
                if filtered_trace::active() {
                    let seen = match self.base.id_to_main_row.get(&id) {
                        Some(&row) => self.trace_row(0, row)?,
                        None => filtered_trace::CopySeen {
                            id,
                            layer: "none",
                            segment: 0,
                            row: 0,
                            version: 0,
                            fingerprint: 0,
                        },
                    };
                    filtered_trace::record(|t| t.resolved.push(seen));
                }
            }
        } else {
            let mut seen: AHashSet<u64> = AHashSet::new();
            for &id in ids {
                if !seen.insert(id) {
                    continue;
                }
                let copy = self.current(id);
                #[cfg(all(test, not(feature = "bench-jemalloc")))]
                if filtered_trace::active() {
                    let seen = self.trace_copy(id, copy.as_ref())?;
                    filtered_trace::record(|t| t.resolved.push(seen));
                }
                // The runs `current` probed, newest first: none when memory
                // answered, down to the holding run, or all of them.
                let runs = self.runs.len() as u64;
                match copy {
                    // In memory, f32 already: straight to the finalists.
                    Some(Current::Mem(v)) => {
                        scored.push((self.space.similarity(query, v), id));
                        stats.resolved_mem += 1;
                    }
                    Some(Current::Row(0, row)) => {
                        cand.push((
                            self.base.quant.proxy_rescore(row as usize, &base_code),
                            (0, row),
                        ));
                        stats.resolved_base += 1;
                        stats.run_lookups += runs;
                    }
                    Some(Current::Row(seg, row)) => {
                        let p = self.runs[seg - 1]
                            .quant
                            .proxy_rescore(row as usize, &run_codes[seg - 1]);
                        cand.push((p, (seg, row)));
                        stats.resolved_run += 1;
                        stats.run_lookups += runs - seg as u64 + 1;
                    }
                    None => {
                        stats.resolved_none += 1;
                        // A tombstone answers before any run is asked.
                        if !self.tombstones.contains_key(&id) {
                            stats.run_lookups += runs;
                        }
                    }
                }
            }
        }
        stats.score_ns = phase_t0.elapsed().as_nanos() as u64;
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::Resolve);
            t.disk_before = cand
                .iter()
                .map(|&(_, (seg, row))| self.segment(seg).ids[row as usize])
                .collect();
            t.mem_finalists = scored.iter().map(|&(_, id)| id).collect();
        });
        // Rows actually scored: on the proxy (base and runs) or exactly
        // (delta). An id the index does not hold costs a lookup and counts
        // for nothing: the scan ran, with zero candidates.
        stats.candidates = (cand.len() + scored.len()) as u64;
        stats.mem_scored = scored.len() as u64;
        let phase_t0 = Instant::now();
        // Keep the top `rerank` by proxy (higher = closer), then f32-rerank them.
        keep_best(&mut cand, rerank.max(k));
        stats.rerank_reads = cand.len() as u64;
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::KeepBest);
            t.keep = rerank.max(k);
            t.disk_after = cand
                .iter()
                .map(|&(_, (seg, row))| self.segment(seg).ids[row as usize])
                .collect();
        });
        for (_p, (seg_idx, row)) in cand {
            let seg = if seg_idx == 0 {
                &self.base
            } else {
                &self.runs[seg_idx - 1]
            };
            let v = self.read_vector(seg, row)?;
            scored.push((self.space.similarity(query, &v), seg.ids[row as usize]));
        }
        stats.rerank_ns = phase_t0.elapsed().as_nanos() as u64;
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::Finalists);
            t.f32_scored = scored.iter().map(|&(s, id)| (id, s)).collect();
        });
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(k);
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        filtered_trace::record(|t| {
            t.events.push(filtered_trace::Event::Output);
            t.output = scored.iter().map(|&(s, id)| (id, s)).collect();
        });
        Ok((
            scored.into_iter().map(|(s, id)| (id, s)).collect(),
            Some(stats),
        ))
    }

    /// Insert or overwrite the vector for `id`. The vector lands in the in-RAM
    /// delta and is appended to the WAL; [`consolidate`](Self::consolidate)
    /// folds it into the graph.
    ///
    /// # Ok and Err
    ///
    /// `Ok` means the record is appended and the row applied, or that the
    /// write was stale and dropped before any append (see below); it adds no
    /// fsync to what the WAL already does. `Err` means the record was not
    /// committed - not that no byte was written: a failed append is cut back
    /// to where it began, and if that cut fails every later append is refused
    /// until the index is reopened. An inline flush that fails after the
    /// commit does not fail the call; see [`auto_flush_fault`](Self::auto_flush_fault).
    ///
    /// # This write can be DROPPED without saying so
    ///
    /// It writes [`VectorVersion::LEGACY`], which loses against every
    /// allocated version, so on a row that has been written by
    /// [`insert_versioned`](Self::insert_versioned) it is silently discarded
    /// and still returns `Ok(())`. Harmless while a store is all-legacy or
    /// all-versioned, and those are the only two shapes an embedder produces
    /// today - but if a caller mixes the two forms on one index, this is the
    /// one that loses. Use `insert_versioned` on anything that also uses it.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the WAL append fails, or `InvalidInput` if
    /// `vector.len()` does not equal the index dimension. It returns rather
    /// than panics because the caller is a server thread holding other
    /// vindexes: a bad dimension from one client must not take them down.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> io::Result<()> {
        self.insert_versioned(id, vector, VectorVersion::LEGACY)
    }

    /// The one write path into the delta. See [`insert`](Self::insert) for
    /// what an insert does; this also says WHICH copy of the row it is.
    fn insert_at(
        &mut self,
        id: u64,
        vector: &[f32],
        version: VectorVersion,
        payload_ref: PayloadRef,
    ) -> io::Result<()> {
        if vector.len() != self.dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("vector has {} dims, index has {}", vector.len(), self.dim),
            ));
        }
        // A stale write is dropped BEFORE the append, not after. Appending a
        // record the replay would discard costs a file write now and a decode
        // on every restart, to reach the same answer.
        if version.get() < self.known_version(id) {
            return Ok(());
        }
        let op = DeltaWalOp::Insert {
            id,
            version,
            payload_ref,
            vector: Arc::new(vector.into()),
        };
        let rec = encode_wal_record(self.wal_format, &op);
        // THE COMMIT POINT of a vector and the payload blob staged for it.
        // Before this append neither is reachable - a search walks live ids,
        // and the blob is filed under a version no live row carries; after it
        // both are. So this is the one step of the pair that is allowed to
        // fail the call.
        self.append_wal(&rec)?;
        self.wal_records = self.wal_records.saturating_add(1);
        self.write_stamp = next_write_stamp();
        self.uncover(id);
        self.replay_wal_ops(vec![op]);
        // Keep the brute-forced L0 small: once it fills, fold it into a navigable
        // run so search stays sub-linear. INLINE (synchronous) - fine for direct
        // use (benches, bulk load). A server sets `auto_flush(false)` and drives
        // the flush OFF-THREAD from its maintenance loop, so ingest never blocks
        // the request thread on a run build.
        //
        // The row is committed above, so a failed flush does not fail the
        // call: it is held, and suspends the inline flush, rather than retried
        // as a full run build on every insert while the fault lasts.
        if self.auto_flush
            && self.flush_fault.is_none()
            && self.delta.len() >= Self::FLUSH
            && let Err(e) = self.flush()
        {
            tracing::warn!(
                "inline flush of {} failed, suspended: {e}",
                self.dir.display()
            );
            self.flush_fault = Some(e);
        }
        Ok(())
    }

    /// Insert or overwrite the vector for `id` at `version`, dropping the write
    /// when a NEWER copy of the row is already known.
    ///
    /// This is the versioned form of [`insert`](Self::insert), and the one the
    /// server calls: it is what makes an internal write that only relocates a
    /// row - a reshard move, a boundary replica - unable to republish a value
    /// a concurrent user write has already replaced.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the WAL append fails, or `InvalidInput` if
    /// `vector.len()` does not equal the index dimension. Never for a failed
    /// inline flush; see [`insert`](Self::insert).
    pub fn insert_versioned(
        &mut self,
        id: u64,
        vector: &[f32],
        version: VectorVersion,
    ) -> io::Result<()> {
        self.insert_at(id, vector, version, PayloadRef::Unchanged)
    }

    /// [`insert_versioned`](Self::insert_versioned), naming what this write
    /// does to the row's payload blob.
    ///
    /// The record IS the commit point of the pair: the caller stages the blob
    /// first, then appends this, and after it the row and its payload are
    /// either both there or neither is.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the WAL append fails, or `InvalidInput` if
    /// `vector.len()` does not equal the index dimension. Never for a failed
    /// inline flush; see [`insert`](Self::insert).
    pub fn insert_with_payload(
        &mut self,
        id: u64,
        vector: &[f32],
        version: VectorVersion,
        payload_ref: PayloadRef,
    ) -> io::Result<()> {
        self.insert_at(id, vector, version, payload_ref)
    }

    /// What the newest WAL record for `id` said about its payload blob.
    ///
    /// Read from the RECORD, not inferred from a key or from the row's
    /// version: a recovery that guessed would be guessing about the one thing
    /// the record exists to state.
    ///
    /// [`PayloadRef::Unchanged`] for a row this index has never seen, for a
    /// row whose record predates the field, and for a row the WAL no longer
    /// covers because a fold has taken it into a segment. The reach is the
    /// delta and its flush staging - the window a crash leaves behind, which
    /// is the window a recovery has to reconcile.
    ///
    /// # No production reader yet
    ///
    /// The server derives a blob's key from the row's live version, not from
    /// this, so today the only callers are the tests that pin the round trip.
    /// Nothing has ever depended on a stored `Cleared` being true - it has
    /// only had to be written - so the first real reader must treat the
    /// records already on disk as unverified rather than as evidence.
    #[must_use]
    pub fn payload_ref_of(&self, id: u64) -> PayloadRef {
        self.payload_refs.get(&id).copied().unwrap_or_default()
    }

    /// Tombstone `id` at `version`, dropping the delete when a newer copy of
    /// the row is already known. Returns `true` if the row was live.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the WAL append fails.
    pub fn delete_versioned(&mut self, id: u64, version: VectorVersion) -> io::Result<bool> {
        if version.get() < self.known_version(id) {
            return Ok(false);
        }
        let op = DeltaWalOp::Delete { id, version };
        let rec = encode_wal_record(self.wal_format, &op);
        self.append_wal(&rec)?;
        self.wal_records = self.wal_records.saturating_add(1);
        self.write_stamp = next_write_stamp();
        Ok(self.apply_delete(id, version))
    }

    /// Append one whole record to the delta WAL, or leave the file as it
    /// was. A write that fails part-way is cut back to where it began, and
    /// the cut is synced before another append is admitted, so no later
    /// record is written over bytes of the failed one that a crash could
    /// still bring back. When the cut or its sync fails, this and every
    /// later append is refused until the WAL is reopened or replaced.
    fn append_wal(&mut self, rec: &[u8]) -> io::Result<()> {
        self.certify_wal_rename()?;
        if self.wal_unrolled {
            return Err(io::Error::other(
                "delta WAL holds a failed append that was not rolled back; reopen the index",
            ));
        }
        let Err(e) = self.write_wal(rec) else {
            self.wal_len += rec.len() as u64;
            return Ok(());
        };
        if let Err(cut) = self.cut_wal() {
            self.wal_unrolled = true;
            return Err(io::Error::new(
                e.kind(),
                format!("delta WAL append failed ({e}) and was not rolled back: {cut}"),
            ));
        }
        Err(e)
    }

    fn write_wal(&mut self, rec: &[u8]) -> io::Result<()> {
        crate::fp!(
            crate::failpoint::WriteFailpoint::DeltaWalAppend,
            Err(io::Error::other("failpoint: delta WAL append refused"))
        );
        #[cfg(any(test, feature = "failpoints"))]
        if crate::failpoint::armed(crate::failpoint::WriteFailpoint::DeltaWalAppendTorn) {
            self.delta_log.write_all(&rec[..rec.len() / 2])?;
            return Err(io::Error::other("failpoint: delta WAL append torn"));
        }
        self.delta_log.write_all(rec)
    }

    fn cut_wal(&mut self) -> io::Result<()> {
        crate::fp!(
            crate::failpoint::WriteFailpoint::DeltaWalRollback,
            Err(io::Error::other("failpoint: delta WAL rollback refused"))
        );
        self.delta_log.set_len(self.wal_len)?;
        Self::wal_barrier(
            &self.delta_log,
            crate::failpoint::WriteFailpoint::DeltaWalRollbackSync,
        )
    }

    /// Sync the delta WAL at the barrier `fp` names: a cut that must be
    /// durable before the next append is admitted.
    fn wal_barrier(file: &File, fp: crate::failpoint::WriteFailpoint) -> io::Result<()> {
        crate::fp!(
            fp,
            Err(io::Error::other(format!("failpoint: {fp:?} refused")))
        );
        file.sync_all()?;
        #[cfg(any(test, feature = "failpoints"))]
        crate::failpoint::pass(fp);
        Ok(())
    }

    /// The newest version this index knows for `id`, across every layer:
    /// [`LEGACY`](VectorVersion::LEGACY) when the row is unknown or predates
    /// versioning.
    #[must_use]
    pub fn version_of(&self, id: u64) -> VectorVersion {
        VectorVersion::new(self.known_version(id))
    }

    /// The highest version this index has ever recorded, TOMBSTONES INCLUDED.
    ///
    /// The live rows are not the high-water mark. A row deleted right after it
    /// was written leaves its version only in a tombstone, and an allocator
    /// seeded from the live set alone restarts below it - so the next write to
    /// that id is handed a version the tombstone beats, and the engine drops
    /// it. Correct by its own rule, and from outside indistinguishable from a
    /// write that was acknowledged and lost.
    ///
    /// O(rows) over already-resident columns and maps; called once per index
    /// at cold start, not on any request path.
    #[must_use]
    pub fn max_version(&self) -> VectorVersion {
        let mut v = self.base.versions.iter().copied().max().unwrap_or(0);
        for run in &self.runs {
            v = v.max(run.versions.iter().copied().max().unwrap_or(0));
        }
        for m in [&self.delta_ver, &self.flushing_ver, &self.tombstones] {
            v = v.max(m.values().copied().max().unwrap_or(0));
        }
        VectorVersion::new(v)
    }

    /// Every live id with its version. What an owner-map rebuild needs: the id
    /// says which shards hold a row, the version says which of them holds the
    /// copy to serve.
    ///
    /// Called once per routed vindex per shard at cold start, so the folded
    /// steady state - no runs, no delta, no tombstones, which is what a
    /// restart opens onto - gets a direct path: the base IS the live set and
    /// its version column is already beside its ids.
    ///
    /// Measured 2026-09-02 in release, 200k rows on a folded base, best of three, all of
    /// it on the readiness barrier. Three numbers, for three different costs:
    ///
    /// - `live_ids` alone, without the versions: **0,6 ms**
    /// - through `version_of` per row, every other state's path: **2,1 ms**
    /// - this direct path: **73 µs**, which is cheaper than the ids alone
    ///   because it also skips the sort and dedup that exist only to merge
    ///   layers that are not there.
    ///
    /// An implementation measurement, so it expires: re-measure before
    /// quoting it.
    #[must_use]
    pub fn live_ids_with_versions(&self) -> Vec<(u64, VectorVersion)> {
        if self.tombstones.is_empty()
            && self.delta.is_empty()
            && self.flushing.is_empty()
            && self.runs.is_empty()
        {
            return self
                .base
                .ids
                .iter()
                .zip(&self.base.versions)
                .map(|(&id, &v)| (id, VectorVersion::new(v)))
                .collect();
        }
        self.live_ids()
            .into_iter()
            .map(|id| (id, self.version_of(id)))
            .collect()
    }

    /// When the LIVE base graph was last written, as the filesystem records
    /// it: the modification time of `graph.vmn` in the slot `CURRENT` names,
    /// and of nothing else. A flush writes a run's graph, not this one, so
    /// the time moves only when the base is rewritten. It is a filesystem
    /// timestamp, approximate by nature: a copy, a restore or a `touch` moves
    /// it without a consolidate having run.
    ///
    /// # Errors
    ///
    /// Returns the I/O error of reading `CURRENT` or the graph's metadata;
    /// `Ok(None)` when there is no base graph at all.
    pub fn base_graph_modified(&self) -> io::Result<Option<std::time::SystemTime>> {
        // With `CURRENT`, the live slot's graph; without it, the legacy
        // layout that keeps the base at the directory root.
        let graph = match current_slot(&self.dir)? {
            Some(slot) => self.dir.join(slot.dir_name()).join(GRAPH_FILE),
            None => self.dir.join(GRAPH_FILE),
        };
        match std::fs::metadata(graph) {
            Ok(meta) => meta.modified().map(Some),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Whether the ladder still owes this index work: rows in the delta, a
    /// flush in flight (`flushing`, which holds the delta between
    /// `flush_begin` and `flush_finish`), runs not merged into the base, rows
    /// deleted from the base and not yet patched out, or edges of another
    /// space than the graph's. One definition,
    /// here, so no caller has to restate it and miss a layer: the server's
    /// `dirty` read delta, runs and tombstones and was false for the whole
    /// of an off-thread flush build.
    #[must_use]
    pub fn has_unfolded_state(&self) -> bool {
        !self.delta.is_empty()
            || !self.flushing.is_empty()
            || !self.runs.is_empty()
            || !self.tombstones.is_empty()
            || self.edges_outdated()
    }

    /// Up to `limit` live ids with their versions, and how many ids the walk
    /// looked at to find them.
    ///
    /// The walk is over the layers in storage order, base then runs then
    /// delta then flushing, skipping tombstones and ids already taken, and it
    /// stops after `limit` VISITS: a caller that asks for sixty-four pays
    /// for sixty-four lookups whatever lies in the way, and gets fewer ids
    /// back when dead or duplicate rows were among them. Never the whole
    /// index, never the live set materialised. The sample is biased towards
    /// the base, the oldest rows; it is a sample, not a draw, and `visited`
    /// is the receipt.
    #[must_use]
    pub fn sample_live_ids_with_versions(&self, limit: usize) -> LiveSample {
        let mut out = Vec::with_capacity(limit.min(1024));
        let mut taken: AHashSet<u64> = AHashSet::with_capacity(limit.min(1024));
        let mut visited = 0usize;
        let layers = self
            .base
            .ids
            .iter()
            .copied()
            .chain(self.runs.iter().flat_map(|r| r.ids.iter().copied()))
            .chain(self.delta.keys().copied())
            .chain(self.flushing.keys().copied());
        for id in layers {
            if visited >= limit {
                break;
            }
            visited += 1;
            if self.tombstones.contains_key(&id) || !taken.insert(id) {
                continue;
            }
            out.push((id, self.version_of(id)));
        }
        LiveSample { ids: out, visited }
    }

    /// Live ids with their versions, each with its position, from position
    /// `from` of the walk over the layers in storage order (base, runs,
    /// delta, flushing), `max` positions visited at most, dead and repeated
    /// ids included. An id is taken at its first position in that walk and
    /// only there, so windows resumed at their `next` - or at a taken id's
    /// position, to take it again - take each live id once, with the version
    /// [`version_of`](Self::version_of) gives, while the index is unchanged.
    /// Holds nothing beside `out`: the base's and runs' positions are
    /// indexes, the delta's and flushing's a skip over their tables.
    pub fn live_window(
        &self,
        from: usize,
        max: usize,
        out: &mut Vec<(usize, u64, VectorVersion)>,
    ) -> LiveWindow {
        let (delta_at, flushing_at) = (1 + self.runs.len(), 2 + self.runs.len());
        let sizes = std::iter::once(self.base.ids.len())
            .chain(self.runs.iter().map(|r| r.ids.len()))
            .chain([self.delta.len(), self.flushing.len()]);
        let len: usize = sizes.clone().sum();
        let shape = layer_shape(sizes.clone().chain([self.tombstones.len()]));
        let end = from.saturating_add(max).min(len);
        let mut take = |layer: usize, at: usize, id: u64| {
            // In an earlier layer: taken there.
            let earlier = layer > 0
                && (self.base.id_to_main_row.contains_key(&id)
                    || self
                        .runs
                        .iter()
                        .take(layer - 1)
                        .any(|r| r.id_to_main_row.contains_key(&id))
                    || (layer == flushing_at && self.delta.contains_key(&id)));
            if !earlier && !self.tombstones.contains_key(&id) {
                out.push((at, id, self.version_of(id)));
            }
        };
        let mut start = 0usize;
        for (layer, size) in sizes.enumerate() {
            if let Some((a, b)) = walk::span(from, end, start, size) {
                let lo = start + a;
                if layer == 0 {
                    self.base.ids[a..b]
                        .iter()
                        .enumerate()
                        .for_each(|(i, &id)| take(0, lo + i, id));
                } else if layer < delta_at {
                    self.runs[layer - 1].ids[a..b]
                        .iter()
                        .enumerate()
                        .for_each(|(i, &id)| take(layer, lo + i, id));
                } else {
                    let table = if layer == delta_at {
                        &self.delta
                    } else {
                        &self.flushing
                    };
                    table
                        .keys()
                        .skip(a)
                        .take(b - a)
                        .enumerate()
                        .for_each(|(i, &id)| take(layer, lo + i, id));
                }
            }
            start += size;
        }
        LiveWindow {
            len,
            next: end.max(from.min(len)),
            shape,
        }
    }

    /// Turn the inline auto-flush on (default) or off. With it off, the delta
    /// grows unbounded until the caller drives [`flush_begin`](Self::flush_begin)
    /// / [`flush_finish`](Self::flush_finish) off-thread. Meant for the server.
    ///
    /// Turning it on does not lift a suspension held by
    /// [`auto_flush_fault`](Self::auto_flush_fault).
    pub fn set_auto_flush(&mut self, on: bool) {
        self.auto_flush = on;
    }

    /// The error of the inline flush that failed after an insert's commit,
    /// if one is held. Reading it changes nothing.
    ///
    /// While one is held the inline flush is suspended: the delta, its
    /// memory and the brute-force cost of every search grow with each insert
    /// until the caller acts. It is cleared by a [`flush_finish`](Self::flush_finish)
    /// that returns `Ok(FinishOutcome::Committed)`, or by a reopen - not by
    /// a begin, a dropped job, a failed finish, a `CommittedCleanupFailed`
    /// finish or a fold (a synchronous `consolidate` carries it across its
    /// internal reopen).
    #[must_use]
    pub fn auto_flush_fault(&self) -> Option<&io::Error> {
        self.flush_fault.as_ref()
    }

    /// Make every acknowledged append in the mutable delta WAL durable.
    ///
    /// What a recovery of this index holds after a crash: the state after a
    /// prefix of its writes in the order the delta WAL records them, that
    /// prefix holding at least every write a successful `sync_wal` covered.
    /// Writes past it may be there or not, never a later one without the
    /// earlier ones. Maintenance keeps this: a job that drops a persisted
    /// copy because a write superseded it makes the WAL durable first. Within
    /// one index; nothing is promised across indexes, nor for a log damaged
    /// other than at its tail.
    ///
    /// Inserts append directly to the delta log. The server calls this
    /// after it has stopped every request and maintenance task, as the vector
    /// half of its process shutdown barrier. Segment builders sync their own
    /// immutable output before publishing it; this method covers the append
    /// file that remains live between builds.
    ///
    /// # Errors
    ///
    /// Returns the filesystem error from `sync_all`.
    pub fn sync_wal(&self) -> io::Result<()> {
        // The records are durable only under the name a recovery will read.
        crate::fp!(
            crate::failpoint::WriteFailpoint::DeltaWalSync,
            Err(io::Error::other("failpoint: delta WAL sync refused"))
        );
        self.certify_wal_rename()?;
        self.delta_log.sync_all()?;
        #[cfg(test)]
        WAL_SYNCED_LEN.set(Some(self.delta_log.metadata()?.len()));
        Ok(())
    }

    /// Ask the kernel to drop the delta log's pages from its cache, where a
    /// container's limit counts them. The log is read again only by a reopen
    /// or the end of a fold. Pages not yet on disk are only sent there, and
    /// go at a later call.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the log cannot be opened.
    pub fn release_log_cache(&self) -> io::Result<()> {
        skeg_platform::release_page_cache(&self.dir.join(DELTA_LOG_FILE))
    }

    /// Tombstone `id`. Returns `true` if it was live.
    ///
    /// # This delete can be DROPPED without saying so
    ///
    /// Unversioned, so the same rule as [`insert`](Self::insert): against a
    /// row carrying an allocated version it is discarded and returns
    /// `Ok(false)`, which is indistinguishable from "it was not live". Use
    /// [`delete_versioned`](Self::delete_versioned) on an index anything
    /// versioned writes to.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the WAL append fails.
    pub fn delete(&mut self, id: u64) -> io::Result<bool> {
        self.delete_versioned(id, VectorVersion::LEGACY)
    }

    /// The current f32 vector for `id`, or `None` if absent/tombstoned.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a main-vector read from disk fails.
    pub fn get(&self, id: u64) -> io::Result<Option<Vec<f32>>> {
        // Through `current`, the rule every read path shares: a point lookup
        // and a search that restate it separately come to disagree.
        match self.current(id) {
            None => Ok(None),
            Some(Current::Mem(v)) => Ok(Some(v.to_vec())),
            // This hands a row to a caller that owns it, where the re-rank
            // only borrows one to score it. Owning it need not mean copying
            // it: a row no cache kept is held by nobody else, and `owned`
            // takes it instead of duplicating it.
            Some(Current::Row(0, row)) => Ok(Some(owned(self.read_vector(&self.base, row)?))),
            Some(Current::Row(seg, row)) => {
                Ok(Some(owned(self.read_vector(&self.runs[seg - 1], row)?)))
            }
        }
    }

    /// The current copy of `id`, by [`precedence::newest`]: in memory (the
    /// delta, or the rows an in-flight flush holds), or a row of a segment
    /// (0 = base, 1.. = runs). `None` if deleted or held nowhere. Each layer
    /// is looked up only while the ones above it hold nothing.
    fn current(&self, id: u64) -> Option<Current<'_>> {
        let copy = precedence::newest(
            || self.tombstones.contains_key(&id),
            || self.delta.get(&id),
            || self.flushing.get(&id),
            || {
                #[cfg(all(test, not(feature = "bench-jemalloc")))]
                run_probes::hit();
                self.runs
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(ri, r)| r.id_to_main_row.get(&id).map(|&row| (ri + 1, row)))
            },
            || self.base.id_to_main_row.get(&id).map(|&row| (0, row)),
        )?;
        Some(match copy {
            precedence::Copy::Delta(v) | precedence::Copy::Flushing(v) => Current::Mem(v),
            precedence::Copy::Run((seg, row)) | precedence::Copy::Base((seg, row)) => {
                Current::Row(seg, row)
            }
        })
    }

    /// The segment behind an index of [`Current::Row`]: 0 = base, 1.. = runs.
    #[cfg(all(test, not(feature = "bench-jemalloc")))]
    fn segment(&self, seg: usize) -> &Segment {
        if seg == 0 {
            &self.base
        } else {
            &self.runs[seg - 1]
        }
    }

    /// What a traced search records for a segment row: its id, version and
    /// the fingerprint of the vector actually stored there.
    #[cfg(all(test, not(feature = "bench-jemalloc")))]
    fn trace_row(&self, seg: usize, row: VecId) -> io::Result<filtered_trace::CopySeen> {
        let s = self.segment(seg);
        let v = self.read_vector(s, row)?;
        Ok(filtered_trace::CopySeen {
            id: s.ids[row as usize],
            layer: if seg == 0 { "base" } else { "run" },
            segment: seg,
            row,
            version: s.versions[row as usize],
            fingerprint: filtered_trace::fingerprint(&v),
        })
    }

    /// The copy a scorer consumed for `id`, as a traced search records it:
    /// the same resolution the scorer used, not a second one.
    #[cfg(all(test, not(feature = "bench-jemalloc")))]
    fn trace_copy(
        &self,
        id: u64,
        copy: Option<&Current<'_>>,
    ) -> io::Result<filtered_trace::CopySeen> {
        Ok(match copy {
            None => filtered_trace::CopySeen {
                id,
                layer: "none",
                segment: 0,
                row: 0,
                version: 0,
                fingerprint: 0,
            },
            Some(Current::Mem(v)) => {
                let (layer, version) = if self.delta.contains_key(&id) {
                    ("delta", self.delta_ver.get(&id).copied().unwrap_or(0))
                } else {
                    ("flushing", self.flushing_ver.get(&id).copied().unwrap_or(0))
                };
                filtered_trace::CopySeen {
                    id,
                    layer,
                    segment: 0,
                    row: 0,
                    version,
                    fingerprint: filtered_trace::fingerprint(v),
                }
            }
            Some(&Current::Row(seg, row)) => self.trace_row(seg, row)?,
        })
    }

    /// Nothing but the base holds rows or hides them: no tombstone, no delta,
    /// no rows in an in-flight flush, no run. Only here may a read go
    /// straight to a base row without asking [`Self::current`].
    fn folded(&self) -> bool {
        self.tombstones.is_empty()
            && self.delta.is_empty()
            && self.flushing.is_empty()
            && self.runs.is_empty()
    }

    /// Where the NEWEST copy of `id` lives: `(segment index, row)` with 0 =
    /// base and 1.. = runs, or `None` if no segment holds it.
    ///
    /// Runs are appended, so a higher index is newer; a run is newer than the
    /// base. Candidates are ranked by PROXY across all segments, so a stale
    /// copy can outrank the current one - and then be re-ranked against a
    /// vector its row no longer has.
    fn newest_location(&self, id: u64) -> Option<(usize, VecId)> {
        for (ri, run) in self.runs.iter().enumerate().rev() {
            if let Some(&row) = run.id_to_main_row.get(&id) {
                return Some((ri + 1, row));
            }
        }
        self.base.id_to_main_row.get(&id).map(|&row| (0, row))
    }

    /// Read one f32 vector from `vectors.bin` by positioned read, through the
    /// segment's row cache when one is configured.
    ///
    /// On a miss the row's bytes are reserved from the query-cache budget
    /// before the row is allocated; refused, the row is read the same way and
    /// returned without being cached.
    fn read_vector(&self, seg: &Segment, id: VecId) -> io::Result<Arc<CachedRow>> {
        let mut governor = None;
        if let Some(cache) = &seg.row_cache {
            // The guard lives for the `get` only, as before; the probe lines
            // exist in the test binary alone.
            #[cfg(test)]
            let t0 = Instant::now();
            let guard = cache.lock().expect("row cache poisoned");
            #[cfg(test)]
            let t1 = Instant::now();
            let hit = guard.get(id);
            if hit.is_none() {
                governor = Some(Arc::clone(&guard.governor));
            }
            drop(guard);
            #[cfg(test)]
            row_cache_probe::record(t0, t1, hit.is_some(), false);
            if let Some(v) = hit {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::RerankCacheHits);
                return Ok(v);
            }
        }
        let credit = governor.as_ref().and_then(|g| {
            let credit =
                QueryCacheGovernor::try_reserve(g, row_cache_admission::row_bytes(self.dim) as u64);
            if credit.is_none() {
                g.skipped_row();
            }
            credit
        });
        #[cfg(any(test, feature = "failpoints"))]
        if let Some(c) = &credit {
            let table = seg.row_cache.as_ref().map(|m| {
                crate::query_cache::probe::id(&m.lock().expect("row cache poisoned").table)
            });
            crate::query_cache::probe::label(
                c,
                format!("row table={} dim={} id={id}", table.unwrap_or(0), self.dim),
            );
        }
        let offset = HEADER_LEN as u64 + u64::from(id) * self.dim as u64 * 4;
        let mut buf = vec![0u8; self.dim * 4];
        seg.vectors_file.read_exact_at(&mut buf, offset)?;
        let mut v = Vec::with_capacity(self.dim);
        v.extend(
            buf.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
        // The credit paid for exactly `dim` floats; a larger buffer is not cached.
        let credit = credit.filter(|_| v.capacity() == self.dim);
        let cached = credit.is_some();
        let v = Arc::new(CachedRow { v, credit });
        if seg.row_cache.is_some() {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::RerankCacheMisses);
        }
        if cached && let Some(cache) = &seg.row_cache {
            #[cfg(test)]
            let t0 = Instant::now();
            let mut guard = cache.lock().expect("row cache poisoned");
            #[cfg(test)]
            let t1 = Instant::now();
            #[cfg(test)]
            let evicts = guard.slots[id as usize % guard.slots.len()]
                .as_ref()
                .is_some_and(|(r, _)| *r != id);
            guard.put(id, Arc::clone(&v));
            drop(guard);
            #[cfg(test)]
            row_cache_probe::record_put(t0, t1, evicts);
        }
        Ok(v)
    }
}

/// Test-only probe of the re-rank row cache lock: per thread, so the probe
/// adds no contended counter to the phenomenon it measures; switched on
/// only by the diagnostic bench (one relaxed load per read otherwise).
#[cfg(test)]
pub(super) mod row_cache_probe {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    pub static ON: AtomicBool = AtomicBool::new(false);

    #[derive(Debug, Default, Clone, Copy)]
    pub struct Probe {
        pub acquisitions: u64,
        pub wait_ns: u64,
        pub hold_ns: u64,
        pub hits: u64,
        pub misses: u64,
        pub evictions: u64,
    }

    thread_local! {
        static THREAD: Cell<Probe> = const { Cell::new(Probe { acquisitions: 0, wait_ns: 0, hold_ns: 0, hits: 0, misses: 0, evictions: 0 }) };
    }

    fn add(f: impl FnOnce(&mut Probe)) {
        if ON.load(Ordering::Relaxed) {
            THREAD.with(|c| {
                let mut p = c.get();
                f(&mut p);
                c.set(p);
            });
        }
    }

    /// A `get` under the lock: `t0` before `lock()`, `t1` after it.
    pub fn record(t0: Instant, t1: Instant, hit: bool, _put: bool) {
        add(|p| {
            p.acquisitions += 1;
            p.wait_ns += (t1 - t0).as_nanos() as u64;
            p.hold_ns += t1.elapsed().as_nanos() as u64;
            if hit {
                p.hits += 1;
            } else {
                p.misses += 1;
            }
        });
    }

    /// A `put` under the lock, after the disk read.
    pub fn record_put(t0: Instant, t1: Instant, evicts: bool) {
        add(|p| {
            p.acquisitions += 1;
            p.wait_ns += (t1 - t0).as_nanos() as u64;
            p.hold_ns += t1.elapsed().as_nanos() as u64;
            p.evictions += u64::from(evicts);
        });
    }

    /// This thread's totals, reset.
    pub fn take() -> Probe {
        THREAD.with(|c| c.replace(Probe::default()))
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // test sizes are tiny
mod tests {

    /// `resident_bytes` grows at least as the heap the index's written rows
    /// take - the delta's vectors and its tables, versions and payload
    /// references at their buckets - measured by this thread's allocator
    /// between two scales, so that what is fixed per index cancels. Written
    /// rows only: a flush builds on rayon's threads, which this thread's
    /// count does not see; the flushed segments are measured process-wide by
    /// the destination's own measurement in skeg-server.
    #[test]
    fn resident_bytes_grows_as_the_written_rows_heap() {
        use super::*;
        use crate::counting_allocator::live_bytes;
        let dim = 16;
        let mut grown = Vec::new();
        for rows in [1_000u64, 5_000] {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                tmp.path(),
                dim,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            let (live0, res0) = (live_bytes(), idx.resident_bytes() as isize);
            for id in 0..rows {
                idx.insert_with_payload(
                    id,
                    &vec![id as f32; dim],
                    VectorVersion::new(1),
                    PayloadRef::Blob(id),
                )
                .unwrap();
            }
            grown.push((live_bytes() - live0, idx.resident_bytes() as isize - res0));
        }
        let (heap, resident) = (grown[1].0 - grown[0].0, grown[1].1 - grown[0].1);
        assert!(heap > 0, "nothing grew: the test proves nothing");
        assert!(
            resident >= heap,
            "over 4 000 written rows resident grew {resident}, the heap {heap}"
        );
    }

    /// Every flushed segment's versions are in the index's count. A `Vec`'s
    /// heap is its capacity times its element, so the columns' own
    /// capacities are what they hold; the id map's buckets are exact for a
    /// map built whole (the sizing Kani proves). Once those and the empty
    /// tombstones are taken out, what the count has left covers the
    /// versions: the term is checked alone, not through a total a margin
    /// elsewhere could hide it in.
    #[test]
    fn a_flushed_segment_s_versions_are_counted() {
        use super::*;
        let tmp = tempfile::TempDir::new().unwrap();
        let dim = 16;
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            dim,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        for id in 0..2_000u64 {
            idx.insert(id, &vec![id as f32; dim]).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("a delta to flush");
        idx.flush_finish(job.build(tmp.path()).unwrap())
            .unwrap()
            .expect_clean();
        assert!(
            idx.tombstones.is_empty() && idx.retiring.is_empty() && idx.attr.is_none(),
            "the fixture must leave only the columns"
        );
        let segments = || std::iter::once(&idx.base).chain(idx.runs.iter());
        let versions: usize = segments().map(|s| s.versions.capacity() * 8).sum();
        let others: usize = segments()
            .map(|s| {
                s.ids.capacity() * 8
                    + sized_table::table_bytes(
                        sized_table::buckets_for(s.id_to_main_row.capacity()),
                        std::mem::size_of::<(u64, VecId)>(),
                    )
            })
            .sum();
        assert!(versions >= 2_000 * 8, "no versions to count: {versions}");
        assert!(
            idx.maps_heap() >= others + versions,
            "the columns' count {} leaves out versions {versions} over the rest {others}",
            idx.maps_heap()
        );
    }

    /// Making an empty index allocates no more, at its most, than its entry
    /// cache and its making's scratch, and keeps no more than its resident
    /// bytes and its fixed heap: what a holder promises is enough. Every
    /// tier, dims from 4 to 3072, the first index of the run included.
    #[test]
    fn making_an_index_stays_within_what_is_promised_for_it() {
        use super::*;
        use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
        let tiers = [
            QuantKind::TurboQuant { bits: 1 },
            QuantKind::TurboQuant { bits: 2 },
            QuantKind::TurboQuant { bits: 4 },
            QuantKind::Int8,
        ];
        for tier in tiers {
            for dim in [8usize, 64, 384, 1536, 3072] {
                let tmp = tempfile::TempDir::new().unwrap();
                let before = live_bytes();
                reset_peak();
                let idx =
                    DiskVamanaIndex::create_empty_with_tier(&tmp.path().join("v"), dim, 64, tier)
                        .unwrap();
                let (kept, peak) = (live_bytes() - before, peak_bytes() - before);
                let promised = (entry_cache_bytes() + create_scratch_bytes()) as isize;
                assert!(
                    peak <= promised,
                    "{tier:?} dim {dim}: making it took {peak}, {promised} promised"
                );
                let promised = (idx.resident_bytes() + index_fixed_heap_bytes()) as isize;
                assert!(
                    kept <= promised,
                    "{tier:?} dim {dim}: it kept {kept}, {promised} promised"
                );
            }
        }
    }

    /// The semantic entry cache is the base's alone - the only segment a
    /// search seeds from it - so a run made by a flush holds none; and the
    /// index's resident bytes count it at its configured size from the start.
    #[test]
    fn the_entry_cache_is_the_base_s_alone_and_counted() {
        use super::*;
        if !entry_cache_enabled() {
            return;
        }
        let tmp = tempfile::TempDir::new().unwrap();
        let dim = 16;
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            dim,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        let bytes = 4096 * std::mem::size_of::<Option<(u16, SmallVec<[VecId; 8]>)>>();
        assert!(
            idx.resident_bytes() >= bytes,
            "an empty index's resident bytes leave its entry cache out"
        );
        for id in 0..300u64 {
            idx.insert(id, &vec![id as f32; dim]).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("a delta to flush");
        idx.flush_finish(job.build(tmp.path()).unwrap())
            .unwrap()
            .expect_clean();
        assert_eq!(idx.runs.len(), 1);
        let held: usize = idx
            .census()
            .iter()
            .filter(|(n, _, _)| *n == "entry_cache_heap")
            .map(|(_, l, _)| *l)
            .sum();
        assert_eq!(held, bytes, "a run holds an entry cache of its own");
    }

    /// The logical size a `memory_breakdown` column reports is the same
    /// whether the graph and tier are heap or mapped - only which COLUMN it
    /// lands in moves. This is the mutation the design asks for: swap the
    /// backing and watch heap and mapped bytes trade places, not vanish or
    /// double.
    #[test]
    fn memory_breakdown_moves_bytes_between_columns_when_backing_swaps() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dim = 16;
        {
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                tmp.path(),
                dim,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0..200u64 {
                idx.insert(id, &vec![(id % 7) as f32; dim]).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
        }

        let heap = DiskVamanaIndex::open_with_tier_full(
            tmp.path(),
            QuantKind::TurboQuant { bits: 2 },
            false,
            false,
        )
        .unwrap()
        .memory_breakdown();
        let mapped = DiskVamanaIndex::open_with_tier_full(
            tmp.path(),
            QuantKind::TurboQuant { bits: 2 },
            true,
            true,
        )
        .unwrap()
        .memory_breakdown();

        assert!(heap.graph_heap > 0, "heap open reported no graph heap");
        assert_eq!(heap.graph_mapped, 0, "heap open reported graph as mapped");
        assert!(heap.quant_heap > 0, "heap open reported no quant heap");
        assert_eq!(heap.quant_mapped, 0, "heap open reported quant as mapped");

        assert_eq!(mapped.graph_heap, 0, "mapped open still charged graph heap");
        assert!(
            mapped.graph_mapped > 0,
            "mapped open reported no graph mapped"
        );
        // The tier cache file carries only the codes; scales/centroids/
        // boundaries/rotation stay heap regardless of the flag, so
        // quant_heap does not go to zero the way graph_heap does.
        assert!(
            mapped.quant_mapped > 0,
            "mapped open reported no quant mapped"
        );

        assert!(
            heap.graph_heap < mapped.graph_mapped,
            "a graph on the heap still pays for the links its rows do not have"
        );
        assert_eq!(
            heap.quant_heap + heap.quant_mapped,
            mapped.quant_heap + mapped.quant_mapped,
            "the quant tier's logical size moved, not just its column"
        );
        // Rows/versions/ids-to-row and the mutable delta never move with the
        // graph/tier backing - the swap must not disturb them.
        assert_eq!(heap.ids_versions_maps_heap, mapped.ids_versions_maps_heap);
        assert_eq!(heap.mutable_heap, mapped.mutable_heap);
        // The query cache's cost is a property of its configured budget and
        // dim, not of whether the graph or tier happen to be mapped - the
        // two backings must report the SAME row/entry cache heap.
        assert!(
            heap.query_cache_heap > 0,
            "the default budget cached nothing"
        );
        assert_eq!(heap.query_cache_heap, mapped.query_cache_heap);
    }

    /// A row cache reports the bytes it holds from the budget: its table from
    /// the start, then each row it holds, a replaced row no longer; the
    /// governor has the same figure. A zero budget makes no cache.
    #[test]
    fn row_cache_heap_is_its_table_and_its_rows_and_the_governor_agrees() {
        let dim = 32;
        let governor = QueryCacheGovernor::new(8 << 20);
        let mut cache =
            RowSlotCache::new(8 << 20, dim, &governor).expect("8 MiB fits rows at dim 32");
        let table = row_cache_admission::table_bytes(cache.slots.len()).unwrap() as u64;
        assert_eq!(cache.heap_bytes(), table);
        assert_eq!(cache.occupied_bytes(), 0);
        let row = |g: &Arc<QueryCacheGovernor>| {
            let credit =
                QueryCacheGovernor::try_reserve(g, row_cache_admission::row_bytes(dim) as u64);
            Arc::new(CachedRow {
                v: vec![0.0; dim],
                credit,
            })
        };
        let per_row = row_cache_admission::row_bytes(dim) as u64;
        let n = cache.slots.len() as VecId;
        cache.put(1, row(&governor));
        assert_eq!(cache.heap_bytes(), table + per_row);
        cache.put(1 + n, row(&governor));
        assert_eq!(cache.occupied_bytes(), per_row, "an eviction added a row");
        cache.put(2, row(&governor));
        assert_eq!(cache.occupied_bytes(), 2 * per_row);
        assert_eq!(governor.stats().used, cache.heap_bytes());
        assert_eq!(governor.stats().overwrites, 1);
        drop(cache);
        assert_eq!(governor.stats().used, 0);
        assert!(
            RowSlotCache::new(0, dim, &governor).is_none(),
            "a zero budget must disable the cache"
        );
    }

    /// The exported bound is what a segment's full cache holds: its table
    /// sized for every row, every row in it, on the governor.
    #[test]
    fn the_row_cache_bound_is_a_full_caches_credit() {
        for (dim, rows) in [(1usize, 1u64), (8, 37), (64, 1000)] {
            let bound = row_cache_bound(rows, dim).expect("fits");
            let governor = QueryCacheGovernor::new(u64::MAX);
            let mut cache = RowSlotCache::new(bound as usize, dim, &governor).expect("a cache");
            assert_eq!(
                cache.slots.len() as u64,
                rows,
                "dim {dim}: one slot per row"
            );
            for id in 0..rows as VecId {
                let credit = QueryCacheGovernor::try_reserve(
                    &governor,
                    row_cache_admission::row_bytes(dim) as u64,
                );
                cache.put(
                    id,
                    Arc::new(CachedRow {
                        v: vec![0.0; dim],
                        credit,
                    }),
                );
            }
            assert_eq!(governor.stats().used, bound, "dim {dim} rows {rows}");
        }
        assert_eq!(row_cache_bound(0, 64), Some(0));
        assert_eq!(row_cache_bound(u64::MAX, 1), None, "past a u64");
        assert_eq!(row_cache_bound(1, usize::MAX), None, "a row past a usize");
    }

    #[test]
    fn a_build_directory_belongs_to_one_job_and_is_removed_with_it() {
        let tmp = tempfile::TempDir::new().unwrap();
        let a = BuildDirGuard::create(tmp.path(), "consolidating").unwrap();
        let b = BuildDirGuard::create(tmp.path(), "consolidating").unwrap();
        assert_ne!(
            a.path, b.path,
            "two jobs of one kind share a staging directory"
        );
        std::fs::write(a.path.join("partial"), b"a").unwrap();
        std::fs::write(b.path.join("partial"), b"b").unwrap();
        let (pa, pb) = (a.path.clone(), b.path.clone());
        drop(a);
        assert!(!pa.exists(), "a job's staging outlived its guard");
        assert_eq!(
            std::fs::read(pb.join("partial")).unwrap(),
            b"b",
            "another job's staging was touched"
        );
        // A staging that is already gone is not an error to clean up.
        std::fs::remove_dir_all(&pb).unwrap();
        drop(b);
        // And a build for another directory is refused.
        let c = BuildDirGuard::create(tmp.path(), "flushing").unwrap();
        assert!(c.start(&tmp.path().join("elsewhere")).is_err());
    }

    use super::*;
    // Only the tests still reach for the V3 magic; importing it at module
    // level would be an unused import in a non-test build.
    use ordered_float::OrderedFloat;
    use wal::DELTA_WAL_V3_MAGIC;

    /// The route decision, pinned at its measured boundaries. The dead-fraction
    /// guard exists because its absence cost 407-475s per shard in production:
    /// a 39%-dead base took the patched route and lost to the rebuild, exactly
    /// where the delete-patch verdict said the bridge+re-prune regime loses
    /// (crossover 20-25%). 20% is inside the winning region, not on the edge.
    /// Only a consolidate sure to keep the base's edges reads its rows at
    /// random, and only where they can stay cached. Both ways find every row.
    #[test]
    fn a_consolidate_reads_rows_or_holds_codes_of_them() {
        const DIM: usize = 16;
        // A fifth of the base may be dead, and half of the result new.
        for (new, replaced, deleted, stay, coded) in [
            (0, 0, 0, true, false),
            (0, 0, 0, false, true),
            (400, 0, 0, true, false),
            (401, 0, 0, true, true),
            (40, 40, 40, true, false),
            (40, 40, 41, true, true),
        ] {
            let case = format!("{new} new, {replaced} replaced, {deleted} deleted, cached {stay}");
            let tmp = tempfile::tempdir().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(&tmp.path().join("v"), DIM, 64).unwrap();
            idx.set_auto_flush(false);
            let rows = random_vectors(801, DIM, 5);
            assert!(idx.consolidate_is_coded(), "{case}: an empty base");
            for id in 0..400 {
                idx.insert(id as u64, row(&rows, id as u32, DIM)).unwrap();
            }
            assert_eq!(idx.consolidate_read_bytes(), 0, "{case}");
            idx.consolidate().unwrap().expect_clean();
            for id in 400 - replaced..400 + new {
                idx.insert(id as u64, row(&rows, id as u32, DIM)).unwrap();
            }
            for id in 0..deleted as u64 {
                idx.delete(id).unwrap();
            }
            idx.set_rows_stay_cached(stay);
            assert_eq!(idx.consolidate_is_coded(), coded, "{case}");
            let read = if coded { 0 } else { idx.len() * DIM * 4 };
            assert_eq!(idx.consolidate_read_bytes(), read as u64, "{case}");
            idx.consolidate().unwrap().expect_clean();
            for id in deleted..400 + new {
                let found = idx.search(row(&rows, id as u32, DIM), 1).unwrap();
                assert_eq!(found[0].0, id as u64, "{case}");
            }
        }
    }

    #[test]
    fn fold_route_honours_the_measured_boundaries() {
        // Empty base: nothing to reuse.
        assert!(!route_from_shape(100, 0, 0));
        // Growth-only, healthy base: patched.
        assert!(route_from_shape(50_000, 100_000, 100_000));
        // New mass above the live base: full.
        assert!(!route_from_shape(150_000, 100_000, 100_000));
        // Dead fraction at the guard (20%): still patched.
        assert!(route_from_shape(10_000, 80_000, 100_000));
        // Just past it: full. This is the case that shipped slow.
        assert!(!route_from_shape(10_000, 79_000, 100_000));
        // The production incident's shape: 458k base rows, ~180k of them
        // rewritten and therefore dead (~39%). Must be full.
        assert!(!route_from_shape(180_000, 278_000, 458_000));
        // The same shape as one shard saw it.
        assert!(!route_from_shape(22_000, 34_000, 56_000));
    }

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    pub(super) fn random_vectors(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n * dim).map(|_| rng.random_range(-1.0..1.0)).collect()
    }

    /// Row `id` of a row-major store. A test helper: production code reads
    /// rows through [`VectorSource`].
    pub(super) fn row(vectors: &[f32], id: u32, dim: usize) -> &[f32] {
        let start = id as usize * dim;
        &vectors[start..start + dim]
    }

    pub(super) fn brute_force(vectors: &[f32], dim: usize, query: &[f32], k: usize) -> Vec<u64> {
        let n = vectors.len() / dim;
        let mut scored: Vec<(OrderedFloat<f32>, u64)> = (0..n)
            .map(|i| {
                (
                    OrderedFloat(Space::Cosine.distance(query, row(vectors, i as u32, dim))),
                    i as u64,
                )
            })
            .collect();
        scored.sort_unstable();
        scored.into_iter().take(k).map(|(_, id)| id).collect()
    }

    /// The kept set is decided by score and, on a tie, by the lower key -
    /// never by the order the candidates arrive in. A replay of the cut
    /// must reach the same set as production from rows
    /// gathered in a different order.
    #[test]
    fn keep_best_ignores_arrival_order_on_ties() {
        use rand::seq::SliceRandom;
        let base: Vec<(i32, u32)> = vec![(5, 7), (5, 2), (5, 9), (5, 4), (3, 1), (8, 6)];
        let mut rng = StdRng::seed_from_u64(1);
        for take in 0..=base.len() + 1 {
            let mut want = base.clone();
            want.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            want.truncate(take);
            want.sort_unstable();
            for _ in 0..200 {
                let mut cand = base.clone();
                cand.shuffle(&mut rng);
                keep_best(&mut cand, take);
                cand.sort_unstable();
                assert_eq!(cand, want, "take {take}");
            }
        }
    }

    /// End to end on an index where every row is the same vector: all proxy
    /// scores and all exact cosines tie, so both cuts fall inside a tie.
    /// The answer is the lowest ids, whatever order the filter's ids or the
    /// router's rows arrive in.
    #[test]
    fn scorers_break_ties_by_id_not_by_arrival_order() {
        use rand::seq::SliceRandom;
        let (n, dim, k, rerank) = (64usize, 16usize, 3usize, 5usize);
        let one = random_vectors(1, dim, 3);
        let vectors: Vec<f32> = one.iter().copied().cycle().take(n * dim).collect();
        let index = VamanaIndex::build(
            vectors,
            (0..n as u64).collect(),
            dim,
            &VamanaConfig::default(),
        );
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        drop(index);
        let disk = DiskVamanaIndex::open_with_tier(tmp.path(), QuantKind::TurboQuant { bits: 2 })
            .expect("open");
        let mut rng = StdRng::seed_from_u64(2);
        let mut ids: Vec<u64> = (0..n as u64).collect();
        let mut rows: Vec<VecId> = ids.iter().map(|id| disk.base.id_to_main_row[id]).collect();
        let want: Vec<u64> = (0..k as u64).collect();
        for _ in 0..50 {
            ids.shuffle(&mut rng);
            let mut got: Vec<u64> = disk
                .score_ids_quantized(&one, &ids, k, rerank)
                .unwrap()
                .into_iter()
                .map(|h| h.0)
                .collect();
            got.sort_unstable();
            assert_eq!(got, want, "id path");
            rows.shuffle(&mut rng);
            let mut got: Vec<u64> = disk
                .score_base_rows_quantized(&one, &rows, k, rerank)
                .unwrap()
                .0
                .into_iter()
                .map(|h| h.0)
                .collect();
            got.sort_unstable();
            assert_eq!(got, want, "row path");
        }
    }

    #[test]
    fn graph_file_roundtrip() {
        let dim = 16;
        let n = 300;
        let vectors = random_vectors(n, dim, 11);
        let ids: Vec<u64> = (0..n as u64).map(|i| i * 7 + 1).collect(); // non-trivial ids
        let index = VamanaIndex::build(vectors, ids.clone(), dim, &VamanaConfig::default());

        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();

        assert_eq!(disk.len(), index.len());
        assert_eq!(disk.dim(), dim);
        assert_eq!(disk.base.medoid, index.medoid);
        assert_eq!(disk.base.ids, ids);
        for (row, node) in index.nodes.iter().enumerate() {
            assert_eq!(
                disk.base.nodes.neighbors(row),
                node.slice(),
                "row {row}'s edges must survive the roundtrip"
            );
        }
    }

    /// Around every block edge, lists from empty to full come back as given,
    /// and the graph is charged for them and no more.
    #[test]
    fn a_compact_graph_keeps_every_list_and_no_spare_room() {
        for n in [
            0,
            1,
            NODE_BLOCK - 1,
            NODE_BLOCK,
            NODE_BLOCK + 1,
            3 * NODE_BLOCK,
        ] {
            for degree in [
                (|_| MAX_R) as fn(usize) -> usize,
                |_| 0,
                |row| row * 7 % (MAX_R + 1),
            ] {
                let lists: Vec<Vec<VecId>> = (0..n)
                    .map(|row| {
                        (0..degree(row))
                            .map(|k| (row * MAX_R + k) as VecId)
                            .collect()
                    })
                    .collect();
                let links: usize = lists.iter().map(Vec::len).sum();
                let graph = CompactNodes::build(n, links, |push| {
                    lists.iter().for_each(|list| push(list));
                    Ok(())
                })
                .unwrap();
                for (row, list) in lists.iter().enumerate() {
                    assert_eq!(graph.neighbors(row), list, "row {row} of {n}");
                }
                let blocks = n.div_ceil(NODE_BLOCK) * std::mem::size_of::<NodeBlock>();
                assert_eq!(graph.heap_bytes(), (links * 4 + blocks) as u64, "{n} rows");
            }
        }
    }

    // Range-filtered search over the disk index: every result honours [lo,hi],
    // recall matches a brute filtered top-k, and the attr column + zone-map
    // survive a save/reopen. ids == row so the range predicate is exact.
    #[test]
    fn disk_search_range() {
        let dim = 48;
        let n = 4000; // > RANGE_MIN so the zone-map path engages for a wide range
        let vectors = random_vectors(n, dim, 42);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();

        let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();
        let attr: Vec<u64> = (0..n as u64).collect(); // attr[row] = row = id
        disk.set_attr(&attr).unwrap();
        disk.build_ivf(0, 6).unwrap().expect_clean();

        let check = |d: &DiskVamanaIndex, lo: u64, hi: u64| {
            let mut rng = StdRng::seed_from_u64(9);
            let (mut hits, mut total) = (0usize, 0usize);
            for _ in 0..30 {
                let q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
                let got: Vec<u64> = d
                    .search_range(&q, lo, hi, 10, 80)
                    .unwrap()
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
                assert!(
                    got.iter().all(|&id| (lo..=hi).contains(&id)),
                    "result out of [{lo},{hi}]"
                );
                // brute filtered truth
                let mut truth: Vec<(f32, u64)> = (lo..=hi)
                    .map(|id| {
                        (
                            skeg_simd::cosine_f32(
                                &q,
                                &vectors[id as usize * dim..id as usize * dim + dim],
                            ),
                            id,
                        )
                    })
                    .collect();
                truth.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let want: std::collections::HashSet<u64> =
                    truth.iter().take(10).map(|&(_, id)| id).collect();
                hits += got.iter().filter(|id| want.contains(id)).count();
                total += want.len().min(10);
            }
            hits as f64 / total as f64
        };

        // Wide range (zone-map path) and narrow range (materialise path).
        assert!(check(&disk, 1000, 3500) >= 0.9, "wide-range recall");
        assert!(check(&disk, 100, 260) >= 0.9, "narrow-range recall");

        // Persistence: reopen must reload attr + rebuild the zone-map.
        drop(disk);
        let disk2 = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(disk2.attr.is_some(), "attr column must survive reopen");
        assert!(
            check(&disk2, 1000, 3500) >= 0.9,
            "wide-range recall after reopen"
        );
    }

    // RW disk index with a TurboQuant tier: the live write path (create -> insert
    // via delta -> consolidate) rebuilds a tq2 tier, the kind survives a reopen
    // (persisted in tier.kind), search recall holds, and the tier is leaner in RAM
    // than int8. This is "lean live writes": sub-int8 RAM WITHOUT a trained codebook.
    #[test]
    fn disk_rw_turboquant_tier() {
        let dim = 64;
        let n = 2000;
        let vectors = random_vectors(n, dim, 42);
        let tmp = tempfile::TempDir::new().unwrap();

        let mut tq = DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            dim,
            100,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        for id in 0..n {
            tq.insert(id as u64, row(&vectors, id as u32, dim)).unwrap();
        }
        tq.consolidate().unwrap().expect_clean();
        // tier.kind persisted: a fresh `open` (no explicit tier) rebuilds tq2.
        drop(tq);
        let tq = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(tq.len(), n, "all vectors live after RW tq build");

        let mut rng = StdRng::seed_from_u64(7);
        let mut hits = 0;
        let mut total = 0;
        for _ in 0..50 {
            let q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let want = brute_force(&vectors, dim, &q, 10);
            let got: Vec<u64> = tq
                .search(&q, 10)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            hits += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
        }
        let recall = hits as f64 / total as f64;
        assert!(
            recall >= 0.90,
            "tq2 RW recall@10 = {recall:.4} (target >= 0.90)"
        );

        // The tq2 tier (dim/4 bytes/vec) is leaner in RAM than int8 (dim bytes/vec).
        let i8dir = tmp.path().join("i8");
        let mut i8 =
            DiskVamanaIndex::create_empty_with_tier(&i8dir, dim, 100, QuantKind::Int8).unwrap();
        for id in 0..n {
            i8.insert(id as u64, row(&vectors, id as u32, dim)).unwrap();
        }
        i8.consolidate().unwrap().expect_clean();
        assert!(
            tq.resident_bytes() < i8.resident_bytes(),
            "tq2 RAM {} should be < int8 RAM {}",
            tq.resident_bytes(),
            i8.resident_bytes()
        );
    }

    #[test]
    fn disk_streaming_insert_searchable() {
        let dim = 48;
        let n = 400;
        let vectors = random_vectors(n, dim, 7);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();

        // A vector inserted after open lands in the delta and must be found.
        let newv: Vec<f32> = (0..dim)
            .map(|i| if i % 2 == 0 { 0.9 } else { -0.9 })
            .collect();
        disk.insert(9999, &newv).unwrap();
        assert_eq!(disk.len(), n + 1);
        assert_eq!(disk.delta_len(), 1);
        let hits = disk.search(&newv, 1).unwrap();
        assert_eq!(hits[0].0, 9999, "the freshly inserted vector must be found");
        assert!((hits[0].1 - 1.0).abs() < 1e-4);
        assert_eq!(disk.get(9999).unwrap().as_deref(), Some(newv.as_slice()));
    }

    #[test]
    fn disk_reopen_rejects_corrupt_framed_wal_record() {
        let tmp = tempfile::TempDir::new().unwrap();
        let wal_path = tmp.path().join(DELTA_LOG_FILE);
        {
            let mut disk = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
            disk.insert(7, &[1.0; 4]).unwrap();
            disk.insert(8, &[2.0; 4]).unwrap();
        }
        let mut wal = std::fs::read(&wal_path).unwrap();
        assert!(
            wal.starts_with(DELTA_WAL_V3_MAGIC),
            "new vector WALs are framed and versioned"
        );
        // Corrupt the first record; id 8 must not be silently skipped.
        wal[DELTA_WAL_V3_MAGIC.len() + 9] ^= 0x01;
        std::fs::write(wal_path, wal).unwrap();

        let Err(err) = DiskVamanaIndex::open(tmp.path()) else {
            panic!("corrupt framed WAL must refuse recovery");
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    // Insert past the L0 flush threshold so at least one run is built; returns
    // the corpus so callers can probe specific vectors.
    pub(super) fn fill_past_flush(disk: &mut DiskVamanaIndex, n: usize, dim: usize) -> Vec<f32> {
        let vectors = random_vectors(n, dim, 7);
        for id in 0..n {
            disk.insert(id as u64, &vectors[id * dim..(id + 1) * dim])
                .unwrap();
        }
        vectors
    }

    /// A flush that fires during the background window (delta reaching FLUSH)
    /// creates post-begin runs; finish discards their dirs and the WAL suffix
    /// replays them, so nothing is lost and no stale run dir survives.
    #[test]
    fn post_begin_flush_survives_finish() {
        let dim = 8;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        for i in 0..100u64 {
            idx.insert(i, &vec![0.1f32 + i as f32 * 1e-3; dim]).unwrap();
        }
        let job = idx.consolidate_begin().unwrap().expect("non-empty");
        // Enough post-begin inserts to cross FLUSH and mint a run mid-window.
        for i in 1000..(1000 + DiskVamanaIndex::FLUSH as u64 + 10) {
            idx.insert(i, &vec![0.2f32 + (i as f32) * 1e-6; dim])
                .unwrap();
        }
        assert!(idx.run_count() > 0, "a post-begin run exists");
        let built = job.build(tmp.path()).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        assert_eq!(
            idx.len(),
            100 + DiskVamanaIndex::FLUSH + 10,
            "folded + post-begin (replayed through the WAL suffix)"
        );
        assert!(
            idx.get(1000).unwrap().is_some(),
            "post-begin run content kept"
        );
    }

    /// A runs-only merge folds the runs into one, preserves the live set and the
    /// search result, and leaves the base untouched.
    #[test]
    fn runs_merge_folds_and_preserves_search() {
        let dim = 16;
        let n = 3 * DiskVamanaIndex::FLUSH; // several runs
        let vecs = random_vectors(n, dim, 21);
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        for (i, v) in vecs.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        // Scattered deletes across the runs.
        for id in (0..n as u64).step_by(7) {
            idx.delete(id).unwrap();
        }
        let live_before = idx.len();
        let runs_before = idx.run_count();
        assert!(
            runs_before >= 2,
            "need multiple runs to merge, got {runs_before}"
        );

        let job = idx.merge_runs_begin().unwrap().expect("runs to merge");
        let built = job.build(tmp.path()).unwrap();
        idx.merge_runs_finish(built).unwrap().expect_clean();

        assert_eq!(idx.run_count(), 1, "runs folded into one");
        assert_eq!(idx.len(), live_before, "live set unchanged by the merge");
        // Deleted ids stay gone; a surviving id self-matches.
        assert!(idx.get(0).unwrap().is_none(), "deleted id 0 stays gone");
        let survivor = 1u64; // 1 % 7 != 0
        assert!(idx.get(survivor).unwrap().is_some());
        let q = &vecs[survivor as usize * dim..(survivor as usize + 1) * dim];
        let hit = idx.search(q, 1).unwrap();
        assert_eq!(hit[0].0, survivor, "query returns its own vector as top-1");
    }

    // ── Off-thread flush (feat/off-thread-flush) ────────────────────────────

    /// Build a run of 128 rows, delete some, and return the doomed ids plus
    /// the live count the index must report from here on.
    pub(super) fn folded_fixture(
        dir: &Path,
        tier: QuantKind,
    ) -> (DiskVamanaIndex, Vec<u64>, usize) {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, 16, 64, tier).unwrap();
        idx.set_auto_flush(false);
        for id in 0..128u64 {
            idx.insert(id, &[id as f32; 16]).unwrap();
        }
        let built = idx.flush_begin().unwrap().unwrap().build(dir).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(idx.run_count(), 1);
        let doomed: Vec<u64> = (0..128).step_by(8).collect();
        for &id in &doomed {
            idx.delete(id).unwrap();
        }
        let live = idx.len();
        (idx, doomed, live)
    }

    /// The marker of the run at `run` swapped for an empty directory of its
    /// name: unlinking it fails for every user, root included, which a run
    /// directory without write permission does not. Returns the marker's
    /// bytes, for [`unstick_marker`].
    pub(super) fn stick_marker(run: &Path) -> Vec<u8> {
        let marker = run.join(RUN_OK_FILE);
        let bytes = std::fs::read(&marker).unwrap();
        std::fs::remove_file(&marker).unwrap();
        std::fs::create_dir(&marker).unwrap();
        bytes
    }

    /// The marker [`stick_marker`] took, back in place.
    pub(super) fn unstick_marker(run: &Path, bytes: &[u8]) {
        let marker = run.join(RUN_OK_FILE);
        std::fs::remove_dir(&marker).unwrap();
        std::fs::write(&marker, bytes).unwrap();
    }

    /// A WAL rewrite that fails must leave the previous WAL whole, and the
    /// index still writable.
    ///
    /// Rewriting the suffix with `std::fs::write`, which truncates in place,
    /// means a failure part-way through leaves a file that is neither the old
    /// content nor the new one, and the process carries on appending to it.
    /// And the rewrite comes right after publishing a new base generation,
    /// when the old WAL is the only remaining record of what the fold has
    /// deleted: half a WAL there is worse than either version of it.
    ///
    /// The failpoint is the same one the flush path uses: `replace_wal` writes
    /// through `delta.log.compact`, and a directory at that path cannot be
    /// created as a file.
    #[test]
    fn a_failed_wal_rewrite_leaves_the_previous_one_intact_and_appendable() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let (mut idx, doomed, live) = folded_fixture(tmp.path(), tier);
        let wal_before = std::fs::read(tmp.path().join(DELTA_LOG_FILE)).unwrap();
        assert!(
            !wal_before.is_empty(),
            "the fixture must have a WAL to protect"
        );

        std::fs::create_dir(tmp.path().join("delta.log.compact")).unwrap();
        let job = idx.consolidate_begin().unwrap().unwrap();
        let b = job.build(tmp.path()).unwrap();
        let outcome = idx.consolidate_finish(b).unwrap();
        assert!(
            outcome.cleanup_error().is_some(),
            "the fixture must actually fail the rewrite"
        );

        // Byte for byte: a truncate-in-place would have left a prefix.
        assert_eq!(
            std::fs::read(tmp.path().join(DELTA_LOG_FILE)).unwrap(),
            wal_before,
            "a failed rewrite must not have touched the WAL at all"
        );
        // And the handle it kept still works.
        idx.insert(9_999, &[1.0f32; 16]).unwrap();
        assert!(idx.get(9_999).unwrap().is_some());

        std::fs::remove_dir(tmp.path().join("delta.log.compact")).unwrap();
        drop(idx);
        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert!(
            re.get(9_999).unwrap().is_some(),
            "the row appended after the failed rewrite must survive a reopen"
        );
        for &id in &doomed {
            assert!(
                re.get(id).unwrap().is_none(),
                "id {id} was deleted before the fold and came back"
            );
        }
        assert_eq!(re.len(), live + 1);
    }

    /// After the WAL is replaced, appends must reach the file `delta.log`
    /// NAMES - even when the directory fsync that follows the rename fails.
    ///
    /// If `replace_wal` renamed, fsynced the directory with `?`, and only then
    /// installed the new handle, a failing fsync would return an error with
    /// the rename already done: `delta.log` would name the new inode while
    /// the process kept appending to the old one, now unlinked. Those writes
    /// would be acknowledged and invisible to every reopen. The epoch would
    /// not move either, so a fold building at that moment would compare offsets
    /// against a file that had been replaced under it.
    ///
    /// The failpoint: a directory with no READ permission still allows rename
    /// (write and execute), but `File::open` on it fails - which is exactly
    /// the fsync call and nothing else on this path.
    #[test]
    fn appends_after_a_wal_replacement_reach_the_named_file() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), 16, 64, tier).unwrap();
        idx.set_auto_flush(false);
        for id in 0..64u64 {
            idx.insert(id, &[id as f32; 16]).unwrap();
        }

        let saved = std::fs::metadata(tmp.path()).unwrap().permissions();
        std::fs::set_permissions(tmp.path(), PermissionsExt::from_mode(0o333)).unwrap();
        // A flush compacts the WAL, which is a replacement.
        let flushed = idx.flush_begin().unwrap().and_then(|j| {
            let b = j.build(tmp.path()).ok()?;
            Some(idx.flush_finish(b))
        });
        std::fs::set_permissions(tmp.path(), saved).unwrap();
        let _ = flushed;

        // Whatever that reported, the index is still open and accepting
        // writes. Those writes have to land in the file the directory names.
        for id in 900..920u64 {
            idx.insert(id, &[id as f32; 16]).unwrap();
        }
        drop(idx);

        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        for id in 900..920u64 {
            assert!(
                re.get(id).unwrap().is_some(),
                "id {id} was acknowledged after a WAL replacement and is not \
                 in the file delta.log names"
            );
        }
    }

    // ---- CURRENT: one pointer, one parser ----
    //
    // `CURRENT` decides which generation of base files is live. It is the
    // pivot the whole crash-safe swap turns on, so it has one parser. Readers
    // that each interpret it on their own would not agree: one interpolating
    // its contents into a path without looking at them, one parsing and
    // validating, one treating "unparseable" as "legacy layout" and picking
    // slot 0 - while the first already points somewhere else entirely.

    #[test]
    fn a_missing_current_is_the_legacy_layout_not_an_error() {
        // Stores written before generation slots existed have no CURRENT and
        // keep their base files flat. They must still open.
        let tmp = tempfile::TempDir::new().unwrap();
        assert_eq!(current_slot(tmp.path()).unwrap(), None);
        assert_eq!(base_dir(tmp.path()).unwrap(), tmp.path());
    }

    #[test]
    fn current_round_trips_both_slots() {
        let tmp = tempfile::TempDir::new().unwrap();
        for slot in [Slot::G0, Slot::G1] {
            set_current_slot(tmp.path(), slot).unwrap();
            assert_eq!(current_slot(tmp.path()).unwrap(), Some(slot));
            assert_eq!(
                base_dir(tmp.path()).unwrap(),
                tmp.path().join(slot.dir_name())
            );
        }
    }

    #[test]
    fn a_current_that_names_no_slot_is_an_error_not_a_guess() {
        // The three readers disagreed here, which is the whole point: a file
        // that exists but says nothing usable must not be silently read as
        // "legacy", because a legacy layout means the base is somewhere else.
        let tmp = tempfile::TempDir::new().unwrap();
        for bad in ["", "  ", "2", "-1", "banana", "0 1", "99999999999999999999"] {
            std::fs::write(tmp.path().join(CURRENT_FILE), bad).unwrap();
            let Err(err) = current_slot(tmp.path()) else {
                panic!("{bad:?} must not parse as a slot");
            };
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "for {bad:?}");
            assert!(
                base_dir(tmp.path()).is_err(),
                "base_dir must refuse {bad:?} too"
            );
        }
    }

    #[test]
    fn current_cannot_point_outside_the_index_directory() {
        // `dir.join(format!("g{s}"))` with an unvalidated `s`: "g" plus
        // "../../elsewhere" is `g../../elsewhere`, and the `..` after the
        // literal `g..` component escapes. Requires write access to the file -
        // the same threat model as a restored backup or a shared volume.
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(tmp.path().join(CURRENT_FILE), "../../elsewhere").unwrap();
        assert!(current_slot(tmp.path()).is_err());
        assert!(base_dir(tmp.path()).is_err());
    }

    #[test]
    fn a_trailing_newline_is_still_a_slot() {
        // What `set_current_slot` writes today has no newline, but an
        // operator inspecting a store with `echo 1 > CURRENT` produces one,
        // and that is not corruption.
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(tmp.path().join(CURRENT_FILE), "1\n").unwrap();
        assert_eq!(current_slot(tmp.path()).unwrap(), Some(Slot::G1));
    }

    #[test]
    fn the_install_target_is_always_the_other_slot() {
        // The swap writes the inactive slot and flips the pointer. If the
        // "other" of a slot were ever itself, an install would overwrite the
        // live base in place - which is the crash the slots exist to prevent.
        assert_eq!(Slot::G0.other(), Slot::G1);
        assert_eq!(Slot::G1.other(), Slot::G0);
        assert_ne!(Slot::G0.other(), Slot::G0);
        assert_ne!(Slot::G1.other(), Slot::G1);
    }

    #[test]
    fn a_successful_install_removes_the_superseded_slot() {
        let tmp = tempfile::TempDir::new().unwrap();
        let old = tmp.path().join(Slot::G0.dir_name());
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("old.marker"), b"old").unwrap();
        set_current_slot(tmp.path(), Slot::G0).unwrap();

        let built = tmp.path().join("built.tmp");
        std::fs::create_dir_all(&built).unwrap();
        std::fs::write(built.join("new.marker"), b"new").unwrap();

        assert!(matches!(
            install_base_generation(tmp.path(), &built).unwrap(),
            Installed::Certified { cleanup: None }
        ));

        assert_eq!(current_slot(tmp.path()).unwrap(), Some(Slot::G1));
        assert!(tmp.path().join(Slot::G1.dir_name()).exists());
        assert!(
            !old.exists(),
            "the superseded generation must be reclaimed after CURRENT flips"
        );
    }

    /// Write a graph file with a deliberately corrupt node region and try to
    /// open it both ways. Returns (`owned_result_is_err`, `mmap_result_is_err`).
    fn open_corrupt_both_ways(bad_degree: Option<u32>, dangling: bool) -> (bool, bool) {
        let dim = 8;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let n = 32usize;
        let vecs = random_vectors(n, dim, 81);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut nodes = vec![Node::new(); n];
        for (row, node) in nodes.iter_mut().enumerate() {
            let mut e = vec![((row + 1) % n) as VecId];
            if dangling && row == 0 {
                e.push(n as VecId + 500);
            }
            node.set(&e);
        }
        let g0 = tmp.path().join("g0");
        std::fs::create_dir_all(&g0).unwrap();
        write_tier(tmp.path(), tier).unwrap();
        write_graph_vmn(
            &g0.join(GRAPH_FILE),
            n as u32,
            dim,
            0,
            MAX_R,
            128,
            &ids,
            &nodes,
        )
        .unwrap();
        write_vectors_bin(
            &g0.join(VECTORS_FILE),
            &InMemoryVectorSource::new(vecs, dim),
        )
        .unwrap();
        set_current_slot(tmp.path(), Slot::G0).unwrap();
        write_framed_wal(&tmp.path().join(DELTA_LOG_FILE), &[]).unwrap();
        // Patch a degree straight into the file when asked: no writer API
        // would produce it, which is exactly the point.
        if let Some(d) = bad_degree {
            let path = g0.join(GRAPH_FILE);
            let mut bytes = std::fs::read(&path).unwrap();
            let node0 = HEADER_LEN + n * 8;
            bytes[node0..node0 + 4].copy_from_slice(&d.to_le_bytes());
            std::fs::write(&path, &bytes).unwrap();
        }
        let owned = DiskVamanaIndex::open_with_tier_full(tmp.path(), tier, false, false).is_err();
        let mapped = DiskVamanaIndex::open_with_tier_full(tmp.path(), tier, false, true).is_err();
        (owned, mapped)
    }

    /// The mmap route must refuse exactly what the in-RAM route refuses.
    /// Casting the node region without a validation pass would accept both
    /// shapes, and a corrupt file would walk straight into the search.
    #[test]
    fn mmap_open_refuses_the_same_corruption_as_the_owned_path() {
        let (owned, mapped) = open_corrupt_both_ways(None, true);
        assert!(owned, "owned path accepted a dangling edge");
        assert!(mapped, "mmap path accepted a dangling edge");

        let (owned, mapped) = open_corrupt_both_ways(Some(MAX_R as u32 + 7), false);
        assert!(owned, "owned path accepted degree > MAX_R");
        assert!(mapped, "mmap path accepted degree > MAX_R");
    }

    /// A corrupt degree must never make an adjacency read slice out of range:
    /// under `panic = "abort"` that is a dead server, and `check` - the tool
    /// you reach for precisely when a file is corrupt - must survive it.
    #[test]
    fn a_corrupt_degree_cannot_panic_a_neighbour_read() {
        let mut node = Node::new();
        node.set(&[1, 2, 3]);
        // Forge a degree past the array: the clamp in `slice` must hold.
        node.degree = MAX_R as u32 + 1000;
        assert_eq!(node.slice().len(), MAX_R, "slice must clamp to MAX_R");
        node.degree = u32::MAX;
        assert_eq!(node.slice().len(), MAX_R);
    }

    /// A crash mid base-swap (the new slot written but CURRENT not yet
    /// flipped) leaves the OLD generation live and intact - the torn-swap
    /// window the generation pointer closes.
    #[test]
    fn a_crash_before_the_pointer_flip_keeps_the_old_base() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        let vecs = random_vectors(300, dim, 55);
        for (id, v) in vecs.chunks_exact(dim).enumerate() {
            idx.insert(id as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        let base_before = idx.main_len();
        assert!(base_before >= 300);
        drop(idx);

        // Simulate a crash mid-swap: a half-built inactive slot exists, but
        // CURRENT still names the live one. `install`'s "remove a torn prior
        // attempt" clause and the untouched pointer must ignore it.
        let live = current_slot(tmp.path()).unwrap().expect("CURRENT written");
        // The other slot, named by the type rather than recomputed here with
        // a hand-rolled "if live == 0 { 1 } else { 0 }".
        let dead_dir = tmp.path().join(live.other().dir_name());
        std::fs::create_dir_all(&dead_dir).unwrap();
        std::fs::write(dead_dir.join(GRAPH_FILE), b"garbage").unwrap();

        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(re.main_len(), base_before, "reopen must serve the old base");
        for id in [0u64, 150, 299] {
            assert!(
                re.get(id).unwrap().is_some(),
                "id {id} lost across the torn swap"
            );
        }
    }

    // A crash between flush_begin and flush_finish loses nothing: the staged
    // batch's inserts are still in the WAL, so a reopen replays them.
    #[test]
    fn off_thread_flush_crash_before_finish_recovers() {
        let dim = 16;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            dim,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        let base = random_vectors(400, dim, 11);
        for (i, v) in base.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        let more = random_vectors(300, dim, 12);
        for (i, v) in more.chunks_exact(dim).enumerate() {
            idx.insert(400 + i as u64, v).unwrap();
        }
        let live = idx.len();
        let job = idx.flush_begin().unwrap().unwrap();
        let _built = job.build(tmp.path()).unwrap(); // built but NEVER finished
        drop(idx); // crash

        let re = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(re.len(), live, "live set recovered from the WAL");
        assert!(re.get(500).unwrap().is_some(), "a staged id recovered");
    }

    #[test]
    fn maintenance_working_set_is_conservative_and_shape_sensitive() {
        let dim = 64;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        idx.set_auto_flush(false);
        for id in 0..128 {
            idx.insert(id, &vec![id as f32; dim]).unwrap();
        }

        let flush = idx.maintenance_working_set_bytes(MaintenanceKind::Flush);
        let fold = idx.maintenance_working_set_bytes(MaintenanceKind::Consolidate);
        let row_f32 = 128_u64 * dim as u64 * 4;
        assert!(
            flush >= row_f32,
            "flush estimate missed its contiguous f32 copy"
        );
        assert!(
            fold >= row_f32,
            "the fold estimate missed the delta rows it shares"
        );

        idx.consolidate().unwrap().expect_clean();
        let patch = idx.maintenance_working_set_bytes(MaintenanceKind::DeletePatch);
        let ivf = idx.maintenance_working_set_bytes(MaintenanceKind::Ivf);
        assert!(patch > 0, "the patched graph is counted");
        assert!(ivf > 0, "the router's tables are counted");
    }

    /// The write path: insert, delete, versions, overwrite semantics.
    mod write {
        use super::*;

        /// A wrong dimension is a client mistake, not a reason to abort: a
        /// panic here takes down a shard thread that is serving every other
        /// vindex on it, so these two entry points return an error rather than
        /// assert.
        #[test]
        fn wrong_dimension_is_an_error_not_a_panic() {
            let dir = tempfile::TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-dim");
            let dim = 16;
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                dim,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.insert(1, &vec![0.5f32; dim]).unwrap();

            let short = idx.insert(2, &vec![0.5f32; dim - 1]).unwrap_err();
            assert_eq!(short.kind(), io::ErrorKind::InvalidInput);
            let long = idx.insert(3, &vec![0.5f32; dim + 1]).unwrap_err();
            assert_eq!(long.kind(), io::ErrorKind::InvalidInput);

            let bad_query = idx.search(&vec![0.5f32; dim + 4], 5).unwrap_err();
            assert_eq!(bad_query.kind(), io::ErrorKind::InvalidInput);

            // The index is still usable: the rejected calls changed nothing.
            assert!(idx.get(1).unwrap().is_some());
            assert_eq!(idx.search(&vec![0.5f32; dim], 5).unwrap().len(), 1);
        }

        #[test]
        fn disk_delete_tombstone_filtered() {
            let dim = 16;
            let n = 300;
            let vectors = random_vectors(n, dim, 2);
            let ids: Vec<u64> = (0..n as u64).collect();
            let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
            let tmp = tempfile::TempDir::new().unwrap();
            index.save(tmp.path()).unwrap();
            let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();

            assert!(disk.delete(42).unwrap(), "delete of a live id returns true");
            assert!(!disk.delete(42).unwrap(), "second delete returns false");
            assert_eq!(disk.len(), n - 1);
            let query = row(&vectors, 42, dim).to_vec();
            let hits = disk.search(&query, 10).unwrap();
            assert!(
                hits.iter().all(|&(id, _)| id != 42),
                "tombstoned id must not appear"
            );
            assert!(
                disk.get(42).unwrap().is_none(),
                "get of a deleted id -> None"
            );
        }

        #[test]
        fn disk_reopen_recovers_delta_via_wal() {
            let dim = 48;
            let n = 200;
            let vectors = random_vectors(n, dim, 3);
            let ids: Vec<u64> = (0..n as u64).collect();
            let index = VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default());
            let tmp = tempfile::TempDir::new().unwrap();
            index.save(tmp.path()).unwrap();

            // Open, stream-insert a vector and delete a main id, then drop the
            // index - the in-RAM delta is gone, only the WAL on disk remains.
            let v_a: Vec<f32> = (0..dim)
                .map(|i| if i % 3 == 0 { 0.8 } else { -0.2 })
                .collect();
            {
                let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();
                disk.insert(5000, &v_a).unwrap();
                assert!(disk.delete(7).unwrap());
                assert_eq!(disk.len(), n); // +1 insert, -1 delete
            }

            // Reopen: the WAL replay must restore the streamed insert and delete.
            let disk = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(disk.len(), n, "live count restored after WAL replay");
            assert_eq!(
                disk.get(5000).unwrap().as_deref(),
                Some(v_a.as_slice()),
                "streamed insert recovered from the WAL",
            );
            assert!(
                disk.get(7).unwrap().is_none(),
                "delete recovered from the WAL"
            );
            let hits = disk.search(&v_a, 1).unwrap();
            assert_eq!(hits[0].0, 5000, "the WAL-recovered vector is searchable");
        }

        #[test]
        fn disk_reopen_ignores_only_torn_framed_wal_tail() {
            let tmp = tempfile::TempDir::new().unwrap();
            let wal_path = tmp.path().join(DELTA_LOG_FILE);
            {
                let mut disk = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
                disk.insert(1, &[1.0; 4]).unwrap();
                disk.insert(2, &[2.0; 4]).unwrap();
            }
            let mut wal = std::fs::read(&wal_path).unwrap();
            assert!(wal.starts_with(DELTA_WAL_V3_MAGIC));
            wal.truncate(wal.len() - 3);
            std::fs::write(wal_path, wal).unwrap();

            let reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert!(
                reopened.get(1).unwrap().is_some(),
                "completed record survives"
            );
            assert!(reopened.get(2).unwrap().is_none(), "torn tail is ignored");
        }

        #[test]
        fn disk_insert_overwrite_returns_latest() {
            let dim = 16;
            let tmp = tempfile::TempDir::new().unwrap();
            let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            let v1 = vec![1.0f32; dim];
            let mut v2 = vec![-1.0f32; dim];
            v2[0] = 1.0;
            disk.insert(1, &v1).unwrap();
            disk.insert(1, &v2).unwrap(); // overwrite same id
            assert_eq!(disk.len(), 1, "an overwrite does not change the live count");
            assert_eq!(disk.get(1).unwrap(), Some(v2));
        }

        #[test]
        fn disk_delete_then_reinsert_resurrects() {
            let dim = 16;
            let tmp = tempfile::TempDir::new().unwrap();
            let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            let v = vec![0.5f32; dim];
            disk.insert(7, &v).unwrap();
            assert!(disk.delete(7).unwrap());
            assert_eq!(disk.len(), 0);
            disk.insert(7, &v).unwrap(); // resurrect a tombstoned id
            assert_eq!(disk.len(), 1);
            assert!(disk.get(7).unwrap().is_some());
        }

        #[test]
        fn disk_wal_tolerates_truncated_tail() {
            let dim = 12;
            let tmp = tempfile::TempDir::new().unwrap();
            {
                let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
                disk.insert(1, &vec![0.1f32; dim]).unwrap();
                disk.insert(2, &vec![0.2f32; dim]).unwrap();
            }
            // Simulate a crash mid-append: drop the last 5 bytes of the WAL.
            let log = tmp.path().join("delta.log");
            let bytes = std::fs::read(&log).unwrap();
            std::fs::write(&log, &bytes[..bytes.len() - 5]).unwrap();
            // Reopen: the intact record replays, the truncated one is dropped,
            // and crucially there is no panic.
            let disk = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert!(
                disk.get(1).unwrap().is_some(),
                "the intact WAL record replays"
            );
            assert!(
                disk.len() <= 2,
                "a truncated trailing record is skipped, not fatal"
            );
        }

        /// Writes that race the background build (inserts, deletes of snapshot ids,
        /// deletes of post-begin ids) must all survive the finish swap, in RAM and
        /// across a restart.
        #[test]
        fn writes_during_background_build_survive() {
            let dim = 16;
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            let vecs = random_vectors(200, dim, 7);
            for (i, v) in vecs.chunks_exact(dim).enumerate() {
                idx.insert(i as u64, v).unwrap();
            }
            let job = idx.consolidate_begin().unwrap().expect("non-empty");

            // Race the build: new inserts, a delete of a folded id, and an
            // insert-then-delete entirely inside the window.
            idx.insert(1000, &vec![0.25f32; dim]).unwrap();
            idx.insert(1001, &vec![0.35f32; dim]).unwrap();
            assert!(idx.delete(5).unwrap(), "folded id was live");
            idx.insert(1002, &vec![0.45f32; dim]).unwrap();
            assert!(idx.delete(1002).unwrap(), "post-begin id was live");

            let built = job.build(tmp.path()).unwrap();
            idx.consolidate_finish(built).unwrap().expect_clean();

            assert_eq!(idx.len(), 200 + 2 - 1, "200 folded + 2 new - 1 deleted");
            assert!(idx.get(1000).unwrap().is_some(), "post-begin insert kept");
            assert!(idx.get(1001).unwrap().is_some(), "post-begin insert kept");
            assert!(
                idx.get(5).unwrap().is_none(),
                "post-begin delete of folded id holds"
            );
            assert!(
                idx.get(1002).unwrap().is_none(),
                "insert+delete in window stays dead"
            );

            // The same must hold from disk alone (WAL suffix replay).
            drop(idx);
            let reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(reopened.len(), 201);
            assert!(reopened.get(1000).unwrap().is_some());
            assert!(reopened.get(5).unwrap().is_none());
            assert!(reopened.get(1002).unwrap().is_none());
        }

        /// Inserts, deletes, and flushes that race a background runs-merge all
        /// survive: the base/delta/WAL are untouched, so search precedence resolves
        /// everything.
        #[test]
        fn writes_during_runs_merge_survive() {
            let dim = 16;
            let n = 3 * DiskVamanaIndex::FLUSH;
            let vecs = random_vectors(n, dim, 22);
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            for (i, v) in vecs.chunks_exact(dim).enumerate() {
                idx.insert(i as u64, v).unwrap();
            }
            let live_before = idx.len();
            let job = idx.merge_runs_begin().unwrap().expect("runs to merge");

            // Race the build.
            idx.insert(90_000, &vec![0.11f32; dim]).unwrap();
            assert!(idx.delete(1).unwrap(), "delete a folded-in id"); // 1 % 7 != 0, was live
            idx.insert(90_001, &vec![0.22f32; dim]).unwrap();
            assert!(idx.delete(90_001).unwrap(), "insert+delete in the window");

            let built = job.build(tmp.path()).unwrap();
            idx.merge_runs_finish(built).unwrap().expect_clean();

            assert_eq!(
                idx.len(),
                live_before + 1 - 1,
                "one new live (90000), one folded id deleted"
            );
            assert!(idx.get(90_000).unwrap().is_some(), "post-begin insert kept");
            assert!(
                idx.get(1).unwrap().is_none(),
                "post-begin delete of a folded id holds"
            );
            assert!(
                idx.get(90_001).unwrap().is_none(),
                "insert+delete in window stays dead"
            );

            // Reopen: the merge is transient (no WAL touch); the WAL replays the full
            // history, so the live set is identical from disk alone.
            drop(idx);
            let re = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(re.len(), live_before);
            assert!(re.get(90_000).unwrap().is_some());
            assert!(re.get(1).unwrap().is_none());
        }

        /// Writes that race a background delete-patch survive, and the result is
        /// correct from disk alone after a reopen - the patch leaves runs/delta/WAL
        /// untouched, so the removed rows (tombstoned or run-shadowed) still replay.
        #[test]
        fn delete_patch_survives_race_and_reopen() {
            let dim = 16;
            let n = 300usize;
            let vecs = random_vectors(n, dim, 32);
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            for (i, v) in vecs.chunks_exact(dim).enumerate() {
                idx.insert(i as u64, v).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            for id in (0..n as u64).step_by(5) {
                idx.delete(id).unwrap(); // dead-at-begin base rows
            }
            let live_before = idx.len();

            let job = idx
                .delete_patch_begin()
                .unwrap()
                .expect("dead rows to reclaim");
            // Race the off-thread build.
            idx.insert(90_000, &vec![0.11f32; dim]).unwrap(); // new live
            assert!(idx.delete(1).unwrap(), "delete a survivor mid-patch"); // 1 % 5 != 0
            idx.insert(90_001, &vec![0.22f32; dim]).unwrap();
            assert!(idx.delete(90_001).unwrap(), "insert+delete in the window");
            let built = job.build(tmp.path()).unwrap();
            idx.delete_patch_finish(built).unwrap().expect_clean();

            // +1 (90000 live), -1 (id 1 deleted). Deletes of already-dead rows n/a.
            assert_eq!(idx.len(), live_before + 1 - 1);
            assert!(idx.get(90_000).unwrap().is_some(), "post-begin insert kept");
            assert!(
                idx.get(1).unwrap().is_none(),
                "post-begin delete of a survivor holds"
            );
            assert!(
                idx.get(90_001).unwrap().is_none(),
                "insert+delete in window stays dead"
            );
            assert!(idx.get(0).unwrap().is_none(), "pre-begin delete stays gone");

            // Reopen from disk: base is patched, WAL replays the full history.
            drop(idx);
            let re = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(re.len(), live_before, "live count identical from disk");
            assert!(re.get(90_000).unwrap().is_some());
            assert!(re.get(1).unwrap().is_none());
            assert!(re.get(0).unwrap().is_none());
            let survivor = 2u64;
            assert!(
                re.get(survivor).unwrap().is_some(),
                "a survivor is still present"
            );
        }

        // Inserts, deletes, and re-inserts that race the off-thread flush all resolve
        // correctly (delta > flushing > run precedence), and a reopen from disk gives
        // the same live set (the WAL was never truncated by the flush).
        #[test]
        fn writes_during_off_thread_flush_survive() {
            let dim = 16;
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                tmp.path(),
                dim,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            let base = random_vectors(500, dim, 9);
            for (i, v) in base.chunks_exact(dim).enumerate() {
                idx.insert(i as u64, v).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            let more = random_vectors(300, dim, 10);
            for (i, v) in more.chunks_exact(dim).enumerate() {
                idx.insert(500 + i as u64, v).unwrap();
            }
            let live = idx.len();

            let job = idx.flush_begin().unwrap().unwrap();
            idx.insert(9000, &vec![0.5f32; dim]).unwrap(); // new
            assert!(idx.delete(500).unwrap(), "delete a staged id"); // 500 is staged
            idx.insert(501, &vec![0.7f32; dim]).unwrap(); // overwrite a staged id
            let built = job.build(tmp.path()).unwrap();
            idx.flush_finish(built).unwrap().expect_clean();

            assert!(idx.get(9000).unwrap().is_some(), "post-begin insert kept");
            assert!(idx.get(500).unwrap().is_none(), "deleted staged id gone");
            assert_eq!(
                idx.get(501).unwrap().unwrap(),
                vec![0.7f32; dim],
                "re-insert wins over run"
            );
            assert_eq!(idx.len(), live + 1 - 1, "one new, one deleted");

            drop(idx);
            let re = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(re.len(), live, "same live set from disk");
            assert!(re.get(9000).unwrap().is_some());
            assert!(re.get(500).unwrap().is_none());
            assert_eq!(re.get(501).unwrap().unwrap(), vec![0.7f32; dim]);
        }

        #[test]
        fn aborting_a_flush_restores_staging_without_overwriting_newer_writes() {
            let dim = 16;
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            idx.set_auto_flush(false);
            idx.insert(1, &vec![1.0; dim]).unwrap();
            idx.insert(2, &vec![2.0; dim]).unwrap();

            let failed_job = idx.flush_begin().unwrap().expect("flush starts");
            idx.insert(1, &vec![10.0; dim]).unwrap();
            idx.delete(2).unwrap();
            idx.insert(3, &vec![3.0; dim]).unwrap();
            drop(failed_job);

            assert_eq!(idx.get(1).unwrap().unwrap(), vec![10.0; dim]);
            assert!(idx.get(2).unwrap().is_none());
            assert_eq!(idx.get(3).unwrap().unwrap(), vec![3.0; dim]);
            assert_eq!(idx.len(), 2);
            assert!(
                idx.flush_begin().unwrap().is_some(),
                "the restored delta must be flushable again"
            );
        }

        // set_auto_flush(false) stops the inline flush; the default keeps it.
        #[test]
        fn set_auto_flush_off_disables_inline_flush() {
            let dim = 16;
            let n = DiskVamanaIndex::FLUSH + 500;
            let vecs = random_vectors(n, dim, 13);
            let tmp0 = tempfile::TempDir::new().unwrap();
            let mut off = DiskVamanaIndex::create_empty(tmp0.path(), dim, 64).unwrap();
            off.set_auto_flush(false);
            for (i, v) in vecs.chunks_exact(dim).enumerate() {
                off.insert(i as u64, v).unwrap();
            }
            assert_eq!(off.run_count(), 0, "auto_flush off => no inline flush");
            assert!(
                off.delta_len() >= DiskVamanaIndex::FLUSH,
                "delta grew past FLUSH"
            );

            let tmp1 = tempfile::TempDir::new().unwrap();
            let mut on = DiskVamanaIndex::create_empty(tmp1.path(), dim, 64).unwrap();
            for (i, v) in vecs.chunks_exact(dim).enumerate() {
                on.insert(i as u64, v).unwrap();
            }
            assert!(on.run_count() >= 1, "default auto_flush flushes inline");
        }
    }
}

#[cfg(all(test, not(feature = "bench-jemalloc")))]
mod current_copy {
    use super::*;

    /// The resolver stops at the layer that answers: a copy in the delta, in
    /// the rows of a flush in flight, or a tombstone, never costs a look at
    /// the runs; a copy in a run costs exactly one.
    #[test]
    fn layers_below_the_current_copy_are_not_looked_up() {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-current-copy");
        let mut idx = DiskVamanaIndex::create_empty(&vdir, 4, 64).unwrap();
        idx.set_auto_flush(false);
        for id in 0..4_u64 {
            idx.insert(id, &[id as f32 + 1.0, 1.0, 0.0, 0.0]).unwrap();
        }
        let job = idx.flush_begin().unwrap().unwrap();
        idx.flush_finish(job.build(&vdir).unwrap())
            .unwrap()
            .expect_clean();
        idx.insert(10, &[1.0; 4]).unwrap();
        let job = idx.flush_begin().unwrap().unwrap();
        idx.insert(11, &[2.0; 4]).unwrap();
        idx.delete(2).unwrap();
        run_probes::take();
        for (id, runs_asked) in [(11_u64, 0), (10, 0), (2, 0), (1, 1), (99, 1)] {
            assert!(
                idx.current(id).is_some() != (id == 2 || id == 99),
                "id {id}: fixture"
            );
            assert_eq!(run_probes::take(), runs_asked, "id {id}: runs asked");
        }
        drop(job);
    }
}
