// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Building the graph: the greedy walk, the robust prune, the concurrent
//! insert and the connectivity repair that follows a fold.
//!
//! Extracted from `vamana.rs` unchanged. `Node`, `MAX_R` and `dist` stayed in
//! the parent on purpose: with 61, 35 and 24 uses across the module they are
//! its vocabulary, not this algorithm's private business.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ahash::AHashSet;
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::source::VectorSource;
use crate::visited::VisitedBitset;

use super::{
    EarlyTerm, Int8WalkProxy, MAX_R, Node, NodeBacking, PatchBase, VamanaConfig, VamanaIndex,
    VecId, top_k_signature,
};
use crate::{BuildMetric, Space};

/// Bounded sorted candidate list for `GreedySearch`: keeps the `capacity`
/// entries closest to the target, ascending by distance, with a cursor over
/// the not-yet-expanded ones.
pub(super) struct SearchList {
    items: SmallVec<[(f32, VecId, bool); 256]>,
    capacity: usize,
    next_unvisited: usize,
}

impl SearchList {
    fn new(capacity: usize) -> Self {
        Self {
            items: SmallVec::with_capacity(capacity + 1),
            capacity,
            next_unvisited: 0,
        }
    }

    /// Insert `(dist, id)` if it improves the list. Caller dedups ids.
    fn insert(&mut self, dist: f32, id: VecId) {
        let pos = self.items.partition_point(|&(d, _, _)| d < dist);
        if pos >= self.capacity {
            return;
        }
        self.items.insert(pos, (dist, id, false));
        if self.items.len() > self.capacity {
            self.items.truncate(self.capacity);
        }
        if pos <= self.next_unvisited {
            self.next_unvisited = pos;
        }
    }

    /// Closest not-yet-expanded entry; marks it expanded.
    fn pop_next_unvisited(&mut self) -> Option<(f32, VecId)> {
        while self.next_unvisited < self.items.len() {
            let i = self.next_unvisited;
            self.next_unvisited += 1;
            if !self.items[i].2 {
                self.items[i].2 = true;
                return Some((self.items[i].0, self.items[i].1));
            }
        }
        None
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (f32, VecId)> + '_ {
        self.items.iter().map(|&(d, id, _)| (d, id))
    }
}

/// Greedy graph walk from `entry`. `dist_to_query(id)` is the distance of node
/// `id` to the implicit query (f32-exact in the build and the in-memory
/// search, quantized on disk); `neighbors(id)` yields a node's out-edges
/// (a direct slice read for a finished graph, a brief lock during the
/// concurrent build).
///
/// `visited` and `seen` are caller-owned scratch sets: the build reuses one
/// pair across every point a worker inserts (see [`BuildScratch`]) so a
/// rebuild does not allocate them per node. Both are cleared on entry.
/// Returns the bounded result list (ascending by distance); on return
/// `visited` holds the expanded nodes - the candidate pool for `robust_prune`.
///
/// If `trace` is `Some`, each node id is pushed to it in expansion order -
/// the graph access sequence, used by the cache-locality analysis.
///
/// Primitive gate passed 6.20x vs `AHashSet`: `visited`/`seen` are
/// [`VisitedBitset`] - bit-packed `N/64` bytes. The walk's access pattern
/// (~6400 `test_and_set` per query) is ~6x faster than `AHashSet` with mirrored
/// semantics (insert -> `test_and_set`; `true` means "already present").
#[allow(clippy::too_many_arguments)] // 8 args is the price of generic closures + scratch buffers
pub(super) fn greedy_search<D, N>(
    seeds: &[VecId],
    list_size: usize,
    early_term: Option<EarlyTerm>,
    dist_to_query: D,
    neighbors: N,
    admit: Option<&dyn Fn(VecId) -> bool>,
    visited: &mut VisitedBitset,
    seen: &mut VisitedBitset,
    mut trace: Option<&mut Vec<VecId>>,
) -> SearchList
where
    D: Fn(VecId) -> f32,
    N: Fn(VecId) -> SmallVec<[VecId; MAX_R]>,
{
    let mut list = SearchList::new(list_size.max(1));
    visited.clear();
    seen.clear();

    // Seed the frontier from every entry point. A plain search passes one
    // (the medoid); a filtered search passes points drawn from the matching set
    // so the walk starts inside the matching region, not only at the centre.
    //
    // `admit` (filtered search only) gates which nodes may enter the list: only
    // matching nodes are kept and expanded, so the walk explores the matching
    // subgraph and a far matching cluster is not evicted by near non-matching
    // nodes. Edges are still followed through `neighbors`; non-matching nodes
    // are simply never admitted as candidates.
    for &s in seeds {
        if !seen.test_and_set(s) && admit.is_none_or(|a| a(s)) {
            list.insert(dist_to_query(s), s);
        }
    }

    // Early-termination: track top-k signature stability across expansions.
    let mut last_sig: u64 = 0;
    let mut stable_count: usize = 0;

    while let Some((_, cur)) = list.pop_next_unvisited() {
        if visited.test_and_set(cur) {
            continue;
        }
        if let Some(t) = trace.as_deref_mut() {
            t.push(cur);
        }
        for nbr in neighbors(cur) {
            if seen.test_and_set(nbr) {
                continue;
            }
            if admit.is_none_or(|a| a(nbr)) {
                list.insert(dist_to_query(nbr), nbr);
            }
        }
        if let Some(et) = early_term {
            let sig = top_k_signature(&list, et.k);
            if sig == last_sig {
                stable_count += 1;
                if stable_count >= et.window {
                    break;
                }
            } else {
                stable_count = 0;
                last_sig = sig;
            }
        }
    }
    list
}

/// `RobustPrune`: from `candidates` (distances measured to `p`), select up to
/// `r` out-neighbors for `p`. A candidate `v` is dropped once a closer-picked
/// neighbour `p*` satisfies `alpha * d(p*, v) <= d(p, v)` - then the edge
/// `p -> v` is redundant because the walk reaches `v` through `p*`.
fn robust_prune(
    p: VecId,
    candidates: &mut Vec<(f32, VecId)>,
    alpha: f32,
    r: usize,
    source: &dyn VectorSource,
    metric: &BuildMetric,
) -> SmallVec<[VecId; MAX_R]> {
    candidates.retain(|&(_, id)| id != p);
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut result: SmallVec<[VecId; MAX_R]> = SmallVec::new();
    let mut cursor = 0;
    while cursor < candidates.len() && result.len() < r {
        let (_, p_star) = candidates[cursor];
        result.push(p_star);
        cursor += 1;

        let mut write = cursor;
        for read in cursor..candidates.len() {
            let (d_pv, v) = candidates[read];
            if v == p_star {
                continue;
            }
            let d_star = metric.distance(source, p_star, v);
            if alpha * d_star > d_pv {
                candidates[write] = (d_pv, v);
                write += 1;
            }
        }
        candidates.truncate(write);
    }
    result
}

/// The graph of a disk rebuild: the exact-f32 build.
pub(super) fn build_disk_graph(
    rows: Box<dyn VectorSource>,
    ids: Vec<u64>,
    config: &VamanaConfig,
) -> VamanaIndex {
    VamanaIndex::build_from_source(rows, ids, config)
}

/// [`build_disk_graph`] that gives up once `stop` is set: `None` then, and
/// the points not yet inserted are never searched for.
pub(super) fn build_disk_graph_until(
    rows: Box<dyn VectorSource>,
    ids: Vec<u64>,
    config: &VamanaConfig,
    stop: &std::sync::atomic::AtomicBool,
) -> Option<VamanaIndex> {
    VamanaIndex::build_until(rows, ids, config, stop)
}

/// Fold the base, runs, and delta into one graph WITHOUT rebuilding the base.
///
/// The from-scratch build runs two full passes over every node, each a greedy
/// search from the medoid, which is why a fold costs O(live) and grows
/// superlinearly with the index. But the base already has a good graph over the
/// very same points, and this reuses it, the way `patch_graph` already does for
/// deletes in production:
///
///   - a surviving base row whose neighbours all survived keeps its edges
///     verbatim, just remapped to new rows: zero distance computations;
///   - one that lost a neighbour bridges through the dead neighbour's own
///     surviving edges, then re-prunes, exactly the delete-patch repair;
///   - a genuinely new row (delta or run) is inserted with the same
///     greedy+prune+back-edge primitive the build uses per point, entering from
///     the medoid.
///
/// Cost tracks what changed: O(kept) is a remap, O(bridged) a local re-prune,
/// O(new) an insert each. The single pass at `alpha2` for repairs and inserts
/// is the shape the delete-patch verdict and the June incremental-insert work
/// both validated at full recall; alpha below 1 under churn is the documented
/// way to degrade a graph slowly.
///
/// `patch_connectivity` runs at the end, unconditionally: an insert-only graph
/// mutation cannot strand a node, but a bridge can, and a stranded node is a
/// silent recall loss.
pub(super) fn build_patched_graph(
    patch: PatchBase,
    src: Box<dyn VectorSource>,
    ids: Vec<u64>,
    base_origin: &[u32],
    cfg: &VamanaConfig,
) -> VamanaIndex {
    let n_new = ids.len() as u32;
    let dim = src.dim();
    let rows = &*src;
    let metric = &cfg.space.build_metric(rows, n_new);

    // Old base row -> new row (u32::MAX = did not survive).
    let mut remap = vec![u32::MAX; patch.rows];
    for (new_row, &orow) in base_origin.iter().enumerate() {
        if orow != u32::MAX {
            remap[orow as usize] = new_row as u32;
        }
    }
    let medoid =
        if (patch.medoid as usize) < remap.len() && remap[patch.medoid as usize] != u32::MAX {
            remap[patch.medoid as usize]
        } else {
            approximate_medoid(rows, n_new, cfg.medoid_sample, cfg.seed, metric)
        };

    // Surviving base rows first: verbatim remap, or bridge+re-prune where a
    // neighbour died. Each row writes only its own node, so this is a plain
    // parallel map, no locks.
    let repaired: Vec<(Node, bool)> = (0..n_new as usize)
        .into_par_iter()
        .map(|new_row| {
            let orow = base_origin[new_row];
            if orow == u32::MAX {
                return (Node::new(), false);
            }
            let out = patch.adj.neighbors(orow as usize);
            let all_live = out.iter().all(|&w| remap[w as usize] != u32::MAX);
            let mut node = Node::new();
            if all_live {
                let mapped: SmallVec<[VecId; MAX_R]> =
                    out.iter().map(|&w| remap[w as usize]).collect();
                node.set(&mapped);
                return (node, false);
            }
            let mut cand: AHashSet<VecId> = AHashSet::new();
            for &w in out {
                if remap[w as usize] != u32::MAX {
                    cand.insert(remap[w as usize]);
                } else {
                    for &x in patch.adj.neighbors(w as usize) {
                        if x != orow && remap[x as usize] != u32::MAX {
                            cand.insert(remap[x as usize]);
                        }
                    }
                }
            }
            let mut scored: Vec<(f32, VecId)> = cand
                .iter()
                .map(|&c| (metric.distance(rows, new_row as u32, c), c))
                .collect();
            let picked = robust_prune(new_row as u32, &mut scored, cfg.alpha2, cfg.r, rows, metric);
            node.set(&picked);
            (node, true)
        })
        .collect();
    let bridged = repaired.iter().filter(|&&(_, b)| b).count();
    let graph: Vec<Mutex<Node>> = repaired.into_iter().map(|(n, _)| Mutex::new(n)).collect();

    // New rows: the build's own per-point insert, shuffled so concurrent
    // inserts spread across the per-node locks instead of marching in order.
    let mut new_points: Vec<VecId> = base_origin
        .iter()
        .enumerate()
        .filter(|&(_, &o)| o == u32::MAX)
        .map(|(i, _)| i as u32)
        .collect();
    let inserted = new_points.len();
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    new_points.shuffle(&mut rng);
    let cap = n_new as usize;
    new_points.par_iter().for_each_init(
        || BuildScratch::with_capacity(cap),
        |scratch, &pt| {
            insert_point_concurrent(
                &graph,
                rows,
                &[medoid],
                pt,
                cfg.alpha2,
                cfg.r,
                cfg.l_build,
                scratch,
                None,
                metric,
            );
        },
    );

    let mut nodes: Vec<Node> = graph.into_iter().map(Mutex::into_inner).collect();
    patch_connectivity(&mut nodes, rows, n_new, medoid, cfg.r, metric);
    tracing::info!(
        "patched fold: {} rows kept verbatim, {bridged} bridged, {inserted} inserted",
        n_new as usize - bridged - inserted,
    );
    VamanaIndex {
        dim,
        n: n_new,
        vectors: src,
        ids,
        nodes,
        medoid,
        r: cfg.r,
        l_search: cfg.l_search,
        space: cfg.space,
    }
}

/// The build configuration for one index's graphs: its build width, its
/// space, and its own `L` for the header, so a rewrite of the base keeps the
/// `L` the index was created with instead of the default. Measured before
/// this argument existed: the first consolidate put every index back to 100.
/// `SKEG_L_BUILD` overrides the width, for benchmarks.
pub(super) fn disk_build_config(l_search: usize, space: Space, l_build: usize) -> VamanaConfig {
    let mut cfg = VamanaConfig {
        l_build,
        l_search,
        space,
        ..Default::default()
    };
    if let Some(l) = std::env::var("SKEG_L_BUILD")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&l| (1..=super::MAX_L_BUILD).contains(&l))
    {
        cfg.l_build = l;
    }
    cfg
}

/// Random `R`-regular directed graph - the build's starting point.
pub(super) fn init_random_graph<'a>(
    nodes: impl Iterator<Item = &'a mut Node>,
    n: u32,
    r: usize,
    seed: u64,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let target = r.min(n.saturating_sub(1) as usize);
    for (i, node) in (0..n).zip(nodes) {
        let mut chosen: SmallVec<[VecId; MAX_R]> = SmallVec::new();
        while chosen.len() < target {
            let c = rng.random_range(0..n);
            if c != i && !chosen.contains(&c) {
                chosen.push(c);
            }
        }
        node.set(&chosen);
    }
}

/// Approximate medoid: the sampled point with the smallest summed distance to
/// the rest of the sample. Exact medoid is O(N^2).
pub(super) fn approximate_medoid(
    source: &dyn VectorSource,
    n: u32,
    sample_size: usize,
    seed: u64,
    metric: &BuildMetric,
) -> VecId {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x9E37_79B9);
    let mut all: Vec<VecId> = (0..n).collect();
    all.shuffle(&mut rng);
    let sample = &all[..sample_size.min(n as usize)];

    let mut best = sample[0];
    let mut best_sum = f32::INFINITY;
    for &cand in sample {
        let mut sum = 0.0f32;
        for &other in sample {
            if other != cand {
                sum += metric.distance(source, cand, other);
            }
        }
        if sum < best_sum {
            best_sum = sum;
            best = cand;
        }
    }
    best
}

/// Copy a node's out-edges out from under its lock.
fn locked_neighbors(graph: &[Mutex<Node>], id: VecId) -> SmallVec<[VecId; MAX_R]> {
    graph[id as usize].lock().slice().iter().copied().collect()
}

pub(super) static BUILD_WALK_NS: AtomicU64 = AtomicU64::new(0);

pub(super) static BUILD_PRUNE_NS: AtomicU64 = AtomicU64::new(0);

pub(super) static BUILD_BACKEDGE_NS: AtomicU64 = AtomicU64::new(0);

/// Cumulative `(greedy walk, robust-prune, back-edge)` nanoseconds across all
/// worker threads since the last [`reset_build_phase_times`]. A build
/// profiling hook; the counters are process-global.
#[must_use]
pub fn build_phase_times_ns() -> (u64, u64, u64) {
    (
        BUILD_WALK_NS.load(Ordering::Relaxed),
        BUILD_PRUNE_NS.load(Ordering::Relaxed),
        BUILD_BACKEDGE_NS.load(Ordering::Relaxed),
    )
}

/// Reset the build-phase counters read by [`build_phase_times_ns`].
pub fn reset_build_phase_times() {
    BUILD_WALK_NS.store(0, Ordering::Relaxed);
    BUILD_PRUNE_NS.store(0, Ordering::Relaxed);
    BUILD_BACKEDGE_NS.store(0, Ordering::Relaxed);
}

/// Per-worker scratch for the parallel build, reused across every point a
/// rayon task inserts so a rebuild does not allocate fresh sets and vectors
/// per node. `rayon::for_each_init` hands one to each task. Every field is
/// cleared at its point of use, so reuse is bit-identical to a fresh
/// allocation - this is a pure allocation-churn optimisation.
///
/// It also carries per-worker phase timers, flushed to the global counters
/// on drop (build profiling, build-optimization gate).
pub(super) struct BuildScratch {
    /// Nodes expanded by the greedy walk - the candidate pool for pruning.
    visited: VisitedBitset,
    /// Nodes ever added to the search list - the walk's dedup set.
    seen: VisitedBitset,
    /// `(distance, id)` candidates passed to `robust_prune` for `p`.
    candidates: Vec<(f32, VecId)>,
    /// `(distance, id)` scratch for a back-edge re-prune.
    back: Vec<(f32, VecId)>,
    /// Nanoseconds this worker spent in the greedy walk / prune / back-edge.
    pub(super) walk_ns: u64,
    pub(super) prune_ns: u64,
    pub(super) backedge_ns: u64,
}

impl BuildScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            visited: VisitedBitset::new(n),
            seen: VisitedBitset::new(n),
            candidates: Vec::new(),
            back: Vec::new(),
            walk_ns: 0,
            prune_ns: 0,
            backedge_ns: 0,
        }
    }
}

/// Insert one point concurrently: greedy-search for candidates, prune to the
/// out-neighbour set, propagate back-edges. Each graph access takes a brief
/// per-node lock; `robust_prune` touches only the (immutable) vectors. A
/// greedy walk may see a slightly stale graph - accepted by the Vamana paper,
/// it does not break the invariants.
///
/// `scratch` is reused across calls on the same worker; it is cleared as it
/// is filled, so the result is identical to a fresh allocation per point.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn insert_point_concurrent(
    graph: &[Mutex<Node>],
    source: &dyn VectorSource,
    entry: &[VecId],
    p: VecId,
    alpha: f32,
    r: usize,
    l_build: usize,
    scratch: &mut BuildScratch,
    proxy: Option<&Int8WalkProxy>,
    metric: &BuildMetric,
) {
    let t_walk = Instant::now();
    // The walk only steers which candidates reach the prune; with the proxy
    // it ranks by the int8 dot, and the prune below re-scores in f32 either
    // way, so edge quality is decided on exact distances.
    match proxy {
        Some(px) => greedy_search(
            entry,
            l_build,
            None, // build: never early-terminate (full candidate pool for prune)
            |id| px.dist(p, id),
            |id| locked_neighbors(graph, id),
            None, // build: no filter admission
            &mut scratch.visited,
            &mut scratch.seen,
            None,
        ),
        None => greedy_search(
            entry,
            l_build,
            None, // build: never early-terminate (full candidate pool for prune)
            |id| metric.distance(source, p, id),
            |id| locked_neighbors(graph, id),
            None, // build: no filter admission
            &mut scratch.visited,
            &mut scratch.seen,
            None,
        ),
    };
    scratch.walk_ns += t_walk.elapsed().as_nanos() as u64;

    let t_prune = Instant::now();
    scratch.candidates.clear();
    scratch.candidates.extend(
        scratch
            .visited
            .iter()
            .filter(|&id| id != p)
            .map(|id| (metric.distance(source, p, id), id)),
    );
    for nbr in locked_neighbors(graph, p) {
        if nbr != p && !scratch.candidates.iter().any(|&(_, id)| id == nbr) {
            scratch
                .candidates
                .push((metric.distance(source, p, nbr), nbr));
        }
    }

    let new_neighbors = robust_prune(p, &mut scratch.candidates, alpha, r, source, metric);
    graph[p as usize].lock().set(&new_neighbors);
    scratch.prune_ns += t_prune.elapsed().as_nanos() as u64;

    let t_back = Instant::now();
    for &j in &new_neighbors {
        // Fast path: append p under j's lock if there is room.
        if graph[j as usize].lock().try_push(p, r) {
            continue;
        }
        // j is full: re-prune with p included. Read, prune unlocked, write.
        scratch.back.clear();
        scratch.back.extend(
            locked_neighbors(graph, j)
                .iter()
                .copied()
                .chain(std::iter::once(p))
                .map(|id| (metric.distance(source, j, id), id)),
        );
        let new_j = robust_prune(j, &mut scratch.back, alpha, r, source, metric);
        graph[j as usize].lock().set(&new_j);
    }
    scratch.backedge_ns += t_back.elapsed().as_nanos() as u64;
}

#[allow(clippy::too_many_arguments)] // mirrors insert_point_concurrent's parameters
pub(super) fn run_pass_parallel(
    graph: &[Mutex<Node>],
    source: &dyn VectorSource,
    n: u32,
    medoid: VecId,
    alpha: f32,
    r: usize,
    l_build: usize,
    seed: u64,
    proxy: Option<&Int8WalkProxy>,
    metric: &BuildMetric,
    stop: &std::sync::atomic::AtomicBool,
) {
    let mut order: Vec<VecId> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(seed ^ u64::from(alpha.to_bits()));
    order.shuffle(&mut rng);
    // `for_each_init` builds one BuildScratch per rayon task and reuses it
    // across every point that task inserts: the build's scratch sets and
    // vectors are allocated once per worker, not once per node.
    let cap = n as usize;
    order.par_iter().for_each_init(
        || BuildScratch::with_capacity(cap),
        |scratch, &p| {
            // Once a build is no longer wanted, the points left are skipped:
            // the half-built graph is thrown away by the caller.
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            insert_point_concurrent(
                graph,
                source,
                &[medoid],
                p,
                alpha,
                r,
                l_build,
                scratch,
                proxy,
                metric,
            );
        },
    );
}

/// BFS from the medoid; returns the reachable bitmap and the reachable count.
fn reachable_from_medoid(nodes: &[Node], n: u32, medoid: VecId) -> (Vec<bool>, u32) {
    let mut reachable = vec![false; n as usize];
    let mut queue = std::collections::VecDeque::new();
    reachable[medoid as usize] = true;
    queue.push_back(medoid);
    let mut count = 1;
    while let Some(cur) = queue.pop_front() {
        for &nbr in nodes[cur as usize].slice() {
            if !reachable[nbr as usize] {
                reachable[nbr as usize] = true;
                count += 1;
                queue.push_back(nbr);
            }
        }
    }
    (reachable, count)
}

/// Give every node unreachable from the medoid an inbound edge from its
/// nearest reachable node, so greedy search can find it.
pub(super) fn patch_connectivity(
    nodes: &mut [Node],
    source: &dyn VectorSource,
    n: u32,
    medoid: VecId,
    r: usize,
    metric: &BuildMetric,
) {
    let (_, count) = reachable_from_medoid(nodes, n, medoid);
    if count == n {
        return;
    }
    // The walk from the medoid can only ever visit reachable nodes, so a
    // greedy search over the graph finds each stranded node's nearest
    // reachable neighbour without touching the rest of the index. The exact
    // scan this replaces cost O(stranded x n) distances and was the whole
    // graph phase of an otherwise no-op fold: ~0,5s per stranded node at
    // 460k rows, 50s per shard with about a hundred of them.
    let stranded = n - count;
    let t = std::time::Instant::now();
    let mut visited = VisitedBitset::new(n as usize);
    let mut seen = VisitedBitset::new(n as usize);
    // A tree of paths from the medoid (breadth first): `parent[v]` is the
    // node whose edge reaches `v` on it. A swap never gives up a tree edge, so
    // every node reachable before stays reachable; attaching a node grows the
    // tree over it and over whatever it reaches.
    const NONE: VecId = VecId::MAX;
    let mut parent = vec![NONE; n as usize];
    let grow = |nodes: &[Node], parent: &mut [VecId], from: VecId| {
        let mut queue = std::collections::VecDeque::from([from]);
        while let Some(x) = queue.pop_front() {
            for &y in nodes[x as usize].slice() {
                if parent[y as usize] == NONE {
                    parent[y as usize] = x;
                    queue.push_back(y);
                }
            }
        }
    };
    parent[medoid as usize] = medoid;
    grow(nodes, &mut parent, medoid);
    let mut refused = 0u32;
    for u in 0..n {
        if parent[u as usize] != NONE {
            continue;
        }
        let list = greedy_search(
            &[medoid],
            r.max(64),
            None,
            |v| metric.distance(source, u, v),
            |v| SmallVec::from_slice(nodes[v as usize].slice()),
            None,
            &mut visited,
            &mut seen,
            None,
        );
        let candidates: Vec<VecId> = list.iter().map(|(_, v)| v).filter(|&v| v != u).collect();
        // The nearest candidate with room; else, nearest first, a full one
        // gives up its farthest edge that is not on the tree of paths.
        let mut donor = candidates
            .iter()
            .copied()
            .find(|&v| nodes[v as usize].try_push(u, r));
        if donor.is_none() {
            donor = candidates
                .iter()
                .copied()
                .find(|&v| swap_off_tree(nodes, source, &parent, v, u, metric));
        }
        // The nearest candidates are a bounded search: past them, any reachable
        // node with room, then any with an edge off the tree. Full lists hold
        // as many edges as reachable nodes, the tree only one fewer, so one is
        // always found. A scan of the reachable nodes, on this rare path.
        if donor.is_none() {
            donor = (0..n)
                .filter(|&v| v != u && parent[v as usize] != NONE)
                .find(|&v| nodes[v as usize].try_push(u, r));
        }
        if donor.is_none() {
            donor = (0..n)
                .filter(|&v| v != u && parent[v as usize] != NONE)
                .find(|&v| swap_off_tree(nodes, source, &parent, v, u, metric));
        }
        match donor {
            Some(v) => {
                parent[u as usize] = v;
                grow(nodes, &mut parent, u);
            }
            None => refused += 1,
        }
    }
    if refused > 0 {
        tracing::warn!(
            "patch_connectivity: {refused} of {stranded} stranded nodes could not be attached: every candidate full, every edge on a path from the medoid"
        );
    }
    tracing::info!(
        "patch_connectivity: {stranded} stranded of {n}, attached in {:?}",
        t.elapsed()
    );
}

/// Give `v`'s farthest edge that is not on the tree of paths (`parent`) to
/// `u`; false when every edge of `v` is a tree edge.
fn swap_off_tree(
    nodes: &mut [Node],
    source: &dyn VectorSource,
    parent: &[VecId],
    v: VecId,
    u: VecId,
    metric: &BuildMetric,
) -> bool {
    let spare = nodes[v as usize]
        .slice()
        .iter()
        .copied()
        .filter(|&w| parent[w as usize] != v)
        .max_by(|&a, &b| {
            metric
                .distance(source, v, a)
                .total_cmp(&metric.distance(source, v, b))
        });
    let Some(w) = spare else { return false };
    let mut kept: SmallVec<[VecId; MAX_R]> = SmallVec::from_slice(nodes[v as usize].slice());
    let at = kept
        .iter()
        .position(|&x| x == w)
        .expect("w is a neighbour of v");
    kept[at] = u;
    nodes[v as usize].set(&kept);
    true
}

/// `FreshDiskANN` lazy-delete patch: drop the `dead` rows and re-wire only the
/// survivors that pointed at one. A node whose out-list held no dead neighbour
/// keeps its edges verbatim (just row-remapped); a node that lost a neighbour
/// gets a fresh candidate set - its live neighbours plus the live neighbours of
/// its dead ones (bridging the gap) - and a single `robust_prune` back down to
/// `R`. No greedy search, so the cost is the pruning of affected nodes only.
///
/// `old` holds every row, `new` the rows that are not `dead`, in their order.
pub(super) fn patch_graph(
    old: Box<dyn VectorSource>,
    new: Box<dyn VectorSource>,
    ids: Vec<u64>,
    adj: Arc<NodeBacking>,
    dead: &[bool],
    old_medoid: VecId,
    l_search: usize,
    cfg: &VamanaConfig,
) -> VamanaIndex {
    let n_old = ids.len();
    // old row -> new row (u32::MAX = removed).
    let mut remap = vec![u32::MAX; n_old];
    let mut new_ids: Vec<u64> = Vec::new();
    let mut survivors: Vec<u32> = Vec::new();
    for row in 0..n_old {
        if !dead[row] {
            remap[row] = new_ids.len() as u32;
            new_ids.push(ids[row]);
            survivors.push(row as u32);
        }
    }
    let n_new = new_ids.len();
    assert!(n_new > 0, "delete-patch left no survivors");
    assert_eq!(new.len(), n_new, "one new row per survivor");
    let dim = new.dim();
    // Distances during pruning are measured over the OLD row space (candidates
    // are old rows), so prune against a source indexed by old row.
    let old_src = &*old;
    let old_metric = &cfg.space.build_metric(old_src, n_old as u32);
    let mut new_nodes: Vec<Node> = survivors
        .par_iter()
        .map(|&p| {
            let out = adj.neighbors(p as usize);
            let touches_dead = out.iter().any(|&w| dead[w as usize]);
            let mut node = Node::new();
            if !touches_dead {
                // Fast path: edges intact, just remap to new rows.
                let kept: SmallVec<[VecId; MAX_R]> =
                    out.iter().map(|&w| remap[w as usize]).collect();
                node.set(&kept);
                return node;
            }
            // Bridge over dead neighbours, then prune back to R.
            let mut cand: AHashSet<VecId> = AHashSet::new();
            for &w in out {
                if !dead[w as usize] {
                    cand.insert(w);
                } else {
                    for &x in adj.neighbors(w as usize) {
                        if x != p && !dead[x as usize] {
                            cand.insert(x);
                        }
                    }
                }
            }
            let mut scored: Vec<(f32, VecId)> = cand
                .iter()
                .map(|&c| (old_metric.distance(old_src, p, c), c))
                .collect();
            let picked = robust_prune(p, &mut scored, cfg.alpha2, cfg.r, old_src, old_metric);
            let remapped: SmallVec<[VecId; MAX_R]> =
                picked.iter().map(|&w| remap[w as usize]).collect();
            node.set(&remapped);
            node
        })
        .collect();
    drop((old, adj));

    let new_src = &*new;
    let metric = &cfg.space.build_metric(new_src, n_new as u32);
    let medoid = if old_medoid != u32::MAX && !dead[old_medoid as usize] {
        remap[old_medoid as usize]
    } else {
        approximate_medoid(new_src, n_new as u32, cfg.medoid_sample, cfg.seed, metric)
    };
    // The re-prune keeps each node's best edges, not every path: a survivor
    // only a deleted row reached may be left behind. The same pass a build
    // ends with, on the remapped graph and the medoid it has now.
    if n_new > 0 {
        patch_connectivity(&mut new_nodes, new_src, n_new as u32, medoid, cfg.r, metric);
    }
    VamanaIndex {
        dim,
        n: n_new as u32,
        vectors: new,
        ids: new_ids,
        nodes: new_nodes,
        medoid,
        r: cfg.r,
        l_search,
        space: cfg.space,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::InMemoryVectorSource;
    use crate::vamana::tests::{random_vectors, row};

    /// Rows in a cone around one shared direction, as embeddings are, with a
    /// norm spread over [0.25, 4], so the inner-product top-10 differs from
    /// the cosine one.
    fn cone_rows(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut v = random_vectors(n, dim, seed);
        for (i, r) in v.chunks_mut(dim).enumerate() {
            let scale = 0.25 + 3.75 * ((i * 7919) % 101) as f32 / 100.0;
            r.iter_mut().for_each(|x| *x = (*x + 2.0) * scale);
        }
        v
    }

    /// A graph built in dot finds the exact inner-product top-10. A prune fed
    /// the raw `-ip`, which is negative, keeps the wrong edges and loses most
    /// of it.
    #[test]
    fn a_dot_graph_finds_the_inner_product_top_ten() {
        let (n, dim, k) = (3000usize, 24usize, 10usize);
        let vectors = cone_rows(n, dim, 41);
        let queries = random_vectors(50, dim, 42);
        let cfg = VamanaConfig {
            space: Space::Dot,
            ..Default::default()
        };
        let index = VamanaIndex::build(vectors.clone(), (0..n as u64).collect(), dim, &cfg);
        let mut hit = 0usize;
        for q in queries.chunks(dim) {
            let mut exact: Vec<(f32, u64)> = (0..n as u32)
                .map(|i| {
                    (
                        Space::Dot.similarity(q, row(&vectors, i, dim)),
                        u64::from(i),
                    )
                })
                .collect();
            exact.sort_by(|a, b| b.0.total_cmp(&a.0));
            let want: AHashSet<u64> = exact[..k].iter().map(|&(_, id)| id).collect();
            let got = index.search(q, k);
            for (id, score) in &got {
                assert_eq!(
                    *score,
                    Space::Dot.similarity(q, row(&vectors, *id as u32, dim))
                );
            }
            hit += got.iter().filter(|(id, _)| want.contains(id)).count();
        }
        let recall = hit as f32 / (50 * k) as f32;
        assert!(recall >= 0.95, "dot recall@10 {recall}");
    }

    /// Unit points at `degrees` on a circle: the graph's distance is the
    /// cosine one, so nearness is the angle between them.
    fn on_circle(degrees: &[f32]) -> crate::source::InMemoryVectorSource {
        let data = degrees
            .iter()
            .flat_map(|d| [d.to_radians().cos(), d.to_radians().sin()])
            .collect();
        crate::source::InMemoryVectorSource::new(data, 2)
    }

    /// A graph of `edges`, every list at most `r`.
    fn graph(edges: &[&[VecId]]) -> Vec<Node> {
        edges
            .iter()
            .map(|e| {
                let mut node = Node::new();
                node.set(e);
                node
            })
            .collect()
    }

    /// A pass told to stop inserts no point: the graph it was handed is left
    /// exactly as it was, so a stopped build spends nothing more on it.
    #[test]
    fn a_stopped_pass_inserts_no_point() {
        let n = 300u32;
        let src = crate::source::InMemoryVectorSource::new(random_vectors(n as usize, 8, 7), 8);
        let mut plain = vec![Node::new(); n as usize];
        init_random_graph(plain.iter_mut(), n, 16, 7);
        let before: Vec<Vec<VecId>> = plain.iter().map(|x| x.slice().to_vec()).collect();
        let graph: Vec<Mutex<Node>> = plain.into_iter().map(Mutex::new).collect();
        let stop = std::sync::atomic::AtomicBool::new(true);
        run_pass_parallel(
            &graph,
            &src,
            n,
            0,
            1.2,
            16,
            32,
            7,
            None,
            &Space::Cosine.build_metric(&src, n),
            &stop,
        );
        let after: Vec<Vec<VecId>> = graph
            .into_iter()
            .map(|m| m.into_inner().slice().to_vec())
            .collect();
        assert_eq!(after, before, "a stopped pass still inserted points");

        // The control: the same pass, not stopped, does change the graph.
        let mut plain = vec![Node::new(); n as usize];
        init_random_graph(plain.iter_mut(), n, 16, 7);
        let graph: Vec<Mutex<Node>> = plain.into_iter().map(Mutex::new).collect();
        let go = std::sync::atomic::AtomicBool::new(false);
        run_pass_parallel(
            &graph,
            &src,
            n,
            0,
            1.2,
            16,
            32,
            7,
            None,
            &Space::Cosine.build_metric(&src, n),
            &go,
        );
        let ran: Vec<Vec<VecId>> = graph
            .into_iter()
            .map(|m| m.into_inner().slice().to_vec())
            .collect();
        assert_ne!(ran, before, "fixture: a pass that runs changes the graph");
    }

    /// Every reachable node full (R = 2): the stranded node's nearest one
    /// refuses it. It is attached all the same, and no node is lost.
    #[test]
    fn a_stranded_node_whose_nearest_is_full_is_attached() {
        let src = on_circle(&[0.0, 60.0, 120.0, 5.0]);
        let mut nodes = graph(&[&[1, 2], &[0, 2], &[0, 1], &[]]);
        patch_connectivity(
            &mut nodes,
            &src,
            4,
            0,
            2,
            &Space::Cosine.build_metric(&src, 4),
        );
        assert_eq!(reachable_from_medoid(&nodes, 4, 0).1, 4, "{nodes:?}");
    }

    /// Reachable from the medoid, every list within `r`, no node its own
    /// neighbour.
    fn sound(nodes: &[Node], n: u32, r: usize) -> u32 {
        for (i, node) in nodes.iter().enumerate() {
            assert!(
                node.slice().len() <= r,
                "node {i} over degree {r}: {nodes:?}"
            );
            assert!(
                !node.slice().contains(&(i as VecId)),
                "node {i} its own neighbour"
            );
        }
        reachable_from_medoid(nodes, n, 0).1
    }

    /// The donor's spare edge has another in-edge, from the part of the graph
    /// it alone connects to the medoid: giving it up would strand that part.
    /// A path from the medoid has to be kept, not an in-edge.
    #[test]
    fn a_swap_keeps_every_path_from_the_medoid() {
        let src = on_circle(&[0.0, 120.0, 130.0, 140.0, 40.0, 60.0, 5.0]);
        let mut nodes = graph(&[&[1, 4], &[2, 3], &[1, 3], &[1, 2], &[0, 5], &[0, 4], &[]]);
        patch_connectivity(
            &mut nodes,
            &src,
            7,
            0,
            2,
            &Space::Cosine.build_metric(&src, 7),
        );
        assert_eq!(sound(&nodes, 7, 2), 7, "{nodes:?}");
    }

    /// The same at R = 1: a chain from the medoid and a two-node cycle on it.
    #[test]
    fn a_swap_keeps_every_path_from_the_medoid_at_degree_one() {
        let src = on_circle(&[0.0, 120.0, 130.0, 5.0]);
        let mut nodes = graph(&[&[1], &[2], &[1], &[]]);
        patch_connectivity(
            &mut nodes,
            &src,
            4,
            0,
            1,
            &Space::Cosine.build_metric(&src, 4),
        );
        assert_eq!(sound(&nodes, 4, 1), 4, "{nodes:?}");
    }

    /// A chain at R = 1 whose only edge off the tree, 65 -> 0, is beyond the
    /// 64 candidates nearest the stranded node: the donor is found among the
    /// reachable nodes all the same.
    #[test]
    fn a_donor_beyond_the_nearest_candidates_is_found() {
        let degrees: Vec<f32> = (0..66).map(|i| (i + 1) as f32).chain([0.0]).collect();
        let src = on_circle(&degrees);
        let mut edges: Vec<Vec<VecId>> = (0..65).map(|i| vec![i + 1]).collect();
        edges.push(vec![0]);
        edges.push(vec![]);
        let lists: Vec<&[VecId]> = edges.iter().map(Vec::as_slice).collect();
        let mut nodes = graph(&lists);
        patch_connectivity(
            &mut nodes,
            &src,
            67,
            0,
            1,
            &Space::Cosine.build_metric(&src, 67),
        );
        assert_eq!(sound(&nodes, 67, 1), 67);
    }

    /// The patched graph: every survivor reachable from its medoid, no id
    /// of a deleted row, degree within `r`, no self-loop.
    fn patched(index: &VamanaIndex, deleted: &[u64], r: usize) -> u32 {
        for (i, node) in index.nodes.iter().enumerate() {
            assert!(node.slice().len() <= r, "node {i} over degree {r}");
            assert!(
                !node.slice().contains(&(i as VecId)),
                "node {i} its own neighbour"
            );
        }
        assert!(
            deleted.iter().all(|d| !index.ids.contains(d)),
            "a deleted id kept"
        );
        reachable_from_medoid(&index.nodes, index.n, index.medoid).1
    }

    fn points(degrees: &[f32]) -> Vec<f32> {
        degrees
            .iter()
            .flat_map(|d| [d.to_radians().cos(), d.to_radians().sin()])
            .collect()
    }

    /// [`patch_graph`] over two-float rows on the heap.
    fn patch_points(
        rows: Vec<f32>,
        ids: Vec<u64>,
        adj: Vec<Node>,
        dead: &[bool],
        medoid: VecId,
        l_search: usize,
        cfg: &VamanaConfig,
    ) -> VamanaIndex {
        let kept = rows
            .chunks_exact(2)
            .zip(dead)
            .filter(|&(_, &d)| !d)
            .flat_map(|(row, _)| row.to_vec())
            .collect();
        let links = adj.iter().map(|node| node.slice().len()).sum();
        let adj = super::super::CompactNodes::build(adj.len(), links, |push| {
            adj.iter().for_each(|node| push(node.slice()));
            Ok(())
        })
        .unwrap();
        patch_graph(
            Box::new(InMemoryVectorSource::new(rows, 2)),
            Box::new(InMemoryVectorSource::new(kept, 2)),
            ids,
            Arc::new(NodeBacking::Owned(adj)),
            dead,
            medoid,
            l_search,
            cfg,
        )
    }

    /// A delete-patch whose re-prune drops the survivor that only the deleted
    /// row reached: every survivor stays reachable.
    #[test]
    fn a_delete_patch_leaves_every_survivor_reachable() {
        let cfg = VamanaConfig {
            r: 2,
            alpha2: 1.2,
            ..VamanaConfig::default()
        };
        let adj = graph(&[&[1, 4], &[2, 3], &[0, 4], &[0, 4], &[0, 2]]);
        assert_eq!(reachable_from_medoid(&adj, 5, 0).1, 5, "fixture");
        let dead = [false, true, false, false, false];
        let index = patch_points(
            points(&[0.0, 60.0, 10.0, 15.0, 5.0]),
            (0..5).collect(),
            adj,
            &dead,
            0,
            16,
            &cfg,
        );
        assert_eq!(index.n, 4);
        assert_eq!(patched(&index, &[1], 2), 4);
    }

    /// The medoid deleted: a new one, and every survivor reachable from it;
    /// down to a single survivor.
    #[test]
    fn a_delete_patch_of_the_medoid_leaves_every_survivor_reachable() {
        let cfg = VamanaConfig {
            r: 2,
            alpha2: 1.2,
            ..VamanaConfig::default()
        };
        let adj = graph(&[&[1, 4], &[2, 3], &[0, 4], &[0, 4], &[0, 2]]);
        let dead = [true, false, false, false, false];
        let index = patch_points(
            points(&[0.0, 60.0, 10.0, 15.0, 5.0]),
            (0..5).collect(),
            adj,
            &dead,
            0,
            16,
            &cfg,
        );
        assert_eq!(patched(&index, &[0], 2), 4);
        let one = patch_points(
            points(&[0.0, 60.0]),
            vec![0, 1],
            graph(&[&[1], &[0]]),
            &[true, false],
            0,
            16,
            &cfg,
        );
        assert_eq!(patched(&one, &[0], 2), 1);
    }

    /// The same, the nearest full node's farthest neighbour reached by that
    /// edge alone: giving it up for the stranded node would strand it in turn.
    #[test]
    fn attaching_a_stranded_node_never_strands_another() {
        // Nearest to the stranded node 3: node 1, whose farthest neighbour 4
        // has no other in-edge.
        let src = on_circle(&[0.0, 10.0, 20.0, 9.0, 170.0]);
        let mut nodes = graph(&[&[1, 2], &[2, 4], &[0, 1], &[], &[0, 1]]);
        patch_connectivity(
            &mut nodes,
            &src,
            5,
            0,
            2,
            &Space::Cosine.build_metric(&src, 5),
        );
        assert_eq!(reachable_from_medoid(&nodes, 5, 0).1, 5, "{nodes:?}");
    }

    #[test]
    fn build_100_vectors_fully_connected() {
        let dim = 48;
        let n = 100;
        let vectors = random_vectors(n, dim, 1);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default());

        // BFS from the medoid must reach every node (patch_connectivity guarantees it).
        let (_, count) = reachable_from_medoid(&index.nodes, index.n, index.medoid);
        assert_eq!(
            count, index.n,
            "graph must be fully reachable from the medoid"
        );
    }

    #[test]
    fn robust_prune_excludes_self() {
        let dim = 16;
        let vectors = random_vectors(20, dim, 3);
        // candidates deliberately include p itself.
        let mut cand: Vec<(f32, VecId)> = (0..20u32)
            .map(|id| {
                (
                    Space::Cosine.distance(row(&vectors, 5, dim), row(&vectors, id, dim)),
                    id,
                )
            })
            .collect();
        let src = InMemoryVectorSource::new(vectors, dim);
        let result = robust_prune(
            5,
            &mut cand,
            1.2,
            8,
            &src,
            &Space::Cosine.build_metric(&src, 0),
        );
        assert!(
            !result.contains(&5),
            "a node must never be its own neighbour"
        );
    }

    #[test]
    fn robust_prune_satisfies_alpha_condition() {
        // With a non-binding `r` (>= candidate count) every candidate is either
        // selected or pruned by the alpha rule - never just cut off by the
        // degree limit. So a pruned candidate must be dominated by some
        // selected neighbour: alpha * d(p*, v) <= d(p, v).
        let dim = 24;
        let n = 60u32;
        let vectors = random_vectors(n as usize, dim, 9);
        let p = 0u32;
        let alpha = 1.2;
        let mut cand: Vec<(f32, VecId)> = (1..n)
            .map(|id| {
                (
                    Space::Cosine.distance(row(&vectors, p, dim), row(&vectors, id, dim)),
                    id,
                )
            })
            .collect();
        let original: Vec<(f32, VecId)> = cand.clone();
        let src = InMemoryVectorSource::new(vectors.clone(), dim);
        let result = robust_prune(
            p,
            &mut cand,
            alpha,
            MAX_R,
            &src,
            &Space::Cosine.build_metric(&src, 0),
        );

        for &(d_pv, v) in &original {
            if result.contains(&v) {
                continue;
            }
            let dominated = result.iter().any(|&star| {
                alpha * Space::Cosine.distance(row(&vectors, star, dim), row(&vectors, v, dim))
                    <= d_pv
            });
            assert!(
                dominated,
                "pruned candidate {v} not dominated by any neighbour"
            );
        }
    }

    #[test]
    fn greedy_search_terminates_on_any_graph() {
        // A random graph that never went through the build still terminates.
        let dim = 16;
        let n = 80;
        let vectors = random_vectors(n, dim, 5);
        let mut nodes = vec![Node::new(); n];
        init_random_graph(nodes.iter_mut(), n as u32, 12, 99);
        let query = vec![0.3f32; dim];
        let mut visited = VisitedBitset::new(n);
        let mut seen = VisitedBitset::new(n);
        let list = greedy_search(
            &[0],
            50,
            None,
            |id| Space::Cosine.distance(&query, row(&vectors, id, dim)),
            |id| nodes[id as usize].slice().iter().copied().collect(),
            None,
            &mut visited,
            &mut seen,
            None,
        );
        assert!(list.iter().count() > 0, "search must return candidates");
        assert!(
            visited.iter().count() <= n,
            "visited set bounded by node count"
        );
    }
}
