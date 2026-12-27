// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Flat-scan vector index: the flat vector tier.
//!
//! A [`FlatIndex`] keeps every vector at full f32 precision (the source of
//! truth, used for exact re-ranking) plus, for the int8 and binary kinds, a
//! compact [`QuantizedVectors`] form rebuilt lazily after mutations. A search
//! scans the quantized form for a generous candidate set, then re-ranks those
//! candidates with exact f32 cosine. With no quantization the scan is exact
//! and no re-rank is needed.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

use crate::Space;
use ahash::AHashMap;
use fixedbitset::FixedBitSet;
use ordered_float::OrderedFloat;

use crate::VectorVersion;
use crate::quant::{QuantKind, QuantizedVectors, TQ_PROXY_SCALE, code_row_bytes};
use crate::vamana::{SearchPlan, SearchStats};

/// Keeps the best `k` hits of a stream in a block of bounded size.
///
/// Two things have to be cheap and they are not the same thing: refusing a
/// candidate no better than the `k` already held, which is one comparison
/// against the worst of them, and accepting one, which is a push and a share
/// of the next partition. A heap of the best `k` refuses just as cheaply but
/// pays a sift on every acceptance, so an input that improves at every step -
/// worst score first, or equal scores with the ids arriving backwards - is its
/// worst case: 3.66 ms at k=100 over 100,000 candidates, against 1.50 here.
///
/// What it costs is the block: memory bounded by `k` rather than by the number
/// of candidates, but no longer the few hundred bytes a heap of ten needs.
struct BlockSelect {
    k: usize,
    limit: usize,
    held: Vec<(u64, f32)>,
    /// The worst of the `k` currently held, once there are `k` of them:
    /// nothing that loses to it can reach the answer.
    worst: Option<(u64, f32)>,
}

impl BlockSelect {
    fn new(k: usize) -> Self {
        let limit = k.saturating_add(FlatIndex::SELECTION_BLOCK);
        Self {
            k,
            limit,
            held: Vec::with_capacity(if k == 0 { 0 } else { limit }),
            worst: None,
        }
    }

    fn offer(&mut self, hit: (u64, f32)) {
        if self.k == 0 {
            return;
        }
        if let Some(worst) = self.worst
            && FlatIndex::rank(&hit, &worst) != std::cmp::Ordering::Less
        {
            return;
        }
        self.held.push(hit);
        if self.held.len() == self.limit {
            self.worst = Some(self.keep_the_best());
        }
    }

    fn finish(mut self) -> Vec<(u64, f32)> {
        if self.held.len() > self.k {
            self.keep_the_best();
        }
        self.held.sort_unstable_by(FlatIndex::rank);
        // The block is scratch, and a caller holding the answer should not be
        // holding the scratch with it.
        self.held.shrink_to_fit();
        self.held
    }

    /// Partitions around the `k`th best and drops the rest, returning that
    /// `k`th - which is the worst of what is kept, and which the partition
    /// puts in its final place rather than leaving to be searched for.
    fn keep_the_best(&mut self) -> (u64, f32) {
        self.held
            .select_nth_unstable_by(self.k - 1, FlatIndex::rank);
        let worst = self.held[self.k - 1];
        self.held.truncate(self.k);
        worst
    }
}

/// What one entry of the absent-id tombstone map costs: the id and its
/// version. Approximate - a hash map has per-bucket overhead on top - but the
/// point of counting it is that the number is not ZERO, which is what a
/// structure nothing reports looks like to memory admission.
const TOMBSTONE_BYTES: usize = 8 + 8;

/// Candidate fan-out: re-rank `max(k * FANOUT, MIN_RERANK)` quantized hits.
const RERANK_FANOUT: usize = 8;
const MIN_RERANK: usize = 64;

fn rerank_width(k: usize) -> usize {
    k.saturating_mul(RERANK_FANOUT).max(MIN_RERANK)
}

/// A flat (brute-force) vector index over a single `dim` and quantization.
#[derive(Debug)]
pub struct FlatIndex {
    dim: usize,
    kind: QuantKind,
    /// The space queries are scored in.
    space: Space,
    /// Row-major f32 vectors, the precise source of truth. `n * dim` floats.
    f32_data: Vec<f32>,
    /// External id per row.
    ids: Vec<u64>,
    /// [`VectorVersion`] per row, parallel to `ids`. A tombstoned row KEEPS
    /// its version: that is what stops a straggler insert - an overlap replica
    /// written from a copy read before the delete - from bringing it back.
    versions: Vec<u64>,
    /// Versions of ids this index was told to DELETE and has never held.
    ///
    /// A row was the obvious place to record one and it was the wrong place: a
    /// dead row costs `dim` f32 plus an id, a version, a map entry and a
    /// liveness bit, nothing ever reclaims it, and every routed `VDEL` carries
    /// a real version - so `SKEG.VDEL idx <random id>` in a loop grew the
    /// index without bound. Measured at 768 dimensions: 10 000 of them cost
    /// 30,7 MB with zero live rows. It also invalidated the quantised tier on
    /// every call, forcing a requantisation for a delete that removed nothing.
    ///
    /// The version is the only part the guard needs, so only the version is
    /// kept - 16 bytes, counted by [`resident_bytes`](Self::resident_bytes) -
    /// and it is released the moment the row it stood for actually arrives.
    /// Still unbounded in principle; two orders of magnitude smaller, and
    /// visible to whoever is looking at memory.
    absent_tombstones: AHashMap<u64, u64>,
    /// Id -> row, for overwrite and delete.
    id_to_row: AHashMap<u64, usize>,
    /// Row liveness; a cleared bit is a tombstone.
    live: FixedBitSet,
    live_count: usize,
    /// Quantized scan form; `None` means dirty (rebuilt on next search).
    quant: Option<QuantizedVectors>,
    /// Whether the 4-bit codes of `quant` are in the block kernel's layout.
    /// Put there by the first [`FlatIndex::search_block_tq4`]; `false`
    /// whenever `quant` is `None`.
    tq4_blocks: bool,
}

impl FlatIndex {
    /// Create an empty index for `dim`-dimensional vectors.
    ///
    /// # Panics
    ///
    /// Panics if `dim` is outside `1..=`[`crate::MAX_VECTOR_DIM`], or if
    /// `kind` cannot quantize vectors of `dim`
    /// (a `TurboQuant` `bits` this crate does not implement, or a dimension
    /// off its packing multiple): the refusal is here, before any row is
    /// stored, not in the quantizer's assert on the first search.
    #[must_use]
    pub fn new(dim: usize, kind: QuantKind) -> Self {
        Self::with_space(dim, kind, Space::Cosine)
    }

    /// [`new`](Self::new) scoring in `space`.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and for a `kind` not served in `space` (see
    /// [`flat_supported`](crate::contract::flat_supported)).
    #[must_use]
    pub fn with_space(dim: usize, kind: QuantKind, space: Space) -> Self {
        assert!(dim > 0, "dim must be positive");
        if let Err(reason) = kind.validate_dim(dim) {
            panic!("{reason}");
        }
        if let Err(refused) = crate::contract::flat_supported(space, kind) {
            panic!("{refused}");
        }
        Self {
            dim,
            kind,
            space,
            f32_data: Vec::new(),
            ids: Vec::new(),
            versions: Vec::new(),
            absent_tombstones: AHashMap::new(),
            id_to_row: AHashMap::new(),
            live: FixedBitSet::new(),
            live_count: 0,
            quant: None,
            tq4_blocks: false,
        }
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Quantization kind.
    #[must_use]
    pub fn kind(&self) -> QuantKind {
        self.kind
    }

    #[must_use]
    /// Heap this index holds. Everything it has, because a flat index keeps
    /// every vector in RAM and nothing flushes it: unlike the disk backend it
    /// never gives any of it back, which is why admission must see it. The
    /// codes count from the write that will need them, not from the search
    /// that builds them: that one cannot be refused.
    pub fn resident_bytes(&self) -> usize {
        self.f32_data.len() * std::mem::size_of::<f32>()
            + self.ids.len() * code_row_bytes(self.kind, self.dim, self.space)
            + self.absent_tombstones.len() * TOMBSTONE_BYTES
    }

    /// The heap this index holds now, in the [`crate::IndexMemory`] shape the
    /// disk backend reports: the f32 rows, the codes once a search has built
    /// them, and the id tables. It has no graph, maps nothing and keeps no
    /// query cache.
    #[must_use]
    pub fn memory_breakdown(&self) -> crate::IndexMemory {
        let heap =
            |f: fn(&QuantizedVectors) -> (u64, u64)| self.quant.as_ref().map_or(0, |q| f(q).0);
        crate::IndexMemory {
            vectors_heap: (self.f32_data.len() * std::mem::size_of::<f32>()) as u64,
            quant_heap: heap(QuantizedVectors::heap_mapped_bytes),
            codes_heap: heap(QuantizedVectors::code_bytes),
            ids_versions_maps_heap: ((self.ids.capacity() + self.versions.capacity())
                * std::mem::size_of::<u64>()
                // A hash table keeps an eighth of its slots free, and a byte
                // beside each.
                + self.id_to_row.capacity() * 8 / 7 * (std::mem::size_of::<(u64, usize)>() + 1)
                + self.live.len() / 8
                + self.absent_tombstones.len() * TOMBSTONE_BYTES)
                as u64,
            ..crate::IndexMemory::default()
        }
    }

    /// Number of live vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// True if there are no live vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Insert `vector` under `id`, overwriting any existing vector for `id`.
    ///
    /// # This write can be DROPPED without saying so
    ///
    /// Unversioned, so it writes [`VectorVersion::LEGACY`], which loses
    /// against every allocated version: on a row that
    /// [`insert_versioned`](Self::insert_versioned) has written, this is
    /// silently discarded and returns normally. Harmless while an index is
    /// all-legacy or all-versioned; if a caller mixes the two forms on one
    /// index, this is the one that loses.
    ///
    /// # Panics
    ///
    /// Panics if `vector.len()` does not equal the index dimension.
    pub fn insert(&mut self, id: u64, vector: &[f32]) {
        self.insert_versioned(id, vector, VectorVersion::LEGACY);
    }

    /// Insert `vector` under `id` at `version`, DROPPING the write when a
    /// newer copy of the row is already here.
    ///
    /// The same rule as the disk backend, and the same reason: a copy that
    /// only relocates a row carries the version it read, so it must not land
    /// on top of the user write that replaced the row while it was in flight.
    /// Equal versions apply, which keeps an unversioned index on
    /// last-write-wins.
    ///
    /// # Panics
    ///
    /// Panics if `vector.len()` does not equal the index dimension.
    pub fn insert_versioned(&mut self, id: u64, vector: &[f32], version: VectorVersion) {
        assert_eq!(vector.len(), self.dim, "vector dim mismatch");
        if version.get() < self.known_version(id) {
            return;
        }
        // The row is arriving, so the stand-in for it is no longer needed.
        // This is the only thing that reclaims one, and it is what keeps a
        // deleted-then-rewritten id from paying for both.
        self.absent_tombstones.remove(&id);
        if let Some(&row) = self.id_to_row.get(&id) {
            self.f32_data[row * self.dim..(row + 1) * self.dim].copy_from_slice(vector);
            self.versions[row] = version.get();
            if !self.live.contains(row) {
                self.live.insert(row);
                self.live_count += 1;
            }
        } else {
            let row = self.ids.len();
            self.f32_data.extend_from_slice(vector);
            self.ids.push(id);
            self.versions.push(version.get());
            self.id_to_row.insert(id, row);
            self.live.grow(row + 1);
            self.live.insert(row);
            self.live_count += 1;
        }
        self.quant = None; // f32 data changed: quantized form is now stale
        self.tq4_blocks = false;
    }

    /// The version this index holds for `id`, live or tombstoned;
    /// [`VectorVersion::LEGACY`] for an id it has never seen.
    #[must_use]
    pub fn version_of(&self, id: u64) -> VectorVersion {
        VectorVersion::new(self.known_version(id))
    }

    fn known_version(&self, id: u64) -> u64 {
        match self.id_to_row.get(&id) {
            Some(&row) => self.versions[row],
            None => self.absent_tombstones.get(&id).copied().unwrap_or(0),
        }
    }

    /// Tombstone the vector for `id`. Returns `true` if it was live.
    ///
    /// The quantized form is left intact: the scan skips dead rows, so a
    /// delete needs no rebuild.
    ///
    /// # This delete can be DROPPED without saying so
    ///
    /// Unversioned, same rule as [`insert`](Self::insert): against a row
    /// carrying an allocated version it is discarded and returns `false`,
    /// which is indistinguishable from "it was not live". Use
    /// [`delete_versioned`](Self::delete_versioned) on an index anything
    /// versioned writes to.
    pub fn delete(&mut self, id: u64) -> bool {
        self.delete_versioned(id, VectorVersion::LEGACY)
    }

    /// Tombstone `id` at `version`, dropping the delete when a newer copy of
    /// the row is already here. Returns `true` if it was live.
    ///
    /// A VERSIONED delete of an id this index has never seen still records the
    /// tombstone, as a version in `absent_tombstones`: without it, a replica
    /// written from a copy read before the delete would arrive at a shard that
    /// has nothing to lose against and resurrect the row. A legacy delete of
    /// an unknown id records nothing - version 0 could not win that comparison
    /// anyway.
    pub fn delete_versioned(&mut self, id: u64, version: VectorVersion) -> bool {
        if version.get() < self.known_version(id) {
            return false;
        }
        if let Some(row) = self.id_to_row.get(&id).copied() {
            self.versions[row] = version.get();
            if self.live.contains(row) {
                self.live.set(row, false);
                self.live_count -= 1;
                true
            } else {
                false
            }
        } else {
            // The VERSION, not a row. See `absent_tombstones`.
            if !version.is_legacy() {
                self.absent_tombstones.insert(id, version.get());
            }
            false
        }
    }

    /// True if `id` has a live vector.
    #[must_use]
    pub fn contains(&self, id: u64) -> bool {
        self.id_to_row
            .get(&id)
            .is_some_and(|&row| self.live.contains(row))
    }

    /// The full-precision f32 vector stored for `id`, if it is live.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<Vec<f32>> {
        let &row = self.id_to_row.get(&id)?;
        if self.live.contains(row) {
            Some(self.f32_data[row * self.dim..(row + 1) * self.dim].to_vec())
        } else {
            None
        }
    }

    /// Exact top-`k` `(id, cosine)` over just the given candidate `ids`, the
    /// brute-force path a filtered search takes once a predicate has narrowed
    /// the corpus to `ids`. Non-live or unknown ids are skipped. Full-precision
    /// f32 cosine, so the result is exact, not an ANN approximation.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    #[must_use]
    pub fn score_ids(&self, query: &[f32], ids: &[u64], k: usize) -> Vec<(u64, f32)> {
        self.score_ids_stats(query, ids, k).0
    }

    /// [`score_ids`](Self::score_ids) with what the scan did: the live
    /// matches it computed an exact cosine for (`candidates`; one phase, no
    /// re-rank) and how long the lookups and cosines took. `None` only when
    /// there was nothing to do: a `k` of zero, or no `ids`; a list of ids
    /// the index does not hold is looked up and reports zero candidates.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    #[must_use]
    pub fn score_ids_stats(
        &self,
        query: &[f32],
        ids: &[u64],
        k: usize,
    ) -> (Vec<(u64, f32)>, Option<SearchStats>) {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if k == 0 || ids.is_empty() {
            return (Vec::new(), None);
        }
        let t0 = Instant::now();
        // For a handful, the scores are selected as they are computed:
        // collecting a hundred thousand of them to return ten is a megabyte
        // held for the length of a query, and the selection never looks at the
        // other ninety-nine thousand nine hundred and ninety again.
        let mut candidates = 0u64;
        let scored = if k <= Self::HEAP_UP_TO {
            let mut select = BlockSelect::new(k);
            for &id in ids {
                let Some(&row) = self.id_to_row.get(&id) else {
                    continue;
                };
                if !self.live.contains(row) {
                    continue;
                }
                candidates += 1;
                select.offer((id, self.score(query, row)));
            }
            select.finish()
        } else {
            let mut all: Vec<(u64, f32)> = Vec::new();
            for &id in ids {
                let Some(&row) = self.id_to_row.get(&id) else {
                    continue;
                };
                if !self.live.contains(row) {
                    continue;
                }
                all.push((id, self.score(query, row)));
            }
            candidates = all.len() as u64;
            Self::best_k(all, k)
        };
        let stats = SearchStats {
            plan: SearchPlan::FlatScan,
            candidates,
            score_ns: t0.elapsed().as_nanos() as u64,
            ..SearchStats::default()
        };
        (scored, Some(stats))
    }

    /// Every live (non-tombstoned) vector id. Used to reclaim per-id sidecar
    /// state (e.g. payload blobs) when the whole index is dropped.
    #[must_use]
    pub fn live_ids(&self) -> Vec<u64> {
        self.ids
            .iter()
            .enumerate()
            .filter(|&(row, _)| self.live.contains(row))
            .map(|(_, &id)| id)
            .collect()
    }

    /// The highest version this index has ever recorded, TOMBSTONES INCLUDED.
    /// A tombstoned row keeps its version, so a dead row can still be the
    /// high-water mark - and an allocator seeded below it would hand the next
    /// write to that id a version the tombstone beats.
    #[must_use]
    pub fn max_version(&self) -> VectorVersion {
        let rows = self.versions.iter().copied().max().unwrap_or(0);
        let absent = self.absent_tombstones.values().copied().max().unwrap_or(0);
        VectorVersion::new(rows.max(absent))
    }

    /// Every live id with its version. What an owner-map rebuild needs: the id
    /// says which rows exist, the version says which copy of a row is the one
    /// to serve.
    #[must_use]
    pub fn live_ids_with_versions(&self) -> Vec<(u64, VectorVersion)> {
        self.ids
            .iter()
            .enumerate()
            .filter(|&(row, _)| self.live.contains(row))
            .map(|(row, &id)| (id, VectorVersion::new(self.versions[row])))
            .collect()
    }

    /// Live ids with their versions from row `from`, `max` rows visited at
    /// most, dead ones included: the disk index's window contract over one
    /// layer, so windows resumed at their `next` take each live id once
    /// while the index is unchanged.
    pub fn live_window(
        &self,
        from: usize,
        max: usize,
        out: &mut Vec<(usize, u64, VectorVersion)>,
    ) -> crate::LiveWindow {
        let len = self.ids.len();
        let end = from.saturating_add(max).min(len);
        for row in from.min(len)..end {
            if self.live.contains(row) {
                out.push((row, self.ids[row], VectorVersion::new(self.versions[row])));
            }
        }
        crate::LiveWindow {
            len,
            next: end.max(from.min(len)),
            shape: crate::vamana::layer_shape([len, self.live.count_ones(..)]),
        }
    }

    /// Up to `limit` live ids with their versions, after at most `limit`
    /// rows visited, dead ones included; `visited` is the receipt. The same
    /// contract as the disk index's, so a caller sampling either pays the
    /// same bounded price and may get fewer ids than the bound.
    #[must_use]
    pub fn sample_live_ids_with_versions(&self, limit: usize) -> crate::LiveSample {
        let mut ids = Vec::with_capacity(limit.min(1024));
        let mut visited = 0usize;
        for (row, &id) in self.ids.iter().enumerate() {
            if visited >= limit {
                break;
            }
            visited += 1;
            if self.live.contains(row) {
                ids.push((id, VectorVersion::new(self.versions[row])));
            }
        }
        crate::LiveSample { ids, visited }
    }

    /// Top-`k` `(id, cosine)` matches for `query`, highest cosine first. A `k`
    /// above the live row count is clamped before any heap is sized.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search(&mut self, query: &[f32], k: usize) -> Vec<(u64, f32)> {
        self.search_stats(query, k).0
    }

    /// [`search`](Self::search) with what the scan did. The exact path
    /// (`F32`) is one phase: a cosine per live row (`candidates`,
    /// `score_ns`), no re-rank. The quantized paths are two: a proxy scan
    /// over the rows the kernel processed (`candidates`, `score_ns`; the tq4
    /// block kernel scores whole blocks, dead lanes included, the row-major
    /// paths visit live rows only), then an f32 cosine for each survivor
    /// (`rerank_reads` of a `rerank_budget` width, `rerank_ns`, in RAM). Any
    /// one-time preparation this search happened to pay is `prepare_ns`,
    /// outside both. `None` when nothing ran: a `k` of zero, or no live
    /// row.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search_stats(
        &mut self,
        query: &[f32],
        k: usize,
    ) -> (Vec<(u64, f32)>, Option<SearchStats>) {
        self.search_stats_excluding(query, k, None)
    }

    /// [`search_stats`](Self::search_stats) without the rows `exclude` rules
    /// out (see [`Exclude`](crate::Exclude)), on every path: exact, quantized
    /// and block.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search_stats_excluding(
        &mut self,
        query: &[f32],
        k: usize,
        exclude: Option<crate::Exclude<'_>>,
    ) -> (Vec<(u64, f32)>, Option<SearchStats>) {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if k == 0 || self.live_count == 0 {
            return (Vec::new(), None);
        }
        let k = k.min(self.live_count);
        let mut stats = SearchStats {
            plan: SearchPlan::FlatScan,
            ..SearchStats::default()
        };
        let hits = match self.kind {
            QuantKind::F32 => self.search_exact(query, k, exclude, &mut stats),
            // 4-bit TurboQuant goes through the block-32 kernel, which scores
            // 32 rows against one pre-computed LUT instead of one row per ADC
            // call: 939 ns against 11.9 us for the scalar reference on an M1
            // Pro. Same candidate width, same liveness filter, same exact-f32
            // rerank, so the answer is the row-major path's answer. It returns
            // None when the layout is unavailable (a tier mismatch, or a
            // corpus with fewer rows than one block), and then the row-major
            // path runs.
            QuantKind::TurboQuant { bits: 4 } => {
                match self.search_block_tq4_stats(query, k, exclude, &mut stats) {
                    Some(hits) => hits,
                    None => self.search_quantized(query, k, exclude, &mut stats),
                }
            }
            QuantKind::Int8
            | QuantKind::Binary
            | QuantKind::Pq { .. }
            | QuantKind::TurboQuant { .. } => self.search_quantized(query, k, exclude, &mut stats),
        };
        (hits, Some(stats))
    }

    /// Build the quantized form if an insert invalidated it, and charge the
    /// time to the search that happened to pay it.
    fn prepare_quant(&mut self, stats: &mut SearchStats) {
        if self.quant.is_none() {
            let t0 = Instant::now();
            self.quant = Some(match (self.space, self.kind) {
                (Space::Dot | Space::L2, QuantKind::TurboQuant { bits }) => {
                    // A dead row is never scored, so it is read as zero: it
                    // would pull the axis away from the live ones.
                    let dead = vec![0.0; self.dim];
                    QuantizedVectors::build_turboquant_split_streaming(
                        self.ids.len(),
                        self.dim,
                        bits,
                        self.space,
                        |emit| {
                            for (row, v) in self.f32_data.chunks_exact(self.dim).enumerate() {
                                emit(if self.live.contains(row) { v } else { &dead });
                            }
                            Ok(())
                        },
                    )
                    .expect("rows in memory cannot fail to read")
                }
                _ => QuantizedVectors::build_cosine(&self.f32_data, self.dim, self.kind),
            });
            stats.prepare_ns += t0.elapsed().as_nanos() as u64;
        }
    }

    /// Exact path: f32 cosine over every live row, no quantization.
    fn search_exact(
        &self,
        query: &[f32],
        k: usize,
        exclude: Option<crate::Exclude<'_>>,
        stats: &mut SearchStats,
    ) -> Vec<(u64, f32)> {
        let t0 = Instant::now();
        let top = self.select_top_k(k, exclude, |row| OrderedFloat(self.score(query, row)));
        stats.candidates = self.live_count as u64;
        stats.score_ns = t0.elapsed().as_nanos() as u64;
        top.into_iter()
            .map(|(score, row)| (self.ids[row], score.into_inner()))
            .collect()
    }

    /// Quantized path: scan the quantized proxy for candidates, re-rank exact.
    fn search_quantized(
        &mut self,
        query: &[f32],
        k: usize,
        exclude: Option<crate::Exclude<'_>>,
        stats: &mut SearchStats,
    ) -> Vec<(u64, f32)> {
        self.prepare_quant(stats);
        let quant = self.quant.as_ref().expect("quant just built");
        let t_scan = Instant::now();
        let code = quant.quantize_query(&self.space.prepare(query));

        let width = rerank_width(k).min(self.live_count);
        let candidates = self.select_top_k(width, exclude, |row| quant.proxy(row, &code));
        stats.candidates = self.live_count as u64;
        stats.score_ns = t_scan.elapsed().as_nanos() as u64;

        // The re-rank: an exact cosine per survivor, then the order.
        let t_rerank = Instant::now();
        stats.rerank_budget = width as u64;
        stats.rerank_reads = candidates.len() as u64;
        let scored: Vec<(u64, f32)> = candidates
            .into_iter()
            .map(|(_, row)| (self.ids[row], self.score(query, row)))
            .collect();
        let scored = Self::best_k(scored, k);
        stats.rerank_ns = t_rerank.elapsed().as_nanos() as u64;
        scored
    }

    /// Whether `row` may answer: live, and not ruled out by `exclude`.
    fn answers(&self, row: usize, exclude: Option<crate::Exclude<'_>>) -> bool {
        self.live.contains(row)
            && !exclude.is_some_and(|e| e(self.ids[row], VectorVersion::new(self.versions[row])))
    }

    /// Exact score of `query` against the f32 vector stored at `row`.
    fn score(&self, query: &[f32], row: usize) -> f32 {
        self.space
            .similarity(query, &self.f32_data[row * self.dim..(row + 1) * self.dim])
    }

    /// Search using the block-32 SIMD scoring path for `TurboQuant`
    /// 4-bit. Returns the top-`k` `(id, cosine)` pairs after a
    /// candidate-and-rerank pass: the block kernel preselects
    /// `rerank_width(k)` candidates by their proxy score, then each
    /// candidate is reranked with the exact f32 cosine against the
    /// stored f32 vectors. Equivalent semantics to
    /// `search_quantized` for `bits = 4`,
    /// just routed through the block-32 layout.
    ///
    /// Returns `None` (delegating to the row-major path is the
    /// caller's responsibility) when the tier is not
    /// `TurboQuant { bits = 4 }`, or the space is not cosine.
    ///
    /// # Panics
    ///
    /// Panics if `query.len() != dim`.
    pub fn search_block_tq4(&mut self, query: &[f32], k: usize) -> Option<Vec<(u64, f32)>> {
        let mut stats = SearchStats::default();
        self.search_block_tq4_stats(query, k, None, &mut stats)
    }

    /// [`search_block_tq4`](Self::search_block_tq4) filling `stats`: the
    /// rows the kernel processed (whole blocks, dead lanes included, plus
    /// the live tail), the cosines of the re-rank, and the one-time layout
    /// build if this search paid it.
    fn search_block_tq4_stats(
        &mut self,
        query: &[f32],
        k: usize,
        exclude: Option<crate::Exclude<'_>>,
        stats: &mut SearchStats,
    ) -> Option<Vec<(u64, f32)>> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        use skeg_simd::{
            BLOCK as TQ4_BLOCK, build_tq4_lut_f32, quantize_tq4_lut_u8, tq4_block32_score_u8,
        };

        assert_eq!(query.len(), self.dim, "query dim mismatch");
        // Block path is TurboQuant-bits-4-only. Pre-empt the build
        // call for the F32 tier, which would panic in
        // `QuantizedVectors::build`.
        // shortcut: the block kernel reads only codes and scales, not the exact
        // part of a dot or L2 split code; those scan row by row until it does.
        if !matches!(self.kind, QuantKind::TurboQuant { bits: 4 }) || self.space != Space::Cosine {
            return None;
        }
        if k == 0 || self.live_count == 0 {
            return Some(Vec::new());
        }

        self.prepare_quant(stats);
        let quant = self.quant.as_ref().expect("quant just built");
        if !quant.supports_tq4_block() {
            return None;
        }

        // Once per build of the codes. The block kernel iterates
        // byte-group-major so every byte is touched exactly once per query -
        // sequential memory pattern at minimal compute cost.
        if !self.tq4_blocks {
            let t_layout = Instant::now();
            let quant = self.quant.as_mut().expect("quant just built");
            self.tq4_blocks = quant.interleave_tq4_blocks();
            assert!(self.tq4_blocks, "a flat index owns its codes");
            stats.prepare_ns += t_layout.elapsed().as_nanos() as u64;
        }
        let quant = self.quant.as_ref().expect("quant just built");
        let blocks = quant.tq4_codes().expect("guarded above");
        let t_scan = Instant::now();
        let n = quant.len();
        let n_blocks = n / TQ4_BLOCK;
        let n_groups = self.dim / 2;
        let block_stride = n_groups * TQ4_BLOCK;

        // Per-query LUT pre-compute: prepare + rotate the query so the
        // inner product over the rotated codes tracks the space's order.
        let unit = self.space.prepare(query);
        let q_rot = quant.tq4_rotate_query(&unit).expect("guarded above");
        let centroids_slice = quant.tq4_centroids().expect("guarded above");
        let mut centroids: [f32; 16] = [0.0; 16];
        centroids.copy_from_slice(&centroids_slice[..16]);
        let scales = quant.tq4_scales().expect("guarded above");

        let mut lut_f32 = vec![0.0f32; n_groups * 32];
        let mut lut_u8 = vec![0u8; n_groups * 32];
        build_tq4_lut_f32(&q_rot, &centroids, self.dim, &mut lut_f32);
        let (inv_scale, bias_per_group) = quantize_tq4_lut_u8(&lut_f32, &mut lut_u8);

        // Pre-select with the block kernel; the candidate pool size
        // matches the row-major path's `rerank_width` so recall is
        // comparable. Min-heap keyed on fixed-point score: `peek`
        // returns the weakest kept candidate, replaced when a new
        // candidate scores higher.
        let rerank = rerank_width(k).min(n);
        let mut cands: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::with_capacity(rerank + 1);
        let mut block_out = [0.0f32; TQ4_BLOCK];
        let push_cand =
            |cands: &mut BinaryHeap<Reverse<(i64, usize)>>, score_i64: i64, row: usize| {
                let entry = Reverse((score_i64, row));
                if cands.len() < rerank {
                    cands.push(entry);
                } else if let Some(Reverse((min_score, _))) = cands.peek()
                    && score_i64 > *min_score
                {
                    cands.pop();
                    cands.push(entry);
                }
            };
        for b in 0..n_blocks {
            let block_slice = &blocks[b * block_stride..(b + 1) * block_stride];
            tq4_block32_score_u8(
                block_slice,
                &lut_u8,
                inv_scale,
                bias_per_group,
                self.dim,
                &mut block_out,
            );
            for lane in 0..TQ4_BLOCK {
                let row = b * TQ4_BLOCK + lane;
                if !self.answers(row, exclude) {
                    continue;
                }
                let score = block_out[lane] * scales[row];
                let score_i64 = (score * TQ_PROXY_SCALE) as i64;
                push_cand(&mut cands, score_i64, row);
            }
        }
        // Tail: rows in `[n_blocks * BLOCK, n)` scored via the
        // existing row-major proxy so the candidate set covers the
        // full corpus when N % 32 != 0.
        let tail_start = n_blocks * TQ4_BLOCK;
        // What the kernel processed: every lane of every block, then the
        // live rows of the tail.
        let mut rows_processed = (n_blocks * TQ4_BLOCK) as u64;
        if tail_start < n {
            let code = quant.quantize_query(query);
            for row in tail_start..n {
                if !self.answers(row, exclude) {
                    continue;
                }
                rows_processed += 1;
                let proxy = quant.proxy(row, &code);
                push_cand(&mut cands, i64::from(proxy), row);
            }
        }
        stats.candidates = rows_processed;
        stats.score_ns = t_scan.elapsed().as_nanos() as u64;
        // The re-rank: an exact cosine per survivor, then the order.
        let t_rerank = Instant::now();
        stats.rerank_budget = rerank as u64;
        stats.rerank_reads = cands.len() as u64;

        // Rerank with exact f32 cosine against the source-of-truth
        // vectors. Same pattern as the row-major search path.
        let scored: Vec<(u64, f32)> = cands
            .into_iter()
            .map(|Reverse((_, row))| (self.ids[row], self.score(query, row)))
            .collect();
        let scored = Self::best_k(scored, k);
        stats.rerank_ns = t_rerank.elapsed().as_nanos() as u64;
        Some(scored)
    }

    /// Up to this many, keeping `k` as the candidates arrive costs less than
    /// holding them all: past it the scratch block stops being small and a
    /// single partition over everything is cheaper - 365 us against 191 at
    /// k=1000 over 100,000 candidates, and 2182 against 356 at k=10,000.
    const HEAP_UP_TO: usize = 128;

    /// How many candidates the small-`k` selection holds on top of the `k` it
    /// is keeping. Large enough that the partition is amortised over a block
    /// rather than run per candidate, small enough that the scratch stays a
    /// few kilobytes: at k=128 it is 10 KiB.
    const SELECTION_BLOCK: usize = 512;

    /// The order every path agrees on: higher score first, and on equal
    /// scores the smaller id.
    ///
    /// One comparison for the heap and for every sort, because two that merely
    /// look alike are not the same: `OrderedFloat` calls -0.0 and +0.0 equal
    /// and `total_cmp` puts -0.0 first, so a heap keyed on one and a sort on
    /// the other answered with different ids for the same data, depending on
    /// which `k` sent the query down which path.
    fn rank(a: &(u64, f32), b: &(u64, f32)) -> std::cmp::Ordering {
        b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
    }

    /// The `k` best of `scored`, best first - higher score, and on equal
    /// scores the smaller id.
    ///
    /// Returning ten of a hundred thousand candidates does not require
    /// ordering the other ninety-nine thousand nine hundred and ninety. Which
    /// way of not ordering them is cheapest depends on `k` and on the data: a
    /// heap for a handful, a partition for more, and neither when the
    /// candidates already arrive in order - a degenerate shape for a heap,
    /// which then replaces its weakest on almost every candidate (4.16 ms at
    /// k=1000 where a sort took 0.13).
    fn best_k(mut scored: Vec<(u64, f32)>, k: usize) -> Vec<(u64, f32)> {
        if k == 0 {
            return Vec::new();
        }
        if k >= scored.len() {
            scored.sort_unstable_by(Self::rank);
            return scored;
        }
        if k <= Self::HEAP_UP_TO {
            return Self::best_k_small(scored, k);
        }
        // Already in order, one way or the other: there is nothing to select,
        // and a partition would shuffle a sorted array to find that out.
        if scored.is_sorted_by(|a, b| Self::rank(a, b) != std::cmp::Ordering::Greater) {
            scored.truncate(k);
            return scored;
        }
        if scored.is_sorted_by(|a, b| Self::rank(a, b) != std::cmp::Ordering::Less) {
            scored.reverse();
            scored.truncate(k);
            return scored;
        }
        scored.select_nth_unstable_by(k, Self::rank);
        scored.truncate(k);
        scored.sort_unstable_by(Self::rank);
        scored
    }

    /// `best_k` for a handful, over candidates that are already in hand.
    fn best_k_small(scored: Vec<(u64, f32)>, k: usize) -> Vec<(u64, f32)> {
        Self::best_k_from(scored.into_iter(), k)
    }

    /// `best_k_small` over hits that have not been collected: the caller
    /// scores as it goes and nothing holds them all.
    fn best_k_from(hits: impl Iterator<Item = (u64, f32)>, k: usize) -> Vec<(u64, f32)> {
        let mut select = BlockSelect::new(k);
        for hit in hits {
            select.offer(hit);
        }
        select.finish()
    }

    /// The `k` live rows with the greatest `key`, returned best-first.
    fn select_top_k<K, F>(
        &self,
        k: usize,
        exclude: Option<crate::Exclude<'_>>,
        mut key: F,
    ) -> Vec<(K, usize)>
    where
        K: Ord,
        F: FnMut(usize) -> K,
    {
        // Bounded min-heap: the root is the weakest of the current best `k`.
        let mut heap: BinaryHeap<Reverse<(K, usize)>> =
            BinaryHeap::with_capacity(k.saturating_add(1));
        for row in self.live.ones() {
            if exclude.is_some_and(|e| e(self.ids[row], VectorVersion::new(self.versions[row]))) {
                continue;
            }
            let entry = Reverse((key(row), row));
            if heap.len() < k {
                heap.push(entry);
            } else if heap.peek().is_some_and(|weakest| entry.0 > weakest.0) {
                heap.pop();
                heap.push(entry);
            }
        }
        let mut out: Vec<(K, usize)> = heap.into_iter().map(|Reverse(pair)| pair).collect();
        // `K` is generic and only `Ord`-bound; `sort_unstable_by_key`
        // would require an extra `Copy` or `Clone` bound. Direct
        // comparator is the cleanest option.
        #[allow(clippy::unnecessary_sort_by)]
        out.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        out
    }
}

#[cfg(test)]
#[path = "flat_topk_tests.rs"]
mod topk_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Deterministic random unit-ish vectors.
    fn random_vectors(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect())
            .collect()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na * nb == 0.0 { 0.0 } else { dot / (na * nb) }
    }

    /// Brute-force exact top-k ids by cosine, highest first.
    fn brute_force(vectors: &[Vec<f32>], query: &[f32], k: usize) -> Vec<u64> {
        let mut scored: Vec<(OrderedFloat<f32>, u64)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (OrderedFloat(cosine(query, v)), i as u64))
            .collect();
        scored.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
        scored.into_iter().take(k).map(|(_, id)| id).collect()
    }

    /// The selection answers what a full sort would, at every k that matters.
    ///
    /// Scores AND ids: a comparison on scores alone would pass a selection
    /// that returned different rows with the same distances, which is exactly
    /// what a tie makes possible.
    #[test]
    fn the_bounded_selection_answers_what_a_full_sort_would() {
        let mut scored: Vec<(u64, f32)> = (0..1_000u64)
            .map(|id| (id, ((id * 37) % 101) as f32 / 101.0))
            .collect();
        // Ties everywhere: a hundred distinct scores over a thousand rows.
        for k in [0usize, 1, 7, 10, 499, 500, 999, 1_000, 1_001] {
            let mut want = scored.clone();
            want.sort_unstable_by_key(|&(id, score)| {
                std::cmp::Reverse((OrderedFloat(score), std::cmp::Reverse(id)))
            });
            want.truncate(k);
            assert_eq!(
                FlatIndex::best_k(scored.clone(), k),
                want,
                "k={k} disagreed with a full sort"
            );
        }
        // And the rule itself: equal scores, smaller id first.
        scored = vec![(9, 0.5), (3, 0.5), (7, 0.9), (1, 0.5)];
        assert_eq!(
            FlatIndex::best_k(scored, 3),
            vec![(7, 0.9), (1, 0.5), (3, 0.5)],
            "a tie was not broken by the smaller id"
        );
    }

    /// Ten of a hundred thousand are ten in memory, not a hundred thousand.
    ///
    /// The scores are computed one at a time and offered to the selection as
    /// they come; holding them all to keep ten is a megabyte per query that
    /// nothing reads again.
    #[test]
    fn a_small_k_does_not_hold_every_candidate() {
        let dim = 8;
        let mut index = FlatIndex::new(dim, QuantKind::F32);
        let rows = random_vectors(100_000, dim, 7);
        for (i, v) in rows.iter().enumerate() {
            index.insert(i as u64, v);
        }
        let ids: Vec<u64> = (0..100_000u64).collect();

        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        let got = index.score_ids(&rows[0], &ids, 10);
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert_eq!(got.len(), 10);

        // A `(u64, f32)` for every candidate would be 1.2 MB. What it may
        // hold instead is the scratch block, and that is the bound worth
        // asserting: it is the one that does not grow with the candidates.
        let bound = (10 + FlatIndex::SELECTION_BLOCK) * size_of::<(u64, f32)>() + 4096;
        println!("peak for k=10 over {} candidates: {peak}", ids.len());
        assert!(
            peak <= bound as isize,
            "keeping ten of {} candidates held {peak} bytes, over {bound}",
            ids.len()
        );
    }

    /// The same `k` whatever order the candidates arrive in.
    ///
    /// The selection keeps a block and refuses anything that loses to the
    /// worst it is holding, so both halves have to be right: worst-first
    /// input is accepted at every step and refills the block repeatedly,
    /// best-first is refused after the first `k`, and all-equal scores decide
    /// on the id alone.
    #[test]
    fn the_selection_answers_the_same_in_any_input_order() {
        let dim = 4;
        for equal in [false, true] {
            let mut index = FlatIndex::new(dim, QuantKind::F32);
            let n = 4 * FlatIndex::SELECTION_BLOCK + 37;
            for id in 0..n as u64 {
                let x = if equal { 0.5 } else { id as f32 / n as f32 };
                index.insert(id, &[x, (1.0 - x * x).sqrt(), 0.0, 0.0]);
            }
            let query = [1.0, 0.0, 0.0, 0.0];
            let best: Vec<u64> = (0..n as u64).collect();
            let reference = index.score_ids(&query, &best, n);
            let worst: Vec<u64> = reference.iter().rev().map(|&(id, _)| id).collect();
            let mut shuffled: Vec<u64> = reference.iter().map(|&(id, _)| id).collect();
            let mut state = 0x2545_f491_4f6c_dd1du64;
            for at in (1..shuffled.len()).rev() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                shuffled.swap(at, state as usize % (at + 1));
            }
            for k in [1usize, 10, 128, FlatIndex::SELECTION_BLOCK + 1] {
                for ids in [&best, &worst, &shuffled] {
                    let (got, stats) = index.score_ids_stats(&query, ids, k);
                    assert_eq!(got, reference[..k], "equal={equal} k={k}");
                    assert_eq!(
                        stats.expect("a scan happened").candidates,
                        n as u64,
                        "every live match is a candidate whatever the order"
                    );
                }
            }
        }
    }

    /// Nothing to choose from, and more asked for than there is.
    #[test]
    fn the_bounded_selection_handles_its_edges() {
        assert!(FlatIndex::best_k(Vec::new(), 10).is_empty());
        assert!(FlatIndex::best_k(vec![(1, 1.0)], 0).is_empty());
        assert_eq!(FlatIndex::best_k(vec![(1, 1.0)], 10), vec![(1, 1.0)]);
        // Duplicated ids are the caller's business, not the selection's: it
        // orders what it is given.
        assert_eq!(
            FlatIndex::best_k(vec![(4, 0.1), (4, 0.9)], 2),
            vec![(4, 0.9), (4, 0.1)]
        );
    }

    #[test]
    fn vset_vsearch_k1_returns_the_query_vector() {
        let dim = 64;
        let vectors = random_vectors(50, dim, 1);
        let mut index = FlatIndex::new(dim, QuantKind::F32);
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        // Query equals stored vector #7: it must come back first, cosine ~1.
        let hits = index.search(&vectors[7], 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 7);
        assert!((hits[0].1 - 1.0).abs() < 1e-4, "cosine {}", hits[0].1);
    }

    #[test]
    fn search_excludes_tombstoned() {
        let dim = 32;
        let vectors = random_vectors(40, dim, 2);
        let mut index = FlatIndex::new(dim, QuantKind::F32);
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        // Vector #11 is the exact match for its own query; delete it.
        assert!(index.delete(11));
        assert!(!index.contains(11));
        let hits = index.search(&vectors[11], 10);
        assert!(
            hits.iter().all(|&(id, _)| id != 11),
            "tombstoned id returned"
        );
        assert_eq!(index.len(), 39);
    }

    #[test]
    fn overwrite_updates_vector_in_place() {
        let dim = 16;
        let mut index = FlatIndex::new(dim, QuantKind::F32);
        let v1 = vec![1.0f32; dim];
        let mut v2 = vec![-1.0f32; dim];
        v2[0] = 1.0;
        index.insert(7, &v1);
        index.insert(9, &v2);
        index.insert(7, &v2); // overwrite id 7 with v2
        assert_eq!(index.len(), 2);
        // Querying v2 must now find both id 7 and id 9 at cosine ~1.
        let hits = index.search(&v2, 2);
        let ids: Vec<u64> = hits.iter().map(|&(id, _)| id).collect();
        assert!(ids.contains(&7) && ids.contains(&9), "ids {ids:?}");
    }

    #[test]
    fn get_returns_stored_vector_or_none() {
        let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut index = FlatIndex::new(v.len(), QuantKind::F32);
        index.insert(5, &v);
        assert_eq!(index.get(5), Some(v));
        assert_eq!(index.get(404), None);
        index.delete(5);
        assert_eq!(index.get(5), None);
    }

    #[test]
    fn empty_index_and_zero_k_return_nothing() {
        let mut index = FlatIndex::new(8, QuantKind::F32);
        assert!(index.search(&[0.0; 8], 5).is_empty());
        index.insert(1, &[1.0; 8]);
        assert!(index.search(&[1.0; 8], 0).is_empty());
    }

    proptest::proptest! {
        /// The F32 flat scan must reproduce the brute-force cosine ranking.
        #[test]
        fn flat_scan_f32_matches_brute_force(
            seed in 0u64..256,
            n in 5usize..60,
            k in 1usize..10,
        ) {
            let dim = 48;
            let vectors = random_vectors(n, dim, seed);
            let query = random_vectors(1, dim, seed ^ 0xABCD).pop().unwrap();
            let mut index = FlatIndex::new(dim, QuantKind::F32);
            for (i, v) in vectors.iter().enumerate() {
                index.insert(i as u64, v);
            }
            let got: Vec<u64> = index.search(&query, k).into_iter().map(|(id, _)| id).collect();
            let want = brute_force(&vectors, &query, k.min(n));
            proptest::prop_assert_eq!(got, want);
        }
    }

    /// Int8 quantization with f32 re-rank keeps recall@10 effectively perfect.
    #[test]
    #[allow(clippy::cast_precision_loss)] // small test counts, well within f64
    fn int8_recall_at_10() {
        let dim = 128;
        let n = 1_000;
        let vectors = random_vectors(n, dim, 42);
        let mut int8 = FlatIndex::new(dim, QuantKind::Int8);
        for (i, v) in vectors.iter().enumerate() {
            int8.insert(i as u64, v);
        }
        let queries = random_vectors(50, dim, 777);
        let mut hits = 0usize;
        let mut total = 0usize;
        for q in &queries {
            let want: Vec<u64> = brute_force(&vectors, q, 10);
            let got: Vec<u64> = int8.search(q, 10).into_iter().map(|(id, _)| id).collect();
            hits += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
        }
        let recall = hits as f64 / total as f64;
        assert!(recall >= 0.99, "int8 recall@10 = {recall:.4}");
    }

    /// `TurboQuant` 4-bit block-32 path: same semantic guarantee as the
    /// row-major search (exact-match query returns its own id at top-1)
    /// and recall@10 stays >= 0.95 across a 256-vector corpus.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn tq4_block_search_recovers_exact_match_and_high_recall() {
        let dim = 64;
        let n = 256;
        let vectors = random_vectors(n, dim, 4242);
        let mut index = FlatIndex::new(dim, QuantKind::TurboQuant { bits: 4 });
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        for probe in [0usize, 33, 128, 200] {
            let hits = index
                .search_block_tq4(&vectors[probe], 5)
                .expect("tq4 path available");
            assert_eq!(hits[0].0, probe as u64, "block tq4 missed exact match");
            assert!((hits[0].1 - 1.0).abs() < 1e-3, "cosine self {}", hits[0].1);
        }
        // recall@10 vs brute force across a query set.
        let queries = random_vectors(20, dim, 8888);
        let mut hits = 0usize;
        let mut total = 0usize;
        for q in &queries {
            let want = brute_force(&vectors, q, 10);
            let got: Vec<u64> = index
                .search_block_tq4(q, 10)
                .expect("tq4 path available")
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            hits += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
        }
        let recall = hits as f64 / total as f64;
        assert!(recall >= 0.95, "tq4 block recall@10 = {recall:.4}");
    }

    /// The public entry point must route 4-bit `TurboQuant` through the block
    /// kernel. Before this wiring the block path existed, was tested, was
    /// 12.7x its scalar reference, and nothing outside the tests ever called
    /// it.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn search_routes_tq4_through_the_block_path() {
        let dim = 64;
        let n = 256;
        let vectors = random_vectors(n, dim, 4242);
        let mut index = FlatIndex::new(dim, QuantKind::TurboQuant { bits: 4 });
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        for q in &random_vectors(8, dim, 5150) {
            let via_search = index.search(q, 10);
            let via_block = index
                .search_block_tq4(q, 10)
                .expect("tq4 path must be available");
            assert_eq!(via_search, via_block, "search did not take the block path");
        }
    }

    /// A corpus smaller than one 32-row block has no whole block to score, so
    /// every row goes through the block path's row-major tail. The answer must
    /// still be right, which is what stops the wiring above from silently
    /// dropping the first 31 vectors of a young index.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn search_tq4_is_correct_below_one_block() {
        let dim = 64;
        let n = 20;
        let vectors = random_vectors(n, dim, 909);
        let mut index = FlatIndex::new(dim, QuantKind::TurboQuant { bits: 4 });
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        for probe in [0usize, 7, 19] {
            let hits = index.search(&vectors[probe], 3);
            assert_eq!(hits.len(), 3, "expected 3 hits from a 20-row corpus");
            assert_eq!(hits[0].0, probe as u64, "exact match not at top-1");
        }
    }

    /// The rows after the last whole block compete with the block rows on one
    /// scale. The 64 rows close to the query fill two blocks and exactly the
    /// candidate width, so all of them reach the exact re-rank unless a far
    /// row of the tail takes a place.
    #[test]
    fn far_rows_in_the_tq4_tail_take_no_place_from_close_ones() {
        let dim = 64;
        for (seed, q) in random_vectors(8, dim, 31).iter().enumerate() {
            let noise = random_vectors(64 + 31, dim, 100 + seed as u64);
            let rows: Vec<Vec<f32>> = noise
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let (near, far) = if i < 64 { (1.0, 0.05) } else { (0.3, 1.0) };
                    q.iter().zip(e).map(|(x, y)| near * x + far * y).collect()
                })
                .collect();
            let mut index = FlatIndex::new(dim, QuantKind::TurboQuant { bits: 4 });
            let mut exact = FlatIndex::new(dim, QuantKind::F32);
            for (i, v) in rows.iter().enumerate() {
                index.insert(i as u64, v);
                exact.insert(i as u64, v);
            }
            assert_eq!(index.search(q, 8), exact.search(q, 8), "query {seed}");
        }
    }

    /// One row short of a block, a whole one, and one row past it, around the
    /// first block and the second: every row answers, dead ones never do.
    #[test]
    fn tq4_answers_as_exact_around_a_block_boundary() {
        let dim = 64;
        for n in [31, 32, 33, 63, 64] {
            let rows = random_vectors(n, dim, 400 + n as u64);
            let mut index = FlatIndex::new(dim, QuantKind::TurboQuant { bits: 4 });
            let mut exact = FlatIndex::new(dim, QuantKind::F32);
            for (i, v) in rows.iter().enumerate() {
                index.insert(i as u64, v);
                exact.insert(i as u64, v);
            }
            // The candidate width covers every row, so the answers are equal.
            for q in &random_vectors(5, dim, 77) {
                assert_eq!(index.search(q, n), exact.search(q, n), "{n} rows");
            }
            for id in [0, 30, n as u64 - 1] {
                index.delete(id);
                exact.delete(id);
            }
            for q in &random_vectors(5, dim, 78) {
                let got = index.search(q, n);
                assert_eq!(got.len(), index.len(), "{n} rows, some deleted");
                assert_eq!(got, exact.search(q, n), "{n} rows, some deleted");
            }
        }
    }

    /// A cosine does not see a vector's length, so stretching rows and query
    /// leaves every answer as it was. The factors are powers of two: the
    /// arithmetic is then exact and the answers match bit for bit.
    #[test]
    fn row_and_query_lengths_change_no_cosine_answer() {
        let dim = 64;
        let rows = random_vectors(300, dim, 5);
        for kind in [
            QuantKind::F32,
            QuantKind::Int8,
            QuantKind::Binary,
            QuantKind::TurboQuant { bits: 1 },
            QuantKind::TurboQuant { bits: 2 },
            QuantKind::TurboQuant { bits: 4 },
        ] {
            let mut plain = FlatIndex::new(dim, kind);
            let mut stretched = FlatIndex::new(dim, kind);
            for (i, v) in rows.iter().enumerate() {
                let by = [0.125f32, 1.0, 16.0, 2.0, 0.5][i % 5];
                plain.insert(i as u64, v);
                stretched.insert(i as u64, &v.iter().map(|x| x * by).collect::<Vec<_>>());
            }
            for q in &random_vectors(10, dim, 7) {
                let want = plain.search(q, 10);
                for by in [1.0f32, 0.25, 32.0] {
                    let q: Vec<f32> = q.iter().map(|x| x * by).collect();
                    assert_eq!(stretched.search(&q, 10), want, "{kind:?}, query x{by}");
                }
            }
        }
    }

    /// `search_block_tq4` must refuse to handle non-TurboQuant tiers
    /// (returns None so the caller falls back to row-major).
    #[test]
    fn tq4_block_returns_none_for_non_tq4_tier() {
        let dim = 32;
        let vectors = random_vectors(64, dim, 1);
        let mut index = FlatIndex::new(dim, QuantKind::F32);
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        assert!(index.search_block_tq4(&vectors[0], 5).is_none());
    }

    /// Binary quantization is coarse but the exact-match vector still ranks
    /// first after re-rank (its Hamming distance to itself is zero).
    #[test]
    fn binary_finds_exact_match() {
        let dim = 256;
        let vectors = random_vectors(500, dim, 9);
        let mut index = FlatIndex::new(dim, QuantKind::Binary);
        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u64, v);
        }
        for probe in [0usize, 123, 499] {
            let hits = index.search(&vectors[probe], 5);
            assert_eq!(hits[0].0, probe as u64, "binary search missed exact match");
            assert!((hits[0].1 - 1.0).abs() < 1e-4);
        }
    }

    /// The flat backend answers the same three questions the disk one does,
    /// and it has to answer them the same way: a shard does not know which
    /// backend it holds when it relocates a row.
    #[test]
    fn an_older_copy_never_wins_against_a_newer_one() {
        let mut index = FlatIndex::new(4, QuantKind::F32);
        index.insert_versioned(1, &[1.0; 4], VectorVersion::new(5));
        // The straggler: the same row as some earlier write saw it.
        index.insert_versioned(1, &[9.0; 4], VectorVersion::new(3));
        assert_eq!(index.get(1), Some(vec![1.0; 4]), "the newer copy stands");
        assert_eq!(index.version_of(1), VectorVersion::new(5));

        // An equal version applies: that is what leaves an unversioned index
        // on last-write-wins.
        index.insert_versioned(1, &[7.0; 4], VectorVersion::new(5));
        assert_eq!(index.get(1), Some(vec![7.0; 4]));

        // A delete is a write like any other, in both directions.
        assert!(index.delete_versioned(1, VectorVersion::new(9)));
        index.insert_versioned(1, &[9.0; 4], VectorVersion::new(8));
        assert!(index.get(1).is_none(), "the delete stands");
        assert_eq!(index.len(), 0);
        index.insert_versioned(1, &[2.0; 4], VectorVersion::new(10));
        assert_eq!(index.get(1), Some(vec![2.0; 4]), "and is overtaken in turn");

        // A versioned delete of an id this index has never held still records
        // the tombstone, or a replica written from a copy read before the
        // delete would arrive with nothing to lose against.
        assert!(!index.delete_versioned(42, VectorVersion::new(20)));
        index.insert_versioned(42, &[3.0; 4], VectorVersion::new(19));
        assert!(
            index.get(42).is_none(),
            "the straggler must not resurrect it"
        );
        assert_eq!(
            index.live_ids_with_versions(),
            vec![(1, VectorVersion::new(10))]
        );
    }

    /// A legacy delete of an unknown id stays what it was: nothing.
    #[test]
    fn a_legacy_delete_of_an_unknown_id_allocates_nothing() {
        let mut index = FlatIndex::new(4, QuantKind::F32);
        assert!(!index.delete(7));
        assert_eq!(index.resident_bytes(), 0);
        assert!(index.live_ids().is_empty());
    }

    /// A delete of an id this index has never held must not allocate vector
    /// storage. A whole dead ROW - `dim` f32 plus the id, version, map entry
    /// and liveness bit - is something nothing ever reclaims, and
    /// `SKEG.VDEL idx <random>` in a loop would turn it into unbounded growth.
    /// Measured at 768 dimensions: 10 000 such deletes cost 30,7 MB with zero
    /// live rows, and a RAM report counting live rows only shows none of it.
    ///
    /// What is kept instead is the one thing such a row is there for - the
    /// version, so a replica written from a copy read before the delete cannot
    /// resurrect the row - at 16 bytes rather than 3 072, and counted.
    /// What admission is told covers what the index holds once searched, and
    /// the report says what that is, the 4-bit codes held once.
    #[test]
    fn the_codes_are_counted_before_and_after_they_are_built() {
        let (n, dim) = (200usize, 64usize);
        for (kind, space, code) in [
            (QuantKind::F32, Space::Dot, 0),
            (QuantKind::Int8, Space::Cosine, dim),
            (QuantKind::Binary, Space::Cosine, dim / 8),
            (QuantKind::TurboQuant { bits: 2 }, Space::Cosine, dim / 4),
            (QuantKind::TurboQuant { bits: 2 }, Space::Dot, dim / 4),
            (QuantKind::TurboQuant { bits: 4 }, Space::Cosine, dim / 2),
            (QuantKind::TurboQuant { bits: 4 }, Space::L2, dim / 2),
        ] {
            let mut index = FlatIndex::with_space(dim, kind, space);
            for (id, row) in random_vectors(n, dim, 3).iter().enumerate() {
                index.insert(id as u64, row);
            }
            let promised = index.resident_bytes();
            assert_eq!(index.memory_breakdown().quant_heap, 0, "nothing built yet");
            index.search(&vec![1.0; dim], 5);
            let held = index.memory_breakdown();
            assert_eq!(held.vectors_heap as usize, n * dim * 4);
            assert_eq!(held.codes_heap as usize, n * code, "{kind:?} {space:?}");
            assert_eq!(index.resident_bytes(), promised);
            // The tables a code is read with are a fixed few hundred bytes.
            let rows = (held.vectors_heap + held.quant_heap) as usize;
            assert!(
                rows <= promised + 1024,
                "{kind:?} {space:?}: {rows} of {promised}"
            );
        }
    }

    #[test]
    fn deleting_ids_this_index_never_held_allocates_no_vector_storage() {
        const DIM: usize = 768;
        const N: u64 = 10_000;
        let mut index = FlatIndex::new(DIM, QuantKind::F32);
        index.insert_versioned(1, &vec![1.0; DIM], VectorVersion::new(1));
        let before = index.resident_bytes();

        for id in 0..N {
            assert!(!index.delete_versioned(1_000_000 + id, VectorVersion::new(id + 1)));
        }
        assert_eq!(index.len(), 1, "no delete of an absent id removed anything");

        let grew = index.resident_bytes() - before;
        // Exactly the tombstones, and nothing that scales with `dim`.
        assert_eq!(
            grew,
            N as usize * TOMBSTONE_BYTES,
            "an absent-id delete allocated more than its version"
        );
        // For scale: a dead row each would have been this.
        assert!(
            grew * 100 < N as usize * DIM * 4,
            "two orders of magnitude under a dead row per delete"
        );
        // And it is COUNTED, not invisible - which is the whole point of the
        // number memory admission and `SKEG.STATS` read.
        assert!(grew > 0);

        // The guard the tombstone exists for still holds: id 1_000_005 was
        // deleted at version 6, so a straggler at 5 loses.
        index.insert_versioned(1_000_005, &vec![2.0; DIM], VectorVersion::new(5));
        assert!(
            index.get(1_000_005).is_none(),
            "a straggler older than the tombstone must not resurrect the row"
        );
        assert_eq!(
            index.resident_bytes() - before,
            N as usize * TOMBSTONE_BYTES,
            "a straggler that loses must not allocate either"
        );
        // ...and a newer write does land, and reclaims the tombstone with it.
        index.insert_versioned(1_000_005, &vec![2.0; DIM], VectorVersion::new(9_999_999));
        assert_eq!(index.get(1_000_005), Some(vec![2.0; DIM]));
        assert_eq!(
            index.resident_bytes(),
            before + (N as usize - 1) * TOMBSTONE_BYTES + DIM * 4,
            "the tombstone is released when the row it stood for arrives"
        );
    }
}
