// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Move an index to a contract with another graph space or another code: its
//! codes are built again from the vectors, its vectors and its edges stay.
//!
//! Edges can be walked in any space, so what comes out serves the new
//! contract at once; they only find the neighbours of the space they were
//! built for, until a fold builds the graph again.

use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::contract::{GraphKind, GraphSpec, IndexContract, SearchSpec};
use crate::quant::QuantizedVectors;

use super::{
    ConsolidatePace, DiskVamanaIndex, JobLease, Placement, Segment, base_dir,
    consolidate_thread_cap, format, gone, ivf, new_entry_cache, on_pool, open_segment,
    rebuild_pool,
};

/// What [`DiskVamanaIndex::recode_begin`] hands to a background thread.
pub struct RecodeJob {
    lease: Arc<JobLease>,
    dir: PathBuf,
    base_file: File,
    runs: Vec<u64>,
    contract: IndexContract,
    placement: Placement,
}

/// The codes of an index under a contract, ready for
/// [`DiskVamanaIndex::recode_finish`]. While it lives no fold, merge or delete
/// patch of the index can begin.
pub struct Recoded {
    lease: Arc<JobLease>,
    base_file: File,
    contract: IndexContract,
    base: Codes,
    /// By run number.
    runs: Vec<(u64, Codes)>,
}

struct Codes {
    quant: QuantizedVectors,
    fallback: AtomicBool,
}

impl Codes {
    /// Those of the segment in `dir` under `contract`. The segment's cache
    /// file is left as it is unless the codes are to be mapped from it: it
    /// serves the contract in force, which may yet stay.
    fn build(
        dir: &std::path::Path,
        contract: &IndexContract,
        placement: Placement,
    ) -> io::Result<Self> {
        let (segment, _, _) = open_segment(
            dir,
            contract.code,
            placement.mmap_tier,
            placement.mmap_graph,
            placement.mmap_tier,
            contract.graph.space,
        )?;
        Ok(Self {
            quant: segment.quant,
            fallback: segment.codes_fallback,
        })
    }

    fn swap(&mut self, segment: &mut Segment) {
        std::mem::swap(&mut self.quant, &mut segment.quant);
        std::mem::swap(&mut self.fallback, &mut segment.codes_fallback);
    }
}

impl RecodeJob {
    /// Build the codes: one read of the vectors per segment.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a segment does not read.
    pub fn build(self) -> io::Result<Recoded> {
        // The index is serving: the threads are those of a fold beside it.
        let pool = rebuild_pool(consolidate_thread_cap(ConsolidatePace::Serving));
        let (base, runs) = on_pool(pool.as_ref(), || {
            let base = Codes::build(&self.dir, &self.contract, self.placement)?;
            let runs = self
                .runs
                .iter()
                .map(|seq| {
                    let dir = self.dir.join(format!("run-{seq}"));
                    Ok((*seq, Codes::build(&dir, &self.contract, self.placement)?))
                })
                .collect::<io::Result<_>>()?;
            io::Result::Ok((base, runs))
        })?;
        Ok(Recoded {
            lease: self.lease,
            base_file: self.base_file,
            contract: self.contract,
            base,
            runs,
        })
    }
}

impl Recoded {
    /// The contract these codes are for.
    #[must_use]
    pub fn contract(&self) -> &IndexContract {
        &self.contract
    }
}

impl DiskVamanaIndex {
    /// The contract this index runs under.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // both widths are u32 in a contract
    pub fn contract(&self) -> IndexContract {
        IndexContract {
            space: self.space,
            graph: GraphSpec {
                kind: GraphKind::Vamana,
                space: self.graph_space,
                degree: super::MAX_R as u32,
                l_build: self.l_build as u32,
            },
            code: self.tier,
            search: SearchSpec {
                l: self.l_search as u32,
            },
            rerank: self.rerank,
            cache_mib: self.cache_mib,
        }
    }

    /// Whether a segment's edges are of another space than the graph's: it is
    /// served, and a fold is due to build it again.
    #[must_use]
    pub fn edges_outdated(&self) -> bool {
        std::iter::once(&self.base)
            .chain(&self.runs)
            .any(|s| s.main_n > 0 && s.edges != self.graph_space)
    }

    /// Begin moving this index to `contract`. The index keeps serving the one
    /// it has.
    ///
    /// # Errors
    ///
    /// `InvalidInput` if this build does not serve `contract`, `ResourceBusy`
    /// while a heavy job of this index is in flight.
    pub fn recode_begin(&mut self, contract: &IndexContract) -> io::Result<RecodeJob> {
        contract
            .supported()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        self.heavy_slot_free()?;
        Ok(RecodeJob {
            base_file: self.base.vectors_file.try_clone()?,
            dir: self.dir.clone(),
            runs: self.run_dirs.clone(),
            contract: *contract,
            placement: self.placement,
            lease: self.claim_heavy_slot(),
        })
    }

    /// Serve the contract `to` was built for, and return what it takes to go
    /// back. A run flushed since the begin is coded here; it holds one
    /// flush's rows.
    ///
    /// A router divided the rows in the space the index leaves, so a change of
    /// space drops it and its file; the caller builds another.
    ///
    /// # Errors
    ///
    /// An error leaves the index under the contract it had: the job is not
    /// this index's, or a run flushed since does not read.
    pub fn recode_finish(&mut self, mut to: Recoded) -> io::Result<Recoded> {
        self.release_heavy_slot(&to.lease)?;
        self.check_incarnation()?;
        self.check_job_base(&to.base_file)?;
        let mut runs = Vec::with_capacity(self.run_dirs.len());
        for seq in &self.run_dirs {
            let codes = match to.runs.iter().position(|(s, _)| s == seq) {
                Some(at) => to.runs.swap_remove(at).1,
                None => Codes::build(
                    &self.dir.join(format!("run-{seq}")),
                    &to.contract,
                    self.placement,
                )?,
            };
            runs.push((*seq, codes));
        }
        let back = self.contract();
        if to.contract.graph.space != self.graph_space {
            let base = base_dir(&self.dir)?;
            gone(super::fsx::remove_file(&ivf::sidecar_path(&base)))?;
            self.ivf = None;
            // Durable before the caller records the new contract: a file that
            // came back after a power loss would be read in the new space.
            super::fsx::sync_dir(&base)?;
        }
        // What an open without a contract goes by.
        if to.contract.code != self.tier {
            format::replace_tier(&self.dir, to.contract.code)?;
        }
        to.base.swap(&mut self.base);
        for (run, (_, codes)) in self.runs.iter_mut().zip(&mut runs) {
            codes.swap(run);
        }
        self.graph_space = to.contract.graph.space;
        self.tier = to.contract.code;
        self.apply_contract(&to.contract)
            .expect("a contract checked at the begin describes the codes built for it");
        self.entry_cache = new_entry_cache();
        *self.tq1 = Default::default();
        Ok(Recoded {
            lease: self.claim_heavy_slot(),
            base_file: to.base_file,
            contract: back,
            base: to.base,
            runs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QuantKind, Space};

    const DIM: usize = 16;
    const N: u64 = 600;
    const TQ2: QuantKind = QuantKind::TurboQuant { bits: 2 };
    const TQ4: QuantKind = QuantKind::TurboQuant { bits: 4 };

    /// Rows of norms from 0.5 to 2, so the two spaces rank them differently.
    fn row(seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v: Vec<f32> = (0..DIM)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let len = 0.5 + 1.5 * (seed % 97) as f32 / 96.0;
        v.iter_mut().for_each(|x| *x *= len / norm);
        v
    }

    fn contract(space: Space, code: QuantKind) -> IndexContract {
        IndexContract::with_defaults(space, GraphKind::Vamana, space, code, 100)
    }

    fn empty(dir: &std::path::Path, c: &IndexContract) -> DiskVamanaIndex {
        let mut idx =
            DiskVamanaIndex::create_empty_with_contract(dir, DIM, c, Placement::default()).unwrap();
        idx.set_auto_flush(false);
        idx
    }

    fn flush(idx: &mut DiskVamanaIndex, dir: &std::path::Path) {
        let job = idx.flush_begin().unwrap().expect("rows to flush");
        let built = job.build(dir).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
    }

    fn fold(idx: &mut DiskVamanaIndex, dir: &std::path::Path) {
        let job = idx.consolidate_begin().unwrap().expect("rows to fold");
        let built = job.build(dir).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
    }

    /// `N` rows over a base, a run and the delta.
    fn layered(dir: &std::path::Path, c: &IndexContract) -> DiskVamanaIndex {
        let mut idx = empty(dir, c);
        for id in 0..400 {
            idx.insert(id, &row(id)).unwrap();
        }
        fold(&mut idx, dir);
        for id in 400..550 {
            idx.insert(id, &row(id)).unwrap();
        }
        flush(&mut idx, dir);
        for id in 550..N {
            idx.insert(id, &row(id)).unwrap();
        }
        idx
    }

    fn recode(idx: &mut DiskVamanaIndex, to: &IndexContract) -> Recoded {
        let built = idx.recode_begin(to).unwrap().build().unwrap();
        idx.recode_finish(built).unwrap()
    }

    /// Every score is the space's own, and the top ten are nearly the exact.
    fn assert_serves(idx: &DiskVamanaIndex, space: Space, rows: u64) {
        let (mut hits, mut wanted) = (0, 0);
        for q in 0..30 {
            let q = row(1_000_000 + q);
            let mut exact: Vec<(u64, f32)> = (0..rows)
                .map(|id| (id, space.similarity(&q, &row(id))))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let found = idx.search(&q, 10).unwrap();
            for (id, score) in &found {
                let want = space.similarity(&q, &row(*id));
                assert!((score - want).abs() < 1e-4, "id {id}: {score}, not {want}");
            }
            wanted += 10;
            hits += exact[..10]
                .iter()
                .filter(|(id, _)| found.iter().any(|(f, _)| f == id))
                .count();
        }
        assert!(hits * 100 >= wanted * 95, "{space:?}: {hits} of {wanted}");
    }

    #[test]
    fn every_layer_serves_the_new_contract_and_the_old_one_comes_back() {
        for (from, to) in [
            (contract(Space::Cosine, TQ2), contract(Space::Dot, TQ2)),
            (contract(Space::Dot, TQ2), contract(Space::Cosine, TQ2)),
            (contract(Space::Dot, TQ2), contract(Space::Dot, TQ4)),
            (
                contract(Space::Cosine, QuantKind::Int8),
                contract(Space::Dot, TQ4),
            ),
            (contract(Space::Cosine, TQ2), contract(Space::L2, TQ2)),
            (contract(Space::L2, TQ2), contract(Space::Dot, TQ2)),
            (contract(Space::Dot, TQ4), contract(Space::L2, TQ4)),
        ] {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = layered(tmp.path(), &from);
            assert_eq!(idx.contract(), from);
            let back = recode(&mut idx, &to);
            assert_eq!(idx.contract(), to);
            assert_eq!(back.contract(), &from);
            assert_serves(&idx, to.space, N);
            let again = idx.recode_finish(back).unwrap();
            assert_eq!(again.contract(), &to);
            assert_eq!(idx.contract(), from);
            assert_serves(&idx, from.space, N);
        }
    }

    #[test]
    fn a_reopen_under_the_new_contract_serves_it() {
        let (from, to) = (contract(Space::Cosine, TQ2), contract(Space::Dot, TQ2));
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &from);
        drop(recode(&mut idx, &to));
        drop(idx);
        for c in [to, from, contract(Space::Dot, TQ4), to] {
            let idx =
                DiskVamanaIndex::open_with_contract(tmp.path(), &c, Placement::default(), false)
                    .unwrap();
            assert_eq!(idx.edges_outdated(), c.graph.space == Space::Dot);
            assert_serves(&idx, c.space, N);
        }
    }

    /// Cosine, L2, dot, L2 and cosine again, each over the edges of the one
    /// before it, then over its own after a fold, and after a reopen.
    #[test]
    fn a_chain_of_spaces_serves_each_before_and_after_its_fold() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &contract(Space::Cosine, TQ2));
        for space in [Space::L2, Space::Dot, Space::L2, Space::Cosine] {
            let to = contract(space, TQ2);
            drop(recode(&mut idx, &to));
            assert!(idx.edges_outdated(), "{space:?}");
            assert_serves(&idx, space, N);
            // A write gives the fold something to do.
            idx.insert(0, &row(0)).unwrap();
            fold(&mut idx, tmp.path());
            assert!(!idx.edges_outdated(), "{space:?}");
            assert_serves(&idx, space, N);
            drop(idx);
            idx = DiskVamanaIndex::open_with_contract(tmp.path(), &to, Placement::default(), false)
                .unwrap();
            assert!(!idx.edges_outdated(), "{space:?} reopened");
            assert_serves(&idx, space, N);
        }
    }

    /// A move to another space leaves the edges due for a build, a move to
    /// another code does not, and only the fold that builds them settles it.
    #[test]
    fn a_fold_builds_the_edges_again_and_a_delete_patch_does_not() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &contract(Space::Cosine, TQ2));
        drop(recode(&mut idx, &contract(Space::Cosine, TQ4)));
        assert!(!idx.edges_outdated());
        let dot = contract(Space::Dot, TQ4);
        drop(recode(&mut idx, &dot));
        assert!(idx.edges_outdated());

        for id in 0..20 {
            idx.delete(id).unwrap();
        }
        let job = idx.delete_patch_begin().unwrap().expect("dead rows");
        let built = job.build(tmp.path()).unwrap();
        idx.delete_patch_finish(built).unwrap().expect_clean();
        assert!(idx.edges_outdated(), "a patch keeps the edges it was given");
        for id in 0..20 {
            idx.insert(id, &row(id)).unwrap();
        }

        let job = idx.consolidate_begin().unwrap().expect("rows to fold");
        let built = job.build(tmp.path()).unwrap();
        assert!(!built.patched, "edges of the space left were kept");
        idx.consolidate_finish(built).unwrap().expect_clean();
        assert!(!idx.edges_outdated());
        assert_serves(&idx, Space::Dot, N);
        drop(idx);
        let idx =
            DiskVamanaIndex::open_with_contract(tmp.path(), &dot, Placement::default(), false)
                .unwrap();
        assert!(!idx.edges_outdated(), "a reopen forgot the space");
    }

    /// A merge that kept the edges of its largest run would pass them off as
    /// the new space's.
    #[test]
    fn a_merge_of_runs_builds_their_edges_again() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = empty(tmp.path(), &contract(Space::Cosine, TQ2));
        for ids in [0..400, 400..N] {
            for id in ids {
                idx.insert(id, &row(id)).unwrap();
            }
            flush(&mut idx, tmp.path());
        }
        drop(recode(&mut idx, &contract(Space::Dot, TQ2)));
        let job = idx.merge_runs_begin().unwrap().expect("two runs");
        assert!(job.patch.is_none());
        let built = job.build(tmp.path()).unwrap();
        idx.merge_runs_finish(built).unwrap().expect_clean();
        assert!(!idx.edges_outdated());
        assert_serves(&idx, Space::Dot, N);
    }

    /// The router and its file are of the space the index leaves.
    #[test]
    fn a_router_goes_with_its_space_and_stays_with_the_code() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &contract(Space::Cosine, TQ2));
        idx.build_ivf(4, 2).unwrap().expect_clean();
        let file = ivf::sidecar_path(&base_dir(tmp.path()).unwrap());
        assert!(file.exists());
        drop(recode(&mut idx, &contract(Space::Cosine, TQ4)));
        assert!(idx.ivf.is_some() && file.exists());
        assert_eq!(super::super::read_tier(tmp.path()).unwrap(), TQ4);
        drop(recode(&mut idx, &contract(Space::Dot, TQ4)));
        assert!(idx.ivf.is_none() && !file.exists());
    }

    /// Writes, deletes and a whole flush between the begin and the finish.
    /// The caller records the new contract only when the finish succeeds, so a
    /// router whose removal may not last must fail it.
    #[test]
    fn a_router_removal_that_is_not_durable_keeps_the_old_contract() {
        let tmp = tempfile::TempDir::new().unwrap();
        let old = contract(Space::Cosine, TQ2);
        let mut idx = layered(tmp.path(), &old);
        fold(&mut idx, tmp.path());
        idx.build_ivf(4, 2).unwrap().expect_clean();
        let job = idx.recode_begin(&contract(Space::Dot, TQ2)).unwrap();
        let built = job.build().unwrap();
        super::super::fsx::fail_next(super::super::fsx::Fault::DirSync);
        assert!(idx.recode_finish(built).is_err());
        assert_eq!(idx.contract(), old);
        assert_serves(&idx, Space::Cosine, N);
    }

    #[test]
    fn what_is_written_while_the_codes_are_built_is_served() {
        let to = contract(Space::Dot, TQ2);
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &contract(Space::Cosine, TQ2));
        let job = idx.recode_begin(&to).unwrap();
        for id in N..N + 50 {
            idx.insert(id, &row(id)).unwrap();
        }
        flush(&mut idx, tmp.path());
        idx.delete(3).unwrap();
        let built = job.build().unwrap();
        idx.insert(3, &row(3)).unwrap();
        drop(idx.recode_finish(built).unwrap());
        assert_serves(&idx, Space::Dot, N + 50);
    }

    /// Its run would hold the codes of the contract left behind.
    #[test]
    fn a_flush_begun_under_the_old_codes_gives_its_rows_back() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &contract(Space::Cosine, TQ2));
        let runs = idx.run_count();
        let flushed = idx.flush_begin().unwrap().expect("a delta");
        drop(recode(&mut idx, &contract(Space::Dot, TQ2)));
        assert_serves(&idx, Space::Dot, N);
        let built = flushed.build(tmp.path()).unwrap();
        assert!(idx.flush_finish(built).is_err());
        assert_eq!(idx.run_count(), runs);
        assert_serves(&idx, Space::Dot, N);
        flush(&mut idx, tmp.path());
        assert_eq!(idx.run_count(), runs + 1);
        assert_serves(&idx, Space::Dot, N);
    }

    #[test]
    fn no_heavy_job_runs_beside_the_codes() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = layered(tmp.path(), &contract(Space::Cosine, TQ2));
        let busy = |idx: &mut DiskVamanaIndex| {
            idx.consolidate_begin()
                .err()
                .is_some_and(|e| e.kind() == io::ErrorKind::ResourceBusy)
        };
        let job = idx.recode_begin(&contract(Space::Dot, TQ2)).unwrap();
        assert!(busy(&mut idx));
        let back = idx.recode_finish(job.build().unwrap()).unwrap();
        assert!(busy(&mut idx), "the way back would meet another base");
        drop(back);
        fold(&mut idx, tmp.path());
        assert_serves(&idx, Space::Dot, N);
    }

    #[test]
    fn a_contract_this_build_does_not_serve_is_refused_at_the_begin() {
        let tmp = tempfile::TempDir::new().unwrap();
        let from = contract(Space::Cosine, TQ2);
        let mut idx = layered(tmp.path(), &from);
        let refused = idx.recode_begin(&contract(Space::Dot, QuantKind::TurboQuant { bits: 1 }));
        assert_eq!(refused.err().unwrap().kind(), io::ErrorKind::InvalidInput);
        assert_eq!(idx.contract(), from);
        fold(&mut idx, tmp.path());
    }
}
