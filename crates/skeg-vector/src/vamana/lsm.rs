// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The LSM machinery around a segment: flush the delta into a run, merge
//! runs, fold everything into a fresh base, patch deletes in place, and the
//! begin/finish pairs that let each of those run off-thread.
//!
//! Methods of `DiskVamanaIndex`. This is the orchestrator: it reaches into the
//! WAL, the segment format, the graph builder and the read path.

use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use ahash::{AHashMap, AHashSet};

use crate::VectorVersion;
use crate::source::{SharedRow, SharedVectorSource};

use super::reclaim::{Pending, TombstoneKeep, may_drop_folded_wal, tombstone_keep};
use super::sized_table::SizedTable;

/// When one run alone is worth rewriting without its dead rows.
#[derive(Clone, Copy)]
enum VacuumRule {
    /// Dead rows past the minimum and the ratio, once per generation of runs.
    Due,
    /// Any dead row: each rewrite lowers the physical rows.
    UnderPressure,
}

use super::format::{GRAPH_FILE, HEADER_LEN};
use super::wal::{
    COMPACT_LOG_FILE, DELTA_LOG_FILE, DeltaWalFormat, DeltaWalOp, decode_wal, decode_wal_payload,
    write_framed_wal,
};
use super::{
    BuildDirGuard, ConsolidateBuilt, ConsolidateJob, DeletePatchBuilt, DeletePatchJob,
    DiskVamanaIndex, FinishOutcome, FinishResult, FlushBuilt, FlushJob, Installed, MergeBlocked,
    PatchBase, PhysicalRows, RUN_OK_FILE, RunMergeBuilt, RunMergeJob, RunsMergePlan, Segment,
    VACUUM_MIN_ROWS, current_slot, install_base_generation, patch_fold_route, run_vacuum_debt,
};

/// Whether a tombstone for `id` still masks a layer: `base`, a served run,
/// or a pending one (`pending`). One rule for every pruning.
fn covers(base: &Segment, runs: &[Segment], pending: &AHashSet<u64>, id: u64) -> bool {
    base.id_to_main_row.contains_key(&id)
        || runs.iter().any(|run| run.id_to_main_row.contains_key(&id))
        || pending.contains(&id)
}

impl DiskVamanaIndex {
    /// Build the L0 delta into a fresh immutable run and clear L0. A pure
    /// in-process optimisation: the WAL is left intact, so a crash mid-flush
    /// loses nothing (the run is rebuildable from the WAL). No-op when L0 is
    /// empty.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if building, saving, or opening the run fails.
    pub(super) fn flush(&mut self) -> io::Result<()> {
        if self.delta.is_empty() {
            return Ok(());
        }
        let mut rows: Vec<SharedRow> = Vec::with_capacity(self.delta.len());
        let mut ids: Vec<u64> = Vec::with_capacity(self.delta.len());
        let mut versions: Vec<u64> = Vec::with_capacity(self.delta.len());
        for (&id, v) in &self.delta {
            rows.push(Arc::clone(v));
            ids.push(id);
            versions.push(self.delta_ver.get(&id).copied().unwrap_or(0));
        }
        let staging = BuildDirGuard::create(&self.dir, "flushing")?;
        let seq = self.run_seq;
        self.run_seq += 1;
        let rows = Box::new(SharedVectorSource::new(rows, self.dim));
        let rebuilt = super::build_disk_graph(rows, ids, &self.build_config());
        // Opened in the staging, as every rebuild opens what it built; the
        // segment's files follow the publish's rename.
        let mut run = super::save_and_open(
            None,
            rebuilt,
            &staging.path,
            &versions,
            self.graph_space,
            self.tier,
            self.placement,
        )?;
        self.check_incarnation()?;
        self.publish_run(&staging.path, seq)?;
        self.take_into_cache(&mut run);
        self.runs.push(run);
        self.run_dirs.push(seq);
        self.unmarked_runs.push(seq);
        self.delta.clear();
        self.delta_ver.clear();
        self.payload_refs.clear();
        Ok(())
    }

    /// Take the runs numbered below `upto` out of the served set, and return
    /// them with any run directory below `upto` known neither as served nor
    /// as pending, for [`Self::settle_retirements`]. Memory only.
    ///
    /// Bounded, not "everything": a fold folds the runs that existed at
    /// `begin`, and a run flushed during its build holds rows the fold never
    /// saw.
    ///
    /// The runs leave the served set whatever their retirement then does, or
    /// the pre-fold copies would sit on top of the base that folded them.
    fn take_out_runs_upto(&mut self, upto: u64) -> Vec<Pending> {
        // `runs` and `run_dirs` are parallel, so they are split TOGETHER.
        let mut out: Vec<Pending> = Vec::new();
        for (run, seq) in std::mem::take(&mut self.runs)
            .into_iter()
            .zip(std::mem::take(&mut self.run_dirs))
        {
            if seq >= upto {
                self.runs.push(run);
                self.run_dirs.push(seq);
            } else {
                out.push((seq, Some(run.ids.clone())));
            }
        }
        // A crash's leftovers. Their ids are unknown - not empty - so while
        // they are pending every tombstone stays.
        for seq in 0..upto {
            if !out.iter().any(|(s, _)| *s == seq)
                && !self.retiring.iter().any(|(s, _)| *s == seq)
                && self.dir.join(format!("run-{seq}")).exists()
            {
                out.push((seq, None));
            }
        }
        out
    }

    /// The finish of a merge in which no row survives: the first `n` runs
    /// leave the served set and are retired, or stay pending with their ids.
    fn take_out_dead_runs(
        &mut self,
        sources: &[(u64, (u64, u64))],
        vacuum_of: Option<u64>,
    ) -> FinishOutcome {
        let old = self.take_sources_out(sources);
        let error = self.settle_retirements(old);
        // The runs are out of the served set whatever the retirement did: the
        // vacuum is done, a pending retirement is the retry's business.
        if let Some(seq) = vacuum_of {
            self.last_vacuum_seq = seq;
        }
        match error {
            None => FinishOutcome::Committed,
            Some(e) => FinishOutcome::CommittedCleanupFailed(e),
        }
    }

    /// Retire each run: its marker first (unlink and directory sync), and
    /// only once that is certified its directory. A run whose retirement is
    /// not certified joins `retiring`, with its ids, and is retried later.
    /// Returns the first error; a failed directory removal after a certified
    /// retirement is reported but leaves nothing pending (an unmarked
    /// directory is not a layer).
    fn retire_runs(&mut self, mut runs: Vec<Pending>) -> Option<io::Error> {
        // Oldest first, and none after one whose retirement is not certified:
        // a run that stays marked is served again by a reopen, above the base,
        // so every run newer than it must stay marked too. Those that wait
        // keep their ids, as any pending run does.
        runs.sort_by_key(|(seq, _)| *seq);
        let mut first = None;
        let mut blocked = false;
        for (seq, ids) in runs {
            if blocked {
                self.retiring.push((seq, ids));
                continue;
            }
            match self.retire_run(seq) {
                Ok(()) => {
                    let d = self.dir.join(format!("run-{seq}"));
                    if let Err(e) = std::fs::remove_dir_all(&d)
                        && e.kind() != io::ErrorKind::NotFound
                        && first.is_none()
                    {
                        first = Some(e);
                    }
                }
                Err(e) => {
                    if first.is_none() {
                        first = Some(e);
                    }
                    blocked = true;
                    self.retiring.push((seq, ids));
                }
            }
        }
        first
    }

    /// The one step that does the retirement I/O: retry every retirement
    /// still pending, then retire `new`. Afterwards `retiring` holds exactly
    /// the runs a recovery could still bring back, whichever operation left
    /// them - which is the state [`super::reclaim`] decides on. Returns the
    /// first error, for the outcome; it grants and forbids nothing.
    ///
    /// Nothing is retired while the base is not certified: a crash may come
    /// back to the previous base, and the runs it needs must still be there.
    /// The certification is tried first; if it fails, `new` joins the
    /// pending runs untouched.
    fn settle_retirements(&mut self, new: Vec<Pending>) -> Option<io::Error> {
        if let Err(e) = self.certify_base() {
            self.retiring.extend(new);
            return Some(e);
        }
        // One batch, so that a pending run which still fails holds back the
        // newer ones as well.
        let mut all = std::mem::take(&mut self.retiring);
        all.extend(new);
        self.retire_runs(all)
    }

    /// Certify a `CURRENT` an install renamed without making durable: a sync
    /// of the index directory, which holds it. No-op when nothing is owed.
    fn certify_base(&mut self) -> io::Result<()> {
        if !self.base_uncertified {
            return Ok(());
        }
        crate::fp!(
            crate::failpoint::WriteFailpoint::BaseCurrentDirSync,
            Err(io::Error::other(
                "failpoint: directory sync after CURRENT refused"
            ))
        );
        File::open(&self.dir)?.sync_all()?;
        self.base_uncertified = false;
        Ok(())
    }

    /// Drop the tombstones that mask nothing a recovery could bring back or
    /// a finish could still publish, decided on the layers as they are now:
    /// call it after the base, the runs and the pending retirements it must
    /// see are in place, and before anything else changes them.
    ///
    /// Covering is answered per tombstone from the membership maps the
    /// segments already hold, O(tombstones x (1 + runs)), plus one set of the
    /// pending runs' ids when there are any. No copy of the base's ids.
    fn prune_tombstones(&mut self) {
        if let Some(pending) = self.pruning_by_coverage() {
            let (base, runs) = (&self.base, &self.runs);
            self.tombstones
                .retain(|id, _| covers(base, runs, &pending, *id));
        }
    }

    /// The pending runs' ids when tombstones may be pruned by coverage;
    /// `None` when every one must stay (see [`tombstone_keep`]).
    fn pruning_by_coverage(&self) -> Option<AHashSet<u64>> {
        match tombstone_keep(
            &self.retiring,
            self.flush_slot.is_some(),
            !self.base_uncertified,
        ) {
            TombstoneKeep::All => None,
            TombstoneKeep::Covering => Some(
                self.retiring
                    .iter()
                    .filter_map(|(_, ids)| ids.as_deref())
                    .flatten()
                    .copied()
                    .collect(),
            ),
        }
    }

    /// Fold the base, every run, the delta, and tombstones into one fresh
    /// on-disk graph, then re-open. The newest version of each id wins (delta,
    /// then runs newest-to-oldest, then base); tombstoned ids are dropped.
    /// Heavy - meant for a background task. A no-op if nothing is live.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if rebuilding, re-saving, or re-opening fails.
    /// Append the live rows of the PERSISTED layers to `out`: runs
    /// newest-first, then the base, skipping tombstoned ids and anything a
    /// newer layer has already claimed through `seen`.
    ///
    /// This is the LSM precedence rule for the on-disk layers, and it exists
    /// once: every fold goes through `consolidate_begin`, which calls it.
    ///
    /// `seen` is threaded in rather than created here because the caller has
    /// already claimed the newer layers (delta, and any in-flight flush
    /// staging) into it. That ordering IS the precedence.
    /// By MAX VERSION, with the layer order as the tie-break rather than
    /// the rule. Layer order is a proxy for age and it is the one that fails:
    /// a row can reach a newer layer carrying an older version - that is what
    /// a relocation is - and picking by position then folds the copy a write
    /// had already replaced into the new base, permanently.
    ///
    /// Equal versions follow the layer order: the strict `>` leaves the first
    /// sighting in place, and the loops run newest run first, then the base.
    /// A store where nothing is versioned folds by layer order alone.
    fn append_persisted_survivors(
        &self,
        seen: &mut AHashSet<u64>,
        out: &mut Vec<(u64, usize, u32, u64)>,
    ) {
        use std::collections::hash_map::Entry;
        // Segment numbering matches `segs`: 0 is the base, 1.. are the runs.
        let mut best: AHashMap<u64, (usize, u32, u64)> = AHashMap::new();
        // Runs are appended, so the last is the newest: iterate in reverse.
        for (ri, run) in self.runs.iter().enumerate().rev() {
            for row in 0..run.main_n {
                let id = run.ids[row as usize];
                if self.tombstones.contains_key(&id) || seen.contains(&id) {
                    continue;
                }
                let candidate = (ri + 1, row, run.versions[row as usize]);
                match best.entry(id) {
                    Entry::Occupied(mut e) => {
                        if candidate.2 > e.get().2 {
                            e.insert(candidate);
                        }
                    }
                    Entry::Vacant(e) => {
                        e.insert(candidate);
                    }
                }
            }
        }
        for row in 0..self.base.main_n {
            let id = self.base.ids[row as usize];
            if self.tombstones.contains_key(&id) || seen.contains(&id) {
                continue;
            }
            let candidate = (0usize, row, self.base.versions[row as usize]);
            match best.entry(id) {
                Entry::Occupied(mut e) => {
                    if candidate.2 > e.get().2 {
                        e.insert(candidate);
                    }
                }
                Entry::Vacant(e) => {
                    e.insert(candidate);
                }
            }
        }
        // Hash order here, but the build sorts the survivor list by id (re-rank
        // cache locality), so the fold is still deterministic.
        for (id, (seg, row, version)) in best {
            seen.insert(id);
            out.push((id, seg, row, version));
        }
    }

    pub fn consolidate(&mut self) -> FinishResult {
        let Some(job) = self.consolidate_begin()? else {
            // Nothing to fold, so nothing committed and nothing left behind.
            return Ok(FinishOutcome::Committed);
        };
        let dir = self.dir.clone();
        // Inline: the caller is waiting on this fold, and nothing queries this
        // index while it holds `&mut self`.
        let built = job.build_with_threads(&dir, super::ConsolidatePace::Idle)?;
        self.consolidate_finish(built)
    }

    /// Begin a background consolidate: the short, exclusive phase.
    ///
    /// Flushes the delta into a run (so the snapshot is over immutable segments
    /// only), collects the surviving vectors (tombstone-masked, newest-wins, id
    /// order), and records the WAL high-water offset. Everything appended to the
    /// WAL after this point (inserts, deletes, and any runs they flush) is NOT
    /// in the snapshot and survives [`consolidate_finish`](Self::consolidate_finish)
    /// via WAL-suffix replay.
    ///
    /// Returns `None` when there is nothing to fold. At most one job should be
    /// outstanding per index; the caller enforces that (the engine does not).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the flush or a vector read fails.
    pub fn consolidate_begin(&mut self) -> io::Result<Option<ConsolidateJob>> {
        self.heavy_slot_free()?;
        // Cheap snapshot: NO flush (which would build a graph from the delta) and
        // NO O(live) vector reads. The delta is the newest layer, captured in
        // RAM; base/run survivors are recorded as (seg, row) locations and read
        // off-thread in `build`. All the heavy work moves to the background.
        let mut seen: AHashSet<u64> = AHashSet::new();
        let cap = self.delta.len() + self.flushing.len();
        let mut delta_ids: Vec<u64> = Vec::with_capacity(cap);
        let mut delta_versions: Vec<u64> = Vec::with_capacity(cap);
        let mut delta_rows: Vec<SharedRow> = Vec::with_capacity(cap);
        // delta first (newest), then any in-flight flush staging (delta shadows
        // it via `seen`). Tombstoned ids are already removed from both.
        for (&id, v) in self.delta.iter().chain(self.flushing.iter()) {
            if seen.insert(id) {
                delta_ids.push(id);
                delta_versions.push(self.known_version(id));
                delta_rows.push(Arc::clone(v));
            }
        }
        // Base/runs, newest version first; delta already shadows via `seen`.
        let mut survivors: Vec<(u64, usize, u32, u64)> = Vec::new();
        self.append_persisted_survivors(&mut seen, &mut survivors);
        if survivors.is_empty() && delta_ids.is_empty() {
            return Ok(None);
        }
        // Dup the vectors.bin fds [base, run0, ...] for off-thread reads (O(1)).
        let mut seg_files: Vec<File> = Vec::with_capacity(1 + self.runs.len());
        seg_files.push(self.base.vectors_file.try_clone()?);
        for run in &self.runs {
            seg_files.push(run.vectors_file.try_clone()?);
        }
        let wal_offset = self.delta_log.metadata()?.len();
        // Route: keep the base edges when most of the work would be redoing
        // them. `base_live` are rows whose edges survive verbatim or bridged;
        // everything else has to be inserted fresh either way, so it is the
        // honest measure of what reuse can save.
        let base_live = survivors.iter().filter(|s| s.1 == 0).count();
        let new_rows = delta_ids.len() + (survivors.len() - base_live);
        let patch = if self.base.edges == self.graph_space
            && patch_fold_route(new_rows, base_live, self.base.main_n as usize)
        {
            Some(PatchBase {
                adj: Arc::clone(&self.base.nodes),
                rows: self.base.main_n as usize,
                medoid: self.base.medoid,
                coded: self.consolidate_is_coded(),
            })
        } else {
            None
        };
        let staging = BuildDirGuard::create(&self.dir, "consolidating")?;
        let lease = self.claim_heavy_slot();
        self.share_rows(&lease);
        // What a flush begun while this fold builds must leave alone: the
        // fold publishes these rows, as it took them, in its base.
        self.fold_covered = Some((
            std::sync::Arc::downgrade(&lease),
            delta_ids.iter().copied().collect(),
        ));
        Ok(Some(ConsolidateJob {
            lease,
            // The fold's snapshot takes `flushing` whole: the reservation
            // holding it is the one this fold covers.
            covered_flush: self.flush_slot.as_ref().map(|(id, _)| *id),
            staging,
            delta_rows,
            delta_ids,
            delta_versions,
            survivors,
            seg_files,
            dim: self.dim,
            l_search: self.l_search,
            l_build: self.l_build,
            space: self.graph_space,
            tier: self.tier,
            placement: self.placement,
            run_seq_high: self.run_seq,
            wal_epoch: self.wal_epoch,
            wal_offset,
            patch,
        }))
    }

    /// Finish a background consolidate: the short, exclusive swap phase.
    ///
    /// Replaces the base with the graph the job built, discards every run
    /// (post-begin runs are rebuilt from the WAL suffix), rewrites the WAL to
    /// hold only the records appended after `consolidate_begin`, and reopens.
    /// Post-begin inserts land back in the delta (re-flushing if large) and
    /// post-begin deletes land back in the tombstone set, so no write that
    /// raced the background build is lost.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a file move, the WAL rewrite, or the reopen fails.
    pub fn consolidate_finish(&mut self, built: ConsolidateBuilt) -> FinishResult {
        tracing::info!(
            "consolidate_finish: installing {} base ({} rows)",
            if built.patched { "patched" } else { "rebuilt" },
            built.base.main_n,
        );
        // Before reading the WAL or touching a file: the job must hold this
        // index's heavy slot, and belong to it as it is now.
        self.release_heavy_slot(&built.lease)?;
        // The rows this fold took from the delta. Taken here whatever
        // follows: a finish that fails before its commit publishes none of
        // them, and they are still in the delta.
        let taken = self
            .fold_covered
            .take()
            .map(|(_, rows)| rows)
            .unwrap_or_default();
        self.check_incarnation()?;
        self.check_job_base(&built.base_file)?;
        let dir = self.dir.clone();
        let tier = self.tier;
        // WAL suffix = everything appended after begin. Copy it out before the
        // reopen truncates.
        let mut wal = File::open(dir.join(DELTA_LOG_FILE))?;
        let mut tail = Vec::new();
        // If the WAL was REPLACED while this fold was building - a flush
        // completing in between calls `compact_wal` - the offset captured at
        // `begin` indexes into a file that no longer exists, and slicing at it
        // silently yields either garbage or nothing. The whole current WAL is
        // then the right suffix: a compaction leaves exactly the tombstones
        // and the live delta, which is what still has to be replayed on top of
        // the new base.
        let wal_replaced = built.wal_epoch != self.wal_epoch;
        let suffix_ops = if wal_replaced {
            // A whole file, header included, so it needs the decoder that
            // reads the header. Handing it to the PAYLOAD decoder made the
            // magic itself parse as an opcode: "unknown vector WAL operation
            // 83", which is the 'S' of SKEG.
            wal.read_to_end(&mut tail)?;
            decode_wal(&tail, self.dim)?.1
        } else {
            // Only the suffix is read: what comes before it is every row the
            // fold took, and the index is locked here.
            wal.seek(SeekFrom::Start(built.wal_offset))?;
            wal.read_to_end(&mut tail)?;
            decode_wal_payload(self.wal_format, &tail, self.dim)?.0
        };
        drop((wal, tail));
        // A flush that compacted the WAL while this fold built kept the
        // delta in it, and the delta still held the rows this fold took: the
        // new base has them at those versions. Replaying them would put a
        // second copy of each back in the delta - and, rewritten into the
        // WAL, back after every reopen.
        let suffix_ops: Vec<DeltaWalOp> = suffix_ops
            .into_iter()
            .filter(|op| !matches!(op, DeltaWalOp::Insert { id, .. } if taken.contains(id)))
            .collect();
        // Swap in the built base, drop every run dir (pre-begin runs are folded
        // into the new base; post-begin runs replay from the WAL suffix).
        // Atomic base swap: the whole new generation (graph + vectors + tier
        // cache) is installed under one CURRENT flip - never a torn mix of
        // old and new files. built.base's fds follow the inodes
        // across the rename.
        // THE COMMIT. One atomic CURRENT flip publishes the whole new
        // generation. Everything above may fail freely; from here the new base
        // IS the base, on disk and for any reopen.
        super::fsx::write(
            &built.staging.path.join(super::FOLD_FLOOR_FILE),
            &built.run_seq_high.to_le_bytes(),
        )?;
        let committed = install_base_generation(&dir, &built.staging.path)?;
        // Committed - certified or not, the new base is the base from here -
        // so the flush this fold covered is revoked: its rows are in the new
        // base, and the WAL suffix replayed below carries every write since.
        self.revoke_flush(built.covered_flush);

        // POST-COMMIT. Nothing below may abandon the function with `?`: the
        // in-memory state must be brought in line with the disk whatever else
        // goes wrong, or this process keeps serving from a base the store no
        // longer has. Failures are collected and reported instead.
        let mut cleanup_error: Option<io::Error> = None;
        // Takes either shape: a plain `io::Result` from a cleanup step, and a
        // `FinishResult` from one that has its own commit boundary. Both end
        // up in the same place, because from here everything is post-commit.
        let mut note = |r: io::Result<()>| {
            if let Err(e) = r
                && cleanup_error.is_none()
            {
                cleanup_error = Some(e);
            }
        };
        self.base_uncertified = matches!(committed, Installed::Uncertified(_));
        if let Some(e) = committed.error() {
            note(Err(e));
        }

        self.run_seq = built.run_seq_high.max(self.run_seq);
        // The runs are folded into the new base, so they must stop being
        // layers. Retiring their MARKERS is what achieves that across a
        // reopen: `open` reopens exactly the run directories carrying one.
        // A directory left behind is garbage; a marker left behind is a live
        // layer holding pre-fold rows.
        let folded = self.take_out_runs_upto(built.run_seq_high);
        if let Some(e) = self.settle_retirements(folded) {
            note(Err(e));
        }
        // Re-encode the post-begin suffix as V2 - but ONLY if no retirement is
        // pending.
        //
        // This rewrite is what drops the folded operations, tombstones
        // included. If a marker survived, a reopen brings that run back with
        // its pre-fold rows, and the WAL is the only thing left masking the
        // ones this fold deleted: rewriting it here would resurrect deleted
        // data at the next start. Keeping the old WAL costs a replay and some
        // RAM, and keeps every row correct.
        //
        // Failing the rewrite itself is the mild case the flush path already
        // documents: a reopen replays operations already folded in, their
        // values identical to the base's, and the cost is RAM until the next
        // flush.
        // A WAL a flush compacted while the fold built is the whole current
        // WAL: its deletes include every one from before the begin, which
        // the fold applied and whose rows the new base no longer holds.
        // Replayed and rewritten, each would come back as a tombstone that
        // masks nothing - counted dead, rewritten by every compaction.
        // Dropped by the rule `prune_tombstones` applies, on the layers as
        // they are once the new base is in: a delete masking no layer, and
        // no insert earlier in the suffix, goes.
        let suffix_ops = if wal_replaced {
            match self.pruning_by_coverage() {
                Some(pending) => {
                    let mut inserted = AHashSet::new();
                    let (base, runs) = (&built.base, &self.runs);
                    suffix_ops
                        .into_iter()
                        .filter(|op| match op {
                            DeltaWalOp::Insert { id, .. } => {
                                inserted.insert(*id);
                                true
                            }
                            DeltaWalOp::Delete { id, .. } => {
                                inserted.contains(id) || covers(base, runs, &pending, *id)
                            }
                        })
                        .collect()
                }
                None => suffix_ops,
            }
        } else {
            suffix_ops
        };
        // Whether this fold's own rewrite replaced the WAL. Tombstones may leave
        // memory only if it did: a WAL kept whole still holds their deletes, and
        // a tombstone gone from memory takes its version with it, so the next
        // write to the id is given a version below the delete the reopen will
        // replay, and is dropped there.
        let mut wal_rewritten = false;
        if may_drop_folded_wal(&self.retiring, !self.base_uncertified) {
            // Atomically, through the one path that rewrites this file. A
            // truncate-in-place here would fail straight into the gap this
            // whole ordering exists to close: the old WAL is the only remaining
            // record of what the fold deleted, and half of it is worse than
            // either version of it.
            note(match self.replace_wal(&suffix_ops) {
                Ok(FinishOutcome::Committed) => {
                    wal_rewritten = true;
                    Ok(())
                }
                Ok(FinishOutcome::CommittedCleanupFailed(e)) => {
                    wal_rewritten = true;
                    Err(e)
                }
                Err(e) => Err(e),
            });
        }
        // Surgical swap: install the prebuilt base (tier already built
        // off-thread) and reconstruct the in-RAM state the way `open` would,
        // then replay the WAL suffix - WITHOUT a full reopen, so the O(live)
        // tier rebuild does not run here on the shard thread. `tier` is unused
        // now (the segment carries its own quant).
        let _ = tier;
        // No separate reopen: `replace_wal` hands over the append handle for
        // the inode it renamed into place, and when it fails the previous
        // handle and the previous WAL are both still the right ones. Reopening
        // the path by name afterwards was the version of this that could grab
        // a different inode than the one the rewrite had installed.
        self.adopt_base(built.base);
        self.delta.clear();
        self.delta_ver.clear();
        self.payload_refs.clear();
        // Decided here: after the new base is adopted and the folded runs
        // are settled, before the suffix replay below. A tombstone in memory
        // is an id whose latest operation is a delete; the replay re-applies
        // the suffix's deletes and inserts in order, so nothing it does can
        // need a tombstone this dropped - when the WAL it replays is the
        // rewritten suffix. A WAL left whole replays every delete it ever
        // held, so every tombstone stays until a rewrite settles both.
        if wal_rewritten {
            self.prune_tombstones();
        }
        // The live count the replay below starts from, by the same rule as
        // `is_live`: the ids the base and the surviving runs hold, minus the
        // ones a kept tombstone masks. The replay then moves it one operation
        // at a time. Kept tombstones may cover base rows - a row deleted after
        // `begin` is still in the new base, its tombstone still in memory -
        // so they are subtracted here, whatever the pruning kept.
        //
        // The union is only computed when a run survived. `finish` holds the
        // write lock and is documented as SHORT, so an O(live) hash build here
        // is a stall every reader pays - and in the ordinary case, where the
        // fold took every run, the ids are just the base's. The masked count
        // is O(tombstones x (1 + runs)) lookups.
        let (base, runs) = (&self.base, &self.runs);
        let held = if runs.is_empty() {
            base.main_n as usize
        } else {
            // Union, not sum: a run row can shadow a base row and it is still
            // one live id.
            let mut live: AHashSet<u64> = base.id_to_main_row.keys().copied().collect();
            for run in runs {
                live.extend(run.id_to_main_row.keys().copied());
            }
            live.len()
        };
        let masked = self
            .tombstones
            .keys()
            .filter(|id| {
                base.id_to_main_row.contains_key(id)
                    || runs.iter().any(|run| run.id_to_main_row.contains_key(id))
            })
            .count();
        // A flush begun after `begin` survives the fold: its rows are live
        // and `is_live` sees them, so the replay will not count them again.
        // Those neither layer holds are counted here, once. O(staged x (1 +
        // runs)).
        let staged = self
            .flushing
            .keys()
            .filter(|id| {
                !self.tombstones.contains_key(id)
                    && !base.id_to_main_row.contains_key(id)
                    && !runs.iter().any(|run| run.id_to_main_row.contains_key(id))
            })
            .count();
        self.live_count = held - masked + staged;
        // The WAL format is NOT set here: a fold that left the WAL alone must
        // not declare a V1 file to be V2 and append CRC-framed records to it.
        // `replace_wal` sets the format itself, on the only path where the
        // file really did change.
        *self.tq1 = Default::default();
        self.replay_wal_ops(suffix_ops);
        Ok(match cleanup_error {
            Some(e) => FinishOutcome::CommittedCleanupFailed(e),
            None => FinishOutcome::Committed,
        })
    }

    /// What the runs are actually holding: `(physical, live, garbage)`.
    ///
    /// A run row is LIVE when it is that id's newest copy and the id is not
    /// tombstoned or shadowed by the delta / flush staging; everything else
    /// is garbage that a vacuum can reclaim. Published because the ratio next
    /// to it cannot answer the question people ask of it: a run holding
    /// exactly the live set and a run of the same size holding nothing but
    /// corpses both score 1.0 on `run_debt_ratio`, and only these three
    /// numbers tell them apart. Confusing the two shipped an infinite rewrite
    /// loop earlier today.
    ///
    /// O(run rows) with a hash lookup each: for a report or a maintenance
    /// decision, not for a query.
    #[must_use]
    pub fn run_contents(&self) -> (usize, usize, usize) {
        let physical: usize = self.runs.iter().map(|r| r.main_n as usize).sum();
        if physical == 0 {
            return (0, 0, 0);
        }
        let mut live = 0usize;
        for (ri, run) in self.runs.iter().enumerate() {
            for row in 0..run.main_n {
                let id = run.ids[row as usize];
                if self.tombstones.contains_key(&id)
                    || self.delta.contains_key(&id)
                    || self.flushing.contains_key(&id)
                {
                    continue;
                }
                // Newest copy, or a superseded one still on disk.
                if self.newest_location(id) == Some((ri + 1, row)) {
                    live += 1;
                }
            }
        }
        (physical, live, physical - live)
    }

    /// Rows held by run segments divided by the live count: the run debt
    /// ratio. Decides whether the short beam on runs is still a safe
    /// assumption - a run COUNT cannot, because one merged run can hold most
    /// of the index.
    ///
    /// Run rows include stale, shadowed and tombstoned copies, so this is
    /// PHYSICAL debt and may exceed 1.0. That makes it conservative by
    /// construction (it fires early when runs carry garbage) and means it is
    /// not the live fraction - do not read it as one.
    #[must_use]
    pub fn run_debt_ratio(&self) -> f32 {
        let run_rows: usize = self.runs.iter().map(|r| r.main_n as usize).sum();
        if run_rows == 0 {
            return 0.0;
        }
        let live = self.live_count.max(1);
        // NOT clamped to 1.0: debt above the live count is real information,
        // and hiding it would make the worst case look like the boundary.
        run_rows as f32 / live as f32
    }

    /// Rows in the largest single run: a merge can cut the COUNT while
    /// leaving one enormous segment behind, which reads as healthy and is
    /// not.
    #[must_use]
    pub fn max_run_rows(&self) -> usize {
        self.runs
            .iter()
            .map(|r| r.main_n as usize)
            .max()
            .unwrap_or(0)
    }

    /// Verify this index's on-disk and in-RAM invariants and report every
    /// problem found (empty = healthy). The operator's fsck: a database is
    /// not production-grade if the only way to know it is intact is to wait
    /// for a query to fail.
    ///
    /// The checks are exactly the failure shapes this engine has actually
    /// produced, each one a bug that reached a gate:
    /// - a base or run whose graph row count disagrees with `vectors.bin`;
    /// - an adjacency edge pointing past the segment's row count (dangling);
    /// - an id table shorter than the graph (unnameable rows);
    /// - a run directory missing its `run.ok` durability marker;
    /// - a `CURRENT` pointer naming a generation slot that is not there;
    /// - a medoid outside its own segment.
    ///
    /// Read-only and O(rows + edges): safe to run on a serving index.
    ///
    /// # Errors
    ///
    /// Returns an I/O error only if segment metadata cannot be read at all;
    /// content problems come back as report lines, not errors.
    pub fn check(&self) -> io::Result<Vec<String>> {
        let mut out = Vec::new();
        let dim = self.dim;
        let mut check_seg = |what: &str, seg: &Segment| -> io::Result<()> {
            let n = seg.main_n as usize;
            if seg.ids.len() != n {
                out.push(format!("{what}: {} ids for {n} graph rows", seg.ids.len()));
            }
            let want = HEADER_LEN as u64 + (n as u64) * dim as u64 * 4;
            let got = seg.vectors_file.metadata()?.len();
            if got < want {
                out.push(format!(
                    "{what}: vectors.bin holds {got} bytes, {n} rows of dim {dim} need {want}"
                ));
            }
            if n > 0 && seg.medoid as usize >= n {
                out.push(format!("{what}: medoid {} outside {n} rows", seg.medoid));
            }
            let mut dangling = 0usize;
            for row in 0..n {
                for &nb in seg.nodes.neighbors(row) {
                    if nb as usize >= n {
                        dangling += 1;
                    }
                }
            }
            if dangling > 0 {
                out.push(format!("{what}: {dangling} edges point past row {n}"));
            }
            Ok(())
        };
        check_seg("base", &self.base)?;
        for (i, run) in self.runs.iter().enumerate() {
            check_seg(&format!("run {i}"), run)?;
        }
        // Durability markers: a run without one replays from the WAL at open,
        // which is correct but means the run is not yet durable.
        for &seq in &self.run_dirs {
            let d = self.dir.join(format!("run-{seq}"));
            if d.exists() && !d.join(RUN_OK_FILE).exists() {
                out.push(format!("run-{seq}: missing the {RUN_OK_FILE} marker"));
            }
        }
        // Generation pointer: CURRENT must name a slot, and that slot must
        // exist. A pointer that names nothing is REPORTED rather than
        // returned as an error - this is the tool an operator reaches for
        // precisely when a file is corrupt, so it has to survive reading one.
        match current_slot(&self.dir) {
            Ok(Some(slot)) => {
                if !self.dir.join(slot.dir_name()).join(GRAPH_FILE).exists() {
                    out.push(format!("CURRENT names {slot}, which has no {GRAPH_FILE}"));
                }
            }
            Ok(None) => {}
            Err(e) => out.push(format!("CURRENT is unreadable: {e}")),
        }
        Ok(out)
    }

    /// Begin a background runs-only merge (Level 2 of the write-heavy path):
    /// snapshot the live vectors from the front runs (tombstone-masked,
    /// newer-run-wins) so an off-thread [`RunMergeJob::build`] can fold them into
    /// one replacement run, leaving the base untouched. O(runs), not O(live-set),
    /// so it can run often enough to keep the run count - and thus per-query walk
    /// cost - bounded under fast churn, deferring the expensive base rebuild to a
    /// rare event. Needs no WAL manipulation: runs are immutable, so racing
    /// inserts/deletes/flushes are handled by search precedence alone.
    ///
    /// Returns `None` with fewer than two runs (nothing to compact).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a run vector read fails.
    pub fn merge_runs_begin(&mut self) -> io::Result<Option<RunMergeJob>> {
        let every = (0..self.runs.len()).collect();
        self.merge_runs_begin_taking(every, VacuumRule::Due)
    }

    /// The physical rows this index answers for on disk: served, and pending
    /// a retirement.
    #[must_use]
    pub fn physical_rows(&self) -> PhysicalRows {
        let served =
            self.base.main_n as usize + self.runs.iter().map(|r| r.main_n as usize).sum::<usize>();
        let pending = self.retiring.iter().try_fold(0usize, |acc, (_, ids)| {
            ids.as_ref().map(|ids| acc + ids.len())
        });
        PhysicalRows {
            served,
            pending,
            pending_runs: self.retiring.len(),
        }
    }

    /// Plan a runs merge of at most `max_rows` physical rows, from the runs'
    /// sizes and their dead rows, allocating nothing per row.
    ///
    /// The smallest runs first, as many as fit together: at least two. Else
    /// the one run with the most dead rows, if it is due for a vacuum, or,
    /// under `pressure`, if it has any. A run past `max_rows` is never taken.
    /// `Ok(None)`: nothing to do within the bound.
    ///
    /// # Errors
    /// [`MergeBlocked::PendingRetirements`] while a retirement is pending: no
    /// new copies until it is certified. [`MergeBlocked::JobInFlight`] while
    /// a heavy job holds the slot.
    pub fn runs_merge_plan(
        &self,
        max_rows: usize,
        pressure: bool,
    ) -> Result<Option<RunsMergePlan>, MergeBlocked> {
        if !self.retiring.is_empty() {
            return Err(MergeBlocked::PendingRetirements {
                runs: self.retiring.len(),
            });
        }
        if self
            .heavy_slot
            .as_ref()
            .is_some_and(|(_, lease)| lease.strong_count() > 0)
        {
            return Err(MergeBlocked::JobInFlight);
        }
        let mut fit: Vec<(usize, usize)> = self
            .runs
            .iter()
            .enumerate()
            .map(|(ri, run)| (run.main_n as usize, ri))
            .filter(|&(rows, _)| rows <= max_rows)
            .collect();
        fit.sort_unstable();
        let (mut taken, mut rows) = (Vec::new(), 0usize);
        for &(r, ri) in &fit {
            if rows + r > max_rows {
                break;
            }
            taken.push(ri);
            rows += r;
        }
        if taken.len() >= 2 {
            taken.sort_unstable();
            return Ok(Some(self.plan(taken, rows, false, pressure)));
        }
        let due = |ri: usize, rows: usize| {
            let dead = self.dead_rows(ri);
            let due = if pressure {
                dead > 0
            } else {
                dead >= VACUUM_MIN_ROWS
                    && dead as f32 / rows as f32 >= run_vacuum_debt()
                    && self.last_vacuum_seq != self.run_seq
            };
            due.then_some(dead)
        };
        let worst = fit
            .iter()
            .filter_map(|&(rows, ri)| due(ri, rows).map(|dead| (dead, std::cmp::Reverse(ri), rows)))
            .max();
        Ok(worst.map(|(_, std::cmp::Reverse(ri), rows)| self.plan(vec![ri], rows, true, pressure)))
    }

    fn plan(&self, taken: Vec<usize>, rows: usize, vacuum: bool, pressure: bool) -> RunsMergePlan {
        RunsMergePlan {
            seqs: taken.iter().map(|&ri| self.run_dirs[ri]).collect(),
            rows,
            vacuum,
            pressure,
            bytes: self.rewrite_working_set_bytes(rows),
        }
    }

    /// Rows of run `ri` no read returns: tombstoned, or with a newer copy in a
    /// newer run.
    fn dead_rows(&self, ri: usize) -> usize {
        let run = &self.runs[ri];
        (0..run.main_n as usize)
            .filter(|&row| {
                let id = run.ids[row];
                self.tombstones.contains_key(&id)
                    || self
                        .newest_location(id)
                        .is_none_or(|(seg, _)| seg != ri + 1)
            })
            .count()
    }

    /// Begin the runs merge `plan` chose, once its heap is reserved. `None`
    /// when the runs it took are no longer served as they were, or a
    /// retirement is pending: plan again.
    ///
    /// # Errors
    /// As [`Self::merge_runs_begin`].
    pub fn merge_runs_begin_planned(
        &mut self,
        plan: &RunsMergePlan,
    ) -> io::Result<Option<RunMergeJob>> {
        if !self.retiring.is_empty() {
            return Ok(None);
        }
        let mut taken = Vec::with_capacity(plan.seqs.len());
        for seq in &plan.seqs {
            let Ok(at) = self.run_dirs.binary_search(seq) else {
                return Ok(None);
            };
            taken.push(at);
        }
        if taken
            .iter()
            .map(|&ri| self.runs[ri].main_n as usize)
            .sum::<usize>()
            != plan.rows
        {
            return Ok(None);
        }
        self.merge_runs_begin_taking(
            taken,
            if plan.pressure {
                VacuumRule::UnderPressure
            } else {
                VacuumRule::Due
            },
        )
    }

    /// Retry the retirements still pending, after certifying the base if it
    /// is owed. The first error, or `None` when nothing is left pending.
    pub fn retry_retirements(&mut self) -> Option<io::Error> {
        self.settle_retirements(Vec::new())
    }

    /// The runs merge of the runs at `taken` (indices into the served runs,
    /// ascending): every one, or a plan's. A row survives if it is the copy a
    /// read returns among the runs taken: not tombstoned, and no run left out
    /// holds a newer copy of its id. Taking every run, that last test never
    /// drops anything.
    fn merge_runs_begin_taking(
        &mut self,
        taken: Vec<usize>,
        vacuum: VacuumRule,
    ) -> io::Result<Option<RunMergeJob>> {
        self.heavy_slot_free()?;
        // A row of a taken run is dropped when a tombstone supersedes it, and
        // that delete, like the writes before it, may be only appended. Made
        // durable first: a crash that loses the log's unsynced tail must not
        // keep the drop without the writes before it. Refused, nothing is taken.
        self.sync_wal()?;
        let n_merged = taken.len();
        if n_merged == 0 {
            return Ok(None);
        }
        assert!(
            taken.windows(2).all(|w| w[0] < w[1]) && taken.iter().all(|&ri| ri < self.runs.len()),
            "runs taken {taken:?}"
        );
        let mut is_taken = vec![false; self.runs.len()];
        for &ri in &taken {
            is_taken[ri] = true;
        }
        // A single run cannot be MERGED, but it can be vacuumed - rewritten
        // without its dead rows. Whether that is worth a full rewrite is
        // decided below, from the survivor set, where the answer is exact:
        // deciding it up here from `run_rows / live_rows` is what produced an
        // infinite rewrite loop, because that ratio is 1.0 for a spotless run.
        // The NEWEST VERSION of a re-inserted id wins, with "newer run" as the
        // tie-break rather than the rule - the same correction the fold takes,
        // and for the same reason: a row reaches a newer run by being
        // relocated, which does not make its contents newer. Strict `>` leaves
        // equal versions on the first sighting, so a run set where nothing is
        // versioned merges exactly as it did.
        let mut best: AHashMap<u64, (usize, u32, u64)> = AHashMap::new();
        for (pos, &ri) in taken.iter().enumerate().rev() {
            let run = &self.runs[ri];
            for row in 0..run.main_n {
                let id = run.ids[row as usize];
                if self.tombstones.contains_key(&id) {
                    continue;
                }
                if self
                    .newest_location(id)
                    .is_some_and(|(seg, _)| seg == 0 || !is_taken[seg - 1])
                {
                    continue;
                }
                let candidate = (pos, row, run.versions[row as usize]);
                match best.entry(id) {
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        if candidate.2 > e.get().2 {
                            e.insert(candidate);
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(candidate);
                    }
                }
            }
        }
        let mut survivors: Vec<(usize, u32)> =
            best.values().map(|&(ri, row, _)| (ri, row)).collect();
        // Garbage, measured rather than inferred: physical rows in the folded
        // runs minus the ones that survive. The loop above already computed
        // the survivors, so this costs nothing extra - and it is the only
        // place where the number is exact.
        let physical: usize = taken.iter().map(|&ri| self.runs[ri].main_n as usize).sum();
        let live = survivors.len();
        let garbage = physical.saturating_sub(live);
        let garbage_ratio = if physical == 0 {
            0.0
        } else {
            garbage as f32 / physical as f32
        };
        let mut vacuum_of = None;
        if n_merged < 2 {
            // Vacuum: only for a run that is actually dirty, and only once
            // per generation of runs. Without the second guard a metric that
            // fails to drop re-triggers forever - which is precisely what
            // `run_rows / live_rows >= 1.0` did, since a spotless run scores
            // 1.0 on it.
            let due = match vacuum {
                VacuumRule::Due => {
                    garbage >= VACUUM_MIN_ROWS
                        && garbage_ratio >= run_vacuum_debt()
                        && self.last_vacuum_seq != self.run_seq
                }
                // Under pressure any dead row is worth the rewrite: it lowers
                // the physical rows, so the job cannot repeat without effect.
                VacuumRule::UnderPressure => garbage > 0,
            };
            if !due {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::VacuumSkipped);
                return Ok(None);
            }
            // Recorded by the finish that commits it, not here: a vacuum whose
            // begin or build fails must still be due.
            vacuum_of = Some(self.run_seq);
        }
        if survivors.is_empty() {
            // Every folded run entry is tombstoned or shadowed. A job all the
            // same: nothing to build, and the finish takes the runs out and
            // retires them - this begin changes nothing.
            let staging = BuildDirGuard::create(&self.dir, "merging")?;
            let sources = self.sources_of(&taken)?;
            return Ok(Some(RunMergeJob {
                lease: self.claim_heavy_slot(),
                vacuum_of,
                sources,
                staging,
                survivors,
                ids: Vec::new(),
                versions: Vec::new(),
                seg_files: Vec::new(),
                dim: self.dim,
                l_search: self.l_search,
                l_build: self.l_build,
                space: self.graph_space,
                tier: self.tier,
                placement: self.placement,
                merged_seq: self.run_seq,
                patch: None,
                donor_seg: 0,
            }));
        }
        // id order for re-rank cache locality, same rule as consolidate. It is
        // also what makes the hash-ordered `best` above deterministic again.
        survivors.sort_unstable_by_key(|&(pos, row)| self.runs[taken[pos]].ids[row as usize]);
        let ids: Vec<u64> = survivors
            .iter()
            .map(|&(pos, row)| self.runs[taken[pos]].ids[row as usize])
            .collect();
        let versions: Vec<u64> = survivors
            .iter()
            .map(|&(pos, row)| self.runs[taken[pos]].versions[row as usize])
            .collect();
        // Dup the folded runs' vectors.bin fds (O(1)); the reads happen off-thread
        // in build. seg_index in `survivors` is the position in `taken`.
        let mut seg_files: Vec<File> = Vec::with_capacity(n_merged);
        for &ri in &taken {
            seg_files.push(self.runs[ri].vectors_file.try_clone()?);
        }
        // Reuse route (the patched consolidate's idea applied to runs): the
        // LARGEST run donates its graph; only the other runs' rows
        // are inserted. Worth it only when the donor carries the majority of
        // the survivors - below that the remap bookkeeping is pure overhead.
        let mut donor_seg = usize::MAX;
        let mut donor_live = 0usize;
        let mut per_run_live = vec![0usize; n_merged];
        for &(pos, _) in &survivors {
            per_run_live[pos] += 1;
        }
        for pos in 0..n_merged {
            if per_run_live[pos] > donor_live {
                donor_live = per_run_live[pos];
                donor_seg = pos;
            }
        }
        let patch = if donor_seg != usize::MAX
            && donor_live * 2 >= survivors.len()
            && self.runs[taken[donor_seg]].edges == self.graph_space
        {
            let donor = &self.runs[taken[donor_seg]];
            Some(PatchBase {
                adj: Arc::clone(&donor.nodes),
                rows: donor.main_n as usize,
                medoid: donor.medoid,
                coded: true,
            })
        } else {
            donor_seg = usize::MAX;
            None
        };
        let merged_seq = self.run_seq;
        // Fallible, so before the sequence number is consumed.
        let staging = BuildDirGuard::create(&self.dir, "merging")?;
        let sources = self.sources_of(&taken)?;
        self.run_seq += 1;
        Ok(Some(RunMergeJob {
            lease: self.claim_heavy_slot(),
            vacuum_of,
            sources,
            staging,
            survivors,
            ids,
            versions,
            seg_files,
            dim: self.dim,
            l_search: self.l_search,
            l_build: self.l_build,
            space: self.graph_space,
            tier: self.tier,
            placement: self.placement,
            merged_seq,
            patch,
            donor_seg,
        }))
    }

    /// Finish a background runs-only merge: take the runs it folded out of the
    /// served set, by sequence, and slot the built run among the others by its
    /// own sequence, taken at the begin: after every run older than it, before
    /// any flushed since (newer, so ahead of it in search order), as a reopen
    /// orders them. Then delete the folded run dirs. The base, delta, tombstones, and WAL are
    /// untouched.
    ///
    /// # Errors
    ///
    /// Before the commit: the job is not this index's, the index directory no
    /// longer holds this index, a run taken is no longer served, or the merged
    /// run cannot be named or made durable. Nothing is published. A merged
    /// run whose marker failed stays pending retirement, so the next plan is
    /// [`MergeBlocked::PendingRetirements`] until
    /// [`Self::retry_retirements`] retires it. Removing the folded runs after
    /// the commit is not an error: [`FinishOutcome::CommittedCleanupFailed`].
    pub fn merge_runs_finish(&mut self, built: RunMergeBuilt) -> FinishResult {
        // PRE-COMMIT. The merged run replaces marked runs; it must be marked
        // itself or a reopen would drop it AND find no WAL rows to rebuild it
        // from. A failure here publishes nothing.
        self.release_heavy_slot(&built.lease)?;
        self.check_incarnation()?;
        self.check_merge_sources(&built.sources)?;
        let Some(mut merged) = built.merged else {
            return Ok(self.take_out_dead_runs(&built.sources, built.vacuum_of));
        };
        self.publish_run(&built.staging.path, built.merged_seq)?;
        if let Err(e) = self.mark_run_durable(built.merged_seq) {
            // Named under this index and possibly marked: recognisable at
            // recovery though never served. Its ids guard their tombstones
            // until a retry retires it.
            self.retiring
                .push((built.merged_seq, Some(merged.ids.clone())));
            return Err(e);
        }
        // THE COMMIT: the merged run is durable on disk and now live in
        // memory. Infallible by construction, which is what makes the line
        // between the two halves of this function a real one.
        let old = self.take_sources_out(&built.sources);
        if let Some(seq) = built.vacuum_of {
            self.last_vacuum_seq = seq;
        }
        let at = self.run_dirs.partition_point(|&seq| seq < built.merged_seq);
        self.take_into_cache(&mut merged);
        self.runs.insert(at, merged);
        self.run_dirs.insert(at, built.merged_seq);
        // POST-COMMIT. The sources leave the served set now; each is retired
        // (marker, then directory) or stays pending, its ids still guarding
        // the tombstones, until a retry certifies it. Reported, never an
        // error: the merge is already serving queries.
        let cleanup_error = self.settle_retirements(old);
        Ok(match cleanup_error {
            Some(e) => FinishOutcome::CommittedCleanupFailed(e),
            None => FinishOutcome::Committed,
        })
    }

    /// Begin an OFF-THREAD flush of the delta into a run (short, exclusive).
    /// Moves the delta into the `flushing` staging buffer (kept searchable) and
    /// hands its vectors to the returned job; the run build + open happens off
    /// the caller in [`FlushJob::build`]. `None` if the delta is empty or a flush
    /// is already in flight. No WAL touch: the delta's inserts stay in the WAL,
    /// so a crash before `flush_finish` replays them into the delta on reopen.
    ///
    /// # Errors
    ///
    /// Creating the job's staging directory can fail; the delta is then left
    /// where it was and the flush can be retried.
    pub fn flush_begin(&mut self) -> io::Result<Option<FlushJob>> {
        self.flush_begin_at_most(usize::MAX)
    }

    /// [`flush_begin`](Self::flush_begin), taking at most `limit` rows: the
    /// rest stay in the delta, served, for the next flush. The rows a dropped
    /// job gives back count with the delta's, so the limit holds for them too.
    ///
    /// # Errors
    ///
    /// As [`flush_begin`](Self::flush_begin).
    pub fn flush_begin_at_most(&mut self, limit: usize) -> io::Result<Option<FlushJob>> {
        if limit == 0 || self.flush_in_flight() {
            return Ok(None);
        }
        // A reservation whose job was dropped - a failed build, a panic, a
        // cancelled caller - gives its rows back first, once.
        if self.flush_slot.take().is_some() {
            self.return_flushing();
        }
        if self.delta.is_empty() {
            return Ok(None);
        }
        // A fold in flight took some of these rows at its begin and publishes
        // them itself, as it took them. A run of them would be a second copy
        // of the same rows: they stay in the delta, served, until the fold's
        // finish drops them. What was written after its begin - new ids, and
        // ids written again since - flushes as usual. `None` = the whole
        // delta.
        if self
            .fold_covered
            .as_ref()
            .is_some_and(|(lease, _)| lease.strong_count() == 0)
        {
            self.fold_covered = None;
        }
        let taken = self.fold_covered.as_ref().map(|(_, taken)| taken);
        let moving: Option<Vec<u64>> = (taken.is_some() || self.delta.len() > limit).then(|| {
            self.delta
                .keys()
                .filter(|id| taken.is_none_or(|t| !t.contains(id)))
                .take(limit)
                .copied()
                .collect()
        });
        if moving.as_ref().is_some_and(Vec::is_empty) {
            return Ok(None);
        }
        // The one fallible step, before any state moves: a begin that fails
        // leaves the delta where it was and the flush free to be retried.
        let staging = BuildDirGuard::create(&self.dir, "flushing")?;
        let lease = super::JobLease::new();
        self.flush_slot = Some((lease.id, std::sync::Arc::downgrade(&lease)));
        self.share_rows(&lease);
        match moving {
            None => {
                self.flushing = std::mem::take(&mut self.delta);
                self.flushing_ver = std::mem::take(&mut self.delta_ver);
            }
            Some(ids) => {
                for id in ids {
                    if let Some(v) = self.delta.remove(&id) {
                        self.flushing.insert(id, v);
                    }
                    if let Some(ver) = self.delta_ver.remove(&id) {
                        self.flushing_ver.insert(id, ver);
                    }
                }
            }
        }
        let mut rows: Vec<SharedRow> = Vec::with_capacity(self.flushing.len());
        let mut ids: Vec<u64> = Vec::with_capacity(self.flushing.len());
        let mut versions: Vec<u64> = Vec::with_capacity(self.flushing.len());
        for (&id, v) in &self.flushing {
            rows.push(Arc::clone(v));
            ids.push(id);
            versions.push(self.flushing_ver.get(&id).copied().unwrap_or(0));
        }
        // With rows left the WAL is rewritten with them, and they can be many
        // times what this flush takes: the job writes them, off the lock.
        let rest =
            (!self.delta.is_empty() && self.wal_format == DeltaWalFormat::V3Versioned).then(|| {
                super::WalRest {
                    ops: self.recoverable_ops(|_| false),
                    since: super::WalMark {
                        epoch: self.wal_epoch,
                        offset: self.wal_len,
                        records: self.wal_records,
                    },
                }
            });
        let seq = self.run_seq;
        self.run_seq += 1;
        Ok(Some(FlushJob {
            lease,
            staging,
            rows,
            ids,
            versions,
            rest,
            dim: self.dim,
            l_search: self.l_search,
            l_build: self.l_build,
            space: self.graph_space,
            tier: self.tier,
            placement: self.placement,
            seq,
        }))
    }

    /// Splice the flushed run in (short, exclusive) and clear the staging. The
    /// run is the newest, so it goes at the end (newest-wins in search). Ids
    /// re-inserted during the build are in the fresh delta and shadow the run
    /// copy; deleted ones are tombstone-masked.
    ///
    /// # Errors
    ///
    /// Before the commit: the index directory no longer holds this index, the
    /// run cannot be named (a `run-{seq}` already exists) or made durable, or
    /// the WAL cannot be compacted. Nothing is spliced in, and the rows go
    /// back to the delta from here: the caller has nothing to undo.
    pub fn flush_finish(&mut self, mut built: FlushBuilt) -> FinishResult {
        // Only the job holding the reservation may publish it or give its rows
        // back. Anything else - a result from before a reopen, from another
        // index - is refused without touching the buffer.
        if !matches!(&self.flush_slot, Some((id, _)) if *id == built.lease.id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "flush result does not hold this index's flush reservation",
            ));
        }
        // The index moved to other codes while the run was built with the
        // ones it had. The rows go back to the delta for the next flush.
        if (built.space, built.tier) != (self.graph_space, self.tier) {
            return self.flush_failed(io::Error::new(
                io::ErrorKind::Interrupted,
                "flush built with codes the index no longer uses",
            ));
        }
        let seq = built.seq;
        // The WAL compaction below keeps only the tombstones and the delta:
        // everything else must be durable in a base or a run. A base whose
        // CURRENT is not certified is not, so the flush waits for it.
        if let Err(e) = self.certify_base() {
            return self.flush_failed(e);
        }
        // Out of the staging before that becomes the run. When another job
        // replaced the WAL meanwhile, this one is of no use, and it is written
        // whole below.
        let rest = match built.rest {
            Some((records, since)) => {
                let written = built.staging.path.join(DELTA_LOG_FILE);
                let current = since.epoch == self.wal_epoch;
                let moved = if current {
                    super::fsx::rename(&written, &self.dir.join(COMPACT_LOG_FILE))
                } else {
                    super::fsx::remove_file(&written)
                };
                if let Err(e) = moved {
                    return self.flush_failed(e);
                }
                current.then_some((records, since))
            }
            None => None,
        };
        if let Err(e) = self
            .check_incarnation()
            .and_then(|()| self.publish_run(&built.staging.path, seq))
        {
            return self.flush_failed(e);
        }
        // From here `run-{seq}` is named under this index: once marked, a
        // recovery recognises it. If what follows fails, the run is never
        // served - and is not forgotten either: pending, its ids guarding
        // their tombstones until a retry retires it.
        let wal = match self.mark_run_durable(seq).and_then(|()| match rest {
            Some((records, since)) => self.adopt_wal(records, since),
            None => self.compact_wal(),
        }) {
            Ok(wal) => wal,
            Err(e) => {
                self.retiring.push((seq, Some(built.run.ids.clone())));
                return self.flush_failed(e);
            }
        };
        self.take_into_cache(&mut built.run);
        self.runs.push(built.run);
        self.run_dirs.push(seq);
        // The staging goes with its capacity: the next begin mostly takes the
        // delta whole rather than refilling these.
        let flushed = std::mem::take(&mut self.flushing);
        self.shed(flushed.into_iter().map(|(_, row)| row));
        self.flushing_ver = SizedTable::new();
        // A payload reference is for the WAL record of a row in the delta;
        // the flushed rows' records were compacted away above. Those written
        // again or anew during the build keep theirs. Pruned only here, past
        // the commit: a flush that fails gives its rows back with theirs.
        let delta = &self.delta;
        self.payload_refs.retain(|id, _| delta.contains_key(id));
        self.payload_refs.shrink_to_fit();
        self.flush_slot = None;
        // Only a flush that left nothing behind lifts a suspended inline flush.
        if matches!(wal, FinishOutcome::Committed) {
            self.flush_fault = None;
        }
        // The splice above is the commit and cannot fail, so the only thing
        // left to report is whatever the WAL replacement left behind.
        Ok(wal)
    }

    /// A flush that failed before its commit: the rows go back, from here,
    /// to the owner's index. Nothing else is needed from the caller.
    fn flush_failed(&mut self, e: io::Error) -> FinishResult {
        self.flush_slot = None;
        self.return_flushing();
        Err(e)
    }

    /// Whether a flush job still holds the reservation.
    pub(super) fn flush_in_flight(&self) -> bool {
        self.flush_slot
            .as_ref()
            .is_some_and(|(_, lease)| lease.strong_count() > 0)
    }

    /// Give a reservation's rows back to the mutable delta, without
    /// overwriting writes that arrived after [`flush_begin`](Self::flush_begin):
    /// the owner's finish does it when it fails before its commit, the next
    /// begin when the job was dropped.
    ///
    /// Deletes remove an id from `flushing` as they happen; the tombstone
    /// check is retained as a fail-closed guard. Moving rows between the two
    /// maps does not change logical cardinality.
    fn return_flushing(&mut self) {
        let mut staged_ver = std::mem::take(&mut self.flushing_ver);
        for (id, vector) in std::mem::take(&mut self.flushing) {
            if !self.tombstones.contains_key(&id) {
                // A write that arrived after `flush_begin` is newer than the
                // staged copy and keeps its place - version included, which is
                // why the two maps move together rather than through
                // `entry().or_insert()` on one of them.
                let version = staged_ver.remove(&id).unwrap_or(0);
                if self.delta.contains_key(&id) {
                    self.shed([vector]);
                } else {
                    self.delta.insert(id, vector);
                    self.delta_ver.insert(id, version);
                }
            }
        }
    }

    /// Fsync every file of `run-{seq}` and write its `run.ok` marker.
    /// Retire a run: unlink its `run.ok` marker and fsync the directory.
    ///
    /// The marker IS the durable membership - `open` reopens exactly the run
    /// directories that carry one, and deletes the rest. So retiring a run is
    /// removing one file, which is a far smaller thing to ask of the
    /// filesystem than `remove_dir_all`, and it is what makes the difference
    /// between a leftover directory and a leftover LAYER.
    fn retire_run(&self, seq: u64) -> io::Result<()> {
        let d = self.dir.join(format!("run-{seq}"));
        if !d.exists() {
            // Nothing left under that name for a recovery to recognise - as
            // long as the name is still in this index's directory. A run is
            // not gone because the whole directory is somewhere else.
            return self.check_incarnation();
        }
        crate::fp!(
            crate::failpoint::WriteFailpoint::DroppedRunRemove,
            Err(io::Error::other("failpoint: run retirement refused"))
        );
        let marker = d.join(RUN_OK_FILE);
        match std::fs::remove_file(&marker) {
            // Already gone does not mean certified: an earlier attempt may
            // have unlinked it and failed to sync. The sync below is what
            // retires it.
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        // The unlink has to reach the disk, or a crash brings the marker - and
        // the run - back.
        crate::fp!(
            crate::failpoint::WriteFailpoint::RetireDirSync,
            Err(io::Error::other(
                "failpoint: run directory sync after its marker was unlinked refused"
            ))
        );
        File::open(&d)?.sync_all()?;
        Ok(())
    }

    /// Give a run built in `staging` its name, `run-{seq}`, durably. Never
    /// over an existing directory: a run of that number is someone else's.
    fn publish_run(&self, staging: &Path, seq: u64) -> io::Result<()> {
        let target = self.dir.join(format!("run-{seq}"));
        if std::fs::symlink_metadata(&target).is_ok() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} already exists", target.display()),
            ));
        }
        std::fs::rename(staging, &target)?;
        File::open(&self.dir)?.sync_all()
    }

    /// Refuse to publish unless the index directory is still the one this
    /// index opened. After a DROP and a CREATE on the same path the path names
    /// another index, and nothing this object built belongs there.
    ///
    /// This narrows the window, it does not close it: the path can still be
    /// replaced between this check and the publish. Excluding that is the
    /// caller's job: the server marks a dropped index under the same lock its
    /// maintenance publishes under.
    pub(super) fn check_incarnation(&self) -> io::Result<()> {
        use std::os::unix::fs::MetadataExt;
        let mine = self.dir_handle.metadata()?;
        match std::fs::metadata(&self.dir) {
            Ok(now) if (now.dev(), now.ino()) == (mine.dev(), mine.ino()) => Ok(()),
            _ => Err(io::Error::other(format!(
                "{} no longer holds this index: nothing it built is published there",
                self.dir.display()
            ))),
        }
    }

    /// Refuse a job begun on another base than the live one: after another
    /// consolidate or delete patch, its snapshot misses what that one folded.
    /// Writes and flushes after `begin` do not change the base, and stay
    /// recoverable through the WAL suffix.
    pub(super) fn check_job_base(&self, job_base: &File) -> io::Result<()> {
        if super::ivf::base_file_id(job_base)? != super::ivf::base_file_id(&self.base.vectors_file)?
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "maintenance job built from a base this index has replaced",
            ));
        }
        Ok(())
    }

    /// `Err(ResourceBusy)` while a heavy job holds the slot. A slot whose job
    /// was dropped is free again: these jobs reserve no rows to give back.
    pub(super) fn heavy_slot_free(&mut self) -> io::Result<()> {
        if let Some((_, lease)) = &self.heavy_slot {
            if lease.strong_count() > 0 {
                return Err(io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    "a consolidate, delete patch or runs-merge of this index is in flight",
                ));
            }
            self.heavy_slot = None;
        }
        Ok(())
    }

    pub(super) fn claim_heavy_slot(&mut self) -> std::sync::Arc<super::JobLease> {
        let lease = super::JobLease::new();
        self.heavy_slot = Some((lease.id, std::sync::Arc::downgrade(&lease)));
        lease
    }

    /// The finish of a heavy job: refused unless the job holds the slot,
    /// which it then gives up - whatever the finish does next, the job is over
    /// and nothing else can begin until this `&mut self` is released.
    pub(super) fn release_heavy_slot(&mut self, lease: &super::JobLease) -> io::Result<()> {
        if !matches!(&self.heavy_slot, Some((id, _)) if *id == lease.id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "maintenance result does not hold this index's heavy slot",
            ));
        }
        self.heavy_slot = None;
        Ok(())
    }

    /// Revoke the flush reservation `covered`, if it still holds the slot:
    /// its rows were folded into the base that just committed.
    fn revoke_flush(&mut self, covered: Option<u64>) {
        if covered.is_some() && self.flush_slot.as_ref().map(|(id, _)| *id) == covered {
            // A build still running can stop: what it builds will be refused.
            if let Some((_, lease)) = &self.flush_slot
                && let Some(lease) = lease.upgrade()
            {
                lease
                    .superseded
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            self.flush_slot = None;
            let folded = std::mem::take(&mut self.flushing);
            self.shed(folded.into_iter().map(|(_, row)| row));
            self.flushing_ver.clear();
        }
    }

    /// The runs a merge read must still be the first runs of this index, in
    /// order, by file identity: checked before anything is published.
    fn check_merge_sources(&self, sources: &[(u64, (u64, u64))]) -> io::Result<()> {
        let stale = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "runs-merge built from runs this index has replaced",
            )
        };
        for &(want_seq, want_id) in sources {
            let Ok(at) = self.run_dirs.binary_search(&want_seq) else {
                return Err(stale());
            };
            if super::ivf::base_file_id(&self.runs[at].vectors_file)? != want_id {
                return Err(stale());
            }
        }
        Ok(())
    }

    /// The runs at `taken`, by sequence and file identity: what a finish
    /// checks are still served before it replaces them.
    fn sources_of(&self, taken: &[usize]) -> io::Result<Vec<(u64, (u64, u64))>> {
        taken
            .iter()
            .map(|&ri| {
                Ok((
                    self.run_dirs[ri],
                    super::ivf::base_file_id(&self.runs[ri].vectors_file)?,
                ))
            })
            .collect()
    }

    /// Take the runs named by `sources` out of the served set, as pending
    /// retirements with their ids. The sources are served: checked first.
    fn take_sources_out(&mut self, sources: &[(u64, (u64, u64))]) -> Vec<Pending> {
        let mut old = Vec::with_capacity(sources.len());
        for &(seq, _) in sources {
            let at = self
                .run_dirs
                .binary_search(&seq)
                .expect("a checked source is served");
            let run = self.runs.remove(at);
            self.run_dirs.remove(at);
            old.push((seq, Some(run.ids.clone())));
        }
        old
    }

    fn mark_run_durable(&self, seq: u64) -> io::Result<()> {
        let d = self.dir.join(format!("run-{seq}"));
        // Durability order (a crash between any two steps must not leave the
        // marker durable while a data file is not): 1) fsync each data file's
        // contents; 2) fsync the directory so those files' entries are durable;
        // 3) only then write + fsync run.ok; 4) fsync the directory again so
        // the marker's entry lands last. Reversing 2 and 3 would risk a
        // marked-but-unreadable run whose rows the WAL has already compacted
        // away - real data loss.
        for entry in std::fs::read_dir(&d)? {
            let path = entry?.path();
            if path.is_file() {
                File::open(&path)?.sync_all()?;
            }
        }
        File::open(&d)?.sync_all()?;
        let marker = d.join(RUN_OK_FILE);
        std::fs::write(&marker, b"ok")?;
        crate::fp!(
            crate::failpoint::WriteFailpoint::RunMarkerSync,
            Err(io::Error::other(
                "failpoint: run marker written, not certified"
            ))
        );
        File::open(&marker)?.sync_all()?;
        File::open(&d)?.sync_all()?;
        Ok(())
    }

    /// Rewrite the WAL to exactly the recoverable in-RAM state: one delete per
    /// live tombstone, one insert per delta row. Written to a temp file and
    /// renamed, then the append handle is reopened on the new inode.
    fn compact_wal(&mut self) -> FinishResult {
        self.compact_wal_without(|_| false)
    }

    /// [`Self::compact_wal`] leaving out the tombstones of the ids `dropped`
    /// names, which the caller removes from memory once this has committed.
    ///
    /// The rows of every served run leave the log here, so a run still without
    /// its marker gets it first, or a reopen would find them nowhere.
    fn compact_wal_without(&mut self, dropped: impl Fn(u64) -> bool) -> FinishResult {
        self.mark_unmarked_runs()?;
        let ops = self.recoverable_ops(dropped);
        self.replace_wal(&ops)
    }

    fn mark_unmarked_runs(&mut self) -> io::Result<()> {
        while let Some(&seq) = self.unmarked_runs.last() {
            if self.run_dirs.contains(&seq) {
                self.mark_run_durable(seq)?;
            }
            self.unmarked_runs.pop();
        }
        Ok(())
    }

    /// The records a reopen needs besides the base and the runs, without the
    /// tombstones of the ids `dropped` names.
    fn recoverable_ops(&self, dropped: impl Fn(u64) -> bool) -> Vec<DeltaWalOp> {
        let mut ops: Vec<DeltaWalOp> = Vec::with_capacity(self.tombstones.len() + self.delta.len());
        for (&id, &version) in self.tombstones.iter().filter(|&(&id, _)| !dropped(id)) {
            ops.push(DeltaWalOp::Delete {
                id,
                version: VectorVersion::new(version),
            });
        }
        for (&id, v) in &self.delta {
            ops.push(DeltaWalOp::Insert {
                id,
                version: VectorVersion::new(self.delta_ver.get(&id).copied().unwrap_or(0)),
                payload_ref: self.payload_refs.get(&id).copied().unwrap_or_default(),
                vector: Arc::clone(v),
            });
        }
        ops
    }

    /// Replace the WAL with the one a flush job wrote, now at
    /// [`COMPACT_LOG_FILE`], and the records appended since `since`: `records`
    /// and those are every one a reopen needs, in the order they were made.
    fn adopt_wal(&mut self, records: usize, since: super::WalMark) -> FinishResult {
        self.mark_unmarked_runs()?;
        let mut log = File::open(self.dir.join(DELTA_LOG_FILE))?;
        log.seek(SeekFrom::Start(since.offset))?;
        let tail = self.wal_len - since.offset;
        let mut new_log = super::fsx::open_append(&self.dir.join(COMPACT_LOG_FILE))?;
        if io::copy(&mut log.take(tail), &mut new_log)? != tail {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the delta WAL is shorter than its records",
            ));
        }
        self.commit_wal(new_log, records + (self.wal_records - since.records))
    }

    /// Rewrite the WAL to what a reopen needs, after dropping the tombstones
    /// that mask nothing, when no job holds rows or tombstones of this index.
    ///
    /// Rows inserted and deleted again inside the delta leave both records in
    /// the WAL and a tombstone that masks nothing. With the delta empty no
    /// flush is due and no other job rewrites the log, so without this they
    /// pile up for as long as the store lives, and every reopen replays them.
    ///
    /// `None`, nothing done, while a flush or a heavy job is in flight, a run
    /// is pending retirement or the base is not certified: each of those may
    /// still need records the rewrite would drop, and its own finish settles
    /// the WAL. A flush job that was dropped gives its rows back first, as
    /// the next flush would.
    pub fn compact_wal_when_idle(&mut self) -> Option<FinishResult> {
        if self.flush_in_flight()
            || self.heavy_slot_free().is_err()
            || !self.retiring.is_empty()
            || self.base_uncertified
        {
            return None;
        }
        if self.flush_slot.take().is_some() {
            self.return_flushing();
        }
        // The log is written without the tombstones that mask nothing, and they
        // leave memory only once it has been replaced: a refused rewrite leaves
        // the old log whole, deletes included, and a tombstone gone from memory
        // takes its version with it.
        let pending = self.pruning_by_coverage();
        let (base, runs) = (&self.base, &self.runs);
        let masks_nothing: AHashSet<u64> = match &pending {
            Some(pending) => self
                .tombstones
                .keys()
                .copied()
                .filter(|&id| !covers(base, runs, pending, id))
                .collect(),
            None => AHashSet::new(),
        };
        let written = self.compact_wal_without(|id| masks_nothing.contains(&id));
        if matches!(
            written,
            Ok(FinishOutcome::Committed | FinishOutcome::CommittedCleanupFailed(_))
        ) {
            self.tombstones.retain(|id, _| !masks_nothing.contains(id));
        }
        Some(written)
    }

    /// Replace the delta WAL with exactly `ops`, atomically, and take the new
    /// append handle.
    ///
    /// The only way this file is ever rewritten. `std::fs::write` truncates in
    /// place, so a failure part-way leaves a WAL that is neither the old
    /// content nor the new one - and the process carries on appending to it.
    /// After a fold publishes a new base generation that is the worst possible
    /// moment: the old content can be the only remaining record of what the
    /// fold deleted.
    ///
    /// Write the temp, open the append handle on the TEMP inode, fsync, then
    /// rename: the handle follows the inode to its new name, so there is no
    /// window where `delta_log` points at a renamed-over, unlinked file that
    /// would swallow later appends. The old handle is dropped only once the
    /// new one is in hand, so a failure at any step leaves the previous WAL
    /// and the previous handle both intact.
    fn replace_wal(&mut self, ops: &[DeltaWalOp]) -> FinishResult {
        let tmp = self.dir.join(COMPACT_LOG_FILE);
        write_framed_wal(&tmp, ops)?;
        self.commit_wal(super::fsx::open_append(&tmp)?, ops.len())
    }

    /// Make `new_log`, the file at [`COMPACT_LOG_FILE`] holding `records`
    /// whole records, the WAL.
    fn commit_wal(&mut self, new_log: super::fsx::FsFile, records: usize) -> FinishResult {
        let path = self.dir.join(DELTA_LOG_FILE);
        let tmp = self.dir.join(COMPACT_LOG_FILE);
        new_log.sync_all()?;
        // The replaced log is synced whole, and it is the log from here on.
        #[cfg(test)]
        super::WAL_SYNCED_LEN.set(Some(new_log.metadata()?.len()));
        let new_len = new_log.metadata()?.len();
        crate::fp!(
            crate::failpoint::WriteFailpoint::WalReplaceBeforeRename,
            Err(io::Error::other(
                "failpoint: WAL replacement refused before its rename"
            ))
        );
        // THE COMMIT: from here `delta.log` names the new inode.
        super::fsx::rename(&tmp, &path)?;
        // The handle goes in IMMEDIATELY, before anything else that can fail.
        //
        // Before the directory fsync: once the rename has happened the path
        // names the new inode, and an error returned before this line would
        // leave the process appending to the old, unlinked one - writes
        // acknowledged and invisible to every reopen - with an epoch that did
        // not move under a fold building at that moment.
        self.delta_log = new_log.into_file();
        self.wal_records = records;
        // A new file holds no failed append: appends are admitted again.
        self.wal_len = new_len;
        self.wal_unrolled = false;
        // THE PROMOTION POINT. `write_framed_wal` produced a V3 file, so
        // from here this index appends versioned records - and a store that
        // opened as V1 or V2 is upgraded by the first thing that rewrites its
        // WAL whole (a flush's compaction, or a fold), never by an open.
        self.wal_format = DeltaWalFormat::V3Versioned;
        // The file is a new one: every recorded offset into the old is void.
        self.wal_epoch = self.wal_epoch.wrapping_add(1);
        // Post-commit: making the rename itself durable. Until it is, the old
        // WAL is what a power cut brings back: its rows are still covered, by
        // the run marker for a flush and by the published base for a fold, but
        // a write appended to the new file is not. So the new file takes no
        // append and no `sync_wal` succeeds until a sync of the directory has.
        self.wal_rename_pending
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(match self.certify_wal_rename() {
            Ok(()) => FinishOutcome::Committed,
            Err(e) => FinishOutcome::CommittedCleanupFailed(e),
        })
    }

    /// Make the rename of the WAL durable if it is not yet. Idempotent: a
    /// no-op once certified.
    pub(super) fn certify_wal_rename(&self) -> io::Result<()> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if !self.wal_rename_pending.load(Acquire) {
            return Ok(());
        }
        super::sync_dir_behind(
            crate::failpoint::WriteFailpoint::WalReplaceDirSync,
            &self.dir,
            "failpoint: directory sync after the WAL replacement refused",
        )?;
        self.wal_rename_pending.store(false, Release);
        Ok(())
    }

    /// Snapshot for a background delete-patch of the base graph (short,
    /// exclusive). Flushes the delta, then marks every base row that is dead -
    /// tombstoned, or shadowed by a newer copy in a run - and captures the base
    /// adjacency + vectors so [`DeletePatchJob::build`] can re-prune only the
    /// survivors that lost a neighbour (O(affected), no greedy rebuild).
    /// Returns `None` when there is nothing to reclaim, or when the patch would
    /// empty the base (a full `consolidate` is the right tool then).
    ///
    /// # Errors
    ///
    /// I/O error if the flush or a base-vector read fails.
    pub fn delete_patch_begin(&mut self) -> io::Result<Option<DeletePatchJob>> {
        self.heavy_slot_free()?;
        // A base row is dropped when a tombstone or a delta copy supersedes it,
        // writes that may be only appended. Made durable first, as for a runs
        // merge. Refused, nothing is taken.
        self.sync_wal()?;
        // NO flush (that would build a run graph on the caller). A base row is
        // dead if tombstoned OR shadowed by a newer copy anywhere - run, delta,
        // or flush staging; the newer copy wins in search, so dropping the stale
        // base row is safe without moving the delta into a run first.
        let n = self.base.main_n as usize;
        if n == 0 {
            return Ok(None);
        }
        let mut shadowed: AHashSet<u64> = AHashSet::new();
        for run in &self.runs {
            for &id in &run.ids {
                shadowed.insert(id);
            }
        }
        shadowed.extend(self.delta.keys().copied());
        shadowed.extend(self.flushing.keys().copied());
        let mut dead = vec![false; n];
        let mut dead_count = 0usize;
        for row in 0..n {
            let id = self.base.ids[row];
            if self.tombstones.contains_key(&id) || shadowed.contains(&id) {
                dead[row] = true;
                dead_count += 1;
            }
        }
        if dead_count == 0 || n - dead_count == 0 {
            return Ok(None);
        }
        // DEFER the O(live) vector reads to build via a duped fd.
        let seg_file = self.base.vectors_file.try_clone()?;
        let staging = BuildDirGuard::create(&self.dir, "patching")?;
        Ok(Some(DeletePatchJob {
            lease: self.claim_heavy_slot(),
            staging,
            seg_file,
            n_rows: n,
            ids: self.base.ids.clone(),
            versions: self.base.versions.clone(),
            adj: Arc::clone(&self.base.nodes),
            dead,
            medoid: self.base.medoid,
            dim: self.dim,
            l_search: self.l_search,
            l_build: self.l_build,
            space: self.graph_space,
            edges: self.base.edges,
            tier: self.tier,
            placement: self.placement,
        }))
    }

    /// Swap the patched base in (short, exclusive). The patch touched only the
    /// base graph, so - unlike `consolidate_finish` - runs and the delta are
    /// left as they are, and so are the tombstones and the WAL until the
    /// idle compaction at the end drops the ones that mask nothing from both.
    /// Leaving them is safe across a restart: every
    /// row the patch removed was either tombstoned (the WAL still re-tombstones
    /// it) or shadowed by a run (the WAL still holds the newer copy), so a plain
    /// reopen reconstructs the same live set. The patched base's `vectors.bin`
    /// fd, opened via the sidecar, keeps pointing at the renamed inode.
    ///
    /// # Errors
    ///
    /// I/O error if the sidecar open or the file renames fail.
    pub fn delete_patch_finish(&mut self, built: DeletePatchBuilt) -> FinishResult {
        self.release_heavy_slot(&built.lease)?;
        self.check_incarnation()?;
        self.check_job_base(&built.base_file)?;
        let dir = self.dir.clone();
        // The patched base was already opened off-thread in build; swap it in.
        let new_base = built.base;
        // A patch folds no run: the floor of the base it replaces stays.
        super::fsx::write(
            &built.staging.path.join(super::FOLD_FLOOR_FILE),
            &super::read_fold_floor(&super::base_dir(&dir)?)?.to_le_bytes(),
        )?;
        let committed = install_base_generation(&dir, &built.staging.path)?;
        self.base_uncertified = matches!(committed, Installed::Uncertified(_));
        self.adopt_base(new_base);
        // The tombstones that mask nothing leave memory only together with the
        // WAL records that hold them: the log is left whole by this patch and
        // replays every delete it holds at a restart, so a tombstone gone from
        // memory alone takes its version with it, and the next write to the id
        // is given a version below the delete the reopen replays. The idle
        // compaction does both, once, and does nothing while a flush, a heavy
        // job or a pending retirement may still need those records; the
        // tombstones then stay until it can.
        let retry_error = self.settle_retirements(Vec::new());
        let compacted = self.compact_wal_when_idle().and_then(|r| match r {
            Ok(FinishOutcome::Committed) => None,
            Ok(FinishOutcome::CommittedCleanupFailed(e)) | Err(e) => Some(e),
        });
        // Post-commit, all: the install's own certification, a retry that
        // left a retirement pending, and the rewrite of the log are cleanup
        // to report.
        Ok(match committed.error().or(retry_error).or(compacted) {
            None => FinishOutcome::Committed,
            Some(e) => FinishOutcome::CommittedCleanupFailed(e),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use ordered_float::OrderedFloat;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use crate::QuantKind;
    use crate::Space;
    use crate::vamana::tests::{
        fill_past_flush, folded_fixture, random_vectors, row, stick_marker, unstick_marker,
    };
    use crate::vamana::wal::{DELTA_WAL_V3_MAGIC, PayloadRef};
    use crate::vamana::{VamanaConfig, VamanaIndex};
    use skeg_simd::cosine_f32;

    /// Row `id`'s vector in the flush tests below.
    fn vec_of(id: u64) -> Vec<f32> {
        (0..16).map(|d| (id as f32 + d as f32) / 100.0).collect()
    }

    /// A delta of rows each with a payload blob, for the flush tests below.
    fn payload_rows(vdir: &Path, rows: u64) -> DiskVamanaIndex {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            vdir,
            16,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        for id in 0..rows {
            idx.insert_with_payload(
                id,
                &vec_of(id),
                VectorVersion::new(1),
                PayloadRef::Blob(1000 + id),
            )
            .unwrap();
        }
        idx
    }

    /// A committed flush keeps the payload references of the rows still in
    /// the delta - written, or written again, while it built - and drops the
    /// others, now in the run; its staging keeps no capacity. Reopened, the
    /// rows of the delta keep their references.
    #[test]
    fn a_committed_flush_keeps_only_the_payload_refs_of_the_delta() {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-refs");
        let mut idx = payload_rows(&vdir, 100);
        let job = idx.flush_begin().unwrap().expect("a delta to flush");
        // During the build: a new row, a flushed row written again, a
        // flushed row deleted.
        idx.insert_with_payload(
            200,
            &vec_of(200),
            VectorVersion::new(1),
            PayloadRef::Blob(5),
        )
        .unwrap();
        idx.insert_with_payload(5, &vec_of(5), VectorVersion::new(2), PayloadRef::Blob(7))
            .unwrap();
        assert!(idx.delete_versioned(6, VectorVersion::new(2)).unwrap());
        idx.flush_finish(job.build(&vdir).unwrap())
            .unwrap()
            .expect_clean();
        let mut kept: Vec<u64> = idx.payload_refs.keys().copied().collect();
        kept.sort_unstable();
        assert_eq!(
            kept,
            vec![5, 200],
            "the references of the flushed rows outlived the flush"
        );
        assert_eq!(
            (idx.payload_ref_of(5), idx.payload_ref_of(200)),
            (PayloadRef::Blob(7), PayloadRef::Blob(5))
        );
        assert_eq!(
            (idx.flushing.capacity(), idx.flushing_ver.capacity()),
            (0, 0),
            "the staging kept its capacity"
        );
        drop(idx);
        let idx = DiskVamanaIndex::open(&vdir).unwrap();
        assert_eq!(
            (idx.payload_ref_of(5), idx.payload_ref_of(200)),
            (PayloadRef::Blob(7), PayloadRef::Blob(5))
        );
        assert!(idx.get(6).unwrap().is_none() && idx.get(0).unwrap().is_some());
    }

    /// A flush that fails before its commit, or whose job is dropped, gives
    /// its rows back with every payload reference; the retry that commits
    /// drops them.
    #[test]
    fn a_failed_or_abandoned_flush_keeps_every_payload_ref() {
        use crate::failpoint::{self, WriteFailpoint};
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-refs-failed");
        let mut idx = payload_rows(&vdir, 100);
        let job = idx.flush_begin().unwrap().expect("a delta to flush");
        let built = job.build(&vdir).unwrap();
        failpoint::arm(WriteFailpoint::WalReplaceBeforeRename);
        let failed = idx.flush_finish(built);
        failpoint::disarm_all();
        assert!(failed.is_err(), "the flush did not fail before its commit");
        assert_eq!(
            idx.payload_refs.len(),
            100,
            "a failed flush lost references of the rows it gave back"
        );
        assert_eq!(idx.payload_ref_of(9), PayloadRef::Blob(1009));
        drop(idx.flush_begin().unwrap().expect("the rows given back"));
        let job = idx
            .flush_begin()
            .unwrap()
            .expect("the rows of the dropped job given back");
        assert_eq!(
            idx.payload_refs.len(),
            100,
            "an abandoned flush lost references"
        );
        idx.flush_finish(job.build(&vdir).unwrap())
            .unwrap()
            .expect_clean();
        assert!(
            idx.payload_refs.is_empty(),
            "the committed retry kept the references"
        );
    }

    /// Runs whose retirement failed leave the served set but keep their ids
    /// in `retiring`: memory the index holds and must report. A retry that
    /// certifies them gives it back.
    #[test]
    fn pending_retirements_are_counted_in_memory_until_retired() {
        use crate::failpoint::{self, WriteFailpoint};
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-pending-memory");
        let dim = 16;
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            &vdir,
            dim,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        let vec_for =
            |id: u64| -> Vec<f32> { (0..dim).map(|d| (id as f32 + d as f32) / 100.0).collect() };
        for id in 0u64..200 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        let mut pending_ids = 0;
        for batch in 0..2u64 {
            for id in 0..500u64 {
                idx.insert(1000 + batch * 1000 + id, &vec_for(id)).unwrap();
                pending_ids += 1;
            }
            let job = idx.flush_begin().unwrap().unwrap();
            idx.flush_finish(job.build(&vdir).unwrap())
                .unwrap()
                .expect_clean();
        }
        let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
        let built = job.build(&vdir).unwrap();
        failpoint::arm(WriteFailpoint::DroppedRunRemove);
        let out = idx.merge_runs_finish(built).unwrap();
        failpoint::disarm_all();
        assert!(
            out.cleanup_error().is_some(),
            "the fixture needs the sources left pending"
        );
        assert_eq!(idx.retiring.len(), 2);
        let (resident, ids_heap) = (
            idx.resident_bytes(),
            idx.memory_breakdown().ids_versions_maps_heap,
        );
        let patch_set =
            idx.maintenance_working_set_bytes(crate::vamana::MaintenanceKind::DeletePatch);
        assert!(
            idx.settle_retirements(Vec::new()).is_none(),
            "the retry did not certify the retirements"
        );
        assert!(idx.retiring.is_empty());
        let held = pending_ids * std::mem::size_of::<u64>();
        assert!(
            resident - idx.resident_bytes() >= held,
            "resident bytes did not count the pending ids"
        );
        assert!(
            ids_heap - idx.memory_breakdown().ids_versions_maps_heap >= held as u64,
            "the memory breakdown did not count the pending ids"
        );
        assert!(
            patch_set
                > idx.maintenance_working_set_bytes(crate::vamana::MaintenanceKind::DeletePatch),
            "the delete patch estimate did not cover the set its pruning builds from the pending ids"
        );
    }

    /// What runs between the writes appended past the last `sync_wal` and a
    /// crash that loses every unsynced byte of the delta log.
    #[derive(Clone, Copy, Debug)]
    enum Between {
        Nothing,
        RunsMerge,
        DeletePatch,
    }

    /// The persistence model: the delta log's bytes past its last successful
    /// `sync_wal` may be lost by a crash of the system, whatever other file was
    /// synced (they sit in the page cache; a sync of a run's files or of a
    /// directory does not cover them). The crash here keeps the log up to the
    /// last sync this thread made (`WAL_SYNCED_LEN`), the job's own included,
    /// and loses everything past it, the largest such loss. What a reopen may then hold, by the delta log's replay rule: the
    /// state after some prefix of the appended writes, the synced ones
    /// included. Rows 0..100 are in the base, 100..300 in two runs; `unsynced`
    /// are `(id, write)` in order, `Some(seed)` an insert, `None` a delete.
    /// Each id's state is `None` (absent) or the seed of its vector.
    fn lose_the_unsynced_tail(
        unsynced: &[(u64, Option<u64>)],
        between: Between,
    ) -> (Vec<Vec<Option<u64>>>, Vec<Option<u64>>) {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-durability");
        let (dim, tier) = (16, QuantKind::TurboQuant { bits: 2 });
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&vdir, dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let vec_for = |seed: u64| -> Vec<f32> {
            (0..dim).map(|d| (seed as f32 + d as f32) / 100.0).collect()
        };
        for id in 0..100u64 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        for batch in 1..3u64 {
            for id in batch * 100..batch * 100 + 100 {
                idx.insert(id, &vec_for(id)).unwrap();
            }
            let job = idx.flush_begin().unwrap().unwrap();
            idx.flush_finish(job.build(&vdir).unwrap())
                .unwrap()
                .expect_clean();
        }
        idx.sync_wal().unwrap();
        let ids: Vec<u64> = unsynced.iter().map(|&(id, _)| id).collect();
        let mut state: std::collections::BTreeMap<u64, Option<u64>> = ids
            .iter()
            .map(|&id| (id, (id < 300).then_some(id)))
            .collect();
        let snapshot = |state: &std::collections::BTreeMap<u64, Option<u64>>| {
            ids.iter().map(|id| state[id]).collect::<Vec<_>>()
        };
        let mut allowed = vec![snapshot(&state)];
        for &(id, write) in unsynced {
            match write {
                Some(seed) => idx.insert(id, &vec_for(seed)).unwrap(),
                None => assert!(idx.delete(id).unwrap()),
            }
            state.insert(id, write);
            allowed.push(snapshot(&state));
        }
        match between {
            Between::Nothing => {}
            Between::RunsMerge => {
                let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
                idx.merge_runs_finish(job.build(&vdir).unwrap())
                    .unwrap()
                    .expect_clean();
            }
            Between::DeletePatch => {
                let job = idx
                    .delete_patch_begin()
                    .unwrap()
                    .expect("a base row to patch out");
                idx.delete_patch_finish(job.build(&vdir).unwrap())
                    .unwrap()
                    .expect_clean();
            }
        }
        drop(idx);
        let synced = super::super::WAL_SYNCED_LEN.get().expect("a sync");
        let log = std::fs::OpenOptions::new()
            .write(true)
            .open(vdir.join(DELTA_LOG_FILE))
            .unwrap();
        assert!(
            log.metadata().unwrap().len() >= synced,
            "the log is shorter than its last sync"
        );
        log.set_len(synced).unwrap();
        let re = DiskVamanaIndex::open_with_tier(&vdir, tier).unwrap();
        let got = ids
            .iter()
            .map(|&id| {
                re.get(id).unwrap().map(|v| {
                    (0..=1000u64)
                        .find(|&s| vec_for(s) == v)
                        .expect("a vector this test wrote")
                })
            })
            .collect();
        (allowed, got)
    }

    fn assert_a_prefix_state(unsynced: &[(u64, Option<u64>)], between: Between) {
        let (allowed, got) = lose_the_unsynced_tail(unsynced, between);
        assert!(
            allowed.contains(&got),
            "{between:?}: {got:?} is no prefix's state of {allowed:?}"
        );
    }

    /// A delete past the sync: whether it persists or not, a prefix's state.
    #[test]
    fn a_runs_merge_after_an_unsynced_delete_leaves_a_prefix_state() {
        assert_a_prefix_state(&[(150, None)], Between::RunsMerge);
    }

    /// An insert, then a delete of a run's row, both past the sync: a reopen
    /// that keeps the delete keeps the insert before it.
    #[test]
    fn a_runs_merge_after_unsynced_writes_leaves_a_prefix_state() {
        let writes = [(1000, Some(1000)), (150, None)];
        assert_a_prefix_state(&writes, Between::Nothing);
        assert_a_prefix_state(&writes, Between::RunsMerge);
    }

    /// A base row overwritten, and another deleted after an insert, past the
    /// sync: the patch that drops the superseded base rows keeps the writes
    /// that superseded them.
    #[test]
    fn a_delete_patch_after_unsynced_writes_leaves_a_prefix_state() {
        for writes in [&[(5, Some(500))][..], &[(1000, Some(1000)), (6, None)][..]] {
            assert_a_prefix_state(writes, Between::Nothing);
            assert_a_prefix_state(writes, Between::DeletePatch);
        }
    }

    /// A refused sync of the delta log stops a runs merge and a delete patch
    /// before they take anything: the runs, the base and the WAL as they were,
    /// and the job runs once the sync can be made.
    #[test]
    fn a_refused_wal_sync_takes_nothing() {
        use crate::failpoint::{self, WriteFailpoint};
        let dir = tempfile::TempDir::new().unwrap();
        let (dim, tier) = (16, QuantKind::TurboQuant { bits: 2 });
        let mut idx = DiskVamanaIndex::create_empty_with_tier(dir.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        for id in 0..300u64 {
            idx.insert(id, &random_vectors(1, dim, id)).unwrap();
            if id == 99 {
                idx.consolidate().unwrap().expect_clean();
            }
            if id == 199 || id == 299 {
                let job = idx.flush_begin().unwrap().unwrap();
                idx.flush_finish(job.build(dir.path()).unwrap())
                    .unwrap()
                    .expect_clean();
            }
        }
        assert!(idx.delete(5).unwrap() && idx.delete(150).unwrap());
        let before = (
            idx.run_dirs.clone(),
            idx.main_len(),
            idx.wal_records(),
            idx.len(),
        );
        failpoint::arm(WriteFailpoint::DeltaWalSync);
        assert!(
            idx.merge_runs_begin().is_err(),
            "a runs merge began over a refused sync"
        );
        assert!(
            idx.delete_patch_begin().is_err(),
            "a delete patch began over a refused sync"
        );
        failpoint::disarm_all();
        assert!(failpoint::fired(WriteFailpoint::DeltaWalSync));
        assert_eq!(
            (
                idx.run_dirs.clone(),
                idx.main_len(),
                idx.wal_records(),
                idx.len()
            ),
            before
        );
        let job = idx
            .merge_runs_begin()
            .unwrap()
            .expect("the merge once the sync is made");
        idx.merge_runs_finish(job.build(dir.path()).unwrap())
            .unwrap()
            .expect_clean();
    }

    /// An index of `runs` runs of `rows` rows each (ids `r * 1000 + i`), no
    /// base, nothing in the delta.
    fn runs_of(dir: &Path, runs: u64, rows: u64) -> DiskVamanaIndex {
        let mut idx =
            DiskVamanaIndex::create_empty_with_tier(dir, 16, 64, QuantKind::TurboQuant { bits: 2 })
                .unwrap();
        idx.set_auto_flush(false);
        for r in 0..runs {
            for i in 0..rows {
                idx.insert(r * 1000 + i, &random_vectors(1, 16, r * 1000 + i))
                    .unwrap();
            }
            let job = idx.flush_begin().unwrap().unwrap();
            idx.flush_finish(job.build(dir).unwrap())
                .unwrap()
                .expect_clean();
        }
        idx
    }

    fn rows_read(
        idx: &DiskVamanaIndex,
        ids: impl Iterator<Item = u64>,
    ) -> Vec<(u64, Option<Vec<f32>>)> {
        ids.map(|id| (id, idx.get(id).unwrap())).collect()
    }

    /// At its cap of served rows, with dead rows in the runs it takes: the
    /// planned merge begins, builds and finishes, the served rows never past
    /// the cap at any step, below it after, every read as before.
    #[test]
    fn a_planned_merge_runs_at_the_cap_of_served_rows_and_lowers_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = runs_of(dir.path(), 4, 300);
        for id in [1000, 1001, 1002, 2000] {
            assert!(idx.delete(id).unwrap());
        }
        let cap = idx.physical_rows().served;
        let before = rows_read(
            &idx,
            (0..4).flat_map(|r| (0..300).map(move |i| r * 1000 + i)),
        );
        let plan = idx
            .runs_merge_plan(600, false)
            .unwrap()
            .expect("two runs fit 600 rows");
        assert_eq!(
            (plan.runs(), plan.rows(), plan.is_vacuum()),
            (2, 600, false)
        );
        let job = idx
            .merge_runs_begin_planned(&plan)
            .unwrap()
            .expect("the plan holds");
        assert!(
            idx.physical_rows().served <= cap,
            "past the cap after the begin"
        );
        let built = job.build(dir.path()).unwrap();
        assert!(
            idx.physical_rows().served <= cap,
            "past the cap during the build"
        );
        idx.merge_runs_finish(built).unwrap().expect_clean();
        let after = idx.physical_rows();
        assert_eq!(
            (after.served, after.pending, after.pending_runs),
            (cap - 3, Some(0), 0),
            "the dead rows of the runs taken left"
        );
        assert_eq!(
            rows_read(
                &idx,
                (0..4).flat_map(|r| (0..300).map(move |i| r * 1000 + i))
            ),
            before
        );
        assert_eq!(idx.run_count(), 3);
    }

    /// A cleanup that fails leaves runs pending: no plan, no begin, no new
    /// copy, until a retry certifies them; then planning resumes.
    #[test]
    fn a_failed_cleanup_stops_new_merges_until_its_retry() {
        use crate::failpoint::{self, WriteFailpoint};
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = runs_of(dir.path(), 4, 300);
        let plan = idx.runs_merge_plan(600, false).unwrap().unwrap();
        let job = idx.merge_runs_begin_planned(&plan).unwrap().unwrap();
        let built = job.build(dir.path()).unwrap();
        failpoint::arm(WriteFailpoint::DroppedRunRemove);
        let out = idx.merge_runs_finish(built).unwrap();
        failpoint::disarm_all();
        assert!(
            out.cleanup_error().is_some(),
            "the fixture needs the cleanup to fail"
        );
        let pending = idx.physical_rows();
        assert_eq!((pending.pending, pending.pending_runs), (Some(600), 2));
        assert_eq!(
            idx.runs_merge_plan(600, true),
            Err(MergeBlocked::PendingRetirements { runs: 2 })
        );
        let runs = (idx.run_count(), idx.run_dirs.clone());
        let again = idx.runs_merge_plan(10_000, false);
        assert!(again.is_err(), "planned over a pending retirement");
        let stale = RunsMergePlan {
            seqs: idx.run_dirs.clone(),
            rows: idx.physical_rows().served,
            vacuum: false,
            pressure: false,
            bytes: 0,
        };
        assert!(
            idx.merge_runs_begin_planned(&stale).unwrap().is_none(),
            "began over a pending retirement"
        );
        assert_eq!(
            (idx.run_count(), idx.run_dirs.clone()),
            runs,
            "a new copy over a pending retirement"
        );
        assert!(
            idx.retry_retirements().is_none(),
            "the retry did not certify them"
        );
        assert_eq!(idx.physical_rows().pending_runs, 0);
        assert!(
            idx.runs_merge_plan(600, false).unwrap().is_some(),
            "planning did not resume"
        );
    }

    /// Dead rows below the vacuum's minimum: no job is due, so none is
    /// planned; under pressure the run is rewritten without them, and then
    /// nothing is left to plan.
    #[test]
    fn dead_rows_below_the_minimum_are_rewritten_only_under_pressure() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = runs_of(dir.path(), 1, 300);
        for id in 0..10u64 {
            assert!(idx.delete(id).unwrap());
        }
        assert_eq!(
            idx.runs_merge_plan(10_000, false),
            Ok(None),
            "a vacuum below the minimum was planned"
        );
        let plan = idx
            .runs_merge_plan(10_000, true)
            .unwrap()
            .expect("a vacuum under pressure");
        assert!(plan.is_vacuum() && plan.rows() == 300);
        let job = idx
            .merge_runs_begin_planned(&plan)
            .unwrap()
            .expect("the plan holds");
        idx.merge_runs_finish(job.build(dir.path()).unwrap())
            .unwrap()
            .expect_clean();
        assert_eq!(idx.physical_rows().served, 290);
        assert_eq!(
            rows_read(&idx, 0..10)
                .into_iter()
                .filter(|(_, v)| v.is_some())
                .count(),
            0
        );
        assert_eq!(
            rows_read(&idx, 10..300)
                .into_iter()
                .filter(|(_, v)| v.is_none())
                .count(),
            0
        );
        assert_eq!(
            idx.runs_merge_plan(10_000, true),
            Ok(None),
            "a rewrite with nothing to drop"
        );
    }

    /// Runs past the plan's bound are never taken. Two runs apart, the oldest
    /// and the newest, merge past two left out: the one between them holds
    /// newer copies of ids of the oldest, which leave the merged run; the
    /// newest holds newer copies of ids of an older one left out, which the
    /// merged run, placed by its sequence, keeps ahead. Reads stay as they
    /// were, and a reopen orders the runs the same way.
    #[test]
    fn a_plan_takes_runs_apart_and_newer_copies_in_a_run_left_out_win() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = runs_of(dir.path(), 2, 300);
        // A newer, larger run holding new copies of ids of the first run.
        for i in 0..400u64 {
            let id = if i < 50 { i } else { 5000 + i };
            idx.insert(id, &random_vectors(1, 16, 77_000 + i)).unwrap();
        }
        let job = idx.flush_begin().unwrap().unwrap();
        idx.flush_finish(job.build(dir.path()).unwrap())
            .unwrap()
            .expect_clean();
        // The newest run: new rows, and newer copies of ids of the second run,
        // older and left out of the plan.
        for i in 0..100u64 {
            let id = if i < 10 { 1000 + i } else { 9000 + i };
            idx.insert(id, &random_vectors(1, 16, 88_000 + i)).unwrap();
        }
        let job = idx.flush_begin().unwrap().unwrap();
        idx.flush_finish(job.build(dir.path()).unwrap())
            .unwrap()
            .expect_clean();
        let ids: Vec<u64> = (0..300)
            .chain(1000..1300)
            .chain(5050..5400)
            .chain(9010..9100)
            .collect();
        let before = rows_read(&idx, ids.iter().copied());
        assert_eq!(
            idx.runs_merge_plan(250, false),
            Ok(None),
            "a run past the bound was taken"
        );
        let plan = idx
            .runs_merge_plan(400, false)
            .unwrap()
            .expect("runs of 100 and 300 rows fit 400");
        assert_eq!(
            (plan.runs(), plan.rows()),
            (2, 400),
            "the two smallest that fit"
        );
        let job = idx.merge_runs_begin_planned(&plan).unwrap().unwrap();
        idx.merge_runs_finish(job.build(dir.path()).unwrap())
            .unwrap()
            .expect_clean();
        assert_eq!(rows_read(&idx, ids.iter().copied()), before);
        assert_eq!(
            idx.physical_rows().served,
            300 + 300 + 400 + 100 - 50,
            "the superseded copies left"
        );
        drop(idx);
        let re =
            DiskVamanaIndex::open_with_tier(dir.path(), QuantKind::TurboQuant { bits: 2 }).unwrap();
        assert_eq!(
            rows_read(&re, ids.iter().copied()),
            before,
            "a reopen orders the merged run by its sequence"
        );
    }

    /// What an index of dimension 384, made with
    /// `create_empty`, L 64, a run per 4096 rows, holds: resident bytes and
    /// the engine's breakdown at two volumes in runs, then per delta row and
    /// per tombstone. One JSON line each, `MAINTENANCE-MEASURE`.
    #[test]
    #[ignore = "a measure, in release: cargo test --release -p skeg-vector --lib -- maintenance_measure --include-ignored --nocapture"]
    fn maintenance_measure() {
        let dim = 384;
        let line = |what: &str, rows: usize, idx: &DiskVamanaIndex| {
            let m = idx.memory_breakdown();
            println!(
                "MAINTENANCE-MEASURE {{\"what\":\"{what}\",\"rows\":{rows},\"runs\":{},\"delta\":{},\"tombstones\":{},\"resident\":{},\"graph_heap\":{},\"graph_mapped\":{},\"quant_heap\":{},\"quant_mapped\":{},\"codes_heap\":{},\"codes_mapped\":{},\"ids_versions_maps_heap\":{},\"mutable_heap\":{},\"router_heap\":{},\"wal_records\":{}}}",
                idx.run_count(),
                idx.delta_len(),
                idx.tombstone_count(),
                idx.resident_bytes(),
                m.graph_heap,
                m.graph_mapped,
                m.quant_heap,
                m.quant_mapped,
                m.codes_heap,
                m.codes_mapped,
                m.ids_versions_maps_heap,
                m.mutable_heap,
                m.router_heap,
                idx.wal_records()
            );
        };
        for rows in [20_480usize, 81_920] {
            let dir = tempfile::TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(dir.path(), dim, 64).unwrap();
            idx.set_auto_flush(false);
            for id in 0..rows as u64 {
                idx.insert(id, &random_vectors(1, dim, id)).unwrap();
                if idx.delta_len() == DiskVamanaIndex::FLUSH {
                    let job = idx.flush_begin().unwrap().unwrap();
                    idx.flush_finish(job.build(dir.path()).unwrap())
                        .unwrap()
                        .expect_clean();
                }
            }
            line("runs", rows, &idx);
            for id in 0..4096u64 {
                idx.insert(1_000_000 + id, &random_vectors(1, dim, 1_000_000 + id))
                    .unwrap();
            }
            line("plus 4096 delta rows", rows, &idx);
            for id in 0..4096u64 {
                assert!(idx.delete(id).unwrap());
            }
            line("plus 4096 tombstones of run rows", rows, &idx);
        }
    }

    /// A run whose retirement is pending may come back at a reopen, and the
    /// WAL still masks its rows: the WAL is not compacted until the
    /// retirement is certified, then it is.
    #[test]
    fn the_wal_is_not_compacted_while_a_retirement_is_pending() {
        use crate::failpoint::{self, WriteFailpoint};
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-pending-wal");
        let (dim, tier) = (16, QuantKind::TurboQuant { bits: 2 });
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&vdir, dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let vec_for =
            |id: u64| -> Vec<f32> { (0..dim).map(|d| (id as f32 + d as f32) / 100.0).collect() };
        for id in 0u64..200 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        for batch in 0..2u64 {
            for id in 0..500u64 {
                idx.insert(1000 + batch * 1000 + id, &vec_for(id)).unwrap();
            }
            let job = idx.flush_begin().unwrap().unwrap();
            idx.flush_finish(job.build(&vdir).unwrap())
                .unwrap()
                .expect_clean();
        }
        let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
        let built = job.build(&vdir).unwrap();
        failpoint::arm(WriteFailpoint::DroppedRunRemove);
        let out = idx.merge_runs_finish(built).unwrap();
        failpoint::disarm_all();
        assert!(
            out.cleanup_error().is_some(),
            "the fixture needs the sources left pending"
        );
        assert!(!idx.retiring.is_empty());
        for id in 9000..9100u64 {
            idx.insert(id, &vec_for(id)).unwrap();
            assert!(idx.delete(id).unwrap());
        }
        let records = idx.wal_records();
        assert!(
            idx.compact_wal_when_idle().is_none(),
            "compacted with a retirement pending"
        );
        assert_eq!(idx.wal_records(), records);
        assert!(
            idx.settle_retirements(Vec::new()).is_none(),
            "the retry did not certify the retirements"
        );
        idx.compact_wal_when_idle()
            .expect("idle once retired")
            .unwrap()
            .expect_clean();
        assert!(idx.wal_records() < records, "nothing compacted");
        drop(idx);
        let re = DiskVamanaIndex::open_with_tier(&vdir, tier).unwrap();
        assert_eq!(re.len(), 1200);
        for id in 9000..9100u64 {
            assert_eq!(re.get(id).unwrap(), None, "deleted row {id} came back");
        }
    }

    /// A base whose `CURRENT` is not durable may be lost to a crash, and the
    /// old base does not hold what the WAL does: the WAL is not compacted
    /// until the base is certified, then it is.
    #[test]
    fn the_wal_is_not_compacted_while_the_base_is_uncertified() {
        use crate::failpoint::{self, WriteFailpoint};
        let tmp = tempfile::TempDir::new().unwrap();
        let dim = 16;
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        idx.set_auto_flush(false);
        for id in 0..100u64 {
            idx.insert(id, &random_vectors(1, dim, id)).unwrap();
        }
        failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
        let out = idx.consolidate().unwrap();
        failpoint::disarm_all();
        assert!(
            failpoint::fired(WriteFailpoint::BaseCurrentDirSync),
            "window never entered"
        );
        assert!(out.cleanup_error().is_some());
        assert!(idx.base_uncertified);
        for id in 9000..9100u64 {
            idx.insert(id, &random_vectors(1, dim, id)).unwrap();
            assert!(idx.delete(id).unwrap());
        }
        let records = idx.wal_records();
        assert!(
            idx.compact_wal_when_idle().is_none(),
            "compacted on an uncertified base"
        );
        assert_eq!(idx.wal_records(), records);
        assert!(
            idx.settle_retirements(Vec::new()).is_none(),
            "the base was not certified"
        );
        assert!(!idx.base_uncertified);
        idx.compact_wal_when_idle()
            .expect("idle once certified")
            .unwrap()
            .expect_clean();
        assert!(idx.wal_records() < records, "nothing compacted");
        drop(idx);
        let re = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(re.len(), 100);
        for id in 9000..9100u64 {
            assert_eq!(re.get(id).unwrap(), None, "deleted row {id} came back");
        }
    }

    /// The documented precedence is `delta > flushing > runs > base`. The
    /// synchronous `consolidate` collected survivors from `delta`, `runs` and
    /// `base` only, so anything staged in `flushing` by an in-flight
    /// `flush_begin` was outside the fold. `consolidate` then truncates the WAL
    /// and reopens from disk, which drops the in-memory staging map.
    ///
    /// The window is reachable: `off_thread_maintenance` releases the write
    /// lock while the flush builds off-thread, and the client command
    /// `SKEG.VINDEX.CONSOLIDATE` takes that lock and calls this exact path.
    #[test]
    fn consolidate_keeps_vectors_staged_by_an_in_flight_flush() {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-flush-consolidate");
        let dim = 16;
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            &vdir,
            dim,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        let vec_for =
            |id: u64| -> Vec<f32> { (0..dim).map(|d| (id as f32 + d as f32) / 100.0).collect() };
        // A non-empty base first: otherwise the fold finds no survivors at all
        // and `consolidate` returns early without truncating the WAL, which
        // walks past the window this test is about.
        for id in 0u64..200 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        assert!(
            idx.get(0).unwrap().is_some(),
            "base did not survive its fold"
        );

        // Now stage a second batch for a flush, and consolidate before the
        // flush lands. The staged ids live only in `flushing` and the WAL.
        for id in 200u64..400 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("delta is non-empty");
        idx.consolidate().unwrap().expect_clean();
        // Every id must still be retrievable. A fold that missed them would
        // lose them: the WAL is truncated, and the reopen drops the staging
        // map.
        for id in 0u64..400 {
            assert!(
                idx.get(id).unwrap().is_some(),
                "id {id} was staged for flush and lost by consolidate",
            );
        }
        drop(job);
    }

    /// The invariant a fold must never break, whichever route builds it: every
    /// live id stays findable by its own vector, and a deleted id never comes
    /// back. This is the harness that has to stay green when the fold flips
    /// from "rebuild everything" to "keep the base edges, insert what is new".
    ///
    /// A wrong graph fails this loudly: a lost node stops answering for
    /// itself, and a resurrected tombstone shows up in someone's results.
    #[test]
    fn incremental_fold_keeps_every_id_findable_and_no_resurrection() {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-patched-fold");
        let dim = 16;
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            &vdir,
            dim,
            200,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        // Deterministic, well-spread vectors: self-search must return self.
        let vec_for = |id: u64| -> Vec<f32> {
            use rand::Rng;
            let mut rng = StdRng::seed_from_u64(0xF01D ^ id);
            (0..dim).map(|_| rng.random_range(-1.0f32..1.0)).collect()
        };

        // First fold: empty base, so this exercises the full-build route and
        // gives the second fold a base worth reusing.
        for id in 0u64..2000 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        let job = idx.consolidate_begin().unwrap().expect("work to fold");
        let built = job.build(&vdir).unwrap();
        assert!(!built.patched, "an empty base must take the full route");
        idx.consolidate_finish(built).unwrap().expect_clean();

        // Churn: delete some base ids, add new ones. The new mass is well under
        // the live base, which is the regime the cheap route is for.
        for id in (0u64..2000).step_by(40) {
            assert!(idx.delete(id).unwrap(), "delete of {id} did not land");
        }
        for id in 2000u64..2600 {
            idx.insert(id, &vec_for(id)).unwrap();
        }
        let job = idx.consolidate_begin().unwrap().expect("work to fold");
        let built = job.build(&vdir).unwrap();
        assert!(
            built.patched,
            "600 new rows against 1950 live base rows must take the patched route"
        );
        idx.consolidate_finish(built).unwrap().expect_clean();

        // Every live id answers for itself...
        let mut misses = Vec::new();
        for id in 0u64..2600 {
            let deleted = id < 2000 && id % 40 == 0;
            if deleted {
                continue;
            }
            let hits = idx.search(&vec_for(id), 1).unwrap();
            if hits.first().map(|&(hid, _)| hid) != Some(id) {
                misses.push(id);
            }
        }
        assert!(
            misses.is_empty(),
            "{} ids no longer answer for themselves after the fold; first: {:?}",
            misses.len(),
            &misses[..misses.len().min(5)]
        );
        // ...and no tombstone rises.
        for id in (0u64..2000).step_by(40) {
            let hits = idx.search(&vec_for(id), 5).unwrap();
            assert!(
                hits.iter().all(|&(hid, _)| hid != id),
                "deleted id {id} came back through the fold"
            );
        }

        // Recall@10 against brute force on perturbed queries. Honest scope
        // note: at dim 16 this does NOT falsify a degenerate build. A mutation
        // that skipped inserting the new points entirely still passed, because
        // `patch_connectivity` attaches each stranded node to its exact
        // nearest neighbour and in low dimension that single edge is enough
        // for full recall. Structural quality is guarded by the recall gate on
        // real 100-dim embeddings (bench/inplace_gate.py), not here; this
        // check only catches gross breakage.
        let live: Vec<u64> = (0u64..2600)
            .filter(|id| !(*id < 2000 && id % 40 == 0))
            .collect();
        let mut total_hits = 0usize;
        let mut queries = 0usize;
        for probe in (0..2600u64).step_by(26) {
            let mut q = vec_for(probe);
            for (j, v) in q.iter_mut().enumerate() {
                *v += ((probe as f32 + j as f32).sin()) * 0.05;
            }
            let mut truth: Vec<(OrderedFloat<f32>, u64)> = live
                .iter()
                .map(|&id| (OrderedFloat(Space::Cosine.distance(&q, &vec_for(id))), id))
                .collect();
            truth.sort_unstable();
            let want: AHashSet<u64> = truth[..10].iter().map(|&(_, id)| id).collect();
            let got = idx.search(&q, 10).unwrap();
            total_hits += got.iter().filter(|&&(id, _)| want.contains(&id)).count();
            queries += 1;
        }
        let recall = total_hits as f64 / (queries * 10) as f64;
        assert!(
            recall >= 0.95,
            "recall@10 vs brute force is {recall:.3} after the patched fold; \
             the graph is navigable but structurally degraded"
        );
    }

    #[test]
    fn disk_consolidate_preserves_live_set() {
        let dim = 40;
        let n = 300;
        let vectors = random_vectors(n, dim, 5);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();

        // Insert 50 fresh vectors, delete 30 old ones, then consolidate.
        let extra = random_vectors(50, dim, 99);
        for j in 0..50usize {
            disk.insert(10_000 + j as u64, &extra[j * dim..(j + 1) * dim])
                .unwrap();
        }
        for id in 0..30u64 {
            disk.delete(id).unwrap();
        }
        let before = disk.len();
        assert_eq!(before, n + 50 - 30);

        disk.consolidate().unwrap().expect_clean();
        assert_eq!(disk.len(), before, "consolidation preserves the live count");
        assert_eq!(disk.delta_len(), 0, "delta is empty after consolidation");

        // An inserted vector survives consolidation; a deleted id stays gone.
        let hits = disk.search(&extra[0..dim], 1).unwrap();
        assert_eq!(hits[0].0, 10_000, "inserted vector survives consolidation");
        let deleted = disk.search(row(&vectors, 5, dim), 10).unwrap();
        assert!(
            deleted.iter().all(|&(id, _)| id != 5),
            "deleted id stays gone"
        );
    }

    #[test]
    fn disk_reopen_accepts_legacy_wal_and_upgrades_on_consolidate() {
        let tmp = tempfile::TempDir::new().unwrap();
        let wal_path = tmp.path().join(DELTA_LOG_FILE);
        {
            let _disk = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        }
        let mut legacy = vec![0];
        legacy.extend_from_slice(&7u64.to_le_bytes());
        for x in [1.0f32; 4] {
            legacy.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(&wal_path, legacy).unwrap();

        let mut reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(reopened.get(7).unwrap(), Some(vec![1.0; 4]));
        reopened.consolidate().unwrap().expect_clean();
        assert!(
            std::fs::read(wal_path)
                .unwrap()
                .starts_with(DELTA_WAL_V3_MAGIC),
            "a successful consolidate migrates the legacy WAL"
        );
    }

    #[test]
    fn disk_consolidate_folds_runs_into_base() {
        let (dim, n) = (16, 5000);
        let tmp = tempfile::TempDir::new().unwrap();
        let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        let vectors = fill_past_flush(&mut disk, n, dim);
        disk.consolidate().unwrap().expect_clean();

        assert!(disk.runs.is_empty(), "consolidate clears the runs");
        assert_eq!(
            disk.base.main_n as usize, n,
            "all vectors folded into the base"
        );
        assert_eq!(disk.len(), n);
        let run_dirs = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with("run-"))
            .count();
        assert_eq!(run_dirs, 0, "run directories are removed once folded in");
        let q = &vectors[4500 * dim..4501 * dim];
        assert_eq!(
            disk.search(q, 1).unwrap()[0].0,
            4500,
            "search exact after consolidate"
        );
    }

    /// The background split (begin/build/finish) must land on the same state as
    /// the inline consolidate for the same operation history.
    #[test]
    fn background_consolidate_matches_inline() {
        let dim = 16;
        let n = 300;
        let vecs = random_vectors(n, dim, 11);
        let mk = |tmp: &std::path::Path| {
            let mut idx = DiskVamanaIndex::create_empty(tmp, dim, 64).unwrap();
            for (i, v) in vecs.chunks_exact(dim).enumerate() {
                idx.insert(i as u64, v).unwrap();
            }
            for id in 0..40u64 {
                idx.delete(id * 3).unwrap(); // scattered deletes
            }
            idx
        };
        let t_inline = tempfile::TempDir::new().unwrap();
        let mut inline = mk(t_inline.path());
        inline.consolidate().unwrap().expect_clean();

        let t_bg = tempfile::TempDir::new().unwrap();
        let mut bg = mk(t_bg.path());
        let job = bg.consolidate_begin().unwrap().expect("non-empty");
        let built = job.build(t_bg.path()).unwrap();
        bg.consolidate_finish(built).unwrap().expect_clean();

        assert_eq!(bg.len(), inline.len(), "same live count");
        assert_eq!(bg.run_count(), 0, "runs folded");
        assert_eq!(bg.delta_len(), 0, "no post-begin writes -> empty delta");
        let q = &vecs[..dim];
        let a = inline.search(q, 10).unwrap();
        let b = bg.search(q, 10).unwrap();
        assert_eq!(
            a.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            b.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            "same top-k"
        );
    }

    /// The dead part of the base counts rows rewritten anywhere newer as well as
    /// deleted ones, a row both rewritten and deleted once, and reads the same
    /// after a reopen.
    #[test]
    fn base_dead_counts_rewritten_rows_once_and_survives_a_reopen() {
        let dim = 16;
        let n = 400usize;
        let vecs = random_vectors(n, dim, 37);
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        for (i, v) in vecs.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        assert_eq!(idx.base_dead_count(), 0, "a fresh base");
        let again = random_vectors(n / 2, dim, 38);
        for (i, v) in again.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        assert_eq!(idx.base_dead_count(), n / 2, "half the base rewritten");
        idx.delete(0).unwrap();
        assert_eq!(
            idx.base_dead_count(),
            n / 2,
            "a rewritten row deleted is still one"
        );
        idx.delete(n as u64 - 1).unwrap();
        assert_eq!(idx.base_dead_count(), n / 2 + 1, "a base row deleted");
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(idx.base_dead_count(), n / 2 + 1, "after a reopen");
    }

    /// Delete-patch removes the tombstoned rows from the base graph in place
    /// (O(deleted), no full rebuild) while keeping the survivors searchable.
    #[test]
    fn delete_patch_removes_deleted_and_preserves_search() {
        let dim = 16;
        let n = 400usize;
        let vecs = random_vectors(n, dim, 31);
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        for (i, v) in vecs.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean(); // land every vector in the base
        let base_before = idx.main_len();
        assert_eq!(base_before, n, "all rows in base");

        let deleted: Vec<u64> = (0..n as u64).step_by(5).collect();
        for &id in &deleted {
            idx.delete(id).unwrap();
        }
        let live_before = idx.len();

        let job = idx
            .delete_patch_begin()
            .unwrap()
            .expect("dead rows to reclaim");
        let built = job.build(tmp.path()).unwrap();
        idx.delete_patch_finish(built).unwrap().expect_clean();

        assert_eq!(
            idx.main_len(),
            n - deleted.len(),
            "base shrank by the deletes"
        );
        assert_eq!(idx.len(), live_before, "live set unchanged by the patch");
        for &id in &deleted {
            assert!(idx.get(id).unwrap().is_none(), "deleted id {id} stays gone");
        }
        // The rewired graph still reaches its survivors: top-1 self-match on a
        // broad sample.
        let mut self_hits = 0usize;
        let survivors: Vec<u64> = (0..n as u64).filter(|id| id % 5 != 0).collect();
        for &id in &survivors {
            let q = &vecs[id as usize * dim..(id as usize + 1) * dim];
            if idx.search(q, 1).unwrap().first().is_some_and(|h| h.0 == id) {
                self_hits += 1;
            }
        }
        let frac = self_hits as f64 / survivors.len() as f64;
        assert!(
            frac >= 0.90,
            "patched graph stays connected: {frac:.3} self-match"
        );
    }

    // The staged delta stays searchable during the off-thread build, then lands
    // in a run; the live set is unchanged and everything remains retrievable.
    #[test]
    fn off_thread_flush_stages_and_splices() {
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
        let base = random_vectors(500, dim, 7);
        for (i, v) in base.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        let more = random_vectors(300, dim, 8);
        for (i, v) in more.chunks_exact(dim).enumerate() {
            idx.insert(500 + i as u64, v).unwrap();
        }
        let live = idx.len();
        assert_eq!(idx.delta_len(), 300);

        let job = idx.flush_begin().unwrap().expect("delta to flush");
        assert_eq!(idx.delta_len(), 0, "delta moved to staging");
        // A staged entry is still found DURING the flush (search + get).
        let x = 600u64;
        let qv = &more[(x - 500) as usize * dim..(x - 500 + 1) as usize * dim];
        assert_eq!(
            idx.search(qv, 1).unwrap()[0].0,
            x,
            "staged searchable mid-flush"
        );
        assert!(idx.get(x).unwrap().is_some(), "staged get() mid-flush");

        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(idx.run_count(), 1, "flushed into one run");
        assert_eq!(idx.len(), live, "live set unchanged");
        assert_eq!(
            idx.search(qv, 1).unwrap()[0].0,
            x,
            "searchable after finish"
        );
    }

    /// The donor path must lose nothing the from-scratch path keeps.
    ///
    /// Both legs merge the same two runs - one reusing the donor's adjacency,
    /// one rebuilding - and both must still answer probes drawn from either
    /// source run. The timing it prints is a by-product; the assertion is the
    /// point, which is why this runs by default, at a small size, instead of
    /// sitting behind `--ignored`.
    #[test]
    fn merge_donor_keeps_every_id_from_both_runs() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let big = random_vectors(2_000, dim, 51);
        for (i, v) in big.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        let built = idx
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        let small = random_vectors(300, dim, 52);
        for (i, v) in small.chunks_exact(dim).enumerate() {
            idx.insert(100_000 + i as u64, v).unwrap();
        }
        let built = idx
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();

        let job = idx.merge_runs_begin().unwrap().unwrap();
        assert!(job.patch.is_some());
        // Leg B first (from-scratch): strip the patch off a clone of the state
        // by rebuilding the job? Jobs are one-shot; run B on a second index
        // with identical content instead.
        let t0 = std::time::Instant::now();
        let built = job.build(tmp.path()).unwrap();
        let reuse = t0.elapsed();
        idx.merge_runs_finish(built).unwrap().expect_clean();

        let tmp2 = tempfile::TempDir::new().unwrap();
        let mut idx2 = DiskVamanaIndex::create_empty_with_tier(tmp2.path(), dim, 64, tier).unwrap();
        idx2.set_auto_flush(false);
        for (i, v) in big.chunks_exact(dim).enumerate() {
            idx2.insert(i as u64, v).unwrap();
        }
        let built = idx2
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp2.path())
            .unwrap();
        idx2.flush_finish(built).unwrap().expect_clean();
        for (i, v) in small.chunks_exact(dim).enumerate() {
            idx2.insert(100_000 + i as u64, v).unwrap();
        }
        let built = idx2
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp2.path())
            .unwrap();
        idx2.flush_finish(built).unwrap().expect_clean();
        let mut job2 = idx2.merge_runs_begin().unwrap().unwrap();
        job2.patch = None;
        job2.donor_seg = usize::MAX;
        let t0 = std::time::Instant::now();
        let built = job2.build(tmp2.path()).unwrap();
        let scratch = t0.elapsed();
        idx2.merge_runs_finish(built).unwrap().expect_clean();

        eprintln!(
            "merge 2k+300 dim16: reuse {:?} vs scratch {:?} ({:.2}x)",
            reuse,
            scratch,
            scratch.as_secs_f64() / reuse.as_secs_f64()
        );
        // Both merged runs answer probes from both source runs.
        for (which, ix) in [(1u8, &idx), (2u8, &idx2)] {
            for probe in [0usize, 1_999] {
                let q = &big[probe * dim..(probe + 1) * dim];
                assert!(
                    ix.search(q, 5).unwrap().iter().any(|h| h.0 == probe as u64),
                    "leg {which}: donor id {probe} lost"
                );
            }
        }
    }

    /// The reported resident bytes must not DROP when a flush starts.
    ///
    /// `flush_begin` does `flushing = take(&mut delta)`, so a figure counting
    /// only `delta` fell to nothing at the moment the process was holding the
    /// most - the staging copy is still resident and still searched until
    /// `flush_finish`. An operator watching for a memory problem saw the
    /// number go down as the memory went up, and a budget derived from it
    /// would admit against memory already committed.
    /// An inline flush whose staging cannot be created changes nothing: the
    /// delta keeps its rows and the next flush takes them.
    #[test]
    fn a_failed_inline_flush_keeps_the_delta() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("v");
        let parked = tmp.path().join("parked");
        let mut idx = DiskVamanaIndex::create_empty(&dir, 8, 32).unwrap();
        idx.set_auto_flush(false);
        for i in 0..10u64 {
            idx.insert(i, &[i as f32 + 1.0; 8]).unwrap();
        }
        std::fs::rename(&dir, &parked).unwrap();
        let first = idx.flush();
        std::fs::rename(&parked, &dir).unwrap();
        assert!(first.is_err());
        assert_eq!(idx.delta_len(), 10, "a failed flush moved the delta");
        let runs = idx.runs.len();
        idx.flush().unwrap();
        assert_eq!(idx.delta_len(), 0);
        assert_eq!(idx.runs.len(), runs + 1);
    }

    #[test]
    fn resident_bytes_counts_the_flush_staging_buffer() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), 256, 64, tier).unwrap();
        idx.set_auto_flush(false);
        for id in 0..512u64 {
            idx.insert(id, &[id as f32; 256]).unwrap();
        }
        let with_delta = idx.resident_bytes();
        // 512 vectors of 256 f32 is a megabyte of payload; the figure has to
        // be in that neighbourhood, or it is not measuring the delta at all.
        assert!(
            with_delta > 512 * 256 * 4,
            "the delta itself must be counted: {with_delta}"
        );

        // Between begin and finish the rows live in `flushing`, not `delta`.
        let job = idx.flush_begin().unwrap().unwrap();
        let staged = idx.resident_bytes();
        assert!(
            staged >= with_delta,
            "resident bytes fell from {with_delta} to {staged} while the rows \
             were merely moved into the staging buffer"
        );

        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert!(
            idx.resident_bytes() < staged,
            "and it must come back down once the run replaces the staging"
        );
    }

    /// ADVERSARIAL: a flush that completes DURING a fold's build.
    ///
    /// `flush` is deliberately exempt from the per-vindex heavy gate - it must
    /// never be starved by a fold - and a fold holds no lock while it builds.
    /// So this interleaving is reachable whenever an explicit
    /// SKEG.VINDEX.CONSOLIDATE overlaps the maintenance loop's flush:
    ///
    ///     consolidate_begin   captures survivors, run set, and a WAL OFFSET
    ///     (build, no lock)
    ///     flush_finish        compact_wal REWRITES the WAL from scratch
    ///     consolidate_finish  slices the new WAL at the old offset, and
    ///                         discards every run up to the current run_seq -
    ///                         including the one the flush just created
    ///
    /// The flushed rows would then be in no layer at all: not in the new base
    /// (the fold never saw them), not in a run (deleted), not in the WAL
    /// (compacted away, and the offset no longer means anything).
    #[test]
    fn a_flush_completing_during_a_fold_does_not_lose_its_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), 16, 64, tier).unwrap();
        idx.set_auto_flush(false);

        // A base worth folding.
        for id in 0..256u64 {
            idx.insert(id, &[id as f32; 16]).unwrap();
        }
        let built = idx
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();

        // The fold starts.
        let job = idx.consolidate_begin().unwrap().unwrap();

        // While it builds, new rows arrive AND a flush completes.
        let late: Vec<u64> = (1000..1100).collect();
        for &id in &late {
            idx.insert(id, &[id as f32; 16]).unwrap();
        }
        let fbuilt = idx
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(fbuilt).unwrap().expect_clean();

        // The fold finishes.
        let b = job.build(tmp.path()).unwrap();
        let _ = idx.consolidate_finish(b).unwrap();

        for &id in &late {
            assert!(
                idx.get(id).unwrap().is_some(),
                "id {id} was flushed during the fold and is now in no layer"
            );
        }
        drop(idx);
        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        for &id in &late {
            assert!(
                re.get(id).unwrap().is_some(),
                "id {id} survived the process but not the reopen"
            );
        }
    }

    /// A write acknowledged after a fold that left the old WAL whole must
    /// survive a reopen.
    ///
    /// The fold below leaves a retirement pending (its run's directory will
    /// not unlink), so it keeps the WAL whole, the delete of id 900 in it. The
    /// tombstone of 900 masks nothing in the layers, so the fold also prunes
    /// it from memory. The next write to 900 is then given the version the
    /// server gives it, one above what the index knows for the id: 1. At the
    /// reopen the WAL replays the old delete, at version 2, and drops that
    /// write as older than it.
    #[test]
    fn a_row_written_again_after_a_fold_that_kept_the_wal_survives_a_reopen() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let (mut idx, _doomed, _live) = folded_fixture(tmp.path(), tier);
        // Inserted and deleted again inside the delta: a tombstone, version 2,
        // that masks no layer.
        idx.insert_versioned(900, &[9.0f32; 16], VectorVersion::new(1))
            .unwrap();
        idx.delete_versioned(900, VectorVersion::new(2)).unwrap();
        assert_eq!(idx.version_of(900).get(), 2, "the delete's version");

        let run = tmp.path().join("run-0");
        let marker = stick_marker(&run);
        let outcome = idx.consolidate().unwrap();
        unstick_marker(&run, &marker);
        assert!(
            outcome.cleanup_error().is_some(),
            "the fixture must actually leave a retirement pending"
        );

        // What the server does for a write: one above what the index knows.
        let version = idx.version_of(900).next();
        idx.insert_versioned(900, &[7.0f32; 16], version).unwrap();
        assert!(idx.get(900).unwrap().is_some(), "acknowledged, live");
        drop(idx);

        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(
            re.get(900).unwrap(),
            Some(vec![7.0f32; 16]),
            "the write acknowledged after the fold was lost at the reopen (version {version})"
        );
    }

    /// A row written again after a delete patch must survive a reopen.
    ///
    /// The patch removes the deleted row from the base, so its tombstone covers
    /// nothing and is pruned from memory, while the WAL keeps the delete for a
    /// restart. The next write to the id is given one above what the index
    /// knows, which is nothing now: version 1, under the delete's version 2
    /// that the reopen replays.
    #[test]
    fn a_row_written_again_after_a_delete_patch_survives_a_reopen() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), 16, 64, tier).unwrap();
        idx.set_auto_flush(false);
        for id in 0..300u64 {
            idx.insert_versioned(id, &[id as f32 + 1.0; 16], VectorVersion::new(1))
                .unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        assert!(idx.delete_versioned(7, VectorVersion::new(2)).unwrap());
        let job = idx
            .delete_patch_begin()
            .unwrap()
            .expect("a dead base row to reclaim");
        idx.delete_patch_finish(job.build(tmp.path()).unwrap())
            .unwrap()
            .expect_clean();

        // What the server does for a write: one above what the index knows.
        let version = idx.version_of(7).next();
        idx.insert_versioned(7, &[7.0f32; 16], version).unwrap();
        assert!(idx.get(7).unwrap().is_some(), "acknowledged, live");
        drop(idx);

        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(
            re.get(7).unwrap(),
            Some(vec![7.0f32; 16]),
            "the write acknowledged after the patch was lost at the reopen (version {version})"
        );
    }

    /// A refused rewrite of the WAL by the idle compaction must not cost the
    /// version of a deleted row.
    ///
    /// The compaction drops the tombstones that mask nothing, then rewrites the
    /// log. Refused, the old log stays whole and replays every delete it holds,
    /// so a tombstone already gone from memory takes its version with it: the
    /// next write to the id is given version 1, under the delete's, and the
    /// reopen drops it.
    #[test]
    fn a_row_written_again_after_a_refused_wal_compaction_survives_a_reopen() {
        use crate::failpoint::{self, WriteFailpoint};
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), 16, 64, tier).unwrap();
        idx.set_auto_flush(false);
        for id in 0..300u64 {
            idx.insert_versioned(id, &[id as f32 + 1.0; 16], VectorVersion::new(1))
                .unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        // Inserted and deleted inside the delta: the tombstone masks no layer.
        idx.insert_versioned(900, &[9.0f32; 16], VectorVersion::new(1))
            .unwrap();
        assert!(idx.delete_versioned(900, VectorVersion::new(2)).unwrap());
        failpoint::arm(WriteFailpoint::WalReplaceBeforeRename);
        let refused = idx
            .compact_wal_when_idle()
            .expect("an idle index compacts its log");
        failpoint::disarm_all();
        assert!(refused.is_err(), "the failpoint refused the rewrite");

        let version = idx.version_of(900).next();
        idx.insert_versioned(900, &[7.0f32; 16], version).unwrap();
        drop(idx);

        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(
            re.get(900).unwrap(),
            Some(vec![7.0f32; 16]),
            "the write acknowledged after the refused compaction was lost at the reopen (version {version})"
        );
    }

    /// The INLINE fold must obey the same rules as the background one.
    ///
    /// `consolidate()` and `consolidate_finish()` publish the same thing.
    /// Taking the runs out clears `runs` and `run_dirs` before any retirement
    /// can fail, so an early return would leave the OLD base in memory with no
    /// runs beside it - a live process serving fewer rows than it holds,
    /// until a restart.
    #[test]
    fn the_inline_fold_realigns_memory_even_when_cleanup_fails() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let (mut idx, doomed, live) = folded_fixture(tmp.path(), tier);

        let run = tmp.path().join("run-0");
        let marker = stick_marker(&run);
        let outcome = idx.consolidate().unwrap();
        unstick_marker(&run, &marker);
        assert!(
            outcome.cleanup_error().is_some(),
            "the fixture must actually fail the cleanup"
        );

        // The LIVE process, before any restart: it must serve the folded base.
        assert_eq!(
            idx.len(),
            live,
            "the inline fold left the process serving a stale base"
        );
        for &id in &doomed {
            assert!(idx.get(id).unwrap().is_none(), "id {id} came back live");
        }

        // And across the boundary.
        drop(idx);
        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(re.len(), live);
        for &id in &doomed {
            assert!(re.get(id).unwrap().is_none(), "id {id} came back on reopen");
        }
    }

    /// A fold whose DIRECTORY removal fails must still stop the run from being
    /// a layer after a restart.
    ///
    /// `open` rebuilds the layer set by enumerating `run-*` directories that
    /// carry a `run.ok` marker, so a marked directory left behind comes back
    /// as an ACTIVE run - on top of a base that already folded its rows in,
    /// after the fold cleared the tombstones out of memory and out of the
    /// rewritten WAL. Deleted data would return.
    ///
    /// The marker IS the durable membership, so retiring it is what the fold
    /// must do; unlinking the directory is only reclaiming space. Here the
    /// marker can be removed and the directory cannot.
    ///
    /// Honest about its own strength: this one does NOT discriminate against
    /// a fold that only removes the directory, because `remove_dir_all` walks
    /// it and may unlink `run.ok` before it reaches the entry it cannot
    /// remove, taking the marker with it by accident. It pins the property;
    /// the test below is the one that discriminates.
    #[test]
    fn a_fold_retires_its_runs_even_when_the_directory_will_not_unlink() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let (mut idx, doomed, live) = folded_fixture(tmp.path(), tier);

        // A read-only SUBdirectory holding a file: `run-0` itself stays
        // writable, so the marker can be unlinked, but `remove_dir_all` cannot
        // empty the child.
        let run = tmp.path().join("run-0");
        let stuck = run.join("stuck");
        std::fs::create_dir(&stuck).unwrap();
        std::fs::write(stuck.join("f"), b"x").unwrap();
        let saved = std::fs::metadata(&stuck).unwrap().permissions();
        std::fs::set_permissions(&stuck, PermissionsExt::from_mode(0o555)).unwrap();

        let job = idx.consolidate_begin().unwrap().unwrap();
        let b = job.build(tmp.path()).unwrap();
        let outcome = idx.consolidate_finish(b).unwrap();
        assert!(
            outcome.cleanup_error().is_some(),
            "the fixture must actually fail the directory removal"
        );
        std::fs::set_permissions(&stuck, saved).unwrap();
        assert_eq!(idx.run_count(), 0, "the live process drops the run");
        drop(idx);

        // THE BOUNDARY.
        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(
            re.run_count(),
            0,
            "a retired run must not come back as a layer because its directory \
             survived"
        );
        assert_eq!(re.len(), live, "and the rows it deleted must stay deleted");
        for &id in &doomed {
            assert!(re.get(id).unwrap().is_none(), "id {id} came back");
        }
    }

    /// And when even the MARKER cannot be retired, the fold must keep the WAL.
    ///
    /// The rewrite is what drops the folded operations, tombstones included.
    /// If a marker survived, a reopen brings that run back with its pre-fold
    /// rows, and the WAL is the only thing still masking the ones this fold
    /// deleted - so rewriting it would resurrect deleted data at the next
    /// start. Keeping it costs a replay and some RAM, and keeps every row
    /// correct. The run reappearing is then acceptable; a deleted row
    /// reappearing never is.
    #[test]
    fn a_fold_that_cannot_retire_a_run_keeps_the_wal_that_masks_it() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let (mut idx, doomed, live) = folded_fixture(tmp.path(), tier);

        // The marker cannot be unlinked.
        let run = tmp.path().join("run-0");
        let marker = stick_marker(&run);

        let job = idx.consolidate_begin().unwrap().unwrap();
        let b = job.build(tmp.path()).unwrap();
        let outcome = idx.consolidate_finish(b).unwrap();
        assert!(
            outcome.cleanup_error().is_some(),
            "the fixture must actually fail the retire"
        );
        unstick_marker(&run, &marker);
        drop(idx);

        // THE ASSERTION THAT MATTERS. The run may well come back - what must
        // not is a row the fold deleted.
        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(re.len(), live, "live count changed across the reopen");
        for &id in &doomed {
            assert!(
                re.get(id).unwrap().is_none(),
                "id {id} was deleted before the fold and came back"
            );
        }
    }

    /// A healthy index reports nothing, and each corruption shape this
    /// engine has actually produced is caught by name.
    #[test]
    fn check_is_quiet_when_healthy_and_names_each_corruption() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let vecs = random_vectors(500, dim, 61);
        for (i, v) in vecs.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        // A run too, so the run checks have something to look at.
        for (i, v) in random_vectors(100, dim, 62).chunks_exact(dim).enumerate() {
            idx.insert(9000 + i as u64, v).unwrap();
        }
        let built = idx
            .flush_begin()
            .unwrap()
            .unwrap()
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();

        let clean = idx.check().unwrap();
        assert!(clean.is_empty(), "healthy index reported: {clean:?}");

        // 2. missing run.ok marker
        let seq = *idx.run_dirs.first().expect("a run");
        std::fs::remove_file(tmp.path().join(format!("run-{seq}")).join(RUN_OK_FILE)).unwrap();
        let broken = idx.check().unwrap();
        assert!(
            broken.iter().any(|p| p.contains("marker")),
            "missing run.ok not caught: {broken:?}"
        );

        // 3. CURRENT pointing at a slot with no graph
        let slot = current_slot(tmp.path()).unwrap().expect("CURRENT");
        std::fs::remove_file(tmp.path().join(slot.dir_name()).join(GRAPH_FILE)).unwrap();
        let broken = idx.check().unwrap();
        assert!(
            broken.iter().any(|p| p.contains("CURRENT names")),
            "bad CURRENT not caught: {broken:?}"
        );
    }

    /// A CLEAN run must never be rewritten, however large it is.
    ///
    /// The vacuum first shipped triggering on `run_rows / live_rows >= 1.0`,
    /// which is AMPLIFICATION, not garbage: a spotless run holding every live
    /// row scores exactly 1.0 on it. So the vacuum rewrote a clean run, left
    /// the ratio at 1.0, and rewrote it again on the next tick - forever. The
    /// symptoms (merges tripled, RSS climbing while idle) were nearly
    /// reported as a measurement of the engine.
    #[test]
    fn a_clean_run_is_never_vacuumed_however_big() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        // One run holding every live row and nothing else: amplification 1.0,
        // garbage 0.0.
        let v = random_vectors(9000, dim, 81);
        for (i, x) in v.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, x).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("delta to flush");
        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(idx.run_count(), 1);

        // Twenty quiet ticks: not one of them may produce a rewrite.
        for tick in 0..20 {
            assert!(
                idx.merge_runs_begin().unwrap().is_none(),
                "tick {tick}: a clean run was scheduled for a rewrite"
            );
        }
    }

    /// A DIRTY run is vacuumed - once. Then it is clean, and stays untouched
    /// until new writes make it dirty again.
    #[test]
    fn a_dirty_run_is_vacuumed_once_and_then_left_alone() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let v = random_vectors(12000, dim, 82);
        for (i, x) in v.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, x).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("delta to flush");
        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();

        // Kill most of it: the run is now mostly garbage.
        for id in 0..9000u64 {
            idx.delete(id).unwrap();
        }
        let job = idx
            .merge_runs_begin()
            .unwrap()
            .expect("a mostly-dead run must be vacuumed");
        let built = job.build(tmp.path()).unwrap();
        idx.merge_runs_finish(built).unwrap().expect_clean();

        // The rewrite reclaimed the dead rows...
        assert!(
            idx.run_rows() <= 3200,
            "vacuum kept {} rows for 3000 live ones",
            idx.run_rows()
        );
        // ...and now nothing more is due, tick after tick.
        for tick in 0..20 {
            assert!(
                idx.merge_runs_begin().unwrap().is_none(),
                "tick {tick}: vacuumed run scheduled again - the loop is back"
            );
        }
    }

    /// UNFILTERED search must score an id on its NEWEST vector.
    ///
    /// Candidates are sorted by proxy across every segment and deduplicated
    /// by first-encountered, so when the base still holds an id's old vector
    /// and a run holds the new one, the OLD copy can win the dedup purely by
    /// scoring better on the proxy - and the id is then re-ranked against a
    /// vector it no longer has. The liveness filter does not catch it: it
    /// checks tombstones, delta and flush staging, never "a newer RUN also
    /// holds this id".
    ///
    /// The query sits on top of an OLD vector, which is where the failure is
    /// most visible: the stale copy scores 1.0 and the correct answer does
    /// not.
    #[test]
    fn unfiltered_search_scores_the_newest_version_not_the_best_proxy() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);

        let a = random_vectors(400, dim, 71);
        for (i, v) in a.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();

        let b = random_vectors(400, dim, 72);
        for (i, v) in b.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("delta to flush");
        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(idx.run_count(), 1);
        assert_eq!(idx.delta_len(), 0);

        let probe = 5usize;
        let query = &a[probe * dim..(probe + 1) * dim];
        let hits = idx.search(query, 20).unwrap();
        if let Some((_, score)) = hits.iter().find(|(id, _)| *id == probe as u64) {
            let want = cosine_f32(query, &b[probe * dim..(probe + 1) * dim]);
            assert!(
                (score - want).abs() < 0.01,
                "id {probe} scored {score:.3}: that is its OLD vector \
                 (current would be {want:.3})"
            );
        }
    }

    /// A point lookup must return the NEWEST version of a row, and a run is
    /// newer than the base. `get` checked the base first - with a comment
    /// claiming the opposite - so an acknowledged overwrite stayed invisible
    /// to VGET until a consolidate folded its run into the base. Search was
    /// unaffected (it walks runs newest-first), so recall stayed high while
    /// point reads returned stale vectors: 3,534 of 60,000 on a settled
    /// index holding a single run.
    #[test]
    fn a_point_read_prefers_the_run_over_the_older_base() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);

        // Generation one, folded into the base.
        let old = random_vectors(300, dim, 91);
        for (i, v) in old.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        assert_eq!(
            idx.run_count(),
            0,
            "setup: everything should be in the base"
        );

        // Generation two: overwrite every id, then flush into a RUN (not a
        // consolidate). Base and run now both hold every id; the run is newer.
        let new = random_vectors(300, dim, 92);
        for (i, v) in new.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("delta to flush");
        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(
            idx.run_count(),
            1,
            "setup: the overwrite must live in a run"
        );
        assert_eq!(idx.delta_len(), 0, "setup: the delta must be drained");

        for probe in [0usize, 7, 150, 299] {
            let got = idx.get(probe as u64).unwrap().expect("row present");
            let want = &new[probe * dim..(probe + 1) * dim];
            let stale = &old[probe * dim..(probe + 1) * dim];
            let cos = |a: &[f32], b: &[f32]| cosine_f32(a, b);
            assert!(
                cos(&got, want) > 0.999,
                "id {probe}: point read returned the pre-flush vector \
                 (cos to new {:.3}, to old {:.3})",
                cos(&got, want),
                cos(&got, stale)
            );
        }
    }

    /// A runs-merge with a dominant donor run reuses its graph: every id
    /// from BOTH runs must remain findable through the merged run.
    #[test]
    fn runs_merge_donor_reuse_keeps_every_id_findable() {
        let dim = 16;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        // Donor run: 1200 rows (majority). Second run: 300.
        let big = random_vectors(1200, dim, 41);
        for (i, v) in big.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("flush 1");
        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        let small = random_vectors(300, dim, 42);
        for (i, v) in small.chunks_exact(dim).enumerate() {
            idx.insert(10_000 + i as u64, v).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("flush 2");
        let built = job.build(tmp.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(idx.run_count(), 2);
        let job = idx.merge_runs_begin().unwrap().expect("merge job");
        assert!(job.patch.is_some(), "donor path must engage (1200 of 1500)");
        let built = job.build(tmp.path()).unwrap();
        idx.merge_runs_finish(built).unwrap().expect_clean();
        assert_eq!(idx.run_count(), 1);
        for probe in [0usize, 600, 1199] {
            let q = &big[probe * dim..(probe + 1) * dim];
            let hits = idx.search(q, 5).unwrap();
            assert!(
                hits.iter().any(|h| h.0 == probe as u64),
                "donor id {probe} lost"
            );
        }
        for probe in [0usize, 299] {
            let q = &small[probe * dim..(probe + 1) * dim];
            let hits = idx.search(q, 5).unwrap();
            assert!(
                hits.iter().any(|h| h.0 == 10_000 + probe as u64),
                "inserted id {} lost",
                10_000 + probe
            );
        }
    }

    /// A reopen must keep the flushed runs as runs, not replay them into the
    /// delta.
    ///
    /// Runs are durable graphs on disk; a reopen re-opens them and replays
    /// only the WAL suffix (the current delta). Deleting every run at open
    /// and recovering the whole WAL into RAM is correct but
    /// O(everything-since-last-fold): a restart can put hundreds of
    /// thousands of rows into a flat-scanned delta.
    #[test]
    fn reopen_keeps_flushed_runs_out_of_the_delta() {
        let dim = 16;
        let tmp = tempfile::TempDir::new().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let base = random_vectors(400, dim, 21);
        for (i, v) in base.chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        // Two flushed runs plus a small live delta.
        for batch in 0..2u64 {
            let more = random_vectors(200, dim, 22 + batch);
            for (i, v) in more.chunks_exact(dim).enumerate() {
                idx.insert(1000 + batch * 1000 + i as u64, v).unwrap();
            }
            let job = idx.flush_begin().unwrap().expect("delta to flush");
            let built = job.build(tmp.path()).unwrap();
            idx.flush_finish(built).unwrap().expect_clean();
        }
        let tail = random_vectors(50, dim, 30);
        for (i, v) in tail.chunks_exact(dim).enumerate() {
            idx.insert(5000 + i as u64, v).unwrap();
        }
        let live = idx.len();
        assert_eq!(idx.run_count(), 2);
        drop(idx);

        let re = DiskVamanaIndex::open_with_tier(tmp.path(), tier).unwrap();
        assert_eq!(re.len(), live, "live set survives the reopen");
        assert_eq!(re.run_count(), 2, "flushed runs reopened as runs");
        assert_eq!(re.delta_len(), 50, "only the WAL suffix lands in the delta");
        // Every id from every location is still findable.
        for id in [0u64, 399, 1000, 1199, 2000, 2199, 5000, 5049] {
            assert!(re.get(id).unwrap().is_some(), "id {id} lost across reopen");
        }
        // And a fresh insert keeps working (run_seq must not collide).
        let mut re = re;
        re.insert(9000, &vec![0.25f32; dim]).unwrap();
        let job = re.flush_begin().unwrap().expect("delta to flush");
        let built = job.build(tmp.path()).unwrap();
        re.flush_finish(built).unwrap().expect_clean();
        assert_eq!(re.run_count(), 3, "post-reopen flush adds a new run");
    }

    /// An inline flush leaves its rows in the log and its run without the
    /// marker a reopen asks for. Every job that then shortens the log keeps
    /// them: the next flush, a delete patch, an idle compaction.
    #[test]
    fn a_job_that_shortens_the_log_keeps_an_inline_flushs_rows() {
        for job in ["flush", "delete patch", "compaction"] {
            let dir = tempfile::tempdir().unwrap();
            let tier = QuantKind::TurboQuant { bits: 2 };
            let mut idx =
                DiskVamanaIndex::create_empty_with_tier(dir.path(), 16, 64, tier).unwrap();
            idx.set_auto_flush(false);
            for id in 0..50 {
                idx.insert(id, &vec_of(id)).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            for id in 50..100 {
                idx.insert(id, &vec_of(id)).unwrap();
            }
            idx.flush().unwrap();
            let mut left = 100;
            match job {
                "flush" => {
                    idx.insert(100, &vec_of(100)).unwrap();
                    left += 1;
                    let built = idx.flush_begin().unwrap().unwrap().build(dir.path());
                    idx.flush_finish(built.unwrap()).unwrap().expect_clean();
                }
                "delete patch" => {
                    idx.delete(0).unwrap();
                    left -= 1;
                    let built = idx.delete_patch_begin().unwrap().unwrap().build(dir.path());
                    idx.delete_patch_finish(built.unwrap())
                        .unwrap()
                        .expect_clean();
                }
                _ => idx.compact_wal_when_idle().unwrap().unwrap().expect_clean(),
            }
            assert_eq!(idx.len(), left, "{job}");
            drop(idx);
            let idx = DiskVamanaIndex::open_with_tier(dir.path(), tier).unwrap();
            assert_eq!(idx.len(), left, "{job}, reopened");
            assert_eq!(idx.get(75).unwrap(), Some(vec_of(75)), "{job}");
        }
    }

    /// A rebuild reads its rows from the file it writes: the thread that runs
    /// it never holds them, whichever way the graph is made, and the file
    /// holds what the index served.
    #[test]
    fn a_rebuild_does_not_hold_its_rows() {
        use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
        const DIM: usize = 1024;
        let vector = |id: u64| -> Vec<f32> {
            (0..DIM as u64)
                .map(|d| ((id * 31 + d * 7) % 97) as f32 - 48.0)
                .collect()
        };
        let dir = tempfile::tempdir().unwrap();
        let tier = QuantKind::TurboQuant { bits: 2 };
        let mut idx = DiskVamanaIndex::create_empty_with_tier(dir.path(), DIM, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let add = |idx: &mut DiskVamanaIndex, ids: std::ops::Range<u64>| {
            for id in ids {
                idx.insert(id, &vector(id)).unwrap();
            }
            idx.flush().unwrap();
        };
        let lean = |what: &str, rows: usize, build: &mut dyn FnMut()| {
            let before = live_bytes();
            reset_peak();
            build();
            let held = peak_bytes() - before;
            let weigh = (rows * DIM * 4) as isize;
            assert!(
                held < weigh / 2,
                "{what}: {held} bytes over rows of {weigh}"
            );
        };

        add(&mut idx, 0..300);
        add(&mut idx, 300..600);
        let mut job = Some(idx.merge_runs_begin().unwrap().unwrap());
        let mut built = None;
        lean("runs merge", 600, &mut || {
            built = Some(job.take().unwrap().build(dir.path()).unwrap());
        });
        idx.merge_runs_finish(built.unwrap())
            .unwrap()
            .expect_clean();

        // Rows not flushed yet are lent to the job, not copied for it.
        for id in 0..600 {
            idx.insert(id, &vector(id)).unwrap();
        }
        let mut flushed = None;
        lean("flush", 600, &mut || {
            let job = idx.flush_begin().unwrap().unwrap();
            flushed = Some(job.build(dir.path()).unwrap());
        });
        idx.flush_finish(flushed.unwrap()).unwrap().expect_clean();

        for (what, patched) in [("full fold", false), ("patched fold", true)] {
            let mut job = Some(idx.consolidate_begin().unwrap().unwrap());
            let rows = if patched { 700 } else { 600 };
            let mut built = None;
            lean(what, rows, &mut || {
                let job = job.take().unwrap();
                built = Some(job.build_with_thread_cap(dir.path(), Some(1)).unwrap());
            });
            let built = built.unwrap();
            assert_eq!(built.patched, patched, "{what}");
            idx.consolidate_finish(built).unwrap().expect_clean();
            add(&mut idx, 600..700);
        }

        for id in 0..600 {
            idx.insert(id, &vector(id)).unwrap();
        }
        lean("fold of unflushed rows, and its finish", 700, &mut || {
            let job = idx.consolidate_begin().unwrap().unwrap();
            let built = job.build_with_thread_cap(dir.path(), Some(1)).unwrap();
            idx.consolidate_finish(built).unwrap().expect_clean();
        });

        for id in 0..20 {
            idx.delete(id).unwrap();
        }
        let mut job = Some(idx.delete_patch_begin().unwrap().unwrap());
        let mut built = None;
        lean("delete patch", 700, &mut || {
            built = Some(job.take().unwrap().build(dir.path()).unwrap());
        });
        idx.delete_patch_finish(built.unwrap())
            .unwrap()
            .expect_clean();

        drop(idx);
        let idx = DiskVamanaIndex::open_with_tier(dir.path(), tier).unwrap();
        assert_eq!(idx.len(), 680);
        for id in 0..700 {
            let row = idx.get(id).unwrap();
            assert_eq!(row, (id >= 20).then(|| vector(id)), "row {id}");
        }
    }
}
