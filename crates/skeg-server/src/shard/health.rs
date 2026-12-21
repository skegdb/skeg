// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What the shard set reports about itself: aggregate and per-shard stats,
//! the health of one vindex, the consistency check, the control-plane
//! handle, and the broadcast that fans a request to every shard.
//!
//! Methods of `ShardSet`. The rest of the impl enters here only through
//! `broadcast`, which the vindex plane uses to reach every shard, and
//! `control_handle`, which the vector and vindex planes use to read what is
//! resident.

use super::{
    ControlHandle, CopiesVerdict, FanOut, IdentityAnswer, ShardError, ShardMsg, ShardReq,
    ShardResp, ShardSet, validate_vindex_name, verdict_over_copies,
};

impl ShardSet {
    /// Aggregate cache statistics summed across every shard.
    ///
    /// # Errors
    ///
    /// Returns an error if a shard is unavailable.
    pub async fn stats(&self) -> Result<skeg_proto::ServerStats, ShardError> {
        let mut acc = skeg_proto::ServerStats::default();
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::Stats).await? {
                ShardResp::Stats(bytes, evictions, n_keys, budget) => {
                    acc.cache_bytes += bytes;
                    acc.cache_evictions += evictions;
                    acc.n_keys += n_keys;
                    acc.cache_budget += budget;
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(acc)
    }

    /// Per-shard stats breakdown. The aggregate `stats()` is the sum of
    /// these rows. Used by `SKEG.SHARDS` / `Op::Shards` so observability
    /// tools (skeg-top TUI, ops dashboards) can render hot-shard skew.
    ///
    /// # Errors
    ///
    /// Returns `ShardError::Unavailable` if any shard mailbox is closed,
    /// or the first storage error encountered.
    pub async fn stats_per_shard(&self) -> Result<Vec<skeg_proto::ShardStats>, ShardError> {
        let mut rows = Vec::with_capacity(self.inner.n);
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::Stats).await? {
                ShardResp::Stats(bytes, evictions, n_keys, budget) => {
                    rows.push(skeg_proto::ShardStats {
                        shard_id: shard as u32,
                        cache_bytes: bytes,
                        cache_evictions: evictions,
                        n_keys,
                        cache_budget: budget,
                    });
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(rows)
    }

    /// Send an index-scoped request to every shard and report the verdict of
    /// an operation that reads or maintains the index: see
    /// [`FanOut::verdict_index_op`].
    pub(super) async fn broadcast(
        &self,
        index: &str,
        make_req: impl FnMut() -> ShardReq,
    ) -> Result<(), ShardError> {
        self.broadcast_outcomes(index, make_req)
            .await?
            .verdict_index_op()
    }

    /// Send a DROP to every shard and report the verdict of a drop: see
    /// [`FanOut::verdict_drop`].
    pub(super) async fn broadcast_drop(
        &self,
        index: &str,
        make_req: impl FnMut() -> ShardReq,
    ) -> Result<(), ShardError> {
        self.broadcast_outcomes(index, make_req)
            .await?
            .verdict_drop()
    }

    /// Send a request to every shard and collect what each answered about
    /// the index, once all have answered.
    async fn broadcast_outcomes(
        &self,
        index: &str,
        mut make_req: impl FnMut() -> ShardReq,
    ) -> Result<FanOut, ShardError> {
        let mut pending = Vec::with_capacity(self.inner.n);
        let senders = self.inner.senders.lock().clone();
        if senders.len() != self.inner.n {
            return Err(ShardError::Unavailable);
        }
        for sender in &senders {
            let req = self.admit(make_req())?;
            let (tx, rx) = self.reply_channel(&req)?;
            sender
                .send(ShardMsg::new(req, tx))
                .await
                .map_err(|_| ShardError::Unavailable)?;
            pending.push(rx);
        }
        // Typed, because `make_req` is a closure: this helper carries
        // whatever request its caller hands it, so a refusal reaching it must
        // survive rather than be flattened into a string on the way out.
        let mut fan_out = FanOut::new(index);
        for rx in pending {
            match rx.await.map_err(|_| ShardError::Unavailable)? {
                ShardResp::Done => fan_out.served(),
                ShardResp::Err(e) => fan_out.failed(ShardError::Storage(e)),
                ShardResp::Refused(e) => fan_out.failed(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(fan_out)
    }

    /// Operational health, per vindex: is maintenance keeping up?
    ///
    /// Deliberately separate from [`check`](Self::check), which certifies
    /// INTEGRITY. The churn gate produced an index whose every structure was
    /// intact - CHECK said OK on all ten rounds - while its recall fell from
    /// 0.9925 to 0.7180 as the live set migrated into run segments. WHY it
    /// fell was never isolated - see `ladder_plan` - but an operator needs to
    /// see run debt climbing either way, and no integrity check ever will.
    ///
    /// Graded on run DEBT, not on run count: one merged run holding most of
    /// the index is a single run - healthy by any count - with the majority
    /// of the corpus behind a short beam.
    ///
    /// `run_debt_ratio` is run rows over live rows. Run rows include stale,
    /// shadowed and tombstoned copies, so it is physical debt and can exceed
    /// 1.0; it is a conservative signal, not the live fraction.
    ///
    /// # Errors
    ///
    /// Returns an error if the name is invalid or a shard is unavailable.
    pub async fn health(&self, name: &str) -> Result<Vec<String>, ShardError> {
        validate_vindex_name(name)?;
        let mut out = Vec::new();
        let (mut worst_runs, mut worst_shard) = (0usize, 0usize);
        let (mut worst_debt, mut worst_debt_shard) = (0.0f32, 0usize);
        let (mut tot_runs, mut tot_delta, mut tot_run_rows, mut tot_live) =
            (0u64, 0u64, 0u64, 0u64);
        let (mut tot_live_rows, mut tot_dead) = (0u64, 0u64);
        let mut max_run_rows = 0u64;
        let mut present: Vec<usize> = Vec::new();
        let mut assessed = 0usize;
        // Shards that could not answer. CHECK names them; collapsing them into
        // `Unavailable` would make the one command an operator runs to find out
        // what is wrong go dark on the shard that is wrong.
        let mut unlisted: Vec<String> = Vec::new();
        for shard in 0..self.inner.n {
            let rows = match self.call(shard, ShardReq::VindexList).await? {
                ShardResp::VindexList(rows) => rows,
                ShardResp::Err(e) => {
                    unlisted.push(format!("shard {shard} cannot be listed: {e}"));
                    continue;
                }
                _ => return Err(ShardError::Unavailable),
            };
            let Some(row) = rows.iter().find(|r| r.name == name) else {
                continue;
            };
            present.push(shard);
            // In the catalogue is not the same as readable. An evicted index's
            // row carries zeros nobody measured; folding them into the totals
            // below would report a quiet, healthy index.
            if row.shards_resident == 0 {
                continue;
            }
            assessed += 1;
            let runs = usize::try_from(row.runs).unwrap_or(usize::MAX);
            if runs > worst_runs {
                worst_runs = runs;
                worst_shard = shard;
            }
            let debt = row.run_debt_ratio;
            if debt > worst_debt {
                worst_debt = debt;
                worst_debt_shard = shard;
            }
            max_run_rows = max_run_rows.max(row.max_run_rows);
            tot_runs += row.runs;
            tot_delta += row.delta;
            tot_run_rows += row.run_rows;
            tot_live += row.n_vectors;
            tot_live_rows += row.run_live;
            tot_dead += row.run_dead;
        }
        // Asked of the shards now, not remembered from the open: a create
        // under this name since then changes the answer, and a remembered
        // one would be wrong for as long as the process lives.
        let copies = self.copies_verdict(name).await?;
        // An index absent everywhere is not healthy - it is missing. Saying
        // OK over nothing is exactly the class of lie this command exists to
        // stop telling.
        if present.is_empty() && unlisted.is_empty() {
            return Err(ShardError::Storage(format!("no such vindex '{name}'")));
        }
        // ONE ordered state, worst-wins: MISSING > UNASSESSED > PARTIAL >
        // CRITICAL > DEGRADED > OK. Reporting OK and then adding a PARTIAL line
        // below it is the false green this command exists to prevent - a
        // monitor reads `state` and nothing else. UNASSESSED sits directly
        // under MISSING because it carries the same amount of information about
        // the index's health as MISSING does: none.
        let partial = present.len() != self.inner.n;
        // Committed somewhere, readable nowhere: every number below is a zero
        // nobody measured. Calling that OK is the same false green as calling
        // an absent index OK, so it gets its own state instead of being folded
        // into PARTIAL, which means "some shards".
        let unassessed = present.len() - assessed;
        let state = if assessed == 0 {
            "UNASSESSED"
        } else if partial || unassessed > 0 || !unlisted.is_empty() {
            "PARTIAL"
        } else if worst_debt >= 0.25 {
            "CRITICAL"
        } else if copies != CopiesVerdict::OneIndex {
            // The files are intact and no search of the index is served:
            // nothing certifies the copies as one index, and serving an
            // answer would mean merging what may be two. Not something an
            // operator can wait out, and not something maintenance fixes.
            "CRITICAL"
        } else if worst_debt >= 0.10 || worst_runs >= 4 {
            "DEGRADED"
        } else {
            "OK"
        };
        out.push(format!("state {state}"));
        out.extend(unlisted.iter().cloned());
        if unassessed > 0 {
            out.push(format!(
                "not_assessed {unassessed} of {} shards holding it (evicted; any \
                 count below covers only the rest)",
                present.len()
            ));
        }
        if partial {
            out.push(format!(
                "present_on {} of {} shards",
                present.len(),
                self.inner.n
            ));
        }
        match copies {
            CopiesVerdict::OneIndex => {}
            CopiesVerdict::Uncertified {
                copies,
                convertible,
            } => out.push(format!(
                "legacy_multi_shard_unadopted {copies} of {} shards; nothing \
                 tells the copies apart, so every search of it is refused; {}",
                self.inner.n,
                if convertible {
                    crate::shard::convert_remedy!()
                } else {
                    crate::shard::legacy_remedy!()
                }
            )),
            CopiesVerdict::NotOneIndex { copies } => out.push(format!(
                "copies_are_not_one_index {copies} of {} shards; they differ \
                 in incarnation or configuration, so every search of it is \
                 refused; recreate it - if a copy predates generations, {}",
                self.inner.n,
                crate::shard::legacy_remedy!()
            )),
        }
        out.push(format!(
            "run_debt_ratio {worst_debt:.3} shard {worst_debt_shard}"
        ));
        // The number that says whether the debt is WASTE or simply the live
        // set living in a run: amplification cannot tell those apart, and
        // reading it as if it could shipped an infinite rewrite loop today.
        out.push(format!(
            "run_garbage_ratio {:.3}",
            if tot_run_rows == 0 {
                0.0
            } else {
                tot_dead as f32 / tot_run_rows as f32
            }
        ));
        out.push(format!("run_live_total {tot_live_rows}"));
        out.push(format!("run_dead_total {tot_dead}"));
        out.push(format!("worst_runs {worst_runs} shard {worst_shard}"));
        out.push(format!("max_run_rows {max_run_rows}"));
        out.push(format!("runs_total {tot_runs}"));
        out.push(format!("run_rows_total {tot_run_rows}"));
        out.push(format!(
            "delta_mass {:.3}",
            tot_delta as f32 / tot_live.max(1) as f32
        ));
        out.push(format!("delta_rows_total {tot_delta}"));
        out.push(format!("live_rows_total {tot_live}"));
        // Process-wide, NOT per index: named so nobody reads them as this
        // vindex's own.
        out.push(format!(
            "process_budget_skips_total {}",
            skeg_telemetry::counter_value(skeg_telemetry::Counter::MaintenanceBudgetSkips)
        ));
        out.push(format!(
            "process_run_scan_fallback_total {}",
            skeg_telemetry::counter_value(skeg_telemetry::Counter::RunScanFallback)
        ));
        out.push(format!(
            "process_maintenance_failures_total {}",
            skeg_telemetry::counter_value(skeg_telemetry::Counter::MaintenanceFailures)
        ));
        out.push(format!(
            "reason {}",
            match (state, copies) {
                ("CRITICAL", CopiesVerdict::Uncertified { convertible: true, .. }) =>
                    concat!("the copies of this index name no incarnation: nothing tells them apart, so every search of it is refused; ", crate::shard::convert_remedy!()),
                ("CRITICAL", CopiesVerdict::Uncertified { convertible: false, .. }) =>
                    concat!("the copies of this index name no incarnation: nothing tells them apart, so every search of it is refused; ", crate::shard::legacy_remedy!()),
                ("CRITICAL", CopiesVerdict::NotOneIndex { .. }) =>
                    concat!("the shards hold different incarnations or configurations under this name: every search of it is refused. Recreate it; if a copy predates generations, ", crate::shard::legacy_remedy!()),
                _ => match state {
                "PARTIAL" =>
                    "the index is missing on at least one shard: part of the corpus cannot be searched at all",
                "CRITICAL" =>
                    "run debt is a quarter of the live count or more: search scans run segments instead of walking them, and maintenance is behind",
                "DEGRADED" => "runs are accumulating: a merge is due",
                _ => "maintenance is keeping up",
                },
            }
        ));
        Ok(out)
    }

    /// Integrity report for `name` across every shard, plus the coordinator's
    /// own cross-checks (owner map vs the shards that actually hold the rows).
    /// Empty = healthy. Read-only; safe on a serving index.
    ///
    /// # Errors
    ///
    /// Returns an error if the name is invalid or a shard is unavailable.
    /// What the copies of `name` are, taken together: one index, or one of
    /// the two states in which no search of it is served.
    ///
    /// Read from each shard's catalogue, which is in memory and costs no
    /// file, and read NOW: a name recreated since the store opened is an
    /// index like any other, and a remembered verdict would go on naming it
    /// for as long as the process lived.
    async fn copies_verdict(&self, name: &str) -> Result<CopiesVerdict, ShardError> {
        let mut copies = Vec::with_capacity(self.inner.n);
        for shard in 0..self.inner.n {
            let answer = self
                .call(
                    shard,
                    ShardReq::VindexIdentity {
                        name: name.to_owned(),
                    },
                )
                .await?;
            if let ShardResp::VindexIdentity(IdentityAnswer::Present(identity)) = answer {
                copies.push(identity);
            }
        }
        Ok(verdict_over_copies(&copies))
    }

    pub async fn check(&self, name: &str) -> Result<Vec<String>, ShardError> {
        validate_vindex_name(name)?;
        // An fsck that answers "healthy" for an index that does not exist is
        // a trap. Ask EVERY shard, not shard 0 as an oracle: an index present
        // only on some shards is itself a defect the report must name, and
        // shard 0 alone would hide it in either direction.
        let mut present: Vec<usize> = Vec::new();
        let mut dim = 0usize;
        // Shards that could not answer at all. Counting one of those as "not
        // present" reports a MISSING index, which is a different fault from an
        // unreadable shard and sends the operator the wrong way.
        let mut unlisted: Vec<(usize, String)> = Vec::new();
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::VindexList).await? {
                ShardResp::VindexList(rows) => {
                    if let Some(row) = rows.iter().find(|r| r.name == name) {
                        present.push(shard);
                        dim = row.dim as usize;
                    }
                }
                ShardResp::Err(e) => {
                    unlisted.push((shard, format!("shard {shard}: cannot be listed: {e}")));
                }
                _ => return Err(ShardError::Unavailable),
            }
        }
        if present.is_empty() {
            return Err(ShardError::Storage(format!("no such vindex '{name}'")));
        }
        let mut out: Vec<String> = unlisted.iter().map(|(_, line)| line.clone()).collect();
        // MISSING is "the shard answered and does not have it". A shard that
        // could not answer is UNKNOWN and is reported on its own line above;
        // putting it in this list too would name one fault twice, as the wrong
        // one of the two.
        if present.len() + unlisted.len() != self.inner.n {
            let missing: Vec<String> = (0..self.inner.n)
                .filter(|s| !present.contains(s) && !unlisted.iter().any(|(u, _)| u == s))
                .map(|s| s.to_string())
                .collect();
            out.push(format!(
                "index missing on shard(s) {} of {}",
                missing.join(","),
                self.inner.n
            ));
        }
        for shard in 0..self.inner.n {
            let req = ShardReq::VindexCheck {
                name: name.to_owned(),
            };
            match self.call(shard, req).await? {
                ShardResp::Problems(p) => {
                    out.extend(p.into_iter().map(|line| format!("shard {shard}: {line}")));
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        // An index whose copies name no incarnation is intact on every
        // shard and still not searchable by route: nothing can certify the
        // copies as one index. That is a finding, and the report exists to
        // name findings the files themselves cannot show.
        match self.copies_verdict(name).await? {
            CopiesVerdict::OneIndex => {}
            CopiesVerdict::Uncertified {
                copies,
                convertible,
            } => out.push(format!(
                "held by {copies} of {} shards with no incarnation to compare \
                 (written before index generations): every search of it is \
                 refused; {}",
                self.inner.n,
                if convertible {
                    crate::shard::convert_remedy!()
                } else {
                    crate::shard::legacy_remedy!()
                }
            )),
            CopiesVerdict::NotOneIndex { copies } => out.push(format!(
                "{copies} of {} shards hold copies that differ in incarnation \
                 or configuration under this name: every search of it is \
                 refused; recreate it - if a copy predates generations, {}",
                self.inner.n,
                crate::shard::legacy_remedy!()
            )),
        }
        // Coordinator-side: a routed vindex's owner map must name shards that
        // are in range, and its router's dim must match the index. Both have
        // bitten before, so both are checked, not assumed.
        if let Some(router) = self.router(name) {
            if dim != 0 && router.dim != dim {
                out.push(format!(
                    "router dim {} does not match index dim {dim}",
                    router.dim
                ));
            }
            // The invariant is one centroid PER shard: fewer leaves shards
            // unaddressable by the router, more routes rows to shards that do
            // not exist. Either way it is a defect, not just an excess.
            if router.k != self.inner.n {
                out.push(format!(
                    "router has {} centroids for {} shards (want one per shard)",
                    router.k, self.inner.n
                ));
            }
            // An fsck that reports on a map a rebuild is halfway through
            // replacing is reporting on nothing.
            let placement = self.placement_shared(name).await?;
            let bad = self.owner_out_of_range_at(&placement, name);
            if bad > 0 {
                out.push(format!(
                    "owner map: {bad} entries name a shard out of range"
                ));
            }
        }
        Ok(out)
    }

    /// A control-plane handle over these shards (enumerate / report RAM /
    /// evict vindexes). The eviction policy lives outside the engine.
    #[must_use]
    pub fn control_handle(&self) -> ControlHandle {
        ControlHandle {
            shards: self.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::super::Persistence;
    use super::super::vector::tests::write_legacy_registry_named;
    use super::super::{
        DropCredit, Incarnation, IndexGeneration, IndexIdentity, ShardError, ShardReady, ShardReq,
        ShardResp, ShardSet, report_copies_that_are_not_one_index,
    };

    /// A store of `shards` shards holding one disk index "lg", closed.
    async fn store_with_an_index(dir: &Path, shards: usize) {
        let set = open(dir, shards);
        set.vindex_create("lg", 8, 4, 1).await.unwrap();
        for id in 0..40u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 8) as usize] = 1.0;
            set.vset("lg", id, v, 0, None, None).await.unwrap();
        }
        drop(set);
    }

    fn open(dir: &Path, shards: usize) -> ShardSet {
        ShardSet::open_mode_with_workers(
            dir,
            shards,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            0,
        )
        .unwrap()
    }

    /// A store that holds an index from before generations opens read-only:
    /// a writable open refuses it.
    fn open_read_only(dir: &Path, shards: usize) -> ShardSet {
        ShardSet::open_mode_with_workers(
            dir,
            shards,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            0,
        )
        .unwrap()
    }

    /// Rewrite every shard's registry in the pre-generation shape: what a
    /// store written before index generations holds.
    fn make_it_legacy(dir: &Path, shards: usize) {
        for shard in 0..shards {
            write_legacy_registry_named(&dir.join(format!("shard-{shard}")), "lg", 8);
        }
        // The sidecar too, if there is one: a registry that predates
        // generations beside a sidecar that names one is a pairing no build
        // of skeg ever wrote.
        crate::shard::vector::tests::make_sidecar_legacy(dir, "lg");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_and_check_tell_the_truth_about_an_uncertified_legacy_index() {
        // Held by more than one shard with nothing to tell the copies apart,
        // a routed search of it is refused. An operator must be able to see
        // that before a search finds it: both reports name it, and the
        // health state must agree that no multi-shard search can serve it.
        let dir = tempfile::TempDir::new().unwrap();
        store_with_an_index(dir.path(), 2).await;
        make_it_legacy(dir.path(), 2);
        let set = open_read_only(dir.path(), 2);
        let health = set.health("lg").await.expect("health");
        assert!(
            health.iter().any(|l| l.starts_with("state CRITICAL")),
            "{health:?}"
        );
        let named = health
            .iter()
            .find(|l| l.starts_with("legacy_multi_shard_unadopted"))
            .unwrap_or_else(|| panic!("{health:?}"));
        assert!(
            named.contains("2 of 2 shards")
                && named.contains("every search")
                && named.contains("load its rows from their source into a new store"),
            "{named}"
        );
        assert!(
            health.iter().any(|l| l.starts_with("reason ")
                && l.contains("every search")
                && l.contains("load its rows from their source into a new store")),
            "{health:?}"
        );
        let problems = set.check("lg").await.expect("check");
        assert!(
            problems
                .iter()
                .any(|p| p.contains("no incarnation to compare")
                    && p.contains("every search")
                    && p.contains("load its rows from their source into a new store")),
            "{problems:?}"
        );
        let refused = set
            .vsearch_with_probe("lg", vec![0.05; 8], 5, 0, 0, false, None, 0)
            .await;
        let Err(e @ ShardError::IndexPredatesGenerations { .. }) = refused else {
            panic!("{refused:?}");
        };
        assert!(
            e.to_string()
                .contains("load its rows from their source into a new store"),
            "{e}"
        );
        // The store opens only read-only, so no remedy can be to recreate
        // the index in it.
        let said = health
            .iter()
            .chain(problems.iter())
            .cloned()
            .chain([e.to_string()]);
        for line in said {
            assert!(!line.to_lowercase().contains("recreate"), "{line}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn one_shard_or_a_generation_is_named_by_neither_report() {
        // One shard has nothing to compare, and copies that name their
        // incarnation are one index: neither is a finding.
        for (shards, legacy) in [(1usize, true), (2, false)] {
            let dir = tempfile::TempDir::new().unwrap();
            store_with_an_index(dir.path(), shards).await;
            if legacy {
                make_it_legacy(dir.path(), shards);
            }
            let set = open_read_only(dir.path(), shards);
            let health = set.health("lg").await.expect("health");
            assert!(
                !health.iter().any(|l| l.starts_with("legacy_multi_shard")),
                "shards {shards}, legacy {legacy}: {health:?}"
            );
            let problems = set.check("lg").await.expect("check");
            assert!(
                !problems.iter().any(|p| p.contains("no incarnation")),
                "shards {shards}, legacy {legacy}: {problems:?}"
            );
        }
    }

    #[test]
    fn opening_the_store_names_a_legacy_index_held_by_more_than_one_shard() {
        // The refusal a routed search gives is the first place an operator
        // would otherwise learn of this, and by then it is a production
        // surprise. The store says so when it opens, whatever its mode.
        for read_only in [false, true] {
            let dir = tempfile::TempDir::new().unwrap();
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(store_with_an_index(dir.path(), 2));
            make_it_legacy(dir.path(), 2);
            // The capture is per thread, and the open happens on this one.
            let (counts, guard) = crate::admission::capture::counting();
            let opened = ShardSet::open_mode_with_workers(
                dir.path(),
                2,
                read_only,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                0,
            );
            // A writable open refuses the store before it says anything else.
            let set = match (read_only, opened) {
                (false, Err(e)) => {
                    drop(guard);
                    assert!(
                        e.to_string()
                            .contains(crate::shard::LegacyForm::Rewritten.remedy()),
                        "{e}"
                    );
                    continue;
                }
                (false, Ok(_)) => panic!("a writable open accepted a store that needs conversion"),
                (true, opened) => opened.unwrap(),
            };
            let lines = counts.warn_lines();
            drop(guard);
            let named = lines
                .iter()
                .find(|l| l.contains("LEGACY_MULTI_SHARD_UNADOPTED"))
                .unwrap_or_else(|| panic!("read_only {read_only}: {lines:?}"));
            assert!(named.contains("index=lg"), "{named}");
            assert!(
                named.contains("load its rows from their source into a new store")
                    && !named.to_lowercase().contains("recreate"),
                "{named}"
            );
            assert!(
                named.contains("shards=2") && named.contains("of=2"),
                "{named}"
            );
            assert!(named.contains("dim=8"), "{named}");
            assert!(named.contains("kind=4"), "{named}");
            drop(set);
        }
    }

    #[test]
    fn opening_mixed_legacy_and_generated_copies_names_the_inconsistency() {
        // A known incarnation and an unknown one are two indexes under one
        // name. The readiness report has both identities, so startup must
        // expose that state before the first search discovers it.
        let dir = tempfile::TempDir::new().unwrap();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(store_with_an_index(dir.path(), 2));
        write_legacy_registry_named(&dir.path().join("shard-0"), "lg", 8);

        let (counts, guard) = crate::admission::capture::counting();
        let set = open_read_only(dir.path(), 2);
        let lines = counts.warn_lines();
        drop(guard);
        let named = lines
            .iter()
            .find(|line| line.contains("INDEX_INCONSISTENT") && line.contains("index=lg"))
            .unwrap_or_else(|| panic!("{lines:?}"));
        assert!(
            named.contains("shards=2") && named.contains("of=2"),
            "{named}"
        );
        drop(set);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_and_check_do_not_call_mixed_incarnations_healthy() {
        // The engine refuses these copies as different indexes. Operational
        // reports must not answer OK or an empty problem list for the same
        // state.
        let dir = tempfile::TempDir::new().unwrap();
        store_with_an_index(dir.path(), 2).await;
        write_legacy_registry_named(&dir.path().join("shard-0"), "lg", 8);
        let set = open_read_only(dir.path(), 2);

        assert!(matches!(
            set.vsearch_with_probe("lg", vec![0.05; 8], 5, 0, 0, false, None, 0)
                .await,
            Err(ShardError::IndexInconsistent { .. })
        ));
        let health = set.health("lg").await.expect("health");
        let problems = set.check("lg").await.expect("check");
        assert!(
            !health.iter().any(|line| line == "state OK") && !problems.is_empty(),
            "health {health:?}; check {problems:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_missing_shard_is_not_counted_as_a_conflicting_copy() {
        // Two differing copies among three shards are still inconsistent,
        // but the absent shard does not hold a third conflicting copy.
        let dir = tempfile::TempDir::new().unwrap();
        store_with_an_index(dir.path(), 3).await;
        let set = open(dir.path(), 3);
        let dropped = set
            .call(
                2,
                ShardReq::VindexDrop {
                    name: "lg".into(),
                    tenant: 0,
                    credit: DropCredit::Coordinator,
                    require_present: true,
                },
            )
            .await
            .expect("drop request");
        assert!(matches!(dropped, ShardResp::Done));
        drop(set);
        write_legacy_registry_named(&dir.path().join("shard-0"), "lg", 8);

        let set = open_read_only(dir.path(), 3);
        let health = set.health("lg").await.expect("health");
        let line = health
            .iter()
            .find(|line| line.starts_with("copies_are_not_one_index"))
            .unwrap_or_else(|| panic!("{health:?}"));
        assert!(line.contains("2 of 3 shards"), "{line}");
    }

    #[test]
    fn an_inconsistent_startup_warning_names_both_configurations() {
        // A warning that says configurations differ but prints only one of
        // them does not tell the operator what differs or which copy to
        // investigate.
        let identity = |dim, kind, generation| IndexIdentity {
            dim,
            kind,
            disk: true,
            persistence: Persistence::Durable,
            l_search: 100,
            contract: None,
            incarnation: Incarnation::Known(IndexGeneration::new(generation)),
        };
        let reports = [
            ShardReady {
                indexes: vec![("lg".into(), identity(768, 4, 1))],
                ..ShardReady::default()
            },
            ShardReady {
                indexes: vec![("lg".into(), identity(1536, 2, 2))],
                ..ShardReady::default()
            },
        ];
        let (counts, guard) = crate::admission::capture::counting();
        report_copies_that_are_not_one_index(&reports, 2);
        let lines = counts.warn_lines();
        drop(guard);
        let line = lines
            .iter()
            .find(|line| line.contains("INDEX_INCONSISTENT"))
            .unwrap_or_else(|| panic!("{lines:?}"));
        assert!(line.contains("768") && line.contains("1536"), "{line}");
    }

    #[test]
    fn the_warning_lists_the_copies_in_shard_order_whatever_order_they_arrived() {
        // Receipts arrive in scheduling order, so two runs of the same
        // store would otherwise print the same conflict two ways, and a
        // line read from a log could not be compared with another.
        let identity = |dim| IndexIdentity {
            dim,
            kind: 4,
            disk: true,
            persistence: Persistence::Durable,
            l_search: 100,
            contract: None,
            incarnation: Incarnation::Known(IndexGeneration::new(u128::from(dim))),
        };
        // Shard 1's receipt first, as a scheduler may well deliver it.
        let reports = [
            ShardReady {
                shard: 1,
                indexes: vec![("lg".into(), identity(16))],
                ..ShardReady::default()
            },
            ShardReady {
                shard: 0,
                indexes: vec![("lg".into(), identity(8))],
                ..ShardReady::default()
            },
        ];
        let (counts, guard) = crate::admission::capture::counting();
        report_copies_that_are_not_one_index(&reports, 2);
        let lines = counts.warn_lines();
        drop(guard);
        let line = lines
            .iter()
            .find(|line| line.contains("INDEX_INCONSISTENT"))
            .unwrap_or_else(|| panic!("{lines:?}"));
        let zero = line.find("shard 0:").unwrap_or_else(|| panic!("{line}"));
        let one = line.find("shard 1:").unwrap_or_else(|| panic!("{line}"));
        assert!(zero < one, "listed out of shard order: {line}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_inconsistent_warning_maps_each_configuration_to_its_shard() {
        // Receipt order is scheduling order, not shard order. Listing two
        // configurations without their shard ids does not identify where
        // either conflicting copy lives.
        let dir = tempfile::TempDir::new().unwrap();
        store_with_an_index(dir.path(), 2).await;
        let set = open(dir.path(), 2);
        assert!(matches!(
            set.call(
                1,
                ShardReq::VindexDrop {
                    name: "lg".into(),
                    tenant: 0,
                    credit: DropCredit::Coordinator,
                    require_present: true,
                },
            )
            .await
            .expect("drop request"),
            ShardResp::Done
        ));
        assert!(matches!(
            set.call(
                1,
                ShardReq::VindexCreate {
                    name: "lg".into(),
                    dim: 16,
                    kind: skeg_vector::QuantKind::TurboQuant { bits: 2 },
                    disk: true,
                    persistence: Persistence::Durable,
                    l_search: 100,
                    generation: IndexGeneration::new(u128::MAX),
                    contract: None,
                },
            )
            .await
            .expect("create request"),
            ShardResp::Done
        ));
        drop(set);

        let (counts, guard) = crate::admission::capture::counting();
        let set = open(dir.path(), 2);
        let lines = counts.warn_lines();
        drop(guard);
        let line = lines
            .iter()
            .find(|line| line.contains("INDEX_INCONSISTENT"))
            .unwrap_or_else(|| panic!("{lines:?}"));
        assert!(line.contains("shard 0: dim 8"), "{line}");
        assert!(line.contains("shard 1: dim 16"), "{line}");
        drop(set);
    }

    #[test]
    fn a_legacy_warning_names_every_shard_that_holds_an_uncertified_copy() {
        // Uncertified copies need the same actionable location as copies
        // that differ: a count alone does not say which shard must be
        // recreated or inspected.
        let dir = tempfile::TempDir::new().unwrap();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(store_with_an_index(dir.path(), 2));
        make_it_legacy(dir.path(), 2);

        let (counts, guard) = crate::admission::capture::counting();
        let set = open_read_only(dir.path(), 2);
        let lines = counts.warn_lines();
        drop(guard);
        let line = lines
            .iter()
            .find(|line| line.contains("LEGACY_MULTI_SHARD_UNADOPTED"))
            .unwrap_or_else(|| panic!("{lines:?}"));
        assert!(line.contains("shard 0: dim 8"), "{line}");
        assert!(line.contains("shard 1: dim 8"), "{line}");
        drop(set);
    }

    #[test]
    fn opening_a_store_that_is_not_legacy_names_nothing() {
        for (shards, legacy) in [(1usize, true), (2, false)] {
            let dir = tempfile::TempDir::new().unwrap();
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(store_with_an_index(dir.path(), shards));
            if legacy {
                make_it_legacy(dir.path(), shards);
            }
            let (counts, guard) = crate::admission::capture::counting();
            let set = open_read_only(dir.path(), shards);
            let lines = counts.warn_lines();
            drop(guard);
            assert!(
                !lines.iter().any(|l| l.contains("LEGACY_MULTI_SHARD")),
                "shards {shards}, legacy {legacy}: {lines:?}"
            );
            drop(set);
        }
    }
}
