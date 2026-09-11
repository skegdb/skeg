//! What the shard set reports about itself: aggregate and per-shard stats,
//! the health of one vindex, the consistency check, the control-plane
//! handle, and the broadcast that fans a request to every shard.
//!
//! Split out of the `ShardSet` impl; these are the same methods on the same
//! type. Measured before the cut: the group receives nothing from the rest
//! of the impl except `broadcast`, which the vindex plane uses to reach
//! every shard, and `control_handle`, which the vector and vindex planes use
//! to read what is resident.

use tokio::sync::oneshot;

use super::{
    ControlHandle, FanOut, ShardError, ShardMsg, ShardReq, ShardResp, ShardSet,
    validate_vindex_name,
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
            let (tx, rx) = oneshot::channel();
            sender
                .send(ShardMsg {
                    req: make_req(),
                    reply: tx,
                })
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
        // Shards that could not answer. CHECK names them; this used to collapse
        // them into `Unavailable`, so the one command an operator runs to find
        // out what is wrong went dark on the shard that was wrong.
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
            match state {
                "PARTIAL" =>
                    "the index is missing on at least one shard: part of the corpus cannot be searched at all",
                "CRITICAL" =>
                    "run debt is a quarter of the live count or more: search scans run segments instead of walking them, and maintenance is behind",
                "DEGRADED" => "runs are accumulating: a merge is due",
                _ => "maintenance is keeping up",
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
