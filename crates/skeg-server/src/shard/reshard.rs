// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Moving rows between shards: the reshard of one vindex, the overlap that
//! reconciles owners after it, the IVF router that decides where a vector
//! goes and the training and dropping of its state.
//!
//! Methods of `ShardSet`, and the impl's heaviest caller into placement. Entered
//! from the vector and vindex planes through `reshard`, `overlap` and `router`,
//! and from the tenant plane and shutdown through the two `drop_router_state`
//! methods.

use std::future::Future;
use std::sync::Arc;

use super::job::Arbiter;
use super::{IndexGeneration, ShardError, ShardReq, ShardResp, ShardSet};
use crate::admission::AdmissionError;
use crate::failpoint::{PlacementFailpoint, WriteFailpoint};

/// A placement job: the index it was granted - its scoped name, as resolved
/// for the caller's tenant, and the incarnation it held then - and its one
/// decision between being cancelled and publishing.
pub(crate) struct PlacementJob {
    name: String,
    generation: IndexGeneration,
    dim: u32,
    arbiter: Arbiter,
}

/// Held by a job's caller: a caller that goes away cancels the job, which
/// still runs until it ends and only then gives its permit back.
struct CancelOnDrop(Arc<PlacementJob>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.arbiter.cancel();
    }
}

impl ShardSet {
    /// Remove a vindex's semantic-router sidecar and its in-RAM router, owner
    /// map and version allocator. Idempotent (absent sidecar is fine). A
    /// failed removal of a present sidecar is an error - a dropped index must
    /// not leave routing behind.
    ///
    /// Under the index's EXCLUSIVE placement authority: this is a placement
    /// change like any other, and a point op that had already decided against
    /// the map must not commit into the one being torn down.
    ///
    /// # Errors
    ///
    /// A present sidecar that cannot be removed.
    pub(super) async fn drop_router_state(&self, name: &str) -> Result<(), ShardError> {
        self.writable()?;
        let _placement = self.placement_exclusive(name).await;
        self.drop_router_state_locked(name)
    }

    /// [`drop_router_state`](Self::drop_router_state) WITHOUT taking the
    /// authority, for the one caller that cannot await it: `open`, where the
    /// `ShardSet` has not been handed to anybody yet and there is nothing to
    /// order against.
    pub(super) fn drop_router_state_locked(&self, name: &str) -> Result<(), ShardError> {
        let writable = self.writable()?;
        self.inner.routers.write().remove(name);
        self.inner.owners.write().remove(name);
        // The authority itself goes too, so a recreated name starts from a
        // fresh lock rather than inheriting this one's queue.
        self.inner.placement.lock().remove(name);
        // The allocator goes with them: a recreated name starts from nothing
        // on disk, and a counter left over from the old index would hand its
        // first row a version far above anything the new one holds. Harmless
        // in itself, but it is derived state describing data nobody has, which
        // is exactly what the owner map is dropped here for.
        self.inner.versions.write().remove(name);
        writable.remove_router_file(name)
    }

    /// Train (or re-train) the semantic router for `name`: sample every
    /// shard, run balanced k-means with one centroid per shard, bump the
    /// epoch, persist the sidecar, and serve the new router immediately.
    /// Returns the new epoch.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing, a shard is unavailable, or
    /// the sidecar cannot be written.
    pub async fn train_router(
        &self,
        name: &str,
        lambda: f32,
        iters: usize,
    ) -> Result<u64, ShardError> {
        self.run_placement(name, move |set, job| async move {
            set.train_in(&job, lambda, iters).await
        })
        .await
    }

    /// Run `body` as the store's placement job on `name`: refused while
    /// another one runs, in a task of its own that owns the permit and
    /// whatever the body takes, so a caller that goes away cancels the job
    /// and does not end it.
    async fn run_placement<T, F, Fut>(&self, name: &str, body: F) -> Result<T, ShardError>
    where
        F: FnOnce(Self, Arc<PlacementJob>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<T, ShardError>> + Send + 'static,
        T: Send + 'static,
    {
        self.writable()?;
        let permit = Arc::clone(&self.inner.placement_jobs)
            .try_acquire_owned()
            .map_err(|_| ShardError::Admission(AdmissionError::PlacementJobBusy))?;
        let row = self
            .vindex_info_scoped(name)
            .await?
            .ok_or_else(|| ShardError::NotFound {
                index: name.to_owned(),
            })?;
        let job = Arc::new(PlacementJob {
            name: name.to_owned(),
            generation: IndexGeneration::new(row.generation),
            dim: row.dim,
            arbiter: Arbiter::new(),
        });
        let _cancel = CancelOnDrop(Arc::clone(&job));
        let set = self.clone();
        // The caller's admission goes with the job to its last effect.
        let task = tokio::spawn(super::inheriting(async move {
            let _permit = permit;
            body(set, job).await
        }));
        match task.await {
            Ok(result) => result,
            Err(e) => Err(ShardError::Storage(format!(
                "placement job on '{name}' failed: {e}"
            ))),
        }
    }

    /// The job's publication point, under the catalogue lock DROP and CREATE
    /// take: its index still the incarnation it was granted, and the decision
    /// claimed - refused if a cancel won it. The guard returned keeps the
    /// index from being dropped until the commit is done.
    async fn claim_publication(
        &self,
        job: &PlacementJob,
    ) -> Result<tokio::sync::MutexGuard<'_, ()>, ShardError> {
        crate::gate_at!(PlacementFailpoint::PlacementBeforeArbitration, &job.name);
        crate::fp_at!(
            WriteFailpoint::PlacementJobError,
            &job.name,
            Err(ShardError::Storage(format!(
                "placement job on '{}' failed before publishing",
                job.name
            )))
        );
        let catalog = self.inner.catalog.lock().await;
        let current = self
            .vindex_info_held(&job.name, &catalog)
            .await?
            .map(|row| IndexGeneration::new(row.generation));
        if current != Some(job.generation) {
            return Err(ShardError::InvalidRequest(format!(
                "vindex '{}' was dropped or recreated while its placement job ran",
                job.name
            )));
        }
        if !job.arbiter.claim_publish() {
            return Err(ShardError::Storage(format!(
                "placement job on '{}' cancelled",
                job.name
            )));
        }
        crate::gate_at!(PlacementFailpoint::PlacementPublishWon, &job.name);
        Ok(catalog)
    }

    /// [`train_router`](Self::train_router)'s work, inside its job.
    async fn train_in(
        &self,
        job: &PlacementJob,
        lambda: f32,
        iters: usize,
    ) -> Result<u64, ShardError> {
        const SAMPLE_PER_SHARD: usize = 4096;
        let name = job.name.as_str();
        // The samples, the centroids and the training's assignments, charged
        // at their capacity before any of them is made; given back after the
        // job is done with them (declared first, dropped last).
        let k = self.inner.n;
        let rows = SAMPLE_PER_SHARD * self.inner.n;
        let floats = rows.saturating_add(k).saturating_mul(job.dim as usize);
        // `balanced_kmeans`'s own: an order and an assignment per sample, and
        // per centroid a sum, a size and a count.
        let scratch = rows
            .saturating_mul(2 * std::mem::size_of::<usize>())
            .saturating_add(k.saturating_mul(
                job.dim as usize * 4 + std::mem::size_of::<f32>() + std::mem::size_of::<usize>(),
            ));
        let _credit = self
            .inner
            .memory
            .try_reserve((floats.saturating_mul(4).saturating_add(scratch)) as u64)
            .map_err(|_| ShardError::Admission(AdmissionError::MaintenanceBusy))?;
        // At the capacity charged: grown by doubling it could pass it.
        let mut data: Vec<f32> = Vec::with_capacity(rows.saturating_mul(job.dim as usize));
        let mut dim: Option<u32> = None;
        for shard in 0..self.inner.n {
            let req = ShardReq::SampleVectors {
                name: name.to_owned(),
                count: SAMPLE_PER_SHARD,
            };
            match self.call(shard, req).await? {
                ShardResp::Sample(rows, d) => {
                    if let Some(prev) = dim
                        && prev != d
                    {
                        return Err(ShardError::Storage(format!(
                            "shard dim mismatch: {prev} vs {d}"
                        )));
                    }
                    dim = Some(d);
                    data.extend_from_slice(&rows);
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        let dim = dim.unwrap_or(0) as usize;
        let n = data.len().checked_div(dim).unwrap_or(0);
        if n < self.inner.n {
            return Err(ShardError::Storage(format!(
                "not enough live vectors to train a router: {n}"
            )));
        }
        // Off the runtime: a balanced k-means over every shard's sample is
        // seconds of CPU, and the runtime's workers serve everyone else.
        let key = name.to_owned();
        let centroids = tokio::task::spawn_blocking(move || {
            #[cfg(any(test, feature = "failpoints"))]
            crate::failpoint::record_training_thread(&key);
            crate::gate_blocking_at!(PlacementFailpoint::PlacementTraining, &key);
            // Typed here: without the failpoints feature the check is a bare
            // `Ok(())` and names no error type of its own.
            let armed: Result<(), ()> =
                crate::fp_check_at!(WriteFailpoint::PlacementTrainingPanic, &key, Err(()));
            armed.expect("placement training failpoint");
            skeg_vector::balanced_kmeans(
                &data,
                n,
                dim,
                k,
                lambda,
                iters,
                0x5eed_5eed,
                skeg_vector::Space::Cosine,
            )
        })
        .await
        .map_err(|e| ShardError::Storage(format!("router training for '{name}' failed: {e}")))?;
        // The incarnation this partition is trained for is the one the job
        // was granted, checked again at publication: a sidecar that does not
        // name one cannot be told from the sidecar of the index that held
        // this name before.
        let _catalog = self.claim_publication(job).await?;
        let writable = self.writable()?;
        let epoch = self.inner.routers.read().get(name).map_or(0, |r| r.epoch) + 1;
        let router = crate::router::Router {
            k,
            dim,
            epoch,
            generation: job.generation,
            centroids,
        };
        crate::fp_at!(
            WriteFailpoint::RouterSave,
            name,
            Err(ShardError::Storage(
                "router save failed: failpoint".to_owned()
            ))
        );
        writable
            .save_router(name, &router)
            .map_err(|e| ShardError::Storage(format!("router save failed: {e}")))?;
        let arc = Arc::new(router);
        self.inner.routers.write().insert(name.to_owned(), arc);
        Ok(epoch)
    }

    /// Physically re-partition `name` by its semantic router (training one
    /// first): every live vector whose owner is another shard moves there,
    /// vset-then-vdel so a crash duplicates and never loses (the search
    /// merge dedups by id). Batched and cursor-resumable per shard; a move
    /// whose id the owner map already places at its destination only deletes
    /// the stale source copy (a concurrent post-router write won).
    /// Returns the number of rows moved.
    ///
    /// # Errors
    ///
    /// Index missing, a shard unavailable, or a batch failing.
    pub async fn reshard(
        &self,
        name: &str,
        lambda: f32,
        iters: usize,
        tenant: u128,
    ) -> Result<u64, ShardError> {
        self.run_placement(name, move |set, job| async move {
            set.reshard_in(&job, lambda, iters, tenant).await
        })
        .await
    }

    /// [`reshard`](Self::reshard)'s work, inside its job: the training, then
    /// the moves. Once the router is published the moves follow it; a
    /// cancel after that does not undo them.
    async fn reshard_in(
        &self,
        job: &PlacementJob,
        lambda: f32,
        iters: usize,
        tenant: u128,
    ) -> Result<u64, ShardError> {
        let name = job.name.as_str();
        const BATCH: usize = 512;
        self.train_in(job, lambda, iters).await?;
        let router = self.router(name).expect("router just trained");
        crate::gate_at!(PlacementFailpoint::ReshardMovesPending, name);
        // From here every write routes semantically; the map records them.
        let mut moved = 0u64;
        for source in 0..self.inner.n {
            let mut after = None;
            loop {
                let req = ShardReq::CollectMoves {
                    name: name.to_owned(),
                    centroids: router.clone(),
                    own: source as u8,
                    after,
                    limit: BATCH,
                    tenant,
                };
                let (batch, cursor) = match self.call(source, req).await? {
                    ShardResp::Moves(b, c) => (b, c),
                    ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                    ShardResp::Refused(e) => return Err(e),
                    _ => return Err(ShardError::Unavailable),
                };
                for (id, vector, payload, owner, version) in batch {
                    // The version the source held when the batch was
                    // collected. It travels with the row and is what the
                    // destination stores, so a copy of this row written since
                    // then - by a user write that raced this move - stays the
                    // newer one everywhere.
                    self.observe_version(name, version);
                    // ONE ROW, under the same stripe a routed point op takes.
                    //
                    // Not the batch: a batch spans shard calls for other ids,
                    // and holding one id's stripe across them would serialise
                    // the whole reshard behind it. Per row is enough, because
                    // the thing being made atomic is exactly what a vset on
                    // this id also does - decide where the live copy is, and
                    // publish that decision.
                    //
                    // Under the index's SHARED authority as well, taken before
                    // the stripe: a move is a placement decision followed by a
                    // placement commit, exactly like a routed write, and the
                    // rebuild at the end of this run must not land between the
                    // two. Per row, not per run - the exclusive lock at the end
                    // is the only part of a reshard that stops other writers.
                    //
                    // The first row through here is also what builds the map if
                    // this uptime has not needed it yet, which is what makes it
                    // COMPLETE for the whole run: a `vindex_drop` racing this
                    // loop counts every logical row, not just the moved ones.
                    let placement = self.placement_shared(name).await?;
                    let epoch = *placement;
                    let _stripe = self.owner_stripe(name, id).lock().await;
                    // Re-read UNDER the stripe. Everything above was decided
                    // from a batch collected before this lock existed.
                    let current = self.owner_entry_at(&placement, name, id);
                    if current.is_some_and(|(_, _, live)| live > version) {
                        // A user write replaced this row while the batch was in
                        // flight, and was acknowledged. What this loop holds is the
                        // value that write REPLACED: writing it to the new owner and
                        // pointing the map at it would make an acknowledged write
                        // disappear. Its own cleanup removes the source copy.
                        continue;
                    }
                    // And ask the SOURCE whether the row is still the row that
                    // was read. The map cannot answer that: a successful
                    // `vdel` REMOVES the entry, so a deleted row looks exactly
                    // like a row that has never moved - which is most rows on
                    // a first reshard - and the guard above does not fire.
                    // Writing it to its new owner then republishes a delete
                    // the client was told had happened, and the destination
                    // has no tombstone to lose against because the tombstone
                    // is here.
                    //
                    // One extra round trip per moved row, under the stripe the
                    // delete also takes, so the answer cannot go stale between
                    // the question and the write.
                    let req = ShardReq::StillCurrent {
                        name: name.to_owned(),
                        id,
                        version,
                    };
                    match self.call(source, req).await? {
                        ShardResp::Existed(true) => {}
                        ShardResp::Existed(false) => continue,
                        ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                        ShardResp::Refused(e) => return Err(e),
                        _ => return Err(ShardError::Unavailable),
                    }
                    let already_there = current.is_some_and(|(p, _, _)| p == owner);
                    if !already_there {
                        crate::fp!(
                            crate::failpoint::WriteFailpoint::ReshardDestinationWrite,
                            Err(ShardError::Storage(
                                "failpoint: reshard destination write refused".to_owned()
                            ))
                        );
                        let req = ShardReq::Vset {
                            name: name.to_owned(),
                            id,
                            vector,
                            tenant,
                            limit: None,
                            // A relocation, not a client write growing the
                            // tenant's bytes: it moves the blob that already
                            // exists, and its source copy is reclaimed right
                            // below. Charging it here would let a tenant
                            // sitting at its disk limit get stuck mid-reshard.
                            disk_limit: None,
                            // A reshard move: the row arrives, it is not new.
                            effect: crate::quota::QuotaEffect::Move,
                            version: Some(version),
                            payload,
                        };
                        match self.call(usize::from(owner), req).await? {
                            ShardResp::Done => {}
                            ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                            ShardResp::Refused(e) => return Err(e),
                            _ => return Err(ShardError::Unavailable),
                        }
                    }
                    // Swallowing this Vdel's response would count the row moved
                    // while its stale source copy survives.
                    crate::fp!(
                        crate::failpoint::WriteFailpoint::ReshardSourceDelete,
                        Err(ShardError::Storage(
                            "failpoint: reshard source delete refused".to_owned()
                        ))
                    );
                    match self
                        .call(
                            source,
                            ShardReq::Vdel {
                                name: name.to_owned(),
                                id,
                                tenant,
                                // Same move, far side. Crediting here while the
                                // destination does not charge is what leaked
                                // the counter downward once per moved row.
                                effect: crate::quota::QuotaEffect::Move,
                                // The version this move read. A source copy
                                // that has been written again since carries a
                                // higher one, and the delete then does not
                                // apply - which is what stops a move removing
                                // a row it never actually copied.
                                version: Some(version),
                            },
                        )
                        .await?
                    {
                        ShardResp::Existed(_) => {}
                        ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                        ShardResp::Refused(e) => return Err(e),
                        _ => return Err(ShardError::Unavailable),
                    }
                    // The guard has been held since the read above, so the map
                    // this publishes into is the map that was read. The assert
                    // is what says so out loud - and what fails first if the
                    // guard is ever released in the middle of this body.
                    debug_assert_eq!(
                        epoch, *placement,
                        "a reshard row read one placement epoch and published into another"
                    );
                    self.publish_owner_at(&placement, name, id, (owner, None, version));
                    moved += 1;
                }
                match cursor {
                    Some(c) => after = Some(c),
                    None => break,
                }
            }
        }
        // The loop recorded only MOVED ids; rows already on their owner never
        // entered the map, and every consumer that trusts the map (overlap's
        // primary check, point ops after the hash fallback stops being
        // coincidentally right) needs the full picture.
        //
        // THIS index only. Rebuilding every routed vindex would take every
        // other tenant's placement authority to republish maps nothing here
        // touched, which is precisely the cross-tenant stall per-name authority
        // prevents.
        self.rebuild_owner_map(name).await?;
        Ok(moved)
    }

    /// Targeted 2-way overlap: every live row whose margin between its
    /// two nearest centroids is below `tau` gains a replica on the
    /// second-nearest shard, so a probe search finds boundary rows from
    /// either side. Idempotent (a re-run overwrites the same replicas);
    /// deletes and overwrites remove replicas through the owner map.
    /// Returns the number of rows replicated.
    ///
    /// No tenant disk quota: equivalent to
    /// [`overlap_with_disk_limit`](Self::overlap_with_disk_limit) with
    /// `disk_limit: None`. See [`vset`](Self::vset) for why this stays the
    /// plain name.
    ///
    /// # Errors
    ///
    /// Index or router missing, a shard unavailable, or a batch failing.
    pub async fn overlap(&self, name: &str, tau: f32, tenant: u128) -> Result<u64, ShardError> {
        self.overlap_with_disk_limit(name, tau, tenant, None).await
    }

    /// [`overlap`](Self::overlap), charging every boundary replica's payload
    /// blob against the tenant's `max_disk_bytes`.
    ///
    /// A replica is a SECOND physical copy of the row's blob, on a second
    /// shard, and it lives for as long as the row stays near the boundary -
    /// so unlike a reshard move (which deletes its source copy) it is real,
    /// permanent disk the quota has to see. It is also an OPTIMISATION: the
    /// row is found through its primary either way. Both facts together
    /// decide the behaviour - the replica is skipped, not refused, so a
    /// tenant at its ceiling gets a boundary that is merely under-replicated
    /// rather than a maintenance run that will not complete.
    ///
    /// # Errors
    ///
    /// Index or router missing, a shard unavailable, or a batch failing.
    pub async fn overlap_with_disk_limit(
        &self,
        name: &str,
        tau: f32,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<u64, ShardError> {
        self.run_placement(name, move |set, job| async move {
            set.overlap_in(&job, tau, tenant, disk_limit).await
        })
        .await
    }

    /// [`overlap_with_disk_limit`](Self::overlap_with_disk_limit)'s work,
    /// inside its job: publication is claimed before the first replica, for
    /// the router of the incarnation granted.
    async fn overlap_in(
        &self,
        job: &PlacementJob,
        tau: f32,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<u64, ShardError> {
        let name = job.name.as_str();
        const BATCH: usize = 512;
        let Some(router) = self.router(name) else {
            return Err(ShardError::Storage(format!(
                "vindex '{name}' has no semantic router; reshard first"
            )));
        };
        if router.generation != job.generation {
            return Err(ShardError::InvalidRequest(format!(
                "vindex '{name}' has a router of another incarnation; reshard first"
            )));
        }
        self.ensure_owner_map(name).await?;
        drop(self.claim_publication(job).await?);
        let mut replicated = 0u64;
        for source in 0..self.inner.n {
            let mut after = None;
            loop {
                let req = ShardReq::CollectBoundary {
                    name: name.to_owned(),
                    centroids: router.clone(),
                    after,
                    limit: BATCH,
                    tau,
                    tenant,
                };
                let (batch, cursor) = match self.call(source, req).await? {
                    ShardResp::Moves(b, c) => (b, c),
                    ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                    ShardResp::Refused(e) => return Err(e),
                    _ => return Err(ShardError::Unavailable),
                };
                for (id, vector, payload, second, version) in batch {
                    self.observe_version(name, version);
                    // Per row, same stripe, same reason as the reshard: the
                    // window this closes is one await wide and it is where a
                    // deleted row came back. The delete took both copies and
                    // the map entry while the replica was in flight, and the
                    // replica then landed on a shard nothing was left to clean
                    // up - reachable by search, invisible to the map.
                    //
                    // And under the index's SHARED authority, taken before the
                    // stripe for the same reason a reshard row does: read the
                    // primary, write the replica slot, one placement.
                    let placement = self.placement_shared(name).await?;
                    let _stripe = self.owner_stripe(name, id).lock().await;
                    let current = self.owner_entry_at(&placement, name, id);
                    // No entry means the row was deleted while the batch was
                    // in flight; a higher version means it was rewritten, and
                    // this copy is the value that write replaced. Only rows
                    // whose PRIMARY still lives here replicate from here (the
                    // same row seen via its replica must not re-replicate).
                    let Some((primary, _, live)) = current else {
                        continue;
                    };
                    if live > version
                        || usize::from(primary) != source
                        || usize::from(second) == source
                    {
                        continue;
                    }
                    let req = ShardReq::Vset {
                        name: name.to_owned(),
                        id,
                        vector,
                        tenant,
                        limit: None,
                        // NOT the reshard's reasoning. A move relocates bytes
                        // the tenant already paid for and gives the source
                        // copy back; a replica keeps both, indefinitely. So
                        // the tenant's own `max_disk_bytes` applies, and the
                        // refusal it can produce is handled below as a SKIP -
                        // the one shape that neither strands the maintenance
                        // run nor lets an internal write grow a tenant past
                        // its limit.
                        disk_limit,
                        // A boundary replica: a second physical copy of one
                        // logical row.
                        effect: crate::quota::QuotaEffect::Replica,
                        // Carried, not allocated: a replica is the SAME copy
                        // of the row, in a second place. Allocating here would
                        // make the replica outrank its own primary.
                        version: Some(version),
                        payload,
                    };
                    let outcome = match self.call(usize::from(second), req).await {
                        Ok(ShardResp::Done) => Ok(()),
                        Ok(ShardResp::Err(e)) => Err(ShardError::Storage(e)),
                        // The tenant has no room for a second copy of this
                        // row's blob. Not an error: a replica is an
                        // optimisation - the row is reachable through its
                        // primary either way - so the answer is "not this
                        // row", not "not this overlap". The refusal happens
                        // inside `VLog::set_scoped` before a byte is
                        // appended and before the vector commit, so there is
                        // nothing here to undo and nothing to take back out:
                        // no map entry, no second copy, no ghost.
                        //
                        // Deliberately NOT `continue`-on-any-refusal: a
                        // memory refusal or a vector-quota refusal means the
                        // shard could not do what it was asked, and reporting
                        // that as a quiet skip would hide it.
                        Ok(ShardResp::Refused(ShardError::Admission(
                            crate::admission::AdmissionError::DiskQuota { .. },
                        ))) => {
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::OverlapReplicasSkippedQuota,
                            );
                            continue;
                        }
                        Ok(ShardResp::Refused(e)) => Err(e),
                        Ok(_) => Err(ShardError::Unavailable),
                        Err(e) => Err(e),
                    };
                    // The failpoint sits AFTER the write, because that is the
                    // half worth testing: a replica that landed and was then
                    // reported as a failure. `fp_check!`, not `fp!`, for the
                    // same reason - this site has to undo something before it
                    // can leave, and `fp!` expands to a bare `return`.
                    let outcome = outcome.and_then(|()| {
                        crate::fp_check!(
                            crate::failpoint::WriteFailpoint::OverlapReplicaWrite,
                            Err(ShardError::Storage(
                                "failpoint: overlap replica write refused".to_owned()
                            ))
                        )
                    });
                    if let Err(e) = outcome {
                        // The write may have LANDED and still reported a
                        // failure: the destination stores the vector and then
                        // the payload blob, and a blob error comes back after
                        // the row is in; a lost reply looks the same. A
                        // replica the map does not name is a ghost - `vdel`
                        // finds a second copy by reading the replica slot, so
                        // nothing would ever go looking for this one, and the
                        // deleted row stays searchable.
                        //
                        // Take it back out. Best effort, and LOGGED rather
                        // than returned: the error worth reporting is the one
                        // that got us here, and an overlap replica is an
                        // optimisation a re-run recreates.
                        let undo = ShardReq::Vdel {
                            name: name.to_owned(),
                            id,
                            tenant,
                            // Taking back the replica this overlap wrote: it
                            // never had a slot, so removing it gives none.
                            effect: crate::quota::QuotaEffect::Replica,
                            version: Some(version),
                        };
                        match self.call(usize::from(second), undo).await {
                            Ok(ShardResp::Existed(_)) => {}
                            Ok(ShardResp::Err(err)) => tracing::error!(
                                index = name,
                                id,
                                shard = usize::from(second),
                                error = %err,
                                "an overlap replica was written and could not be taken \
                                 back: it is a copy the owner map does not name"
                            ),
                            Ok(_) | Err(_) => tracing::error!(
                                index = name,
                                id,
                                shard = usize::from(second),
                                "an overlap replica was written and could not be taken \
                                 back: shard unavailable"
                            ),
                        }
                        return Err(e);
                    }
                    // Still under the stripe: the replica has to be IN the map
                    // before a delete can look for it, or the delete finds
                    // nothing to remove and the copy outlives the row.
                    self.set_replica_at(&placement, name, id, second);
                    replicated += 1;
                }
                match cursor {
                    Some(c) => after = Some(c),
                    None => break,
                }
            }
        }
        Ok(replicated)
    }

    /// The loaded semantic router for `name`, if one has been trained.
    #[must_use]
    pub fn router(&self, name: &str) -> Option<Arc<crate::router::Router>> {
        self.inner.routers.read().get(name).cloned()
    }
}
