// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The vector data path on a shard set: `vset` and `vmset` with their disk
//! quota, `vget`, `vdel`, `vsearch` with its probe variant, and the graph
//! sample a benchmark uses to report placement.
//!
//! Methods of `ShardSet`. This group receives no calls from the rest of the impl:
//! it is the top of the call graph, orchestrating placement, tenant scoping and
//! the per-shard workers beneath it.

use bytes::Bytes;

use crate::payload::Filter;

use super::{
    FanOut, PayloadAnswer, ShardError, ShardMsg, ShardReq, ShardResp, ShardSearchStats, ShardSet,
    VMSET_INFLIGHT, probe_default, shard_for, vmset_inflight,
};

/// Dense vectors enter distance kernels, quantizers and graph routing. Their
/// values and f32 squared L2 norm must stay finite: otherwise cosine ordering
/// can become NaN even when each component is finite.
///
/// Every write and search runs this, under the index lock for a write, and
/// the exact check is a serial sum. So it first asks a question that vectorises
/// and whose yes settles it: with every component below `sqrt(MAX / 2n)` in
/// magnitude, no order of summing the squares can reach `MAX`. NaN and the
/// infinities fail that comparison, so anything it does not clear takes the
/// exact path and gets the exact answer.
pub(super) fn validate_finite_vector(vector: &[f32]) -> Result<(), ShardError> {
    #[allow(clippy::cast_precision_loss)]
    let bound = (f32::MAX / (2.0 * vector.len().max(1) as f32)).sqrt();
    if vector
        .iter()
        .fold(true, |small, x| small & (x.abs() <= bound))
    {
        return Ok(());
    }
    if let Some((component, value)) = vector.iter().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(ShardError::InvalidRequest(format!(
            "vector component {component} must be finite, got {value:?}"
        )));
    }
    let norm_squared = vector
        .iter()
        .fold(0.0f32, |sum, value| value.mul_add(*value, sum));
    if !norm_squared.is_finite() {
        return Err(ShardError::InvalidRequest(
            "vector squared L2 norm must be finite in f32".to_owned(),
        ));
    }
    Ok(())
}

impl ShardSet {
    /// Insert a vector under `id` into `name`. Routes by `id`.
    ///
    /// No tenant disk quota: equivalent to
    /// [`vset_with_disk_limit`](Self::vset_with_disk_limit) with
    /// `disk_limit: None`. Kept so every caller that has no `max_disk_bytes`
    /// to enforce - every internal relocation, every test, the native
    /// listener (which has no pluggable tenant backend to read one from) -
    /// is untouched by the disk quota threaded through the RESP3 entry point.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing, the dim mismatches, or the
    /// shard is unavailable.
    pub async fn vset(
        &self,
        name: &str,
        id: u64,
        vector: Vec<f32>,
        tenant: u128,
        limit: Option<u64>,
        payload: Option<Bytes>,
    ) -> Result<(), ShardError> {
        self.vset_with_disk_limit(name, id, vector, tenant, limit, None, payload)
            .await
    }

    /// [`vset`](Self::vset), charging the staged payload blob against the
    /// tenant's `max_disk_bytes` - the same limit and the same physical
    /// counter (live KV bytes plus live blob bytes) a KV `SET` already
    /// enforces. See `docs/adr-payload-transaction.md`, "Disk quota".
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing, the dim mismatches, the
    /// shard is unavailable, or the blob would push the tenant over
    /// `disk_limit`.
    pub async fn vset_with_disk_limit(
        &self,
        name: &str,
        id: u64,
        vector: Vec<f32>,
        tenant: u128,
        limit: Option<u64>,
        disk_limit: Option<u64>,
        payload: Option<Bytes>,
    ) -> Result<(), ShardError> {
        // Semantic placement when a router exists: the vector picks its owner
        // shard, and an overwrite whose old copy lives elsewhere has to remove
        // it.
        //
        // WRITE THE NEW COPY FIRST, then move the reader, then delete the old.
        //
        // Deleting first has nothing to gain. It would avoid a duplicate under
        // a same-id race, and that race is impossible: the stripe lock below
        // serialises the whole span for this id. What delete-first would cost
        // is durability - a VSET that failed for ANY reason (quota, WAL I/O, a
        // missing index, an unavailable shard) would return an error with the
        // previously acknowledged version already deleted. A refused write
        // that destroys the value it was overwriting is worse than either
        // outcome a client can plan for. Pinned deterministically in
        // tests/semantic_overwrite.rs.
        //
        // `reshard` writes then deletes too, for exactly this reason: a
        // duplicate is recoverable (the search path dedups, and the owner map
        // says which copy is live) and a hole is not.
        if let Some(router) = self.router(name) {
            // The admission. A caller that goes away before it is admitted
            // starts nothing; one admitted owns a write that runs to its end
            // on its own task - placement, stripe, the new owner's write, the
            // publication and the old copy's removal - whatever the caller
            // does meanwhile. The task keeps the shards' senders it was
            // admitted with: a shutdown refuses new calls at once and its
            // workers stop only once every admitted write has let them go.
            let pool = self.routed_pool()?;
            let n = self.inner.senders.lock().len();
            if n == 0 {
                return Err(ShardError::Unavailable);
            }
            return pool
                .submit(super::routed_write_bytes(n, name), || {
                    let (senders, index) =
                        super::routed_write_buffers(&self.inner.senders, n, name)?;
                    Ok(RoutedWrite {
                        set: self.clone(),
                        senders,
                        index,
                        router,
                        id,
                        vector,
                        tenant,
                        limit,
                        disk_limit,
                        payload,
                    })
                })
                .await?;
        }
        // The same row stripe the routed path takes, for a different reason.
        // Placement never moves here, so there is nothing to serialise about
        // WHERE the row lives - but a VSET is no longer one shard message: it
        // stages a blob, commits, then reclaims. The worker awaits between
        // those, and the shard runs its requests concurrently, so two writes
        // to one id would interleave their halves and leave the row described
        // by the other one's payload.
        let _stripe = self.owner_stripe(name, id).lock().await;
        let shard = shard_for(&id.to_le_bytes(), self.inner.n);
        let req = ShardReq::Vset {
            name: name.to_owned(),
            id,
            vector,
            tenant,
            limit,
            disk_limit,
            // Hash placement never moves a row, so the shard's own answer to
            // "did I hold this id already" is the whole truth here - which is
            // exactly what `Insert` defers to.
            effect: crate::quota::QuotaEffect::Insert,
            // And so is the shard's own version counter: an id maps to exactly
            // one shard, for ever, so nothing else can hold a copy of it.
            version: None,
            payload,
        };
        match self.call(shard, req).await? {
            ShardResp::Done => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// The routed write, from placement to the old copy's removal, through
    /// the shards' `senders` it was admitted with.
    #[allow(clippy::too_many_arguments)]
    async fn routed_vset(
        &self,
        senders: &[tokio::sync::mpsc::Sender<ShardMsg>],
        router: &crate::router::Router,
        name: &str,
        id: u64,
        vector: Vec<f32>,
        tenant: u128,
        limit: Option<u64>,
        disk_limit: Option<u64>,
        payload: Option<Bytes>,
    ) -> Result<(), ShardError> {
        // THE PLACEMENT AUTHORITY, taken FIRST and held to the map commit
        // below. Everything between is one decision: which shard owns this
        // row, and the record that says so. A rebuild publishing in the
        // middle of it would leave the record behind and the write
        // unreadable.
        //
        // Above the stripe, always: this is where the owner map gets built
        // if it is cold, and that needs the exclusive lock. Taking the
        // stripe first - which is what this did - means holding it across
        // a scan of every shard.
        // Through the kept senders: an admitted write's every round trip,
        // the cold map's build included, must outlast a shutdown's start.
        let placement = self.placement_shared_via(name, Some(senders)).await?;
        // Serialise the whole read-delete-set-record span against a
        // concurrent routed vset/vdel on the SAME id.
        let _stripe = self.owner_stripe(name, id).lock().await;
        // A wrong-length vector reaches the router BEFORE any shard worker
        // validates the dim; Router::assign would assert and, under
        // panic=abort, kill the whole process for every tenant. Reject it
        // as a clean error here.
        if vector.len() != router.dim {
            return Err(ShardError::InvalidRequest(format!(
                "vector has {} dims, index has {}",
                vector.len(),
                router.dim
            )));
        }
        validate_finite_vector(&vector)?;
        let owner = router.assign(&vector);
        let old = self.owner_entry_at(&placement, name, id);
        // Allocated UNDER THE STRIPE, and floored by the version the map
        // already records for this row: strictly greater than every copy
        // that exists, so the write cannot lose to one of them.
        let version = self.next_version(name, old.map_or(0, |(_, _, v)| v), id)?;
        let req = ShardReq::Vset {
            name: name.to_owned(),
            id,
            vector,
            tenant,
            limit,
            disk_limit,
            // An overwrite of a row the tenant already owns changes no
            // cardinality, wherever the old copy happened to live.
            effect: if old.is_some() {
                crate::quota::QuotaEffect::Overwrite
            } else {
                crate::quota::QuotaEffect::Insert
            },
            version: Some(version),
            payload,
        };
        match self.call_on(senders, owner, req).await? {
            // Nothing has been removed yet, so a refusal here leaves the
            // committed version exactly where it was.
            ShardResp::Err(e) => return Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => return Err(e),
            ShardResp::Done => {}
            _ => return Err(ShardError::Unavailable),
        }
        #[cfg(any(test, feature = "failpoints"))]
        crate::gate_at!(
            crate::failpoint::PlacementFailpoint::RoutedVsetBeforePublish,
            &format!("{name}#{id}")
        );
        // THE COMMIT POINT: reads route through this map, so the new copy
        // becomes the live one here, before the old one is touched.
        #[allow(clippy::cast_possible_truncation)] // n <= 255 shards
        self.publish_owner_at(&placement, name, id, (owner as u8, None, version));
        // The decision is committed; the authority is not needed for what
        // follows, and a cleanup round trip per old copy is not something
        // to make a rebuild wait behind.
        drop(placement);
        // Cleanup, after the fact. A failure here leaves a stale duplicate
        // on a shard the map no longer points at: search dedups it and the
        // next overwrite of this id removes it. Reporting an error would
        // tell the client a write failed that is committed and readable -
        // the same mistake as failing a DROP whose registry entry is
        // already published.
        //
        // Everything below is post-commit, so the failpoint returns the
        // SUCCESS the client is owed: it models the process dying here,
        // not the write failing.
        crate::fp!(
            crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete,
            Ok(())
        );
        if let Some((old_primary, old_replica, _)) = old {
            for s in std::iter::once(old_primary).chain(old_replica) {
                if usize::from(s) != owner {
                    match self
                        .call_on(
                            senders,
                            usize::from(s),
                            ShardReq::Vdel {
                                name: name.to_owned(),
                                id,
                                tenant,
                                // The row moved; it did not leave.
                                effect: crate::quota::QuotaEffect::Move,
                                // At the version of the copy that
                                // replaced it, so the tombstone stands
                                // against anything older that is still in
                                // flight towards this shard.
                                version: Some(version),
                            },
                        )
                        .await
                    {
                        Ok(ShardResp::Existed(_)) => {}
                        Ok(ShardResp::Err(e)) => {
                            tracing::error!(
                                index = name,
                                id,
                                shard = usize::from(s),
                                error = %e,
                                "overwrite committed on shard {owner} but the \
                                 old copy was not removed"
                            );
                        }
                        Ok(_) | Err(_) => {
                            tracing::error!(
                                index = name,
                                id,
                                shard = usize::from(s),
                                "overwrite committed on shard {owner} but the \
                                 old copy could not be removed: shard \
                                 unavailable"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Bulk insert: each item runs the normal [`vset`](Self::vset) path, but
    /// CONCURRENTLY, so the per-vector durable payload-blob writes accumulate in
    /// the group committer and flush in batches instead of one fsync-barrier per
    /// vector. This is the whole bulk-ingest win (100k: ~770s serial -> ~34s).
    ///
    /// One result PER ITEM, in REQUEST order, and every item is attempted.
    ///
    /// A bulk write of n items is n writes. Reporting one outcome for all of
    /// them can only say "some prefix worked", and the client cannot tell
    /// which prefix - so it either re-sends rows that are already durable or
    /// drops rows that are not. Nothing here is atomic across items and
    /// nothing pretends to be: quota, admission and the dimension check are
    /// already decided per item, and making the batch atomic across shards
    /// would take a two-phase commit for a command whose whole reason to
    /// exist is throughput.
    ///
    /// The failure that made this urgent is worse than a vague reply. The
    /// previous body awaited a `JoinSet` with `??`, and a `JoinSet` ABORTS its
    /// outstanding tasks when it is dropped - including a task that had
    /// already committed its write and had not yet published the row in the
    /// owner map. That row is durable, acknowledged by the engine, and
    /// unreachable: an acknowledged write lost because a SIBLING was
    /// malformed.
    ///
    /// No tenant disk quota: equivalent to
    /// [`vmset_with_disk_limit`](Self::vmset_with_disk_limit) with
    /// `disk_limit: None`. See [`vset`](Self::vset) for why this stays the
    /// name every existing caller keeps using untouched.
    pub async fn vmset(
        &self,
        name: &str,
        items: Vec<(u64, Vec<f32>, Option<Bytes>)>,
        tenant: u128,
        limit: Option<u64>,
    ) -> Vec<Result<(), ShardError>> {
        self.vmset_with_disk_limit(name, items, tenant, limit, None)
            .await
    }

    /// [`vmset`](Self::vmset), charging every item's staged payload blob
    /// against the tenant's `max_disk_bytes` - see
    /// [`vset_with_disk_limit`](Self::vset_with_disk_limit). Each item is
    /// admitted independently, so one item refused by the disk quota does not
    /// abort its siblings, matching every other per-item admission check
    /// here.
    pub async fn vmset_with_disk_limit(
        &self,
        name: &str,
        items: Vec<(u64, Vec<f32>, Option<Bytes>)>,
        tenant: u128,
        limit: Option<u64>,
        disk_limit: Option<u64>,
    ) -> Vec<Result<(), ShardError>> {
        let n = items.len();
        // Still concurrent, which is the whole point of the command: the
        // per-vector blob writes accumulate in the group committer and flush
        // in batches instead of one barrier per vector (100k: ~770s serial ->
        // ~34s). Only the ORDER is restored, by carrying the index with the
        // task rather than by waiting for each in turn.
        //
        // But bounded at [`VMSET_INFLIGHT`], which it was not: a maximum batch
        // is 4096 items, so one connection opened 4096 tasks and the default
        // connection limit made that four million. That memory is per REQUEST
        // and the ingress budget does not charge it - the budget covers the
        // socket buffers, not the tree a request expands into - so the only
        // ceiling it had was MAX_VMSET_ITEMS.
        //
        // Still spawned tasks rather than a buffered stream. A panic inside a
        // task is that task's; a panic inside a stream's future unwinds into
        // this call and takes every sibling with it, which is exactly the
        // property Task 2 added the per-item answers for.
        let mut set = tokio::task::JoinSet::new();
        let mut pending = items.into_iter().enumerate();
        let mut out: Vec<Option<Result<(), ShardError>>> = (0..n).map(|_| None).collect();
        let mut spawn_next = |set: &mut tokio::task::JoinSet<_>| {
            let Some((i, (id, vector, payload))) = pending.next() else {
                return false;
            };
            let this = self.clone();
            let name = name.to_owned();
            set.spawn(super::inheriting(async move {
                let _inflight = vmset_inflight::Guard::enter();
                (
                    i,
                    this.vset_with_disk_limit(
                        &name, id, vector, tenant, limit, disk_limit, payload,
                    )
                    .await,
                )
            }));
            true
        };
        for _ in 0..VMSET_INFLIGHT {
            if !spawn_next(&mut set) {
                break;
            }
        }
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((i, r)) => out[i] = Some(r),
                // A task that panicked names no item, so nothing can be said
                // about a specific one. The `None`s below become
                // `Unavailable`, which is the honest answer for an item whose
                // outcome nobody observed - and its siblings, which are their
                // own tasks, are untouched.
                Err(e) => tracing::error!(index = name, error = %e, "a VMSET item task failed"),
            }
            // One out, one in: the window stays full until the batch runs out,
            // so the bound costs a scheduling round trip per item and not a
            // barrier per window.
            spawn_next(&mut set);
        }
        out.into_iter()
            .map(|r| r.unwrap_or(Err(ShardError::Unavailable)))
            .collect()
    }

    /// Fetch the stored f32 vector for `id` in `name`. Routes by `id`.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing or the shard is unavailable.
    pub async fn vget(&self, name: &str, id: u64) -> Result<Option<Vec<f32>>, ShardError> {
        // Held across the call, not just across the lookup: a read that routes
        // by one map and is answered after another has replaced it is how a
        // point read and a search stopped agreeing.
        let placement = self.placement_shared(name).await?;
        let shard = self.point_shard_at(&placement, name, id);
        let req = ShardReq::Vget {
            name: name.to_owned(),
            id,
        };
        match self.call(shard, req).await? {
            ShardResp::Vector(v) => Ok(v),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// `id`'s row in `name` from one observation: vector, payload, version
    /// and the index's generation (`SKEG.VGET ... WITHPAYLOAD`). Routes by
    /// `id`, holding the placement across the call as [`vget`](Self::vget)
    /// does, so no relocation can move the row while it is read.
    ///
    /// # Errors
    ///
    /// As [`vget`](Self::vget); `Busy` when the row kept changing under the
    /// read.
    pub(crate) async fn vget_with_payload(
        &self,
        name: &str,
        id: u64,
    ) -> Result<super::conversion::RowRead, ShardError> {
        let placement = self.placement_shared(name).await?;
        let shard = self.point_shard_at(&placement, name, id);
        let req = ShardReq::VgetWithPayload {
            name: name.to_owned(),
            id,
        };
        match self.call(shard, req).await? {
            ShardResp::RowRead(Some(r)) => Ok(*r),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Sample the base graph of one shard of `name` for visual exploration.
    ///
    /// # Errors
    ///
    /// Index missing, flat backend, shard out of range or unavailable.
    pub async fn graph_sample(
        &self,
        name: &str,
        shard: usize,
        count: usize,
    ) -> Result<(Vec<(u64, u32)>, Vec<(u64, u64)>), ShardError> {
        if shard >= self.inner.n {
            return Err(ShardError::Storage(format!(
                "shard {shard} out of range (0..{})",
                self.inner.n
            )));
        }
        let req = ShardReq::GraphSample {
            name: name.to_owned(),
            count,
        };
        match self.call(shard, req).await? {
            ShardResp::Graph(n, e) => Ok((n, e)),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    pub async fn vdel(&self, name: &str, id: u64, tenant: u128) -> Result<bool, ShardError> {
        // ONE placement authority for the whole delete. The owner map is
        // consulted FOUR times - shard, version, replica slot, and the
        // removal. As independent acquisitions with shard round trips between
        // them, a rebuild publishing in any of those gaps would make the
        // delete address a shard the row had already left: `Existed(false)` to
        // the client, the entry never removed, and the row still live and
        // searchable.
        let placement = self.placement_shared(name).await?;
        // Serialise against a concurrent vset on the same id. Taken whether or
        // not the index is routed: the delete is now a commit followed by a
        // blob reclamation with an await between them, so it has the same
        // interleaving to lose as the write does.
        let _guard = self.owner_stripe(name, id).lock().await;
        let shard = self.point_shard_at(&placement, name, id);
        // A user delete allocates a version ONLY when the owner map already
        // authoritatively names this row: the same rule a routed write
        // follows, and it is what lets the tombstone beat every copy that
        // exists, including one a concurrent relocation is still carrying.
        //
        // An id absent from the map is NOT necessarily unknown - it is also
        // the normal state of a row a routed index has not migrated here
        // yet, which `point_shard` sends to the same hash-placed shard an
        // unrouted write would use. So when the map has nothing, no version
        // is pre-allocated here: the shard `point_shard` names is the only
        // authority on whether it holds this id at all, and it decides that
        // under its own write lock, exactly like an unrouted `vset`
        // (`version: None`, `shard.rs:7172`). An id neither this shard nor
        // any owner map has ever seen then costs nothing - no version, no
        // WAL record, no tombstone.
        let known = self.owner_entry_at(&placement, name, id).map(|(_, _, v)| v);
        let version = known
            .map(|known| self.next_version(name, known, id))
            .transpose()?;
        let req = ShardReq::Vdel {
            name: name.to_owned(),
            id,
            tenant,
            // The row really is leaving the tenant: this is the one delete
            // that credits the quota.
            effect: crate::quota::QuotaEffect::Delete,
            version,
        };
        let existed = match self.call(shard, req).await? {
            ShardResp::Existed(b) => b,
            ShardResp::Err(e) => return Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => return Err(e),
            _ => return Err(ShardError::Unavailable),
        };
        // A replicated id dies everywhere: the replica must not survive as a
        // ghost the search could resurrect. A replica slot only exists in the
        // owner map, so this is reachable only when `known` (and therefore
        // `version`) was `Some`.
        let replica = self
            .owner_entry_at(&placement, name, id)
            .and_then(|(_, r, _)| r);
        if let Some(rep) = replica {
            let version =
                version.expect("a replica entry only exists on a row the owner map named");
            // A failed replica delete must not report success and drop the map
            // entry: that would leave a resurrectable ghost.
            match self
                .call(
                    usize::from(rep),
                    ShardReq::Vdel {
                        name: name.to_owned(),
                        id,
                        tenant,
                        // The primary's delete above already credited this row.
                        // Crediting again would drop the counter by two for one
                        // logical row.
                        effect: crate::quota::QuotaEffect::Replica,
                        // The same delete, in a second place: one version.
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
        }
        if existed {
            self.forget_owner_at(&placement, name, id);
        }
        Ok(existed)
    }

    /// Search `name` for the `k` nearest vectors to `query`.
    ///
    /// Scatters to every shard, then merges each fragment's local top-k into a
    /// global top-k ranked by cosine.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing on every shard, the dim
    /// mismatches, or a shard is unavailable.
    pub async fn vsearch(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
    ) -> Result<PayloadAnswer, ShardError> {
        self.vsearch_with_probe(
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            probe_default(),
        )
        .await
    }

    /// [`vsearch`](Self::vsearch) answered with the credit of its payloads:
    /// the governor's reservation for every blob the hits hold, given back
    /// as the answer is dropped or handed on.
    ///
    /// # Errors
    ///
    /// As [`vsearch`](Self::vsearch); a payload the credit cannot cover
    /// refuses the whole search.
    #[allow(clippy::too_many_arguments)]
    pub async fn vsearch_held(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
    ) -> Result<PayloadAnswer, ShardError> {
        self.vsearch_explained_held(
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            probe_default(),
            false,
        )
        .await
        .map(|(answer, _)| answer)
    }

    /// [`vsearch`](Self::vsearch) with an explicit probe width. With a
    /// semantic router and `probe > 0`, an UNFILTERED search asks only the
    /// `probe` shards whose centroids are nearest the query. A filtered
    /// search always fans out to every shard: the filter's matches are
    /// orthogonal to semantics and can live anywhere. `probe = 0` (or no
    /// router) keeps the full fan-out, and is the default.
    ///
    /// EXPERIMENTAL, and the default says so. A partial fan-out was measured on
    /// the real corpus in 2026-08 and did not pass its bars: probe 2 without overlap
    /// recalled 0,9235 on the hard set and 0,956 on the probe set, against bars
    /// of 0,955 and 0,98; adding 24% overlap gave 0,927/0,972 and probe 3 gave
    /// 0,9445/0,981. The analytical model's 0,9965 figure is a CEILING, which
    /// assumes perfect local recall and holds only with two-way overlap - not a
    /// measurement of this path. This path is on hold, not finished, and
    /// reopening it needs the original corpus, queries and ground truth, not a
    /// fresh number from whatever data is at hand.
    #[allow(clippy::too_many_arguments)] // vsearch's params plus the probe
    pub async fn vsearch_with_probe(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
        probe: usize,
    ) -> Result<PayloadAnswer, ShardError> {
        self.vsearch_explained(
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            probe,
            false,
        )
        .await
        .map(|(answer, _)| answer)
    }

    /// [`vsearch`](Self::vsearch) with the probes back: the hits and one
    /// [`SearchExplain`] for the whole search.
    ///
    /// # Errors
    ///
    /// As [`vsearch`](Self::vsearch).
    pub async fn vsearch_explain(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
    ) -> Result<(PayloadAnswer, SearchExplain), ShardError> {
        self.vsearch_explained(
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            probe_default(),
            true,
        )
        .await
    }

    /// [`vsearch_with_probe`](Self::vsearch_with_probe) that also returns
    /// what the search did: when `explain` is set, one [`ShardSearchStats`]
    /// per shard that answered, in the order they were asked, plus the
    /// merge's own time; without it, no shard stats. The same scatter, the
    /// same deadline, the same merge; nothing about the search changes with
    /// `explain`, only whether the probes come back.
    ///
    /// # Errors
    ///
    /// As [`vsearch`](Self::vsearch).
    #[allow(clippy::too_many_arguments)] // vsearch's params plus the probe and the flag
    pub async fn vsearch_explained(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
        probe: usize,
        explain: bool,
    ) -> Result<(PayloadAnswer, SearchExplain), ShardError> {
        self.vsearch_explained_held(
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            probe,
            explain,
        )
        .await
    }

    /// [`vsearch_explain`](Self::vsearch_explain) answered with the credit
    /// of its containers, as [`vsearch_held`](Self::vsearch_held) is.
    ///
    /// # Errors
    ///
    /// As [`vsearch_held`](Self::vsearch_held).
    #[allow(clippy::too_many_arguments)]
    pub async fn vsearch_explain_held(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
    ) -> Result<(PayloadAnswer, SearchExplain), ShardError> {
        self.vsearch_explained_held(
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            probe_default(),
            true,
        )
        .await
    }

    /// [`vsearch_explained`](Self::vsearch_explained) with the answer's
    /// container credit.
    #[allow(clippy::too_many_arguments)]
    async fn vsearch_explained_held(
        &self,
        name: &str,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<Filter>,
        probe: usize,
        explain: bool,
    ) -> Result<(PayloadAnswer, SearchExplain), ShardError> {
        let mut trace = crate::diag_timing::SearchTrace::start(name);
        let mut out = self
            .vsearch_traced(
                name,
                &query,
                k,
                l_search,
                tenant,
                want_payload,
                filter.as_ref(),
                probe,
                explain,
                &mut trace,
            )
            .await;
        if let Some(_catalog) = self.wait_if_partial(name, &out).await {
            out = self
                .vsearch_traced(
                    name,
                    &query,
                    k,
                    l_search,
                    tenant,
                    want_payload,
                    filter.as_ref(),
                    probe,
                    explain,
                    &mut trace,
                )
                .await;
        }
        trace.finish(out.is_ok());
        out
    }

    /// Whether `name` is scored by cosine, as shard 0 holds it: read from RAM,
    /// under the deadline of the search that began at `started`. A shard that
    /// cannot say answers no, and the full fan-out reports why.
    async fn scored_by_angle(
        &self,
        name: &str,
        started: std::time::Instant,
    ) -> Result<bool, ShardError> {
        let allowed = self.vsearch_deadline();
        let req = ShardReq::VindexIdentity {
            name: name.to_owned(),
        };
        let deadline = tokio::time::Instant::from_std(started + allowed);
        let Ok(reply) = tokio::time::timeout_at(deadline, self.call(0, req)).await else {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::VsearchDeadlineExpired);
            return Err(ShardError::Storage(format!(
                "shard 0 did not name the metric of {name} within {allowed:?}"
            )));
        };
        Ok(match reply? {
            ShardResp::VindexIdentity(super::IdentityAnswer::Present(identity)) => identity
                .contract
                .is_none_or(|c| c.space == skeg_vector::Space::Cosine),
            _ => false,
        })
    }

    #[allow(clippy::too_many_arguments)] // vsearch_explained's, plus the trace
    async fn vsearch_traced(
        &self,
        name: &str,
        query: &[f32],
        k: usize,
        l_search: u32,
        tenant: u128,
        want_payload: bool,
        filter: Option<&Filter>,
        probe: usize,
        explain: bool,
        trace: &mut crate::diag_timing::SearchTrace,
    ) -> Result<(PayloadAnswer, SearchExplain), ShardError> {
        // Armed only by a test. Saturating the real pool from a socket test
        // means racing its semaphore against the search that is supposed to
        // find it full, which is not a thing a deterministic test can do.
        if crate::fp_admission!(
            crate::failpoint::AdmissionFailpoint::VsearchQueueFullAtSearch,
            name
        ) {
            return Err(ShardError::Busy);
        }
        let _permit = self
            .inner
            .vsearch_admission
            .as_ref()
            .map(|admission| {
                admission
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| ShardError::Busy)
            })
            .transpose()?;
        // The client waits for the scatter, every reply, and the merge: that
        // whole span is the search, and it is what the histogram must observe.
        let started = std::time::Instant::now();
        // A narrowed search trusts the router, which ranks shards by angle.
        // That says nothing about the inner product, where a longer row at a
        // wider angle can win, so such an index is asked on every shard.
        let router = match (filter, self.router(name)) {
            (None, Some(router))
                if probe > 0
                    && probe < self.inner.n
                    && self.scored_by_angle(name, started).await? =>
            {
                Some(router)
            }
            _ => None,
        };
        let targets: Vec<usize> = match (probe, router) {
            (p, Some(router)) => {
                let cn = |v: &[f32]| {
                    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                    v.iter().map(|x| x / n).collect::<Vec<f32>>()
                };
                let qn = cn(query);
                let mut sims: Vec<(f32, usize)> = (0..router.k)
                    .map(|j| {
                        let c = &router.centroids[j * router.dim..(j + 1) * router.dim];
                        let s: f32 = qn.iter().zip(c).map(|(a, b)| a * b).sum();
                        (s, j)
                    })
                    .collect();
                sims.sort_by(|a, b| b.0.total_cmp(&a.0));
                sims.into_iter().take(p).map(|(_, j)| j).collect()
            }
            _ => (0..self.inner.n).collect(),
        };
        // One deadline for the whole search - the sends AND the replies. The
        // send is not free: a shard's mailbox holds SHARD_INBOX_CAPACITY
        // requests and its worker admits MAX_INFLIGHT_PER_SHARD, and when
        // both are full `send().await` parks the caller until the worker
        // drains. A worker that never drains therefore holds the search here,
        // before any reply is awaited - measured: with the worker waiting and
        // the mailbox saturated, hundreds of searches sat inside send long
        // after a reply-only deadline had passed. The pool permit above is
        // RAII, so every early return in this function gives it back.
        //
        // The duration is read once and carried: the error names the bound
        // this search actually ran under, not whatever a later
        // set_vsearch_deadline may have stored.
        let allowed = self.vsearch_deadline();
        let deadline = tokio::time::Instant::from_std(started + allowed);
        let expired = |shard: usize, at: &str| {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::VsearchDeadlineExpired);
            ShardError::Storage(format!(
                "shard {shard} did not {at} the search within {allowed:?}"
            ))
        };
        // A routed index's copies answer by the owner map, so a search on a
        // cold one builds it first, on this search's permit and deadline.
        let routed = self.router(name).is_some();
        if routed {
            if let Ok(built) = tokio::time::timeout_at(deadline, self.ensure_owner_map(name)).await
            {
                built?
            } else {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::VsearchDeadlineExpired);
                return Err(ShardError::Storage(format!(
                    "the owner map of {name} was not built within {allowed:?}"
                )));
            }
        }
        let mut pending = Vec::with_capacity(targets.len());
        for &shard in &targets {
            let sender = self.sender(shard)?;
            let req = ShardReq::Vsearch {
                name: name.to_owned(),
                query: query.to_vec(),
                k,
                l_search,
                tenant,
                want_payload,
                filter: filter.cloned(),
                explain,
                #[allow(clippy::cast_possible_truncation)] // n <= 255 shards
                authority: routed.then(|| super::Authority {
                    owners: self.inner.owners.clone(),
                    shard: shard as u8,
                }),
                #[cfg(feature = "diag-timing")]
                diag: trace.tag(shard),
            };
            trace.sending(shard);
            let req = self.admit(req)?;
            let (tx, rx) = self.reply_channel(&req)?;
            match tokio::time::timeout_at(deadline, sender.send(ShardMsg::new(req, tx))).await {
                Ok(Ok(())) => trace.accepted(shard),
                Ok(Err(_)) => {
                    trace.ended(shard, "closed");
                    return Err(ShardError::Unavailable);
                }
                Err(_) => {
                    trace.ended(shard, "expired");
                    return Err(expired(shard, "accept"));
                }
            }
            pending.push((shard, rx));
        }
        // Hits carry the shard that produced them, so the dedup below can
        // prefer the COMMITTED copy rather than the best-scoring one.
        // (id, cosine, payload, answering shard, version)
        // Each shard's hits as they come, and the credit of the containers
        // they came in, in one owner: whatever ends this search - a shard's
        // refusal, the deadline, the caller going away - frees the hits
        // first and their credit after. Merged once every shard has answered.
        let mut fragments: super::Credited<Vec<(usize, Vec<super::VsearchHit>)>> =
            super::Credited {
                value: Vec::with_capacity(pending.len()),
                credit: None,
            };
        let mut per_shard: Vec<(usize, ShardSearchStats)> = Vec::new();
        let mut fan_out = FanOut::new(name);
        // Same deadline on the replies. Fail closed on expiry, for the reason
        // written below the loop: a top-k missing one shard is a wrong answer
        // that cannot be recognised as one.
        for (shard, rx) in pending {
            let reply = match tokio::time::timeout_at(deadline, rx).await {
                Ok(Ok(reply)) => {
                    trace.ended(shard, "reply");
                    reply
                }
                Ok(Err(_)) => {
                    trace.ended(shard, "closed");
                    return Err(ShardError::Unavailable);
                }
                Err(_) => {
                    trace.ended(shard, "expired");
                    return Err(expired(shard, "answer"));
                }
            };
            match reply {
                ShardResp::Vsearch(hits, stats, identity, held) => {
                    fan_out.served_as(identity);
                    fragments.value.push((shard, hits));
                    if let Some(held) = held {
                        absorb(&mut fragments.credit, held);
                    }
                    if let Some(stats) = stats {
                        per_shard.push((shard, stats));
                    }
                }
                ShardResp::VsearchRefused(e, identity) => fan_out.refused_as(e, identity),
                // Added up after every shard has answered, whatever order
                // they answer in: see `FanOut::verdict`.
                ShardResp::Err(e) => fan_out.failed(ShardError::Storage(e)),
                ShardResp::Refused(e) => fan_out.failed(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        // FAIL-CLOSED: any shard failing fails the search.
        //
        // Surfacing an error only when the merged set comes back EMPTY would
        // let a shard fail while others return hits, producing a shorter
        // top-k that looks exactly like a complete one. The client cannot
        // tell the difference - not from the shape of the answer, not from
        // the scores, not from the count, since k is a maximum and a genuine
        // query can legitimately return fewer. An incomplete top-k is not a
        // slightly worse answer; it is a wrong answer that cannot be
        // recognised as one, and it silently corrupts anything built on top:
        // a RAG context missing its best passage, a dedup that misses the
        // duplicate, a recommendation that omits the obvious.
        //
        // Consistency over availability, deliberately. A best-effort mode is
        // a reasonable thing to want, but it has to be an explicit contract
        // that says so in the response - at minimum a partial flag and which
        // shards failed - not a silent default.
        // A routed search asked a subset of the shards. The contract ("a
        // partial index is neither served nor reported as missing", and a
        // fault on any shard wins) needs to know, for the shards it did NOT
        // search, that they hold the same index the searched shards
        // answered from. Every searched shard's answer carries the identity
        // of the copy that produced its hits; the unsearched shards are
        // asked for theirs, from RAM, in parallel, under the search's
        // deadline; the verdict compares them all. What this does not
        // certify, by decision: the state of the unsearched copies' files.
        let mut probe = ProbeCost::default();
        if targets.len() < self.inner.n {
            // A test parks the coordinator here, between the answers and
            // the probes, to change the index underneath: the answers
            // carry the incarnation they came from, and the probes must
            // not certify them as another.
            crate::search_gate_at!(
                crate::failpoint::SearchFailpoint::CoordinatorHoldsBeforeProbe,
                name
            );
            let t_probe = std::time::Instant::now();
            let unsearched: Vec<usize> = (0..self.inner.n)
                .filter(|shard| !targets.contains(shard))
                .collect();
            let mut pending = Vec::with_capacity(unsearched.len());
            for &shard in &unsearched {
                let sender = self.sender(shard)?;
                let req = self.admit(ShardReq::VindexIdentity {
                    name: name.to_owned(),
                })?;
                let (tx, rx) = self.reply_channel(&req)?;
                match tokio::time::timeout_at(deadline, sender.send(ShardMsg::new(req, tx))).await {
                    Ok(sent) => sent.map_err(|_| ShardError::Unavailable)?,
                    Err(_) => return Err(expired(shard, "accept the identity probe of")),
                }
                pending.push((shard, rx));
            }
            for (shard, rx) in pending {
                let reply = match tokio::time::timeout_at(deadline, rx).await {
                    Ok(reply) => reply.map_err(|_| ShardError::Unavailable)?,
                    Err(_) => return Err(expired(shard, "answer the identity probe of")),
                };
                match reply {
                    ShardResp::VindexIdentity(super::IdentityAnswer::Present(identity)) => {
                        fan_out.serviceable(identity);
                    }
                    ShardResp::VindexIdentity(super::IdentityAnswer::Absent) => {
                        fan_out.failed(ShardError::NotFound {
                            index: name.to_owned(),
                        });
                    }
                    ShardResp::Err(e) => fan_out.failed(ShardError::Storage(e)),
                    ShardResp::Refused(e) => fan_out.failed(e),
                    _ => return Err(ShardError::Unavailable),
                }
            }
            probe = ProbeCost {
                shards: unsearched.len(),
                ns: t_probe.elapsed().as_nanos() as u64,
            };
        }
        fan_out.verdict_index_op()?;
        let t_merge = std::time::Instant::now();
        trace.merging();
        let total: usize = fragments.value.iter().map(|(_, hits)| hits.len()).sum();
        if want_payload {
            // The merge's containers, before any of them exists: the merged
            // hits, the set the dedup keeps, the owner map's answer and the
            // answer itself.
            let containers = (total as u64)
                .checked_mul(MERGE_HIT_OVERHEAD)
                .and_then(|m| {
                    m.checked_add(
                        k.min(total) as u64
                            * std::mem::size_of::<(u64, f32, Option<Bytes>)>() as u64,
                    )
                })
                .ok_or(ShardError::Admission(
                    crate::admission::AdmissionError::MemoryAtRead(
                        crate::memory::MemoryRejected::ArithmeticOverflow {
                            requested: u64::MAX,
                        },
                    ),
                ))?;
            let held = self.inner.memory.try_reserve(containers).map_err(|e| {
                ShardError::Admission(crate::admission::AdmissionError::MemoryAtRead(e))
            })?;
            absorb(&mut fragments.credit, held);
        }
        // The credit passes to the merged hits with nothing fallible left
        // between them and the answer.
        let mut held = super::Credited {
            value: Vec::with_capacity(total),
            credit: fragments.credit.take(),
        };
        let merged: &mut Vec<(u64, f32, Option<Bytes>, usize, u64)> = &mut held.value;
        for (shard, hits) in fragments.value.drain(..) {
            merged.extend(hits.into_iter().map(|(id, s, p, v)| (id, s, p, shard, v)));
        }
        // THE AUTHORITY OBSERVATION POINT: the map as the merge reads it,
        // without the placement authority - a search takes no part in
        // placement, and a publication after this read is a later write the
        // answer does not claim to include. The read guard is held for the
        // cut alone, never across an await.
        authorise_merged(merged, self.inner.owners.read().get(name), routed);
        // What is left of a routed index is the row's one copy, possibly in
        // two places at the same version. An index placed by hash holds one
        // copy of a row; newest first all the same, then by score.
        merged.sort_unstable_by(|a, b| b.4.cmp(&a.4).then_with(|| b.1.total_cmp(&a.1)));
        let mut seen = ahash::AHashSet::new();
        merged.retain(|&(id, _, _, _, _)| seen.insert(id));
        // Scores decide the ranking, so restore that order once one hit per
        // id survives: the pass above only chose WHICH copy of an id to keep.
        // Equal scores go by id, so an answer does not depend on which shard
        // replied first.
        merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        merged.truncate(k);
        let merged: Vec<(u64, f32, Option<Bytes>)> = std::mem::take(&mut held.value)
            .into_iter()
            .map(|(id, s, p, _, _)| (id, s, p))
            .collect();
        let merge_ns = t_merge.elapsed().as_nanos() as u64;
        trace.merged();
        // Shard 0 by convention: a scattered op belongs to no single shard.
        skeg_telemetry::record_op(skeg_telemetry::Op::VSearch, 0, started.elapsed());
        let explained = SearchExplain {
            shards: per_shard,
            merge_ns,
            wall_ns: started.elapsed().as_nanos() as u64,
            probe,
        };
        Ok((
            PayloadAnswer {
                hits: merged,
                overhead: held.credit.take(),
            },
            explained,
        ))
    }
}

/// A routed write as its task runs it: the shards' senders it was admitted
/// with and the index's name, made on its credit, and its request.
pub(super) struct RoutedWrite {
    set: ShardSet,
    senders: Vec<tokio::sync::mpsc::Sender<ShardMsg>>,
    index: String,
    router: std::sync::Arc<crate::router::Router>,
    id: u64,
    vector: Vec<f32>,
    tenant: u128,
    limit: Option<u64>,
    disk_limit: Option<u64>,
    payload: Option<Bytes>,
}

impl super::routed_pool::Work for RoutedWrite {
    type Out = Result<(), ShardError>;
    const CELL_FUTURE: usize = 4096;
    fn run(self) -> impl std::future::Future<Output = Self::Out> + Send {
        async move {
            let Self {
                set,
                senders,
                index,
                router,
                id,
                vector,
                tenant,
                limit,
                disk_limit,
                payload,
            } = self;
            set.routed_vset(
                &senders, &router, &index, id, vector, tenant, limit, disk_limit, payload,
            )
            .await
        }
    }
}

/// What the merge of a payload search allocates per hit merged: its entry and
/// its place in the dedup's set, with room to spare.
const MERGE_HIT_OVERHEAD: u64 =
    std::mem::size_of::<(u64, f32, Option<Bytes>, usize, u64)>() as u64 + 32 + 32;

/// `held` added to the search's container credit. The shards' workers are
/// given the set's own governor, so the two always merge.
fn absorb(
    into: &mut Option<crate::memory::MemoryReservation>,
    held: crate::memory::MemoryReservation,
) {
    match into {
        None => *into = Some(held),
        Some(acc) => {
            let merged = acc.merge(held);
            debug_assert!(merged.is_ok(), "a search's credits on two governors");
        }
    }
}

/// Whether the copy of a row on `shard`, at `version`, may answer a search of
/// a routed index whose owner map holds `entry` for that row.
///
/// The entry's version is the row's: a copy below it was replaced or demoted,
/// one above it is a write not yet published. On the entry's version, the
/// primary and an admitted replica are the same copy in two places; any
/// other shard's is not one the map placed. A row the map does not name has
/// no authoritative copy.
pub(in crate::shard) fn authoritative(
    entry: Option<(u8, Option<u8>, u64)>,
    shard: u8,
    version: u64,
) -> bool {
    entry.is_some_and(|(primary, replica, v)| {
        v == version && (primary == shard || replica == Some(shard))
    })
}

/// A routed search's merged hits `(id, score, payload, shard, version)`, cut
/// to the copies the owner map, as read here, calls authoritative.
///
/// Each shard already ruled such copies out while it scored; this is the
/// check at the one point the merge reads the map, for a publication that
/// landed between. A search racing a write may miss that row; it never
/// answers a copy the map does not name. An index placed by hash has no
/// map and keeps every hit.
pub(in crate::shard) fn authorise_merged(
    merged: &mut Vec<(u64, f32, Option<Bytes>, usize, u64)>,
    owners: Option<&super::OwnerMap>,
    routed: bool,
) {
    if !routed {
        return;
    }
    #[allow(clippy::cast_possible_truncation)] // n <= 255 shards
    merged.retain(|&(id, _, _, shard, version)| {
        authoritative(
            owners.and_then(|m| m.get(&id).copied()),
            shard as u8,
            version,
        )
    });
}

/// What a whole search did, for `EXPLAIN`: every shard's probes and the
/// coordinator's own merge. `shards` is empty when the search did not ask
/// for the probes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchExplain {
    /// `(shard, its stats)` for every shard that answered, in scatter order.
    pub shards: Vec<(usize, ShardSearchStats)>,
    /// The global top-k merge.
    pub merge_ns: u64,
    /// From the scatter's start to the merged answer, inside the shard set.
    pub wall_ns: u64,
    /// The identity probe a routed search ran on every shard; zero shards
    /// when the search was not routed.
    pub probe: ProbeCost,
}

/// What a routed search's identity probe cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProbeCost {
    /// Shards asked for their copy's identity: the ones the search did
    /// not run on.
    pub shards: usize,
    /// The probe's wall time, scatter to last answer.
    pub ns: u64,
}

#[cfg(test)]
pub(in crate::shard) mod tests {
    use std::sync::Arc;

    use crate::shard::{
        DropCredit, IdentityAnswer, Incarnation, IndexGeneration, IndexIdentity, mint_generation,
    };
    use std::collections::BTreeSet;

    use skeg_core::Durability;
    use tempfile::TempDir;

    use super::*;
    use crate::shard::tests::{
        QUOTA_DIM, all_ok, filt, flt, ids_of, open_one, payload_of, quota_row, tvec,
    };
    use crate::shard::{IndexStat, scope_key};

    #[tokio::test]
    async fn non_finite_or_overflowing_vectors_are_refused_before_storage() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        for (i, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX]
            .into_iter()
            .enumerate()
        {
            let name = format!("finite-write-{i}");
            shards.vindex_create(&name, 4, 0, 0).await.unwrap();
            let result = shards
                .vset(&name, 7, vec![1.0, bad, 0.0, 0.0], 0, None, None)
                .await;
            assert!(
                matches!(result, Err(ShardError::InvalidRequest(_))),
                "component {bad:?} was accepted: {result:?}"
            );
            assert_eq!(shards.vget(&name, 7).await.unwrap(), None);
        }

        let missing = shards
            .vset("missing", 7, vec![f32::NAN, 0.0, 0.0, 0.0], 0, None, None)
            .await;
        assert!(
            matches!(missing, Err(ShardError::NotFound { .. })),
            "input validation masked index presence: {missing:?}"
        );
    }

    #[tokio::test]
    async fn non_finite_or_overflowing_queries_are_refused_before_scoring() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("finite-query", 4, 0, 0).await.unwrap();
        shards
            .vset("finite-query", 7, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
            .await
            .unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let result = shards
                .vsearch(
                    "finite-query",
                    vec![1.0, bad, 0.0, 0.0],
                    1,
                    0,
                    0,
                    false,
                    None,
                )
                .await;
            assert!(
                matches!(result, Err(ShardError::InvalidRequest(_))),
                "component {bad:?} was accepted: {result:?}"
            );
        }

        let missing = shards
            .vsearch(
                "missing",
                vec![f32::NAN, 0.0, 0.0, 0.0],
                1,
                0,
                0,
                false,
                None,
            )
            .await;
        assert!(
            matches!(missing, Err(ShardError::NotFound { .. })),
            "input validation masked index presence: {missing:?}"
        );
    }

    /// A relocation carries the version it READ, and a shard can already hold
    /// a newer copy of that row: the owner map is derived state and is allowed
    /// to be behind, so a move can arrive at a destination that has moved on.
    ///
    /// The engine refuses the stale vector on its own. What it cannot refuse
    /// is everything hanging off it - the payload was indexed and written to
    /// the vLog whether or not the vector was stored, so the row that stood
    /// ended up described by the payload of the value it had replaced. A wrong
    /// answer with the right vector attached to it.
    #[tokio::test]
    async fn a_stale_internal_write_stores_neither_its_vector_nor_its_payload() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("p", 4, 1, 1).await.unwrap();
        let newer = vec![1.0f32, 0.0, 0.0, 0.0];
        let older = vec![0.0f32, 1.0, 0.0, 0.0];
        let put = |vector: Vec<f32>, version: u64, blob: &'static str| ShardReq::Vset {
            name: "p".to_owned(),
            id: 7,
            vector,
            tenant: 0,
            limit: None,
            disk_limit: None,
            effect: crate::quota::QuotaEffect::Move,
            version: Some(version),
            payload: Some(Bytes::from_static(blob.as_bytes())),
        };
        assert!(matches!(
            shards
                .call(0, put(newer.clone(), 9, "{\"tag\":\"new\"}"))
                .await
                .unwrap(),
            ShardResp::Done
        ));
        // The straggler: the same row as some earlier read saw it.
        assert!(matches!(
            shards
                .call(0, put(older, 4, "{\"tag\":\"old\"}"))
                .await
                .unwrap(),
            ShardResp::Done,
        ));

        assert_eq!(
            shards.vget("p", 7).await.unwrap().unwrap(),
            newer,
            "the newer vector must stand"
        );
        let hits = shards
            .vsearch("p", newer, 1, 0, 0, true, None)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        let blob = hits[0].2.clone().expect("the payload comes back");
        assert_eq!(
            &blob[..],
            b"{\"tag\":\"new\"}",
            "the stale copy's payload replaced the live row's"
        );
    }

    /// The client-reachable half of the same case: `SKEG.VDEL` on a flat
    /// vindex with an id nobody ever inserted. Every routed delete carries a
    /// real version, so a tombstone for it would allocate a dead row per
    /// call - unbounded growth from one command, and the reported RAM counts
    /// live rows only, so nothing anywhere would show it.
    #[tokio::test]
    async fn deleting_unknown_ids_on_a_flat_vindex_does_not_grow_the_reported_ram() {
        const DIM: u32 = 256;
        const N: u64 = 5_000;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        // backend byte 0 = flat.
        shards.vindex_create("f", DIM, 0, 0).await.unwrap();
        shards
            .vset("f", 1, vec![1.0; DIM as usize], 0, None, None)
            .await
            .unwrap();
        let reported = |stats: &[IndexStat]| -> usize {
            stats
                .iter()
                .filter(|s| s.index == "f")
                .map(|s| s.resident_bytes)
                .sum()
        };
        let before = reported(&shards.control_handle().open_indices().await.unwrap());

        for id in 0..N {
            assert!(!shards.vdel("f", 1_000_000 + id, 0).await.unwrap());
        }
        let after = reported(&shards.control_handle().open_indices().await.unwrap());
        assert!(
            after - before < N as usize * 32,
            "{N} deletes of ids the index never held grew it by {} bytes \
             (a dead row each would be {})",
            after - before,
            N as usize * DIM as usize * 4
        );
    }

    /// One client search must move the vsearch counter by one, not by the
    /// shard count.
    ///
    /// vsearch is the only op that scatters to every shard, and the counter was
    /// ticked inside each shard worker: a single search on an 8-shard server
    /// reported 8 operations, and the latency histogram measured per-shard work
    /// instead of what the client waited for. Both numbers are read as query
    /// traffic and query latency, so both were wrong by the shard count.
    #[tokio::test]
    async fn one_search_counts_as_one_operation_not_one_per_shard() {
        const SHARDS: usize = 4;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            SHARDS,
            false,
            skeg_vector::QuantKind::Int8,
            1,
        )
        .unwrap();
        shards.vindex_create("idx", 4, 0, 0).await.unwrap();
        for id in 0..8u64 {
            shards
                .vset("idx", id, vec![id as f32 + 1.0; 4], 0, None, None)
                .await
                .unwrap();
        }

        let before = skeg_telemetry::op_total(skeg_telemetry::Op::VSearch);
        for _ in 0..3 {
            shards
                .vsearch("idx", vec![1.0; 4], 2, 16, 0, false, None)
                .await
                .unwrap();
        }
        assert_eq!(
            skeg_telemetry::op_total(skeg_telemetry::Op::VSearch) - before,
            3,
            "3 searches on {SHARDS} shards must count as 3 operations"
        );
    }

    /// A reopened index must serve a filtered search without rebuilding its
    /// payload index first.
    ///
    /// The rebuild reads every live id's payload from the vlog, one await per
    /// record, and it was deferred to the first filtered search. On a 223k
    /// corpus that first search took 5.2 seconds against 6 ms for every one
    /// after it: the whole cost of reopening landed on whichever user arrived
    /// first. It belongs at open, where the readiness barrier already waits.
    #[tokio::test]
    async fn reopen_loads_the_payload_index_before_serving() {
        let dir = TempDir::new().unwrap();
        {
            let shards = ShardSet::open_mode_with_workers(
                dir.path(),
                2,
                false,
                skeg_vector::QuantKind::Int8,
                1,
            )
            .unwrap();
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            for id in 0..16u64 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0; 4],
                        0,
                        None,
                        Some(Bytes::from(format!("n={id}"))),
                    )
                    .await
                    .unwrap();
            }
        }

        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 2, false, skeg_vector::QuantKind::Int8, 1)
                .unwrap();
        // Deterministically simulate an unrelated shard rebuilding in parallel.
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::PayloadIndexRebuilds);
        // Check every shard before the first search can lazily repair readiness.
        for shard in 0..2 {
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                shards.call(shard, ShardReq::PayloadLoaded { name: "idx".into() }),
            )
            .await
            .expect("payload readiness probe timed out")
            .unwrap();
            assert!(
                matches!(response, ShardResp::Count(1)),
                "shard {shard} must load the payload index at open, before serving"
            );
        }
        let hits = shards
            .vsearch(
                "idx",
                vec![1.0; 4],
                4,
                32,
                0,
                false,
                Some(crate::payload::parse_filter("n EXISTS").unwrap()),
            )
            .await
            .unwrap();
        assert!(
            !hits.is_empty(),
            "the filter must find the reloaded payloads"
        );
    }

    /// A payload overwritten after the cache was stamped must never be served
    /// from the cache.
    ///
    /// This is the failure the whole design is built around. The payload blobs
    /// live in the vlog and keep changing after the cache file is written, so a
    /// cache trusted on age alone would answer filtered searches from values
    /// that no longer exist: results silently missing, no error anywhere. The
    /// cache is therefore stamped with the vlog snapshot position and an id
    /// whose key appears in the replayed tail is refused.
    #[tokio::test]
    async fn a_payload_changed_after_the_snapshot_is_not_served_from_the_cache() {
        let dir = TempDir::new().unwrap();
        {
            let shards = ShardSet::open_mode_with_workers(
                dir.path(),
                1,
                false,
                skeg_vector::QuantKind::Int8,
                1,
            )
            .unwrap();
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            for id in 0..8u64 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0; 4],
                        0,
                        None,
                        Some(Bytes::from("t=old")),
                    )
                    .await
                    .unwrap();
            }
            shards.write_snapshot_and_payload_indexes().await;
            // After the stamp: this id's payload changes, the cache still says
            // "t=old" for it.
            shards
                .vset("idx", 3, vec![4.0; 4], 0, None, Some(Bytes::from("t=new")))
                .await
                .unwrap();
        }

        let cached_before =
            skeg_telemetry::counter_value(skeg_telemetry::Counter::PayloadIndexFromDisk);
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
                .unwrap();
        let old = shards
            .vsearch(
                "idx",
                vec![1.0; 4],
                8,
                32,
                0,
                false,
                Some(crate::payload::parse_filter("t = old").unwrap()),
            )
            .await
            .unwrap();
        let new = shards
            .vsearch(
                "idx",
                vec![1.0; 4],
                8,
                32,
                0,
                false,
                Some(crate::payload::parse_filter("t = new").unwrap()),
            )
            .await
            .unwrap();
        assert!(
            new.iter().any(|(id, _, _)| *id == 3),
            "id 3 was rewritten to t=new and the filter misses it: the cache served a dead value"
        );
        assert!(
            !old.iter().any(|(id, _, _)| *id == 3),
            "id 3 still reads t=old: the cache overrode what the log says"
        );
        assert_eq!(old.len(), 7, "the other seven must stay t=old");
        // Without this the test would also pass with the cache never read: green,
        // and proving nothing.
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::PayloadIndexFromDisk)
                - cached_before
                >= 7,
            "the cache was never read: this test is not proving what it claims"
        );
    }

    /// A tenant's filtered search must still work after a restart.
    ///
    /// Payload keys are built from the tenant-scoped vindex name. Warming with
    /// the bare name builds different keys, finds nothing, and still marks the
    /// index loaded, so every filtered search for that tenant comes back empty
    /// with no error anywhere. Tenant 0 makes scoped and bare identical, so a
    /// single-tenant test cannot see it.
    #[tokio::test]
    async fn a_tenant_filtered_search_survives_a_restart() {
        const T: u128 = 0x2b;
        let dir = TempDir::new().unwrap();
        let scoped = scope_key(T, "idx");
        {
            let shards = ShardSet::open_mode_with_workers(
                dir.path(),
                1,
                false,
                skeg_vector::QuantKind::Int8,
                1,
            )
            .unwrap();
            shards.vindex_create_scoped(&scoped, 4, 1, 1).await.unwrap();
            for id in 0..6u64 {
                shards
                    .vset(
                        &scoped,
                        id,
                        vec![id as f32 + 1.0; 4],
                        T,
                        None,
                        Some(Bytes::from("lic=mit")),
                    )
                    .await
                    .unwrap();
            }
        }

        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
                .unwrap();
        let hits = shards
            .vsearch(
                &scoped,
                vec![1.0; 4],
                6,
                32,
                T,
                false,
                Some(crate::payload::parse_filter("lic = mit").unwrap()),
            )
            .await
            .unwrap();
        assert_eq!(
            hits.len(),
            6,
            "the tenant's filtered search came back with {} of 6 payloads after a restart",
            hits.len()
        );
    }

    /// A vindex evicted and reopened while the server runs must reflect writes
    /// that landed after the store opened.
    ///
    /// The persisted payload cache is only safe during the open-time warm,
    /// where the log tail describes every change since the stamp. A vindex
    /// reopened hours later has no such record: writes since then are invisible
    /// to that tail, so trusting the cache would serve values that were
    /// overwritten. This is the case that says the cache must stay out of the
    /// lazy reopen path.
    #[tokio::test]
    async fn an_evicted_vindex_reopens_with_writes_that_came_after_open() {
        let dir = TempDir::new().unwrap();
        {
            let shards = open_one(dir.path()).await;
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            for id in 0..6u64 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0; 4],
                        0,
                        None,
                        Some(Bytes::from("t=old")),
                    )
                    .await
                    .unwrap();
            }
            shards.write_snapshot_and_payload_indexes().await;
        }

        let shards = open_one(dir.path()).await;
        // Warm has run and the cache says every id is t=old. Now change one and
        // force the vindex through the evict/reopen path.
        shards
            .vset("idx", 2, vec![3.0; 4], 0, None, Some(Bytes::from("t=new")))
            .await
            .unwrap();
        assert!(
            shards.control_handle().evict(0, "idx").await.unwrap(),
            "the vindex should have been evicted"
        );

        let new = shards
            .vsearch("idx", vec![1.0; 4], 6, 32, 0, false, filt("t = new"))
            .await
            .unwrap();
        assert!(
            new.iter().any(|(id, _, _)| *id == 2),
            "id 2 was rewritten before the evict and the reopen lost it"
        );
        let old = shards
            .vsearch("idx", vec![1.0; 4], 6, 32, 0, false, filt("t = old"))
            .await
            .unwrap();
        assert!(
            !old.iter().any(|(id, _, _)| *id == 2),
            "id 2 came back as t=old"
        );
        assert_eq!(old.len(), 5);
    }

    /// Dropping a vindex and creating another with the same name must not
    /// resurrect the old payloads through the cache file.
    #[tokio::test]
    async fn a_dropped_name_reused_does_not_resurrect_old_payloads() {
        let dir = TempDir::new().unwrap();
        {
            let shards = open_one(dir.path()).await;
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            for id in 0..4u64 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0; 4],
                        0,
                        None,
                        Some(Bytes::from("gen=one")),
                    )
                    .await
                    .unwrap();
            }
            shards.write_snapshot_and_payload_indexes().await;
            shards.vindex_drop("idx", 0).await.unwrap();
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            for id in 0..4u64 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0; 4],
                        0,
                        None,
                        Some(Bytes::from("gen=two")),
                    )
                    .await
                    .unwrap();
            }
        }

        let shards = open_one(dir.path()).await;
        let one = shards
            .vsearch("idx", vec![1.0; 4], 8, 32, 0, false, filt("gen = one"))
            .await
            .unwrap_or_default();
        let two = shards
            .vsearch("idx", vec![1.0; 4], 8, 32, 0, false, filt("gen = two"))
            .await
            .unwrap();
        assert!(
            one.is_empty(),
            "the dropped generation came back: {} hits",
            one.len()
        );
        assert_eq!(two.len(), 4, "the live generation is incomplete");
    }

    /// A deleted vector must not come back through the payload cache.
    #[tokio::test]
    async fn a_deleted_vector_stays_deleted_across_a_restart() {
        let dir = TempDir::new().unwrap();
        {
            let shards = open_one(dir.path()).await;
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            for id in 0..5u64 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0; 4],
                        0,
                        None,
                        Some(Bytes::from("k=v")),
                    )
                    .await
                    .unwrap();
            }
            shards.write_snapshot_and_payload_indexes().await;
            assert!(shards.vdel("idx", 3, 0).await.unwrap());
        }

        let shards = open_one(dir.path()).await;
        let hits = shards
            .vsearch("idx", vec![1.0; 4], 8, 32, 0, false, filt("k = v"))
            .await
            .unwrap();
        assert!(
            !hits.iter().any(|(id, _, _)| *id == 3),
            "the deleted id came back"
        );
        assert_eq!(hits.len(), 4);
    }

    /// Consolidating rebuilds the graph; the payload index must survive it and
    /// keep answering filters over the same ids.
    #[tokio::test]
    async fn consolidate_keeps_the_payload_index_answering() {
        let dir = TempDir::new().unwrap();
        let shards = open_one(dir.path()).await;
        shards.vindex_create("idx", 4, 1, 1).await.unwrap();
        for id in 0..40u64 {
            let tag = if id % 2 == 0 { "p=even" } else { "p=odd" };
            shards
                .vset(
                    "idx",
                    id,
                    vec![id as f32 + 1.0; 4],
                    0,
                    None,
                    Some(Bytes::from(tag)),
                )
                .await
                .unwrap();
        }
        let before = shards
            .vsearch("idx", vec![1.0; 4], 40, 64, 0, false, filt("p = even"))
            .await
            .unwrap();
        shards.vindex_consolidate("idx").await.unwrap();
        let after = shards
            .vsearch("idx", vec![1.0; 4], 40, 64, 0, false, filt("p = even"))
            .await
            .unwrap();
        assert_eq!(before.len(), 20, "half the vectors are even");
        assert_eq!(
            after.len(),
            before.len(),
            "consolidate changed what the filter matches"
        );
    }

    #[tokio::test]
    async fn vsearch_pool_rejects_before_scattering_when_saturated() {
        let dir = TempDir::new().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 2, false, skeg_vector::QuantKind::Int8, 1)
                .unwrap();
        let permit = shards
            .inner
            .vsearch_admission
            .as_ref()
            .unwrap()
            .clone()
            .try_acquire_owned()
            .unwrap();

        let err = shards
            .vsearch("idx", vec![0.0; 4], 1, 0, 0, false, None)
            .await
            .unwrap_err();
        assert!(matches!(err, ShardError::Busy));
        drop(permit);
    }

    #[tokio::test]
    async fn worker_pool_returns_complete_results_for_concurrent_scatter() {
        let dir = TempDir::new().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 2, false, skeg_vector::QuantKind::Int8, 2)
                .unwrap();
        shards.vindex_create("idx", 4, 0, 0).await.unwrap();
        for id in 0..8 {
            shards
                .vset("idx", id, vec![id as f32 + 1.0; 4], 0, None, None)
                .await
                .unwrap();
        }

        let left = shards.vsearch("idx", vec![1.0; 4], 8, 0, 0, false, None);
        let right = shards.vsearch("idx", vec![1.0; 4], 8, 0, 0, false, None);
        let (left, right) = tokio::join!(left, right);
        assert_eq!(left.unwrap().len(), 8);
        assert_eq!(right.unwrap().len(), 8);
    }

    #[tokio::test]
    async fn worker_pool_matches_inline_vsearch_results() {
        let inline_dir = TempDir::new().unwrap();
        let pool_dir = TempDir::new().unwrap();
        let inline = ShardSet::open_mode_with_workers(
            inline_dir.path(),
            2,
            false,
            skeg_vector::QuantKind::Int8,
            0,
        )
        .unwrap();
        let pooled = ShardSet::open_mode_with_workers(
            pool_dir.path(),
            2,
            false,
            skeg_vector::QuantKind::Int8,
            2,
        )
        .unwrap();

        for shards in [&inline, &pooled] {
            shards.vindex_create("idx", 4, 0, 0).await.unwrap();
            for id in 0..8 {
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0, 1.0, 0.0, 0.0],
                        0,
                        None,
                        None,
                    )
                    .await
                    .unwrap();
            }
        }

        let query = vec![1.0, 0.0, 0.0, 0.0];
        let inline_ids: Vec<_> = inline
            .vsearch("idx", query.clone(), 8, 0, 0, false, None)
            .await
            .unwrap()
            .into_iter()
            .map(|hit| hit.0)
            .collect();
        let pooled_ids: Vec<_> = pooled
            .vsearch("idx", query, 8, 0, 0, false, None)
            .await
            .unwrap()
            .into_iter()
            .map(|hit| hit.0)
            .collect();

        assert_eq!(pooled_ids, inline_ids);
    }

    /// The plain-query equivalence above misses the two branches a plain
    /// query does not take: the payload index rebuild that a filter triggers,
    /// and the payload fetch. Those are exactly where a change applied to one
    /// route and not the other would hide, because a dev run has `workers ==
    /// 0` and production does not.
    #[tokio::test]
    async fn worker_pool_matches_inline_vsearch_with_filter_and_payload() {
        let inline_dir = TempDir::new().unwrap();
        let pool_dir = TempDir::new().unwrap();
        let inline = ShardSet::open_mode_with_workers(
            inline_dir.path(),
            2,
            false,
            skeg_vector::QuantKind::Int8,
            0,
        )
        .unwrap();
        let pooled = ShardSet::open_mode_with_workers(
            pool_dir.path(),
            2,
            false,
            skeg_vector::QuantKind::Int8,
            2,
        )
        .unwrap();

        for shards in [&inline, &pooled] {
            shards.vindex_create("idx", 4, 0, 0).await.unwrap();
            for id in 0..8u64 {
                let colour = if id % 2 == 0 { "red" } else { "blue" };
                // `parse_fields` reads whitespace-separated `key=value`, not JSON.
                let payload = Bytes::from(format!("colour={colour} id={id}"));
                shards
                    .vset(
                        "idx",
                        id,
                        vec![id as f32 + 1.0, 1.0, 0.0, 0.0],
                        0,
                        None,
                        Some(payload),
                    )
                    .await
                    .unwrap();
            }
        }

        let query = vec![1.0, 0.0, 0.0, 0.0];
        let filter = Filter::Eq(
            "colour".to_owned(),
            crate::payload::Value::Keyword("red".to_owned()),
        );
        let inline_hits = inline
            .vsearch("idx", query.clone(), 8, 0, 0, true, Some(filter.clone()))
            .await
            .unwrap();
        let pooled_hits = pooled
            .vsearch("idx", query, 8, 0, 0, true, Some(filter))
            .await
            .unwrap();

        assert!(!inline_hits.is_empty(), "the filter matched nothing");
        assert_eq!(
            pooled_hits, inline_hits,
            "pooled and inline VSEARCH disagreed under a filter with payloads",
        );
        for hit in &inline_hits {
            assert_eq!(hit.0 % 2, 0, "filter let a non-red id through");
        }
    }

    #[tokio::test]
    async fn test_vector_quota_enforced_per_tenant() {
        // A tenant at max_vectors is rejected on VSET; another tenant
        // is unaffected; an overwrite never consumes quota; VDEL frees a slot.
        // Indexes are tenant-scoped names, mirroring how the RESP3 handler
        // scopes them, so ids never collide across tenants.
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx7", 4, 0, 0).await.unwrap();
        shards.vindex_create("idx9", 4, 0, 0).await.unwrap();
        let v = vec![1.0f32, 0.0, 0.0, 0.0];
        let lim = Some(2u64);

        shards
            .vset("idx7", 1, v.clone(), 7, lim, None)
            .await
            .unwrap();
        shards
            .vset("idx7", 2, v.clone(), 7, lim, None)
            .await
            .unwrap();
        assert_eq!(shards.tenant_vector_count(7), 2);

        // A third new id exceeds the limit -> rejected, count unchanged.
        assert!(
            shards
                .vset("idx7", 3, v.clone(), 7, lim, None)
                .await
                .is_err()
        );
        assert_eq!(
            shards.tenant_vector_count(7),
            2,
            "rejected vset must not count"
        );

        // Overwriting an existing id is always allowed and free, even at the cap.
        shards
            .vset("idx7", 1, vec![0.0, 1.0, 0.0, 0.0], 7, lim, None)
            .await
            .unwrap();
        assert_eq!(shards.tenant_vector_count(7), 2, "overwrite is free");

        // A different tenant has its own independent budget.
        shards
            .vset("idx9", 1, v.clone(), 9, Some(1), None)
            .await
            .unwrap();
        assert_eq!(shards.tenant_vector_count(9), 1);
        assert_eq!(shards.tenant_vector_count(7), 2, "tenant 9 did not touch 7");

        // VDEL frees a slot for tenant 7, letting a new id back in.
        assert!(shards.vdel("idx7", 2, 7).await.unwrap());
        assert_eq!(shards.tenant_vector_count(7), 1);
        shards
            .vset("idx7", 3, v.clone(), 7, lim, None)
            .await
            .unwrap();
        assert_eq!(shards.tenant_vector_count(7), 2);
    }

    #[tokio::test]
    async fn test_quota_survives_restart() {
        const T: u128 = 7;
        const LIMIT: u64 = 3;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "q");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..LIMIT {
                shards
                    .vset(&name, id, quota_row(id), T, Some(LIMIT), None)
                    .await
                    .unwrap();
            }
            assert_eq!(shards.tenant_vector_count(T), LIMIT);
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            LIMIT,
            "the count a restart rebuilt must be what the shards hold"
        );
        assert!(
            shards
                .vset(&name, 99, quota_row(99), T, Some(LIMIT), None)
                .await
                .is_err(),
            "a tenant at its limit must not get its budget back by restarting"
        );
    }

    /// A DROP must not credit what each shard PHYSICALLY holds: a routed
    /// index keeps a second physical copy of every boundary row, so dropping
    /// one would give back more slots than the tenant ever spent, `sub` would
    /// saturate at zero, and the tenant could then write a WHOLE
    /// `max_vectors` on top of what it already holds, until the next restart.
    ///
    /// Measured on this fixture with that crediting: 70 logical rows counted,
    /// 59 replicas, 0 counted after the drop against 10 rows still on disk,
    /// then 100 more writes accepted for 110 held under a limit of 100. The
    /// whole sequence is client-reachable: create, reshard, overlap, drop.
    ///
    /// Asserted BEFORE any reopen: the reopen repairs it, and a repair that
    /// arrives at the next restart is not a limit.
    #[tokio::test]
    async fn test_quota_drop_of_a_replicated_index_credits_only_what_it_charged() {
        const T: u128 = 47;
        const LIMIT: u64 = 100;
        const KEPT: u64 = 10;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let keep = scope_key(T, "keep");
        let rep = scope_key(T, "rep");
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        for n in [&keep, &rep] {
            shards
                .vindex_create_scoped(n, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
        }
        for id in 0..KEPT {
            shards
                .vset(&keep, id, quota_row(id), T, Some(LIMIT), None)
                .await
                .unwrap();
        }
        for id in 0..N {
            shards
                .vset(&rep, id, quota_row(id), T, Some(LIMIT), None)
                .await
                .unwrap();
        }
        shards.reshard(&rep, 0.25, 10, T).await.expect("reshard");
        let replicated = shards.overlap(&rep, 4.0, T).await.expect("overlap");
        assert!(replicated > 0, "fixture: the overlap has to replicate");
        assert_eq!(shards.tenant_vector_count(T), KEPT + N);

        shards.vindex_drop(&rep, T).await.unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            KEPT,
            "the drop must give back the rows the tenant had, not the copies \
             the index kept of them"
        );

        // And the limit still binds, without a restart being what makes it.
        for id in KEPT..LIMIT {
            shards
                .vset(&keep, id, quota_row(id), T, Some(LIMIT), None)
                .await
                .unwrap_or_else(|e| panic!("row {id} of {LIMIT} refused: {e}"));
        }
        assert!(
            shards
                .vset(&keep, LIMIT, quota_row(LIMIT), T, Some(LIMIT), None)
                .await
                .is_err(),
            "a tenant must not be able to write past its limit by dropping a \
             replicated index"
        );
        assert_eq!(shards.tenant_vector_count(T), LIMIT);
    }

    /// Erasing a tenant removes every index it has, so the one number that is
    /// certainly right afterwards is zero. The physical fragments a routed
    /// index leaves behind cannot add up to it, and this is the GDPR path -
    /// the count must not be a leftover of how the rows happened to be laid
    /// out.
    ///
    /// A CONTROL. With shards crediting what they physically hold, the same
    /// over-credit the test above is about saturates at zero, which happens
    /// to be the right answer here. What it guards is the other direction:
    /// with the shards not crediting a routed index, the erase leaves the
    /// tenant counted at 65 unless the coordinator zeroes it, which is the
    /// opposite error and just as wrong.
    #[tokio::test]
    async fn test_quota_erase_tenant_zeroes_only_that_tenant() {
        const A: u128 = 0x53;
        const B: u128 = 0x59;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let a_rep = scope_key(A, "rep");
        let a_plain = scope_key(A, "plain");
        let b_own = scope_key(B, "own");
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        for n in [&a_rep, &a_plain, &b_own] {
            shards
                .vindex_create_scoped(n, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
        }
        for id in 0..N {
            shards
                .vset(&a_rep, id, quota_row(id), A, Some(500), None)
                .await
                .unwrap();
        }
        for id in 0..5 {
            shards
                .vset(&a_plain, id, quota_row(id), A, Some(500), None)
                .await
                .unwrap();
        }
        for id in 0..7 {
            shards
                .vset(&b_own, id, quota_row(id), B, Some(500), None)
                .await
                .unwrap();
        }
        shards.reshard(&a_rep, 0.25, 10, A).await.expect("reshard");
        let replicated = shards.overlap(&a_rep, 4.0, A).await.expect("overlap");
        assert!(replicated > 0, "fixture: the overlap has to replicate");
        assert_eq!(shards.tenant_vector_count(A), N + 5);

        shards.erase_tenant(A, Durability::Kernel).await.unwrap();
        assert_eq!(
            shards.tenant_vector_count(A),
            0,
            "an erased tenant holds nothing"
        );
        assert_eq!(
            shards.tenant_vector_count(B),
            7,
            "and nobody else was touched"
        );
    }

    /// A write that failed BETWEEN staging its blob and committing its vector
    /// reserved a quota slot and gave it back. The rebuild must agree: the row
    /// is not there, so the slot is free - both in this process and in the one
    /// that opens the store next.
    #[tokio::test]
    async fn test_quota_retry_after_failed_insert_does_not_double_reserve() {
        const T: u128 = 31;
        const LIMIT: u64 = 3;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "rt");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..2 {
                shards
                    .vset(&name, id, quota_row(id), T, Some(LIMIT), None)
                    .await
                    .unwrap();
            }
            // Fail before anything is staged.
            crate::failpoint::arm_at(crate::failpoint::WriteFailpoint::PayloadPrepare, &name);
            let refused = shards
                .vset(
                    &name,
                    2,
                    quota_row(2),
                    T,
                    Some(LIMIT),
                    Some(Bytes::from_static(b"{\"a\":1}")),
                )
                .await;
            crate::failpoint::disarm_at(crate::failpoint::WriteFailpoint::PayloadPrepare, &name);
            assert!(refused.is_err(), "the staging was refused");
            assert!(
                crate::failpoint::fired_at(crate::failpoint::WriteFailpoint::PayloadPrepare, &name),
                "the failpoint never fired, so this test proved nothing"
            );
            // And fail again in the window BETWEEN the staged blob and the
            // commit that would have published the row.
            crate::failpoint::arm_at(crate::failpoint::WriteFailpoint::VectorCommit, &name);
            let refused = shards
                .vset(
                    &name,
                    2,
                    quota_row(2),
                    T,
                    Some(LIMIT),
                    Some(Bytes::from_static(b"{\"a\":1}")),
                )
                .await;
            crate::failpoint::disarm_at(crate::failpoint::WriteFailpoint::VectorCommit, &name);
            assert!(refused.is_err(), "the commit was refused");
            assert!(
                crate::failpoint::fired_at(crate::failpoint::WriteFailpoint::VectorCommit, &name),
                "the failpoint never fired, so this test proved nothing"
            );
            assert_eq!(
                shards.tenant_vector_count(T),
                2,
                "a refused write leaves the count where it was"
            );
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            2,
            "the rebuild counts rows, not attempts"
        );
        shards
            .vset(&name, 2, quota_row(2), T, Some(LIMIT), None)
            .await
            .expect("the slot the failed write gave back is still free after the restart");
        assert_eq!(shards.tenant_vector_count(T), 3);
        assert!(
            shards
                .vset(&name, 3, quota_row(3), T, Some(LIMIT), None)
                .await
                .is_err(),
            "and the limit still binds"
        );
    }

    /// A rebuilt count has to be a LIVE counter, not a number the open left
    /// behind. The whole point of the rebuild is that a client which retries
    /// after a restart gets the same answer it got before it - and that the
    /// answer still changes when the tenant's contents do.
    #[tokio::test]
    async fn test_quota_rebuilt_count_still_moves_with_writes_and_deletes() {
        const T: u128 = 43;
        const LIMIT: u64 = 3;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "lv");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..LIMIT {
                shards
                    .vset(&name, id, quota_row(id), T, Some(LIMIT), None)
                    .await
                    .unwrap();
            }
            assert!(
                shards
                    .vset(&name, 9, quota_row(9), T, Some(LIMIT), None)
                    .await
                    .is_err(),
                "at the limit before the restart"
            );
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        // The retry a refused client makes: same request, same answer.
        assert!(
            shards
                .vset(&name, 9, quota_row(9), T, Some(LIMIT), None)
                .await
                .is_err(),
            "the retry after the restart gets the answer the first attempt got"
        );
        // An overwrite is still free, and on the hash-placed path that
        // decision is the receiving shard's own.
        shards
            .vset(&name, 0, quota_row(100), T, Some(LIMIT), None)
            .await
            .expect("an overwrite at the limit is free");
        assert_eq!(shards.tenant_vector_count(T), LIMIT);
        // And the rebuilt number is a counter, not a floor: a delete frees
        // exactly one slot and the next write takes exactly that one.
        assert!(shards.vdel(&name, 1, T).await.unwrap());
        assert_eq!(shards.tenant_vector_count(T), LIMIT - 1);
        shards
            .vset(&name, 9, quota_row(9), T, Some(LIMIT), None)
            .await
            .expect("the freed slot is usable");
        assert!(
            shards
                .vset(&name, 10, quota_row(10), T, Some(LIMIT), None)
                .await
                .is_err(),
            "and only that one"
        );
        drop(shards);

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            LIMIT,
            "the second open counts what the first one's writes and delete left"
        );
    }

    #[tokio::test]
    async fn test_evict_then_lazy_reopen() {
        // Evict is non-destructive: it frees RAM but leaves the files, so the
        // next access lazily reopens the index with its data intact.
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        // Disk-backed (backend byte 1) so it can be evicted and reopened.
        shards.vindex_create("ev", 4, 1, 1).await.unwrap();
        for id in 1u64..=20 {
            let v = vec![id as f32, 0.0, 0.0, 0.0];
            shards.vset("ev", id, v, 0, None, None).await.unwrap();
        }
        // Fold the delta into the on-disk graph so the data is durable across
        // the evict (not just in the streaming WAL).
        shards.vindex_consolidate("ev").await.unwrap();

        let q = vec![20.0f32, 0.0, 0.0, 0.0];
        let ids = |r: &[(u64, f32, Option<Bytes>)]| r.iter().map(|h| h.0).collect::<Vec<_>>();
        let before = ids(&shards
            .vsearch("ev", q.clone(), 5, 0, 0, false, None)
            .await
            .unwrap());
        assert!(!before.is_empty());

        let ctl = shards.control_handle();
        assert!(
            ctl.open_indices()
                .await
                .unwrap()
                .iter()
                .any(|s| s.index == "ev" && s.evictable),
            "index is resident and evictable before eviction"
        );

        // Evict frees it on every shard that held it.
        assert!(ctl.evict(0, "ev").await.unwrap());
        assert!(
            ctl.open_indices()
                .await
                .unwrap()
                .iter()
                .all(|s| s.index != "ev"),
            "evicted index must not be resident"
        );
        // Evicting again is a no-op (already gone everywhere).
        assert!(!ctl.evict(0, "ev").await.unwrap());

        // Next search lazily reopens it; results match the pre-evict ones.
        let after = ids(&shards.vsearch("ev", q, 5, 0, 0, false, None).await.unwrap());
        assert_eq!(before, after, "lazy reopen returns the same results");
        assert!(
            ctl.open_indices()
                .await
                .unwrap()
                .iter()
                .any(|s| s.index == "ev"),
            "reopened index is resident again"
        );
    }

    // A disk-backed VINDEX must survive a server restart - its files plus
    // the registry plus the WAL recover the full live set.
    #[tokio::test]
    async fn test_vindex_disk_survives_restart() {
        let dir = TempDir::new().unwrap();
        let base = dir.path().to_owned();
        {
            let shards = ShardSet::open(&base, 4).unwrap();
            // backend=1 -> disk Vamana.
            shards.vindex_create("persist", 64, 1, 1).await.unwrap();
            for id in 0u64..150 {
                shards
                    .vset("persist", id, tvec(id + 1), 0, None, None)
                    .await
                    .unwrap();
            }
            // `shards` dropped here: worker threads flush and exit.
        }

        // Restart: a fresh ShardSet on the same dir recovers the disk VINDEX
        // from the registry + WAL.
        let shards = ShardSet::open(&base, 4).unwrap();
        let hits = shards
            .vsearch("persist", tvec(89), 5, 0, 0, false, None)
            .await
            .unwrap();
        assert_eq!(hits[0].0, 88, "disk VINDEX must be recovered after restart");
        // A flat VINDEX, by contrast, is in-RAM and would not survive - so the
        // recovered set contains exactly the disk-backed index.
        assert!(shards.vget("persist", 42).await.unwrap().is_some());
    }

    /// An explicit `SKEG.VINDEX.CONSOLIDATE` must not block reads on that vindex
    /// while it rebuilds: the build runs off the index lock, as idle
    /// maintenance does, and a read made while the build is parked answers.
    /// The timeouts only keep a regression from hanging the suite.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn explicit_consolidate_does_not_block_reads() {
        use crate::failpoint::PlacementFailpoint::ConsolidateBuild;
        use crate::failpoint::{arm_gate_at, fired_gate_at, release_gate_at, wait_reached};
        use std::time::Duration;

        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let name = "consolidate-reads";
        shards.vindex_create(name, 64, 1, 1).await.unwrap(); // disk
        for id in 0u64..200 {
            shards
                .vset(name, id, tvec(id + 1), 0, None, None)
                .await
                .unwrap();
        }

        let key = scope_key(0, name);
        arm_gate_at(ConsolidateBuild, &key);
        let fold = {
            let s = shards.clone();
            tokio::spawn(async move { s.vindex_consolidate(name).await })
        };
        let parked = tokio::time::timeout(
            Duration::from_secs(30),
            wait_reached(ConsolidateBuild, &key),
        )
        .await
        .is_ok();
        let read = if parked {
            tokio::time::timeout(
                Duration::from_secs(60),
                shards.vsearch(name, tvec(90), 5, 0, 0, false, None),
            )
            .await
            .ok()
        } else {
            None
        };
        // Release before judging: a failed assertion must not strand the build.
        release_gate_at(ConsolidateBuild, &key);

        assert!(
            parked && fired_gate_at(ConsolidateBuild, &key),
            "the explicit consolidate never reached its build"
        );
        assert!(
            matches!(&read, Some(Ok(hits)) if hits[0].0 == 89),
            "a read made while the build was parked did not answer ({read:?}): \
             the index lock is held"
        );
        tokio::time::timeout(Duration::from_secs(30), fold)
            .await
            .expect("the consolidate ends once released")
            .unwrap()
            .unwrap();

        let hits = shards
            .vsearch(name, tvec(90), 5, 0, 0, false, None)
            .await
            .unwrap();
        assert_eq!(hits[0].0, 89, "nearest neighbour still found");
    }

    /// A reshard moves every vector to its semantic owner, point ops keep
    /// working through the id-owner map, and a reopen rebuilds the map.
    #[tokio::test]
    async fn reshard_moves_clusters_to_their_owners_and_ops_survive() {
        let dir = TempDir::new().unwrap();
        let open = || {
            ShardSet::open_mode_with_workers(
                dir.path(),
                2,
                false,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                1,
            )
            .unwrap()
        };
        let shards = open();
        shards.vindex_create("rs", 8, 4, 1).await.unwrap();
        // Two orthogonal clusters, ids interleaved so hash placement mixes them.
        let vec_for = |id: u64| {
            let mut v = vec![0.05f32; 8];
            v[(id % 2) as usize] = 1.0;
            v
        };
        for id in 0..400u64 {
            shards
                .vset("rs", id, vec_for(id), 0, None, None)
                .await
                .unwrap();
        }
        let moved = shards.reshard("rs", 0.25, 10, 0).await.expect("reshard");
        assert!(moved > 0, "an interleaved layout must move rows");

        // Each shard now holds one cluster: per-shard counts are ~even and
        // ids of the same parity live together.
        let router = shards.router("rs").expect("router trained by reshard");
        let owner_even = router.assign(&vec_for(0));
        let owner_odd = router.assign(&vec_for(1));
        assert_ne!(owner_even, owner_odd, "clusters must have distinct owners");

        // Point ops after the move: get finds every id, delete works.
        for id in [0u64, 1, 199, 398, 399] {
            assert_eq!(
                shards.vget("rs", id).await.unwrap().expect("live id"),
                vec_for(id),
                "id {id} lost or corrupted by the move"
            );
        }
        assert!(shards.vdel("rs", 42, 0).await.unwrap());
        assert!(shards.vget("rs", 42).await.unwrap().is_none());
        // Overwrite an id with a vector of the OTHER cluster: it must follow
        // its semantics to the other shard and stay unique.
        shards
            .vset("rs", 7, vec_for(0), 0, None, None)
            .await
            .unwrap();
        assert_eq!(shards.vget("rs", 7).await.unwrap().unwrap(), vec_for(0));

        // Search still finds the right cluster.
        let hits = shards
            .vsearch("rs", vec_for(3), 5, 0, 0, false, None)
            .await
            .unwrap();
        assert!(
            hits.iter().all(|&(id, _, _)| id % 2 == 1 || id == 7),
            "odd-cluster query must return odd ids (or the re-homed 7)"
        );
        drop(shards);

        // Reopen: the id-owner map rebuilds and EVERY id resolves (a weak
        // spot-check here once passed on a 50% hash-fallback coincidence).
        let re = open();
        for id in 0..400u64 {
            if id == 42 {
                assert!(
                    re.vget("rs", id).await.unwrap().is_none(),
                    "delete survives"
                );
            } else if id == 7 {
                assert_eq!(re.vget("rs", 7).await.unwrap().unwrap(), vec_for(0));
            } else {
                assert_eq!(
                    re.vget("rs", id).await.unwrap().unwrap_or_default(),
                    vec_for(id),
                    "id {id} unreachable after reopen"
                );
            }
        }
    }

    /// Concurrent routed vset+vdel on the same id leave the map and the
    /// shards consistent: exactly one logical copy or none, never an
    /// untracked duplicate (the race the per-id stripe closes).
    #[tokio::test]
    async fn concurrent_routed_ops_on_one_id_stay_consistent() {
        let dir = TempDir::new().unwrap();
        let shards = std::sync::Arc::new(
            ShardSet::open_mode_with_workers(
                dir.path(),
                4,
                false,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                1,
            )
            .unwrap(),
        );
        shards.vindex_create("rc", 8, 4, 1).await.unwrap();
        for id in 0..400u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 4) as usize] = 1.0;
            shards.vset("rc", id, v, 0, None, None).await.unwrap();
        }
        shards.reshard("rc", 0.25, 10, 0).await.unwrap();

        // Hammer id 7 with interleaved overwrite (to a different cluster) and
        // delete from many tasks; the stripe must serialise them.
        let mut set = tokio::task::JoinSet::new();
        for t in 0..40u64 {
            let s = shards.clone();
            set.spawn(async move {
                if t % 2 == 0 {
                    let mut v = vec![0.05f32; 8];
                    v[(t % 4) as usize] = 1.0;
                    let _ = s.vset("rc", 7, v, 0, None, None).await;
                } else {
                    let _ = s.vdel("rc", 7, 0).await;
                }
            });
        }
        while set.join_next().await.is_some() {}

        // Whatever the final state, id 7 has at most one live copy across all
        // shards, and the map agrees with the shards.
        let mut live = Vec::new();
        for shard in 0..4usize {
            if let ShardResp::Vector(Some(_)) = shards
                .call(
                    shard,
                    ShardReq::Vget {
                        name: "rc".into(),
                        id: 7,
                    },
                )
                .await
                .unwrap()
            {
                live.push(shard);
            }
        }
        assert!(
            live.len() <= 1,
            "id 7 has {} live copies: {live:?}",
            live.len()
        );
        // vget (map-routed) agrees with the shards.
        let via_map = shards.vget("rc", 7).await.unwrap().is_some();
        assert_eq!(
            via_map,
            !live.is_empty(),
            "map disagrees with shards on id 7"
        );
    }

    /// Targeted overlap: boundary rows (small margin between their two
    /// nearest centroids) get a replica on the second shard; probe-2 search
    /// then finds them from either side, deletes remove both copies, and an
    /// overwrite cannot resurrect a stale replica.
    #[tokio::test]
    async fn targeted_overlap_replicates_boundary_rows_and_ops_stay_exact() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("ov", 8, 4, 1).await.unwrap();
        // Two clusters plus BOUNDARY rows sitting between them.
        let cluster = |c: usize| {
            let mut v = vec![0.05f32; 8];
            v[c] = 1.0;
            v
        };
        let boundary = |seed: u64| {
            let mut v = vec![0.05f32; 8];
            v[0] = 0.72 + (seed as f32) * 1e-3;
            v[1] = 0.70;
            v
        };
        for id in 0..300u64 {
            shards
                .vset("ov", id, cluster((id % 2) as usize), 0, None, None)
                .await
                .unwrap();
        }
        for id in 300..340u64 {
            shards
                .vset("ov", id, boundary(id), 0, None, None)
                .await
                .unwrap();
        }
        shards.reshard("ov", 0.25, 10, 0).await.unwrap();
        // Tau comes from the trained router's own geometry: between the
        // boundary rows' margin and the cluster cores' margin, so the test
        // asserts SELECTIVITY instead of guessing a constant.
        let router = shards.router("ov").expect("router");
        let margin = |v: &[f32]| {
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let qn: Vec<f32> = v.iter().map(|x| x / n).collect();
            let mut sims: Vec<f32> = (0..router.k)
                .map(|j| {
                    let c = &router.centroids[j * router.dim..(j + 1) * router.dim];
                    qn.iter().zip(c).map(|(a, b)| a * b).sum()
                })
                .collect();
            sims.sort_by(f32::total_cmp);
            sims[router.k - 1] - sims[router.k - 2]
        };
        let m_boundary = margin(&boundary(320));
        let m_core = margin(&cluster(0));
        assert!(
            m_boundary < m_core,
            "boundary rows must sit nearer the frontier ({m_boundary} vs {m_core})"
        );
        let tau = (m_boundary + m_core) / 2.0;
        let replicated = shards.overlap("ov", tau, 0).await.expect("overlap");
        assert!(
            (30..200).contains(&replicated),
            "overlap at tau {tau} must catch the ~40 boundary rows, not the cores              (replicated {replicated})"
        );

        // A probe-2 search from the boundary finds boundary ids.
        let hits = shards
            .vsearch_with_probe("ov", boundary(320), 10, 0, 0, false, None, 1)
            .await
            .unwrap();
        assert!(
            hits.iter().filter(|&&(id, _, _)| id >= 300).count() >= 5,
            "probe-1 from the boundary must see replicated boundary rows"
        );
        // No duplicate ids in results.
        let mut ids: Vec<u64> = hits.iter().map(|&(id, _, _)| id).collect();
        let n_before = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), n_before, "merge must dedup replicas");

        // Delete removes BOTH copies.
        assert!(shards.vdel("ov", 320, 0).await.unwrap());
        assert!(shards.vget("ov", 320).await.unwrap().is_none());
        let hits = shards
            .vsearch_with_probe("ov", boundary(320), 10, 0, 0, false, None, 0)
            .await
            .unwrap();
        assert!(
            hits.iter().all(|&(id, _, _)| id != 320),
            "a deleted id must not survive as a replica ghost"
        );
        // Overwrite lands one logical copy (replica of the old value gone).
        shards
            .vset("ov", 321, cluster(0), 0, None, None)
            .await
            .unwrap();
        assert_eq!(shards.vget("ov", 321).await.unwrap().unwrap(), cluster(0));
    }

    /// Routed probing: with a router, an unfiltered search asks only the
    /// top-P shards and returns the same answers as the full fan-out for
    /// in-cluster queries; probe=0 keeps the full fan-out.
    #[tokio::test]
    async fn routed_probe_matches_full_fanout_for_cluster_queries() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            4,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("pr", 16, 4, 1).await.unwrap();
        let vec_for = |id: u64| {
            let mut v = vec![0.02f32; 16];
            v[(id % 4) as usize] = 1.0;
            v[(4 + id % 4) as usize] = 0.5;
            v
        };
        for id in 0..800u64 {
            shards
                .vset("pr", id, vec_for(id), 0, None, None)
                .await
                .unwrap();
        }
        shards.reshard("pr", 0.25, 10, 0).await.unwrap();
        for probe_q in 0..4u64 {
            let q = vec_for(probe_q);
            let full = shards
                .vsearch_with_probe("pr", q.clone(), 10, 0, 0, false, None, 0)
                .await
                .unwrap();
            let probed = shards
                .vsearch_with_probe("pr", q, 10, 0, 0, false, None, 2)
                .await
                .unwrap();
            let ids = |v: &Vec<(u64, f32, Option<Bytes>)>| {
                let mut s: Vec<u64> = v.iter().map(|&(id, _, _)| id).collect();
                s.sort_unstable();
                s
            };
            assert_eq!(
                ids(&full),
                ids(&probed),
                "probe=2 must match full fan-out for cluster query {probe_q}"
            );
        }
    }

    /// VGET returns the stored vector for a live id across every location
    /// (delta, run, base), and nothing for a deleted or unknown id.
    #[tokio::test]
    async fn vget_returns_the_stored_vector_and_respects_deletes() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("vg", 8, 4, 1).await.unwrap();
        let v: Vec<f32> = (0..8).map(|i| i as f32 / 10.0).collect();
        shards
            .vset("vg", 7, v.clone(), 0, None, None)
            .await
            .unwrap();
        let got = shards.vget("vg", 7).await.unwrap().expect("id 7 stored");
        assert_eq!(got, v, "roundtrip must be bit-exact");
        assert!(
            shards.vget("vg", 8).await.unwrap().is_none(),
            "unknown id must be None"
        );
        shards.vdel("vg", 7, 0).await.unwrap();
        assert!(
            shards.vget("vg", 7).await.unwrap().is_none(),
            "deleted id must be None"
        );
    }

    // STRESS: sustained retract churn (insert successor + delete predecessor)
    // through the real ShardSet, with the background maintenance loop cranked
    // fast (SKEG_IDLE_MAINT_MS). Measures query latency throughout and checks
    // the index stays correct. Run: SKEG_IDLE_MAINT_MS=50 cargo test --release
    // -p skeg-server -- --ignored stress_churn_maintenance --nocapture
    #[tokio::test]
    #[ignore = "stress; run with SKEG_IDLE_MAINT_MS=50 in release"]
    #[allow(clippy::explicit_counter_loop)] // `next` is an id generator, not an index
    async fn stress_churn_maintenance() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("c", 64, 4, 1).await.unwrap(); // tq2 disk
        let env_usize = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(d)
        };
        let seed = env_usize("SKEG_STRESS_N", 6000) as u64;
        for id in 0..seed {
            shards
                .vset("c", id, tvec(id + 1), 0, None, None)
                .await
                .unwrap();
        }
        let mut ids: Vec<u64> = (0..seed).collect();
        let mut next = seed;
        let mut rng = 0x1234_5678u64;
        let mut lat: Vec<f64> = Vec::new();
        let ops = env_usize("SKEG_STRESS_OPS", 20_000);
        let start = std::time::Instant::now();
        for step in 0..ops {
            shards
                .vset("c", next, tvec(next + 1), 0, None, None)
                .await
                .unwrap();
            let succ = next;
            next += 1;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = (rng as usize) % ids.len();
            shards.vdel("c", ids[j], 0).await.unwrap();
            ids[j] = succ;
            if step % 100 == 0 {
                let live = ids[(rng as usize) % ids.len()];
                let t = std::time::Instant::now();
                let _ = shards
                    .vsearch("c", tvec(live + 1), 10, 0, 0, false, None)
                    .await
                    .unwrap();
                lat.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = lat[lat.len() / 2];
        let p99 = lat[lat.len() * 99 / 100];
        let max = *lat.last().unwrap();
        println!(
            "churn {ops} retr/{elapsed:.1}s = {:.0}/s | query p50 {p50:.1}ms p99 {p99:.1}ms max {max:.1}ms ({} samples)",
            ops as f64 / elapsed,
            lat.len()
        );
        // Correctness after churn: a live id is retrievable as its own neighbour.
        let live = ids[0];
        let hits = shards
            .vsearch("c", tvec(live + 1), 5, 0, 0, false, None)
            .await
            .unwrap();
        assert!(
            hits.iter().any(|h| h.0 == live),
            "live id retrievable after churn"
        );
    }

    // STRESS (concurrent): one task churns (vset+vdel) while ANOTHER hammers
    // queries and times them. The shard is single-threaded, so an inline
    // ingest-path fold (synchronous) blocks queued queries - this is the test
    // that actually catches a stall (the sequential stress cannot). Run:
    // SKEG_IDLE_MAINT_MS=50 SKEG_STRESS_N=50000 cargo test --release -p
    // skeg-server -- --ignored stress_concurrent_query --nocapture
    #[tokio::test]
    #[ignore = "stress; run in release with SKEG_STRESS_N set"]
    #[allow(clippy::explicit_counter_loop)] // `next` is an id generator, not an index
    async fn stress_concurrent_query_during_churn() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = TempDir::new().unwrap();
        let shards = std::sync::Arc::new(ShardSet::open(dir.path(), 1).unwrap());
        shards.vindex_create("c", 64, 4, 1).await.unwrap(); // tq2 disk
        let env_usize = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(d)
        };
        let seed = env_usize("SKEG_STRESS_N", 50_000) as u64;
        let ops = env_usize("SKEG_STRESS_OPS", 120_000);
        for id in 0..seed {
            shards
                .vset("c", id, tvec(id + 1), 0, None, None)
                .await
                .unwrap();
        }
        let done = std::sync::Arc::new(AtomicBool::new(false));

        // Query task: continuous, times each search (a fixed query vector).
        let q_shards = shards.clone();
        let q_done = done.clone();
        let query = async move {
            let mut lat: Vec<f64> = Vec::new();
            while !q_done.load(Ordering::Relaxed) {
                let t = std::time::Instant::now();
                let _ = q_shards
                    .vsearch("c", tvec(7), 10, 0, 0, false, None)
                    .await
                    .unwrap();
                lat.push(t.elapsed().as_secs_f64() * 1e3);
            }
            lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
            lat
        };

        // Churn task: sustained retract.
        let c_shards = shards.clone();
        let c_done = done.clone();
        let churn = async move {
            let mut ids: Vec<u64> = (0..seed).collect();
            let mut next = seed;
            let mut rng = 0x1234_5678u64;
            let start = std::time::Instant::now();
            for _ in 0..ops {
                c_shards
                    .vset("c", next, tvec(next + 1), 0, None, None)
                    .await
                    .unwrap();
                let succ = next;
                next += 1;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let j = (rng as usize) % ids.len();
                c_shards.vdel("c", ids[j], 0).await.unwrap();
                ids[j] = succ;
            }
            let e = start.elapsed().as_secs_f64();
            c_done.store(true, Ordering::Relaxed);
            let known_live = ids[0];
            (ops as f64 / e, e, known_live)
        };

        let ((rps, secs, known_live), lat) = tokio::join!(churn, query);
        let hits = shards
            .vsearch("c", tvec(known_live + 1), 5, 0, 0, false, None)
            .await
            .unwrap();
        assert!(
            hits.iter().any(|hit| hit.0 == known_live),
            "a live id stays retrievable after concurrent churn"
        );
        let p50 = lat[lat.len() / 2];
        let p99 = lat[lat.len() * 99 / 100];
        let max = *lat.last().unwrap();
        println!(
            "CONCURRENT | churn {rps:.0} retr/s over {secs:.1}s | {} queries: p50 {p50:.1}ms p99 {p99:.1}ms MAX {max:.1}ms",
            lat.len()
        );
    }

    // A payload stored with VSET comes back byte-identical with a WITHPAYLOAD
    // search, for empty, binary-with-NUL, and large (>4KB) blobs. Without
    // WITHPAYLOAD no payload is attached.
    #[tokio::test]
    async fn test_payload_round_trip() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 0, 0).await.unwrap(); // flat

        let empty: Vec<u8> = Vec::new();
        let binary: Vec<u8> = vec![0u8, 1, 2, 0, 255, 0, 7];
        let large: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        for (id, blob) in [(1u64, &empty), (2, &binary), (3, &large)] {
            shards
                .vset(
                    "idx",
                    id,
                    tvec(id + 1),
                    0,
                    None,
                    Some(Bytes::from(blob.clone())),
                )
                .await
                .unwrap();
        }

        // WITHPAYLOAD: each id carries its exact blob.
        let hits = shards
            .vsearch("idx", tvec(2), 10, 0, 0, true, None)
            .await
            .unwrap();
        assert_eq!(payload_of(&hits, 1), Some(&empty[..]));
        assert_eq!(payload_of(&hits, 2), Some(&binary[..]));
        assert_eq!(payload_of(&hits, 3), Some(&large[..]));

        // Without the flag: no payload attached at all.
        let plain = shards
            .vsearch("idx", tvec(2), 10, 0, 0, false, None)
            .await
            .unwrap();
        assert!(plain.iter().all(|h| h.2.is_none()));
    }

    // Payloads survive a restart (disk index + vLog replay), and a VDEL before
    // the restart removes the blob for good.
    #[tokio::test]
    async fn test_payload_survives_restart() {
        let dir = TempDir::new().unwrap();
        let base = dir.path().to_owned();
        {
            let shards = ShardSet::open(&base, 2).unwrap();
            shards.vindex_create("persist", 64, 1, 1).await.unwrap(); // disk
            shards
                .vset(
                    "persist",
                    10,
                    tvec(11),
                    0,
                    None,
                    Some(Bytes::from_static(b"keep")),
                )
                .await
                .unwrap();
            shards
                .vset(
                    "persist",
                    20,
                    tvec(21),
                    0,
                    None,
                    Some(Bytes::from_static(b"gone")),
                )
                .await
                .unwrap();
            assert!(shards.vdel("persist", 20, 0).await.unwrap());
        }
        let shards = ShardSet::open(&base, 2).unwrap();
        let hits = shards
            .vsearch("persist", tvec(11), 10, 0, 0, true, None)
            .await
            .unwrap();
        assert_eq!(payload_of(&hits, 10), Some(&b"keep"[..]));
        // id 20 was deleted before restart: no hit, hence no payload.
        assert!(hits.iter().all(|h| h.0 != 20));
    }

    // A payload is scoped to its tenant. The vector index is shared at this
    // layer, so tenant 9 still sees id 1, but reads no payload for it.
    #[tokio::test]
    async fn test_payload_tenant_isolation() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 0, 0).await.unwrap();
        shards
            .vset(
                "idx",
                1,
                tvec(2),
                7,
                None,
                Some(Bytes::from_static(b"tenant-7-secret")),
            )
            .await
            .unwrap();

        let as7 = shards
            .vsearch("idx", tvec(2), 5, 0, 7, true, None)
            .await
            .unwrap();
        assert_eq!(payload_of(&as7, 1), Some(&b"tenant-7-secret"[..]));

        let as9 = shards
            .vsearch("idx", tvec(2), 5, 0, 9, true, None)
            .await
            .unwrap();
        assert!(
            as9.iter().any(|h| h.0 == 1),
            "vector is shared at this layer"
        );
        assert_eq!(
            payload_of(&as9, 1),
            None,
            "tenant 9 must not read tenant 7's payload"
        );
    }

    // A FILTER returns the exact nearest among only the matching ids, not the
    // global nearest minus non-matches. id 1 is the global nearest (the query is
    // its own vector) but belongs to `bob`; a `user = alice` filter must return
    // alice's vectors and exclude id 1 entirely.
    #[tokio::test]
    async fn test_filter_exact_over_subset() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 0, 0).await.unwrap();
        let set = |id: u64, who: &'static [u8]| {
            let s = &shards;
            async move {
                s.vset("idx", id, tvec(id), 0, None, Some(Bytes::from_static(who)))
                    .await
                    .unwrap();
            }
        };
        set(1, b"user=bob").await;
        set(2, b"user=alice type=doc").await;
        set(3, b"user=alice type=img").await;

        // Query == id 1's vector, so id 1 is the global nearest.
        let global = shards
            .vsearch("idx", tvec(1), 10, 0, 0, false, None)
            .await
            .unwrap();
        assert_eq!(
            ids_of(&global).iter().next(),
            Some(&1),
            "id 1 is global nearest"
        );

        // user = alice excludes id 1 (bob) and returns alice's two, exactly.
        let alice = shards
            .vsearch("idx", tvec(1), 10, 0, 0, false, flt("user = alice"))
            .await
            .unwrap();
        assert_eq!(ids_of(&alice), BTreeSet::from([2, 3]));

        // AND narrows further; an empty match yields zero hits.
        let one = shards
            .vsearch(
                "idx",
                tvec(1),
                10,
                0,
                0,
                false,
                flt("user = alice AND type = doc"),
            )
            .await
            .unwrap();
        assert_eq!(ids_of(&one), BTreeSet::from([2]));
        let none = shards
            .vsearch("idx", tvec(1), 10, 0, 0, false, flt("user = nobody"))
            .await
            .unwrap();
        assert!(none.is_empty());
    }

    // VMSET bulk-inserts every item (vectors searchable) and indexes each
    // supplied payload (filtered search sees it), same as a sequence of VSETs.
    #[tokio::test]
    async fn vmset_bulk_inserts_and_indexes() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 1, 1).await.unwrap(); // int8, disk
        let items = vec![
            (1u64, tvec(1), Some(Bytes::from_static(b"user=bob"))),
            (2u64, tvec(2), Some(Bytes::from_static(b"user=alice"))),
            (3u64, tvec(3), None),
        ];
        let n = all_ok(shards.vmset("idx", items, 0, None).await);
        assert_eq!(n, 3, "all three items inserted");

        // Every vector is searchable.
        let got = shards
            .vsearch("idx", tvec(1), 10, 0, 0, false, None)
            .await
            .unwrap();
        assert!(ids_of(&got).contains(&1), "id 1 searchable after VMSET");

        // Supplied payloads are indexed: a filter selects exactly the match.
        let alice = shards
            .vsearch("idx", tvec(2), 10, 0, 0, false, flt("user = alice"))
            .await
            .unwrap();
        assert_eq!(
            ids_of(&alice),
            BTreeSet::from([2]),
            "VMSET payload is filterable"
        );
    }

    // VDEL drops an id from the payload index, so a later filtered search no
    // longer returns it; an overwrite VSET replaces the id's fields.
    #[tokio::test]
    async fn test_filter_index_lifecycle() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 0, 0).await.unwrap();
        shards
            .vset("idx", 1, tvec(1), 0, None, Some(Bytes::from_static(b"k=a")))
            .await
            .unwrap();
        shards
            .vset("idx", 2, tvec(2), 0, None, Some(Bytes::from_static(b"k=a")))
            .await
            .unwrap();

        // Overwrite id 2 to k=b: it leaves the k=a set.
        shards
            .vset("idx", 2, tvec(2), 0, None, Some(Bytes::from_static(b"k=b")))
            .await
            .unwrap();
        let a = shards
            .vsearch("idx", tvec(1), 10, 0, 0, false, flt("k = a"))
            .await
            .unwrap();
        assert_eq!(ids_of(&a), BTreeSet::from([1]));

        // VDEL id 1: the k=a set is now empty.
        assert!(shards.vdel("idx", 1, 0).await.unwrap());
        let a2 = shards
            .vsearch("idx", tvec(1), 10, 0, 0, false, flt("k = a"))
            .await
            .unwrap();
        assert!(a2.is_empty());
    }

    // After a restart the payload index is rebuilt from the stored blobs on the
    // first filtered search, so a FILTER returns the same ids as before.
    #[tokio::test]
    async fn test_filter_index_rebuilt_after_restart() {
        let dir = TempDir::new().unwrap();
        let base = dir.path().to_owned();
        {
            let shards = ShardSet::open(&base, 2).unwrap();
            shards.vindex_create("persist", 64, 1, 1).await.unwrap(); // disk
            for id in 1u64..=4 {
                let who: &[u8] = if id % 2 == 0 {
                    b"user=alice"
                } else {
                    b"user=bob"
                };
                shards
                    .vset(
                        "persist",
                        id,
                        tvec(id),
                        0,
                        None,
                        Some(Bytes::from(who.to_vec())),
                    )
                    .await
                    .unwrap();
            }
        }
        // Restart: the payload index starts empty and is rebuilt on first use.
        let shards = ShardSet::open(&base, 2).unwrap();
        let alice = shards
            .vsearch("persist", tvec(2), 10, 0, 0, false, flt("user = alice"))
            .await
            .unwrap();
        assert_eq!(ids_of(&alice), BTreeSet::from([2, 4]));
    }

    /// A two-shard disk index "rs" with two orthogonal clusters and a trained
    /// router, evicted, dropped on `absent_on` alone: what a drop that did
    /// not reach every shard leaves behind. (Deleting the registry file under
    /// the running server would not build this state: the shard's own
    /// catalogue does not see that, by decision, since an identity probe
    /// reads no file.)
    async fn routed_index_absent_on(dir: &std::path::Path, absent_on: usize) -> ShardSet {
        let shards = ShardSet::open_mode_with_workers(
            dir,
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("rs", 8, 4, 1).await.unwrap();
        for id in 0..400u64 {
            shards
                .vset("rs", id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        shards.reshard("rs", 0.25, 10, 0).await.expect("reshard");
        assert!(shards.router("rs").is_some(), "a router was trained");
        assert!(shards.control_handle().evict(0, "rs").await.unwrap());
        let dropped = shards
            .call(
                absent_on,
                ShardReq::VindexDrop {
                    name: "rs".into(),
                    tenant: 0,
                    credit: DropCredit::Coordinator,
                    require_present: true,
                },
            )
            .await
            .unwrap();
        assert!(
            matches!(dropped, ShardResp::Done),
            "the per-shard drop did not answer Done"
        );
        assert!(
            !super::super::registry::read_registry(&dir.join(format!("shard-{absent_on}")))
                .unwrap()
                .iter()
                .any(|e| e.name == "rs"),
            "the drop left the registry entry"
        );
        shards
    }

    fn cluster_vec(id: u64) -> Vec<f32> {
        let mut v = vec![0.05f32; 8];
        v[(id % 2) as usize] = 1.0;
        v
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routed_search_proves_presence_on_the_shards_it_does_not_ask() {
        // With probe 1 the verdict was over the targeted
        // shard alone, so an absent untargeted shard let a partial index be
        // served and an absent targeted shard reported it missing. Whichever
        // shard the router picks, and whichever shard is absent, a partial
        // index is incomplete.
        for absent_on in [0usize, 1] {
            let dir = tempfile::tempdir().unwrap();
            let shards = routed_index_absent_on(dir.path(), absent_on).await;
            for cluster in [0u64, 1] {
                let outcome = shards
                    .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 1)
                    .await;
                match outcome {
                    Err(ShardError::IndexIncomplete { held: 1, of: 2, .. }) => {}
                    other => panic!(
                        "absent on {absent_on}, query in cluster {cluster}: a partial index \
                         must be incomplete, got {other:?}"
                    ),
                }
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn not_found_plus_a_client_refusal_is_an_incomplete_index() {
        // A refusal proves the shard has the index, so
        // absent + refused is incomplete, not the refusal. Both orders.
        for absent_on in [0usize, 1] {
            let dir = tempfile::tempdir().unwrap();
            let shards = routed_index_absent_on(dir.path(), absent_on).await;
            // Full fan-out (probe 0), wrong dimension: the present shard
            // refuses with DimMismatch, the absent one with NotFound.
            let outcome = shards
                .vsearch_with_probe("rs", vec![1.0; 3], 5, 0, 0, false, None, 0)
                .await;
            match outcome {
                Err(ShardError::IndexIncomplete { held: 1, of: 2, .. }) => {}
                other => panic!("absent on {absent_on}: got {other:?}"),
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_partial_index_can_be_dropped() {
        // Done on a drop means "was there and is gone";
        // a shard that never had it is not a failure, or a partial index
        // could never be removed.
        let dir = tempfile::tempdir().unwrap();
        let shards = routed_index_absent_on(dir.path(), 0).await;
        shards
            .vindex_drop("rs", 0)
            .await
            .expect("a partial index drops");
        let again = shards.vindex_drop("rs", 0).await;
        assert!(
            matches!(again, Err(ShardError::NotFound { .. })),
            "a second drop finds nothing: {again:?}"
        );
    }

    /// The routed fixture with nothing removed: complete, evicted.
    async fn routed_index_complete(dir: &std::path::Path) -> ShardSet {
        routed_index_named(dir, "rs").await
    }

    /// [`routed_index_complete`] under another name, for a test whose
    /// failpoint is keyed by the index name and must not be entered by the
    /// other tests' searches of "rs" in the same binary.
    async fn routed_index_named(dir: &std::path::Path, name: &str) -> ShardSet {
        let shards = ShardSet::open_mode_with_workers(
            dir,
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create(name, 8, 4, 1).await.unwrap();
        for id in 0..400u64 {
            shards
                .vset(name, id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        shards.reshard(name, 0.25, 10, 0).await.expect("reshard");
        shards.vindex_consolidate(name).await.expect("consolidate");
        assert!(shards.control_handle().evict(0, name).await.unwrap());
        shards
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routed_search_of_the_wrong_dimension_is_that_refusal_not_a_disagreement() {
        // The shard the router picked refused with
        // DimMismatch, the probed shard was counted as if it had served,
        // and the verdict was ShardsDisagree.
        let dir = tempfile::tempdir().unwrap();
        let shards = routed_index_complete(dir.path()).await;
        for cluster in [0u64, 1] {
            let mut query = cluster_vec(cluster);
            query.truncate(3);
            let outcome = shards
                .vsearch_with_probe("rs", query, 5, 0, 0, false, None, 1)
                .await;
            match outcome {
                Err(ShardError::DimMismatch {
                    expected: 8,
                    got: 3,
                    ..
                }) => {}
                other => panic!("cluster {cluster}: got {other:?}"),
            }
        }
    }

    /// Every file under `root` with its size, mtime and bytes: the on-disk
    /// inventory a read-only server must leave exactly as it found it.
    fn inventory(
        root: &std::path::Path,
    ) -> std::collections::BTreeMap<std::path::PathBuf, (u64, std::time::SystemTime, Vec<u8>)> {
        walk(root)
            .into_iter()
            .map(|p| {
                let meta = std::fs::metadata(&p).unwrap();
                let bytes = std::fs::read(&p).unwrap();
                (p, (meta.len(), meta.modified().unwrap(), bytes))
            })
            .collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_only_server_reopens_an_evicted_index_without_writing() {
        // The lazy reopen after an eviction opened the
        // index writable whatever the server's mode, so a search on a serve
        // server rebuilt the tier cache, created the delta log and swept
        // incomplete runs. The inventory is taken with the tier cache
        // removed and an unfinished run left behind on both shards: the
        // exact state a writable open changes.
        let dir = tempfile::tempdir().unwrap();
        drop(routed_index_complete(dir.path()).await);
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        // Both copies rebuild their codes on the searches' path, beside
        // whatever else the process runs: this server waits for them longer
        // than the production deadline, still not forever.
        shards.set_vsearch_deadline(std::time::Duration::from_secs(300));
        assert!(shards.is_read_only());
        assert!(shards.control_handle().evict(0, "rs").await.unwrap());
        for shard in 0..2 {
            let vdir = dir.path().join(format!("shard-{shard}")).join("vindex-rs");
            let caches: Vec<_> = walk(&vdir)
                .into_iter()
                .filter(|p| p.ends_with("tier.cache.bin"))
                .collect();
            assert!(!caches.is_empty(), "the writable fixture left a tier cache");
            for cache in caches {
                std::fs::remove_file(cache).unwrap();
            }
            let unfinished = vdir.join("run-7");
            std::fs::create_dir(&unfinished).unwrap();
            std::fs::write(unfinished.join("graph.vmn"), b"half written").unwrap();
        }
        let before = inventory(dir.path());
        for cluster in [0u64, 1] {
            shards
                .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 1)
                .await
                .expect("a read-only search after an eviction serves");
        }
        shards
            .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 0)
            .await
            .expect("a full fan-out reopens the other copy too");
        assert!(
            shards.payload_index_loaded(0, "rs").await.is_some()
                && shards.payload_index_loaded(1, "rs").await.is_some(),
            "both copies were reopened by the searches"
        );
        let after = inventory(dir.path());
        assert_eq!(
            before.keys().collect::<Vec<_>>(),
            after.keys().collect::<Vec<_>>(),
            "a read-only reopen creates and removes nothing"
        );
        for (path, was) in &before {
            assert_eq!(
                &after[path],
                was,
                "{} changed under a read-only server",
                path.display()
            );
        }
        // The same state under a writable server: the inventory the test
        // compares is one a writable reopen does change, or the equality
        // above would prove nothing.
        drop(shards);
        let writable = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        writable
            .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 0)
            .await
            .unwrap();
        let mutated = inventory(dir.path());
        assert_ne!(
            before.keys().collect::<Vec<_>>(),
            mutated.keys().collect::<Vec<_>>(),
            "a writable open rebuilds the cache and sweeps the unfinished run"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn n_routed_searches_never_reopen_the_copy_they_do_not_search() {
        // The presence probe resolved the index as a
        // request would, so every routed search reopened the evicted copies
        // the router had excluded, unbounded and on the search path. The
        // probe now reads registry and header; the unsearched copy stays
        // closed however many searches run.
        let dir = tempfile::tempdir().unwrap();
        let shards = routed_index_complete(dir.path()).await;
        let router = shards.router("rs").expect("router");
        let picked = router.assign(&cluster_vec(0));
        let unsearched = 1 - picked;
        for _ in 0..25 {
            shards
                .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 1)
                .await
                .expect("a complete routed index serves");
            assert_eq!(
                shards.payload_index_loaded(unsearched, "rs").await,
                None,
                "the copy the router did not pick was reopened"
            );
        }
        assert!(
            shards.payload_index_loaded(picked, "rs").await.is_some(),
            "the picked copy was reopened by the search"
        );
    }

    /// Replace shard `shard`'s copy of `rs` with a copy of `dim` and
    /// `generation`, empty, through the same per-shard requests a create and
    /// a drop that did not reach every shard would have made. Evicted
    /// afterwards, like the rest of the fixture.
    async fn replace_copy_on(
        shards: &ShardSet,
        shard: usize,
        dim: usize,
        generation: IndexGeneration,
    ) {
        let dropped = shards
            .call(
                shard,
                ShardReq::VindexDrop {
                    name: "rs".into(),
                    tenant: 0,
                    credit: DropCredit::Coordinator,
                    require_present: true,
                },
            )
            .await
            .unwrap();
        assert!(
            matches!(dropped, ShardResp::Done),
            "the per-shard drop did not answer Done"
        );
        let created = shards
            .call(
                shard,
                ShardReq::VindexCreate {
                    name: "rs".into(),
                    dim,
                    kind: skeg_vector::QuantKind::TurboQuant { bits: 2 },
                    disk: true,
                    persistence: crate::shard::Persistence::Durable,
                    l_search: 100,
                    generation,
                    contract: None,
                },
            )
            .await
            .unwrap();
        assert!(
            matches!(created, ShardResp::Done),
            "the per-shard create did not answer Done"
        );
        assert!(shards.control_handle().evict(0, "rs").await.unwrap());
    }

    async fn generation_of(shards: &ShardSet, shard: usize) -> IndexGeneration {
        match shards
            .call(shard, ShardReq::VindexIdentity { name: "rs".into() })
            .await
            .unwrap()
        {
            ShardResp::VindexIdentity(IdentityAnswer::Present(IndexIdentity {
                incarnation: Incarnation::Known(g),
                ..
            })) => g,
            _ => panic!("shard {shard} answered no known generation"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_copy_replaced_with_the_same_identity_is_still_one_index() {
        // Control for the divergence tests below: the replaced copy differs
        // from the fixture's in nothing but what each test varies, so a
        // refusal there is about that field and not about the helper.
        for cluster in [0u64, 1] {
            let dir = tempfile::tempdir().unwrap();
            let shards = routed_index_complete(dir.path()).await;
            let router = shards.router("rs").expect("router");
            let unsearched = 1 - router.assign(&cluster_vec(cluster));
            let generation = generation_of(&shards, unsearched).await;
            replace_copy_on(&shards, unsearched, 8, generation).await;
            shards
                .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 1)
                .await
                .unwrap_or_else(|e| panic!("cluster {cluster}: same identity, got {e:?}"));
            shards
                .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 0)
                .await
                .unwrap_or_else(|e| panic!("cluster {cluster}: same identity in full, got {e:?}"));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn damage_to_an_unsearched_copy_surfaces_when_that_copy_is_searched() {
        // The identity probe reads no file, by decision (reading the
        // registry and the graph header would put filesystem latency on the
        // shard's single-threaded runtime). So a copy whose files are
        // damaged is served around by the searches that do not touch it,
        // and refused by the search that does. The verdict is the same
        // either way: the client never gets a partial answer from the
        // damaged copy.
        for damage in ["corrupt-graph", "missing-dir"] {
            let dir = tempfile::tempdir().unwrap();
            let shards = routed_index_complete(dir.path()).await;
            let router = shards.router("rs").expect("router");
            let picked = router.assign(&cluster_vec(0));
            let unsearched = 1 - picked;
            assert_eq!(
                router.assign(&cluster_vec(1)),
                unsearched,
                "two clusters, two shards"
            );
            let vdir = dir
                .path()
                .join(format!("shard-{unsearched}"))
                .join("vindex-rs");
            match damage {
                "corrupt-graph" => {
                    for g in walk(&vdir).into_iter().filter(|p| p.ends_with("graph.vmn")) {
                        std::fs::write(&g, b"not a graph").unwrap();
                    }
                }
                _ => std::fs::remove_dir_all(&vdir).unwrap(),
            }
            shards
                .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 1)
                .await
                .unwrap_or_else(|e| {
                    panic!("{damage} on shard {unsearched}: the search that does not touch it serves, got {e:?}")
                });
            assert_eq!(
                shards.payload_index_loaded(unsearched, "rs").await,
                None,
                "the probe opened the damaged copy"
            );
            let outcome = shards
                .vsearch_with_probe("rs", cluster_vec(1), 5, 0, 0, false, None, 1)
                .await;
            match outcome {
                Err(ShardError::IndexUnreadable { .. }) => {}
                other => {
                    panic!("{damage} on shard {unsearched}: searching it is a fault, got {other:?}")
                }
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routed_search_is_refused_when_the_copies_are_of_different_generations() {
        // The shard
        // the router does not pick holds a copy of another incarnation (a
        // drop and a create that reached it alone). Both clusters, and
        // without opening the copy taken on trust.
        for cluster in [0u64, 1] {
            let dir = tempfile::tempdir().unwrap();
            let shards = routed_index_complete(dir.path()).await;
            let router = shards.router("rs").expect("router");
            let unsearched = 1 - router.assign(&cluster_vec(cluster));
            let generation = generation_of(&shards, unsearched).await;
            replace_copy_on(
                &shards,
                unsearched,
                8,
                IndexGeneration::new(generation.get() + 1),
            )
            .await;
            let outcome = shards
                .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 1)
                .await;
            match outcome {
                Err(ShardError::IndexInconsistent { .. }) => {}
                other => panic!(
                    "cluster {cluster}, shard {unsearched} of another generation: got {other:?}"
                ),
            }
            assert_eq!(
                shards.payload_index_loaded(unsearched, "rs").await,
                None,
                "the probe answered from RAM, without opening"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routed_search_is_refused_when_the_copies_are_of_different_dimensions() {
        // The configuration half. When the router picks the copy of the
        // other dimension, that copy refuses the query; the refusal carries
        // its identity, and the verdict is still that the copies are not
        // one index, not "expected 16, got 8" (the other copy expects 8).
        for cluster in [0u64, 1] {
            let dir = tempfile::tempdir().unwrap();
            let shards = routed_index_complete(dir.path()).await;
            let router = shards.router("rs").expect("router");
            let unsearched = 1 - router.assign(&cluster_vec(cluster));
            let generation = generation_of(&shards, unsearched).await;
            replace_copy_on(&shards, unsearched, 16, generation).await;
            let outcome = shards
                .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 1)
                .await;
            match outcome {
                Err(ShardError::IndexInconsistent { .. }) => {}
                other => panic!(
                    "cluster {cluster}, shard {unsearched} of another dimension: got {other:?}"
                ),
            }
            let other_cluster = 1 - cluster;
            let outcome = shards
                .vsearch_with_probe("rs", cluster_vec(other_cluster), 5, 0, 0, false, None, 1)
                .await;
            match outcome {
                Err(ShardError::IndexInconsistent { .. }) => {}
                other => panic!(
                    "cluster {other_cluster} searched on the copy of another dimension: got {other:?}"
                ),
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_full_fan_out_is_refused_when_the_copies_are_of_different_generations() {
        // With every shard searched no probe ran and
        // copies of different incarnations were merged in silence. Every
        // answer carries its copy's identity now, and the verdict compares
        // them whether or not the search was routed.
        let dir = tempfile::tempdir().unwrap();
        let shards = routed_index_complete(dir.path()).await;
        let generation = generation_of(&shards, 1).await;
        replace_copy_on(&shards, 1, 8, IndexGeneration::new(generation.get() + 1)).await;
        let outcome = shards
            .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 0)
            .await;
        match outcome {
            Err(ShardError::IndexInconsistent { .. }) => {}
            other => panic!("a fan-out over two incarnations: got {other:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hits_of_one_incarnation_are_never_certified_by_probes_of_another() {
        // The answer carries the identity of the copy that produced its
        // hits. Read after the search instead, a drop and a create
        // between the two would leave probes that agree with each other
        // and hits from an index that no longer exists. Here the probes
        // see the new incarnation; they differ, and the search is run
        // again over the new one, never answered with the old hits.
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        // A private index name: the gate is keyed by it, and the other
        // tests' searches of "rs" in this binary must not enter it.
        let dir = tempfile::tempdir().unwrap();
        let shards = Arc::new(routed_index_named(dir.path(), "rs-gate").await);
        arm_search_gate_at(SearchFailpoint::CoordinatorHoldsBeforeProbe, "rs-gate");
        let searching = {
            let shards = Arc::clone(&shards);
            tokio::spawn(async move {
                shards
                    .vsearch_with_probe("rs-gate", cluster_vec(0), 5, 0, 0, false, None, 1)
                    .await
            })
        };
        wait_search_reached(SearchFailpoint::CoordinatorHoldsBeforeProbe, "rs-gate").await;
        // The searched shard has answered from incarnation A. Replace the
        // index under the name: incarnation B, with ids of its own.
        shards.vindex_drop("rs-gate", 0).await.expect("drop");
        shards
            .vindex_create("rs-gate", 8, 4, 1)
            .await
            .expect("create");
        for id in 0..40u64 {
            shards
                .vset("rs-gate", 1000 + id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        release_search_gate_at(SearchFailpoint::CoordinatorHoldsBeforeProbe, "rs-gate");
        let hits = searching.await.unwrap().expect("asked again").hits;
        assert_eq!(hits.len(), 5);
        assert!(
            hits.iter().all(|hit| hit.0 >= 1000),
            "hits of the dropped incarnation: {hits:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_index_leaves_no_identity_behind() {
        // The identity kept from an eviction is cleared
        // by the drop, or a probe would answer "present" for an index the
        // registry no longer lists.
        let dir = tempfile::tempdir().unwrap();
        let shards = routed_index_complete(dir.path()).await;
        for shard in 0..2 {
            assert!(matches!(
                shards
                    .call(shard, ShardReq::VindexIdentity { name: "rs".into() })
                    .await
                    .unwrap(),
                ShardResp::VindexIdentity(IdentityAnswer::Present(_))
            ));
        }
        shards.vindex_drop("rs", 0).await.expect("drop");
        for shard in 0..2 {
            assert!(
                matches!(
                    shards
                        .call(shard, ShardReq::VindexIdentity { name: "rs".into() })
                        .await
                        .unwrap(),
                    ShardResp::VindexIdentity(IdentityAnswer::Absent)
                ),
                "shard {shard} still answers an identity for a dropped index"
            );
        }
    }

    /// Write shard `shard_dir`'s registry in the `SVI2` shape, which records
    /// no generation: what a store from before generations holds.
    fn write_legacy_registry(shard_dir: &std::path::Path, dim: u32) {
        write_legacy_registry_named(shard_dir, "rs", dim);
    }

    /// Put a store's router sidecar in the shape a pre-generation build would
    /// have written: the registry saying LEGACY and the sidecar naming an
    /// incarnation is a pairing no version of skeg produces, and a fixture
    /// that builds one is testing a state that cannot happen.
    pub(crate) fn make_sidecar_legacy(root: &std::path::Path, name: &str) {
        let path = crate::router::router_path(root, name);
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let mut bytes = bytes;
        // V2 only: a V1 file already names no incarnation, and zeroing bytes
        // 24..40 of one would be overwriting its first four centroids.
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            2,
            "this fixture rewrites a V2 sidecar"
        );
        // The generation is the 16 bytes after the epoch; zero it and re-seal.
        bytes[24..40].copy_from_slice(&0u128.to_le_bytes());
        let n = bytes.len();
        let crc = crc32c::crc32c(&bytes[..n - 4]);
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
    }

    /// [`write_legacy_registry`] for a name of the caller's choosing.
    pub(crate) fn write_legacy_registry_named(shard_dir: &std::path::Path, name: &str, dim: u32) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"SVI2");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&dim.to_le_bytes());
        bytes.push(
            skeg_vector::QuantKind::TurboQuant { bits: 2 }
                .to_wire()
                .unwrap(),
        );
        std::fs::write(shard_dir.join("vindexes.registry"), bytes).unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_index_from_before_generations_is_never_merged_across_shards() {
        // `LEGACY` is the value a pre-generation registry reads as, not an
        // incarnation, and two such copies cannot be told apart. Searching
        // both avoids an omission but does not prove they are one index, so
        // the full fan-out is refused as well; a legacy copy next to a
        // generational one is two indexes.
        let dir = tempfile::tempdir().unwrap();
        drop(routed_index_complete(dir.path()).await);
        for shard in 0..2 {
            write_legacy_registry(&dir.path().join(format!("shard-{shard}")), 8);
        }
        make_sidecar_legacy(dir.path(), "rs");
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        for cluster in [0u64, 1] {
            let outcome = shards
                .vsearch_with_probe("rs", cluster_vec(cluster), 5, 0, 0, false, None, 1)
                .await;
            match outcome {
                Err(ShardError::IndexPredatesGenerations { .. }) => {}
                other => {
                    panic!("cluster {cluster}: a routed search of a legacy index, got {other:?}")
                }
            }
        }
        let outcome = shards
            .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 0)
            .await;
        match outcome {
            Err(ShardError::IndexPredatesGenerations { .. }) => {}
            other => panic!("a full fan-out over two legacy copies: got {other:?}"),
        }
        // One shard's copy recorded with a generation, the other not: two
        // indexes under one name. Made offline - re-creating a copy needs a
        // writable open, which a store holding a legacy copy is refused - so
        // it meets the open, which refuses a routed index its registries
        // describe differently before any search can merge the two.
        shards.shutdown().await.unwrap();
        let sdir = dir.path().join("shard-1");
        let entry = crate::shard::registry::read_registry(&sdir)
            .unwrap()
            .remove(0);
        crate::shard::registry::write_registry(
            &sdir,
            &[(
                entry.name.as_str(),
                entry.dim,
                entry.kind.unwrap_or(4),
                mint_generation(),
                entry.contract.as_ref(),
            )],
        )
        .unwrap();
        let Err(e) = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        ) else {
            panic!("legacy next to generational opened as one routed index");
        };
        assert!(e.to_string().contains("described differently"), "{e}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_routed_search_reports_the_probe_it_paid_for_and_a_fan_out_none() {
        let dir = tempfile::tempdir().unwrap();
        let shards = routed_index_complete(dir.path()).await;
        let (_, routed) = shards
            .vsearch_explained("rs", cluster_vec(0), 5, 0, 0, false, None, 1, true)
            .await
            .unwrap();
        assert_eq!(
            routed.probe.shards, 1,
            "a routed search asks the shard it did not search"
        );
        let (_, fan_out) = shards
            .vsearch_explained("rs", cluster_vec(0), 5, 0, 0, false, None, 0, true)
            .await
            .unwrap();
        assert_eq!(
            fan_out.probe,
            ProbeCost::default(),
            "a full fan-out has nothing to prove"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_flat_index_cannot_be_evicted() {
        // A flat index is in no registry and cannot
        // be reopened, so "evicting" it destroyed it, and its identity
        // went on answering "present" for an index that no longer was.
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("flat", 8, 4, 0).await.unwrap();
        shards
            .vset("flat", 1, cluster_vec(1), 0, None, None)
            .await
            .unwrap();
        let refused = shards.control_handle().evict(0, "flat").await;
        assert!(
            matches!(refused, Err(ShardError::InvalidRequest(ref m)) if m.contains("cannot be evicted")),
            "{refused:?}"
        );
        let hits = shards
            .vsearch_with_probe("flat", cluster_vec(1), 5, 0, 0, false, None, 0)
            .await
            .expect("still served");
        assert_eq!(hits.len(), 1, "the row is still there");
        // And once dropped, the catalogue no longer answers for it.
        shards.vindex_drop("flat", 0).await.expect("drop");
        for shard in 0..2 {
            assert!(matches!(
                shards
                    .call(
                        shard,
                        ShardReq::VindexIdentity {
                            name: "flat".into()
                        }
                    )
                    .await
                    .unwrap(),
                ShardResp::VindexIdentity(IdentityAnswer::Absent)
            ));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_legacy_index_searched_with_the_wrong_dimension_is_the_indexs_fault() {
        // Two legacy copies are the index's fault
        // whatever the request, and a server fault ranks above the
        // request's own refusal, as everywhere else in the verdict.
        let dir = tempfile::tempdir().unwrap();
        drop(routed_index_complete(dir.path()).await);
        for shard in 0..2 {
            write_legacy_registry(&dir.path().join(format!("shard-{shard}")), 8);
        }
        make_sidecar_legacy(dir.path(), "rs");
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        let outcome = shards
            .vsearch_with_probe("rs", vec![1.0; 3], 5, 0, 0, false, None, 1)
            .await;
        assert!(
            matches!(outcome, Err(ShardError::IndexPredatesGenerations { .. })),
            "{outcome:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_legacy_index_on_one_shard_has_nothing_to_compare_and_is_served() {
        // The rule bites only where there are copies to compare: a store
        // with one shard (the common one) is searched as before - read-only,
        // the only way such a store opens.
        let dir = tempfile::tempdir().unwrap();
        {
            let shards = ShardSet::open_mode_with_workers(
                dir.path(),
                1,
                false,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                1,
            )
            .unwrap();
            shards.vindex_create("rs", 8, 4, 1).await.unwrap();
            for id in 0..50u64 {
                shards
                    .vset("rs", id, cluster_vec(id), 0, None, None)
                    .await
                    .unwrap();
            }
        }
        write_legacy_registry(&dir.path().join("shard-0"), 8);
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            1,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        let hits = shards
            .vsearch_with_probe("rs", cluster_vec(0), 5, 0, 0, false, None, 0)
            .await
            .expect("one legacy copy is served");
        assert_eq!(hits.len(), 5);
    }

    /// One shard with a search pool, so a walk runs on the pool thread and
    /// can wait with the index's write lock held.
    fn one_pooled_shard(dir: &std::path::Path) -> Arc<ShardSet> {
        Arc::new(
            ShardSet::open_mode_with_workers(
                dir,
                1,
                false,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                1,
            )
            .unwrap(),
        )
    }

    /// The resident bytes of `name` on shard 0, as the inventory reports
    /// them, with the row's busy flag.
    async fn resident_of(shards: &ShardSet, name: &str) -> (usize, bool) {
        // Bounded: a regression that made the stats take the index's lock
        // would otherwise hang the test behind a waiting walk instead of
        // failing it.
        let stats = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            shards.control_handle().open_indices(),
        )
        .await
        .expect("the stats answered without waiting on any index")
        .unwrap();
        let row = stats
            .iter()
            .find(|s| s.index == name)
            .unwrap_or_else(|| panic!("'{name}' is an open index: {stats:?}"));
        (row.resident_bytes, row.busy)
    }

    /// A search waiting on the pool thread; awaited after its gate is released.
    type ParkedWalk = tokio::task::JoinHandle<Result<crate::shard::PayloadAnswer, ShardError>>;

    /// Park a search of `name` on the pool thread with the index's write
    /// lock held; returns the task to await after the gate is released.
    fn park_a_walk(shards: &Arc<ShardSet>, name: &'static str) -> ParkedWalk {
        crate::failpoint::arm_search_gate_at(
            crate::failpoint::SearchFailpoint::WalkHoldsTheIndexLock,
            name,
        );
        let shards = Arc::clone(shards);
        tokio::spawn(async move {
            shards
                .vsearch_with_probe(name, cluster_vec(0), 5, 0, 0, false, None, 0)
                .await
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_index_in_use_is_counted_busy_and_evicted_only_once_free() {
        // A search walk holds the index's write lock for its whole
        // duration, on the pool thread. While it does: the stats must
        // report the index, counted at its full size and marked busy; an
        // eviction must answer Busy and touch nothing, because "evicted"
        // means the RAM is free and the RAM of a copy a search holds is
        // not; and the shard must go on answering everything else. No
        // stats are read before the walk is waiting, so the FIRST row this
        // test ever reads is the busy one: it must equal what a free read
        // gives once the walk is released, which a mirror stuck at the
        // index's creation would not.
        use crate::failpoint::{SearchFailpoint, release_search_gate_at, wait_search_reached};
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        let shards = one_pooled_shard(dir.path());
        shards.vindex_create("lk", 8, 4, 1).await.unwrap();
        for id in 0..50u64 {
            shards
                .vset("lk", id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        shards
            .set(b"kv", b"alive", Durability::Kernel)
            .await
            .unwrap();
        let ctl = shards.control_handle();
        let searching = park_a_walk(&shards, "lk");
        wait_search_reached(SearchFailpoint::WalkHoldsTheIndexLock, "lk").await;
        let bound = Duration::from_secs(2);
        // Counted, busy, not evictable this tick: the first read ever.
        let stats = tokio::time::timeout(bound, ctl.open_indices())
            .await
            .expect("index stats answered while the walk held the lock")
            .unwrap();
        let row = stats
            .iter()
            .find(|s| s.index == "lk")
            .expect("an index in use is still an open index");
        assert!(row.busy && !row.evictable, "{row:?}");
        // An independent truth the busy row must carry: the rows inserted
        // since the index was created, which a mirror that stopped at the
        // creation would not know (a busy read equal to a free read is not
        // enough on its own: a mirror that never moves passes that).
        assert_eq!(row.vectors, 50, "{row:?}");
        let busy_bytes = row.resident_bytes;
        assert_eq!(
            tokio::time::timeout(bound, ctl.total_resident_bytes())
                .await
                .unwrap()
                .unwrap(),
            busy_bytes
        );
        // Busy, and nothing touched: the copy stays resident, so no
        // request reopens a second one beside it.
        let evicted = tokio::time::timeout(bound, ctl.evict(0, "lk"))
            .await
            .expect("the eviction answered while the walk held the lock");
        assert!(matches!(evicted, Err(ShardError::Busy)), "{evicted:?}");
        assert!(
            resident_of(&shards, "lk").await.1,
            "a Busy eviction leaves the copy resident, and in use"
        );
        let alive = tokio::time::timeout(bound, shards.get(b"kv"))
            .await
            .expect("a KV read on the shard answered while the walk held the lock")
            .unwrap();
        assert_eq!(alive.as_deref(), Some(&b"alive"[..]));
        release_search_gate_at(SearchFailpoint::WalkHoldsTheIndexLock, "lk");
        let hits = searching
            .await
            .unwrap()
            .expect("the waiting search completes");
        assert_eq!(hits.len(), 5);
        let (free_bytes, busy) = resident_of(&shards, "lk").await;
        assert!(!busy);
        assert!(free_bytes > 0, "the index holds RAM");
        assert_eq!(
            busy_bytes, free_bytes,
            "a first stats read while busy must count the same resident RAM as a free read"
        );
        // Free now: the eviction succeeds and the RAM is gone before the
        // next request reopens the copy.
        assert!(
            ctl.evict(0, "lk").await.unwrap(),
            "evicted once the walk let go"
        );
        assert!(
            ctl.open_indices()
                .await
                .unwrap()
                .iter()
                .all(|s| s.index != "lk"),
            "an evicted copy is not an open index"
        );
        assert_eq!(
            ctl.total_resident_bytes().await.unwrap(),
            0,
            "its RAM is released"
        );
        assert_eq!(
            shards.payload_index_loaded(0, "lk").await,
            None,
            "not reopened yet"
        );
        let hits = shards
            .vsearch_with_probe("lk", cluster_vec(0), 5, 0, 0, false, None, 0)
            .await
            .expect("the next search reopens the copy");
        assert_eq!(hits.len(), 5);
        assert!(
            ctl.evict(0, "lk").await.unwrap(),
            "a second eviction, free again"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_resident_mirror_follows_deletes() {
        // A mutation that is not an insert, with no stats read between the
        // two readings: deletes on a disk index add tombstones to the
        // delta, and the engine counts them. The mirror follows, and a
        // walk waiting after them reports the new value, busy.
        use crate::failpoint::{SearchFailpoint, release_search_gate_at, wait_search_reached};
        let dir = tempfile::tempdir().unwrap();
        let shards = one_pooled_shard(dir.path());
        shards.vindex_create("dl", 8, 4, 1).await.unwrap();
        for id in 0..200u64 {
            shards
                .vset("dl", id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        let (before, _) = resident_of(&shards, "dl").await;
        for id in 0..100u64 {
            shards.vdel("dl", id, 0).await.unwrap();
        }
        let (after_deletes, busy) = resident_of(&shards, "dl").await;
        assert!(!busy);
        assert_ne!(
            after_deletes, before,
            "the deletes changed what is resident and the mirror followed"
        );
        let searching = park_a_walk(&shards, "dl");
        wait_search_reached(SearchFailpoint::WalkHoldsTheIndexLock, "dl").await;
        let (while_busy, busy) = resident_of(&shards, "dl").await;
        assert!(busy);
        assert_eq!(
            while_busy, after_deletes,
            "busy reports the value after the deletes"
        );
        release_search_gate_at(SearchFailpoint::WalkHoldsTheIndexLock, "dl");
        searching.await.unwrap().unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_resident_mirror_follows_a_consolidate() {
        // Maintenance changes the resident RAM under a write guard of its
        // own (the swap at the end of the build): a consolidate folds the
        // delta into the graph. The reading after it differs from the
        // reading before, and a walk waiting after it reports the new value.
        use crate::failpoint::{SearchFailpoint, release_search_gate_at, wait_search_reached};
        let dir = tempfile::tempdir().unwrap();
        let shards = one_pooled_shard(dir.path());
        shards.vindex_create("cs", 8, 4, 1).await.unwrap();
        for id in 0..400u64 {
            shards
                .vset("cs", id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        let (with_delta, _) = resident_of(&shards, "cs").await;
        shards.vindex_consolidate("cs").await.expect("consolidate");
        let (consolidated, busy) = resident_of(&shards, "cs").await;
        assert!(!busy);
        assert_ne!(
            consolidated, with_delta,
            "the consolidate changed what is resident and the mirror followed"
        );
        let searching = park_a_walk(&shards, "cs");
        wait_search_reached(SearchFailpoint::WalkHoldsTheIndexLock, "cs").await;
        let (while_busy, busy) = resident_of(&shards, "cs").await;
        assert!(busy);
        assert_eq!(
            while_busy, consolidated,
            "busy reports the consolidated value"
        );
        release_search_gate_at(SearchFailpoint::WalkHoldsTheIndexLock, "cs");
        searching.await.unwrap().unwrap();
    }

    /// Read the index's reservation and the heap it covers under the same
    /// index lock. Process-wide totals also contain maintenance working sets,
    /// which belong to their jobs rather than to this resident index.
    async fn promise_and_resident(shards: &ShardSet, name: &str) -> (u64, u64) {
        match shards
            .call_for_test(
                0,
                ShardReq::Census {
                    name: name.to_owned(),
                },
            )
            .await
            .unwrap()
        {
            ShardResp::Census(entries) => {
                let field = |name| {
                    entries
                        .iter()
                        .find(|e| e.0 == name)
                        .expect("missing census field")
                        .1
                };
                (field("memory"), field("resident_bytes"))
            }
            _ => panic!("not a census"),
        }
    }

    fn covers(held: u64, resident: u64) -> bool {
        let chunk = crate::shard::MEMORY_CHUNK;
        resident <= held && held <= resident.div_ceil(chunk) * chunk
    }

    /// A maintenance job has its own working-set reservation. It must not
    /// be mistaken for the resident index's promise, even while the job is
    /// paused without holding the index lock.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_vector_promise_excludes_an_inflight_maintenance_reservation() {
        use crate::failpoint::{PlacementFailpoint, arm_gate_at, release_gate_at, wait_reached};
        let dir = tempfile::tempdir().unwrap();
        let shards = one_pooled_shard(dir.path());
        let name = "promise-owner";
        shards.vindex_create(name, 8, 4, 1).await.unwrap();
        for id in 0..64u64 {
            shards
                .vset(name, id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        let key = scope_key(0, name);
        arm_gate_at(PlacementFailpoint::AfterPayloadBarrier, &key);
        let fold = {
            let shards = Arc::clone(&shards);
            tokio::spawn(async move { shards.vindex_consolidate(name).await })
        };
        wait_reached(PlacementFailpoint::AfterPayloadBarrier, &key).await;
        let pair = promise_and_resident(&shards, name).await;
        let total = shards.memory().reserved_bytes();
        // Release before judging: a failed assertion must not strand the job.
        release_gate_at(PlacementFailpoint::AfterPayloadBarrier, &key);
        fold.await.unwrap().unwrap();
        shards.shutdown().await.unwrap();
        assert!(total > pair.0, "the paused job must hold separate credit");
        assert!(
            covers(pair.0, pair.1),
            "index promise includes maintenance's credit: pair={pair:?}, total={total}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_vector_promise_follows_the_heap_it_covers() {
        // Every reading is taken before any is judged, so one run shows where
        // the promise and the heap part.
        let dir = tempfile::tempdir().unwrap();
        let shards = one_pooled_shard(dir.path());
        shards.vindex_create("mp", 8, 4, 1).await.unwrap();
        for id in 0..5_000u64 {
            shards
                .vset("mp", id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        let mut seen = vec![("written", promise_and_resident(&shards, "mp").await)];
        shards.vindex_consolidate("mp").await.unwrap();
        seen.push(("consolidated", promise_and_resident(&shards, "mp").await));
        // A write charges the whole heap, so the promise is as wide as the
        // graph before the deletes shrink it.
        shards
            .vset("mp", 5_000, cluster_vec(5_000), 0, None, None)
            .await
            .unwrap();
        seen.push(("written again", promise_and_resident(&shards, "mp").await));
        for id in 0..4_500u64 {
            shards.vdel("mp", id, 0).await.unwrap();
        }
        shards.vindex_consolidate("mp").await.unwrap();
        seen.push((
            "deleted and consolidated",
            promise_and_resident(&shards, "mp").await,
        ));
        shards.shutdown().await.expect("shutdown");
        drop(shards);
        let shards = one_pooled_shard(dir.path());
        seen.push(("reopened", promise_and_resident(&shards, "mp").await));
        let parted: Vec<_> = seen
            .iter()
            .filter(|(_, (held, resident))| !covers(*held, *resident))
            .collect();
        assert!(
            parted.is_empty(),
            "(held, resident) where they part: {parted:?}"
        );
    }

    /// Census lines of `name` on shard 0 (none once it is gone) and all the
    /// governor holds.
    async fn charges(
        shards: &ShardSet,
        name: &str,
    ) -> (std::collections::BTreeMap<&'static str, u64>, u64) {
        let lines = match shards
            .call_for_test(
                0,
                ShardReq::Census {
                    name: name.to_owned(),
                },
            )
            .await
            .unwrap()
        {
            ShardResp::Census(v) => v.into_iter().map(|(k, l, _)| (k, l)).collect(),
            _ => std::collections::BTreeMap::new(),
        };
        (lines, shards.memory().reserved_bytes())
    }

    /// What a shard keeps for an index beside its engine has two holders:
    /// the catalogue entry, charged from create to drop whether the engine
    /// is open or not, and the resident entry with the engine's fixed heap,
    /// charged while the engine is open - again by a lazy reopen and by a
    /// restart, and never twice.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_index_s_entries_are_charged_by_their_holders_across_evict_reopen_and_restart() {
        let dir = tempfile::tempdir().unwrap();
        let name = "ev";
        let catalogue = crate::shard::catalogue_entry_bytes(name);
        let resident =
            crate::shard::resident_entry_bytes(name) + skeg_vector::index_fixed_heap_bytes() as u64;
        let shards = one_pooled_shard(dir.path());
        shards.vindex_create(name, 8, 4, 1).await.unwrap();
        for id in 0..50u64 {
            shards
                .vset(name, id, cluster_vec(id), 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate(name).await.unwrap();
        let mut seen = vec![("made", charges(&shards, name).await)];
        let ctl = shards.control_handle();
        for (evicted, reopened) in [("evicted", "reopened"), ("evicted again", "reopened again")] {
            assert!(ctl.evict(0, name).await.unwrap(), "fixture: was resident");
            seen.push((evicted, charges(&shards, name).await));
            shards
                .vsearch(name, cluster_vec(1), 5, 0, 0, false, None)
                .await
                .unwrap();
            seen.push((reopened, charges(&shards, name).await));
        }
        shards.shutdown().await.unwrap();
        drop(shards);
        let shards = one_pooled_shard(dir.path());
        seen.push(("restarted", charges(&shards, name).await));
        shards.vindex_drop(name, 0).await.unwrap();
        seen.push(("dropped", charges(&shards, name).await));

        let wrong: Vec<_> = seen
            .iter()
            .filter(|(phase, (lines, reserved))| {
                let line = |k| lines.get(k).copied().unwrap_or(0);
                match *phase {
                    "dropped" => !lines.is_empty() || *reserved != 0,
                    p if p.starts_with("evicted") => {
                        line("catalogue_memory") != catalogue
                            || line("catalog_memory") != 0
                            || *reserved != catalogue
                    }
                    _ => {
                        line("catalogue_memory") != catalogue
                            || line("catalog_memory") != resident
                            || *reserved
                                != catalogue + resident + line("memory") + line("payload_memory")
                    }
                }
            })
            .collect();
        assert!(
            wrong.is_empty(),
            "catalogue {catalogue}, resident {resident}; wrong phases: {wrong:#?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_inventory_is_an_error_when_a_shard_cannot_answer() {
        // `open_indices` accepted only the answers
        // that came back, so a shard that could not answer was an empty
        // shard, and the resident total a memory policy budgets against
        // was smaller than the truth by whatever that shard held.
        let dir = tempfile::tempdir().unwrap();
        let shards = one_pooled_shard(dir.path());
        shards.vindex_create("sh", 8, 4, 1).await.unwrap();
        shards
            .vset("sh", 1, cluster_vec(1), 0, None, None)
            .await
            .unwrap();
        let ctl = shards.control_handle();
        assert!(ctl.total_resident_bytes().await.unwrap() > 0);
        shards.shutdown().await.expect("shutdown");
        assert!(
            matches!(ctl.open_indices().await, Err(ShardError::Unavailable)),
            "a shard that cannot answer is not an empty shard"
        );
        assert!(matches!(
            ctl.total_resident_bytes().await,
            Err(ShardError::Unavailable)
        ));
    }

    fn walk(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    out.extend(walk(&path));
                } else {
                    out.push(path);
                }
            }
        }
        out
    }
}
