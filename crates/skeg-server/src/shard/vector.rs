//! The vector data path on a shard set: `vset` and `vmset` with their disk
//! quota, `vget`, `vdel`, `vsearch` with its probe variant, and the graph
//! sample a benchmark uses to report placement.
//!
//! Split out of the `ShardSet` impl; these are the same methods on the same
//! type. This group receives no calls from the rest of the impl - it is the
//! top of the call graph, orchestrating placement, tenant scoping and the
//! per-shard workers beneath it.

use bytes::Bytes;
use tokio::sync::oneshot;

use crate::payload::Filter;

use super::{
    ShardError, ShardMsg, ShardReq, ShardResp, ShardSearchStats, ShardSet, VMSET_INFLIGHT,
    probe_default, shard_for, vmset_inflight,
};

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
        // It used to delete first, on the reasoning that set-then-delete would
        // duplicate under a same-id race. That race is now impossible: the
        // stripe lock below serialises the whole span for this id. What
        // delete-first cost instead was durability - a VSET that failed for
        // ANY reason (quota, WAL I/O, a missing index, an unavailable shard)
        // returned an error with the previously acknowledged version already
        // deleted. A refused write that destroys the value it was overwriting
        // is worse than either outcome a client can plan for. Reproduced
        // deterministically in tests/semantic_overwrite.rs.
        //
        // `reshard` already writes then deletes, for exactly this reason: a
        // duplicate is recoverable (the search path dedups, and the owner map
        // says which copy is live) and a hole is not.
        if let Some(router) = self.router(name) {
            // THE PLACEMENT AUTHORITY, taken FIRST and held to the map commit
            // below. Everything between is one decision: which shard owns this
            // row, and the record that says so. A rebuild publishing in the
            // middle of it used to leave the record behind and the write
            // unreadable (SD1).
            //
            // Above the stripe, always: this is where the owner map gets built
            // if it is cold, and that needs the exclusive lock. Taking the
            // stripe first - which is what this did - means holding it across
            // a scan of every shard.
            let placement = self.placement_shared(name).await?;
            // Serialise the whole read-delete-set-record span against a
            // concurrent routed vset/vdel on the SAME id (review finding).
            let _stripe = self.owner_stripe(name, id).lock().await;
            // A wrong-length vector reaches the router BEFORE any shard worker
            // validates the dim; Router::assign would assert and, under
            // panic=abort, kill the whole process for every tenant. Reject it
            // as a clean error here (found by the security review, C1).
            if vector.len() != router.dim {
                return Err(ShardError::InvalidRequest(format!(
                    "vector has {} dims, index has {}",
                    vector.len(),
                    router.dim
                )));
            }
            let owner = router.assign(&vector);
            let old = self.owner_entry_at(&placement, name, id);
            // Allocated UNDER THE STRIPE, and floored by the version the map
            // already records for this row: strictly greater than every copy
            // that exists, so the write cannot lose to one of them.
            let version = self.next_version(name, old.map_or(0, |(_, _, v)| v));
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
            match self.call(owner, req).await? {
                // Nothing has been removed yet, so a refusal here leaves the
                // committed version exactly where it was.
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                ShardResp::Done => {}
                _ => return Err(ShardError::Unavailable),
            }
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
                            .call(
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
            return Ok(());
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
            set.spawn(async move {
                let _inflight = vmset_inflight::Guard::enter();
                (
                    i,
                    this.vset_with_disk_limit(
                        &name, id, vector, tenant, limit, disk_limit, payload,
                    )
                    .await,
                )
            });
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
        // ONE placement authority for the whole delete. This used to read the
        // owner map FOUR times - shard, version, replica slot, and the removal
        // - each an independent acquisition with shard round trips between
        // them, and a rebuild publishing in any of those gaps made the delete
        // address a shard the row had already left: `Existed(false)` to the
        // client, the entry never removed, and the row still live and
        // searchable (SD2, audit 18).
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
        // WAL record, no tombstone (P0-B, audit 16).
        let known = self.owner_entry_at(&placement, name, id).map(|(_, _, v)| v);
        let version = known.map(|known| self.next_version(name, known));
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
            // entry: that would leave a resurrectable ghost (review finding).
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
    ) -> Result<Vec<(u64, f32, Option<Bytes>)>, ShardError> {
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

    /// [`vsearch`](Self::vsearch) with an explicit probe width. With a
    /// semantic router and `probe > 0`, an UNFILTERED search asks only the
    /// `probe` shards whose centroids are nearest the query - the measured
    /// coverage ceiling at probe 2 on the real corpus is 0,9965. A
    /// filtered search always fans out to every shard: the filter's matches
    /// are orthogonal to semantics and can live anywhere. `probe = 0` (or no
    /// router) keeps the full fan-out.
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
    ) -> Result<Vec<(u64, f32, Option<Bytes>)>, ShardError> {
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
        .map(|(hits, _)| hits)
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
    ) -> Result<(Vec<(u64, f32, Option<Bytes>)>, SearchExplain), ShardError> {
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
    ) -> Result<(Vec<(u64, f32, Option<Bytes>)>, SearchExplain), ShardError> {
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
        let targets: Vec<usize> = match (&filter, probe, self.router(name)) {
            (None, p, Some(router)) if p > 0 && p < self.inner.n => {
                let cn = |v: &[f32]| {
                    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                    v.iter().map(|x| x / n).collect::<Vec<f32>>()
                };
                let qn = cn(&query);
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
        // before any reply is awaited - measured: with the worker parked and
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
        let mut pending = Vec::with_capacity(targets.len());
        for &shard in &targets {
            let sender = self.sender(shard)?;
            let (tx, rx) = oneshot::channel();
            let req = ShardReq::Vsearch {
                name: name.to_owned(),
                query: query.clone(),
                k,
                l_search,
                tenant,
                want_payload,
                filter: filter.clone(),
                explain,
            };
            match tokio::time::timeout_at(deadline, sender.send(ShardMsg { req, reply: tx })).await
            {
                Ok(sent) => sent.map_err(|_| ShardError::Unavailable)?,
                Err(_) => return Err(expired(shard, "accept")),
            }
            pending.push((shard, rx));
        }
        // Hits carry the shard that produced them, so the dedup below can
        // prefer the COMMITTED copy rather than the best-scoring one.
        // (id, cosine, payload, answering shard, version)
        let mut merged: Vec<(u64, f32, Option<Bytes>, usize, u64)> = Vec::new();
        let mut per_shard: Vec<(usize, ShardSearchStats)> = Vec::new();
        let mut first_err = None;
        // Same deadline on the replies. Fail closed on expiry, for the reason
        // written below the loop: a top-k missing one shard is a wrong answer
        // that cannot be recognised as one.
        for (shard, rx) in pending {
            let reply = match tokio::time::timeout_at(deadline, rx).await {
                Ok(reply) => reply.map_err(|_| ShardError::Unavailable)?,
                Err(_) => return Err(expired(shard, "answer")),
            };
            match reply {
                ShardResp::Vsearch(hits, stats) => {
                    merged.extend(hits.into_iter().map(|(id, s, p, v)| (id, s, p, shard, v)));
                    if let Some(stats) = stats {
                        per_shard.push((shard, stats));
                    }
                }
                ShardResp::Err(e) => {
                    first_err.get_or_insert(e);
                }
                _ => return Err(ShardError::Unavailable),
            }
        }
        // FAIL-CLOSED: any shard failing fails the search.
        //
        // It used to surface an error only when the merged set came back
        // EMPTY, so a shard that failed while others returned hits produced a
        // shorter top-k that looks exactly like a complete one. The client
        // cannot tell the difference - not from the shape of the answer, not
        // from the scores, not from the count, since k is a maximum and a
        // genuine query can legitimately return fewer. An incomplete top-k is
        // not a slightly worse answer; it is a wrong answer that cannot be
        // recognised as one, and it silently corrupts anything built on top:
        // a RAG context missing its best passage, a dedup that misses the
        // duplicate, a recommendation that omits the obvious.
        //
        // Consistency over availability, deliberately. A best-effort mode is
        // a reasonable thing to want, but it has to be an explicit contract
        // that says so in the response - at minimum a partial flag and which
        // shards failed - not a silent default.
        if let Some(e) = first_err {
            return Err(ShardError::Storage(e));
        }
        let t_merge = std::time::Instant::now();
        // Dedup by id, preferring the copy the OWNER MAP calls live.
        //
        // Best-score-wins was not enough. A duplicate exists on purpose
        // (boundary overlap) and by accident (a crash mid-move, or a cleanup
        // that failed after an overwrite committed on the new shard), and in
        // the accidental case the two copies hold DIFFERENT vectors: the old
        // one and the new one. A query resembling the old vector then scores
        // the stale copy higher, and best-score-wins hands back the value the
        // write replaced - with a confident score. That is the same shape as
        // the stale-vector defects: a wrong answer that looks certain.
        //
        // The owner map is what VGET routes by, so preferring it also makes
        // search and point reads agree, which they otherwise would not.
        //
        // Read WITHOUT the placement authority, deliberately: see
        // `owner_primaries_unsynchronised` and
        // `docs/adr-placement-authority.md`.
        let owner_of = self.owner_primaries_unsynchronised(name, merged.iter().map(|h| h.0));
        merged.sort_unstable_by(|a, b| {
            let live = |h: &(u64, f32, Option<Bytes>, usize, u64)| {
                owner_of
                    .as_ref()
                    .and_then(|m| m.get(&h.0))
                    .is_some_and(|&p| usize::from(p) == h.3)
            };
            // NEWEST COPY FIRST, by the version each shard reported for the
            // row it answered with. The owner map was the only tie-break here
            // and it is derived state: when it is the thing that is stale -
            // a restart mid-reshard, a rebuild that has not run yet - it
            // points at the copy an overwrite replaced, and search then agrees
            // with the point read on the wrong value.
            //
            // The version is read on the shard that holds the row, but AFTER
            // the walk and under a separate lock, so it is the shard's current
            // version and not necessarily the version of the copy that
            // produced the hit: a write landing in between reports the newer
            // one. That decides which SHARD wins the merge for an id, never
            // which id is returned, and it errs towards the shard that has
            // just been written - which is the one a point read would pick.
            // What it is not is a snapshot.
            //
            // The map still decides what the version cannot: a boundary
            // replica is the SAME copy in a second place, same version, and
            // the primary is the one to return.
            b.4.cmp(&a.4)
                .then_with(|| live(b).cmp(&live(a)))
                // Then by score, as before.
                .then_with(|| b.1.total_cmp(&a.1))
        });
        let mut seen = ahash::AHashSet::new();
        merged.retain(|&(id, _, _, _, _)| seen.insert(id));
        // Scores decide the ranking, so restore that order once one hit per
        // id survives: the pass above only chose WHICH copy of an id to keep.
        merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        merged.truncate(k);
        let merged: Vec<(u64, f32, Option<Bytes>)> = merged
            .into_iter()
            .map(|(id, s, p, _, _)| (id, s, p))
            .collect();
        let merge_ns = t_merge.elapsed().as_nanos() as u64;
        // Shard 0 by convention: a scattered op belongs to no single shard.
        skeg_telemetry::record_op(skeg_telemetry::Op::VSearch, 0, started.elapsed());
        let explained = SearchExplain {
            shards: per_shard,
            merge_ns,
            wall_ns: started.elapsed().as_nanos() as u64,
        };
        Ok((merged, explained))
    }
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
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use skeg_core::Durability;
    use tempfile::TempDir;

    use super::*;
    use crate::shard::tests::{
        QUOTA_DIM, all_ok, filt, flt, ids_of, open_one, payload_of, quota_row, tvec,
    };
    use crate::shard::{IndexStat, scope_key};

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
        shards.vindex_create("p", 4, 0, 1).await.unwrap();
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

    /// The client-reachable half of the same defect: `SKEG.VDEL` on a flat
    /// vindex with an id nobody ever inserted. Every routed delete carries a
    /// real version, so this used to allocate a dead row per call - unbounded
    /// growth from one command, and the reported RAM counted live rows only,
    /// so nothing anywhere showed it.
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
        let before = reported(&shards.control_handle().open_indices().await);

        for id in 0..N {
            assert!(!shards.vdel("f", 1_000_000 + id, 0).await.unwrap());
        }
        let after = reported(&shards.control_handle().open_indices().await);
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
            shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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
            shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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
            shards.vindex_create_scoped(&scoped, 4, 0, 1).await.unwrap();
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
            shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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
            shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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
            shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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
            shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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
        shards.vindex_create("idx", 4, 0, 1).await.unwrap();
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

    /// The plain-query equivalence above misses the two branches where the
    /// pooled and inline routes used to be written separately: the payload
    /// index rebuild that a filter triggers, and the payload fetch. Those are
    /// exactly where a fix applied to one route and not the other would hide,
    /// because a dev run has `workers == 0` and production does not.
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

    /// A DROP credited what each shard PHYSICALLY held, and a routed index
    /// keeps a second physical copy of every boundary row - so dropping one
    /// gave back more slots than the tenant ever spent, `sub` saturated at
    /// zero, and the tenant could then write a WHOLE `max_vectors` on top of
    /// what it already held, until the next restart.
    ///
    /// Measured on this fixture before the fix: 70 logical rows counted, 59
    /// replicas, 0 counted after the drop against 10 rows still on disk, then
    /// 100 more writes accepted for 110 held under a limit of 100. The whole
    /// sequence is client-reachable: create, reshard, overlap, drop.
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
    /// A CONTROL, green before the fix as well as after, and green for the
    /// wrong reason today: the same over-credit the test above is about
    /// saturates at zero, which happens to be the right answer here. What it
    /// guards is the fix - stop the shards crediting a routed index and the
    /// erase leaves the tenant counted at 65 unless the coordinator zeroes
    /// it, which is the opposite error and just as wrong.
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
                .iter()
                .any(|s| s.index == "ev" && s.evictable),
            "index is resident and evictable before eviction"
        );

        // Evict frees it on every shard that held it.
        assert!(ctl.evict(0, "ev").await.unwrap());
        assert!(
            ctl.open_indices().await.iter().all(|s| s.index != "ev"),
            "evicted index must not be resident"
        );
        // Evicting again is a no-op (already gone everywhere).
        assert!(!ctl.evict(0, "ev").await.unwrap());

        // Next search lazily reopens it; results match the pre-evict ones.
        let after = ids(&shards.vsearch("ev", q, 5, 0, 0, false, None).await.unwrap());
        assert_eq!(before, after, "lazy reopen returns the same results");
        assert!(
            ctl.open_indices().await.iter().any(|s| s.index == "ev"),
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
            shards.vindex_create("persist", 64, 0, 1).await.unwrap();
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
    /// for the duration of the rebuild.
    ///
    /// The idle path already builds off-thread via `off_thread_maintenance`
    /// (brief write lock for begin, `spawn_blocking` for the build, brief lock
    /// for finish). The explicit command instead called
    /// `arc.write().backend.consolidate()`, holding the per-vindex write lock
    /// for the WHOLE rebuild: every query to that vindex queued behind it. On a
    /// public service taking nightly updates that is minutes of stalled reads.
    ///
    /// Timing-based on purpose: the property under test IS "reads proceed while
    /// the build runs", and there is no way to observe that structurally from
    /// outside. The margin is wide (a search must be at least 5x faster than the
    /// consolidate) so it does not flake on a loaded machine.
    #[tokio::test]
    async fn explicit_consolidate_does_not_block_reads() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("idx", 64, 0, 1).await.unwrap(); // disk
        // Enough vectors that the rebuild is measurably slower than a search.
        for id in 0u64..4000 {
            shards
                .vset("idx", id, tvec(id + 1), 0, None, None)
                .await
                .unwrap();
        }

        let reader = {
            let s = shards.clone();
            tokio::spawn(async move {
                let mut worst = std::time::Duration::ZERO;
                for i in 0..40u64 {
                    let t = std::time::Instant::now();
                    s.vsearch("idx", tvec(i * 7 + 1), 5, 0, 0, false, None)
                        .await
                        .unwrap();
                    worst = worst.max(t.elapsed());
                    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                }
                worst
            })
        };

        let t0 = std::time::Instant::now();
        shards.vindex_consolidate("idx").await.unwrap();
        let consolidate = t0.elapsed();
        let worst_read = reader.await.unwrap();

        assert!(
            worst_read * 5 < consolidate,
            "a read waited {worst_read:?} while the consolidate took \
             {consolidate:?}: the write lock is held for the whole rebuild"
        );

        // and the result must stay correct
        let hits = shards
            .vsearch("idx", tvec(90), 5, 0, 0, false, None)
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
            shards.vindex_create("persist", 64, 0, 1).await.unwrap(); // disk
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
        shards.vindex_create("idx", 64, 0, 1).await.unwrap(); // f32, disk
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
            shards.vindex_create("persist", 64, 0, 1).await.unwrap(); // disk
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
}
