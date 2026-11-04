// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A tenant as the shard set sees it: the scoped view, its cache and disk
//! accounting, erasure by tenant or by prefix, and the reclaim that follows.
//!
//! Split out of the `ShardSet` impl; these are the same methods on the same
//! type. Measured before the cut: no other method of the impl calls into
//! this group - the earlier count of thirty was comments and field accesses,
//! not calls.

use skeg_core::Durability;

use super::{ShardError, ShardReq, ShardResp, ShardSet, ShardTenantView, scope_key};

impl ShardSet {
    /// Scope KV operations to `tenant` for per-tenant cache accounting.
    ///
    /// Mirrors [`skeg_core::VLog::tenant`] at the shard-set level: a zero-cost
    /// view that routes every `get/set/mget` with the tenant id, so the shard's
    /// `VLog` charges cache residency to `tenant` instead of the unscoped `0`.
    #[must_use]
    pub fn tenant(&self, tenant: u128) -> ShardTenantView<'_> {
        ShardTenantView {
            shards: self,
            tenant,
            disk_limit: None,
        }
    }

    /// Bytes of hot-key cache charged to `tenant`, summed across every shard.
    ///
    /// # Errors
    ///
    /// Returns an error if a shard is unavailable.
    pub async fn tenant_cache_bytes(&self, tenant: u128) -> Result<usize, ShardError> {
        let mut total = 0usize;
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::TenantCacheBytes(tenant)).await? {
                ShardResp::CacheBytes(b) => total += b,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(total)
    }

    /// Count the tenant's live KV keys across the shards. Streams the index
    /// with `for_each_key`, so nothing is materialised. Vector payload blobs
    /// are KV keys under the tenant's prefix, so they are counted too.
    ///
    /// O(whole keyspace): every shard walks its entire index. Use it for audits
    /// and post-erasure leak checks, not on a hot path.
    ///
    /// # Errors
    ///
    /// Returns an error if a shard is unavailable.
    pub async fn count_tenant_keys(&self, tenant: u128) -> Result<u64, ShardError> {
        let mut total = 0u64;
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::CountTenantKeys(tenant)).await? {
                ShardResp::Count(n) => total += n,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(total)
    }

    /// The key `TenantErase` is armed under for `tenant` on this store: the
    /// store's own, so tests removing the same tenant elsewhere are not hit.
    pub(crate) fn erase_key(&self, tenant: u128) -> String {
        format!("{:x}:{tenant:032x}", std::sync::Arc::as_ptr(&self.inner) as usize)
    }

    /// Erase every trace of `tenant`: its vindexes (payload blobs and vector
    /// quota included) and every KV key under its prefix. Returns
    /// `(vindexes_dropped, keys_deleted)` summed over the shards.
    ///
    /// A tenant's keys hash across every shard, so this fans out to all of
    /// them. It is not atomic: shards are swept in turn, and a concurrent write
    /// from the tenant being erased can land behind the sweep and survive it.
    /// Bar the tenant's traffic first if the erasure has to be final.
    ///
    /// # Errors
    ///
    /// Returns an error for tenant `0` (its keys are unscoped, so a sweep would
    /// wipe the store), or if a shard is unavailable or a delete fails.
    pub async fn erase_tenant(
        &self,
        tenant: u128,
        durability: Durability,
    ) -> Result<(u64, u64), ShardError> {
        self.writable()?;
        if tenant == 0 {
            return Err(ShardError::Storage(
                "cannot erase the anonymous tenant (0)".to_owned(),
            ));
        }
        crate::fp_at!(
            crate::failpoint::WriteFailpoint::TenantErase,
            &self.erase_key(tenant),
            Err(ShardError::Storage("failpoint: tenant erase refused".to_owned()))
        );
        let (mut vindexes, mut keys) = (0u64, 0u64);
        for shard in 0..self.inner.n {
            let req = ShardReq::EraseTenant { tenant, durability };
            match self.call(shard, req).await? {
                ShardResp::Erased {
                    vindexes: v,
                    keys: k,
                } => {
                    vindexes += v;
                    keys += k;
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        // Erasure must remove derived routers too, or centroids trained on the
        // erased vectors survive on disk. Scoped names are
        // `{tenant}::name`; drop every router under this tenant's prefix.
        //
        // The prefix comes from `scope_key`, the same helper that WRITES the
        // keys, and not from a hand-rolled `format!`. It was hand-rolled, and
        // it rendered the `u128` in decimal - `42::` - while every key carries
        // 32 hex digits of `to_le_bytes`. It matched nothing, so no non-zero
        // tenant ever lost a router and this whole block was dead. One helper
        // writes the prefix and one reads it, or they drift again.
        //
        // `scope_key(0, "")` is the empty string, which every key starts with:
        // tenant 0 returned at the top of this function, before anything here.
        debug_assert_ne!(tenant, 0, "tenant 0 is refused above; its prefix is empty");
        let prefix = scope_key(tenant, "");
        let scoped: Vec<String> = self
            .inner
            .routers
            .read()
            .keys()
            .filter(|k| k.starts_with(&prefix))
            .cloned()
            .collect();
        for name in scoped {
            self.drop_router_state(&name).await?;
        }
        // Every index this tenant had is gone, so the only number that can be
        // right is zero - and it is reached by STATING it, not by adding up
        // what each shard happened to hold. The shards credit nothing on this
        // path (`DropCredit::Coordinator`): a routed index keeps a second
        // physical copy of every boundary row, so their fragments sum to more
        // than the tenant ever spent, and the subtraction saturating at zero
        // was the right answer only by accident.
        //
        // Reached only after every shard has answered `Erased`; a failure
        // returns above and leaves the count for the next open to settle.
        self.inner.quota.rebuild(tenant, 0);
        Ok((vindexes, keys))
    }

    /// Erase a subject within a tenant: every KV key whose bytes are
    /// `tenant` (16B LE) followed by `subject`. Returns the count deleted,
    /// summed over the shards. Logical only - follow with [`reclaim`] when the
    /// value bytes must physically leave the disk (GDPR).
    ///
    /// KV keys only. A subject's *vectors* live in the tenant's shared vindex;
    /// erase them with `vdel` by id, then `vindex_consolidate` to reclaim the
    /// f32 bytes. This call does not touch vindexes.
    ///
    /// [`reclaim`]: Self::reclaim
    ///
    /// # Errors
    ///
    /// Returns an error for tenant `0`, or if a shard is unavailable or a
    /// delete fails.
    pub async fn erase_prefix(
        &self,
        tenant: u128,
        subject: &[u8],
        durability: Durability,
    ) -> Result<u64, ShardError> {
        self.writable()?;
        if tenant == 0 {
            return Err(ShardError::Storage(
                "cannot erase under the anonymous tenant (0)".to_owned(),
            ));
        }
        let mut keys = 0u64;
        for shard in 0..self.inner.n {
            let req = ShardReq::ErasePrefix {
                tenant,
                subject: subject.to_vec(),
                durability,
            };
            match self.call(shard, req).await? {
                ShardResp::Erased { keys: k, .. } => keys += k,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(keys)
    }

    /// Physically reclaim dead bytes across every shard: compact all sealed
    /// segments holding deleted/overwritten records so the old values leave the
    /// disk. Returns the total bytes reclaimed.
    ///
    /// The durable half of erasure. `erase_*`/`del` only tombstone; the value
    /// bytes sit in their segments until compaction rewrites them, and the
    /// background loop only compacts a segment once it is mostly dead. For a
    /// GDPR guarantee, call this after the deletes. Store-wide and heavy
    /// (O(bytes in segments with any dead record)) - batch your deletes, then
    /// reclaim once.
    ///
    /// Does not touch backups already taken, or vector f32 bytes (use
    /// `vindex_consolidate` for those).
    ///
    /// # Errors
    ///
    /// Returns an error if a shard is unavailable or a compaction fails.
    pub async fn reclaim(&self) -> Result<u64, ShardError> {
        self.writable()?;
        let mut freed = 0u64;
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::Reclaim).await? {
                ShardResp::Reclaimed(n) => freed += n,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(freed)
    }

    /// How many payload blobs the store still holds for `name`, summed over
    /// every shard and every generation of the name.
    ///
    /// The blobs are KV keys under a reserved marker, so nothing on the vector
    /// side can see them: a blob whose row is gone is invisible to `VINDEX
    /// LIST`, to `SKEG.STATS` and to the index's own length. This is the one
    /// number that says whether the reclamation paths - the drop sweep, the
    /// post-commit cleanup, the open-time collection of what a failed commit
    /// staged - are actually doing their job.
    ///
    /// O(whole keyspace) per shard, like [`count_tenant_keys`](Self::count_tenant_keys):
    /// an audit, not a hot path.
    ///
    /// # Errors
    ///
    /// Returns an error if a shard is unavailable.
    pub async fn payload_blobs_held(&self, tenant: u128, name: &str) -> Result<u64, ShardError> {
        let mut total = 0u64;
        for shard in 0..self.inner.n {
            let req = ShardReq::PayloadBlobs {
                tenant,
                name: name.to_owned(),
            };
            match self.call(shard, req).await? {
                ShardResp::Count(n) => total += n,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(total)
    }

    /// Vectors currently reserved by `tenant` against its quota (0 if
    /// untracked / unlimited). Read directly from the shared counter.
    #[must_use]
    pub fn tenant_vector_count(&self, tenant: u128) -> u64 {
        self.inner.quota.count(tenant)
    }

    /// The entries the set's one tenant table has room for, and its credit.
    #[cfg(test)]
    pub(crate) fn tenant_table(&self) -> (usize, u64) {
        self.inner.disk_counter.lock().table()
    }

    /// Live on-disk KV bytes charged to `tenant`, aggregated across shards.
    #[must_use]
    pub fn tenant_disk_bytes(&self, tenant: u128) -> u64 {
        self.inner
            .disk_counter
            .lock()
            .get(&tenant)
            .copied()
            .unwrap_or(0)
    }
}
