// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The KV data path on a shard set: get, set, mset, del, append, mget and the
//! bounded reads the admission preflight uses to size a reply before it
//! fetches it.
//!
//! Methods of `ShardSet`. The `_scoped` variants carry the tenant and the disk
//! limit; the public ones are the single-tenant face over them.

use bytes::Bytes;
use skeg_core::Durability;

use super::{ShardError, ShardMsg, ShardReq, ShardResp, ShardSet, shard_for};

impl ShardSet {
    /// GET a key.
    ///
    /// # Errors
    ///
    /// Returns an error if the shard is unavailable or storage fails.
    pub async fn get(&self, key: &[u8]) -> Result<Option<Bytes>, ShardError> {
        self.get_scoped(key, 0).await
    }

    pub(super) async fn get_scoped(
        &self,
        key: &[u8],
        tenant: u128,
    ) -> Result<Option<Bytes>, ShardError> {
        let shard = shard_for(key, self.inner.n);
        match self
            .call(shard, ShardReq::Get(Bytes::copy_from_slice(key), tenant))
            .await?
        {
            ShardResp::Value(v) => Ok(v),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// SET a key-value pair at the given durability.
    ///
    /// # Errors
    ///
    /// Returns an error if the shard is unavailable or storage fails.
    pub async fn set(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
    ) -> Result<(), ShardError> {
        self.set_scoped(key, value, durability, 0, None).await
    }

    pub(super) async fn set_scoped(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<(), ShardError> {
        let shard = shard_for(key, self.inner.n);
        let req = ShardReq::Set(
            Bytes::copy_from_slice(key),
            Bytes::copy_from_slice(value),
            durability,
            tenant,
            disk_limit,
        );
        match self.call(shard, req).await? {
            ShardResp::Done => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Multi-key set, all-or-nothing. Every key must route to the SAME shard;
    /// a batch that spans shards is refused whole, before any of it runs.
    ///
    /// Keys route by hash, and each shard commits its own portion
    /// independently ([`skeg_core::VLog::set_many`], atomic across a crash for that
    /// shard). There is no cross-shard coordination and this does not add
    /// any: a spanning batch would be several commits, so an I/O or quota
    /// failure on a later one would leave an earlier one durable behind an
    /// error reply. Rather than acknowledge a partial write as a failure, the
    /// span itself is refused - [`CrossSlot`], the semantics Redis Cluster
    /// gives the same shape, decided before the first write.
    ///
    /// [`CrossSlot`]: crate::admission::AdmissionError::CrossSlot
    ///
    /// There are no hash tags: `{tag}` is an ordinary part of the key and
    /// does not steer routing, so a caller cannot force two keys onto one
    /// shard. Splitting the batch by [`shard_for`] is the supported way to
    /// write keys that do not collide.
    ///
    /// No tenant disk quota: equivalent to
    /// [`mset_with_disk_limit`](Self::mset_with_disk_limit) with
    /// `disk_limit: None`. See [`vset`](Self::vset) for why this stays the
    /// name every existing caller keeps using untouched.
    ///
    /// # Errors
    ///
    /// Returns [`ShardError::Admission`] with [`CrossSlot`] if the keys do
    /// not all route to one shard, or an error if that shard is unavailable
    /// or its write fails.
    pub async fn mset(
        &self,
        pairs: &[(&[u8], &[u8])],
        durability: Durability,
    ) -> Result<(), ShardError> {
        self.mset_with_disk_limit(pairs, durability, 0, None).await
    }

    /// [`mset`](Self::mset), charging the batch's net delta against the
    /// tenant's `max_disk_bytes`. One batch is one shard's portion (a
    /// spanning batch never gets this far), so the sum is checked and
    /// reserved once, atomically, before the first byte is written: a batch
    /// that would cross the limit writes NONE of its members.
    ///
    /// # Errors
    ///
    /// Returns [`ShardError::Admission`] with
    /// [`crate::admission::AdmissionError::CrossSlot`] if the keys do not all
    /// route to one shard, or an error if that shard is unavailable, its
    /// write fails, or the batch would push the tenant over `disk_limit`.
    pub async fn mset_with_disk_limit(
        &self,
        pairs: &[(&[u8], &[u8])],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<(), ShardError> {
        // An empty batch touches no shard and writes nothing: the same Ok it
        // has always returned, and not a span.
        let Some(((first, _), rest)) = pairs.split_first() else {
            return Ok(());
        };
        // Route first, over the BORROWED keys, and refuse a spanning batch
        // here: before a byte is copied, before a shard worker is spoken to,
        // and therefore before anything can have been made durable. An
        // adversary sending deliberately spanning batches at line rate pays
        // one hash per key and nothing else.
        let shard = shard_for(first, self.inner.n);
        if rest
            .iter()
            .any(|(key, _)| shard_for(key, self.inner.n) != shard)
        {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::CrossSlotRefused);
            return Err(ShardError::Admission(
                crate::admission::AdmissionError::CrossSlot,
            ));
        }
        let mut batch: Vec<(Bytes, Bytes)> = Vec::with_capacity(pairs.len());
        for (key, value) in pairs {
            batch.push((Bytes::copy_from_slice(key), Bytes::copy_from_slice(value)));
        }
        match self
            .call(
                shard,
                ShardReq::SetMany(batch, durability, tenant, disk_limit),
            )
            .await?
        {
            ShardResp::Done => {}
            ShardResp::Err(e) => return Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => return Err(e),
            _ => return Err(ShardError::Unavailable),
        }
        Ok(())
    }

    /// DEL a key at the given durability. Returns `true` if it existed.
    ///
    /// # Errors
    ///
    /// Returns an error if the shard is unavailable or storage fails.
    pub async fn del(&self, key: &[u8], durability: Durability) -> Result<bool, ShardError> {
        let shard = shard_for(key, self.inner.n);
        let req = ShardReq::Del(Bytes::copy_from_slice(key), durability);
        match self.call(shard, req).await? {
            ShardResp::Existed(b) => Ok(b),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    pub(super) async fn append_scoped(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<u64, ShardError> {
        let shard = shard_for(key, self.inner.n);
        let req = ShardReq::Append(
            Bytes::copy_from_slice(key),
            Bytes::copy_from_slice(value),
            durability,
            tenant,
            disk_limit,
        );
        match self.call(shard, req).await? {
            ShardResp::Len(n) => Ok(n),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    pub(super) async fn incr_scoped(
        &self,
        key: &[u8],
        delta: i64,
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<Result<i64, skeg_core::counter::Refused>, ShardError> {
        let shard = shard_for(key, self.inner.n);
        let req = ShardReq::IncrBy(
            Bytes::copy_from_slice(key),
            delta,
            durability,
            tenant,
            disk_limit,
        );
        match self.call(shard, req).await? {
            ShardResp::Counted(c) => Ok(c),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// MGET multiple keys. Returns a `Vec` parallel to `keys`.
    ///
    /// Keys are bucketed by shard, dispatched in parallel, then reassembled.
    ///
    /// # Errors
    ///
    /// Returns an error if any shard is unavailable or storage fails.
    pub async fn mget(&self, keys: &[Bytes]) -> Result<Vec<Option<Bytes>>, ShardError> {
        self.mget_scoped(keys, 0).await
    }

    pub(super) async fn mget_scoped(
        &self,
        keys: &[Bytes],
        tenant: u128,
    ) -> Result<Vec<Option<Bytes>>, ShardError> {
        let n = self.inner.n;
        let mut buckets: Vec<Vec<(usize, Bytes)>> = vec![Vec::new(); n];
        for (i, key) in keys.iter().enumerate() {
            buckets[shard_for(key, n)].push((i, key.clone()));
        }

        // Dispatch every non-empty bucket, then await all replies.
        let mut pending = Vec::new();
        for (shard, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let req = self.admit(ShardReq::MgetBatch(bucket, tenant))?;
            let (tx, rx) = self.reply_channel(&req)?;
            self.sender(shard)?
                .send(ShardMsg::new(req, tx))
                .await
                .map_err(|_| ShardError::Unavailable)?;
            pending.push(rx);
        }

        let mut result: Vec<Option<Bytes>> = vec![None; keys.len()];
        for rx in pending {
            match rx.await.map_err(|_| ShardError::Unavailable)? {
                ShardResp::MgetBatch(items) => {
                    for (idx, val) in items {
                        result[idx] = val;
                    }
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(result)
    }

    /// The padded on-disk record size of each key that exists, WITHOUT
    /// reading any of them.
    ///
    /// The preflight half of a KV read: a caller sums these, reserves the sum
    /// against its connection budget, and only then asks for
    /// the values with [`ShardSet::mget_bounded`]. Absent keys are reported as
    /// `0` - there is nothing to reserve for a reply element that will be a
    /// null.
    ///
    /// Costs one hashmap lookup per key on each shard the keys land on, and
    /// allocates nothing for a value.
    ///
    /// # Errors
    ///
    /// Returns an error if any shard is unavailable or storage fails.
    pub async fn value_sizes(&self, keys: &[Bytes]) -> Result<Vec<u32>, ShardError> {
        self.value_sizes_scoped(keys, 0).await
    }

    pub(super) async fn value_sizes_scoped(
        &self,
        keys: &[Bytes],
        tenant: u128,
    ) -> Result<Vec<u32>, ShardError> {
        let n = self.inner.n;
        let mut buckets: Vec<Vec<(usize, Bytes)>> = vec![Vec::new(); n];
        for (i, key) in keys.iter().enumerate() {
            buckets[shard_for(key, n)].push((i, key.clone()));
        }
        let mut pending = Vec::new();
        for (shard, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let req = self.admit(ShardReq::ValueSizes(bucket, tenant))?;
            let (tx, rx) = self.reply_channel(&req)?;
            self.sender(shard)?
                .send(ShardMsg::new(req, tx))
                .await
                .map_err(|_| ShardError::Unavailable)?;
            pending.push(rx);
        }
        let mut result = vec![0u32; keys.len()];
        for rx in pending {
            match rx.await.map_err(|_| ShardError::Unavailable)? {
                ShardResp::ValueSizes(items) => {
                    for (idx, size) in items {
                        result[idx] = size;
                    }
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(result)
    }

    /// MGET where each key's record must still fit the bound its caller
    /// reserved for it.
    ///
    /// `bounds` is positional against `keys`; a key whose record has grown
    /// past its bound since the size was measured comes back as
    /// [`skeg_core::BoundedGet::Oversize`] and is NOT read. `bounds` shorter
    /// than `keys` bounds the missing tail at zero, which refuses rather than
    /// letting an unbounded read through a length mismatch.
    ///
    /// # Errors
    ///
    /// Returns an error if any shard is unavailable or storage fails.
    pub async fn mget_bounded(
        &self,
        keys: &[Bytes],
        bounds: &[u32],
    ) -> Result<Vec<skeg_core::BoundedGet>, ShardError> {
        self.mget_bounded_scoped(keys, bounds, 0).await
    }

    pub(super) async fn mget_bounded_scoped(
        &self,
        keys: &[Bytes],
        bounds: &[u32],
        tenant: u128,
    ) -> Result<Vec<skeg_core::BoundedGet>, ShardError> {
        let n = self.inner.n;
        let mut buckets: Vec<Vec<(usize, Bytes, u32)>> = vec![Vec::new(); n];
        for (i, key) in keys.iter().enumerate() {
            let bound = bounds.get(i).copied().unwrap_or(0);
            buckets[shard_for(key, n)].push((i, key.clone(), bound));
        }
        let mut pending = Vec::new();
        for (shard, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let req = self.admit(ShardReq::MgetBounded(bucket, tenant))?;
            let (tx, rx) = self.reply_channel(&req)?;
            self.sender(shard)?
                .send(ShardMsg::new(req, tx))
                .await
                .map_err(|_| ShardError::Unavailable)?;
            pending.push(rx);
        }
        let mut result: Vec<skeg_core::BoundedGet> =
            vec![skeg_core::BoundedGet::Missing; keys.len()];
        for rx in pending {
            match rx.await.map_err(|_| ShardError::Unavailable)? {
                ShardResp::MgetBounded(items) => {
                    for (idx, got) in items {
                        result[idx] = got;
                    }
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(result)
    }
}
