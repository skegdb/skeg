// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The KV request handlers: get, set, mset, mget, append, delete, sizes and
//! the per-tenant counts. They touch `vlog` only.

use bytes::Bytes;
use skeg_core::Durability;

use super::super::{ShardResp, disk_quota_refused, is_reserved_key, reserved_key_refused};
use super::WorkerCx;

pub(in crate::shard) async fn on_get(cx: WorkerCx<'_>, key: Bytes, tenant: u128) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    match vlog.tenant(tenant).get(&key).await {
        Ok(v) => ShardResp::Value(v),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(in crate::shard) async fn on_set(
    cx: WorkerCx<'_>,
    key: Bytes,
    val: Bytes,
    dur: Durability,
    tenant: u128,
    disk_limit: Option<u64>,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    if is_reserved_key(&key) {
        return ShardResp::Refused(reserved_key_refused());
    }
    #[cfg(any(test, feature = "failpoints"))]
    if let Some((_, name)) = skeg_core::keyspace::split(&key) {
        crate::gate_at!(
            crate::failpoint::PlacementFailpoint::KvSetHeld,
            &String::from_utf8_lossy(name)
        );
    }
    let needed = val.len() as u64;
    match vlog
        .tenant(tenant)
        .with_disk_limit(disk_limit)
        .set(&key, &val, dur)
        .await
    {
        Ok(()) => ShardResp::Done,
        Err(skeg_core::Error::DiskQuota) => disk_quota_refused(tenant, disk_limit, needed),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(in crate::shard) async fn on_set_many(
    cx: WorkerCx<'_>,
    pairs: Vec<(Bytes, Bytes)>,
    dur: Durability,
    tenant: u128,
    disk_limit: Option<u64>,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    // Every key before any write: one reserved key refuses the batch whole.
    if pairs.iter().any(|(k, _)| is_reserved_key(k)) {
        return ShardResp::Refused(reserved_key_refused());
    }
    // The sum of the batch's own values: not the exact padded
    // on-disk total (which `set_many_with_disk_limit` computes
    // internally, net of what each key already held), but an honest
    // answer to "how much did this write ask for".
    let needed: u64 = pairs.iter().map(|(_, v)| v.len() as u64).sum();
    let refs: Vec<(&[u8], &[u8])> = pairs
        .iter()
        .map(|(k, v)| (k.as_ref(), v.as_ref()))
        .collect();
    match vlog
        .set_many_with_disk_limit(&refs, dur, tenant, disk_limit)
        .await
    {
        Ok(()) => ShardResp::Done,
        Err(skeg_core::Error::DiskQuota) => disk_quota_refused(tenant, disk_limit, needed),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(in crate::shard) async fn on_append(
    cx: WorkerCx<'_>,
    key: Bytes,
    val: Bytes,
    dur: Durability,
    tenant: u128,
    disk_limit: Option<u64>,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    if is_reserved_key(&key) {
        return ShardResp::Refused(reserved_key_refused());
    }
    // The size of the increment, not the resulting value: the exact
    // combined length lives inside `append_scoped`, which this call
    // site does not see, and the increment is still an honest answer
    // to "how much more did this write ask for".
    let needed = val.len() as u64;
    match vlog
        .tenant(tenant)
        .with_disk_limit(disk_limit)
        .append(&key, &val, dur)
        .await
    {
        Ok(len) => ShardResp::Len(len),
        Err(skeg_core::Error::DiskQuota) => disk_quota_refused(tenant, disk_limit, needed),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(in crate::shard) async fn on_incr_by(
    cx: WorkerCx<'_>,
    key: Bytes,
    delta: i64,
    dur: Durability,
    tenant: u128,
    disk_limit: Option<u64>,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    if is_reserved_key(&key) {
        return ShardResp::Refused(reserved_key_refused());
    }
    match vlog
        .tenant(tenant)
        .with_disk_limit(disk_limit)
        .incr_by(&key, delta, dur)
        .await
    {
        Ok(counted) => ShardResp::Counted(counted),
        // The longest decimal i64 (`-9223372036854775808`): what the new
        // value may ask for, not what it nets of the old one.
        Err(skeg_core::Error::DiskQuota) => disk_quota_refused(tenant, disk_limit, 20),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(in crate::shard) async fn on_del(cx: WorkerCx<'_>, key: Bytes, dur: Durability) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    if is_reserved_key(&key) {
        return ShardResp::Refused(reserved_key_refused());
    }
    match vlog.del(&key, dur).await {
        Ok(b) => ShardResp::Existed(b),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(in crate::shard) async fn on_mget_batch(
    cx: WorkerCx<'_>,
    items: Vec<(usize, Bytes)>,
    tenant: u128,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    let view = vlog.tenant(tenant);
    let mut out = Vec::with_capacity(items.len());
    for (idx, key) in items {
        match view.get(&key).await {
            Ok(v) => out.push((idx, v)),
            Err(e) => return ShardResp::Err(e.to_string()),
        }
    }
    ShardResp::MgetBatch(out)
}

pub(in crate::shard) async fn on_mget_bounded(
    cx: WorkerCx<'_>,
    items: Vec<(usize, Bytes, u32)>,
    tenant: u128,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    #[cfg(any(test, feature = "failpoints"))]
    let gate = items
        .first()
        .and_then(|(_, key, _)| skeg_core::keyspace::split(key))
        .map(|(_, key)| String::from_utf8_lossy(key).into_owned());
    let view = vlog.tenant(tenant);
    let mut out = Vec::with_capacity(items.len());
    for (idx, key, max_record_bytes) in items {
        match view.get_bounded(&key, max_record_bytes).await {
            // Counted HERE, at the fetch, and not in the handler that
            // decides whether to allow it: a counter maintained by
            // the code under test would be true by construction, and
            // what the read-preflight tests assert is precisely that this line
            // was not reached.
            Ok(got) => {
                if let skeg_core::BoundedGet::Found(v) = &got {
                    skeg_telemetry::add_counter(
                        skeg_telemetry::Counter::KvReadBytesFetched,
                        v.len() as u64,
                    );
                }
                out.push((idx, got));
            }
            Err(e) => return ShardResp::Err(e.to_string()),
        }
    }
    #[cfg(any(test, feature = "failpoints"))]
    if let Some(gate) = gate {
        crate::search_gate_at!(crate::failpoint::SearchFailpoint::ShardHoldsTheRead, &gate);
    }
    ShardResp::MgetBounded(out)
}

pub(in crate::shard) async fn on_value_sizes(
    cx: WorkerCx<'_>,
    items: Vec<(usize, Bytes)>,
    tenant: u128,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    #[cfg(any(test, feature = "failpoints"))]
    let gate = items
        .first()
        .and_then(|(_, key)| skeg_core::keyspace::split(key))
        .map(|(_, key)| String::from_utf8_lossy(key).into_owned());
    let view = vlog.tenant(tenant);
    let mut out = Vec::with_capacity(items.len());
    for (idx, key) in items {
        if let Some(size) = view.record_size(&key) {
            out.push((idx, size));
        }
    }
    #[cfg(any(test, feature = "failpoints"))]
    if let Some(gate) = gate {
        crate::search_gate_at!(crate::failpoint::SearchFailpoint::ShardHoldsTheSizes, &gate);
    }
    ShardResp::ValueSizes(out)
}

pub(in crate::shard) async fn on_tenant_cache_bytes(cx: WorkerCx<'_>, tenant: u128) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    ShardResp::CacheBytes(vlog.tenant_cache_bytes(tenant))
}

pub(in crate::shard) async fn on_count_tenant_keys(cx: WorkerCx<'_>, tenant: u128) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    // Read-only, so the streaming form pays off exactly as intended:
    // the count never materialises a key.
    let prefix = tenant.to_le_bytes();
    let mut n = 0u64;
    vlog.for_each_key(|k| {
        if k.len() >= 16 && k[..16] == prefix {
            n += 1;
        }
    });
    ShardResp::Count(n)
}
