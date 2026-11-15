// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The keys the engine keeps payload blobs under - bytes 16..19 of the key
//! `\0vp` or `\0vq`, whatever the tenant - are not the user's.
//!
//! - A user's KV write (SET, MSET, APPEND, DEL, a subject erase) never
//!   creates, overwrites or deletes one; the refusal comes before any effect
//!   and a batch holding one applies none of it.
//! - A key of that shape already in the store - written before the refusal
//!   existed, so possibly by a user - is never collected on the strength of
//!   its shape: not at open, not at DROP. It is kept; what is not collected
//!   is counted.

use bytes::Bytes;
use skeg_core::Durability;
use skeg_core::vlog::VLog;
use skeg_server::shard::{ShardError, ShardSet, shard_for};

const SHARDS: usize = 2;

fn shaped(tenant: u128, marker: &[u8; 3], tail: &[u8]) -> Vec<u8> {
    let mut k = tenant.to_le_bytes().to_vec();
    k.extend_from_slice(marker);
    k.extend_from_slice(tail);
    k
}

/// Keys of every reserved shape: the old blob key, the versioned one, and
/// the bare markers at the boundary.
fn reserved() -> Vec<Vec<u8>> {
    let mut docs7 = b"docs".to_vec();
    docs7.extend_from_slice(&7u64.to_le_bytes());
    let mut versioned = 0xfeed_u128.to_le_bytes().to_vec();
    versioned.extend_from_slice(b"docs");
    versioned.extend_from_slice(&7u64.to_le_bytes());
    versioned.extend_from_slice(&1u64.to_le_bytes());
    vec![
        shaped(0, b"\0vp", &docs7),
        shaped(0, b"\0vq", &versioned),
        shaped(42, b"\0vp", &docs7),
        shaped(0, b"\0vp", b""),
        shaped(0, b"\0vq", b""),
    ]
}

fn refused<T: std::fmt::Debug>(r: Result<T, ShardError>, what: &str) {
    match r {
        Err(ShardError::InvalidRequest(m)) => assert!(m.contains("reserved"), "{what}: {m}"),
        other => panic!("{what}: {other:?}"),
    }
}

#[tokio::test]
async fn a_user_write_to_a_reserved_key_is_refused_before_any_effect() {
    let dir = tempfile::tempdir().unwrap();
    let s = ShardSet::open(dir.path(), SHARDS).unwrap();
    for key in reserved() {
        refused(s.set(&key, b"v", Durability::Kernel).await, "SET");
        refused(
            s.tenant(0).set(&key, b"v", Durability::Kernel).await,
            "tenant SET",
        );
        refused(
            s.tenant(0).append(&key, b"v", Durability::Kernel).await,
            "APPEND",
        );
        refused(s.del(&key, Durability::Kernel).await, "DEL");
        assert_eq!(s.get(&key).await.unwrap(), None, "nothing written");
    }
    // A batch with one reserved key (all on one shard, as MSET requires):
    // none of it lands.
    let bad = reserved()[0].clone();
    let plain: Vec<Vec<u8>> = (0..64u8)
        .map(|i| vec![b'k', i])
        .filter(|k| shard_for(k, SHARDS) == shard_for(&bad, SHARDS))
        .take(4)
        .collect();
    assert_eq!(plain.len(), 4);
    let mut batch: Vec<(&[u8], &[u8])> = plain.iter().map(|k| (k.as_slice(), &b"v"[..])).collect();
    batch.insert(2, (bad.as_slice(), b"v"));
    refused(s.mset(&batch, Durability::Kernel).await, "MSET");
    for k in &plain {
        assert_eq!(s.get(k).await.unwrap(), None, "MSET applied in part");
    }
    // A plain key is still the user's.
    s.set(b"plain", b"v", Durability::Kernel).await.unwrap();
    assert_eq!(s.get(b"plain").await.unwrap().as_deref(), Some(&b"v"[..]));
    s.shutdown().await.unwrap();
}

/// Records written straight into the shards' logs, as a store from before
/// the refusal may hold them.
async fn plant(dir: &std::path::Path, records: &[(Vec<u8>, &[u8])]) {
    for (key, value) in records {
        let shard = dir.join(format!("shard-{}", shard_for(key, SHARDS)));
        let vlog = VLog::open(&shard).await.unwrap();
        vlog.set(key, value, Durability::Kernel).await.unwrap();
        vlog.flush().await.unwrap();
    }
}

#[tokio::test]
async fn a_key_of_reserved_shape_already_stored_survives_reopen_and_drop() {
    let dir = tempfile::tempdir().unwrap();
    {
        let s = ShardSet::open(dir.path(), SHARDS).unwrap();
        s.vindex_create("docs", 4, 1, 1).await.unwrap();
        s.vset(
            "docs",
            1,
            vec![1.0, 0.0, 0.0, 0.0],
            0,
            None,
            Some(Bytes::from_static(b"row 1")),
        )
        .await
        .unwrap();
        s.shutdown().await.unwrap();
    }
    let planted: Vec<(Vec<u8>, &[u8])> = reserved()
        .into_iter()
        .map(|k| (k, &b"a user's record"[..]))
        .collect();
    plant(dir.path(), &planted).await;
    let all_there = |s: ShardSet, when: &'static str| {
        let planted = planted.clone();
        async move {
            for (k, v) in &planted {
                assert_eq!(
                    s.get(k).await.unwrap().as_deref(),
                    Some(*v),
                    "{when}: {k:?}"
                );
            }
            s
        }
    };
    let s = all_there(
        ShardSet::open(dir.path(), SHARDS).unwrap(),
        "after a reopen",
    )
    .await;
    assert_eq!(
        s.vget("docs", 1).await.unwrap(),
        Some(vec![1.0, 0.0, 0.0, 0.0])
    );
    s.vindex_drop("docs", 0).await.unwrap();
    let s = all_there(s, "after the drop").await;
    s.shutdown().await.unwrap();
    let s = all_there(
        ShardSet::open(dir.path(), SHARDS).unwrap(),
        "after the drop and a reopen",
    )
    .await;
    s.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_subject_erase_does_not_reach_reserved_keys() {
    let dir = tempfile::tempdir().unwrap();
    let tenant = 42u128;
    let s = ShardSet::open(dir.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
    let blob = shaped(tenant, b"\0vp", b"docs\x07\0\0\0\0\0\0\0");
    plant(dir.path(), &[(blob.clone(), &b"kept"[..])]).await;
    let s = ShardSet::open(dir.path(), SHARDS).unwrap();
    let mine = shaped(tenant, b"usr", b"1");
    s.tenant(tenant)
        .set(&mine, b"v", Durability::Kernel)
        .await
        .unwrap();
    // A subject that is the marker: the tenant's own keys under it, none.
    refused(
        s.erase_prefix(tenant, b"\0vp", Durability::Kernel).await,
        "erase under the marker",
    );
    assert_eq!(s.get(&blob).await.unwrap().as_deref(), Some(&b"kept"[..]));
    assert_eq!(
        s.erase_prefix(tenant, b"usr", Durability::Kernel)
            .await
            .unwrap(),
        1
    );
    assert_eq!(s.get(&mine).await.unwrap(), None);
    assert_eq!(
        s.get(&blob).await.unwrap().as_deref(),
        Some(&b"kept"[..]),
        "erasing a subject"
    );
    s.shutdown().await.unwrap();
}
