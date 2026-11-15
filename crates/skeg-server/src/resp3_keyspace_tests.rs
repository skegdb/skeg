// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The key space across tenants and time: a key belongs to the subject that
//! wrote it, whatever tenants are bound before or after. The anonymous
//! subject writes the bytes of T's id followed by `k`; T, bound later,
//! never reads it as its `k`, and the anonymous subject keeps it - across a
//! restart, an erasure of T, and T removed and added again.

use std::sync::Arc;

use super::*;

const LONG: &[u8] = b"anonymous value, long enough to count on disk";

fn tid(name: &str) -> TenantId {
    TenantId::from_bytes(xxhash_rust::xxh3::xxh3_128(name.as_bytes()).to_le_bytes())
}

/// The tenants the auth file binds: `has_tenant` answers from it.
struct Bound(Vec<TenantId>);

impl TenantBackend for Bound {
    fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
        None
    }
    fn has_tenant(&self, id: TenantId) -> bool {
        self.0.contains(&id)
    }
}

fn bound(ids: &[TenantId]) -> Arc<dyn TenantBackend> {
    Arc::new(Bound(ids.to_vec()))
}

/// `T`'s 16 id bytes, then `k`: what an anonymous client can always spell.
fn spelled(t: TenantId, k: &[u8]) -> Bytes {
    let mut v = t.as_bytes().to_vec();
    v.extend_from_slice(k);
    Bytes::from(v)
}

async fn get(shards: &ShardSet, who: TenantId, key: Bytes) -> Option<Vec<u8>> {
    match kv_get(&[key], shards, who, None).await {
        Frame::Bulk(b) => Some(b.to_vec()),
        Frame::Null => None,
        other => panic!("GET answered {other:?}"),
    }
}

async fn set(
    shards: &ShardSet,
    who: TenantId,
    key: Bytes,
    value: &[u8],
    ctx: Option<&Arc<dyn TenantBackend>>,
) {
    let r = kv_set(&[key, Bytes::copy_from_slice(value)], shards, who, ctx).await;
    assert!(matches!(r, Frame::Simple(_)), "SET answered {r:?}");
}

#[tokio::test]
async fn a_tenant_bound_later_does_not_read_what_the_anonymous_subject_wrote() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let t = tid("later");
    // Before T exists: no backend binds it.
    set(&shards, TenantId::ZERO, spelled(t, b"k"), LONG, None).await;
    // T is bound: nothing a read asks depends on it.
    assert_eq!(
        get(&shards, t, Bytes::from_static(b"k")).await,
        None,
        "T read the anonymous write"
    );
    assert_eq!(
        get(&shards, TenantId::ZERO, spelled(t, b"k"))
            .await
            .as_deref(),
        Some(LONG)
    );
    // Nor is it charged to T's disk quota.
    assert_eq!(
        shards.tenant_disk_bytes(u128::from_le_bytes(*t.as_bytes())),
        0,
        "charged to T"
    );
}

#[tokio::test]
async fn the_same_holds_across_a_restart() {
    let dir = tempfile::TempDir::new().unwrap();
    let t = tid("restart");
    {
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        set(&shards, TenantId::ZERO, spelled(t, b"k"), LONG, None).await;
        shards.shutdown().await.unwrap();
    }
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        get(&shards, t, Bytes::from_static(b"k")).await,
        None,
        "T read the anonymous write"
    );
    assert_eq!(
        get(&shards, TenantId::ZERO, spelled(t, b"k"))
            .await
            .as_deref(),
        Some(LONG)
    );
}

#[tokio::test]
async fn erasing_a_tenant_keeps_the_anonymous_keys_that_spell_it() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let t = tid("erased");
    set(&shards, TenantId::ZERO, spelled(t, b"k"), LONG, None).await;
    let ctx = bound(&[t]);
    set(&shards, t, Bytes::from_static(b"own"), b"t's", Some(&ctx)).await;
    shards
        .erase_tenant(u128::from_le_bytes(*t.as_bytes()), Durability::Kernel)
        .await
        .unwrap();
    assert_eq!(
        get(&shards, t, Bytes::from_static(b"own")).await,
        None,
        "T's key survived its erasure"
    );
    assert_eq!(
        get(&shards, TenantId::ZERO, spelled(t, b"k"))
            .await
            .as_deref(),
        Some(LONG),
        "erased with T"
    );
}

#[tokio::test]
async fn a_tenant_removed_and_added_again_keeps_its_keys_and_nobody_else_gets_them() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let t = tid("readded");
    set(
        &shards,
        t,
        Bytes::from_static(b"k"),
        b"t's",
        Some(&bound(&[t])),
    )
    .await;
    // Removed: the anonymous subject spells T's key and must not reach it.
    assert_eq!(
        get(&shards, TenantId::ZERO, spelled(t, b"k")).await,
        None,
        "anonymous read T's key"
    );
    // Added again: its key is still its own.
    assert_eq!(
        get(&shards, t, Bytes::from_static(b"k")).await.as_deref(),
        Some(&b"t's"[..])
    );
}

/// A store written before the owner-prefixed key space: its anonymous keys
/// are raw. Read-only, it serves - and a KV read is refused, never answered
/// by rereading an old key under the new owner prefix.
#[tokio::test]
async fn a_store_of_the_old_key_space_refuses_kv_reads_instead_of_rereading_them() {
    let dir = tempfile::TempDir::new().unwrap();
    {
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        set(
            &shards,
            TenantId::ZERO,
            Bytes::from_static(b"k"),
            b"v",
            None,
        )
        .await;
        shards.shutdown().await.unwrap();
    }
    // The flag cleared, as a build before it wrote the manifest.
    let path = dir.path().join("LAYOUT");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[32..40].copy_from_slice(&0u64.to_le_bytes());
    let sum = crc32c::crc32c(&bytes[..40]);
    bytes[40..44].copy_from_slice(&sum.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    assert!(ShardSet::open(dir.path(), 1).is_err(), "opened for writing");
    let shards = ShardSet::open_mode(dir.path(), 1, true, skeg_vector::QuantKind::Int8).unwrap();
    match kv_get(&[Bytes::from_static(b"k")], &shards, TenantId::ZERO, None).await {
        Frame::Error(e) => assert!(e.contains("key space"), "{e}"),
        other => panic!("a legacy key space answered a GET: {other:?}"),
    }
}

/// A 0.7 store converted, activated and served: what each subject reads
/// over RESP3 is what the declaration made each key.
mod converted {
    use super::*;
    use crate::convert::{PrefixedKeys, test_store};

    const N: usize = 2;

    fn convert_and_activate(
        prefixed: PrefixedKeys,
        kv: &[(Vec<u8>, Vec<u8>)],
    ) -> (tempfile::TempDir, std::path::PathBuf, bool) {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (src, out) = (
            tempfile::TempDir::new().unwrap(),
            tempfile::TempDir::new().unwrap(),
        );
        test_store::write(src.path(), N, &[]);
        rt.block_on(async {
            test_store::put_routed(src.path(), N, kv).await;
            test_store::ensure_logs(src.path(), N).await;
        });
        drop(rt);
        let to = out.path().join("converted");
        let report =
            crate::convert::run_with(src.path(), &to, prefixed, crate::convert::DEFAULT_BUDGET);
        let verified = matches!(report.outcome, crate::convert::Outcome::Verified(_));
        if verified {
            let none = crate::conversion_marker::Security {
                auth: crate::conversion_marker::Declared::None,
                quotas: crate::conversion_marker::Declared::None,
            };
            crate::convert::declare(&to, &none).unwrap();
        }
        (out, to, verified)
    }

    fn history(t: TenantId) -> Vec<(Vec<u8>, Vec<u8>)> {
        vec![
            (spelled(t, b"k").to_vec(), b"prefixed".to_vec()),
            (spelled(TenantId::ZERO, b"z").to_vec(), b"zeros".to_vec()),
            (b"short".to_vec(), b"s".to_vec()),
        ]
    }

    #[test]
    fn without_a_declaration_nothing_is_served() {
        if crate::convert::alone_in_a_child(
            "resp3_handler::keyspace_tests::converted::without_a_declaration_nothing_is_served",
        ) {
            return;
        }
        let t = tid("undeclared");
        let (_out, to, verified) = convert_and_activate(PrefixedKeys::Undeclared, &history(t));
        assert!(!verified);
        assert!(
            ShardSet::open(&to, N).is_err(),
            "an incomplete conversion opened"
        );
    }

    #[test]
    fn declared_anonymous_the_anonymous_subject_reads_it_and_the_tenant_does_not() {
        if crate::convert::alone_in_a_child(
            "resp3_handler::keyspace_tests::converted::declared_anonymous_the_anonymous_subject_reads_it_and_the_tenant_does_not",
        ) {
            return;
        }
        let t = tid("anon");
        let (_out, to, verified) = convert_and_activate(PrefixedKeys::Anonymous, &history(t));
        assert!(verified);
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let shards = ShardSet::open(&to, N).unwrap();
            assert_eq!(
                get(&shards, TenantId::ZERO, spelled(t, b"k"))
                    .await
                    .as_deref(),
                Some(&b"prefixed"[..])
            );
            assert_eq!(
                get(&shards, t, Bytes::from_static(b"k")).await,
                None,
                "T read it"
            );
            assert_eq!(
                get(&shards, TenantId::ZERO, spelled(TenantId::ZERO, b"z"))
                    .await
                    .as_deref(),
                Some(&b"zeros"[..])
            );
            assert_eq!(
                get(&shards, TenantId::ZERO, Bytes::from_static(b"z")).await,
                None,
                "zeros taken for an owner"
            );
            assert_eq!(
                get(&shards, TenantId::ZERO, Bytes::from_static(b"short"))
                    .await
                    .as_deref(),
                Some(&b"s"[..])
            );
            shards.shutdown().await.unwrap();
        });
    }

    #[test]
    fn declared_tenant_the_tenant_reads_it_and_the_anonymous_subject_does_not() {
        if crate::convert::alone_in_a_child(
            "resp3_handler::keyspace_tests::converted::declared_tenant_the_tenant_reads_it_and_the_anonymous_subject_does_not",
        ) {
            return;
        }
        let t = tid("tenant");
        let (_out, to, verified) = convert_and_activate(PrefixedKeys::Tenant, &history(t));
        assert!(verified);
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let shards = ShardSet::open(&to, N).unwrap();
            assert_eq!(
                get(&shards, t, Bytes::from_static(b"k")).await.as_deref(),
                Some(&b"prefixed"[..])
            );
            assert_eq!(
                get(&shards, TenantId::ZERO, spelled(t, b"k")).await,
                None,
                "the anonymous subject read it"
            );
            assert_eq!(
                get(&shards, TenantId::ZERO, spelled(TenantId::ZERO, b"z"))
                    .await
                    .as_deref(),
                Some(&b"zeros"[..])
            );
            shards.shutdown().await.unwrap();
        });
    }
}
