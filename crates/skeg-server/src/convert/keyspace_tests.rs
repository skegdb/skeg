// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! KV records into the owner-prefixed key space. The source layout stores an
//! anonymous key raw and a tenant's as `T ‖ k`: a key of sixteen bytes or
//! more whose first sixteen are not zero is either, and only the operator's
//! declaration decides. A key shorter than sixteen bytes, or whose first
//! sixteen are zero, is the anonymous subject's - kept whole.

use std::path::Path;

use skeg_core::keyspace::stored;

use super::*;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};

const N: usize = 2;
const T: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

fn spelled(t: u128, k: &[u8]) -> Vec<u8> {
    [&t.to_le_bytes()[..], k].concat()
}

async fn store(root: &Path, kv: &[(Vec<u8>, Vec<u8>)]) {
    test_store::write(root, N, &[]);
    test_store::put_routed(root, N, kv).await;
    test_store::ensure_logs(root, N).await;
}

async fn convert_at(
    root: &Path,
    out: &Path,
    prefixed: PrefixedKeys,
) -> (Converted, Option<ShardSet>) {
    let locks = lock_reopened(root).unwrap();
    let dest = create_destination(&locks, out).unwrap();
    let c = convert(
        &locks,
        &dest,
        prefixed,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap();
    let s = matches!(c, Converted::Verified(_)).then(|| {
        ShardSet::open_for_conversion(
            out,
            N,
            true,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
        .unwrap()
    });
    (c, s)
}

async fn get(s: &ShardSet, key: &[u8]) -> Option<Vec<u8>> {
    s.get(key).await.unwrap().map(|b| b.to_vec())
}

#[tokio::test(flavor = "multi_thread")]
async fn anonymous_history_is_kept_whole_sixteen_zeros_included() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let zeros = spelled(0, b"z");
    store(
        src.path(),
        &[
            (zeros.clone(), b"zeros".to_vec()),
            (b"short".to_vec(), b"s".to_vec()),
        ],
    )
    .await;
    let (c, s) = convert_at(src.path(), &out.path().join("c"), PrefixedKeys::Undeclared).await;
    let Converted::Verified(carried) = c else {
        panic!("{c:?}")
    };
    assert_eq!(carried.prefixed, (PrefixedKeys::Undeclared, 0));
    let s = s.unwrap();
    assert_eq!(
        get(&s, &stored(0, &zeros)).await.as_deref(),
        Some(&b"zeros"[..])
    );
    assert_eq!(
        get(&s, &stored(0, b"short")).await.as_deref(),
        Some(&b"s"[..])
    );
    // The zeros are the key's, not an owner's: the anonymous key "z" is not it.
    assert_eq!(
        get(&s, &stored(0, b"z")).await,
        None,
        "the sixteen zeros were taken for the owner"
    );
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_spelling_a_tenant_without_a_declaration_leaves_the_conversion_incomplete() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    store(
        src.path(),
        &[
            (spelled(T, b"k"), b"v".to_vec()),
            (b"short".to_vec(), b"s".to_vec()),
        ],
    )
    .await;
    let (c, _) = convert_at(src.path(), &out.path().join("c"), PrefixedKeys::Undeclared).await;
    let Converted::Incomplete(why) = c else {
        panic!("{c:?}")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("1 key") && w.contains("--declare-prefixed-keys")),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn declared_anonymous_the_key_stays_the_anonymous_subjects() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let k = spelled(T, b"k");
    store(src.path(), &[(k.clone(), b"v".to_vec())]).await;
    let (c, s) = convert_at(src.path(), &out.path().join("c"), PrefixedKeys::Anonymous).await;
    let Converted::Verified(carried) = c else {
        panic!("{c:?}")
    };
    assert_eq!(carried.prefixed, (PrefixedKeys::Anonymous, 1));
    let s = s.unwrap();
    assert_eq!(get(&s, &stored(0, &k)).await.as_deref(), Some(&b"v"[..]));
    assert_eq!(get(&s, &stored(T, b"k")).await, None, "T's k");
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn declared_tenant_the_key_is_the_tenants() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let k = spelled(T, b"k");
    store(
        src.path(),
        &[
            (k.clone(), b"v".to_vec()),
            (b"short".to_vec(), b"s".to_vec()),
        ],
    )
    .await;
    let (c, s) = convert_at(src.path(), &out.path().join("c"), PrefixedKeys::Tenant).await;
    let Converted::Verified(carried) = c else {
        panic!("{c:?}")
    };
    assert_eq!(carried.prefixed, (PrefixedKeys::Tenant, 1));
    let s = s.unwrap();
    assert_eq!(get(&s, &stored(T, b"k")).await.as_deref(), Some(&b"v"[..]));
    assert_eq!(
        get(&s, &stored(0, &k)).await,
        None,
        "the anonymous subject's"
    );
    // A short key is the anonymous subject's whatever the declaration says.
    assert_eq!(
        get(&s, &stored(0, b"short")).await.as_deref(),
        Some(&b"s"[..])
    );
    s.shutdown().await.unwrap();
}

/// A record whose destination key would be the payload blob key a carried
/// row gets: a 0.8 payload key of a generation no index of the source has.
/// Refused by name while the source is read - before anything is written,
/// so not even the temporary destination holds one over the other.
#[tokio::test(flavor = "multi_thread")]
async fn a_record_landing_on_a_carried_payload_key_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let hex: String = T.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect();
    let name = format!("{hex}::docs");
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name,
            dim: 4,
            shards,
        }],
    );
    let blob = test_store::payload_key(&name, 1);
    let blob = [&T.to_le_bytes()[..], &blob[16..]].concat();
    test_store::put(
        src.path(),
        shard_for(&1u64.to_le_bytes(), N),
        &[(blob, b"payload".to_vec())],
    )
    .await;
    let forced = crate::shard::IndexGeneration::new(0x5eed);
    crate::shard::provenance::FORCED_GENERATIONS
        .lock()
        .push((name.clone(), forced));
    let colliding = crate::shard::payload_blob_key(T, forced, &name, 1, 1);
    test_store::put_routed(src.path(), N, &[(colliding, b"a user's record".to_vec())]).await;
    test_store::ensure_logs(src.path(), N).await;
    let (c, _) = convert_at(src.path(), &out.path().join("c"), PrefixedKeys::Tenant).await;
    // Refused before the create that would have taken it.
    crate::shard::provenance::take_forced(&name);
    let Converted::Incomplete(why) = c else {
        panic!("verified: {c:?}")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("no index of the source has") && w.contains("row 1 of")),
        "{why:?}"
    );
    assert!(
        !out.path()
            .join("c")
            .join("shard-0")
            .join(format!("vindex-{name}"))
            .exists(),
        "written before refusing"
    );
}
