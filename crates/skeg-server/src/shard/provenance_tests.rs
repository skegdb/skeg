// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Payload blobs of a namespace the shard certified - tenant, index name,
//! generation, recorded durably before the index took a write, and only if no
//! key of that namespace existed yet - are collected once nothing live names
//! them. Everything else of a blob's shape is kept: history, imports, and any
//! namespace whose certification is not durably on disk.

use std::path::Path;

use bytes::Bytes;
use skeg_core::{Durability, VLog};
use tempfile::TempDir;

use super::provenance::{self, FORCED_GENERATIONS};
use super::{IndexGeneration, Persistence, ShardSet, payload_blob_key, payload_key, shard_for};
use crate::failpoint::{WriteFailpoint, arm_at, disarm_at, fired_at};

const DIM: u32 = 4;

fn v(id: u64, round: u32) -> Vec<f32> {
    vec![1.0, id as f32, round as f32, 0.5]
}

fn blob(id: u64, tag: &str) -> Option<Bytes> {
    Some(Bytes::from(format!("{tag} id={id}")))
}

async fn held(s: &ShardSet, name: &str) -> u64 {
    s.payload_blobs_held(0, name).await.unwrap()
}

/// Records written straight into a shard's log, past every path the server
/// guards: what an older store, or an import, may hold.
async fn plant(dir: &Path, n: usize, key: &[u8], value: &[u8]) {
    let shard = dir.join(format!("shard-{}", shard_for(key, n)));
    let vlog = VLog::open(&shard).await.unwrap();
    vlog.set(key, value, Durability::Kernel).await.unwrap();
    vlog.flush().await.unwrap();
}

/// The registry's entries on every shard, as read back from disk.
fn certified(dir: &Path, n: usize) -> usize {
    (0..n)
        .map(|s| provenance::read(&dir.join(format!("shard-{s}"))).len())
        .sum()
}

#[tokio::test(flavor = "multi_thread")]
async fn historic_blobs_of_no_certified_namespace_are_kept_through_open_and_drop() {
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    s.vindex_create("docs", DIM, 1, 1).await.unwrap();
    s.vset("docs", 1, v(1, 0), 0, None, blob(1, "live"))
        .await
        .unwrap();
    s.shutdown().await.unwrap();
    // A generation no create here minted, and the old blob key: of the
    // index's name, never certified.
    let foreign = payload_blob_key(0, IndexGeneration::new(0xdead_beef), "docs", 2, 1);
    let old = payload_key(0, "docs", 3);
    plant(dir.path(), 1, &foreign, b"history").await;
    plant(dir.path(), 1, &old, b"older history").await;
    for round in 0..2 {
        let s = ShardSet::open(dir.path(), 1).unwrap();
        assert_eq!(
            s.get(&foreign).await.unwrap().as_deref(),
            Some(&b"history"[..]),
            "open {round}"
        );
        assert_eq!(
            s.get(&old).await.unwrap().as_deref(),
            Some(&b"older history"[..]),
            "open {round}"
        );
        s.shutdown().await.unwrap();
    }
    let s = ShardSet::open(dir.path(), 1).unwrap();
    s.vindex_drop("docs", 0).await.unwrap();
    assert_eq!(
        s.get(&foreign).await.unwrap().as_deref(),
        Some(&b"history"[..]),
        "the drop"
    );
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        s.get(&foreign).await.unwrap().as_deref(),
        Some(&b"history"[..]),
        "after the drop"
    );
    assert_eq!(
        s.get(&old).await.unwrap().as_deref(),
        Some(&b"older history"[..]),
        "after the drop"
    );
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn certified_blobs_are_collected_after_overwrite_delete_and_drop() {
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    s.vindex_create("c", DIM, 1, 1).await.unwrap();
    assert_eq!(
        certified(dir.path(), 1),
        1,
        "the create certified its namespace"
    );
    s.vset("c", 1, v(1, 0), 0, None, blob(1, "first"))
        .await
        .unwrap();
    // An overwrite whose cleanup failed, a delete whose blob reclamation
    // failed: both leave a blob nothing live names.
    arm_at(WriteFailpoint::PayloadPostCommitCleanup, "c");
    s.vset("c", 1, v(1, 1), 0, None, blob(1, "second"))
        .await
        .unwrap();
    disarm_at(WriteFailpoint::PayloadPostCommitCleanup, "c");
    assert!(fired_at(WriteFailpoint::PayloadPostCommitCleanup, "c"));
    s.vset("c", 2, v(2, 0), 0, None, blob(2, "gone"))
        .await
        .unwrap();
    arm_at(WriteFailpoint::VdelBlobDelete, "c");
    assert!(s.vdel("c", 2, 0).await.unwrap());
    disarm_at(WriteFailpoint::VdelBlobDelete, "c");
    assert!(fired_at(WriteFailpoint::VdelBlobDelete, "c"));
    assert_eq!(held(&s, "c").await, 3, "the live blob and two left behind");
    s.shutdown().await.unwrap();

    let s = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        held(&s, "c").await,
        1,
        "the open collected what no live row names"
    );
    let hits = s.vsearch("c", v(1, 1), 1, 0, 0, true, None).await.unwrap();
    assert_eq!(
        hits[0].2.as_deref(),
        Some(&b"second id=1"[..]),
        "the live payload is served"
    );
    s.vindex_drop("c", 0).await.unwrap();
    assert_eq!(
        held(&s, "c").await,
        0,
        "the drop collected the dropped index's blobs"
    );
    s.shutdown().await.unwrap();

    // An ephemeral index: gone at the restart, and so are its blobs.
    let s = ShardSet::open(dir.path(), 1).unwrap();
    s.vindex_create_with_persistence("e", DIM, 0, 0, Persistence::Ephemeral)
        .await
        .unwrap();
    for id in 0..16 {
        s.vset("e", id, v(id, 0), 0, None, blob(id, "e"))
            .await
            .unwrap();
    }
    assert_eq!(held(&s, "e").await, 16);
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        held(&s, "e").await,
        0,
        "an ephemeral index's blobs are collected at the restart"
    );
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_certification_that_did_not_reach_the_disk_collects_nothing() {
    for fp in [
        WriteFailpoint::ProvenancePublish,
        WriteFailpoint::ProvenanceDirSync,
    ] {
        let dir = TempDir::new().unwrap();
        let name = format!("w{}", fp as u8);
        let s = ShardSet::open(dir.path(), 1).unwrap();
        arm_at(fp, &name);
        // The create goes on; the namespace is not certified.
        s.vindex_create(&name, DIM, 1, 1).await.unwrap();
        disarm_at(fp, &name);
        assert!(fired_at(fp, &name), "{fp:?}");
        s.vset(&name, 1, v(1, 0), 0, None, blob(1, "a"))
            .await
            .unwrap();
        arm_at(WriteFailpoint::PayloadPostCommitCleanup, &name);
        s.vset(&name, 1, v(1, 1), 0, None, blob(1, "b"))
            .await
            .unwrap();
        disarm_at(WriteFailpoint::PayloadPostCommitCleanup, &name);
        s.vindex_drop(&name, 0).await.unwrap();
        assert_eq!(
            held(&s, &name).await,
            2,
            "{fp:?}: the drop deleted without a durable certification"
        );
        s.shutdown().await.unwrap();
        let s = ShardSet::open(dir.path(), 1).unwrap();
        if fp == WriteFailpoint::ProvenancePublish {
            // Never renamed into place: nothing certifies it, ever.
            assert_eq!(
                held(&s, &name).await,
                2,
                "{fp:?}: the open deleted without a certification"
            );
        }
        s.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_imported_into_a_new_generation_is_never_appropriated() {
    let dir = TempDir::new().unwrap();
    let forced = IndexGeneration::new(0x5eed_0000_0000_0000_0000_0000_0000_0001);
    // A record of the namespace the next create will mint, already there -
    // as an import could have put it.
    let imported = payload_blob_key(0, forced, "x", 7, 1);
    {
        let s = ShardSet::open(dir.path(), 1).unwrap();
        s.shutdown().await.unwrap();
    }
    plant(dir.path(), 1, &imported, b"imported").await;
    let s = ShardSet::open(dir.path(), 1).unwrap();
    FORCED_GENERATIONS.lock().push(("x".to_owned(), forced));
    s.vindex_create("x", DIM, 1, 1).await.unwrap();
    assert_eq!(
        certified(dir.path(), 1),
        0,
        "a namespace holding a key it did not write was certified"
    );
    s.vset("x", 1, v(1, 0), 0, None, blob(1, "own"))
        .await
        .unwrap();
    s.vindex_drop("x", 0).await.unwrap();
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        s.get(&imported).await.unwrap().as_deref(),
        Some(&b"imported"[..]),
        "the import was taken"
    );
    s.shutdown().await.unwrap();

    // And the other way round: once a namespace is certified, the
    // converter's import cannot put a record into it.
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join(crate::conversion_marker::CONVERTING), b"").unwrap();
    let s = ShardSet::open_for_conversion(
        dir.path(),
        1,
        false,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    let ours = IndexGeneration::new(0x5eed_0000_0000_0000_0000_0000_0000_0002);
    FORCED_GENERATIONS.lock().push(("y".to_owned(), ours));
    s.vindex_create("y", DIM, 1, 1).await.unwrap();
    let inside = payload_blob_key(0, ours, "y", 9, 1);
    assert!(
        s.set_converted(
            bytes::Bytes::from(inside.clone()),
            bytes::Bytes::from_static(b"imported"),
            s.inner.memory.try_reserve(1 << 20).unwrap()
        )
        .await
        .is_err(),
        "an import into a certified namespace"
    );
    assert_eq!(s.get(&inside).await.unwrap(), None);
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn repeated_create_write_drop_cycles_give_their_space_back() {
    let dir = TempDir::new().unwrap();
    for round in 0..12u32 {
        let s = ShardSet::open(dir.path(), 2).unwrap();
        for (name, persistence, backend) in [
            ("dur", Persistence::Durable, 1),
            ("eph", Persistence::Ephemeral, 0),
        ] {
            s.vindex_create_with_persistence(name, DIM, 1, backend, persistence)
                .await
                .unwrap();
            for id in 0..20 {
                s.vset(name, id, v(id, round), 0, None, blob(id, name))
                    .await
                    .unwrap();
            }
            arm_at(WriteFailpoint::PayloadPostCommitCleanup, name);
            s.vset(name, 0, v(0, round + 1), 0, None, blob(0, "again"))
                .await
                .unwrap();
            disarm_at(WriteFailpoint::PayloadPostCommitCleanup, name);
        }
        s.vindex_drop("dur", 0).await.unwrap();
        s.shutdown().await.unwrap();
    }
    // The maintenance of an open: what nothing names is gone, and the
    // registry keeps no namespace without an index or a key.
    let s = ShardSet::open(dir.path(), 2).unwrap();
    assert_eq!(held(&s, "dur").await, 0);
    assert_eq!(held(&s, "eph").await, 0);
    s.shutdown().await.unwrap();
    assert_eq!(
        certified(dir.path(), 2),
        0,
        "the registry kept namespaces nothing uses"
    );
    let size: u64 = (0..2)
        .map(|i| provenance::registry_len(&dir.path().join(format!("shard-{i}"))))
        .sum();
    assert!(size <= 2 * 64, "the registry grew: {size} bytes");
}

/// A live index holding no blob at an open keeps its certification: the
/// garbage it leaves afterwards is still collected.
#[tokio::test(flavor = "multi_thread")]
async fn a_live_index_without_blobs_keeps_its_certification_across_opens() {
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    s.vindex_create("quiet", DIM, 1, 1).await.unwrap();
    s.vset("quiet", 1, v(1, 0), 0, None, None).await.unwrap();
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        certified(dir.path(), 1),
        1,
        "the open dropped a live index's certification"
    );
    s.vset("quiet", 1, v(1, 1), 0, None, blob(1, "a"))
        .await
        .unwrap();
    arm_at(WriteFailpoint::PayloadPostCommitCleanup, "quiet");
    s.vset("quiet", 1, v(1, 2), 0, None, blob(1, "b"))
        .await
        .unwrap();
    disarm_at(WriteFailpoint::PayloadPostCommitCleanup, "quiet");
    assert_eq!(held(&s, "quiet").await, 2);
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        held(&s, "quiet").await,
        1,
        "the superseded blob is collected"
    );
    s.shutdown().await.unwrap();
}
