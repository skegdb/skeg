// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Exact type selection at the server's public shard API.
use skeg_server::shard::ShardSet;
use skeg_vector::QuantKind;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::SystemTime,
};

fn tree(root: &Path) -> BTreeMap<PathBuf, (u64, SystemTime)> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, (u64, SystemTime)>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            // The periodic KV snapshot can run immediately after startup;
            // it is unrelated to CREATE. Keep catalogue/index artifacts and
            // log files, but do not compare that snapshot or directory mtimes.
            if e.file_name()
                .to_string_lossy()
                .starts_with("index.snapshot")
            {
                continue;
            }
            let meta = e.metadata().unwrap();
            out.insert(
                e.path().strip_prefix(root).unwrap().to_owned(),
                if meta.is_dir() {
                    (0, SystemTime::UNIX_EPOCH)
                } else {
                    (meta.len(), meta.modified().unwrap())
                },
            );
            if meta.is_dir() {
                walk(root, &e.path(), out);
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

#[tokio::test]
async fn trained_contract_disk_refuses_substitution_before_files() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 2).unwrap();
    for kind in [0, 2] {
        let before = tree(dir.path());
        let result = shards.vindex_create("unsupported", 8, kind, 1).await;
        assert!(
            result.is_err(),
            "disk CREATE substituted wire kind {kind}: {result:?}"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("not supported by the disk backend"),
            "wrong refusal: {err}"
        );
        assert_eq!(
            tree(dir.path()),
            before,
            "rejected CREATE touched the store"
        );
        assert!(
            shards
                .vindex_info_scoped("unsupported")
                .await
                .unwrap()
                .is_none()
        );
    }
    shards.shutdown().await.unwrap();
}

#[tokio::test]
async fn trained_contract_accepted_kinds_are_exact_and_survive_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 2).unwrap();
    for backend in [0, 1] {
        for kind in 0..=5 {
            if backend == 1 && matches!(kind, 0 | 2) {
                continue;
            }
            let name = format!("b{backend}-k{kind}");
            shards.vindex_create(&name, 8, kind, backend).await.unwrap();
            let row = shards.vindex_info_scoped(&name).await.unwrap().unwrap();
            assert_eq!(row.kind, kind);
            assert_eq!(row.backend, backend);
        }
    }
    shards.shutdown().await.unwrap();
    drop(shards);
    // Recorded kind wins even over an unsupported legacy default.
    let shards = ShardSet::open_mode(dir.path(), 2, true, QuantKind::Pq { m: 1, k: 2 }).unwrap();
    for kind in [1, 3, 4, 5] {
        let name = format!("b1-k{kind}");
        assert_eq!(
            shards
                .vindex_info_scoped(&name)
                .await
                .unwrap()
                .unwrap()
                .kind,
            kind
        );
    }
    shards.shutdown().await.unwrap();
}

#[tokio::test]
async fn trained_contract_legacy_pq_is_refused_before_retraining() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards.vindex_create("old", 8, 1, 1).await.unwrap();
    shards.shutdown().await.unwrap();
    drop(shards);
    // V1 registry: count, name length, name, dimension; no quantizer byte.
    let mut raw = 1u32.to_le_bytes().to_vec();
    raw.extend_from_slice(&3u16.to_le_bytes());
    raw.extend_from_slice(b"old");
    raw.extend_from_slice(&8u32.to_le_bytes());
    std::fs::write(dir.path().join("shard-0/vindexes.registry"), raw).unwrap();
    let result = ShardSet::open_mode(dir.path(), 1, true, QuantKind::Pq { m: 1, k: 2 });
    assert!(
        result.is_err(),
        "legacy PQ was silently rebuilt and labelled int8"
    );
    let err = result.err().unwrap().to_string();
    assert!(
        err.contains("legacy quantizer") && err.contains("model"),
        "wrong refusal: {err}"
    );
}

#[tokio::test]
async fn trained_contract_lazy_reopen_also_refuses_legacy_pq() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards.vindex_create("old", 8, 1, 1).await.unwrap();
    shards.shutdown().await.unwrap();
    drop(shards);
    // Startup uses the recorded Int8; PQ is an unused compatibility default.
    let shards = ShardSet::open_mode(dir.path(), 1, false, QuantKind::Pq { m: 1, k: 2 }).unwrap();
    assert!(shards.control_handle().evict(0, "old").await.unwrap());
    let mut raw = 1u32.to_le_bytes().to_vec();
    raw.extend_from_slice(&3u16.to_le_bytes());
    raw.extend_from_slice(b"old");
    raw.extend_from_slice(&8u32.to_le_bytes());
    std::fs::write(dir.path().join("shard-0/vindexes.registry"), raw).unwrap();
    let err = shards
        .vindex_info_scoped("old")
        .await
        .expect_err("lazy reopen must not rebuild PQ");
    assert!(
        matches!(err, skeg_server::shard::ShardError::IndexUnreadable { ref index } if index == "old"),
        "{err:?}"
    );
    shards.shutdown().await.unwrap();
}

#[tokio::test]
async fn trained_contract_recorded_kind_wins_after_eviction() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards.vindex_create("recorded", 8, 5, 1).await.unwrap();
    shards.shutdown().await.unwrap();
    drop(shards);
    let shards = ShardSet::open_mode(dir.path(), 1, false, QuantKind::Pq { m: 1, k: 2 }).unwrap();
    assert!(shards.control_handle().evict(0, "recorded").await.unwrap());
    assert_eq!(
        shards
            .vindex_info_scoped("recorded")
            .await
            .unwrap()
            .unwrap()
            .kind,
        5
    );
    shards.shutdown().await.unwrap();
}

#[tokio::test]
async fn trained_contract_legacy_int8_remains_readable() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards.vindex_create("old", 8, 1, 1).await.unwrap();
    shards.shutdown().await.unwrap();
    drop(shards);
    let mut raw = 1u32.to_le_bytes().to_vec();
    raw.extend_from_slice(&3u16.to_le_bytes());
    raw.extend_from_slice(b"old");
    raw.extend_from_slice(&8u32.to_le_bytes());
    std::fs::write(dir.path().join("shard-0/vindexes.registry"), raw).unwrap();
    let shards = ShardSet::open_mode(dir.path(), 1, true, QuantKind::Int8).unwrap();
    assert_eq!(
        shards
            .vindex_info_scoped("old")
            .await
            .unwrap()
            .unwrap()
            .kind,
        1
    );
    shards.shutdown().await.unwrap();
}

#[tokio::test]
async fn trained_contract_rejection_precedes_catalogue_reads_and_writes() {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let poison = b"not a valid catalogue intent journal\n";
    std::fs::write(dir.path().join("catalog-intents"), poison).unwrap();
    for kind in [0, 2] {
        let err = shards
            .vindex_create("unsupported", 8, kind, 1)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("not supported by the disk backend"),
            "catalogue was accessed before type validation: {err}"
        );
        assert_eq!(
            std::fs::read(dir.path().join("catalog-intents")).unwrap(),
            poison
        );
    }
    shards.shutdown().await.unwrap();
}
