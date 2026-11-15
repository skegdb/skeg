// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Mixed stores (`store-0.8pre-mixed`): written by 0.7.2, then by a 0.8
//! build from before the conversion gate. M-c and M-d carry writes that 0.8
//! made into a legacy index - blobs of generation zero with a version, and
//! (M-d) the legacy index rewritten in the current layout: damage the
//! conversion names, never carries.

use std::path::{Path, PathBuf};

use super::*;
use crate::convert::{create_destination, lock_reopened, lock_source};

fn unpack() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let tgz =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store-0.8pre-mixed.tgz");
    assert!(
        std::process::Command::new("tar")
            .arg("-xzf")
            .arg(tgz)
            .arg("-C")
            .arg(d.path())
            .status()
            .unwrap()
            .success()
    );
    d
}

async fn convert_variant(root: &Path, variant: &str) -> Converted {
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(&root.join(variant).join("data")).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    convert(
        &locks,
        &dest,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_0_8_write_into_a_legacy_index_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = unpack();
    let Converted::Incomplete(why) = convert_variant(d.path(), "M-c").await else {
        panic!("verified")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("legacy") && w.contains("generation zero")),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_legacy_index_rewritten_by_0_8_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = unpack();
    let Converted::Incomplete(why) = convert_variant(d.path(), "M-d").await else {
        panic!("verified")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("legacy") && w.contains("current layout")),
        "{why:?}"
    );
}

/// The independent reader on the current index 0.8-pre wrote (M-ab,
/// `fresh`), against what the history makes certain: every live row by bits
/// and version (0..=4 and 8 overwritten once: 2; the rest 1), the
/// tombstones of 9 (deleted after the fold, its id still in the base) and
/// 21 (deleted after the fold), both at 2. Ids 5..=7 were deleted before
/// the fold, which may have dropped their tombstones: absent or at 2, and
/// recorded which.
#[test]
fn the_current_index_reads_back_as_its_history() {
    let d = unpack();
    let locks = lock_source(&d.path().join("M-ab").join("data")).unwrap();
    let src = source072::read_vectors(&locks).unwrap();
    assert!(src.whole(), "{:?}", src.defects);
    let expected: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/store-0.8pre-mixed.expected.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let mut rows = BTreeMap::new();
    let mut tombstones = BTreeMap::new();
    let mut generations = BTreeSet::new();
    for ix in src.indexes.iter().filter(|ix| ix.name == "fresh") {
        generations.insert(ix.generation);
        let r =
            source072::replay_versioned(Path::new("fresh"), &ix.base, &ix.runs, &ix.wal).unwrap();
        rows.extend(r.rows);
        tombstones.extend(r.tombstones);
    }
    assert_eq!(
        generations.len(),
        1,
        "one generation on every shard: {generations:?}"
    );
    assert_ne!(generations.first(), Some(&0));
    let want = expected["M-ab"]["rows"]["fresh"].as_object().unwrap();
    assert_eq!(rows.len(), want.len());
    for (id, row) in want {
        let id: u64 = id.parse().unwrap();
        let (bits, version) = &rows[&id];
        let hex: String = bits
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, row["vector"].as_str().unwrap(), "fresh {id}");
        let want_version = if id <= 4 || id == 8 { 2 } else { 1 };
        assert_eq!(*version, want_version, "fresh {id}: version");
    }
    assert_eq!(tombstones.get(&9), Some(&2));
    assert_eq!(tombstones.get(&21), Some(&2));
    for id in 5..=7 {
        assert!(
            matches!(tombstones.get(&id), None | Some(2)),
            "fresh {id}: {:?}",
            tombstones.get(&id)
        );
    }
    eprintln!(
        "ids 5..=7 deleted before the fold: tombstones {:?}",
        (5..=7).map(|i| tombstones.get(&i)).collect::<Vec<_>>()
    );
}

#[test]
fn the_legacy_index_0_8_rewrote_is_named_hybrid() {
    let d = unpack();
    let locks = lock_source(&d.path().join("M-d").join("data")).unwrap();
    let src = source072::read_vectors(&locks).unwrap();
    assert!(
        src.defects
            .iter()
            .any(|x| x.kind == source072::DefectKind::HybridLegacy && x.detail.contains("legacy")),
        "{:?}",
        src.defects
    );
}

/// M-ab's current index carried as the same incarnation (generation, each
/// row at its version, the source's tombstones at theirs), read back by the
/// independent reader. Once active, a write to a live id and to a deleted
/// one lands strictly above what the source held. An id whose tombstone the
/// source had already dropped (5, deleted before a fold) restarts at 1: the
/// source no longer held that version.
#[test]
fn a_current_index_is_carried_with_its_generation_versions_and_tombstones() {
    if crate::convert::alone_in_a_child(
        "convert::copy::mixed_tests::a_current_index_is_carried_with_its_generation_versions_and_tombstones",
    ) {
        return;
    }
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let d = unpack();
    let src = d.path().join("M-ab").join("data");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let source_generation = {
        let locks = lock_source(&src).unwrap();
        let read = source072::read_vectors(&locks).unwrap();
        read.indexes
            .iter()
            .find(|ix| ix.name == "fresh")
            .unwrap()
            .generation
    };
    let report = crate::convert::run_with(
        &src,
        &to,
        PrefixedKeys::Undeclared,
        crate::convert::budget::DEFAULT_BUDGET,
    );
    let crate::convert::Outcome::Verified(carried) = &report.outcome else {
        panic!("{:?}", report.outcome)
    };
    assert_eq!(
        carried.current,
        [crate::convert::CurrentCarried {
            name: "fresh".into(),
            generation: source_generation,
            rows: 20,
            tombstones: 2
        }]
    );
    let text = std::fs::read_to_string(to.join(REPORT_FILE)).unwrap();
    assert!(
        text.contains("every version the source still represented"),
        "{text}"
    );
    assert!(!text.contains("all history"), "{text}");
    let versions_of = |root: &Path| {
        let locks = lock_reopened(root).unwrap();
        let read = source072::read_vectors(&locks).unwrap();
        assert!(read.whole(), "{:?}", read.defects);
        let (mut rows, mut tombstones, mut generations) =
            (BTreeMap::new(), BTreeMap::new(), BTreeSet::new());
        for ix in read.indexes.iter().filter(|ix| ix.name == "fresh") {
            generations.insert(ix.generation);
            let r = source072::replay_versioned(Path::new("fresh"), &ix.base, &ix.runs, &ix.wal)
                .unwrap();
            rows.extend(r.rows.into_iter().map(|(id, (_, v))| (id, v)));
            tombstones.extend(r.tombstones);
        }
        (generations, rows, tombstones)
    };
    let (generations, rows, tombstones) = versions_of(&to);
    assert_eq!(generations, BTreeSet::from([source_generation]));
    assert_eq!(rows[&0], 2);
    assert_eq!(tombstones, BTreeMap::from([(9, 2), (21, 2)]));
    // Active, then written to.
    let none = crate::conversion_marker::Security {
        auth: crate::conversion_marker::Declared::None,
        quotas: crate::conversion_marker::Declared::None,
    };
    crate::convert::declare(&to, &none).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let s = ShardSet::open(&to, 8).unwrap();
        for id in [0u64, 9, 5] {
            s.vset("fresh", id, vec![0.5, 0.5, 0.5, 0.5], 0, None, None)
                .await
                .unwrap();
        }
        s.shutdown().await.unwrap();
    });
    let (_, rows, tombstones) = versions_of(&to);
    assert_eq!(rows[&0], 3, "a live id at 2 rewritten");
    assert_eq!(rows[&9], 3, "a deleted id, its tombstone at 2");
    assert!(!tombstones.contains_key(&9));
    assert_eq!(
        rows[&5], 1,
        "an id whose tombstone the source no longer held"
    );
}

/// The blob of a payload the V3 log declares (row 8 of `fresh`, rewritten
/// after the fold with a payload) is gone from the value log: a payload the
/// source says exists and cannot produce. Never VERIFIED as a row without one.
#[tokio::test(flavor = "multi_thread")]
async fn a_payload_the_log_declares_and_no_blob_holds_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = unpack();
    let data = d.path().join("M-ab").join("data");
    let generation = {
        let locks = lock_source(&data).unwrap();
        source072::read_vectors(&locks)
            .unwrap()
            .indexes
            .iter()
            .find(|ix| ix.name == "fresh")
            .unwrap()
            .generation
    };
    let key = crate::shard::payload_blob_key(
        0,
        crate::shard::IndexGeneration::new(generation),
        "fresh",
        8,
        2,
    );
    let shard = shard_for(&8u64.to_le_bytes(), 8);
    {
        let vlog = skeg_core::vlog::VLog::open(&data.join(format!("shard-{shard}")))
            .await
            .unwrap();
        assert!(
            vlog.del(&key, skeg_core::Durability::Kernel).await.unwrap(),
            "the blob the test removes"
        );
        vlog.flush().await.unwrap();
    }
    let Converted::Incomplete(why) = convert_variant(d.path(), "M-ab").await else {
        panic!("verified")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("row 8 of fresh") && w.contains("declares")),
        "{why:?}"
    );
}

/// An index registered on some shards and on one neither registered nor
/// present: its rows there are not in the source as any shard reads it.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_missing_from_one_shard_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = unpack();
    let shard3 = d.path().join("M-ab").join("data").join("shard-3");
    let file = shard3.join("vindexes.registry");
    let (reg, defects) = source072::decode_registry(Path::new("r"), &std::fs::read(&file).unwrap());
    assert!(defects.is_empty());
    let mut b = b"SVI3".to_vec();
    let kept: Vec<_> = reg.entries.iter().filter(|e| e.name != "fresh").collect();
    b.extend_from_slice(&(kept.len() as u32).to_le_bytes());
    for e in kept {
        b.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
        b.extend_from_slice(e.name.as_bytes());
        b.extend_from_slice(&e.dim.to_le_bytes());
        b.push(e.kind.unwrap());
        b.extend_from_slice(&e.generation.to_le_bytes());
    }
    std::fs::write(&file, b).unwrap();
    std::fs::remove_dir_all(shard3.join("vindex-fresh")).unwrap();
    let Converted::Incomplete(why) = convert_variant(d.path(), "M-ab").await else {
        panic!("verified")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("fresh") && w.contains("shard-3") && w.contains("7 of 8")),
        "{why:?}"
    );
}

/// A catalogue operation the source left unfinished: the engine resolves it
/// at its next open; a conversion does not guess how.
#[tokio::test(flavor = "multi_thread")]
async fn an_unfinished_catalogue_operation_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = unpack();
    crate::catalog_intent::record(
        &d.path().join("M-ab").join("data"),
        crate::catalog_intent::Op::Create,
        "other",
    )
    .unwrap();
    let Converted::Incomplete(why) = convert_variant(d.path(), "M-ab").await else {
        panic!("verified")
    };
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("create") && w.contains("other") && w.contains("unfinished")),
        "{why:?}"
    );
}
