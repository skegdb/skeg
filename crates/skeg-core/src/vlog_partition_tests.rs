// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! [`VLog::open_read_only_part`] against the whole read-only open: the union
//! of the partitions is the whole store's live keys, each once, with its
//! value; damage reads the same; nothing is written.

use std::collections::BTreeMap;

use super::*;

type Live = BTreeMap<Vec<u8>, Vec<u8>>;

fn key(i: u64) -> Vec<u8> {
    format!("k{i:06}").into_bytes()
}

/// Keys written, overwritten, deleted, deleted and written again; a
/// snapshot between `before` and the rest unless `snapshot` is false.
async fn churned(dir: &Path, snapshot: bool) {
    let v = VLog::open(dir).await.unwrap();
    for i in 0..400 {
        v.set(&key(i), format!("a{i}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (0..400).step_by(7) {
        v.del(&key(i), Durability::Relaxed).await.unwrap();
    }
    if snapshot {
        v.write_snapshot().await.unwrap();
    }
    for i in (0..400).step_by(3) {
        v.set(&key(i), format!("b{i}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (0..400).step_by(5) {
        v.del(&key(i), Durability::Relaxed).await.unwrap();
    }
    for i in (0..400).step_by(10) {
        v.set(&key(i), format!("c{i}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in 400..450 {
        v.set(&key(i), format!("d{i}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    v.flush().await.unwrap();
}

async fn read_all(v: &VLog) -> Live {
    let mut keys = Vec::new();
    v.for_each_key(|k| keys.push(k.to_vec()));
    let mut live = Live::new();
    for k in keys {
        let value = v
            .get(&k)
            .await
            .unwrap()
            .expect("an indexed key has a value");
        assert!(live.insert(k, value.to_vec()).is_none());
    }
    live
}

async fn whole(dir: &Path) -> Result<Live> {
    let root = skeg_platform::Dir::open(dir).unwrap();
    let lock = skeg_platform::DirLock::acquire_shared(dir).unwrap();
    let v = VLog::open_read_only_beneath(&root, dir, lock).await?;
    Ok(read_all(&v).await)
}

/// Each partition of `of` opened alone, its keys checked to be its own and
/// within its bound; their union.
async fn parts(dir: &Path, of: u16) -> Result<Live> {
    let root = skeg_platform::Dir::open(dir).unwrap();
    let bound = open_bound_partitioned(Root::Dir(&root), &mut |_| {
        std::ops::ControlFlow::Continue(())
    })
    .unwrap();
    let mut union = Live::new();
    for p in 0..of {
        let part = KeyPartition::new(p, of).unwrap();
        let lock = skeg_platform::DirLock::acquire_shared(dir).unwrap();
        let v =
            VLog::open_read_only_part(&root, dir, lock, new_shared_disk(), &bound, part).await?;
        let live = read_all(&v).await;
        let b = bound.of(part);
        assert!(
            b.keys >= live.len() as u64,
            "partition {p} of {of}: {b:?} for {} keys",
            live.len()
        );
        assert!(
            b.key_bytes >= live.keys().map(|k| k.len() as u64).sum::<u64>(),
            "partition {p} of {of}: {b:?}"
        );
        for (k, value) in live {
            assert!(part.holds(&k), "partition {p} of {of} holds {k:?}");
            assert!(union.insert(k, value).is_none(), "a key in two partitions");
        }
    }
    Ok(union)
}

/// Every file of `dir`, its bytes.
fn files(dir: &Path) -> BTreeMap<std::ffi::OsString, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_type().unwrap().is_file())
        .map(|e| (e.file_name(), std::fs::read(e.path()).unwrap()))
        .collect()
}

#[tokio::test]
async fn the_partitions_of_a_churned_store_are_its_live_keys_each_once() {
    for snapshot in [true, false] {
        let d = tempfile::TempDir::new().unwrap();
        churned(d.path(), snapshot).await;
        let expected = whole(d.path()).await.unwrap();
        // Overwritten, deleted, deleted and written again, all present.
        assert_eq!(expected.get(&key(30)).map(Vec::as_slice), Some(&b"c30"[..]));
        assert_eq!(expected.get(&key(3)).map(Vec::as_slice), Some(&b"b3"[..]));
        assert!(!expected.contains_key(&key(5)) && !expected.contains_key(&key(7)));
        assert_eq!(expected.get(&key(1)).map(Vec::as_slice), Some(&b"a1"[..]));
        let before = files(d.path());
        for of in [1u16, 2, 8, 256] {
            assert_eq!(
                parts(d.path(), of).await.unwrap(),
                expected,
                "snapshot {snapshot}, {of} partitions"
            );
        }
        assert_eq!(files(d.path()), before, "a partition's open wrote");
    }
}

#[tokio::test]
async fn a_partition_opened_from_a_snapshot_reads_the_snapshot_and_its_tail() {
    let d = tempfile::TempDir::new().unwrap();
    churned(d.path(), true).await;
    let root = skeg_platform::Dir::open(d.path()).unwrap();
    let bound = open_bound_partitioned(Root::Dir(&root), &mut |_| {
        std::ops::ControlFlow::Continue(())
    })
    .unwrap();
    assert!(bound.whole.from_snapshot);
    // A bucket's counts sum to the whole bound's.
    let sum: (u64, u64) = (0..4)
        .map(|p| bound.of(KeyPartition::new(p, 4).unwrap()))
        .fold((0, 0), |(k, b), o| (k + o.keys, b + o.key_bytes));
    assert_eq!(sum, (bound.whole.keys, bound.whole.key_bytes));
}

/// Keys all in one bucket: that partition holds them all, within its
/// bound; the others hold none and are bounded at none.
#[tokio::test]
async fn keys_all_in_one_bucket_fill_one_partition_and_leave_the_others_empty() {
    let d = tempfile::TempDir::new().unwrap();
    let crowded: Vec<Vec<u8>> = (0u64..)
        .map(key)
        .filter(|k| crate::partition::bucket_of(k) == 4)
        .take(300)
        .collect();
    {
        let v = VLog::open(d.path()).await.unwrap();
        for k in &crowded {
            v.set(k, b"x", Durability::Relaxed).await.unwrap();
        }
        v.write_snapshot().await.unwrap();
        v.del(&crowded[0], Durability::Relaxed).await.unwrap();
        v.flush().await.unwrap();
    }
    let root = skeg_platform::Dir::open(d.path()).unwrap();
    let bound = open_bound_partitioned(Root::Dir(&root), &mut |_| {
        std::ops::ControlFlow::Continue(())
    })
    .unwrap();
    for p in 0..8u16 {
        let b = bound.of(KeyPartition::new(p, 8).unwrap());
        if p == 4 {
            assert!(b.keys >= 299, "{b:?}");
        } else {
            assert_eq!((b.keys, b.key_bytes), (0, 0), "partition {p}: {b:?}");
        }
    }
    let expected = whole(d.path()).await.unwrap();
    assert_eq!(expected.len(), 299);
    assert_eq!(parts(d.path(), 8).await.unwrap(), expected);
}

/// The first record holding `k` in `seg`, from its end: its offset.
fn last_record_of(seg: &Path, k: &[u8]) -> usize {
    let bytes = std::fs::read(seg).unwrap();
    bytes
        .windows(k.len())
        .rposition(|w| w == k)
        .expect("the key is in the segment")
}

/// A damaged record or a cut tail, past the snapshot or with none: the
/// partitions read what the whole open reads, or fail as it fails.
#[tokio::test]
async fn damage_reads_the_same_whole_or_by_partition() {
    for snapshot in [true, false] {
        for damage in ["flipped", "cut"] {
            let d = tempfile::TempDir::new().unwrap();
            churned(d.path(), snapshot).await;
            let seg = segment_path(d.path(), *list_segments(d.path()).unwrap().last().unwrap());
            // A key of the tail, written once, in partition 1 of 2: the
            // damage is outside partition 0.
            let victim = (400u64..450)
                .map(key)
                .find(|k| KeyPartition::new(1, 2).unwrap().holds(k))
                .unwrap();
            let at = last_record_of(&seg, &victim);
            let mut bytes = std::fs::read(&seg).unwrap();
            if damage == "flipped" {
                bytes[at] ^= 0xff;
            } else {
                bytes.truncate(at + 2);
            }
            std::fs::write(&seg, bytes).unwrap();
            let before = files(d.path());
            let expected = whole(d.path()).await;
            let got = parts(d.path(), 2).await;
            match (&expected, &got) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b, "snapshot {snapshot}, {damage}");
                    assert!(
                        !a.contains_key(&victim),
                        "snapshot {snapshot}, {damage}: the damaged record read"
                    );
                }
                (Err(a), Err(b)) => assert_eq!(
                    a.to_string(),
                    b.to_string(),
                    "snapshot {snapshot}, {damage}"
                ),
                _ => panic!(
                    "snapshot {snapshot}, {damage}: whole {:?}, by partition {:?}",
                    expected.as_ref().map(BTreeMap::len),
                    got.as_ref().map(BTreeMap::len)
                ),
            }
            assert_eq!(
                files(d.path()),
                before,
                "snapshot {snapshot}, {damage}: a read-only open wrote"
            );
        }
    }
}

/// A snapshot that names a segment gone is dropped by the partition as by
/// the whole open, which then reads every segment.
#[tokio::test]
async fn a_snapshot_naming_a_missing_segment_is_dropped_by_the_partition_too() {
    let d = tempfile::TempDir::new().unwrap();
    churned(d.path(), true).await;
    let snap = snapshot::read(d.path()).unwrap();
    let mut entries = snap.entries;
    entries[0].1.segment_id = 999;
    snapshot::write(d.path(), snap.hwm, snap.hwm_offset, snap.max_ts, &entries).unwrap();
    let expected = whole(d.path()).await.unwrap();
    assert_eq!(parts(d.path(), 4).await.unwrap(), expected);
}
