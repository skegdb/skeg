// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A reclaim that meets a segment it cannot read to a determinate end stops:
//! an explicit error, the segment untouched and not marked as known, nothing
//! else deleted on what the partial reading gathered, and a reopen that does
//! not take the failure for finished maintenance.
//!
//! The damage is done after the store is open and read clean, as a failing
//! disk would: this is the reclaim's own reading under test, not the open's.

use std::collections::BTreeMap;
use std::path::Path;

use tempfile::TempDir;

use super::*;

const SEG: u64 = 1024;

fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "seg"))
        .map(|e| {
            (
                e.file_name().to_string_lossy().into_owned(),
                std::fs::read(e.path()).unwrap(),
            )
        })
        .collect()
}

fn verified(v: &VLog, id: u16) -> bool {
    segment_at(&v.inner.read_segments.borrow(), id)
        .expect("segment present")
        .verified
        .get()
}

/// Several sealed segments with dead records and tombstones in them.
async fn store(dir: &Path) -> VLog {
    let v = VLog::open_with_max_segment(dir, SEG).await.unwrap();
    for i in 0..20u32 {
        v.set(
            format!("k{i:02}").as_bytes(),
            &[i as u8; 40],
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    for i in 0..10u32 {
        v.set(
            format!("k{i:02}").as_bytes(),
            &[0xEE; 40],
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    for i in 10..13u32 {
        v.del(format!("k{i:02}").as_bytes(), Durability::Kernel)
            .await
            .unwrap();
    }
    v.flush().await.unwrap();
    v
}

/// A checksum broken in segment 0's second record, with records after it.
fn damage_segment_0(dir: &Path) {
    let p = crate::segment::segment_path(dir, 0);
    let mut bytes = std::fs::read(&p).unwrap();
    assert!(
        bytes[256..384].iter().any(|&b| b != 0),
        "a record after the damage"
    );
    bytes[128 + 30] ^= 0xFF;
    std::fs::write(&p, &bytes).unwrap();
}

#[tokio::test]
async fn a_reclaim_over_a_segment_it_cannot_read_to_its_end_fails_and_deletes_nothing() {
    let d = TempDir::new().unwrap();
    let v = store(d.path()).await;
    assert!(verified(&v, 0), "the open read segment 0 clean");
    damage_segment_0(d.path());
    let before = files(d.path());

    let err = v
        .reclaim_all_dead()
        .await
        .expect_err("a reclaim that read half a segment");
    assert!(
        matches!(
            err,
            Error::SegmentUnreadable {
                segment: 0,
                offset: 128
            }
        ),
        "{err:?}"
    );
    let after = files(d.path());
    for (name, bytes) in &before {
        assert_eq!(after.get(name), Some(bytes), "{name} changed or went away");
    }
    assert!(
        !verified(&v, 0),
        "a reading that stopped short made the segment known"
    );
    // The other entry points meet the same refusal.
    assert!(matches!(
        v.compact_segment(0).await,
        Err(Error::SegmentUnreadable { segment: 0, .. })
    ));
    // A single-segment compaction decides on that segment and the index, not
    // on segment 0's partial reading: it may compact another segment, never 0.
    match v.maybe_compact().await {
        Err(Error::SegmentUnreadable { segment: 0, .. }) | Ok(None) => {}
        Ok(Some(id)) => assert_ne!(id, 0, "segment 0 was compacted"),
        Err(e) => panic!("{e:?}"),
    }
    assert_eq!(
        files(d.path()).get("0000000000.seg"),
        before.get("0000000000.seg")
    );
    drop(v);

    // Reopened: the segment is there, byte for byte, still not known, and a
    // reclaim still refuses rather than finding nothing left to do.
    let v = VLog::open_with_max_segment(d.path(), SEG).await.unwrap();
    assert_eq!(
        files(d.path()).get("0000000000.seg"),
        before.get("0000000000.seg")
    );
    assert!(
        !verified(&v, 0),
        "the open took a scan that stopped short for a complete one"
    );
    assert!(v.reclaim_all_dead().await.is_err());
}

#[tokio::test]
async fn damage_in_a_segment_without_tombstones_stops_the_reclaim_before_any_rewrite() {
    // Segment 0 is known to hold no tombstone. A reclaim that skipped its
    // survey for that reason would meet the damage only when compacting it,
    // after other segments had been rewritten on a tally that did not include
    // it.
    let d = TempDir::new().unwrap();
    let v = store(d.path()).await;
    assert!(
        !v.may_hold_a_tombstone(0),
        "fixture: segment 0 holds no tombstone"
    );
    damage_segment_0(d.path());
    let before = files(d.path());
    assert!(v.reclaim_all_dead().await.is_err());
    let after = files(d.path());
    for (name, bytes) in &before {
        assert_eq!(
            after.get(name),
            Some(bytes),
            "{name} was rewritten before the damage was found"
        );
    }
}

#[tokio::test]
async fn a_segment_read_to_its_zero_tail_is_still_reclaimed() {
    let d = TempDir::new().unwrap();
    let v = store(d.path()).await;
    let reclaimed = v.reclaim_all_dead().await.unwrap();
    assert!(reclaimed > 0, "the fixture holds dead bytes");
    for i in 0..20u32 {
        let want: Vec<u8> = if i < 10 {
            vec![0xEE; 40]
        } else if i < 13 {
            vec![]
        } else {
            vec![i as u8; 40]
        };
        let got = v.get(format!("k{i:02}").as_bytes()).await.unwrap();
        assert_eq!(got.as_deref().unwrap_or(&[]), &want[..], "k{i:02}");
    }
}

#[tokio::test]
async fn an_open_through_a_snapshot_does_not_take_a_short_tail_scan_for_a_complete_one() {
    let d = TempDir::new().unwrap();
    let hwm = {
        let v = store(d.path()).await;
        v.write_snapshot().await.unwrap();
        let hwm = v.inner.active.borrow().id;
        for i in 20..44u32 {
            v.set(
                format!("k{i:02}").as_bytes(),
                &[i as u8; 40],
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        v.flush().await.unwrap();
        hwm
    };
    // A segment past the snapshot, not the last: recovery reads it from 0.
    let target = hwm + 1;
    let last = crate::segment::list_segments(d.path())
        .unwrap()
        .into_iter()
        .max()
        .unwrap();
    assert!(target < last, "fixture: a sealed segment past the snapshot");
    let p = crate::segment::segment_path(d.path(), target);
    let mut bytes = std::fs::read(&p).unwrap();
    assert!(
        bytes[256..384].iter().any(|&b| b != 0),
        "a record after the damage"
    );
    bytes[128 + 30] ^= 0xFF;
    std::fs::write(&p, &bytes).unwrap();

    let v = VLog::open_with_max_segment(d.path(), SEG).await.unwrap();
    assert!(
        v.recovered_from().is_some(),
        "fixture: the open went through the snapshot"
    );
    assert!(
        !verified(&v, target),
        "a tail scan that stopped short made the segment known"
    );
}
