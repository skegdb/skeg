// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The streamed verification against [`verify_store`], its oracle: the same
//! findings, the same snapshot verdict, the same structure, on stores intact
//! and damaged in every way the oracle tells apart. The boundaries' join is
//! a set here; the caller's is a sort.

use std::collections::BTreeSet;
use std::path::Path;

use super::*;
use crate::Durability;
use crate::vlog::VLog;

/// The join as a set: what the server's sort does, in memory.
#[derive(Default)]
struct InMemory {
    starts: BTreeSet<(u16, u64)>,
    first: Option<(u64, SnapshotCheck)>,
}

impl Boundaries for InMemory {
    fn start(&mut self, segment: u16, offset: u64) -> io::Result<()> {
        self.starts.insert((segment, offset));
        Ok(())
    }
    fn entry(&mut self, ordinal: u64, segment: u16, offset: u64, mismatch: bool) -> io::Result<()> {
        let failed = if !self.starts.contains(&(segment, offset)) {
            Some(SnapshotCheck::NotARecord { segment, offset })
        } else if mismatch {
            Some(SnapshotCheck::EntryMismatch { segment, offset })
        } else {
            None
        };
        if let Some(c) = failed
            && self.first.as_ref().is_none_or(|(o, _)| ordinal < *o)
        {
            self.first = Some((ordinal, c));
        }
        Ok(())
    }
    fn first(&mut self) -> io::Result<Option<(u64, SnapshotCheck)>> {
        Ok(self.first.take())
    }
}

/// The store at `dir` verified streamed, by path and beneath its directory
/// held open: the same both ways.
fn streamed(dir: &Path) -> (Vec<SegmentScan>, SnapshotCheck, Structure) {
    let by_path = verify_store_within(
        crate::vlog::Root::Path(dir),
        &mut |_| ControlFlow::Continue(()),
        &mut InMemory::default(),
    )
    .unwrap();
    let held = skeg_platform::Dir::open(dir).unwrap();
    let beneath = verify_store_within(
        crate::vlog::Root::Dir(&held),
        &mut |_| ControlFlow::Continue(()),
        &mut InMemory::default(),
    )
    .unwrap();
    assert_eq!(
        (&by_path.segments, &by_path.snapshot, by_path.structure),
        (&beneath.segments, &beneath.snapshot, beneath.structure)
    );
    (by_path.segments, by_path.snapshot, by_path.structure)
}

/// The store at `dir` read by the oracle and streamed: everything the oracle
/// says, the same.
fn same(dir: &Path, what: &str) -> SnapshotCheck {
    let oracle = verify_store(dir).unwrap();
    let (scans, check, structure) = streamed(dir);
    assert_eq!(check, oracle.snapshot, "{what}: the snapshot");
    assert_eq!(structure, oracle.structure, "{what}: the structure");
    assert_eq!(scans.len(), oracle.segments.len(), "{what}");
    for (s, o) in scans.iter().zip(&oracle.segments) {
        let want = (
            o.id,
            o.physical_len,
            o.records_end,
            o.batch_end,
            o.stop,
            o.tail_zero,
            o.finding.clone(),
        );
        assert_eq!(
            (
                s.id,
                s.physical_len,
                s.records_end,
                s.batch_end,
                s.stop,
                s.tail_zero,
                s.finding.clone()
            ),
            want,
            "{what}: segment {}",
            s.id
        );
    }
    check
}

async fn store(dir: &Path, snapshot: bool, batch: bool) {
    let v = VLog::open(dir).await.unwrap();
    for i in 0..40u32 {
        v.set(
            format!("key-{i:03}").as_bytes(),
            &vec![i as u8; 50 + i as usize],
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    if batch {
        let keys: Vec<Vec<u8>> = (0..5).map(|i| format!("batch-{i}").into_bytes()).collect();
        let pairs: Vec<(&[u8], &[u8])> = keys
            .iter()
            .map(|k| (k.as_slice(), &b"member"[..]))
            .collect();
        v.set_many(&pairs, Durability::Kernel).await.unwrap();
    }
    if snapshot {
        v.write_snapshot().await.unwrap();
    }
    v.set(b"after", b"the snapshot", Durability::Kernel)
        .await
        .unwrap();
    v.flush().await.unwrap();
}

fn segment0(dir: &Path) -> std::path::PathBuf {
    segment_path(dir, 0)
}

/// The logical end of segment 0 and where `needle` is in it.
fn find(dir: &Path, needle: &[u8]) -> usize {
    let bytes = std::fs::read(segment0(dir)).unwrap();
    bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap()
}

fn poke(path: &Path, at: u64, bytes: &[u8]) {
    use std::os::unix::fs::FileExt;
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .write_all_at(bytes, at)
        .unwrap();
}

fn rewrite_snapshot(dir: &Path, f: impl FnOnce(&mut crate::snapshot::Snapshot)) {
    let mut snap = crate::snapshot::read(dir).unwrap();
    f(&mut snap);
    std::fs::write(
        crate::snapshot::snapshot_path(dir),
        crate::snapshot::encode(snap.hwm, snap.hwm_offset, snap.max_ts, &snap.entries),
    )
    .unwrap();
}

#[tokio::test]
async fn intact_stores_verify_the_same_streamed() {
    for (snapshot, batch) in [(false, false), (true, false), (true, true), (false, true)] {
        let d = tempfile::TempDir::new().unwrap();
        store(d.path(), snapshot, batch).await;
        let check = same(d.path(), &format!("snapshot {snapshot} batch {batch}"));
        assert!(
            matches!(check, SnapshotCheck::Absent | SnapshotCheck::Agrees { .. }),
            "{check:?}"
        );
    }
}

#[tokio::test]
async fn damaged_segments_verify_the_same_streamed() {
    // Whether the oracle calls the damaged store intact: an abandoned batch
    // followed by a whole one is.
    let cases: [(&str, bool, fn(&Path)); 5] = [
        ("a batch cut short by another", true, |dir| {
            // The last member overwritten by a header of another batch of
            // two and its two members: the first batch never completes and
            // recovery abandons it.
            use crate::record::{RecordKind, encode_record};
            let at = find(dir, b"batch-4") as u64 - crate::record::HEADER_SIZE as u64;
            let mut tail = encode_record(b"", &2u32.to_le_bytes(), RecordKind::BatchBegin, 1 << 40);
            for i in 0..2 {
                tail.extend(encode_record(
                    format!("other-{i}").as_bytes(),
                    b"v",
                    RecordKind::Scalar,
                    (1 << 40) + 1 + i,
                ));
            }
            let old = crate::record::padded_record_size(7, 6) * 2;
            tail.resize(tail.len().max(old), 0);
            poke(&segment0(dir), at, &tail);
        }),
        ("damage before data", false, |dir| {
            let at = find(dir, b"key-010") as u64;
            poke(&segment0(dir), at, b"X");
        }),
        ("an unreadable last record", false, |dir| {
            let at = find(dir, b"after") as u64;
            poke(&segment0(dir), at, b"X");
        }),
        ("a record cut by the end", false, |dir| {
            let at = find(dir, b"after") as u64;
            std::fs::OpenOptions::new()
                .write(true)
                .open(segment0(dir))
                .unwrap()
                .set_len(at + 2)
                .unwrap();
        }),
        ("a batch with members missing", false, |dir| {
            // The last member and what follows cut away.
            let at = find(dir, b"batch-4") as u64 - crate::record::HEADER_SIZE as u64;
            std::fs::OpenOptions::new()
                .write(true)
                .open(segment0(dir))
                .unwrap()
                .set_len(at)
                .unwrap();
        }),
    ];
    for (what, intact, damage) in cases {
        let d = tempfile::TempDir::new().unwrap();
        store(d.path(), false, true).await;
        damage(d.path());
        let check = same(d.path(), what);
        assert_eq!(check, SnapshotCheck::Absent, "{what}");
        let oracle = verify_store(d.path()).unwrap();
        assert_eq!(oracle.structure == Structure::Intact, intact, "{what}");
        if intact {
            // The case proves something only if the whole batch after the
            // abandoned one is read.
            let at = find(d.path(), b"other-1") as u64;
            assert!(
                oracle.segments[0].batch_end > at,
                "{what}: the case proves nothing"
            );
        }
    }
}

#[tokio::test]
async fn snapshots_that_disagree_verify_the_same_streamed() {
    type Damage = fn(&Path);
    let cases: [(&str, Damage); 8] = [
        ("a snapshot whose checksum alone is wrong", |dir| {
            // A byte of a key: the structure holds, the checksum does not.
            let p = crate::snapshot::snapshot_path(dir);
            let mut b = std::fs::read(&p).unwrap();
            let at = b.windows(7).position(|w| w == b"key-017").unwrap() + 4;
            b[at] ^= 0x01;
            std::fs::write(p, b).unwrap();
        }),
        ("an undecodable snapshot", |dir| {
            let p = crate::snapshot::snapshot_path(dir);
            let mut b = std::fs::read(&p).unwrap();
            let at = b.len() / 2;
            b[at] ^= 0xff;
            std::fs::write(p, b).unwrap();
        }),
        ("an entry of a segment no scan read", |dir| {
            rewrite_snapshot(dir, |s| s.entries[3].1.segment_id = 9)
        }),
        ("an entry past the valid records", |dir| {
            rewrite_snapshot(dir, |s| s.entries[2].1.offset = 1 << 30)
        }),
        ("an entry inside a record", |dir| {
            rewrite_snapshot(dir, |s| s.entries[1].1.offset += 128)
        }),
        ("an entry of another key", |dir| {
            rewrite_snapshot(dir, |s| s.entries[4].0 = b"key-xyz".to_vec())
        }),
        ("an entry of another size", |dir| {
            rewrite_snapshot(dir, |s| s.entries[5].1.size += 128)
        }),
        ("a resume point inside a batch", |dir| {
            let at = find(dir, b"batch-2") as u64 - crate::record::HEADER_SIZE as u64;
            rewrite_snapshot(dir, |s| s.hwm_offset = at);
        }),
    ];
    for (what, damage) in cases {
        let d = tempfile::TempDir::new().unwrap();
        store(d.path(), true, true).await;
        damage(d.path());
        let check = same(d.path(), what);
        assert!(
            !matches!(check, SnapshotCheck::Absent | SnapshotCheck::Agrees { .. }),
            "{what}: the case proves nothing ({check:?})"
        );
    }
}

/// Of several bad entries, the first in the file is the one said - whether
/// the check that finds it is made streaming or in the caller's join.
#[tokio::test]
async fn the_first_bad_entry_in_the_file_is_the_one_said() {
    for (late, early) in [(9usize, 2usize), (2, 9)] {
        let d = tempfile::TempDir::new().unwrap();
        store(d.path(), true, false).await;
        // One entry off its record (detected by the join), one of an unknown
        // segment (detected while streaming): whichever comes first.
        rewrite_snapshot(d.path(), |s| {
            s.entries[late].1.offset += 128;
            s.entries[early].1.segment_id = 9;
        });
        same(d.path(), &format!("join at {late}, stream at {early}"));
    }
    // Two found streaming: the earlier, not the later.
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), true, false).await;
    rewrite_snapshot(d.path(), |s| {
        s.entries[2].1.segment_id = 9;
        s.entries[5].1.offset = 1 << 30;
    });
    assert_eq!(
        same(d.path(), "two found streaming"),
        SnapshotCheck::UnknownSegment { segment: 9 }
    );
}

/// The largest total the verification of `dir` asks for, and how many
/// times it asks.
fn asked(dir: &Path) -> (u64, usize) {
    let (mut most, mut times) = (0u64, 0usize);
    verify_store_within(
        crate::vlog::Root::Path(dir),
        &mut |total| {
            most = most.max(total);
            times += 1;
            ControlFlow::Continue(())
        },
        &mut InMemory::default(),
    )
    .unwrap();
    (most, times)
}

#[tokio::test]
async fn what_the_verification_holds_does_not_grow_with_the_history() {
    // The same keys overwritten ten times as often: ten times the records,
    // the same few segments, the same largest record.
    let mut most = Vec::new();
    for rounds in [3usize, 30] {
        let d = tempfile::TempDir::new().unwrap();
        let v = VLog::open(d.path()).await.unwrap();
        for r in 0..rounds {
            for i in 0..200u32 {
                v.set(
                    format!("key-{i:03}").as_bytes(),
                    &[r as u8; 64],
                    Durability::Kernel,
                )
                .await
                .unwrap();
            }
        }
        v.write_snapshot().await.unwrap();
        v.flush().await.unwrap();
        drop(v);
        assert_eq!(
            list_segments(d.path()).unwrap().len(),
            1,
            "the case proves nothing"
        );
        assert!(matches!(
            same(d.path(), "history"),
            SnapshotCheck::Agrees { .. }
        ));
        most.push(asked(d.path()).0);
    }
    assert_eq!(most[0], most[1], "{most:?}");
}

#[tokio::test]
async fn every_total_refused_stops_the_verification_as_out_of_memory() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), true, true).await;
    let (most, times) = asked(d.path());
    assert!(times > 3, "the case proves nothing");
    // Refused at each ask in turn: an error saying so, never a verdict.
    for refuse in 0..times {
        let mut n = 0usize;
        let r = verify_store_within(
            crate::vlog::Root::Path(d.path()),
            &mut |total| {
                assert!(total <= most);
                n += 1;
                if n > refuse {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
            &mut InMemory::default(),
        );
        assert_eq!(
            r.expect_err("refused").kind(),
            io::ErrorKind::OutOfMemory,
            "refused at ask {refuse}"
        );
    }
}

#[test]
fn a_snapshot_that_is_no_regular_file_is_an_error_not_a_wait() {
    let d = tempfile::TempDir::new().unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(crate::snapshot::snapshot_path(d.path()))
        .status()
        .unwrap();
    assert!(made.success());
    let held = skeg_platform::Dir::open(d.path()).unwrap();
    let r = verify_store_within(
        crate::vlog::Root::Dir(&held),
        &mut |_| ControlFlow::Continue(()),
        &mut InMemory::default(),
    );
    assert!(r.is_err(), "{r:?}");
}

/// A snapshot there and unreadable is an error, by path as beneath: never
/// a store without one.
#[tokio::test]
async fn a_snapshot_that_cannot_be_opened_is_an_error_not_an_absence() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), true, false).await;
    let p = crate::snapshot::snapshot_path(d.path());
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&p).is_ok() {
        return; // Run as root, permissions prove nothing.
    }
    let by_path = verify_store_within(
        crate::vlog::Root::Path(d.path()),
        &mut |_| ControlFlow::Continue(()),
        &mut InMemory::default(),
    );
    let held = skeg_platform::Dir::open(d.path()).unwrap();
    let beneath = verify_store_within(
        crate::vlog::Root::Dir(&held),
        &mut |_| ControlFlow::Continue(()),
        &mut InMemory::default(),
    );
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(
        by_path.expect_err("by path").kind(),
        io::ErrorKind::PermissionDenied
    );
    assert_eq!(
        beneath.expect_err("beneath").kind(),
        io::ErrorKind::PermissionDenied
    );
}

/// The snapshot's reader asked for, with what the verification holds
/// throughout, before the first entry is read - not left to a record's ask.
#[tokio::test]
async fn the_snapshot_s_reader_is_asked_for_before_it_is_made() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), true, false).await;
    let n = list_segments(d.path()).unwrap().len() as u64;
    let throughout = 2 * n + n * std::mem::size_of::<SegmentScan>() as u64;
    let mut totals = Vec::new();
    verify_store_within(
        crate::vlog::Root::Path(d.path()),
        &mut |total| {
            totals.push(total);
            ControlFlow::Continue(())
        },
        &mut InMemory::default(),
    )
    .unwrap();
    assert!(
        totals.contains(&(throughout + crate::snapshot::STATS_WORKING)),
        "{totals:?}"
    );
}
