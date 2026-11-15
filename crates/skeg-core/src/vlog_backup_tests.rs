// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A hot copy's pins against a compaction's retirement: a segment a lease
//! holds stays on disk as the file the lease named, one a compaction has
//! decided to retire is in no later cut, and the cut is the segments alone.

use super::*;
use crate::backup::{BackupError, BackupLimits, BackupOptions};

thread_local! {
    /// Run once by the next Begin on this thread, between its cut and its
    /// barrier.
    pub(super) static BEFORE_BARRIER: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}
use crate::failpoint::{
    CommitFailpoint, ReclaimFailpoint, arm_at, arm_reclaim_at, disarm_at, disarm_reclaim_at,
    file_key, fired_at, fired_reclaim_at,
};

/// A store whose oldest sealed segment holds only dead records: what a
/// compaction retires without relocating anything.
async fn with_a_dead_segment(dir: &std::path::Path) -> (VLog, u16) {
    {
        let v = VLog::open_with_max_segment(dir, 4096).await.unwrap();
        for i in 0..64u32 {
            v.set(
                format!("dead{i}").as_bytes(),
                &[0u8; 64],
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.del(format!("dead{i}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
        v.set(b"live", b"1", Durability::Kernel).await.unwrap();
    }
    let v = VLog::open_with_max_segment(dir, 4096).await.unwrap();
    let active = v.inner.active.borrow().id;
    assert!(active > 0, "the fixture has sealed segments");
    (v, 0)
}

fn identity(path: &std::path::Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path).unwrap();
    (m.dev(), m.ino())
}

#[tokio::test]
async fn a_compaction_leaves_a_segment_a_lease_holds() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let path = segment_path(dir.path(), seg);
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let held = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .cloned()
        .expect("the cut holds the sealed segment");
    v.compact_segment(seg).await.unwrap();
    assert!(
        path.exists(),
        "a compaction unlinked a segment a lease holds"
    );
    assert_eq!(
        identity(&path),
        (held.object.dev, held.object.ino),
        "the file there is the one the lease named"
    );
    drop(lease);
    v.compact_segment(seg).await.unwrap();
    assert!(
        !path.exists(),
        "once no lease holds it, the next pass retires it"
    );
    assert_eq!(v.get(b"live").await.unwrap().as_deref(), Some(&b"1"[..]));
}

/// Decided before the Begin: the unlink fails, the file stays in the
/// inventory, and the cut does not take it.
#[tokio::test]
async fn a_segment_decided_for_retirement_is_in_no_later_cut() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let key = {
        let segs = v.inner.read_segments.borrow();
        file_key(&segment_at(&segs, seg).unwrap().file)
    };
    arm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
    let failed = v.compact_segment(seg).await;
    disarm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
    assert!(
        failed.is_err() && fired_reclaim_at(ReclaimFailpoint::SourceUnlink, key),
        "{failed:?}"
    );
    assert!(segment_path(dir.path(), seg).exists());
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    assert!(
        lease.inventory().iter().all(|e| e.object.segment != seg),
        "a retired segment in the cut: {:?}",
        lease.inventory()
    );
}

/// The cut is the segments, each under its own name and its file's identity,
/// in id order; nothing else of the directory.
#[tokio::test]
async fn the_cut_is_the_segments_alone() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    v.write_snapshot().await.unwrap();
    assert!(dir.path().join("index.snapshot").exists());
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let ids: Vec<u16> = lease.inventory().iter().map(|e| e.object.segment).collect();
    let mut on_disk = list_segments(dir.path()).unwrap();
    on_disk.sort_unstable();
    assert_eq!(ids, on_disk);
    for e in lease.inventory() {
        assert_eq!(
            e.path,
            segment_path(std::path::Path::new(""), e.object.segment)
        );
        assert_eq!(
            identity(&dir.path().join(&e.path)),
            (e.object.dev, e.object.ino)
        );
        assert_eq!(e.object.session, lease.session());
    }
}

/// The recipe holds without the snapshot: the cut's segments, each copied to
/// its prefix into a new directory, open by the native recovery to every
/// value the store held at the cut - overwritten, deleted and batched ones
/// included - though the store had a snapshot.
#[tokio::test]
async fn a_copy_of_the_cut_opens_by_the_native_recovery() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    for i in 0..40u32 {
        v.set(
            format!("k{i}").as_bytes(),
            format!("first{i}").as_bytes(),
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    for i in (0..40u32).step_by(3) {
        v.set(
            format!("k{i}").as_bytes(),
            format!("second{i}").as_bytes(),
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    for i in (1..40u32).step_by(5) {
        v.del(format!("k{i}").as_bytes(), Durability::Kernel)
            .await
            .unwrap();
    }
    v.set_many(&[(b"b1", b"x"), (b"b2", b"y")], Durability::Kernel)
        .await
        .unwrap();
    v.write_snapshot().await.unwrap();
    let keys: Vec<Vec<u8>> = (0..40u32)
        .map(|i| format!("k{i}").into_bytes())
        .chain([b"b1".to_vec(), b"b2".to_vec(), b"live".to_vec()])
        .collect();
    let mut at_cut = Vec::new();
    for k in &keys {
        at_cut.push(v.get(k).await.unwrap());
    }
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let staging = tempfile::TempDir::new().unwrap();
    for e in lease.inventory() {
        let bytes = std::fs::read(dir.path().join(&e.path)).unwrap();
        std::fs::write(
            staging.path().join(&e.path),
            &bytes[..e.prefix_len as usize],
        )
        .unwrap();
    }
    assert!(!staging.path().join("index.snapshot").exists());
    let copy = VLog::open_with_max_segment(staging.path(), 4096)
        .await
        .unwrap();
    for (k, want) in keys.iter().zip(&at_cut) {
        assert_eq!(
            &copy.get(k).await.unwrap(),
            want,
            "{}",
            String::from_utf8_lossy(k)
        );
    }
}

fn active_file(v: &VLog) -> Arc<PlatformFile> {
    let id = v.inner.active.borrow().id;
    let segs = v.inner.read_segments.borrow();
    segment_at(&segs, id).unwrap().file.clone()
}

/// Set in a durability test's child: the body runs there, alone, so no other
/// test's barrier syncs its files first and no armed failpoint reaches another.
const CHILD: &str = "SKEG_TEST_BACKUP_DURABILITY";

/// Run `test` in a child process once per durability model, the body alone.
fn per_model(test: &str) {
    for model in ["per-file", "device-global"] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                &format!("vlog::backup_tests::{test}"),
                "--exact",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("SKEG_DURABILITY_MODEL", model)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{model}: {}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("BODY-RAN"),
            "{model}: the body did not run"
        );
    }
}

/// The cut's bytes are durable before the lease is given: records written
/// `Relaxed`, so nothing has synced them, are synced by the Begin.
#[tokio::test]
async fn the_cut_is_synced_before_the_lease_is_given() {
    if std::env::var_os(CHILD).is_none() {
        return per_model("the_cut_is_synced_before_the_lease_is_given");
    }
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    for i in 0..8u32 {
        v.set(format!("r{i}").as_bytes(), b"relaxed", Durability::Relaxed)
            .await
            .unwrap();
    }
    let file = active_file(&v);
    let before = file.sync_count();
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    assert!(
        file.sync_count() > before,
        "the lease was given with the cut's last records unsynced"
    );
    let last = lease.inventory().last().unwrap();
    assert_eq!(last.object.segment, v.inner.active.borrow().id);
    println!("BODY-RAN");
}

/// A barrier that fails ends the lineage: that Begin is refused and holds
/// nothing, and no later Begin is taken in this open, though the sync now
/// succeeds.
#[tokio::test]
async fn a_failed_sync_ends_the_lineage_of_cuts() {
    if std::env::var_os(CHILD).is_none() {
        return per_model("a_failed_sync_ends_the_lineage_of_cuts");
    }
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    v.set(b"r", b"relaxed", Durability::Relaxed).await.unwrap();
    let key = file_key(&active_file(&v));
    let points = [
        CommitFailpoint::PerFileBatchSync,
        CommitFailpoint::SharedBatchSync,
    ];
    for fp in points {
        arm_at(fp, key);
    }
    let failed = v.begin_backup(BackupOptions::default()).await;
    for fp in points {
        disarm_at(fp, key);
    }
    assert!(
        points.iter().any(|fp| fired_at(*fp, key)),
        "no sync of the cut was attempted"
    );
    assert!(
        matches!(failed, Err(crate::backup::BackupError::DurabilityFault(_))),
        "{failed:?}"
    );
    v.compact_segment(seg).await.unwrap();
    assert!(
        !segment_path(dir.path(), seg).exists(),
        "a refused Begin left its pins"
    );
    let again = v.begin_backup(BackupOptions::default()).await;
    assert!(
        matches!(again, Err(crate::backup::BackupError::LineageFailed)),
        "{again:?}"
    );
    println!("BODY-RAN");
}

/// A read is the object's prefix as the file the cut pinned holds it, in
/// chunks no larger than asked; empty at the prefix's end; refused past it,
/// for no bytes, and for an object of another session.
#[tokio::test]
async fn a_read_is_the_pinned_prefix_and_nothing_else() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let e = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .cloned()
        .unwrap();
    let mut read = Vec::new();
    while (read.len() as u64) < e.prefix_len {
        let chunk = lease.read(e.object, read.len() as u64, 1000).await.unwrap();
        assert!(!chunk.as_ref().is_empty() && chunk.as_ref().len() <= 1000);
        read.extend_from_slice(chunk.as_ref());
    }
    let on_disk = std::fs::read(dir.path().join(&e.path)).unwrap();
    assert_eq!(read, on_disk[..e.prefix_len as usize]);
    assert!(
        lease
            .read(e.object, e.prefix_len, 1000)
            .await
            .unwrap()
            .as_ref()
            .is_empty(),
        "the end of the prefix is an empty chunk"
    );
    use crate::backup::BackupError::InvalidRequest;
    assert!(matches!(
        lease.read(e.object, e.prefix_len + 1, 1000).await,
        Err(InvalidRequest(_))
    ));
    assert!(matches!(
        lease.read(e.object, 0, 0).await,
        Err(InvalidRequest(_))
    ));
    let other = v.begin_backup(BackupOptions::default()).await.unwrap();
    let theirs = other
        .inventory()
        .iter()
        .find(|o| o.object.segment == seg)
        .unwrap()
        .object;
    assert!(
        matches!(lease.read(theirs, 0, 10).await, Err(InvalidRequest(_))),
        "another session's object read"
    );
}

/// Close admits no new read, and keeps what was admitted: a chunk handed out
/// and a read in flight. The lease gives up its own pins though it is still
/// held: once the chunks are gone the segment is retired. The store keeps
/// serving writes throughout.
#[tokio::test]
async fn close_keeps_what_it_admitted_and_admits_nothing_new() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let path = segment_path(dir.path(), seg);
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let object = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .unwrap()
        .object;
    let chunk = lease.read(object, 0, 64).await.unwrap();
    let (in_flight, ()) = tokio::join!(lease.read(object, 64, 64), async { lease.close() });
    let in_flight = in_flight.expect("a read admitted before Close finishes");
    assert!(matches!(
        lease.read(object, 0, 64).await,
        Err(crate::backup::BackupError::LeaseClosed)
    ));
    v.set(b"after-close", b"1", Durability::Kernel)
        .await
        .unwrap();
    v.compact_segment(seg).await.unwrap();
    assert!(path.exists(), "a segment unlinked under a chunk still held");
    drop((chunk, in_flight));
    v.compact_segment(seg).await.unwrap();
    assert!(!path.exists(), "a closed lease, still held, kept its pins");
    assert_eq!(
        v.get(b"after-close").await.unwrap().as_deref(),
        Some(&b"1"[..])
    );
    drop(lease);
}

/// A read whose caller is gone keeps its segment pinned for as long as its
/// job runs: the job is queued behind a held blocking thread, the caller's
/// future and the lease are dropped, and the pin stays until the job ends.
#[test]
fn a_cancelled_read_keeps_its_pin_until_its_job_ends() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = tempfile::TempDir::new().unwrap();
        let (v, seg) = with_a_dead_segment(dir.path()).await;
        let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
        let object = lease
            .inventory()
            .iter()
            .find(|e| e.object.segment == seg)
            .unwrap()
            .object;
        let (hold_tx, hold_rx) = std::sync::mpsc::channel::<()>();
        let (busy_tx, busy_rx) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || {
            busy_tx.send(()).unwrap();
            hold_rx.recv().unwrap();
        });
        busy_rx.recv().unwrap();
        {
            let mut read = std::pin::pin!(lease.read(object, 0, 64));
            tokio::select! {
                biased;
                _ = &mut read => panic!("the read ran with the blocking pool held"),
                () = tokio::task::yield_now() => {}
            }
        }
        drop(lease);
        assert!(
            v.inner.pins.lock().is_pinned(seg),
            "the pin went with the caller, the read's job still queued"
        );
        hold_tx.send(()).unwrap();
        blocker.await.unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while v.inner.pins.lock().is_pinned(seg) {
            assert!(
                std::time::Instant::now() < deadline,
                "the read's job never let its pin go"
            );
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        v.compact_segment(seg).await.unwrap();
        assert!(!segment_path(dir.path(), seg).exists());
    });
}

/// A sync that failed in ordinary writing, before any Begin, ends the
/// lineage: the fault disarmed, the next Begin is still refused.
#[tokio::test]
async fn a_sync_failed_before_any_begin_ends_the_lineage() {
    if std::env::var_os(CHILD).is_none() {
        return per_model("a_sync_failed_before_any_begin_ends_the_lineage");
    }
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    let key = file_key(&active_file(&v));
    let points = [
        CommitFailpoint::PerFileBatchSync,
        CommitFailpoint::SharedBatchSync,
    ];
    for fp in points {
        arm_at(fp, key);
    }
    let write = v.set(b"k", b"v", Durability::Kernel).await;
    for fp in points {
        disarm_at(fp, key);
    }
    assert!(
        write.is_err() && points.iter().any(|fp| fired_at(*fp, key)),
        "the write's sync did not fail: {write:?}"
    );
    v.set(b"k2", b"v", Durability::Kernel).await.unwrap();
    let begun = v.begin_backup(BackupOptions::default()).await;
    assert!(
        matches!(begun, Err(crate::backup::BackupError::LineageFailed)),
        "{begun:?}"
    );
    println!("BODY-RAN");
}

/// Two openings of one store number their sessions alike; their objects are
/// still told apart by the opening.
#[tokio::test]
async fn an_object_names_the_opening_it_was_cut_from() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    let first = v
        .begin_backup(BackupOptions::default())
        .await
        .unwrap()
        .inventory()[0]
        .object;
    drop(v);
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    let second = v
        .begin_backup(BackupOptions::default())
        .await
        .unwrap()
        .inventory()[0]
        .object;
    assert_eq!(
        (first.session, first.segment, first.dev, first.ino),
        (second.session, second.segment, second.dev, second.ino)
    );
    assert_ne!(first.opening, second.opening);
    assert_ne!(first, second);
}

/// A segment whose sync failed and that a compaction then retired still ends
/// the lineage: it is gone from the inventory, the history it held is not.
#[tokio::test]
async fn a_retired_segment_that_met_a_failed_sync_ends_the_lineage() {
    if std::env::var_os(CHILD).is_none() {
        return per_model("a_retired_segment_that_met_a_failed_sync_ends_the_lineage");
    }
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    let first = v.inner.active.borrow().id;
    let key = file_key(&active_file(&v));
    let points = [
        CommitFailpoint::PerFileBatchSync,
        CommitFailpoint::SharedBatchSync,
    ];
    for fp in points {
        arm_at(fp, key);
    }
    let failed = v.set(b"dead-first", b"v", Durability::Kernel).await;
    for fp in points {
        disarm_at(fp, key);
    }
    assert!(failed.is_err(), "the sync did not fail: {failed:?}");
    v.del(b"dead-first", Durability::Kernel).await.unwrap();
    let mut i = 0u32;
    while v.inner.active.borrow().id == first {
        v.set(
            format!("dead{i}").as_bytes(),
            &[0u8; 64],
            Durability::Kernel,
        )
        .await
        .unwrap();
        v.del(format!("dead{i}").as_bytes(), Durability::Kernel)
            .await
            .unwrap();
        i += 1;
    }
    v.compact_segment(first).await.unwrap();
    assert!(
        !segment_path(dir.path(), first).exists(),
        "the segment that met the failed sync was not retired"
    );
    let begun = v.begin_backup(BackupOptions::default()).await;
    assert!(
        matches!(begun, Err(crate::backup::BackupError::LineageFailed)),
        "{begun:?}"
    );
    println!("BODY-RAN");
}

/// What a cut of `v` retains: every segment it would pin, at the cap a
/// segment's file is preallocated to.
fn cut_bytes(v: &VLog) -> u64 {
    v.inner.read_segments.borrow().len() as u64 * v.inner.max_seg_size
}

fn limits(leases: usize, retention: u64, chunks: u64) -> BackupLimits {
    BackupLimits {
        max_leases: leases,
        retention_bytes: retention,
        chunk_bytes: chunks,
    }
}

fn opts(ttl_ms: u64, retention: u64, chunk: usize) -> BackupOptions {
    BackupOptions {
        ttl: std::time::Duration::from_millis(ttl_ms),
        retention_limit: retention,
        max_chunk_bytes: chunk,
        begin_deadline: None,
    }
}

/// A lease's own limit covers its whole inventory, each segment at its
/// file's cap: one byte short is refused and pins nothing, exactly enough
/// is given.
#[tokio::test]
async fn a_lease_past_its_own_retention_limit_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let bytes = cut_bytes(&v);
    let refused = v.begin_backup(opts(60_000, bytes - 1, 4096)).await;
    assert!(
        matches!(refused, Err(BackupError::RetentionExceeded { .. })),
        "{refused:?}"
    );
    assert!(
        !v.inner.pins.lock().is_pinned(seg),
        "a refused Begin pinned"
    );
    let lease = v.begin_backup(opts(60_000, bytes, 4096)).await.unwrap();
    assert_eq!(lease.status().retained_bytes, bytes);
}

/// The owner's aggregate counts a file once however many leases hold it,
/// and a file by its identity: two cuts of the same segments fit in one
/// cut's bytes; one byte less admits neither.
#[tokio::test]
async fn the_aggregate_counts_a_held_file_once() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    let bytes = cut_bytes(&v);
    v.set_backup_limits(limits(4, bytes - 1, 1 << 20));
    assert!(matches!(
        v.begin_backup(BackupOptions::default()).await,
        Err(BackupError::RetentionExceeded { .. })
    ));
    v.set_backup_limits(limits(4, bytes, 1 << 20));
    let first = v.begin_backup(BackupOptions::default()).await.unwrap();
    let second = v.begin_backup(BackupOptions::default()).await.unwrap();
    assert_eq!(
        second.status().aggregate_bytes,
        bytes,
        "a file two leases hold counted twice"
    );
    drop((first, second));
}

/// A segment the store adds after a cut is a new file: the aggregate grows
/// by it, and a lease that would take it past the limit is refused while
/// the earlier one still holds its own.
#[tokio::test]
async fn a_new_file_is_charged_on_top_of_what_is_held() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    v.set(b"k", b"v", Durability::Kernel).await.unwrap();
    let one = cut_bytes(&v);
    v.set_backup_limits(limits(4, one, 1 << 20));
    let first = v.begin_backup(BackupOptions::default()).await.unwrap();
    for i in 0..64u32 {
        v.set(
            format!("fill{i}").as_bytes(),
            &[0u8; 64],
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    assert!(cut_bytes(&v) > one, "the fixture rotated");
    assert!(matches!(
        v.begin_backup(BackupOptions::default()).await,
        Err(BackupError::RetentionExceeded { .. })
    ));
    drop(first);
    v.set_backup_limits(limits(4, cut_bytes(&v), 1 << 20));
    v.begin_backup(BackupOptions::default()).await.unwrap();
}

/// The owner bounds the leases at once: one more is Busy, and a closed or
/// expired one no longer counts.
#[tokio::test]
async fn leases_past_the_owners_count_are_busy() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    v.set_backup_limits(limits(1, u64::MAX, 1 << 20));
    let first = v.begin_backup(BackupOptions::default()).await.unwrap();
    assert!(matches!(
        v.begin_backup(BackupOptions::default()).await,
        Err(BackupError::Busy(_))
    ));
    first.close();
    let second = v.begin_backup(opts(30, u64::MAX, 4096)).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    v.begin_backup(BackupOptions::default())
        .await
        .expect("an expired lease still counted");
    drop((first, second));
}

/// Past its deadline a lease admits nothing and holds no pin, though it is
/// still held; a chunk read before it keeps its segment until dropped.
#[tokio::test]
async fn an_expired_lease_keeps_only_what_it_admitted() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let path = segment_path(dir.path(), seg);
    let lease = v.begin_backup(opts(1000, u64::MAX, 4096)).await.unwrap();
    let object = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .unwrap()
        .object;
    let chunk = lease.read(object, 0, 64).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
    assert!(matches!(
        lease.read(object, 0, 64).await,
        Err(BackupError::LeaseExpired)
    ));
    v.compact_segment(seg).await.unwrap();
    assert!(path.exists(), "expiry refunded a live chunk's pin");
    drop(chunk);
    v.compact_segment(seg).await.unwrap();
    assert!(
        !path.exists(),
        "an expired lease, still held, kept its pins"
    );
    drop(lease);
}

/// Renew moves the deadline only while the lease is live; a zero or
/// overflowing TTL is refused; it changes no object of the cut.
#[tokio::test]
async fn renew_moves_the_deadline_only_while_the_lease_is_live() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let lease = v.begin_backup(opts(1000, u64::MAX, 4096)).await.unwrap();
    let inventory = lease.inventory().to_vec();
    let object = inventory
        .iter()
        .find(|e| e.object.segment == seg)
        .unwrap()
        .object;
    assert!(matches!(
        lease.renew(std::time::Duration::ZERO),
        Err(BackupError::InvalidRequest(_))
    ));
    assert!(matches!(
        lease.renew(std::time::Duration::MAX),
        Err(BackupError::InvalidRequest(_))
    ));
    let before = lease.status().deadline;
    let status = lease.renew(std::time::Duration::from_secs(60)).unwrap();
    assert!(status.deadline > before);
    tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
    lease
        .read(object, 0, 64)
        .await
        .expect("the renewed lease expired at its first deadline");
    assert_eq!(lease.inventory(), &inventory[..]);
    let short = v.begin_backup(opts(30, u64::MAX, 4096)).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    assert!(
        matches!(
            short.renew(std::time::Duration::from_secs(60)),
            Err(BackupError::LeaseExpired)
        ),
        "an expired lease came back"
    );
    lease.close();
    assert!(matches!(
        lease.renew(std::time::Duration::from_secs(60)),
        Err(BackupError::LeaseClosed)
    ));
}

/// A read asks for at most the lease's chunk size; options that would
/// admit no read, or no deadline, give no lease.
#[tokio::test]
async fn a_read_is_bounded_by_the_leases_chunk_size() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    for bad in [opts(0, u64::MAX, 16), opts(60_000, u64::MAX, 0)] {
        assert!(matches!(
            v.begin_backup(bad).await,
            Err(BackupError::InvalidRequest(_))
        ));
    }
    let huge = BackupOptions {
        ttl: std::time::Duration::MAX,
        ..BackupOptions::default()
    };
    assert!(matches!(
        v.begin_backup(huge).await,
        Err(BackupError::InvalidRequest(_))
    ));
    assert!(
        !v.inner.pins.lock().is_pinned(seg),
        "a refused Begin pinned"
    );
    let lease = v.begin_backup(opts(60_000, u64::MAX, 16)).await.unwrap();
    let object = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .unwrap()
        .object;
    assert_eq!(lease.read(object, 0, 16).await.unwrap().as_ref().len(), 16);
    assert!(matches!(
        lease.read(object, 0, 17).await,
        Err(BackupError::InvalidRequest(_))
    ));
}

/// Live chunks are charged to the owner's memory for them from admission
/// to drop, an empty one included: past it a read is Busy.
#[tokio::test]
async fn live_chunks_are_charged_until_dropped() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    v.set_backup_limits(limits(4, u64::MAX, 100));
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let e = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .cloned()
        .unwrap();
    let first = lease.read(e.object, 0, 64).await.unwrap();
    assert!(matches!(
        lease.read(e.object, 64, 64).await,
        Err(BackupError::Busy(_))
    ));
    let second = lease.read(e.object, 64, 36).await.unwrap();
    assert!(
        matches!(
            lease.read(e.object, e.prefix_len, 64).await,
            Err(BackupError::Busy(_))
        ),
        "an empty chunk was free"
    );
    drop((first, second));
    lease
        .read(e.object, 0, 100)
        .await
        .expect("dropped chunks still charged");
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}

/// The digest of an object is SHA-256 of its prefix as the pinned file
/// holds it, and the same when asked again.
#[tokio::test]
async fn a_digest_is_the_sha256_of_the_pinned_prefix() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    let lease = v.begin_backup(opts(60_000, u64::MAX, 4096)).await.unwrap();
    for e in lease.inventory().to_vec() {
        let on_disk = std::fs::read(dir.path().join(&e.path)).unwrap();
        let a = lease.object_digest(e.object).await.unwrap();
        assert_eq!(
            (a.object, a.prefix_len, a.sha256),
            (
                e.object,
                e.prefix_len,
                sha256(&on_disk[..e.prefix_len as usize])
            )
        );
        assert_eq!(lease.object_digest(e.object).await.unwrap(), a);
    }
}

/// Seal needs every object attested and no work in flight; its receipt
/// carries the attestations in inventory order, bound as the consumer
/// recomputes them.
#[tokio::test]
async fn seal_needs_every_object_attested_and_nothing_in_flight() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let lease = v.begin_backup(opts(60_000, u64::MAX, 4096)).await.unwrap();
    let inventory = lease.inventory().to_vec();
    assert!(inventory.len() > 1, "the fixture has more than one object");
    lease.object_digest(inventory[0].object).await.unwrap();
    assert!(
        matches!(lease.seal(), Err(BackupError::InvalidRequest(_))),
        "sealed with an object unattested"
    );
    for e in &inventory {
        lease.object_digest(e.object).await.unwrap();
    }
    let object = inventory
        .iter()
        .find(|e| e.object.segment == seg)
        .unwrap()
        .object;
    let (read, sealed) = tokio::join!(lease.read(object, 0, 64), async { lease.seal() });
    assert!(
        matches!(sealed, Err(BackupError::Busy(_))),
        "sealed with a read in flight: {sealed:?}"
    );
    drop(read.unwrap());
    let receipt = lease.seal().unwrap();
    assert_eq!(
        receipt
            .attestations
            .iter()
            .map(|a| a.object)
            .collect::<Vec<_>>(),
        inventory.iter().map(|e| e.object).collect::<Vec<_>>()
    );
    assert_eq!(
        receipt.binding,
        manifest_binding(&lease, &receipt.attestations)
    );
    assert_eq!(
        (receipt.context.opening, receipt.context.session),
        (object.opening, object.session)
    );
}

/// After Seal nothing is admitted, the lease pins nothing of its own, and a
/// chunk handed out before it keeps its segment until dropped.
#[tokio::test]
async fn a_sealed_lease_admits_nothing_and_keeps_its_chunks() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let path = segment_path(dir.path(), seg);
    let lease = v.begin_backup(opts(60_000, u64::MAX, 4096)).await.unwrap();
    let object = lease
        .inventory()
        .iter()
        .find(|e| e.object.segment == seg)
        .unwrap()
        .object;
    let chunk = lease.read(object, 0, 64).await.unwrap();
    for e in lease.inventory().to_vec() {
        lease.object_digest(e.object).await.unwrap();
    }
    lease.seal().unwrap();
    assert!(matches!(
        lease.read(object, 0, 64).await,
        Err(BackupError::Sealed)
    ));
    assert!(matches!(
        lease.object_digest(object).await,
        Err(BackupError::Sealed)
    ));
    assert!(matches!(
        lease.renew(std::time::Duration::from_secs(1)),
        Err(BackupError::Sealed)
    ));
    assert!(matches!(lease.seal(), Err(BackupError::Sealed)));
    v.compact_segment(seg).await.unwrap();
    assert!(path.exists(), "Seal dropped a delivered chunk's pin");
    drop(chunk);
    v.compact_segment(seg).await.unwrap();
    assert!(!path.exists(), "a sealed lease, still held, kept its pins");
    drop(lease);
}

/// The consumer's whole path: copy each object's prefix, check it against
/// the producer's attestation, seal, check the binding, and open the copy
/// with the native recovery to find every key of the cut.
#[tokio::test]
async fn a_copy_checked_against_its_receipt_opens_with_the_cut() {
    let dir = tempfile::TempDir::new().unwrap();
    let copy = tempfile::TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    for i in 0..48u32 {
        v.set(
            format!("k{i}").as_bytes(),
            format!("v{i}").as_bytes(),
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    let lease = v.begin_backup(opts(60_000, u64::MAX, 1000)).await.unwrap();
    v.set(b"after", b"cut", Durability::Kernel).await.unwrap();
    let mut local = Vec::new();
    for e in lease.inventory().to_vec() {
        let mut bytes = Vec::new();
        while (bytes.len() as u64) < e.prefix_len {
            bytes.extend_from_slice(
                lease
                    .read(e.object, bytes.len() as u64, 1000)
                    .await
                    .unwrap()
                    .as_ref(),
            );
        }
        let a = lease.object_digest(e.object).await.unwrap();
        assert_eq!(
            sha256(&bytes),
            a.sha256,
            "the copy of {:?} is not what the producer attests",
            e.path
        );
        std::fs::write(copy.path().join(&e.path), &bytes).unwrap();
        local.push(a);
    }
    let receipt = lease.seal().unwrap();
    assert_eq!(receipt.attestations, local);
    assert_eq!(receipt.binding, manifest_binding(&lease, &local));
    drop(lease);
    let restored = VLog::open_with_max_segment(copy.path(), 4096)
        .await
        .unwrap();
    for i in 0..48u32 {
        assert_eq!(
            restored
                .get(format!("k{i}").as_bytes())
                .await
                .unwrap()
                .as_deref(),
            Some(format!("v{i}").as_bytes())
        );
    }
    assert_eq!(
        restored.get(b"after").await.unwrap(),
        None,
        "a write after the cut is in the copy"
    );
}

/// What a consumer recomputes from the lease's own descriptor and inventory.
fn manifest_binding(
    lease: &crate::backup::BackupLease,
    attestations: &[crate::backup::ObjectAttestation],
) -> [u8; 32] {
    let specs: Vec<_> = lease
        .inventory()
        .iter()
        .map(crate::backup::InventoryEntry::spec)
        .collect();
    crate::backup::manifest::Manifest::new(lease.context(), &specs, attestations)
        .unwrap()
        .binding()
}

/// A receipt names who cut it and how durably: one producer incarnation
/// for the process, nonzero, the opening and session of its cut, and the
/// class this platform's barrier gives. Another class is another binding.
#[tokio::test]
async fn a_receipt_binds_the_producer_and_the_class_its_barrier_gave() {
    use crate::backup::manifest::{Durability as Class, Manifest};
    let (a, b) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let (va, _) = with_a_dead_segment(a.path()).await;
    let vb = VLog::open_with_max_segment(b.path(), 4096).await.unwrap();
    let (la, lb) = (
        va.begin_backup(BackupOptions::default()).await.unwrap(),
        vb.begin_backup(BackupOptions::default()).await.unwrap(),
    );
    let (ca, cb) = (la.context(), lb.context());
    assert_ne!(ca.producer, [0; 16]);
    assert_eq!(
        ca.producer, cb.producer,
        "one process, one producer incarnation"
    );
    assert_ne!(ca.opening, cb.opening);
    assert_eq!(
        (ca.opening, ca.session),
        (
            la.inventory()[0].object.opening,
            la.inventory()[0].object.session
        )
    );
    let class = if cfg!(target_os = "macos") {
        Class::Power
    } else {
        Class::Kernel
    };
    assert_eq!(ca.durability, class);
    for e in la.inventory().to_vec() {
        la.object_digest(e.object).await.unwrap();
    }
    let receipt = la.seal().unwrap();
    assert_eq!(receipt.context, ca);
    assert_eq!(
        receipt.binding,
        manifest_binding(&la, &receipt.attestations)
    );
    let specs: Vec<_> = la
        .inventory()
        .iter()
        .map(crate::backup::InventoryEntry::spec)
        .collect();
    let other = crate::backup::manifest::Context {
        durability: if class == Class::Power {
            Class::Kernel
        } else {
            Class::Power
        },
        ..ca
    };
    assert_ne!(
        Manifest::new(other, &specs, &receipt.attestations)
            .unwrap()
            .binding(),
        receipt.binding,
        "the class is not bound"
    );
    drop(lb);
}

/// A read whose caller is gone is still in flight while its job is queued:
/// Seal waits for the job, not for the caller.
#[test]
fn a_cancelled_read_still_holds_off_seal_until_its_job_ends() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = tempfile::TempDir::new().unwrap();
        let (v, seg) = with_a_dead_segment(dir.path()).await;
        let lease = v.begin_backup(opts(60_000, u64::MAX, 4096)).await.unwrap();
        for e in lease.inventory().to_vec() {
            lease.object_digest(e.object).await.unwrap();
        }
        let object = lease
            .inventory()
            .iter()
            .find(|e| e.object.segment == seg)
            .unwrap()
            .object;
        let (hold_tx, hold_rx) = std::sync::mpsc::channel::<()>();
        let (busy_tx, busy_rx) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || {
            busy_tx.send(()).unwrap();
            hold_rx.recv().unwrap();
        });
        busy_rx.recv().unwrap();
        {
            let mut read = std::pin::pin!(lease.read(object, 0, 64));
            tokio::select! {
                biased;
                _ = &mut read => panic!("the read ran with the blocking pool held"),
                () = tokio::task::yield_now() => {}
            }
        }
        assert!(
            matches!(lease.seal(), Err(BackupError::Busy(_))),
            "sealed while a cancelled read's job was queued"
        );
        hold_tx.send(()).unwrap();
        blocker.await.unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match lease.seal() {
                Ok(_) => break,
                Err(BackupError::Busy(_)) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the read's job never ended"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                }
                Err(e) => panic!("{e:?}"),
            }
        }
    });
}

/// A digest is charged its block to the owner's memory for chunks while it
/// runs: one byte short of it, it is Busy.
#[tokio::test]
async fn a_digest_is_charged_its_block() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, _) = with_a_dead_segment(dir.path()).await;
    let block = crate::backup::DIGEST_BLOCK as u64;
    v.set_backup_limits(limits(4, u64::MAX, block - 1));
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let object = lease.inventory()[0].object;
    assert!(matches!(
        lease.object_digest(object).await,
        Err(BackupError::Busy(_))
    ));
    v.set_backup_limits(limits(4, u64::MAX, block));
    lease.object_digest(object).await.unwrap();
}

fn by(deadline: std::time::Instant) -> BackupOptions {
    BackupOptions {
        begin_deadline: Some(deadline),
        ..BackupOptions::default()
    }
}

/// What a Begin that missed its deadline leaves: no pin on any segment, no
/// lease counted, no retention held. A Begin within a limit of exactly one
/// lease and one cut's bytes still succeeds after it.
async fn nothing_taken(v: &VLog, seg: u16) {
    assert!(
        !v.inner.pins.lock().is_pinned(seg),
        "a Begin past its deadline kept its pins"
    );
    v.set_backup_limits(limits(1, cut_bytes(v), 1 << 20));
    v.begin_backup(BackupOptions::default())
        .await
        .expect("a Begin past its deadline kept its lease or its retention");
}

/// A deadline already reached gives no lease.
#[tokio::test]
async fn a_begin_at_its_deadline_takes_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let refused = v.begin_backup(by(std::time::Instant::now())).await;
    assert!(matches!(refused, Err(BackupError::Deadline)), "{refused:?}");
    nothing_taken(&v, seg).await;
}

/// Still waiting for the publication lock at its deadline, a Begin gives up
/// there, without waiting for the lock's holder.
#[tokio::test]
async fn a_begin_still_waiting_for_the_cut_at_its_deadline_takes_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let held = v.inner.publication.write().await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    let begun = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        v.begin_backup(by(deadline)),
    )
    .await;
    assert!(matches!(begun, Ok(Err(BackupError::Deadline))), "{begun:?}");
    drop(held);
    nothing_taken(&v, seg).await;
}

/// A deadline that passes while the cut's barrier runs gives no lease, and
/// what the cut took is given back. The hook runs between the cut and its
/// barrier and returns once the deadline is behind it.
#[tokio::test]
async fn a_deadline_passing_during_the_barrier_gives_the_cut_back() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    BEFORE_BARRIER.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || {
            while std::time::Instant::now() <= deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }))
    });
    let refused = v.begin_backup(by(deadline)).await;
    assert!(matches!(refused, Err(BackupError::Deadline)), "{refused:?}");
    nothing_taken(&v, seg).await;
}

/// A deadline still ahead when the barrier is done gives the lease.
#[tokio::test]
async fn a_deadline_ahead_of_the_barrier_gives_the_lease() {
    let dir = tempfile::TempDir::new().unwrap();
    let (v, seg) = with_a_dead_segment(dir.path()).await;
    BEFORE_BARRIER.with(|h| {
        *h.borrow_mut() = Some(Box::new(|| {
            std::thread::sleep(std::time::Duration::from_millis(20))
        }))
    });
    let lease = v
        .begin_backup(by(
            std::time::Instant::now() + std::time::Duration::from_secs(60)
        ))
        .await
        .unwrap();
    assert!(v.inner.pins.lock().is_pinned(seg));
    drop(lease);
}

/// A store of at least `n` segments, the oldest holding dead records only.
async fn with_segments(dir: &std::path::Path, n: usize) -> VLog {
    let (v, _) = with_a_dead_segment(dir).await;
    let mut i = 0u32;
    while v.inner.read_segments.borrow().len() < n {
        v.set(
            format!("more{i}").as_bytes(),
            &[1u8; 64],
            Durability::Relaxed,
        )
        .await
        .unwrap();
        i += 1;
    }
    v
}

/// Every page of a cut, from the start.
async fn all_pages(
    lease: &crate::backup::BackupLease,
    limit: usize,
) -> Vec<Vec<crate::backup::InventoryEntry>> {
    let mut pages = Vec::new();
    let mut cursor = None;
    loop {
        assert!(
            pages.len() <= lease.inventory().len(),
            "more pages than entries: a cursor that does not advance"
        );
        let page = lease.inventory_page(cursor, limit).unwrap();
        assert!(page.entries.len() <= limit, "a page past its limit");
        cursor = page.next;
        pages.push(page.entries.clone());
        if cursor.is_none() {
            return pages;
        }
    }
}

/// Pages concatenate to the cut's inventory exactly, at every limit; the
/// last page says it is the last, and only it does. The store goes on
/// writing and compacting between pages: they stay on the cut.
#[tokio::test]
async fn pages_are_the_cut_once_each_in_order() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = with_segments(dir.path(), 5).await;
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let whole = lease.inventory().to_vec();
    assert!(whole.len() >= 5);
    for i in 0..96u32 {
        v.set(
            format!("after{i}").as_bytes(),
            &[2u8; 64],
            Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    v.compact_segment(whole[0].object.segment).await.unwrap();
    for limit in [
        1,
        2,
        whole.len() - 1,
        whole.len(),
        whole.len() + 1,
        crate::backup::MAX_PAGE_ENTRIES,
    ] {
        let pages = all_pages(&lease, limit).await;
        assert_eq!(pages.concat(), whole, "limit {limit}");
        assert_eq!(
            pages.len(),
            whole.len().div_ceil(limit),
            "limit {limit}: an empty or a missing page"
        );
    }
}

/// The limit is explicit and bounded, and a cursor is good only for the
/// lease that gave it.
#[tokio::test]
async fn a_page_request_out_of_bounds_or_of_another_lease_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = with_segments(dir.path(), 3).await;
    let (lease, other) = (
        v.begin_backup(BackupOptions::default()).await.unwrap(),
        v.begin_backup(BackupOptions::default()).await.unwrap(),
    );
    for limit in [0, crate::backup::MAX_PAGE_ENTRIES + 1] {
        assert!(
            matches!(
                lease.inventory_page(None, limit),
                Err(BackupError::InvalidRequest(_))
            ),
            "limit {limit}"
        );
    }
    let theirs = other.inventory_page(None, 1).unwrap().next;
    assert!(theirs.is_some());
    assert!(
        matches!(
            lease.inventory_page(theirs, 1),
            Err(BackupError::InvalidRequest(_))
        ),
        "another lease's cursor"
    );
    lease.close();
    assert!(matches!(
        lease.inventory_page(None, 1),
        Err(BackupError::LeaseClosed)
    ));
}

/// A page is charged to the owner's chunk memory for as long as it is held,
/// at what its entries take: past that a page is Busy; dropped, it gives it
/// back.
#[tokio::test]
async fn a_page_is_charged_while_it_is_held() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = with_segments(dir.path(), 3).await;
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let one = crate::backup::page_bytes(&lease.inventory()[..1]);
    v.set_backup_limits(limits(4, u64::MAX, one));
    let page = lease.inventory_page(None, 1).unwrap();
    assert!(
        matches!(lease.inventory_page(None, 1), Err(BackupError::Busy(_))),
        "a held page was free"
    );
    assert!(matches!(
        lease.inventory_page(None, 2),
        Err(BackupError::Busy(_))
    ));
    drop(page);
    lease
        .inventory_page(None, 1)
        .expect("a dropped page still charged");
}

/// The recipe is the cut's segment files and nothing else: a store with a
/// written snapshot, a leftover snapshot temporary and its lock file gives
/// pages of `NNNNNNNNNN.seg` names alone, one plain component each, made
/// from the segment ids rather than from the directory.
#[tokio::test]
async fn no_page_names_a_snapshot_a_temporary_or_the_lock() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = with_segments(dir.path(), 3).await;
    v.write_snapshot().await.unwrap();
    std::fs::write(dir.path().join("index.snapshot.tmp"), b"leftover").unwrap();
    std::fs::write(dir.path().join("0000000099.seg.tmp"), b"not a segment").unwrap();
    for name in [
        "index.snapshot",
        "index.snapshot.tmp",
        skeg_platform::LOCK_FILE,
    ] {
        assert!(dir.path().join(name).exists(), "the fixture lacks {name}");
    }
    let lease = v.begin_backup(BackupOptions::default()).await.unwrap();
    let paged: Vec<_> = all_pages(&lease, 2).await.concat();
    let ids: Vec<u16> = v
        .inner
        .read_segments
        .borrow()
        .iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(
        paged.iter().map(|e| e.object.segment).collect::<Vec<_>>(),
        ids
    );
    for e in &paged {
        let mut parts = e.path.components();
        assert!(
            matches!(
                (parts.next(), parts.next()),
                (Some(std::path::Component::Normal(_)), None)
            ),
            "{:?} is not one plain name",
            e.path
        );
        assert_eq!(
            e.path,
            std::path::PathBuf::from(crate::segment::segment_file_name(e.object.segment))
        );
    }
}
