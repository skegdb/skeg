// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The value log around cancelled appends, delayed write errors and failed
//! syncs: capacity reservations, acknowledged data and snapshots.

use super::*;
use tempfile::TempDir;

async fn cancelled_queue_respects_segment_capacity(batch: bool, finish_first: bool) {
    use skeg_platform::durability::{self, DurabilityModel};
    use std::future::Future;
    let _model = crate::failpoint::DURABILITY_MODEL_LOCK.write().await;
    durability::set_durability_model_for_tests(DurabilityModel::PerFile);
    let _reset = RestoreDurabilityModel;
    let dir = TempDir::new().unwrap();
    let cap = 4096;
    let value = [7; 1600];
    {
        let v = VLog::open_with_max_segment(dir.path(), cap).await.unwrap();
        for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
            let pairs: &[(&[u8], &[u8])] = &[(key, &value)];
            let mut pending: std::pin::Pin<Box<dyn Future<Output = Result<()>> + '_>> = if batch {
                Box::pin(v.set_many(pairs, Durability::Power))
            } else {
                Box::pin(v.set(key, &value, Durability::Power))
            };
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(pending.as_mut().poll(&mut cx).is_pending());
            if finish_first {
                pending.await.unwrap();
            } else {
                // Submission already happened. Dropping the receiver must not
                // make room reusable while the queued write can still land.
                drop(pending);
            }
        }
        v.set(b"kept", b"confirmed", Durability::Power)
            .await
            .unwrap();
        v.flush().await.unwrap();
        assert_eq!(
            v.get(b"kept").await.unwrap().as_deref(),
            Some(b"confirmed".as_slice())
        );
        for id in list_segments(dir.path()).unwrap() {
            let file = PlatformFile::open(&segment_path(dir.path(), id)).unwrap();
            let used = crate::segment::scan_file(&file, |_, _| {}).unwrap();
            assert!(
                used <= cap,
                "queued writes survived cancellation and overfilled segment {id}: {used} > {cap}"
            );
        }
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert_eq!(
        v.get(b"kept").await.unwrap().as_deref(),
        Some(b"confirmed".as_slice())
    );
}

#[tokio::test]
async fn cancelled_queued_sets_keep_room_until_committer_finishes() {
    cancelled_queue_respects_segment_capacity(false, false).await;
}

#[tokio::test]
async fn cancelled_queued_batches_keep_room_until_committer_finishes() {
    cancelled_queue_respects_segment_capacity(true, false).await;
}

#[tokio::test]
async fn completed_queued_sets_respect_segment_capacity() {
    cancelled_queue_respects_segment_capacity(false, true).await;
}

#[tokio::test]
async fn completed_queued_batches_respect_segment_capacity() {
    cancelled_queue_respects_segment_capacity(true, true).await;
}

async fn delayed_error_with_pending_append(batch: bool, snapshot: bool) {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    use std::future::Future;
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(DurabilityModel::PerFile);
    let _reset = RestoreDurabilityModel;
    let dir = TempDir::new().unwrap();
    let value = [7; 2048];
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"old", b"before", Durability::Power).await.unwrap();
        let file = v.inner.read_segments.borrow()[0].file.clone();
        let key = failpoint::file_key(&file);
        let point = CommitFailpoint::PerFileBatchWrite;
        failpoint::arm_at(point, key);
        let pairs: &[(&[u8], &[u8])] = &[(b"failed", b"no")];
        let mut failed: std::pin::Pin<Box<dyn Future<Output = Result<()>> + '_>> = if batch {
            Box::pin(v.set_many(pairs, Durability::Power))
        } else {
            Box::pin(v.set(b"failed", b"no", Durability::Power))
        };
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(failed.as_mut().poll(&mut cx).is_pending());
        let flush = v.flush().await;
        let fired = failpoint::fired_at(point, key);
        failpoint::disarm_at(point, key);
        // Two different failures, kept apart: the write never reached the
        // committer before the barrier (the setup did not happen), or it did
        // and the barrier still answered Ok (a committer that let a failed
        // write through).
        assert!(
            fired,
            "the injected write was never attempted; barrier answered {flush:?}"
        );
        assert!(
            flush.is_err(),
            "the write failed and the barrier after it answered {flush:?}"
        );

        // The error is ready, but its caller has not consumed it. Another
        // append reserves space before that caller gets its next poll.
        let mut next = Box::pin(v.set(b"next", &value, Durability::Power));
        assert!(next.as_mut().poll(&mut cx).is_pending());
        assert!(failed.await.is_err());
        v.flush().await.unwrap();
        next.await.unwrap();
        v.set(b"after", b"confirmed", Durability::Power)
            .await
            .unwrap();
        assert_eq!(
            v.get(b"next").await.unwrap().as_deref(),
            Some(value.as_slice())
        );
        if snapshot {
            v.write_snapshot().await.unwrap();
        }
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert_eq!(v.recovered_from().is_some(), snapshot);
    let actual = v.get(b"next").await;
    assert!(
        matches!(&actual, Ok(Some(bytes)) if bytes.as_ref() == value),
        "a delayed error must not move the snapshot inside an acknowledged record: {actual:?}"
    );
    assert_eq!(
        v.get(b"after").await.unwrap().as_deref(),
        Some(b"confirmed".as_slice())
    );
}

#[tokio::test]
async fn delayed_set_error_must_not_erase_another_appends_reservation() {
    delayed_error_with_pending_append(false, true).await;
}

#[tokio::test]
async fn delayed_batch_error_must_not_erase_another_appends_reservation() {
    delayed_error_with_pending_append(true, true).await;
}

#[tokio::test]
async fn delayed_set_error_without_snapshot_preserves_acknowledged_data() {
    delayed_error_with_pending_append(false, false).await;
}

#[tokio::test]
async fn delayed_batch_error_without_snapshot_preserves_acknowledged_data() {
    delayed_error_with_pending_append(true, false).await;
}

struct RestoreDurabilityModel;

impl Drop for RestoreDurabilityModel {
    fn drop(&mut self) {
        skeg_platform::durability::reset_durability_model_cache_for_tests();
    }
}

#[cfg(target_os = "macos")]
async fn shared_sync_failure_then_snapshot(batch: bool) {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(DurabilityModel::DeviceGlobal);
    let _reset = RestoreDurabilityModel;
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"old", b"before", Durability::Power).await.unwrap();
        let file = v.inner.read_segments.borrow()[0].file.clone();
        let key = failpoint::file_key(&file);
        let point = CommitFailpoint::SharedBatchSync;
        failpoint::arm_at(point, key);
        let value = [7; 2048];
        let result = if batch {
            v.set_many(&[(b"failed", &value)], Durability::Power).await
        } else {
            v.set(b"failed", &value, Durability::Power).await
        };
        assert!(failpoint::fired_at(point, key));
        failpoint::disarm_at(point, key);
        assert!(result.is_err());
        v.set(b"after", b"confirmed", Durability::Power)
            .await
            .unwrap();
        v.set(b"after2", b"also-confirmed", Durability::Power)
            .await
            .unwrap();
        v.flush().await.unwrap();
        assert_eq!(
            v.get(b"after").await.unwrap().as_deref(),
            Some(b"confirmed".as_slice())
        );
        v.write_snapshot().await.unwrap();
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert!(v.recovered_from().is_some());
    let actual = v.get(b"after").await;
    assert!(
        matches!(&actual, Ok(Some(value)) if value.as_ref() == b"confirmed"),
        "a sync error must not let a later snapshot truncate acknowledged data: {actual:?}"
    );
}

#[cfg(target_os = "macos")]
// Serial by nature, not by preference: it forces the process-wide durability
// model to DeviceGlobal and arms a failpoint on one file, and that committer
// syncs ONE file on behalf of every file in its batch - so any other test
// writing at the same moment gets this test's injected failure. Run through
//   cargo test -p skeg-core --lib --locked crash_tests -- --ignored --test-threads=1
#[ignore = "forces the process-wide durability model; run serially"]
#[tokio::test]
async fn shared_sync_error_preserves_acknowledged_set_across_snapshot() {
    shared_sync_failure_then_snapshot(false).await;
}

#[cfg(target_os = "macos")]
// Serial by nature, not by preference: it forces the process-wide durability
// model to DeviceGlobal and arms a failpoint on one file, and that committer
// syncs ONE file on behalf of every file in its batch - so any other test
// writing at the same moment gets this test's injected failure. Run through
//   cargo test -p skeg-core --lib --locked crash_tests -- --ignored --test-threads=1
#[ignore = "forces the process-wide durability model; run serially"]
#[tokio::test]
async fn shared_sync_error_preserves_acknowledged_batch_across_snapshot() {
    shared_sync_failure_then_snapshot(true).await;
}

async fn cancelled_failed_append_then_snapshot(batch: bool) {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(DurabilityModel::PerFile);
    let _reset = RestoreDurabilityModel;
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"old", b"before", Durability::Power).await.unwrap();
        let file = v.inner.read_segments.borrow()[0].file.clone();
        let key = failpoint::file_key(&file);
        let point = CommitFailpoint::PerFileBatchWrite;
        failpoint::arm_at(point, key);
        let value = [7; 2048];
        let pairs: &[(&[u8], &[u8])] = &[(b"failed", &value)];
        let mut write: std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + '_>> =
            if batch {
                Box::pin(v.set_many(pairs, Durability::Power))
            } else {
                Box::pin(v.set(b"failed", &value, Durability::Power))
            };
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(write.as_mut().poll(&mut cx).is_pending());
        drop(write);
        let flush = v.flush().await;
        assert!(
            failpoint::fired_at(point, key),
            "the queued append must fail after cancellation"
        );
        failpoint::disarm_at(point, key);
        assert!(flush.is_err());
        v.write_snapshot().await.unwrap();
        v.set(b"after", b"confirmed", Durability::Power)
            .await
            .unwrap();
        v.flush().await.unwrap();
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert!(v.recovered_from().is_some());
    assert_eq!(
        v.get(b"after").await.unwrap().as_deref(),
        Some(b"confirmed".as_slice()),
        "cancellation must not leave a reservation that hides a later write"
    );
}

#[tokio::test]
async fn cancelled_failed_set_does_not_leave_a_snapshot_gap() {
    cancelled_failed_append_then_snapshot(false).await;
}

#[tokio::test]
async fn cancelled_failed_batch_does_not_leave_a_snapshot_gap() {
    cancelled_failed_append_then_snapshot(true).await;
}

#[tokio::test]
async fn read_only_reclaim_does_not_create_a_segment() {
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        v.set(b"live", b"kept", Durability::Power).await.unwrap();
        v.flush().await.unwrap();
    }
    let before = list_segments(dir.path()).unwrap();
    let v = VLog::open_read_only(dir.path()).await.unwrap();
    let result = v.reclaim_all_dead_stats().await;
    assert_eq!(
        list_segments(dir.path()).unwrap(),
        before,
        "read-only reclaim changed the store: {result:?}"
    );
    assert!(result.is_err(), "read-only maintenance must be refused");
}

async fn batch_survives_only_when_complete(snapshot: bool, complete: bool) {
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"old", b"before", Durability::Kernel).await.unwrap();
        v.flush().await.unwrap();
        if snapshot {
            v.write_snapshot().await.unwrap();
        }
    }
    {
        let file = PlatformFile::open(&segment_path(dir.path(), 0)).unwrap();
        let end = scan_file(&file, |_, _| {}).unwrap();
        let n = if complete { 2u32 } else { 3u32 };
        let mut blob = encode_record(b"", &n.to_le_bytes(), RecordKind::BatchBegin, 100);
        blob.extend(encode_record(b"old", b"batch", RecordKind::Scalar, 101));
        blob.extend(encode_record(b"new", b"batch", RecordKind::Scalar, 102));
        file.write_at_sync(end, &blob).unwrap();
    }
    let expected_old: &[u8] = if complete { b"batch" } else { b"before" };
    let expected_new = complete.then_some(b"batch".as_slice());
    {
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.recovered_from().is_some(), snapshot);
        assert_eq!(v.get(b"old").await.unwrap().as_deref(), Some(expected_old));
        assert_eq!(v.get(b"new").await.unwrap().as_deref(), expected_new);
        v.set(b"after", b"confirmed", Durability::Power)
            .await
            .unwrap();
        v.flush().await.unwrap();
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert_eq!(
        v.get(b"after").await.unwrap().as_deref(),
        Some(b"confirmed".as_slice())
    );
    assert_eq!(
        v.get(b"old").await.unwrap().as_deref(),
        Some(expected_old),
        "second reopen must not publish an abandoned batch overwrite"
    );
    assert_eq!(v.get(b"new").await.unwrap().as_deref(), expected_new);
}

#[tokio::test]
async fn torn_batch_stays_absent_after_append_full_scan() {
    batch_survives_only_when_complete(false, false).await;
}

#[tokio::test]
async fn torn_batch_stays_absent_after_append_snapshot() {
    batch_survives_only_when_complete(true, false).await;
}

#[tokio::test]
async fn complete_batch_is_visible_full_scan() {
    batch_survives_only_when_complete(false, true).await;
}

#[tokio::test]
async fn complete_batch_is_visible_snapshot() {
    batch_survives_only_when_complete(true, true).await;
}

async fn acknowledged_write_after_failed_append_survives(snapshot: bool) {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    struct ResetModel;
    impl Drop for ResetModel {
        fn drop(&mut self) {
            durability::reset_durability_model_cache_for_tests();
        }
    }
    durability::set_durability_model_for_tests(DurabilityModel::PerFile);
    let _reset = ResetModel;
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"old", b"before", Durability::Power).await.unwrap();
        let file = v.inner.read_segments.borrow()[0].file.clone();
        let key = failpoint::file_key(&file);
        let point = CommitFailpoint::PerFileBatchWrite;
        failpoint::arm_at(point, key);
        let failed = v.set(b"failed", &[7; 2048], Durability::Power).await;
        assert!(
            failpoint::fired_at(point, key),
            "the write must actually fail"
        );
        failpoint::disarm_at(point, key);
        assert!(failed.is_err());
        if snapshot {
            v.write_snapshot().await.unwrap();
        }
        v.set(b"after", b"confirmed", Durability::Power)
            .await
            .unwrap();
        v.flush().await.unwrap();
        assert_eq!(
            v.get(b"after").await.unwrap().as_deref(),
            Some(b"confirmed".as_slice())
        );
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert_eq!(v.recovered_from().is_some(), snapshot);
    assert_eq!(
        v.get(b"old").await.unwrap().as_deref(),
        Some(b"before".as_slice())
    );
    assert_eq!(
        v.get(b"after").await.unwrap().as_deref(),
        Some(b"confirmed".as_slice()),
        "an acknowledged write after the snapshot must survive recovery"
    );
}

#[tokio::test]
async fn failed_append_then_snapshot_preserves_next_acknowledged_write() {
    acknowledged_write_after_failed_append_survives(true).await;
}

#[tokio::test]
async fn failed_append_without_snapshot_preserves_next_acknowledged_write() {
    acknowledged_write_after_failed_append_survives(false).await;
}

#[tokio::test]
async fn read_only_batch_cannot_rotate_into_a_writable_segment() {
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        v.set(b"old", &[1; 240], Durability::Power).await.unwrap();
        v.flush().await.unwrap();
    }
    let before = list_segments(dir.path()).unwrap();
    let reader = VLog::open_shared_mode(dir.path(), 512, new_shared_disk(), true, None)
        .await
        .unwrap();
    let result = reader
        .set_many(&[(b"new", b"value")], Durability::Power)
        .await;
    let after = list_segments(dir.path()).unwrap();
    assert_eq!(
        after, before,
        "read-only batch must not create a new segment; write result: {result:?}"
    );
    assert!(result.is_err(), "read-only batch must be refused");
}

#[cfg(target_os = "macos")]
async fn shared_sync_failure_then_a_confirmed_write(batch: bool) {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(DurabilityModel::DeviceGlobal);
    let _reset = RestoreDurabilityModel;
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"old", b"before", Durability::Power).await.unwrap();
        let file = v.inner.read_segments.borrow()[0].file.clone();
        let key = failpoint::file_key(&file);
        let point = CommitFailpoint::SharedBatchSync;
        failpoint::arm_at(point, key);
        let result = if batch {
            v.set_many(&[(b"k", b"indeterminate".as_slice())], Durability::Power)
                .await
        } else {
            v.set(b"k", b"indeterminate", Durability::Power).await
        };
        assert!(failpoint::fired_at(point, key));
        failpoint::disarm_at(point, key);
        assert!(
            result.is_err(),
            "the injected sync failure was not reported"
        );
        // Confirmed after the indeterminate one: it must win, whatever the
        // indeterminate write turns out to be.
        v.set(b"k", b"confirmed", Durability::Power).await.unwrap();
        v.flush().await.unwrap();
    }
    // No snapshot: the reopen scans every segment, the indeterminate record
    // included.
    let v = VLog::open(dir.path()).await.unwrap();
    assert!(v.recovered_from().is_none());
    assert_eq!(
        v.get(b"old").await.unwrap().as_deref(),
        Some(b"before".as_slice())
    );
    assert_eq!(
        v.get(b"k").await.unwrap().as_deref(),
        Some(b"confirmed".as_slice()),
        "an indeterminate write overrode a later confirmed one"
    );
}

#[cfg(target_os = "macos")]
// Serial, as its siblings: it forces the process-wide durability model.
#[ignore = "forces the process-wide durability model; run serially"]
#[tokio::test]
async fn a_set_confirmed_after_a_failed_shared_sync_wins_over_it() {
    shared_sync_failure_then_a_confirmed_write(false).await;
}

#[cfg(target_os = "macos")]
#[ignore = "forces the process-wide durability model; run serially"]
#[tokio::test]
async fn a_set_confirmed_after_a_failed_shared_batch_wins_over_it() {
    shared_sync_failure_then_a_confirmed_write(true).await;
}

/// The snapshot's entries are covered by a sync before the snapshot is
/// written: a write a snapshot names must survive the loss the snapshot
/// survives. A sync that cannot be made leaves no snapshot behind.
#[cfg(target_os = "macos")]
async fn a_snapshot_over_a_sync_that_fails(
    model: skeg_platform::durability::DurabilityModel,
    sealed: bool,
) {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(model);
    let _reset = RestoreDurabilityModel;
    let point = match model {
        DurabilityModel::PerFile => CommitFailpoint::PerFileBatchSync,
        DurabilityModel::DeviceGlobal => CommitFailpoint::SharedBatchSync,
    };
    let dir = TempDir::new().unwrap();
    let cap = 4096u64;
    let v = VLog::open_with_max_segment(dir.path(), cap).await.unwrap();
    v.set(b"relaxed", &[1u8; 512], Durability::Relaxed)
        .await
        .unwrap();
    let file = v.inner.read_segments.borrow()[0].file.clone();
    let key = failpoint::file_key(&file);
    if sealed {
        // Past the cap: the segment holding the Relaxed write is sealed. A
        // Relaxed batch runs no sync, so its bytes are still owed one.
        for i in 0..8u8 {
            v.set(&[b'f', i], &[2u8; 1024], Durability::Relaxed)
                .await
                .unwrap();
        }
        assert!(
            v.inner.active.borrow().id > 0,
            "no rotation: the case proves nothing"
        );
    }
    failpoint::arm_at(point, key);
    let written = v.write_snapshot().await;
    let path = crate::snapshot::snapshot_path(dir.path());
    let on_disk = path.exists();
    // A barrier that failed forgets nothing: the next one owes the same sync.
    let again = v.write_snapshot().await;
    let flushed = v.flush().await;
    failpoint::disarm_at(point, key);
    assert!(
        written.is_err(),
        "a snapshot was written over a sync that failed: {written:?}"
    );
    assert!(!on_disk, "a snapshot file names a write no sync covered");
    assert!(
        again.is_err(),
        "a second snapshot forgot the sync the first could not make: {again:?}"
    );
    assert!(
        flushed.is_err(),
        "a flush over the store forgot a segment that still owes a sync: {flushed:?}"
    );
    v.write_snapshot()
        .await
        .expect("once the sync can be made, so can the snapshot");
}

#[cfg(target_os = "macos")]
#[ignore = "red while a snapshot is written without a sync of what it names; serial (process-wide durability model)"]
#[tokio::test]
async fn a_snapshot_is_not_written_over_a_failed_sync_of_the_active_segment() {
    a_snapshot_over_a_sync_that_fails(skeg_platform::durability::DurabilityModel::PerFile, false)
        .await;
}

#[cfg(target_os = "macos")]
#[ignore = "red while a snapshot is written without a sync of what it names; serial (process-wide durability model)"]
#[tokio::test]
async fn a_snapshot_is_not_written_over_a_failed_sync_of_a_sealed_segment() {
    a_snapshot_over_a_sync_that_fails(skeg_platform::durability::DurabilityModel::PerFile, true)
        .await;
}

#[cfg(target_os = "macos")]
#[ignore = "red while a snapshot is written without a sync of what it names; serial (process-wide durability model)"]
#[tokio::test]
async fn a_snapshot_is_not_written_over_a_failed_shared_sync() {
    a_snapshot_over_a_sync_that_fails(
        skeg_platform::durability::DurabilityModel::DeviceGlobal,
        false,
    )
    .await;
}

/// Sealed segments waiting for a barrier are bounded: past `MAX_SEALING`
/// rotations with no barrier, a rotation makes the oldest durable itself -
/// and one whose oldest cannot be made durable does not rotate.
#[cfg(target_os = "macos")]
#[ignore = "forces the process-wide durability model; run serially"]
#[tokio::test]
async fn sealed_segments_awaiting_a_barrier_are_bounded() {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(DurabilityModel::PerFile);
    let _reset = RestoreDurabilityModel;
    let dir = TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    let mut i = 0u32;
    let mut write = || {
        i += 1;
        i
    };
    while v.inner.active.borrow().id < (MAX_SEALING as u16) {
        let k = write();
        v.set(&k.to_le_bytes(), &[3u8; 1500], Durability::Relaxed)
            .await
            .unwrap();
    }
    assert_eq!(
        v.inner.sealing.borrow().len(),
        MAX_SEALING,
        "every rotation so far left its committer waiting"
    );
    // The oldest cannot be made durable: the next rotation is refused.
    let oldest = v.inner.read_segments.borrow()[0].file.clone();
    let key = failpoint::file_key(&oldest);
    failpoint::arm_at(CommitFailpoint::PerFileBatchSync, key);
    let id = v.inner.active.borrow().id;
    let mut refused = false;
    for _ in 0..4 {
        let k = write();
        if v.set(&k.to_le_bytes(), &[3u8; 1500], Durability::Relaxed)
            .await
            .is_err()
        {
            refused = true;
            break;
        }
    }
    failpoint::disarm_at(CommitFailpoint::PerFileBatchSync, key);
    assert!(
        refused,
        "a rotation went ahead past a sealed segment it could not make durable"
    );
    assert_eq!(
        v.inner.active.borrow().id,
        id,
        "the refused rotation still rotated"
    );
    assert!(v.inner.sealing.borrow().len() <= MAX_SEALING);
    // Once it can, the rotation flushes the oldest and goes ahead.
    let k = write();
    v.set(&k.to_le_bytes(), &[3u8; 1500], Durability::Relaxed)
        .await
        .unwrap();
    assert!(v.inner.sealing.borrow().len() <= MAX_SEALING);
    v.flush().await.unwrap();
    assert!(
        v.inner.sealing.borrow().is_empty(),
        "a barrier that succeeded left sealed committers waiting"
    );
}
