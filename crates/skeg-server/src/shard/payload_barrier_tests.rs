//! A maintenance job publishes rows durably - a flush's run, a fold's base -
//! and those rows name payload blobs the shard wrote `Relaxed`, which nothing
//! else syncs. The job runs the value log's barrier first, and a barrier that
//! fails publishes nothing.

use std::sync::Arc;

use skeg_core::{Durability, VLog};
use skeg_vector::{DiskVamanaIndex, QuantKind};
use tempfile::TempDir;

use super::maintenance::{MaintenanceOutcome, PUBLISH_ORDER, install_blob_log, try_off_thread_maintenance_with_abort_and_budget};
use super::tests::tvec;
use super::{FLUSH_ROWS, VectorBackend, VectorEntry, Vindex, index_lock};

/// A disk index past the flush threshold, on a thread whose value log holds
/// a blob written `Relaxed`, as a VSET with a payload leaves it.
async fn index(dir: &TempDir, name: &str) -> VectorEntry {
    let vlog = VLog::open(&dir.path().join("kv")).await.unwrap();
    vlog.set(b"payload-of-row-1", b"colour=red", Durability::Relaxed).await.unwrap();
    install_blob_log(&vlog, 0);
    let vdir = dir.path().join(format!("vindex-{name}"));
    let mut idx = DiskVamanaIndex::create_empty_with_tier(&vdir, 64, 64, QuantKind::TurboQuant { bits: 2 }).unwrap();
    idx.set_auto_flush(false);
    for id in 0u64..(FLUSH_ROWS as u64 + 64) {
        idx.insert(id, &tvec(id + 1)).unwrap();
    }
    let vindex = Vindex::new(VectorBackend::Disk(Box::new(idx)), 4);
    Arc::new(index_lock::IndexLock::new(name, vindex))
}

static BUDGET: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

async fn flush(arc: &VectorEntry, dir: &TempDir) -> Result<MaintenanceOutcome, String> {
    let d = dir.path().join(format!("vindex-{}", arc.name()));
    try_off_thread_maintenance_with_abort_and_budget(
        arc,
        "flush",
        true,
        |b| b.flush_begin(),
        move |job| job.build(&d),
        |b, built| b.flush_finish(built),
        |_| {},
        &BUDGET,
    )
    .await
}

fn order_of(name: &str) -> Vec<&'static str> {
    PUBLISH_ORDER.lock().iter().filter(|e| e.index == name && e.what != "begin").map(|e| e.what).collect()
}

async fn runs(arc: &VectorEntry) -> usize {
    arc.with_read(|idx| super::maintenance::LsmState::of(&idx.backend, 0, false).runs).await
}

// Local sets, as on the shard's runtime: the barrier runs on the value
// log's thread.
#[tokio::test]
async fn a_checkpoint_publishes_only_after_the_payload_barrier() {
    tokio::task::LocalSet::new().run_until(checkpoint_after_barrier()).await;
}

async fn checkpoint_after_barrier() {
    let dir = TempDir::new().unwrap();
    let arc = index(&dir, "barrier-order").await;
    assert_eq!(flush(&arc, &dir).await, Ok(MaintenanceOutcome::Ran));
    assert_eq!(order_of("barrier-order"), ["barrier", "finish"], "published without the payload barrier");
}

#[tokio::test]
async fn a_failed_payload_barrier_publishes_nothing() {
    tokio::task::LocalSet::new().run_until(failed_barrier_publishes_nothing()).await;
}

async fn failed_barrier_publishes_nothing() {
    let dir = TempDir::new().unwrap();
    let arc = index(&dir, "barrier-fails").await;
    let rows = arc.with_read(|idx| idx.backend.len()).await;
    crate::failpoint::arm_at(crate::failpoint::WriteFailpoint::PayloadBarrier, "barrier-fails");
    let failed = flush(&arc, &dir).await;
    crate::failpoint::disarm_at(crate::failpoint::WriteFailpoint::PayloadBarrier, "barrier-fails");
    assert!(failed.is_err(), "a flush published over a failed payload barrier: {failed:?}");
    assert_eq!(runs(&arc).await, 0, "a run was published");
    assert_eq!(arc.with_read(|idx| idx.backend.len()).await, rows, "rows lost");
    assert_eq!(flush(&arc, &dir).await, Ok(MaintenanceOutcome::Ran), "the next tick publishes");
    assert_eq!(runs(&arc).await, 1);
    assert_eq!(arc.with_read(|idx| idx.backend.len()).await, rows);
}

use bytes::Bytes;

use super::maintenance::{Noted, VLOG_FILE_KEYS};
use super::{ShardSet, scope_key};
use crate::failpoint::{PlacementFailpoint, arm_gate_at, release_gate_at, wait_reached};

/// The probe's events for `index`, from `from` on.
fn events(index: &str, from: usize) -> Vec<Noted> {
    PUBLISH_ORDER.lock()[from..].iter().filter(|e| e.index == index).cloned().collect()
}

/// The persistence model over the probe's events: a row whose blob was staged
/// before its shard's barrier has the blob on stable storage before the job
/// publishes, so a power cut after the publication keeps its payload; a row
/// staged later does not. `(covered, outside)`, ids in order.
fn classify(events: &[Noted]) -> (Vec<u64>, Vec<u64>) {
    let (mut covered, mut outside) = (Vec::new(), Vec::new());
    for (at, e) in events.iter().enumerate() {
        if e.what != "blob" {
            continue;
        }
        let id = e.row.expect("a blob names its row").0;
        let barrier_after = events[at..].iter().any(|b| b.what == "barrier" && b.shard == e.shard);
        if barrier_after { covered.push(id) } else { outside.push(id) }
    }
    (covered, outside)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_row_written_after_the_barrier_is_outside_the_checkpoint() {
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    s.vindex_create("frontier", 64, 1, 1).await.unwrap();
    let scoped = scope_key(0, "frontier");
    let from = PUBLISH_ORDER.lock().len();
    for id in 1..=8 {
        s.vset("frontier", id, tvec(id), 0, None, Some(Bytes::from_static(b"colour=red"))).await.unwrap();
    }
    arm_gate_at(PlacementFailpoint::AfterPayloadBarrier, &scoped);
    let fold = {
        let s = s.clone();
        tokio::spawn(async move { s.vindex_consolidate("frontier").await })
    };
    wait_reached(PlacementFailpoint::AfterPayloadBarrier, &scoped).await;
    // Past the barrier, before the publication: this row's record can be in
    // the WAL the fold rewrites, its blob is not synced.
    s.vset("frontier", 9, tvec(9), 0, None, Some(Bytes::from_static(b"colour=blue"))).await.unwrap();
    release_gate_at(PlacementFailpoint::AfterPayloadBarrier, &scoped);
    fold.await.unwrap().unwrap();

    let seen = events(&scoped, from);
    let order: Vec<&str> = seen.iter().filter(|e| e.what != "blob").map(|e| e.what).collect();
    assert_eq!(order, ["begin", "barrier", "finish"], "{seen:?}");
    assert_eq!(classify(&seen), ((1..=8).collect(), vec![9]), "{seen:?}");
    let hits = s.vsearch("frontier", tvec(9), 16, 64, 0, true, None).await.unwrap();
    assert_eq!(hits.len(), 9, "every row, the window's included, is live after the fold");
    assert!(hits.iter().any(|(id, _, p)| *id == 9 && p.as_deref() == Some(b"colour=blue".as_slice())));
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_value_log_sync_publishes_nothing_on_its_own_shard() {
    use skeg_core::failpoint::{CommitFailpoint, DURABILITY_MODEL_LOCK, arm_at, disarm_at};
    let _model = DURABILITY_MODEL_LOCK.write().await;
    skeg_platform::durability::set_durability_model_for_tests(skeg_platform::durability::DurabilityModel::PerFile);
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create("sync", 64, 1, 1).await.unwrap();
    let scoped = scope_key(0, "sync");
    for id in 1..=16 {
        s.vset("sync", id, tvec(id), 0, None, Some(Bytes::from(format!("row={id}")))).await.unwrap();
    }
    let key = |shard: usize| {
        let sdir = dir.path().join(format!("shard-{shard}"));
        VLOG_FILE_KEYS.lock().iter().rev().find(|(d, _)| *d == sdir).map(|&(_, k)| k).expect("the shard's log was opened")
    };
    let failing = key(1);
    let from = PUBLISH_ORDER.lock().len();
    arm_at(CommitFailpoint::PerFileBatchSync, failing);
    let failed = s.vindex_consolidate("sync").await;
    disarm_at(CommitFailpoint::PerFileBatchSync, failing);
    assert!(
        format!("{failed:?}").contains("payload blobs not made durable before publishing"),
        "the fold did not fail at its barrier: {failed:?}"
    );
    let seen = events(&scoped, from);
    let on = |shard: usize, what: &str| seen.iter().any(|e| e.shard == Some(shard) && e.what == what);
    assert!(on(1, "begin") && !on(1, "finish"), "shard 1 published over its failed sync: {seen:?}");
    assert!(on(0, "barrier") && on(0, "finish"), "shard 0 did not publish: {seen:?}");

    let from = PUBLISH_ORDER.lock().len();
    s.vindex_consolidate("sync").await.unwrap();
    let seen = events(&scoped, from);
    assert!(seen.iter().any(|e| e.shard == Some(1) && e.what == "finish"), "the retry did not publish: {seen:?}");
    let hits = s.vsearch("sync", tvec(1), 16, 64, 0, true, None).await.unwrap();
    assert_eq!(hits.len(), 16);
    for (id, _, payload) in hits {
        assert_eq!(payload.as_deref(), Some(format!("row={id}").as_bytes()), "row {id}");
    }
    s.shutdown().await.unwrap();
    skeg_platform::durability::reset_durability_model_cache_for_tests();
}
