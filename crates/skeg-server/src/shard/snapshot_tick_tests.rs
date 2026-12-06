// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Contract probes for the periodic log/payload coordinator, without timers.
use super::*;
use crate::payload::Value;
use crate::payload_disk::DiskPostings;
use std::path::PathBuf;
use tempfile::TempDir;

struct Fixture {
    dir: TempDir,
    vlog: VLog,
    indexes: RwLock<VindexSet>,
    written: HashMap<String, super::PayloadMemo>,
}

impl Fixture {
    async fn new(names: &[&str]) -> Self {
        let dir = TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let mut indexes = HashMap::new();
        for name in names {
            // Flat is the cheapest backend to build, but this test is about
            // the PERSISTED payload index - the file, its
            // stamp, the memo and the retry - so the fixture says durable
            // rather than inheriting the ephemeral default flat implies and
            // writing to a scratch root nothing here is asking about.
            let mut index = Vindex::new_at(
                VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
                    4,
                    skeg_vector::QuantKind::F32,
                ))),
                0,
                IndexGeneration::LEGACY,
                crate::memory::MemoryGovernor::unlimited_for_tests(),
            )
            .with_persistence(super::Persistence::Durable);
            index
                .payload
                .upsert(1, vec![("tag".into(), Value::Keyword("old".into()))]);
            indexes.insert(
                (*name).to_owned(),
                Arc::new(index_lock::IndexLock::new(name, index)),
            );
            std::fs::create_dir(dir.path().join(format!("vindex-{name}"))).unwrap();
        }
        vlog.set(b"fixture-payload", b"old", skeg_core::Durability::Relaxed)
            .await
            .unwrap();
        Self {
            dir,
            vlog,
            indexes: RwLock::new(indexes),
            written: HashMap::new(),
        }
    }

    fn vdir(&self, name: &str) -> PathBuf {
        self.dir.path().join(format!("vindex-{name}"))
    }
    fn payload(&self, name: &str) -> PathBuf {
        self.vdir(name).join("payload.idx")
    }
    fn stamp(&self) -> (u64, u64) {
        let snap = skeg_core::snapshot::read(self.dir.path()).expect("valid log snapshot");
        (u64::from(snap.hwm), snap.hwm_offset)
    }
    async fn tick(&mut self) {
        snapshot_and_payload_indexes(
            &self.vlog,
            &self.indexes,
            self.dir.path(),
            0,
            &mut self.written,
            false,
        )
        .await;
    }
    async fn change(&self, name: &str, value: &str) {
        self.vlog
            .set(
                b"fixture-payload",
                value.as_bytes(),
                skeg_core::Durability::Relaxed,
            )
            .await
            .unwrap();
        let index = self.indexes.read().get(name).unwrap().clone();
        index
            .with_write(|g| {
                g.payload
                    .upsert(1, vec![("tag".into(), Value::Keyword(value.into()))]);
            })
            .await;
    }
    /// The stamp the memo records for `name`, without its adoption flag:
    /// these tests are about which stamp was persisted, which the memo still
    /// answers exactly as it did when it WAS a stamp.
    fn memo_stamp(&self, name: &str) -> Option<(u64, u64)> {
        self.written.get(name).and_then(|m| m.stamp)
    }
    fn assert_payload(&self, name: &str, value: &str) {
        let stamp = self.stamp();
        assert_eq!(
            self.memo_stamp(name),
            Some(stamp),
            "memo must describe persisted data"
        );
        let payload = DiskPostings::open(&self.vdir(name), stamp, 0)
            .expect("payload has current stamp and valid CRC");
        assert_eq!(
            payload.postings("tag", &Value::Keyword(value.into())),
            vec![1]
        );
    }
}

#[cfg(unix)]
fn identity(file: &std::fs::File) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata().unwrap();
    (m.dev(), m.ino())
}

#[cfg(unix)]
#[tokio::test]
async fn idle_tick_replaces_neither_log_nor_payload_files() {
    let mut f = Fixture::new(&["a", "b"]).await;
    f.tick().await;
    let paths = [
        skeg_core::snapshot::snapshot_path(f.dir.path()),
        f.payload("a"),
        f.payload("b"),
    ];
    // Keep descriptors open, so unlink+recreate cannot reuse the old inode.
    let handles: Vec<_> = paths
        .iter()
        .map(|p| std::fs::File::open(p).unwrap())
        .collect();
    f.tick().await;
    for (path, old) in paths.iter().zip(handles.iter()) {
        assert_eq!(
            identity(old),
            identity(&std::fs::File::open(path).unwrap()),
            "idle tick rewrote {path:?}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn retry_of_one_payload_does_not_rewrite_the_successful_peer_or_log() {
    let mut f = Fixture::new(&["a", "b"]).await;
    std::fs::create_dir(f.payload("a")).unwrap();
    f.tick().await;
    assert!(!f.written.contains_key("a"));
    f.assert_payload("b", "old");
    let log_path = skeg_core::snapshot::snapshot_path(f.dir.path());
    let log = std::fs::File::open(&log_path).unwrap();
    let peer = std::fs::File::open(f.payload("b")).unwrap();
    std::fs::remove_dir(f.payload("a")).unwrap();
    f.tick().await;
    f.assert_payload("a", "old");
    assert_eq!(
        identity(&log),
        identity(&std::fs::File::open(log_path).unwrap())
    );
    assert_eq!(
        identity(&peer),
        identity(&std::fs::File::open(f.payload("b")).unwrap())
    );
}

#[tokio::test]
async fn payload_loaded_after_first_tick_is_not_permanently_skipped() {
    let mut f = Fixture::new(&["a"]).await;
    let index = f.indexes.read().get("a").unwrap().clone();
    index.with_write(|g| g.payload_loaded = false).await;
    f.tick().await;
    assert!(skeg_core::snapshot::read(f.dir.path()).is_some());
    assert!(!f.payload("a").exists());
    assert!(!f.written.contains_key("a"));
    index.with_write(|g| g.payload_loaded = true).await;
    f.tick().await;
    f.assert_payload("a", "old");
}

#[tokio::test]
async fn two_failed_payloads_recover_independently_across_ticks() {
    let mut f = Fixture::new(&["a", "b"]).await;
    std::fs::create_dir(f.payload("a")).unwrap();
    std::fs::create_dir(f.payload("b")).unwrap();
    f.tick().await;
    assert!(f.written.is_empty());
    let stamp = f.stamp();
    std::fs::remove_dir(f.payload("a")).unwrap();
    f.tick().await;
    f.assert_payload("a", "old");
    assert!(!f.written.contains_key("b"));
    assert!(f.payload("b").is_dir());
    std::fs::remove_dir(f.payload("b")).unwrap();
    f.tick().await;
    f.assert_payload("a", "old");
    f.assert_payload("b", "old");
    assert_eq!(f.stamp(), stamp, "no log mutation occurred during retries");
}

#[tokio::test]
async fn failed_payload_update_preserves_old_file_and_retries_new_stamp() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let old_stamp = f.stamp();
    let old = std::fs::read(f.payload("a")).unwrap();
    f.change("a", "new").await;
    let blocker = f.vdir("a").join("payload.idx.tmp");
    std::fs::create_dir(&blocker).unwrap();
    f.tick().await;
    assert_ne!(
        f.stamp(),
        old_stamp,
        "log must advance despite the payload failure"
    );
    assert_eq!(f.memo_stamp("a"), Some(old_stamp));
    assert_eq!(std::fs::read(f.payload("a")).unwrap(), old);
    std::fs::remove_dir(&blocker).unwrap();
    f.tick().await;
    f.assert_payload("a", "new");
}

#[tokio::test]
async fn log_failure_does_not_advance_payload_memo_and_retry_is_consistent() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let stamp = f.stamp();
    let old = std::fs::read(f.payload("a")).unwrap();
    f.change("a", "new").await;
    let blocker = f.dir.path().join("index.snapshot.tmp");
    std::fs::create_dir(&blocker).unwrap();
    f.tick().await;
    std::fs::remove_dir(&blocker).unwrap();
    assert_eq!(f.stamp(), stamp);
    assert_eq!(f.memo_stamp("a"), Some(stamp));
    assert_eq!(std::fs::read(f.payload("a")).unwrap(), old);
    f.tick().await;
    f.assert_payload("a", "new");
}

#[tokio::test]
async fn mutation_between_payload_failure_and_retry_uses_latest_stamp() {
    let mut f = Fixture::new(&["a"]).await;
    std::fs::create_dir(f.payload("a")).unwrap();
    f.tick().await;
    let old_stamp = f.stamp();
    std::fs::remove_dir(f.payload("a")).unwrap();
    f.change("a", "new").await;
    f.tick().await;
    assert_ne!(f.stamp(), old_stamp);
    f.assert_payload("a", "new");
}

/// A tick through the real periodic path, not the isolated `try_fold_payload`
/// unit: the delta a fixture starts with (one upserted row) folds to the
/// mapped file it just wrote, and a filtered search sees the same row after
/// as before.
#[tokio::test]
async fn tick_folds_the_delta_into_the_mapped_file_it_just_wrote() {
    let mut f = Fixture::new(&["a"]).await;
    let index = f.indexes.read().get("a").unwrap().clone();
    let delta_before = index.with_read(|g| g.payload.memory_bytes().2).await;
    assert!(delta_before > 0, "the fixture must start with a live delta");

    f.tick().await;

    let (mapped, delta_after, hits) = index
        .with_read(|g| {
            let (_, mapped, delta) = g.payload.memory_bytes();
            let hits = crate::payload::Filter::Eq("tag".into(), Value::Keyword("old".into()))
                .evaluate(&g.payload);
            (mapped, delta, hits)
        })
        .await;
    assert_eq!(delta_after, 0, "the tick did not fold the delta away");
    assert!(mapped > 0, "the tick did not adopt the mapped file");
    assert_eq!(
        hits,
        vec![1],
        "the fold changed what a filtered search sees"
    );
}

/// A write racing the fold - landing after the tick read the index to write
/// `payload.idx` but represented in memory before the swap decision runs -
/// must survive: the next tick's own epoch check is what proves this, since
/// a lost row here would still show up as a correct filtered search only by
/// accident of timing.
#[tokio::test]
async fn a_write_between_two_ticks_is_never_lost_to_a_fold() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    f.change("a", "new").await;
    f.tick().await;
    let index = f.indexes.read().get("a").unwrap().clone();
    let hits = index
        .with_read(|g| {
            crate::payload::Filter::Eq("tag".into(), Value::Keyword("new".into()))
                .evaluate(&g.payload)
        })
        .await;
    assert_eq!(hits, vec![1], "a write between two folds must not be lost");
    f.assert_payload("a", "new");
}

/// The epoch guard is only useful if it protects the real gap between the
/// completed file write and the short write-lock swap.  Park exactly there,
/// commit a new payload, then release the fold: it must leave the old in-RAM
/// delta published, and the following tick may fold the newer stamp.
#[tokio::test]
async fn a_write_in_the_real_fold_gap_is_not_replaced_by_the_stale_file() {
    use crate::failpoint::{
        SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
        wait_search_reached,
    };

    let mut f = Fixture::new(&["fold-write"]).await;
    arm_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "fold-write");
    {
        let tick = snapshot_and_payload_indexes(
            &f.vlog,
            &f.indexes,
            f.dir.path(),
            0,
            &mut f.written,
            false,
        );
        tokio::pin!(tick);
        tokio::select! {
            () = &mut tick => panic!("the fold completed without entering its gate"),
            () = wait_search_reached(SearchFailpoint::PayloadFoldBeforeSwap, "fold-write") => {}
        }

        // This is the mutation whose fields the just-written file cannot contain.
        f.vlog
            .set(b"fixture-payload", b"new", skeg_core::Durability::Relaxed)
            .await
            .unwrap();
        let index = f.indexes.read().get("fold-write").unwrap().clone();
        index
            .with_write(|g| {
                g.payload
                    .upsert(1, vec![("tag".into(), Value::Keyword("new".into()))]);
            })
            .await;

        release_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "fold-write");
        tick.as_mut().await;
        assert!(
            fired_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "fold-write"),
            "the test never reached the persist-to-swap window"
        );
        let (mapped, delta, hits) = index
            .with_read(|g| {
                let (_, mapped, delta) = g.payload.memory_bytes();
                let hits = crate::payload::Filter::Eq("tag".into(), Value::Keyword("new".into()))
                    .evaluate(&g.payload);
                (mapped, delta, hits)
            })
            .await;
        assert_eq!(hits, vec![1], "the stale file replaced the committed write");
        assert_eq!(mapped, 0, "a skipped swap adopted the stale mapping");
        assert!(delta > 0, "a skipped swap discarded the live delta");
    }

    f.tick().await;
    f.assert_payload("fold-write", "new");
}

/// Deletion is the dual of VSET for the fold guard: a stale file still
/// contains the old posting, so adopting it after VDEL would resurrect a
/// filter match that the client has already removed.
#[tokio::test]
async fn a_delete_in_the_real_fold_gap_does_not_resurrect_a_stale_posting() {
    use crate::failpoint::{
        SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
    };

    let mut f = Fixture::new(&["fold-delete"]).await;
    arm_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "fold-delete");
    {
        let tick = snapshot_and_payload_indexes(
            &f.vlog,
            &f.indexes,
            f.dir.path(),
            0,
            &mut f.written,
            false,
        );
        tokio::pin!(tick);
        tokio::select! {
            () = &mut tick => panic!("the fold completed without entering its gate"),
            () = wait_search_reached(SearchFailpoint::PayloadFoldBeforeSwap, "fold-delete") => {}
        }

        assert!(
            f.vlog
                .del(b"fixture-payload", skeg_core::Durability::Relaxed)
                .await
                .unwrap()
        );
        let index = f.indexes.read().get("fold-delete").unwrap().clone();
        index.with_write(|g| g.payload.remove(1)).await;

        release_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "fold-delete");
        tick.as_mut().await;
        let (mapped, old_hits) = index
            .with_read(|g| {
                let (_, mapped, _) = g.payload.memory_bytes();
                let old_hits =
                    crate::payload::Filter::Eq("tag".into(), Value::Keyword("old".into()))
                        .evaluate(&g.payload);
                (mapped, old_hits)
            })
            .await;
        assert!(old_hits.is_empty(), "the stale file resurrected VDEL");
        assert_eq!(mapped, 0, "a skipped swap adopted the stale mapping");
    }

    f.tick().await;
    let stamp = f.stamp();
    let payload =
        DiskPostings::open(&f.vdir("fold-delete"), stamp, 0).expect("current payload file");
    assert!(
        payload
            .postings("tag", &Value::Keyword("old".into()))
            .is_empty(),
        "the next tick must persist the deletion"
    );
}

#[tokio::test]
async fn explicit_force_recreates_payload_even_when_log_is_unchanged() {
    let dir = TempDir::new().unwrap();
    let shards =
        ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
            .unwrap();
    shards.vindex_create("idx", 4, 1, 1).await.unwrap();
    shards
        .vset(
            "idx",
            1,
            vec![1.0; 4],
            0,
            None,
            Some(Bytes::from("tag=old")),
        )
        .await
        .unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    let payload = dir.path().join("shard-0/vindex-idx/payload.idx");
    assert!(payload.is_file());
    std::fs::remove_file(&payload).unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    assert!(
        payload.is_file(),
        "explicit force skipped a missing payload cache"
    );
}

/// An explicit request writes the log snapshot even when nothing changed.
///
/// The periodic pass skips a store that has not moved; an explicit one is a
/// different question - it is asked when a file may be missing or suspect, and
/// answering "nothing changed" would leave whatever is on disk in place.
#[cfg(unix)]
#[tokio::test]
async fn explicit_force_rewrites_the_log_snapshot_of_an_unchanged_store() {
    let dir = TempDir::new().unwrap();
    let shards =
        ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
            .unwrap();
    shards
        .set(b"k", b"v", skeg_core::group_commit::Durability::Relaxed)
        .await
        .unwrap();
    shards.write_snapshot_and_payload_indexes().await;

    let path = skeg_core::snapshot::snapshot_path(&dir.path().join("shard-0"));
    let before = std::fs::File::open(&path).unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    let after = std::fs::File::open(&path).unwrap();
    assert_ne!(
        identity(&before),
        identity(&after),
        "an explicit request left the snapshot it was asked to write"
    );
}

/// A store whose first segment holds nothing live: compacting it retires the
/// segment and removes the snapshot, with the index untouched.
async fn store_with_a_dead_segment(dir: &TempDir) -> (VLog, u16) {
    let value = [2u8; 256 << 10];
    let vlog = VLog::open_with_max_segment(dir.path(), 1 << 20)
        .await
        .unwrap();
    for i in 0..6u32 {
        vlog.set(
            format!("k{i}").as_bytes(),
            &value,
            skeg_core::Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    for i in 0..6u32 {
        vlog.set(
            format!("k{i}").as_bytes(),
            b"small",
            skeg_core::Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    vlog.flush().await.unwrap();
    vlog.write_snapshot().await.unwrap();
    let target = skeg_core::segment::list_segments(dir.path()).unwrap()[0];
    (vlog, target)
}

const SOON: Duration = Duration::from_millis(5);

/// After a compaction retires a segment the snapshot is back without waiting
/// for the periodic pass, and one pass is enough when nothing fails.
#[tokio::test]
async fn a_retired_segment_is_followed_by_a_snapshot_without_the_periodic_pass() {
    let dir = TempDir::new().unwrap();
    let (vlog, target) = store_with_a_dead_segment(&dir).await;
    let indexes = RwLock::new(HashMap::new());
    let mut written = HashMap::new();
    let (_keep, mut stop) = tokio::sync::watch::channel(false);

    let (attempts, _) = tokio::join!(
        async {
            vlog.segment_retired().await;
            snapshot_after_retirement(
                &vlog,
                &indexes,
                dir.path(),
                0,
                &mut written,
                SOON,
                &mut stop,
            )
            .await
        },
        async {
            vlog.compact_segment(target).await.unwrap();
        }
    );

    assert_eq!(attempts, 1);
    assert!(vlog.snapshot_is_current());
    assert!(
        skeg_core::snapshot::read(dir.path()).is_some(),
        "the snapshot is on disk and valid again"
    );
}

/// A pass that fails is tried again, a bounded number of times: the periodic
/// pass stays the fallback, and a disk that refuses is not hammered.
#[tokio::test]
async fn a_failed_snapshot_after_a_retirement_is_retried_a_bounded_number_of_times() {
    let dir = TempDir::new().unwrap();
    let (vlog, target) = store_with_a_dead_segment(&dir).await;
    let indexes = RwLock::new(HashMap::new());
    let mut written = HashMap::new();
    let (_keep, mut stop) = tokio::sync::watch::channel(false);

    let attempts = {
        let _armed = skeg_core::snapshot::fail_after::bytes(dir.path(), 0);
        let (attempts, _) = tokio::join!(
            async {
                vlog.segment_retired().await;
                snapshot_after_retirement(
                    &vlog,
                    &indexes,
                    dir.path(),
                    0,
                    &mut written,
                    SOON,
                    &mut stop,
                )
                .await
            },
            async {
                vlog.compact_segment(target).await.unwrap();
            }
        );
        attempts
    };

    assert_eq!(attempts, RETIRED_SNAPSHOT_ATTEMPTS);
    assert!(!vlog.snapshot_is_current());
    vlog.write_snapshot_if_changed().await.unwrap();
    assert!(
        vlog.snapshot_is_current(),
        "the periodic pass still mends it"
    );
}

/// The running shard writes the snapshot again soon after a reclaim retired a
/// segment, without the periodic tick: the regular interval is minutes.
#[tokio::test]
async fn a_reclaim_on_a_running_shard_is_followed_by_a_new_snapshot() {
    const TENANT: u128 = 9;
    let dir = TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let mut k = TENANT.to_le_bytes().to_vec();
    k.extend_from_slice(b"subject/doc");
    shards
        .set_scoped(&k, b"secret", skeg_core::Durability::Kernel, TENANT, None)
        .await
        .unwrap();
    for i in 0u32..50 {
        let mut fk = TENANT.to_le_bytes().to_vec();
        fk.extend_from_slice(format!("filler/{i}").as_bytes());
        shards
            .set_scoped(&fk, b"x", skeg_core::Durability::Kernel, TENANT, None)
            .await
            .unwrap();
    }
    shards
        .erase_prefix(TENANT, b"subject/", skeg_core::Durability::Kernel)
        .await
        .unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    let path = skeg_core::snapshot::snapshot_path(&dir.path().join("shard-0"));
    let before = std::fs::metadata(&path).unwrap().modified().unwrap();

    let freed = shards.reclaim().await.unwrap();
    assert!(freed > 0, "this fixture has to retire a segment");

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let rewritten = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .is_ok_and(|m| m > before);
        if rewritten && skeg_core::snapshot::read(&dir.path().join("shard-0")).is_some() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the snapshot a reclaim removed was not written again"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A shard that stops while the snapshot owed after a retirement is waiting
/// out its delay makes no pass and says so, so its loop can end.
#[tokio::test]
async fn a_stop_during_the_delay_ends_the_pass_without_writing() {
    let dir = TempDir::new().unwrap();
    let (vlog, _) = store_with_a_dead_segment(&dir).await;
    let indexes = RwLock::new(HashMap::new());
    let mut written = HashMap::new();
    let (tx, mut stop) = tokio::sync::watch::channel(false);
    tx.send(true).unwrap();

    let passes = snapshot_after_retirement(
        &vlog,
        &indexes,
        dir.path(),
        0,
        &mut written,
        Duration::from_secs(3600),
        &mut stop,
    )
    .await;
    assert_eq!(passes, 0);
}

/// A write that arrives between the capture of the post-retirement snapshot and
/// its file landing is not in that file, stays pending after it, and is in the
/// next one.
///
/// The gate holds the first pass after its capture; the write is made while it
/// is held. The delay before a pass is far longer than the poll that watches
/// for the first file, so the state between the two files is looked at before
/// the second pass can start.
#[tokio::test]
async fn a_write_during_the_pass_after_a_retirement_is_not_taken_for_saved() {
    use skeg_core::failpoint::snapshot_gate::{Point, close, entered};
    const DELAY: Duration = Duration::from_millis(400);
    let dir = TempDir::new().unwrap();
    let (vlog, target) = store_with_a_dead_segment(&dir).await;
    let indexes = RwLock::new(HashMap::new());
    let mut written = HashMap::new();
    let (_keep, mut stop) = tokio::sync::watch::channel(false);

    let gate = close(dir.path(), Point::BeforeLock);
    let parked = entered(dir.path(), Point::BeforeLock);
    let (attempts, ()) = tokio::join!(
        async {
            vlog.segment_retired().await;
            snapshot_after_retirement(
                &vlog,
                &indexes,
                dir.path(),
                0,
                &mut written,
                DELAY,
                &mut stop,
            )
            .await
        },
        async {
            vlog.compact_segment(target).await.unwrap();
            assert!(skeg_core::snapshot::read(dir.path()).is_none());
            while entered(dir.path(), Point::BeforeLock) == parked {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            vlog.set(b"late", b"v", skeg_core::Durability::Kernel)
                .await
                .unwrap();
            drop(gate);

            // The first file lands: it was captured before the write.
            let first = loop {
                if let Some(snapshot) = skeg_core::snapshot::read(dir.path()) {
                    break snapshot;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            };
            assert!(
                !first.entries.iter().any(|(k, _)| k == b"late"),
                "the first file holds a write made after its capture"
            );
            assert!(
                !vlog.snapshot_is_current(),
                "the write made after the capture was taken for saved"
            );
        }
    );

    assert_eq!(attempts, 2, "a second pass was owed and made");
    assert!(vlog.snapshot_is_current());
    let landed = skeg_core::snapshot::read(dir.path()).expect("a snapshot landed");
    assert!(
        landed.entries.iter().any(|(k, _)| k == b"late"),
        "the write made during the first pass is missing from the file that ended the work"
    );
}

async fn write_keys(f: &Fixture, prefix: &str, n: u64) {
    for i in 0..n {
        f.vlog
            .set(
                format!("{prefix}{i}").as_bytes(),
                b"v",
                skeg_core::Durability::Relaxed,
            )
            .await
            .unwrap();
    }
}

/// A store that has stopped being written, with enough behind its snapshot,
/// is due one now: a crash from here on replays nothing.
#[tokio::test]
async fn a_store_gone_quiet_with_enough_unsaved_is_due_a_snapshot() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let mut quiet = QuietSnapshot::default();
    write_keys(&f, "k", QUIET_SNAPSHOT_MIN_CHANGES).await;
    assert!(
        !quiet.due(&f.vlog),
        "the first look only learns where the store is"
    );
    assert!(
        quiet.due(&f.vlog),
        "nothing was written since the last look and the snapshot is behind"
    );
    f.tick().await;
    assert!(!quiet.due(&f.vlog), "the snapshot just written covers it");
}

#[tokio::test]
async fn a_store_still_being_written_is_not_due() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let mut quiet = QuietSnapshot::default();
    for round in 0..4 {
        write_keys(&f, &format!("r{round}-"), QUIET_SNAPSHOT_MIN_CHANGES).await;
        assert!(
            !quiet.due(&f.vlog),
            "round {round}: a write since the last look means the load goes on"
        );
    }
}

#[tokio::test]
async fn too_little_unsaved_waits_for_the_regular_pass() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let mut quiet = QuietSnapshot::default();
    write_keys(&f, "k", QUIET_SNAPSHOT_MIN_CHANGES - 1).await;
    assert!(!quiet.due(&f.vlog));
    assert!(
        !quiet.due(&f.vlog),
        "one change short of the least worth a snapshot"
    );
    write_keys(&f, "one-more", 1).await;
    assert!(!quiet.due(&f.vlog), "it was just written");
    assert!(quiet.due(&f.vlog));
}

/// A large store is not saved whole again for a burst that is a small part
/// of it: the snapshot costs what the store holds, not what changed.
#[tokio::test]
async fn a_burst_small_beside_the_store_waits_for_the_regular_pass() {
    let mut f = Fixture::new(&["a"]).await;
    let burst = QUIET_SNAPSHOT_MIN_CHANGES;
    write_keys(&f, "held", burst * QUIET_SNAPSHOT_SHARE + 2).await;
    f.tick().await;
    let mut quiet = QuietSnapshot::default();
    // Overwrites: the store holds as much as before.
    write_keys(&f, "held", burst).await;
    assert!(!quiet.due(&f.vlog));
    assert!(
        !quiet.due(&f.vlog),
        "{burst} changes against more than {} keys",
        burst * QUIET_SNAPSHOT_SHARE
    );
}
