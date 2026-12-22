// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Settling after ingest: a delta left under the flush threshold once writes
//! stop must still be taken in, within a declared number of maintenance
//! sweeps, and a store with nothing pending must be left alone.
//!
//! Driven through the real sweep (`idle_maintenance_sweep`), with the sweeps
//! called by hand: the interval between them is the only thing a real clock
//! adds, and the decision never reads it. So a sweep here stands for a tick
//! of any interval, 10 s included, falling wherever the test puts it - in
//! particular inside the ingest, which is the unfavourable phase: the tick
//! flushes what is there and the rows written after it stay behind.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::RwLock;
use skeg_vector::DiskVamanaIndex;
use skeg_vector::QuantKind;
use tempfile::TempDir;

use super::maintenance::Rung;
use super::{FLUSH_ROWS, VectorBackend, VectorEntry, Vindex, VindexSet, index_lock, worker};

/// Sweeps after the last write within which a pending delta is taken in:
/// one to see the delta unchanged (the writes have stopped), one to act on
/// it, one spare for a tick lost to a busy budget.
const SETTLE_SWEEPS: usize = 3;

fn v(id: u64) -> Vec<f32> {
    let x = id as f32;
    vec![1.0, x * 1e-3, (x * 7.0).sin(), (x * 3.0).cos()]
}

fn store(dir: &std::path::Path, name: &str) -> (Arc<RwLock<VindexSet>>, VectorEntry) {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(
        &dir.join(format!("vindex-{name}")),
        4,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    // As the server runs it: the maintenance loop drives the flush.
    idx.set_auto_flush(false);
    let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
        name,
        Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
    ));
    let set: Arc<RwLock<VindexSet>> = Arc::new(RwLock::new(HashMap::new()));
    set.write().insert(name.to_owned(), Arc::clone(&arc));
    (set, arc)
}

fn write(arc: &VectorEntry, ids: std::ops::Range<u64>) {
    let mut g = arc.write();
    let VectorBackend::Disk(i) = &mut g.backend else {
        unreachable!()
    };
    for id in ids {
        i.insert(id, &v(id)).unwrap();
    }
}

struct Sweeper {
    set: Arc<RwLock<VindexSet>>,
    dir: std::path::PathBuf,
    prev: HashMap<String, u64>,
}

impl Sweeper {
    async fn sweep(&mut self) {
        worker::idle_maintenance_sweep(&self.set, &self.dir, 0, &mut self.prev).await;
    }
}

/// Every id in `ids` is served with the vector written for it.
fn all_there(arc: &VectorEntry, ids: std::ops::Range<u64>) {
    let g = arc.read();
    assert_eq!(g.backend.len(), ids.end as usize, "live rows");
    for id in ids {
        assert_eq!(
            g.backend.get(id).unwrap().as_deref(),
            Some(&v(id)[..]),
            "row {id}"
        );
    }
}

/// Sweeps until the pending run is folded into the base. The fold budget is
/// process-wide and another test may hold it: a tick then skips, as it
/// does in the server, and the next one retries. Bounded.
async fn until_folded(s: &mut Sweeper, arc: &VectorEntry) {
    for _ in 0..200 {
        if arc.read().backend.run_count() == 0 && arc.read().backend.main_len() > 0 {
            return;
        }
        s.sweep().await;
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("fixture: the run was never folded into the base");
}

#[tokio::test(flavor = "current_thread")]
async fn a_residue_left_beside_a_base_is_taken_in_once_writes_stop() {
    // The shape of the slow states: a base, no run, and a delta under the
    // flush threshold that arrived after the last maintenance that took rows.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "beside");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    let first = FLUSH_ROWS as u64 + 100;
    let total = first + 1_000;
    write(&arc, 0..first);
    s.sweep().await;
    until_folded(&mut s, &arc).await;
    assert_eq!(
        arc.read().backend.delta_len(),
        0,
        "fixture: everything so far is in the base"
    );
    // Rows the last maintenance did not see.
    write(&arc, first..total);
    // The writes stop.
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    assert_eq!(
        arc.read().backend.delta_len(),
        0,
        "{} rows still pending {SETTLE_SWEEPS} sweeps after the last write",
        arc.read().backend.delta_len()
    );
    all_there(&arc, 0..total);
}

#[tokio::test(flavor = "current_thread")]
async fn a_residue_under_the_flush_threshold_is_taken_in_once_writes_stop() {
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "settle");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    let first = FLUSH_ROWS as u64 + 100;
    let total = first + 1_000;
    write(&arc, 0..first);
    // The tick falls inside the ingest: it flushes what is there...
    s.sweep().await;
    assert_eq!(
        arc.read().backend.delta_len(),
        0,
        "fixture: the tick inside the ingest flushed"
    );
    // ...and the ingest goes on: a residue under the threshold.
    write(&arc, first..total);
    assert!(
        arc.read().backend.delta_len() < FLUSH_ROWS,
        "fixture: the residue is under the threshold"
    );
    // The writes stop.
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    assert_eq!(
        arc.read().backend.delta_len(),
        0,
        "{} rows still pending {SETTLE_SWEEPS} sweeps after the last write",
        arc.read().backend.delta_len()
    );
    all_there(&arc, 0..total);
}

#[tokio::test(flavor = "current_thread")]
async fn a_residue_alone_is_taken_in_too() {
    // No flush before it: a small ingest that never reached the threshold.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "small");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    assert_eq!(arc.read().backend.delta_len(), 0);
    all_there(&arc, 0..300);
}

#[tokio::test(flavor = "current_thread")]
async fn writes_still_arriving_are_not_flushed_a_few_rows_at_a_time() {
    // A trickle under the threshold: a store still being written is not
    // quiet, and taking in a few rows per tick would be maintenance without
    // end for a handful of writes.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "trickle");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    let mut next = 0u64;
    for _ in 0..8 {
        write(&arc, next..next + 5);
        next += 5;
        s.sweep().await;
        assert_eq!(
            arc.read().backend.run_count(),
            0,
            "flushed while writes were still arriving"
        );
    }
    assert_eq!(arc.read().backend.delta_len(), next as usize);
}

#[tokio::test(flavor = "current_thread")]
async fn a_settled_store_is_left_alone() {
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "settled");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..500);
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    let shape = |a: &VectorEntry| {
        let g = a.read();
        (
            g.backend.delta_len(),
            g.backend.run_count(),
            g.backend.run_rows(),
            g.backend.main_len(),
        )
    };
    let settled = shape(&arc);
    // Nothing new: every further tick does nothing, and says so.
    for _ in 0..6 {
        let name = "settled".to_owned();
        let vdir = dir.path().join("vindex-settled");
        let stamp = arc.read().backend.write_stamp();
        let idle = s.prev.insert(name, stamp) == Some(stamp);
        assert_eq!(
            super::maintenance::maintenance_tick(&arc, &vdir, 0, idle).await,
            None::<Rung>
        );
        assert_eq!(shape(&arc), settled, "a settled store was rebuilt");
    }
    all_there(&arc, 0..500);
}

#[tokio::test(flavor = "current_thread")]
async fn overwrites_still_arriving_are_not_mistaken_for_quiet() {
    // The delta's length does not move while the same ids are overwritten:
    // it cannot be what tells a quiet store from a busy one.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "overwrite");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..100);
    for _ in 0..8 {
        write(&arc, 0..5);
        s.sweep().await;
        assert_eq!(
            arc.read().backend.run_count(),
            0,
            "flushed while overwrites were still arriving"
        );
        assert_eq!(arc.read().backend.delta_len(), 100);
    }
}

mod plan {
    use super::super::maintenance::{LsmState, Rung, ladder_plan};

    fn st(delta: usize, wal: usize, base: usize, quiet: bool) -> LsmState {
        LsmState {
            wants_ivf: false,
            edges_outdated: false,
            delta,
            wal_records: wal,
            runs: 0,
            run_rows: 0,
            tombs: 0,
            base_dead: 0,
            base,
            flush_streak: 0,
            quiet,
        }
    }

    #[test]
    fn a_quiet_residue_under_the_threshold_is_flushed() {
        assert_eq!(
            ladder_plan(&st(1, 1, 100_000, true), 4096),
            vec![Rung::Flush]
        );
        assert_eq!(
            ladder_plan(&st(4095, 4095, 100_000, true), 4096),
            vec![Rung::Flush]
        );
    }

    #[test]
    fn a_residue_under_the_threshold_waits_while_writes_arrive() {
        assert!(ladder_plan(&st(4095, 4095, 100_000, false), 4096).is_empty());
        assert!(ladder_plan(&st(1, 1, 100_000, false), 4096).is_empty());
    }

    #[test]
    fn quiet_with_nothing_pending_plans_nothing() {
        assert!(ladder_plan(&st(0, 0, 100_000, true), 4096).is_empty());
    }

    #[test]
    fn the_threshold_still_flushes_while_writes_arrive() {
        assert_eq!(
            ladder_plan(&st(4096, 4096, 100_000, false), 4096),
            vec![Rung::Flush]
        );
    }
}

/// Sweeps until the delta is empty, returning how many it took; bounded.
async fn sweeps_to_empty(s: &mut Sweeper, arc: &VectorEntry, bound: usize) -> Option<usize> {
    for n in 1..=bound {
        s.sweep().await;
        if arc.read().backend.delta_len() == 0 {
            return Some(n);
        }
    }
    None
}

#[tokio::test(flavor = "current_thread")]
async fn writes_arriving_during_the_flush_are_kept_and_taken_in_after() {
    use skeg_vector::failpoint::{BuildStage, stages};
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "during");
    let vdir = dir.path().join("vindex-during");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    s.sweep().await; // sees the writes: not quiet
    // Hold the quiet flush's build at its first stage and write meanwhile.
    let (reached_tx, reached_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    let hook = stages::on(&vdir, move |stage, _| {
        if stage == BuildStage::StagingPrepared {
            let _ = reached_tx.send(());
            let _ = go_rx.lock().unwrap().recv();
        }
    });
    let local = tokio::task::LocalSet::new();
    let writer = Arc::clone(&arc);
    let mut s = local
        .run_until(async move {
            let sweeping = tokio::task::spawn_local(async move {
                let mut s = s;
                s.sweep().await;
                s
            });
            tokio::task::spawn_blocking(move || {
                reached_rx
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .expect("the quiet flush never started");
            })
            .await
            .unwrap();
            write(&writer, 300..400);
            go_tx.send(()).unwrap();
            sweeping.await.unwrap()
        })
        .await;
    drop(hook);
    assert_eq!(
        arc.read().backend.run_count(),
        1,
        "the quiet flush committed"
    );
    assert_eq!(
        arc.read().backend.delta_len(),
        100,
        "the rows written during it are pending, not lost"
    );
    // Writes stop again: those are taken in too.
    assert!(sweeps_to_empty(&mut s, &arc, SETTLE_SWEEPS).await.is_some());
    all_there(&arc, 0..400);
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_flush_keeps_the_rows_and_is_retried() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "retry");
    let vdir = dir.path().join("vindex-retry");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    s.sweep().await;
    // The flush cannot create its staging directory.
    std::fs::set_permissions(&vdir, std::fs::Permissions::from_mode(0o555)).unwrap();
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    std::fs::set_permissions(&vdir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        arc.read().backend.run_count(),
        0,
        "fixture: the flush failed"
    );
    assert_eq!(
        arc.read().backend.delta_len(),
        300,
        "a failed flush lost rows"
    );
    // The failure is gone: the next sweeps take the rows in.
    assert!(
        sweeps_to_empty(&mut s, &arc, SETTLE_SWEEPS).await.is_some(),
        "never retried"
    );
    all_there(&arc, 0..300);
}

#[tokio::test(flavor = "current_thread")]
async fn a_heavy_job_holding_the_index_does_not_stop_the_quiet_flush() {
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "heavy");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    let heavy = Arc::clone(&arc.read().heavy).try_acquire_owned().unwrap();
    assert!(
        sweeps_to_empty(&mut s, &arc, SETTLE_SWEEPS + 1)
            .await
            .is_some()
    );
    drop(heavy);
    all_there(&arc, 0..300);
}

#[derive(Debug)]
struct Room(std::sync::atomic::AtomicU64);

impl crate::memory::MemorySource for Room {
    fn headroom(&self) -> crate::memory::Headroom {
        crate::memory::Headroom::Known(self.0.load(std::sync::atomic::Ordering::Relaxed))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_flush_refused_for_memory_runs_once_there_is_room() {
    let dir = TempDir::new().unwrap();
    let room = Arc::new(Room(std::sync::atomic::AtomicU64::new(1)));
    let governor =
        Arc::new(crate::memory::MemoryGovernor::new(room.clone(), None, Some(0)).unwrap());
    let mut idx = DiskVamanaIndex::create_empty_with_tier(
        &dir.path().join("vindex-mem"),
        4,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    idx.set_auto_flush(false);
    let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
        "mem",
        Vindex::new_with_governor(VectorBackend::Disk(Box::new(idx)), 4, governor),
    ));
    let set: Arc<RwLock<VindexSet>> = Arc::new(RwLock::new(HashMap::new()));
    set.write().insert("mem".to_owned(), Arc::clone(&arc));
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    assert_eq!(
        arc.read().backend.delta_len(),
        300,
        "fixture: no room, no flush"
    );
    room.0.store(1 << 30, std::sync::atomic::Ordering::Relaxed);
    assert!(
        sweeps_to_empty(&mut s, &arc, SETTLE_SWEEPS).await.is_some(),
        "never retried once there was room"
    );
    all_there(&arc, 0..300);
}

#[tokio::test(flavor = "current_thread")]
async fn writes_that_bring_the_wal_count_back_are_not_quiet() {
    // The WAL's record count goes down when maintenance takes the delta in
    // and back up with new writes: two sweeps can read the same count with
    // writes between them. That is not quiet.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "recount");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    s.sweep().await; // reads 300 records
    s.sweep().await; // quiet: flushes, the WAL empties
    assert_eq!(
        arc.read().backend.run_count(),
        1,
        "fixture: the quiet flush ran"
    );
    assert_eq!(
        arc.read().backend.wal_records(),
        0,
        "fixture: the flush emptied the WAL"
    );
    // Exactly as many writes as the last reading: the count is back to 300.
    write(&arc, 300..600);
    assert_eq!(
        arc.read().backend.wal_records(),
        300,
        "fixture: same count as the previous sweep read"
    );
    s.sweep().await;
    assert_eq!(
        arc.read().backend.run_count(),
        1,
        "flushed on a count that only looked unchanged"
    );
    assert_eq!(arc.read().backend.delta_len(), 300);
}

#[tokio::test(flavor = "current_thread")]
async fn a_rebuilt_index_object_is_not_taken_for_the_one_before() {
    // Reopening the index (a restart, an eviction and a lazy reopen, a
    // maintenance that reopens itself) builds a new object; what it read
    // before cannot vouch for it.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "reopen");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    s.sweep().await;
    // A new object over the same files, with the same count.
    let vdir = dir.path().join("vindex-reopen");
    let mut reopened =
        DiskVamanaIndex::open_with_tier(&vdir, QuantKind::TurboQuant { bits: 2 }).unwrap();
    reopened.set_auto_flush(false);
    assert_eq!(
        reopened.wal_records(),
        300,
        "fixture: the reopen replays the same records"
    );
    arc.write().backend = VectorBackend::Disk(Box::new(reopened));
    s.sweep().await;
    assert_eq!(
        arc.read().backend.run_count(),
        0,
        "a new object was taken for quiet on its first sweep"
    );
    // It is quiet from the next one on.
    assert!(sweeps_to_empty(&mut s, &arc, SETTLE_SWEEPS).await.is_some());
    all_there(&arc, 0..300);
}

#[tokio::test(flavor = "current_thread")]
async fn deletes_still_arriving_are_not_quiet_either() {
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "deletes");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    write(&arc, 0..300);
    s.sweep().await;
    for id in 0..8u64 {
        {
            let mut g = arc.write();
            let VectorBackend::Disk(i) = &mut g.backend else {
                unreachable!()
            };
            i.delete(1_000 + id).unwrap();
        }
        s.sweep().await;
        assert_eq!(
            arc.read().backend.run_count(),
            0,
            "flushed while deletes were still arriving"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn writes_then_a_reopen_between_two_sweeps_are_not_quiet() {
    // The sweep reads an object that has taken no write since it opened;
    // then rows are written and the index is reopened before the next
    // sweep. Two objects each read straight after opening must not look
    // alike, or the writes between them vanish.
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "between");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    s.sweep().await; // reads the freshly opened, empty index
    write(&arc, 0..300);
    let vdir = dir.path().join("vindex-between");
    let mut reopened =
        DiskVamanaIndex::open_with_tier(&vdir, QuantKind::TurboQuant { bits: 2 }).unwrap();
    reopened.set_auto_flush(false);
    arc.write().backend = VectorBackend::Disk(Box::new(reopened));
    s.sweep().await;
    assert_eq!(
        arc.read().backend.run_count(),
        0,
        "writes then a reopen were taken for quiet"
    );
    assert!(sweeps_to_empty(&mut s, &arc, SETTLE_SWEEPS).await.is_some());
    all_there(&arc, 0..300);
}

/// Rows written and deleted again - a queue's ids - leave the delta empty and
/// a record for each write in the WAL, plus a tombstone per id that masks
/// nothing. Whatever the maintenance does with them, it must not let them
/// pile up for ever: the WAL is what every reopen replays.
#[tokio::test(flavor = "current_thread")]
async fn transient_rows_do_not_pile_up_in_the_wal() {
    let dir = TempDir::new().unwrap();
    let (set, arc) = store(dir.path(), "queue");
    let mut s = Sweeper {
        set,
        dir: dir.path().to_path_buf(),
        prev: HashMap::new(),
    };
    let batch = 256u64;
    let rounds = 4 * FLUSH_ROWS as u64 / batch;
    for r in 0..rounds {
        let ids = r * batch..(r + 1) * batch;
        write(&arc, ids.clone());
        {
            let mut g = arc.write();
            let VectorBackend::Disk(i) = &mut g.backend else {
                unreachable!()
            };
            for id in ids {
                assert!(i.delete(id).unwrap());
            }
        }
        s.sweep().await;
    }
    for _ in 0..SETTLE_SWEEPS {
        s.sweep().await;
    }
    let g = arc.read();
    assert_eq!(g.backend.delta_len(), 0, "fixture: nothing live");
    assert!(
        g.backend.wal_records() <= FLUSH_ROWS,
        "{} WAL records and {} tombstones kept for {} rows that no longer exist",
        g.backend.wal_records(),
        g.backend.tombstone_count(),
        rounds * batch
    );
}

/// A base half rewritten, nothing deleted: past a quarter of it dead, the
/// ladder offers the fold. Read from a real index, not a hand-made state.
#[test]
fn a_half_rewritten_base_is_due_for_cleanup() {
    use crate::shard::maintenance::{LsmState, Rung, ladder_plan};
    let dim = 8;
    let n = 4200usize;
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = skeg_vector::DiskVamanaIndex::create_empty(tmp.path(), dim, 32).unwrap();
    let row = |i: usize, seed: f32| {
        (0..dim)
            .map(|j| ((i * 13 + j) as f32 * 0.37 + seed).sin())
            .collect::<Vec<f32>>()
    };
    for i in 0..n {
        idx.insert(i as u64, &row(i, 0.0)).unwrap();
    }
    idx.consolidate().unwrap().expect_clean();
    for i in 0..n / 2 {
        idx.insert(i as u64, &row(i, 1.0)).unwrap();
    }
    let backend = crate::shard::VectorBackend::Disk(Box::new(idx));
    let state = LsmState::of(&backend, 0, true);
    assert_eq!(state.base, n, "fixture: the whole base");
    assert!(
        ladder_plan(&state, 1 << 30).contains(&Rung::Consolidate),
        "{state:?}"
    );
}

/// A base left whole and a run of new ids, every one deleted since, the delta
/// empty: the run is dirty, and the ladder offers to merge it away, whatever
/// the base's own dead count says.
#[test]
fn a_run_of_new_ids_all_deleted_is_due_for_a_merge() {
    use crate::shard::maintenance::{LsmState, Rung, ladder_plan};
    let dim = 8;
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = skeg_vector::DiskVamanaIndex::create_empty(tmp.path(), dim, 32).unwrap();
    let row = |i: u64| {
        (0..dim)
            .map(|j| ((i as usize * 13 + j) as f32 * 0.37).sin())
            .collect::<Vec<f32>>()
    };
    for i in 0..4200u64 {
        idx.insert(i, &row(i)).unwrap();
    }
    idx.consolidate().unwrap().expect_clean();
    for i in 10_000..10_500u64 {
        idx.insert(i, &row(i)).unwrap();
    }
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(tmp.path()).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    for i in 10_000..10_500u64 {
        idx.delete(i).unwrap();
    }
    let backend = crate::shard::VectorBackend::Disk(Box::new(idx));
    let state = LsmState::of(&backend, 0, true);
    assert_eq!(
        (state.runs, state.delta),
        (1, 0),
        "fixture: one run, no delta"
    );
    assert!(
        ladder_plan(&state, 1 << 30).contains(&Rung::RunsMerge),
        "{state:?}"
    );
}
