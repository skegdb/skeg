// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `diag-timing` for maintenance jobs: every phase of a job from the call to
//! its outcome, the publication's wait for the lock told apart from the time
//! spent under it, and every way a job ends - refused, failed, cancelled -
//! recorded as such. The record is process-wide: these tests run one at a
//! time and find their own jobs by the index directory they built in.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::RwLock;
use skeg_vector::DiskVamanaIndex;
use skeg_vector::QuantKind;
use tempfile::TempDir;

use super::{VectorBackend, VectorEntry, Vindex, VindexSet, index_lock, worker};
use crate::diag_timing::{self, Record};

const HOLD: Duration = Duration::from_millis(300);
const HOLD_NS: u64 = 250_000_000;

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn v(id: u64) -> Vec<f32> {
    let x = id as f32;
    vec![1.0, x * 1e-3, (x * 7.0).sin(), (x * 3.0).cos()]
}

fn entry(
    dir: &std::path::Path,
    name: &str,
    governor: Option<Arc<crate::memory::MemoryGovernor>>,
) -> VectorEntry {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(
        &dir.join(format!("vindex-{name}")),
        4,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    idx.set_auto_flush(false);
    let backend = VectorBackend::Disk(Box::new(idx));
    let vindex = match governor {
        Some(g) => Vindex::new_with_governor(backend, 4, g),
        None => Vindex::new(backend, 4),
    };
    Arc::new(index_lock::IndexLock::new(name, vindex))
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

/// `(job, shard, kind, [queued, admitted, begin_lock, begun, built, finish_lock, finished], outcome)`.
type Job = (u64, u32, &'static str, [u64; 7], &'static str);

fn jobs_of(kind: &str) -> Vec<Job> {
    let (records, counts) = diag_timing::drain();
    assert_eq!(counts.dropped, 0);
    records
        .into_iter()
        .filter_map(|r| match r {
            Record::Job {
                job,
                shard,
                kind: k,
                queued,
                admitted,
                begin_lock,
                begun,
                built,
                finish_lock,
                finished,
                outcome,
            } if k == kind => Some((
                job,
                shard,
                k,
                [
                    queued,
                    admitted,
                    begin_lock,
                    begun,
                    built,
                    finish_lock,
                    finished,
                ],
                outcome,
            )),
            _ => None,
        })
        .collect()
}

fn ordered(xs: &[u64]) -> bool {
    xs.windows(2).all(|w| w[0] <= w[1])
}

/// One sweep on `shard`, the way the shard loop runs it.
async fn sweep(
    set: &Arc<RwLock<VindexSet>>,
    dir: &std::path::Path,
    shard: usize,
    prev: &mut HashMap<String, u64>,
) {
    worker::idle_maintenance_sweep(set, dir, shard, prev).await;
}

fn set_of(name: &str, arc: &VectorEntry) -> Arc<RwLock<VindexSet>> {
    let set: Arc<RwLock<VindexSet>> = Arc::new(RwLock::new(HashMap::new()));
    set.write().insert(name.to_owned(), Arc::clone(arc));
    set
}

#[tokio::test(flavor = "current_thread")]
async fn a_job_that_runs_is_stamped_phase_by_phase_with_its_shard() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = TempDir::new().unwrap();
    let arc = entry(dir.path(), "ran", None);
    let set = set_of("ran", &arc);
    let mut prev = HashMap::new();
    write(&arc, 0..300);
    sweep(&set, dir.path(), 3, &mut prev).await;
    sweep(&set, dir.path(), 3, &mut prev).await; // quiet: the flush
    let jobs = jobs_of("flush");
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let (_, shard, _, t, outcome) = jobs[0];
    assert_eq!((shard, outcome), (3, "ran"));
    assert!(t[0] > 0 && ordered(&t), "{t:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn the_publication_waiting_for_the_lock_is_told_apart_from_the_time_under_it() {
    use skeg_vector::failpoint::{BuildStage, stages};
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = TempDir::new().unwrap();
    let arc = entry(dir.path(), "publish", None);
    let set = set_of("publish", &arc);
    let mut prev = HashMap::new();
    write(&arc, 0..300);
    sweep(&set, dir.path(), 0, &mut prev).await;
    // Hold the build, take the index's lock meanwhile, let the build finish:
    // the publication then waits for the lock.
    let (reached_tx, reached_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    let hook = stages::on(&dir.path().join("vindex-publish"), move |stage, _| {
        if stage == BuildStage::StagingPrepared {
            let _ = reached_tx.send(());
            let _ = go_rx.lock().unwrap().recv();
        }
    });
    let local = tokio::task::LocalSet::new();
    let holder = Arc::clone(&arc);
    local
        .run_until(async move {
            let sweeping = tokio::task::spawn_local(async move {
                let mut prev = prev;
                sweep(&set, dir.path(), 0, &mut prev).await;
                dir
            });
            tokio::task::spawn_blocking(move || {
                reached_rx
                    .recv_timeout(Duration::from_secs(30))
                    .expect("the flush started")
            })
            .await
            .unwrap();
            let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            let t = std::thread::spawn(move || {
                let g = holder.write();
                held_tx.send(()).unwrap();
                let _ = release_rx.recv();
                drop(g);
            });
            held_rx.recv().unwrap();
            go_tx.send(()).unwrap();
            // The build still has work after the go: the lock is held well
            // past it, so the publication does wait.
            tokio::time::sleep(2 * HOLD).await;
            release_tx.send(()).unwrap();
            t.join().unwrap();
            let _dir = sweeping.await.unwrap();
        })
        .await;
    drop(hook);
    let jobs = jobs_of("flush");
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let (_, _, _, t, outcome) = jobs[0];
    assert_eq!(outcome, "ran");
    let (built, finish_lock, finished) = (t[4], t[5], t[6]);
    assert!(
        finish_lock - built >= HOLD_NS,
        "the wait for the lock was not counted as waiting: {t:?}"
    );
    assert!(
        finished - finish_lock < HOLD_NS,
        "the wait was counted as time under the lock: {t:?}"
    );
}

#[derive(Debug)]
struct Room(u64);

impl crate::memory::MemorySource for Room {
    fn headroom(&self) -> crate::memory::Headroom {
        crate::memory::Headroom::Known(self.0)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_job_refused_for_memory_is_recorded_refused_and_never_begun() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = TempDir::new().unwrap();
    let governor =
        Arc::new(crate::memory::MemoryGovernor::new(Arc::new(Room(1)), None, Some(0)).unwrap());
    let arc = entry(dir.path(), "refused", Some(governor));
    let set = set_of("refused", &arc);
    let mut prev = HashMap::new();
    write(&arc, 0..300);
    sweep(&set, dir.path(), 0, &mut prev).await;
    sweep(&set, dir.path(), 0, &mut prev).await;
    let jobs = jobs_of("flush");
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let (_, _, _, t, outcome) = jobs[0];
    assert_eq!(outcome, "refused: memory");
    assert!(
        t[0] > 0 && t[3] == 0 && t[4] == 0 && t[6] == 0,
        "a refused job was stamped as begun: {t:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_job_is_recorded_failed() {
    use std::os::unix::fs::PermissionsExt;
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = TempDir::new().unwrap();
    let arc = entry(dir.path(), "failed", None);
    let set = set_of("failed", &arc);
    let mut prev = HashMap::new();
    write(&arc, 0..300);
    sweep(&set, dir.path(), 0, &mut prev).await;
    let vdir = dir.path().join("vindex-failed");
    std::fs::set_permissions(&vdir, std::fs::Permissions::from_mode(0o555)).unwrap();
    sweep(&set, dir.path(), 0, &mut prev).await;
    std::fs::set_permissions(&vdir, std::fs::Permissions::from_mode(0o755)).unwrap();
    let jobs = jobs_of("flush");
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    assert_eq!(jobs[0].4, "failed", "{jobs:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn a_job_dropped_mid_build_is_recorded_cancelled() {
    use skeg_vector::failpoint::{BuildStage, stages};
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = TempDir::new().unwrap();
    let arc = entry(dir.path(), "cancel", None);
    let set = set_of("cancel", &arc);
    let mut prev = HashMap::new();
    write(&arc, 0..300);
    sweep(&set, dir.path(), 0, &mut prev).await;
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    let hook = stages::on(&dir.path().join("vindex-cancel"), move |stage, _| {
        if stage == BuildStage::StagingPrepared {
            let _ = go_rx.lock().unwrap().recv_timeout(Duration::from_secs(30));
        }
    });
    // The sweep is dropped while its build is held.
    let gone = tokio::time::timeout(
        Duration::from_millis(300),
        sweep(&set, dir.path(), 0, &mut prev),
    )
    .await;
    assert!(
        gone.is_err(),
        "fixture: the sweep was to be dropped mid-build"
    );
    go_tx.send(()).unwrap();
    drop(hook);
    let jobs = jobs_of("flush");
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    assert_eq!(jobs[0].4, "cancelled", "{jobs:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn two_jobs_are_two_records() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = TempDir::new().unwrap();
    let arc = entry(dir.path(), "two", None);
    let set = set_of("two", &arc);
    let mut prev = HashMap::new();
    write(&arc, 0..300);
    sweep(&set, dir.path(), 1, &mut prev).await;
    sweep(&set, dir.path(), 1, &mut prev).await;
    write(&arc, 300..600);
    sweep(&set, dir.path(), 1, &mut prev).await;
    sweep(&set, dir.path(), 1, &mut prev).await;
    let jobs = jobs_of("flush");
    assert_eq!(jobs.len(), 2, "{jobs:?}");
    assert_ne!(jobs[0].0, jobs[1].0, "two jobs under one id");
}

#[test]
fn a_job_line_in_the_dump() {
    let text = diag_timing::render(
        &[Record::Job {
            job: 4,
            shard: 2,
            kind: "flush",
            queued: 1,
            admitted: 2,
            begin_lock: 3,
            begun: 4,
            built: 5,
            finish_lock: 6,
            finished: 7,
            outcome: "ran",
        }],
        diag_timing::Counts::default(),
    );
    assert_eq!(text.lines().next(), Some("J 4 2 flush 1 2 3 4 5 6 7 ran"));
}
