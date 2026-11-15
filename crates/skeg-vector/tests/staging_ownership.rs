// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Who owns a maintenance build's staging directory while the build runs.
//!
//! Each test holds one build at a precise step with a stage hook, puts
//! another operation on the same index directory in between, and then checks
//! what a reopen serves: the ids and the vectors, not merely "no error".
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Duration;

use skeg_vector::failpoint::{BuildStage, stages};
use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

const DIM: usize = 8;
const WAIT: Duration = Duration::from_secs(60);

#[test]
fn deleting_staged_rows_does_not_release_the_outstanding_flush() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut index = make(&dir, 0..64, wave);
    index.set_auto_flush(false);
    index.insert(100, &wave(100)).unwrap();
    let first = index.flush_begin().unwrap().expect("first flush");
    index.delete(100).unwrap();
    index.insert(200, &wave(200)).unwrap();
    assert!(
        index.flush_begin().unwrap().is_none(),
        "an empty row buffer was mistaken for no outstanding flush job"
    );
    // Dropping the job releases the reservation; the next begin returns
    // its rows.
    drop(first);
}
/// A consolidate between a runs-merge's build and its finish. If it ran, it
/// would replace the runs the merge read, whose finish would then publish and
/// panic. The heavy slot refuses the consolidate while the merge is in
/// flight, so that finish is unreachable through the API (it still checks its
/// sources before publishing); the merge completes, then the consolidate runs.
#[test]
fn a_merge_of_replaced_runs_is_refused_before_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut index = make(&dir, 0..64, wave);
    index.set_auto_flush(false);
    for batch in [100..110, 200..210] {
        for id in batch {
            index.insert(id, &wave(id)).unwrap();
        }
        let job = index.flush_begin().unwrap().unwrap();
        let built = job.build(&dir).unwrap();
        index.flush_finish(built).unwrap().expect_clean();
    }
    let job = index
        .merge_runs_begin()
        .unwrap()
        .expect("two runs to merge");
    let built = job.build(&dir).unwrap();
    assert_eq!(
        index.consolidate().err().map(|e| e.kind()),
        Some(std::io::ErrorKind::ResourceBusy),
        "a consolidate ran while a merge of the same runs was in flight"
    );
    index.merge_runs_finish(built).unwrap().expect_clean();
    index.consolidate().unwrap().expect_clean();
    drop(index);
    let mut want = with(0..64, wave);
    want.extend(with(100..110, wave));
    want.extend(with(200..210, wave));
    serves(&dir, &want, "merge then consolidate");
}

#[test]
fn a_failed_staging_creation_leaves_flush_retryable() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let parked = tmp.path().join("parked");
    let mut index = make(&dir, 0..64, wave);
    index.set_auto_flush(false);
    index.insert(100, &wave(100)).unwrap();
    // Deterministic mkdir failure, without permissions or deleting data.
    std::fs::rename(&dir, &parked).unwrap();
    let first = index.flush_begin();
    std::fs::rename(&parked, &dir).unwrap();
    assert!(first.is_err(), "missing parent must fail staging creation");
    let job = index
        .flush_begin()
        .unwrap()
        .expect("failed begin left a phantom flush in flight");
    let built = job.build(&dir).unwrap();
    index.flush_finish(built).unwrap().expect_clean();
    drop(index);
    let mut want = with(0..64, wave);
    want.insert(100, wave(100));
    serves(&dir, &want, "retry after staging creation failed");
}

fn wave(id: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((id as usize * 8 + j) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

fn other(id: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((id as usize * 31 + j * 7) % 89) as f32 / 89.0 - 0.5)
        .collect()
}

fn make(dir: &Path, ids: impl Iterator<Item = u64>, f: fn(u64) -> Vec<f32>) -> DiskVamanaIndex {
    let ids: Vec<u64> = ids.collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| f(i)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    DiskVamanaIndex::open(dir).unwrap()
}

/// The index at `dir` serves exactly `want`: these ids, these vectors.
fn serves(dir: &Path, want: &BTreeMap<u64, Vec<f32>>, what: &str) {
    let idx = DiskVamanaIndex::open(dir)
        .unwrap_or_else(|e| panic!("{what}: the index does not open: {e}"));
    let mut got = idx.live_ids();
    got.sort_unstable();
    assert_eq!(
        got,
        want.keys().copied().collect::<Vec<_>>(),
        "{what}: the ids served"
    );
    for (id, v) in want {
        assert_eq!(
            idx.get(*id).unwrap().as_ref(),
            Some(v),
            "{what}: the vector of {id}"
        );
    }
}

/// Every file under `dir` with its content.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.insert(
                    p.strip_prefix(dir).unwrap().to_path_buf(),
                    std::fs::read(&p).unwrap(),
                );
            }
        }
    }
    out
}

/// Hold the thread named `thread` the first time it reaches `stage` under
/// `prefix`: the staging path is sent on the returned receiver, and the
/// thread waits for a message on the returned sender. `then` runs on the
/// held thread right before it resumes.
fn hold(
    prefix: &Path,
    stage: BuildStage,
    thread: &'static str,
    then: impl Fn() + Send + Sync + 'static,
) -> (
    stages::Registered,
    mpsc::Receiver<PathBuf>,
    mpsc::Sender<()>,
) {
    let (reached_tx, reached_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let reached_tx = Mutex::new(Some(reached_tx));
    let go_rx = Mutex::new(go_rx);
    let hook = stages::on(prefix, move |s, path| {
        if s != stage || std::thread::current().name() != Some(thread) {
            return;
        }
        let Some(tx) = reached_tx.lock().unwrap().take() else {
            return;
        };
        tx.send(path.to_path_buf()).unwrap();
        go_rx
            .lock()
            .unwrap()
            .recv_timeout(WAIT)
            .expect("the test never released the held build");
        then();
    });
    (hook, reached_rx, go_tx)
}

fn with(ids: impl Iterator<Item = u64>, f: fn(u64) -> Vec<f32>) -> BTreeMap<u64, Vec<f32>> {
    ids.map(|i| (i, f(i))).collect()
}

/// A background consolidate holds a freshly prepared staging directory; an
/// inline consolidate runs on the same index meanwhile. Nobody may delete or
/// change the held build's staging, and whatever each of the two then does,
/// a reopen serves every confirmed write.
#[test]
fn an_inline_consolidate_leaves_a_held_builds_staging_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64, wave);
    for i in 100..110 {
        idx.insert(i, &other(i)).unwrap();
    }
    let job = idx.consolidate_begin().unwrap().expect("a delta to fold");
    let (_hook, reached, go) = hold(&dir, BuildStage::StagingPrepared, "held-build", || {});
    let d = dir.clone();
    let build = std::thread::Builder::new()
        .name("held-build".into())
        .spawn(move || job.build(&d))
        .unwrap();
    let held = reached
        .recv_timeout(WAIT)
        .expect("the build never prepared its staging");

    for i in 200..210 {
        idx.insert(i, &other(i)).unwrap();
    }
    let inline = idx.consolidate();
    let intact = held.is_dir() && std::fs::read_dir(&held).unwrap().next().is_none();
    go.send(()).unwrap();
    let built = build.join().unwrap();

    assert!(
        intact,
        "the inline consolidate deleted or wrote into the staging a running build held"
    );
    if let Ok(b) = built {
        let _ = idx.consolidate_finish(b);
    }
    let _ = inline;
    drop(idx);
    let mut want = with(0..64, wave);
    want.extend(with((100..110).chain(200..210), other));
    serves(
        &dir,
        &want,
        "after the inline consolidate and the held build",
    );
}

/// An inline consolidate while a background consolidate of the same index is
/// in flight. If it ran, the background build could rewrite its
/// staging mid-write (a mixed base the index could not reopen). The heavy
/// slot refuses the inline consolidate at its start, before it writes
/// anything; the background job then finishes with every write.
#[test]
fn a_background_build_does_not_rewrite_a_held_inline_staging() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64, wave);
    for i in 100..110 {
        idx.insert(i, &other(i)).unwrap();
    }
    let job = idx.consolidate_begin().unwrap().expect("a delta to fold");
    for i in 200..210 {
        idx.insert(i, &other(i)).unwrap();
    }
    assert_eq!(
        idx.consolidate().err().map(|e| e.kind()),
        Some(std::io::ErrorKind::ResourceBusy),
        "an inline consolidate ran beside a background one"
    );
    let built = job.build(&dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    drop(idx);
    let mut want = with(0..64, wave);
    want.extend(with((100..110).chain(200..210), other));
    serves(&dir, &want, "after the background consolidate");
}

/// DROP then CREATE on the same path while a build of the dropped index is
/// held; the build then resumes and its index tries to finish. The old
/// incarnation must neither change nor publish into the new one.
#[test]
fn a_build_of_a_dropped_index_does_not_touch_the_recreated_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut old = make(&dir, 0..64, wave);
    for i in 100..110 {
        old.insert(i, &wave(i)).unwrap();
    }
    let job = old.consolidate_begin().unwrap().expect("a delta to fold");
    let (_hook, reached, go) = hold(&dir, BuildStage::StagingPrepared, "old-build", || {});
    let d = dir.clone();
    let build = std::thread::Builder::new()
        .name("old-build".into())
        .spawn(move || job.build(&d))
        .unwrap();
    reached
        .recv_timeout(WAIT)
        .expect("the old build never prepared its staging");

    // DROP, then CREATE under the same name: other ids, other vectors.
    std::fs::remove_dir_all(&dir).unwrap();
    drop(make(&dir, 1000..1064, other));
    let recreated = snapshot(&dir);

    go.send(()).unwrap();
    let built = build.join().unwrap();
    if let Ok(b) = built {
        let _ = old.consolidate_finish(b);
    }
    drop(old);
    assert_eq!(
        snapshot(&dir),
        recreated,
        "the old incarnation's build changed the new incarnation's files"
    );
    serves(&dir, &with(1000..1064, other), "the recreated index");
}

/// A build of the dropped index fails while the recreated index has its own
/// build staged at the same place. The failed build's cleanup must leave the
/// new build's staging intact, and the new build must publish its own base.
#[test]
fn a_failed_old_build_cleans_up_only_its_own_staging() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut old = make(&dir, 0..64, wave);
    for i in 100..110 {
        old.insert(i, &wave(i)).unwrap();
    }
    let job = old.consolidate_begin().unwrap().expect("a delta to fold");
    // Held at the start of its build; it resumes after the DROP took its
    // staging with the directory, and fails there.
    let (_hook, reached, go) = hold(&dir, BuildStage::StagingPrepared, "old-build", || {});
    let d = dir.clone();
    let build = std::thread::Builder::new()
        .name("old-build".into())
        .spawn(move || job.build(&d).map(|_| ()))
        .unwrap();
    reached
        .recv_timeout(WAIT)
        .expect("the old build never prepared its staging");

    std::fs::remove_dir_all(&dir).unwrap();
    let mut new = make(&dir, 1000..1064, other);
    for i in 2000..2010 {
        new.insert(i, &other(i)).unwrap();
    }
    let new_job = new.consolidate_begin().unwrap().expect("a delta to fold");
    let new_built = new_job.build(&dir).unwrap();
    let staged = snapshot(&dir);

    go.send(()).unwrap();
    let old_result = build.join().unwrap();
    assert_eq!(
        old_result.as_ref().err().map(std::io::Error::kind),
        Some(std::io::ErrorKind::NotFound),
        "the old build must fail on its vanished staging, not write elsewhere: {old_result:?}"
    );
    assert_eq!(
        snapshot(&dir),
        staged,
        "the old build's writes or cleanup changed the new build's files"
    );
    new.consolidate_finish(new_built).unwrap().expect_clean();
    drop(new);
    drop(old);
    let mut want = with(1000..1064, other);
    want.extend(with(2000..2010, other));
    serves(&dir, &want, "the recreated index after its own consolidate");
}

/// A flush of the dropped index builds its run while the recreated index has
/// flushed its own run under the same sequence number. The old flush must not
/// touch the new index's run - a live layer, holding rows no longer in its WAL.
#[test]
fn a_flush_of_a_dropped_index_does_not_touch_a_live_run_of_the_recreated_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut old = make(&dir, 0..64, wave);
    old.set_auto_flush(false);
    for i in 100..110 {
        old.insert(i, &wave(i)).unwrap();
    }
    let old_flush = old.flush_begin().unwrap().expect("a delta to flush");

    std::fs::remove_dir_all(&dir).unwrap();
    let mut new = make(&dir, 1000..1064, other);
    new.set_auto_flush(false);
    for i in 2000..2010 {
        new.insert(i, &other(i)).unwrap();
    }
    let job = new.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(&dir).unwrap();
    new.flush_finish(built).unwrap().expect_clean();
    drop(new);
    let recreated = snapshot(&dir);

    if let Ok(b) = old_flush.build(&dir) {
        let _ = old.flush_finish(b);
    }
    drop(old);
    assert_eq!(
        snapshot(&dir),
        recreated,
        "the old flush changed the recreated index's files"
    );
    let mut want = with(1000..1064, other);
    want.extend(with(2000..2010, other));
    serves(&dir, &want, "the recreated index with its flushed run");
}

/// A run is never named over an existing directory, even an empty one - which
/// `rename` alone would replace without a word.
#[test]
fn a_run_is_never_published_over_an_existing_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64, wave);
    idx.set_auto_flush(false);
    for i in 100..110 {
        idx.insert(i, &wave(i)).unwrap();
    }
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(&dir).unwrap();
    // A fresh index numbers its first run 0.
    let squatter = dir.join("run-0");
    std::fs::create_dir(&squatter).unwrap();
    let out = idx.flush_finish(built);
    assert_eq!(
        out.as_ref().err().map(std::io::Error::kind),
        Some(std::io::ErrorKind::AlreadyExists),
        "published over an existing directory: {:?}",
        out.as_ref().map(|_| ())
    );
    assert!(
        squatter.is_dir() && std::fs::read_dir(&squatter).unwrap().next().is_none(),
        "the existing directory was replaced"
    );
    drop(idx);
    std::fs::remove_dir(&squatter).unwrap();
    let mut want = with(0..64, wave);
    want.extend(with(100..110, wave));
    serves(&dir, &want, "after a refused run publish and an abort");
}

/// A runs-merge whose staging cannot be created leaves the runs as they are
/// and the merge free to be retried.
#[test]
fn a_failed_merge_begin_leaves_the_merge_retryable() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let parked = tmp.path().join("parked");
    let mut idx = make(&dir, 0..64, wave);
    idx.set_auto_flush(false);
    for batch in 0..2u64 {
        for i in 0..10 {
            let id = 1000 + batch * 100 + i;
            idx.insert(id, &other(id)).unwrap();
        }
        let job = idx.flush_begin().unwrap().expect("a delta to flush");
        let built = job.build(&dir).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
    }
    std::fs::rename(&dir, &parked).unwrap();
    let first = idx.merge_runs_begin();
    std::fs::rename(&parked, &dir).unwrap();
    assert!(
        first.is_err(),
        "a missing directory must fail the staging creation"
    );
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("the failed begin left the merge unavailable");
    let built = job.build(&dir).unwrap();
    idx.merge_runs_finish(built).unwrap().expect_clean();
    drop(idx);
    let mut want = with(0..64, wave);
    want.extend(with((1000..1010).chain(1100..1110), other));
    serves(&dir, &want, "after a failed merge begin and its retry");
}
