// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A fold builds its graph on the threads the searches and writes leave it
//! (`fold_pace`): the whole pool with no search, what searches leave split
//! between the folds that may run at once, never under the serving cap,
//! which is all a fold gets while writes are not quiet. The machine and its search CPU are held for the
//! test's store, so the sizes are the same on any machine; the writes are
//! the caller's own.
use super::fold_pace::held;
use super::*;
use skeg_vector::failpoint::{BuildStage, stages};
use skeg_vector::fold_load::threads;

const SEC: u64 = 1_000_000_000;

/// The machine every case runs on: more cores than a CI runner has, so a
/// pool the rule sizes is never one rayon's global pool already is.
const CORES: usize = 16;
const SERVING: Option<usize> = Some(4);
const FOLDS: usize = 2;

fn load(peak_nanos: u64) -> held::Load {
    held::Load {
        cores: CORES,
        serving: SERVING,
        folds: FOLDS,
        peak_nanos,
        limit: None,
    }
}

/// The threads each shard's graph build ran on, one consolidate of a
/// two-shard store whose window's busiest second held `peak` of search CPU.
async fn built_on(peak: u64) -> Vec<usize> {
    built_under(load(peak)).await
}

/// [`built_on`] on the machine `load` holds.
async fn built_under(load: held::Load) -> Vec<usize> {
    let dir = tempfile::TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create("bulk", 4, 1, 1).await.unwrap();
    for id in 0..400u64 {
        let x = id as f32;
        s.vset(
            "bulk",
            id,
            vec![1.0, x * 1e-3, (x * 7.0).sin(), (x * 3.0).cos()],
            0,
            None,
            None,
        )
        .await
        .unwrap();
    }
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let hook = {
        let seen = Arc::clone(&seen);
        stages::on(dir.path(), move |stage, _| {
            if stage == BuildStage::GraphBuilding {
                seen.lock().unwrap().push(rayon::current_num_threads());
            }
        })
    };
    let held = held::hold(dir.path(), load);
    s.vindex_consolidate("bulk").await.unwrap();
    drop((hook, held));
    s.shutdown().await.unwrap();
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "one graph build per shard: {seen:?}");
    seen
}

/// The pool the table gives a fold on the held machine; no cap is rayon's
/// global pool.
fn expected(peak: u64, writes_quiet: bool) -> usize {
    threads(CORES, peak, writes_quiet, SERVING, FOLDS).unwrap_or_else(rayon::current_num_threads)
}

#[tokio::test(flavor = "multi_thread")]
async fn an_explicit_consolidate_takes_what_the_searches_leave() {
    let loads = [SEC, 5 * SEC, u64::MAX];
    let sizes: Vec<usize> = loads.iter().map(|&p| expected(p, true)).collect();
    assert!(
        sizes.windows(2).all(|w| w[0] > w[1]),
        "the loads give one size each, falling: {sizes:?}"
    );
    for (&peak, &want) in loads.iter().zip(&sizes) {
        assert_eq!(built_on(peak).await, vec![want; 2], "peak {peak}");
    }
    assert_eq!(
        built_on(0).await,
        vec![rayon::current_num_threads(); 2],
        "no search: no cap, the global pool"
    );
}

/// An operator's `consolidate_threads` caps an explicit consolidate, which
/// the searches alone would size past it.
#[tokio::test(flavor = "multi_thread")]
async fn an_explicit_consolidate_keeps_to_the_operator_s_count() {
    let limit = 2;
    assert!(
        expected(SEC, true) > limit,
        "the searches alone size past it"
    );
    let held = held::Load {
        limit: Some(limit),
        ..load(SEC)
    };
    assert_eq!(built_under(held).await, vec![limit; 2]);
    let idle = held::Load {
        limit: Some(limit),
        ..load(0)
    };
    assert_eq!(
        built_under(idle).await,
        vec![limit; 2],
        "no search: still the count"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_walk_counts_its_cpu() {
    let dir = tempfile::TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create("q", 4, 1, 1).await.unwrap();
    s.vset("q", 1, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
        .await
        .unwrap();
    let before = super::fold_pace::search_cpu_spent();
    s.vsearch("q", vec![1.0, 0.0, 0.0, 0.0], 1, 16, 0, false, None)
        .await
        .unwrap();
    assert!(super::fold_pace::search_cpu_spent() > before);
    s.shutdown().await.unwrap();
}

/// The threads of the graph build of one maintenance fold, with a core of
/// search CPU in the window and the writes `idle` says.
async fn maintenance_fold_on(idle: bool) -> Vec<usize> {
    let dir = tempfile::TempDir::new().unwrap();
    let vdir = dir.path().join("vindex-m");
    let mut idx = skeg_vector::DiskVamanaIndex::create_empty_with_tier(
        &vdir,
        64,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    idx.set_auto_flush(false);
    for id in 0..(FLUSH_ROWS as u64 + 100) {
        let x = id as f32;
        let v: Vec<f32> = (0..64).map(|d| (x * 0.37 + d as f32).sin()).collect();
        idx.insert(id, &v).unwrap();
    }
    let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
        "m",
        Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
    ));
    let waiting = super::maintenance::maintenance_tick_waiting;
    assert_eq!(
        waiting(&arc, &vdir, 0, idle, FLUSH_ROWS).await,
        Some(Rung::Flush)
    );
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let hook = {
        let seen = Arc::clone(&seen);
        stages::on(&vdir, move |stage, _| {
            if stage == BuildStage::GraphBuilding {
                seen.lock().unwrap().push(rayon::current_num_threads());
            }
        })
    };
    let held = held::hold(&vdir, load(SEC));
    assert_eq!(
        waiting(&arc, &vdir, 0, idle, FLUSH_ROWS).await,
        Some(Rung::Consolidate)
    );
    drop((hook, held));
    seen.lock().unwrap().clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_maintenance_fold_takes_its_writes_into_its_load() {
    assert_eq!(maintenance_fold_on(true).await, vec![expected(SEC, true)]);
    assert_eq!(
        maintenance_fold_on(false).await,
        vec![expected(SEC, false)],
        "writes not quiet keep the fold to the serving cap"
    );
}

/// The lower of the operator's count and an even share of the maximum.
#[test]
fn a_folds_limit_is_its_share_of_the_maximum_or_the_lower_count() {
    use super::fold_pace::limit;
    assert_eq!(limit(None, None, 2), None);
    assert_eq!(limit(Some(3), None, 2), Some(3));
    assert_eq!(limit(None, Some(8), 2), Some(4));
    assert_eq!(limit(Some(3), Some(8), 2), Some(3));
    assert_eq!(limit(Some(6), Some(8), 2), Some(4));
    assert_eq!(limit(None, Some(1), 2), Some(1), "never zero");
}
