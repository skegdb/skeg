// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The payload cache (`payload.idx`) against what happened after its stamp.
//!
//! A cache is written with the value log's snapshot; rows are then deleted,
//! re-inserted, overwritten, and the store is stopped without writing the
//! cache again. On reopen the served payload index (cache allowed, as the
//! warm-up opens it) must answer every filter exactly as the rows now are:
//! the same sets as with no cache and as the model written out here. The
//! offline inspection is the bench: its served path is the server's own.

use std::collections::BTreeMap;
use std::path::Path;

use bytes::Bytes;
use tempfile::TempDir;

use super::ShardSet;
use super::inspect::{Served, inspect_copy};

const DIM: u32 = 4;
const SHARDS: usize = 2;
const FILTERS: [&str; 3] = ["g = 1", "g = 2", "h = 5"];

fn v(id: u64) -> Vec<f32> {
    vec![1.0, id as f32 * 0.1, 0.5, -(id as f32)]
}

/// Ids 1..=12 with `g=1 h=5`, `g=1` or `g=2` by `id % 3`, a payload cache
/// stamped with the log's snapshot, the set left open for what comes after.
async fn stamped(dir: &Path) -> ShardSet {
    let s = ShardSet::open(dir, SHARDS).unwrap();
    s.vindex_create("idx", DIM, 1, 1).await.unwrap();
    for id in 1..=12u64 {
        let p: &'static [u8] = match id % 3 {
            0 => b"g=1 h=5",
            1 => b"g=1",
            _ => b"g=2",
        };
        s.vset("idx", id, v(id), 0, None, Some(Bytes::from_static(p)))
            .await
            .unwrap();
    }
    s.write_snapshot_and_payload_indexes().await;
    for shard in 0..SHARDS {
        assert!(
            dir.join(format!("shard-{shard}/vindex-idx/payload.idx"))
                .is_file(),
            "fixture: a cache on shard {shard}"
        );
    }
    s
}

fn copy(src: &Path) -> TempDir {
    let dst = TempDir::new().unwrap();
    let ok = std::process::Command::new("cp")
        .arg("-R")
        .arg(format!("{}/.", src.display()))
        .arg(dst.path())
        .status()
        .unwrap();
    assert!(ok.success());
    dst
}

fn want(sets: [(&str, &[u64]); 3]) -> BTreeMap<String, Vec<u64>> {
    sets.into_iter()
        .map(|(f, ids)| (f.to_owned(), ids.to_vec()))
        .collect()
}

/// Inspect a copy: the reference, the served sets with the cache allowed and
/// without it, all equal to `expected`; and whether the cache was taken.
async fn check(dir: &Path, expected: &BTreeMap<String, Vec<u64>>) -> Vec<bool> {
    let c = copy(dir);
    let r = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
    for f in FILTERS {
        assert_eq!(
            r.matches[f].ids.as_ref(),
            Some(&expected[f]),
            "reference {f}"
        );
        assert_eq!(
            &r.served[&Served::NoCache].matches[f],
            &expected[f],
            "served without the cache {f}"
        );
        assert_eq!(
            &r.served[&Served::Cache].matches[f],
            &expected[f],
            "served with the cache {f}"
        );
    }
    r.served[&Served::Cache].cache_used.clone()
}

#[tokio::test]
async fn rows_deleted_after_the_stamp_leave_the_cached_sets() {
    let d = TempDir::new().unwrap();
    let s = stamped(d.path()).await;
    for id in [1, 3, 5] {
        assert!(s.vdel("idx", id, 0).await.unwrap());
    }
    s.shutdown().await.unwrap();
    let used = check(
        d.path(),
        &want([
            ("g = 1", &[4, 6, 7, 9, 10, 12]),
            ("g = 2", &[2, 8, 11]),
            ("h = 5", &[6, 9, 12]),
        ]),
    )
    .await;
    assert!(
        used.iter().all(|&u| u),
        "the cache was not taken: this is not the fast path"
    );
}

#[tokio::test]
async fn a_row_deleted_and_inserted_again_answers_with_its_new_fields() {
    let d = TempDir::new().unwrap();
    let s = stamped(d.path()).await;
    assert!(s.vdel("idx", 4, 0).await.unwrap());
    s.vset("idx", 4, v(40), 0, None, Some(Bytes::from_static(b"g=2")))
        .await
        .unwrap();
    s.shutdown().await.unwrap();
    let used = check(
        d.path(),
        &want([
            ("g = 1", &[1, 3, 6, 7, 9, 10, 12]),
            ("g = 2", &[2, 4, 5, 8, 11]),
            ("h = 5", &[3, 6, 9, 12]),
        ]),
    )
    .await;
    assert!(
        used.iter().all(|&u| u),
        "the cache was not taken: this is not the fast path"
    );
}

#[tokio::test]
async fn an_overwrite_that_changes_or_drops_a_field_answers_with_the_new_one() {
    let d = TempDir::new().unwrap();
    let s = stamped(d.path()).await;
    // 3 loses `g`; 6 moves from `g=1 h=5` to `g=2`.
    s.vset("idx", 3, v(30), 0, None, Some(Bytes::from_static(b"h=5")))
        .await
        .unwrap();
    s.vset("idx", 6, v(60), 0, None, Some(Bytes::from_static(b"g=2")))
        .await
        .unwrap();
    s.shutdown().await.unwrap();
    let used = check(
        d.path(),
        &want([
            ("g = 1", &[1, 4, 7, 9, 10, 12]),
            ("g = 2", &[2, 5, 6, 8, 11]),
            ("h = 5", &[3, 9, 12]),
        ]),
    )
    .await;
    assert!(
        used.iter().all(|&u| u),
        "the cache was not taken: this is not the fast path"
    );
}

#[tokio::test]
async fn deletes_followed_by_a_flush_or_a_consolidate_before_the_reopen() {
    let expected = want([
        ("g = 1", &[3, 4, 6, 7, 9, 10, 12]),
        ("g = 2", &[5, 8, 11]),
        ("h = 5", &[3, 6, 9, 12]),
    ]);
    for fold in [false, true] {
        let d = TempDir::new().unwrap();
        let s = stamped(d.path()).await;
        for id in [1, 2] {
            assert!(s.vdel("idx", id, 0).await.unwrap());
        }
        if fold {
            s.vindex_consolidate("idx").await.unwrap();
        } else {
            s.vindex_flush_scoped("idx").await.unwrap();
        }
        s.shutdown().await.unwrap();
        // Whether the cache is still the stamped one after the maintenance is
        // the maintenance's business; what it answers is not.
        check(d.path(), &expected).await;
    }
}

#[tokio::test]
async fn deletes_with_the_cache_absent_or_refused_are_rebuilt_from_the_log() {
    let expected = want([
        ("g = 1", &[3, 4, 6, 7, 9, 10, 12]),
        ("g = 2", &[5, 8, 11]),
        ("h = 5", &[3, 6, 9, 12]),
    ]);
    for refused in [false, true] {
        let d = TempDir::new().unwrap();
        let s = stamped(d.path()).await;
        for id in [1, 2] {
            assert!(s.vdel("idx", id, 0).await.unwrap());
        }
        s.shutdown().await.unwrap();
        for shard in 0..SHARDS {
            let p = d
                .path()
                .join(format!("shard-{shard}/vindex-idx/payload.idx"));
            if refused {
                let len = std::fs::metadata(&p).unwrap().len() as usize;
                std::fs::write(&p, vec![0x5Au8; len]).unwrap();
            } else {
                std::fs::remove_file(&p).unwrap();
            }
        }
        let used = check(d.path(), &expected).await;
        assert!(
            used.iter().all(|&u| !u),
            "a cache that is not there, or not valid, was taken"
        );
    }
}

#[tokio::test]
async fn a_cache_from_an_older_stamp_is_refused_not_trusted() {
    // The cache of the first stamp put back after a second one: the log's
    // tail no longer covers what changed between the two, so the file cannot
    // be brought up to date and has to be refused.
    let d = TempDir::new().unwrap();
    let s = stamped(d.path()).await;
    let old: Vec<Vec<u8>> = (0..SHARDS)
        .map(|i| std::fs::read(d.path().join(format!("shard-{i}/vindex-idx/payload.idx"))).unwrap())
        .collect();
    assert!(s.vdel("idx", 1, 0).await.unwrap());
    s.vset("idx", 3, v(30), 0, None, Some(Bytes::from_static(b"h=5")))
        .await
        .unwrap();
    s.write_snapshot_and_payload_indexes().await;
    s.shutdown().await.unwrap();
    for (i, bytes) in old.iter().enumerate() {
        std::fs::write(
            d.path().join(format!("shard-{i}/vindex-idx/payload.idx")),
            bytes,
        )
        .unwrap();
    }
    let used = check(
        d.path(),
        &want([
            ("g = 1", &[4, 6, 7, 9, 10, 12]),
            ("g = 2", &[2, 5, 8, 11]),
            ("h = 5", &[3, 6, 9, 12]),
        ]),
    )
    .await;
    assert!(
        used.iter().all(|&u| !u),
        "a cache older than the log's snapshot was taken"
    );
}

/// One shard with a base large enough for the ladder to choose a
/// delete-patch (base >= 4096, dead >= 1/16, dead <= 1/4), its deletes
/// tombstones, and its index opened as recovery opens it.
async fn ready_for_a_patch(dir: &Path) -> (super::VectorEntry, std::path::PathBuf) {
    // Idle maintenance would reclaim the tombstones this fixture leaves when
    // building it takes longer than the default interval, as on a slow
    // runner. Once per process: in a process whose shards already started,
    // the interval stays as installed.
    let _ = super::install_idle_maint_interval(std::time::Duration::from_secs(3600));
    let s = ShardSet::open(dir, 1).unwrap();
    s.vindex_create("idx", DIM, 1, 1).await.unwrap();
    for id in 0..6_000u64 {
        let p: &'static [u8] = if id % 2 == 0 { b"g=1" } else { b"g=2" };
        s.vset("idx", id, row(id), 0, None, Some(Bytes::from_static(p)))
            .await
            .unwrap();
    }
    s.vindex_consolidate("idx").await.unwrap();
    s.write_snapshot_and_payload_indexes().await;
    for id in (0..6_000u64).step_by(10) {
        assert!(s.vdel("idx", id, 0).await.unwrap());
    }
    s.shutdown().await.unwrap();
    let shard = dir.join("shard-0");
    let entry = super::read_registry(&shard)
        .unwrap()
        .into_iter()
        .find(|e| e.name == "idx")
        .unwrap();
    let tier = entry
        .kind
        .and_then(skeg_vector::QuantKind::from_wire)
        .unwrap();
    let vdir = shard.join("vindex-idx");
    let idx = skeg_vector::DiskVamanaIndex::open_with_tier_full(&vdir, tier, false, false).unwrap();
    assert_eq!(
        idx.tombstone_count(),
        600,
        "fixture: the deletes are tombstones"
    );
    let arc = std::sync::Arc::new(super::index_lock::IndexLock::new(
        "idx",
        super::Vindex::recovered(
            "idx",
            super::VectorBackend::Disk(Box::new(idx)),
            entry.kind.unwrap(),
            entry.generation,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        ),
    ));
    (arc, vdir)
}

#[tokio::test]
async fn deletes_whose_tombstones_a_delete_patch_reclaimed_leave_the_cached_sets() {
    // The case the withdrawal is built for: after a delete-patch the
    // tombstones are gone, so nothing records the deletes but their absence
    // from the live rows. One shard with a base large enough for the ladder
    // to choose a delete-patch (base >= 4096, dead >= 1/16, dead <= 1/4).
    let d = TempDir::new().unwrap();
    let (arc, vdir) = ready_for_a_patch(d.path()).await;
    {
        // Admitted as the ladder is when the fold budget is free, whatever
        // else in this process is folding.
        let rung = super::maintenance_tick_waiting(&arc, &vdir, 0, true, 4096).await;
        assert_eq!(
            rung,
            Some(super::Rung::DeletePatch),
            "fixture: the ladder chose a delete-patch"
        );
        assert_eq!(
            arc.read().backend.tombstone_count(),
            0,
            "the delete-patch reclaimed the tombstones"
        );
    }
    drop(arc);

    let tagged = |g: u64| -> Vec<u64> {
        (0..6_000u64)
            .filter(|id| id % 10 != 0 && id % 2 == g)
            .collect()
    };
    let expected: BTreeMap<String, Vec<u64>> = [
        ("g = 1", tagged(0)),
        ("g = 2", tagged(1)),
        ("h = 5", vec![]),
    ]
    .into_iter()
    .map(|(f, v)| (f.to_owned(), v))
    .collect();
    let c = copy(d.path());
    let r = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
    for f in FILTERS {
        assert_eq!(
            r.matches[f].ids.as_ref(),
            Some(&expected[f]),
            "reference {f}"
        );
        assert_eq!(
            &r.served[&Served::Cache].matches[f],
            &expected[f],
            "served with the cache {f}"
        );
        assert_eq!(
            &r.served[&Served::NoCache].matches[f],
            &expected[f],
            "served without the cache {f}"
        );
    }
    assert!(
        r.served[&Served::Cache].cache_used.iter().all(|&u| u),
        "the stamped cache was not taken"
    );
}

// ── What a stale cache would do to the plan and the results ─────────────────

const ROWS: u64 = 60_000;

fn row(id: u64) -> Vec<f32> {
    let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    (0..DIM)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// One shard of 60,000 rows, so that a consolidate builds its router, tagged
/// `t=1` where `tagged`; folded, the cache stamped, the set left open.
async fn routed(dir: &Path, tagged: impl Fn(u64) -> bool) -> ShardSet {
    let s = ShardSet::open(dir, 1).unwrap();
    s.vindex_create("idx", DIM, 1, 1).await.unwrap();
    for id in 0..ROWS {
        let p: &'static [u8] = if tagged(id) { b"t=1" } else { b"t=0" };
        s.vset("idx", id, row(id), 0, None, Some(Bytes::from_static(p)))
            .await
            .unwrap();
    }
    s.vindex_consolidate("idx").await.unwrap();
    s.write_snapshot_and_payload_indexes().await;
    s
}

/// Per query: the ids answered, the plan, the matches counted.
async fn served_answers(dir: &Path) -> Vec<(Vec<u64>, String, u64)> {
    let s = ShardSet::open(dir, 1).unwrap();
    let mut out = Vec::new();
    for q in 0..20u64 {
        let (hits, ex) = s
            .vsearch_explained(
                "idx",
                row(1_000_000 + q),
                10,
                0,
                0,
                false,
                Some(crate::payload::parse_filter("t = 1").unwrap()),
                0,
                true,
            )
            .await
            .unwrap();
        let st = &ex.shards[0].1;
        let plan = st
            .engine
            .as_ref()
            .map(|e| format!("{:?}", e.plan))
            .unwrap_or_default();
        out.push((
            hits.into_iter().map(|h| h.0).collect(),
            plan,
            st.filter.as_ref().unwrap().matched,
        ));
    }
    s.shutdown().await.unwrap();
    out
}

/// Served with the stamped cache, then with no cache (rebuilt from the log):
/// the same matches, plan and results, and the matches the rows now hold.
async fn cache_and_no_cache_agree(dir: &Path, live_tagged: u64, plan: &str) {
    let with = served_answers(dir).await;
    std::fs::remove_file(dir.join("shard-0/vindex-idx/payload.idx")).unwrap();
    let without = served_answers(dir).await;
    for (q, (w, n)) in with.iter().zip(&without).enumerate() {
        assert_eq!(w.2, live_tagged, "query {q}: matches with the cache");
        assert_eq!(n.2, live_tagged, "query {q}: matches without the cache");
        assert_eq!(w.1, plan, "query {q}: plan with the cache");
        assert_eq!(n.1, plan, "query {q}: plan without the cache");
        assert_eq!(w.0, n.0, "query {q}: results with and without the cache");
    }
}

#[tokio::test]
async fn deleted_rows_do_not_push_a_filter_over_the_plan_threshold() {
    // 12,500 tagged, 300 deleted after the stamp: 12,200 live, under the
    // exact-scan ceiling (12,288); the stale ones would have made it 12,500.
    let d = TempDir::new().unwrap();
    let s = routed(d.path(), |id| id < 12_500).await;
    for id in 0..300 {
        assert!(s.vdel("idx", id, 0).await.unwrap());
    }
    s.shutdown().await.unwrap();
    cache_and_no_cache_agree(d.path(), 12_200, "ExactScan").await;
}

/// With deletes pending the engine scans the whole match set exactly, cache
/// or no cache, so no shortlist is involved. After a fold has reclaimed them
/// the plan routes: a deleted id the cache kept would sit outside the base
/// and change the plan, or take a place in the 4,096-row shortlist.
#[tokio::test]
async fn deleted_rows_folded_away_do_not_change_a_routed_plan() {
    let d = TempDir::new().unwrap();
    let s = routed(d.path(), |id| id < 30_000).await;
    for id in (0..30_000).step_by(3) {
        assert!(s.vdel("idx", id, 0).await.unwrap());
    }
    s.vindex_consolidate("idx").await.unwrap();
    s.shutdown().await.unwrap();
    cache_and_no_cache_agree(d.path(), 20_000, "IvfRoute").await;
}

/// What a cache and no cache answer on the two routing fixtures, printed
/// rather than asserted: matches, plans and results side by side. Run with
/// the withdrawal of deleted rows switched off, it shows what the stale ids
/// changed beyond the counts.
#[tokio::test]
#[ignore = "diagnostic: prints, asserts nothing"]
async fn stale_cache_effect_probe() {
    for (what, fold) in [
        ("12,200 live of 12,500, deletes pending", false),
        ("20,000 live of 30,000, folded", true),
    ] {
        let d = TempDir::new().unwrap();
        let (tagged, step, upto) = if fold {
            (30_000, 3, 30_000)
        } else {
            (12_500, 1, 300)
        };
        let s = routed(d.path(), |id| id < tagged).await;
        for id in (0..upto).step_by(step) {
            assert!(s.vdel("idx", id, 0).await.unwrap());
        }
        if fold {
            s.vindex_consolidate("idx").await.unwrap();
        }
        s.shutdown().await.unwrap();
        let with = served_answers(d.path()).await;
        std::fs::remove_file(d.path().join("shard-0/vindex-idx/payload.idx")).unwrap();
        let without = served_answers(d.path()).await;
        let plans: BTreeMap<(String, String), usize> =
            with.iter()
                .zip(&without)
                .fold(BTreeMap::new(), |mut m, (w, n)| {
                    *m.entry((w.1.clone(), n.1.clone())).or_default() += 1;
                    m
                });
        let differing = with
            .iter()
            .zip(&without)
            .filter(|(w, n)| w.0 != n.0)
            .count();
        let lost: usize = with
            .iter()
            .zip(&without)
            .map(|(w, n)| n.0.iter().filter(|id| !w.0.contains(id)).count())
            .sum();
        println!(
            "{what}: matches with {} without {}; plans (with, without) {plans:?}; queries with other results {differing}/20; results lost {lost}",
            with[0].2, without[0].2
        );
    }
}

const BUDGET_CHILD: &str = "SKEG_TEST_FOLD_BUDGET_CASE";

/// What an occupied fold budget does to the ladder, alone in a child since
/// it holds the process's whole budget: the tick that does not wait chooses
/// no rung and leaves every tombstone; the tick that waits is held back for
/// as long as the budget is, then chooses and runs the delete-patch.
#[test]
fn an_occupied_fold_budget_holds_the_patch_until_it_is_free() {
    if std::env::var_os(BUDGET_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["shard::payload_cache_tests::an_occupied_fold_budget_holds_the_patch_until_it_is_free", "--exact", "--nocapture", "--test-threads=1"])
            .env(BUDGET_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        println!("{stdout}");
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("FOLD-BUDGET-CASE held back, then patched"),
            "{stdout}"
        );
        return;
    }
    use std::future::Future;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = TempDir::new().unwrap();
    let (arc, vdir) = rt.block_on(ready_for_a_patch(d.path()));
    rt.block_on(async {
        let budget = super::fold_budget_for_tests();
        let whole = super::fold_budget_size_for_tests();
        // The fixture's own shard set is shut down: none of its jobs may
        // still hold a permit, or the one it returns later admits the tick.
        let before = budget.available_permits();
        println!("FOLD-BUDGET-PERMITS before={before} whole={whole}");
        assert_eq!(before, whole, "a job of the fixture's shard set holds the fold budget past its shutdown");
        let held = budget.acquire_many(u32::try_from(whole).unwrap()).await.unwrap();
        assert_eq!(budget.available_permits(), 0, "the whole budget held");
        assert_eq!(super::maintenance_tick_at(&arc, &vdir, 0, true, 4096).await, None, "a busy budget chose a rung");
        assert_eq!(arc.read().backend.tombstone_count(), 600, "a busy budget reclaimed tombstones");
        let mut waiting = Box::pin(super::maintenance_tick_waiting(&arc, &vdir, 0, true, 4096));
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        for round in 0..100 {
            if let std::task::Poll::Ready(rung) = waiting.as_mut().poll(&mut cx) {
                panic!(
                    "the waiting tick ran on a held budget: round {round}, {rung:?}, {} permits free of {before} held, {} tombstones",
                    budget.available_permits(),
                    arc.read().backend.tombstone_count()
                );
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(arc.read().backend.tombstone_count(), 600, "the waiting tick reclaimed while held back");
        drop(held);
        assert_eq!(waiting.await, Some(super::Rung::DeletePatch), "the freed budget did not admit the patch");
        assert_eq!(arc.read().backend.tombstone_count(), 0, "the patch did not reclaim the tombstones");
    });
    println!("FOLD-BUDGET-CASE held back, then patched");
}
