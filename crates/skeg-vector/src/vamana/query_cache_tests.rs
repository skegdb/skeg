// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The row caches against one budget, on a real index: a refused credit
//! changes nothing a query returns, a row keeps its credit while a reader
//! holds it, and every byte comes back when the segments go.

use super::{DiskVamanaIndex, QuantKind, new_row_cache, row_cache_admission};
use crate::query_cache::QueryCacheGovernor;
use std::sync::Arc;

const DIM: usize = 32;
const ROWS: u64 = 600;
const TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };

fn vector(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// A consolidated base and one run, each segment's cache drawing from
/// `governor`, or none at all.
fn index(dir: &std::path::Path, governor: Option<&Arc<QueryCacheGovernor>>) -> DiskVamanaIndex {
    let mut index = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 64, TIER).unwrap();
    index.set_auto_flush(false);
    for id in 0..ROWS {
        index.insert(id, &vector(id)).unwrap();
    }
    index.consolidate().unwrap().expect_clean();
    for id in ROWS..ROWS + 200 {
        index.insert(id, &vector(id)).unwrap();
    }
    index.flush().unwrap();
    assert_eq!(index.runs.len(), 1);
    set_caches(&mut index, governor);
    index
}

fn set_caches(index: &mut DiskVamanaIndex, governor: Option<&Arc<QueryCacheGovernor>>) {
    let dim = index.dim;
    for seg in std::iter::once(&mut index.base).chain(index.runs.iter_mut()) {
        seg.row_cache = governor.and_then(|g| new_row_cache(dim, seg.ids.len(), g));
    }
}

fn answers(index: &DiskVamanaIndex) -> Vec<Vec<(u64, f32)>> {
    // Each query twice: the second meets whatever the first cached.
    (0..40u64)
        .map(|q| vector(1_000_000 + q % 20))
        .map(|q| index.search(&q, 10).unwrap())
        .collect()
}

/// A budget of eight rows per segment: the tables fit, the rows soon do not.
/// The answers are those of no cache at all and of a budget that never
/// refuses; the refusals are counted, and nothing is held past the budget.
#[test]
fn a_full_budget_skips_caching_and_changes_no_answer() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = index(tmp.path(), None);
    let uncached = answers(&idx);

    let roomy = QueryCacheGovernor::new(u64::MAX);
    set_caches(&mut idx, Some(&roomy));
    assert_eq!(
        answers(&idx),
        uncached,
        "an unlimited cache changed an answer"
    );
    let roomy_used = roomy.stats().used;

    let limit = 8 * row_cache_admission::per_row(DIM) as u64;
    let full = QueryCacheGovernor::new(limit);
    set_caches(&mut idx, Some(&full));
    assert!(idx.base.row_cache.is_some() && idx.runs[0].row_cache.is_some());
    assert_eq!(answers(&idx), uncached, "a full cache changed an answer");
    let stats = full.stats();
    assert!(stats.skipped_rows > 0, "the budget never filled: {stats:?}");
    assert!(stats.used <= limit, "{stats:?}");
    assert!(
        roomy_used > limit,
        "the unlimited run cached too little to compare: {roomy_used}"
    );
}

/// A row replaced in its slot while a reader holds it keeps its credit until
/// that reader drops it; the slot's new row is charged beside it.
#[test]
fn an_overwritten_row_keeps_its_credit_until_its_last_reader() {
    let tmp = tempfile::TempDir::new().unwrap();
    // Sixty-four rows' worth: fewer slots than the base has rows.
    let governor = QueryCacheGovernor::new(64 * row_cache_admission::per_row(DIM) as u64);
    let idx = index(tmp.path(), Some(&governor));
    let row = row_cache_admission::row_bytes(DIM) as u64;
    let tables = governor.stats().used;
    let slots = idx
        .base
        .row_cache
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .slots
        .len() as u32;
    // A base smaller than its table would never collide.
    assert!(u64::from(slots) < ROWS);

    let held = idx.read_vector(&idx.base, 0).unwrap();
    assert_eq!(governor.stats().used, tables + row);
    let _other = idx.read_vector(&idx.base, slots).unwrap();
    assert_eq!(governor.stats().overwrites, 1);
    assert_eq!(
        governor.stats().used,
        tables + 2 * row,
        "the overwritten row lost its credit while read"
    );
    drop(held);
    assert_eq!(governor.stats().used, tables + row);
}

/// A base swap while a reader on another thread holds a row of the old base:
/// the old segments' tables and the rows nobody holds come back at the swap,
/// the held row when its reader lets go, and nothing stays once the index is
/// dropped.
#[test]
fn a_base_swap_returns_the_old_segments_after_their_last_reader() {
    let tmp = tempfile::TempDir::new().unwrap();
    let governor = QueryCacheGovernor::new(u64::MAX);
    let mut idx = index(tmp.path(), Some(&governor));
    let _ = answers(&idx);
    let row = row_cache_admission::row_bytes(DIM) as u64;
    let held = idx.read_vector(&idx.base, 1).unwrap();
    let expected = held.to_vec();
    let (go, wait) = std::sync::mpsc::sync_channel::<()>(0);
    let (done, finished) = std::sync::mpsc::sync_channel::<()>(0);
    let reader = std::thread::spawn(move || {
        wait.recv().unwrap();
        assert_eq!(**held, expected, "the row changed under its reader");
        drop(held);
        done.send(()).unwrap();
    });
    // The new base's cache draws from the process budget, not this one.
    idx.consolidate().unwrap().expect_clean();
    assert_eq!(
        governor.stats().used,
        row,
        "only the held row is still charged"
    );
    go.send(()).unwrap();
    finished.recv().unwrap();
    reader.join().unwrap();
    assert_eq!(governor.stats().used, 0);

    set_caches(&mut idx, Some(&governor));
    let _ = answers(&idx);
    assert!(governor.stats().used > 0);
    drop(idx);
    assert_eq!(
        governor.stats().used,
        0,
        "a dropped index left credit behind"
    );
}

/// An index with a cache size of its own keeps to it through everything that
/// installs a segment, gives it all back when it goes to none, and changes no
/// answer.
#[test]
fn an_index_keeps_to_its_own_cache_size() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = index(tmp.path(), None);
    let whole = QueryCacheGovernor::new(u64::MAX);
    // Too small for the rows below, so that it fills.
    let part = QueryCacheGovernor::part_of(&whole, 24 << 10);
    idx.cache_mib = Some(1);
    idx.cache_budget = Arc::clone(&part);
    let all_in_part = |idx: &DiskVamanaIndex, after: &str| {
        for seg in std::iter::once(&idx.base).chain(&idx.runs) {
            if let Some(cache) = &seg.row_cache {
                let cache = cache.lock().unwrap();
                assert!(Arc::ptr_eq(&cache.governor, &part), "{after}");
            }
        }
        let held = part.stats();
        assert!(held.used <= held.limit, "{after}: {held:?}");
        assert_eq!(held.used, whole.stats().used, "{after}");
    };
    idx.consolidate().unwrap().expect_clean();
    all_in_part(&idx, "consolidate");
    assert!(idx.base.row_cache.is_some());
    let cached = answers(&idx);
    assert_eq!(answers(&idx), cached);
    for turn in 0..3u64 {
        for id in 0..150 {
            let id = 2000 + turn * 150 + id;
            idx.insert(id, &vector(id)).unwrap();
        }
        // Once here and otherwise off this thread, as the server does.
        if turn == 0 {
            idx.flush().unwrap();
        } else {
            let job = idx.flush_begin().unwrap().expect("rows to flush");
            idx.flush_finish(job.build(tmp.path()).unwrap())
                .unwrap()
                .expect_clean();
        }
        answers(&idx);
        all_in_part(&idx, "flush");
    }
    assert_eq!(idx.runs.len(), 3);
    let job = idx.merge_runs_begin().unwrap().expect("three runs merge");
    idx.merge_runs_finish(job.build(tmp.path()).unwrap())
        .unwrap()
        .expect_clean();
    answers(&idx);
    all_in_part(&idx, "merge");
    assert!(part.stats().used > 0 && part.stats().skipped_rows > 0);
    let cached = answers(&idx);
    let mut none = idx.contract();
    none.cache_mib = Some(0);
    idx.apply_contract(&none).unwrap();
    assert_eq!((part.stats().used, whole.stats().used), (0, 0));
    assert!(idx.base.row_cache.is_none() && idx.runs.iter().all(|r| r.row_cache.is_none()));
    assert_eq!(answers(&idx), cached, "the cache changed an answer");
    idx.consolidate().unwrap().expect_clean();
    assert!(idx.base.row_cache.is_none(), "none stays none");
    assert_eq!(idx.contract().cache_mib, Some(0));
}

/// The part one shard gets, and that a reopened index takes its size again.
#[test]
fn an_index_size_is_divided_among_the_shards_and_survives_a_reopen() {
    let g = QueryCacheGovernor::new(1 << 30);
    assert_eq!(
        QueryCacheGovernor::index_part(&g, 16).stats().limit,
        16 << 20
    );
    g.set_shards(8);
    assert_eq!(
        QueryCacheGovernor::index_part(&g, 16).stats().limit,
        2 << 20
    );
    let tmp = tempfile::TempDir::new().unwrap();
    let idx = index(tmp.path(), None);
    let mut contract = idx.contract();
    drop(idx);
    contract.cache_mib = Some(0);
    let open = |c: &_| {
        DiskVamanaIndex::open_with_contract(tmp.path(), c, Default::default(), false).unwrap()
    };
    assert!(open(&contract).base.row_cache.is_none());
    contract.cache_mib = None;
    assert!(open(&contract).base.row_cache.is_some());
}

/// A base or a merged run takes the place of segments whose rows filled the
/// budget: their bytes pay for its cache, whether the budget is the index's
/// own or the one it shares.
#[test]
fn a_segment_that_replaces_a_full_cache_has_one_too() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = index(tmp.path(), None);
    let limit = 24 * row_cache_admission::per_row(DIM) as u64;
    let part = QueryCacheGovernor::part_of(&QueryCacheGovernor::new(u64::MAX), limit);
    idx.cache_mib = Some(1);
    idx.cache_budget = Arc::clone(&part);
    idx.consolidate().unwrap().expect_clean();
    for turn in 0..3 {
        answers(&idx);
        assert!(part.stats().skipped_rows > turn, "the budget never filled");
        idx.insert(5000 + turn, &vector(5000 + turn)).unwrap();
        idx.consolidate().unwrap().expect_clean();
        assert!(idx.base.row_cache.is_some(), "consolidate {turn}");
    }

    for id in 6000..6200 {
        idx.insert(id, &vector(id)).unwrap();
    }
    idx.flush().unwrap();
    idx.cache_mib = None;
    let mut run = idx.runs.pop().unwrap();
    // Opened while the shared budget was full.
    run.row_cache = None;
    idx.take_into_cache(&mut run);
    assert!(run.row_cache.is_some(), "the shared budget has room again");
}
