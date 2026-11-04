// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Allocation probes run on one thread; no RSS or timing claims.
//! Admission arithmetic is also checked by the independent Kani harness.

use super::{CachedRow, RowSlotCache};
use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak, total_bytes};
use crate::query_cache::QueryCacheGovernor;
use std::sync::Arc;

/// A governor that never refuses: these probes measure the cache, not the
/// budget. Made before a test's first measurement.
fn unlimited() -> Arc<QueryCacheGovernor> {
    QueryCacheGovernor::new(u64::MAX)
}

/// A row as a cache shares it, charged to nothing.
fn cached(v: Vec<f32>) -> Arc<CachedRow> {
    Arc::new(CachedRow { v, credit: None })
}

const DIM: usize = 1024;
const ROW_BYTES: isize = 4096;

#[test]
fn the_process_budget_reaches_each_opened_segment() {
    const CHILD: &str = "SKEG_TEST_ROW_CACHE_PROCESS_BYTES";
    if let Ok(budget) = std::env::var(CHILD) {
        let budget: u64 = budget.parse().unwrap();
        if budget != crate::DEFAULT_QUERY_CACHE_BYTES {
            crate::install_query_cache_budget(budget).unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        let tier = super::QuantKind::TurboQuant { bits: 2 };
        let mut index =
            super::DiskVamanaIndex::create_empty_with_tier(dir.path(), 16, 64, tier).unwrap();
        index.set_auto_flush(false);
        for id in 0..2 {
            index.insert(id, &[1.; 16]).unwrap();
            let job = index.flush_begin().unwrap().unwrap();
            index
                .flush_finish(job.build(dir.path()).unwrap())
                .unwrap()
                .expect_clean();
        }
        drop(index);
        let index = super::DiskVamanaIndex::open_with_tier(dir.path(), tier).unwrap();
        assert_eq!(index.runs.len(), 2, "exercise more than one real segment");
        for segment in &index.runs {
            assert_eq!(segment.row_cache.is_some(), budget != 0);
            if let Some(cache) = &segment.row_cache {
                assert_eq!(cache.lock().unwrap().slots.len(), segment.ids.len());
            }
        }
        for id in 0..2 {
            assert_eq!(index.get(id).unwrap().unwrap(), vec![1.; 16]);
        }
        assert_eq!(crate::process_query_cache().stats().limit, budget);
        return;
    }

    // Each budget in its own process: the process budget is set once.
    for budget in [crate::DEFAULT_QUERY_CACHE_BYTES, 0, 1 << 20, u64::MAX] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "vamana::row_cache_audit::the_process_budget_reaches_each_opened_segment",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, budget.to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "budget {budget}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn cache_disabled_production_read_still_allocates_an_arc_wrapper() {
    use super::{DiskVamanaIndex, QuantKind};
    let tmp = tempfile::TempDir::new().unwrap();
    let mut index = DiskVamanaIndex::create_empty_with_tier(
        tmp.path(),
        16,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    index.set_auto_flush(false);
    index.insert(7, &[1.0; 16]).unwrap();
    index.flush().unwrap();
    index.runs[0].row_cache = None;
    let before = live_bytes();
    let row = index.read_vector(&index.runs[0], 0).unwrap();
    let retained = live_bytes() - before;
    let bytes = isize::try_from(row.capacity() * std::mem::size_of::<f32>()).unwrap();
    assert!(retained > bytes, "cache zero still owns shared metadata");
    drop(row);
    assert_eq!(live_bytes(), before);
    eprintln!(
        "cache disabled: row={bytes}, extra shared allocation={}",
        retained - bytes
    );
}

#[test]
fn reader_on_another_thread_survives_collision_and_cache_drop() {
    let governor = unlimited();
    let mut cache = RowSlotCache::new(8192, DIM, &governor).unwrap();
    cache.put(0, cached(vec![1.0; DIM]));
    let reader = cache.get(0).unwrap();
    let collision = u32::try_from(cache.slots.len()).unwrap();
    let (send, receive) = std::sync::mpsc::sync_channel(0);
    let worker = std::thread::spawn(move || {
        receive.recv().unwrap();
        assert!(reader.iter().all(|v| *v == 1.0));
    });
    cache.put(collision, cached(vec![2.0; DIM]));
    assert!(cache.get(0).is_none());
    drop(cache);
    send.send(()).unwrap();
    worker.join().unwrap();
}

#[test]
fn exact_admission_boundaries_match_actual_allocations_across_dimensions() {
    let governor = unlimited();
    for dim in [1, 3, 16, 1024, 65536] {
        // Measure, rather than duplicate the constructor's overhead formula.
        let before = live_bytes();
        let mut roomy = RowSlotCache::new(2 * 1024 * 1024, dim, &governor).unwrap();
        let slots = roomy.slots.len();
        for row in 0..slots {
            roomy.put(u32::try_from(row).unwrap(), cached(vec![1.0; dim]));
        }
        let owned = usize::try_from(live_bytes() - before).unwrap();
        assert_eq!(owned % slots, 0);
        let measured_per_row = owned / slots;
        drop(roomy);
        assert_eq!(live_bytes(), before);
        assert!(RowSlotCache::new(measured_per_row - 1, dim, &governor).is_none());
        let mut exact = RowSlotCache::new(measured_per_row, dim, &governor).unwrap();
        assert_eq!(exact.slots.len(), 1);
        exact.put(0, cached(vec![1.0; dim]));
        assert_eq!(
            usize::try_from(live_bytes() - before).unwrap(),
            measured_per_row
        );
        drop(exact);
        assert_eq!(live_bytes(), before);
    }
}

#[test]
fn eviction_releases_the_old_row_only_after_the_last_reader() {
    let governor = unlimited();
    let before = live_bytes();
    let mut cache = RowSlotCache::new(8192, DIM, &governor).unwrap();
    let empty = live_bytes();
    cache.put(0, cached(vec![1.0; DIM]));
    let populated = live_bytes();
    let row_cost = populated - empty;
    let first = cache.get(0).unwrap();
    let second = cache.get(0).unwrap();
    cache.put(0, cached(vec![2.0; DIM]));
    assert_eq!(live_bytes(), populated + row_cost);
    drop(first);
    assert_eq!(live_bytes(), populated + row_cost);
    drop(second);
    assert_eq!(live_bytes(), populated);
    drop(cache);
    assert_eq!(live_bytes(), before);
}

#[test]
fn production_reads_match_without_cache_after_flush_update_and_reopen() {
    let governor = unlimited();
    use super::{DiskVamanaIndex, QuantKind};
    let tmp = tempfile::TempDir::new().unwrap();
    let mut index = DiskVamanaIndex::create_empty_with_tier(
        tmp.path(),
        16,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    index.set_auto_flush(false);
    let old = vec![1.0; 16];
    let new = vec![2.0; 16];
    index.insert(7, &old).unwrap();
    index.flush().unwrap();
    assert!(
        !index.runs.is_empty(),
        "must read persisted data, not delta"
    );
    for run in &mut index.runs {
        run.row_cache = Some(std::sync::Mutex::new(
            RowSlotCache::new(8192, 16, &governor).expect("a budget that fits rows"),
        ));
    }
    assert_eq!(index.get(7).unwrap(), Some(old.clone())); // Miss, fills cache.
    assert_eq!(index.get(7).unwrap(), Some(old.clone())); // Hit.
    assert!(index.runs.iter().any(|r| {
        r.row_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .slots
            .iter()
            .any(Option::is_some)
    }));
    index.insert(7, &new).unwrap();
    assert_eq!(index.get(7).unwrap(), Some(new.clone()));
    index.flush().unwrap();
    assert_eq!(index.get(7).unwrap(), Some(new.clone()));
    for run in &mut index.runs {
        run.row_cache = None;
    }
    index.base.row_cache = None;
    assert_eq!(index.get(7).unwrap(), Some(new.clone()));
    drop(index);
    let reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
    assert_eq!(reopened.get(7).unwrap(), Some(new));
}

#[test]
fn miss_allocates_nothing_and_collision_is_not_identity() {
    let governor = unlimited();
    let mut cache = RowSlotCache::new(8192, DIM, &governor).expect("a budget that fits rows");
    cache.put(0, cached(vec![1.0; DIM]));
    let collision = u32::try_from(cache.slots.len()).unwrap();
    let before = live_bytes();
    reset_peak();
    assert!(cache.get(collision).is_none());
    assert_eq!(peak_bytes(), before);
    cache.put(collision, cached(vec![2.0; DIM]));
    assert!(cache.get(0).is_none());
    assert_eq!(**cache.get(collision).unwrap(), vec![2.0; DIM]);
}

/// Was `put_moves_but_hit_copies_one_row_and_reader_survives_eviction`: the
/// middle of that name is what changed. A hit shares the row instead of
/// copying it, so what asserted the copy now asserts its absence; the reader
/// still outlives the eviction, because the row is alive while it is held.
#[test]
fn put_moves_and_a_hit_shares_the_row_whose_reader_survives_eviction() {
    let governor = unlimited();
    let mut cache = RowSlotCache::new(8192, DIM, &governor).expect("a budget that fits rows");
    let value = cached(vec![1.0; DIM]);
    let pointer = value.as_ptr();
    let before = live_bytes();
    reset_peak();
    cache.put(0, value);
    assert_eq!(peak_bytes(), before, "put itself must move the row");
    assert_eq!(cache.slots[0].as_ref().unwrap().1.as_ptr(), pointer);
    let held = cache.get(0).unwrap();
    assert_eq!(held.as_ptr(), pointer, "a hit hands back the same buffer");
    assert_eq!(live_bytes(), before, "a hit allocates no row");
    assert_eq!(peak_bytes(), before);
    cache.put(0, cached(vec![2.0; DIM]));
    assert!(held.iter().all(|v| *v == 1.0));
    drop(cache);
    assert!(held.iter().all(|v| *v == 1.0));
}

#[test]
fn caches_are_segment_local_and_their_storage_adds_up() {
    let governor = unlimited();
    let before = live_bytes();
    let mut first = RowSlotCache::new(1024 * 1024, DIM, &governor).expect("a budget that fits rows");
    first.put(0, cached(vec![1.0; DIM]));
    let one = live_bytes() - before;
    let mut second = RowSlotCache::new(1024 * 1024, DIM, &governor).expect("a budget that fits rows");
    second.put(0, cached(vec![2.0; DIM]));
    assert_eq!(live_bytes() - before, 2 * one);
    assert_eq!(first.get(0).unwrap()[0], 1.0);
    assert_eq!(second.get(0).unwrap()[0], 2.0);
    drop((first, second));
    assert_eq!(live_bytes(), before);
}

#[test]
fn populated_default_cache_fits_at_dim_1024_and_drops_all_storage() {
    let governor = unlimited();
    let budget = 8 * 1024 * 1024;
    let before = live_bytes();
    let mut cache = RowSlotCache::new(budget, DIM, &governor).expect("a budget that fits rows");
    for row in 0..cache.slots.len() {
        cache.put(
            u32::try_from(row).unwrap(),
            cached(vec![1.0; DIM]),
        );
    }
    let owned = live_bytes() - before;
    assert!(owned <= isize::try_from(budget).unwrap());
    drop(cache);
    let after = live_bytes();
    // Printed after the last measurement, not between two of them: the first
    // `eprintln!` of a process grows a buffer it keeps, and inside the window
    // that is 64 bytes this test would read as the cache's.
    eprintln!("default cache owned={owned}, budget={budget}");
    assert_eq!(after, before);
}

#[test]
fn configured_one_mib_must_bound_rows_at_a_supported_dimension() {
    let governor = unlimited();
    let budget = 1024 * 1024;
    let before = live_bytes();
    let mut cache = RowSlotCache::new(budget, crate::quant::MAX_VECTOR_DIM, &governor)
        .expect("a mebibyte fits three rows of the largest dimension");
    for row in 0..cache.slots.len() {
        cache.put(
            u32::try_from(row).unwrap(),
            cached(vec![1.0; crate::quant::MAX_VECTOR_DIM]),
        );
    }
    let owned = live_bytes() - before;
    eprintln!("large-dimension cache owned={owned}, budget={budget}");
    assert!(
        owned <= isize::try_from(budget).unwrap(),
        "minimum slot count exceeded the configured budget"
    );
}

// These two probes compare ownership primitives, NOT a production Arc cache.
#[test]
fn arc_slice_conversion_has_a_row_sized_transient_but_clones_do_not() {
    let value = vec![1.0_f32; DIM];
    let before = live_bytes();
    reset_peak();
    let shared: Arc<[f32]> = Arc::from(value);
    let conversion_peak = peak_bytes() - before;
    assert!(conversion_peak >= ROW_BYTES);
    let resident = live_bytes();
    reset_peak();
    let reader = Arc::clone(&shared);
    assert_eq!(peak_bytes(), resident);
    drop(shared); // Eviction cannot release a row still owned by a reader.
    assert_eq!(live_bytes(), resident);
    assert_eq!(reader.len(), DIM);
    eprintln!("Arc<[f32]> conversion extra peak={conversion_peak}");
}

#[test]
fn arc_vec_moves_the_row_but_evicted_storage_lives_until_last_reader() {
    let baseline = live_bytes();
    let value = vec![1.0_f32; DIM];
    let pointer = value.as_ptr();
    let before = live_bytes();
    reset_peak();
    let shared = Arc::new(value);
    let conversion_peak = peak_bytes() - before;
    assert!(conversion_peak < ROW_BYTES);
    assert_eq!(shared.as_ptr(), pointer);
    let resident = live_bytes();
    let reader = Arc::clone(&shared);
    drop(shared);
    assert_eq!(live_bytes(), resident);
    assert_eq!(reader.as_ptr(), pointer);
    drop(reader);
    assert_eq!(live_bytes(), baseline);
    eprintln!("Arc<Vec<f32>> conversion extra peak={conversion_peak}");
}

/// The boundary the fix introduces: a budget too small for one row buys no
/// cache at all - not one slot of whatever size, and not a division by the
/// zero rows that fit.
#[test]
fn a_budget_smaller_than_one_row_buys_no_cache() {
    let governor = unlimited();
    let row = DIM * 4;
    assert!(RowSlotCache::new(row / 2, DIM, &governor).is_none());
    assert!(RowSlotCache::new(0, DIM, &governor).is_none());
    // One row, its shared allocation and its slot: the smallest cache there
    // is, and a byte less than that is none.
    let shared = 2 * std::mem::size_of::<usize>() + std::mem::size_of::<CachedRow>();
    let slot = std::mem::size_of::<Option<(crate::vamana::VecId, std::sync::Arc<CachedRow>)>>();
    assert!(RowSlotCache::new(row + shared + slot - 1, DIM, &governor).is_none());
    let one = RowSlotCache::new(row + shared + slot, DIM, &governor).expect("one row fits");
    assert_eq!(one.slots.len(), 1);
}

/// Added with the fix for the review's fourth point: the row a read owns is
/// not copied to be handed over.
///
/// With no cache holding it, the row that comes back from a persisted GET is
/// the buffer the read produced, not a duplicate of it - which is what the
/// shared representation cost until `owned` took the row out of its handle
/// instead of cloning through it.
///
/// The read itself allocates TWO rows, and that is not what this is about:
/// `read_vector` reads bytes into one buffer and collects floats into
/// another. Three is the copy this asserts the absence of.
#[test]
fn a_get_without_a_cache_hands_over_the_row_it_read() {
    use super::{DiskVamanaIndex, QuantKind};
    let tmp = tempfile::TempDir::new().unwrap();
    let mut index = DiskVamanaIndex::create_empty_with_tier(
        tmp.path(),
        DIM,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    index.set_auto_flush(false);
    index.insert(7, &[1.0; DIM]).unwrap();
    index.flush().unwrap();
    index.runs[0].row_cache = None;

    // Totals, not a peak: the read frees its byte buffer before the copy
    // would be made, so a peak sees the same number either way.
    let before = total_bytes();
    let row = index.get(7).unwrap().expect("the row is there");
    let allocated = isize::try_from(total_bytes() - before).unwrap();
    assert_eq!(row.len(), DIM);
    assert!(
        allocated < 3 * ROW_BYTES,
        "the row was copied out of its handle: {allocated} bytes allocated, \
         where the read's own two buffers are {}",
        2 * ROW_BYTES
    );
}

/// A budget past what the segment could ever use buys slots for its rows and
/// no more - and asking for the slots the budget alone would allow is an
/// allocation this process cannot make.
#[test]
fn a_budget_past_the_corpus_buys_one_slot_per_row() {
    // The same constructor open_segment calls, not admission repeated here.
    let cache = super::new_row_cache(DIM, 3, &QueryCacheGovernor::new(1024 * 1024)).unwrap();
    assert_eq!(cache.lock().unwrap().slots.len(), 3);
    assert!(super::new_row_cache(DIM, 0, &unlimited()).is_none());
    assert!(super::new_row_cache(DIM, 3, &QueryCacheGovernor::new(0)).is_none());
    let huge = super::new_row_cache(DIM, 3, &unlimited()).unwrap();
    assert_eq!(huge.lock().unwrap().slots.len(), 3);
}
