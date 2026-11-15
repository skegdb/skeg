// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `consolidate` as its consumers call it, through the rigging adapter and the
//! multi-tenant handle: what they promise before and after a fold and a restart.
//! Written to pass on the code before and after the fold moved to the finish path.

use std::sync::Arc;

use skeg_multi_tenant::{MultiTenantRoot, RiggingTenant, SkegTenantId};
use skeg_rigging::prelude::*;
use skeg_rigging::{IterVectors, QueryFiltered, TenantLifecycle};
use skeg_tenant::quota::QuotaTracker;

const DIM: usize = 32;

/// A vector in a reproducible, spread-out position.
fn row(id: u64) -> Vec<f32> {
    let mut h = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v: Vec<f32> = (0..DIM)
        .map(|_| {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h % 2001) as f32 / 1000.0 - 1.0
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn insert(t: &RiggingTenant, ids: std::ops::Range<u64>) {
    for id in ids {
        t.insert(
            RecordId(id),
            row(id),
            true,
            vec!["t".into()],
            id.to_le_bytes().to_vec(),
        )
        .unwrap();
    }
}

fn ids(t: &RiggingTenant) -> Vec<u64> {
    let mut found: Vec<u64> = t.iter_vectors().map(|(r, _)| r.0).collect();
    found.sort_unstable();
    found
}

fn nearest(t: &RiggingTenant, id: u64) -> u64 {
    let hits = t
        .query_filtered(&row(id), 1, &|_: &RecordMeta<'_>| true)
        .unwrap();
    hits[0].record_id.0
}

/// A row flushed to a run, a row in the delta and a deleted one, through a fold:
/// the same set, right after and after a restart, each found by its own vector.
#[test]
fn a_fold_keeps_what_the_tenant_held_through_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let tenant = TenantId::from_bytes([1; 16]);
    let expected: Vec<u64> = (0..60).filter(|id| *id != 7).collect();
    {
        let t = RiggingTenant::open(dir.path(), tenant, DIM as u32).unwrap();
        insert(&t, 0..40);
        t.flush().unwrap();
        insert(&t, 40..60);
        assert!(t.delete(RecordId(7)).unwrap());
        t.consolidate().unwrap();
        assert_eq!(ids(&t), expected, "right after the fold");
        for id in [0, 39, 40, 59] {
            assert_eq!(nearest(&t, id), id, "right after the fold");
        }
        assert_ne!(nearest(&t, 7), 7, "a deleted row came back");
        // The adapter's metadata reaches the disk on a flush; a fold does not write it.
        t.flush().unwrap();
    }
    let t = RiggingTenant::open(dir.path(), tenant, DIM as u32).unwrap();
    assert_eq!(ids(&t), expected, "after the restart");
    assert_eq!(nearest(&t, 39), 39, "after the restart");
    // A second fold, on the slot layout the first one left.
    insert(&t, 60..70);
    t.consolidate().unwrap();
    assert_eq!(ids(&t).len(), expected.len() + 10);
    assert_eq!(nearest(&t, 65), 65);
}

/// A fold with nothing to do, and a read-only tenant's, answer and change nothing.
#[test]
fn a_fold_with_nothing_to_do_and_a_read_only_one_are_no_work() {
    let dir = tempfile::tempdir().unwrap();
    let tenant = TenantId::from_bytes([2; 16]);
    {
        let t = RiggingTenant::open(dir.path(), tenant, DIM as u32).unwrap();
        t.consolidate().unwrap();
        insert(&t, 0..10);
        t.flush().unwrap();
        t.consolidate().unwrap();
    }
    let read_only = RiggingTenant::open_readonly_at(dir.path()).unwrap();
    read_only.consolidate().unwrap();
    assert_eq!(ids(&read_only).len(), 10);
}

/// A snapshot after a fold holds the folded rows, and a restore serves them.
#[test]
fn a_snapshot_after_a_fold_restores_what_was_folded() {
    let dir = tempfile::tempdir().unwrap();
    let t = RiggingTenant::open(dir.path(), TenantId::from_bytes([3; 16]), DIM as u32).unwrap();
    insert(&t, 0..30);
    t.flush().unwrap();
    t.consolidate().unwrap();
    insert(&t, 30..35);
    let snap = tempfile::tempdir().unwrap();
    t.snapshot(snap.path()).unwrap();
    let dest = tempfile::tempdir().unwrap();
    let restored = RiggingTenant::restore_from(snap.path(), &dest.path().join("r")).unwrap();
    assert_eq!(ids(&restored), (0..35).collect::<Vec<u64>>());
    assert_eq!(nearest(&restored, 12), 12);
}

/// The handle forwards the fold, and a new root finds the tenant whole.
#[test]
fn a_fold_through_the_multi_tenant_handle_survives_a_new_root() {
    let dir = tempfile::tempdir().unwrap();
    let tenant = SkegTenantId::from_bytes([4; 16]);
    {
        let handle = MultiTenantRoot::new(dir.path())
            .with_quota_tracker(Arc::new(QuotaTracker::new()))
            .open_scoped(tenant, DIM as u32)
            .unwrap();
        for id in 0..20 {
            handle
                .insert(
                    RecordId(id),
                    row(id),
                    true,
                    vec![],
                    id.to_le_bytes().to_vec(),
                )
                .unwrap();
        }
        handle.flush().unwrap();
        handle.consolidate().unwrap();
        assert_eq!(ids(handle.inner()).len(), 20);
        handle.flush().unwrap();
    }
    let handle = MultiTenantRoot::new(dir.path())
        .with_quota_tracker(Arc::new(QuotaTracker::new()))
        .open_scoped(tenant, DIM as u32)
        .unwrap();
    assert_eq!(ids(handle.inner()).len(), 20);
    assert_eq!(nearest(handle.inner(), 11), 11);
}

/// Recall after a small fold over a large base, the shape the patched route takes.
/// The figure is printed to compare with the code before the change: the route
/// differs, and a floor alone would not show by how much.
#[test]
fn recall_after_a_small_fold_over_a_large_base() {
    let dir = tempfile::tempdir().unwrap();
    let t = RiggingTenant::open(dir.path(), TenantId::from_bytes([5; 16]), DIM as u32).unwrap();
    insert(&t, 0..3000);
    t.consolidate().unwrap();
    insert(&t, 3000..3200);
    t.consolidate().unwrap();
    let all: Vec<(u64, Vec<f32>)> = (0..3200).map(|id| (id, row(id))).collect();
    let (mut hit, mut total) = (0usize, 0usize);
    for q in 0..100u64 {
        let query = row(1_000_000 + q);
        let mut exact: Vec<(f32, u64)> = all
            .iter()
            .map(|(id, v)| (v.iter().zip(&query).map(|(a, b)| a * b).sum::<f32>(), *id))
            .collect();
        exact.sort_by(|a, b| b.0.total_cmp(&a.0));
        let truth: Vec<u64> = exact[..10].iter().map(|e| e.1).collect();
        let got = t
            .query_filtered(&query, 10, &|_: &RecordMeta<'_>| true)
            .unwrap();
        hit += got
            .iter()
            .filter(|h| truth.contains(&h.record_id.0))
            .count();
        total += 10;
    }
    let recall = hit as f64 / total as f64;
    println!("RECALL {recall:.4}");
    assert!(recall > 0.5, "recall {recall}");
}

/// Past `flush`, the boundary `TenantWrite` promises persistence at: an insert and a
/// delete, on enumeration, count and query, the same after a reopen.
#[test]
fn an_insert_and_a_delete_past_a_flush_agree_on_every_read_after_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let tenant = TenantId::from_bytes([6; 16]);
    let expected: Vec<u64> = (0..21).filter(|id| *id != 7).collect();
    let reads = |t: &RiggingTenant, what: &str| {
        assert_eq!(ids(t), expected, "{what}: enumeration");
        assert_eq!(
            IterVectors::record_count(t),
            expected.len() as u64,
            "{what}: count"
        );
        assert_eq!(nearest(t, 20), 20, "{what}: the insert is found");
        let hits = t
            .query_filtered(&row(7), 10, &|_: &RecordMeta<'_>| true)
            .unwrap();
        assert!(
            hits.iter().all(|h| h.record_id.0 != 7),
            "{what}: the deleted row is found"
        );
        assert_eq!(
            hits.len(),
            10,
            "{what}: the deleted row took a place in the answer"
        );
    };
    {
        let t = RiggingTenant::open(dir.path(), tenant, DIM as u32).unwrap();
        insert(&t, 0..20);
        t.flush().unwrap();
        insert(&t, 20..21);
        assert!(t.delete(RecordId(7)).unwrap());
        t.flush().unwrap();
        reads(&t, "flushed");
    }
    {
        let t = RiggingTenant::open(dir.path(), tenant, DIM as u32).unwrap();
        reads(&t, "reopened");
        t.consolidate().unwrap();
        t.flush().unwrap();
        reads(&t, "folded");
    }
    let t = RiggingTenant::open(dir.path(), tenant, DIM as u32).unwrap();
    reads(&t, "folded and reopened");
}

/// `delete` changes the adapter's metadata and not the index, and a query oversamples
/// by a fixed amount: rows deleted around a query must still not cost it its answer.
#[test]
fn many_deletes_near_a_query_do_not_cost_it_its_answer() {
    let dir = tempfile::tempdir().unwrap();
    let t = RiggingTenant::open(dir.path(), TenantId::from_bytes([7; 16]), DIM as u32).unwrap();
    insert(&t, 0..200);
    t.flush().unwrap();
    let query = row(1_000_000);
    let mut by_distance: Vec<(f32, u64)> = (0..200)
        .map(|id| {
            (
                row(id).iter().zip(&query).map(|(a, b)| a * b).sum::<f32>(),
                id,
            )
        })
        .collect();
    by_distance.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, id) in &by_distance[..70] {
        assert!(t.delete(RecordId(*id)).unwrap());
    }
    t.flush().unwrap();
    assert_eq!(IterVectors::record_count(&t), 130, "the count");
    let hits = t
        .query_filtered(&query, 10, &|_: &RecordMeta<'_>| true)
        .unwrap();
    assert_eq!(
        hits.len(),
        10,
        "130 rows are live, and the query found these: {:?}",
        hits.iter().map(|h| h.record_id.0).collect::<Vec<_>>()
    );
}
