// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The routed filtered path (more matches than the exact-scan ceiling, an
//! IVF router in place) resolves a matching id to its newest copy too. Its own
//! binary: the scan ceiling and the shortlist are read from the environment
//! once per process, and set here before the first search.
#![cfg(unix)]

use std::path::Path;

use skeg_vector::{DiskVamanaIndex, SearchPlan, VamanaConfig, VamanaIndex};

const DIM: usize = 16;
const N: u64 = 400;

fn routed_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: set once, before any search in this process reads either
    // variable; no other thread touches the environment.
    ONCE.call_once(|| unsafe {
        std::env::set_var("SKEG_HYBRID_SCAN_MAX", "16");
        std::env::set_var("SKEG_HYBRID_SHORTLIST", "32");
    });
}

/// Distinct seeds give distinct, unrelated vectors (xorshift over a mixed
/// seed): no two rows tie, so a score says which copy was read.
fn vec_of(seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn make(dir: &Path) -> DiskVamanaIndex {
    routed_env();
    let ids: Vec<u64> = (0..N).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| vec_of(i)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open(dir).unwrap();
    idx.set_auto_flush(false);
    idx.build_ivf(16, 5).unwrap().expect_clean();
    idx
}

fn all() -> Vec<u64> {
    (0..N).collect()
}

fn routed(idx: &DiskVamanaIndex, q: &[f32], s: &[u64], k: usize) -> Vec<(u64, f32)> {
    let (hits, stats) = idx.search_filtered_hybrid_stats(q, s, k, 64).unwrap();
    assert_eq!(
        stats.expect("a routed search reports its plan").plan,
        SearchPlan::IvfRoute,
        "fixture: the route must run"
    );
    hits
}

/// A base row overwritten with a vector close to its old one, the overwrite
/// held by a flush in flight: the route still reaches its cell, and the row
/// must be scored against the new vector, not the base copy.
#[test]
fn a_routed_base_row_overwritten_in_a_flush_in_flight_is_scored_on_its_new_vector() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir);
    let mut v = vec_of(3);
    v[0] += 0.05;
    idx.insert(3, &v).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    let hits = routed(&idx, &v, &all(), 5);
    let got = hits
        .iter()
        .find(|h| h.0 == 3)
        .unwrap_or_else(|| panic!("id 3 missing: {hits:?}"));
    assert!(
        (got.1 - cosine(&v, &v)).abs() < 1e-4,
        "id 3 scored {} on a stale copy (fresh {}, stale {})",
        got.1,
        cosine(&v, &v),
        cosine(&v, &vec_of(3))
    );
    drop(job);
}

/// A row only in a flush in flight among routed matches: the route cannot
/// place it, and the exact scan it falls back to must find it.
#[test]
fn a_new_row_in_a_flush_in_flight_among_routed_matches_is_found() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir);
    let v = vec_of(9000);
    idx.insert(9000, &v).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    let mut s = all();
    s.push(9000);
    let (hits, _) = idx.search_filtered_hybrid_stats(&v, &s, 5, 64).unwrap();
    let got = hits
        .iter()
        .find(|h| h.0 == 9000)
        .unwrap_or_else(|| panic!("id 9000 missing: {hits:?}"));
    assert!((got.1 - 1.0).abs() < 1e-4, "id 9000 scored {}", got.1);
    drop(job);
}

/// Known limit, reproduced to classify it: a base row overwritten with a
/// vector FAR from its old one is routed by the old vector, so a query near
/// the new one can miss it. Run explicitly: `--ignored`.
#[test]
#[ignore = "probe of the stale-routing limit, run explicitly"]
fn probe_a_routed_base_row_overwritten_far_away() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir);
    for layer in ["delta", "flushing", "run"] {
        let v = vec_of(10_000 + layer.len() as u64);
        idx.insert(7, &v).unwrap();
        let job = if layer == "delta" {
            None
        } else {
            Some(idx.flush_begin().unwrap().unwrap())
        };
        if layer == "run" {
            idx.flush_finish(job.unwrap().build(&dir).unwrap())
                .unwrap()
                .expect_clean();
        }
        let (hits, stats) = idx.search_filtered_hybrid_stats(&v, &all(), 5, 64).unwrap();
        let found = hits.iter().find(|h| h.0 == 7).map(|h| h.1);
        println!(
            "PROBE layer={layer} plan={:?} candidates={:?} id7={found:?} old_cos={} top={:?}",
            stats.as_ref().map(|s| s.plan),
            stats.as_ref().map(|s| s.candidates),
            cosine(&v, &vec_of(7)),
            &hits[..hits.len().min(3)]
        );
    }
}
