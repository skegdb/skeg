// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A server opened with `--graph-mmap --tier-mmap` keeps a disk index's graph
//! and `TurboQuant` codes mapped from its first materialized segment on, through
//! the server's own transitions: each case checks its state right after its
//! transition, since a later reopen would map again and hide a loss.

use super::*;

const DIM: u32 = 8;
const NAME: &str = "placed";

fn tq2() -> QuantKind {
    QuantKind::TurboQuant { bits: 2 }
}

fn open(dir: &std::path::Path, read_only: bool) -> ShardSet {
    ShardSet::open_mode_full_mmap(dir, 1, read_only, tq2(), 0, true, true).unwrap()
}

fn vector(id: u64) -> Vec<f32> {
    (0..u64::from(DIM))
        .map(|j| ((id * 7 + j * 3) % 31) as f32 / 31.0 + 0.01)
        .collect()
}

async fn created(s: &ShardSet) {
    s.vindex_create_scoped(NAME, DIM, tq2().to_wire().unwrap(), 1)
        .await
        .unwrap();
}

async fn put(s: &ShardSet, from: u64, n: u64) {
    for id in from..from + n {
        s.vset(NAME, id, vector(id), 0, None, None).await.unwrap();
    }
}

async fn flushed(s: &ShardSet) {
    while s.vindex_flush_scoped(&scope_key(0, NAME)).await.unwrap() {}
}

async fn info(s: &ShardSet) -> VindexInfoRow {
    s.vindex_info_scoped(&scope_key(0, NAME))
        .await
        .unwrap()
        .expect("the index")
}

/// Every materialized segment's graph and codes mapped, none on the heap.
async fn assert_mapped(s: &ShardSet, after: &str) {
    let r = info(s).await;
    assert!(
        r.graph_heap == 0 && r.graph_mapped > 0 && r.codes_heap == 0 && r.codes_mapped > 0,
        "{after}: not mapped: graph heap {} mapped {}, codes heap {} mapped {}",
        r.graph_heap,
        r.graph_mapped,
        r.codes_heap,
        r.codes_mapped
    );
}

async fn answers(s: &ShardSet) -> Vec<u64> {
    s.vsearch(NAME, vector(7), 10, 0, 0, false, None)
        .await
        .unwrap()
        .into_iter()
        .map(|h| h.0)
        .collect()
}

/// Created empty, nothing is materialized and nothing is counted anywhere;
/// the first segment the index writes is mapped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_first_materialized_segment_is_mapped() {
    let d = tempfile::TempDir::new().unwrap();
    let s = open(d.path(), false);
    created(&s).await;
    let empty = info(&s).await;
    assert_eq!(
        (
            empty.graph_heap,
            empty.graph_mapped,
            empty.codes_heap,
            empty.codes_mapped
        ),
        (0, 0, 0, 0),
        "an empty index holds no graph and no codes"
    );
    put(&s, 1, 200).await;
    flushed(&s).await;
    assert_mapped(&s, "the first flush after CREATE").await;
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_consolidated_base_is_mapped() {
    let d = tempfile::TempDir::new().unwrap();
    let s = open(d.path(), false);
    created(&s).await;
    put(&s, 1, 200).await;
    s.vindex_consolidate(NAME).await.unwrap();
    assert_mapped(&s, "consolidate").await;
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_evicted_index_reopens_mapped() {
    let d = tempfile::TempDir::new().unwrap();
    let s = open(d.path(), false);
    created(&s).await;
    put(&s, 1, 200).await;
    s.vindex_consolidate(NAME).await.unwrap();
    put(&s, 1000, 50).await;
    flushed(&s).await;
    let before = answers(&s).await;
    assert!(s.control_handle().evict(0, NAME).await.unwrap(), "evicted");
    assert_mapped(&s, "evict and reopen").await;
    assert_eq!(
        answers(&s).await,
        before,
        "the answers moved with the backing"
    );
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_reopens_mapped() {
    let d = tempfile::TempDir::new().unwrap();
    let before = {
        let s = open(d.path(), false);
        created(&s).await;
        put(&s, 1, 200).await;
        s.vindex_consolidate(NAME).await.unwrap();
        put(&s, 1000, 50).await;
        flushed(&s).await;
        let before = answers(&s).await;
        s.shutdown().await.unwrap();
        before
    };
    let s = open(d.path(), false);
    assert_mapped(&s, "restart").await;
    assert_eq!(
        answers(&s).await,
        before,
        "the answers moved with the backing"
    );
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_serving_open_is_mapped() {
    let d = tempfile::TempDir::new().unwrap();
    let before = {
        let s = open(d.path(), false);
        created(&s).await;
        put(&s, 1, 200).await;
        s.vindex_consolidate(NAME).await.unwrap();
        put(&s, 1000, 50).await;
        flushed(&s).await;
        let before = answers(&s).await;
        s.shutdown().await.unwrap();
        before
    };
    let s = open(d.path(), true);
    assert_mapped(&s, "read-only serve open").await;
    assert_eq!(
        answers(&s).await,
        before,
        "the answers moved with the backing"
    );
    s.shutdown().await.unwrap();
}

/// A tier cache gone before a writable open is rebuilt, written and mapped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_missing_tier_cache_is_rebuilt_mapped() {
    let d = tempfile::TempDir::new().unwrap();
    let before = {
        let s = open(d.path(), false);
        created(&s).await;
        put(&s, 1, 200).await;
        s.vindex_consolidate(NAME).await.unwrap();
        let before = answers(&s).await;
        s.shutdown().await.unwrap();
        before
    };
    let caches: Vec<_> = walk(d.path())
        .into_iter()
        .filter(|p| p.ends_with("tier.cache.bin"))
        .collect();
    assert!(!caches.is_empty(), "the fixture wrote no tier cache");
    for c in &caches {
        std::fs::remove_file(c).unwrap();
    }
    let s = open(d.path(), false);
    assert_mapped(&s, "writable open with the tier cache gone").await;
    assert_eq!(
        answers(&s).await,
        before,
        "the answers moved with the backing"
    );
    s.shutdown().await.unwrap();
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}
