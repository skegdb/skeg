// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What one reshard page is allowed to do.
//!
//! The page's cost is the ids it LOOKS AT - a row read and an assignment
//! each - not the rows it returns, and these hold it to that: a shard where
//! nothing moves must still come back a page at a time, saying where to
//! resume, and the pages together must cover every row exactly once.

use std::sync::Arc;

use skeg_vector::QuantKind;

use crate::router::Router;
use crate::shard::{ShardReq, ShardResp, ShardSet};

const DIM: usize = 4;

/// Everything lands on shard zero: asked with `own: 0`, nothing moves, which
/// is the shape that would walk the whole population in one page without an
/// examine limit.
fn router_to_zero() -> Arc<Router> {
    Arc::new(Router {
        generation: super::IndexGeneration::LEGACY,
        k: 1,
        dim: DIM,
        epoch: 1,
        centroids: vec![0.0; DIM],
    })
}

async fn store_with(rows: u64) -> (tempfile::TempDir, ShardSet) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let shards = ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::F32, 1)
        .expect("a one-shard store");
    shards
        .vindex_create("idx", DIM as u32, 0, 0)
        .await
        .expect("create");
    for id in 0..rows {
        shards
            .vset("idx", id, vec![id as f32, 1.0, 0.0, 0.0], 0, None, None)
            .await
            .expect("a row");
    }
    (dir, shards)
}

/// Walk the pages the way the reshard loop does, returning each page's
/// (moved ids, cursor). `own` decides whether anything moves: the router
/// sends every row to shard zero, so a walk asked with `own: 1` moves all of
/// them and one asked with `own: 0` moves none.
async fn pages(shards: &ShardSet, limit: usize, own: u8) -> Vec<(Vec<u64>, Option<u64>)> {
    let mut after = None;
    let mut seen = Vec::new();
    loop {
        let req = ShardReq::CollectMoves {
            name: "idx".to_owned(),
            centroids: router_to_zero(),
            own,
            after,
            limit,
            tenant: 0,
        };
        let (batch, cursor) = match shards
            .call_for_test(0, req)
            .await
            .expect("the shard answered")
        {
            ShardResp::Moves(b, c) => (b, c),
            _ => panic!("the shard did not answer with a page of moves"),
        };
        seen.push((batch.iter().map(|row| row.0).collect::<Vec<u64>>(), cursor));
        match cursor {
            Some(c) => after = Some(c),
            None => break,
        }
        assert!(seen.len() < 1_000, "the pages are not advancing: {seen:?}");
    }
    seen
}

/// A shard with nothing to move still pages, and each page says where to
/// resume. Before, the first page examined every row and answered `None`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_page_with_nothing_to_move_still_advances() {
    const ROWS: u64 = 300;
    const LIMIT: usize = 4;
    let (_dir, shards) = store_with(ROWS).await;
    let walked = pages(&shards, LIMIT, 0).await;

    assert!(
        walked.iter().all(|(moved, _)| moved.is_empty()),
        "nothing should move off the shard that already owns it"
    );
    // Every page but the last stopped on its examination limit, so the walk
    // takes at least the population divided by that limit.
    let examined_per_page = LIMIT * super::reshard_page::EXAMINE_PER_EMITTED;
    let least = (ROWS as usize).div_ceil(examined_per_page);
    assert!(
        walked.len() >= least,
        "{} pages for {ROWS} rows at {examined_per_page} examined each",
        walked.len()
    );
    assert_eq!(walked.last().map(|&(_, c)| c), Some(None), "the walk ends");
}

/// The pages cover the population once, and in order: asked for a shard that
/// owns nothing, every row moves, each row exactly once, none skipped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_pages_cover_every_row_once_and_in_order() {
    const ROWS: u64 = 300;
    let (_dir, shards) = store_with(ROWS).await;
    let walked = pages(&shards, 4, 1).await;

    let moved: Vec<u64> = walked.iter().flat_map(|(ids, _)| ids.clone()).collect();
    let mut once = moved.clone();
    once.sort_unstable();
    once.dedup();
    assert_eq!(once.len(), moved.len(), "a row was collected twice");
    assert_eq!(once, (0..ROWS).collect::<Vec<u64>>(), "a row was skipped");
    assert!(
        moved.windows(2).all(|pair| pair[0] < pair[1]),
        "the pages did not walk in order"
    );

    let cursors: Vec<u64> = walked.iter().filter_map(|&(_, c)| c).collect();
    for pair in cursors.windows(2) {
        assert!(pair[0] < pair[1], "a page went backwards: {cursors:?}");
    }
}

/// The page is bounded by its limits and not by the population: twice the
/// rows takes about twice the pages, each of them the same size.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_page_does_not_grow_with_the_population() {
    let (_small_dir, small) = store_with(100).await;
    let (_big_dir, big) = store_with(400).await;
    let small_pages = pages(&small, 4, 0).await.len();
    let big_pages = pages(&big, 4, 0).await.len();
    assert!(
        big_pages >= small_pages * 3,
        "four times the rows took {big_pages} pages against {small_pages}"
    );
}
