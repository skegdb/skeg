// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a full scan's loan does to the governor's books: one reservation that
//! follows the scan's asks, a refusal that leaves the grant as it was, and
//! everything given back when the loan is dropped.

use std::io::ErrorKind;
use std::sync::Arc;

use skeg_core::ScanLoan;

use super::GovernorLoan;
use crate::memory::{Headroom, MemoryGovernor, MemorySource};

const BUDGET: u64 = 900;

#[derive(Debug)]
struct Unreadable;

impl MemorySource for Unreadable {
    fn headroom(&self) -> Headroom {
        Headroom::Unknown
    }
}

/// A governor whose budget is the operator's override: `BUDGET` bytes to lend.
fn governor() -> Arc<MemoryGovernor> {
    Arc::new(MemoryGovernor::new(Arc::new(Unreadable), Some(BUDGET + 100), Some(100)).unwrap())
}

fn loan(memory: &Arc<MemoryGovernor>) -> GovernorLoan {
    GovernorLoan {
        memory: Arc::clone(memory),
        held: None,
    }
}

#[test]
fn the_first_ask_reserves_what_was_asked() {
    let g = governor();
    let mut l = loan(&g);
    l.resize(300).unwrap();
    assert_eq!(g.reserved_bytes(), 300);
}

#[test]
fn a_larger_ask_grows_the_one_reservation() {
    let g = governor();
    let mut l = loan(&g);
    l.resize(300).unwrap();
    l.resize(500).unwrap();
    assert_eq!(
        g.reserved_bytes(),
        500,
        "a second reservation was taken beside the first"
    );
}

#[test]
fn a_growth_needs_only_the_difference_in_the_budget() {
    let g = governor();
    let mut l = loan(&g);
    l.resize(600).unwrap();
    l.resize(800)
        .expect("800 fits the budget: the 600 held are part of it, not beside it");
    assert_eq!(g.reserved_bytes(), 800);
}

#[test]
fn a_smaller_ask_gives_the_difference_back() {
    let g = governor();
    let mut l = loan(&g);
    l.resize(500).unwrap();
    l.resize(200).unwrap();
    assert_eq!(g.reserved_bytes(), 200);
}

#[test]
fn an_ask_past_the_budget_is_refused_and_the_grant_stays() {
    let g = governor();
    let mut l = loan(&g);
    l.resize(300).unwrap();
    let refused = l.resize(BUDGET + 1).unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::OutOfMemory);
    assert_eq!(
        g.reserved_bytes(),
        300,
        "a refused ask changed what the loan holds"
    );
    l.resize(400).unwrap();
    assert_eq!(
        g.reserved_bytes(),
        400,
        "the loan is unusable after a refusal"
    );
}

#[test]
fn a_first_ask_past_the_budget_holds_nothing() {
    let g = governor();
    let mut l = loan(&g);
    assert_eq!(
        l.resize(BUDGET + 1).unwrap_err().kind(),
        ErrorKind::OutOfMemory
    );
    assert_eq!(g.reserved_bytes(), 0);
}

#[test]
fn what_the_loan_holds_is_given_back_when_it_is_dropped() {
    let g = governor();
    let mut l = loan(&g);
    l.resize(700).unwrap();
    drop(l);
    assert_eq!(g.reserved_bytes(), 0);
    // And it is room another loan can have.
    let mut next = loan(&g);
    next.resize(BUDGET).unwrap();
}

#[test]
fn two_loans_share_the_budget() {
    let g = governor();
    let mut a = loan(&g);
    let mut b = loan(&g);
    a.resize(600).unwrap();
    assert!(
        b.resize(400).is_err(),
        "together the loans passed the budget"
    );
    b.resize(300).unwrap();
    assert_eq!(g.reserved_bytes(), 900);
}

/// A store of two shards with a log to scan: the snapshots a shutdown writes
/// are removed, so the next open reads every record.
async fn store_without_snapshots(dir: &std::path::Path) {
    let shards = crate::shard::ShardSet::open_mode_with_workers(
        dir,
        2,
        false,
        skeg_vector::QuantKind::Int8,
        1,
    )
    .unwrap();
    for i in 0..300u32 {
        shards
            .set(
                format!("key-{i:04}").as_bytes(),
                b"a value of some length",
                skeg_core::Durability::Kernel,
            )
            .await
            .unwrap();
    }
    shards.shutdown().await.unwrap();
    drop(shards);
    for shard in 0..2 {
        let _ = std::fs::remove_file(dir.join(format!("shard-{shard}")).join("index.snapshot"));
    }
}

fn open_with(
    dir: &std::path::Path,
    memory: Arc<MemoryGovernor>,
) -> std::io::Result<crate::shard::ShardSet> {
    crate::shard::ShardSet::open_full_with_memory(
        dir,
        2,
        false,
        skeg_vector::QuantKind::Int8,
        1,
        false,
        false,
        memory,
    )
}

#[tokio::test]
async fn an_open_that_needs_more_than_the_governor_can_lend_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    store_without_snapshots(dir.path()).await;
    let tiny = Arc::new(MemoryGovernor::new(Arc::new(Unreadable), Some(64), Some(0)).unwrap());
    let refused = open_with(dir.path(), tiny.clone());
    assert!(
        refused.is_err(),
        "a scan that no memory was lent for ran anyway"
    );
    assert_eq!(tiny.reserved_bytes(), 0, "a refused open kept its loan");
}

#[tokio::test]
async fn an_open_inside_the_budget_gives_the_loan_back() {
    let dir = tempfile::TempDir::new().unwrap();
    store_without_snapshots(dir.path()).await;
    let roomy =
        Arc::new(MemoryGovernor::new(Arc::new(Unreadable), Some(1 << 30), Some(1 << 20)).unwrap());
    let shards = open_with(dir.path(), roomy.clone()).expect("the budget covers this scan");
    assert_eq!(
        roomy.reserved_bytes(),
        0,
        "the scan's loan outlived the scan"
    );
    assert!(shards.get(b"key-0007").await.unwrap().is_some());
}
