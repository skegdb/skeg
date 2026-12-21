// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A disk index reads its build width and its rerank budget from the
//! contract it is given, and refuses one that does not describe it.

use crate::contract::IndexContract;
use crate::{DiskVamanaIndex, QuantKind};

const DIM: usize = 16;
const L: usize = 64;

fn row(seed: u64) -> Vec<f32> {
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

/// The contract of an index `create_empty` made: int8, `L`, the defaults.
fn contract() -> IndexContract {
    IndexContract::legacy_cosine(QuantKind::Int8, L as u32)
}

/// An index of `n` rows, folded into its base, under `edit` of its contract.
fn folded(dir: &std::path::Path, n: u64, edit: impl Fn(&mut IndexContract)) -> DiskVamanaIndex {
    let mut idx = DiskVamanaIndex::create_empty(dir, DIM, L).unwrap();
    idx.set_auto_flush(false);
    let mut c = contract();
    edit(&mut c);
    idx.apply_contract(&c).unwrap();
    for id in 0..n {
        idx.insert(id, &row(id)).unwrap();
    }
    let job = idx.consolidate_begin().unwrap().expect("rows to fold");
    let built = job.build(dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    idx
}

#[test]
fn the_rerank_budget_is_the_contracts() {
    let k = 5;
    let budget = |edit: &dyn Fn(&mut IndexContract)| {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = folded(tmp.path(), 400, edit);
        let (_, stats) = idx.search_with_l_stats(&row(9_999), k, L).unwrap();
        stats.expect("a search ran").rerank_budget
    };
    let default = contract().rerank;
    assert_eq!(
        budget(&|_| {}),
        (k as u64 * u64::from(default.mult)).max(u64::from(default.floor))
    );
    assert_eq!(
        budget(&|c| {
            c.rerank.mult = 3;
            c.rerank.floor = 1;
        }),
        3 * k as u64
    );
    assert_eq!(
        budget(&|c| {
            c.rerank.mult = 1;
            c.rerank.floor = 100;
        }),
        100
    );
}

#[test]
fn every_build_job_carries_the_contracts_build_width() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = DiskVamanaIndex::create_empty(tmp.path(), DIM, L).unwrap();
    idx.set_auto_flush(false);
    let mut c = contract();
    c.graph.l_build = 7;
    idx.apply_contract(&c).unwrap();
    for id in 0..50 {
        idx.insert(id, &row(id)).unwrap();
    }
    let flush = idx.flush_begin().unwrap().expect("rows to flush");
    assert_eq!(flush.l_build, 7);
    let built = flush.build(tmp.path()).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    let fold = idx.consolidate_begin().unwrap().expect("a run to fold");
    assert_eq!(fold.l_build, 7);
}

#[test]
fn the_build_width_changes_the_graph() {
    let visited = |l_build: u32| {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = folded(tmp.path(), 600, |c| c.graph.l_build = l_build);
        (0..20)
            .map(|q| {
                let (_, stats) = idx.search_with_l_stats(&row(50_000 + q), 10, L).unwrap();
                stats.expect("a search ran").visited
            })
            .collect::<Vec<_>>()
    };
    assert_ne!(visited(2), visited(48));
}

#[test]
fn a_contract_that_does_not_describe_the_index_is_refused() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = DiskVamanaIndex::create_empty(tmp.path(), DIM, L).unwrap();
    let own = contract();
    let refused: [(&str, IndexContract); 3] = [
        (
            "another L",
            IndexContract {
                search: crate::contract::SearchSpec { l: L as u32 + 1 },
                ..own
            },
        ),
        (
            "another code",
            IndexContract {
                code: QuantKind::TurboQuant { bits: 2 },
                ..own
            },
        ),
        (
            "a degree this build does not serve",
            IndexContract {
                graph: crate::contract::GraphSpec {
                    degree: 32,
                    ..own.graph
                },
                ..own
            },
        ),
    ];
    for (case, c) in refused {
        let err = idx.apply_contract(&c).unwrap_err();
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::InvalidInput,
            "{case}: {err}"
        );
    }
    idx.apply_contract(&own).unwrap();
}

#[test]
fn the_build_config_is_the_contracts() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = DiskVamanaIndex::create_empty(tmp.path(), DIM, L).unwrap();
    let mut c = contract();
    c.graph.l_build = 7;
    idx.apply_contract(&c).unwrap();
    let cfg = idx.build_config();
    assert_eq!(
        (cfg.l_build, cfg.l_search, cfg.space),
        (7, L, c.graph.space)
    );
}
