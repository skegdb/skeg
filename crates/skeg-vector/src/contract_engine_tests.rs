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
    let refused: [(&str, IndexContract); 2] = [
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

/// The `L` in the graph header is the one its last build ran with: the
/// contract's is what a search takes, before a fold, after it, and across a
/// reopen of files that carry another.
#[test]
fn the_contracts_l_wins_over_the_graph_header() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = folded(tmp.path(), 300, |_| {});
    let mut c = contract();
    c.search.l = L as u32 + 9;
    idx.apply_contract(&c).unwrap();
    assert_eq!(idx.effective_l_search(0), L + 9);
    drop(idx);

    let open = || {
        DiskVamanaIndex::open_with_contract(tmp.path(), &c, crate::Placement::default(), false)
            .unwrap()
    };
    let mut idx = open();
    assert_eq!(idx.effective_l_search(0), L + 9);
    idx.set_auto_flush(false);
    idx.insert(1_000, &row(1_000)).unwrap();
    // A fold that began under one `L` does not bring it back.
    let job = idx.consolidate_begin().unwrap().expect("a row to fold");
    c.search.l = L as u32 + 20;
    idx.apply_contract(&c).unwrap();
    let built = job.build(tmp.path()).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    assert_eq!(idx.effective_l_search(0), L + 20);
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

mod dot {
    use crate::contract::GraphKind;
    use crate::contract::IndexContract;
    use crate::{DiskVamanaIndex, Placement, QuantKind, Space};

    const DIM: usize = 64;
    const L: u32 = 64;
    const N: u64 = 1500;

    /// A row in a cone around one shared direction, with a norm that
    /// varies from row to row, as the rows of a dot-trained model do.
    fn row(seed: u64) -> Vec<f32> {
        let mut v = super::row(seed);
        v.extend(super::row(seed ^ 0x5555));
        v.extend(super::row(seed ^ 0xAAAA));
        v.extend(super::row(seed ^ 0xFFFF));
        let scale = 1.0 + 9.0 * ((seed * 7919) % 101) as f32 / 100.0;
        v.iter_mut().for_each(|x| *x = (*x + 1.0) * scale);
        v
    }

    fn contract() -> IndexContract {
        IndexContract::with_defaults(
            Space::Dot,
            GraphKind::Vamana,
            Space::Dot,
            QuantKind::TurboQuant { bits: 2 },
            L,
        )
    }

    /// A row in a cone as narrow as some dot-trained models': one direction
    /// all rows share, and a residual a tenth of it that ranks them.
    fn narrow(seed: u64) -> Vec<f32> {
        wide(0xC0FFEE)
            .iter()
            .zip(wide(seed))
            .map(|(shared, own)| shared + 0.1 * own)
            .collect()
    }

    /// No direction shared: a query of a model that encodes queries apart
    /// from rows, so the rows' residuals alone decide its ranking.
    fn wide(seed: u64) -> Vec<f32> {
        (0..4)
            .flat_map(|part| super::row(seed * 4 + part))
            .collect()
    }

    /// The contract with a rerank too short to repair a code's ranking.
    fn short_rerank() -> IndexContract {
        let mut c = contract();
        c.rerank.mult = 2;
        c.rerank.floor = 1;
        c
    }

    fn folded(dir: &std::path::Path) -> DiskVamanaIndex {
        folded_with(dir, &contract(), row)
    }

    fn folded_with(
        dir: &std::path::Path,
        contract: &IndexContract,
        row: fn(u64) -> Vec<f32>,
    ) -> DiskVamanaIndex {
        let mut idx =
            DiskVamanaIndex::create_empty_with_contract(dir, DIM, contract, Placement::default())
                .unwrap();
        idx.set_auto_flush(false);
        for id in 0..N {
            idx.insert(id, &row(id)).unwrap();
        }
        let job = idx.consolidate_begin().unwrap().expect("rows to fold");
        let built = job.build(dir).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        idx
    }

    /// Recall@10 against the exact inner-product top-10, and every score the
    /// raw inner product of the stored row.
    fn recall(idx: &DiskVamanaIndex) -> f32 {
        recall_with(idx, row, row)
    }

    fn recall_with(
        idx: &DiskVamanaIndex,
        row: fn(u64) -> Vec<f32>,
        query: fn(u64) -> Vec<f32>,
    ) -> f32 {
        let queries: Vec<Vec<f32>> = (0..40).map(|q| query(1_000_000 + q)).collect();
        let rows: Vec<Vec<f32>> = (0..N).map(row).collect();
        let mut hit = 0usize;
        for q in &queries {
            let mut exact: Vec<(f32, u64)> = (0..N)
                .zip(&rows)
                .map(|(id, v)| (Space::Dot.similarity(q, v), id))
                .collect();
            exact.sort_by(|a, b| b.0.total_cmp(&a.0));
            let got = idx.search(q, 10).unwrap();
            for &(id, score) in &got {
                assert_eq!(score, Space::Dot.similarity(q, &row(id)), "row {id}");
            }
            hit += got
                .iter()
                .filter(|(id, _)| exact[..10].iter().any(|e| e.1 == *id))
                .count();
        }
        hit as f32 / (queries.len() * 10) as f32
    }

    #[test]
    fn a_dot_index_serves_the_inner_product_top_ten_across_a_reopen() {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = folded(tmp.path());
        let before = recall(&idx);
        assert!(before >= 0.9, "dot recall@10 {before}");
        drop(idx);
        let idx = DiskVamanaIndex::open_with_contract(
            tmp.path(),
            &contract(),
            Placement::default(),
            false,
        )
        .unwrap();
        assert_eq!(recall(&idx), before);
    }

    /// In a narrow cone a code of the whole row spends its two bits on the
    /// direction every row shares; the dot space keeps that component exact
    /// and codes the rest, at the build and when the cache is read back. It
    /// holds for queries in the cone, ranked by that component above all, and
    /// for queries away from it, ranked by the rest.
    #[test]
    fn a_narrow_cone_is_ranked_by_its_rows_differences() {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = folded_with(tmp.path(), &short_rerank(), narrow);
        let both = |idx: &DiskVamanaIndex| {
            [
                recall_with(idx, narrow, wide),
                recall_with(idx, narrow, narrow),
            ]
        };
        let built = both(&idx);
        assert!(built[0] >= 0.6 && built[1] >= 0.9, "{built:?}");
        drop(idx);
        for open in ["first", "from the cache"] {
            let idx = DiskVamanaIndex::open_with_contract(
                tmp.path(),
                &short_rerank(),
                Placement::default(),
                false,
            )
            .unwrap();
            assert_eq!(both(&idx), built, "{open} reopen");
        }
    }

    /// The early stop compares a cosine estimate with exact cosines. Dot
    /// scores have no such scale: switched on, it must not reach them.
    #[test]
    fn the_rerank_does_not_stop_early_under_dot() {
        let code = QuantKind::TurboQuant { bits: 2 };
        let mixed =
            IndexContract::with_defaults(Space::Dot, GraphKind::Vamana, Space::Cosine, code, L);
        for (contract, margin) in [
            (IndexContract::legacy_cosine(code, L), Some(0.05)),
            (contract(), None),
            (mixed, None),
        ] {
            let tmp = tempfile::TempDir::new().unwrap();
            let idx = DiskVamanaIndex::create_empty_with_contract(
                tmp.path(),
                DIM,
                &contract,
                Placement::default(),
            )
            .unwrap();
            assert_eq!(idx.early_stop_margin(None, Some(0.05)), margin);
        }
    }

    /// A row not yet folded and one read from a segment are scored by the
    /// same Euclidean distance, summed here apart from the engine.
    #[test]
    fn l2_scores_the_delta_and_the_segments_alike() {
        let code = QuantKind::TurboQuant { bits: 2 };
        let l2 = IndexContract::with_defaults(Space::L2, GraphKind::Vamana, Space::Cosine, code, L);
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = folded_with(tmp.path(), &l2, row);
        for id in N..N + 40 {
            idx.insert(id, &row(id)).unwrap();
        }
        let want = |q: &[f32], id: u64| {
            let sum: f64 = q
                .iter()
                .zip(row(id))
                .map(|(x, y)| (f64::from(*x) - f64::from(y)).powi(2))
                .sum();
            -(sum.sqrt() as f32)
        };
        for id in [3, N + 3] {
            let q = row(id);
            let hits = idx.search(&q, 10).unwrap();
            assert_eq!(hits[0], (id, 0.0));
            for &(hit, score) in &hits {
                assert!(
                    (score - want(&q, hit)).abs() <= 1e-5 * score.abs(),
                    "row {hit}"
                );
            }
        }
        // The same row, read from the delta and then from a segment.
        let q = row(5);
        let in_delta = idx.search(&row(N + 3), 1).unwrap();
        let job = idx.consolidate_begin().unwrap().expect("rows to fold");
        let built = job.build(tmp.path()).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        assert_eq!(idx.search(&row(N + 3), 1).unwrap(), in_delta);
        assert_eq!(idx.search(&q, 1).unwrap()[0], (5, 0.0));
    }

    /// Dot over a cosine graph: the files are a cosine index's, codes and
    /// graph alike, and only the exact scores are inner products. So an index
    /// written as cosine serves dot under the mixed contract as it stands,
    /// and folds that follow keep its graph and its codes cosine.
    #[test]
    fn a_cosine_index_serves_the_inner_product_over_its_own_graph() {
        let code = QuantKind::TurboQuant { bits: 2 };
        let mut cosine = IndexContract::legacy_cosine(code, L);
        let mut mixed =
            IndexContract::with_defaults(Space::Dot, GraphKind::Vamana, Space::Cosine, code, L);
        // Both rerank the same `L` candidates: the cosine search asks for all
        // of them, the mixed one for ten.
        for c in [&mut cosine, &mut mixed] {
            c.rerank.mult = 1;
            c.rerank.floor = L;
        }
        let open = |dir: &std::path::Path| {
            DiskVamanaIndex::open_with_contract(dir, &mixed, Placement::default(), false).unwrap()
        };
        let tmp = tempfile::TempDir::new().unwrap();
        let queries: Vec<Vec<f32>> = (0..40).map(|q| row(1_000_000 + q)).collect();
        // What the walk of the cosine index finds, ranked by inner product.
        // Neither index seeds a walk from the queries before it: the two
        // return different rows, so their seeds would differ.
        let expected: Vec<Vec<(u64, f32)>> = {
            let mut idx = folded_with(tmp.path(), &cosine, row);
            idx.forget_entries();
            queries
                .iter()
                .map(|q| {
                    let mut found: Vec<(u64, f32)> = idx
                        .search(q, L as usize)
                        .unwrap()
                        .iter()
                        .map(|&(id, _)| (id, Space::Dot.similarity(q, &row(id))))
                        .collect();
                    assert_eq!(found.len(), L as usize);
                    found.sort_by(|a, b| b.1.total_cmp(&a.1));
                    found.truncate(10);
                    found
                })
                .collect()
        };
        let before = tier_cache_tags(tmp.path());
        let mut idx = open(tmp.path());
        idx.forget_entries();
        for (q, want) in queries.iter().zip(&expected) {
            assert_eq!(&idx.search(q, 10).unwrap(), want);
        }

        idx.set_auto_flush(false);
        idx.insert(0, &row(0)).unwrap();
        let job = idx.consolidate_begin().unwrap().expect("a row to fold");
        let built = job.build(tmp.path()).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        recall(&idx);
        drop(idx);
        recall(&open(tmp.path()));
        let after = tier_cache_tags(tmp.path());
        assert!(!before.is_empty() && !after.is_empty());
        assert!(
            after.iter().all(|t| before.contains(t)),
            "{before:?} {after:?}"
        );
    }

    /// The files say nothing of the space results are scored in, but they are
    /// a cosine graph or a dot one: a contract naming the other is refused.
    #[test]
    fn a_contract_naming_another_graph_space_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_contract(
            tmp.path(),
            DIM,
            &contract(),
            Placement::default(),
        )
        .unwrap();
        let mut c = contract();
        c.graph.space = Space::Cosine;
        let err = idx.apply_contract(&c).unwrap_err();
        assert!(err.to_string().contains("graph space"), "{err}");
    }

    /// The codes a dot index caches are not the codes a cosine open would
    /// build from the same rows, so the cache names the space it was built in.
    #[test]
    fn the_code_cache_is_bound_to_the_space() {
        let tmp = tempfile::TempDir::new().unwrap();
        drop(folded(tmp.path()));
        let wire = u32::from(QuantKind::TurboQuant { bits: 2 }.to_wire().unwrap());
        drop(
            DiskVamanaIndex::open_with_contract(
                tmp.path(),
                &contract(),
                Placement::default(),
                false,
            )
            .unwrap(),
        );
        let dot = tier_cache_tags(tmp.path());
        assert!(!dot.is_empty());
        assert!(dot.iter().all(|&t| t != wire), "{dot:?}");
        let cosine = IndexContract::legacy_cosine(QuantKind::TurboQuant { bits: 2 }, L);
        drop(
            DiskVamanaIndex::open_with_contract(tmp.path(), &cosine, Placement::default(), false)
                .unwrap(),
        );
        assert!(tier_cache_tags(tmp.path()).iter().all(|&t| t == wire));
    }

    /// The code and space every code cache under `dir` was written for.
    fn tier_cache_tags(dir: &std::path::Path) -> Vec<u32> {
        walkdir(dir)
            .into_iter()
            .filter(|p| p.file_name().is_some_and(|n| n == "tier.cache.bin"))
            .map(|p| {
                let b = std::fs::read(p).unwrap();
                u32::from_le_bytes(b[16..20].try_into().unwrap())
            })
            .collect()
    }

    fn walkdir(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walkdir(&p));
            } else {
                out.push(p);
            }
        }
        out
    }

    #[test]
    fn a_dot_graph_refuses_the_codes_it_cannot_serve_yet() {
        for code in [QuantKind::Int8, QuantKind::TurboQuant { bits: 1 }] {
            let mut c = contract();
            c.code = code;
            assert!(c.supported().is_err(), "{code:?}");
            c.graph.space = Space::Cosine;
            assert!(c.supported().is_ok(), "{code:?} over a cosine graph");
        }
        assert!(contract().supported().is_ok());
        let mut c = contract();
        c.code = QuantKind::TurboQuant { bits: 4 };
        assert!(c.supported().is_ok());
    }
}

/// A graph and codes built in L2, over rows whose lengths differ.
mod l2 {
    use crate::contract::{GraphKind, IndexContract};
    use crate::{DiskVamanaIndex, Placement, QuantKind, Space, VamanaConfig, VamanaIndex};

    const DIM: usize = 64;
    const L: u32 = 150;
    const N: u64 = 2000;

    /// A direction with a log-normal length, sigma 0.5.
    fn row(seed: u64) -> Vec<f32> {
        let v: Vec<f32> = (0..4)
            .flat_map(|part| super::row(seed * 4 + part))
            .collect();
        let u = |part: u64| (super::row(seed ^ (part << 40))[0] + 0.5).max(1e-6);
        let normal = (-2.0 * u(1).ln()).sqrt() * (std::f32::consts::TAU * u(2)).cos();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let len = (0.5 * normal).exp();
        v.iter().map(|x| x / norm * len).collect()
    }

    fn contract(code: QuantKind) -> IndexContract {
        IndexContract::with_defaults(Space::L2, GraphKind::Vamana, Space::L2, code, L)
    }

    fn folded(
        dir: &std::path::Path,
        c: &IndexContract,
        row: impl Fn(u64) -> Vec<f32>,
    ) -> DiskVamanaIndex {
        let mut idx =
            DiskVamanaIndex::create_empty_with_contract(dir, DIM, c, Placement::default()).unwrap();
        idx.set_auto_flush(false);
        for id in 0..N {
            idx.insert(id, &row(id)).unwrap();
        }
        let job = idx.consolidate_begin().unwrap().expect("rows to fold");
        let built = job.build(dir).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        idx
    }

    fn open(dir: &std::path::Path, c: &IndexContract) -> DiskVamanaIndex {
        DiskVamanaIndex::open_with_contract(dir, c, Placement::default(), false).unwrap()
    }

    /// A query as long as the rows are, each its own length.
    fn query(q: u64) -> Vec<f32> {
        row(1_000_000 + q)
    }

    fn exact(q: &[f32], rows: &[Vec<f32>]) -> Vec<u64> {
        let mut all: Vec<(f32, u64)> = (0u64..)
            .zip(rows)
            .map(|(id, v)| (Space::L2.similarity(q, v), id))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all[..10].iter().map(|x| x.1).collect()
    }

    /// Recall@10 against brute force, every score the row's own distance.
    fn recall(idx: &DiskVamanaIndex) -> f32 {
        let rows: Vec<Vec<f32>> = (0..N).map(row).collect();
        let mut hit = 0;
        for q in (0..60).map(query) {
            let want = exact(&q, &rows);
            let got = idx.search(&q, 10).unwrap();
            for &(id, score) in &got {
                assert_eq!(score, Space::L2.similarity(&q, &row(id)), "row {id}");
            }
            hit += got.iter().filter(|(id, _)| want.contains(id)).count();
        }
        hit as f32 / 600.0
    }

    fn caches(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .flat_map(|e| {
                let p = e.path();
                if p.is_dir() {
                    caches(&p)
                } else if p.file_name().is_some_and(|n| n == "tier.cache.bin") {
                    vec![p]
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    /// Built, read back from the cache, and rebuilt from a cache cut short or
    /// written under dot.
    #[test]
    fn an_l2_index_serves_the_nearest_rows_across_reopens() {
        for bits in [2, 4] {
            let c = contract(QuantKind::TurboQuant { bits });
            let tmp = tempfile::TempDir::new().unwrap();
            let idx = folded(tmp.path(), &c, row);
            let built = recall(&idx);
            assert!(built >= 0.95, "tq{bits} recall@10 {built}");
            drop(idx);
            assert_eq!(recall(&open(tmp.path(), &c)), built, "from the cache");

            let files = caches(tmp.path());
            assert!(!files.is_empty());
            for f in &files {
                let bytes = std::fs::read(f).unwrap();
                std::fs::write(f, &bytes[..bytes.len() - 100]).unwrap();
            }
            assert_eq!(recall(&open(tmp.path(), &c)), built, "cache cut short");

            let mut dot = c;
            (dot.space, dot.graph.space) = (Space::Dot, Space::Dot);
            drop(open(tmp.path(), &dot));
            assert_eq!(recall(&open(tmp.path(), &c)), built, "a dot cache");
        }
    }

    /// Unit rows lie in the same order by angle and by distance, and the two
    /// build distances differ by a factor the prune does not see.
    #[test]
    fn on_unit_rows_the_l2_graph_finds_what_the_cosine_one_does() {
        let data: Vec<f32> = (0..N)
            .flat_map(|id| Space::Cosine.prepare(&row(id)))
            .collect();
        let found = |space| {
            let config = VamanaConfig {
                space,
                ..Default::default()
            };
            let idx = VamanaIndex::build(data.clone(), (0..N).collect(), DIM, &config);
            let rows: Vec<Vec<f32>> = data.chunks_exact(DIM).map(<[f32]>::to_vec).collect();
            let hit: usize = (0..100)
                .map(|q| {
                    let q = Space::Cosine.prepare(&row(2_000_000 + q));
                    let want = exact(&q, &rows);
                    idx.search(&q, 10)
                        .iter()
                        .filter(|(id, _)| want.contains(id))
                        .count()
                })
                .sum();
            hit as f32 / 1000.0
        };
        let (l2, cos) = (found(Space::L2), found(Space::Cosine));
        assert!((l2 - cos).abs() <= 0.02, "l2 {l2}, cosine {cos}");
    }

    /// Equal rows lie at build distance zero from each other. The build is
    /// parallel and its graph approximate, so a copy may be missed now and
    /// then: every row is asked for, and nearly all copies must come back.
    #[test]
    fn an_l2_graph_over_repeated_rows_finds_the_copies() {
        let c = contract(QuantKind::TurboQuant { bits: 2 });
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = folded(tmp.path(), &c, |id| row(id % 250));
        let mut found = 0;
        for seed in 0..250 {
            for (id, score) in idx.search(&row(seed), 8).unwrap() {
                let copy = id % 250 == seed;
                assert_eq!(score == 0.0, copy, "row {id} for {seed}: {score}");
                found += usize::from(copy);
            }
        }
        assert!(found >= 1940, "{found} copies of 2000");
    }
}

/// What maintenance leaves behind is still served in the index's own space.
mod maintenance {
    use super::{DIM, row};
    use crate::contract::{GraphKind, IndexContract};
    use crate::{DiskVamanaIndex, Placement, QuantKind, Space};

    const BASE: u64 = 1000;
    const RUN: u64 = 300;
    const ROWS: u64 = BASE + 2 * RUN;

    /// A row whose length is unrelated to its direction.
    fn long_or_short(id: u64) -> Vec<f32> {
        let len = 0.5 + (id * 7 % 11) as f32 / 4.0;
        row(id).iter().map(|x| x * len).collect()
    }

    fn deleted(id: u64) -> bool {
        id.is_multiple_of(5)
    }

    /// Recall@10 against brute force over the rows not deleted, every score
    /// the row's own.
    fn recall(idx: &DiskVamanaIndex, space: Space) -> f32 {
        let mut hit = 0;
        for q in (0..60).map(|q| long_or_short(1_000_000 + q)) {
            let mut all: Vec<(f32, u64)> = (0..ROWS)
                .filter(|&id| !deleted(id))
                .map(|id| (space.similarity(&q, &long_or_short(id)), id))
                .collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            let got = idx.search(&q, 10).unwrap();
            assert_eq!(got.len(), 10);
            for &(id, score) in &got {
                assert!(!deleted(id), "row {id} was deleted");
                let own = space.similarity(&q, &long_or_short(id));
                assert!((score - own).abs() <= 1e-5 * own.abs().max(1.0), "row {id}");
            }
            hit += got
                .iter()
                .filter(|(id, _)| all[..10].iter().any(|x| x.1 == *id))
                .count();
        }
        hit as f32 / 600.0
    }

    #[test]
    fn a_delete_patch_and_a_runs_merge_keep_the_top_ten_in_every_space() {
        for space in [Space::Cosine, Space::Dot, Space::L2] {
            for bits in [2, 4] {
                let code = QuantKind::TurboQuant { bits };
                let c = IndexContract::with_defaults(space, GraphKind::Vamana, space, code, 100);
                let tmp = tempfile::TempDir::new().unwrap();
                let dir = tmp.path();
                let mut idx =
                    DiskVamanaIndex::create_empty_with_contract(dir, DIM, &c, Placement::default())
                        .unwrap();
                idx.set_auto_flush(false);
                for id in 0..BASE {
                    idx.insert(id, &long_or_short(id)).unwrap();
                }
                let built = idx
                    .consolidate_begin()
                    .unwrap()
                    .unwrap()
                    .build(dir)
                    .unwrap();
                idx.consolidate_finish(built).unwrap().expect_clean();
                for ids in [BASE..BASE + RUN, BASE + RUN..ROWS] {
                    for id in ids {
                        idx.insert(id, &long_or_short(id)).unwrap();
                    }
                    let built = idx.flush_begin().unwrap().unwrap().build(dir).unwrap();
                    idx.flush_finish(built).unwrap().expect_clean();
                }
                for id in (0..ROWS).filter(|&id| deleted(id)) {
                    idx.delete(id).unwrap();
                }

                let at = |step: &str, r: f32| {
                    assert!(r >= 0.95, "{space:?} tq{bits} {step}: recall@10 {r}");
                };
                at("deleted", recall(&idx, space));
                let built = idx
                    .delete_patch_begin()
                    .unwrap()
                    .unwrap()
                    .build(dir)
                    .unwrap();
                idx.delete_patch_finish(built).unwrap().expect_clean();
                assert_eq!(idx.base_dead_count(), 0);
                at("patched", recall(&idx, space));
                let built = idx.merge_runs_begin().unwrap().unwrap().build(dir).unwrap();
                idx.merge_runs_finish(built).unwrap().expect_clean();
                assert_eq!(idx.run_count(), 1);
                at("merged", recall(&idx, space));
                drop(idx);
                let idx = DiskVamanaIndex::open_with_contract(dir, &c, Placement::default(), false)
                    .unwrap();
                at("reopened", recall(&idx, space));
            }
        }
    }
}
