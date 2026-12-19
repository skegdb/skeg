// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a filtered search loses the neighbours it should have returned.
//!
//! A single recall number says how much was lost, never where, and the two
//! answers lead to opposite work. The filtered path narrows in stages, and
//! each one can drop a true neighbour for its own reason:
//!
//! | stage | question |
//! |---|---|
//! | filter | are the admitted ids exactly the ones the predicate allows? |
//! | shortlist | how many of the exact top-k survive the IVF narrowing? |
//! | tq2 select | how many of those reach the re-rank? |
//! | final | how many come back? |
//!
//! If the shortlist keeps 99,9% and the answer is 92%, a larger shortlist
//! buys nothing - the loss is downstream. If the shortlist keeps 92%, no
//! re-rank can recover what it already threw away. Only the stage-by-stage
//! measurement tells the two apart, and it is the difference between raising
//! a budget and changing the selection rule.
//!
//! Reported as a DISTRIBUTION, not a mean: an average of 0,97 over a thousand
//! queries is equally consistent with "every query loses a little" and with
//! "thirty queries are served badly", and those are different products.
//!
//! Heavy local data, `#[ignore]`, gated on env vars:
//!
//! ```sh
//! SKEG_CORPUS=/path/corpus.npy SKEG_QUERIES=/path/queries.npy \
//! SKEG_PHASE_QUERIES=1000 \
//!   cargo test -p skeg-vector --release --lib vamana::phase_cost::phase_cost_of_the_filtered_path -- --ignored --exact --nocapture
//! ```

use std::path::Path;

use ahash::{AHashMap, AHashSet};

use crate::QuantKind;

use super::{DiskVamanaIndex, SearchPlan, VamanaConfig, VamanaIndex};

const K: usize = 10;
/// The re-rank budget the measurement passes to the production path.
const RERANK: usize = 80;

pub(super) fn load_npy(path: &Path) -> (Vec<f32>, usize, usize) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&bytes[0..6], b"\x93NUMPY", "not a npy file");
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + hlen]).unwrap();
    assert!(header.contains("'<f4'"), "expected <f4, got {header}");
    let dims: Vec<usize> = header
        .split("'shape':")
        .nth(1)
        .unwrap()
        .trim_start()
        .trim_start_matches('(')
        .split(')')
        .next()
        .unwrap()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let (n, dim) = (dims[0], dims[1]);
    let off = 10 + hlen;
    let data = bytes[off..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (data, n, dim)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = na.sqrt() * nb.sqrt();
    if den == 0.0 { 0.0 } else { d / den }
}

/// Exact top-k over the matching ids, scored on the ORIGINAL f32 vectors.
/// This is the truth every stage below is compared against - not the walk's
/// answer, and not a quantised score.
fn exact_top_k(corpus: &[f32], dim: usize, q: &[f32], matches: &[u64], k: usize) -> Vec<u64> {
    let mut scored: Vec<(f32, u64)> = matches
        .iter()
        .map(|&id| {
            let row = id as usize * dim;
            (cosine(q, &corpus[row..row + dim]), id)
        })
        .collect();
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(_, id)| id).collect()
}

/// How many of `truth` appear in `got`.
fn kept(truth: &[u64], got: &[u64]) -> usize {
    truth.iter().filter(|id| got.contains(id)).count()
}

/// The shape of a per-query distribution: a mean hides the tail, and the tail
/// is what a user experiences.
struct Spread {
    mean: f64,
    p50: f64,
    p10: f64,
    worst: f64,
    below_90: usize,
}

fn spread(mut v: Vec<f64>) -> Spread {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Spread {
        mean: v.iter().sum::<f64>() / n as f64,
        p50: v[n / 2],
        p10: v[n / 10],
        worst: v[0],
        below_90: v.iter().filter(|&&x| x < 0.9).count(),
    }
}

impl std::fmt::Display for Spread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mean {:.4} p50 {:.4} p10 {:.4} worst {:.4} under-0.9 {}",
            self.mean, self.p50, self.p10, self.worst, self.below_90
        )
    }
}

/// `c` anchors taken as evenly spaced corpus rows.
fn anchors(corpus: &[f32], n: usize, dim: usize, c: usize) -> Vec<Vec<f32>> {
    (0..c)
        .map(|i| {
            let row = (i * n / c) * dim;
            corpus[row..row + dim].to_vec()
        })
        .collect()
}

/// Index of the anchor nearest to `v` (`far`: the farthest).
fn anchor_of(anchors: &[Vec<f32>], v: &[f32], far: bool) -> usize {
    let s = anchors.iter().map(|a| cosine(v, a));
    let best = if far {
        s.enumerate().min_by(|a, b| a.1.total_cmp(&b.1))
    } else {
        s.enumerate().max_by(|a, b| a.1.total_cmp(&b.1))
    };
    best.expect("at least one anchor").0
}

/// Which matching set a query is filtered by.
enum Pick {
    /// The same set for every query.
    Fixed,
    /// The anchor partition the query itself falls in: its neighbours are
    /// mostly admitted (correlated).
    Near,
    /// The partition farthest from the query: its neighbours are mostly
    /// refused, and the true top-k sits on the far edge of the admitted set
    /// (anticorrelated).
    Far,
}

struct Filter {
    name: String,
    sets: Vec<Vec<u64>>,
    /// `bitmaps[i][id]`: does `sets[i]` admit `id`. The O(1) predicate the
    /// walk is given, as the server's payload filter would be.
    bitmaps: Vec<Vec<bool>>,
    anchors: Vec<Vec<f32>>,
    pick: Pick,
}

impl Filter {
    fn new(
        name: String,
        sets: Vec<Vec<u64>>,
        anchors: Vec<Vec<f32>>,
        pick: Pick,
        n: usize,
    ) -> Self {
        let bitmaps = sets
            .iter()
            .map(|s| {
                let mut b = vec![false; n];
                for &id in s {
                    b[id as usize] = true;
                }
                b
            })
            .collect();
        Self {
            name,
            sets,
            bitmaps,
            anchors,
            pick,
        }
    }

    /// Which of `sets` a query is filtered by.
    fn pick(&self, q: &[f32]) -> usize {
        match self.pick {
            Pick::Fixed => 0,
            Pick::Near => anchor_of(&self.anchors, q, false),
            Pick::Far => anchor_of(&self.anchors, q, true),
        }
    }

    fn matches(&self, q: &[f32]) -> &[u64] {
        &self.sets[self.pick(q)]
    }
}

/// Uncorrelated (`id % c`), fixed-anchor, correlated and anticorrelated
/// filters, at cardinalities around and above the size where the router
/// engages (`scan_max`, 12.288 by default). A set below it is scanned
/// exactly and only measures the tq2 cut.
fn filters(corpus: &[f32], n: usize, dim: usize) -> Vec<Filter> {
    let mut out: Vec<Filter> = [2u64, 4, 6]
        .into_iter()
        .map(|c| {
            let set = (0..n as u64).filter(|&i| i % c == 0).collect();
            Filter::new(format!("id%{c}"), vec![set], Vec::new(), Pick::Fixed, n)
        })
        .collect();
    for c in [2usize, 4] {
        let a = anchors(corpus, n, dim, c);
        let mut sets = vec![Vec::new(); c];
        for i in 0..n {
            sets[anchor_of(&a, &corpus[i * dim..(i + 1) * dim], false)].push(i as u64);
        }
        if c == 2 {
            out.push(Filter::new(
                "anchor2 label0".into(),
                vec![sets[0].clone()],
                Vec::new(),
                Pick::Fixed,
                n,
            ));
        }
        for (pick, tag) in [(Pick::Near, "near"), (Pick::Far, "far")] {
            out.push(Filter::new(
                format!("anchor{c} {tag}"),
                sets.clone(),
                a.clone(),
                pick,
                n,
            ));
        }
    }
    out
}

/// The corpus, the held-out queries and a folded tq2 index over the corpus
/// with its IVF router. With `SKEG_PHASE_INDEX` the index lives in that
/// directory, built on first use and reopened after, so separate processes
/// measure one index and one router; otherwise `_tmp` owns it.
struct Fixture {
    corpus: Vec<f32>,
    n: usize,
    dim: usize,
    queries: Vec<f32>,
    q_used: usize,
    disk: DiskVamanaIndex,
    _tmp: Option<tempfile::TempDir>,
}

fn fixture() -> Fixture {
    fixture_with("SKEG_PHASE_INDEX", QuantKind::TurboQuant { bits: 2 })
}

/// A second handle on the same graph and router under another tier: the
/// directory named by `dir_env` holds links to the first index's files
/// (`vectors.bin`, `graph.vmn`, `ivf.bin`, `delta.log`, `corpus.fnv64`) and
/// its own tier cache, so opening it cannot rewrite the cache the first
/// handle maps. The digest check proves it is the same corpus.
fn fixture_with(dir_env: &str, tier: QuantKind) -> Fixture {
    let Ok(corpus_path) = std::env::var("SKEG_CORPUS") else {
        panic!("set SKEG_CORPUS and SKEG_QUERIES");
    };
    let queries_path = std::env::var("SKEG_QUERIES").expect("set SKEG_QUERIES too");
    let (corpus, n, dim) = load_npy(Path::new(&corpus_path));
    let (queries, nq, qdim) = load_npy(Path::new(&queries_path));
    assert_eq!(dim, qdim, "corpus and queries must come from one model");
    let q_used: usize = std::env::var("SKEG_PHASE_QUERIES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200)
        .min(nq);
    println!("corpus={n} dim={dim} queries={q_used}");

    let (dir, tmp) = if let Ok(d) = std::env::var(dir_env) {
        (std::path::PathBuf::from(d), None)
    } else {
        let t = tempfile::TempDir::new().unwrap();
        (t.path().to_path_buf(), Some(t))
    };
    let fresh = std::fs::read_dir(&dir).map_or(true, |mut d| d.next().is_none());
    // A reused index must be THIS corpus's: the row count alone would accept
    // any 100k-row file, and every number after would describe two corpora.
    let digest = format!("{:016x} {n} {dim}\n", fnv64(&corpus));
    let digest_path = dir.join("corpus.fnv64");
    if fresh {
        std::fs::create_dir_all(&dir).unwrap();
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(corpus.clone(), ids, dim, &VamanaConfig::default());
        index.save(&dir).unwrap();
        std::fs::write(&digest_path, &digest).unwrap();
    } else {
        let stored = std::fs::read_to_string(&digest_path).unwrap_or_else(|e| {
            panic!(
                "{}: {e}; an index without a digest is not reused",
                digest_path.display()
            )
        });
        assert_eq!(
            stored,
            digest,
            "{} was built from a different corpus",
            dir.display()
        );
    }
    let mut disk = DiskVamanaIndex::open_with_tier(&dir, tier).expect("open");
    assert_eq!(
        disk.live_count,
        n,
        "{} holds a different corpus",
        dir.display()
    );
    if disk.ivf.is_none() && disk.wants_ivf() {
        disk.build_ivf(0, 8).unwrap().expect_clean();
    }
    println!(
        "index {} ({}, tier {tier:?})",
        dir.display(),
        if fresh { "built" } else { "reopened" }
    );
    Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp: tmp,
    }
}

/// The index and the queries only, no f32 corpus in the process: for the
/// benches whose memory is the measurement. The index directory's digest
/// file must match `expected_digest` (written by the export that produced
/// the inputs), so the inputs and the index come from one corpus.
fn index_only(expected_digest: &str) -> (Vec<f32>, usize, usize, DiskVamanaIndex) {
    let dir =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_INDEX").expect("SKEG_PHASE_INDEX"));
    let stored = std::fs::read_to_string(dir.join("corpus.fnv64")).expect("index digest");
    assert_eq!(
        stored.trim(),
        expected_digest.trim(),
        "index digest differs from the export's"
    );
    let (queries, nq, dim) = load_npy(Path::new(
        &std::env::var("SKEG_QUERIES").expect("SKEG_QUERIES"),
    ));
    let disk =
        DiskVamanaIndex::open_with_tier(&dir, QuantKind::TurboQuant { bits: 2 }).expect("open");
    assert!(disk.ivf.is_some(), "the index must carry its router");
    (queries, nq, dim, disk)
}

#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn phase_cost_of_the_filtered_path() {
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    let router_cells = disk.ivf.as_ref().map_or(0, |r| r.n_cells());
    println!(
        "ivf cells={router_cells} shortlist={}\n",
        super::search::shortlist()
    );

    for filter in filters(&corpus, n, dim) {
        let name = &filter.name;
        let (mut short_cov, mut tq_cov, mut final_cov) = (Vec::new(), Vec::new(), Vec::new());
        let (mut short_len, mut s_len, mut routed) = (Vec::new(), Vec::new(), 0usize);
        // Lost neighbours by cell distance past the cut: in the truncated
        // cell, 1, 2-3, 4-10 and 11+ cells further.
        let (mut attr, mut cut_rank) = ([0usize; 5], Vec::new());
        // Rows needed to take every cell holding a true neighbour, whole,
        // under three cell orders, as a multiple of the budget; and the
        // mean S-rows per cell, over all S-cells and over those before the
        // cut. See `cover_rows`.
        let (mut by_centroid, mut by_matches, mut oracle) = (Vec::new(), Vec::new(), Vec::new());
        let (mut cell_rows_all, mut cell_rows_cut, mut truth_cells) =
            (Vec::new(), Vec::new(), Vec::new());
        let mut match_centroids: std::collections::HashMap<usize, ahash::AHashMap<u32, Vec<f32>>> =
            std::collections::HashMap::new();
        for qi in 0..q_used {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let matches = filter.matches(q);
            s_len.push(matches.len());
            let truth = exact_top_k(&corpus, dim, q, matches, K);

            // Stage 4 first: what production returns, and which plan it
            // chose. Below the crossover it scans all of S, so the replay
            // must not narrow there.
            let (hits, st) = disk
                .search_filtered_hybrid_stats(q, matches, K, RERANK)
                .expect("search");
            let routed_q = st.is_some_and(|s| s.plan == SearchPlan::IvfRoute);
            routed += usize::from(routed_q);
            let got: Vec<u64> = hits.into_iter().map(|(id, _)| id).collect();

            // Stage 2: what the IVF narrowing keeps, measured on the router
            // itself rather than inferred from the answer.
            let rows: Vec<u64> = matches
                .iter()
                .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                .collect();
            let short_rows = if routed_q {
                disk.ivf.as_ref().expect("a router").probe(
                    &normalise(q),
                    &rows,
                    super::search::shortlist().max(RERANK),
                )
            } else {
                rows.clone()
            };
            let short_ids: Vec<u64> = short_rows
                .iter()
                .map(|&r| disk.base.ids[r as usize])
                .collect();
            short_len.push(short_ids.len() as f64);

            // Where the shortlist's losses sit: in the cell the budget cut
            // through (the within-cell order decided), or in a cell the
            // probe never reached (the cell ranking decided). Different
            // fixes: select better inside a cell, or visit more cells.
            if routed_q {
                let router = disk.ivf.as_ref().expect("a router");
                let (by_cell, cells) = router.ranked_cells(&normalise(q), &rows);
                let budget = super::search::shortlist().max(RERANK);
                let (mut sum, mut cut) = (0usize, cells.len());
                for (r, c) in cells.iter().enumerate() {
                    sum += by_cell[c].len();
                    if sum >= budget {
                        cut = r;
                        break;
                    }
                }
                cut_rank.push(cut as f64);
                let mut lost = 0usize;
                for id in truth.iter().filter(|id| !short_ids.contains(id)) {
                    lost += 1;
                    let row = u64::from(disk.base.id_to_main_row[id]);
                    let r = cells
                        .iter()
                        .position(|&c| c == router.cell_of_row(row))
                        .expect("a match's cell is ranked");
                    assert!(
                        r >= cut,
                        "{name} query {qi}: lost a neighbour from a fully visited cell"
                    );
                    match r - cut {
                        0 => attr[0] += 1,
                        1 => attr[1] += 1,
                        2..=3 => attr[2] += 1,
                        4..=10 => attr[3] += 1,
                        _ => attr[4] += 1,
                    }
                }
                assert_eq!(lost, K - kept(&truth, &short_ids));

                let tcells: ahash::AHashSet<u32> = truth
                    .iter()
                    .map(|id| router.cell_of_row(u64::from(disk.base.id_to_main_row[id])))
                    .collect();
                let subc = match_centroids
                    .entry(matches.as_ptr() as usize)
                    .or_insert_with(|| match_centroids_of(&by_cell, &corpus, dim, &disk.base.ids));
                let qn = normalise(q);
                let mut by_sub: Vec<(f32, u32)> =
                    cells.iter().map(|&c| (cosine(&qn, &subc[&c]), c)).collect();
                by_sub.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let by_sub: Vec<u32> = by_sub.into_iter().map(|(_, c)| c).collect();
                let b = budget as f64;
                by_centroid.push(cover_rows(&cells, &by_cell, &tcells) as f64 / b);
                by_matches.push(cover_rows(&by_sub, &by_cell, &tcells) as f64 / b);
                oracle.push(tcells.iter().map(|c| by_cell[c].len()).sum::<usize>() as f64 / b);
                cell_rows_all.push(rows.len() as f64 / cells.len() as f64);
                cell_rows_cut.push(sum as f64 / (cut + 1) as f64);
                truth_cells.push(tcells.len() as f64);
            }
            short_cov.push(kept(&truth, &short_ids) as f64 / K as f64);

            // Stage 3: the tq2 selection the re-rank is fed from, replayed
            // with the same quantiser and the same cut as the production
            // scorer on a folded index. `keep_best` decides ties by row, so
            // the set does not depend on the order the probe gathered in.
            let code = disk.base.quant.quantize_query(q);
            #[allow(clippy::cast_possible_truncation)] // rows come from base
            let mut cand: Vec<(i32, super::VecId)> = short_rows
                .iter()
                .map(|&r| {
                    (
                        disk.base.quant.proxy_rescore(r as usize, &code),
                        r as super::VecId,
                    )
                })
                .collect();
            super::keep_best(&mut cand, RERANK.max(K));
            let tq_ids: Vec<u64> = cand
                .iter()
                .map(|&(_, r)| disk.base.ids[r as usize])
                .collect();
            tq_cov.push(kept(&truth, &tq_ids) as f64 / K as f64);

            // The re-rank only reorders what the cut kept, so every final id
            // must be a replayed candidate; one that is not means the replay
            // measured a different set than production re-ranked.
            for id in &got {
                assert!(
                    tq_ids.contains(id),
                    "{name} query {qi}: final id {id} outside the replayed tq2 set"
                );
            }
            final_cov.push(kept(&truth, &got) as f64 / K as f64);
        }
        let avg_short = short_len.iter().sum::<f64>() / short_len.len() as f64;
        let (s_min, s_max) = (s_len.iter().min().unwrap(), s_len.iter().max().unwrap());
        let s_mean = s_len.iter().sum::<usize>() / s_len.len();
        println!(
            "{name} |S| min {s_min} mean {s_mean} max {s_max} routed {routed}/{q_used} shortlist_len~{avg_short:.0}"
        );
        println!("  after IVF shortlist : {}", spread(short_cov));
        if !cut_rank.is_empty() {
            let lost: usize = attr.iter().sum();
            println!(
                "    lost {lost}: truncated cell {} | +1 {} | +2-3 {} | +4-10 {} | +11.. {}   (cut at cell rank ~{:.1})",
                attr[0],
                attr[1],
                attr[2],
                attr[3],
                attr[4],
                cut_rank.iter().sum::<f64>() / cut_rank.len() as f64,
            );
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            println!(
                "    rows to cover all {K} truth cells, x budget:  centroid {}  |  match-centroid {}  |  oracle {}",
                cover_line(by_centroid.clone()),
                cover_line(by_matches.clone()),
                cover_line(oracle.clone()),
            );
            println!(
                "    S-rows per cell: all S-cells ~{:.0}, cells up to the cut ~{:.0}; truth spans ~{:.1} cells",
                mean(&cell_rows_all),
                mean(&cell_rows_cut),
                mean(&truth_cells),
            );
        }
        println!("  after tq2 select    : {}", spread(tq_cov));
        println!("  final answer        : {}\n", spread(final_cov));
    }
}

/// Latency of the PRODUCTION filtered search at the shortlist budget in
/// force, and nothing else: match sets are resolved before the clock starts,
/// and no ground truth or replay runs in this process. Recall comes from
/// `phase_cost_of_the_filtered_path`, on the same index and queries.
///
/// `shortlist()` is read once per process, so each budget is its own
/// process; the driver interleaves them across repetitions:
///
/// ```sh
/// for rep in 0 1 2; do for B in $(rotate $rep 4096 8192 12288); do
///   SKEG_HYBRID_SHORTLIST=$B SKEG_PHASE_INDEX=.. SKEG_CORPUS=.. SKEG_QUERIES=.. \
///   SKEG_PHASE_QUERIES=1000 SKEG_BENCH_PASSES=5 SKEG_BENCH_THREADS=1 \
///     cargo test -p skeg-vector --release --lib vamana::phase_cost::production_latency -- --ignored --exact --nocapture
/// done; done
/// ```
///
/// One pass over the queries warms up and is discarded; `SKEG_BENCH_PASSES`
/// passes are timed. `SKEG_BENCH_THREADS` searches run concurrently, each
/// thread taking every T-th query; latency is per call, throughput is calls
/// over wall time of the timed passes.
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn production_latency() {
    use std::time::Instant;

    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let passes = env("SKEG_BENCH_PASSES", 5);
    let threads = env("SKEG_BENCH_THREADS", 1).max(1);
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    let budget = super::search::shortlist();
    println!(
        "shortlist={budget} passes={passes} threads={threads} warmup=1 pass; \
         every pass replays the same {q_used} queries in the same order\n"
    );

    for filter in filters(&corpus, n, dim) {
        let sets: Vec<&[u64]> = (0..q_used)
            .map(|qi| filter.matches(&queries[qi * dim..(qi + 1) * dim]))
            .collect();
        // Per call: nanoseconds, then the work the planner reported
        // (candidates scored, f32 rows re-ranked, routed or not).
        type Sample = (u64, u64, u64, bool);
        let run = |timed: bool| -> (Vec<Sample>, f64) {
            let t0 = Instant::now();
            let per_thread: Vec<Vec<Sample>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        let (disk, sets, queries) = (&disk, &sets, &queries);
                        s.spawn(move || {
                            let mut ns = Vec::new();
                            for qi in (t..q_used).step_by(threads) {
                                let q = &queries[qi * dim..(qi + 1) * dim];
                                // `search_filtered_hybrid` is this call minus
                                // the stats; timing it keeps the work beside
                                // the latency it cost.
                                let t = Instant::now();
                                let (hits, st) = disk
                                    .search_filtered_hybrid_stats(q, sets[qi], K, RERANK)
                                    .expect("search");
                                let el = t.elapsed().as_nanos() as u64;
                                std::hint::black_box(hits);
                                let st = st.unwrap_or_default();
                                ns.push((
                                    el,
                                    st.candidates,
                                    st.rerank_reads,
                                    st.plan == SearchPlan::IvfRoute,
                                ));
                            }
                            ns
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let wall = t0.elapsed().as_secs_f64();
            (
                if timed {
                    per_thread.concat()
                } else {
                    Vec::new()
                },
                wall,
            )
        };
        run(false);
        let (mut ns, mut wall) = (Vec::new(), 0.0);
        for _ in 0..passes {
            let (v, w) = run(true);
            ns.extend(v);
            wall += w;
        }
        // Percentiles per plan as well as over all calls: a plan taken by a
        // few percent of the calls can own the combined tail by itself.
        let s_mean = sets.iter().map(|s| s.len()).sum::<usize>() / sets.len();
        println!(
            "{:<15} |S|~{s_mean:<6} {:.0} qps",
            filter.name,
            ns.len() as f64 / wall
        );
        for (label, keep) in [("all", None), ("route", Some(true)), ("scan", Some(false))] {
            let group: Vec<&Sample> = ns
                .iter()
                .filter(|s| keep.is_none_or(|k| s.3 == k))
                .collect();
            if group.is_empty() {
                continue;
            }
            let m = group.len() as f64;
            let cand = group.iter().map(|s| s.1).sum::<u64>() as f64 / m;
            let reads = group.iter().map(|s| s.2).sum::<u64>() as f64 / m;
            let mut t: Vec<u64> = group.iter().map(|s| s.0).collect();
            t.sort_unstable();
            let pct = |p: f64| t[((t.len() - 1) as f64 * p).round() as usize] as f64 / 1e6;
            println!(
                "  {label:<5} n={:<5} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms  cand~{cand:.0} reads~{reads:.0}",
                t.len(),
                pct(0.50),
                pct(0.95),
                pct(0.99),
                pct(1.0),
            );
        }
    }
}

/// Rows gathered, taking whole cells in `order`, until every cell in
/// `truth` is in: the budget that order needs to lose no true neighbour.
/// Whole cells on purpose - the within-cell cut is measured separately
/// (the truncated-cell count), and this isolates the cell order.
///
/// Read against the budget: the oracle (only the truth cells) is the least
/// any order can need, so an oracle above 1 means cell SIZE defeats the row
/// budget whatever the order; the centroid order far above the oracle means
/// the ORDER is the loss; the match-centroid order close to the oracle
/// means the cell centroid misleads because the matches sit elsewhere in
/// the cell than the cell's bulk.
fn cover_rows(
    order: &[u32],
    by_cell: &ahash::AHashMap<u32, Vec<u64>>,
    truth: &ahash::AHashSet<u32>,
) -> usize {
    let (mut rows, mut left) = (0usize, truth.len());
    for c in order {
        if left == 0 {
            break;
        }
        rows += by_cell[c].len();
        if truth.contains(c) {
            left -= 1;
        }
    }
    rows
}

/// Per cell, the mean of the matching vectors it holds (not of the cell).
fn match_centroids_of(
    by_cell: &ahash::AHashMap<u32, Vec<u64>>,
    corpus: &[f32],
    dim: usize,
    ids: &[u64],
) -> ahash::AHashMap<u32, Vec<f32>> {
    by_cell
        .iter()
        .map(|(&c, rows)| {
            let mut m = vec![0.0f32; dim];
            for &r in rows {
                let id = ids[r as usize] as usize;
                for (a, x) in m.iter_mut().zip(&corpus[id * dim..(id + 1) * dim]) {
                    *a += x;
                }
            }
            (c, m)
        })
        .collect()
}

/// p50 and p90 of a cover ratio, and the share of queries it fits the budget.
fn cover_line(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let fits = v.iter().filter(|&&x| x <= 1.0).count();
    format!(
        "p50 {:.2} p90 {:.2} fits {:.0}%",
        v[n / 2],
        v[n * 9 / 10],
        fits as f64 * 100.0 / n as f64
    )
}

/// FNV-1a over the corpus bytes: identity of a fixture, not a security hash.
pub(super) fn fnv64(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in v {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// What one gated walk cost, counted in the replay: every proxy distance,
/// every node expanded (unique across the two walks), every predicate call
/// (admit gate and re-rank), the routing work that picked the seeds (one
/// id -> row lookup per match, one centroid cosine per S-cell), and the
/// f32 rows read.
#[derive(Default, Clone, Copy)]
struct Work {
    proxy: u64,
    visited: u64,
    pred: u64,
    map: u64,
    cells: u64,
    reads: u64,
}

/// The engine's SPARSE filtered plan on a folded base segment, step for
/// step (`search_inner`, runs and delta empty): an admit-gated walk from
/// the medoid and the seeds, a plain walk from the medoid, the union ranked
/// by proxy, then a bounded f32 re-rank that applies the filter. Returns
/// the hits and the work. The caller checks the hits against the
/// production call on every query: a replay that answers differently is
/// counting some other walk.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn replay_gated_walk(
    disk: &DiskVamanaIndex,
    q: &[f32],
    l: usize,
    admits: &[bool],
    seeds: &[u64],
    k: usize,
    rerank: usize,
    work: &mut Work,
) -> Vec<u64> {
    use std::cell::Cell;

    use smallvec::SmallVec;

    use crate::visited::VisitedBitset;

    use super::build::greedy_search;
    use super::{MAX_R, VecId};

    let seg = &disk.base;
    let qn = crate::Space::Cosine.prepare(q);
    let code = seg.quant.quantize_query_with_mode(&qn, None);
    assert!(!code.is_tq1_hybrid(), "the replay skips the hybrid rescore");
    let list_size = l.max(k).saturating_mul(4).min(seg.main_n as usize);
    let mut visited = VisitedBitset::new(seg.main_n as usize);
    let mut seen = VisitedBitset::new(seg.main_n as usize);
    let mut seed_rows: Vec<VecId> = vec![seg.medoid];
    for id in seeds {
        if let Some(&r) = seg.id_to_main_row.get(id)
            && !disk.tombstones.contains_key(id)
        {
            seed_rows.push(r);
        }
    }
    let (proxy_n, pred_n) = (Cell::new(0u64), Cell::new(0u64));
    let dist = |id: VecId| -> f32 {
        proxy_n.set(proxy_n.get() + 1);
        -(seg.quant.proxy(id as usize, &code) as f32)
    };
    let nbrs = |id: VecId| -> SmallVec<[VecId; MAX_R]> {
        seg.nodes[id as usize].slice().iter().copied().collect()
    };
    let live = |id: u64| {
        !disk.tombstones.contains_key(&id)
            && !disk.delta.contains_key(&id)
            && !disk.flushing.contains_key(&id)
    };
    let admit = |row: VecId| -> bool {
        pred_n.set(pred_n.get() + 1);
        let id = seg.ids[row as usize];
        live(id) && admits[id as usize]
    };
    let mut trace: Vec<VecId> = Vec::new();
    let mut cand: Vec<(f32, VecId)> = Vec::new();
    cand.extend(
        greedy_search(
            &seed_rows,
            list_size,
            None,
            dist,
            nbrs,
            Some(&admit),
            &mut visited,
            &mut seen,
            Some(&mut trace),
        )
        .iter(),
    );
    cand.extend(
        greedy_search(
            &[seg.medoid],
            list_size,
            None,
            dist,
            nbrs,
            None,
            &mut visited,
            &mut seen,
            Some(&mut trace),
        )
        .iter(),
    );
    let unique: ahash::AHashSet<VecId> = trace.iter().copied().collect();
    cand.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut reads = 0usize;
    let mut reranked: ahash::AHashSet<u64> = ahash::AHashSet::new();
    let mut scored: Vec<(f32, u64)> = Vec::new();
    for (_, row) in cand {
        if reads >= rerank {
            break;
        }
        let id = seg.ids[row as usize];
        if !live(id) {
            continue;
        }
        pred_n.set(pred_n.get() + 1);
        if !admits[id as usize] || !reranked.insert(id) {
            continue;
        }
        let v = disk.read_vector(seg, row).expect("re-rank read");
        reads += 1;
        scored.push((skeg_simd::cosine_f32(q, &v), id));
    }
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(k);
    work.proxy += proxy_n.get();
    work.visited += unique.len() as u64;
    work.pred += pred_n.get();
    work.reads += reads as u64;
    scored.into_iter().map(|(_, id)| id).collect()
}

/// One way of answering a filtered query in the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// The production routed path, at the process's shortlist budget.
    Ivf,
    /// The filtered graph walk from the medoid, search list `l`.
    Walk { l: usize },
    /// An IVF probe with a budget of `seeds` rows picks the walk's entry
    /// points among the matches; the walk (list `l`) starts from them and
    /// the medoid, and may leave the shortlist through the graph's edges.
    Seeded { seeds: usize, l: usize },
    /// The walk with its SPARSE plan forced (selectivity reported as 0): an
    /// admit-gated walk that keeps only matching nodes in its list, plus the
    /// plain walk, the list widened 4x. The plan the engine would pick for a
    /// filter under 10% of the rows, run here on denser filters because the
    /// dense plan's list evicts far-away matches - and any seed among them.
    Gated { l: usize },
    /// `Seeded` on the gated plan: the seeds stay in the list.
    GatedSeeded { seeds: usize, l: usize },
}

impl std::fmt::Display for Arm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ivf => write!(f, "ivf"),
            Self::Walk { l } => write!(f, "walk:{l}"),
            Self::Seeded { seeds, l } => write!(f, "seeded:{seeds}/{l}"),
            Self::Gated { l } => write!(f, "gated:{l}"),
            Self::GatedSeeded { seeds, l } => write!(f, "gseeded:{seeds}/{l}"),
        }
    }
}

/// `ivf`, `walk:<l>`, `seeded:<seeds>/<l>`, `gated:<l>`, `gseeded:<seeds>/<l>`,
/// comma-separated.
fn parse_arms(s: &str) -> Vec<Arm> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            let num = |x: &str| {
                x.parse::<usize>()
                    .unwrap_or_else(|_| panic!("SKEG_PHASE_ARMS: bad number in {t:?}"))
            };
            match t.split_once(':') {
                None if t == "ivf" => Arm::Ivf,
                Some(("walk", l)) => Arm::Walk { l: num(l) },
                Some(("gated", l)) => Arm::Gated { l: num(l) },
                Some((kind @ ("seeded" | "gseeded"), r)) => {
                    let (s, l) = r
                        .split_once('/')
                        .unwrap_or_else(|| panic!("SKEG_PHASE_ARMS: {t:?} wants seeds/l"));
                    let (seeds, l) = (num(s), num(l));
                    if kind == "seeded" {
                        Arm::Seeded { seeds, l }
                    } else {
                        Arm::GatedSeeded { seeds, l }
                    }
                }
                _ => panic!("SKEG_PHASE_ARMS: unknown arm {t:?}"),
            }
        })
        .collect()
}

#[test]
fn arms_parse_and_print_round_trip() {
    let arms = parse_arms("ivf, walk:100,seeded:256/200,gated:50,gseeded:64/100");
    assert_eq!(
        arms,
        [
            Arm::Ivf,
            Arm::Walk { l: 100 },
            Arm::Seeded { seeds: 256, l: 200 },
            Arm::Gated { l: 50 },
            Arm::GatedSeeded { seeds: 64, l: 100 },
        ]
    );
    let printed: Vec<String> = arms.iter().map(ToString::to_string).collect();
    assert_eq!(parse_arms(&printed.join(",")), arms);
}

/// Three ways to answer a filtered query on one index, one truth and one
/// re-rank budget: the routed IVF path, the filtered graph walk, and the
/// walk started from IVF-picked seeds. Quality first - recall per query
/// and its tail - with the work each path reported beside it. Wall time
/// per call is informational: this is not the latency bench.
///
/// Work, in one set of units for the router path and the gated walks
/// (`Work`): `proxy` distances evaluated, `visited` unique nodes expanded,
/// `pred` predicate calls, `map` id -> row lookups and `cells` centroid
/// cosines spent picking seeds (or routing), `reads` f32 rows. The gated
/// walks' counts come from a replay of the engine's plan (`replay_gated_walk`)
/// asserted equal to the production answer on every query; the engine-
/// planned walks report only what the engine's stats carry. `seed` is the
/// probe that picked the seeds, included in `total`. `short` counts queries
/// answered with fewer than k ids. A `policy(...)` row composes the
/// production path on the queries its planner scanned with a seeded walk
/// on the queries it routed.
///
/// The walk's DENSE plan (selectivity >= 0,10) filters at the re-rank
/// only, so its f32 reads are bounded by the pool the list leaves after
/// the filter, about `l * selectivity`, not by the re-rank budget: the
/// `reads` column says which bound was in force.
///
/// Refuses to run with the entry cache on: it carries one query's winners
/// into the next query's seeds, across arms.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_HYBRID_SHORTLIST=4096 SKEG_PHASE_INDEX=.. \
/// SKEG_CORPUS=.. SKEG_QUERIES=.. SKEG_PHASE_QUERIES=1000 \
/// SKEG_PHASE_ARMS=ivf,walk:100,seeded:256/100 \
///   cargo test -p skeg-vector --release --lib vamana::phase_cost::strategy_comparison -- --ignored --exact --nocapture
/// ```
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn strategy_comparison() {
    use std::cell::Cell;
    use std::time::Instant;

    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    assert!(
        disk.entry_cache.is_none(),
        "set SKEG_ENTRY_CACHE=0: the entry cache seeds one query from another"
    );
    let arms = parse_arms(
        &std::env::var("SKEG_PHASE_ARMS").unwrap_or_else(|_| {
            "ivf,gseeded:1024/100,gseeded:2048/100,gseeded:4096/100,gseeded:1024/200,gseeded:2048/200,gseeded:256/400,gseeded:1024/400".into()
        }),
    );
    let router = disk.ivf.as_ref().expect("a router");
    println!(
        "k={K} rerank={RERANK} shortlist={} index L={} R={} arms={}\n",
        super::search::shortlist(),
        disk.l_search,
        disk.max_degree(),
        arms.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
    );

    for filter in filters(&corpus, n, dim) {
        let picks: Vec<usize> = (0..q_used)
            .map(|qi| filter.pick(&queries[qi * dim..(qi + 1) * dim]))
            .collect();
        let truths: Vec<Vec<u64>> = (0..q_used)
            .map(|qi| {
                exact_top_k(
                    &corpus,
                    dim,
                    &queries[qi * dim..(qi + 1) * dim],
                    &filter.sets[picks[qi]],
                    K,
                )
            })
            .collect();
        let s_mean = picks.iter().map(|&i| filter.sets[i].len()).sum::<usize>() / q_used;
        println!("{} |S|~{s_mean}", filter.name);
        // Per arm and per query: recall and wall time, so a POLICY row (the
        // production path where its planner scans, the walk where it
        // routes) can be composed from the same calls. `routed` per query
        // comes from the ivf arm.
        let mut per_query: Vec<(Vec<f64>, Vec<u64>)> = Vec::new();
        let mut routed_q: Vec<bool> = vec![false; q_used];
        for &arm in &arms {
            let mut recall = Vec::with_capacity(q_used);
            let mut ns_q = Vec::with_capacity(q_used);
            let (mut expanded, mut cand, mut reads, mut pred_calls, mut routed) =
                (0u64, 0u64, 0u64, 0u64, 0usize);
            let mut short = 0usize;
            let mut work = Work::default();
            let replayed = matches!(arm, Arm::Gated { .. } | Arm::GatedSeeded { .. });
            let (mut seed_ns, mut total_ns) = (0u64, 0u64);
            for qi in 0..q_used {
                let q = &queries[qi * dim..(qi + 1) * dim];
                let matches = &filter.sets[picks[qi]];
                let bitmap = &filter.bitmaps[picks[qi]];
                let calls = Cell::new(0u64);
                let pred = |id: u64| {
                    calls.set(calls.get() + 1);
                    bitmap[id as usize]
                };
                #[allow(clippy::cast_precision_loss)]
                let sel = matches.len() as f32 / disk.live_count as f32;
                let t0 = Instant::now();
                let mut this_seed_ns = 0u64;
                // `sel` is the walk planner's only input besides the budget
                // it is overridden on; 0 forces the sparse (gated) plan.
                let pick_seeds = |seeds: usize| -> Vec<u64> {
                    let rows: Vec<u64> = matches
                        .iter()
                        .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                        .collect();
                    router
                        .probe(&normalise(q), &rows, seeds)
                        .iter()
                        .map(|&r| disk.base.ids[r as usize])
                        .collect()
                };
                let (hits, st) = match arm {
                    Arm::Ivf => disk
                        .search_filtered_hybrid_stats(q, matches, K, RERANK)
                        .expect("ivf"),
                    Arm::Walk { l } => disk
                        .search_filtered_stats(q, K, l, &pred, &[], sel, RERANK)
                        .expect("walk"),
                    Arm::Gated { l } => disk
                        .search_filtered_stats(q, K, l, &pred, &[], 0.0, RERANK)
                        .expect("gated"),
                    Arm::Seeded { seeds, l } | Arm::GatedSeeded { seeds, l } => {
                        let ts = Instant::now();
                        let seed_ids = pick_seeds(seeds);
                        this_seed_ns = ts.elapsed().as_nanos() as u64;
                        let plan_sel = if matches!(arm, Arm::Gated { .. } | Arm::GatedSeeded { .. })
                        {
                            0.0
                        } else {
                            sel
                        };
                        disk.search_filtered_stats(q, K, l, &pred, &seed_ids, plan_sel, RERANK)
                            .expect("seeded walk")
                    }
                };
                let el = t0.elapsed().as_nanos() as u64;
                total_ns += el;
                ns_q.push(el);
                seed_ns += this_seed_ns;
                let got: Vec<u64> = hits.iter().map(|h| h.0).collect();
                // Outside the clock: the replay that counts the work, held
                // to the production answer.
                if replayed {
                    let (seeds, l) = match arm {
                        Arm::Gated { l } => (0, l),
                        Arm::GatedSeeded { seeds, l } => (seeds, l),
                        _ => unreachable!(),
                    };
                    let rows: Vec<u64> = matches
                        .iter()
                        .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                        .collect();
                    let seed_ids: Vec<u64> = if seeds == 0 {
                        Vec::new()
                    } else {
                        work.map += rows.len() as u64;
                        work.cells += router.ranked_cells(&normalise(q), &rows).1.len() as u64;
                        router
                            .probe(&normalise(q), &rows, seeds)
                            .iter()
                            .map(|&r| disk.base.ids[r as usize])
                            .collect()
                    };
                    let again =
                        replay_gated_walk(&disk, q, l, bitmap, &seed_ids, K, RERANK, &mut work);
                    let (a, b): (ahash::AHashSet<u64>, ahash::AHashSet<u64>) = (
                        got.iter().copied().collect(),
                        again.iter().copied().collect(),
                    );
                    assert_eq!(
                        a, b,
                        "{arm} {} query {qi}: replay answers differently from production",
                        filter.name
                    );
                }
                // The contract every arm must meet before its recall counts.
                // Fewer than k results is not a violation - the walk promises
                // only that what it returns matches - but it is a miss, and
                // is counted as one: recall over `want_len`, and `short`.
                let want_len = K.min(matches.len());
                assert!(
                    got.len() <= want_len,
                    "{arm} {} query {qi}: more than k results",
                    filter.name
                );
                short += usize::from(got.len() < want_len);
                let uniq: ahash::AHashSet<u64> = got.iter().copied().collect();
                assert_eq!(
                    uniq.len(),
                    got.len(),
                    "{arm} {} query {qi}: duplicate id",
                    filter.name
                );
                for id in &got {
                    assert!(
                        bitmap[*id as usize],
                        "{arm} {} query {qi}: id {id} fails the filter",
                        filter.name
                    );
                }
                let st = st.unwrap_or_default();
                recall.push(kept(&truths[qi], &got) as f64 / want_len as f64);
                expanded += st.visited;
                cand += st.candidates;
                reads += st.rerank_reads;
                pred_calls += calls.get();
                if arm == Arm::Ivf {
                    routed_q[qi] = st.plan == SearchPlan::IvfRoute;
                    routed += usize::from(routed_q[qi]);
                    // The routing work, in the walk's units: the id -> row
                    // pass over S and one centroid cosine per S-cell.
                    if routed_q[qi] {
                        let rows: Vec<u64> = matches
                            .iter()
                            .filter_map(|id| {
                                disk.base.id_to_main_row.get(id).map(|&r| u64::from(r))
                            })
                            .collect();
                        work.map += rows.len() as u64;
                        work.cells += router.ranked_cells(&normalise(q), &rows).1.len() as u64;
                    }
                }
            }
            let m = q_used as f64;
            let sp = spread(recall.clone());
            per_query.push((recall, ns_q));
            // Work: for the ivf arm and the replayed walks, exact counts in
            // one set of units; for the engine-planned walks only what the
            // engine reports.
            let work_cols = if arm == Arm::Ivf {
                format!(
                    "proxy {:>7.0} visited {:>5} pred {:>6} map {:>6.0} cells {:>4.0} reads {:>3.0}",
                    cand as f64 / m,
                    "-",
                    "-",
                    work.map as f64 / m,
                    work.cells as f64 / m,
                    reads as f64 / m
                )
            } else if replayed {
                format!(
                    "proxy {:>7.0} visited {:>5.0} pred {:>6.0} map {:>6.0} cells {:>4.0} reads {:>3.0}",
                    work.proxy as f64 / m,
                    work.visited as f64 / m,
                    work.pred as f64 / m,
                    work.map as f64 / m,
                    work.cells as f64 / m,
                    work.reads as f64 / m
                )
            } else {
                format!(
                    "engine: expanded {:>5.0} pool {:>5.0} pred {:>6.0} reads {:>3.0}",
                    expanded as f64 / m,
                    cand as f64 / m,
                    pred_calls as f64 / m,
                    reads as f64 / m
                )
            };
            println!(
                "  {arm:<16} recall {:.4} under-0.9 {:<3} short {:<3} p10 {:.2} worst {:.2} | {work_cols} | seed {:>5.0}us total {:>6.0}us{}",
                sp.mean,
                sp.below_90,
                short,
                sp.p10,
                sp.worst,
                seed_ns as f64 / m / 1e3,
                total_ns as f64 / m / 1e3,
                if arm == Arm::Ivf {
                    format!("  routed {routed}/{q_used}")
                } else {
                    String::new()
                },
            );
        }
        // Policy rows: the production path on the queries its planner
        // scanned, the seeded walk on the ones it routed. Same calls, same
        // queries; a composition, not a new measurement.
        if let Some(ivf_i) = arms.iter().position(|&a| a == Arm::Ivf) {
            for (i, &arm) in arms.iter().enumerate() {
                if !matches!(arm, Arm::GatedSeeded { .. }) {
                    continue;
                }
                let rec: Vec<f64> = (0..q_used)
                    .map(|qi| {
                        if routed_q[qi] {
                            per_query[i].0[qi]
                        } else {
                            per_query[ivf_i].0[qi]
                        }
                    })
                    .collect();
                let ns: u64 = (0..q_used)
                    .map(|qi| {
                        if routed_q[qi] {
                            per_query[i].1[qi]
                        } else {
                            per_query[ivf_i].1[qi]
                        }
                    })
                    .sum();
                let sp = spread(rec);
                println!(
                    "  policy({arm:<9}) recall {:.4} under-0.9 {:<3} p10 {:.2} worst {:.2} | total {:>6.0}us",
                    sp.mean,
                    sp.below_90,
                    sp.p10,
                    sp.worst,
                    ns as f64 / q_used as f64 / 1e3,
                );
            }
        }
        println!();
    }
}

/// The reference probe, without the ceiling: a whole
/// cell is taken, THEN the total is tested against the budget. Returns the
/// shortlist and the size of the cell that crossed the budget (`None` when
/// no cell did: `s` fit the budget outright). The cell ORDER is today's
/// (`ranked_cells`), so only the cut rule differs between the two probes.
fn old_probe(
    order: &[u32],
    by_cell: &ahash::AHashMap<u32, Vec<u64>>,
    s_len: usize,
    budget: usize,
) -> (Vec<u64>, Option<usize>) {
    if s_len <= budget {
        return (
            order
                .iter()
                .flat_map(|c| by_cell[c].iter().copied())
                .collect(),
            None,
        );
    }
    let mut out: Vec<u64> = Vec::new();
    for c in order {
        out.extend_from_slice(&by_cell[c]);
        if out.len() >= budget {
            return (out, Some(by_cell[c].len()));
        }
    }
    (out, None)
}

#[test]
fn old_probe_takes_the_crossing_cell_whole() {
    let by_cell: ahash::AHashMap<u32, Vec<u64>> = [
        (1, (0..5).collect()),
        (2, (5..8).collect()),
        (3, (8..18).collect()),
    ]
    .into_iter()
    .collect();
    let order = [1u32, 2, 3];
    // 5 < 6, take cell 2 whole: 8 rows for a budget of 6, crossed by a cell of 3.
    let (out, last) = old_probe(&order, &by_cell, 18, 6);
    assert_eq!((out.len(), last), (8, Some(3)));
    assert_eq!(out, (0..8).collect::<Vec<u64>>());
    // Exactly on the budget after a cell: no overshoot, still that cell.
    assert_eq!(old_probe(&order, &by_cell, 18, 5).0.len(), 5);
    assert_eq!(old_probe(&order, &by_cell, 18, 5).1, Some(5));
    // A budget of one against a first cell of five: five rows, far past it.
    assert_eq!(old_probe(&order, &by_cell, 18, 1).0.len(), 5);
    // S within the budget: everything, no crossing cell.
    assert_eq!(
        old_probe(&order, &by_cell, 18, 18),
        ((0..18).collect(), None)
    );
}

/// A distribution of counts: mean, p99 and max.
fn tail(v: &mut [f64]) -> String {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    format!(
        "mean {:>7.0} p99 {:>7.0} max {:>7.0}",
        v.iter().sum::<f64>() / n as f64,
        v[n * 99 / 100],
        v[n - 1]
    )
}

/// The probe before and after the ceiling, on one index and one set of
/// queries: what the old recall was buying with rows past the budget, and
/// what the ceiling costs at the same nominal budget. Three rows per
/// budget: `old` (whole crossing cell, then test), `new` (today's probe at
/// the nominal budget) and `new@old` (today's probe given, per query, the
/// number of rows the old probe actually returned - equal work). Both
/// probes share the cell order and the O(|S|) bucketing; only the cut
/// differs. Recall after the shortlist and after the production scorer
/// (`score_base_rows_quantized`, rerank 80). `temp` is the shortlist plus
/// its proxy pairs (16 bytes a row), the memory the cut decides.
///
/// ```sh
/// SKEG_PHASE_INDEX=.. SKEG_CORPUS=.. SKEG_QUERIES=.. SKEG_PHASE_QUERIES=1000 \
///   cargo test -p skeg-vector --release --lib vamana::phase_cost::probe_ceiling_before_and_after -- --ignored --exact --nocapture
/// ```
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn probe_ceiling_before_and_after() {
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    let router = disk.ivf.as_ref().expect("a router");
    let budgets = [4096usize, 8192, 12288];
    println!(
        "k={K} rerank={RERANK} budgets={budgets:?}; queries with |S| <= budget are excluded per budget\n"
    );
    for filter in filters(&corpus, n, dim) {
        for &budget in &budgets {
            // Per arm: shortlist recall, final recall, candidates, temp bytes; old only: overshoot, crossing cell.
            let mut short_rec = [Vec::new(), Vec::new(), Vec::new()];
            let mut final_rec = [Vec::new(), Vec::new(), Vec::new()];
            let mut cands = [Vec::new(), Vec::new(), Vec::new()];
            let (mut over, mut last_cell) = (Vec::new(), Vec::new());
            for qi in 0..q_used {
                let q = &queries[qi * dim..(qi + 1) * dim];
                let matches = filter.matches(q);
                if matches.len() <= budget {
                    continue;
                }
                let truth = exact_top_k(&corpus, dim, q, matches, K);
                let rows: Vec<u64> = matches
                    .iter()
                    .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                    .collect();
                let qn = normalise(q);
                let (by_cell, order) = router.ranked_cells(&qn, &rows);
                let (old, crossed) = old_probe(&order, &by_cell, rows.len(), budget);
                let new = router.probe(&qn, &rows, budget);
                let at_old = router.probe(&qn, &rows, old.len());
                over.push(old.len().saturating_sub(budget) as f64);
                last_cell.push(crossed.unwrap_or(0) as f64);
                for (i, short) in [&old, &new, &at_old].into_iter().enumerate() {
                    let ids: Vec<u64> = short.iter().map(|&r| disk.base.ids[r as usize]).collect();
                    short_rec[i].push(kept(&truth, &ids) as f64 / K as f64);
                    #[allow(clippy::cast_possible_truncation)]
                    let mut sorted: Vec<super::VecId> =
                        short.iter().map(|&r| r as super::VecId).collect();
                    sorted.sort_unstable();
                    let got: Vec<u64> = disk
                        .score_base_rows_quantized(q, &sorted, K, RERANK)
                        .expect("score")
                        .0
                        .into_iter()
                        .map(|h| h.0)
                        .collect();
                    final_rec[i].push(kept(&truth, &got) as f64 / K as f64);
                    cands[i].push(short.len() as f64);
                }
            }
            let nq = cands[0].len();
            if nq == 0 {
                println!("{} budget {budget}: no query routed\n", filter.name);
                continue;
            }
            println!("{} budget {budget} queries {nq}", filter.name);
            for (i, name) in ["old", "new", "new@old"].into_iter().enumerate() {
                let s = spread(short_rec[i].clone());
                let f = spread(final_rec[i].clone());
                let mut temp: Vec<f64> = cands[i].iter().map(|c| c * 16.0 / 1024.0).collect();
                println!(
                    "  {name:<8} shortlist {:.4} ({:<3}) final {:.4} ({:<3}) | cand {} | temp KiB {}",
                    s.mean,
                    s.below_90,
                    f.mean,
                    f.below_90,
                    tail(&mut cands[i].clone()),
                    tail(&mut temp)
                );
            }
            println!(
                "  old only: overshoot {} | crossing cell {}\n",
                tail(&mut over),
                tail(&mut last_cell)
            );
        }
    }
}

/// PQ-128 (M=128, K=256: the tier `skeg-pq128` served) against tq2, the
/// tier in force, on one graph, one router and one shortlist:
///
/// 1. SCORER, candidates frozen: the production probe's rows for each
///    routed query are scored by both tiers (`score_base_rows_quantized`,
///    same re-rank of 80), against the exact top-k over those same rows
///    (what a perfect scorer would return). Recall after the 80-cut is
///    replayed per tier (`keep_best` on its proxy). Query preparation
///    (the PQ lookup table / the tq2 rotation) and scoring are timed.
/// 2. NAVIGATION, filter off: the plain walk under each tier at the index's
///    L and at 300 (the `skeg-pq128` public setting), recall@10 against
///    the exact top-k over the corpus.
/// 3. NAVIGATION, gated seeded walk on the anchor filters, both tiers.
///
/// The filtered path was born under tq2 (0.5.0, 2026-06-22) and the IVF
/// router after it (2026-07-01): PQ never ran either in the engine's
/// history, so 1 and 3 are new measurements, not reproductions; 2 is the
/// historical claim (wiki-100K recall@10 0,9965 at L=300) on this corpus.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_PHASE_INDEX=.. SKEG_PHASE_INDEX_PQ=.. SKEG_CORPUS=.. SKEG_QUERIES=.. \
/// SKEG_PHASE_QUERIES=1000 cargo test -p skeg-vector --release --lib vamana::phase_cost::pq128_against_tq2 -- --ignored --exact --nocapture
/// ```
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn pq128_against_tq2() {
    use std::time::Instant;

    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    let pq = fixture_with("SKEG_PHASE_INDEX_PQ", QuantKind::Pq { m: 128, k: 256 });
    assert!(
        disk.entry_cache.is_none() && pq.disk.entry_cache.is_none(),
        "set SKEG_ENTRY_CACHE=0"
    );
    assert_eq!(pq.n, n);
    let tiers: [(&str, &DiskVamanaIndex); 2] = [("tq2", &disk), ("pq128", &pq.disk)];
    let budget = super::search::shortlist();
    println!(
        "k={K} rerank={RERANK} shortlist={budget} index L={} tiers tq2 (256 B/row) vs pq128 (128 B/row + 1 MiB codebook)\n",
        disk.l_search
    );

    // 1. Scorer on frozen candidates.
    println!("== 1. scorer, candidates frozen (routed queries only)");
    let router = disk.ivf.as_ref().expect("a router");
    for filter in filters(&corpus, n, dim) {
        let mut ceiling = Vec::new();
        let mut after_cut = [Vec::new(), Vec::new()];
        let mut fin = [Vec::new(), Vec::new()];
        let mut prep_ns = [0u64; 2];
        let mut score_ns = [0u64; 2];
        for qi in 0..q_used {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let matches = filter.matches(q);
            if matches.len() <= budget {
                continue;
            }
            let truth = exact_top_k(&corpus, dim, q, matches, K);
            let rows: Vec<u64> = matches
                .iter()
                .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                .collect();
            #[allow(clippy::cast_possible_truncation)]
            let mut short: Vec<super::VecId> = router
                .probe(&normalise(q), &rows, budget.max(RERANK))
                .iter()
                .map(|&r| r as super::VecId)
                .collect();
            short.sort_unstable();
            let short_ids: Vec<u64> = short.iter().map(|&r| disk.base.ids[r as usize]).collect();
            let exact = exact_top_k(&corpus, dim, q, &short_ids, K);
            ceiling.push(kept(&truth, &exact) as f64 / K as f64);
            for (t, (_, d)) in tiers.iter().enumerate() {
                let t0 = Instant::now();
                let code = d.base.quant.quantize_query(q);
                prep_ns[t] += t0.elapsed().as_nanos() as u64;
                let mut cand: Vec<(i32, super::VecId)> = short
                    .iter()
                    .map(|&r| (d.base.quant.proxy_rescore(r as usize, &code), r))
                    .collect();
                super::keep_best(&mut cand, RERANK.max(K));
                let cut_ids: Vec<u64> = cand.iter().map(|&(_, r)| d.base.ids[r as usize]).collect();
                after_cut[t].push(kept(&truth, &cut_ids) as f64 / K as f64);
                let t0 = Instant::now();
                let got: Vec<u64> = d
                    .score_base_rows_quantized(q, &short, K, RERANK)
                    .expect("score")
                    .0
                    .into_iter()
                    .map(|h| h.0)
                    .collect();
                score_ns[t] += t0.elapsed().as_nanos() as u64;
                fin[t].push(kept(&truth, &got) as f64 / K as f64);
            }
        }
        let m = ceiling.len();
        if m == 0 {
            continue;
        }
        let ce = spread(ceiling);
        println!(
            "{} routed {m}: shortlist ceiling {:.4} ({})",
            filter.name, ce.mean, ce.below_90
        );
        for (t, (name, _)) in tiers.iter().enumerate() {
            let a = spread(after_cut[t].clone());
            let f = spread(fin[t].clone());
            println!(
                "  {name:<6} after 80-cut {:.4} ({:<3}) final {:.4} ({:<3}) | query prep {:>5.0}us score+rerank {:>6.0}us",
                a.mean,
                a.below_90,
                f.mean,
                f.below_90,
                prep_ns[t] as f64 / m as f64 / 1e3,
                score_ns[t] as f64 / m as f64 / 1e3
            );
        }
    }

    // 2. Plain walk, filter off.
    println!("\n== 2. navigation, no filter: recall@10 vs exact over the corpus");
    let all: Vec<u64> = (0..n as u64).collect();
    let truths: Vec<Vec<u64>> = (0..q_used)
        .map(|qi| exact_top_k(&corpus, dim, &queries[qi * dim..(qi + 1) * dim], &all, K))
        .collect();
    for l in [disk.l_search, 300] {
        for (name, d) in &tiers {
            let (mut rec, mut visited, mut reads, mut ns) = (Vec::new(), 0u64, 0u64, 0u64);
            for qi in 0..q_used {
                let q = &queries[qi * dim..(qi + 1) * dim];
                let t0 = Instant::now();
                let (hits, st) = d.search_with_l_stats(q, K, l).expect("walk");
                ns += t0.elapsed().as_nanos() as u64;
                let got: Vec<u64> = hits.iter().map(|h| h.0).collect();
                rec.push(kept(&truths[qi], &got) as f64 / K as f64);
                let st = st.unwrap_or_default();
                visited += st.visited;
                reads += st.rerank_reads;
            }
            let s = spread(rec);
            let m = q_used as f64;
            println!(
                "  L={l:<4} {name:<6} recall {:.4} under-0.9 {:<3} p10 {:.2} worst {:.2} | expanded {:>5.0} reads {:>3.0} | {:>6.0}us",
                s.mean,
                s.below_90,
                s.p10,
                s.worst,
                visited as f64 / m,
                reads as f64 / m,
                ns as f64 / m / 1e3
            );
        }
    }

    // 3. Gated seeded walk on the anchor filters, both tiers as navigator.
    println!("\n== 3. gated seeded walk 2048/200, anchor filters");
    for filter in filters(&corpus, n, dim)
        .into_iter()
        .filter(|f| f.name.starts_with("anchor"))
    {
        for (name, d) in &tiers {
            let router = d.ivf.as_ref().expect("a router");
            let (mut rec, mut ns) = (Vec::new(), 0u64);
            for qi in 0..q_used {
                let q = &queries[qi * dim..(qi + 1) * dim];
                let si = filter.pick(q);
                let (matches, bitmap) = (&filter.sets[si], &filter.bitmaps[si]);
                let truth = exact_top_k(&corpus, dim, q, matches, K);
                let pred = |id: u64| bitmap[id as usize];
                let t0 = Instant::now();
                let rows: Vec<u64> = matches
                    .iter()
                    .filter_map(|id| d.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                    .collect();
                let seeds: Vec<u64> = router
                    .probe(&normalise(q), &rows, 2048)
                    .iter()
                    .map(|&r| d.base.ids[r as usize])
                    .collect();
                let (hits, _) = d
                    .search_filtered_stats(q, K, 200, &pred, &seeds, 0.0, RERANK)
                    .expect("walk");
                ns += t0.elapsed().as_nanos() as u64;
                let got: Vec<u64> = hits.iter().map(|h| h.0).collect();
                rec.push(kept(&truth, &got) as f64 / K.min(matches.len()) as f64);
            }
            let s = spread(rec);
            println!(
                "  {:<15} {name:<6} recall {:.4} under-0.9 {:<3} | {:>6.0}us",
                filter.name,
                s.mean,
                s.below_90,
                ns as f64 / q_used as f64 / 1e3
            );
        }
    }
}

// ------------------------------------------------------------------ SOAR
// Second cell membership.
// Everything below lives in the bench: the router's centroids and primary
// assignment are read, never changed.

/// Unit representatives of the router's centroids; `valid[c]` is false for
/// a zero-norm centroid (a cell k-means left empty), which no row may pick.
fn unit_reps(centroids: &[f32], dim: usize) -> (Vec<f32>, Vec<bool>) {
    let n = centroids.len() / dim;
    let mut reps = vec![0.0f32; n * dim];
    let mut valid = vec![false; n];
    for c in 0..n {
        let v = &centroids[c * dim..(c + 1) * dim];
        let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if nrm > 0.0 {
            valid[c] = true;
            for j in 0..dim {
                reps[c * dim + j] = v[j] / nrm;
            }
        }
    }
    (reps, valid)
}

/// Why a row got no second cell. Reported, never patched over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoSecond {
    PrimaryZeroNorm,
    NoAlternative,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    skeg_simd::dot_f32(a, b)
}

/// The second cell of unit row `x` whose primary cell is `primary`
/// (cosine adaptation): candidates are the `t` nearest valid cells by
/// cosine other than the primary's ID; the pick minimises
/// `‖x − ĉ‖² + λ((x − ĉ)·r̂_p)²` with `r_p = x − ĉ_p`, ties by cell id.
/// `λ = 0` is the second nearest by cosine. A vanishing primary residual
/// falls back to the nearest candidate.
fn second_cell(
    x: &[f32],
    primary: u32,
    reps: &[f32],
    valid: &[bool],
    dim: usize,
    lambda: f32,
    t: usize,
) -> Result<u32, NoSecond> {
    if !valid[primary as usize] {
        return Err(NoSecond::PrimaryZeroNorm);
    }
    let rep = |c: usize| &reps[c * dim..(c + 1) * dim];
    let mut cands: Vec<(f32, u32)> = (0..valid.len())
        .filter(|&c| valid[c] && c as u32 != primary)
        .map(|c| (dot(x, rep(c)), c as u32))
        .collect();
    if cands.is_empty() {
        return Err(NoSecond::NoAlternative);
    }
    cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cands.truncate(t.max(1));
    let rp: Vec<f32> = x
        .iter()
        .zip(rep(primary as usize))
        .map(|(a, b)| a - b)
        .collect();
    let rn = dot(&rp, &rp).sqrt();
    if rn < 1e-6 {
        return Ok(cands[0].1);
    }
    let rhat: Vec<f32> = rp.iter().map(|v| v / rn).collect();
    // The same loss without a residual vector per candidate: with ĉ unit,
    // ‖x − ĉ‖² = ‖x‖² − 2 x·ĉ + 1 and (x − ĉ)·r̂ = x·r̂ − ĉ·r̂.
    let xx = dot(x, x);
    let xr = dot(x, &rhat);
    let mut best: Option<(f32, u32)> = None;
    for &(s, c) in &cands {
        let along = xr - dot(rep(c as usize), &rhat);
        let loss = (xx - 2.0 * s + 1.0) + lambda * along * along;
        if best.is_none_or(|(bl, bc)| loss < bl || (loss == bl && c < bc)) {
            best = Some((loss, c));
        }
    }
    Ok(best.expect("a candidate").1)
}

#[test]
fn second_cell_is_the_cosine_runner_up_at_lambda_zero() {
    // Means of different norms: by L2 on the means the runner-up to x is
    // cell 1, by cosine it is cell 2. The router ranks by cosine.
    let cents = [4.0, 0.0, 1.0, 1.0, 3.0, 0.5];
    let (reps, valid) = unit_reps(&cents, 2);
    assert_eq!(second_cell(&[1.0, 0.0], 0, &reps, &valid, 2, 0.0, 3), Ok(2));
    // Primary residual vanishes (x on its representative): nearest candidate.
    assert_eq!(second_cell(&[1.0, 0.0], 0, &reps, &valid, 2, 5.0, 3), Ok(2));
}

#[test]
fn second_cell_trades_nearness_for_an_orthogonal_residual_as_lambda_grows() {
    // x = (0.8, 0.6), primary representative (1, 0): r_p = (-0.2, 0.6).
    // Cell a is near x with a residual along r_p; cell b is far with a
    // residual orthogonal to r_p by construction (c_b = x - 2(x·t) t,
    // t ⟂ r_p); cell 1 is in between. Means carry arbitrary norms.
    let x = [0.8f32, 0.6];
    let cents = [
        3.0,
        0.0, // 0: primary
        0.0,
        5.0, // 1
        2.0 * 0.943,
        2.0 * 0.332, // 2: a
        -0.5,
        0.0, // 3: b
        0.0,
        0.0, // 4: zero norm, never a candidate
    ];
    let (reps, valid) = unit_reps(&cents, 2);
    assert_eq!(second_cell(&x, 0, &reps, &valid, 2, 0.0, 10), Ok(2));
    assert_eq!(second_cell(&x, 0, &reps, &valid, 2, 100.0, 10), Ok(3));
    // t = 1 keeps only the nearest candidate whatever λ says.
    assert_eq!(second_cell(&x, 0, &reps, &valid, 2, 100.0, 1), Ok(2));
    // A zero-norm primary, or no valid alternative, is reported.
    assert_eq!(
        second_cell(&x, 4, &reps, &valid, 2, 1.0, 10),
        Err(NoSecond::PrimaryZeroNorm)
    );
    let (reps1, valid1) = unit_reps(&[3.0, 0.0, 0.0, 0.0], 2);
    assert_eq!(
        second_cell(&x, 0, &reps1, &valid1, 2, 1.0, 10),
        Err(NoSecond::NoAlternative)
    );
}

#[test]
fn second_cell_excludes_the_primary_id_not_its_vector() {
    // Cells 1 and 2 share a representative. Primary 1: cell 2 may be the
    // second, identical vector or not. Primary 0: the tie between 1 and 2
    // goes to the lower id.
    let cents = [4.0, 0.0, 1.0, 1.0, 2.0, 2.0];
    let (reps, valid) = unit_reps(&cents, 2);
    let x = [0.6f32, 0.8];
    assert_eq!(second_cell(&x, 1, &reps, &valid, 2, 1.0, 5), Ok(2));
    assert_eq!(second_cell(&x, 0, &reps, &valid, 2, 1.0, 5), Ok(1));
}

/// What stopped the probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Closed {
    Unique,
    Postings,
    Exhausted,
}

#[derive(Debug, Default)]
struct Probed {
    rows: Vec<u64>,
    postings: usize,
    cells: usize,
    closed: Option<Closed>,
}

/// The multi-membership probe: cells in `order`; every posting
/// read counts toward `p_max`, every first occurrence toward `u_max`. A
/// posting refused by `p_max` closes the query even with room for uniques;
/// `u_max` uniques close it; cells running out close it.
fn multi_probe(
    order: &[u32],
    by_cell: &AHashMap<u32, Vec<u64>>,
    u_max: usize,
    p_max: usize,
) -> Probed {
    let mut out = Probed::default();
    if u_max == 0 {
        out.closed = Some(Closed::Unique);
        return out;
    }
    let mut seen: AHashSet<u64> = AHashSet::new();
    'cells: for c in order {
        out.cells += 1;
        for &row in &by_cell[c] {
            if out.postings >= p_max {
                out.closed = Some(Closed::Postings);
                break 'cells;
            }
            out.postings += 1;
            if seen.insert(row) {
                out.rows.push(row);
                if out.rows.len() >= u_max {
                    out.closed = Some(Closed::Unique);
                    break 'cells;
                }
            }
        }
    }
    if out.closed.is_none() {
        out.closed = Some(Closed::Exhausted);
    }
    out
}

fn three_cells() -> (Vec<u32>, AHashMap<u32, Vec<u64>>) {
    // Row 2 is listed in cells A and B: the second membership.
    let by_cell: AHashMap<u32, Vec<u64>> =
        [(10, vec![1, 2, 3]), (20, vec![2, 4, 5]), (30, vec![6, 7])]
            .into_iter()
            .collect();
    (vec![10, 20, 30], by_cell)
}

fn distinct(rows: &[u64]) -> usize {
    rows.iter().copied().collect::<AHashSet<u64>>().len()
}

#[test]
fn multi_probe_counts_a_duplicate_once_and_goes_on() {
    let (order, by_cell) = three_cells();
    let p = multi_probe(&order, &by_cell, 10, 100);
    assert_eq!(p.rows, vec![1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(distinct(&p.rows), p.rows.len());
    assert_eq!(
        (p.postings, p.cells, p.closed),
        (8, 3, Some(Closed::Exhausted))
    );
    // Room left after the duplicate on both limits: the rows after it come.
    let p = multi_probe(&order, &by_cell, 4, 100);
    assert_eq!(p.rows, vec![1, 2, 3, 4]);
    assert_eq!(
        (p.postings, p.cells, p.closed),
        (5, 2, Some(Closed::Unique))
    );
}

#[test]
fn multi_probe_stops_on_the_posting_ceiling_with_uniques_to_spare() {
    let (order, by_cell) = three_cells();
    // Five postings readable: 1 2 3 2 4; the sixth is refused.
    let p = multi_probe(&order, &by_cell, 10, 5);
    assert_eq!(p.rows, vec![1, 2, 3, 4]);
    assert_eq!(
        distinct(&p.rows),
        4,
        "uniques within the traversable prefix, not in every cell"
    );
    assert_eq!((p.postings, p.closed), (5, Some(Closed::Postings)));
    // Equal work, P_max = U_max = 4: the duplicate spends a posting and the
    // fourth unique is never reached.
    let p = multi_probe(&order, &by_cell, 4, 4);
    assert_eq!(p.rows, vec![1, 2, 3]);
    assert_eq!((p.postings, p.closed), (4, Some(Closed::Postings)));
    // Budget met exactly at a cell boundary; zero budget.
    let p = multi_probe(&order, &by_cell, 3, 100);
    assert_eq!(
        (p.rows.len(), p.cells, p.closed),
        (3, 1, Some(Closed::Unique))
    );
    let p = multi_probe(&order, &by_cell, 0, 100);
    assert_eq!(
        (p.rows.len(), p.postings, p.closed),
        (0, 0, Some(Closed::Unique))
    );
}

/// Postings read and uniques gathered over the first prefix of whole cells
/// (in `order`) that covers at least `want` of the `truth` rows, a row
/// possibly listed in two cells. `None` if the cells never cover them.
fn cover_prefix(
    order: &[u32],
    by_cell: &AHashMap<u32, Vec<u64>>,
    truth: &AHashSet<u64>,
    want: usize,
) -> Option<(usize, usize)> {
    if want == 0 {
        return Some((0, 0));
    }
    let (mut postings, mut uniques, mut covered) = (0usize, 0usize, 0usize);
    let mut seen: AHashSet<u64> = AHashSet::new();
    for c in order {
        for &row in &by_cell[c] {
            postings += 1;
            if seen.insert(row) {
                uniques += 1;
                if truth.contains(&row) {
                    covered += 1;
                }
            }
        }
        if covered >= want {
            return Some((postings, uniques));
        }
    }
    None
}

#[test]
fn cover_prefix_takes_whole_cells_and_counts_postings_apart_from_uniques() {
    let (order, by_cell) = three_cells();
    let truth = |v: &[u64]| v.iter().copied().collect::<AHashSet<u64>>();
    assert_eq!(
        cover_prefix(&order, &by_cell, &truth(&[4, 7]), 2),
        Some((8, 7))
    );
    assert_eq!(
        cover_prefix(&order, &by_cell, &truth(&[4, 7]), 1),
        Some((6, 5))
    );
    // A row reachable through its second listing is covered by the first
    // cell that lists it.
    assert_eq!(
        cover_prefix(&order, &by_cell, &truth(&[2]), 1),
        Some((3, 3))
    );
    assert_eq!(
        cover_prefix(&order, &by_cell, &truth(&[2, 5]), 2),
        Some((6, 5))
    );
    assert_eq!(cover_prefix(&order, &by_cell, &truth(&[99]), 1), None);
    assert_eq!(
        cover_prefix(&order, &by_cell, &truth(&[99]), 0),
        Some((0, 0))
    );
}

/// Cell order for a multi-membership bucket: cosine of the query with each
/// listed cell's representative, descending, ties by id - the production
/// order (`ranked_cells`) applied to the cells the bucket has.
fn order_cells(
    qn: &[f32],
    by_cell: &AHashMap<u32, Vec<u64>>,
    reps: &[f32],
    dim: usize,
) -> Vec<u32> {
    let mut cells: Vec<(f32, u32)> = by_cell
        .keys()
        .map(|&c| (dot(qn, &reps[c as usize * dim..(c as usize + 1) * dim]), c))
        .collect();
    cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cells.into_iter().map(|(_, c)| c).collect()
}

fn p90(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(v.len() - 1) * 9 / 10]
}

/// The SOAR experiment: three arms on one router, one
/// graph, one scorer and the production plan choice per query.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_PHASE_INDEX=.. SKEG_CORPUS=.. SKEG_QUERIES=<tuning|eval> \
/// SKEG_PHASE_QUERIES=1000 SKEG_SOAR_LAMBDA=1 SKEG_SOAR_T=64 SKEG_SOAR_PMAX=1.25 \
/// SKEG_PHASE_BUDGETS=4096,8192,12288 SKEG_SOAR_ARMS=single,double,soar \
///   cargo test -p skeg-vector --release --lib vamana::phase_cost::soar_second_assignment -- --ignored --exact --nocapture
/// ```
///
/// `SKEG_SOAR_PMAX` is the posting ceiling as a multiple of the unique
/// budget; `1` is the equal-work run (`P_max = U_max = B`).
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
#[allow(clippy::too_many_lines)]
fn soar_second_assignment() {
    use std::time::Instant;

    let envf = |k: &str, d: f32| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let lambda = envf("SKEG_SOAR_LAMBDA", 1.0);
    let t: usize = std::env::var("SKEG_SOAR_T")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let pmax_factor = envf("SKEG_SOAR_PMAX", 1.25);
    let budgets: Vec<usize> = std::env::var("SKEG_PHASE_BUDGETS")
        .unwrap_or_else(|_| "4096,8192,12288".into())
        .split(',')
        .map(|s| s.trim().parse().expect("SKEG_PHASE_BUDGETS"))
        .collect();
    let arms: Vec<String> = std::env::var("SKEG_SOAR_ARMS")
        .unwrap_or_else(|_| "single,double,soar".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();

    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    let router = disk.ivf.as_ref().expect("a router");
    let n_cells = router.n_cells();
    let (reps, valid) = unit_reps(router.centroids(), dim);
    let unit_row = |r: usize| -> Vec<f32> {
        normalise(&corpus[disk.base.ids[r] as usize * dim..(disk.base.ids[r] as usize + 1) * dim])
    };

    // Build costs, each measured on its own: the primary assignment as the
    // router does it (a cosine per centroid per row), then each second
    // assignment (a full scan for the top-t, then the penalised pick).
    // Both assignments on the same footing: one cosine per centroid per
    // row, rows in parallel (as the router's own build does).
    use rayon::prelude::*;
    let t0 = Instant::now();
    let primary_check: usize = (0..n)
        .into_par_iter()
        .map(|r| {
            let x = unit_row(r);
            let mut best = (f32::NEG_INFINITY, 0u32);
            for c in 0..n_cells {
                let s = skeg_simd::cosine_f32(&x, &router.centroids()[c * dim..(c + 1) * dim]);
                if s > best.0 {
                    best = (s, c as u32);
                }
            }
            usize::from(best.1 == router.cell_of_row(r as u64))
        })
        .sum();
    let primary_ns = t0.elapsed().as_nanos() as u64;
    let assign = |lambda: f32, t: usize| -> (Vec<Option<u32>>, u64, usize, usize) {
        let t0 = Instant::now();
        let picks: Vec<Result<u32, NoSecond>> = (0..n)
            .into_par_iter()
            .map(|r| {
                second_cell(
                    &unit_row(r),
                    router.cell_of_row(r as u64),
                    &reps,
                    &valid,
                    dim,
                    lambda,
                    t,
                )
            })
            .collect();
        let zero = picks
            .iter()
            .filter(|p| **p == Err(NoSecond::PrimaryZeroNorm))
            .count();
        let none = picks
            .iter()
            .filter(|p| **p == Err(NoSecond::NoAlternative))
            .count();
        let cell2: Vec<Option<u32>> = picks.into_iter().map(Result::ok).collect();
        (cell2, t0.elapsed().as_nanos() as u64, zero, none)
    };
    let (cell2_double, double_ns, dz, dn) = if arms.iter().any(|a| a == "double") {
        assign(0.0, n_cells)
    } else {
        (Vec::new(), 0, 0, 0)
    };
    let (cell2_soar, soar_ns, sz, sn) = if arms.iter().any(|a| a == "soar") {
        assign(lambda, t)
    } else {
        (Vec::new(), 0, 0, 0)
    };
    println!(
        "k={K} rerank={RERANK} lambda={lambda} t={t} pmax={pmax_factor}xB budgets={budgets:?} arms={arms:?} cells={n_cells} zero-norm cells={}\n\
         build: primary {:.2}s (agrees with router on {primary_check}/{n} rows) | double {:.2}s (no second: zero-norm {dz}, none {dn}) | soar {:.2}s (zero-norm {sz}, none {sn}) | +{} B for cell2 at n={n}\n",
        valid.iter().filter(|v| !**v).count(),
        primary_ns as f64 / 1e9,
        double_ns as f64 / 1e9,
        soar_ns as f64 / 1e9,
        4 * n,
    );

    for filter in filters(&corpus, n, dim) {
        // The production plan per query decides who is compared.
        let mut routed: Vec<bool> = Vec::with_capacity(q_used);
        let mut scanned_recall: Vec<f64> = Vec::with_capacity(q_used);
        let mut truths: Vec<Vec<u64>> = Vec::with_capacity(q_used);
        for qi in 0..q_used {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let matches = filter.matches(q);
            let truth = exact_top_k(&corpus, dim, q, matches, K);
            let (hits, st) = disk
                .search_filtered_hybrid_stats(q, matches, K, RERANK)
                .expect("plan");
            let is_routed = st.is_some_and(|s| s.plan == SearchPlan::IvfRoute);
            let got: Vec<u64> = hits.iter().map(|h| h.0).collect();
            scanned_recall.push(kept(&truth, &got) as f64 / K.min(matches.len()) as f64);
            routed.push(is_routed);
            truths.push(truth);
        }
        let n_routed = routed.iter().filter(|r| **r).count();
        println!("{} routed {n_routed}/{q_used}", filter.name);
        if n_routed == 0 {
            println!();
            continue;
        }
        for &budget in &budgets {
            let p_max = ((budget as f32) * pmax_factor).round() as usize;
            for arm in &arms {
                let cell2: Option<&[Option<u32>]> = match arm.as_str() {
                    "single" => None,
                    "double" => Some(&cell2_double),
                    "soar" => Some(&cell2_soar),
                    other => panic!("SKEG_SOAR_ARMS: unknown arm {other}"),
                };
                let (mut short_rec, mut fin_rec, mut all_rec) =
                    (Vec::new(), Vec::new(), Vec::new());
                let (mut u, mut p, mut d, mut ce, mut cv, mut mem) = (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                );
                let mut closed = [0usize; 3];
                let (mut cov10, mut cov9, mut post10) = (Vec::new(), Vec::new(), Vec::new());
                let mut uncovered = 0usize;
                for qi in 0..q_used {
                    if !routed[qi] {
                        all_rec.push(scanned_recall[qi]);
                        continue;
                    }
                    let q = &queries[qi * dim..(qi + 1) * dim];
                    let qn = normalise(q);
                    let matches = filter.matches(q);
                    let truth = &truths[qi];
                    let rows: Vec<u64> = matches
                        .iter()
                        .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                        .collect();
                    let truth_rows: AHashSet<u64> = truth
                        .iter()
                        .map(|id| u64::from(disk.base.id_to_main_row[id]))
                        .collect();
                    // Bucket, order, probe.
                    let (by_cell, order, probed) = match cell2 {
                        None => {
                            let (by_cell, order) = router.ranked_cells(&qn, &rows);
                            let rows_out = router.probe(&qn, &rows, budget);
                            let closed_by = if rows_out.len() >= budget {
                                Closed::Unique
                            } else {
                                Closed::Exhausted
                            };
                            let probed = Probed {
                                postings: rows_out.len(),
                                cells: 0,
                                rows: rows_out,
                                closed: Some(closed_by),
                            };
                            (by_cell, order, probed)
                        }
                        Some(cell2) => {
                            let mut by_cell: AHashMap<u32, Vec<u64>> = AHashMap::new();
                            for &r in &rows {
                                let c1 = router.cell_of_row(r);
                                by_cell.entry(c1).or_default().push(r);
                                if let Some(c2) = cell2[r as usize]
                                    && c2 != c1
                                {
                                    by_cell.entry(c2).or_default().push(r);
                                }
                            }
                            let order = order_cells(&qn, &by_cell, &reps, dim);
                            let probed = multi_probe(&order, &by_cell, budget, p_max);
                            (by_cell, order, probed)
                        }
                    };
                    let bucket_entries: usize = by_cell.values().map(Vec::len).sum();
                    // Cells visited for the single arm: count the prefix the
                    // production probe consumed (whole cells until the cut).
                    let cells_visited = if cell2.is_none() {
                        let (mut sum, mut k) = (0usize, 0usize);
                        for c in &order {
                            k += 1;
                            sum += by_cell[c].len();
                            if sum >= probed.rows.len() {
                                break;
                            }
                        }
                        k
                    } else {
                        probed.cells
                    };
                    u.push(probed.rows.len() as f64);
                    p.push(probed.postings as f64);
                    d.push((probed.postings - probed.rows.len()) as f64);
                    ce.push(by_cell.len() as f64);
                    cv.push(cells_visited as f64);
                    mem.push(((bucket_entries + probed.rows.len() * 2) * 8) as f64 / 1024.0);
                    closed[match probed.closed {
                        Some(Closed::Unique) => 0,
                        Some(Closed::Postings) => 1,
                        _ => 2,
                    }] += 1;
                    // Quality.
                    let short_ids: Vec<u64> = probed
                        .rows
                        .iter()
                        .map(|&r| disk.base.ids[r as usize])
                        .collect();
                    short_rec.push(kept(truth, &short_ids) as f64 / K as f64);
                    #[allow(clippy::cast_possible_truncation)]
                    let mut sorted: Vec<super::VecId> =
                        probed.rows.iter().map(|&r| r as super::VecId).collect();
                    sorted.sort_unstable();
                    let got: Vec<u64> = disk
                        .score_base_rows_quantized(q, &sorted, K, RERANK)
                        .expect("score")
                        .0
                        .into_iter()
                        .map(|h| h.0)
                        .collect();
                    let f = kept(truth, &got) as f64 / K as f64;
                    fin_rec.push(f);
                    all_rec.push(f);
                    // Mechanism: the whole-cell prefix that covers the truth.
                    match cover_prefix(&order, &by_cell, &truth_rows, K) {
                        Some((po, un)) => {
                            post10.push(po as f64 / budget as f64);
                            cov10.push(un as f64 / budget as f64);
                        }
                        None => uncovered += 1,
                    }
                    if let Some((_, un)) = cover_prefix(&order, &by_cell, &truth_rows, K - 1) {
                        cov9.push(un as f64 / budget as f64);
                    }
                }
                let m = short_rec.len() as f64;
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                let s = spread(short_rec.clone());
                let f = spread(fin_rec.clone());
                let a = spread(all_rec.clone());
                println!(
                    "  B={budget:<5} {arm:<6} shortlist {:.4} ({:<3}) final {:.4} ({:<3}) all-queries {:.4} ({:<3}) | U {:>6.0} P {:>6.0} p99 {:>6.0} D {:>5.0} max {:>5.0} cells eval {:>4.0} visited {:>4.0} | closed U/P/X {}/{}/{} | mem KiB {:>4.0} max {:>4.0} | cover xB p90 @10 uniques {:.2} postings {:.2} @9 uniques {:.2} uncovered {}",
                    s.mean,
                    s.below_90,
                    f.mean,
                    f.below_90,
                    a.mean,
                    a.below_90,
                    mean(&u),
                    mean(&p),
                    {
                        let mut t = p.clone();
                        t.sort_by(f64::total_cmp);
                        t[(t.len() - 1) * 99 / 100]
                    },
                    mean(&d),
                    d.iter().cloned().fold(0.0, f64::max),
                    mean(&ce),
                    mean(&cv),
                    closed[0],
                    closed[1],
                    closed[2],
                    mean(&mem),
                    mem.iter().cloned().fold(0.0, f64::max),
                    if cov10.is_empty() {
                        f64::NAN
                    } else {
                        p90(&mut cov10)
                    },
                    if post10.is_empty() {
                        f64::NAN
                    } else {
                        p90(&mut post10)
                    },
                    if cov9.is_empty() {
                        f64::NAN
                    } else {
                        p90(&mut cov9)
                    },
                    uncovered,
                );
                let _ = m;
            }
        }
        println!();
    }
}

/// Latency of the production routed path at the
/// process's shortlist budget (`prod`), the same path replayed at an
/// explicit budget (`single@B`, checked equal to `prod` at the same budget
/// during warm-up), and the equal-work SOAR path in full (`soar@B`: map,
/// double bucket, cell cosines, dedup probe, sort, tq2 scoring, re-rank).
/// Arms interleave per query with a rotating order; one warm-up pass is
/// discarded; `SKEG_BENCH_PASSES` passes are timed; one thread. Percentiles
/// per family on the routed queries (the comparison) and on every query
/// with the scanned ones served by the production path in every arm (the
/// policy). Repetitions are separate processes (the driver).
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_HYBRID_SHORTLIST=4096 SKEG_SOAR_LAMBDA=1.5 SKEG_SOAR_T=64 \
/// SKEG_SOAR_B=4096 SKEG_SOAR_B1=6144 SKEG_BENCH_PASSES=5 ... \
///   cargo test -p skeg-vector --release --lib vamana::phase_cost::soar_latency -- --ignored --exact --nocapture
/// ```
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
#[allow(clippy::too_many_lines)]
fn soar_latency() {
    use std::time::Instant;

    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let lambda: f32 = std::env::var("SKEG_SOAR_LAMBDA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.5);
    let t = envu("SKEG_SOAR_T", 64);
    let b = envu("SKEG_SOAR_B", 4096);
    let b1 = envu("SKEG_SOAR_B1", 6144);
    let passes = envu("SKEG_BENCH_PASSES", 5);
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    assert_eq!(
        super::search::shortlist(),
        b,
        "prod must run at the same budget as soar: set SKEG_HYBRID_SHORTLIST"
    );
    let router = disk.ivf.as_ref().expect("a router");
    let (reps, valid) = unit_reps(router.centroids(), dim);
    let unit_row = |r: usize| -> Vec<f32> {
        normalise(&corpus[disk.base.ids[r] as usize * dim..(disk.base.ids[r] as usize + 1) * dim])
    };
    use rayon::prelude::*;
    let cell2: Vec<Option<u32>> = (0..n)
        .into_par_iter()
        .map(|r| {
            second_cell(
                &unit_row(r),
                router.cell_of_row(r as u64),
                &reps,
                &valid,
                dim,
                lambda,
                t,
            )
            .ok()
        })
        .collect();
    println!(
        "lambda={lambda} t={t} B={b} B1={b1} passes={passes} warmup=1 threads=1; arms interleaved per query, order rotated per query and pass\n"
    );

    let arms = ["prod", "single@B", "single@B1", "soar@B"];
    let single_replay = |q: &[f32], matches: &[u64], budget: usize| -> Vec<u64> {
        let rows: Vec<u64> = matches
            .iter()
            .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
            .collect();
        let qn = normalise(q);
        #[allow(clippy::cast_possible_truncation)]
        let mut short: Vec<super::VecId> = router
            .probe(&qn, &rows, budget)
            .iter()
            .map(|&r| r as super::VecId)
            .collect();
        short.sort_unstable();
        disk.score_base_rows_quantized(q, &short, K, RERANK)
            .expect("score")
            .0
            .into_iter()
            .map(|h| h.0)
            .collect()
    };
    let soar_path = |q: &[f32], matches: &[u64]| -> Vec<u64> {
        let rows: Vec<u64> = matches
            .iter()
            .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
            .collect();
        let qn = normalise(q);
        let mut by_cell: AHashMap<u32, Vec<u64>> = AHashMap::new();
        for &r in &rows {
            let c1 = router.cell_of_row(r);
            by_cell.entry(c1).or_default().push(r);
            if let Some(c2) = cell2[r as usize]
                && c2 != c1
            {
                by_cell.entry(c2).or_default().push(r);
            }
        }
        let order = order_cells(&qn, &by_cell, &reps, dim);
        let probed = multi_probe(&order, &by_cell, b, b);
        #[allow(clippy::cast_possible_truncation)]
        let mut short: Vec<super::VecId> = probed.rows.iter().map(|&r| r as super::VecId).collect();
        short.sort_unstable();
        disk.score_base_rows_quantized(q, &short, K, RERANK)
            .expect("score")
            .0
            .into_iter()
            .map(|h| h.0)
            .collect()
    };

    for filter in filters(&corpus, n, dim) {
        let sets: Vec<&[u64]> = (0..q_used)
            .map(|qi| filter.matches(&queries[qi * dim..(qi + 1) * dim]))
            .collect();
        // Plan per query, from production, once.
        let routed: Vec<bool> = (0..q_used)
            .map(|qi| {
                let (_, st) = disk
                    .search_filtered_hybrid_stats(
                        &queries[qi * dim..(qi + 1) * dim],
                        sets[qi],
                        K,
                        RERANK,
                    )
                    .expect("plan");
                st.is_some_and(|s| s.plan == SearchPlan::IvfRoute)
            })
            .collect();
        let n_routed = routed.iter().filter(|r| **r).count();
        // ns[arm][pass][query]
        let mut ns: Vec<Vec<Vec<u64>>> = vec![vec![Vec::with_capacity(q_used); passes]; arms.len()];
        for pass in 0..=passes {
            for qi in 0..q_used {
                let q = &queries[qi * dim..(qi + 1) * dim];
                for step in 0..arms.len() {
                    let a = (qi + pass + step) % arms.len();
                    let t0 = Instant::now();
                    let got: Vec<u64> = if !routed[qi] || a == 0 {
                        disk.search_filtered_hybrid_stats(q, sets[qi], K, RERANK)
                            .expect("prod")
                            .0
                            .into_iter()
                            .map(|h| h.0)
                            .collect()
                    } else if a == 1 {
                        single_replay(q, sets[qi], b)
                    } else if a == 2 {
                        single_replay(q, sets[qi], b1)
                    } else {
                        soar_path(q, sets[qi])
                    };
                    let el = t0.elapsed().as_nanos() as u64;
                    if pass == 0 {
                        // Warm-up doubles as the replay check: single@B must be production@B.
                        if routed[qi] && a == 1 {
                            let prod: AHashSet<u64> = disk
                                .search_filtered_hybrid_stats(q, sets[qi], K, RERANK)
                                .expect("prod")
                                .0
                                .into_iter()
                                .map(|h| h.0)
                                .collect();
                            let mine: AHashSet<u64> = got.iter().copied().collect();
                            assert_eq!(
                                prod, mine,
                                "{} query {qi}: replay differs from production",
                                filter.name
                            );
                        }
                    } else {
                        ns[a][pass - 1].push(el);
                    }
                    std::hint::black_box(got);
                }
            }
        }
        println!("{} routed {n_routed}/{q_used}", filter.name);
        for (a, name) in arms.iter().enumerate() {
            for (label, only_routed) in [("routed", true), ("all", false)] {
                let mut v: Vec<u64> = Vec::new();
                for pass in 0..passes {
                    for qi in 0..q_used {
                        if !only_routed || routed[qi] {
                            v.push(ns[a][pass][qi]);
                        }
                    }
                }
                if v.is_empty() {
                    continue;
                }
                v.sort_unstable();
                let pct = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize] as f64 / 1e6;
                println!(
                    "  {name:<10} {label:<6} n={:<5} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms",
                    v.len(),
                    pct(0.5),
                    pct(0.95),
                    pct(0.99),
                    pct(1.0)
                );
            }
        }
        println!();
    }
}

// ------------------------------------------------- per-cell match access (A)
// Alternative A of per-cell match access. Bench only.

/// Rows of every cell, contiguous, each cell's rows in ascending EXTERNAL
/// id: the order today's probe hands a cell's matches in. Built from the
/// router's assignment and the base ids; `offsets[c]..offsets[c + 1]` is
/// cell `c`. Resident cost is the whole of it: rows, offsets, capacities.
struct CellMembers {
    offsets: Vec<usize>,
    rows: Vec<u32>,
}

impl CellMembers {
    fn build(n_cells: usize, cell_of: impl Fn(u32) -> u32, ids: &[u64]) -> Self {
        let mut counts = vec![0usize; n_cells + 1];
        for r in 0..ids.len() as u32 {
            counts[cell_of(r) as usize + 1] += 1;
        }
        for c in 0..n_cells {
            counts[c + 1] += counts[c];
        }
        let offsets = counts;
        let mut fill = offsets.clone();
        let mut rows = vec![0u32; ids.len()];
        for r in 0..ids.len() as u32 {
            let c = cell_of(r) as usize;
            rows[fill[c]] = r;
            fill[c] += 1;
        }
        for c in 0..n_cells {
            rows[offsets[c]..offsets[c + 1]].sort_unstable_by_key(|&r| ids[r as usize]);
        }
        Self { offsets, rows }
    }

    fn cell(&self, c: u32) -> &[u32] {
        &self.rows[self.offsets[c as usize]..self.offsets[c as usize + 1]]
    }

    fn resident_bytes(&self) -> usize {
        self.rows.capacity() * 4 + self.offsets.capacity() * 8
    }
}

/// What probe A did, every step counted, including the ones that found
/// nothing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CellWork {
    lookups: u64,
    cosines: u64,
    comparisons: u64,
    advances: u64,
    gallops: u64,
    id_reads: u64,
    cells_examined: u64,
    cells_with_match: u64,
    cells_productive: u64,
    bit_tests: u64,
}

/// First index in `keys[lo..]` (ascending) whose key is >= `target`, by
/// exponential then binary search from `lo`, and the number of keys read.
fn gallop<K: Fn(usize) -> u64>(key: K, len: usize, lo: usize, target: u64) -> (usize, u64) {
    let mut reads = 0u64;
    let mut step = 1usize;
    let mut hi = lo;
    while hi < len {
        reads += 1;
        if key(hi) >= target {
            break;
        }
        hi += step;
        step <<= 1;
    }
    let (mut a, mut b) = (hi.saturating_sub(step >> 1).max(lo), hi.min(len));
    while a < b {
        let m = (a + b) / 2;
        reads += 1;
        if key(m) < target {
            a = m + 1;
        } else {
            b = m;
        }
    }
    (a, reads)
}

/// `S ∩ cell` in the cell's order (ascending external id), appended to
/// `out` until `out.len() == budget`; a two-pointer merge with galloping on
/// whichever side falls behind. Returns whether the cell held a match.
fn merge_cell(
    s: &[u64],
    cell: &[u32],
    ids: &[u64],
    budget: usize,
    out: &mut Vec<u64>,
    w: &mut CellWork,
) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    let mut any = false;
    while i < s.len() && j < cell.len() && out.len() < budget {
        w.id_reads += 1;
        let key = ids[cell[j] as usize];
        w.comparisons += 1;
        if key == s[i] {
            out.push(u64::from(cell[j]));
            any = true;
            i += 1;
            j += 1;
            w.advances += 2;
        } else if s[i] < key {
            let (next, reads) = gallop(|k| s[k], s.len(), i + 1, key);
            i = next;
            w.comparisons += reads;
            w.gallops += 1;
            w.advances += 1;
        } else {
            let (next, reads) = gallop(|k| ids[cell[k] as usize], cell.len(), j + 1, s[i]);
            j = next;
            w.comparisons += reads;
            w.id_reads += reads;
            w.gallops += 1;
            w.advances += 1;
        }
    }
    any
}

/// Probe A: the routed shortlist without materialising `s_rows` or the
/// per-cell bucket. Membership first (the mixed-regime contract: an id
/// outside the base means the caller scans all of S, so `None`); then the
/// `|S| <= budget` branch as production (rows in S order); else every cell
/// scored with the production function and tie-break, and the matches of
/// each cell in turn merged out of S until the budget. Same sequence as
/// `IvfRouter::probe` on the same inputs, by construction; asserted by the
/// identity check.
#[allow(clippy::too_many_arguments)]
fn probe_a(
    s: &[u64],
    query: &[f32],
    centroids: &[f32],
    dim: usize,
    members: &CellMembers,
    ids: &[u64],
    id_to_row: &AHashMap<u64, super::VecId>,
    budget: usize,
    w: &mut CellWork,
) -> Option<Vec<u64>> {
    w.lookups += s.len() as u64;
    if !s.iter().all(|id| id_to_row.contains_key(id)) {
        return None;
    }
    if s.len() <= budget {
        return Some(s.iter().map(|id| u64::from(id_to_row[id])).collect());
    }
    let n_cells = members.offsets.len() - 1;
    let mut cells: Vec<(f32, u32)> = (0..n_cells)
        .map(|c| {
            (
                skeg_simd::cosine_f32(query, &centroids[c * dim..(c + 1) * dim]),
                c as u32,
            )
        })
        .collect();
    w.cosines += n_cells as u64;
    cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out: Vec<u64> = Vec::with_capacity(budget);
    for (_, c) in cells {
        if out.len() >= budget {
            break;
        }
        let cell = members.cell(c);
        if cell.is_empty() {
            continue;
        }
        w.cells_examined += 1;
        let before = out.len();
        if merge_cell(s, cell, ids, budget, &mut out, w) {
            w.cells_with_match += 1;
        }
        if out.len() > before {
            w.cells_productive += 1;
        }
    }
    Some(out)
}

/// Probe B: the same contract as A, but the membership pass - paid anyway -
/// marks the matching rows in a bitmap of `n` bits, and each examined cell
/// is walked in its own order (ascending external id) testing bits, so no
/// cell restarts from S. Temporary memory: `n / 8` bytes plus the shortlist.
#[allow(clippy::too_many_arguments)]
fn probe_b(
    s: &[u64],
    query: &[f32],
    centroids: &[f32],
    dim: usize,
    members: &CellMembers,
    n: usize,
    id_to_row: &AHashMap<u64, super::VecId>,
    budget: usize,
    w: &mut CellWork,
) -> Option<Vec<u64>> {
    w.lookups += s.len() as u64;
    if s.len() <= budget {
        let mut rows = Vec::with_capacity(s.len());
        for id in s {
            rows.push(u64::from(*id_to_row.get(id)?));
        }
        return Some(rows);
    }
    let mut bits = vec![0u64; n.div_ceil(64)];
    for id in s {
        let r = *id_to_row.get(id)? as usize;
        bits[r / 64] |= 1u64 << (r % 64);
    }
    let n_cells = members.offsets.len() - 1;
    let mut cells: Vec<(f32, u32)> = (0..n_cells)
        .map(|c| {
            (
                skeg_simd::cosine_f32(query, &centroids[c * dim..(c + 1) * dim]),
                c as u32,
            )
        })
        .collect();
    w.cosines += n_cells as u64;
    cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out: Vec<u64> = Vec::with_capacity(budget);
    for (_, c) in cells {
        if out.len() >= budget {
            break;
        }
        let cell = members.cell(c);
        if cell.is_empty() {
            continue;
        }
        w.cells_examined += 1;
        let before = out.len();
        let mut any = false;
        for &r in cell {
            w.bit_tests += 1;
            if bits[r as usize / 64] >> (r % 64) & 1 == 1 {
                any = true;
                if out.len() < budget {
                    out.push(u64::from(r));
                } else {
                    break;
                }
            }
        }
        w.cells_with_match += u64::from(any);
        w.cells_productive += u64::from(out.len() > before);
    }
    Some(out)
}

/// A tiny base for the fixtures: rows 0..8 with NON-monotonic external ids,
/// two cells whose centroids tie for one query and differ for another.
/// cell 0: rows {0, 2, 4, 6} = ids {50, 10, 30, 70}; cell 1: rows {1, 3, 5, 7} = ids {20, 60, 40, 80}.
fn tiny_base() -> (Vec<u64>, Vec<u32>, Vec<f32>, AHashMap<u64, super::VecId>) {
    let ids: Vec<u64> = vec![50, 20, 10, 60, 30, 40, 70, 80];
    let cell_of: Vec<u32> = vec![0, 1, 0, 1, 0, 1, 0, 1];
    let centroids: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
    let id_to_row: AHashMap<u64, super::VecId> = ids
        .iter()
        .enumerate()
        .map(|(r, &id)| (id, r as super::VecId))
        .collect();
    (ids, cell_of, centroids, id_to_row)
}

/// The production probe on the same tiny base, for the fixtures to compare
/// against without a router: cells holding matches ranked by cosine then
/// id, matches in S order, hard ceiling; `|S| <= budget` returns S's rows.
fn reference_probe(
    s: &[u64],
    query: &[f32],
    centroids: &[f32],
    cell_of: &[u32],
    id_to_row: &AHashMap<u64, super::VecId>,
    budget: usize,
) -> Vec<u64> {
    let rows: Vec<u64> = s.iter().map(|id| u64::from(id_to_row[id])).collect();
    if rows.len() <= budget {
        return rows;
    }
    let mut by_cell: AHashMap<u32, Vec<u64>> = AHashMap::new();
    for &r in &rows {
        by_cell.entry(cell_of[r as usize]).or_default().push(r);
    }
    let mut cells: Vec<(f32, u32)> = by_cell
        .keys()
        .map(|&c| {
            (
                skeg_simd::cosine_f32(query, &centroids[c as usize * 2..c as usize * 2 + 2]),
                c,
            )
        })
        .collect();
    cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (_, c) in cells {
        let room = budget - out.len();
        let m = &by_cell[&c];
        if m.len() >= room {
            out.extend_from_slice(&m[..room]);
            break;
        }
        out.extend_from_slice(m);
    }
    out
}

#[test]
fn cell_members_order_each_cell_by_external_id_even_when_rows_are_not() {
    let (ids, cell_of, _, _) = tiny_base();
    let m = CellMembers::build(2, |r| cell_of[r as usize], &ids);
    assert_eq!(m.cell(0), &[2, 4, 0, 6]); // ids 10, 30, 50, 70
    assert_eq!(m.cell(1), &[1, 5, 3, 7]); // ids 20, 40, 60, 80
    assert_eq!(m.offsets, vec![0, 4, 8]);
    assert!(m.resident_bytes() >= 8 * 4 + 3 * 8);
}

#[test]
fn probe_a_matches_the_reference_on_every_branch() {
    let (ids, cell_of, cents, id_to_row) = tiny_base();
    let m = CellMembers::build(2, |r| cell_of[r as usize], &ids);
    let q_tie = [0.70710677f32, 0.70710677];
    let q_c1 = [0.1f32, 0.9];
    let all: Vec<u64> = {
        let mut v = ids.clone();
        v.sort_unstable();
        v
    };
    for (name, s, q, budget) in [
        ("S in one cell", vec![10u64, 30, 70], q_c1.as_slice(), 2),
        ("S = whole base", all.clone(), q_c1.as_slice(), 5),
        ("S empty", vec![], q_c1.as_slice(), 3),
        (
            "|S| <= budget keeps S order",
            vec![80u64, 10, 40],
            q_c1.as_slice(),
            3,
        ),
        ("budget 0", all.clone(), q_c1.as_slice(), 0),
        ("budget 1", all.clone(), q_c1.as_slice(), 1),
        ("budget exact", vec![10u64, 20, 30, 40], q_tie.as_slice(), 4),
        ("budget over", vec![10u64, 20, 30], q_tie.as_slice(), 2),
        ("cosine tie between cells", all.clone(), q_tie.as_slice(), 6),
    ] {
        let mut w = CellWork::default();
        let got =
            probe_a(&s, q, &cents, 2, &m, &ids, &id_to_row, budget, &mut w).expect("all in base");
        let want = reference_probe(&s, q, &cents, &cell_of, &id_to_row, budget);
        assert_eq!(got, want, "A: {name}");
        assert!(
            got.len() <= budget.max(if s.len() <= budget { s.len() } else { 0 }),
            "{name}: over budget"
        );
        let mut w = CellWork::default();
        let got_b = probe_b(&s, q, &cents, 2, &m, ids.len(), &id_to_row, budget, &mut w)
            .expect("all in base");
        assert_eq!(got_b, want, "B: {name}");
    }
}

#[test]
fn probe_a_reports_an_id_outside_the_base_instead_of_guessing() {
    let (ids, cell_of, cents, id_to_row) = tiny_base();
    let m = CellMembers::build(2, |r| cell_of[r as usize], &ids);
    let mut w = CellWork::default();
    assert_eq!(
        probe_a(
            &[10, 999, 30],
            &[0.1, 0.9],
            &cents,
            2,
            &m,
            &ids,
            &id_to_row,
            2,
            &mut w
        ),
        None
    );
    assert_eq!(w.lookups, 3);
    assert_eq!(
        w.cosines, 0,
        "no ranking happens for a query that will be scanned"
    );
    let mut w = CellWork::default();
    assert_eq!(
        probe_b(
            &[10, 999, 30],
            &[0.1, 0.9],
            &cents,
            2,
            &m,
            ids.len(),
            &id_to_row,
            2,
            &mut w
        ),
        None
    );
    assert_eq!(w.cosines, 0);
    // The |S| <= budget branch of B reports a missing id too, and keeps S order otherwise.
    assert_eq!(
        probe_b(
            &[80, 999],
            &[0.1, 0.9],
            &cents,
            2,
            &m,
            ids.len(),
            &id_to_row,
            5,
            &mut w
        ),
        None
    );
    assert_eq!(
        probe_b(
            &[80, 10],
            &[0.1, 0.9],
            &cents,
            2,
            &m,
            ids.len(),
            &id_to_row,
            5,
            &mut w
        ),
        Some(vec![7, 2])
    );
}

#[test]
fn probe_b_carries_no_bits_from_one_query_to_the_next() {
    // Two consecutive queries with disjoint filters on the same members:
    // the second must see none of the first's rows.
    let (ids, cell_of, cents, id_to_row) = tiny_base();
    let m = CellMembers::build(2, |r| cell_of[r as usize], &ids);
    let q = [0.1f32, 0.9];
    let mut w = CellWork::default();
    let first = probe_b(
        &[10, 20, 30, 40, 50],
        &q,
        &cents,
        2,
        &m,
        ids.len(),
        &id_to_row,
        3,
        &mut w,
    )
    .unwrap();
    assert_eq!(
        first,
        reference_probe(&[10, 20, 30, 40, 50], &q, &cents, &cell_of, &id_to_row, 3)
    );
    let second = probe_b(
        &[60, 70, 80],
        &q,
        &cents,
        2,
        &m,
        ids.len(),
        &id_to_row,
        2,
        &mut w,
    )
    .unwrap();
    assert_eq!(
        second,
        reference_probe(&[60, 70, 80], &q, &cents, &cell_of, &id_to_row, 2)
    );
    assert!(
        second
            .iter()
            .all(|r| ![50, 20, 10, 30, 40].contains(&ids[*r as usize])),
        "stale bits from the first query"
    );
}

#[test]
fn merge_of_interleaved_disjoint_ids_costs_comparisons_and_yields_nothing() {
    // cell ids 10 30 50 70 (rows 2 4 0 6); S = 15 35 55 75: disjoint, interleaved.
    let (ids, cell_of, _, _) = tiny_base();
    let m = CellMembers::build(2, |r| cell_of[r as usize], &ids);
    let mut out = Vec::new();
    let mut w = CellWork::default();
    let any = merge_cell(&[15, 35, 55, 75], m.cell(0), &ids, 10, &mut out, &mut w);
    assert!(!any && out.is_empty());
    assert!(
        w.comparisons >= 4 && w.id_reads >= 4,
        "an empty intersection is not free: {w:?}"
    );
    // And a match after a long disjoint prefix is still found, in cell order.
    let mut out = Vec::new();
    let mut w = CellWork::default();
    assert!(merge_cell(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 70],
        m.cell(0),
        &ids,
        10,
        &mut out,
        &mut w
    ));
    assert_eq!(out, vec![6]);
    assert!(w.gallops >= 1);
}

#[test]
fn gallop_finds_the_first_key_at_or_past_the_target() {
    let keys = [1u64, 3, 5, 7, 9, 11, 13];
    assert_eq!(gallop(|k| keys[k], keys.len(), 0, 7).0, 3);
    assert_eq!(gallop(|k| keys[k], keys.len(), 0, 8).0, 4);
    assert_eq!(gallop(|k| keys[k], keys.len(), 2, 5).0, 2);
    assert_eq!(gallop(|k| keys[k], keys.len(), 0, 100).0, keys.len());
    assert_eq!(gallop(|k| keys[k], keys.len(), 0, 0).0, 0);
    assert!(
        gallop(|k| keys[k], keys.len(), 0, 13).1 >= 3,
        "reads are counted"
    );
}

/// Identity check: probe A against `IvfRouter::probe` on the
/// real index, every query, every budget, as a sequence of rows; and the
/// final results as an ordered sequence of (id, score). Also reports the
/// work counters and what the production path allocates per query.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_PHASE_INDEX=.. SKEG_CORPUS=.. SKEG_QUERIES=.. SKEG_PHASE_QUERIES=1000 \
///   cargo test -p skeg-vector --release --lib vamana::phase_cost::cell_access_identity -- --ignored --exact --nocapture
/// ```
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn cell_access_identity() {
    let (k, rerank) = campaign_k();
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    let router = disk.ivf.as_ref().expect("a router");
    let n_cells = router.n_cells();
    let t0 = std::time::Instant::now();
    let members = CellMembers::build(
        n_cells,
        |r| router.cell_of_row(u64::from(r)),
        &disk.base.ids,
    );
    println!(
        "k={k} rerank={rerank} members: {} rows, {} cells, resident {} KiB ({:.1} B/row), built in {:.1} ms\n",
        members.rows.len(),
        n_cells,
        members.resident_bytes() / 1024,
        members.resident_bytes() as f64 / n as f64,
        t0.elapsed().as_secs_f64() * 1e3
    );
    // `SKEG_PHASE_BUDGETS` so a new budget can be licensed without a code
    // change: B's recall at a budget IS production's, but only where the
    // identity has been checked at that budget.
    let budgets: Vec<usize> = std::env::var("SKEG_PHASE_BUDGETS")
        .unwrap_or_else(|_| "4096,8192,12288".into())
        .split(',')
        .map(|s| s.trim().parse().expect("SKEG_PHASE_BUDGETS"))
        .collect();
    for filter in filters(&corpus, n, dim) {
        for &budget in &budgets {
            let (mut w, mut wb) = (CellWork::default(), CellWork::default());
            let (mut nq, mut short_branch, mut temp_prod, mut temp_a) =
                (0usize, 0usize, 0u64, 0u64);
            for qi in 0..q_used {
                let q = &queries[qi * dim..(qi + 1) * dim];
                let matches = filter.matches(q);
                let qn = normalise(q);
                // Production: map, bucket, probe.
                let rows: Vec<u64> = matches
                    .iter()
                    .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                    .collect();
                if rows.len() < matches.len() {
                    continue;
                }
                let (by_cell, _) = router.ranked_cells(&qn, &rows);
                let want = router.probe(&qn, &rows, budget);
                let got = probe_a(
                    matches,
                    &qn,
                    router.centroids(),
                    dim,
                    &members,
                    &disk.base.ids,
                    &disk.base.id_to_main_row,
                    budget,
                    &mut w,
                )
                .expect("all ids in base");
                assert_eq!(
                    got, want,
                    "{} query {qi} budget {budget}: A candidate sequence differs",
                    filter.name
                );
                let got_b = probe_b(
                    matches,
                    &qn,
                    router.centroids(),
                    dim,
                    &members,
                    n,
                    &disk.base.id_to_main_row,
                    budget,
                    &mut wb,
                )
                .expect("all ids in base");
                assert_eq!(
                    got_b, want,
                    "{} query {qi} budget {budget}: B candidate sequence differs",
                    filter.name
                );
                #[allow(clippy::cast_possible_truncation)]
                let mut sorted: Vec<super::VecId> =
                    got.iter().map(|&r| r as super::VecId).collect();
                sorted.sort_unstable();
                let a = disk
                    .score_base_rows_quantized(q, &sorted, k, rerank)
                    .expect("score")
                    .0;
                let b = disk
                    .score_base_rows_quantized(q, &sorted, k, rerank)
                    .expect("score")
                    .0;
                assert_eq!(
                    a, b,
                    "{} query {qi}: results differ as (id, score) sequences",
                    filter.name
                );
                nq += 1;
                short_branch += usize::from(matches.len() <= budget);
                temp_prod += (rows.len() * 8
                    + by_cell.values().map(Vec::len).sum::<usize>() * 8
                    + by_cell.len() * 24
                    + want.len() * 16) as u64;
                temp_a += (got.len() * 16) as u64;
            }
            if nq == 0 {
                continue;
            }
            let m = nq as f64;
            println!(
                "{:<15} B={budget:<5} identical {nq} (|S|<=B branch {short_branch}) | per query: lookups {:>6.0} cosines {:>4.0} cmp {:>7.0} adv {:>6.0} gallops {:>5.0} id_reads {:>6.0} cells ex/match/prod {:>4.0}/{:>4.0}/{:>4.0} | temp KiB prod {:>5.0} A {:>4.0}",
                filter.name,
                w.lookups as f64 / m,
                w.cosines as f64 / m,
                w.comparisons as f64 / m,
                w.advances as f64 / m,
                w.gallops as f64 / m,
                w.id_reads as f64 / m,
                w.cells_examined as f64 / m,
                w.cells_with_match as f64 / m,
                w.cells_productive as f64 / m,
                temp_prod as f64 / m / 1024.0,
                temp_a as f64 / m / 1024.0,
            );
            println!(
                "{:<15} B={budget:<5} B-variant: bit tests {:>7.0} cells ex/match/prod {:>4.0}/{:>4.0}/{:>4.0} | temp KiB B {:>4.0}",
                "",
                wb.bit_tests as f64 / m,
                wb.cells_examined as f64 / m,
                wb.cells_with_match as f64 / m,
                wb.cells_productive as f64 / m,
                (n.div_ceil(64) * 8) as f64 / 1024.0 + temp_a as f64 / m / 1024.0,
            );
        }
    }
}

/// Cost measurement of steps 2-3, one variant per process (`SKEG_CELL_VARIANT=prod|a|b`):
/// steps 2-3 (production: id -> row map, bucket, rank, probe; A/B:
/// membership, rank, per-cell merge or bit walk) and the full routed query
/// (steps 2-3, sort, tq2 scoring, re-rank), on the routed queries of every
/// family, one warm-up pass discarded, `SKEG_BENCH_PASSES` timed, one
/// thread. No oracle, no identity check: that is `cell_access_identity`.
/// Temporary bytes per query are measured from the structures each variant
/// allocates, S included in all three.
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
#[allow(clippy::too_many_lines)]
fn cell_access_latency() {
    let (k, rerank) = campaign_k();
    use std::time::Instant;

    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "prod".into());
    let passes: usize = std::env::var("SKEG_BENCH_PASSES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let budget = super::search::shortlist();
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    let router = disk.ivf.as_ref().expect("a router");
    let members = CellMembers::build(
        router.n_cells(),
        |r| router.cell_of_row(u64::from(r)),
        &disk.base.ids,
    );
    println!("{}", crate::allocator_identity());
    println!(
        "variant={variant} budget={budget} passes={passes} warmup=1 threads=1 members resident {} KiB\n",
        members.resident_bytes() / 1024
    );
    for filter in filters(&corpus, n, dim) {
        let sets: Vec<&[u64]> = (0..q_used)
            .map(|qi| filter.matches(&queries[qi * dim..(qi + 1) * dim]))
            .collect();
        let routed: Vec<bool> = (0..q_used)
            .map(|qi| {
                let (_, st) = disk
                    .search_filtered_hybrid_stats(
                        &queries[qi * dim..(qi + 1) * dim],
                        sets[qi],
                        k,
                        rerank,
                    )
                    .expect("plan");
                st.is_some_and(|s| s.plan == SearchPlan::IvfRoute)
            })
            .collect();
        let n_routed = routed.iter().filter(|r| **r).count();
        if n_routed == 0 {
            println!("{} routed 0: skipped\n", filter.name);
            continue;
        }
        let (mut steps_ns, mut full_ns) = (Vec::new(), Vec::new());
        let mut temp_bytes = 0u64;
        let mut w = CellWork::default();
        for pass in 0..=passes {
            for qi in 0..q_used {
                if !routed[qi] {
                    continue;
                }
                let q = &queries[qi * dim..(qi + 1) * dim];
                let s = sets[qi];
                let t0 = Instant::now();
                let (short, temp): (Vec<u64>, u64) = match variant.as_str() {
                    "prod" => {
                        let rows: Vec<u64> = s
                            .iter()
                            .filter_map(|id| {
                                disk.base.id_to_main_row.get(id).map(|&r| u64::from(r))
                            })
                            .collect();
                        assert_eq!(rows.len(), s.len());
                        let qn = normalise(q);
                        let (by_cell, _) = router.ranked_cells(&qn, &rows);
                        let short = router.probe(&qn, &rows, budget);
                        let temp = (rows.len() * 8
                            + by_cell.values().map(Vec::len).sum::<usize>() * 8
                            + by_cell.len() * 24) as u64;
                        (short, temp)
                    }
                    "a" => {
                        let qn = normalise(q);
                        let short = probe_a(
                            s,
                            &qn,
                            router.centroids(),
                            dim,
                            &members,
                            &disk.base.ids,
                            &disk.base.id_to_main_row,
                            budget,
                            &mut w,
                        )
                        .expect("in base");
                        (short, 0)
                    }
                    "b" => {
                        let qn = normalise(q);
                        let short = probe_b(
                            s,
                            &qn,
                            router.centroids(),
                            dim,
                            &members,
                            n,
                            &disk.base.id_to_main_row,
                            budget,
                            &mut w,
                        )
                        .expect("in base");
                        (short, (n.div_ceil(64) * 8) as u64)
                    }
                    other => panic!("SKEG_CELL_VARIANT: {other}"),
                };
                let t_steps = t0.elapsed().as_nanos() as u64;
                #[allow(clippy::cast_possible_truncation)]
                let mut sorted: Vec<super::VecId> =
                    short.iter().map(|&r| r as super::VecId).collect();
                sorted.sort_unstable();
                let hits = disk
                    .score_base_rows_quantized(q, &sorted, k, rerank)
                    .expect("score")
                    .0;
                let t_full = t0.elapsed().as_nanos() as u64;
                std::hint::black_box(hits);
                if pass > 0 {
                    steps_ns.push(t_steps);
                    full_ns.push(t_full);
                    temp_bytes += temp + (s.len() * 8 + short.len() * 16) as u64;
                }
            }
        }
        steps_ns.sort_unstable();
        full_ns.sort_unstable();
        let pct = |v: &[u64], p: f64| v[((v.len() - 1) as f64 * p).round() as usize] as f64 / 1e6;
        let m = steps_ns.len() as f64;
        println!(
            "{:<15} routed {n_routed} n={} | steps2-3 p50 {:.3} p95 {:.3} p99 {:.3} ms | full p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms | temp KiB/query {:.0} | cmp {:.0} bit {:.0} cells ex {:.0}",
            filter.name,
            steps_ns.len(),
            pct(&steps_ns, 0.5),
            pct(&steps_ns, 0.95),
            pct(&steps_ns, 0.99),
            pct(&full_ns, 0.5),
            pct(&full_ns, 0.95),
            pct(&full_ns, 0.99),
            pct(&full_ns, 1.0),
            temp_bytes as f64 / m / 1024.0,
            w.comparisons as f64 / m,
            w.bit_tests as f64 / m,
            w.cells_examined as f64 / m,
        );
    }
}

/// `k` for the benches (`SKEG_PHASE_K`, default 10) and the server's
/// re-rank rule for it (`max(8k, 64)`).
fn campaign_k() -> (usize, usize) {
    let k: usize = std::env::var("SKEG_PHASE_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(K);
    (k, (k * 8).max(64))
}

/// Export for the memory bench: every filter's match set and, for every
/// query, the set it uses and whether production routes it, so the
/// measured process never holds the f32 corpus. Files in
/// `SKEG_PHASE_EXPORT`: `sets.bin` (u64 count; per set u64 len + ids),
/// `items.bin` (u64 count; per item u64 set, u64 query, u64 routed),
/// `manifest.txt` (index digest, counts). The driver hashes them.
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn cell_access_export() {
    let (k, rerank) = campaign_k();
    use std::io::Write;

    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    let out =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    std::fs::create_dir_all(&out).unwrap();
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let mut items: Vec<(u64, u64, u64)> = Vec::new();
    for filter in filters(&corpus, n, dim) {
        let base = sets.len();
        sets.extend(filter.sets.iter().cloned());
        for qi in 0..q_used {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let si = base + filter.pick(q);
            let (_, st) = disk
                .search_filtered_hybrid_stats(q, &sets[si], k, rerank)
                .expect("plan");
            items.push((
                si as u64,
                qi as u64,
                u64::from(st.is_some_and(|s| s.plan == SearchPlan::IvfRoute)),
            ));
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("sets.bin")).unwrap());
    f.write_all(&(sets.len() as u64).to_le_bytes()).unwrap();
    for s in &sets {
        f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
        for id in s {
            f.write_all(&id.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("items.bin")).unwrap());
    f.write_all(&(items.len() as u64).to_le_bytes()).unwrap();
    for (a, b, r) in &items {
        f.write_all(&a.to_le_bytes()).unwrap();
        f.write_all(&b.to_le_bytes()).unwrap();
        f.write_all(&r.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
    let digest = std::fs::read_to_string(
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_INDEX").unwrap()).join("corpus.fnv64"),
    )
    .unwrap();
    std::fs::write(
        out.join("manifest.txt"),
        format!(
            "index_digest {}\nsets {}\nitems {}\nrouted {}\nqueries {q_used}\n",
            digest.trim(),
            sets.len(),
            items.len(),
            items.iter().filter(|i| i.2 == 1).count()
        ),
    )
    .unwrap();
    println!(
        "exported {} sets, {} items ({} routed) to {}",
        sets.len(),
        items.len(),
        items.iter().filter(|i| i.2 == 1).count(),
        out.display()
    );
}

fn read_u64s(path: &Path) -> Vec<u64> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// Threaded cost measurement, one variant per process (`SKEG_CELL_VARIANT=prod|b`,
/// `SKEG_BENCH_THREADS`), inputs from `cell_access_export`, no corpus in
/// memory. Both variants: same warm-up (one pass by every thread, monitor
/// off), same baseline point (after the inputs are loaded and before any
/// variant-specific structure), then B builds its members (reported as the
/// additional resident bytes). Measured: absolute RSS baseline and peak
/// (2 ms samples); peak of requests actually in flight; peak of live
/// temporary bytes (each call adds its structures on entry, removes them
/// on exit); per-call latency; throughput. `prod` replays the production
/// steps with the production functions (map, `ranked_cells`, `probe`,
/// scorer) so its temporary bytes can be counted.
#[test]
#[ignore = "needs SKEG_PHASE_EXPORT"]
#[allow(clippy::too_many_lines)]
fn cell_access_concurrency() {
    let (k, rerank) = campaign_k();
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "prod".into());
    let threads = envu("SKEG_BENCH_THREADS", 1).max(1);
    let passes = envu("SKEG_BENCH_PASSES", 3);
    let budget = super::search::shortlist();
    let export =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    let manifest = std::fs::read_to_string(export.join("manifest.txt")).unwrap();
    let digest = manifest
        .lines()
        .find_map(|l| l.strip_prefix("index_digest "))
        .expect("manifest digest");
    let (queries, _nq, dim, disk) = index_only(digest);
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    let n = disk.live_count;
    let raw = read_u64s(&export.join("sets.bin"));
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let (mut p, count) = (1usize, raw[0] as usize);
    for _ in 0..count {
        let len = raw[p] as usize;
        sets.push(raw[p + 1..p + 1 + len].to_vec());
        p += 1 + len;
    }
    let raw = read_u64s(&export.join("items.bin"));
    let items: Vec<(usize, usize)> = raw[1..]
        .chunks_exact(3)
        .filter(|c| c[2] == 1)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let router = disk.ivf.as_ref().expect("a router");
    let s_bytes: usize = sets.iter().map(|s| s.len() * 8).sum();

    // Same baseline point for both variants: inputs loaded, nothing else.
    let mut baseline = u64::MAX;
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        baseline = baseline.min(skeg_platform::rss_bytes());
    }
    let members = (variant == "b").then(|| {
        CellMembers::build(
            router.n_cells(),
            |r| router.cell_of_row(u64::from(r)),
            &disk.base.ids,
        )
    });
    let resident_extra = members.as_ref().map_or(0, CellMembers::resident_bytes);
    println!("{}", crate::allocator_identity());
    println!(
        "variant={variant} threads={threads} passes={passes} budget={budget} items={} (routed) | baseline RSS {:.1} MiB (index + inputs; sets {:.1} MiB shared) | resident extra {} KiB",
        items.len(),
        baseline as f64 / 1048576.0,
        s_bytes as f64 / 1048576.0,
        resident_extra / 1024
    );

    let stop = AtomicBool::new(false);
    let peak_rss = AtomicU64::new(0);
    let inflight = AtomicU64::new(0);
    let peak_inflight = AtomicU64::new(0);
    let live_temp = AtomicU64::new(0);
    let peak_temp = AtomicU64::new(0);
    let monitor_on = AtomicBool::new(false);
    let t_wall = std::sync::Mutex::new(None::<Instant>);
    let barrier = std::sync::Barrier::new(threads);
    let lat: Vec<Vec<u64>> = std::thread::scope(|sc| {
        let monitor = sc.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                if monitor_on.load(Ordering::Relaxed) {
                    peak_rss.fetch_max(skeg_platform::rss_bytes(), Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (disk, sets, queries, items, members, variant, barrier) =
                    (&disk, &sets, &queries, &items, &members, &variant, &barrier);
                let (inflight, peak_inflight, live_temp, peak_temp, monitor_on, t_wall) = (
                    &inflight,
                    &peak_inflight,
                    &live_temp,
                    &peak_temp,
                    &monitor_on,
                    &t_wall,
                );
                sc.spawn(move || {
                    let mut ns = Vec::new();
                    for pass in 0..=passes {
                        if pass == 1 {
                            // Warm-up done by every thread: start the clocks together.
                            barrier.wait();
                            if t == 0 {
                                monitor_on.store(true, Ordering::Relaxed);
                                *t_wall.lock().unwrap() = Some(Instant::now());
                            }
                            barrier.wait();
                        }
                        for &(si, qi) in items.iter().skip(t).step_by(threads) {
                            let q = &queries[qi * dim..(qi + 1) * dim];
                            let s = &sets[si];
                            let now = inflight.fetch_add(1, Ordering::Relaxed) + 1;
                            peak_inflight.fetch_max(now, Ordering::Relaxed);
                            let t0 = Instant::now();
                            let temp: u64;
                            let hits = if variant == "prod" {
                                let rows: Vec<u64> = s
                                    .iter()
                                    .filter_map(|id| {
                                        disk.base.id_to_main_row.get(id).map(|&r| u64::from(r))
                                    })
                                    .collect();
                                let qn = normalise(q);
                                let (by_cell, _) =
                                    disk.ivf.as_ref().unwrap().ranked_cells(&qn, &rows);
                                let short = disk.ivf.as_ref().unwrap().probe(&qn, &rows, budget);
                                temp = (rows.capacity() * 8
                                    + by_cell.values().map(Vec::capacity).sum::<usize>() * 8
                                    + by_cell.len() * 24
                                    + short.capacity() * 16)
                                    as u64;
                                let l = live_temp.fetch_add(temp, Ordering::Relaxed) + temp;
                                peak_temp.fetch_max(l, Ordering::Relaxed);
                                #[allow(clippy::cast_possible_truncation)]
                                let mut sorted: Vec<super::VecId> =
                                    short.iter().map(|&r| r as super::VecId).collect();
                                sorted.sort_unstable();
                                disk.score_base_rows_quantized(q, &sorted, k, rerank)
                                    .expect("score")
                                    .0
                            } else {
                                let mut w = CellWork::default();
                                let qn = normalise(q);
                                let short = probe_b(
                                    s,
                                    &qn,
                                    disk.ivf.as_ref().unwrap().centroids(),
                                    dim,
                                    members.as_ref().unwrap(),
                                    n,
                                    &disk.base.id_to_main_row,
                                    budget,
                                    &mut w,
                                )
                                .expect("in base");
                                temp = (n.div_ceil(64) * 8 + short.capacity() * 16) as u64;
                                let l = live_temp.fetch_add(temp, Ordering::Relaxed) + temp;
                                peak_temp.fetch_max(l, Ordering::Relaxed);
                                #[allow(clippy::cast_possible_truncation)]
                                let mut sorted: Vec<super::VecId> =
                                    short.iter().map(|&r| r as super::VecId).collect();
                                sorted.sort_unstable();
                                disk.score_base_rows_quantized(q, &sorted, k, rerank)
                                    .expect("score")
                                    .0
                            };
                            std::hint::black_box(hits);
                            live_temp.fetch_sub(temp, Ordering::Relaxed);
                            inflight.fetch_sub(1, Ordering::Relaxed);
                            if pass > 0 {
                                ns.push(t0.elapsed().as_nanos() as u64);
                            }
                        }
                    }
                    ns
                })
            })
            .collect();
        let out: Vec<Vec<u64>> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        stop.store(true, Ordering::Relaxed);
        monitor.join().unwrap();
        out
    });
    let wall = t_wall.lock().unwrap().unwrap().elapsed().as_secs_f64();
    let mut all: Vec<u64> = lat.concat();
    all.sort_unstable();
    let pct = |p: f64| all[((all.len() - 1) as f64 * p).round() as usize] as f64 / 1e6;
    let peak = peak_rss.load(Ordering::Relaxed);
    println!(
        "  RSS peak {:.1} MiB, delta vs baseline {:.2} MiB (of which resident extra {:.2} MiB) | in flight peak {} | live temp peak {:.2} MiB ({:.0} KiB per in-flight request) | calls {} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms | {:.0} qps",
        peak as f64 / 1048576.0,
        (peak as f64 - baseline as f64) / 1048576.0,
        resident_extra as f64 / 1048576.0,
        peak_inflight.load(Ordering::Relaxed),
        peak_temp.load(Ordering::Relaxed) as f64 / 1048576.0,
        peak_temp.load(Ordering::Relaxed) as f64
            / 1024.0
            / peak_inflight.load(Ordering::Relaxed).max(1) as f64,
        all.len(),
        pct(0.5),
        pct(0.95),
        pct(0.99),
        pct(1.0),
        all.len() as f64 / wall
    );
    // What stays once the load stops: the allocator's decay and what the row
    // cache kept. Live heap of the whole process is not counted: the counting
    // allocator is per thread, and jemalloc's statistics are off in the
    // server's build.
    let mut quiet = Vec::new();
    for wait_ms in [0, 1000, 2000] {
        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
        quiet.push(skeg_platform::rss_bytes() as f64 / 1048576.0);
    }
    let cache_held = disk
        .base
        .row_cache
        .as_ref()
        .map_or(0, |c| c.lock().unwrap().occupied_bytes());
    println!(
        "  quiet RSS 0s {:.1} 1s {:.1} 3s {:.1} MiB | row cache held {:.2} MiB | process live heap not measured",
        quiet[0],
        quiet[1],
        quiet[2],
        cache_held as f64 / 1048576.0
    );
}

/// Attribution run for the 24-request tail: the concurrency bench with the
/// row-cache lock probe switched on (per-thread counters, no shared
/// atomics), same inputs, same variants. Reports per query: lock
/// acquisitions, wait and hold time, hits, misses, evictions. Its latency
/// numbers carry the probe's cost and are NOT qualification numbers.
#[test]
#[ignore = "needs SKEG_PHASE_EXPORT"]
#[allow(clippy::too_many_lines)]
fn cell_access_cache_probe() {
    let (k, rerank) = campaign_k();
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use super::row_cache_probe;

    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "prod".into());
    let threads = envu("SKEG_BENCH_THREADS", 24).max(1);
    let passes = envu("SKEG_BENCH_PASSES", 3);
    let budget = super::search::shortlist();
    let export =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    let manifest = std::fs::read_to_string(export.join("manifest.txt")).unwrap();
    let digest = manifest
        .lines()
        .find_map(|l| l.strip_prefix("index_digest "))
        .expect("manifest digest");
    let (queries, _nq, dim, disk) = index_only(digest);
    let n = disk.live_count;
    let raw = read_u64s(&export.join("sets.bin"));
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let (mut p, count) = (1usize, raw[0] as usize);
    for _ in 0..count {
        let len = raw[p] as usize;
        sets.push(raw[p + 1..p + 1 + len].to_vec());
        p += 1 + len;
    }
    let raw = read_u64s(&export.join("items.bin"));
    let items: Vec<(usize, usize)> = raw[1..]
        .chunks_exact(3)
        .filter(|c| c[2] == 1)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let router = disk.ivf.as_ref().expect("a router");
    let members = (variant == "b").then(|| {
        CellMembers::build(
            router.n_cells(),
            |r| router.cell_of_row(u64::from(r)),
            &disk.base.ids,
        )
    });
    let cache_on = disk.base.row_cache.is_some();
    println!(
        "PROBE RUN (not for latency qualification): variant={variant} threads={threads} passes={passes} budget={budget} items={} row_cache={}",
        items.len(),
        if cache_on { "on" } else { "off" }
    );
    row_cache_probe::ON.store(true, Ordering::Relaxed);
    let barrier = std::sync::Barrier::new(threads);
    let t_wall = std::sync::Mutex::new(None::<Instant>);
    let out: Vec<(Vec<u64>, row_cache_probe::Probe)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (disk, sets, queries, items, members, variant, barrier, t_wall) = (
                    &disk, &sets, &queries, &items, &members, &variant, &barrier, &t_wall,
                );
                sc.spawn(move || {
                    let mut ns = Vec::new();
                    for pass in 0..=passes {
                        if pass == 1 {
                            barrier.wait();
                            row_cache_probe::take(); // discard the warm-up's counts
                            if t == 0 {
                                *t_wall.lock().unwrap() = Some(Instant::now());
                            }
                            barrier.wait();
                        }
                        for &(si, qi) in items.iter().skip(t).step_by(threads) {
                            let q = &queries[qi * dim..(qi + 1) * dim];
                            let s = &sets[si];
                            let t0 = Instant::now();
                            let short: Vec<u64> = if variant == "prod" {
                                let rows: Vec<u64> = s
                                    .iter()
                                    .filter_map(|id| {
                                        disk.base.id_to_main_row.get(id).map(|&r| u64::from(r))
                                    })
                                    .collect();
                                let qn = normalise(q);
                                disk.ivf.as_ref().unwrap().probe(&qn, &rows, budget)
                            } else {
                                let mut w = CellWork::default();
                                let qn = normalise(q);
                                probe_b(
                                    s,
                                    &qn,
                                    disk.ivf.as_ref().unwrap().centroids(),
                                    dim,
                                    members.as_ref().unwrap(),
                                    n,
                                    &disk.base.id_to_main_row,
                                    budget,
                                    &mut w,
                                )
                                .expect("in base")
                            };
                            #[allow(clippy::cast_possible_truncation)]
                            let mut sorted: Vec<super::VecId> =
                                short.iter().map(|&r| r as super::VecId).collect();
                            sorted.sort_unstable();
                            let hits = disk
                                .score_base_rows_quantized(q, &sorted, k, rerank)
                                .expect("score")
                                .0;
                            std::hint::black_box(hits);
                            if pass > 0 {
                                ns.push(t0.elapsed().as_nanos() as u64);
                            }
                        }
                    }
                    (ns, row_cache_probe::take())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    row_cache_probe::ON.store(false, Ordering::Relaxed);
    let wall = t_wall.lock().unwrap().unwrap().elapsed().as_secs_f64();
    let mut all: Vec<u64> = out.iter().flat_map(|(ns, _)| ns.iter().copied()).collect();
    all.sort_unstable();
    let pct = |p: f64| all[((all.len() - 1) as f64 * p).round() as usize] as f64 / 1e6;
    let mut tot = row_cache_probe::Probe::default();
    for (_, pr) in &out {
        tot.acquisitions += pr.acquisitions;
        tot.wait_ns += pr.wait_ns;
        tot.hold_ns += pr.hold_ns;
        tot.hits += pr.hits;
        tot.misses += pr.misses;
        tot.evictions += pr.evictions;
    }
    let calls = all.len() as f64;
    println!(
        "  lock: acquisitions/query {:.1} | wait/query {:.1} us, per acquisition {:.2} us | hold/query {:.1} us, per acquisition {:.2} us | hits/query {:.1} misses/query {:.1} (hit rate {:.1}%) evictions/query {:.1} | calls {} p50 {:.3} p95 {:.3} p99 {:.3} ms | {:.0} qps",
        tot.acquisitions as f64 / calls,
        tot.wait_ns as f64 / calls / 1e3,
        tot.wait_ns as f64 / tot.acquisitions.max(1) as f64 / 1e3,
        tot.hold_ns as f64 / calls / 1e3,
        tot.hold_ns as f64 / tot.acquisitions.max(1) as f64 / 1e3,
        tot.hits as f64 / calls,
        tot.misses as f64 / calls,
        100.0 * tot.hits as f64 / (tot.hits + tot.misses).max(1) as f64,
        tot.evictions as f64 / calls,
        all.len(),
        pct(0.5),
        pct(0.95),
        pct(0.99),
        all.len() as f64 / wall
    );
}

// ------------------------------------------------------------ Per-cell fixtures
// Contract of the filters and versions for the per-cell access, on real
// DiskVamanaIndex instances. They assert the invariants the
// integration must keep; none of them changes production to pass.

/// A small folded index with a router: `n` rows of `dim`, ids NOT in row
/// order (`id = 100_003 - 7 * row`), consolidated so the base is real.
fn small_index(dir: &Path, n: usize, dim: usize, seed: u64) -> DiskVamanaIndex {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(dir, dim, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    idx.set_auto_flush(false);
    for row in 0..n {
        let v: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        idx.insert(100_003 - 7 * row as u64, &v).unwrap();
    }
    idx.consolidate().unwrap().expect_clean();
    idx.build_ivf(4, 4).unwrap().expect_clean();
    idx
}

fn unit(dim: usize, seed: u64) -> Vec<f32> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    normalise(
        &(0..dim)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect::<Vec<f32>>(),
    )
}

/// Production's own condition for leaving the routed path: an id of S
/// without a base row.
fn production_falls_back(disk: &DiskVamanaIndex, s: &[u64]) -> bool {
    s.iter()
        .filter(|id| disk.base.id_to_main_row.contains_key(id))
        .count()
        < s.len()
}

#[test]
fn g1_mixed_regime_falls_back_exactly_when_production_does() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (n, dim) = (400usize, 16usize);
    let mut disk = small_index(tmp.path(), n, dim, 11);
    let router = disk.ivf.as_ref().unwrap();
    let members = CellMembers::build(
        router.n_cells(),
        |r| router.cell_of_row(u64::from(r)),
        &disk.base.ids,
    );
    let mut s: Vec<u64> = disk.base.ids.clone();
    s.sort_unstable();
    let q = unit(dim, 3);
    // Folded base: routed, identical to production.
    let mut w = CellWork::default();
    let rows: Vec<u64> = s
        .iter()
        .map(|id| u64::from(disk.base.id_to_main_row[id]))
        .collect();
    let got = probe_b(
        &s,
        &q,
        router.centroids(),
        dim,
        &members,
        n,
        &disk.base.id_to_main_row,
        32,
        &mut w,
    )
    .expect("all in base");
    assert_eq!(got, router.probe(&q, &rows, 32));
    assert!(!production_falls_back(&disk, &s));
    // An id in the delta (inserted, not consolidated): production scans all
    // of S; probe B reports it and does nothing else.
    disk.insert(5, &unit(dim, 4)).unwrap();
    let mut s2 = s.clone();
    s2.push(5);
    s2.sort_unstable();
    assert!(production_falls_back(&disk, &s2));
    let router = disk.ivf.as_ref().unwrap();
    assert_eq!(
        probe_b(
            &s2,
            &q,
            router.centroids(),
            dim,
            &members,
            n,
            &disk.base.id_to_main_row,
            32,
            &mut w
        ),
        None
    );
    // A tombstoned id: whatever production does with its row, B does the same.
    let victim = s[10];
    assert!(disk.delete(victim).unwrap());
    let router = disk.ivf.as_ref().unwrap();
    let b = probe_b(
        &s,
        &q,
        router.centroids(),
        dim,
        &members,
        n,
        &disk.base.id_to_main_row,
        32,
        &mut w,
    );
    assert_eq!(
        b.is_none(),
        production_falls_back(&disk, &s),
        "tombstone: fallback decision must match production"
    );
    if let Some(got) = b {
        let rows: Vec<u64> = s
            .iter()
            .map(|id| u64::from(disk.base.id_to_main_row[id]))
            .collect();
        assert_eq!(got, router.probe(&q, &rows, 32));
    }
}

#[test]
fn g1_members_are_rebuilt_with_the_router_after_a_consolidate() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (n, dim) = (300usize, 16usize);
    let mut disk = small_index(tmp.path(), n, dim, 21);
    let router = disk.ivf.as_ref().unwrap();
    let stale = CellMembers::build(
        router.n_cells(),
        |r| router.cell_of_row(u64::from(r)),
        &disk.base.ids,
    );
    for k in 0..40u64 {
        disk.insert(7_000_000 + k, &unit(dim, 100 + k)).unwrap();
    }
    disk.consolidate().unwrap().expect_clean();
    // The consolidate dropped the router; the integration rebuilds both together.
    assert!(
        disk.ivf.is_none(),
        "consolidate must drop the router the members were derived from"
    );
    disk.build_ivf(4, 4).unwrap().expect_clean();
    let router = disk.ivf.as_ref().unwrap();
    assert_ne!(
        stale.rows.len(),
        disk.base.ids.len(),
        "stale members no longer describe the base"
    );
    let fresh = CellMembers::build(
        router.n_cells(),
        |r| router.cell_of_row(u64::from(r)),
        &disk.base.ids,
    );
    assert_eq!(fresh.rows.len(), disk.base.ids.len());
    let mut s: Vec<u64> = disk.base.ids.clone();
    s.sort_unstable();
    let rows: Vec<u64> = s
        .iter()
        .map(|id| u64::from(disk.base.id_to_main_row[id]))
        .collect();
    for seed in 0..10 {
        let q = unit(dim, 500 + seed);
        let mut w = CellWork::default();
        let got = probe_b(
            &s,
            &q,
            router.centroids(),
            dim,
            &fresh,
            disk.live_count,
            &disk.base.id_to_main_row,
            40,
            &mut w,
        )
        .unwrap();
        assert_eq!(got, router.probe(&q, &rows, 40), "query {seed}");
    }
}

/// True when every cell's rows in ascending row order are also in ascending
/// external id: then a list shared between the zone-map (row order) and
/// probe B (id order) is one and the same sequence.
fn zone_order_coincides(members: &CellMembers, ids: &[u64]) -> bool {
    (0..members.offsets.len() - 1).all(|c| {
        members
            .cell(c as u32)
            .windows(2)
            .all(|w| w[0] < w[1] && ids[w[0] as usize] < ids[w[1] as usize])
    })
}

/// `probe_range` replayed over a given per-cell row list (the production
/// algorithm: overlapping cells by cosine then id; a fully covered cell
/// taken wholesale up to the budget, a straddling one filtered row by row).
fn probe_range_over(
    cell_rows: &dyn Fn(u32) -> Vec<u64>,
    n_cells: usize,
    centroids: &[f32],
    dim: usize,
    q: &[f32],
    lo: u64,
    hi: u64,
    attr: &[u64],
    budget: usize,
) -> Vec<u64> {
    let mut cells: Vec<(f32, usize, bool)> = Vec::new();
    for c in 0..n_cells {
        let rows = cell_rows(c as u32);
        if rows.is_empty() {
            continue;
        }
        let (mn, mx) = rows.iter().fold((u64::MAX, u64::MIN), |(a, b), &r| {
            (a.min(attr[r as usize]), b.max(attr[r as usize]))
        });
        if mx < lo || mn > hi {
            continue;
        }
        cells.push((
            skeg_simd::cosine_f32(q, &centroids[c * dim..(c + 1) * dim]),
            c,
            mn >= lo && mx <= hi,
        ));
    }
    cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (_, c, covered) in cells {
        let rows = cell_rows(c as u32);
        let room = budget - out.len();
        if covered {
            if rows.len() >= room {
                out.extend_from_slice(&rows[..room]);
                break;
            }
            out.extend_from_slice(&rows);
        } else {
            for &r in &rows {
                if out.len() == budget {
                    break;
                }
                if (lo..=hi).contains(&attr[r as usize]) {
                    out.push(r);
                }
            }
        }
        if out.len() >= budget {
            break;
        }
    }
    out
}

#[test]
fn g1_range_search_shares_the_member_list_only_when_orders_coincide() {
    let dim = 8;
    for (name, monotonic) in [("ids in row order", true), ("ids not in row order", false)] {
        let n = 64usize;
        let vectors: Vec<f32> = (0..n).flat_map(|r| unit(dim, 900 + r as u64)).collect();
        let ids: Vec<u64> = (0..n as u64)
            .map(|r| if monotonic { r } else { 1000 - r })
            .collect();
        let index = VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let mut disk =
            DiskVamanaIndex::open_with_tier(tmp.path(), QuantKind::TurboQuant { bits: 2 }).unwrap();
        disk.build_ivf(2, 3).unwrap().expect_clean();
        let attr: Vec<u64> = (0..n as u64).collect(); // one value per row: a wide range covers every cell
        disk.ivf.as_mut().unwrap().set_zonemap(&attr);
        let router = disk.ivf.as_ref().unwrap();
        let members = CellMembers::build(
            router.n_cells(),
            |r| router.cell_of_row(u64::from(r)),
            &disk.base.ids,
        );
        assert_eq!(
            zone_order_coincides(&members, &disk.base.ids),
            monotonic,
            "{name}"
        );
        let q = unit(dim, 77);
        let budget = 20; // truncates the first cell (each holds ~32 rows)
        let prod = router.probe_range(&q, 0, n as u64, &attr, budget);
        // The zone-map's own list, rebuilt as production builds it: rows ascending per cell.
        let zone_rows = |c: u32| -> Vec<u64> {
            (0..n as u32)
                .filter(|&r| router.cell_of_row(u64::from(r)) == c)
                .map(u64::from)
                .collect()
        };
        let replay_zone = probe_range_over(
            &zone_rows,
            router.n_cells(),
            router.centroids(),
            dim,
            &q,
            0,
            n as u64,
            &attr,
            budget,
        );
        assert_eq!(
            replay_zone, prod,
            "{name}: the replay reproduces probe_range"
        );
        let id_rows =
            |c: u32| -> Vec<u64> { members.cell(c).iter().map(|&r| u64::from(r)).collect() };
        let shared = probe_range_over(
            &id_rows,
            router.n_cells(),
            router.centroids(),
            dim,
            &q,
            0,
            n as u64,
            &attr,
            budget,
        );
        assert!(
            shared.len() == budget && prod.len() == budget,
            "{name}: the budget must truncate a cell for this fixture to bite"
        );
        if monotonic {
            assert_eq!(shared, prod, "{name}: identical orders, sharing is safe");
        } else {
            assert_ne!(
                shared, prod,
                "{name}: sharing the id-ordered list would change probe_range's cut"
            );
            let (a, b): (AHashSet<u64>, AHashSet<u64>) = (
                shared.iter().copied().collect(),
                prod.iter().copied().collect(),
            );
            assert_ne!(a, b, "{name}: and not only the order - the set differs");
        }
    }
}

/// Recall: the production engine against exact f32 truth, at the
/// `k` (`SKEG_PHASE_K`), filtered per family (routed path, the
/// same candidates B produces by identity) and unfiltered (the walk at the
/// index's L). Mean recall@k, queries under 0,9, p10, worst.
#[test]
#[ignore = "needs SKEG_CORPUS/SKEG_QUERIES with a real corpus"]
fn campaign_recall() {
    let (k, rerank) = campaign_k();
    let Fixture {
        corpus,
        n,
        dim,
        queries,
        q_used,
        disk,
        _tmp,
    } = fixture();
    println!(
        "k={k} rerank={rerank} shortlist={} L={}\n",
        super::search::shortlist(),
        disk.l_search
    );
    let all: Vec<u64> = (0..n as u64).collect();
    let mut rec = Vec::new();
    let mut ns = 0u64;
    for qi in 0..q_used {
        let q = &queries[qi * dim..(qi + 1) * dim];
        let truth = exact_top_k(&corpus, dim, q, &all, k);
        let t0 = std::time::Instant::now();
        let (hits, _) = disk.search_with_l_stats(q, k, 0).expect("walk");
        ns += t0.elapsed().as_nanos() as u64;
        let got: Vec<u64> = hits.iter().map(|h| h.0).collect();
        rec.push(kept(&truth, &got) as f64 / k as f64);
    }
    let s = spread(rec);
    println!(
        "unfiltered      recall@{k} {:.4} under-0.9 {:<4} p10 {:.2} worst {:.2} | {:.0} us/query",
        s.mean,
        s.below_90,
        s.p10,
        s.worst,
        ns as f64 / q_used as f64 / 1e3
    );
    for filter in filters(&corpus, n, dim) {
        let (mut rec, mut routed, mut ns) = (Vec::new(), 0usize, 0u64);
        for qi in 0..q_used {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let matches = filter.matches(q);
            let truth = exact_top_k(&corpus, dim, q, matches, k);
            let t0 = std::time::Instant::now();
            let (hits, st) = disk
                .search_filtered_hybrid_stats(q, matches, k, rerank)
                .expect("search");
            ns += t0.elapsed().as_nanos() as u64;
            routed += usize::from(st.is_some_and(|s| s.plan == SearchPlan::IvfRoute));
            let got: Vec<u64> = hits.iter().map(|h| h.0).collect();
            rec.push(kept(&truth, &got) as f64 / k.min(matches.len()) as f64);
        }
        let s = spread(rec);
        println!(
            "{:<15} recall@{k} {:.4} under-0.9 {:<4} p10 {:.2} worst {:.2} | routed {routed}/{q_used} | {:.0} us/query",
            filter.name,
            s.mean,
            s.below_90,
            s.p10,
            s.worst,
            ns as f64 / q_used as f64 / 1e3
        );
    }
}

/// macOS libmalloc: hand back free pages the allocator is holding. The bench
/// binary links the system allocator (the server links jemalloc), so RSS
/// after a run mixes live bytes with pages libmalloc kept for reuse; this
/// separates the two.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod libmalloc {
    unsafe extern "C" {
        pub fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    }
}

#[allow(unsafe_code)]
fn release_free_pages() {
    #[cfg(target_os = "macos")]
    unsafe {
        libmalloc::malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

/// Bytes the re-rank row cache is holding right now: occupied slots times the
/// per-row cost the admission model charges, plus the table itself.
fn row_cache_state(disk: &DiskVamanaIndex) -> (usize, usize, usize) {
    let Some(cache) = &disk.base.row_cache else {
        return (0, 0, 0);
    };
    let g = cache.lock().expect("row cache");
    let slots = g.slots.len();
    let occupied = g.slots.iter().filter(|s| s.is_some()).count();
    (slots, occupied, occupied * (disk.dim * 4 + 40))
}

/// Where the RSS of a concurrent run goes (plan: anomalia openai3-large).
/// One variant, one cache budget, one thread count; RSS and cache state at
/// every phase: after load, after the allocator hands back free pages, after
/// quiet, and after the index (cache included) is dropped.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_PHASE_INDEX=.. SKEG_QUERIES=.. SKEG_PHASE_EXPORT=.. \
/// SKEG_CELL_VARIANT=b SKEG_BENCH_THREADS=24 SKEG_RERANK_CACHE_MB=8 \
///   cargo test -p skeg-vector --release --lib vamana::phase_cost::row_cache_rss -- --ignored --exact --nocapture
/// ```
#[test]
#[ignore = "needs SKEG_PHASE_EXPORT"]
#[allow(clippy::too_many_lines)]
fn row_cache_rss() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "prod".into());
    let threads = envu("SKEG_BENCH_THREADS", 24).max(1);
    let passes = envu("SKEG_BENCH_PASSES", 3);
    let budget = super::search::shortlist();
    let cache_mb = std::env::var("SKEG_RERANK_CACHE_MB").unwrap_or_else(|_| "8".into());
    let export =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    let manifest = std::fs::read_to_string(export.join("manifest.txt")).unwrap();
    let digest = manifest
        .lines()
        .find_map(|l| l.strip_prefix("index_digest "))
        .expect("digest");
    let (queries, _nq, dim, disk) = index_only(digest);
    let n = disk.live_count;
    let raw = read_u64s(&export.join("sets.bin"));
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let (mut p, count) = (1usize, raw[0] as usize);
    for _ in 0..count {
        let len = raw[p] as usize;
        sets.push(raw[p + 1..p + 1 + len].to_vec());
        p += 1 + len;
    }
    let raw = read_u64s(&export.join("items.bin"));
    let items: Vec<(usize, usize)> = raw[1..]
        .chunks_exact(3)
        .filter(|c| c[2] == 1)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let router = disk.ivf.as_ref().expect("a router");
    let members = (variant == "b").then(|| {
        CellMembers::build(
            router.n_cells(),
            |r| router.cell_of_row(u64::from(r)),
            &disk.base.ids,
        )
    });
    let mib = |b: u64| b as f64 / 1048576.0;
    release_free_pages();
    let mut base = u64::MAX;
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(25));
        base = base.min(skeg_platform::rss_bytes());
    }
    let (slots, _, _) = row_cache_state(&disk);
    println!(
        "variant={variant} threads={threads} cache={cache_mb} MiB dim={dim} rows={n} items={} | cache slots {slots} ({:.1} MiB reserved) | RSS baseline {:.1} MiB",
        items.len(),
        (slots * (dim * 4 + 40)) as f64 / 1048576.0,
        mib(base)
    );
    let reads = AtomicU64::new(0);
    let peak = AtomicU64::new(base);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        let monitor = sc.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                peak.fetch_max(skeg_platform::rss_bytes(), Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (disk, sets, queries, items, members, variant, reads) =
                    (&disk, &sets, &queries, &items, &members, &variant, &reads);
                sc.spawn(move || {
                    for _ in 0..passes {
                        for &(si, qi) in items.iter().skip(t).step_by(threads) {
                            let q = &queries[qi * dim..(qi + 1) * dim];
                            let s = &sets[si];
                            let qn = normalise(q);
                            let short: Vec<u64> = if variant == "prod" {
                                let rows: Vec<u64> = s
                                    .iter()
                                    .filter_map(|id| {
                                        disk.base.id_to_main_row.get(id).map(|&r| u64::from(r))
                                    })
                                    .collect();
                                disk.ivf.as_ref().unwrap().probe(&qn, &rows, budget)
                            } else {
                                let mut w = CellWork::default();
                                probe_b(
                                    s,
                                    &qn,
                                    disk.ivf.as_ref().unwrap().centroids(),
                                    dim,
                                    members.as_ref().unwrap(),
                                    n,
                                    &disk.base.id_to_main_row,
                                    budget,
                                    &mut w,
                                )
                                .expect("in base")
                            };
                            #[allow(clippy::cast_possible_truncation)]
                            let mut sorted: Vec<super::VecId> =
                                short.iter().map(|&r| r as super::VecId).collect();
                            sorted.sort_unstable();
                            let hits = disk
                                .score_base_rows_quantized(q, &sorted, K, RERANK)
                                .expect("score")
                                .0;
                            reads.fetch_add(RERANK as u64, Ordering::Relaxed);
                            std::hint::black_box(hits);
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        monitor.join().unwrap();
    });
    let wall = t0.elapsed().as_secs_f64();
    let after_load = skeg_platform::rss_bytes();
    let (_, occ, live) = row_cache_state(&disk);
    release_free_pages();
    std::thread::sleep(std::time::Duration::from_millis(500));
    let after_relief = skeg_platform::rss_bytes();
    std::thread::sleep(std::time::Duration::from_secs(10));
    release_free_pages();
    let after_quiet = skeg_platform::rss_bytes();
    drop(disk);
    release_free_pages();
    std::thread::sleep(std::time::Duration::from_millis(500));
    let after_drop = skeg_platform::rss_bytes();
    println!(
        "  f32 reads {} in {:.1}s | cache occupied {occ}/{slots} = {:.1} MiB live\n  RSS  peak {:.1}  after load {:.1} (+{:.1})  after pressure relief {:.1} (+{:.1})  after 10s quiet {:.1} (+{:.1})  after dropping the index {:.1} (+{:.1})  [MiB, delta vs baseline]",
        reads.load(Ordering::Relaxed),
        wall,
        live as f64 / 1048576.0,
        mib(peak.load(Ordering::Relaxed)),
        mib(after_load),
        mib(after_load.saturating_sub(base)),
        mib(after_relief),
        mib(after_relief.saturating_sub(base)),
        mib(after_quiet),
        mib(after_quiet.saturating_sub(base)),
        mib(after_drop),
        mib(after_drop.saturating_sub(base)),
    );
}

// ------------------------------------------------- arrival-rate bench
// Bench only.

/// Absolute instants for `n` Poisson arrivals at `rate` per second from
/// `t0`, seeded so two runs of the same (rate, repetition) get the same
/// stream: prod and B must face one flow, not two samples of one law.
fn schedule(t0: std::time::Instant, n: usize, rate: f64, seed: u64) -> Vec<std::time::Instant> {
    // xorshift needs a non-zero state. The seed goes through a splitmix64
    // finaliser first, so forcing a bit cannot fold two seeds into one.
    let mut s = {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) | 1
    };
    let mut next = || -> f64 {
        // xorshift64*, then the exponential inverse transform.
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
        -(1.0 - u).max(f64::MIN_POSITIVE).ln() / rate
    };
    let mut out = Vec::with_capacity(n);
    let mut t = 0.0f64;
    for _ in 0..n {
        t += next();
        out.push(t0 + std::time::Duration::from_secs_f64(t));
    }
    out
}

/// Burst arrivals: `k` requests released together every `k/rate`
/// seconds, so the mean rate is `rate` and the irregularity is declared
/// instead of suffered. `k = 1` is the single-arrival case. The generator
/// only has to hit a burst start, which is milliseconds apart, not the
/// microseconds a uniform stream would need.
fn burst_schedule(
    t0: std::time::Instant,
    rate: f64,
    k: usize,
    span: std::time::Duration,
) -> Vec<(std::time::Instant, usize)> {
    let gap = k as f64 / rate;
    let n = (span.as_secs_f64() / gap).ceil() as usize + 2;
    (0..n)
        .map(|i| (t0 + std::time::Duration::from_secs_f64(i as f64 * gap), k))
        .collect()
}

#[test]
fn the_fingerprint_separates_different_burst_sequences() {
    let a = [(16usize, 100u64), (16, 120), (16, 90)];
    let b = [(16usize, 999u64), (16, 1), (16, 42)];
    let c = [(16usize, 100u64), (8, 120), (16, 90)];
    let d = [(16usize, 100u64), (16, 120)];
    assert_eq!(
        burst_fingerprint(&a),
        burst_fingerprint(&b),
        "durations must not enter: they are not reproducible"
    );
    assert_ne!(
        burst_fingerprint(&a),
        burst_fingerprint(&c),
        "a different size must change it"
    );
    assert_ne!(
        burst_fingerprint(&a),
        burst_fingerprint(&d),
        "a missing burst must change it"
    );
    assert_ne!(
        burst_fingerprint(&[(1usize, 0u64)]),
        burst_fingerprint(&[(2usize, 0u64)])
    );
}

#[test]
fn burst_schedule_keeps_the_mean_rate_and_spaces_the_bursts() {
    let t0 = std::time::Instant::now();
    for (rate, k) in [(3000.0, 1usize), (3000.0, 8), (3000.0, 32), (900.0, 32)] {
        let s = burst_schedule(t0, rate, k, std::time::Duration::from_secs(10));
        let gap = s[1].0.duration_since(s[0].0).as_secs_f64();
        assert!(
            (gap - k as f64 / rate).abs() < 1e-9,
            "rate {rate} k {k}: gap {gap}"
        );
        // Requests in the first 10 s divided by 10 s is the asked rate.
        let inside: usize = s
            .iter()
            .take_while(|(t, _)| t.duration_since(t0) < std::time::Duration::from_secs(10))
            .map(|(_, n)| n)
            .sum();
        let got = inside as f64 / 10.0;
        assert!(
            (got - rate).abs() / rate < 0.01,
            "rate {rate} k {k}: {got}/s"
        );
        assert!(s.iter().all(|(_, n)| *n == k));
    }
    // The point of the model: bigger bursts, wider gaps, same volume.
    let a = burst_schedule(t0, 3000.0, 8, std::time::Duration::from_secs(1));
    let b = burst_schedule(t0, 3000.0, 32, std::time::Duration::from_secs(1));
    assert!(b[1].0.duration_since(b[0].0) > a[1].0.duration_since(a[0].0));
}

/// Digest of a schedule, so a run can say which flow it received.
fn schedule_digest(t0: std::time::Instant, s: &[std::time::Instant]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for i in s {
        for b in i.duration_since(t0).as_nanos().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// What happened to every offered request. The counts must add up to the
/// offered total: a variant that wins by dropping work has to show it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Outcome {
    offered: u64,
    completed: u64,
    rejected: u64,
    expired: u64,
    residual: u64,
}

impl Outcome {
    fn balanced(&self) -> bool {
        self.offered == self.completed + self.rejected + self.expired + self.residual
    }
}

/// One request as the queue carries it: when it was due, when it was
/// enqueued. The worker adds "taken" and "done".
#[derive(Clone, Copy)]
struct Ticket {
    due: std::time::Instant,
    enqueued: std::time::Instant,
    item: usize,
}

/// A bounded queue with the plan's policy: full at enqueue means rejected;
/// older than `max_age` when taken means expired. Nothing is silently lost.
struct Bounded {
    q: std::sync::Mutex<std::collections::VecDeque<Ticket>>,
    /// Idle workers park here instead of spinning: eight threads spinning on
    /// an empty queue burn eight cores and starve the generator, which is
    /// what the first pilots measured as "generator lag".
    ready: std::sync::Condvar,
    cap: usize,
    closed: std::sync::atomic::AtomicBool,
}

impl Bounded {
    fn new(cap: usize) -> Self {
        Self {
            q: std::sync::Mutex::new(std::collections::VecDeque::with_capacity(cap)),
            ready: std::sync::Condvar::new(),
            cap,
            closed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// `true` when it went in, `false` when the queue was full (rejected).
    fn offer(&self, t: Ticket) -> bool {
        let mut g = self.q.lock().expect("queue");
        if g.len() >= self.cap {
            return false;
        }
        g.push_back(t);
        drop(g);
        self.ready.notify_one();
        true
    }

    /// The next ticket, or `None` once closed and drained.
    fn take(&self) -> Option<Ticket> {
        let mut g = self.q.lock().expect("queue");
        loop {
            if let Some(t) = g.pop_front() {
                return Some(t);
            }
            if self.closed.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            // A timeout, not a plain wait: `close` can land between the check
            // above and the wait, and a worker must not sleep through it.
            g = self
                .ready
                .wait_timeout(g, std::time::Duration::from_millis(1))
                .expect("queue")
                .0;
        }
    }

    fn close(&self) {
        self.closed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.ready.notify_all();
    }

    fn len(&self) -> usize {
        self.q.lock().expect("queue").len()
    }
}

#[test]
fn schedule_is_reproducible_and_paced() {
    let t0 = std::time::Instant::now();
    let a = schedule(t0, 10_000, 500.0, 7);
    let b = schedule(t0, 10_000, 500.0, 7);
    assert_eq!(
        schedule_digest(t0, &a),
        schedule_digest(t0, &b),
        "same seed, same flow"
    );
    assert_ne!(
        schedule_digest(t0, &a),
        schedule_digest(t0, &schedule(t0, 10_000, 500.0, 8))
    );
    // Seeds that differ only in the lowest bit are distinct streams: the
    // arrival benches build seeds as `rate << 8 | repetition`.
    let rep = |r: u64| schedule_digest(t0, &schedule(t0, 1_000, 3000.0, 3000 << 8 | r));
    assert_ne!(rep(0), rep(1), "repetitions 0 and 1 got the same stream");
    assert_ne!(rep(2), rep(3), "repetitions 2 and 3 got the same stream");
    assert!(
        a.windows(2).all(|w| w[1] >= w[0]),
        "instants are non-decreasing"
    );
    // Mean rate within 5 % of the asked one, and no drift: the last instant
    // is ~n/rate, not the accumulation of a relative sleep.
    let span = a[9_999].duration_since(t0).as_secs_f64();
    assert!(
        (span - 20.0).abs() < 1.0,
        "10k arrivals at 500/s should span ~20 s, got {span:.2}"
    );
}

#[test]
fn bounded_queue_rejects_when_full_and_keeps_the_count_whole() {
    let now = std::time::Instant::now();
    let t = |i| Ticket {
        due: now,
        enqueued: now,
        item: i,
    };
    let q = Bounded::new(2);
    let mut o = Outcome::default();
    for i in 0..5 {
        o.offered += 1;
        if q.offer(t(i)) {
        } else {
            o.rejected += 1;
        }
    }
    assert_eq!((q.len(), o.rejected), (2, 3));
    assert_eq!(
        q.take().map(|x| x.item),
        Some(0),
        "FIFO: the first offered is the first taken"
    );
    o.completed += 1;
    q.close();
    o.residual = q.len() as u64;
    assert_eq!(o.residual, 1);
    assert!(o.balanced(), "{o:?}");
    // Drained and closed: no spin forever.
    assert!(q.take().is_some() && q.take().is_none());
}

#[test]
fn a_ticket_older_than_the_deadline_expires_instead_of_running() {
    let max_age = std::time::Duration::from_millis(50);
    let old = Ticket {
        due: std::time::Instant::now() - std::time::Duration::from_millis(200),
        enqueued: std::time::Instant::now(),
        item: 0,
    };
    let fresh = Ticket {
        due: std::time::Instant::now(),
        enqueued: std::time::Instant::now(),
        item: 1,
    };
    let expired = |t: &Ticket| t.due.elapsed() > max_age;
    assert!(expired(&old) && !expired(&fresh));
}

/// The gate's latency is measured from the DUE instant, so a slow consumer
/// shows up as latency even when service time is flat.
#[test]
fn latency_counts_the_wait_not_only_the_service() {
    let t0 = std::time::Instant::now();
    let due = schedule(t0, 3, 1000.0, 5);
    let service = std::time::Duration::from_millis(5);
    // The consumer starts 100 ms late and runs one request at a time.
    let mut cursor = t0 + std::time::Duration::from_millis(100);
    let (mut lat, mut svc) = (Vec::new(), Vec::new());
    for d in &due {
        let taken = cursor.max(*d);
        let done = taken + service;
        lat.push(done.duration_since(*d));
        svc.push(done.duration_since(taken));
        cursor = done;
    }
    assert!(svc.iter().all(|s| *s == service), "service is flat");
    assert!(
        lat[0] >= std::time::Duration::from_millis(100),
        "latency carries the wait: {:?}",
        lat[0]
    );
    assert!(
        lat[2] > lat[0],
        "the queue grows, so does latency from the due instant"
    );
}

/// One cell of the open-loop bench: `rate` requests per second offered for
/// `warm + window`, statistics on the window only. `serve` is what a worker
/// runs; the generator never waits on it, a full queue rejects, and a ticket
/// older than `max_age` expires without running.
struct Cell {
    out: Outcome,
    lat: Vec<u64>,
    wait: Vec<u64>,
    svc: Vec<u64>,
    lag: Vec<u64>,
    /// Inter-arrival gaps as actually enqueued, sorted (ns), and how many
    /// fell under 50 us of each other: the burst count.
    gaps: Vec<u64>,
    bursts: u64,
    /// Each burst as it actually went in: (size, duration ns), in order.
    shapes: Vec<(usize, u64)>,
    rss_start: u64,
    rss_peak: u64,
    cpu_s: f64,
    digest: u64,
    wall: f64,
}
#[allow(clippy::too_many_arguments)]
fn run_cell(
    rate: f64,
    burst: usize,
    seed: u64,
    workers: usize,
    cap: usize,
    warm: std::time::Duration,
    window: std::time::Duration,
    max_age: std::time::Duration,
    serve: &(dyn Fn(usize) + Sync),
) -> Cell {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    let t0 = Instant::now() + Duration::from_millis(200);
    // `burst == 1` is the Poisson stream of the exploratory runs; a larger
    // burst is the declared-irregularity model: the generator
    // only has to hit a burst start, milliseconds apart.
    let bursts: Vec<(Instant, usize)> = if burst <= 1 {
        schedule(
            t0,
            ((warm + window).as_secs_f64() * rate).ceil() as usize + 16,
            rate,
            seed,
        )
        .into_iter()
        .map(|t| (t, 1))
        .collect()
    } else {
        burst_schedule(t0, rate, burst, warm + window)
    };
    let digest = schedule_digest(t0, &bursts.iter().map(|(t, _)| *t).collect::<Vec<_>>());
    let measure_from = t0 + warm;
    let measure_to = measure_from + window;
    let q = Bounded::new(cap);
    let (offered, rejected, expired, completed) = (
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    );
    let stop = AtomicBool::new(false);
    let rss_peak = AtomicU64::new(0);
    let rss_start = skeg_platform::rss_bytes();
    let cpu0 = skeg_platform::cpu_seconds();
    let per: Vec<std::sync::Mutex<(Vec<u64>, Vec<u64>, Vec<u64>)>> = (0..workers)
        .map(|_| std::sync::Mutex::new((Vec::new(), Vec::new(), Vec::new())))
        .collect();
    let lag = std::sync::Mutex::new(Vec::<u64>::new());
    let shape = std::sync::Mutex::new(Vec::<(usize, u64)>::new());
    let arrivals = std::sync::Mutex::new((Vec::<u64>::new(), 0u64));
    std::thread::scope(|sc| {
        let mon = sc.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                rss_peak.fetch_max(skeg_platform::rss_bytes(), Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        for w in 0..workers {
            let (q, per) = (&q, &per);
            let (expired, completed) = (&expired, &completed);
            sc.spawn(move || {
                while let Some(t) = q.take() {
                    let taken = Instant::now();
                    let inside = t.due >= measure_from && t.due < measure_to;
                    if taken.duration_since(t.due) > max_age {
                        if inside {
                            expired.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                    serve(t.item);
                    let done = Instant::now();
                    if inside {
                        completed.fetch_add(1, Ordering::Relaxed);
                        let mut g = per[w].lock().expect("per-worker");
                        g.0.push(done.duration_since(t.due).as_nanos() as u64);
                        g.1.push(taken.duration_since(t.enqueued).as_nanos() as u64);
                        g.2.push(done.duration_since(taken).as_nanos() as u64);
                    }
                }
            });
        }
        // Generator: never waits on a completion.
        let mut lags = Vec::new();
        let mut enqueued_at: Vec<Instant> = Vec::new();
        // Realized shape of each burst inside the window, in order: two
        // variants must receive the same SEQUENCE, not merely percentiles
        // that agree.
        let mut shapes: Vec<(usize, u64)> = Vec::new();
        let slack = Duration::from_micros(1200);
        let mut i = 0usize;
        for (d, size) in &bursts {
            let (d, size) = (*d, *size);
            // Sleep only down to `slack` before the instant, then spin: a
            // plain sleep to the instant costs one timer granularity (0,4-2,4
            // ms measured), which is the size of the latency being measured.
            let now = Instant::now();
            if d > now + slack {
                std::thread::sleep(d - now - slack);
            }
            while Instant::now() < d {
                std::hint::spin_loop();
            }
            let start = Instant::now();
            let inside = d >= measure_from && d < measure_to;
            if inside {
                lags.push(start.duration_since(d).as_nanos() as u64);
            }
            // The whole burst goes in at once, every request carrying the
            // burst's due instant: the queue it forms is part of the latency.
            //
            // Carrying each request's own enqueue instant instead would
            // subtract from the measured latency exactly the generator lag
            // plus the time the burst took to go in - the two quantities the
            // run reports separately, and which the plan says must not be
            // subtracted after the fact. No fixture separates the two
            // versions (they differ by microseconds on an idle machine), so
            // the guard here is the reported lag, not a test.
            for _ in 0..size {
                let enq = Instant::now();
                if inside {
                    offered.fetch_add(1, Ordering::Relaxed);
                    enqueued_at.push(enq);
                }
                if !q.offer(Ticket {
                    due: d,
                    enqueued: enq,
                    item: i,
                }) && inside
                {
                    rejected.fetch_add(1, Ordering::Relaxed);
                }
                i += 1;
            }
            if inside {
                shapes.push((size, Instant::now().duration_since(start).as_nanos() as u64));
            }
            if d >= measure_to {
                break;
            }
        }
        *lag.lock().expect("lag") = lags;
        *shape.lock().expect("shape") = shapes;
        // Regularity of what actually reached the queue: a schedule kept on
        // paper can still arrive in bursts, and a burst meets prod and B
        // with differently drained queues.
        let mut gaps: Vec<u64> = enqueued_at
            .windows(2)
            .map(|w| w[1].duration_since(w[0]).as_nanos() as u64)
            .collect();
        let bursts_under_50us = gaps.iter().filter(|g| **g < 50_000).count() as u64;
        gaps.sort_unstable();
        *arrivals.lock().expect("arrivals") = (gaps, bursts_under_50us);
        q.close();
        stop.store(true, Ordering::Relaxed);
        mon.join().unwrap();
    });
    let (mut lat, mut wait, mut svc) = (Vec::new(), Vec::new(), Vec::new());
    for m in &per {
        let g = m.lock().expect("per-worker");
        lat.extend(&g.0);
        wait.extend(&g.1);
        svc.extend(&g.2);
    }
    for v in [&mut lat, &mut wait, &mut svc] {
        v.sort_unstable();
    }
    let mut lag = lag.lock().expect("lag").clone();
    lag.sort_unstable();
    let (gaps, bursts) = arrivals.lock().expect("arrivals").clone();
    let shapes = shape.lock().expect("shape").clone();
    Cell {
        out: Outcome {
            offered: offered.load(Ordering::Relaxed),
            completed: completed.load(Ordering::Relaxed),
            rejected: rejected.load(Ordering::Relaxed),
            expired: expired.load(Ordering::Relaxed),
            residual: 0,
        },
        lat,
        wait,
        svc,
        lag,
        gaps,
        bursts,
        shapes,
        rss_start,
        rss_peak: rss_peak.load(Ordering::Relaxed),
        cpu_s: skeg_platform::cpu_seconds() - cpu0,
        digest,
        wall: window.as_secs_f64(),
    }
}

fn pct_ms(v: &[u64], p: f64) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v[((v.len() - 1) as f64 * p).round() as usize] as f64 / 1e6
    }
}

/// The bench's own wiring on a synthetic `serve`: a slow consumer behind a
/// short queue must reject, must not slow the generator down, and must show
/// the wait in the latency but not in the service.
#[test]
fn the_cell_rejects_without_throttling_the_generator() {
    // What each call really took: a 5 ms sleep on a loaded machine sleeps far
    // longer, and the service is judged against the work done, not the 5 ms
    // asked for.
    let work = std::sync::Mutex::new(Vec::<u64>::new());
    let serve = |_: usize| {
        let at = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(5));
        work.lock().unwrap().push(at.elapsed().as_nanos() as u64);
    };
    let c = run_cell(
        400.0,
        1,
        3,
        1,
        2,
        std::time::Duration::ZERO,
        std::time::Duration::from_millis(600),
        std::time::Duration::from_secs(10),
        &serve,
    );
    assert!(c.out.balanced(), "{:?}", c.out);
    assert!(
        c.out.offered >= 200,
        "the generator was throttled: {:?}",
        c.out
    );
    assert!(
        c.out.rejected > 0,
        "a queue of 2 against a slow consumer must reject: {:?}",
        c.out
    );
    // Gross blocking only: a generator that waited on the full queue falls
    // further behind with every arrival, so its median lag is tens to
    // hundreds of ms (240 requests x 5 ms of service). The median, not a
    // tail: one preemption of the generator thread on a loaded machine moves
    // the p99 past 50 ms and leaves the median under 2 ms. The per-cell
    // validity rule in the bench still judges the p99, against 5 % of the
    // inter-arrival.
    assert!(
        pct_ms(&c.lag, 0.5) < 50.0,
        "generator median lag {:.2} ms (p99 {:.2} ms)",
        pct_ms(&c.lag, 0.5),
        pct_ms(&c.lag, 0.99)
    );
    // The service is the work and not the wait: its median is the work's,
    // give or take the measuring, while every queued request waited a
    // whole service or more on top.
    let mut work = work.into_inner().unwrap();
    work.sort_unstable();
    let (service, done) = (pct_ms(&c.svc, 0.5), pct_ms(&work, 0.5));
    assert!(
        service >= done && service < done + 2.0,
        "service {service:.2} ms against {done:.2} ms of work per call"
    );
    assert!(
        pct_ms(&c.lat, 0.99) > pct_ms(&c.svc, 0.99),
        "latency must exceed service: {:.2} vs {:.2}",
        pct_ms(&c.lat, 0.99),
        pct_ms(&c.svc, 0.99)
    );
}

/// A burst lands as one block carrying one due instant, and two runs of the
/// same schedule receive the same sequence - the fingerprint says so, which
/// is the check that replaces "same schedule, therefore same load".
#[test]
fn a_burst_lands_whole_and_two_runs_receive_the_same_sequence() {
    let serve = |_: usize| std::thread::sleep(std::time::Duration::from_micros(200));
    let cell = || {
        run_cell(
            2000.0,
            16,
            9,
            4,
            256,
            std::time::Duration::ZERO,
            std::time::Duration::from_millis(500),
            std::time::Duration::from_secs(10),
            &serve,
        )
    };
    let a = cell();
    let b = cell();
    assert!(
        a.out.balanced() && b.out.balanced(),
        "{:?} {:?}",
        a.out,
        b.out
    );
    assert!(!a.shapes.is_empty(), "no burst inside the window");
    assert!(
        a.shapes.iter().all(|(s, _)| *s == 16),
        "every burst must go in whole: {:?}",
        &a.shapes[..3.min(a.shapes.len())]
    );
    assert_eq!(
        a.shapes.len(),
        b.shapes.len(),
        "same schedule, same number of bursts"
    );
    assert_eq!(
        burst_fingerprint(&a.shapes),
        burst_fingerprint(&b.shapes),
        "the two runs got different burst sizes"
    );
    // Durations are not reproducible - they are how fast the queue took the
    // burst - so they are compared, not asserted equal. Median within 3x.
    let med = |s: &[(usize, u64)]| {
        let mut d: Vec<u64> = s.iter().map(|(_, t)| *t).collect();
        d.sort_unstable();
        d[d.len() / 2] as f64
    };
    let (ma, mb) = (med(&a.shapes), med(&b.shapes));
    assert!(
        ma.max(mb) / ma.min(mb) < 3.0,
        "burst durations too far apart: {ma:.0} vs {mb:.0} ns"
    );
    // 2000/s in bursts of 16 means a burst every 8 ms, so the gaps between
    // arrivals are bimodal: inside a burst (tiny) and between bursts (~8 ms).
    let inside_burst = a.gaps.iter().filter(|g| **g < 100_000).count();
    assert!(
        inside_burst > a.gaps.len() / 2,
        "most arrivals are inside a burst: {inside_burst}/{}",
        a.gaps.len()
    );
}

/// A deadline of zero expires every ticket, and an expired one is not served.
#[test]
fn expired_tickets_are_counted_and_never_served() {
    let ran = std::sync::atomic::AtomicU64::new(0);
    let serve = |_: usize| {
        ran.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };
    let c = run_cell(
        400.0,
        1,
        4,
        2,
        64,
        std::time::Duration::ZERO,
        std::time::Duration::from_millis(400),
        std::time::Duration::ZERO,
        &serve,
    );
    assert!(c.out.balanced(), "{:?}", c.out);
    assert_eq!(
        c.out.completed, 0,
        "nothing may complete with a zero deadline: {:?}",
        c.out
    );
    assert!(c.out.expired > 0, "{:?}", c.out);
    assert_eq!(
        ran.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "an expired ticket must not run"
    );
}

/// Open-loop bench: one variant, one process, the rates
/// inside. The generator follows a precomputed schedule and never waits for
/// a completion; `W` workers drain a bounded queue; latency is measured
/// from the DUE instant.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_PHASE_INDEX=.. SKEG_QUERIES=.. SKEG_PHASE_EXPORT=.. \
/// SKEG_CELL_VARIANT=b SKEG_ARRIVAL_RATES=800,1600,2300,2700,3200 SKEG_ARRIVAL_REP=0 \
/// SKEG_BENCH_WORKERS=8 SKEG_RERANK_CACHE_MB=8 \
///   cargo test -p skeg-vector --release --lib --features bench-jemalloc \
///     vamana::phase_cost::arrival_rate -- --ignored --exact --nocapture
/// ```
///
/// `SKEG_ARRIVAL_PILOT=1` runs the pilot instead: the rate is doubled until
/// completed throughput stops following the offered one, then bisected.
#[test]
#[ignore = "needs SKEG_PHASE_EXPORT"]
#[allow(clippy::too_many_lines)]
fn arrival_rate() {
    use std::time::Duration;

    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "prod".into());
    let workers = envu("SKEG_BENCH_WORKERS", 8).max(1);
    let rep = envu("SKEG_ARRIVAL_REP", 0);
    let warm = Duration::from_secs(envu("SKEG_ARRIVAL_WARMUP_S", 10) as u64);
    let window = Duration::from_secs(envu("SKEG_ARRIVAL_WINDOW_S", 30) as u64);
    let max_age = Duration::from_millis(envu("SKEG_ARRIVAL_DEADLINE_MS", 1000) as u64);
    let cap = workers * envu("SKEG_ARRIVAL_QUEUE_MULT", 4);
    // Requests released together per burst; 1 = the Poisson stream.
    let burst = envu("SKEG_ARRIVAL_BURST", 1).max(1);
    let pilot = std::env::var("SKEG_ARRIVAL_PILOT").is_ok_and(|v| v == "1");
    let budget = super::search::shortlist();
    let export =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    let manifest = std::fs::read_to_string(export.join("manifest.txt")).unwrap();
    let digest = manifest
        .lines()
        .find_map(|l| l.strip_prefix("index_digest "))
        .expect("digest");
    let (queries, _nq, dim, disk) = index_only(digest);
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    let n = disk.live_count;
    let raw = read_u64s(&export.join("sets.bin"));
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let (mut p, count) = (1usize, raw[0] as usize);
    for _ in 0..count {
        let len = raw[p] as usize;
        sets.push(raw[p + 1..p + 1 + len].to_vec());
        p += 1 + len;
    }
    let raw = read_u64s(&export.join("items.bin"));
    let items: Vec<(usize, usize)> = raw[1..]
        .chunks_exact(3)
        .filter(|c| c[2] == 1)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let router = disk.ivf.as_ref().expect("a router");
    let members = (variant == "b").then(|| {
        CellMembers::build(
            router.n_cells(),
            |r| router.cell_of_row(u64::from(r)),
            &disk.base.ids,
        )
    });
    let serve = |ticket: usize| {
        let (si, qi) = items[ticket % items.len()];
        let q = &queries[qi * dim..(qi + 1) * dim];
        let qn = normalise(q);
        let short: Vec<u64> = if variant == "prod" {
            let rows: Vec<u64> = sets[si]
                .iter()
                .filter_map(|id| disk.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
                .collect();
            router.probe(&qn, &rows, budget)
        } else {
            let mut w = CellWork::default();
            probe_b(
                &sets[si],
                &qn,
                router.centroids(),
                dim,
                members.as_ref().unwrap(),
                n,
                &disk.base.id_to_main_row,
                budget,
                &mut w,
            )
            .expect("in base")
        };
        #[allow(clippy::cast_possible_truncation)]
        let mut sorted: Vec<super::VecId> = short.iter().map(|&r| r as super::VecId).collect();
        sorted.sort_unstable();
        std::hint::black_box(
            disk.score_base_rows_quantized(q, &sorted, K, RERANK)
                .expect("score")
                .0,
        );
    };

    let pct = pct_ms;
    let mib = |b: u64| b as f64 / 1048576.0;
    println!("{}", crate::allocator_identity());
    println!(
        "variant={variant} workers={workers} queue={cap} burst={burst} deadline={}ms warmup={}s window={}s rep={rep} budget={budget} dim={dim} items={} cache={} MiB\n",
        max_age.as_millis(),
        warm.as_secs(),
        window.as_secs(),
        items.len(),
        std::env::var("SKEG_RERANK_CACHE_MB").unwrap_or_else(|_| "8 (default)".into())
    );
    if pilot {
        // Double until the completed rate falls behind the offered one by
        // more than 5 %, then bisect once: the saturation point, reported
        // alone (it is not the gate).
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        let mut rate = 500.0;
        for _ in 0..8 {
            let c = run_cell(rate, burst, 1, workers, cap, warm, window, max_age, &serve);
            let done = c.out.completed as f64 / c.wall;
            println!(
                "  pilot rate {rate:>7.0}/s offered {:>7.0}/s completed {done:>7.0}/s rejected {} expired {} p99 {:.1} ms",
                c.out.offered as f64 / c.wall,
                c.out.rejected,
                c.out.expired,
                pct(&c.lat, 0.99)
            );
            if done < rate * 0.95 {
                hi = rate;
                break;
            }
            lo = rate;
            rate *= 2.0;
        }
        if hi > 0.0 {
            let mid = (lo + hi) / 2.0;
            let c = run_cell(mid, burst, 1, workers, cap, warm, window, max_age, &serve);
            let done = c.out.completed as f64 / c.wall;
            println!(
                "  pilot rate {mid:>7.0}/s completed {done:>7.0}/s → saturation between {:.0} and {:.0}/s",
                if done < mid * 0.95 { lo } else { mid },
                if done < mid * 0.95 { mid } else { hi }
            );
        }
        return;
    }
    let rates: Vec<f64> = std::env::var("SKEG_ARRIVAL_RATES")
        .expect("SKEG_ARRIVAL_RATES")
        .split(',')
        .map(|s| s.trim().parse().expect("rate"))
        .collect();
    // Rotated per repetition so a cell never sits in the same allocator state twice.
    let mut order: Vec<usize> = (0..rates.len()).collect();
    order.rotate_left(rep % rates.len().max(1));
    for (nth, idx) in order.into_iter().enumerate() {
        // Quiet between cells so the allocator's decay returns what the
        // previous rate left behind; the RSS at cell start says whether it did.
        if nth > 0 {
            std::thread::sleep(Duration::from_secs(envu("SKEG_ARRIVAL_QUIET_S", 10) as u64));
        }
        let rate = rates[idx];
        let c = run_cell(
            rate,
            burst,
            (rate as u64) << 8 | rep as u64,
            workers,
            cap,
            warm,
            window,
            max_age,
            &serve,
        );
        let ok_lag = lag_within_rule(pct(&c.lag, 0.99), rate, burst);
        println!(
            "  rate {rate:>7.0}/s digest {:016x} | offered {:>7.0}/s completed {:>7.0}/s rejected {:>5} expired {:>5} balanced {} | latency p50 {:>7.3} p95 {:>7.3} p99 {:>8.3} max {:>8.3} | wait p99 {:>7.3} service p50 {:>6.3} p99 {:>7.3} | gen lag p50 {:>6.4} p99 {:>6.4} max {:>6.3} ms {} | arrivals gap p1 {:>6.4} p50 {:>6.4} p99 {:>6.4} ms close {:>5} | bursts {:>5} size {}-{} span p50 {:>6.4} p99 {:>6.4} ms fp {:016x} | RSS start {:>6.1} peak {:>6.1} MiB | CPU {:.2} ms/req",
            c.digest,
            c.out.offered as f64 / c.wall,
            c.out.completed as f64 / c.wall,
            c.out.rejected,
            c.out.expired,
            if c.out.offered == c.out.completed + c.out.rejected + c.out.expired {
                "yes"
            } else {
                "NO"
            },
            pct(&c.lat, 0.5),
            pct(&c.lat, 0.95),
            pct(&c.lat, 0.99),
            pct(&c.lat, 1.0),
            pct(&c.wait, 0.99),
            pct(&c.svc, 0.5),
            pct(&c.svc, 0.99),
            pct(&c.lag, 0.5),
            pct(&c.lag, 0.99),
            pct(&c.lag, 1.0),
            if ok_lag { "ok" } else { "CELL INVALID" },
            pct(&c.gaps, 0.01),
            pct(&c.gaps, 0.5),
            pct(&c.gaps, 0.99),
            c.bursts,
            c.shapes.len(),
            c.shapes.iter().map(|(s, _)| *s).min().unwrap_or(0),
            c.shapes.iter().map(|(s, _)| *s).max().unwrap_or(0),
            {
                let mut d: Vec<u64> = c.shapes.iter().map(|(_, t)| *t).collect();
                d.sort_unstable();
                pct(&d, 0.5)
            },
            {
                let mut d: Vec<u64> = c.shapes.iter().map(|(_, t)| *t).collect();
                d.sort_unstable();
                pct(&d, 0.99)
            },
            burst_fingerprint(&c.shapes),
            mib(c.rss_start),
            mib(c.rss_peak),
            c.cpu_s * 1e3 / c.out.completed.max(1) as f64,
        );
    }
}

fn normalise(q: &[f32]) -> Vec<f32> {
    let nrm = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    q.iter().map(|x| x / nrm).collect()
}

#[test]
fn cover_rows_stops_at_the_last_truth_cell() {
    let by_cell: ahash::AHashMap<u32, Vec<u64>> =
        [(7, vec![0; 5]), (3, vec![0; 2]), (9, vec![0; 11])]
            .into_iter()
            .collect();
    let order = [7u32, 3, 9];
    let truth = |cs: &[u32]| cs.iter().copied().collect::<ahash::AHashSet<u32>>();
    assert_eq!(cover_rows(&order, &by_cell, &truth(&[])), 0);
    assert_eq!(cover_rows(&order, &by_cell, &truth(&[7])), 5);
    assert_eq!(cover_rows(&order, &by_cell, &truth(&[3])), 7);
    assert_eq!(cover_rows(&order, &by_cell, &truth(&[9, 7])), 18);
    // The oracle is a lower bound: no order needs fewer than the truth cells.
    assert_eq!(cover_rows(&[3, 9, 7], &by_cell, &truth(&[3])), 2);
}

/// The validity rule: the generator must hit
/// the burst START, so the p99 of its lag is measured against 5 % of the
/// inter-burst gap (`burst / rate`), not of the inter-arrival. With bursts
/// of one it reduces to the original rule.
fn lag_within_rule(lag_p99_ms: f64, rate: f64, burst: usize) -> bool {
    lag_p99_ms <= 1000.0 * burst as f64 / rate * 0.05
}

#[test]
fn the_validity_rule_scales_with_the_burst_not_the_arrival() {
    // 3000/s in bursts of 32: a burst every 10,67 ms, so the budget is 533 us.
    assert!(lag_within_rule(0.4, 3000.0, 32));
    assert!(!lag_within_rule(0.6, 3000.0, 32));
    // The same lag against single arrivals (17 us of budget) fails: this is
    // the rule the macOS pilot could not meet.
    assert!(!lag_within_rule(0.4, 3000.0, 1));
    assert!(lag_within_rule(0.01, 3000.0, 1));
    // Bigger bursts buy proportionally more room, nothing else.
    assert!(lag_within_rule(1.0, 3000.0, 64) && !lag_within_rule(1.0, 3000.0, 32));
}

/// Fingerprint of the realized burst SIZES, in order. Sizes follow from the
/// schedule, so two runs of one schedule must print the same value: this is
/// what "the same load" means, and equal percentiles do not show it.
/// Durations are deliberately out: they depend on how fast the queue takes
/// the burst, so they are compared with a tolerance, not required equal.
fn burst_fingerprint(shapes: &[(usize, u64)]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (s, _) in shapes {
        for b in (*s as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// One request taken apart (ns): what the wall clock saw, what the thread
/// spent on a core, and what it spent waiting on the row cache lock.
#[derive(Debug, Clone, Copy, Default)]
struct Decomp {
    wall: u64,
    cpu: u64,
    lock: u64,
    hold: u64,
    hits: u64,
    misses: u64,
}

/// Mean of each component over a population. `off = wall - cpu` is time off
/// the core; `rest = off - lock` is what neither the core nor the lock
/// explains - scheduler and I/O. A contended lock can spin before it parks,
/// so part of `lock` may sit inside `cpu`: `rest` is clamped at zero and
/// `off` and `lock` are reported next to it, never folded.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DecompMean {
    n: usize,
    wall: f64,
    cpu: f64,
    off: f64,
    lock: f64,
    rest: f64,
    hold: f64,
    hits: f64,
    misses: f64,
}

/// Summary of the whole population and of its slowest 1 % by wall (at least
/// one request), which is the population the p99 is about.
fn decomp_summary(recs: &[Decomp]) -> (DecompMean, DecompMean) {
    let mean = |rs: &[Decomp]| {
        let n = rs.len().max(1) as f64;
        let s = |f: &dyn Fn(&Decomp) -> u64| rs.iter().map(f).sum::<u64>() as f64 / n;
        DecompMean {
            n: rs.len(),
            wall: s(&|r| r.wall),
            cpu: s(&|r| r.cpu),
            off: s(&|r| r.wall.saturating_sub(r.cpu)),
            lock: s(&|r| r.lock),
            rest: s(&|r| r.wall.saturating_sub(r.cpu).saturating_sub(r.lock)),
            hold: s(&|r| r.hold),
            hits: s(&|r| r.hits),
            misses: s(&|r| r.misses),
        }
    };
    let mut by_wall = recs.to_vec();
    by_wall.sort_unstable_by_key(|r| std::cmp::Reverse(r.wall));
    let top = recs.len().div_ceil(100).max(1).min(recs.len());
    (mean(recs), mean(&by_wall[..top]))
}

#[test]
fn the_slowest_percent_is_chosen_by_wall_and_rest_never_goes_negative() {
    let ms = 1_000_000u64;
    // 198 fast requests all on the core, two slow ones: one stalled on the
    // lock, one off the core for something else.
    let mut recs = vec![
        Decomp {
            wall: ms,
            cpu: ms,
            lock: 0,
            hold: 10,
            hits: 3,
            misses: 1
        };
        198
    ];
    recs.push(Decomp {
        wall: 40 * ms,
        cpu: 2 * ms,
        lock: 30 * ms,
        hold: 10,
        hits: 3,
        misses: 1,
    });
    recs.push(Decomp {
        wall: 30 * ms,
        cpu: 2 * ms,
        lock: 0,
        hold: 10,
        hits: 3,
        misses: 1,
    });
    // A spinning lock: wait counted inside cpu, so off < lock.
    recs.push(Decomp {
        wall: 2 * ms,
        cpu: 2 * ms,
        lock: ms,
        hold: 10,
        hits: 3,
        misses: 1,
    });
    let (all, top) = decomp_summary(&recs);
    assert_eq!(all.n, 201);
    // 1 % of 201 rounds up to 3: the two slow ones and the spinning one.
    assert_eq!(top.n, 3);
    let f = |x: f64| x / ms as f64;
    assert!((f(top.wall) - 24.0).abs() < 1e-9, "{top:?}");
    assert!((f(top.cpu) - 2.0).abs() < 1e-9, "{top:?}");
    assert!((f(top.off) - 22.0).abs() < 1e-9, "{top:?}");
    assert!((f(top.lock) - 31.0 / 3.0).abs() < 1e-9, "{top:?}");
    // Per request: 38-30=8, 28-0=28, max(0, 0-1)=0 -> mean 12, not (22 - 31/3).
    assert!(
        (f(top.rest) - 12.0).abs() < 1e-9,
        "rest is clamped per request: {top:?}"
    );
    assert!(all.rest >= 0.0 && (all.hits - 3.0).abs() < 1e-9 && (all.misses - 1.0).abs() < 1e-9);
    // A single request is its own slowest percent.
    let (_, one) = decomp_summary(&recs[..1]);
    assert_eq!(one.n, 1);
}

/// The final measurement of the integrated path: the engine's own filtered
/// search against the reference probe, in one binary, one variant per
/// process (`SKEG_CELL_VARIANT=b|prod|identity`, `SKEG_BENCH_THREADS`).
///
/// `b` calls `search_filtered_hybrid`, which is the production path.
/// `prod` calls `search_filtered_routed_reference`, the reference probe
/// through the same scoring tail: the comparison is the selection, not the
/// scorer. `identity` checks that the two answer the same thing on every
/// exported item and prints the first disagreement - what the replay proved
/// about a reconstruction, asked of the code that ships.
///
/// Inputs come from `cell_access_export`, so no corpus sits in the process
/// and the RSS numbers are the index, the inputs and the router.
#[test]
#[ignore = "needs SKEG_PHASE_EXPORT"]
#[allow(clippy::too_many_lines)]
fn integrated_final() {
    let (k, rerank) = campaign_k();
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "b".into());
    let threads = envu("SKEG_BENCH_THREADS", 1).max(1);
    // Per request: wall, thread CPU and row cache lock wait. Off by default:
    // the extra clock reads and the probe would add work to every request.
    let decompose = std::env::var("SKEG_DECOMPOSE").is_ok_and(|v| v == "1");
    let passes = envu("SKEG_BENCH_PASSES", 3);
    let export =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    let manifest = std::fs::read_to_string(export.join("manifest.txt")).unwrap();
    let digest = manifest
        .lines()
        .find_map(|l| l.strip_prefix("index_digest "))
        .expect("manifest digest");
    let (queries, _nq, dim, disk) = index_only(digest);
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    let raw = read_u64s(&export.join("sets.bin"));
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let (mut p, count) = (1usize, raw[0] as usize);
    for _ in 0..count {
        let len = raw[p] as usize;
        sets.push(raw[p + 1..p + 1 + len].to_vec());
        p += 1 + len;
    }
    let raw = read_u64s(&export.join("items.bin"));
    let items: Vec<(usize, usize)> = raw[1..]
        .chunks_exact(3)
        .filter(|c| c[2] == 1)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let budget = super::search::shortlist().max(rerank);

    if variant == "identity" {
        let mut checked = 0usize;
        for &(si, qi) in &items {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let got = disk
                .search_filtered_hybrid(q, &sets[si], k, rerank)
                .expect("search");
            let want = disk
                .search_filtered_routed_reference(q, &sets[si], k, rerank)
                .expect("reference");
            assert_eq!(
                got, want,
                "set {si} query {qi}: the integrated path and the probe it replaced disagree"
            );
            checked += 1;
        }
        println!(
            "identity: {checked} routed items, k={k} rerank={rerank} budget={budget}, all equal"
        );
        return;
    }

    let mut baseline = u64::MAX;
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        baseline = baseline.min(skeg_platform::rss_bytes());
    }
    let resident_extra = disk.ivf.as_ref().map_or(0, |r| r.heap_bytes());
    println!(
        "variant={variant} threads={threads} passes={passes} budget={budget} k={k} rerank={rerank} items={} | baseline RSS {:.1} MiB | router resident {} KiB ({:.1} B/row)",
        items.len(),
        baseline as f64 / 1048576.0,
        resident_extra / 1024,
        resident_extra as f64 / disk.live_count as f64
    );

    let stop = AtomicBool::new(false);
    let peak_rss = AtomicU64::new(0);
    let inflight = AtomicU64::new(0);
    let peak_inflight = AtomicU64::new(0);
    let monitor_on = AtomicBool::new(false);
    let t_wall = std::sync::Mutex::new(None::<Instant>);
    let barrier = std::sync::Barrier::new(threads);
    super::row_cache_probe::ON.store(decompose, Ordering::Relaxed);
    let lat: Vec<(Vec<u64>, Vec<Decomp>)> = std::thread::scope(|sc| {
        let monitor = sc.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                if monitor_on.load(Ordering::Relaxed) {
                    peak_rss.fetch_max(skeg_platform::rss_bytes(), Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (disk, sets, queries, items, variant, barrier) =
                    (&disk, &sets, &queries, &items, &variant, &barrier);
                let (inflight, peak_inflight, monitor_on, t_wall) =
                    (&inflight, &peak_inflight, &monitor_on, &t_wall);
                sc.spawn(move || {
                    let mut ns = Vec::new();
                    let mut parts = Vec::new();
                    for pass in 0..=passes {
                        if pass == 1 {
                            barrier.wait();
                            if t == 0 {
                                monitor_on.store(true, Ordering::Relaxed);
                                *t_wall.lock().unwrap() = Some(Instant::now());
                            }
                            barrier.wait();
                        }
                        for &(si, qi) in items.iter().skip(t).step_by(threads) {
                            let q = &queries[qi * dim..(qi + 1) * dim];
                            let s = &sets[si];
                            let now = inflight.fetch_add(1, Ordering::Relaxed) + 1;
                            peak_inflight.fetch_max(now, Ordering::Relaxed);
                            if decompose {
                                super::row_cache_probe::take();
                            }
                            let c0 = if decompose {
                                skeg_platform::thread_cpu_ns()
                            } else {
                                0
                            };
                            let t0 = Instant::now();
                            let hits = if variant == "prod" {
                                disk.search_filtered_routed_reference(q, s, k, rerank)
                                    .expect("reference")
                            } else {
                                disk.search_filtered_hybrid(q, s, k, rerank)
                                    .expect("search")
                            };
                            std::hint::black_box(hits);
                            let wall = t0.elapsed().as_nanos() as u64;
                            inflight.fetch_sub(1, Ordering::Relaxed);
                            if pass > 0 {
                                ns.push(wall);
                                if decompose {
                                    let cpu = skeg_platform::thread_cpu_ns() - c0;
                                    let p = super::row_cache_probe::take();
                                    parts.push(Decomp {
                                        wall,
                                        cpu,
                                        lock: p.wait_ns,
                                        hold: p.hold_ns,
                                        hits: p.hits,
                                        misses: p.misses,
                                    });
                                }
                            }
                        }
                    }
                    (ns, parts)
                })
            })
            .collect();
        let out: Vec<(Vec<u64>, Vec<Decomp>)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        stop.store(true, Ordering::Relaxed);
        monitor.join().unwrap();
        out
    });
    let wall = t_wall.lock().unwrap().unwrap().elapsed().as_secs_f64();
    super::row_cache_probe::ON.store(false, Ordering::Relaxed);
    let mut all: Vec<u64> = lat.iter().flat_map(|(ns, _)| ns.iter().copied()).collect();
    all.sort_unstable();
    let pct = |p: f64| all[((all.len() - 1) as f64 * p).round() as usize] as f64 / 1e6;
    let peak = peak_rss.load(Ordering::Relaxed);
    println!(
        "  RSS peak {:.1} MiB, delta vs baseline {:.2} MiB | in flight peak {} | calls {} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms | {:.0} qps",
        peak as f64 / 1048576.0,
        (peak as f64 - baseline as f64) / 1048576.0,
        peak_inflight.load(Ordering::Relaxed),
        all.len(),
        pct(0.5),
        pct(0.95),
        pct(0.99),
        pct(1.0),
        all.len() as f64 / wall
    );
    if decompose {
        let parts: Vec<Decomp> = lat.into_iter().flat_map(|(_, p)| p).collect();
        let (whole, top) = decomp_summary(&parts);
        for (name, m) in [("all", whole), ("top1%", top)] {
            let ms = |x: f64| x / 1e6;
            println!(
                "  decomp {name:<5} n {:>6} | wall {:>7.3} cpu {:>7.3} off {:>7.3} lock {:>7.3} rest {:>7.3} ms | lock hold {:>6.3} ms | hits {:>6.1} misses {:>6.1}",
                m.n,
                ms(m.wall),
                ms(m.cpu),
                ms(m.off),
                ms(m.lock),
                ms(m.rest),
                ms(m.hold),
                m.hits,
                m.misses
            );
        }
    }
}

/// The integrated arms at the SAME arrival rate. At fixed concurrency B completes
/// ~20 % more queries, so it also offers ~20 % more traffic to the re-rank and
/// its cache; here both arms receive the same Poisson schedule (digest
/// printed) through the unchanged `run_cell`, and only what the worker runs
/// differs. Latency is from the due instant.
///
/// ```sh
/// SKEG_ENTRY_CACHE=0 SKEG_PHASE_INDEX=.. SKEG_QUERIES=.. SKEG_PHASE_EXPORT=.. SKEG_HYBRID_SHORTLIST=4096 \
/// SKEG_CELL_VARIANT=b SKEG_BENCH_WORKERS=24 SKEG_ARRIVAL_RATES=3000 SKEG_ARRIVAL_REP=0 \
///   <test binary> --ignored --exact --nocapture vamana::phase_cost::integrated_arrival
/// ```
#[test]
#[ignore = "needs SKEG_PHASE_EXPORT"]
fn integrated_arrival() {
    use std::time::Duration;

    let (k, rerank) = campaign_k();
    let envu = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let variant = std::env::var("SKEG_CELL_VARIANT").unwrap_or_else(|_| "b".into());
    assert!(
        variant == "b" || variant == "prod",
        "SKEG_CELL_VARIANT=b|prod"
    );
    let workers = envu("SKEG_BENCH_WORKERS", 24).max(1);
    let rep = envu("SKEG_ARRIVAL_REP", 0);
    let warm = Duration::from_secs(envu("SKEG_ARRIVAL_WARMUP_S", 10) as u64);
    let window = Duration::from_secs(envu("SKEG_ARRIVAL_WINDOW_S", 30) as u64);
    let max_age = Duration::from_millis(envu("SKEG_ARRIVAL_DEADLINE_MS", 1000) as u64);
    let cap = workers * envu("SKEG_ARRIVAL_QUEUE_MULT", 4);
    let export =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_EXPORT").expect("SKEG_PHASE_EXPORT"));
    let manifest = std::fs::read_to_string(export.join("manifest.txt")).unwrap();
    let digest = manifest
        .lines()
        .find_map(|l| l.strip_prefix("index_digest "))
        .expect("manifest digest");
    let (queries, _nq, dim, disk) = index_only(digest);
    assert!(disk.entry_cache.is_none(), "set SKEG_ENTRY_CACHE=0");
    let raw = read_u64s(&export.join("sets.bin"));
    let mut sets: Vec<Vec<u64>> = Vec::new();
    let (mut p, count) = (1usize, raw[0] as usize);
    for _ in 0..count {
        let len = raw[p] as usize;
        sets.push(raw[p + 1..p + 1 + len].to_vec());
        p += 1 + len;
    }
    let raw = read_u64s(&export.join("items.bin"));
    let items: Vec<(usize, usize)> = raw[1..]
        .chunks_exact(3)
        .filter(|c| c[2] == 1)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let serve = |ticket: usize| {
        let (si, qi) = items[ticket % items.len()];
        let q = &queries[qi * dim..(qi + 1) * dim];
        let hits = if variant == "prod" {
            disk.search_filtered_routed_reference(q, &sets[si], k, rerank)
                .expect("reference")
        } else {
            disk.search_filtered_hybrid(q, &sets[si], k, rerank)
                .expect("search")
        };
        std::hint::black_box(hits);
    };
    println!(
        "variant={variant} workers={workers} queue={cap} deadline={}ms warmup={}s window={}s rep={rep} k={k} rerank={rerank} dim={dim} items={} cache={} MiB",
        max_age.as_millis(),
        warm.as_secs(),
        window.as_secs(),
        items.len(),
        std::env::var("SKEG_RERANK_CACHE_MB").unwrap_or_else(|_| "8 (default)".into())
    );
    let rates: Vec<f64> = std::env::var("SKEG_ARRIVAL_RATES")
        .expect("SKEG_ARRIVAL_RATES")
        .split(',')
        .map(|s| s.trim().parse().expect("rate"))
        .collect();
    let pct = pct_ms;
    for (nth, &rate) in rates.iter().enumerate() {
        if nth > 0 {
            std::thread::sleep(Duration::from_secs(envu("SKEG_ARRIVAL_QUIET_S", 10) as u64));
        }
        // The seed depends on the rate only: both arms of a repetition get
        // the same schedule, and the digest says whether they did.
        let c = run_cell(
            rate,
            1,
            (rate as u64) << 8 | rep as u64,
            workers,
            cap,
            warm,
            window,
            max_age,
            &serve,
        );
        println!(
            "  rate {rate:>7.0}/s digest {:016x} | offered {:>7.0}/s completed {:>7.0}/s rejected {:>5} expired {:>5} balanced {} | latency p50 {:>7.3} p95 {:>7.3} p99 {:>8.3} max {:>8.3} | wait p99 {:>7.3} service p50 {:>6.3} p99 {:>7.3} | gen lag p99 {:>6.4} ms {} | CPU {:.2} ms/req",
            c.digest,
            c.out.offered as f64 / c.wall,
            c.out.completed as f64 / c.wall,
            c.out.rejected,
            c.out.expired,
            if c.out.offered == c.out.completed + c.out.rejected + c.out.expired {
                "yes"
            } else {
                "NO"
            },
            pct(&c.lat, 0.5),
            pct(&c.lat, 0.95),
            pct(&c.lat, 0.99),
            pct(&c.lat, 1.0),
            pct(&c.wait, 0.99),
            pct(&c.svc, 0.5),
            pct(&c.svc, 0.99),
            pct(&c.lag, 0.99),
            if lag_within_rule(pct(&c.lag, 0.99), rate, 1) {
                "ok"
            } else {
                "CELL INVALID"
            },
            c.cpu_s * 1e3 / c.out.completed.max(1) as f64,
        );
    }
}

/// What preparing the member lists costs where it is paid: inside the
/// exclusive stretch that publishes a router.
///
/// Reports the share of the router build and the cost of an open, which
/// rebuilds the lists every time. Reported separately from the warm resident, because
/// a number measured once at startup and a number paid on every query are
/// not the same kind of cost.
#[test]
#[ignore = "needs SKEG_PHASE_INDEX"]
fn integrated_install() {
    use std::time::Instant;
    let dir =
        std::path::PathBuf::from(std::env::var("SKEG_PHASE_INDEX").expect("SKEG_PHASE_INDEX"));

    // A cold open: reading the sidecar and preparing the members is part of
    // it, and the process has just started.
    let t = Instant::now();
    let disk =
        DiskVamanaIndex::open_with_tier(&dir, QuantKind::TurboQuant { bits: 2 }).expect("open");
    let open_ms = t.elapsed().as_secs_f64() * 1e3;
    let router = disk.ivf.as_ref().expect("the index must carry its router");
    let n = disk.live_count;
    let with_members = router.heap_bytes();

    // The same preparation, timed on its own: from the sidecar as the open
    // does it, so the measurement is the work and not a copy of it.
    let bytes = std::fs::read(dir.join(super::format::IVF_FILE)).expect("sidecar");
    let mut bare = crate::ivf_router::IvfRouter::from_bytes(&bytes, crate::Space::Cosine)
        .expect("sidecar parses");
    let without_members = bare.heap_bytes();
    let t = Instant::now();
    bare.attach_members(&disk.base.ids);
    let attach_ms = t.elapsed().as_secs_f64() * 1e3;

    // And the build it is a share of.
    let mut fresh = disk;
    let t = Instant::now();
    fresh.build_ivf(0, 8).unwrap().expect_clean();
    let build_ms = t.elapsed().as_secs_f64() * 1e3;

    println!(
        "rows {n} | open (cold, includes members) {open_ms:.1} ms | members {attach_ms:.1} ms | router build {build_ms:.1} ms | members {:.2} % of build\n\
         router resident {} KiB total, {} KiB without members ({:.1} B/row for the lists, {:.1} B/row all in)",
        100.0 * attach_ms / build_ms,
        with_members / 1024,
        without_members / 1024,
        (with_members - without_members) as f64 / n as f64,
        with_members as f64 / n as f64,
    );
}
