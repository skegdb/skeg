// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a WITHPAYLOAD search waits for in its payload phase, at a few values
//! of `k`.
//!
//! The phase, not the whole search: EXPLAIN reports the attach on its own
//! (`payload_ns`, per shard), and everything else a search does - the walk,
//! the rerank, the merge - is noise against a change that only touches the
//! reads. The blobs are large enough that reading them is work and numerous
//! enough that a search asks for many.
//!
//! Medians of the rounds, and every sample printed, because the interesting
//! number is not the luckiest one.
use bytes::Bytes;
use skeg_server::shard::ShardSet;
use skeg_vector::QuantKind;

const ROWS: u64 = 4_000;
const BLOB: usize = 32 * 1024;
const ROUNDS: usize = 41;

fn main() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let shards = ShardSet::open_mode_with_workers(dir.path(), 2, false, QuantKind::F32, 2)
            .expect("store");
        shards.vindex_create("idx", 4, 0, 0).await.expect("create");
        for id in 0..ROWS {
            let mut blob = vec![0u8; BLOB];
            blob[..8].copy_from_slice(&id.to_le_bytes());
            shards
                .vset(
                    "idx",
                    id,
                    vec![id as f32, 1.0, 0.0, 0.0],
                    0,
                    None,
                    Some(Bytes::from(blob)),
                )
                .await
                .expect("row");
        }
        // Warm every blob once: a first read of the corpus measures the
        // page cache filling up, and the k values would each get a different
        // amount of that if they ran one after another.
        for _ in 0..3 {
            let _ = shards
                .vsearch(
                    "idx",
                    vec![2000.0, 1.0, 0.0, 0.0],
                    ROWS as usize,
                    4096,
                    0,
                    true,
                    None,
                )
                .await
                .expect("warm");
        }
        println!("withpayload attach phase, {ROWS} rows of {BLOB} B, {ROUNDS} rounds");
        println!(
            "  {:>6} {:>10} {:>10}   samples us",
            "k", "p50 us", "p90 us"
        );
        let ks = [16usize, 64, 256, 1024];
        let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(ROUNDS); ks.len()];
        for round in 0..ROUNDS {
            // Interleaved, so that anything that drifts over the run drifts
            // through every k and not into one of them.
            for (at, &k) in ks.iter().enumerate() {
                // A different neighbourhood per k, not just per round: with
                // one query for all of them the larger k reads the smaller
                // one's rows first and hands it a warmed cache, which is how
                // a first attempt at this measured 0,3 us per blob at k=256
                // and 41 at k=1024.
                let centre = (at as f32).mul_add(900.0, (round as f32) * 7.0);
                let query = vec![centre, 1.0, 0.0, 0.0];
                let (hits, explain) = shards
                    .vsearch_explain("idx", query, k, 256, 0, true, None)
                    .await
                    .expect("search");
                // Every shard attaches its own share, and the search waits
                // for all of them: the slowest is what it waited.
                let took = explain
                    .shards
                    .iter()
                    .filter_map(|(_, s)| s.payload_ns)
                    .max()
                    .expect("the attach ran") as f64
                    / 1000.0;
                assert_eq!(hits.len(), k.min(ROWS as usize));
                assert!(hits.iter().all(|(_, _, blob)| blob.is_some()));
                times[at].push(took);
            }
        }
        for (at, &k) in ks.iter().enumerate() {
            let mut t = times[at].clone();
            let samples: Vec<String> = t.iter().map(|v| format!("{v:.0}")).collect();
            t.sort_by(f64::total_cmp);
            println!(
                "  {k:>6} {:>10.0} {:>10.0}   [{}]",
                t[t.len() / 2],
                t[(t.len() * 9) / 10],
                samples.join(" ")
            );
        }
    });
}
