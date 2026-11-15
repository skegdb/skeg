// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Routed bridge entry: row 1 of a routed legacy index copied on some of
//! three shards (each copy's vector the row's or one ulp apart; payload
//! absent, empty or bytes), with records keyed like its payload on shards
//! holding no copy, and a row of one copy beside it, before or after. Each
//! case is written to disk as a store holds it, decided by the verdict alone
//! (outcome, kinds, floor counts), read by `read_source` and written by the
//! routed writer. Prints one line per case, then the count, for an external
//! checker.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use super::routed_tests::write_alone;
use super::*;
use crate::convert::diagnostics::Undecided;
use crate::convert::test_store::{self, Index};

const CASES: &str = "SKEG_CC2_ROUTED_BRIDGE_CASES";
const SHARDS: usize = 3;
const ID: u64 = 1;

fn payload(v: &Value) -> Option<Vec<u8>> {
    v.as_str().map(|s| s.as_bytes().to_vec())
}

/// The case's store under `root`: index `case.index`, routed over three
/// shards; row 1 on each copy's shard, row `case.alone` on shard 0; each
/// copy's payload on its shard, each stray record on its own.
async fn write_store(root: &Path, case: &Value) {
    let name = case["index"].as_str().unwrap();
    let mut shards = vec![Vec::new(); SHARDS];
    for c in case["copies"].as_array().unwrap() {
        let s = c["shard"].as_u64().unwrap() as usize;
        let odd = c["odd"].as_bool().unwrap();
        shards[s].push((ID, vec![1.0f32, if odd { f32::from_bits(1) } else { 0.0 }]));
    }
    shards[0].push((case["alone"].as_u64().unwrap(), vec![0.0, 1.0]));
    test_store::write(
        root,
        SHARDS,
        &[Index {
            name,
            dim: 2,
            shards,
        }],
    );
    std::fs::write(
        root.join(format!("router-{name}.bin")),
        test_store::router_v1(3, 2, 7, &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]),
    )
    .unwrap();
    let key = test_store::payload_key(name, ID);
    for c in case["copies"]
        .as_array()
        .unwrap()
        .iter()
        .chain(case["stray"].as_array().unwrap())
    {
        if let Some(p) = payload(&c["payload"]) {
            test_store::put_within(
                root,
                c["shard"].as_u64().unwrap() as usize,
                &[(key.clone(), p)],
                1 << 20,
            )
            .await;
        }
    }
    // Every shard's log, in segments small enough to scan quickly.
    for s in 0..SHARDS {
        test_store::put_within(root, s, &[], 1 << 20).await;
    }
}

fn kinds_of(report: &crate::convert::diagnostics::Report) -> BTreeMap<String, u64> {
    Undecided::ALL
        .iter()
        .filter(|k| report.count(**k) > 0)
        .map(|k| (format!("{k:?}"), report.count(*k)))
        .collect()
}

/// The verdict alone, under no declaration: its outcome and kinds, and the
/// counts it made, decided whole or not.
fn decided(rt: &tokio::runtime::Runtime, root: &Path) -> Value {
    let locks = crate::convert::lock_reopened(root).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let (outcome, kinds, counts, error) = match rt.block_on(verdict(
        &locks,
        &budget,
        scratch.path(),
        PrefixedKeys::Undeclared,
    )) {
        Ok((counts, report)) => {
            let counts = counts.map(|c| {
                let floor = c.floor().map(|(f, _)| {
                    json!({ "shards": f.shards, "value_cache_per_shard": f.value_cache_per_shard,
                            "segments": f.segments, "query_cache_process": f.query_cache_process })
                });
                json!({
                    "tables": c.tables.iter().map(|t| json!([t.keys, t.key_bytes])).collect::<Vec<_>>(),
                    "rows": c.rows.iter().map(|(n, r)| json!([n, r])).collect::<Vec<_>>(),
                    "undeclared": c.undeclared,
                    "floor": floor,
                })
            });
            match report {
                None => ("WHOLE", BTreeMap::new(), counts, None),
                Some(r) => ("INCOMPLETE", kinds_of(&r), counts, None),
            }
        }
        Err(e) => ("ERROR", BTreeMap::new(), None, Some(e.to_string())),
    };
    json!({ "outcome": outcome, "kinds": kinds, "counts": counts, "error": error, "credit_after": budget.reserved() })
}

fn routed_case(rt: &tokio::runtime::Runtime, case: &Value) -> Value {
    let d = tempfile::TempDir::new().unwrap();
    let root = d.path().join("data");
    rt.block_on(write_store(&root, case));
    let decided = decided(rt, &root);
    let verdict = {
        let locks = crate::convert::lock_reopened(&root).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let (outcome, kinds, error) =
            match rt.block_on(read_source(&locks, &budget, scratch.path())) {
                Ok(Ok(_)) => ("WHOLE", BTreeMap::new(), None),
                Ok(Err(report)) => ("INCOMPLETE", kinds_of(&report), None),
                Err(e) => ("ERROR", BTreeMap::new(), Some(e.to_string())),
            };
        json!({ "outcome": outcome, "kinds": kinds, "error": error, "credit_after": budget.reserved() })
    };
    let w = rt.block_on(write_alone(&root, case["index"].as_str().unwrap()));
    let rows: BTreeMap<String, Value> = w
        .rows
        .iter()
        .map(|(id, (v, p))| {
            let bits: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
            (id.to_string(), json!({ "bits": bits, "payload": p.as_ref().map(|p| String::from_utf8_lossy(p).into_owned()) }))
        })
        .collect();
    let (outcome, error) = match &w.result {
        Ok(()) => ("WRITTEN", None),
        Err(crate::convert::writer::WriteError::Io(e)) => ("ERROR", Some(e.to_string())),
        Err(crate::convert::writer::WriteError::Refused(r)) => ("REFUSED", Some(r.to_string())),
    };
    let writer = json!({ "outcome": outcome, "rows": rows, "error": error, "credit_after": w.credit_left + w.reserved });
    json!({ "name": case["name"], "verdict": verdict, "writer": writer, "decided": decided })
}

/// Every case of the file `SKEG_CC2_ROUTED_BRIDGE_CASES` names, in order,
/// one `CC2-ROUTED` line each, then `CC2-ROUTED-END` and the count.
#[test]
#[ignore = "the routed CC2 bridge's entry: SKEG_CC2_ROUTED_BRIDGE_CASES=<cases.json> cargo test -p skeg-server --lib convert::copy::cc2_routed_bridge_tests::cc2_routed_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn cc2_routed_bridge_cases() {
    let path = std::env::var_os(CASES).expect("SKEG_CC2_ROUTED_BRIDGE_CASES names the cases");
    let cases: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = cases["cases"].as_array().expect("a list of cases");
    // The routed writer waits in place: a runtime of more than one thread.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    for case in cases {
        println!("CC2-ROUTED {}", routed_case(&rt, case));
    }
    println!("CC2-ROUTED-END {}", cases.len());
}
