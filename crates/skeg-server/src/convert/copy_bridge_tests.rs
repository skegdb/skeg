// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Bridge entry: one row of a current index on a store of the case's shards
//! (on its shard or another; live, cleared or deleted at its version), at
//! most one blob of it (owner or another, the index's generation or another,
//! bytes or none), and the case's records, each on the shard its key routes
//! to or another. Each case is written to disk as a store holds it, decided
//! by the verdict alone under the case's declaration (outcome, kinds, floor
//! counts) and read by `read_source`. Prints one line per case, then the
//! count, for an external checker.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use super::*;
use crate::convert::diagnostics::Undecided;
use crate::convert::source072::plan::replay_bridge_tests::{NAME, write_case};
use crate::convert::test_store;

const CASES: &str = "SKEG_COPY_BRIDGE_CASES";
const ID: u64 = 1;
const VERSION: u64 = 2;

fn flag(case: &Value, k: &str) -> bool {
    case[k]
        .as_bool()
        .unwrap_or_else(|| panic!("{}: no {k}", case["name"]))
}

/// The case's store under `root`: every shard the index at `generation`,
/// the row's record in the log of the shard it is placed on, the blob on
/// the row's own shard, each record where it is placed.
async fn write_store(root: &Path, case: &Value) {
    let shards = case["shards"].as_u64().unwrap() as usize;
    let generation = case["generation"].as_u64().unwrap();
    let own = shard_for(&ID.to_le_bytes(), shards);
    let placed = if flag(case, "wrong") {
        (own + 1) % shards
    } else {
        own
    };
    let record = match case["ref"].as_str().unwrap() {
        "delete" => json!(["delete", ID, VERSION]),
        "cleared" => json!(["insert", ID, VERSION, "cleared", 7]),
        "blob" => json!(["insert", ID, VERSION, ["blob", VERSION], 7]),
        other => panic!("a reference not understood: {other}"),
    };
    std::fs::create_dir_all(root).unwrap();
    for s in 0..shards {
        let wal = if s == placed {
            vec![record.clone()]
        } else {
            Vec::new()
        };
        let one = tempfile::TempDir::new().unwrap();
        write_case(
            one.path(),
            &json!({ "generation": generation, "layers": [[]], "wal": wal }),
        );
        std::fs::rename(one.path().join("shard-0"), root.join(format!("shard-{s}"))).unwrap();
    }
    // Every shard's log, in segments small enough to scan quickly.
    for s in 0..shards {
        test_store::put_within(root, s, &[], 1 << 20).await;
    }
    let mut puts = vec![Vec::new(); shards];
    for r in case["records"].as_array().unwrap() {
        let hex = r["hex"].as_str().unwrap();
        let key: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let at = shard_for(&key, shards);
        let at = match r["placed"].as_str().unwrap() {
            "own" => at,
            "other" => (at + 1) % shards,
            other => panic!("a placing not understood: {other}"),
        };
        puts[at].push((key, b"v".to_vec()));
    }
    if flag(case, "blob") {
        let tenant: u128 = if flag(case, "foreign") { 9 } else { 0 };
        let blob_generation = case["blob_generation"].as_u64().unwrap();
        let key = crate::shard::payload_blob_key(
            tenant,
            crate::shard::IndexGeneration::new(u128::from(blob_generation)),
            NAME,
            ID,
            VERSION,
        );
        let bytes = if flag(case, "empty") {
            Vec::new()
        } else {
            b"p".to_vec()
        };
        puts[own].push((key, bytes));
    }
    for (s, records) in puts.iter().enumerate() {
        if !records.is_empty() {
            test_store::put_within(root, s, records, 1 << 20).await;
        }
    }
}

fn kinds_of(report: &crate::convert::diagnostics::Report) -> BTreeMap<String, u64> {
    Undecided::ALL
        .iter()
        .filter(|k| report.count(**k) > 0)
        .map(|k| (format!("{k:?}"), report.count(*k)))
        .collect()
}

/// The verdict alone under the case's declaration: its outcome and kinds,
/// and the counts it made, decided whole or not.
fn verdict_of(
    rt: &tokio::runtime::Runtime,
    locks: &crate::convert::SourceLocks,
    case: &Value,
) -> Value {
    let prefixed = match case["prefixed"].as_str().unwrap() {
        "tenant" => PrefixedKeys::Tenant,
        "anonymous" => PrefixedKeys::Anonymous,
        "undeclared" => PrefixedKeys::Undeclared,
        other => panic!("a declaration not understood: {other}"),
    };
    let budget = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let seen = match rt.block_on(verdict(locks, &budget, scratch.path(), prefixed)) {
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
                None => json!({ "outcome": "WHOLE", "kinds": {}, "counts": counts }),
                Some(r) => {
                    json!({ "outcome": "INCOMPLETE", "kinds": kinds_of(&r), "counts": counts })
                }
            }
        }
        Err(e) => {
            json!({ "outcome": "ERROR", "kinds": {}, "counts": null, "error": e.to_string() })
        }
    };
    assert_eq!(budget.reserved(), 0, "the verdict kept credit");
    seen
}

fn copy_case(rt: &tokio::runtime::Runtime, case: &Value) -> Value {
    let d = tempfile::TempDir::new().unwrap();
    let root = d.path().join("data");
    rt.block_on(write_store(&root, case));
    let locks = crate::convert::lock_reopened(&root).unwrap();
    let verdict = verdict_of(rt, &locks, case);
    let budget = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    // An error is an outcome too: the read refusing to decide, said as such.
    let (outcome, kinds, error) = match rt.block_on(read_source(&locks, &budget, scratch.path())) {
        Ok(Ok(_)) => ("WHOLE", BTreeMap::new(), None),
        Ok(Err(report)) => ("INCOMPLETE", kinds_of(&report), None),
        Err(e) => ("ERROR", BTreeMap::new(), Some(e.to_string())),
    };
    json!({ "name": case["name"], "outcome": outcome, "kinds": kinds, "error": error, "credit_after": budget.reserved(), "verdict": verdict })
}

/// Every case of the file `SKEG_COPY_BRIDGE_CASES` names, read in order, one
/// `COPY-BRIDGE` line each, then `COPY-BRIDGE-END` and the count.
#[test]
#[ignore = "the copy bridge's entry: SKEG_COPY_BRIDGE_CASES=<cases.json> cargo test -p skeg-server --lib convert::copy::copy_bridge_tests::copy_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn copy_bridge_cases() {
    let path = std::env::var_os(CASES).expect("SKEG_COPY_BRIDGE_CASES names the cases");
    let cases: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = cases["cases"].as_array().expect("a list of cases");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for case in cases {
        println!("COPY-BRIDGE {}", copy_case(&rt, case));
    }
    println!("COPY-BRIDGE-END {}", cases.len());
}
