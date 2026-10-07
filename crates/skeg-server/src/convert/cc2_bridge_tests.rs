//! The CC2 bridge's way in: one row of a current index on a store of two
//! shards - placed on its shard or another, live, cleared or deleted at
//! its version - and at most one blob of it, under the owner or another,
//! of the index's generation or another, holding bytes or none. Each case
//! is written to disk as a store holds it and read by the product's own
//! `read_source`; one line per case of the kinds left undecided, then the
//! count. Run by skeg-verification's `check_cc2_bridge.py`, which judges it
//! against the composition model's independent classifier.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use super::*;
use crate::convert::diagnostics::Undecided;
use crate::convert::test_store;
use crate::convert::source072::plan::replay_bridge_tests::{NAME, write_case};

const CASES: &str = "SKEG_CC2_BRIDGE_CASES";
const SHARDS: usize = 2;
const ID: u64 = 1;
const VERSION: u64 = 2;

fn flag(case: &Value, k: &str) -> bool {
    case[k].as_bool().unwrap_or_else(|| panic!("{}: no {k}", case["name"]))
}

/// The case's store under `root`: every shard the index at `generation`,
/// the row's record in the log of the shard it is placed on, and the blob
/// on the row's own shard.
async fn write_store(root: &Path, case: &Value) {
    let generation = case["generation"].as_u64().unwrap();
    let own = shard_for(&ID.to_le_bytes(), SHARDS);
    let placed = if flag(case, "wrong") { (own + 1) % SHARDS } else { own };
    let record = match case["ref"].as_str().unwrap() {
        "delete" => json!(["delete", ID, VERSION]),
        "cleared" => json!(["insert", ID, VERSION, "cleared", 7]),
        "blob" => json!(["insert", ID, VERSION, ["blob", VERSION], 7]),
        other => panic!("a reference not understood: {other}"),
    };
    std::fs::create_dir_all(root).unwrap();
    for s in 0..SHARDS {
        let wal = if s == placed { vec![record.clone()] } else { Vec::new() };
        let one = tempfile::TempDir::new().unwrap();
        write_case(one.path(), &json!({ "generation": generation, "layers": [[]], "wal": wal }));
        std::fs::rename(one.path().join("shard-0"), root.join(format!("shard-{s}"))).unwrap();
    }
    test_store::ensure_logs(root, SHARDS).await;
    if flag(case, "blob") {
        let tenant: u128 = if flag(case, "foreign") { 9 } else { 0 };
        let blob_generation = case["blob_generation"].as_u64().unwrap();
        let key = crate::shard::payload_blob_key(tenant, crate::shard::IndexGeneration::new(u128::from(blob_generation)), NAME, ID, VERSION);
        let bytes = if flag(case, "empty") { Vec::new() } else { b"p".to_vec() };
        test_store::put(root, own, &[(key, bytes)]).await;
    }
}

fn cc2_case(rt: &tokio::runtime::Runtime, case: &Value) -> Value {
    let d = tempfile::TempDir::new().unwrap();
    let root = d.path().join("data");
    rt.block_on(write_store(&root, case));
    let locks = crate::convert::lock_source(&root).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    // An error is an outcome too: the read refusing to decide, said as such.
    let (outcome, kinds, error) = match rt.block_on(read_source(&locks, &budget, scratch.path())) {
        Ok(Ok(_)) => ("WHOLE", BTreeMap::new(), None),
        Ok(Err(report)) => {
            let kinds: BTreeMap<String, u64> =
                Undecided::ALL.iter().filter(|k| report.count(**k) > 0).map(|k| (format!("{k:?}"), report.count(*k))).collect();
            ("INCOMPLETE", kinds, None)
        }
        Err(e) => ("ERROR", BTreeMap::new(), Some(e.to_string())),
    };
    json!({ "name": case["name"], "outcome": outcome, "kinds": kinds, "error": error, "credit_after": budget.reserved() })
}

/// Every case of the file `SKEG_CC2_BRIDGE_CASES` names, read in order, one
/// `CC2-BRIDGE` line each, then `CC2-BRIDGE-END` and the count.
#[test]
#[ignore = "the CC2 bridge's entry: SKEG_CC2_BRIDGE_CASES=<cases.json> cargo test -p skeg-server --lib convert::copy::cc2_bridge_tests::cc2_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn cc2_bridge_cases() {
    let path = std::env::var_os(CASES).expect("SKEG_CC2_BRIDGE_CASES names the cases");
    let cases: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = cases["cases"].as_array().expect("a list of cases");
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for case in cases {
        println!("CC2-BRIDGE {}", cc2_case(&rt, case));
    }
    println!("CC2-BRIDGE-END {}", cases.len());
}
