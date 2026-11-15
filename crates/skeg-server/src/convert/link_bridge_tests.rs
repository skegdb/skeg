// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Replay-to-classifier bridge entry: the replay bridge's histories of one
//! current index, each written to disk as a store holds it and decided by
//! `decide` (every index replayed, each row's fact handed to the classifier)
//! up to the keys, which it does not read ([`super::HAND_ONLY`]). Prints one
//! line per case (facts taken, kinds left undecided), then the count, for an
//! external checker.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::*;
use crate::convert::classify::{HANDED, Handed};
use crate::convert::diagnostics::{Diagnostics, Undecided};
use crate::convert::source072::plan::replay_bridge_tests::write_case;

const CASES: &str = "SKEG_LINK_BRIDGE_CASES";

fn declared(r: Option<source072::PayloadRef>) -> Value {
    match r {
        None | Some(source072::PayloadRef::Unchanged) => Value::Null,
        Some(source072::PayloadRef::Cleared) => json!("cleared"),
        Some(source072::PayloadRef::Blob(v)) => json!(["blob", v]),
    }
}

/// The case decided: the row facts taken, by id; how many facts off a shard
/// were handed; the kinds left undecided, counted.
fn link_case(rt: &tokio::runtime::Runtime, case: &Value) -> Value {
    let d = tempfile::TempDir::new().unwrap();
    let root = d.path().join("data");
    write_case(&root, case);
    let small = case.get("sort").is_some();
    crate::convert::classify::SMALL_SORTS.store(small, std::sync::atomic::Ordering::Release);
    let locks = crate::convert::lock_source(&root).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let plan = source072::plan::plan_vectors(&locks, &budget)
        .unwrap_or_else(|e| panic!("{}: the plan: {e:?}", case["name"]));
    let mut diagnostics = Diagnostics::new(&budget).unwrap();
    HANDED.with(|h| *h.borrow_mut() = Some(Vec::new()));
    HAND_ONLY.store(true, std::sync::atomic::Ordering::Release);
    let decided = rt.block_on(decide(
        &locks,
        &plan,
        &budget,
        scratch.path(),
        PrefixedKeys::Undeclared,
        &mut diagnostics,
    ));
    HAND_ONLY.store(false, std::sync::atomic::Ordering::Release);
    let handed = HANDED.with(|h| h.borrow_mut().take()).unwrap();
    crate::convert::classify::SMALL_SORTS.store(false, std::sync::atomic::Ordering::Release);
    decided.unwrap_or_else(|e| panic!("{}: the verdict: {e}", case["name"]));
    let excluded: Vec<(String, usize)> = handed
        .iter()
        .filter_map(|h| match h {
            Handed::Excluded { name, shard } => Some((name.clone(), *shard)),
            _ => None,
        })
        .collect();
    let mut taken = BTreeMap::new();
    let mut off = 0u64;
    for h in &handed {
        match h {
            Handed::Row {
                name,
                id,
                shard,
                version,
                routed,
                declared: d,
            } if !excluded.contains(&(name.clone(), *shard)) => {
                assert!(
                    !routed,
                    "{}: a routed fact from a current index",
                    case["name"]
                );
                taken.insert(id.to_string(), json!([version, declared(*d)]));
            }
            Handed::OffRow { .. } | Handed::OffTombstone { .. } => off += 1,
            _ => {}
        }
    }
    let report = diagnostics.into_report();
    let kinds: BTreeMap<String, u64> = Undecided::ALL
        .iter()
        .filter(|k| report.count(**k) > 0)
        .map(|k| (format!("{k:?}"), report.count(*k)))
        .collect();
    json!({ "name": case["name"], "taken": taken, "off": off, "kinds": kinds })
}

/// Every case of the file `SKEG_LINK_BRIDGE_CASES` names, decided in order,
/// one `LINK-BRIDGE` line each, then `LINK-BRIDGE-END` and the count.
#[test]
#[ignore = "the replay → classifier bridge's entry: SKEG_LINK_BRIDGE_CASES=<cases.json> cargo test -p skeg-server --lib convert::copy::link_bridge_tests::link_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn link_bridge_cases() {
    let path = std::env::var_os(CASES).expect("SKEG_LINK_BRIDGE_CASES names the cases");
    let cases: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = cases["cases"].as_array().expect("a list of cases");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for case in cases {
        println!("LINK-BRIDGE {}", link_case(&rt, case));
    }
    println!("LINK-BRIDGE-END {}", cases.len());
}
