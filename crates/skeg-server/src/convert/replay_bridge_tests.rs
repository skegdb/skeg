// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Replay bridge entry: histories of one current index read from a file of
//! cases, each written to disk as a store holds it (registry, slot, base,
//! marked runs, a V3 log) and replayed by the plan and replay. Prints one
//! line of what was decided per case, then the count, for an external
//! checker.

use serde_json::{Value, json};

use super::*;
use crate::convert::fold::IdState;

pub(crate) const NAME: &str = "ix";
const CASES: &str = "SKEG_REPLAY_BRIDGE_CASES";

fn header(magic: &[u8; 4], n: u32, dim: u32) -> Vec<u8> {
    let mut h = vec![0u8; 64];
    h[0..4].copy_from_slice(magic);
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    h[8..12].copy_from_slice(&n.to_le_bytes());
    h[12..16].copy_from_slice(&dim.to_le_bytes());
    h
}

/// A segment of `dim` in `dir`: each row its id, its version and its words.
fn segment(dir: &Path, dim: u32, rows: &[(u64, u64, Vec<u32>)]) {
    std::fs::create_dir_all(dir).unwrap();
    let n = rows.len() as u32;
    let mut g = header(b"GVMN", n, dim);
    for (id, _, _) in rows {
        g.extend_from_slice(&id.to_le_bytes());
    }
    g.resize(g.len() + rows.len() * (4 + 64 * 4), 0);
    std::fs::write(dir.join("graph.vmn"), g).unwrap();
    let mut v = header(b"VBIN", n, dim);
    for (_, _, words) in rows {
        assert_eq!(words.len(), dim as usize, "a row of another dim");
        for w in words {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    std::fs::write(dir.join("vectors.bin"), v).unwrap();
    let versions: Vec<u8> = rows
        .iter()
        .flat_map(|(_, version, _)| version.to_le_bytes())
        .collect();
    std::fs::write(dir.join("versions.bin"), versions).unwrap();
}

fn u(v: &Value) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("not a u64: {v}"))
}

/// The case's store under `root`: one shard, the index `ix` of dim 1 at
/// the case's generation.
pub(crate) fn write_case(root: &Path, case: &Value) {
    write_case_named(root, NAME, case);
}

/// A vector: one word for dim 1, or its words.
fn vector(v: &Value) -> Vec<u32> {
    match v {
        Value::Array(words) => words.iter().map(|w| u(w) as u32).collect(),
        w => vec![u(w) as u32],
    }
}

/// [`write_case`] for the index `name`, of the case's `dim` (1 if none),
/// each vector one word or its words.
pub(crate) fn write_case_named(root: &Path, name: &str, case: &Value) {
    let shard = root.join("shard-0");
    std::fs::create_dir_all(&shard).unwrap();
    std::fs::write(shard.join(skeg_platform::LOCK_FILE), b"").unwrap();
    let generation = u128::from(u(&case["generation"]));
    let dim = case.get("dim").map_or(1, |d| u(d) as u32);
    let mut reg = b"SVI3".to_vec();
    reg.extend_from_slice(&1u32.to_le_bytes());
    reg.extend_from_slice(&(name.len() as u16).to_le_bytes());
    reg.extend_from_slice(name.as_bytes());
    reg.extend_from_slice(&dim.to_le_bytes());
    reg.push(1);
    reg.extend_from_slice(&generation.to_le_bytes());
    std::fs::write(shard.join("vindexes.registry"), reg).unwrap();
    current_index(&shard.join(format!("vindex-{name}")), case);
}

/// A current index's directory at `index`, of the case's `dim` (1 if none):
/// its slot, base, marked runs and V3 log.
pub(crate) fn current_index(index: &Path, case: &Value) {
    let dim = case.get("dim").map_or(1, |d| u(d) as u32);
    std::fs::create_dir_all(index).unwrap();
    std::fs::write(index.join("CURRENT"), b"1\n").unwrap();
    let rows = |layer: &Value| -> Vec<(u64, u64, Vec<u32>)> {
        layer
            .as_array()
            .unwrap()
            .iter()
            .map(|r| (u(&r[0]), u(&r[1]), vector(&r[2])))
            .collect()
    };
    let layers = case["layers"].as_array().unwrap();
    segment(&index.join("g1"), dim, &rows(&layers[0]));
    for (seq, layer) in layers.iter().enumerate().skip(1) {
        let run = index.join(format!("run-{seq}"));
        segment(&run, dim, &rows(layer));
        std::fs::write(run.join("run.ok"), b"").unwrap();
    }
    let mut log = b"SKWL\x03".to_vec();
    for r in case["wal"].as_array().unwrap() {
        let mut rec = Vec::new();
        match r[0].as_str().unwrap() {
            "insert" => {
                rec.push(0);
                rec.extend_from_slice(&u(&r[1]).to_le_bytes());
                rec.extend_from_slice(&u(&r[2]).to_le_bytes());
                match &r[3] {
                    Value::String(s) if s == "unchanged" => rec.push(0),
                    Value::String(s) if s == "cleared" => rec.push(1),
                    Value::Array(b) if b[0] == "blob" => {
                        rec.push(2);
                        rec.extend_from_slice(&u(&b[1]).to_le_bytes());
                    }
                    other => panic!("a reference not understood: {other}"),
                }
                let words = vector(&r[4]);
                assert_eq!(words.len(), dim as usize, "an insert of another dim");
                for w in words {
                    rec.extend_from_slice(&w.to_le_bytes());
                }
            }
            "delete" => {
                rec.push(1);
                rec.extend_from_slice(&u(&r[1]).to_le_bytes());
                rec.extend_from_slice(&u(&r[2]).to_le_bytes());
            }
            other => panic!("an op not understood: {other}"),
        }
        let crc = crc32c::crc32c(&rec);
        rec.extend_from_slice(&crc.to_le_bytes());
        log.extend_from_slice(&rec);
    }
    std::fs::write(index.join("delta.log"), log).unwrap();
}

fn reference(r: crate::convert::source072::PayloadRef) -> Value {
    match r {
        crate::convert::source072::PayloadRef::Unchanged => json!("unchanged"),
        crate::convert::source072::PayloadRef::Cleared => json!("cleared"),
        crate::convert::source072::PayloadRef::Blob(v) => json!(["blob", v]),
    }
}

/// The case replayed: every id the replay hands out with its live copy's
/// version and the bits read where the replay says the copy is, its
/// tombstone and payload reference; the defects' kinds; the sort's events.
fn replay_case(case: &Value) -> Value {
    let d = tempfile::TempDir::new().unwrap();
    let root = d.path().join("data");
    write_case(&root, case);
    let locks = crate::convert::lock_source(&root).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let plan = plan_vectors(&locks, &budget)
        .unwrap_or_else(|e| panic!("{}: the plan: {e:?}", case["name"]));
    let mut defects: Vec<Value> = plan
        .defects
        .iter()
        .map(|d| json!(format!("{:?}", d.kind)))
        .collect();
    let mut ids = serde_json::Map::new();
    let before = crate::convert::spill::events();
    if let [ix] = plan.indexes.as_slice() {
        let scratch = tempfile::TempDir::new().unwrap();
        let memory = ReplayMemory {
            sort: case["sort"].as_u64().unwrap_or(16 << 20),
            window: 64 << 10,
        };
        let mut found = super::super::stream::Defects::default();
        let mut files = VectorFiles::new(&locks, ix);
        let mut row = [0u8; 4];
        replay_index(&locks, ix, &budget, scratch.path(), memory, &mut found, |id, decided| {
            let Decided::Versioned(IdState { live, tombstone, payload }) = decided else {
                panic!("a current index replayed as a legacy one");
            };
            let live = match live {
                Some((at, version)) => {
                    files.read(at, &mut row)?;
                    json!([version, u32::from_le_bytes(row)])
                }
                None => Value::Null,
            };
            ids.insert(id.to_string(), json!({ "live": live, "tombstone": tombstone, "payload": payload.map(reference) }));
            Ok(())
        })
        .unwrap_or_else(|e| panic!("{}: the replay: {e:?}", case["name"]));
        defects.extend(found.iter().map(|d| json!(format!("{:?}", d.kind))));
    } else {
        panic!("{}: {} indexes planned", case["name"], plan.indexes.len());
    }
    let after = crate::convert::spill::events();
    json!({
        "name": case["name"],
        "ids": ids,
        "defects": defects,
        "events": [after.0 - before.0, after.1 - before.1, after.2 - before.2],
    })
}

/// Every case of the file `SKEG_REPLAY_BRIDGE_CASES` names, replayed in
/// order, one `REPLAY-BRIDGE` line each, then `REPLAY-BRIDGE-END` and the
/// count.
#[test]
#[ignore = "the replay bridge's entry: SKEG_REPLAY_BRIDGE_CASES=<cases.json> cargo test -p skeg-server --lib convert::source072::plan::replay_bridge_tests::replay_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn replay_bridge_cases() {
    let path = std::env::var_os(CASES).expect("SKEG_REPLAY_BRIDGE_CASES names the cases");
    let cases: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = cases["cases"].as_array().expect("a list of cases");
    for case in cases {
        println!("REPLAY-BRIDGE {}", replay_case(case));
    }
    println!("REPLAY-BRIDGE-END {}", cases.len());
}
