// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The 0.7 stores with a known write history - one written by 0.7.2 (framed
//! delta logs, versioned registries), one by 0.7.0 (headerless logs, the
//! older registry): their files are the ones the manifest names, their
//! expected content is their history folded, and 0.7.2's own reading of
//! them agrees.
//!
//! `tests/fixtures/store-<release>-history.*`: the store (`.tgz`), the
//! recorded operations (`.history.json`), the content they leave
//! (`.expected.json`: logical rows and records, physical placement
//! base/delta, delta log records), 0.7.2's readings (`.confirm-072.tsv` from
//! a dump built against v0.7.2), the writer's own reading
//! (`.read-by-<release>.json` from its reopened server), the generator and
//! the dump's sources, and `.manifest.json` tying them by sha256. The fold below
//! is written from 0.7.2's semantics, not from the generator's: a
//! payload-less VSET keeps the blob, VDEL of a live row deletes it, payloads
//! and KV share one key space per shard. Its delta log records are a
//! prediction (one record per engine insert or delete, live or not,
//! framed with a crc32c by 0.7.2 and bare by 0.7.0; a fold keeps only what
//! follows it) that the dump confirms record by record.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Each fixture, and the release that wrote it.
const FIXTURES: [(&str, &str); 2] = [
    ("store-0.7.2-history", "072"),
    ("store-0.7.0-history", "070"),
];

thread_local! {
    static CURRENT: Cell<(&'static str, &'static str)> = const { Cell::new(FIXTURES[0]) };
}

/// Run `check` on every fixture, each named first in the test's output.
fn each(check: impl Fn()) {
    for fx in FIXTURES {
        eprintln!("fixture {}", fx.0);
        CURRENT.with(|c| c.set(fx));
        check();
    }
}

fn fixture(suffix: &str) -> PathBuf {
    let name = CURRENT.with(Cell::get).0;
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}{suffix}"))
}

fn json_of(suffix: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixture(suffix)).unwrap()).unwrap()
}

fn sha(suffix: &str) -> String {
    hex(&Sha256::digest(std::fs::read(fixture(suffix)).unwrap()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn payload_key(name: &str, id: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k.extend_from_slice(b"\0vp");
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_le_bytes());
    k
}

struct History {
    n: usize,
    /// 0.7.2 frames each log record with a crc32c after a header; 0.7.0
    /// writes them bare.
    framed: bool,
    routes: BTreeMap<String, usize>,
    ops: Vec<Value>,
}

impl History {
    fn load() -> Self {
        let h = json_of(".history.json");
        let routes = h["routes"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_u64().unwrap() as usize))
            .collect();
        let framed = match h["writer"].as_str() {
            None | Some("v0.7.2") => true,
            Some("v0.7.0") => false,
            Some(other) => panic!("a writer the fold does not know: {other}"),
        };
        Self {
            n: h["n_shards"].as_u64().unwrap() as usize,
            framed,
            routes,
            ops: h["ops"].as_array().unwrap().clone(),
        }
    }

    fn shard(&self, key: &[u8]) -> usize {
        self.routes[&hex(key)]
    }
}

/// One vindex as 0.7.2 keeps it: the folded base, and the delta log since.
#[derive(Default)]
struct Index {
    base: BTreeMap<u64, String>,
    log: Vec<(u64, Option<String>)>,
}

impl Index {
    fn view(base: &BTreeMap<u64, String>, log: &[(u64, Option<String>)]) -> BTreeMap<u64, String> {
        let mut m = base.clone();
        for (id, v) in log {
            match v {
                Some(v) => m.insert(*id, v.clone()),
                None => m.remove(id),
            };
        }
        m
    }

    fn live(&self) -> BTreeMap<u64, String> {
        Self::view(&self.base, &self.log)
    }
}

/// The content the history leaves, in the shape of `.expected.json`.
fn fold(h: &History) -> Value {
    let mut dims = BTreeMap::new();
    let mut idx: BTreeMap<String, Index> = BTreeMap::new();
    let mut touched: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut store: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); h.n];
    for op in h.ops.iter().filter(|op| op["ok"] == true) {
        let name = op["vindex"].as_str().unwrap_or_default().to_owned();
        let id = op["id"].as_u64();
        match op["op"].as_str().unwrap() {
            "VINDEX.CREATE" => {
                dims.insert(name.clone(), op["dim"].clone());
                idx.insert(name, Index::default());
            }
            "VSET" => {
                let id = id.unwrap();
                touched.entry(name.clone()).or_default().insert(id);
                idx.get_mut(&name)
                    .unwrap()
                    .log
                    .push((id, Some(op["vector"].as_str().unwrap().to_owned())));
                if let Some(p) = op["payload"].as_str() {
                    store[h.shard(&id.to_le_bytes())]
                        .insert(hex(&payload_key(&name, id)), p.to_owned());
                }
            }
            "VDEL" => {
                let id = id.unwrap();
                touched.entry(name.clone()).or_default().insert(id);
                let ix = idx.get_mut(&name).unwrap();
                if ix.live().contains_key(&id) {
                    store[h.shard(&id.to_le_bytes())].remove(&hex(&payload_key(&name, id)));
                }
                ix.log.push((id, None));
            }
            "CONSOLIDATE" => {
                let ix = idx.get_mut(&name).unwrap();
                ix.base = ix.live();
                ix.log.clear();
            }
            "SET" => {
                let k = op["key"].as_str().unwrap();
                store[h.shard(&unhex(k))]
                    .insert(k.to_owned(), op["value"].as_str().unwrap().to_owned());
            }
            "DEL" => {
                let k = op["key"].as_str().unwrap();
                store[h.shard(&unhex(k))].remove(k);
            }
            "RESTART" => {}
            other => panic!("an operation the fold does not know: {other}"),
        }
    }
    let mut rows = serde_json::Map::new();
    let mut live_of: BTreeMap<(String, u64), bool> = BTreeMap::new();
    for (name, ix) in &idx {
        let (live, delta) = (ix.live(), Index::view(&BTreeMap::new(), &ix.log));
        let mut r = serde_json::Map::new();
        for id in touched.get(name).into_iter().flatten() {
            let vector = live.get(id);
            live_of.insert((name.clone(), *id), vector.is_some());
            let payload =
                vector.and(store[h.shard(&id.to_le_bytes())].get(&hex(&payload_key(name, *id))));
            r.insert(
                id.to_string(),
                json!({"logical": {"vector": vector, "payload": payload},
                       "physical": {"base": ix.base.get(id), "delta": delta.get(id)}}),
            );
        }
        rows.insert(name.clone(), Value::Object(r));
    }
    let head = payload_key("", 0);
    let head = &head[..19];
    let mut records = Vec::new();
    for (shard, kv) in store.iter().enumerate() {
        for (k, v) in kv {
            let key = unhex(k);
            let mut r = json!({"shard": shard, "key": k, "value": v, "served_by_get": h.routes.get(k) == Some(&shard)});
            let shaped = (key.len() >= 27 && key.starts_with(head))
                .then(|| {
                    (
                        std::str::from_utf8(&key[19..key.len() - 8]).ok(),
                        u64::from_le_bytes(key[key.len() - 8..].try_into().unwrap()),
                    )
                })
                .and_then(|(name, id)| {
                    name.filter(|n| dims.contains_key(*n))
                        .map(|n| (n.to_owned(), id))
                });
            if let Some((name, id)) = shaped {
                let on_id_shard = h.shard(&id.to_le_bytes()) == shard;
                let live = live_of.get(&(name.clone(), id)).copied().unwrap_or(false);
                r["payload_shaped"] = json!({"vindex": name, "id": id, "on_id_shard": on_id_shard});
                r["served_as_payload"] = json!(on_id_shard && live);
                r["ambiguous"] = json!(on_id_shard && !live);
            }
            records.push(r);
        }
    }
    let mut wal = serde_json::Map::new();
    for (name, ix) in &idx {
        let dim = dims[name].as_u64().unwrap() as usize;
        let mut per = serde_json::Map::new();
        for shard in 0..h.n {
            let mut offset = if h.framed { WAL_HEADER_LEN } else { 0 };
            let mut out = Vec::new();
            for (id, v) in ix
                .log
                .iter()
                .filter(|(id, _)| h.shard(&id.to_le_bytes()) == shard)
            {
                // op byte, id, the vector for an insert, crc32c.
                let len = 1 + 8 + v.as_ref().map_or(0, |_| 4 * dim) + if h.framed { 4 } else { 0 };
                out.push(json!({"seq": out.len(), "offset": offset, "len": len,
                                "kind": if v.is_some() { "insert" } else { "delete" }, "id": id, "vector": v}));
                offset += len;
            }
            per.insert(shard.to_string(), Value::Array(out));
        }
        wal.insert(name.clone(), Value::Object(per));
    }
    json!({"n_shards": h.n, "dims": dims, "rows": rows, "records": records, "wal": wal})
}

/// `SKWL` and the version byte.
const WAL_HEADER_LEN: usize = 5;

#[test]
fn the_fixture_files_are_the_ones_the_manifest_names() {
    each(|| {
        let m = json_of(".manifest.json");
        for (suffix, field) in [
            (".tgz", "store"),
            (".history.json", "history"),
            (".expected.json", "expected"),
            (".confirm-072.tsv", "confirm_dump"),
            (
                &*format!(".read-by-{}.json", CURRENT.with(Cell::get).1),
                "confirm_server",
            ),
            (".generator.py", "generator"),
            (".dump072.rs", "dump_source"),
        ] {
            assert_eq!(
                m["sha256"][field].as_str(),
                Some(sha(suffix).as_str()),
                "{suffix}"
            );
        }
        assert_eq!(
            json_of(".expected.json")["history_sha256"].as_str(),
            Some(sha(".history.json").as_str())
        );
        assert_eq!(m["confirmation_agreed"], true);
    });
}

#[test]
fn the_expected_content_is_the_history_folded() {
    each(|| {
        let h = History::load();
        let mut expected = json_of(".expected.json");
        let o = expected.as_object_mut().unwrap();
        o.remove("history_sha256");
        assert_eq!(
            o.remove("unsupported"),
            Some(json!([])),
            "an optional case 0.7.2 refused"
        );
        assert_eq!(fold(&h), expected);
    });
}

#[test]
fn the_routes_are_0_7_2s_hash() {
    each(|| {
        let h = History::load();
        // Every id and key the history names is routed.
        for op in &h.ops {
            if let (Some(name), Some(id)) = (op["vindex"].as_str(), op["id"].as_u64()) {
                assert!(h.routes.contains_key(&hex(&id.to_le_bytes())), "{op}");
                assert!(h.routes.contains_key(&hex(&payload_key(name, id))), "{op}");
            }
            if let Some(k) = op["key"].as_str() {
                assert!(h.routes.contains_key(k), "{op}");
            }
        }
        for (k, s) in &h.routes {
            assert_eq!(
                (xxhash_rust::xxh3::xxh3_64(&unhex(k)) % h.n as u64) as usize,
                *s,
                "{k}"
            );
        }
    });
}

/// What each case writes, per id and per index: `phase:op:payload:vector`.
/// Phases: `pre` before the index's CONSOLIDATE, `mid` after it and before
/// the restart, `late` after the restart. Payloads: `-` none, `E` empty,
/// `P`/`Q` the first/second distinct ones. Vectors: `A`/`B`/`C` by first
/// appearance.
const SEQUENCES: [(&str, &[&str]); 18] = [
    ("C1", &["pre:VSET:P:A", "mid:VSET:-:B"]),
    ("C2", &["mid:VSET:P:A", "mid:VSET:-:B"]),
    ("C3", &["pre:VSET:P:A", "pre:VSET:-:B"]),
    ("C4", &["pre:VSET:P:A", "mid:VSET:-:B", "mid:VSET:-:C"]),
    ("C5b", &["pre:VSET:P:A", "mid:VSET:Q:B"]),
    ("C5d", &["mid:VSET:P:A", "mid:VSET:Q:B"]),
    ("C6b", &["pre:VSET:-:A"]),
    ("C6d", &["mid:VSET:-:A"]),
    ("C7d", &["mid:VSET:P:A", "mid:VDEL", "mid:VSET:-:B"]),
    ("C7f", &["pre:VSET:P:A", "pre:VDEL", "mid:VSET:-:B"]),
    ("C8d", &["mid:VSET:P:A", "mid:VDEL"]),
    ("C8f", &["pre:VSET:P:A", "pre:VDEL"]),
    ("C9b", &["pre:VSET:E:A"]),
    ("C9d", &["mid:VSET:E:A"]),
    ("C10", &["mid:VDEL"]),
    ("C11", &["mid:VSET:P:A", "late:VSET:-:B"]),
    ("C12", &["mid:VSET:P:A"]),
    ("C13", &["mid:VSET:P:A"]),
];

fn f32s(hex_: &str) -> Vec<u32> {
    unhex(hex_)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn each_case_writes_its_sequence_on_two_ids_of_every_shard() {
    each(|| {
        let h = History::load();
        let ids = json_of(".history.json")["ids"].clone();
        let restart = h
            .ops
            .iter()
            .position(|op| op["op"] == "RESTART")
            .expect("one restart");
        assert_eq!(h.ops.iter().filter(|op| op["op"] == "RESTART").count(), 1);
        for name in ["docs", "doc"] {
            let fold_at = h
                .ops
                .iter()
                .position(|op| op["op"] == "CONSOLIDATE" && op["vindex"] == name)
                .expect("a fold");
            assert!(fold_at < restart);
            for (case, want) in SEQUENCES {
                let case_ids: Vec<u64> = ids[case]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                let mut per_shard = vec![0; h.n];
                for id in &case_ids {
                    per_shard[h.shard(&id.to_le_bytes())] += 1;
                }
                assert_eq!(per_shard, vec![2; h.n], "{case}: two ids on every shard");
                for id in &case_ids {
                    let (mut vectors, mut payloads) = (Vec::<String>::new(), Vec::<String>::new());
                    let mut got = Vec::new();
                    for (at, op) in h
                        .ops
                        .iter()
                        .enumerate()
                        .filter(|(_, op)| op["vindex"] == name && op["id"] == *id)
                    {
                        assert_eq!(
                            op["case"], case,
                            "{case} {name} {id}: an operation of another case"
                        );
                        assert_eq!(op["ok"], true, "{case} {name} {id}: refused");
                        let phase = if at < fold_at {
                            "pre"
                        } else if at < restart {
                            "mid"
                        } else {
                            "late"
                        };
                        let mut sig = format!("{phase}:{}", op["op"].as_str().unwrap());
                        if op["op"] == "VSET" {
                            let p = match op["payload"].as_str() {
                                None => "-".to_owned(),
                                Some("") => "E".to_owned(),
                                Some(p) => {
                                    if !payloads.iter().any(|q| q == p) {
                                        payloads.push(p.to_owned());
                                    }
                                    ["P", "Q"][payloads.iter().position(|q| q == p).unwrap()]
                                        .to_owned()
                                }
                            };
                            let v = op["vector"].as_str().unwrap().to_owned();
                            if !vectors.contains(&v) {
                                vectors.push(v.clone());
                            }
                            let rank = vectors.iter().position(|w| *w == v).unwrap();
                            sig += &format!(":{p}:{}", ["A", "B", "C"][rank]);
                        }
                        got.push(sig);
                    }
                    assert_eq!(got, want, "{case} {name} {id}");
                    // Each generation one ulp above the last, in one component.
                    for pair in vectors.windows(2) {
                        let (a, b) = (f32s(&pair[0]), f32s(&pair[1]));
                        let diff: Vec<u32> =
                            a.iter().zip(&b).map(|(x, y)| y.wrapping_sub(*x)).collect();
                        assert_eq!(
                            diff.iter().filter(|d| **d != 0).count(),
                            1,
                            "{case} {name} {id}"
                        );
                        assert!(diff.contains(&1), "{case} {name} {id}: one ulp");
                    }
                }
            }
        }
    });
}

/// A row overwritten without a payload keeps it, in the delta over the fold
/// and in the fold itself; the obsolete copy is where the fixture says.
#[test]
fn an_overwrite_without_payload_keeps_it_in_the_delta_and_in_the_fold() {
    each(|| {
        let h = History::load();
        let e = json_of(".expected.json");
        let ids = json_of(".history.json")["ids"].clone();
        for name in ["docs", "doc"] {
            for (case, base_is, delta_is) in [
                ("C1", "A", "B"),
                ("C2", "-", "B"),
                ("C3", "B", "-"),
                ("C11", "-", "B"),
            ] {
                for id in ids[case].as_array().unwrap() {
                    let row = &e["rows"][name][id.to_string()];
                    let sets: Vec<&Value> = h
                        .ops
                        .iter()
                        .filter(|op| op["op"] == "VSET" && op["vindex"] == name && op["id"] == *id)
                        .collect();
                    let (a, b) = (&sets[0]["vector"], &sets[sets.len() - 1]["vector"]);
                    assert_ne!(a, b, "{case} {name} {id}: two generations");
                    assert!(
                        sets[sets.len() - 1]["payload"].is_null(),
                        "{case}: B has no payload"
                    );
                    assert_eq!(row["logical"]["vector"], *b, "{case} {name} {id}");
                    assert_eq!(
                        row["logical"]["payload"], sets[0]["payload"],
                        "{case} {name} {id}: B with P"
                    );
                    let at = |which: &str| match which {
                        "A" => a.clone(),
                        "B" => b.clone(),
                        _ => Value::Null,
                    };
                    assert_eq!(
                        row["physical"]["base"],
                        at(base_is),
                        "{case} {name} {id}: base"
                    );
                    assert_eq!(
                        row["physical"]["delta"],
                        at(delta_is),
                        "{case} {name} {id}: delta"
                    );
                }
            }
        }
    });
}

#[test]
fn the_collisions_are_recorded_and_only_the_unknowable_one_is_ambiguous() {
    each(|| {
        let e = json_of(".expected.json");
        let coll = json_of(".history.json")["collisions"].clone();
        let shaped = |id: &Value| -> Vec<&Value> {
            e["records"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| r["payload_shaped"]["id"] == *id)
                .collect()
        };
        let flags = |r: &Value| {
            (
                r["served_as_payload"] == true,
                r["served_by_get"] == true,
                r["ambiguous"] == true,
            )
        };
        // Live, no payload of its own, KV on the id's shard: served as its payload.
        assert_eq!(
            shaped(&coll["Da1"])
                .iter()
                .map(|r| flags(r))
                .collect::<Vec<_>>(),
            [(true, true, false)]
        );
        // Live with a payload, KV on the id's shard: the KV write replaced it.
        assert_eq!(
            shaped(&coll["Da5"])
                .iter()
                .map(|r| flags(r))
                .collect::<Vec<_>>(),
            [(true, true, false)]
        );
        // Live with a payload, KV elsewhere: two records, each read one way.
        let mut da2: Vec<_> = shaped(&coll["Da2"]).iter().map(|r| flags(r)).collect();
        da2.sort();
        assert_eq!(da2, [(false, true, false), (true, false, false)]);
        // Deleted id, KV on its shard: stale blob or user's record - ambiguous.
        assert_eq!(
            shaped(&coll["Da3"])
                .iter()
                .map(|r| flags(r))
                .collect::<Vec<_>>(),
            [(false, true, true)]
        );
        // Never-written id, KV elsewhere: a KV record.
        assert_eq!(
            shaped(&coll["Da4"])
                .iter()
                .map(|r| flags(r))
                .collect::<Vec<_>>(),
            [(false, true, false)]
        );
        let ambiguous = e["records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["ambiguous"] == true)
            .count();
        assert_eq!(ambiguous, 1);
    });
}

/// 0.7.2's dump read every record and every vector copy the expected
/// content names, and nothing else.
#[test]
fn the_0_7_2_dump_reads_exactly_the_expected_content() {
    each(|| {
        let h = History::load();
        let e = json_of(".expected.json");
        let text = String::from_utf8(std::fs::read(fixture(".confirm-072.tsv")).unwrap()).unwrap();
        let (mut kv, mut vecs) = (BTreeSet::new(), BTreeSet::new());
        let mut wal: BTreeMap<(String, String), Vec<Value>> = BTreeMap::new();
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            match f[0] {
                "kv" => assert!(kv.insert((f[1].parse::<usize>().unwrap(), f[2].to_owned(), f[3].to_owned()))),
                "vec" => assert!(vecs.insert((f[1].to_owned(), f[2].parse::<usize>().unwrap(), f[3].to_owned(), f[4].parse::<u64>().unwrap(), f[5].to_owned()))),
                "wal" => wal.entry((f[2].to_owned(), f[1].to_owned())).or_default().push(json!({
                    "seq": f[3].parse::<u64>().unwrap(), "offset": f[4].parse::<u64>().unwrap(), "len": f[5].parse::<u64>().unwrap(),
                    "kind": f[6], "id": f[7].parse::<u64>().unwrap(), "vector": if f[8] == "-" { Value::Null } else { json!(f[8]) }})),
                other => panic!("{other}"),
            }
        }
        let want_kv: BTreeSet<_> = e["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["shard"].as_u64().unwrap() as usize,
                    r["key"].as_str().unwrap().to_owned(),
                    r["value"].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        assert_eq!(kv, want_kv);
        let mut want_vecs = BTreeSet::new();
        for (name, rows) in e["rows"].as_object().unwrap() {
            for (id, row) in rows.as_object().unwrap() {
                let id: u64 = id.parse().unwrap();
                for (view, v) in [
                    ("merged", &row["logical"]["vector"]),
                    ("base", &row["physical"]["base"]),
                    ("delta", &row["physical"]["delta"]),
                ] {
                    if let Some(v) = v.as_str() {
                        want_vecs.insert((
                            view.to_owned(),
                            h.shard(&id.to_le_bytes()),
                            name.clone(),
                            id,
                            v.to_owned(),
                        ));
                    }
                }
            }
        }
        assert_eq!(vecs, want_vecs);
        // Every record of every delta log, in order, at its offset.
        let mut want_wal = BTreeMap::new();
        for (name, shards) in e["wal"].as_object().unwrap() {
            for (shard, records) in shards.as_object().unwrap() {
                if !records.as_array().unwrap().is_empty() {
                    want_wal.insert(
                        (name.clone(), shard.clone()),
                        records.as_array().unwrap().clone(),
                    );
                }
            }
        }
        assert_eq!(wal, want_wal);
        assert!(wal.values().map(Vec::len).sum::<usize>() > 0);
    });
}
