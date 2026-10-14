//! The final verifier's bridge to the lab's F5 bank: each concrete case
//! names what the destination should hold (`expected`) and what it holds
//! (`actual`), as records with explicit shards. The expected side is the
//! source handed to [`verify`]; the actual side is written into a real
//! destination of three shards, each record on its own shard, then read
//! back and checked against the case before `verify` runs. A case the
//! destination cannot be built for, or one `verify` fails on, stops the run:
//! the bridge is inconclusive, never a result.
//!
//! A fault case cuts the destination's enumeration at the position its
//! manifest names, by a failpoint; its outcome is the run's, never a verdict.

use std::collections::BTreeMap;

use bytes::Bytes;
use serde_json::{Value, json};

use super::*;
use crate::convert::{create_destination, lock_source, test_store};

const CASES: &str = "SKEG_F5_BRIDGE_CASES";
const OUT: &str = "SKEG_F5_BRIDGE_OUT";
/// Records per window of the destination's enumeration, when set.
const WINDOW: &str = "SKEG_F5_BRIDGE_WINDOW";
const N: usize = 3;

fn unhex(h: &str) -> Vec<u8> {
    (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).expect("lowercase hex")).collect()
}

fn field<'a>(r: &'a Value, k: &str) -> &'a Value {
    r.get(k).unwrap_or_else(|| panic!("a record without {k}: {r}"))
}

fn u64_of(r: &Value, k: &str) -> u64 {
    field(r, k).as_u64().unwrap_or_else(|| panic!("{k} is not a u64: {r}"))
}

fn shard_of(r: &Value) -> usize {
    usize::try_from(u64_of(r, "shard")).unwrap()
}

/// A u128 generation: JSON numbers past u64 come as text of their digits.
fn generation(r: &Value) -> Option<u128> {
    match field(r, "generation") {
        Value::Null => None,
        g => Some(g.to_string().parse().unwrap_or_else(|_| panic!("a generation not understood: {r}"))),
    }
}

fn words(r: &Value) -> Vec<u32> {
    field(r, "vector").as_array().unwrap().iter().map(|w| u32::try_from(w.as_u64().unwrap()).unwrap()).collect()
}

fn payload(r: &Value) -> Option<Vec<u8>> {
    field(r, "payload").as_str().map(unhex)
}

fn of<'a>(records: &'a [Value], kind: &'a str) -> impl Iterator<Item = &'a Value> {
    records.iter().filter(move |r| r["kind"] == kind)
}

/// The expected side as the source `verify` compares with.
fn expected_source(expected: &[Value]) -> (SourceContent, BTreeMap<Vec<u8>, Vec<u8>>) {
    let mut indexes: BTreeMap<String, SourceIndex> = BTreeMap::new();
    for ix in of(expected, "index") {
        let name = field(ix, "name").as_str().unwrap().to_owned();
        indexes.entry(name).or_insert_with(|| SourceIndex {
            dim: 0,
            kind: Some(DEFAULT_KIND),
            rows: BTreeMap::new(),
            generation: generation(ix).unwrap_or(0),
            versions: BTreeMap::new(),
            tombstones: BTreeMap::new(),
            declared: BTreeMap::new(),
        });
    }
    let mut payloads = BTreeMap::new();
    for r in of(expected, "row") {
        let name = field(r, "name").as_str().unwrap();
        let ix = indexes.get_mut(name).expect("an expected row of a declared index");
        let (id, v) = (u64_of(r, "id"), words(r));
        ix.dim = u32::try_from(v.len()).unwrap();
        if let Some(version) = field(r, "version").as_u64() {
            ix.versions.insert(id, version);
        }
        ix.rows.insert(id, v);
        if let Some(p) = payload(r) {
            payloads.insert((name.to_owned(), id), p);
        }
    }
    for ix in indexes.values_mut().filter(|ix| ix.dim == 0) {
        ix.dim = 4;
    }
    let kv: BTreeMap<Vec<u8>, Vec<u8>> =
        of(expected, "kv").map(|r| (unhex(field(r, "key").as_str().unwrap()), unhex(field(r, "value").as_str().unwrap()))).collect();
    (SourceContent { indexes, payloads, kv: kv.clone(), routed: Vec::new() }, kv)
}

/// The actual side written into `s`, each record on its own shard, but for
/// the records `raw` writes straight into a shard's log.
async fn build(s: &ShardSet, actual: &[Value], dims: &BTreeMap<String, u32>, raw: &[(usize, Vec<u8>)]) {
    for ix in of(actual, "index") {
        let name = field(ix, "name").as_str().unwrap();
        let dim = dims.get(name).copied().unwrap_or(4) as usize;
        let g = generation(ix).expect("an observed generation");
        s.create_index_on(shard_of(ix), name, dim, DEFAULT_KIND, g).await.unwrap_or_else(|e| panic!("creating {ix}: {e:?}"));
    }
    for r in of(actual, "row") {
        let vector = words(r).into_iter().map(f32::from_bits).collect();
        s.vset_converted_on(shard_of(r), field(r, "name").as_str().unwrap(), u64_of(r, "id"), vector, Some(u64_of(r, "version")), payload(r).map(Bytes::from))
            .await
            .unwrap_or_else(|e| panic!("writing {r}: {e:?}"));
    }
    for r in of(actual, "kv") {
        let (k, v) = (unhex(field(r, "key").as_str().unwrap()), unhex(field(r, "value").as_str().unwrap()));
        if raw.contains(&(shard_of(r), k.clone())) {
            continue;
        }
        s.set_converted_on(shard_of(r), Bytes::from(k), Bytes::from(v)).await.unwrap_or_else(|e| panic!("writing {r}: {e:?}"));
    }
}

/// What the built destination holds is the actual side, shard by shard:
/// its index declarations with their generations, its rows with version and
/// payload, and its keys: its records and its rows' payload blobs.
async fn check_built(s: &ShardSet, actual: &[Value]) -> Vec<(usize, usize)> {
    type Shard = (BTreeMap<String, u128>, BTreeMap<(String, u64), (u64, Option<Vec<u8>>)>, std::collections::BTreeSet<Vec<u8>>);
    let mut want: Vec<Shard> = (0..N).map(|_| Default::default()).collect();
    for ix in of(actual, "index") {
        want[shard_of(ix)].0.insert(field(ix, "name").as_str().unwrap().to_owned(), generation(ix).unwrap());
    }
    for r in of(actual, "row") {
        let (at, name, id, version) = (shard_of(r), field(r, "name").as_str().unwrap(), u64_of(r, "id"), u64_of(r, "version"));
        if payload(r).is_some() {
            let g = want[at].0[name];
            want[at].2.insert(crate::shard::payload_blob_key(0, crate::shard::IndexGeneration::new(g), name, id, version));
        }
        want[at].1.insert((name.to_owned(), id), (version, payload(r)));
    }
    for r in of(actual, "kv") {
        want[shard_of(r)].2.insert(unhex(field(r, "key").as_str().unwrap()));
    }
    let held = s.contents().await.expect("the built destination's contents");
    for (at, (shard, want)) in held.iter().zip(&want).enumerate() {
        let declared: BTreeMap<String, u128> = shard.indexes.iter().map(|ix| (ix.name.clone(), ix.generation)).collect();
        let rows: BTreeMap<(String, u64), (u64, Option<Vec<u8>>)> = shard
            .indexes
            .iter()
            .flat_map(|ix| ix.rows.iter().map(move |(id, v, p)| ((ix.name.clone(), *id), (*v, p.as_ref().map(|p| p.to_vec())))))
            .collect();
        let records: std::collections::BTreeSet<Vec<u8>> = shard.keys.iter().cloned().collect();
        assert_eq!((&declared, &rows, &records), (&want.0, &want.1, &want.2), "shard-{at} is not the case's actual side");
    }
    held.iter().map(|sh| (sh.keys.len(), sh.indexes.iter().map(|ix| ix.rows.len()).sum())).collect()
}

/// Where a fault stops the enumeration, by the case's position: before
/// shard-0's first record, half way through the fullest shard, or after the
/// last shard's last record, before its answer.
fn fault_key(to: &std::path::Path, position: &str, counts: &[(usize, usize)]) -> String {
    let total = |(k, r): (usize, usize)| k + r;
    let (shard, k) = match position {
        "first" => (0, 0),
        "after-last" => (N - 1, total(counts[N - 1])),
        "middle" => {
            let (at, &c) = counts.iter().enumerate().max_by_key(|(_, c)| total(**c)).unwrap();
            assert!(total(c) > 1, "no shard with records to cut between: {counts:?}");
            (at, total(c) / 2)
        }
        p => panic!("a fault position not understood: {p}"),
    };
    format!("{}:{k}", to.join(format!("shard-{shard}")).display())
}

fn failpoint(name: &str) -> crate::failpoint::WriteFailpoint {
    use crate::failpoint::WriteFailpoint::{VerifyEnumerationError, VerifyEnumerationInterrupted, VerifyEnumerationRefused};
    match name {
        "VerifyEnumerationError" => VerifyEnumerationError,
        "VerifyEnumerationRefused" => VerifyEnumerationRefused,
        "VerifyEnumerationInterrupted" => VerifyEnumerationInterrupted,
        f => panic!("a failpoint not understood: {f}"),
    }
}

/// The case's payload blobs written into a shard's log as plain keys, past
/// the conversion's writes (which refuse a certified blob namespace): each
/// must be the engine's key of the blob it names, and an actual record.
async fn write_raw(to: &std::path::Path, actual: &[Value], physical: &[Value]) {
    for op in physical {
        let b = field(op, "blob");
        let g = crate::shard::IndexGeneration::new(generation(b).expect("a blob's generation"));
        let key = unhex(field(op, "key").as_str().unwrap());
        assert_eq!(key, crate::shard::payload_blob_key(0, g, field(b, "name").as_str().unwrap(), u64_of(b, "id"), u64_of(b, "version")), "{op}: not the engine's blob key");
        let r = of(actual, "kv")
            .find(|r| shard_of(r) == shard_of(op) && unhex(field(r, "key").as_str().unwrap()) == key)
            .unwrap_or_else(|| panic!("{op}: no actual record of the blob"));
        let vlog = skeg_core::vlog::VLog::open(&to.join(format!("shard-{}", shard_of(op)))).await.unwrap();
        vlog.set(&key, &unhex(field(r, "value").as_str().unwrap()), skeg_core::Durability::Kernel).await.unwrap();
        vlog.flush().await.unwrap();
    }
}

/// A content case's outcome is match or mismatch; a fault case's is the
/// run's: `refusal` for the typed refusal `convert` ends out of budget,
/// `failed` for any other error. A verdict from a cut enumeration is the
/// outcome a fault case must never have.
async fn run_case(case: &Value, physical: &[Value], fault: Option<&Value>) -> &'static str {
    let id = case["id"].as_str().unwrap();
    assert_eq!(case["failure"].is_null(), fault.is_none(), "{id}: a fault case without its product fault, or the reverse");
    let expected: Vec<Value> = case["expected"].as_array().unwrap().clone();
    let actual: Vec<Value> = case["actual"].as_array().unwrap().clone();
    let src = tempfile::TempDir::new().unwrap();
    test_store::ensure_logs(src.path(), N).await;
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(src.path()).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let (content, kv) = expected_source(&expected);
    // The expected side's placement, from the lab's routing, is the engine's.
    for r in of(&expected, "row") {
        assert_eq!(shard_of(r), shard_for(&u64_of(r, "id").to_le_bytes(), N), "{id}: an expected row the routing puts elsewhere");
    }
    for r in of(&expected, "kv") {
        assert_eq!(shard_of(r), shard_for(&unhex(field(r, "key").as_str().unwrap()), N), "{id}: an expected record the routing puts elsewhere");
    }
    let mut dims: BTreeMap<String, u32> = content.indexes.iter().map(|(n, ix)| (n.clone(), ix.dim)).collect();
    for r in of(&actual, "row") {
        dims.entry(field(r, "name").as_str().unwrap().to_owned()).or_insert(u32::try_from(words(r).len()).unwrap());
    }
    let raw: Vec<(usize, Vec<u8>)> = physical.iter().map(|op| (shard_of(op), unhex(field(op, "key").as_str().unwrap()))).collect();
    // Read back read-only, as `verify` opens it: a legacy index refuses a writer.
    let open = |read_only| ShardSet::open_for_conversion(&to, N, read_only, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap();
    let s = open(false);
    build(&s, &actual, &dims, &raw).await;
    s.shutdown().await.unwrap();
    write_raw(&to, &actual, physical).await;
    let s = open(true);
    let counts = check_built(&s, &actual).await;
    s.shutdown().await.unwrap();
    let budget = crate::convert::budget::test_budget();
    if let Some(f) = fault {
        let (fp, key) = (failpoint(field(f, "failpoint").as_str().unwrap()), fault_key(&to, field(f, "position").as_str().unwrap(), &counts));
        let armed = super::verify_fault_tests::Armed::new(fp, key.clone());
        let r = verify(&dest, N, &content, &kv, &budget).await;
        assert!(armed.fired(), "{id}: {fp:?} at {key} never reached");
        drop(armed);
        eprintln!("{id}: {fp:?} at {key}: {r:?}");
        return match r {
            Err(e) if e.get_ref().and_then(|inner| inner.downcast_ref::<crate::convert::budget::Refusal>()).is_some() => "refusal",
            Err(_) => "failed",
            Ok(wrong) if wrong.is_empty() => "match",
            Ok(_) => "mismatch",
        };
    }
    let wrong = verify(&dest, N, &content, &kv, &budget)
        .await
        .unwrap_or_else(|e| panic!("{id}: the verifier failed: {e}"));
    eprintln!("{id}: {wrong:?}");
    if wrong.is_empty() { "match" } else { "mismatch" }
}

#[test]
#[ignore = "the F5 verifier bridge's entry: SKEG_F5_BRIDGE_CASES=<cases.json> SKEG_F5_BRIDGE_OUT=<out.json> [SKEG_F5_BRIDGE_WINDOW=<records>] cargo test -p skeg-server --features failpoints --lib convert::copy::verifier_bridge_tests::verifier_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn verifier_bridge_cases() {
    let manifest: Value = serde_json::from_slice(&std::fs::read(std::env::var(CASES).expect(CASES)).unwrap()).unwrap();
    let cases = manifest["cases"].as_array().expect("a cases array");
    let _windows = std::env::var(WINDOW).ok().map(|w| super::verify_fault_tests::Windows::of(w.parse().expect("a window of records")));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    let mut results = Vec::with_capacity(cases.len());
    for case in cases {
        let physical = manifest["physical"].get(case["id"].as_str().unwrap()).map_or(&[][..], |p| p.as_array().unwrap().as_slice());
        let fault = manifest["faults"].get(case["id"].as_str().unwrap());
        let outcome = rt.block_on(run_case(case, physical, fault));
        results.push(json!({"id": case["id"], "outcome": outcome}));
    }
    let out = json!({"results": results, "end": {"complete": true, "count": cases.len()}});
    std::fs::write(std::env::var(OUT).expect(OUT), serde_json::to_vec(&out).unwrap()).unwrap();
}
