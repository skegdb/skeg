// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The final verifier's bridge to an external case bank: each concrete case
//! names what the destination should hold (`expected`) and what it holds
//! (`actual`), as records with explicit shards. The expected side is written
//! as the source a conversion reads - its indexes legacy or current, its rows
//! and their payloads, its records under the anonymous owner's keys - and the
//! actual side into a real destination of three shards, each record on its
//! own shard, read back and checked against the case before
//! [`verify_streamed`] runs against the source. A case either cannot be built
//! for, or one the verification fails on, stops the run: the bridge is
//! inconclusive, never a result.
//!
//! A fault case cuts the destination's enumeration at the position its
//! manifest names, by a failpoint; its outcome is the run's, never a verdict.

use std::collections::BTreeMap;

use bytes::Bytes;
use serde_json::{Value, json};

use super::*;
use crate::convert::{create_destination, lock_reopened, test_store};

const CASES: &str = "SKEG_VERIFIER_BRIDGE_CASES";
const OUT: &str = "SKEG_VERIFIER_BRIDGE_OUT";
/// Records per window of the destination's enumeration, when set.
const WINDOW: &str = "SKEG_VERIFIER_BRIDGE_WINDOW";
const N: usize = 3;

fn unhex(h: &str) -> Vec<u8> {
    (0..h.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&h[i..i + 2], 16).expect("lowercase hex"))
        .collect()
}

fn field<'a>(r: &'a Value, k: &str) -> &'a Value {
    r.get(k)
        .unwrap_or_else(|| panic!("a record without {k}: {r}"))
}

fn u64_of(r: &Value, k: &str) -> u64 {
    field(r, k)
        .as_u64()
        .unwrap_or_else(|| panic!("{k} is not a u64: {r}"))
}

fn shard_of(r: &Value) -> usize {
    usize::try_from(u64_of(r, "shard")).unwrap()
}

/// A u128 generation: JSON numbers past u64 come as text of their digits.
fn generation(r: &Value) -> Option<u128> {
    match field(r, "generation") {
        Value::Null => None,
        g => Some(
            g.to_string()
                .parse()
                .unwrap_or_else(|_| panic!("a generation not understood: {r}")),
        ),
    }
}

fn words(r: &Value) -> Vec<u32> {
    field(r, "vector")
        .as_array()
        .unwrap()
        .iter()
        .map(|w| u32::try_from(w.as_u64().unwrap()).unwrap())
        .collect()
}

fn payload(r: &Value) -> Option<Vec<u8>> {
    field(r, "payload").as_str().map(unhex)
}

fn of<'a>(records: &'a [Value], kind: &'a str) -> impl Iterator<Item = &'a Value> {
    records.iter().filter(move |r| r["kind"] == kind)
}

/// The expected side written under `root` as the source a conversion reads:
/// each shard's registry naming the indexes the case declares there, a legacy
/// index's base or a current one's log (each row at its version, its payload
/// a blob or cleared), each payload under its 0.7 key or the 0.8 blob of its
/// row's version on the row's shard, and each record under the source key the
/// anonymous owner's destination key is made from - but the copies of payloads
/// a GET reaches (`copies`), which are those payloads' own keys.
async fn write_source(root: &std::path::Path, expected: &[Value], copies: &[Vec<u8>]) {
    use crate::convert::source072::plan::replay_bridge_tests::current_index;
    let mut dims: BTreeMap<String, u32> = BTreeMap::new();
    for r in of(expected, "row") {
        dims.entry(field(r, "name").as_str().unwrap().to_owned())
            .or_insert(u32::try_from(words(r).len()).unwrap());
    }
    let generations: BTreeMap<String, u128> = of(expected, "index")
        .map(|ix| {
            (
                field(ix, "name").as_str().unwrap().to_owned(),
                generation(ix).unwrap_or(0),
            )
        })
        .collect();
    let mut puts: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); N];
    #[allow(clippy::needless_range_loop)] // `s` is the shard, named in paths and checks
    for s in 0..N {
        let dir = root.join(format!("shard-{s}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(skeg_platform::LOCK_FILE), b"").unwrap();
        let declared: Vec<&str> = of(expected, "index")
            .filter(|ix| shard_of(ix) == s)
            .map(|ix| field(ix, "name").as_str().unwrap())
            .collect();
        let mut reg = b"SVI3".to_vec();
        reg.extend_from_slice(&(declared.len() as u32).to_le_bytes());
        for name in &declared {
            let (dim, g) = (dims.get(*name).copied().unwrap_or(4), generations[*name]);
            reg.extend_from_slice(&(name.len() as u16).to_le_bytes());
            reg.extend_from_slice(name.as_bytes());
            reg.extend_from_slice(&dim.to_le_bytes());
            reg.push(1);
            reg.extend_from_slice(&g.to_le_bytes());
            let rows: Vec<&Value> = of(expected, "row")
                .filter(|r| shard_of(r) == s && field(r, "name").as_str() == Some(*name))
                .collect();
            let idir = dir.join(format!("vindex-{name}"));
            if g == 0 {
                let base: Vec<(u64, Vec<f32>)> = rows
                    .iter()
                    .map(|r| {
                        (
                            u64_of(r, "id"),
                            words(r).into_iter().map(f32::from_bits).collect(),
                        )
                    })
                    .collect();
                test_store::legacy_index(&idir, dim, &base);
                for r in &rows {
                    if let Some(p) = payload(r) {
                        puts[s].push((test_store::payload_key(name, u64_of(r, "id")), p));
                    }
                }
            } else {
                let mut wal = Vec::new();
                for r in &rows {
                    let (id, version) = (u64_of(r, "id"), u64_of(r, "version"));
                    let reference = match payload(r) {
                        Some(p) => {
                            puts[s].push((
                                crate::shard::payload_blob_key(
                                    0,
                                    crate::shard::IndexGeneration::new(g),
                                    name,
                                    id,
                                    version,
                                ),
                                p,
                            ));
                            json!(["blob", version])
                        }
                        None => json!("cleared"),
                    };
                    wal.push(json!(["insert", id, version, reference, words(r)]));
                }
                current_index(&idir, &json!({ "dim": dim, "layers": [[]], "wal": wal }));
            }
        }
        std::fs::write(dir.join("vindexes.registry"), reg).unwrap();
    }
    for r in of(expected, "kv") {
        let key = unhex(field(r, "key").as_str().unwrap());
        let (owner, source) = key.split_at(skeg_core::keyspace::OWNER_LEN.min(key.len()));
        assert!(
            owner.len() == skeg_core::keyspace::OWNER_LEN && owner.iter().all(|b| *b == 0),
            "{r}: not the anonymous owner's key"
        );
        if copies.contains(&source.to_vec()) {
            continue;
        }
        puts[shard_for(source, N)]
            .push((source.to_vec(), unhex(field(r, "value").as_str().unwrap())));
    }
    for (s, records) in puts.iter().enumerate() {
        test_store::put_within(root, s, records, 1 << 20).await;
    }
}

/// The actual side written into `s`, each record on its own shard, but for
/// the records `raw` writes straight into a shard's log.
async fn build(
    s: &ShardSet,
    actual: &[Value],
    dims: &BTreeMap<String, u32>,
    raw: &[(usize, Vec<u8>)],
) {
    for ix in of(actual, "index") {
        let name = field(ix, "name").as_str().unwrap();
        let dim = dims.get(name).copied().unwrap_or(4) as usize;
        let g = generation(ix).expect("an observed generation");
        s.create_index_on(shard_of(ix), name, dim, DEFAULT_KIND, g)
            .await
            .unwrap_or_else(|e| panic!("creating {ix}: {e:?}"));
    }
    for r in of(actual, "row") {
        let vector = words(r).into_iter().map(f32::from_bits).collect();
        s.vset_converted_on(
            shard_of(r),
            field(r, "name").as_str().unwrap(),
            u64_of(r, "id"),
            vector,
            Some(u64_of(r, "version")),
            payload(r).map(Bytes::from),
        )
        .await
        .unwrap_or_else(|e| panic!("writing {r}: {e:?}"));
    }
    for r in of(actual, "kv") {
        let (k, v) = (
            unhex(field(r, "key").as_str().unwrap()),
            unhex(field(r, "value").as_str().unwrap()),
        );
        if raw.contains(&(shard_of(r), k.clone())) {
            continue;
        }
        s.set_converted_on(shard_of(r), Bytes::from(k), Bytes::from(v))
            .await
            .unwrap_or_else(|e| panic!("writing {r}: {e:?}"));
    }
}

/// What the built destination holds is the actual side, shard by shard:
/// its index declarations with their generations, its rows with version and
/// payload, and its keys: its records and its rows' payload blobs.
async fn check_built(s: &ShardSet, actual: &[Value]) -> Vec<(usize, usize)> {
    type Shard = (
        BTreeMap<String, u128>,
        BTreeMap<(String, u64), (u64, Option<Vec<u8>>)>,
        std::collections::BTreeSet<Vec<u8>>,
    );
    let mut want: Vec<Shard> = (0..N).map(|_| Default::default()).collect();
    for ix in of(actual, "index") {
        want[shard_of(ix)].0.insert(
            field(ix, "name").as_str().unwrap().to_owned(),
            generation(ix).unwrap(),
        );
    }
    for r in of(actual, "row") {
        let (at, name, id, version) = (
            shard_of(r),
            field(r, "name").as_str().unwrap(),
            u64_of(r, "id"),
            u64_of(r, "version"),
        );
        if payload(r).is_some() {
            let g = want[at].0[name];
            want[at].2.insert(crate::shard::payload_blob_key(
                0,
                crate::shard::IndexGeneration::new(g),
                name,
                id,
                version,
            ));
        }
        want[at]
            .1
            .insert((name.to_owned(), id), (version, payload(r)));
    }
    for r in of(actual, "kv") {
        want[shard_of(r)]
            .2
            .insert(unhex(field(r, "key").as_str().unwrap()));
    }
    let held = s
        .contents()
        .await
        .expect("the built destination's contents");
    for (at, (shard, want)) in held.iter().zip(&want).enumerate() {
        let declared: BTreeMap<String, u128> = shard
            .indexes
            .iter()
            .map(|ix| (ix.name.clone(), ix.generation))
            .collect();
        let rows: BTreeMap<(String, u64), (u64, Option<Vec<u8>>)> = shard
            .indexes
            .iter()
            .flat_map(|ix| {
                ix.rows.iter().map(move |(id, v, p)| {
                    ((ix.name.clone(), *id), (*v, p.as_ref().map(|p| p.to_vec())))
                })
            })
            .collect();
        let records: std::collections::BTreeSet<Vec<u8>> = shard.keys.iter().cloned().collect();
        assert_eq!(
            (&declared, &rows, &records),
            (&want.0, &want.1, &want.2),
            "shard-{at} is not the case's actual side"
        );
    }
    held.iter()
        .map(|sh| {
            (
                sh.keys.len(),
                sh.indexes.iter().map(|ix| ix.rows.len()).sum(),
            )
        })
        .collect()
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
            let (at, &c) = counts
                .iter()
                .enumerate()
                .max_by_key(|(_, c)| total(**c))
                .unwrap();
            assert!(
                total(c) > 1,
                "no shard with records to cut between: {counts:?}"
            );
            (at, total(c) / 2)
        }
        p => panic!("a fault position not understood: {p}"),
    };
    format!("{}:{k}", to.join(format!("shard-{shard}")).display())
}

fn failpoint(name: &str) -> crate::failpoint::WriteFailpoint {
    use crate::failpoint::WriteFailpoint::{
        VerifyEnumerationError, VerifyEnumerationInterrupted, VerifyEnumerationRefused,
    };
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
        assert_eq!(
            key,
            crate::shard::payload_blob_key(
                0,
                g,
                field(b, "name").as_str().unwrap(),
                u64_of(b, "id"),
                u64_of(b, "version")
            ),
            "{op}: not the engine's blob key"
        );
        let r = of(actual, "kv")
            .find(|r| {
                shard_of(r) == shard_of(op) && unhex(field(r, "key").as_str().unwrap()) == key
            })
            .unwrap_or_else(|| panic!("{op}: no actual record of the blob"));
        let vlog = skeg_core::vlog::VLog::open(&to.join(format!("shard-{}", shard_of(op))))
            .await
            .unwrap();
        vlog.set(
            &key,
            &unhex(field(r, "value").as_str().unwrap()),
            skeg_core::Durability::Kernel,
        )
        .await
        .unwrap();
        vlog.flush().await.unwrap();
    }
}

/// A content case's outcome is match or mismatch; a fault case's is the
/// run's: `refusal` for the typed refusal `convert` ends out of budget,
/// `failed` for any other error. A verdict from a cut enumeration is the
/// outcome a fault case must never have.
async fn run_case(
    case: &Value,
    physical: &[Value],
    fault: Option<&Value>,
    copies: &[Vec<u8>],
) -> &'static str {
    let id = case["id"].as_str().unwrap();
    assert_eq!(
        case["failure"].is_null(),
        fault.is_none(),
        "{id}: a fault case without its product fault, or the reverse"
    );
    let expected: Vec<Value> = case["expected"].as_array().unwrap().clone();
    let actual: Vec<Value> = case["actual"].as_array().unwrap().clone();
    let src = tempfile::TempDir::new().unwrap();
    write_source(src.path(), &expected, copies).await;
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    // The expected side's placement, from the reference routing, is the engine's.
    for r in of(&expected, "row") {
        assert_eq!(
            shard_of(r),
            shard_for(&u64_of(r, "id").to_le_bytes(), N),
            "{id}: an expected row the routing puts elsewhere"
        );
    }
    for r in of(&expected, "kv") {
        assert_eq!(
            shard_of(r),
            shard_for(&unhex(field(r, "key").as_str().unwrap()), N),
            "{id}: an expected record the routing puts elsewhere"
        );
    }
    let mut dims: BTreeMap<String, u32> = BTreeMap::new();
    for r in of(&expected, "row").chain(of(&actual, "row")) {
        dims.entry(field(r, "name").as_str().unwrap().to_owned())
            .or_insert(u32::try_from(words(r).len()).unwrap());
    }
    let raw: Vec<(usize, Vec<u8>)> = physical
        .iter()
        .map(|op| (shard_of(op), unhex(field(op, "key").as_str().unwrap())))
        .collect();
    // Read back read-only, as `verify` opens it: a legacy index refuses a writer.
    let open = |read_only| {
        ShardSet::open_for_conversion(
            &to,
            N,
            read_only,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
        .unwrap()
    };
    let s = open(false);
    build(&s, &actual, &dims, &raw).await;
    s.shutdown().await.unwrap();
    write_raw(&to, &actual, physical).await;
    let s = open(true);
    let counts = check_built(&s, &actual).await;
    s.shutdown().await.unwrap();
    let budget = crate::convert::budget::test_budget();
    if let Some(f) = fault {
        let (fp, key) = (
            failpoint(field(f, "failpoint").as_str().unwrap()),
            fault_key(&to, field(f, "position").as_str().unwrap(), &counts),
        );
        let armed = super::verify_fault_tests::Armed::new(fp, key.clone());
        let r = verify_streamed(&locks, &dest, N, PrefixedKeys::Undeclared, &budget).await;
        assert!(armed.fired(), "{id}: {fp:?} at {key} never reached");
        drop(armed);
        eprintln!("{id}: {fp:?} at {key}: {r:?}");
        return match r {
            Err(e)
                if e.get_ref()
                    .and_then(|inner| inner.downcast_ref::<crate::convert::budget::Refusal>())
                    .is_some() =>
            {
                "refusal"
            }
            Err(_) => "failed",
            Ok(wrong) if wrong.is_empty() => "match",
            Ok(_) => "mismatch",
        };
    }
    let wrong = verify_streamed(&locks, &dest, N, PrefixedKeys::Undeclared, &budget)
        .await
        .unwrap_or_else(|e| panic!("{id}: the verifier failed: {e}"));
    eprintln!("{id}: {wrong:?}");
    if wrong.is_empty() {
        "match"
    } else {
        "mismatch"
    }
}

#[test]
#[ignore = "the verifier bridge's entry: SKEG_VERIFIER_BRIDGE_CASES=<cases.json> SKEG_VERIFIER_BRIDGE_OUT=<out.json> [SKEG_VERIFIER_BRIDGE_WINDOW=<records>] cargo test -p skeg-server --features failpoints --lib convert::copy::verifier_bridge_tests::verifier_bridge_cases -- --exact --include-ignored --nocapture --test-threads=1"]
fn verifier_bridge_cases() {
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(std::env::var(CASES).expect(CASES)).unwrap())
            .unwrap();
    let cases = manifest["cases"].as_array().expect("a cases array");
    let _windows = std::env::var(WINDOW)
        .ok()
        .map(|w| super::verify_fault_tests::Windows::of(w.parse().expect("a window of records")));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut results = Vec::with_capacity(cases.len());
    for case in cases {
        let physical = manifest["physical"]
            .get(case["id"].as_str().unwrap())
            .map_or(&[][..], |p| p.as_array().unwrap().as_slice());
        let fault = manifest["faults"].get(case["id"].as_str().unwrap());
        let copies: Vec<Vec<u8>> = manifest["payload_copies"]
            .get(case["id"].as_str().unwrap())
            .map_or(Vec::new(), |c| {
                c.as_array()
                    .unwrap()
                    .iter()
                    .map(|k| unhex(k.as_str().unwrap())[skeg_core::keyspace::OWNER_LEN..].to_vec())
                    .collect()
            });
        let outcome = rt.block_on(run_case(case, physical, fault, &copies));
        results.push(json!({"id": case["id"], "outcome": outcome}));
    }
    let out = json!({"results": results, "end": {"complete": true, "count": cases.len()}});
    std::fs::write(
        std::env::var(OUT).expect(OUT),
        serde_json::to_vec(&out).unwrap(),
    )
    .unwrap();
}
