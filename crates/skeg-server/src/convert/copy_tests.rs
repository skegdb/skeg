use std::path::{Path, PathBuf};

use serde_json::Value;

use super::*;
use crate::convert::{create_destination, lock_source, test_store};
use skeg_core::keyspace::stored;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}"))
}

fn unpack(tgz: &str) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let st = std::process::Command::new("tar").arg("-xzf").arg(fixture(tgz)).arg("-C").arg(d.path()).status().unwrap();
    assert!(st.success());
    d
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Convert `data` into `out`, the row conversion only (no publication).
async fn converted(data: &Path, out: &Path) -> Converted {
    let locks = lock_source(data).unwrap();
    let dest = create_destination(&locks, out).unwrap();
    convert(&locks, &dest, PrefixedKeys::Undeclared, &crate::convert::budget::test_budget(), Writer::Materialised).await.unwrap()
}

/// The destination as the store serves it: rows by bits, payloads, GETs.
struct Served {
    s: ShardSet,
}

impl Served {
    fn open(out: &Path, n: usize) -> Self {
        Self { s: ShardSet::open_for_conversion(out, n, true, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap() }
    }

    async fn row(&self, name: &str, id: u64) -> Option<Vec<u32>> {
        self.s.vget(name, id).await.unwrap().map(|v| v.iter().map(|x| x.to_bits()).collect())
    }

    async fn payloads(&self) -> BTreeMap<(String, u64), Option<Vec<u8>>> {
        let mut out = BTreeMap::new();
        for shard in self.s.contents().await.unwrap() {
            for ix in shard.indexes {
                for (id, _, p) in ix.rows {
                    out.insert((ix.name.clone(), id), p.map(|b| b.to_vec()));
                }
            }
        }
        out
    }
}

/// The 0.7.2 store: 200 rows with payloads folded, ids 0..50 overwritten,
/// 50..70 deleted, 200..230 added to the delta and 200..210 overwritten
/// there, one plain KV key - each row's vector and payload known from its
/// history.
fn history_072(id: u64) -> Option<(Vec<u32>, Vec<u8>)> {
    let (generation, tag) = match id {
        0..50 => (1.0, "b"),
        70..200 => (0.0, "a"),
        200..210 => (3.0, "d"),
        210..230 => (2.0, "c"),
        _ => return None,
    };
    let x = id as f64;
    let v = [1.0f32, (x * 1e-3) as f32, (generation + 0.01 * (id % 7) as f64) as f32, 0.5];
    Some((v.iter().map(|f| f.to_bits()).collect(), format!("tag={tag} n={id}").into_bytes()))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_written_by_072_is_carried_and_verified() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let Converted::Verified(carried) = converted(&src.path().join("data"), &to).await else {
        panic!("not verified");
    };
    assert_eq!((carried.indexes, carried.rows, carried.payloads), (1, 210, 210));
    let served = Served::open(&to, 8);
    let payloads = served.payloads().await;
    for id in 0..240 {
        let want = history_072(id);
        assert_eq!(served.row("docs", id).await, want.as_ref().map(|w| w.0.clone()), "row {id}");
        assert_eq!(payloads.get(&("docs".to_owned(), id)).cloned(), want.map(|w| Some(w.1)), "payload {id}");
    }
    assert_eq!(served.s.get(&stored(0, b"plain-key")).await.unwrap().as_deref(), Some(&b"plain-value"[..]));
    served.s.shutdown().await.unwrap();
}

/// The stores with a known history hold one record no store can classify
/// (Da3: keyed like the payload of a deleted row, on its shard): INCOMPLETE,
/// saying so, and nothing written.
#[tokio::test(flavor = "multi_thread")]
async fn an_undecidable_record_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    for store in ["store-0.7.2-history", "store-0.7.0-history"] {
        let src = unpack(&format!("{store}.tgz"));
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("converted");
        let Converted::Incomplete(why) = converted(&src.path().join("data"), &to).await else {
            panic!("{store}: not incomplete");
        };
        let h: Value = serde_json::from_slice(&std::fs::read(fixture(&format!("{store}.history.json"))).unwrap()).unwrap();
        let da3 = h["collisions"]["Da3"].as_u64().unwrap();
        assert_eq!(why.len(), 1, "{store}: {why:?}");
        assert!(why[0].contains(&format!("row {da3} of docs")) && why[0].contains("not live"), "{store}: {why:?}");
        let written: Vec<_> = std::fs::read_dir(&to).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert!(!written.iter().any(|n| n.to_string_lossy().starts_with("shard-")), "{store}: written {written:?}");
    }
}

/// The same stores with the undecidable record taken out of the copy: every
/// row by bits, every payload, every KV record a GET reached - blob-shaped
/// ones included - as the history says.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_with_a_known_history_is_carried_as_its_history_says() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    for store in ["store-0.7.2-history", "store-0.7.0-history"] {
        let src = unpack(&format!("{store}.tgz"));
        let data = src.path().join("data");
        let e: Value = serde_json::from_slice(&std::fs::read(fixture(&format!("{store}.expected.json"))).unwrap()).unwrap();
        let records = e["records"].as_array().unwrap();
        let da3 = records.iter().find(|r| r["ambiguous"] == true).unwrap();
        {
            let shard = data.join(format!("shard-{}", da3["shard"].as_u64().unwrap()));
            let vlog = skeg_core::vlog::VLog::open(&shard).await.unwrap();
            assert!(vlog.del(&unhex(da3["key"].as_str().unwrap()), skeg_core::Durability::Kernel).await.unwrap());
            vlog.flush().await.unwrap();
        }
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("converted");
        let carried = match converted(&data, &to).await {
            Converted::Verified(c) => c,
            Converted::Incomplete(why) => panic!("{store}: {why:?}"),
            Converted::OutOfBudget(r) => panic!("{store}: {r}"),
        };
        let served = Served::open(&to, 8);
        let payloads = served.payloads().await;
        let mut rows = 0;
        for (name, ids) in e["rows"].as_object().unwrap() {
            for (id, row) in ids.as_object().unwrap() {
                let id: u64 = id.parse().unwrap();
                let want = row["logical"]["vector"].as_str().map(|h| {
                    unhex(h).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>()
                });
                rows += usize::from(want.is_some());
                assert_eq!(served.row(name, id).await, want, "{store} {name} {id}");
                let payload = row["logical"]["payload"].as_str().map(unhex);
                let held = payloads.get(&(name.clone(), id)).cloned().flatten();
                assert_eq!(held, payload, "{store} {name} {id}: payload");
            }
        }
        assert_eq!(carried.rows, rows, "{store}");
        let mut kv = 0;
        for r in records.iter().filter(|r| r["served_by_get"] == true && r["ambiguous"] != true) {
            let key = unhex(r["key"].as_str().unwrap());
            let value = unhex(r["value"].as_str().unwrap());
            // A 0.7 store with no tenant: every key the anonymous subject's, whole.
            assert_eq!(served.s.get(&stored(0, &key)).await.unwrap().as_deref(), Some(value.as_slice()), "{store}: {}", r["key"]);
            kv += 1;
        }
        assert_eq!(carried.kv, kv, "{store}");
        // Blob-shaped records were there and GET read them; the anonymous
        // subject's whole keys now, none of them in the reserved window.
        let blob_shaped = records
            .iter()
            .filter(|r| r["served_by_get"] == true && r["ambiguous"] != true)
            .filter(|r| crate::shard::is_reserved_key(&unhex(r["key"].as_str().unwrap())))
            .count();
        assert!(blob_shaped > 0, "{store}: no blob-shaped record to carry");
        assert_eq!(carried.reserved_kv, 0, "{store}: anonymous history in the reserved window");
        served.s.shutdown().await.unwrap();
    }
}

/// The verification reads the destination back and does not trust the
/// write: each wrong thing a write could leave is caught.
#[tokio::test(flavor = "multi_thread")]
async fn the_verification_catches_a_destination_that_is_not_the_source() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    type Tamper = fn(&ShardSet) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>>;
    let tampers: [(&str, Tamper); 7] = [
        ("a key too many", |s| Box::pin(async move { s.set_converted(Bytes::from(stored(0, b"extra")), Bytes::from_static(b"x"), s.test_credit(1 << 20)).await.unwrap() })),
        ("a row too many, without a payload", |s| {
            Box::pin(async move { s.vset("docs", 9_999, vec![1.0, 0.0, 0.0, 0.0], 0, None, None).await.unwrap() })
        }),
        ("a KV value changed", |s| {
            Box::pin(async move { s.set_converted(Bytes::from(stored(0, b"plain-key")), Bytes::from_static(b"other"), s.test_credit(1 << 20)).await.unwrap() })
        }),
        ("a row one ulp off", |s| {
            Box::pin(async move {
                let (v, p) = history_072(100).unwrap();
                let mut f: Vec<f32> = v.iter().map(|b| f32::from_bits(*b)).collect();
                f[1] = f32::from_bits(f[1].to_bits() + 1);
                s.vset("docs", 100, f, 0, None, Some(Bytes::from(p))).await.unwrap();
            })
        }),
        ("+0.0 for -0.0", |s| {
            Box::pin(async move {
                let (v, p) = history_072(101).unwrap();
                let mut f: Vec<f32> = v.iter().map(|b| f32::from_bits(*b)).collect();
                f[3] = 0.0;
                s.vset("docs", 101, f, 0, None, Some(Bytes::from(p))).await.unwrap();
            })
        }),
        ("a row deleted", |s| Box::pin(async move { assert!(s.vdel("docs", 102, 0).await.unwrap()) })),
        ("a payload changed", |s| {
            Box::pin(async move {
                let (v, _) = history_072(103).unwrap();
                let f: Vec<f32> = v.iter().map(|b| f32::from_bits(*b)).collect();
                s.vset("docs", 103, f, 0, None, Some(Bytes::from_static(b"tag=z"))).await.unwrap();
            })
        }),
    ];
    for (what, tamper) in tampers {
        let src = unpack("store-0.7.2.tgz");
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("converted");
        let locks = lock_source(&src.path().join("data")).unwrap();
        let dest = create_destination(&locks, &to).unwrap();
        let mut content = match read_source(&locks).await.unwrap() {
            Ok(c) => c,
            Err(why) => panic!("{why:?}"),
        };
        if what == "+0.0 for -0.0" {
            // The source as if row 101 held -0.0: the write carries it, the
            // tamper puts +0.0 back.
            content.indexes.get_mut("docs").unwrap().rows.get_mut(&101).unwrap()[3] = (-0.0f32).to_bits();
        }
        let (kv, _) = destination_kv(&content, PrefixedKeys::Undeclared).unwrap();
        write(&locks, &dest, 8, &content, &kv, &crate::convert::budget::test_budget(), Writer::Materialised, PrefixedKeys::Undeclared).await.unwrap();
        assert!(verify(&dest, 8, &content, &kv, &crate::convert::budget::test_budget()).await.unwrap().is_empty(), "{what}: the untampered write");
        let s = ShardSet::open_for_conversion(&to, 8, false, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap();
        tamper(&s).await;
        s.shutdown().await.unwrap();
        let wrong = verify(&dest, 8, &content, &kv, &crate::convert::budget::test_budget()).await.unwrap();
        assert!(!wrong.is_empty(), "{what}: not caught");
    }
}

/// A record on a shard its key does not route to: no read of 0.7 reaches it,
/// so the conversion cannot say what it is.
#[tokio::test(flavor = "multi_thread")]
async fn a_record_no_read_reaches_leaves_the_conversion_incomplete() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let data = src.path().join("data");
    let key = b"misplaced".to_vec();
    let wrong = (shard_for(&key, 8) + 1) % 8;
    {
        let vlog = skeg_core::vlog::VLog::open(&data.join(format!("shard-{wrong}"))).await.unwrap();
        vlog.set(&key, b"v", skeg_core::Durability::Kernel).await.unwrap();
        vlog.flush().await.unwrap();
    }
    let out = tempfile::TempDir::new().unwrap();
    let Converted::Incomplete(why) = converted(&data, &out.path().join("converted")).await else {
        panic!("not incomplete");
    };
    assert_eq!(why.len(), 1, "{why:?}");
    assert!(why[0].contains(&format!("shard-{wrong}")) && why[0].contains("no GET reaches"), "{why:?}");
}

/// The records a conversion carries into the reserved namespace stay user
/// data: no writable open of the destination collects them, the converted
/// indexes' certified namespaces notwithstanding.
#[tokio::test(flavor = "multi_thread")]
async fn imported_reserved_records_survive_the_destinations_opens() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let store = "store-0.7.2-history";
    let src = unpack(&format!("{store}.tgz"));
    let data = src.path().join("data");
    let e: Value = serde_json::from_slice(&std::fs::read(fixture(&format!("{store}.expected.json"))).unwrap()).unwrap();
    let records = e["records"].as_array().unwrap();
    let da3 = records.iter().find(|r| r["ambiguous"] == true).unwrap();
    {
        let shard = data.join(format!("shard-{}", da3["shard"].as_u64().unwrap()));
        let vlog = skeg_core::vlog::VLog::open(&shard).await.unwrap();
        vlog.del(&unhex(da3["key"].as_str().unwrap()), skeg_core::Durability::Kernel).await.unwrap();
        vlog.flush().await.unwrap();
    }
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    assert!(matches!(converted(&data, &to).await, Converted::Verified(_)));
    let reserved: Vec<(Vec<u8>, Vec<u8>)> = records
        .iter()
        .filter(|r| r["served_by_get"] == true && r["ambiguous"] != true)
        .map(|r| (unhex(r["key"].as_str().unwrap()), unhex(r["value"].as_str().unwrap())))
        .filter(|(k, _)| crate::shard::is_reserved_key(k))
        .collect();
    assert!(!reserved.is_empty());
    for round in 0..2 {
        let s = ShardSet::open_for_conversion(&to, 8, false, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap();
        for (k, v) in &reserved {
            assert_eq!(s.get(&stored(0, k)).await.unwrap().as_deref(), Some(v.as_slice()), "writable open {round}");
        }
        s.shutdown().await.unwrap();
    }
}

/// A 0.7 store of one shard holding `a`, `b`, `c` in that order and no
/// snapshot, `b` damaged by `damage` on the segment's bytes: what recovery
/// does with it is not what the source holds.
async fn damaged_log(root: &Path, damage: impl FnOnce(&mut Vec<u8>, usize, usize)) {
    test_store::write(root, 1, &[]);
    let records: Vec<(Vec<u8>, Vec<u8>)> =
        ["a", "b", "c"].iter().map(|k| (k.as_bytes().to_vec(), format!("value of {k} ").repeat(8).into_bytes())).collect();
    test_store::put(root, 0, &records).await;
    let shard = root.join("shard-0");
    let _ = std::fs::remove_file(shard.join("index.snapshot"));
    let seg = shard.join("0000000000.seg");
    let mut bytes = std::fs::read(&seg).unwrap();
    let find = |v: &[u8]| bytes.windows(v.len()).position(|w| w == v).unwrap();
    let (b, c) = (find(&records[1].1), find(&records[2].1));
    damage(&mut bytes, b, c);
    std::fs::write(&seg, bytes).unwrap();
}

async fn outcome_of(root: &Path) -> Converted {
    let out = tempfile::TempDir::new().unwrap();
    converted(root, &out.path().join("converted")).await
}

/// A valid record, a damaged one, another valid one: recovery stops at the
/// damage and the third is not read. Never VERIFIED.
#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_record_before_valid_ones_leaves_the_conversion_incomplete() {
    let src = tempfile::TempDir::new().unwrap();
    damaged_log(src.path(), |bytes, b, _| bytes[b + 3] ^= 0x40).await;
    match outcome_of(src.path()).await {
        Converted::Incomplete(why) => {
            assert!(why.iter().any(|w| w.contains("shard-0") && w.contains("damaged")), "{why:?}");
        }
        Converted::Verified(c) => panic!("verified with {} records", c.kv),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

/// The last record unreadable, zeros after it: a write that did not finish
/// or damage, and the log cannot say which. Never VERIFIED.
#[tokio::test(flavor = "multi_thread")]
async fn an_unreadable_last_record_leaves_the_conversion_incomplete() {
    let src = tempfile::TempDir::new().unwrap();
    damaged_log(src.path(), |bytes, _, c| bytes[c + 3] ^= 0x40).await;
    match outcome_of(src.path()).await {
        Converted::Incomplete(why) => {
            assert!(why.iter().any(|w| w.contains("shard-0") && w.contains("indeterminate")), "{why:?}");
        }
        Converted::Verified(c) => panic!("verified with {} records", c.kv),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

/// The floor's key tables are the destination's, shard by shard: a record on
/// the shard its key routes to, a payload blob on its row's.
#[test]
fn the_floor_counts_each_key_on_the_shard_that_will_hold_it() {
    const N: usize = 4;
    let mut content = SourceContent::default();
    let kv: BTreeMap<Vec<u8>, Vec<u8>> = (0..40u32).map(|i| (format!("k{i}").into_bytes(), b"v".to_vec())).collect();
    for id in 0..30u64 {
        content.payloads.insert(("docs".to_owned(), id), b"p".to_vec());
    }
    let (_, tables) = floor_of(&content, &kv, N).unwrap();
    let mut want = vec![crate::convert::budget::KeyTable::default(); N];
    for k in kv.keys() {
        let t = &mut want[shard_for(k, N)];
        t.keys += 1;
        t.key_bytes += k.len() as u64;
    }
    for id in 0..30u64 {
        let t = &mut want[shard_for(&id.to_le_bytes(), N)];
        t.keys += 1;
        t.key_bytes += (16 + 3 + 16 + 8 + 8 + "docs".len()) as u64;
    }
    assert_eq!(tables, want);
}
