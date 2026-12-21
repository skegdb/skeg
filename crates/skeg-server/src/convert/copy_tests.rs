// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The conversion's copy step, proved by serving what it wrote from the 0.7
//! store fixtures.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::*;
use crate::convert::{create_destination, lock_reopened, lock_source, test_store};
use skeg_core::keyspace::stored;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}"))
}

pub(super) fn unpack(tgz: &str) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let st = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(fixture(tgz))
        .arg("-C")
        .arg(d.path())
        .status()
        .unwrap();
    assert!(st.success());
    d
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Convert `data` into `out`, the row conversion only (no publication).
async fn converted(data: &Path, out: &Path) -> Converted {
    let locks = lock_reopened(data).unwrap();
    let dest = create_destination(&locks, out).unwrap();
    convert(
        &locks,
        &dest,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap()
}

/// The destination as the store serves it: rows by bits, payloads, GETs.
struct Served {
    s: ShardSet,
}

impl Served {
    fn open(out: &Path, n: usize) -> Self {
        Self {
            s: ShardSet::open_for_conversion(
                out,
                n,
                true,
                crate::memory::MemoryGovernor::unlimited_for_tests(),
            )
            .unwrap(),
        }
    }

    async fn row(&self, name: &str, id: u64) -> Option<Vec<u32>> {
        self.s
            .vget(name, id)
            .await
            .unwrap()
            .map(|v| v.iter().map(|x| x.to_bits()).collect())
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
    let v = [
        1.0f32,
        (x * 1e-3) as f32,
        (generation + 0.01 * (id % 7) as f64) as f32,
        0.5,
    ];
    Some((
        v.iter().map(|f| f.to_bits()).collect(),
        format!("tag={tag} n={id}").into_bytes(),
    ))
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
    assert_eq!(
        (carried.indexes, carried.rows, carried.payloads),
        (1, 210, 210)
    );
    let served = Served::open(&to, 8);
    let payloads = served.payloads().await;
    for id in 0..240 {
        let want = history_072(id);
        assert_eq!(
            served.row("docs", id).await,
            want.as_ref().map(|w| w.0.clone()),
            "row {id}"
        );
        assert_eq!(
            payloads.get(&("docs".to_owned(), id)).cloned(),
            want.map(|w| Some(w.1)),
            "payload {id}"
        );
    }
    assert_eq!(
        served
            .s
            .get(&stored(0, b"plain-key"))
            .await
            .unwrap()
            .as_deref(),
        Some(&b"plain-value"[..])
    );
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
        let h: Value = serde_json::from_slice(
            &std::fs::read(fixture(&format!("{store}.history.json"))).unwrap(),
        )
        .unwrap();
        let da3 = h["collisions"]["Da3"].as_u64().unwrap();
        assert_eq!(why.total, 1, "{store}: {why:?}");
        assert!(
            why.examples[0].contains(&format!("row {da3} of docs"))
                && why.examples[0].contains("not live"),
            "{store}: {why:?}"
        );
        let written: Vec<_> = std::fs::read_dir(&to)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(
            !written
                .iter()
                .any(|n| n.to_string_lossy().starts_with("shard-")),
            "{store}: written {written:?}"
        );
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
        let e: Value = serde_json::from_slice(
            &std::fs::read(fixture(&format!("{store}.expected.json"))).unwrap(),
        )
        .unwrap();
        let records = e["records"].as_array().unwrap();
        let da3 = records.iter().find(|r| r["ambiguous"] == true).unwrap();
        {
            let shard = data.join(format!("shard-{}", da3["shard"].as_u64().unwrap()));
            let vlog = skeg_core::vlog::VLog::open(&shard).await.unwrap();
            assert!(
                vlog.del(
                    &unhex(da3["key"].as_str().unwrap()),
                    skeg_core::Durability::Kernel
                )
                .await
                .unwrap()
            );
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
                    unhex(h)
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<_>>()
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
        for r in records
            .iter()
            .filter(|r| r["served_by_get"] == true && r["ambiguous"] != true)
        {
            let key = unhex(r["key"].as_str().unwrap());
            let value = unhex(r["value"].as_str().unwrap());
            // A 0.7 store with no tenant: every key the anonymous subject's, whole.
            assert_eq!(
                served.s.get(&stored(0, &key)).await.unwrap().as_deref(),
                Some(value.as_slice()),
                "{store}: {}",
                r["key"]
            );
            kv += 1;
        }
        assert_eq!(carried.kv, kv, "{store}");
        // Blob-shaped records were there and GET read them: carried under
        // the anonymous owner, none in the reserved window.
        let blob_shaped = records
            .iter()
            .filter(|r| r["served_by_get"] == true && r["ambiguous"] != true)
            .filter(|r| crate::shard::is_reserved_key(&unhex(r["key"].as_str().unwrap())))
            .count();
        assert!(blob_shaped > 0, "{store}: no blob-shaped record to carry");
        assert_eq!(
            carried.reserved_kv, 0,
            "{store}: anonymous history in the reserved window"
        );
        served.s.shutdown().await.unwrap();
    }
}

/// A carried KV record with a second copy on a shard its key does not route
/// to: GET reads the right one, but the destination holds a key the source
/// does not account for.
#[tokio::test(flavor = "multi_thread")]
async fn the_verification_catches_a_record_also_on_a_shard_its_key_does_not_route_to() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let content = read_source(
        &locks,
        &crate::convert::budget::test_budget(),
        scratch.path(),
    )
    .await
    .unwrap()
    .unwrap();
    let (kv, _) = destination_kv(&content, PrefixedKeys::Undeclared).unwrap();
    write(
        &locks,
        &dest,
        8,
        &crate::convert::budget::test_budget(),
        PrefixedKeys::Undeclared,
        &|_| true,
    )
    .await
    .unwrap();
    assert!(
        verify_streamed(
            &locks,
            &dest,
            8,
            PrefixedKeys::Undeclared,
            &crate::convert::budget::test_budget()
        )
        .await
        .unwrap()
        .is_empty(),
        "the untampered write"
    );
    let (key, value) = kv.iter().next().expect("a KV record to copy");
    let wrong = (shard_for(key, 8) + 1) % 8;
    {
        let vlog = skeg_core::vlog::VLog::open(&to.join(format!("shard-{wrong}")))
            .await
            .unwrap();
        vlog.set(key, value, skeg_core::Durability::Kernel)
            .await
            .unwrap();
        vlog.flush().await.unwrap();
    }
    let wrong_found = verify_streamed(
        &locks,
        &dest,
        8,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap();
    assert!(
        !wrong_found.is_empty(),
        "a second copy on shard-{wrong} not caught"
    );
}

/// An index whose declaration one shard lost, on a shard none of its rows
/// route to: every row still reads back, but that shard has no such index.
#[tokio::test(flavor = "multi_thread")]
async fn the_verification_catches_an_index_one_shard_does_not_declare() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); 8];
    shards[shard_for(&7u64.to_le_bytes(), 8)].push((7u64, vec![0.5f32, 0.25, 0.125, 1.0]));
    test_store::write(
        src.path(),
        8,
        &[test_store::Index {
            name: "docs",
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), 8).await;
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let content = read_source(
        &locks,
        &crate::convert::budget::test_budget(),
        scratch.path(),
    )
    .await
    .unwrap()
    .unwrap();
    write(
        &locks,
        &dest,
        8,
        &crate::convert::budget::test_budget(),
        PrefixedKeys::Undeclared,
        &|_| true,
    )
    .await
    .unwrap();
    assert!(
        verify_streamed(
            &locks,
            &dest,
            8,
            PrefixedKeys::Undeclared,
            &crate::convert::budget::test_budget()
        )
        .await
        .unwrap()
        .is_empty(),
        "the untampered write"
    );
    let (name, ix) = content.indexes.iter().next().expect("an index");
    let used: BTreeSet<usize> = ix
        .rows
        .keys()
        .map(|id| shard_for(&id.to_le_bytes(), 8))
        .collect();
    let empty = (0..8)
        .find(|s| !used.contains(s))
        .expect("a shard none of the rows route to");
    let s = ShardSet::open_for_conversion(
        &to,
        8,
        false,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    s.drop_index_on(empty, name).await.unwrap();
    s.shutdown().await.unwrap();
    let wrong = verify_streamed(
        &locks,
        &dest,
        8,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap();
    assert!(
        !wrong.is_empty(),
        "{name} missing on shard-{empty} not caught"
    );
}

/// Every file under `dir`, with its length and checksum: a segment is reserved
/// at its whole rotation cap, so holding the bytes of 8 shards costs gigabytes.
fn tree(dir: &Path) -> BTreeMap<PathBuf, (u64, u32)> {
    let mut out = BTreeMap::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                out.insert(p.clone(), (0, 0));
                todo.push(p);
            } else {
                let bytes = std::fs::read(&p).unwrap();
                out.insert(p.clone(), (bytes.len() as u64, crc32c::crc32c(&bytes)));
            }
        }
    }
    out
}

/// A 0.7 store holds index names up to its directory's limit (248 bytes);
/// this build holds them, tenant scope included, up to its own. One byte past
/// it, and the longest a 0.7 store can hold, is undecided in the verdict: the
/// name, its length and the limit said, nothing written into the destination
/// past its skeleton, the source as it was. The limit itself converts. A
/// scope that spells no tenant is that check's, whatever the length.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_name_this_build_cannot_hold_is_undecided_before_anything_is_written() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let max = crate::shard::MAX_VINDEX_NAME;
    let tenant = format!("{}1::", "0".repeat(31));
    let no_tenant = format!("0\u{e9}{}::", "a".repeat(29));
    let cases = [
        ("n".repeat(max), Some(true)),
        ("n".repeat(max + 1), Some(false)),
        ("n".repeat(255 - "vindex-".len()), Some(false)),
        (
            format!("{tenant}{}", "n".repeat(max - tenant.len())),
            Some(true),
        ),
        (
            format!("{tenant}{}", "n".repeat(max + 1 - tenant.len())),
            Some(false),
        ),
        (
            format!("{no_tenant}{}", "n".repeat(max + 1 - no_tenant.len())),
            None,
        ),
    ];
    for (name, held) in cases {
        let len = name.len();
        let src = tempfile::TempDir::new().unwrap();
        let mut shards = vec![Vec::new(); 8];
        shards[shard_for(&7u64.to_le_bytes(), 8)].push((7u64, vec![0.5f32, 0.25, 0.125, 1.0]));
        test_store::write(
            src.path(),
            8,
            &[test_store::Index {
                name: &name,
                dim: 4,
                shards,
            }],
        );
        test_store::ensure_logs(src.path(), 8).await;
        let source = tree(src.path());
        let out = tempfile::TempDir::new().unwrap();
        let locks = lock_reopened(src.path()).unwrap();
        let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
        let skeleton = tree(out.path());
        let converted = convert(
            &locks,
            &dest,
            PrefixedKeys::Undeclared,
            &crate::convert::budget::test_budget(),
        )
        .await
        .unwrap();
        match (converted, held) {
            (Converted::Verified(_), Some(true)) => continue,
            (Converted::Incomplete(why), Some(false)) => {
                let limit = format!("1-{max} bytes");
                assert!(
                    why.examples.iter().any(|w| w.contains(&name)
                        && w.contains(&format!("({len} bytes)"))
                        && w.contains(&limit)),
                    "{why:?}"
                );
                assert_eq!(
                    why.total, 1,
                    "one index on every shard is one name: {why:?}"
                );
            }
            (Converted::Incomplete(why), None) => {
                assert!(
                    why.examples
                        .iter()
                        .any(|w| w.contains(&name) && w.contains("names no tenant")),
                    "{why:?}"
                );
                assert!(
                    why.examples
                        .iter()
                        .all(|w| !w.contains(&format!("({len} bytes)"))),
                    "{why:?}"
                );
            }
            (other, _) => panic!("{len} bytes: {other:?}"),
        }
        drop(locks);
        assert!(
            tree(out.path()) == skeleton,
            "{len} bytes: the destination was written past its skeleton"
        );
        assert!(
            tree(src.path()) == source,
            "{len} bytes: the source changed"
        );
    }
}

/// An index whose kind the disk backend does not build (f32, binary): every
/// destination index is a disk index, so it is undecided in the verdict - the
/// index and its kind said, nothing written past the skeleton, the source as
/// it was - and never refused by the destination halfway through the write.
/// A kind it builds converts.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_kind_the_disk_backend_does_not_build_is_undecided_before_anything_is_written() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let name = format!("{}1::kinds", "0".repeat(31));
    for (kind, built) in [(0u8, false), (2, false), (1, true)] {
        let src = tempfile::TempDir::new().unwrap();
        let mut shards = vec![Vec::new(); 8];
        shards[shard_for(&7u64.to_le_bytes(), 8)].push((7u64, vec![0.5f32, 0.25, 0.125, 1.0]));
        test_store::write(
            src.path(),
            8,
            &[test_store::Index {
                name: &name,
                dim: 4,
                shards,
            }],
        );
        for s in 0..8 {
            let reg = src
                .path()
                .join(format!("shard-{s}"))
                .join("vindexes.registry");
            let mut bytes = std::fs::read(&reg).unwrap();
            bytes[4 + 4 + 2 + name.len() + 4] = kind;
            std::fs::write(&reg, bytes).unwrap();
        }
        test_store::ensure_logs(src.path(), 8).await;
        let source = tree(src.path());
        let out = tempfile::TempDir::new().unwrap();
        let locks = lock_reopened(src.path()).unwrap();
        let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
        let skeleton = tree(out.path());
        let converted = convert(
            &locks,
            &dest,
            PrefixedKeys::Undeclared,
            &crate::convert::budget::test_budget(),
        )
        .await
        .unwrap();
        match (converted, built) {
            (Converted::Verified(_), true) => continue,
            (Converted::Incomplete(why), false) => {
                assert!(
                    why.examples
                        .iter()
                        .any(|w| w.contains(&name) && w.contains("disk backend")),
                    "kind {kind}: {why:?}"
                );
                assert_eq!(
                    why.total, 1,
                    "one index on every shard is one kind: {why:?}"
                );
            }
            (other, _) => panic!("kind {kind}: {other:?}"),
        }
        drop(locks);
        assert!(
            tree(out.path()) == skeleton,
            "kind {kind}: the destination was written past its skeleton"
        );
        assert!(
            tree(src.path()) == source,
            "kind {kind}: the source changed"
        );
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
        let vlog = skeg_core::vlog::VLog::open(&data.join(format!("shard-{wrong}")))
            .await
            .unwrap();
        vlog.set(&key, b"v", skeg_core::Durability::Kernel)
            .await
            .unwrap();
        vlog.flush().await.unwrap();
    }
    let out = tempfile::TempDir::new().unwrap();
    let Converted::Incomplete(why) = converted(&data, &out.path().join("converted")).await else {
        panic!("not incomplete");
    };
    assert_eq!(why.total, 1, "{why:?}");
    assert!(
        why.examples[0].contains(&format!("shard-{wrong}"))
            && why.examples[0].contains("no GET reaches"),
        "{why:?}"
    );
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
    let e: Value =
        serde_json::from_slice(&std::fs::read(fixture(&format!("{store}.expected.json"))).unwrap())
            .unwrap();
    let records = e["records"].as_array().unwrap();
    let da3 = records.iter().find(|r| r["ambiguous"] == true).unwrap();
    {
        let shard = data.join(format!("shard-{}", da3["shard"].as_u64().unwrap()));
        let vlog = skeg_core::vlog::VLog::open(&shard).await.unwrap();
        vlog.del(
            &unhex(da3["key"].as_str().unwrap()),
            skeg_core::Durability::Kernel,
        )
        .await
        .unwrap();
        vlog.flush().await.unwrap();
    }
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    assert!(matches!(
        converted(&data, &to).await,
        Converted::Verified(_)
    ));
    let reserved: Vec<(Vec<u8>, Vec<u8>)> = records
        .iter()
        .filter(|r| r["served_by_get"] == true && r["ambiguous"] != true)
        .map(|r| {
            (
                unhex(r["key"].as_str().unwrap()),
                unhex(r["value"].as_str().unwrap()),
            )
        })
        .filter(|(k, _)| crate::shard::is_reserved_key(k))
        .collect();
    assert!(!reserved.is_empty());
    for round in 0..2 {
        let s = ShardSet::open_for_conversion(
            &to,
            8,
            false,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
        .unwrap();
        for (k, v) in &reserved {
            assert_eq!(
                s.get(&stored(0, k)).await.unwrap().as_deref(),
                Some(v.as_slice()),
                "writable open {round}"
            );
        }
        s.shutdown().await.unwrap();
    }
}

/// A 0.7 store of one shard holding `a`, `b`, `c` in that order and no
/// snapshot, `b` damaged by `damage` on the segment's bytes: what recovery
/// does with it is not what the source holds.
async fn damaged_log(root: &Path, damage: impl FnOnce(&mut Vec<u8>, usize, usize)) {
    test_store::write(root, 1, &[]);
    let records: Vec<(Vec<u8>, Vec<u8>)> = ["a", "b", "c"]
        .iter()
        .map(|k| {
            (
                k.as_bytes().to_vec(),
                format!("value of {k} ").repeat(8).into_bytes(),
            )
        })
        .collect();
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
            assert!(
                why.examples
                    .iter()
                    .any(|w| w.contains("shard-0") && w.contains("damaged")),
                "{why:?}"
            );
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
            assert!(
                why.examples
                    .iter()
                    .any(|w| w.contains("shard-0") && w.contains("indeterminate")),
                "{why:?}"
            );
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
    let kv: BTreeMap<Vec<u8>, Vec<u8>> = (0..40u32)
        .map(|i| (format!("k{i}").into_bytes(), b"v".to_vec()))
        .collect();
    for id in 0..30u64 {
        content
            .payloads
            .insert(("docs".to_owned(), id), b"p".to_vec());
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

const OPEN_WATCH_CHILD: &str = "SKEG_TEST_DESTINATION_OPEN_WATCH";

const OPEN_SHARDS: usize = 4;

/// The phases the destination's opens are watched in.
const OPEN_PHASES: [&str; 3] = ["empty", "written", "refused"];

/// The destination's shards opened together, every thread watched against
/// what the open charged: empty, as the write opens it; written - many
/// versions of each key, a record past the scan's chunk - as the
/// verification reopens it, its key index charged as the floor charges it;
/// and that reopen on a budget a byte short, refused before a shard opens.
/// The child must exit well and report every phase once: no deficit, the
/// heap's peak within the credit's, nothing reserved once closed.
#[test]
fn opening_the_destination_stays_inside_its_charge() {
    if std::env::var_os(OPEN_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::tests::opening_the_destination_stays_inside_its_charge",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(OPEN_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let seen: Vec<&str> = stdout
            .lines()
            .filter_map(|l| l.split_once("DESTINATION-OPEN ").map(|(_, m)| m))
            .collect();
        assert_eq!(seen.len(), OPEN_PHASES.len(), "{stdout}");
        for (line, phase) in seen.iter().zip(OPEN_PHASES) {
            let field = |name: &str| -> u64 {
                let v = line
                    .split(' ')
                    .find_map(|f| f.strip_prefix(&format!("{name}=")))
                    .unwrap_or_else(|| panic!("{name}: {line}"));
                v.parse().unwrap_or_else(|_| panic!("{name}: {line}"))
            };
            let outcome = if phase == "refused" {
                "refused"
            } else {
                "open"
            };
            assert!(
                line.starts_with(&format!("{phase} outcome={outcome} ")),
                "{line}"
            );
            assert_eq!(field("deficit"), 0, "{line}");
            assert!(field("heap_peak") <= field("credit_peak"), "{line}");
            assert_eq!(field("reserved"), 0, "{line}");
        }
        return;
    }
    use crate::counting_allocator::{
        ProcessWatch, process_live_bytes, process_peak_bytes, process_reset_peak,
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let src = unpack("store-0.7.2.tgz");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    let mut keys: Vec<Vec<u8>> = (0..200u32)
        .map(|i| stored(0, format!("key-{i}").as_bytes()))
        .collect();
    keys.push(stored(0, b"a-record-past-the-chunk"));
    let mut tables = [crate::convert::budget::KeyTable::default(); OPEN_SHARDS];
    for k in &keys {
        let t = &mut tables[crate::shard::shard_for(k, OPEN_SHARDS)];
        t.keys += 1;
        t.key_bytes += k.len() as u64;
    }
    let index: u64 = tables
        .iter()
        .map(|t| crate::convert::budget::key_index_bytes(t.keys, t.key_bytes).unwrap())
        .sum();
    let mut needed = 0;
    for phase in OPEN_PHASES {
        let budget = if phase == "refused" {
            Budget::new(needed - 1).unwrap()
        } else {
            Budget::new(1 << 30).unwrap()
        };
        let governor = budget.governor();
        // What the reopen finds already charged: the floor's key index.
        let floor = (phase != "empty")
            .then(|| budget.charge("the destination's key index", index).unwrap());
        let (outcome, seen, heap_peak, credit_peak) = rt.block_on(async {
            let watch = ProcessWatch::arm(&governor);
            let before = process_live_bytes();
            process_reset_peak();
            let opened =
                open_destination(dest.path(), OPEN_SHARDS, phase != "empty", &budget).await;
            let heap_peak = u64::try_from(process_peak_bytes() - before).unwrap();
            let seen = watch.finish();
            let credit_peak = budget.peak();
            let outcome = match opened {
                Ok((s, open)) => {
                    if phase == "empty" {
                        // Written outside the watch: many versions of each key,
                        // and one record past the scan's chunk.
                        for round in 0..5u8 {
                            for k in &keys[..200] {
                                s.set_converted(
                                    Bytes::from(k.clone()),
                                    Bytes::from(vec![round; 300]),
                                    s.test_credit(1 << 20),
                                )
                                .await
                                .unwrap();
                            }
                        }
                        s.set_converted(
                            Bytes::from(keys[200].clone()),
                            Bytes::from(vec![9u8; 3 << 20]),
                            s.test_credit(16 << 20),
                        )
                        .await
                        .unwrap();
                    }
                    s.shutdown().await.unwrap();
                    drop(open);
                    "open"
                }
                Err(e) => {
                    assert!(
                        e.get_ref()
                            .and_then(|i| i.downcast_ref::<Refusal>())
                            .is_some(),
                        "{phase}: not a refusal: {e}"
                    );
                    "refused"
                }
            };
            (outcome, seen, heap_peak, credit_peak)
        });
        if phase == "written" {
            needed = credit_peak;
        }
        drop(floor);
        println!(
            "DESTINATION-OPEN {phase} outcome={outcome} deficit={} unwatched={} credit={} heap_peak={heap_peak} credit_peak={credit_peak} reserved={}",
            seen.deficit,
            seen.unwatched,
            seen.credit,
            budget.reserved()
        );
    }
}

/// A few small records on two shards, as a source: its reopen asks more
/// than its writes.
async fn small_source() -> tempfile::TempDir {
    let src = tempfile::TempDir::new().unwrap();
    let records: Vec<(Vec<u8>, Vec<u8>)> = (0..40u32)
        .map(|i| (format!("key-{i}").into_bytes(), vec![i as u8; 50]))
        .collect();
    test_store::put_routed(src.path(), 2, &records).await;
    test_store::ensure_logs(src.path(), 2).await;
    src
}

/// The verifying reopen on a budget that holds its measure and not the open:
/// refused by its own name before a shard opens, the credit back.
#[tokio::test(flavor = "multi_thread")]
async fn the_verifying_reopen_is_refused_by_its_name_before_it_opens() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = small_source().await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    let roomy = Budget::new(1 << 30).unwrap();
    write(&locks, &dest, 2, &roomy, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    // Its two shards recover one at a time: a budget past the measure's
    // window and short of one recovery beside both shards' resident part.
    let short = Budget::new(3 << 19).unwrap();
    let e = verify_streamed(&locks, &dest, 2, PrefixedKeys::Undeclared, &short)
        .await
        .unwrap_err();
    match e.get_ref().and_then(|i| i.downcast_ref::<Refusal>()) {
        Some(Refusal::Exceeds { what, .. }) => assert_eq!(
            what,
            "reopening the destination to verify it (recovery, resident)"
        ),
        other => panic!("not the reopen's refusal: {other:?} ({e})"),
    }
    assert_eq!(short.reserved(), 0);
    // And with room, it verifies.
    assert!(
        verify_streamed(&locks, &dest, 2, PrefixedKeys::Undeclared, &roomy)
            .await
            .unwrap()
            .is_empty()
    );
}

/// [`REFUSE_VERIFYING_REOPEN`] set for as long as it lives: unset again on
/// every way out, a panic's included, so no later test runs under it.
struct RefusingVerifyingReopen;

impl RefusingVerifyingReopen {
    fn set() -> Self {
        REFUSE_VERIFYING_REOPEN.store(true, std::sync::atomic::Ordering::Release);
        Self
    }
}

impl Drop for RefusingVerifyingReopen {
    fn drop(&mut self) {
        REFUSE_VERIFYING_REOPEN.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// A run whose verifying reopen is refused is RESOURCES, named by that
/// phase - never an error, never VERIFIED: its credit all back, and the
/// destination still a conversion in progress no ordinary open activates.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_refused_at_its_verifying_reopen_is_resources() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = small_source().await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let outcome = {
        let _refusing = RefusingVerifyingReopen::set();
        convert(&locks, &dest, PrefixedKeys::Undeclared, &budget).await
    };
    match outcome {
        Ok(Converted::OutOfBudget(Refusal::Exceeds { what, .. })) => assert_eq!(
            what,
            "reopening the destination to verify it (recovery, resident)"
        ),
        other => panic!("{other:?}"),
    }
    assert_eq!(budget.reserved(), 0, "credit left after the refusal");
    assert!(
        dest.path()
            .join(crate::conversion_marker::CONVERTING)
            .exists(),
        "the destination stopped being a conversion in progress"
    );
    assert!(
        ShardSet::open(dest.path(), 2).is_err(),
        "an ordinary open activated the destination"
    );
}

/// A shard whose thread cannot be spawned fails the destination's open with
/// that error, but only once every shard already started has exited: its
/// inbox closed, its worker joined, and the open's credit held until then.
/// Shard 0 starts and is held at its start; shard 1's spawn fails.
#[test]
fn a_failed_spawn_returns_only_after_the_started_shards_exit() {
    use crate::shard::spawn_fault::{self, Event};
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_failed_spawn_returns_only_after_the_started_shards_exit",
    ) {
        return;
    }
    let src = unpack("store-0.7.2.tgz");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    let budget = super::super::budget::Budget::new(1 << 32).unwrap();
    let charged = 2 * skeg_core::vlog::empty_open_bound().resident;
    let (events, rx) = spawn_fault::arm(1);
    let opening = {
        let (dest, budget) = (dest.path().to_path_buf(), budget.clone());
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let opened = rt
                .block_on(open_destination(&dest, 2, false, &budget))
                .map(|_| ());
            let _ = events.send(Event::Returned);
            (opened, budget.reserved())
        })
    };
    // The open back already, or shard 0 held alive at its start and the open
    // joining it: each comes without the release.
    let mut seen = Vec::new();
    while !(seen.contains(&Event::Returned)
        || seen.contains(&Event::Started(0)) && seen.contains(&Event::Joining(0)))
    {
        seen.push(rx.recv().unwrap());
    }
    if seen.contains(&Event::Returned) {
        let (opened, _) = opening.join().unwrap();
        assert!(
            opened
                .as_ref()
                .is_err_and(|e| e.to_string().contains("spawn_fault")),
            "the open ended before its spawns: {opened:?}"
        );
        // Shard 0 was spawned before shard 1 failed: it comes to its start,
        // and stays there.
        while !seen.contains(&Event::Started(0)) {
            seen.push(rx.recv().unwrap());
        }
        panic!("the open returned while shard 0's worker was still alive: {seen:?} {opened:?}");
    }
    assert!(
        budget.reserved() >= charged,
        "the open's credit gone while shard 0's worker is alive: {} B of {charged}",
        budget.reserved()
    );
    spawn_fault::release();
    let (opened, after) = opening.join().unwrap();
    let err = opened.unwrap_err().to_string();
    assert!(
        err.contains("spawn_fault: shard 1's thread not spawned"),
        "{err}"
    );
    assert_eq!(after, 0, "the open's credit outlived it");
    assert_eq!(
        rx.try_iter().collect::<Vec<_>>(),
        [Event::Exited(0), Event::Returned],
        "after {seen:?}"
    );
}

/// The segments of a destination's single shard, counted from its files.
fn segment_files(dest: &Path) -> usize {
    std::fs::read_dir(dest.join("shard-0"))
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".seg")
        })
        .count()
}

/// A destination of one shard whose value log rotates every 64 KiB, opened
/// for writing on `budget`: its source, its set, the open's charge.
fn rotating_destination(
    budget: &Budget,
    rt: &tokio::runtime::Runtime,
) -> (
    tempfile::TempDir,
    tempfile::TempDir,
    Destination,
    ShardSet,
    super::super::budget::Charge,
) {
    skeg_core::failpoint::SEGMENT_CAP.store(64 << 10, std::sync::atomic::Ordering::Release);
    let src = unpack("store-0.7.2.tgz");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    drop(locks);
    let (s, open) = rt
        .block_on(open_destination(dest.path(), 1, false, budget))
        .unwrap();
    (src, out, dest, s, open)
}

/// One converted record of 8 KiB, on its own credit.
async fn write_record(
    s: &ShardSet,
    budget: &Budget,
    i: usize,
) -> Result<(), crate::shard::ShardError> {
    let key = bytes::Bytes::from(stored(0, format!("rotating-{i:04}").as_bytes()));
    let value = bytes::Bytes::from(vec![7u8; 8 << 10]);
    let bytes = crate::shard::kv_write_bytes(key.len(), value.len()).unwrap();
    let credit = budget
        .charge("a converted record", bytes)
        .unwrap()
        .into_reservation();
    s.set_converted(key, value, credit).await
}

/// Each value-log segment a destination makes while it is written is
/// charged, beyond what its open charged: the credit grows with the
/// segments made, and stays while the set is open.
#[test]
fn a_destination_s_new_segments_are_charged_while_it_is_written() {
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_destination_s_new_segments_are_charged_while_it_is_written",
    ) {
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    let (_src, _out, dest, s, open) = rotating_destination(&budget, &rt);
    let (opened, at_open) = (budget.reserved(), segment_files(dest.path()));
    for i in 0..40 {
        rt.block_on(write_record(&s, &budget, i)).unwrap();
    }
    rt.block_on(crate::convert::trace::drained(&budget));
    let made = segment_files(dest.path()) - at_open;
    let grew = budget.reserved() - opened;
    assert!(made >= 3, "the fixture rotated {made} times");
    assert!(
        grew >= made as u64,
        "{made} segments made after the open charged {grew} B"
    );
    rt.block_on(s.shutdown()).unwrap();
    drop((s, open));
}

/// A rotation the budget cannot cover is refused before the segment is
/// made, and the write comes back as a budget refusal.
#[test]
fn a_rotation_past_the_budget_is_refused_before_its_segment() {
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_rotation_past_the_budget_is_refused_before_its_segment",
    ) {
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    // The most a first destination holds while one record is written into
    // its first segment, the write's own peak and not the open's: room for
    // one write, and nothing for a rotation.
    let cap = {
        let probe = Budget::new(1 << 32).unwrap();
        let (_src, _out, _dest, s, open) = rotating_destination(&probe, &rt);
        let opening = probe.peak();
        rt.block_on(write_record(&s, &probe, 0)).unwrap();
        let writing = probe.peak();
        assert!(
            writing > opening,
            "the open's peak {opening} B hides the write's"
        );
        rt.block_on(s.shutdown()).unwrap();
        drop((s, open));
        writing
    };
    let budget = Budget::new(cap).unwrap();
    let (_src, _out, dest, s, open) = rotating_destination(&budget, &rt);
    let at_open = segment_files(dest.path());
    let mut refused = None;
    for i in 0..40 {
        if let Err(e) = rt.block_on(write_record(&s, &budget, i)) {
            refused = Some((i, e));
            break;
        }
        rt.block_on(crate::convert::trace::drained(&budget));
    }
    let (at, e) = refused.expect("no write was refused although every rotation is past the budget");
    assert!(
        at > 0,
        "the first record, which needs no rotation, was refused: {e:?}"
    );
    assert!(
        matches!(e, crate::shard::ShardError::Admission(_)),
        "record {at}: {e:?}"
    );
    assert_eq!(
        segment_files(dest.path()),
        at_open,
        "a refused rotation made its segment"
    );
    rt.block_on(s.shutdown()).unwrap();
    drop((s, open));
}

/// Under the shared committer, the credit for a converting store's new
/// segments outlives the committer's state for them: the store's worker
/// gone and a detach held at the committer, some credit stays; let go, all
/// of it comes back once every detach is done.
#[test]
fn a_new_segment_s_credit_outlives_the_shared_committer_s_state() {
    use skeg_core::failpoint::detach_gate;
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_new_segment_s_credit_outlives_the_shared_committer_s_state",
    ) {
        return;
    }
    skeg_platform::durability::set_durability_model_for_tests(
        skeg_platform::DurabilityModel::DeviceGlobal,
    );
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    let (_src, _out, dest, s, open) = rotating_destination(&budget, &rt);
    let (opened, at_open) = (budget.reserved(), segment_files(dest.path()));
    for i in 0..40 {
        rt.block_on(write_record(&s, &budget, i)).unwrap();
    }
    rt.block_on(crate::convert::trace::drained(&budget));
    assert!(
        segment_files(dest.path()) - at_open >= 3,
        "the fixture rotated too little"
    );
    let segments = budget.reserved() - opened;
    let gate = detach_gate::close();
    let (entered, _) = detach_gate::counts();
    rt.block_on(s.shutdown()).unwrap();
    drop((s, open));
    // The worker has exited; the committer is held on one of its detaches.
    detach_gate::wait(|e, _| e > entered);
    // The store's own share went with the store; the committer's stays.
    let held = budget.reserved();
    assert!(
        held > 0,
        "the new segments' credit went ({held} B of {segments} B) while the shared committer still holds their state"
    );
    drop(gate);
    let mut done = detach_gate::counts().1;
    while budget.reserved() != 0 {
        done = detach_gate::wait(|_, d| d > done).1;
    }
}

/// A shard worker keeps its stores' task-cell credit past its runtime's
/// work, and releases it itself: on its thread, after the work has returned
/// and the runtime is gone, before the worker returns - not whenever the
/// last of the store's holders happens to go.
#[test]
fn a_worker_keeps_the_cells_credit_until_its_runtime_is_gone() {
    use crate::shard::RuntimeEnd;
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_worker_keeps_the_cells_credit_until_its_runtime_is_gone",
    ) {
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = std::sync::Arc::new(Budget::new(1 << 32).unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (_src, _out, dest, s, open) = rotating_destination(&budget, &rt);
    let at_open = segment_files(dest.path());
    for i in 0..40 {
        rt.block_on(write_record(&s, &budget, i)).unwrap();
    }
    rt.block_on(crate::convert::trace::drained(&budget));
    assert!(
        segment_files(dest.path()) - at_open >= 3,
        "the fixture rotated too little"
    );
    {
        let (seen, budget) = (std::sync::Arc::clone(&seen), std::sync::Arc::clone(&budget));
        *crate::shard::RUNTIME_PROBE.lock() = Some(Box::new(move |at| {
            seen.lock().unwrap().push((at, budget.reserved()))
        }));
    }
    rt.block_on(s.shutdown()).unwrap();
    *crate::shard::RUNTIME_PROBE.lock() = None;
    let seen = seen.lock().unwrap().clone();
    let order: Vec<RuntimeEnd> = seen.iter().map(|&(at, _)| at).collect();
    assert_eq!(
        order,
        [
            RuntimeEnd::Ran,
            RuntimeEnd::Gone,
            RuntimeEnd::Released,
            RuntimeEnd::Returned
        ],
        "the cells' credit not released by the worker after its runtime: {seen:?}"
    );
    drop((s, open));
}

/// A destination of `n` shards opened for writing on `budget`, its segments
/// the default size: its source, its set, the open's charge.
fn destination_of(
    n: usize,
    budget: &Budget,
    rt: &tokio::runtime::Runtime,
) -> (
    tempfile::TempDir,
    tempfile::TempDir,
    Destination,
    ShardSet,
    super::super::budget::Charge,
) {
    let src = unpack("store-0.7.2.tgz");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    drop(locks);
    let (s, open) = rt
        .block_on(open_destination(dest.path(), n, false, budget))
        .unwrap();
    (src, out, dest, s, open)
}

/// One small record of `tenant` on `shard`, through the conversion's write.
async fn write_owner(
    s: &ShardSet,
    shard: usize,
    tenant: u128,
    i: usize,
) -> Result<(), crate::shard::ShardError> {
    let key = bytes::Bytes::from(stored(tenant, format!("k{i}").as_bytes()));
    s.set_converted_on(shard, key, bytes::Bytes::from_static(b"v"))
        .await
}

/// The shards of a destination share one tenant table and pay for it once:
/// the same tenants written from both shards grow it as one, the budget moves
/// by exactly the table's credit, and a reopen recovering them on both shards
/// holds that one credit again.
#[test]
fn a_destination_pays_for_its_tenant_table_once_across_its_shards() {
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_destination_pays_for_its_tenant_table_once_across_its_shards",
    ) {
        return;
    }
    const TENANTS: u128 = 300;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    let (_src, _out, dest, s, open) = destination_of(2, &budget, &rt);
    let (at_open, _) = (budget.reserved(), s.tenant_table());
    for t in 1..=TENANTS {
        for shard in 0..2 {
            rt.block_on(write_owner(&s, shard, t, shard)).unwrap();
        }
    }
    rt.block_on(crate::convert::trace::drained(&budget));
    let (room, credit) = s.tenant_table();
    assert!(room >= TENANTS as usize, "room for {room} tenants");
    assert!(
        credit >= 32 * room as u64,
        "{credit} B of credit for a table with room for {room} tenants"
    );
    assert_eq!(
        budget.reserved() - at_open,
        credit,
        "the budget moved past the one table's credit"
    );
    // A tenant already there, from the other shard, moves nothing.
    rt.block_on(write_owner(&s, 1, 1, 7)).unwrap();
    rt.block_on(crate::convert::trace::drained(&budget));
    assert_eq!(s.tenant_table().1, credit);
    rt.block_on(s.shutdown()).unwrap();
    drop((s, open));
    assert_eq!(budget.reserved(), 0, "the credit outlived the set");
    let (reopened, open) = rt
        .block_on(open_destination(dest.path(), 2, true, &budget))
        .unwrap();
    assert_eq!(
        reopened.tenant_table().1,
        credit,
        "a reopen recovering them on both shards paid differently"
    );
    assert_eq!(
        budget.reserved() - open.bytes(),
        credit,
        "the budget holds other than one table beside the open's charge"
    );
    rt.block_on(reopened.shutdown()).unwrap();
    drop((reopened, open));
    assert_eq!(budget.reserved(), 0);
}

/// A new tenant whose table does not fit is refused at its write as a budget
/// refusal, with nothing of it counted; the tenants already there write on.
#[test]
fn a_new_tenant_past_the_budget_is_refused_at_its_write() {
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_new_tenant_past_the_budget_is_refused_at_its_write",
    ) {
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    // Room for what the open holds and a write's credit, and 8 KiB for the
    // table: past 128 buckets the old and the new together do not fit.
    let cap = {
        let probe = Budget::new(1 << 32).unwrap();
        let (_src, _out, _dest, s, open) = destination_of(1, &probe, &rt);
        let opening = probe.peak();
        rt.block_on(s.shutdown()).unwrap();
        drop((s, open));
        opening + (1 << 20) + (8 << 10)
    };
    let budget = Budget::new(cap).unwrap();
    let (_src, _out, _dest, s, open) = destination_of(1, &budget, &rt);
    let mut refused = None;
    for t in 1..=256u128 {
        if let Err(e) = rt.block_on(write_owner(&s, 0, t, 0)) {
            refused = Some((t, e));
            break;
        }
        rt.block_on(crate::convert::trace::drained(&budget));
    }
    let (t, e) = refused.expect("no write was refused although the table outgrows the budget");
    assert!(
        matches!(
            e,
            crate::shard::ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(_))
        ),
        "tenant {t}: {e:?}"
    );
    assert_eq!(s.tenant_disk_bytes(t), 0, "the refused tenant was counted");
    rt.block_on(crate::convert::trace::drained(&budget));
    rt.block_on(write_owner(&s, 0, 1, 1)).unwrap();
    rt.block_on(s.shutdown()).unwrap();
    drop((s, open));
}

/// A reopen to verify whose tenants' table does not fit is refused by name,
/// with nothing left held however far its shards had come. Every cap tried on
/// the way down to the least that opens gets a refusal of the budget.
#[test]
fn a_verifying_reopen_past_the_budget_is_refused_by_name() {
    if crate::convert::alone_in_a_child(
        "convert::copy::tests::a_verifying_reopen_past_the_budget_is_refused_by_name",
    ) {
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    let (_src, _out, dest, s, open) = destination_of(2, &budget, &rt);
    rt.block_on(s.shutdown()).unwrap();
    drop((s, open));
    // Written directly, half on each shard: 15 000 tenants grow the table from
    // 16 384 slots to 32 768, past what the measuring window left when it went.
    rt.block_on(async {
        for shard in 0..2u128 {
            let log = skeg_core::vlog::VLog::open(&dest.path().join(format!("shard-{shard}")))
                .await
                .unwrap();
            for t in (1..=15_000u128).filter(|t| t % 2 == shard) {
                log.set(&stored(t, b"k"), b"v", skeg_core::Durability::Relaxed)
                    .await
                    .unwrap();
            }
            log.flush().await.unwrap();
        }
    });
    let (mut low, mut high) = (1u64, 1u64 << 32);
    let mut named = 0;
    while low + 1 < high {
        let cap = low + (high - low) / 2;
        let budget = Budget::new(cap).unwrap();
        match rt.block_on(open_destination(dest.path(), 2, true, &budget)) {
            Ok((set, open)) => {
                high = cap;
                rt.block_on(set.shutdown()).unwrap();
                drop((set, open));
            }
            Err(e) => {
                low = cap;
                let refusal = e.get_ref().and_then(|e| e.downcast_ref::<Refusal>());
                let refusal = refusal.unwrap_or_else(|| {
                    panic!("at a cap of {cap} B, not a refusal of the budget: {e}")
                });
                named += usize::from(refusal.to_string().contains("table of tenants"));
            }
        }
        assert_eq!(
            budget.reserved(),
            0,
            "at a cap of {cap} B, credit left held"
        );
    }
    assert!(
        named > 0,
        "no cap on the way down to {high} B was refused for the table of tenants"
    );
}

/// An index created under a dot contract is carried under it: the
/// destination scores by the raw inner product, not by the cosine a
/// destination derives from the tier byte alone.
#[tokio::test(flavor = "multi_thread")]
async fn a_dot_index_is_carried_under_its_contract() {
    let src = tempfile::TempDir::new().unwrap();
    let data = src.path().join("data");
    let c = skeg_vector::contract::IndexContract::with_defaults(
        skeg_vector::Space::Dot,
        skeg_vector::contract::GraphKind::Vamana,
        skeg_vector::Space::Dot,
        skeg_vector::QuantKind::TurboQuant { bits: 2 },
        100,
    );
    let row = |id: u64| -> Vec<f32> {
        let scale = 1.0 + (id % 13) as f32;
        (0..16)
            .map(|d| (((id * 31 + d) % 17) as f32 / 17.0 + 0.5) * scale)
            .collect()
    };
    {
        let s = ShardSet::open(&data, 2).unwrap();
        s.vindex_create_scoped_with_contract("docs", 16, c)
            .await
            .unwrap();
        for id in 0..300u64 {
            s.vset("docs", id, row(id), 0, None, None).await.unwrap();
        }
        s.shutdown().await.unwrap();
    }
    test_store::ensure_logs(&data, 2).await;
    for id in 0..2 {
        drop(crate::convert::tests::acquire_eventually(
            &data.join(format!("shard-{id}")),
        ));
    }
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let Converted::Verified(_) = converted(&data, &to).await else {
        panic!("the conversion did not verify");
    };
    let served = Served::open(&to, 2);
    let q = row(7);
    let hits = served
        .s
        .vsearch("docs", q.clone(), 5, 0, 0, false, None)
        .await
        .unwrap();
    assert_eq!(hits.len(), 5);
    for h in hits.iter() {
        assert_eq!(h.1, skeg_vector::Space::Dot.similarity(&q, &row(h.0)));
    }
    served.s.shutdown().await.unwrap();
}
