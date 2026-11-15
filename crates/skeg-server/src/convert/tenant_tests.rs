// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Tenants: the same index name, ids and KV keys under several tenants, with
//! different contents. Each tenant's index is carried as its own scoped
//! index, each row with its own vector and payload, each tenant's records
//! under its own keys: nothing merged, nothing crossing, nothing lost.

use std::path::Path;

use super::*;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};

const N: usize = 2;
const ALICE: u128 = 0x0a11ce;
const BOB: u128 = 0x0b0b;

fn scoped(tenant: u128, name: &str) -> String {
    let hex: String = tenant
        .to_le_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("{hex}::{name}")
}

/// The blob key a tenant's write left: its tenant, the marker, the scoped
/// name, the id.
fn blob_key(tenant: u128, name: &str, id: u64) -> Vec<u8> {
    let mut k = tenant.to_le_bytes().to_vec();
    k.extend_from_slice(b"\0vp");
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_le_bytes());
    k
}

/// A tenant's KV key: its 16 bytes, then the key.
fn kv_key(tenant: u128, key: &[u8]) -> Vec<u8> {
    let mut k = if tenant == 0 {
        Vec::new()
    } else {
        tenant.to_le_bytes().to_vec()
    };
    k.extend_from_slice(key);
    k
}

fn v(tenant: u128, id: u64) -> Vec<f32> {
    vec![1.0, id as f32, (tenant % 97) as f32, 0.5]
}

/// Ids 1..=6 under alice, bob and the anonymous tenant, every row on the
/// shard of its id; payload "<tenant> <id>"; KV `shared` per tenant.
async fn store(root: &Path, extra: &[(usize, Vec<u8>, Vec<u8>)]) {
    let tenants = [0u128, ALICE, BOB];
    let names: Vec<String> = tenants
        .iter()
        .map(|t| {
            if *t == 0 {
                "docs".to_owned()
            } else {
                scoped(*t, "docs")
            }
        })
        .collect();
    let indexes: Vec<Index<'_>> = tenants
        .iter()
        .zip(&names)
        .map(|(t, name)| {
            let mut shards = vec![Vec::new(); N];
            for id in 1..=6u64 {
                shards[shard_for(&id.to_le_bytes(), N)].push((id, v(*t, id)));
            }
            Index {
                name,
                dim: 4,
                shards,
            }
        })
        .collect();
    test_store::write(root, N, &indexes);
    for (t, name) in tenants.iter().zip(&names) {
        for id in 1..=6u64 {
            let p = format!("{t:x} {id}").into_bytes();
            test_store::put(
                root,
                shard_for(&id.to_le_bytes(), N),
                &[(blob_key(*t, name, id), p)],
            )
            .await;
        }
        test_store::put_routed(
            root,
            N,
            &[(kv_key(*t, b"shared"), format!("kv of {t:x}").into_bytes())],
        )
        .await;
    }
    for (s, k, val) in extra {
        test_store::put(root, *s, &[(k.clone(), val.clone())]).await;
    }
    test_store::ensure_logs(root, N).await;
}

async fn convert_at(root: &Path, out: &Path) -> Converted {
    let locks = lock_reopened(root).unwrap();
    let dest = create_destination(&locks, out).unwrap();
    convert(
        &locks,
        &dest,
        PrefixedKeys::Tenant,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn each_tenant_keeps_its_own_index_rows_payloads_and_records() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    store(src.path(), &[]).await;
    let to = out.path().join("converted");
    let carried = match convert_at(src.path(), &to).await {
        Converted::Verified(c) => c,
        Converted::Incomplete(why) => panic!("{why:?}"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    };
    assert_eq!(
        (carried.indexes, carried.rows, carried.payloads),
        (3, 18, 18)
    );
    let s = ShardSet::open_for_conversion(
        &to,
        N,
        true,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    let mut payloads = BTreeMap::new();
    for c in s.contents().await.unwrap() {
        for ix in c.indexes {
            for (id, _, p) in ix.rows {
                payloads.insert((ix.name.clone(), id), p.map(|b| b.to_vec()));
            }
        }
    }
    for t in [0u128, ALICE, BOB] {
        let name = if t == 0 {
            "docs".to_owned()
        } else {
            scoped(t, "docs")
        };
        for id in 1..=6u64 {
            assert_eq!(
                s.vget(&name, id).await.unwrap(),
                Some(v(t, id)),
                "{name} {id}"
            );
            assert_eq!(
                payloads.get(&(name.clone(), id)),
                Some(&Some(format!("{t:x} {id}").into_bytes())),
                "{name} {id}"
            );
        }
        // Its own key, under its own owner: the tenant's by the declaration.
        assert_eq!(
            s.get(&skeg_core::keyspace::stored(t, b"shared"))
                .await
                .unwrap()
                .as_deref(),
            Some(format!("kv of {t:x}").as_bytes())
        );
    }
    assert_eq!(payloads.len(), 18, "no row merged or added: {payloads:?}");
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_blob_whose_tenant_is_not_its_indexs_leaves_the_conversion_incomplete() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    // Bob's tenant bytes on a key naming alice's index, on the row's shard.
    let k = blob_key(BOB, &scoped(ALICE, "docs"), 3);
    store(
        src.path(),
        &[(shard_for(&3u64.to_le_bytes(), N), k, b"crossed".to_vec())],
    )
    .await;
    match convert_at(src.path(), &out.path().join("c")).await {
        Converted::Incomplete(why) => {
            assert!(
                why.examples
                    .iter()
                    .any(|w| w.contains("row 3") && w.contains("tenant")),
                "{why:?}"
            );
        }
        Converted::Verified(_) => panic!("verified"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_scoped_name_that_names_no_tenant_leaves_the_conversion_incomplete() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: "nothex::docs",
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    match convert_at(src.path(), &out.path().join("c")).await {
        Converted::Incomplete(why) => {
            assert!(
                why.examples
                    .iter()
                    .any(|w| w.contains("nothex::docs") && w.contains("names no tenant")),
                "{why:?}"
            );
        }
        Converted::Verified(_) => panic!("verified"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

/// The store 0.7.2's multi-tenant server wrote (`store-0.7.2-tenants`):
/// the anonymous tenant, alice and bob, each with index `docs`, the same ids
/// and the same KV keys, contents of their own. Converted, each tenant's
/// rows, payloads and records are exactly its history's - nothing merged,
/// nothing crossing.
#[tokio::test(flavor = "multi_thread")]
async fn a_multi_tenant_store_written_by_072_is_carried_tenant_by_tenant() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let fx = |s: &str| {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/store-0.7.2-tenants{s}"))
    };
    let src = tempfile::TempDir::new().unwrap();
    assert!(
        std::process::Command::new("tar")
            .arg("-xzf")
            .arg(fx(".tgz"))
            .arg("-C")
            .arg(src.path())
            .status()
            .unwrap()
            .success()
    );
    let e: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fx(".expected.json")).unwrap()).unwrap();
    let h: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fx(".history.json")).unwrap()).unwrap();
    let unhex = |s: &str| {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect::<Vec<u8>>()
    };
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let carried = match convert_at(&src.path().join("data"), &to).await {
        Converted::Verified(c) => c,
        Converted::Incomplete(why) => panic!("{why:?}"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    };
    assert_eq!((carried.indexes, carried.rows), (3, 135));
    let n = std::fs::read_dir(src.path().join("data"))
        .unwrap()
        .filter(|d| {
            d.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("shard-")
        })
        .count();
    let s = ShardSet::open_for_conversion(
        &to,
        n,
        true,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    let mut payloads = BTreeMap::new();
    for c in s.contents().await.unwrap() {
        for ix in c.indexes {
            for (id, _, p) in ix.rows {
                payloads.insert((ix.name.clone(), id), p.map(|b| b.to_vec()));
            }
        }
    }
    for label in ["anon", "alice", "bob"] {
        let hex = h["tenants"][label].as_str().unwrap();
        let name = if label == "anon" {
            "docs".to_owned()
        } else {
            format!("{hex}::docs")
        };
        let rows = e[label]["rows"].as_object().unwrap();
        for (id, row) in rows {
            let id: u64 = id.parse().unwrap();
            let bits: Vec<u8> = s
                .vget(&name, id)
                .await
                .unwrap()
                .unwrap()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            assert_eq!(bits, unhex(row["vector"].as_str().unwrap()), "{label} {id}");
            assert_eq!(
                payloads[&(name.clone(), id)],
                row["payload"].as_str().map(unhex),
                "{label} {id} payload"
            );
        }
        assert_eq!(
            payloads.keys().filter(|(n, _)| *n == name).count(),
            rows.len(),
            "{label}: rows"
        );
        let owner = if label == "anon" {
            0
        } else {
            u128::from_le_bytes(unhex(hex).try_into().unwrap())
        };
        for (k, v) in e[label]["kv"].as_object().unwrap() {
            let key = skeg_core::keyspace::stored(owner, &unhex(k));
            assert_eq!(
                s.get(&key).await.unwrap(),
                Some(bytes::Bytes::from(unhex(v.as_str().unwrap()))),
                "{label} kv {k}"
            );
        }
        let gone = skeg_core::keyspace::stored(owner, b"gone");
        assert_eq!(
            s.get(&gone).await.unwrap(),
            None,
            "{label}: a deleted key came back"
        );
    }
    assert_eq!(payloads.len(), 135, "rows merged or added");
    s.shutdown().await.unwrap();
}

/// A prefix of 32 bytes that is not 32 ASCII hex digits - a two-byte
/// character straddling a digit pair - names no tenant: decided, not a panic.
#[tokio::test(flavor = "multi_thread")]
async fn a_scoped_prefix_that_is_not_ascii_leaves_the_conversion_incomplete() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let name = format!("0é{}::docs", "a".repeat(29));
    assert_eq!(name.split_once("::").unwrap().0.len(), 32);
    // A sign is no digit: "+f" parses as a number and is no hex pair.
    assert!(index_tenant(&format!("+f{}::docs", "a".repeat(30))).is_err());
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name,
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    match convert_at(src.path(), &out.path().join("c")).await {
        Converted::Incomplete(why) => {
            assert!(
                why.examples
                    .iter()
                    .any(|w| w.contains(&name) && w.contains("names no tenant")),
                "{why:?}"
            );
        }
        Converted::Verified(_) => panic!("verified"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

/// Uppercase digits spell a tenant, but not the way the engine writes one:
/// a registry open reads the key back lowercase and refuses it. Such a name
/// names no tenant here either.
#[tokio::test(flavor = "multi_thread")]
async fn a_scoped_prefix_in_uppercase_leaves_the_conversion_incomplete() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    let name = format!("0A{}::docs", "0".repeat(30));
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name,
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    match convert_at(src.path(), &out.path().join("c")).await {
        Converted::Incomplete(why) => {
            assert!(
                why.examples
                    .iter()
                    .any(|w| w.contains(&name) && w.contains("names no tenant")),
                "{why:?}"
            );
        }
        Converted::Verified(_) => panic!("verified"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

/// A tenant's current index under `--declare-prefixed-keys tenant`: its row's
/// 0.8 payload key, a GET away on the row's shard, is kept whole - one record
/// of the destination and the row's payload there. Carried once, verified,
/// read back both ways.
#[tokio::test(flavor = "multi_thread")]
async fn a_tenants_current_payload_a_get_reaches_is_one_record_and_the_rows_payload() {
    use serde_json::json;
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    const VERSION: u64 = 2;
    let (name, generation) = (scoped(ALICE, "docs"), 0x5eedu64);
    let blob = |id: u64| {
        crate::shard::payload_blob_key(
            ALICE,
            crate::shard::IndexGeneration::new(u128::from(generation)),
            &name,
            id,
            VERSION,
        )
    };
    let id = (1u64..)
        .find(|id| shard_for(&blob(*id), N) == shard_for(&id.to_le_bytes(), N))
        .unwrap();
    let own = shard_for(&id.to_le_bytes(), N);
    let src = tempfile::TempDir::new().unwrap();
    for s in 0..N {
        let wal = if s == own {
            vec![json!(["insert", id, VERSION, ["blob", VERSION], 7])]
        } else {
            Vec::new()
        };
        let one = tempfile::TempDir::new().unwrap();
        crate::convert::source072::plan::replay_bridge_tests::write_case_named(
            one.path(),
            &name,
            &json!({ "generation": generation, "layers": [[]], "wal": wal }),
        );
        std::fs::rename(
            one.path().join("shard-0"),
            src.path().join(format!("shard-{s}")),
        )
        .unwrap();
    }
    for s in 0..N {
        test_store::put_within(src.path(), s, &[], 1 << 20).await;
    }
    test_store::put_within(src.path(), own, &[(blob(id), b"payload".to_vec())], 1 << 20).await;
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let c = convert(
        &locks,
        &dest,
        PrefixedKeys::Tenant,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap();
    let Converted::Verified(carried) = c else {
        panic!("{c:?}")
    };
    assert_eq!(
        (carried.rows, carried.payloads, carried.kv),
        (1, 1, 1),
        "{carried:?}"
    );
    let s = ShardSet::open_for_conversion(
        &to,
        N,
        true,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    let back = s
        .row_answered(&name, id, s.test_credit(1 << 20))
        .await
        .unwrap();
    assert_eq!(
        back.value.as_deref().and_then(|r| r.payload.as_deref()),
        Some(&b"payload"[..]),
        "the row's payload"
    );
    drop(back);
    assert_eq!(
        s.get(&blob(id)).await.unwrap().as_deref(),
        Some(&b"payload"[..]),
        "the record a GET reached"
    );
    s.shutdown().await.unwrap();
}
