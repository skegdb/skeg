// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The verification against the source as it stands, streamed, with no
//! copy of it in memory: each way a destination can differ from its source
//! caught, the ones that leave every count equal included; an untampered
//! destination, legacy, current or routed, passes.

use bytes::Bytes;
use skeg_core::keyspace::stored;

use super::*;
use crate::convert::{SourceLocks, create_destination, lock_reopened, lock_source, test_store};
use crate::shard::shard_for;

const N: usize = 8;

/// A source converted into an unpublished destination, the source still
/// locked: what the verification reads, both sides.
struct Converted2 {
    _out: tempfile::TempDir,
    to: std::path::PathBuf,
    locks: Option<SourceLocks>,
    dest: crate::convert::destination::Destination,
}

async fn converted(data: &std::path::Path) -> Converted2 {
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_reopened(data).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let done = convert(
        &locks,
        &dest,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap();
    assert!(matches!(done, Converted::Verified(_)), "{done:?}");
    Converted2 {
        _out: out,
        to,
        locks: Some(locks),
        dest,
    }
}

async fn verified(
    c: &Converted2,
    prefixed: PrefixedKeys,
) -> io::Result<crate::convert::diagnostics::Diagnostics> {
    let locks = c.locks.as_ref().unwrap();
    verify_streamed(
        locks,
        &c.dest,
        locks.shards().len(),
        prefixed,
        &crate::convert::budget::test_budget(),
    )
    .await
}

fn open(c: &Converted2) -> ShardSet {
    ShardSet::open_for_conversion(
        &c.to,
        N,
        false,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap()
}

/// Everything shard `at` of the destination holds, in one window.
async fn listed(s: &ShardSet, at: usize) -> Vec<crate::shard::Record> {
    let w = s
        .contents_window(
            at,
            crate::shard::Cursor::start(),
            1 << 20,
            1 << 30,
            s.test_credit(1 << 30),
        )
        .await
        .unwrap();
    assert!(
        matches!(w.next, crate::shard::Next::End),
        "shard-{at} in one window"
    );
    w.records
}

/// The first key of the destination that `pick` takes.
async fn first_key(s: &ShardSet, pick: impl Fn(&[u8]) -> bool) -> Vec<u8> {
    for at in 0..N {
        for r in listed(s, at).await {
            if let crate::shard::Record::Key(k) = r
                && pick(&k)
            {
                return k.to_vec();
            }
        }
    }
    panic!("no such key");
}

/// A user's KV record of the destination, outside the reserved namespace
/// (where no user command deletes), and its value.
async fn record(s: &ShardSet) -> (Vec<u8>, Bytes) {
    let key = first_key(s, |k| !crate::shard::is_reserved_key(k)).await;
    let v = s.get(&key).await.unwrap().expect("a KV record reads back");
    (key, v)
}

/// A row's vector and payload as the destination holds them.
async fn row(s: &ShardSet, name: &str, id: u64) -> (Vec<f32>, Option<Bytes>) {
    let vector = s
        .vget_answered(name, id, s.test_credit(1 << 20))
        .await
        .unwrap()
        .value
        .clone()
        .unwrap();
    let payload = listed(s, shard_for(&id.to_le_bytes(), N))
        .await
        .into_iter()
        .find_map(|r| match r {
            crate::shard::Record::Row {
                index,
                id: at,
                payload,
                ..
            } if index == name && at == id => Some(payload),
            _ => None,
        })
        .expect("the row is listed on its shard");
    (vector, payload)
}

/// Shard `at`'s declaration of `name` remade under generation `g`, its
/// rows written back as they were: only the generation differs.
async fn regenerate(s: &ShardSet, name: &str, at: usize, dim: usize, kind: u8, g: u128) {
    let mut rows = Vec::new();
    for r in listed(s, at).await {
        if let crate::shard::Record::Row {
            index,
            id,
            version,
            payload,
        } = r
            && index == name
        {
            let vector = s
                .vget_answered(name, id, s.test_credit(1 << 20))
                .await
                .unwrap()
                .value
                .clone()
                .unwrap();
            rows.push((id, vector, version, payload));
        }
    }
    s.drop_index_on(at, name).await.unwrap();
    s.create_index_on(at, name, dim, kind, g).await.unwrap();
    for (id, vector, version, payload) in rows {
        s.vset_converted_on(at, name, id, vector, Some(version), payload)
            .await
            .unwrap();
    }
}

/// The generation shard `at` declares `name` under.
async fn generation_on(s: &ShardSet, at: usize, name: &str) -> u128 {
    listed(s, at)
        .await
        .into_iter()
        .find_map(|r| match r {
            crate::shard::Record::Index {
                name: n,
                generation,
            } if n == name => Some(generation),
            _ => None,
        })
        .expect("declared")
}

fn legacy() -> tempfile::TempDir {
    super::tests::unpack("store-0.7.2.tgz")
}

fn current() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let tgz = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/store-0.8pre-mixed.tgz");
    assert!(
        std::process::Command::new("tar")
            .arg("-xzf")
            .arg(tgz)
            .arg("-C")
            .arg(d.path())
            .status()
            .unwrap()
            .success()
    );
    d
}

type Tamper = for<'a> fn(
    &'a ShardSet,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>>;

/// Each tamper, on a fresh conversion of `data`, caught: every one is
/// made, and those not caught are named together.
async fn caught(
    data: impl Fn() -> (tempfile::TempDir, std::path::PathBuf),
    tampers: &[(&str, Tamper)],
) {
    let mut missed = Vec::new();
    for (what, tamper) in tampers {
        let (_keep, at) = data();
        let c = converted(&at).await;
        assert!(
            verified(&c, PrefixedKeys::Undeclared)
                .await
                .unwrap()
                .is_empty(),
            "{what}: the untampered destination"
        );
        let s = open(&c);
        tamper(&s).await;
        s.shutdown().await.unwrap();
        if verified(&c, PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .is_empty()
        {
            missed.push(*what);
        }
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_untampered_destination_passes_legacy_current_and_routed() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let c = converted(&d.path().join("data")).await;
    let wrong = verified(&c, PrefixedKeys::Undeclared).await.unwrap();
    assert!(wrong.is_empty(), "legacy: {wrong:?}");
    drop(c);
    let d = current();
    let c = converted(&d.path().join("M-ab").join("data")).await;
    let wrong = verified(&c, PrefixedKeys::Undeclared).await.unwrap();
    assert!(wrong.is_empty(), "current: {wrong:?}");
    drop(c);
    // Routed: each id copied on several shards of the source, one identity.
    let src = tempfile::TempDir::new().unwrap();
    let root = src.path().to_path_buf();
    tokio::task::spawn_blocking(move || super::classify_tests::routed_rows(&root, 2_000, false))
        .await
        .unwrap();
    let c = converted(src.path()).await;
    let wrong = verified(&c, PrefixedKeys::Undeclared).await.unwrap();
    assert!(wrong.is_empty(), "routed: {wrong:?}");
}

/// Keys and rows: missing, extra, changed, on a shard they do not route to.
#[tokio::test(flavor = "multi_thread")]
async fn each_record_that_differs_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let tampers: [(&str, Tamper); 11] = [
        ("a key too many", |s| {
            Box::pin(async move {
                s.set_converted(
                    Bytes::from(stored(0, b"extra")),
                    Bytes::from_static(b"x"),
                    s.test_credit(1 << 20),
                )
                .await
                .unwrap()
            })
        }),
        ("a key missing", |s| {
            Box::pin(async move {
                let (key, _) = record(s).await;
                s.del_converted_on(shard_for(&key, N), Bytes::from(key.clone()))
                    .await
                    .unwrap();
            })
        }),
        ("a key's value changed", |s| {
            Box::pin(async move {
                let (key, _) = record(s).await;
                s.set_converted(
                    Bytes::from(key),
                    Bytes::from_static(b"other"),
                    s.test_credit(1 << 20),
                )
                .await
                .unwrap();
            })
        }),
        ("a key also on a shard it does not route to", |s| {
            Box::pin(async move {
                let (key, v) = record(s).await;
                s.set_converted_on((shard_for(&key, N) + 1) % N, Bytes::from(key), v)
                    .await
                    .unwrap();
            })
        }),
        ("a row too many", |s| {
            Box::pin(async move {
                s.vset_converted(
                    "docs",
                    9_999,
                    vec![1.0, 0.0, 0.0, 0.0],
                    0,
                    None,
                    None,
                    s.test_credit(1 << 20),
                )
                .await
                .unwrap()
            })
        }),
        ("a row missing", |s| {
            Box::pin(async move {
                s.vdel_converted("docs", 102, 0, u64::MAX, s.test_credit(1 << 20))
                    .await
                    .unwrap()
            })
        }),
        ("a row one ulp off", |s| {
            Box::pin(async move {
                let (mut v, p) = row(s, "docs", 100).await;
                v[1] = f32::from_bits(v[1].to_bits() + 1);
                s.vset_converted("docs", 100, v, 0, None, p, s.test_credit(1 << 20))
                    .await
                    .unwrap();
            })
        }),
        ("-0.0 for +0.0", |s| {
            Box::pin(async move {
                let (mut v, p) = row(s, "docs", 101).await;
                v[3] = if v[3].to_bits() == 0 { -0.0 } else { 0.0 };
                s.vset_converted("docs", 101, v, 0, None, p, s.test_credit(1 << 20))
                    .await
                    .unwrap();
            })
        }),
        ("a payload changed", |s| {
            Box::pin(async move {
                let (v, _) = row(s, "docs", 103).await;
                s.vset_converted(
                    "docs",
                    103,
                    v,
                    0,
                    None,
                    Some(Bytes::from_static(b"tag=z")),
                    s.test_credit(1 << 20),
                )
                .await
                .unwrap();
            })
        }),
        // A payload-less write carries the row's payload forward: dropping
        // one takes a tombstone between, which holds none to carry.
        ("a payload dropped", |s| {
            Box::pin(async move {
                let back = s
                    .row_answered("docs", 103, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                let r = back.value.as_deref().unwrap();
                assert!(r.payload.is_some(), "row 103 has a payload");
                let (vector, version) = (r.vector.clone().unwrap(), r.version);
                drop(back);
                s.vdel_converted("docs", 103, 0, version + 1, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                s.vset_converted(
                    "docs",
                    103,
                    vector,
                    0,
                    Some(version + 2),
                    None,
                    s.test_credit(1 << 20),
                )
                .await
                .unwrap();
                let back = s
                    .row_answered("docs", 103, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                let r = back.value.as_deref().unwrap();
                assert!(
                    r.vector.is_some() && r.payload.is_none(),
                    "row 103 live, its payload gone"
                );
            })
        }),
        ("a row also on a shard it does not route to", |s| {
            Box::pin(async move {
                let (v, p) = row(s, "docs", 100).await;
                s.vset_converted_on(
                    (shard_for(&100u64.to_le_bytes(), N) + 1) % N,
                    "docs",
                    100,
                    v,
                    None,
                    p,
                )
                .await
                .unwrap();
            })
        }),
    ];
    caught(
        || {
            let d = legacy();
            let p = d.path().join("data");
            (d, p)
        },
        &tampers,
    )
    .await;
}

/// A row without a payload given an empty one: absent and empty are two
/// things.
#[tokio::test(flavor = "multi_thread")]
async fn an_empty_payload_for_an_absent_one_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&7u64.to_le_bytes(), N)].push((7u64, vec![0.5f32, 0.25, 0.125, 1.0]));
    test_store::write(
        src.path(),
        N,
        &[test_store::Index {
            name: "docs",
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    let c = converted(src.path()).await;
    assert!(
        verified(&c, PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .is_empty(),
        "the untampered destination"
    );
    let s = open(&c);
    let (v, p) = row(&s, "docs", 7).await;
    assert!(p.is_none(), "row 7 has no payload");
    s.vset_converted(
        "docs",
        7,
        v,
        0,
        None,
        Some(Bytes::new()),
        s.test_credit(1 << 20),
    )
    .await
    .unwrap();
    s.shutdown().await.unwrap();
    // The empty blob is also a key the source has not: the payload itself
    // must be named, not only the count.
    let report = verified(&c, PrefixedKeys::Undeclared)
        .await
        .unwrap()
        .into_report();
    assert!(
        report
            .examples()
            .iter()
            .any(|w| w.contains("the payload of row 7 of docs reads back different")),
        "{:?}",
        report.examples()
    );
}

/// A source row holding -0.0 read back as +0.0: told apart by bits, the
/// other way round from the tamper above.
#[tokio::test(flavor = "multi_thread")]
async fn a_positive_zero_for_a_negative_one_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&7u64.to_le_bytes(), N)].push((7u64, vec![0.5f32, -0.0, 0.125, 1.0]));
    test_store::write(
        src.path(),
        N,
        &[test_store::Index {
            name: "docs",
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    let c = converted(src.path()).await;
    assert!(
        verified(&c, PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .is_empty(),
        "the untampered destination"
    );
    let s = open(&c);
    let (mut v, p) = row(&s, "docs", 7).await;
    assert_eq!(v[1].to_bits(), (-0.0f32).to_bits(), "-0.0 carried");
    v[1] = 0.0;
    s.vset_converted("docs", 7, v, 0, None, p, s.test_credit(1 << 20))
        .await
        .unwrap();
    s.shutdown().await.unwrap();
    assert!(
        !verified(&c, PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .is_empty(),
        "not caught"
    );
}

/// One identity missing, another in its place on the same shard: every
/// count the same, the difference only in which.
#[tokio::test(flavor = "multi_thread")]
async fn a_swapped_identity_with_every_count_equal_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let tampers: [(&str, Tamper); 2] = [
        ("a key for another on its shard", |s| {
            Box::pin(async move {
                let (key, v) = record(s).await;
                let at = shard_for(&key, N);
                let other = (0u32..)
                    .map(|i| stored(0, format!("swapped-{i}").as_bytes()))
                    .find(|k| shard_for(k, N) == at)
                    .unwrap();
                s.del_converted_on(shard_for(&key, N), Bytes::from(key.clone()))
                    .await
                    .unwrap();
                s.set_converted_on(at, Bytes::from(other), v).await.unwrap();
            })
        }),
        ("a row for another on its shard", |s| {
            Box::pin(async move {
                let at = shard_for(&102u64.to_le_bytes(), N);
                let other = (10_000u64..)
                    .find(|i| shard_for(&i.to_le_bytes(), N) == at)
                    .unwrap();
                let (v, p) = row(s, "docs", 102).await;
                s.vdel_converted("docs", 102, 0, u64::MAX, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                s.vset_converted("docs", other, v, 0, None, p, s.test_credit(1 << 20))
                    .await
                    .unwrap();
            })
        }),
    ];
    caught(
        || {
            let d = legacy();
            let p = d.path().join("data");
            (d, p)
        },
        &tampers,
    )
    .await;
}

/// A source KV record whose destination key is a row's payload blob, with
/// the same bytes, and a foreign key in the destination making up the count.
/// The blob's key routes to its row's shard, so the record's point read and
/// the row's payload read both reach it and find the same bytes; both sides
/// count one more key on that shard. The collision is the source's, and
/// named.
#[tokio::test(flavor = "multi_thread")]
async fn a_key_colliding_with_a_payload_blob_is_caught_whatever_the_counts() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let data = d.path().join("data");
    let mut c = converted(&data).await;
    let s = open(&c);
    let blob = first_key(&s, |k| {
        crate::shard::payload_blob_of(k).is_some_and(|(tenant, _, _, id, _)| {
            tenant == 0 && shard_for(k, N) == shard_for(&id.to_le_bytes(), N)
        })
    })
    .await;
    let (_, _, name, id, _) = crate::shard::payload_blob_of(&blob).unwrap();
    let value = row(&s, name, id)
        .await
        .1
        .expect("the blob's row has its payload");
    let at = shard_for(&blob, N);
    let kv_read = s.get(&blob).await.unwrap();
    assert_eq!(
        kv_read.as_ref(),
        Some(&value),
        "the record's read finds the payload's bytes"
    );
    let before = listed(&s, at)
        .await
        .iter()
        .filter(|r| matches!(r, crate::shard::Record::Key(_)))
        .count();
    let foreign = (0u32..)
        .map(|i| stored(0, format!("foreign-{i}").as_bytes()))
        .find(|k| shard_for(k, N) == at)
        .unwrap();
    s.set_converted_on(at, Bytes::from(foreign), Bytes::from_static(b"y"))
        .await
        .unwrap();
    let after = listed(&s, at)
        .await
        .iter()
        .filter(|r| matches!(r, crate::shard::Record::Key(_)))
        .count();
    assert_eq!(
        after,
        before + 1,
        "the foreign key makes up the source's one more"
    );
    s.shutdown().await.unwrap();
    drop(s);
    // The source gains the record whose key, owned by the anonymous
    // subject, is that blob's, on the shard its key routes to.
    let source_key = blob[skeg_core::keyspace::OWNER_LEN..].to_vec();
    assert_eq!(
        destination_key(&source_key, PrefixedKeys::Anonymous).as_deref(),
        Some(&blob[..])
    );
    c.locks = None;
    test_store::put(
        &data,
        shard_for(&source_key, N),
        &[(source_key, value.to_vec())],
    )
    .await;
    c.locks = Some(lock_reopened(&data).unwrap());
    let wrong = verified(&c, PrefixedKeys::Anonymous).await.unwrap();
    assert_eq!(wrong.total(), 1, "the collision alone: {wrong:?}");
    let report = wrong.into_report();
    assert!(
        report.examples()[0].contains("have one destination key"),
        "{:?}",
        report.examples()
    );
}

/// An index one shard lost, on a shard none of its rows are on: every row
/// still reads back, that shard has no such index.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_one_shard_does_not_declare_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); N];
    let on = shard_for(&7u64.to_le_bytes(), N);
    shards[on].push((7u64, vec![0.5f32, 0.25, 0.125, 1.0]));
    test_store::write(
        src.path(),
        N,
        &[test_store::Index {
            name: "docs",
            dim: 4,
            shards,
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    let c = converted(src.path()).await;
    assert!(
        verified(&c, PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .is_empty(),
        "the untampered destination"
    );
    let s = open(&c);
    s.drop_index_on((on + 1) % N, "docs").await.unwrap();
    s.shutdown().await.unwrap();
    // Named as the declaration it is, not only as files that read back short.
    let report = verified(&c, PrefixedKeys::Undeclared)
        .await
        .unwrap()
        .into_report();
    assert!(
        report.examples().iter().any(|w| w.contains(&format!(
            "index docs is declared on {} of {N} shards",
            N - 1
        ))),
        "{:?}",
        report.examples()
    );
}

/// Declarations of a current index: one the source has not, and one shard
/// under a generation not the source's, its rows otherwise as they were.
#[tokio::test(flavor = "multi_thread")]
async fn each_declaration_that_differs_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let tampers: [(&str, Tamper); 2] = [
        ("an index the source has not", |s| {
            Box::pin(async move { s.create_index_on(0, "ghost", 4, 4, 7).await.unwrap() })
        }),
        ("a generation not the source's", |s| {
            Box::pin(async move {
                // A shard neither tombstone of `fresh` (9, 21) is on.
                let at = (0..N)
                    .find(|a| {
                        [9u64, 21]
                            .iter()
                            .all(|id| shard_for(&id.to_le_bytes(), N) != *a)
                    })
                    .unwrap();
                let g = generation_on(s, at, "fresh").await;
                regenerate(s, "fresh", at, 4, 4, g + 1).await;
            })
        }),
    ];
    caught(
        || {
            let d = current();
            let p = d.path().join("M-ab").join("data");
            (d, p)
        },
        &tampers,
    )
    .await;
    // Named by both: the enumeration on the shard that declares it, the
    // files' reader as an index under two generations.
    let d = current();
    let c = converted(&d.path().join("M-ab").join("data")).await;
    let s = open(&c);
    let at = (0..N)
        .find(|a| {
            [9u64, 21]
                .iter()
                .all(|id| shard_for(&id.to_le_bytes(), N) != *a)
        })
        .unwrap();
    let g = generation_on(&s, at, "fresh").await;
    regenerate(&s, "fresh", at, 4, 4, g + 1).await;
    s.shutdown().await.unwrap();
    let report = verified(&c, PrefixedKeys::Undeclared)
        .await
        .unwrap()
        .into_report();
    let named = format!("index fresh has generation {:#x} on shard-{at}", g + 1);
    assert!(
        report.examples().iter().any(|w| w.contains(&named)),
        "{:?}",
        report.examples()
    );
    assert!(
        report
            .examples()
            .iter()
            .any(|w| w.contains("index fresh reads back under two generations")),
        "{:?}",
        report.examples()
    );
    // Every shard under one generation not the source's: the files' reader
    // names it against the source's.
    let d = current();
    let c = converted(&d.path().join("M-ab").join("data")).await;
    let s = open(&c);
    let g = generation_on(&s, 0, "fresh").await;
    for at in 0..N {
        regenerate(&s, "fresh", at, 4, 4, g + 1).await;
    }
    s.shutdown().await.unwrap();
    let report = verified(&c, PrefixedKeys::Undeclared)
        .await
        .unwrap()
        .into_report();
    let named = format!(
        "index fresh reads back under generation Some({:x}), the source's {g:#x}",
        g + 1
    );
    assert!(
        report.examples().iter().any(|w| w.contains(&named)),
        "{:?}",
        report.examples()
    );
}

/// A current index's history: a live row's version, a tombstone's version,
/// a tombstone made live, a tombstone the source has not.
#[tokio::test(flavor = "multi_thread")]
async fn each_version_and_tombstone_that_differs_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let tampers: [(&str, Tamper); 4] = [
        ("a live row's version", |s| {
            Box::pin(async move {
                let (v, p) = row(s, "fresh", 0).await;
                s.vset_converted("fresh", 0, v, 0, Some(3), p, s.test_credit(1 << 20))
                    .await
                    .unwrap();
            })
        }),
        ("a tombstone's version", |s| {
            Box::pin(async move {
                s.vdel_converted("fresh", 9, 0, 3, s.test_credit(1 << 20))
                    .await
                    .unwrap()
            })
        }),
        ("a tombstone made live", |s| {
            Box::pin(async move {
                s.vset_converted(
                    "fresh",
                    21,
                    vec![0.5, 0.5, 0.5, 0.5],
                    0,
                    Some(2),
                    None,
                    s.test_credit(1 << 20),
                )
                .await
                .unwrap()
            })
        }),
        ("a tombstone too many", |s| {
            Box::pin(async move {
                let before = s
                    .row_answered("fresh", 9_999, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                assert_eq!(
                    before.value.as_deref().map(|r| r.version),
                    Some(0),
                    "9999 is no id of fresh"
                );
                drop(before);
                s.vdel_converted("fresh", 9_999, 0, 3, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                let after = s
                    .row_answered("fresh", 9_999, s.test_credit(1 << 20))
                    .await
                    .unwrap();
                let r = after.value.as_deref().unwrap();
                assert!(
                    r.vector.is_none() && r.version == 3,
                    "a tombstone of 9999 at version 3"
                );
            })
        }),
    ];
    caught(
        || {
            let d = current();
            let p = d.path().join("M-ab").join("data");
            (d, p)
        },
        &tampers,
    )
    .await;
}

/// A shared lock on shard-0 of `dest`, released `after` on a thread of its
/// own: a holder on its way out, as a process spawned while the destination
/// was open is until it execs.
fn released_after(
    dest: std::path::PathBuf,
    after: std::time::Duration,
) -> Box<dyn FnOnce() + Send> {
    Box::new(move || {
        let held = skeg_platform::DirLock::acquire_shared(&dest.join("shard-0")).unwrap();
        std::thread::spawn(move || {
            std::thread::sleep(after);
            drop(held);
        });
    })
}

/// The files' pass takes the lock of the destination its own reopen has just
/// closed: a holder on its way out is waited for. A source is refused at
/// once, the same holder included.
#[tokio::test(flavor = "multi_thread")]
async fn the_files_pass_waits_for_a_destination_lock_on_its_way_out() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let c = converted(&d.path().join("data")).await;
    let dest = c.dest.path().to_path_buf();
    crate::convert::ROOT_OPENED.lock().push((
        dest.clone(),
        released_after(dest.clone(), std::time::Duration::from_millis(50)),
    ));
    let wrong = verified(&c, PrefixedKeys::Undeclared)
        .await
        .expect("the destination's lock on its way out");
    assert!(wrong.is_empty(), "{wrong:?}");
    crate::convert::ROOT_OPENED.lock().push((
        dest.clone(),
        released_after(dest.clone(), std::time::Duration::from_millis(300)),
    ));
    let e = lock_source(&dest).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::WouldBlock, "{e}");
}

/// A read error in the middle of the destination's enumeration is an error,
/// never the end of what it holds.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_error_part_way_is_an_error_not_an_end() {
    use super::verify_fault_tests::Armed;
    use crate::failpoint::WriteFailpoint::VerifyEnumerationError;
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let c = converted(&d.path().join("data")).await;
    let armed = Armed::new(
        VerifyEnumerationError,
        format!("{}:1", c.to.join("shard-3").display()),
    );
    let e = verified(&c, PrefixedKeys::Undeclared)
        .await
        .expect_err("a cut enumeration read as an end");
    assert!(armed.fired(), "the enumeration's read never failed");
    assert!(
        e.to_string()
            .contains("failpoint: the enumeration's read failed"),
        "{e}"
    );
}

/// A shard whose source holds at least two rows of `docs`: a read of the
/// second is part way through its stream.
async fn two_rows_on(c: &Converted2) -> usize {
    let s = open(c);
    let mut at = None;
    for shard in 0..N {
        let rows = listed(&s, shard)
            .await
            .iter()
            .filter(|r| matches!(r, crate::shard::Record::Row { index, .. } if index == "docs"))
            .count();
        if rows >= 2 {
            at = Some(shard);
            break;
        }
    }
    s.shutdown().await.unwrap();
    at.expect("a shard with two rows of docs")
}

/// A read error part way through the source's streams - a row's vector, a
/// record's value - is an error, never the end of what the source holds.
#[tokio::test(flavor = "multi_thread")]
async fn a_source_read_error_part_way_is_an_error_not_an_end() {
    use super::verify_fault_tests::Armed;
    use crate::failpoint::WriteFailpoint::SourceReadError;
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let c = converted(&d.path().join("data")).await;
    let at = two_rows_on(&c).await;
    for key in [
        format!("docs@shard-{at}:vector:1"),
        format!("shard-{at}:value:1"),
    ] {
        let armed = Armed::new(SourceReadError, key.clone());
        let e = verified(&c, PrefixedKeys::Undeclared)
            .await
            .expect_err(&format!("{key}: a cut source read as an end"));
        assert!(armed.fired(), "{key}: the source's read never failed");
        assert!(
            e.to_string().contains("failpoint: a source read failed"),
            "{key}: {e}"
        );
    }
}

/// A source holding what its verdict could not have taken whole - a payload
/// of a current index at another generation (the verdict's generation
/// ignored), at a version not the row's, a 0.7 payload key of a current
/// index, a record no GET reaches - is an error, not a verified destination:
/// the destination is checked against the source the verdict decided.
#[tokio::test(flavor = "multi_thread")]
async fn a_source_its_verdict_could_not_take_whole_is_an_error() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    type Key = fn(u128, u64) -> Vec<u8>;
    let cases: [(&str, Key); 4] = [
        ("a payload at another generation", |g, v| {
            crate::shard::payload_blob_key(
                0,
                crate::shard::IndexGeneration::new(g + 1),
                "fresh",
                0,
                v,
            )
        }),
        ("a payload at a version not the row's", |g, v| {
            crate::shard::payload_blob_key(
                0,
                crate::shard::IndexGeneration::new(g),
                "fresh",
                0,
                v + 1,
            )
        }),
        ("a 0.7 payload key of a current index", |_, _| {
            crate::shard::payload_key(0, "fresh", 0)
        }),
        ("a record no GET reaches", |_, _| {
            let own = shard_for(&0u64.to_le_bytes(), N);
            (0u32..)
                .map(|i| format!("stray-{i}").into_bytes())
                .find(|k| shard_for(k, N) != own)
                .unwrap()
        }),
    ];
    let mut missed = Vec::new();
    for (what, key) in cases {
        let d = current();
        let data = d.path().join("M-ab").join("data");
        let mut c = converted(&data).await;
        assert!(
            verified(&c, PrefixedKeys::Undeclared)
                .await
                .unwrap()
                .is_empty(),
            "{what}: the untampered destination"
        );
        let s = open(&c);
        let own = shard_for(&0u64.to_le_bytes(), N);
        let g = generation_on(&s, own, "fresh").await;
        let version = listed(&s, own)
            .await
            .into_iter()
            .find_map(|r| match r {
                crate::shard::Record::Row {
                    index,
                    id: 0,
                    version,
                    ..
                } if index == "fresh" => Some(version),
                _ => None,
            })
            .expect("row 0 of fresh");
        s.shutdown().await.unwrap();
        c.locks = None;
        test_store::put(&data, own, &[(key(g, version), b"v".to_vec())]).await;
        c.locks = Some(lock_reopened(&data).unwrap());
        match verified(&c, PrefixedKeys::Undeclared).await {
            Err(e)
                if e.to_string()
                    .contains("reads otherwise than its verdict decided") => {}
            other => missed.push(format!("{what}: {other:?}")),
        }
    }
    assert!(missed.is_empty(), "not refused: {missed:#?}");
}

/// A routed source whose copies of one id differ - a payload changed on one
/// of its two shards after the conversion - is an error: the destination's
/// one row cannot be both.
#[tokio::test(flavor = "multi_thread")]
async fn routed_copies_that_differ_are_an_error() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = tempfile::TempDir::new().unwrap();
    let root = src.path().to_path_buf();
    tokio::task::spawn_blocking(move || super::classify_tests::routed_rows(&root, 2_000, false))
        .await
        .unwrap();
    let mut c = converted(src.path()).await;
    assert!(
        verified(&c, PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .is_empty(),
        "the untampered destination"
    );
    // Row 4 is copied on its home shard and the next.
    let n = c.locks.as_ref().unwrap().shards().len();
    let (home, copy) = (4 % n, (4 % n + 1) % n);
    let key = test_store::payload_key("r", 4);
    c.locks = None;
    let (locks, budget) = (
        lock_reopened(src.path()).unwrap(),
        crate::convert::budget::test_budget(),
    );
    for shard in [home, copy] {
        let held = crate::convert::source_kv::SourceKv::open(&locks, shard, &budget)
            .await
            .unwrap();
        assert_eq!(
            held.value(&key, &budget)
                .unwrap()
                .map(|v| v.bytes().to_vec()),
            Some(4u64.to_le_bytes().to_vec()),
            "row 4's payload on shard-{shard}"
        );
    }
    drop(locks);
    test_store::put(src.path(), copy, &[(key, 5u64.to_le_bytes().to_vec())]).await;
    c.locks = Some(lock_reopened(src.path()).unwrap());
    let e = verified(&c, PrefixedKeys::Undeclared)
        .await
        .expect_err("two copies taken for one row");
    assert!(e.to_string().contains("copies of row 4 of r differ"), "{e}");
}

/// A row too many on one shard and one missing on another: every index's
/// total the source's, the extra row named on its shard.
#[tokio::test(flavor = "multi_thread")]
async fn a_row_too_many_against_one_missing_elsewhere_is_named_on_its_shard() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let c = converted(&d.path().join("data")).await;
    let s = open(&c);
    let extra = shard_for(&9_999u64.to_le_bytes(), N);
    let docs = |r: &crate::shard::Record| matches!(r, crate::shard::Record::Row { index, .. } if index == "docs");
    let mut gone = None;
    for at in (0..N).filter(|at| *at != extra) {
        if let Some(crate::shard::Record::Row { id, .. }) =
            listed(&s, at).await.into_iter().find(|r| docs(r))
        {
            gone = Some((id, at));
            break;
        }
    }
    let (gone, on) = gone.expect("a row of docs off the extra row's shard");
    let held = listed(&s, extra).await.iter().filter(|r| docs(r)).count();
    s.vset_converted(
        "docs",
        9_999,
        vec![1.0, 0.0, 0.0, 0.0],
        0,
        None,
        None,
        s.test_credit(1 << 20),
    )
    .await
    .unwrap();
    s.vdel_converted("docs", gone, 0, u64::MAX, s.test_credit(1 << 20))
        .await
        .unwrap();
    s.shutdown().await.unwrap();
    let report = verified(&c, PrefixedKeys::Undeclared)
        .await
        .unwrap()
        .into_report();
    let named = format!(
        "docs: {} live rows on shard-{extra}, the source {held}",
        held + 1
    );
    assert!(
        report.examples().iter().any(|w| w.contains(&named)),
        "row {gone} gone from shard-{on}: {:?}",
        report.examples()
    );
}

/// A legacy-sourced index: its generation is the conversion's to choose, but
/// it chooses one. A shard declaring it under another is caught - on that
/// shard by the enumeration, and by the files' reader as an index under two.
#[tokio::test(flavor = "multi_thread")]
async fn a_legacy_index_one_shard_declares_under_another_generation_is_caught() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let d = legacy();
    let c = converted(&d.path().join("data")).await;
    let s = open(&c);
    let first = generation_on(&s, 0, "docs").await;
    let at = 1;
    let id = listed(&s, at)
        .await
        .into_iter()
        .find_map(|r| match r {
            crate::shard::Record::Row { index, id, .. } if index == "docs" => Some(id),
            _ => None,
        })
        .expect("a row of docs on shard-1");
    let (vector, _) = row(&s, "docs", id).await;
    regenerate(&s, "docs", at, vector.len(), 1, first + 1).await;
    assert_eq!(
        generation_on(&s, at, "docs").await,
        first + 1,
        "shard-1 under another generation"
    );
    s.shutdown().await.unwrap();
    let report = verified(&c, PrefixedKeys::Undeclared)
        .await
        .unwrap()
        .into_report();
    let named = format!(
        "index docs has generation {:#x} on shard-{at}, {first:#x} expected",
        first + 1
    );
    assert!(
        report.examples().iter().any(|w| w.contains(&named)),
        "{:?}",
        report.examples()
    );
    assert!(
        report
            .examples()
            .iter()
            .any(|w| w.contains("index docs reads back under two generations")),
        "{:?}",
        report.examples()
    );
}

/// What a verification under a cap came to.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Under {
    Verified,
    /// A budget refusal, by the name of what was refused.
    Refused(String),
}

/// The verification of `c` alone under `cap`: verified with nothing
/// differing, or a budget refusal. Anything else fails the test.
async fn under(c: &Converted2, cap: u64) -> Under {
    let budget = crate::convert::budget::Budget::new(cap).unwrap();
    let locks = c.locks.as_ref().unwrap();
    match verify_streamed(
        locks,
        &c.dest,
        locks.shards().len(),
        PrefixedKeys::Undeclared,
        &budget,
    )
    .await
    {
        Ok(wrong) => {
            assert!(wrong.is_empty(), "at {cap} B: {wrong:?}");
            Under::Verified
        }
        Err(e) => {
            let text = e.to_string();
            let what = text
                .strip_prefix("memory budget: ")
                .and_then(|t| t.split_once(" needs "))
                .map(|(what, _)| what.to_owned());
            Under::Refused(
                what.unwrap_or_else(|| panic!("at {cap} B, not a budget refusal: {text}")),
            )
        }
    }
}

/// One shard, `docs` of 16 rows at dim 16, each with a payload of 320 KiB:
/// a row's read-back wider than the two windows that read a replay's sort.
async fn wide_rows() -> tempfile::TempDir {
    let src = tempfile::TempDir::new().unwrap();
    let rows: Vec<(u64, Vec<f32>)> = (0..16u64)
        .map(|id| (id, vec![id as f32 + 1.0; 16]))
        .collect();
    test_store::write(
        src.path(),
        1,
        &[test_store::Index {
            name: "docs",
            dim: 16,
            shards: vec![rows],
        }],
    );
    let payloads: Vec<(Vec<u8>, Vec<u8>)> = (0..16u64)
        .map(|id| (test_store::payload_key("docs", id), vec![7u8; 320 << 10]))
        .collect();
    test_store::put(src.path(), 0, &payloads).await;
    src
}

/// What the verification charges before any of its sorts exists: the
/// destination measured and reopened, its indexes reopened, a source
/// shard's keys opened.
const BEFORE_THE_SORTS: [&str; 4] = [
    "measuring the destination to verify it",
    "reopening the destination to verify it (recovery, resident)",
    "a source shard's key index and its recovery",
    "reopening the destination's indexes to verify it",
];

/// A verification's replay sorts take what their phase leaves, never a
/// fixed size: under caps below one sort's ceiling the verification still
/// passes, the windows that read each sort full charged beside it; under
/// caps too small for what comes before the sorts, that is what is refused,
/// by name.
#[tokio::test(flavor = "multi_thread")]
async fn a_verification_below_its_sorts_ceiling_passes_or_refuses_what_comes_before_them() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = wide_rows().await;
    let c = converted(src.path()).await;
    // Above the ceiling with room for the windows, just above it (the sort
    // at its ceiling leaves the windows less than they take), below it.
    for cap in [20 << 20, 17_039_360, 16 << 20, 8 << 20, 5 << 20] {
        assert_eq!(under(&c, cap).await, Under::Verified, "at {cap} B");
    }
    // At 2 MiB the destination's reopen itself is admitted, its measure no
    // longer held beside it, and what is refused is the next charge before
    // the sorts: its indexes. Below, the reopen.
    assert_eq!(
        under(&c, 2 << 20).await,
        Under::Refused(BEFORE_THE_SORTS[3].to_owned()),
        "at 2 MiB"
    );
    assert_eq!(
        under(&c, 3 << 19).await,
        Under::Refused(BEFORE_THE_SORTS[1].to_owned()),
        "at 1.5 MiB"
    );
    drop(c);
    // A versioned source, its segments read through two windows each and
    // its rows narrow: the windows are what its replay's sort leaves room
    // for, under a cap whose free space is below that sort's ceiling.
    let d = current();
    let c = converted(&d.path().join("M-ab").join("data")).await;
    assert_eq!(
        under(&c, 20 << 20).await,
        Under::Verified,
        "0.8pre at 20 MiB"
    );
}

/// Diagnostic: the same verification under every cap from 20 MiB down by
/// 256 KiB. Each passes or is refused what comes before the sorts; no cap
/// passes below one that is refused.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "diagnostic: cargo test -p skeg-server --lib convert::copy::verify_stream_tests::a_verification_under_every_cap -- --include-ignored --nocapture"]
async fn a_verification_under_every_cap() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let stores: [(&str, tempfile::TempDir, std::path::PathBuf); 2] = {
        let wide = wide_rows().await;
        let current = current();
        let (w, m) = (
            wide.path().to_path_buf(),
            current.path().join("M-ab").join("data"),
        );
        [("wide rows", wide, w), ("0.8pre mixed", current, m)]
    };
    for (store, _dir, data) in &stores {
        let c = converted(data).await;
        let mut refused_above = None;
        for step in (4..=80u64).rev() {
            let cap = step * (256 << 10);
            let at = under(&c, cap).await;
            println!("UNDER-CAP {store} cap={cap} {at:?}");
            match &at {
                Under::Verified => assert_eq!(
                    refused_above, None,
                    "{store}: verified at {cap} B below a refusal"
                ),
                Under::Refused(what) => {
                    assert!(
                        BEFORE_THE_SORTS.contains(&what.as_str()),
                        "{store} at {cap} B: {what} refused"
                    );
                    refused_above.get_or_insert(cap);
                }
            }
        }
    }
}
