// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The engine's floor from what the verdict decided: each destination key
//! counted on the shard that will hold it, as long as the declaration makes
//! it; each carried payload on its row's shard; each index's rows. Counted
//! by hand here, never by the code under test.

use std::path::Path;
use std::sync::Arc;

use super::*;
use crate::convert::budget::{KeyTable, key_index_bytes, segments};
use crate::convert::classify::FloorCounts;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};

const N: usize = 3;
const NAME: &str = "docs";
const ROWS: u64 = 16;

/// A payload blob's key in the destination: tenant, marker, generation,
/// name, id, version.
fn blob_len(name: &str) -> u64 {
    (16 + 3 + 16 + name.len() + 8 + 8) as u64
}

fn zeros_then(rest: &[u8]) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k.extend_from_slice(rest);
    k
}

/// Three records: a short key, a key whose first sixteen bytes are zero,
/// and one whose first sixteen are not - a tenant's or the anonymous
/// subject's, as declared. The short one and the prefixed one are picked so
/// that their owner's zeros move them to another shard.
fn records() -> Vec<Vec<u8>> {
    let moved = |k: &Vec<u8>| shard_for(&zeros_then(k), N) != shard_for(k, N);
    let short = (0u8..).map(|i| vec![b'a', i]).find(moved).unwrap();
    let prefixed = (0u8..)
        .map(|i| {
            let mut k = vec![7u8; 16];
            k.push(i);
            k
        })
        .find(moved)
        .unwrap();
    vec![short, zeros_then(b"z"), prefixed]
}

/// Whether a GET reaches row `id`'s payload key: the key routes to the shard
/// the row is on.
fn reached(id: u64) -> bool {
    shard_for(&test_store::payload_key(NAME, id), N) == shard_for(&id.to_le_bytes(), N)
}

/// The rows with a payload: one whose key a GET reaches and one it does not,
/// each `p`, and an empty one.
fn payloads() -> [(u64, Vec<u8>); 3] {
    let on = (0..ROWS).find(|&i| reached(i)).unwrap();
    let off = (0..ROWS).find(|&i| !reached(i)).unwrap();
    let empty = (0..ROWS).find(|&i| i != on && i != off).unwrap();
    [
        (on, b"p".to_vec()),
        (off, b"p".to_vec()),
        (empty, Vec::new()),
    ]
}

fn carried() -> Vec<(&'static str, u64)> {
    payloads().iter().map(|(id, _)| (NAME, *id)).collect()
}

/// Index `docs`, rows 0..ROWS on the shards their ids route to, the
/// [`payloads`] on theirs; the records each on the shard its key routes to.
async fn store(root: &Path, extra: &[(usize, Vec<u8>, Vec<u8>)]) {
    let mut shards = vec![Vec::new(); N];
    for id in 0..ROWS {
        shards[shard_for(&id.to_le_bytes(), N)].push((id, vec![id as f32, 1.0]));
    }
    test_store::write(
        root,
        N,
        &[Index {
            name: NAME,
            dim: 2,
            shards,
        }],
    );
    let mut by_shard: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); N];
    for (id, p) in payloads() {
        by_shard[shard_for(&id.to_le_bytes(), N)].push((test_store::payload_key(NAME, id), p));
    }
    for k in records() {
        by_shard[shard_for(&k, N)].push((k, b"v".to_vec()));
    }
    for (s, k, v) in extra {
        by_shard[*s].push((k.clone(), v.clone()));
    }
    for (s, records) in by_shard.iter().enumerate() {
        test_store::put_within(root, s, records, 1 << 20).await;
    }
}

/// The tables the floor wants for these destination keys and payload rows. A
/// payload whose source key a GET reaches is also a record under that key.
fn tables(keys: &[Vec<u8>], payloads: &[(&str, u64)]) -> Vec<KeyTable> {
    let mut t = vec![KeyTable::default(); N];
    let reached = payloads
        .iter()
        .map(|(name, id)| test_store::payload_key(name, *id))
        .filter(|k| {
            let id = u64::from_le_bytes(k[k.len() - 8..].try_into().unwrap());
            shard_for(k, N) == shard_for(&id.to_le_bytes(), N)
        });
    for k in keys.iter().cloned().chain(reached.map(|k| zeros_then(&k))) {
        let k = &k;
        let s = &mut t[shard_for(k, N)];
        s.keys += 1;
        s.key_bytes += k.len() as u64;
    }
    for (name, id) in payloads {
        let s = &mut t[shard_for(&id.to_le_bytes(), N)];
        s.keys += 1;
        s.key_bytes += blob_len(name);
    }
    t
}

async fn counted(root: &Path, prefixed: PrefixedKeys) -> (SourceContent, FloorCounts, Arc<Budget>) {
    let locks = lock_reopened(root).unwrap();
    let budget = crate::convert::budget::test_budget();
    let scratch = tempfile::TempDir::new().unwrap();
    match read_counted(&locks, &budget, scratch.path(), prefixed)
        .await
        .unwrap()
    {
        Ok((content, counts)) => (content, counts, budget),
        Err(report) => panic!("undecided: {:?}", report.examples()),
    }
}

/// Each destination key on the shard that will hold it, its length the
/// transformed key's: the declaration moves a prefixed key, and every
/// anonymous key gains its owner's sixteen zeros. Payloads present or empty
/// are carried, absent ones are not; every live row counted once.
#[tokio::test(flavor = "multi_thread")]
async fn the_counts_are_the_destinations_keys_payloads_and_rows() {
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let [short, zero, prefixed] = <[Vec<u8>; 3]>::try_from(records()).unwrap();
    let payloads = carried();
    for (declared, last) in [
        (PrefixedKeys::Tenant, prefixed.clone()),
        (PrefixedKeys::Anonymous, zeros_then(&prefixed)),
    ] {
        let keys = [zeros_then(&short), zeros_then(&zero), last];
        let (_, counts, _) = counted(src.path(), declared).await;
        assert_eq!(counts.tables, tables(&keys, &payloads), "{declared:?}");
        assert_eq!(counts.rows, vec![(NAME.to_owned(), ROWS)], "{declared:?}");
        assert_eq!(counts.undeclared, 0, "{declared:?}");
        let (floor, tables) = counts.floor().unwrap();
        // The value caches cost nothing past each shard's resident charge,
        // which pays for them: no term of their own.
        assert_eq!(floor.value_cache_per_shard, 0, "{declared:?}");
        let indexes: u64 = tables
            .iter()
            .map(|t| key_index_bytes(t.keys, t.key_bytes).unwrap())
            .sum();
        assert_eq!(
            floor_bytes(&floor, tables),
            Some(indexes + floor.query_cache_process),
            "{declared:?}"
        );
    }
    // The shard is the transformed key's, not the source's: both keys move.
    assert_ne!(shard_for(&zeros_then(&short), N), shard_for(&short, N));
    assert_ne!(
        shard_for(&zeros_then(&prefixed), N),
        shard_for(&prefixed, N)
    );
}

/// Without a declaration a prefixed key has no destination: the counts say
/// so, and no floor is made of them.
#[tokio::test(flavor = "multi_thread")]
async fn an_undeclared_prefixed_key_leaves_no_floor() {
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let (_, counts, _) = counted(src.path(), PrefixedKeys::Undeclared).await;
    assert_eq!(counts.undeclared, 1);
    assert!(counts.floor().is_none());
}

/// A conversion the declaration does not decide is INCOMPLETE before any
/// floor is asked: the asks are the verdict's alone.
#[tokio::test(flavor = "multi_thread")]
async fn a_conversion_without_a_declaration_asks_no_floor() {
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let locks = lock_reopened(src.path()).unwrap();
    let read = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    drop(
        counted_verdict(&locks, &read, scratch.path(), PrefixedKeys::Undeclared)
            .await
            .unwrap()
            .unwrap(),
    );
    let reading = read.asks().seen.load(std::sync::atomic::Ordering::Acquire);
    drop(locks);
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    match convert(&locks, &dest, PrefixedKeys::Undeclared, &budget)
        .await
        .unwrap()
    {
        Converted::Incomplete(why) => assert!(
            why.examples
                .iter()
                .any(|w| w.contains("--declare-prefixed-keys")),
            "{why:?}"
        ),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        budget
            .asks()
            .seen
            .load(std::sync::atomic::Ordering::Acquire),
        reading,
        "an ask past the verdict"
    );
}

/// A record shaped like a payload of a live row but on another shard than
/// the row's, where its own key routes: a user's record, carried and counted
/// as one; the row's payload is not counted for it.
#[tokio::test(flavor = "multi_thread")]
async fn a_payload_shaped_record_off_its_rows_shard_is_counted_as_a_record() {
    let id = (0..ROWS)
        .find(|&i| !reached(i) && payloads().iter().all(|(p, _)| *p != i))
        .unwrap();
    let key = test_store::payload_key(NAME, id);
    let at = shard_for(&key, N);
    assert_ne!(
        at,
        shard_for(&id.to_le_bytes(), N),
        "the record must be off its row's shard"
    );
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[(at, key.clone(), b"mine".to_vec())]).await;
    let [short, zero, prefixed] = <[Vec<u8>; 3]>::try_from(records()).unwrap();
    let keys = [
        zeros_then(&short),
        zeros_then(&zero),
        prefixed,
        zeros_then(&key),
    ];
    let (_, counts, _) = counted(src.path(), PrefixedKeys::Tenant).await;
    assert_eq!(counts.tables, tables(&keys, &carried()));
    assert_eq!(counts.rows, vec![(NAME.to_owned(), ROWS)]);
}

/// Rows pushed by a replay later not taken are not counted: the counts are
/// of what the verdict keeps, after every exclusion.
#[tokio::test(flavor = "multi_thread")]
async fn an_excluded_replay_counts_no_row() {
    use crate::convert::classify::{Classifier, Meta};
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let locks = lock_reopened(src.path()).unwrap();
    let budget = crate::convert::budget::test_budget();
    let scratch = tempfile::TempDir::new().unwrap();
    let routed = std::collections::BTreeSet::new();
    let meta = Meta {
        generations: [(NAME, 0u128)].into(),
        dim: &|_| Some(4),
        routed: &routed,
    };
    let mut c = Classifier::new(
        meta,
        N,
        PrefixedKeys::Tenant,
        &budget,
        scratch.path(),
        crate::convert::classify::sort_charge(),
    )
    .unwrap();
    let on = |id: u64| shard_for(&id.to_le_bytes(), N);
    for id in 0..ROWS {
        c.push_row(NAME, id, on(id), 0, false, None).unwrap();
    }
    c.exclude(NAME, 0);
    let mut diagnostics = crate::convert::diagnostics::Diagnostics::new(&budget).unwrap();
    let counts = c
        .finish(&locks, &budget, scratch.path(), &mut diagnostics)
        .await
        .unwrap();
    let kept = (0..ROWS).filter(|&id| on(id) != 0).count() as u64;
    assert!(kept > 0 && kept < ROWS, "the case proves nothing");
    assert_eq!(counts.rows, vec![(NAME.to_owned(), kept)]);
}

/// The counts hold their credit while they live - their names and their
/// tables - and give it back when dropped.
#[tokio::test(flavor = "multi_thread")]
async fn the_counts_hold_their_credit_while_they_live() {
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let (content, counts, budget) = counted(src.path(), PrefixedKeys::Tenant).await;
    drop(content);
    let held = budget.reserved();
    let least = (N * std::mem::size_of::<KeyTable>() + NAME.len()) as u64;
    assert!(
        held >= least,
        "{held} reserved, the counts hold at least {least}"
    );
    drop(counts);
    assert_eq!(budget.reserved(), 0, "credit outlived the counts");
}

/// A shard's segments: two per index and shard, and a run per full flush of
/// the index's rows (a conversion's flush); at the flush's edges and past
/// what a u64 holds.
#[test]
fn segments_are_counted_at_the_flushs_edges() {
    let flush = crate::shard::CONVERSION_FLUSH_ROWS as u64;
    for (rows, runs) in [
        (0, 0),
        (flush - 1, 0),
        (flush, 1),
        (flush + 1, 1),
        (2 * flush, 2),
    ] {
        assert_eq!(segments(3, [rows]), Some(6 + runs), "{rows}");
    }
    assert_eq!(segments(3, [flush, flush - 1, 0]), Some(3 * 6 + 1));
    assert_eq!(segments(3, []), Some(0));
    assert_eq!(
        segments(u64::MAX / 2 + 1, [0]),
        None,
        "2 x shards overflows"
    );
    assert_eq!(segments(u64::MAX / 2, [0]), Some(u64::MAX - 1));
    assert_eq!(segments(u64::MAX / 2, [0, 0]), None, "the sum overflows");
}

/// A key table's count and bytes are checked: past a u64, no table.
#[test]
fn a_key_table_refuses_what_overflows() {
    let mut t = KeyTable {
        keys: 1,
        key_bytes: u64::MAX - 1,
    };
    assert_eq!(t.add(1), Some(()));
    assert_eq!(
        t,
        KeyTable {
            keys: 2,
            key_bytes: u64::MAX
        }
    );
    assert_eq!(t.add(1), None);
    let mut t = KeyTable {
        keys: u64::MAX,
        key_bytes: 0,
    };
    assert_eq!(t.add(0), None);
}

/// A count past a u64 - a table's bytes, an index's rows - leaves no floor,
/// the counts kept as they were.
#[tokio::test(flavor = "multi_thread")]
async fn a_count_past_a_u64_leaves_no_floor() {
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let (_, mut counts, _) = counted(src.path(), PrefixedKeys::Tenant).await;
    let key = b"k".to_vec();
    let at = shard_for(&zeros_then(&key), N);
    counts.tables[at] = KeyTable {
        keys: 0,
        key_bytes: u64::MAX,
    };
    counts.record(&[key.as_slice()]);
    assert_eq!(
        counts.tables[at],
        KeyTable {
            keys: 0,
            key_bytes: u64::MAX
        }
    );
    assert!(counts.floor().is_none(), "a table's bytes past a u64");
    let (_, mut counts, _) = counted(src.path(), PrefixedKeys::Tenant).await;
    counts.rows[0].1 = u64::MAX;
    counts.row(NAME, 0, false);
    assert!(counts.floor().is_none(), "an index's rows past a u64");
    let (_, mut counts, _) = counted(src.path(), PrefixedKeys::Tenant).await;
    counts.row("no such index", 0, false);
    assert!(
        counts.floor().is_none(),
        "a row of an index the counts do not name"
    );
}

/// Counting a record, a prefixed one or a payload's key, allocates nothing:
/// its destination key is never made, its shard and length taken from the
/// source key's parts.
#[tokio::test(flavor = "multi_thread")]
async fn counting_a_key_allocates_nothing() {
    let src = tempfile::TempDir::new().unwrap();
    store(src.path(), &[]).await;
    let [short, zero, prefixed] = <[Vec<u8>; 3]>::try_from(records()).unwrap();
    for declared in [
        PrefixedKeys::Tenant,
        PrefixedKeys::Anonymous,
        PrefixedKeys::Undeclared,
    ] {
        let (_, mut counts, _) = counted(src.path(), declared).await;
        let none = Budget::new(1).unwrap();
        let (tenant, generation, id, version) = (
            7u128.to_le_bytes(),
            3u128.to_le_bytes(),
            1u64.to_le_bytes(),
            2u64.to_le_bytes(),
        );
        let excess = crate::counting_allocator::excess_over(&none.governor(), || {
            for k in [&short, &zero, &prefixed] {
                counts.record(&[k.as_slice()]);
            }
            counts.record(&crate::convert::copy::legacy_payload_parts(
                &tenant, NAME, &id,
            ));
            counts.record(&crate::convert::copy::payload_parts(
                &tenant,
                &generation,
                NAME,
                &id,
                &version,
            ));
            counts.row(NAME, 1, true);
        });
        assert_eq!(excess, 0, "{declared:?}");
    }
}

/// A key's shard from its parts is the shard of the key they make, at every
/// split and across the hash's length classes.
#[test]
fn a_key_s_shard_from_its_parts_is_the_whole_key_s() {
    for len in [
        0usize, 1, 3, 4, 8, 9, 16, 17, 128, 129, 240, 241, 255, 256, 1024, 1025,
    ] {
        let key: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
        for n in [1usize, 2, 3, 7, 8] {
            for cut in [0, len / 3, len / 2, len] {
                let (a, b) = key.split_at(cut);
                assert_eq!(
                    crate::shard::shard_for_parts([a, b], n),
                    shard_for(&key, n),
                    "len {len} cut {cut} n {n}"
                );
            }
        }
    }
}

const FLOOR_WATCH_CHILD: &str = "SKEG_FLOOR_WATCH_CHILD";
/// Shards and index names enough that the counts' own memory is far past
/// what an allocator's rounding hides.
const WIDE: usize = 64;
const NAMES: usize = 40;

fn long_names() -> Vec<String> {
    (0..NAMES).map(|i| format!("ix{i:0>120}")).collect()
}

/// A store of [`NAMES`] indexes of long names, rows 0..ROWS each, every
/// shard's log in small segments.
async fn named_store(root: &Path) {
    let names = long_names();
    let indexes: Vec<Index> = names
        .iter()
        .map(|name| {
            let mut shards = vec![Vec::new(); N];
            for id in 0..ROWS {
                shards[shard_for(&id.to_le_bytes(), N)].push((id, vec![id as f32, 1.0]));
            }
            Index {
                name,
                dim: 2,
                shards,
            }
        })
        .collect();
    test_store::write(root, N, &indexes);
    // One record, on the shard its key routes to.
    let at = shard_for(b"k", N);
    for s in 0..N {
        let records = if s == at {
            vec![(b"k".to_vec(), b"v".to_vec())]
        } else {
            Vec::new()
        };
        test_store::put_within(root, s, &records, 1 << 20).await;
    }
}

/// The bytes the counts' own buffers hold: their tables, their entries and
/// each name, by capacity.
fn held_by(counts: &crate::convert::classify::FloorCounts) -> u64 {
    (counts.tables.capacity() * std::mem::size_of::<KeyTable>()
        + counts.rows.capacity() * std::mem::size_of::<(String, u64)>()
        + counts.dims.capacity() * std::mem::size_of::<Option<u32>>()
        + counts.payloads.capacity() * std::mem::size_of::<bool>()
        + counts.rows.iter().map(|(n, _)| n.capacity()).sum::<usize>()) as u64
}

/// The errors these paths return, each of a size fixed by its type: a
/// refusal naming a charge's literal, or a shard its verification could not
/// read, over an error of the platform's. `None` for anything else.
fn expected_error(e: &std::io::Error) -> Option<&'static str> {
    use crate::convert::classify::Unverified;
    let inner = e.get_ref()?;
    if let Some(Refusal::Exceeds { what, .. } | Refusal::Overflow { what }) =
        inner.downcast_ref::<Refusal>()
    {
        return matches!(what, std::borrow::Cow::Borrowed(_)).then_some("refusal");
    }
    let u = inner.downcast_ref::<Unverified>()?;
    (u.source.raw_os_error().is_some() && u.source.get_ref().is_none()).then_some("unverified")
}

/// The counts' memory against their credit, every thread of a child of its
/// own watched, one watch a phase: made, held and dropped, holding exactly
/// their buffers' credit and nothing past it; held past the read's content
/// and dropped after it; their charge refused, by the ask, by the cap and by
/// an overflow; the verdict refused at every ask, by caps too small and
/// failing on I/O after the counts are made. An error of an expected type
/// holds at most `E` past the credit - what `io::Error` adds around its
/// payload, measured once, and the largest payload's type -
/// whatever its text; once dropped, the heap is back where the watch began.
#[test]
fn the_counts_live_within_their_credit_and_leave_none() {
    if std::env::var_os(FLOOR_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::floor_tests::the_counts_live_within_their_credit_and_leave_none",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(FLOOR_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("FLOOR-WATCH "))
            .collect();
        for phase in [
            "made",
            "held",
            "refused",
            "refused-by-cap",
            "overflow",
            "io-error",
        ] {
            assert_eq!(
                lines
                    .iter()
                    .filter(|l| l.contains(&format!(" phase={phase} ")))
                    .count(),
                1,
                "{phase}: {stdout}"
            );
        }
        assert!(
            lines
                .iter()
                .filter(|l| l.contains(" phase=verdict-refused "))
                .count()
                > 10,
            "{stdout}"
        );
        assert!(
            lines.iter().any(|l| l.contains(" phase=verdict-by-cap ")),
            "no cap refused the verdict: {stdout}"
        );
        let field = |l: &str, k: &str| -> i64 {
            l.split(&format!(" {k}="))
                .nth(1)
                .unwrap()
                .split(' ')
                .next()
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        };
        let e = stdout
            .lines()
            .find_map(|l| l.split("FLOOR-E ").nth(1))
            .expect("no E")
            .trim()
            .parse::<i64>()
            .unwrap();
        for l in &lines {
            // The heap where the watch began or below: what was made before
            // it and freed during it is not the phase's.
            assert!(
                l.contains(" ok=true ") && l.contains(" after=0 ") && field(l, "heap") <= 0,
                "{l}"
            );
            let cap = if l.contains(" phase=made ") || l.contains(" phase=held ") {
                0
            } else {
                e
            };
            assert!(
                field(l, "deficit") <= cap,
                "past the credit and E = {cap}: {l}"
            );
        }
        return;
    }
    use crate::convert::classify::{FloorCounts, Unverified};
    use crate::counting_allocator::{ProcessWatch, process_live_bytes};
    // What `io::Error` adds around a payload, measured once on each type
    // these paths return: the same box whatever the payload.
    let wrap = |make: &dyn Fn() -> std::io::Error, size: usize| -> u64 {
        let before = process_live_bytes();
        let e = make();
        let wrap = (process_live_bytes() - before) as u64 - size as u64;
        drop(e);
        wrap
    };
    let refusal = wrap(
        &|| std::io::Error::other(Refusal::Overflow { what: "".into() }),
        std::mem::size_of::<Refusal>(),
    );
    let unverified = wrap(
        &|| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                Unverified {
                    shard: 0,
                    source: std::io::Error::from_raw_os_error(13),
                },
            )
        },
        std::mem::size_of::<Unverified>(),
    );
    assert_eq!(refusal, unverified, "the wrapper depends on its payload");
    let e_cap =
        refusal + std::mem::size_of::<Refusal>().max(std::mem::size_of::<Unverified>()) as u64;
    println!("FLOOR-E {e_cap}");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let names = long_names();
    let map: std::collections::BTreeMap<&str, u128> =
        names.iter().map(|n| (n.as_str(), 0u128)).collect();
    let dims = |_: &str| Some(4);
    // The counts alone, on a budget holding nothing else: their buffers'
    // credit, exactly, is all there is.
    let budget = Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let (ok, heap, seen) = crate::convert::unrecorded(|| {
        let watch = ProcessWatch::arm(&governor);
        let counts = FloorCounts::new(&map, &dims, WIDE, PrefixedKeys::Anonymous, &budget).unwrap();
        let ok = budget.reserved() == held_by(&counts)
            && counts.tables.len() == WIDE
            && counts.rows.len() == NAMES;
        drop(counts);
        let seen = watch.finish();
        (ok, process_live_bytes() - seen.unwatched, seen)
    });
    println!(
        "FLOOR-WATCH phase=made ok={ok} deficit={} after={} heap={heap}",
        seen.deficit,
        budget.reserved()
    );
    // Their charge refused: by the ask, by a cap below it, by an overflow.
    let least = {
        let b = Budget::new(1 << 30).unwrap();
        let c = FloorCounts::new(&map, &dims, WIDE, PrefixedKeys::Anonymous, &b).unwrap();
        held_by(&c)
    };
    let refusals: [(&str, Box<dyn Fn() -> std::sync::Arc<Budget>>); 2] = [
        (
            "refused",
            Box::new(|| {
                let b = Budget::new(1 << 30).unwrap();
                b.asks()
                    .refuse
                    .store(0, std::sync::atomic::Ordering::Release);
                b
            }),
        ),
        (
            "refused-by-cap",
            Box::new(move || Budget::new(least - 1).unwrap()),
        ),
    ];
    // A phase's error, watched: whether it is the one expected, the heap past
    // where the watch began once it is dropped, the watch.
    let judged = |e: Option<std::io::Error>,
                  want: &str,
                  watch: ProcessWatch|
     -> (bool, isize, crate::counting_allocator::Watched) {
        let seen = watch.finish();
        let ok = e.as_ref().and_then(expected_error) == Some(want);
        drop(e);
        (ok, process_live_bytes() - seen.unwatched, seen)
    };
    for (phase, make) in &refusals {
        let budget = make();
        let governor = budget.governor();
        let (ok, heap, seen) = crate::convert::unrecorded(|| {
            let watch = ProcessWatch::arm(&governor);
            let e = FloorCounts::new(&map, &dims, WIDE, PrefixedKeys::Anonymous, &budget).err();
            judged(e, "refusal", watch)
        });
        println!(
            "FLOOR-WATCH phase={phase} ok={ok} deficit={} after={} heap={heap}",
            seen.deficit,
            budget.reserved()
        );
    }
    {
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let (ok, heap, seen) = crate::convert::unrecorded(|| {
            let watch = ProcessWatch::arm(&governor);
            let e = budget
                .charge_size("the floor's counts", None)
                .map_err(std::io::Error::other)
                .err();
            let overflow = e.as_ref().is_some_and(|e| {
                matches!(
                    e.get_ref().and_then(|i| i.downcast_ref::<Refusal>()),
                    Some(Refusal::Overflow { .. })
                )
            });
            let (ok, heap, seen) = judged(e, "refusal", watch);
            (ok && overflow, heap, seen)
        });
        println!(
            "FLOOR-WATCH phase=overflow ok={ok} deficit={} after={} heap={heap}",
            seen.deficit,
            budget.reserved()
        );
    }
    drop(map);
    let src = tempfile::TempDir::new().unwrap();
    rt.block_on(named_store(src.path()));
    let locks = lock_reopened(src.path()).unwrap();
    let read = |budget: &Budget, want: &str| -> (bool, isize, crate::counting_allocator::Watched) {
        let governor = budget.governor();
        let scratch = tempfile::TempDir::new().unwrap();
        crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = ProcessWatch::arm(&governor);
                let e = counted_verdict(&locks, budget, scratch.path(), PrefixedKeys::Anonymous)
                    .await
                    .err();
                judged(e, want, watch)
            })
        })
    };
    // Every ask of the verdict refused in turn; the ask of the counts' own
    // charge found among them.
    let asks = {
        let roomy = Budget::new(1 << 30).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        drop(
            rt.block_on(counted_verdict(
                &locks,
                &roomy,
                scratch.path(),
                PrefixedKeys::Anonymous,
            ))
            .unwrap()
            .unwrap(),
        );
        roomy.asks().seen.load(std::sync::atomic::Ordering::Acquire)
    };
    let mut counts_ask = None;
    for k in 0..asks {
        let budget = Budget::new(1 << 30).unwrap();
        budget
            .asks()
            .refuse
            .store(k, std::sync::atomic::Ordering::Release);
        let scratch = tempfile::TempDir::new().unwrap();
        let named = rt.block_on(counted_verdict(&locks, &budget, scratch.path(), PrefixedKeys::Anonymous)).err().is_some_and(|e| {
            matches!(e.get_ref().and_then(|i| i.downcast_ref::<Refusal>()), Some(Refusal::Exceeds { what, .. }) if what == "the floor's counts")
        });
        if named {
            counts_ask = Some(k);
        }
        let budget = Budget::new(1 << 30).unwrap();
        budget
            .asks()
            .refuse
            .store(k, std::sync::atomic::Ordering::Release);
        let (ok, heap, seen) = read(&budget, "refusal");
        println!(
            "FLOOR-WATCH phase=verdict-refused ask={k} ok={ok} deficit={} after={} heap={heap}",
            seen.deficit,
            budget.reserved()
        );
    }
    let counts_ask = counts_ask.expect("no ask was the counts' own");
    // Caps too small for the whole run: refused by the governor itself.
    for shift in 10..26 {
        let probe = Budget::new(1 << shift).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        if rt
            .block_on(counted_verdict(
                &locks,
                &probe,
                scratch.path(),
                PrefixedKeys::Anonymous,
            ))
            .is_err()
        {
            let budget = Budget::new(1 << shift).unwrap();
            let (ok, heap, seen) = read(&budget, "refusal");
            println!(
                "FLOOR-WATCH phase=verdict-by-cap cap={} ok={ok} deficit={} after={} heap={heap}",
                1u64 << shift,
                seen.deficit,
                budget.reserved()
            );
        }
    }
    // The decided verdict: the counts held past it, holding exactly their
    // buffers' credit, then dropped, the credit going after them. The
    // process query-cache authority is fixture state, like the budget's
    // governor: construct it before watching the counts' own allocations.
    // Its first Arc allocation is not a buffer owned by FloorCounts.
    let _ = skeg_vector::process_query_cache();
    {
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let scratch = tempfile::TempDir::new().unwrap();
        let counts = rt
            .block_on(counted_verdict(
                &locks,
                &budget,
                scratch.path(),
                PrefixedKeys::Anonymous,
            ))
            .unwrap()
            .unwrap();
        let (ok, heap, seen) = crate::convert::unrecorded(|| {
            let watch = ProcessWatch::arm(&governor);
            let ok = budget.reserved() == held_by(&counts)
                && counts.rows.len() == NAMES
                && counts.floor().is_some();
            drop(counts);
            let seen = watch.finish();
            (ok, process_live_bytes() - seen.unwatched, seen)
        });
        println!(
            "FLOOR-WATCH phase=held ok={ok} deficit={} after={} heap={heap}",
            seen.deficit,
            budget.reserved()
        );
    }
    // A value log that cannot be read: the verdict's own error for that
    // shard, after the counts are made.
    use std::os::unix::fs::PermissionsExt;
    drop(locks);
    let seg = src
        .path()
        .join(format!("shard-{}", N - 1))
        .join(skeg_core::segment::segment_file_name(0));
    assert!(seg.exists(), "no segment to spoil");
    std::fs::set_permissions(&seg, std::fs::Permissions::from_mode(0o000)).unwrap();
    let unreadable = std::fs::File::open(&seg).is_err();
    let locks = lock_reopened(src.path()).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let scratch = tempfile::TempDir::new().unwrap();
    let (ok, heap, seen) = crate::convert::unrecorded(|| {
        rt.block_on(async {
            let watch = ProcessWatch::arm(&governor);
            let e = counted_verdict(&locks, &budget, scratch.path(), PrefixedKeys::Anonymous)
                .await
                .err();
            let asked = budget
                .asks()
                .seen
                .load(std::sync::atomic::Ordering::Acquire);
            let specific = e.as_ref().is_some_and(|e| {
                e.kind() == std::io::ErrorKind::PermissionDenied
                    && e.get_ref()
                        .and_then(|i| i.downcast_ref::<Unverified>())
                        .is_some_and(|u| u.shard == N - 1 && u.source.raw_os_error() == Some(13))
            });
            let (ok, heap, seen) = judged(e, "unverified", watch);
            (ok && specific && asked > counts_ask, heap, seen)
        })
    });
    std::fs::set_permissions(&seg, std::fs::Permissions::from_mode(0o644)).unwrap();
    println!(
        "FLOOR-WATCH phase=io-error ok={} deficit={} after={} heap={heap}",
        ok && unreadable,
        seen.deficit,
        budget.reserved()
    );
}

const WRITE_WATCH_CHILD: &str = "SKEG_WRITE_WATCH_CHILD";

/// A legacy source of `rows` rows over two indexes of different widths,
/// most rows on one shard, payloads of 8 to 512 bytes on some, and records:
/// what the integrated measurement writes besides the routed fixture.
async fn legacy_mixed(root: &Path, rows: u64) {
    let mut a = vec![Vec::new(); N];
    let mut b = vec![Vec::new(); N];
    let mut by_shard: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); N];
    for id in 0..rows {
        let s = shard_for(&id.to_le_bytes(), N);
        // Shard 0's rows all go to the wide index: one shard far heavier.
        if s == 0 || id % 3 == 0 {
            b[s].push((id, vec![id as f32; 32]));
            if id % 2 == 0 {
                by_shard[s].push((
                    test_store::payload_key("wide", id),
                    vec![7u8; 8 << (id % 7)],
                ));
            }
        } else {
            a[s].push((id, vec![id as f32, 1.0, 0.0, 0.5]));
        }
    }
    test_store::write(
        root,
        N,
        &[
            Index {
                name: "narrow",
                dim: 4,
                shards: a,
            },
            Index {
                name: "wide",
                dim: 32,
                shards: b,
            },
        ],
    );
    for i in 0..rows / 10 {
        let k = format!("record-{i}").into_bytes();
        by_shard[shard_for(&k, N)].push((k, vec![1u8; 40]));
    }
    for (s, records) in by_shard.iter().enumerate() {
        test_store::put_within(root, s, records, 1 << 20).await;
    }
}

/// The whole write of a conversion - both writers, a
/// legacy source of two indexes, unbalanced shards, payloads and records,
/// and the routed one - every thread of a child of its own watched against
/// the run's budget, with the floor and the inboxes charged as `convert`
/// charges them and the rerank budget at zero: no credit the write does not
/// own covers it. The source is read whole before the watch.
#[test]
#[ignore = "measurement: --include-ignored, in a process of its own (SKEG_RERANK_CACHE_MB=0 set for the child)"]
fn the_whole_write_holds_its_heap_within_its_credit() {
    if std::env::var_os(WRITE_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::floor_tests::the_whole_write_holds_its_heap_within_its_credit",
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(WRITE_WATCH_CHILD, "1")
            .env("SKEG_RERANK_CACHE_MB", "0")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("WRITE-WATCH "))
            .collect();
        assert_eq!(lines.len(), 2 * 2, "{stdout}");
        for l in &lines {
            println!("{l}");
        }
        for l in &lines {
            assert!(
                l.contains(" ok=true ") && l.contains(" deficit=0 ") && l.ends_with(" reserved=0"),
                "{l}"
            );
        }
        return;
    }
    use crate::convert::budget::floor_bytes;
    use crate::counting_allocator::{ProcessWatch, process_peak_bytes, process_reset_peak};
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    for (source, rows) in [
        ("legacy", 2_000u64),
        ("legacy", 20_000),
        ("routed", 2_000),
        ("routed", 20_000),
    ] {
        {
            // `SKEG_WRITE_CASE=legacy:2000` runs that case alone, for an attribution.
            if let Some(only) = std::env::var_os("SKEG_WRITE_CASE")
                && only.to_string_lossy() != format!("{source}:{rows}")
            {
                continue;
            }
            let src = tempfile::TempDir::new().unwrap();
            if source == "legacy" {
                rt.block_on(legacy_mixed(src.path(), rows));
            } else {
                super::classify_tests::routed_rows(src.path(), rows, false);
            }
            let locks = lock_reopened(src.path()).unwrap();
            let n = locks.shard_count();
            let budget = Budget::new(1 << 32).unwrap();
            let governor = budget.governor();
            let out = tempfile::TempDir::new().unwrap();
            let counts = rt
                .block_on(counted_verdict(
                    &locks,
                    &budget,
                    out.path(),
                    PrefixedKeys::Undeclared,
                ))
                .unwrap()
                .unwrap();
            let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
            // What the run charges before it writes, as `convert` does.
            let floor = budget
                .charge_size(
                    "the engine's floor",
                    counts.floor().and_then(|(f, t)| floor_bytes(&f, t)),
                )
                .unwrap();
            let inboxes = budget
                .charge_size(
                    "the destination's inboxes",
                    crate::shard::inbox_bytes(256).and_then(|b| b.checked_mul(n as u64)),
                )
                .unwrap();
            governor.reset_peak();
            let (ok, seen, heap) = crate::convert::unrecorded(|| {
                rt.block_on(async {
                    if std::env::var_os("SKEG_DEFICIT_TRACE").is_some() {
                        crate::counting_allocator::deficit_trace::arm();
                    }
                    let watch = ProcessWatch::arm(&governor);
                    process_reset_peak();
                    let written =
                        write(&locks, &dest, n, &budget, PrefixedKeys::Undeclared, &|_| {
                            true
                        })
                        .await;
                    let ok = written.is_ok();
                    drop(written);
                    let heap = process_peak_bytes();
                    let seen = watch.finish();
                    (ok, seen, heap - seen.unwatched)
                })
            });
            let credit = budget.peak();
            if std::env::var_os("SKEG_DEFICIT_TRACE").is_some() {
                crate::counting_allocator::deficit_trace::print();
            }
            drop((floor, inboxes, counts));
            println!(
                "WRITE-WATCH source={source} rows={rows} ok={ok} deficit={} heap={heap} credit_peak={credit} reserved={}",
                seen.deficit,
                budget.reserved()
            );
        }
    }
}

/// The threads this process runs now. `None` where the platform does not say.
// The one platform call that answers it on macOS takes a raw buffer.
#[allow(unsafe_code)]
fn process_threads() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
        let got = unsafe {
            libc::proc_pidinfo(
                libc::getpid(),
                libc::PROC_PIDTASKINFO,
                0,
                (&raw mut info).cast(),
                size,
            )
        };
        (got == size).then_some(info.pti_threadnum as usize)
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()?
            .lines()
            .find_map(|l| l.strip_prefix("Threads:")?.trim().parse().ok())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// The names of this process's threads, by count: what a census attributes.
#[cfg(target_os = "macos")]
#[allow(unsafe_code, deprecated)] // `libc` points at the `mach2` crate: not worth a dependency here
fn thread_names() -> std::collections::BTreeMap<String, usize> {
    let mut out = std::collections::BTreeMap::new();
    let mut list: libc::thread_act_array_t = std::ptr::null_mut();
    let mut n: libc::mach_msg_type_number_t = 0;
    let task = unsafe { libc::mach_task_self_ };
    if unsafe { libc::task_threads(task, &raw mut list, &raw mut n) } != 0 {
        return out;
    }
    for i in 0..n as usize {
        let mut buf = [0 as libc::c_char; 64];
        let name = unsafe {
            let t = libc::pthread_from_mach_thread_np(*list.add(i));
            if t == 0 || libc::pthread_getname_np(t, buf.as_mut_ptr(), buf.len()) != 0 {
                String::from("?")
            } else {
                std::ffi::CStr::from_ptr(buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            }
        };
        // Numbered names count as one kind.
        let kind = name
            .trim_end_matches(|c: char| c.is_ascii_digit() || c == '-' || c == '#')
            .to_owned();
        *out.entry(if kind.is_empty() {
            "(unnamed)".into()
        } else {
            kind
        })
        .or_insert(0) += 1;
    }
    unsafe {
        libc::vm_deallocate(
            task,
            list as libc::vm_address_t,
            (n as usize * std::mem::size_of::<libc::thread_act_t>()) as libc::vm_size_t,
        );
    }
    out
}

#[cfg(not(target_os = "macos"))]
fn thread_names() -> std::collections::BTreeMap<String, usize> {
    std::collections::BTreeMap::new()
}

const THREADS_CHILD: &str = "SKEG_TEST_THREADS_CENSUS";

/// A conversion runs within the threads it declares - its runtime's, each
/// shard's and their blocking threads - whatever its requests ask for: the
/// process's threads at their peak while it runs, both sources, both
/// writers, in a child of its own so that the harness's threads are not
/// counted, with the threads by name at the peak.
#[test]
fn a_conversion_runs_within_the_threads_it_declares() {
    if std::env::var_os(THREADS_CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::floor_tests::a_conversion_runs_within_the_threads_it_declares",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(THREADS_CHILD, "1")
            .env_remove("SKEG_RERANK_CACHE_MB")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("THREADS source="))
            .collect();
        assert_eq!(lines.len(), 2, "{stdout}");
        for l in lines {
            assert!(
                l.contains(" within=true "),
                "a conversion ran over its declared threads: {l}"
            );
        }
        return;
    }
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for source in ["legacy", "routed"] {
        let src = tempfile::TempDir::new().unwrap();
        if source == "legacy" {
            rt.block_on(legacy_mixed(src.path(), 2_000));
        } else {
            super::classify_tests::routed_rows(src.path(), 2_000, false);
        }
        let n = lock_reopened(src.path()).unwrap().shard_count();
        let declared = crate::convert::budget::conversion_threads(n).unwrap();
        let out = tempfile::TempDir::new().unwrap();
        let before = process_threads().unwrap();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sampler = {
            let stop = std::sync::Arc::clone(&stop);
            std::thread::spawn(move || {
                let (mut peak, mut names) = (0, Default::default());
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let now = process_threads().unwrap();
                    if now > peak {
                        (peak, names) = (now, thread_names());
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                (peak, names)
            })
        };
        let report = crate::convert::run_with(
            src.path(),
            &out.path().join("converted"),
            PrefixedKeys::Undeclared,
            1 << 34,
        );
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let (peak, names) = sampler.join().unwrap();
        let after = process_threads().unwrap();
        // The sampler is one of the threads it counts.
        let within =
            peak - before <= declared + 1 && report.stopped.0 == crate::convert::Phase::Publish;
        println!(
            "THREADS source={source} before={before} peak={peak} after={after} declared={declared} within={within} outcome={:?}",
            report.stopped.0
        );
        println!("THREADS-AT-PEAK {names:?}");
        println!("THREADS-AFTER {:?}", thread_names());
    }
}

const FLOOR_ENDING_CHILD: &str = "SKEG_TEST_FLOOR_ENDINGS";

/// How the watched run ends.
const FLOOR_ENDINGS: [&str; 3] = ["converted", "failed", "cancelled"];

/// The floor against the destination's key index it covers, through a whole
/// run whose keys make that index far larger than any other charge: the run
/// converted and verified, failed on one record's write, or dropped with its
/// records still waiting for their shard's answer. However it ends, every thread is
/// watched to the release of the floor's last byte: given back while the
/// destination's set, and with it the index, still lived, the watch would
/// see the index past the run's credit.
#[test]
fn the_floor_outlives_the_key_index_it_covers_however_the_run_ends() {
    // Each key far wider than a record's own charge: the index is the run's
    // largest holding once the records are written.
    const RECORDS: usize = 64;
    const KEY: usize = 128 << 10;
    if std::env::var_os(FLOOR_ENDING_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["convert::copy::floor_tests::the_floor_outlives_the_key_index_it_covers_however_the_run_ends", "--exact", "--nocapture", "--test-threads=1"])
            .env(FLOOR_ENDING_CHILD, "1")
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
            .filter_map(|l| l.split_once("FLOOR-ENDING ").map(|(_, m)| m))
            .collect();
        assert_eq!(seen.len(), FLOOR_ENDINGS.len(), "{stdout}");
        for line in &seen {
            println!("FLOOR-ENDING {line}");
        }
        for (line, ending) in seen.iter().zip(FLOOR_ENDINGS) {
            assert!(
                line.starts_with(&format!("{ending} outcome={ending} ")),
                "{line}"
            );
            assert!(line.ends_with(" reserved=0"), "{line}");
            // The index alive past the floor is every key, 8 MiB: past the
            // last credit only what a test keeps (its records of opened
            // files, its runtime's blocking threads) is left, far below one.
            let deficit: u64 = line
                .split(' ')
                .find_map(|f| f.strip_prefix("deficit="))
                .unwrap()
                .parse()
                .unwrap();
            assert!(
                deficit < KEY as u64,
                "the index outlived the floor's credit: {line}"
            );
        }
        return;
    }
    use crate::counting_allocator::ProcessWatch;
    use crate::failpoint::PlacementFailpoint::ConvertedRecordAcked as ACKED;
    use crate::failpoint::WriteFailpoint::ConvertedRecordWrite;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    // One run unwatched first: what a process makes once and keeps (the
    // hasher's seeds, the process query cache, the runtime's blocking
    // threads) is there before any watch. SKEG_TEST_FLOOR_COLD leaves it
    // out, for a probe of what the first run makes; the parent never sets it.
    if std::env::var_os("SKEG_TEST_FLOOR_COLD").is_none() {
        let d = tempfile::TempDir::new().unwrap();
        let data = d.path().join("data");
        rt.block_on(test_store::put(
            &data,
            0,
            &[(b"warm".to_vec(), b"v".to_vec())],
        ));
        let locks = lock_reopened(&data).unwrap();
        let dest = create_destination(&locks, &d.path().join("converted")).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        assert!(matches!(
            rt.block_on(convert(&locks, &dest, PrefixedKeys::Anonymous, &budget)),
            Ok(Converted::Verified(_))
        ));
    }
    for ending in FLOOR_ENDINGS {
        let d = tempfile::TempDir::new().unwrap();
        let data = d.path().join("data");
        let records: Vec<(Vec<u8>, Vec<u8>)> = (0..RECORDS)
            .map(|i| {
                let mut k = format!("k{i:06}").into_bytes();
                k.resize(KEY, b'x');
                (k, b"v".to_vec())
            })
            .collect();
        rt.block_on(test_store::put(&data, 0, &records));
        let locks = lock_reopened(&data).unwrap();
        let dest = create_destination(&locks, &d.path().join("converted")).unwrap();
        let failing =
            String::from_utf8_lossy(&skeg_core::keyspace::stored(0, &records[RECORDS - 1].0))
                .into_owned();
        drop(records);
        if ending == "failed" {
            crate::failpoint::arm_at(ConvertedRecordWrite, &failing);
        }
        if ending == "cancelled" {
            crate::failpoint::arm_gate_at(ACKED, "");
        }
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let trace = std::env::var_os("SKEG_DEFICIT_TRACE")
            .is_some_and(|only| only.is_empty() || only == ending);
        let (seen, outcome) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                if trace {
                    crate::counting_allocator::deficit_trace::arm();
                }
                let sites = std::env::var_os("SKEG_SITE_TRACE").is_some_and(|only| only == ending);
                if sites {
                    crate::counting_allocator::site_trace::open();
                }
                let watch = ProcessWatch::arm(&governor);
                let run = convert(&locks, &dest, PrefixedKeys::Anonymous, &budget);
                let outcome = if ending == "cancelled" {
                    let parked = crate::failpoint::wait_entries_at(ACKED, "", RECORDS as u64);
                    tokio::select! {
                        r = run => panic!("the run ended with every record waiting: {:?}", r.err()),
                        () = parked => {}
                    }
                    crate::failpoint::release_gate_at(ACKED, "");
                    "cancelled"
                } else {
                    match run.await {
                        Ok(Converted::Verified(_)) => "converted",
                        Err(_) => "failed",
                        Ok(other) => panic!("{ending}: {other:?}"),
                    }
                };
                let seen = watch.finish();
                if sites {
                    crate::counting_allocator::site_trace::close(ending);
                }
                (seen, outcome)
            })
        });
        crate::failpoint::disarm_at(ConvertedRecordWrite, &failing);
        if trace {
            crate::counting_allocator::deficit_trace::print();
        }
        println!(
            "FLOOR-ENDING {ending} outcome={outcome} deficit={} unwatched={} credit={} credit_peak={} reserved={}",
            seen.deficit,
            seen.unwatched,
            seen.credit,
            budget.peak(),
            budget.reserved()
        );
    }
}
