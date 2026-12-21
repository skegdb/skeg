// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What only a conversion writes: an index of a generation it names, rows
//! and tombstones at the versions the source held. Refused on any store not
//! opened for its conversion; on one that is, read back by the shard and,
//! for the tombstones, by the independent reader from the files.

use bytes::Bytes;

use super::*;

const N: usize = 2;
const G: u128 = 0x0123_4567_89ab_cdef_0011_2233_4455_6677;

/// Room for any one write these tests make, on the authority `s` was
/// opened with.
fn credit(s: &ShardSet) -> crate::memory::MemoryReservation {
    s.inner.memory.try_reserve(1 << 20).unwrap()
}

fn converting_store() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    std::fs::write(
        d.path().join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    d
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_not_being_converted_takes_no_generation_and_no_version() {
    let d = tempfile::TempDir::new().unwrap();
    let s = ShardSet::open(d.path(), N).unwrap();
    s.vindex_create("docs", 2, 1, 1).await.unwrap();
    assert!(
        s.vindex_create_converted("other", 2, 1, G, None, None)
            .await
            .is_err()
    );
    assert!(
        s.vset_converted("docs", 1, vec![1.0, 0.0], 0, Some(7), None, credit(&s))
            .await
            .is_err()
    );
    assert!(s.vdel_converted("docs", 1, 0, 7, credit(&s)).await.is_err());
    s.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_conversion_writes_the_generation_versions_and_tombstones_it_is_given() {
    let d = converting_store();
    {
        let s = ShardSet::open_for_conversion(
            d.path(),
            N,
            false,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
        .unwrap();
        s.vindex_create_converted("docs", 2, 1, G, Some(48), None)
            .await
            .unwrap();
        s.vset_converted(
            "docs",
            1,
            vec![1.0, 0.0],
            0,
            Some(7),
            Some(Bytes::from_static(b"p1")),
            credit(&s),
        )
        .await
        .unwrap();
        s.vset_converted("docs", 2, vec![0.0, 1.0], 0, Some(3), None, credit(&s))
            .await
            .unwrap();
        // A tombstone of an id no layer holds, and one over a held row.
        s.vdel_converted("docs", 9, 0, 5, credit(&s)).await.unwrap();
        s.vset_converted("docs", 4, vec![1.0, 1.0], 0, Some(2), None, credit(&s))
            .await
            .unwrap();
        s.vdel_converted("docs", 4, 0, 6, credit(&s)).await.unwrap();
        s.shutdown().await.unwrap();
    }
    let s = ShardSet::open_for_conversion(
        d.path(),
        N,
        true,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    let mut rows = BTreeMap::new();
    for c in s.contents().await.unwrap() {
        for ix in c.indexes {
            assert_eq!((ix.name.as_str(), ix.generation), ("docs", G));
            for (id, v, p) in ix.rows {
                rows.insert(id, (v, p.map(|b| b.to_vec())));
            }
        }
    }
    s.shutdown().await.unwrap();
    assert_eq!(
        rows,
        BTreeMap::from([(1, (7, Some(b"p1".to_vec()))), (2, (3, None))])
    );
    // The tombstones, by the reader of the files.
    let locks = crate::convert::lock_reopened(d.path()).unwrap();
    let src = crate::convert::source072::read_vectors(&locks).unwrap();
    assert!(src.whole(), "{:?}", src.defects);
    let mut tombstones = BTreeMap::new();
    for ix in &src.indexes {
        assert_eq!((ix.generation, ix.base.dim), (G, 2));
        let r = crate::convert::source072::replay_versioned(
            std::path::Path::new("x"),
            &ix.base,
            &ix.runs,
            &ix.wal,
        )
        .unwrap();
        tombstones.extend(r.tombstones);
    }
    assert_eq!(tombstones, BTreeMap::from([(4, 6), (9, 5)]));
}

/// The engine opened for a conversion promises on the run's budget: one
/// authority, so the converter and the engine cannot both take the same room.
#[tokio::test(flavor = "multi_thread")]
async fn the_engine_opened_for_a_conversion_promises_on_the_run_budget() {
    let d = converting_store();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(d.path(), N, false, budget.governor()).unwrap();
    s.vindex_create_converted("docs", 64, 1, G, None, None)
        .await
        .unwrap();
    for id in 0..64 {
        s.vset_converted(
            "docs",
            id,
            vec![1.0; 64],
            0,
            Some(1),
            Some(Bytes::from_static(b"p")),
            credit(&s),
        )
        .await
        .unwrap();
    }
    let held = budget.reserved();
    s.shutdown().await.unwrap();
    assert!(
        held > 0,
        "rows written through the engine promised nothing on the run's budget"
    );
}

/// A conversion reads every value once: the engine it opens keeps no value
/// cache, so the floor it charges for one is nothing.
#[tokio::test(flavor = "multi_thread")]
async fn the_engine_opened_for_a_conversion_caches_no_value() {
    let d = converting_store();
    let s = ShardSet::open_for_conversion(
        d.path(),
        N,
        false,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    s.set_converted(
        Bytes::from_static(b"k"),
        Bytes::from_static(b"a value read back twice"),
        credit(&s),
    )
    .await
    .unwrap();
    for _ in 0..2 {
        assert_eq!(
            s.get(b"k").await.unwrap().as_deref(),
            Some(&b"a value read back twice"[..])
        );
    }
    let stats = s.stats().await.unwrap();
    s.shutdown().await.unwrap();
    let one_byte_each = (crate::shard::CONVERSION_VALUE_CACHE * N) as u64;
    assert_eq!(
        (stats.cache_budget, stats.cache_bytes),
        (one_byte_each, 0),
        "{stats:?}"
    );
}

/// A row or a tombstone converted at the last version there is: once the
/// store is served, the next write to the id has no version above it. It
/// fails, said - never an overflow, a wrap to zero, or an OK on a write the
/// engine then drops or ties.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_past_the_last_version_is_refused_and_changes_nothing() {
    use crate::conversion_marker::{CONVERTED, CONVERTING, Declared, Manifest, Security};
    let d = converting_store();
    let s = ShardSet::open_for_conversion(
        d.path(),
        N,
        false,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    s.vindex_create_converted("docs", 2, 1, G, None, None)
        .await
        .unwrap();
    s.vset_converted(
        "docs",
        1,
        vec![1.0, 0.0],
        0,
        Some(u64::MAX),
        None,
        credit(&s),
    )
    .await
    .unwrap();
    s.vdel_converted("docs", 2, 0, u64::MAX, credit(&s))
        .await
        .unwrap();
    s.shutdown().await.unwrap();
    drop(s);
    // Published as a conversion leaves it: the ordinary writes are the served store's.
    let manifest = Manifest {
        converter: "0.8.0".into(),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security {
            auth: Declared::None,
            quotas: Declared::None,
        },
    };
    std::fs::write(d.path().join(CONVERTED), manifest.encode().unwrap()).unwrap();
    std::fs::remove_file(d.path().join(CONVERTING)).unwrap();
    let s = ShardSet::open(d.path(), N).unwrap();
    for (what, r) in [
        (
            "a write to the live row",
            s.vset("docs", 1, vec![0.0, 1.0], 0, None, None).await.err(),
        ),
        (
            "a write to the deleted id",
            s.vset("docs", 2, vec![0.0, 1.0], 0, None, None).await.err(),
        ),
        ("a delete of the live row", s.vdel("docs", 1, 0).await.err()),
    ] {
        let e = r.unwrap_or_else(|| panic!("{what}: accepted"));
        assert!(e.to_string().contains("version"), "{what}: {e}");
    }
    assert_eq!(
        s.vget("docs", 1).await.unwrap(),
        Some(vec![1.0, 0.0]),
        "the row changed"
    );
    assert_eq!(
        s.vget("docs", 2).await.unwrap(),
        None,
        "the deleted id came back"
    );
    s.shutdown().await.unwrap();
}

/// A routed index's allocator past the last version: an error, never a
/// counter wrapped to zero (or a panic on the add).
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_allocator_at_the_last_version_refuses_the_next() {
    let d = tempfile::TempDir::new().unwrap();
    let s = ShardSet::open(d.path(), N).unwrap();
    s.observe_version("r", u64::MAX - 1);
    assert_eq!(s.next_version("r", 0, 7).unwrap(), u64::MAX);
    let e = s.next_version("r", 0, 7).unwrap_err();
    assert!(e.to_string().contains("last version"), "{e}");
    s.shutdown().await.unwrap();
}

/// The maintenance of a store a conversion writes only flushes: a flush
/// rewrites the log with every tombstone, while a merge or a fold may drop
/// those of ids no layer holds - which a conversion's verification would
/// then find missing. Over the same index, the full ladder does drop it: the
/// test tells the two apart.
#[tokio::test(flavor = "multi_thread")]
async fn maintenance_while_converting_keeps_a_tombstone_no_layer_holds() {
    use skeg_vector::{DiskVamanaIndex, PayloadRef, QuantKind, VectorVersion};
    const DIM: usize = 8;
    const SMALL_FLUSH: usize = 512;
    async fn after_ticks(flush_only: bool) -> u64 {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-t");
        let mut idx =
            DiskVamanaIndex::create_empty_with_tier(&vdir, DIM, 32, QuantKind::Int8).unwrap();
        idx.set_auto_flush(false);
        let arc: VectorEntry = std::sync::Arc::new(index_lock::IndexLock::new(
            "t",
            Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
        ));
        arc.write()
            .backend
            .delete(999_999, VectorVersion::new(5))
            .unwrap();
        let mut next = 0u64;
        for _ in 0..12 {
            {
                let mut g = arc.write();
                for _ in 0..SMALL_FLUSH + 20 {
                    let v: Vec<f32> = (0..DIM)
                        .map(|k| ((next * 7 + k as u64) % 97) as f32 / 97.0)
                        .collect();
                    g.backend
                        .insert(next, &v, VectorVersion::new(1), PayloadRef::Unchanged)
                        .unwrap();
                    next += 1;
                }
            }
            for _ in 0..3 {
                maintenance_tick_of(&arc, &vdir, 0, true, SMALL_FLUSH, flush_only).await;
            }
        }
        arc.read().backend.version_of(999_999).get()
    }
    assert_eq!(
        after_ticks(true).await,
        5,
        "a flush-only maintenance dropped the tombstone"
    );
    assert_eq!(
        after_ticks(false).await,
        0,
        "the full ladder kept it: the test does not tell the two apart"
    );
}

/// More than the engine's own promises grow by on any write here, so a
/// release of it shows however the engine's promises moved.
const IN_FLIGHT: u64 = 64 << 20;

/// Until the run's reservations fall under `ceiling`: the shard releases a
/// credit when it is done with the write, after a caller that gave up.
async fn settles(budget: &crate::convert::budget::Budget, ceiling: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while budget.reserved() >= ceiling {
        assert!(
            std::time::Instant::now() < deadline,
            "the credit was never released: {} reserved",
            budget.reserved()
        );
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
}

/// The run's reservations once they have not moved for a while.
async fn quiet(budget: &crate::convert::budget::Budget) -> u64 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let r = budget.reserved();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        if budget.reserved() == r {
            return r;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the credit never settled: {} reserved",
            budget.reserved()
        );
    }
}

/// The credit of a converted write is the write's, not its caller's: a
/// caller that gives up while the shard still holds the write leaves the
/// credit reserved until the shard is done with it - row and tombstone.
#[tokio::test(flavor = "multi_thread")]
async fn a_converted_write_holds_its_credit_until_the_shard_is_done_with_it() {
    use crate::failpoint::PlacementFailpoint::ConvertedWriteHeld as HELD;
    use crate::failpoint::{arm_gate_at, fired_gate_at, release_gate_at, wait_reached};
    let d = converting_store();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(d.path(), N, false, budget.governor()).unwrap();
    s.vindex_create_converted("held", 2, 1, G, None, None)
        .await
        .unwrap();
    // That write's credit back once its task is reaped, before anything is
    // set against what is reserved. Measured before the write: the shard may
    // reap the task before its caller reads the reply.
    let unwritten = budget.reserved();
    s.vset_converted("held", 2, vec![0.0, 1.0], 0, Some(1), None, credit(&s))
        .await
        .unwrap();
    settles(&budget, unwritten + 1).await;
    for tombstone in [false, true] {
        let before = budget.reserved();
        let held = budget
            .charge("in flight", IN_FLIGHT)
            .unwrap()
            .into_reservation();
        arm_gate_at(HELD, "held");
        let caller = tokio::spawn({
            let s = s.clone();
            async move {
                if tombstone {
                    s.vdel_converted("held", 2, 0, 5, held).await
                } else {
                    s.vset_converted("held", 1, vec![1.0, 0.0], 0, Some(7), None, held)
                        .await
                }
            }
        });
        wait_reached(HELD, "held").await;
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
        assert!(
            budget.reserved() >= before + IN_FLIGHT,
            "tombstone {tombstone}: the credit left with the caller while the shard held the write"
        );
        assert!(fired_gate_at(HELD, "held"));
        release_gate_at(HELD, "held");
        settles(&budget, before + IN_FLIGHT).await;
    }
    assert_eq!(
        s.vget("held", 1).await.unwrap(),
        Some(vec![1.0, 0.0]),
        "the row its caller left was not written"
    );
    assert_eq!(
        s.vget("held", 2).await.unwrap(),
        None,
        "the tombstone its caller left was not written"
    );
    s.shutdown().await.unwrap();
}

/// A converted write that fails releases its credit once the shard is done
/// with it: its answer sent, its task reaped.
#[tokio::test(flavor = "multi_thread")]
async fn a_converted_write_that_fails_releases_its_credit_once_reaped() {
    use crate::failpoint::WriteFailpoint::VectorCommit;
    let d = converting_store();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(d.path(), N, false, budget.governor()).unwrap();
    s.vindex_create_converted("failing", 2, 1, G, None, None)
        .await
        .unwrap();
    let before = budget.reserved();
    crate::failpoint::arm_at(VectorCommit, "failing");
    let held = budget
        .charge("in flight", IN_FLIGHT)
        .unwrap()
        .into_reservation();
    let failed = s
        .vset_converted(
            "failing",
            1,
            vec![1.0, 0.0],
            0,
            Some(7),
            Some(Bytes::from_static(b"p")),
            held,
        )
        .await;
    assert!(crate::failpoint::fired_at(VectorCommit, "failing"));
    crate::failpoint::disarm_at(VectorCommit, "failing");
    assert!(failed.is_err());
    settles(&budget, before + IN_FLIGHT).await;
    // Refused before the shard is asked: the index is not there.
    let held = budget
        .charge("in flight", IN_FLIGHT)
        .unwrap()
        .into_reservation();
    assert!(s.vdel_converted("absent", 1, 0, 3, held).await.is_err());
    settles(&budget, before + IN_FLIGHT).await;
    s.shutdown().await.unwrap();
}

/// A credit short of what the write holds by one byte is refused before
/// anything is written; exactly what it holds is enough.
#[tokio::test(flavor = "multi_thread")]
async fn a_converted_write_whose_credit_falls_short_is_refused_and_writes_nothing() {
    let d = converting_store();
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let s = ShardSet::open_for_conversion(d.path(), N, false, Arc::clone(&g)).unwrap();
    s.vindex_create_converted("short", 3, 1, G, None, None)
        .await
        .unwrap();
    let row = crate::shard::row_write_bytes("short", 3, Some(2)).unwrap();
    let tomb = crate::shard::tombstone_write_bytes("short").unwrap();
    let payload = || Some(Bytes::from_static(b"p1"));
    let e = s
        .vset_converted(
            "short",
            1,
            vec![1.0; 3],
            0,
            Some(7),
            payload(),
            g.try_reserve(row - 1).unwrap(),
        )
        .await
        .unwrap_err();
    assert!(e.to_string().contains("credit"), "{e}");
    let e = s
        .vdel_converted("short", 2, 0, 7, g.try_reserve(tomb - 1).unwrap())
        .await
        .unwrap_err();
    assert!(e.to_string().contains("credit"), "{e}");
    // A vector with room past its length holds that room.
    let mut wide = Vec::with_capacity(4);
    wide.extend([1.0f32; 3]);
    let e = s
        .vset_converted(
            "short",
            1,
            wide,
            0,
            Some(7),
            payload(),
            g.try_reserve(row).unwrap(),
        )
        .await
        .unwrap_err();
    assert!(e.to_string().contains("credit"), "{e}");
    assert_eq!(s.vget("short", 1).await.unwrap(), None);
    s.vset_converted(
        "short",
        1,
        vec![1.0; 3],
        0,
        Some(7),
        payload(),
        g.try_reserve(row).unwrap(),
    )
    .await
    .unwrap();
    s.vdel_converted("short", 2, 0, 7, g.try_reserve(tomb).unwrap())
        .await
        .unwrap();
    assert_eq!(s.vget("short", 1).await.unwrap(), Some(vec![1.0; 3]));
    s.shutdown().await.unwrap();
}

/// A credit is the destination's authority's or it is refused: one from
/// another governor, however large, never covers a write - row or
/// tombstone - and is released on its own governor. A clone of the
/// destination's governor is that authority.
#[tokio::test(flavor = "multi_thread")]
async fn a_converted_write_on_another_authoritys_credit_is_refused_and_writes_nothing() {
    let d = converting_store();
    let a = crate::memory::MemoryGovernor::unlimited_for_tests();
    let b = crate::memory::MemoryGovernor::unlimited_for_tests();
    let s = ShardSet::open_for_conversion(d.path(), N, false, Arc::clone(&a)).unwrap();
    s.vindex_create_converted("foreign", 2, 1, G, None, None)
        .await
        .unwrap();
    s.vset_converted(
        "foreign",
        2,
        vec![0.0, 1.0],
        0,
        Some(1),
        None,
        a.try_reserve(1 << 20).unwrap(),
    )
    .await
    .unwrap();
    let e = s
        .vset_converted(
            "foreign",
            1,
            vec![1.0, 0.0],
            0,
            Some(7),
            None,
            b.try_reserve(1 << 20).unwrap(),
        )
        .await
        .unwrap_err();
    assert!(e.to_string().contains("authority"), "{e}");
    let e = s
        .vdel_converted("foreign", 2, 0, 7, b.try_reserve(1 << 20).unwrap())
        .await
        .unwrap_err();
    assert!(e.to_string().contains("authority"), "{e}");
    assert_eq!(
        b.reserved_bytes(),
        0,
        "the refused credit was not released on its governor"
    );
    assert_eq!(
        s.vget("foreign", 1).await.unwrap(),
        None,
        "a row was written on a foreign credit"
    );
    assert_eq!(
        s.vget("foreign", 2).await.unwrap(),
        Some(vec![0.0, 1.0]),
        "a tombstone was written on a foreign credit"
    );
    let same = Arc::clone(&a);
    s.vset_converted(
        "foreign",
        1,
        vec![1.0, 0.0],
        0,
        Some(7),
        None,
        same.try_reserve(1 << 20).unwrap(),
    )
    .await
    .unwrap();
    s.vdel_converted("foreign", 2, 0, 7, same.try_reserve(1 << 20).unwrap())
        .await
        .unwrap();
    assert_eq!(s.vget("foreign", 1).await.unwrap(), Some(vec![1.0, 0.0]));
    assert_eq!(s.vget("foreign", 2).await.unwrap(), None);
    s.shutdown().await.unwrap();
}

/// The sizes a converted write is admitted against: never a panic or a
/// wrap at the extremes, `None` instead; the blob key counted at the length
/// of the key the shard builds; and sizing allocates nothing itself.
#[test]
fn the_write_sizes_refuse_what_does_not_fit_and_allocate_nothing() {
    use crate::shard::{row_write_bytes, tombstone_write_bytes};
    for (dim, payload) in [
        (usize::MAX, None),
        (usize::MAX / 4, None),
        (1, Some(usize::MAX)),
        (1, Some(usize::MAX / 2)),
        (usize::MAX / 8, Some(usize::MAX / 8)),
    ] {
        assert_eq!(
            row_write_bytes("n", dim, payload),
            None,
            "dim {dim} payload {payload:?}"
        );
    }
    for name in [
        "",
        "docs",
        "t/0123456789abcdef0123456789abcdef/a-rather-longer-index-name",
    ] {
        let key =
            payload_blob_key(u128::MAX, IndexGeneration::new(G), name, u64::MAX, u64::MAX).len();
        let with = row_write_bytes(name, 3, Some(10)).unwrap();
        let without = row_write_bytes(name, 3, None).unwrap();
        let record = skeg_core::record::checked_padded_record_size(key, 10).unwrap();
        assert_eq!(with - without, (key + record + 2 * 10) as u64, "{name}");
        let tomb = tombstone_write_bytes(name).unwrap();
        assert!(
            tomb >= (key + skeg_core::record::checked_padded_record_size(key, 0).unwrap()) as u64,
            "{name}"
        );
    }
    let none = crate::memory::MemoryGovernor::unlimited_for_tests();
    let excess = crate::counting_allocator::excess_over(&none, || {
        std::hint::black_box((
            row_write_bytes("docs", 128, Some(64)),
            tombstone_write_bytes("docs"),
        ));
    });
    assert_eq!(
        excess, 0,
        "sizing a write allocated {excess} bytes outside any credit"
    );
}

const WATCH_CHILD: &str = "SKEG_TEST_CONVERTED_WRITE_WATCH";

/// Converted rows and tombstones written each on the credit its sizing asks
/// for, every thread of the process watched against the destination's
/// authority: what a write holds that its credit does not cover - in the
/// caller, the queue or the worker - is a deficit. The engine's own promises
/// are on the same authority, as in a conversion.
#[test]
fn what_a_converted_write_holds_is_inside_its_credit_on_every_thread() {
    if std::env::var_os(WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::what_a_converted_write_holds_is_inside_its_credit_on_every_thread",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let seen: Vec<&str> = stdout
            .lines()
            .filter_map(|l| l.split_once("WRITE-WATCH ").map(|(_, m)| m))
            .collect();
        assert_eq!(
            seen.len(),
            5,
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for line in seen {
            assert!(line.contains(" deficit=0 "), "{line}");
        }
        return;
    }
    // One write at a time, a few, and more than a shard's worker takes at
    // once - each in a store of its own.
    for (rows, at_once, payload, parked) in [
        (64u64, 1usize, 300, false),
        (512, 7, 300, false),
        (4096, 1500, 300, false),
        (600, 600, 300, true),
        (600, 600, 16 << 10, true),
    ] {
        let w = watched_writes(rows, at_once, payload, parked);
        println!(
            "WRITE-WATCH rows={rows} at_once={at_once} payload={payload} parked={parked} deficit={} unwatched={} credit={}",
            w.deficit, w.unwatched, w.credit
        );
    }
}

/// `rows` rows and as many tombstones, `at_once` writes in flight: what
/// the watch saw. Store, runtime and the writes' futures are made before it
/// and are outside it, freed there or not. `parked` holds every row in its worker until all of
/// them are there, before the engine has promised anything of its own: the
/// writes' credits are then all the room there is.
fn watched_writes(
    rows: u64,
    at_once: usize,
    payload: usize,
    parked: bool,
) -> crate::counting_allocator::Watched {
    use crate::counting_allocator::ProcessWatch;
    use crate::failpoint::PlacementFailpoint::ConvertedWriteHeld as HELD;
    use futures_util::StreamExt;
    const DIM: usize = 64;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = converting_store();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let s = ShardSet::open_for_conversion(d.path(), N, false, Arc::clone(&governor)).unwrap();
    rt.block_on(s.vindex_create_converted("watched", DIM as u32, 1, G, None, None))
        .unwrap();
    // Every buffer a write carries is allocated after its credit, inside
    // the watch: one made before it would be credit with nothing to cover.
    let writes: Vec<_> = (0..rows)
        .map(|id| {
            let (s, governor) = (s.clone(), Arc::clone(&governor));
            async move {
                let p = (id % 2 == 0).then_some(payload);
                let credit = governor
                    .try_reserve(crate::shard::row_write_bytes("watched", DIM, p).unwrap())
                    .unwrap();
                let vector = vec![id as f32; DIM];
                let blob = p.map(|n| Bytes::from(vec![b'x'; n]));
                s.vset_converted("watched", id, vector, 0, Some(1), blob, credit)
                    .await
                    .unwrap();
                let credit = governor
                    .try_reserve(crate::shard::tombstone_write_bytes("watched").unwrap())
                    .unwrap();
                s.vdel_converted("watched", id + 1_000_000, 0, 1, credit)
                    .await
                    .unwrap();
            }
        })
        .collect();
    // Charged before the watch, as a conversion charges them before it
    // writes: each shard's inbox for the writes queued at once, and the
    // test's own driver of them.
    let inboxes = budget
        .charge(
            "inboxes",
            crate::shard::inbox_bytes(at_once).unwrap() * N as u64,
        )
        .unwrap();
    // A driver's task is the future and a few words around it.
    let driver = budget
        .charge(
            "driver",
            (at_once * (std::mem::size_of_val(&writes[0]) + 128)) as u64,
        )
        .unwrap();
    let all = futures_util::stream::iter(writes)
        .buffer_unordered(at_once)
        .collect::<Vec<()>>();
    if parked {
        crate::failpoint::arm_gate_at(HELD, "watched");
    }
    let watch = ProcessWatch::arm(&governor);
    rt.block_on(async {
        let release = async {
            if parked {
                crate::failpoint::wait_entries_at(HELD, "watched", rows).await;
                crate::failpoint::release_gate_at(HELD, "watched");
            }
        };
        futures_util::future::join(all, release).await
    });
    let seen = watch.finish();
    drop((inboxes, driver));
    rt.block_on(s.shutdown()).unwrap();
    seen
}

/// A shard's inbox, created and then filled and drained three times with
/// `queued` requests, holds no more than `inbox_bytes(queued)`: the blocks
/// it fills and those it keeps for reuse.
#[test]
fn an_inbox_holds_no_more_than_its_bytes_for_the_requests_queued() {
    for queued in [1usize, 31, 32, 33, 100, 600, SHARD_INBOX_CAPACITY] {
        let mut msgs: Vec<ShardMsg> = (0..queued)
            .map(|_| ShardMsg::new(ShardReq::Stats, tokio::sync::oneshot::channel().0))
            .collect();
        let g = crate::memory::MemoryGovernor::unlimited_for_tests();
        let credit = g
            .try_reserve(crate::shard::inbox_bytes(queued).unwrap())
            .unwrap();
        let mut inbox = None;
        let excess = crate::counting_allocator::excess_over(&g, || {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<ShardMsg>(SHARD_INBOX_CAPACITY);
            for _ in 0..3 {
                for m in msgs.drain(..) {
                    assert!(tx.try_send(m).is_ok());
                }
                while let Ok(m) = rx.try_recv() {
                    msgs.push(m);
                }
            }
            inbox = Some((tx, rx));
        });
        drop((inbox, credit));
        assert_eq!(excess, 0, "{queued} queued");
    }
}

/// A converted KV record's credit is checked as a row's: one byte short of
/// what it holds, or from another authority, it is refused and nothing is
/// written; exactly what it holds is enough.
#[tokio::test(flavor = "multi_thread")]
async fn a_converted_record_whose_credit_falls_short_or_is_foreign_is_refused_and_writes_nothing() {
    let d = converting_store();
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let other = crate::memory::MemoryGovernor::unlimited_for_tests();
    let s = ShardSet::open_for_conversion(d.path(), N, false, Arc::clone(&g)).unwrap();
    let value = || Bytes::from_static(b"a converted value");
    let needs = crate::shard::kv_write_bytes(5, 17).unwrap();
    let e = s
        .set_converted(
            Bytes::from_static(b"short"),
            value(),
            g.try_reserve(needs - 1).unwrap(),
        )
        .await
        .unwrap_err();
    assert!(e.to_string().contains("credit"), "{e}");
    let e = s
        .set_converted(
            Bytes::from_static(b"short"),
            value(),
            other.try_reserve(needs).unwrap(),
        )
        .await
        .unwrap_err();
    assert!(e.to_string().contains("authority"), "{e}");
    assert_eq!(other.reserved_bytes(), 0);
    assert_eq!(
        s.get(b"short").await.unwrap(),
        None,
        "a refused record was written"
    );
    s.set_converted(
        Bytes::from_static(b"short"),
        value(),
        g.try_reserve(needs).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(
        s.get(b"short").await.unwrap().as_deref(),
        Some(&b"a converted value"[..])
    );
    s.shutdown().await.unwrap();
}

/// A store being converted writes no snapshot of its own: none at the open,
/// and no periodic loop started on any shard to write one later. The same
/// steps on a store being served are the control: every shard's open
/// snapshot on disk, a loop per shard, and a tick that finishes a pass.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_being_converted_writes_no_snapshot_of_its_own() {
    use std::sync::atomic::Ordering::Acquire;
    for converting in [false, true] {
        let d = if converting {
            converting_store()
        } else {
            tempfile::TempDir::new().unwrap()
        };
        let s = if converting {
            let s = ShardSet::open_for_conversion(
                d.path(),
                N,
                false,
                crate::memory::MemoryGovernor::unlimited_for_tests(),
            )
            .unwrap();
            s.set_converted(
                Bytes::from_static(b"k"),
                Bytes::from_static(b"v"),
                credit(&s),
            )
            .await
            .unwrap();
            s
        } else {
            ShardSet::open(d.path(), N).unwrap()
        };
        if !converting {
            // A tick kept until a loop waits for it, and its pass awaited.
            s.trigger_snapshot_tick_for_test();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while s.snapshot_probe_for_test().passes.load(Acquire) == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "no pass of the snapshot loop"
                );
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        }
        s.shutdown().await.unwrap();
        // Read once the shards have stopped: every loop that was started is
        // counted by then.
        let probe = s.snapshot_probe_for_test();
        let loops = probe.loops.load(Acquire);
        assert_eq!(
            loops,
            if converting { 0 } else { N },
            "converting={converting}"
        );
        if converting {
            assert_eq!(probe.passes.load(Acquire), 0);
        }
        for shard in 0..N {
            let snapshot = d
                .path()
                .join(format!("shard-{shard}"))
                .join("index.snapshot");
            assert_eq!(snapshot.exists(), !converting, "{}", snapshot.display());
        }
    }
}

/// A store of this build whose every shard holds a compaction due: one key
/// overwritten until its values fill several small sealed segments, all but
/// the last of them dead; marked as being converted when `converting`.
async fn compaction_due(converting: bool) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    // Opened once: its manifest declares the owner-prefixed key space.
    ShardSet::open(d.path(), N)
        .unwrap()
        .shutdown()
        .await
        .unwrap();
    let records: Vec<(Vec<u8>, Vec<u8>)> = (0..64u8)
        .map(|i| (b"overwritten".to_vec(), vec![i; 8 << 10]))
        .collect();
    for shard in 0..N {
        crate::convert::test_store::put_within(d.path(), shard, &records, 64 << 10).await;
    }
    if converting {
        std::fs::write(
            d.path().join(crate::conversion_marker::CONVERTING),
            b"a conversion in progress\n",
        )
        .unwrap();
    }
    d
}

/// Each shard's sealed segment files and their sizes: all but its last,
/// the active one, which an open may preallocate.
fn segments(root: &std::path::Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    for shard in 0..N {
        let mut names: Vec<(String, u64)> = std::fs::read_dir(root.join(format!("shard-{shard}")))
            .unwrap()
            .map(|e| e.unwrap())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".seg"))
            .map(|e| {
                (
                    format!("shard-{shard}/{}", e.file_name().to_string_lossy()),
                    e.metadata().unwrap().len(),
                )
            })
            .collect();
        names.sort();
        names.pop();
        out.extend(names);
    }
    out
}

/// `s`'s compaction loops woken until one compacts a segment.
async fn compacts(s: &ShardSet) {
    use std::sync::atomic::Ordering::Acquire;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while s.compaction_probe_for_test().worked.load(Acquire) == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "no loop compacted a segment that was due"
        );
        s.trigger_compaction_tick_for_test();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// A store being converted runs no compaction of its own, though one is due
/// on every shard: no loop started, no segment touched. The same store
/// opened to be served is the control: a loop per shard, and a tick that
/// compacts.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_being_converted_runs_no_compaction_though_one_is_due() {
    use std::sync::atomic::Ordering::Acquire;
    for converting in [false, true] {
        let d = compaction_due(converting).await;
        let before = segments(d.path());
        assert!(before.len() >= 2 * N, "no sealed segments: {before:?}");
        let s = if converting {
            let s = ShardSet::open_for_conversion(
                d.path(),
                N,
                false,
                crate::memory::MemoryGovernor::unlimited_for_tests(),
            )
            .unwrap();
            s.set_converted(
                Bytes::from_static(b"k"),
                Bytes::from_static(b"v"),
                credit(&s),
            )
            .await
            .unwrap();
            // Woken as an interval would, for long enough that a loop, had
            // one started, would have compacted: none is there to.
            let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < until {
                s.trigger_compaction_tick_for_test();
                assert_eq!(
                    s.compaction_probe_for_test().worked.load(Acquire),
                    0,
                    "a store being converted compacted a segment"
                );
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            s
        } else {
            let s = ShardSet::open(d.path(), N).unwrap();
            compacts(&s).await;
            s
        };
        s.shutdown().await.unwrap();
        let probe = s.compaction_probe_for_test();
        assert_eq!(
            probe.loops.load(Acquire),
            if converting { 0 } else { N },
            "converting={converting}"
        );
        if converting {
            assert_eq!(probe.passes.load(Acquire), 0);
            let after = segments(d.path());
            assert!(
                before.iter().all(|seg| after.contains(seg)),
                "a segment was rewritten: {before:?} -> {after:?}"
            );
        }
    }
}

/// A conversion that stopped part way leaves its store marked: no ordinary
/// open, and an open for the conversion again runs no compaction, the
/// compaction still due. Only once published - its declarations made - is it
/// opened to be served, and compacted.
#[tokio::test(flavor = "multi_thread")]
async fn a_conversion_left_marked_runs_no_compaction_until_published() {
    use crate::conversion_marker::{CONVERTED, CONVERTING, Declared, Manifest, Security};
    use std::sync::atomic::Ordering::Acquire;
    let d = compaction_due(true).await;
    for _ in 0..2 {
        let s = ShardSet::open_for_conversion(
            d.path(),
            N,
            false,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
        .unwrap();
        s.trigger_compaction_tick_for_test();
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        s.shutdown().await.unwrap();
        assert_eq!(s.compaction_probe_for_test().loops.load(Acquire), 0);
        assert!(
            ShardSet::open(d.path(), N).is_err(),
            "a store still marked opens to be served"
        );
    }
    let manifest = Manifest {
        converter: "0.8.0".into(),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security {
            auth: Declared::None,
            quotas: Declared::None,
        },
    };
    std::fs::write(d.path().join(CONVERTED), manifest.encode().unwrap()).unwrap();
    std::fs::remove_file(d.path().join(CONVERTING)).unwrap();
    let s = ShardSet::open(d.path(), N).unwrap();
    compacts(&s).await;
    s.shutdown().await.unwrap();
    assert_eq!(s.compaction_probe_for_test().loops.load(Acquire), N);
}

const DESTINATION_MEMORY_CHILD: &str = "SKEG_TEST_DESTINATION_MEMORY";

/// Each index structure summed over the shards, and the credit the index
/// holds for them.
async fn census(s: &ShardSet, name: &str) -> std::collections::BTreeMap<&'static str, (u64, u64)> {
    let mut out = std::collections::BTreeMap::new();
    for shard in 0..s.n_shards() {
        match s
            .call_for_test(
                shard,
                ShardReq::Census {
                    name: name.to_owned(),
                },
            )
            .await
            .unwrap()
        {
            ShardResp::Census(v) => {
                for (k, l, c) in v {
                    let e = out.entry(k).or_insert((0, 0));
                    *e = (e.0 + l, e.1 + c);
                }
            }
            _ => panic!("not a census"),
        }
    }
    out
}

/// The destination alone - no source replay, no sort - with index `r`, 3 shards,
/// dim 4, each row written
/// once by `vset_converted`, with its payload or none, at scales on both
/// sides of the flush. At each phase - the index empty, the rows written,
/// after the server's own flush has run to completion, after every shard's
/// inbox has drained, after shutdown - the process heap, the credit the
/// destination holds, and each structure's length and capacity. A
/// measurement, not a gate: one line per phase.
#[test]
#[ignore = "measurement: --include-ignored, in a process of its own"]
fn the_destination_alone_by_phase_and_owner() {
    if std::env::var_os(DESTINATION_MEMORY_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::the_destination_alone_by_phase_and_owner",
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(DESTINATION_MEMORY_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout.lines().filter(|l| l.contains("DEST-MEM ")).collect();
        for l in stdout.lines().filter(|l| l.contains("DEST-MEM-ENV ")) {
            println!("{l}");
        }
        assert_eq!(lines.len(), 3 * 2 * 5, "{stdout}");
        for l in lines {
            println!("{l}");
        }
        return;
    }
    use crate::counting_allocator::process_live_bytes;
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| "default".to_owned());
    println!(
        "DEST-MEM-ENV SKEG_ENTRY_CACHE={} SKEG_RERANK_CACHE_MB={}",
        env("SKEG_ENTRY_CACHE"),
        env("SKEG_RERANK_CACHE_MB")
    );
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    for rows in [1_000u64, 5_000, 10_000] {
        for payload in [false, true] {
            let d = converting_store();
            let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
            let base = process_live_bytes();
            let s =
                ShardSet::open_for_conversion(d.path(), 3, false, Arc::clone(&governor)).unwrap();
            let line =
                |phase: &str, census: &std::collections::BTreeMap<&'static str, (u64, u64)>| {
                    let structures: Vec<String> = census
                        .iter()
                        .map(|(k, (l, c))| format!("{k}={l}/{c}"))
                        .collect();
                    println!(
                        "DEST-MEM rows={rows} payload={payload} phase={phase} heap={} reserved={} {}",
                        process_live_bytes() - base,
                        governor.reserved_bytes(),
                        structures.join(" ")
                    );
                };
            rt.block_on(async {
                s.vindex_create_scoped("r", 4, 4, 1).await.unwrap();
                line("empty", &census(&s, "r").await);
                for id in 1..=rows {
                    let credit = governor.try_reserve(1 << 16).unwrap();
                    let p = payload.then(|| Bytes::from(id.to_le_bytes().to_vec()));
                    s.vset_converted("r", id, vec![id as f32, 1.0, 0.0, 0.5], 0, None, p, credit)
                        .await
                        .unwrap();
                }
                line("written", &census(&s, "r").await);
                // The server's own flush, every shard until it has none left
                // to run: the phase is taken once it has completed.
                for shard in 0..3 {
                    while let ShardResp::Count(1) = s
                        .call_for_test(shard, ShardReq::FlushNow { name: "r".into() })
                        .await
                        .unwrap()
                    {}
                }
                // A flush still building off the shard's thread: the phase
                // waits for it to finish, nothing in the delta or flushing.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
                let flushed = loop {
                    let c = census(&s, "r").await;
                    if c["delta"].0 == 0 && c["flushing"].0 == 0 {
                        break c;
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the flush never finished: {c:?}"
                    );
                    for shard in 0..3 {
                        s.call_for_test(shard, ShardReq::FlushNow { name: "r".into() })
                            .await
                            .unwrap();
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                };
                line("flushed", &flushed);
                // A request behind every one sent, on every shard: each inbox
                // has drained when it returns.
                for shard in 0..3 {
                    s.call_for_test(shard, ShardReq::Stats).await.unwrap();
                }
                let drained = census(&s, "r").await;
                line("drained", &drained);
                s.shutdown().await.unwrap();
                line("shutdown", &drained);
            });
        }
    }
}

/// A converted write's credit covers its request until the worker is done
/// with it: held while the write, applied, has not answered; held once it has
/// answered and its task has not ended; given back once the task is reaped,
/// with no other message to the shard.
#[tokio::test(flavor = "multi_thread")]
async fn a_converted_write_s_credit_lives_until_its_task_is_reaped() {
    use crate::failpoint::PlacementFailpoint::{ConvertedWriteAnswered, ConvertedWriteApplied};
    use crate::failpoint::{arm_gate_at, release_gate_at, wait_reached};
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let (_d, s) = destination_r(2, &budget).await;
    // Every shard's first reservation step taken, and its tasks reaped.
    for id in 1..=8 {
        write_row(&s, &budget, id, true).await.unwrap();
    }
    for shard in 0..2 {
        s.call_for_test(shard, ShardReq::Stats).await.unwrap();
    }
    // The barrier's own requests hold credit until the shard drops them,
    // just after they answer.
    let base = quiet(&budget).await;
    let bytes = crate::shard::conversion::row_write_bytes("r", 4, Some(8)).unwrap();
    let id = 100u64;
    let s = Arc::new(s);
    // Applied, before it answers.
    arm_gate_at(ConvertedWriteApplied, "r");
    arm_gate_at(ConvertedWriteAnswered, "r");
    let write = {
        let (s, budget) = (Arc::clone(&s), Arc::clone(&budget));
        tokio::spawn(async move { write_row(&s, &budget, id, true).await })
    };
    wait_reached(ConvertedWriteApplied, "r").await;
    assert!(
        budget.reserved() >= base + bytes,
        "the credit went before the write answered"
    );
    release_gate_at(ConvertedWriteApplied, "r");
    // Answered, its task not ended.
    write.await.unwrap().unwrap();
    wait_reached(ConvertedWriteAnswered, "r").await;
    assert!(
        budget.reserved() >= base + bytes,
        "the credit went before its task ended"
    );
    release_gate_at(ConvertedWriteAnswered, "r");
    // Reaped with nothing else sent to the shard.
    settles(&budget, base + 1).await;
    assert_eq!(budget.reserved(), base, "the credit outlived the reaping");
    Arc::try_unwrap(s).ok().unwrap().shutdown().await.unwrap();
}

/// The shards of a store being converted recover their value logs one at a
/// time: while one is at its open, no other reaches its own.
#[test]
fn a_converting_store_s_shards_recover_one_at_a_time() {
    use std::sync::mpsc;
    let d = converting_store();
    let (entered_tx, entered) = mpsc::channel::<usize>();
    let mut releases = Vec::new();
    for shard in 0..2 {
        let (release, released) = mpsc::channel::<()>();
        let entered_tx = entered_tx.clone();
        super::OPEN_PROBES.lock().push((
            d.path().join(format!("shard-{shard}")),
            Box::new(move || {
                entered_tx.send(shard).unwrap();
                released.recv().unwrap();
            }),
        ));
        releases.push(release);
    }
    let path = d.path().to_path_buf();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let opening = std::thread::spawn(move || {
        ShardSet::open_for_conversion(&path, 2, false, governor).unwrap()
    });
    let wait = std::time::Duration::from_secs(30);
    let first = entered
        .recv_timeout(wait)
        .expect("no shard reached its open");
    // The other is held before its open for as long as the first is at its own.
    assert!(
        entered
            .recv_timeout(std::time::Duration::from_millis(500))
            .is_err(),
        "two shards at their opens at once"
    );
    releases[first].send(()).unwrap();
    let second = entered
        .recv_timeout(wait)
        .expect("the other shard never reached its open");
    assert_eq!(first + second, 1);
    releases[second].send(()).unwrap();
    let s = opening.join().unwrap();
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(s.shutdown())
        .unwrap();
}

/// A served store's shards take no turn: both reach their opens together.
#[test]
fn a_served_store_s_shards_recover_together() {
    use std::sync::mpsc;
    let d = tempfile::TempDir::new().unwrap();
    let (entered_tx, entered) = mpsc::channel::<usize>();
    let mut releases = Vec::new();
    for shard in 0..2 {
        let (release, released) = mpsc::channel::<()>();
        let entered_tx = entered_tx.clone();
        super::OPEN_PROBES.lock().push((
            d.path().join(format!("shard-{shard}")),
            Box::new(move || {
                entered_tx.send(shard).unwrap();
                released.recv().unwrap();
            }),
        ));
        releases.push(release);
    }
    let path = d.path().to_path_buf();
    let opening = std::thread::spawn(move || ShardSet::open(&path, 2).unwrap());
    let wait = std::time::Duration::from_secs(30);
    let first = entered
        .recv_timeout(wait)
        .expect("no shard reached its open");
    let second = entered
        .recv_timeout(wait)
        .expect("a served shard waited for another's open");
    assert_eq!(first + second, 1);
    for r in &releases {
        r.send(()).unwrap();
    }
    let s = opening.join().unwrap();
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(s.shutdown())
        .unwrap();
}

/// A held request that waited for a place among the shard's tasks is promised
/// its task beside the tasks still running, none that ended while it waited:
/// those are reaped, their credit back, before the promise is asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_request_that_waited_for_a_place_finds_the_ended_tasks_reaped() {
    use super::worker::serving::{ENDED_AT_A_PROMISE, WAITED_FOR_A_PLACE};
    use crate::failpoint::PlacementFailpoint::ConvertedWriteHeld;
    use crate::failpoint::{arm_gate_at, release_gate_at};
    use std::sync::atomic::Ordering::Acquire;
    const NAME: &str = "reaped-before-the-promise";
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let d = converting_store();
    let s = Arc::new(ShardSet::open_for_conversion(d.path(), 1, false, budget.governor()).unwrap());
    s.vindex_create_scoped(NAME, 4, 4, 1).await.unwrap();
    let write = |id: u64| {
        let (s, budget) = (Arc::clone(&s), Arc::clone(&budget));
        tokio::spawn(async move {
            let bytes = crate::shard::conversion::row_write_bytes(NAME, 4, None).unwrap();
            let credit = budget
                .charge("a converted row", bytes)
                .unwrap()
                .into_reservation();
            s.vset_converted(
                NAME,
                id,
                vec![id as f32, 1.0, 0.0, 0.5],
                0,
                None,
                None,
                credit,
            )
            .await
        })
    };
    // Every place among the shard's tasks taken, each task waiting as it starts.
    arm_gate_at(ConvertedWriteHeld, NAME);
    let waited = WAITED_FOR_A_PLACE.load(Acquire);
    let running: Vec<_> = (0..super::MAX_INFLIGHT_PER_SHARD as u64)
        .map(&write)
        .collect();
    // One more: taken from the inbox and held for a place.
    let waiting = write(super::MAX_INFLIGHT_PER_SHARD as u64);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while WAITED_FOR_A_PLACE.load(Acquire) == waited {
        assert!(
            std::time::Instant::now() < deadline,
            "no request waited for a place: the test proves nothing"
        );
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    // The tasks end, each giving its place up; the one waiting gets the first.
    release_gate_at(ConvertedWriteHeld, NAME);
    waiting.await.unwrap().unwrap();
    for r in running {
        r.await.unwrap().unwrap();
    }
    assert_eq!(
        ENDED_AT_A_PROMISE.load(Acquire),
        0,
        "a task was promised beside tasks ended and not reaped"
    );
    Arc::try_unwrap(s).ok().unwrap().shutdown().await.unwrap();
}

/// What every shard keeps for an index beside its engine is held from its
/// making for as long as the index is, apart from the engine's own promise:
/// still whole once rows have been written and flushed and the engine's
/// promise has settled to its resident bytes.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_s_catalogue_entries_stay_charged_beside_its_engine() {
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let (_d, s) = destination_r(3, &budget).await;
    let entries =
        3 * (crate::shard::catalog_entry_bytes("r") + skeg_vector::index_fixed_heap_bytes() as u64);
    let beside = |c: &std::collections::BTreeMap<&str, (u64, u64)>| {
        c["catalog_memory"].0 + c["catalogue_memory"].0
    };
    assert_eq!(beside(&census(&s, "r").await), entries, "made");
    for id in 1..=300 {
        write_row(&s, &budget, id, true).await.unwrap();
    }
    flushed(&s).await;
    let c = census(&s, "r").await;
    assert_eq!(beside(&c), entries, "written and flushed");
    assert!(c["memory"].0 > 0, "the engine's own promise is not held");
    s.shutdown().await.unwrap();
}

const LEDGERS_CHILD: &str = "SKEG_TEST_LEDGERS_WATCH";

/// A shard's create copies its ledgers - the provenance it publishes and
/// the registry it reads back, rebuilds and writes - within what
/// `create_ledgers_bytes` promises for them, alone: a shard naming many
/// indexes with long names, watched in a child of its own against that
/// promise and nothing else.
#[test]
fn a_create_s_ledgers_are_copied_within_their_promise() {
    if std::env::var_os(LEDGERS_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::a_create_s_ledgers_are_copied_within_their_promise",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(LEDGERS_CHILD, "1")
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
            .filter(|l| l.contains("LEDGERS-WATCH "))
            .collect();
        assert_eq!(lines.len(), 1, "{stdout}");
        assert!(lines[0].contains(" deficit=0 "), "{}", lines[0]);
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let dir = d.path();
    let vlog = rt.block_on(skeg_core::VLog::open(dir)).unwrap();
    let identity = |g: u128| IndexIdentity {
        dim: 4,
        kind: 4,
        disk: true,
        persistence: Persistence::Durable,
        l_search: 64,
        contract: None,
        incarnation: Incarnation::of(IndexGeneration::new(g), LegacyForm::Of07),
    };
    let catalogue = parking_lot::RwLock::new(IdentityCatalogue::new());
    let mut provenance = super::provenance::Provenance::load(dir);
    let name = |i: usize| {
        format!(
            "{i:03}-{}",
            "n".repeat(200 + i % (crate::shard::MAX_VINDEX_NAME - 203))
        )
    };
    let made = 64;
    for i in 0..made {
        std::fs::create_dir(dir.join(format!("vindex-{}", name(i)))).unwrap();
        catalogue.write().insert(
            name(i),
            Cataloged::recovered(
                &name(i),
                identity(i as u128 + 1),
                &crate::memory::MemoryGovernor::unlimited_for_tests(),
            ),
        );
        assert!(provenance.certify(&vlog, &name(i), IndexGeneration::new(i as u128 + 1)));
    }
    super::registry::persist_registry(dir, &catalogue).unwrap();
    let new = name(made);
    std::fs::create_dir(dir.join(format!("vindex-{new}"))).unwrap();
    let ledgers = crate::shard::create_ledgers_bytes(dir, &catalogue.read(), &new);
    catalogue.write().insert(
        new.clone(),
        Cataloged::recovered(
            &new,
            identity(made as u128 + 1),
            &crate::memory::MemoryGovernor::unlimited_for_tests(),
        ),
    );
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let governor = budget.governor();
    let trace = std::env::var_os("SKEG_DEFICIT_TRACE").is_some();
    if trace {
        crate::counting_allocator::deficit_trace::arm();
    }
    // What stays is the new entry's, charged as the index's own; the copies
    // are what the promise covers while the create runs.
    let stays = crate::shard::catalog_entry_bytes(&new);
    let before = crate::counting_allocator::live_bytes();
    let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
    let (_held, _stays) = (
        governor.try_reserve(ledgers).unwrap(),
        governor.try_reserve(stays).unwrap(),
    );
    assert!(provenance.certify(&vlog, &new, IndexGeneration::new(made as u128 + 1)));
    super::registry::persist_registry(dir, &catalogue).unwrap();
    let seen = watch.finish();
    let kept = crate::counting_allocator::live_bytes() - before;
    if trace {
        crate::counting_allocator::deficit_trace::print();
    }
    println!(
        "LEDGERS-WATCH ledgers={ledgers} kept={kept} deficit={} ",
        seen.deficit
    );
}

/// Making an index asks for what its making allocates before anything is
/// built: on a budget without that room it is refused - no index, no
/// directory on any shard, the credit as it was - and with the room it is
/// made.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_s_making_is_refused_before_it_is_built_when_the_budget_is_short() {
    let fixed = (skeg_vector::entry_cache_bytes() + skeg_vector::create_scratch_bytes()) as u64;
    let d = converting_store();
    let roomy = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let s = ShardSet::open_for_conversion(d.path(), 3, false, roomy.governor()).unwrap();
    let opened = roomy.reserved();
    s.shutdown().await.unwrap();
    // Room for every shard's open and less than one index's making.
    let budget = crate::convert::budget::Budget::new(opened + fixed / 2).unwrap();
    let s = ShardSet::open_for_conversion(d.path(), 3, false, budget.governor()).unwrap();
    let before = budget.reserved();
    let refused = s.vindex_create_scoped("r", 4, 4, 1).await;
    assert!(refused.is_err(), "made past its budget");
    for shard in 0..3 {
        assert!(
            !d.path()
                .join(format!("shard-{shard}"))
                .join("vindex-r")
                .exists(),
            "shard {shard} built the index it was refused"
        );
    }
    // Each shard's request gives its credit back when the shard reaps it,
    // just after it answered.
    let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while budget.reserved() != before && std::time::Instant::now() < end {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(budget.reserved(), before, "the refused making kept credit");
    s.shutdown().await.unwrap();
}

const CREATE_WATCH_CHILD: &str = "SKEG_TEST_CREATE_WATCH";

/// Indexes made on a store being converted promise what their making
/// allocates before it is allocated - each base's entry cache, the scratch
/// of writing it, what every shard keeps naming it and the copies its
/// ledgers and catalogue intent take - every thread of a child of its own
/// watched against the destination's authority, within credit at every
/// allocation. Names short and long, and enough indexes that what each
/// create copies of the ones before it shows.
#[test]
fn an_index_s_fixed_bytes_are_promised_before_they_are_allocated() {
    if std::env::var_os(CREATE_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["shard::conversion_tests::an_index_s_fixed_bytes_are_promised_before_they_are_allocated", "--exact", "--include-ignored", "--nocapture", "--test-threads=1"])
            .env(CREATE_WATCH_CHILD, "1")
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
            .filter(|l| l.contains("CREATE-WATCH "))
            .collect();
        assert_eq!(lines.len(), 1, "{stdout}");
        assert!(lines[0].contains(" deficit=0 "), "{}", lines[0]);
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let governor = budget.governor();
    let d = converting_store();
    let s = ShardSet::open_for_conversion(d.path(), 3, false, budget.governor()).unwrap();
    // The readiness comes before each worker's last startup allocations:
    // the watch starts once all three are in their request loops.
    let dirs: Vec<_> = (0..3)
        .map(|n| d.path().join(format!("shard-{n}")))
        .collect();
    super::worker::serving::wait(&dirs, std::time::Duration::from_secs(30));
    let trace = std::env::var_os("SKEG_DEFICIT_TRACE").is_some();
    let seen = crate::convert::unrecorded(|| {
        rt.block_on(async {
            if trace {
                crate::counting_allocator::deficit_trace::arm();
            }
            let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
            s.vindex_create_scoped("r", 4, 4, 1).await.unwrap();
            for i in 0..12usize {
                let name = format!("{i:02}-{}", "n".repeat(16 * i + 8));
                s.vindex_create_scoped(&name, 4, 4, 1).await.unwrap();
            }
            watch.finish()
        })
    });
    if trace {
        crate::counting_allocator::deficit_trace::print();
    }
    let fixed = skeg_vector::entry_cache_bytes();
    rt.block_on(s.shutdown()).unwrap();
    println!(
        "CREATE-WATCH fixed={fixed} deficit={} credit_after_close={}",
        seen.deficit,
        budget.reserved()
    );
}

const CREDIT_HELD_CHILD: &str = "SKEG_TEST_CREDIT_HELD";

/// A destination of `n` shards being converted, index `r` made, on the
/// governor of `budget`.
async fn destination_r(
    n: usize,
    budget: &crate::convert::budget::Budget,
) -> (tempfile::TempDir, ShardSet) {
    let d = converting_store();
    let s = ShardSet::open_for_conversion(d.path(), n, false, budget.governor()).unwrap();
    s.vindex_create_scoped("r", 4, 4, 1).await.unwrap();
    (d, s)
}

/// Row `id`'s converted write on the credit the converter takes for it.
async fn write_row(
    s: &ShardSet,
    budget: &crate::convert::budget::Budget,
    id: u64,
    payload: bool,
) -> Result<(), ShardError> {
    let p = payload.then(|| Bytes::from(id.to_le_bytes().to_vec()));
    let bytes =
        crate::shard::conversion::row_write_bytes("r", 4, p.as_ref().map(Bytes::len)).unwrap();
    let credit = budget
        .charge("a converted row", bytes)
        .unwrap()
        .into_reservation();
    s.vset_converted("r", id, vec![id as f32, 1.0, 0.0, 0.5], 0, None, p, credit)
        .await
}

/// `s`'s server flush run on every shard to completion.
async fn flushed(s: &ShardSet) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        for shard in 0..s.n_shards() {
            while let ShardResp::Count(1) = s
                .call_for_test(shard, ShardReq::FlushNow { name: "r".into() })
                .await
                .unwrap()
            {}
        }
        let c = census(s, "r").await;
        if c["delta"].0 == 0 && c["flushing"].0 == 0 {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the flush never finished: {c:?}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

/// The credit a destination actually holds against its
/// heap, every thread of a child of its own watched:
/// - rows written on the converter's per-row credit and flushed, at a scale
///   inside the index's first reservation step and one past it: the deficit
///   is what no held credit covers;
/// - writes waiting after their credit is released and before they answer
///   on two shards: what that window holds past the credit;
/// - one authority for both shards: a write held on one leaves the other's
///   credit refused, given once the first has drained.
///
/// A measurement: one line per case.
#[test]
#[ignore = "measurement: --include-ignored, in a process of its own"]
fn the_credit_a_destination_holds_against_its_heap() {
    if std::env::var_os(CREDIT_HELD_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::the_credit_a_destination_holds_against_its_heap",
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CREDIT_HELD_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for l in stdout.lines().filter(|l| l.contains("CREDIT-HELD ")) {
            println!("{l}");
        }
        return;
    }
    use crate::convert::budget::Budget;
    use crate::counting_allocator::{
        ProcessWatch, process_live_bytes, process_peak_bytes, process_reset_peak,
    };
    use crate::failpoint::{
        PlacementFailpoint::{ConvertedWriteApplied, ConvertedWriteHeld},
        arm_gate_at, release_gate_at, wait_entries_at,
    };
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| "default".to_owned());
    println!(
        "CREDIT-HELD env SKEG_ENTRY_CACHE={} SKEG_RERANK_CACHE_MB={}",
        env("SKEG_ENTRY_CACHE"),
        env("SKEG_RERANK_CACHE_MB")
    );
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    // The credit held against the heap, written and flushed.
    for rows in [10_000u64, 40_000] {
        for (payload, floor) in [(false, false), (true, false), (false, true), (true, true)] {
            let budget = Budget::new(1 << 34).unwrap();
            let governor = budget.governor();
            // The floor `convert` charges for these rows, held as it holds it.
            let _floor = floor.then(|| {
                use crate::convert::budget::{Floor, KeyTable, floor_bytes, segments};
                let mut tables = vec![KeyTable::default(); 3];
                if payload {
                    for id in 1..=rows {
                        tables[shard_for(&id.to_le_bytes(), 3)]
                            .add((crate::shard::BLOB_KEY_FIXED + 1) as u64)
                            .unwrap();
                    }
                }
                let f = Floor {
                    shards: 3,
                    value_cache_per_shard: 0,
                    segments: segments(3, [rows]).unwrap(),
                    query_cache_process: skeg_vector::process_query_cache().stats().limit,
                };
                budget
                    .charge("the engine's floor", floor_bytes(&f, &tables).unwrap())
                    .unwrap()
            });
            let (_d, s) = rt.block_on(destination_r(3, &budget));
            let (seen, heap_peak, heap_end, held_end, index) = crate::convert::unrecorded(|| {
                rt.block_on(async {
                    let watch = ProcessWatch::arm(&governor);
                    process_reset_peak();
                    for id in 1..=rows {
                        write_row(&s, &budget, id, payload).await.unwrap();
                    }
                    flushed(&s).await;
                    let index = census(&s, "r").await["memory"].0;
                    let seen = watch.finish();
                    let heap_peak = process_peak_bytes() - seen.unwatched;
                    let heap_end = process_live_bytes() - seen.unwatched;
                    (seen, heap_peak, heap_end, budget.reserved(), index)
                })
            });
            rt.block_on(s.shutdown()).unwrap();
            println!(
                "CREDIT-HELD case=written rows={rows} payload={payload} floor={floor} deficit={} heap_peak={heap_peak} heap_end={heap_end} credit_end={held_end} index_memory={index} credit_peak={} after={}",
                seen.deficit,
                budget.peak(),
                budget.reserved()
            );
        }
    }
    // Writes waiting between their credit's release and their answer.
    {
        const PARKED: u64 = 96;
        let budget = Budget::new(1 << 34).unwrap();
        let governor = budget.governor();
        let (_d, s) = rt.block_on(destination_r(2, &budget));
        // Every shard's first reservation step taken before the watch.
        rt.block_on(async {
            for id in 1..=8 {
                write_row(&s, &budget, id, true).await.unwrap();
            }
        });
        let s = Arc::new(s);
        arm_gate_at(ConvertedWriteApplied, "r");
        let (seen, heap_parked, credit_parked, shards) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = ProcessWatch::arm(&governor);
                let before = process_live_bytes();
                let mut writes = Vec::new();
                for id in 100..100 + PARKED {
                    let (s, budget) = (Arc::clone(&s), Arc::clone(&budget));
                    writes.push(tokio::spawn(async move {
                        write_row(&s, &budget, id, true).await
                    }));
                }
                wait_entries_at(ConvertedWriteApplied, "r", PARKED).await;
                let heap_parked = process_live_bytes() - before;
                let credit_parked = budget.reserved();
                let seen = watch.finish();
                release_gate_at(ConvertedWriteApplied, "r");
                for w in writes {
                    w.await.unwrap().unwrap();
                }
                let shards: std::collections::BTreeSet<usize> = (100..100 + PARKED)
                    .map(|id| shard_for(&id.to_le_bytes(), 2))
                    .collect();
                (seen, heap_parked, credit_parked, shards.len())
            })
        });
        let drained = budget.reserved();
        rt.block_on(Arc::try_unwrap(s).ok().unwrap().shutdown())
            .unwrap();
        println!(
            "CREDIT-HELD case=e19 parked={PARKED} shards={shards} deficit={} heap_parked={heap_parked} credit_parked={credit_parked} credit_drained={drained} after={}",
            seen.deficit,
            budget.reserved()
        );
    }
    // One authority: a converted record held on one shard, the other
    // shard's credit refused; given once the first is reaped. Records, not
    // rows: no index promise moves the room between the two.
    {
        let budget = Budget::new(1 << 34).unwrap();
        let (_d, s) = rt.block_on(destination_r(2, &budget));
        let a = (0u64..)
            .map(|i| format!("k{i}").into_bytes())
            .find(|k| shard_for(k, 2) == 0)
            .unwrap();
        let bytes = crate::shard::kv_write_bytes(a.len(), 1).unwrap();
        let record = |s: Arc<ShardSet>, budget: Arc<Budget>, k: Vec<u8>| async move {
            let credit = budget
                .charge("a converted record", bytes)
                .unwrap()
                .into_reservation();
            s.set_converted(Bytes::from(k), Bytes::from_static(b"v"), credit)
                .await
        };
        let s = Arc::new(s);
        rt.block_on(record(Arc::clone(&s), Arc::clone(&budget), a.clone()))
            .unwrap();
        rt.block_on(settles(&budget, budget.reserved() - bytes + 1));
        // Room for one record's credit and a half, no more.
        let filler = budget
            .charge(
                "filler",
                budget.cap() - budget.reserved() - bytes - bytes / 2,
            )
            .unwrap();
        let before = budget.reserved();
        let _kv_gate = crate::failpoint::CONVERTED_KV_GATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        arm_gate_at(ConvertedWriteHeld, "");
        let (refused, given) = rt.block_on(async {
            let held = tokio::spawn(record(Arc::clone(&s), Arc::clone(&budget), a.clone()));
            crate::failpoint::wait_reached(ConvertedWriteHeld, "").await;
            let refused = budget.charge("the other shard's record", bytes).is_err();
            release_gate_at(ConvertedWriteHeld, "");
            held.await.unwrap().unwrap();
            settles(&budget, before + 1).await;
            let given = budget.charge("the other shard's record", bytes).is_ok();
            (refused, given)
        });
        drop(filler);
        rt.block_on(Arc::try_unwrap(s).ok().unwrap().shutdown())
            .unwrap();
        println!(
            "CREDIT-HELD case=one-authority refused={refused} given_after_drain={given} after={}",
            budget.reserved()
        );
    }
}

const RECORD_WATCH_CHILD: &str = "SKEG_TEST_CONVERTED_RECORD_WATCH";

/// The record scenarios: records, writes in flight, value bytes, parked.
const RECORD_SCENARIOS: [(u64, usize, usize, bool); 5] = [
    (512, 7, 300, false),
    (2048, 1500, 300, false),
    (256, 64, 64 << 10, false),
    (600, 600, 300, true),
    (200, 200, 64 << 10, true),
];

/// Converted KV records written each on the credit its sizing asks for,
/// every thread watched against the destination's authority - as
/// [`what_a_converted_write_holds_is_inside_its_credit_on_every_thread`]
/// for rows. The child must exit well and report every scenario once, each
/// with no deficit and nothing reserved once the destination is closed.
#[test]
fn what_a_converted_record_holds_is_inside_its_credit_on_every_thread() {
    if std::env::var_os(RECORD_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::what_a_converted_record_holds_is_inside_its_credit_on_every_thread",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(RECORD_WATCH_CHILD, "1")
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
            .filter_map(|l| l.split_once("RECORD-WATCH ").map(|(_, m)| m))
            .collect();
        assert_eq!(seen.len(), RECORD_SCENARIOS.len(), "{stdout}");
        for (line, (records, at_once, value, parked)) in seen.iter().zip(RECORD_SCENARIOS) {
            assert!(
                line.starts_with(&format!(
                    "records={records} at_once={at_once} value={value} parked={parked} "
                )),
                "{line}"
            );
            let field = |name: &str| -> u64 {
                let v = line
                    .split(' ')
                    .find_map(|f| f.strip_prefix(&format!("{name}=")))
                    .unwrap_or_else(|| panic!("{name}: {line}"));
                v.parse().unwrap_or_else(|_| panic!("{name}: {line}"))
            };
            assert_eq!(field("deficit"), 0, "{line}");
            assert!(field("heap_peak") <= field("credit_peak"), "{line}");
            assert_eq!(field("reserved"), 0, "{line}");
        }
        return;
    }
    for (records, at_once, value, parked) in RECORD_SCENARIOS {
        let (w, heap_peak, credit_peak, reserved) =
            watched_records(records, at_once, value, parked);
        println!(
            "RECORD-WATCH records={records} at_once={at_once} value={value} parked={parked} deficit={} unwatched={} credit={} heap_peak={heap_peak} credit_peak={credit_peak} reserved={reserved}",
            w.deficit, w.unwatched, w.credit
        );
    }
}

/// `records` KV records, `at_once` in flight, `value` bytes each: what the
/// watch saw, the heap's peak and the credit's, and what the budget held
/// once the destination was closed.
fn watched_records(
    records: u64,
    at_once: usize,
    value: usize,
    parked: bool,
) -> (crate::counting_allocator::Watched, u64, u64, u64) {
    use crate::counting_allocator::ProcessWatch;
    use crate::failpoint::PlacementFailpoint::ConvertedWriteHeld as HELD;
    use futures_util::StreamExt;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = converting_store();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let s = ShardSet::open_for_conversion(d.path(), N, false, Arc::clone(&governor)).unwrap();
    const KEY: usize = 16 + 9;
    let writes: Vec<_> = (0..records)
        .map(|i| {
            let (s, governor) = (s.clone(), Arc::clone(&governor));
            async move {
                let credit = governor
                    .try_reserve(crate::shard::kv_write_bytes(KEY, value).unwrap())
                    .unwrap();
                let key = Bytes::from(skeg_core::keyspace::stored(
                    0,
                    format!("k{i:08}").as_bytes(),
                ));
                let v = Bytes::from(vec![b'v'; value]);
                s.set_converted(key, v, credit).await.unwrap();
            }
        })
        .collect();
    // Charged before the watch, as a conversion charges them: each shard's
    // inbox, each shard's key index for the records it holds (part of the
    // floor), and the test's own driver.
    let inboxes = budget
        .charge(
            "inboxes",
            crate::shard::inbox_bytes(at_once).unwrap() * N as u64,
        )
        .unwrap();
    let mut on = [0u64; N];
    for i in 0..records {
        on[shard_for(
            &skeg_core::keyspace::stored(0, format!("k{i:08}").as_bytes()),
            N,
        )] += 1;
    }
    let index: u64 = on
        .iter()
        .map(|&k| crate::convert::budget::key_index_bytes(k, k * KEY as u64).unwrap())
        .sum();
    let keys = budget.charge("the destination's key index", index).unwrap();
    let driver = budget
        .charge(
            "driver",
            (at_once * (std::mem::size_of_val(&writes[0]) + 128)) as u64,
        )
        .unwrap();
    let all = futures_util::stream::iter(writes)
        .buffer_unordered(at_once)
        .collect::<Vec<()>>();
    let _kv_gate = parked.then(|| {
        crate::failpoint::CONVERTED_KV_GATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    if parked {
        crate::failpoint::arm_gate_at(HELD, "");
    }
    let watch = ProcessWatch::arm(&governor);
    let heap_before = crate::counting_allocator::process_live_bytes();
    crate::counting_allocator::process_reset_peak();
    rt.block_on(async {
        let release = async {
            if parked {
                crate::failpoint::wait_entries_at(HELD, "", records).await;
                crate::failpoint::release_gate_at(HELD, "");
            }
        };
        futures_util::future::join(all, release).await
    });
    let heap_peak =
        u64::try_from(crate::counting_allocator::process_peak_bytes() - heap_before).unwrap();
    let seen = watch.finish();
    drop((inboxes, keys, driver));
    rt.block_on(s.shutdown()).unwrap();
    (seen, heap_peak, budget.peak(), budget.reserved())
}

const KEY_INDEX_CHILD: &str = "SKEG_TEST_KEY_INDEX_TERM";

/// Scenarios of [`each_part_of_the_key_index_term_is_seen_or_not_on_the_write_path`]:
/// name, shards, key bytes, keys per shard in the order the shards are
/// written. The last shard written ends where its table has just grown,
/// except in `full`, whose table filled after its last growth.
const KEY_INDEX_SCENARIOS: [(&str, usize, usize, &[u64]); 5] = [
    ("grown", 1, 25, &[3585]),
    ("full", 1, 25, &[7168]),
    ("shards", 4, 25, &[0, 449, 3585, 3585]),
    ("long", 1, 2048, &[3585]),
    ("one", 1, 25, &[1]),
];

/// How a scenario's key index is charged.
const KEY_INDEX_VARIANTS: [&str; 3] = ["current", "derived", "no-overlap"];

/// The heap of a table of `keys` keys of `key_bytes` in all, grown one
/// insertion at a time as the destination grows it: the table, the one it
/// replaced while both are held during the last growth (none when the first
/// allocation is the last), the keys. Derived from hashbrown's sizing, a
/// slot of a key's `Vec` and its entry, and control bytes of one group past
/// the slots, the widest group of the supported targets.
fn derived_key_index(keys: u64, key_bytes: u64, overlap: bool) -> u64 {
    if keys == 0 {
        return 0;
    }
    let buckets = match keys {
        0..4 => 4,
        4..8 => 8,
        n => (n * 8 / 7).next_power_of_two(),
    };
    let slot =
        (std::mem::size_of::<Vec<u8>>() + std::mem::size_of::<skeg_core::IndexEntry>()) as u64;
    let table = |b: u64| b * (slot + 1) + 16;
    let previous = if overlap && buckets > 4 {
        table(buckets / 2)
    } else {
        0
    };
    table(buckets) + previous + key_bytes
}

/// The key index term against the real write path of converted records, one
/// record in flight, each shard written whole before the next. Charged as
/// the floor charges it (current), as derived from the table's growth with
/// no per-key slack (derived), and without the table a growth replaces
/// (no-overlap). The first two must cover every thread; the third must not
/// wherever the last shard written has just grown or grew with fewer keys
/// than it ends with.
#[test]
fn each_part_of_the_key_index_term_is_seen_or_not_on_the_write_path() {
    if std::env::var_os(KEY_INDEX_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::each_part_of_the_key_index_term_is_seen_or_not_on_the_write_path",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(KEY_INDEX_CHILD, "1")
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
            .filter_map(|l| l.split_once("KEY-INDEX ").map(|(_, m)| m))
            .collect();
        assert_eq!(
            seen.len(),
            KEY_INDEX_SCENARIOS.len() * KEY_INDEX_VARIANTS.len(),
            "{stdout}"
        );
        for line in &seen {
            println!("KEY-INDEX {line}");
        }
        for line in &seen {
            let field = |name: &str| -> &str {
                line.split(' ')
                    .find_map(|f| f.strip_prefix(&format!("{name}=")))
                    .unwrap_or_else(|| panic!("{name}: {line}"))
            };
            let deficit: i64 = field("deficit").parse().unwrap();
            assert_eq!(field("reserved"), "0", "{line}");
            match (field("variant"), field("case")) {
                ("no-overlap", "one") | ("current" | "derived", _) => {
                    assert_eq!(deficit, 0, "{line}")
                }
                ("no-overlap", _) => {
                    assert!(deficit > 0, "the table a growth replaces is held: {line}")
                }
                _ => unreachable!("{line}"),
            }
        }
        return;
    }
    for (case, n, key_len, counts) in KEY_INDEX_SCENARIOS {
        for variant in KEY_INDEX_VARIANTS {
            let (w, heap_peak, charged, reserved) = watched_key_index(n, key_len, counts, variant);
            println!(
                "KEY-INDEX case={case} variant={variant} deficit={} unwatched={} credit={} charged={charged} heap_peak={heap_peak} reserved={reserved}",
                w.deficit, w.unwatched, w.credit
            );
        }
    }
}

/// One scenario of the key index term under one charge: what the watch
/// saw, the heap's peak, the key index charged, and what the budget held
/// once the destination was closed.
fn watched_key_index(
    n: usize,
    key_len: usize,
    counts: &[u64],
    variant: &str,
) -> (crate::counting_allocator::Watched, u64, u64, u64) {
    use crate::counting_allocator::ProcessWatch;
    const VALUE: usize = 1;
    let key = |i: u64| -> Vec<u8> {
        let mut k = format!("k{i:08}").into_bytes();
        k.resize(key_len - 16, b'x');
        skeg_core::keyspace::stored(0, &k)
    };
    // Which keys each shard takes, in the order the shards are written.
    let mut order: Vec<u64> = Vec::with_capacity(counts.iter().sum::<u64>() as usize);
    let mut next = 0u64;
    for (shard, &want) in counts.iter().enumerate() {
        let mut taken = 0;
        while taken < want {
            if shard_for(&key(next), n) == shard {
                order.push(next);
                taken += 1;
            }
            next += 1;
        }
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = converting_store();
    let budget = crate::convert::budget::Budget::new(1 << 32).unwrap();
    let governor = budget.governor();
    let s = ShardSet::open_for_conversion(d.path(), n, false, Arc::clone(&governor)).unwrap();
    let bytes = key_len as u64;
    let charged: u64 = counts
        .iter()
        .map(|&k| match variant {
            "current" => crate::convert::budget::key_index_bytes(k, k * bytes).unwrap(),
            "derived" => derived_key_index(k, k * bytes, true),
            "no-overlap" => derived_key_index(k, k * bytes, false),
            _ => unreachable!("{variant}"),
        })
        .sum();
    let inboxes = budget
        .charge("inboxes", crate::shard::inbox_bytes(1).unwrap() * n as u64)
        .unwrap();
    let keys = budget
        .charge("the destination's key index", charged)
        .unwrap();
    let watch = ProcessWatch::arm(&governor);
    let heap_before = crate::counting_allocator::process_live_bytes();
    crate::counting_allocator::process_reset_peak();
    rt.block_on(async {
        for &i in &order {
            let credit = governor
                .try_reserve(crate::shard::kv_write_bytes(key_len, VALUE).unwrap())
                .unwrap();
            s.set_converted(Bytes::from(key(i)), Bytes::from(vec![b'v'; VALUE]), credit)
                .await
                .unwrap();
        }
    });
    let heap_peak =
        u64::try_from(crate::counting_allocator::process_peak_bytes() - heap_before).unwrap();
    let seen = watch.finish();
    drop((inboxes, keys));
    rt.block_on(s.shutdown()).unwrap();
    drop(order);
    (seen, heap_peak, charged, budget.reserved())
}

/// A window, an answer or a record read back, let go by whoever holds it
/// last, gives what it holds back before its credit: at the credit's release
/// this thread holds nothing past what is left of it.
#[test]
fn an_answer_lets_what_it_holds_go_before_its_credit() {
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let window = crate::counting_allocator::excess_over(&g, || {
        let credit = g.try_reserve(1 << 20).unwrap();
        let mut records = Vec::with_capacity(64);
        records.extend((0..64).map(|_| crate::shard::Record::Key(Bytes::from(vec![7u8; 4096]))));
        drop(super::conversion::Window {
            records,
            next: crate::shard::Next::End,
            _credit: credit,
        });
    });
    let answered = crate::counting_allocator::excess_over(&g, || {
        let credit = g.try_reserve(1 << 20).unwrap();
        let resp = ShardResp::Vector(Some(vec![0.5f32; 64 << 10]));
        drop(super::conversion::Answered {
            resp,
            _credit: credit,
        });
    });
    let read_back = crate::counting_allocator::excess_over(&g, || {
        let credit = g.try_reserve(1 << 20).unwrap();
        drop(super::conversion::ReadBack {
            value: Some(vec![0.5f32; 64 << 10]),
            _credit: credit,
        });
    });
    assert_eq!(
        (window, answered, read_back),
        (0, 0, 0),
        "a credit went before what it covers: window, answer, record read back"
    );
    // The watch sees the other order: a credit let go under what it covers.
    let swapped = crate::counting_allocator::excess_over(&g, || {
        let credit = g.try_reserve(1 << 20).unwrap();
        let data = vec![7u8; 256 << 10];
        drop(credit);
        drop(data);
    });
    assert!(
        swapped >= 256 << 10,
        "a credit released under live data, unseen: {swapped}"
    );
}

const REQUEST_WATCH_CHILD: &str = "SKEG_TEST_REQUEST_WATCH";

/// A request on a store being converted is covered, its task included, by
/// credit taken before the task is spawned and held until it is freed. One
/// request is watched alone, after one that warms the path, with no other
/// credit in the process for a shortfall to hide in.
#[test]
fn a_request_s_task_is_covered_from_before_it_is_spawned() {
    if std::env::var_os(REQUEST_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::a_request_s_task_is_covered_from_before_it_is_spawned",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(REQUEST_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let deficit: i64 = stdout
            .lines()
            .find_map(|l| {
                l.split_once("REQUEST-WATCH deficit=")
                    .map(|(_, d)| d.trim().parse().unwrap())
            })
            .unwrap_or_else(|| panic!("no watch\n{stdout}"));
        assert_eq!(
            deficit, 0,
            "a request's task was allocated past the credit taken for it"
        );
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let governor = budget.governor();
    let d = converting_store();
    let s = ShardSet::open_for_conversion(d.path(), 1, false, budget.governor()).unwrap();
    super::worker::serving::wait(
        &[d.path().join("shard-0")],
        std::time::Duration::from_secs(30),
    );
    let ask = || ShardReq::VindexExists { name: "r".into() };
    let idle = budget.reserved();
    rt.block_on(s.call_for_test(0, ask())).unwrap();
    // The warming request is answered before its task lets its credit go: a
    // release inside the watch, of credit whose memory went before it, would
    // read as a deficit. Watched once it has all come back.
    let settled = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while budget.reserved() != idle {
        assert!(
            std::time::Instant::now() < settled,
            "the warming request kept its credit"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // Built before the watch: a request's own fields are its caller's to
    // charge, not the task's.
    let asked = ask();
    let seen = crate::convert::unrecorded(|| {
        rt.block_on(async {
            let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
            s.call_for_test(0, asked).await.unwrap();
            watch.finish()
        })
    });
    rt.block_on(s.shutdown()).unwrap();
    println!("REQUEST-WATCH deficit={}", seen.deficit);
}

const BOOKKEEPING_CHILD: &str = "SKEG_TEST_TASK_BOOKKEEPING";

/// `worker::TASK_BOOKKEEPING` holds for the runtime this build links: tasks
/// with futures of several sizes, each spawned through the worker's admitted
/// path on exactly `admitted_bytes` of credit, run and reaped with no heap
/// past that credit. A runtime whose bookkeeping outgrows the bound fails
/// here, not in a conversion.
#[test]
fn a_task_s_bookkeeping_is_within_its_bound() {
    if std::env::var_os(BOOKKEEPING_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::a_task_s_bookkeeping_is_within_its_bound",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(BOOKKEEPING_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let deficits: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("BOOKKEEPING "))
            .collect();
        assert_eq!(deficits.len(), 4, "{stdout}");
        for l in deficits {
            assert!(
                l.ends_with(" deficit=0"),
                "the runtime's bookkeeping is past TASK_BOOKKEEPING: {l}"
            );
        }
        return;
    }
    async fn holding<const N: usize>() -> usize {
        let held = std::hint::black_box([0u8; N]);
        tokio::task::yield_now().await;
        std::hint::black_box(&held).len()
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
    local.block_on(&rt, async {
        let mut set = tokio::task::JoinSet::new();
        // A first task outside the watch: the set's and the runtime's own
        // first-use allocations are not a task's.
        let warm = governor.try_reserve(1 << 20).unwrap();
        super::worker::spawn_admitted(&mut set, holding::<8>(), warm);
        set.join_next().await.unwrap().unwrap();
        macro_rules! watched {
            ($n:literal) => {{
                let task = holding::<$n>();
                let bytes = std::mem::size_of_val(&task);
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                let credit = governor
                    .try_reserve(super::worker::admitted_bytes(bytes))
                    .unwrap();
                super::worker::spawn_admitted(&mut set, task, credit);
                let done = set.join_next().await.unwrap().unwrap();
                drop(done);
                let seen = watch.finish();
                println!("BOOKKEEPING future={bytes} deficit={}", seen.deficit);
            }};
        }
        watched!(8);
        watched!(1024);
        watched!(8192);
        watched!(65536);
    });
}

const REPLY_WATCH_CHILD: &str = "SKEG_TEST_REPLY_WATCH";

/// A request's reply channel is freed by whichever end goes last. A caller
/// that takes its answer only after the shard has reaped the request's task,
/// and given back its credit, still holds a channel: covered on the caller's
/// side until it goes. Watched alone, the caller held back until the reap.
#[test]
fn a_reply_taken_after_the_reap_is_still_covered() {
    reply_after_the_reap("a_reply_taken_after_the_reap_is_still_covered", true);
}

/// The same caller giving up after the reap without taking its answer: the
/// answer still in the channel, the channel goes with the caller's end, and
/// the caller's promise only after it.
#[test]
fn a_reply_left_after_the_reap_is_still_covered() {
    reply_after_the_reap("a_reply_left_after_the_reap_is_still_covered", false);
}

fn reply_after_the_reap(test: &str, take: bool) {
    if std::env::var_os(REPLY_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                &format!("shard::conversion_tests::{test}"),
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(REPLY_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let deficit: i64 = stdout
            .lines()
            .find_map(|l| {
                l.split_once("REPLY-WATCH deficit=")
                    .map(|(_, d)| d.trim().parse().unwrap())
            })
            .unwrap_or_else(|| panic!("no watch\n{stdout}"));
        assert_eq!(
            deficit, 0,
            "the reply channel outlived the credit that covered it"
        );
        return;
    }
    use std::future::Future;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = crate::convert::budget::Budget::new(1 << 34).unwrap();
    let governor = budget.governor();
    let d = converting_store();
    let s = ShardSet::open_for_conversion(d.path(), 1, false, budget.governor()).unwrap();
    super::worker::serving::wait(
        &[d.path().join("shard-0")],
        std::time::Duration::from_secs(30),
    );
    let ask = || ShardReq::VindexExists { name: "r".into() };
    rt.block_on(s.call_for_test(0, ask())).unwrap();
    let settled = || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while governor.reserved_bytes() != 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "a request was never reaped"
            );
            std::thread::yield_now();
        }
    };
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    // The warm-up's task reaped and its credit back before the watch.
    settled();
    // A call's steps, as `call_via` takes them, with the caller's wait for
    // its answer held back until the shard has answered and reaped the task:
    // a call polled whole may find its answer already there.
    // The request itself is the caller's, made before the watch as a caller
    // makes it before the call.
    let req = ask();
    let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
    let req = s.admit(req).unwrap();
    let (tx, mut reply) = s.reply_channel(&req).unwrap();
    let sender = s.sender(0).unwrap();
    {
        // Pinned on the stack: nothing of the test's own on the heap.
        let send = std::pin::pin!(sender.send(super::ShardMsg::new(req, tx)));
        let std::task::Poll::Ready(sent) = send.poll(&mut cx) else {
            panic!("the shard's inbox is full")
        };
        sent.unwrap();
    }
    // Every credit but the caller's own is back.
    let own = reply._credit.as_ref().map_or(0, |c| c.bytes());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while governor.reserved_bytes() != own {
        assert!(
            std::time::Instant::now() < deadline,
            "the shard never reaped the request"
        );
        std::thread::yield_now();
    }
    if take {
        let std::task::Poll::Ready(answer) = std::pin::Pin::new(&mut reply).poll(&mut cx) else {
            panic!("not answered after the reap")
        };
        answer.unwrap();
    }
    drop(reply);
    drop(sender);
    let seen = watch.finish();
    rt.block_on(s.shutdown()).unwrap();
    println!("REPLY-WATCH deficit={}", seen.deficit);
}

const REPLY_CHANNEL_CHILD: &str = "SKEG_TEST_REPLY_CHANNEL";

/// `reply_bytes` holds for the runtime this build links: a reply channel made
/// and dropped on exactly that credit leaves no heap past it.
#[test]
fn a_reply_channel_is_within_its_bound() {
    if std::env::var_os(REPLY_CHANNEL_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::conversion_tests::a_reply_channel_is_within_its_bound",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(REPLY_CHANNEL_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("REPLY-CHANNEL deficit=0"),
            "the reply channel is past reply_bytes: {stdout}"
        );
        return;
    }
    let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
    let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
    let credit = governor.try_reserve(super::reply_bytes()).unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<ShardResp>();
    drop(tx);
    drop(rx);
    drop(credit);
    println!("REPLY-CHANNEL deficit={}", watch.finish().deficit);
}
