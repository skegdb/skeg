// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A routed index - rows placed by a semantic router, boundary rows copied on
//! a second shard - is carried to a destination placed by hash: one logical
//! row per id, after checking every copy of it agrees, vector and payload,
//! absent and empty told apart. Copies that disagree, a router that does not
//! read, a payload record on a shard holding no copy of its row: INCOMPLETE.

use std::path::Path;

use super::*;
use crate::convert::diagnostics::Undecided;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};

const N: usize = 2;

fn routed_rows() -> Vec<Vec<(u64, Vec<f32>)>> {
    vec![
        // shard 0: id 1 (also on 1), id 2 (only here), id 3 (also on 1)
        vec![
            (1, vec![1.0, 0.0]),
            (2, vec![0.0, 1.0]),
            (3, vec![0.6, 0.8]),
        ],
        // shard 1: the copies of 1 and 3, and id 4 only here
        vec![
            (1, vec![1.0, 0.0]),
            (3, vec![0.6, 0.8]),
            (4, vec![0.8, -0.6]),
        ],
    ]
}

fn hash_rows() -> Vec<Vec<(u64, Vec<f32>)>> {
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&10u64.to_le_bytes(), N)].push((10, vec![0.5, 0.5]));
    shards
}

/// Store with routed index `r` and hash-placed `h`, each copy's payload on
/// its shard: 1 → "p1" on both, 2 → none, 3 → empty on both, 4 → "p4".
/// `router`: the sidecar written. `extra`: records put on top.
async fn store(
    root: &Path,
    rows: Vec<Vec<(u64, Vec<f32>)>>,
    router: Vec<u8>,
    extra: &[(usize, Vec<u8>, Vec<u8>)],
) {
    test_store::write(
        root,
        N,
        &[
            Index {
                name: "r",
                dim: 2,
                shards: rows,
            },
            Index {
                name: "h",
                dim: 2,
                shards: hash_rows(),
            },
        ],
    );
    std::fs::write(root.join("router-r.bin"), router).unwrap();
    let pk = test_store::payload_key;
    test_store::put(
        root,
        0,
        &[(pk("r", 1), b"p1".to_vec()), (pk("r", 3), Vec::new())],
    )
    .await;
    test_store::put(
        root,
        1,
        &[
            (pk("r", 1), b"p1".to_vec()),
            (pk("r", 3), Vec::new()),
            (pk("r", 4), b"p4".to_vec()),
        ],
    )
    .await;
    // A hash-placed index keeps its blob on its row's shard.
    test_store::put(
        root,
        shard_for(&10u64.to_le_bytes(), N),
        &[(pk("h", 10), b"h10".to_vec())],
    )
    .await;
    test_store::put_routed(root, N, &[(b"plain".to_vec(), b"v".to_vec())]).await;
    for (s, k, v) in extra {
        test_store::put(root, *s, &[(k.clone(), v.clone())]).await;
    }
    test_store::ensure_logs(root, N).await;
}

fn router() -> Vec<u8> {
    test_store::router_v1(2, 2, 7, &[1.0, 0.0, 0.0, 1.0])
}

async fn convert_at(root: &Path, out: &Path) -> Converted {
    convert_with(root, out, &crate::convert::budget::test_budget())
        .await
        .unwrap()
}

async fn convert_with(root: &Path, out: &Path, budget: &Budget) -> io::Result<Converted> {
    let locks = lock_reopened(root).unwrap();
    let dest = create_destination(&locks, out).unwrap();
    convert(&locks, &dest, PrefixedKeys::Undeclared, budget).await
}

fn incomplete(c: Converted) -> crate::convert::NotDecided {
    match c {
        Converted::Incomplete(why) => why,
        Converted::Verified(v) => panic!("verified: {v:?}"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

/// The routed rows streamed, joined across shards.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_index_is_carried_by_hash_one_row_per_id() {
    carried_by_hash(crate::convert::budget::DEFAULT_BUDGET).await;
}

/// The same, under a budget short of one sort's charge: the routed write's
/// sorts take what its phase leaves, the data carried whole.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_index_is_carried_whole_under_a_budget_short_of_one_sort() {
    assert!(
        ROUTED_SHORT_CAP < crate::convert::classify::sort_charge(),
        "the cap is not short of a sort"
    );
    carried_by_hash(ROUTED_SHORT_CAP).await;
}

/// A budget short of one sort's charge that the routed fixture converts in.
const ROUTED_SHORT_CAP: u64 = 12 << 20;

async fn carried_by_hash(cap: u64) {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    store(src.path(), routed_rows(), router(), &[]).await;
    let to = out.path().join("converted");
    let budget = Budget::new(cap).unwrap();
    let carried = match convert_with(src.path(), &to, &budget).await.unwrap() {
        Converted::Verified(c) => c,
        Converted::Incomplete(why) => panic!("{why:?}"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    };
    assert_eq!(carried.rows, 4 + 1, "one row per id");
    // r1, r3 (empty, not absent), r4 and h10: a routed row's payload once,
    // whatever its copies.
    assert_eq!(carried.payloads, 3 + 1, "one payload per row that has one");
    assert_eq!(
        carried.routed,
        vec![RoutedCarried {
            name: "r".into(),
            epoch: 7,
            copies_collapsed: 2,
            ids: 4
        }]
    );
    let s = ShardSet::open_for_conversion(
        &to,
        N,
        true,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    let mut payloads = BTreeMap::new();
    for (shard, c) in s.contents().await.unwrap().into_iter().enumerate() {
        for ix in c.indexes {
            for (id, _, p) in ix.rows {
                assert_eq!(
                    shard_for(&id.to_le_bytes(), N),
                    shard,
                    "{} {id} is not on its hash shard",
                    ix.name
                );
                payloads.insert((ix.name.clone(), id), p.map(|b| b.to_vec()));
            }
        }
    }
    let want: BTreeMap<(String, u64), Option<Vec<u8>>> = [
        (("r".to_owned(), 1), Some(b"p1".to_vec())),
        (("r".to_owned(), 2), None),
        (("r".to_owned(), 3), Some(Vec::new())),
        (("r".to_owned(), 4), Some(b"p4".to_vec())),
        (("h".to_owned(), 10), Some(b"h10".to_vec())),
    ]
    .into();
    assert_eq!(payloads, want);
    for id in 1..=4u64 {
        let v = s.vget("r", id).await.unwrap().unwrap();
        assert_eq!(
            v,
            routed_rows()
                .into_iter()
                .flatten()
                .find(|(i, _)| *i == id)
                .unwrap()
                .1,
            "row {id}"
        );
    }
    // Anonymous keys, kept whole under the anonymous owner.
    let anon = |k: &[u8]| skeg_core::keyspace::stored(0, k);
    assert_eq!(
        s.get(&anon(b"plain")).await.unwrap().as_deref(),
        Some(&b"v"[..])
    );
    // The payload record a GET reached in the source is still a GET away.
    let pk1 = test_store::payload_key("r", 1);
    assert_eq!(
        s.get(&anon(&pk1)).await.unwrap().as_deref(),
        Some(&b"p1"[..]),
        "the KV observation of a copy's payload"
    );
    s.shutdown().await.unwrap();
    let text = report_text(&carried, &[0; 32]);
    assert!(
        text.contains("index r was routed") && text.contains("placed by hash"),
        "{text}"
    );
    assert!(text.contains("recall and cost"), "{text}");
    assert_eq!(budget.reserved(), 0, "credit outlived the run");
}

/// A routed write failing once the destination holds a prefix - the KV
/// records, its payloads among them - ends the run in an error, its credit
/// given back and the destination still marked as converting.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_write_failing_after_a_prefix_leaves_the_destination_unpublished() {
    use crate::failpoint::{WriteFailpoint, arm_at, disarm_at};
    // A name of its own: the failpoint is the process's.
    const NAME: &str = "failing-routed";
    let p: Option<&[u8]> = Some(b"p");
    {
        let (src, out) = (
            tempfile::TempDir::new().unwrap(),
            tempfile::TempDir::new().unwrap(),
        );
        three_copies(src.path(), NAME, None, 2, [p, p, p]).await;
        let to = out.path().join("converted");
        let budget = Budget::new(crate::convert::budget::DEFAULT_BUDGET).unwrap();
        arm_at(WriteFailpoint::VectorCommit, NAME);
        let r = convert_with(src.path(), &to, &budget).await;
        let fired = crate::failpoint::fired_at(WriteFailpoint::VectorCommit, NAME);
        disarm_at(WriteFailpoint::VectorCommit, NAME);
        assert!(fired, "the routed write was never reached");
        assert!(r.is_err(), "{:?}", r.map(|_| ()));
        assert!(to.join(crate::conversion_marker::CONVERTING).exists());
        assert!(
            !to.join(crate::conversion_marker::CONVERTED).exists(),
            "published"
        );
        assert_eq!(budget.reserved(), 0, "credit outlived the run");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn copies_that_disagree_are_never_reduced_to_one() {
    // A vector one ulp apart on the second copy.
    let mut rows = routed_rows();
    rows[1][0].1[1] = f32::from_bits(1);
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    store(src.path(), rows, router(), &[]).await;
    let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("copies of row 1 of r differ")),
        "{why:?}"
    );
    // A payload empty on one copy and absent on the other.
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    test_store::write(
        src.path(),
        N,
        &[
            Index {
                name: "r",
                dim: 2,
                shards: routed_rows(),
            },
            Index {
                name: "h",
                dim: 2,
                shards: hash_rows(),
            },
        ],
    );
    std::fs::write(src.path().join("router-r.bin"), router()).unwrap();
    let pk = test_store::payload_key;
    test_store::put(
        src.path(),
        0,
        &[(pk("r", 1), b"p1".to_vec()), (pk("r", 3), Vec::new())],
    )
    .await;
    test_store::put(
        src.path(),
        1,
        &[(pk("r", 1), b"p1".to_vec()), (pk("r", 4), b"p4".to_vec())],
    )
    .await;
    test_store::ensure_logs(src.path(), N).await;
    let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("payloads of row 3 of r differ")),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_router_that_does_not_read_leaves_the_conversion_incomplete() {
    let mut bad_crc = router();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 1;
    for (what, r) in [
        ("crc", bad_crc),
        (
            "dim",
            test_store::router_v1(2, 3, 7, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        ),
        (
            "k",
            test_store::router_v1(3, 2, 7, &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]),
        ),
        ("cut", router()[..20].to_vec()),
    ] {
        let (src, out) = (
            tempfile::TempDir::new().unwrap(),
            tempfile::TempDir::new().unwrap(),
        );
        store(src.path(), routed_rows(), r, &[]).await;
        let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
        assert!(
            why.examples.iter().any(|w| w.contains("router-r.bin")),
            "{what}: {why:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_record_where_no_copy_of_its_row_is_leaves_the_conversion_incomplete() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    // Row 2 has its one copy on shard 0; a blob of it on shard 1.
    store(
        src.path(),
        routed_rows(),
        router(),
        &[(1, test_store::payload_key("r", 2), b"stale".to_vec())],
    )
    .await;
    let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
    assert!(
        why.examples
            .iter()
            .any(|w| w.contains("shard-1 holds no copy of row 2 of r")),
        "{why:?}"
    );
    // One undecided record, the report says: its example and its count.
    assert_eq!(why.total, 1, "{why:?}");
}

/// Row 1 of routed `name` copied on three shards, the copy on `odd` one ulp
/// apart - or none - and row `alone` on shard 0 alone; each copy's shard
/// holding `payloads` of row 1, absent where `None`.
async fn three_copies(
    root: &Path,
    name: &str,
    odd: Option<usize>,
    alone: u64,
    payloads: [Option<&[u8]>; 3],
) {
    let mut shards = vec![Vec::new(); 3];
    for (s, copies) in shards.iter_mut().enumerate() {
        let mut v = vec![1.0f32, 0.0];
        if odd == Some(s) {
            v[1] = f32::from_bits(1);
        }
        copies.push((1u64, v));
    }
    shards[0].push((alone, vec![0.0, 1.0]));
    test_store::write(
        root,
        3,
        &[Index {
            name,
            dim: 2,
            shards,
        }],
    );
    std::fs::write(
        root.join(format!("router-{name}.bin")),
        test_store::router_v1(3, 2, 7, &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]),
    )
    .unwrap();
    // Small segments: the conversion verifies each one whole, its padding too.
    for (s, p) in payloads.iter().enumerate() {
        let records: Vec<_> = p
            .iter()
            .map(|p| (test_store::payload_key(name, 1), p.to_vec()))
            .collect();
        test_store::put_within(root, s, &records, 1 << 20).await;
    }
}

/// The verdict alone tells the copies apart, whichever of three differs:
/// what it says is its own, the read past it never reached.
#[tokio::test(flavor = "multi_thread")]
async fn the_verdict_compares_every_copy_not_the_first_two() {
    for odd in [None, Some(0), Some(1), Some(2)] {
        let src = tempfile::TempDir::new().unwrap();
        three_copies(src.path(), "r", odd, 2, [None; 3]).await;
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let read = read_source(
            &locks,
            &crate::convert::budget::test_budget(),
            scratch.path(),
        )
        .await
        .unwrap();
        match (odd, read) {
            (None, Ok(content)) => {
                assert_eq!(content.routed[0].copies_collapsed, 2, "the same copies")
            }
            (Some(_), Err(report)) => {
                assert_eq!(
                    (report.count(Undecided::RoutedCopiesDiffer), report.total()),
                    (1, 1),
                    "{odd:?}: {:?}",
                    report.lines()
                );
                assert_eq!(
                    report.examples(),
                    ["copies of row 1 of r differ (shard-0, shard-1, shard-2)"],
                    "{odd:?}"
                );
            }
            (odd, read) => panic!(
                "{odd:?}: {:?}",
                read.map(|_| ()).map_err(|r| r.lines().to_vec())
            ),
        }
    }
}

/// The verdict alone tells the copies' payloads apart, absent from empty and
/// whichever of three differs, the row before another or the last;
/// payloads that agree are carried.
#[tokio::test(flavor = "multi_thread")]
async fn the_verdict_compares_every_copys_payload() {
    let (p, q, empty): (Option<&[u8]>, Option<&[u8]>, Option<&[u8]>) =
        (Some(b"p"), Some(b"q"), Some(b""));
    for ((payloads, same), alone) in [
        ([p, p, p], true),
        ([empty, empty, empty], true),
        ([None, None, None], true),
        ([q, p, p], false),
        ([p, q, p], false),
        ([p, p, q], false),
        ([p, p, None], false),
        ([empty, empty, None], false),
        ([None, empty, None], false),
    ]
    .into_iter()
    .flat_map(|c| [(c, 0), (c, 2)])
    {
        let src = tempfile::TempDir::new().unwrap();
        three_copies(src.path(), "r", None, alone, payloads).await;
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let read = read_source(
            &locks,
            &crate::convert::budget::test_budget(),
            scratch.path(),
        )
        .await
        .unwrap();
        match (same, read) {
            (true, Ok(content)) => {
                assert_eq!(
                    content.payloads.get(&("r".to_owned(), 1)),
                    payloads[0].map(<[u8]>::to_vec).as_ref(),
                    "{payloads:?} {alone}"
                );
            }
            (false, Err(report)) => {
                assert_eq!(
                    (
                        report.count(Undecided::RoutedPayloadsDiffer),
                        report.total()
                    ),
                    (1, 1),
                    "{payloads:?} {alone}: {:?}",
                    report.lines()
                );
                assert_eq!(
                    report.examples(),
                    ["payloads of row 1 of r differ between its copies"],
                    "{payloads:?} {alone}"
                );
            }
            (_, read) => panic!(
                "{payloads:?} {alone}: {:?}",
                read.map(|_| ()).map_err(|r| r.lines().to_vec())
            ),
        }
    }
}

/// What the routed writer alone made of index `name` of the source at
/// `root` - no verdict and no second read before it: its result, each row's
/// id, vector and payload, the credit it still owned and what the run's
/// budget still held once the destination closed.
pub(super) struct WrittenAlone {
    pub result: Result<(), crate::convert::writer::WriteError>,
    pub rows: BTreeMap<u64, (Vec<f32>, Option<Vec<u8>>)>,
    pub credit_left: u64,
    pub reserved: u64,
}

pub(super) async fn write_alone(root: &Path, name: &str) -> WrittenAlone {
    use crate::convert::writer::{WriterStats, write_routed};
    let locks = lock_reopened(root).unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = out.path().join("converted");
    std::fs::create_dir(&dest).unwrap();
    std::fs::write(
        dest.join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    let plan = source072::plan::plan_vectors(&locks, &Budget::new(64 << 20).unwrap()).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(&dest, locks.shards().len(), false, budget.governor())
        .unwrap();
    let kind = plan
        .indexes
        .iter()
        .find(|ix| ix.name == name)
        .unwrap()
        .kind
        .unwrap_or(DEFAULT_KIND);
    s.vindex_create_scoped(name, 2, kind, DISK_BACKEND)
        .await
        .unwrap();
    let stats = WriterStats::default();
    let result = write_routed(&s, &locks, &plan, name, &budget, out.path(), &stats).await;
    let mut rows = BTreeMap::new();
    if result.is_ok() {
        for c in s.contents().await.unwrap() {
            for ix in c.indexes.into_iter().filter(|ix| ix.name == name) {
                for (id, _, p) in ix.rows {
                    rows.insert(
                        id,
                        (
                            s.vget(name, id).await.unwrap().unwrap(),
                            p.map(|b| b.to_vec()),
                        ),
                    );
                }
            }
        }
    }
    s.shutdown().await.unwrap();
    let credit_left = stats
        .writer_credit
        .load(std::sync::atomic::Ordering::Relaxed);
    WrittenAlone {
        result,
        rows,
        credit_left,
        reserved: budget.reserved(),
    }
}

/// The routed writer compares every copy of a row with its first, the
/// vector's bits and the payload's bytes apart - absent from empty, the
/// third copy as the second, the last row as one before another - before it
/// writes the row; copies that differ stop it, whatever was written before.
#[tokio::test(flavor = "multi_thread")]
async fn the_routed_writer_compares_every_copy_byte_for_byte() {
    use crate::convert::writer::WriteError;
    let (p, q, empty): (Option<&[u8]>, Option<&[u8]>, Option<&[u8]>) =
        (Some(b"p"), Some(b"q"), Some(b""));
    let cases: [(Option<usize>, [Option<&[u8]>; 3], Option<&str>); 12] = [
        (None, [p, p, p], None),
        (None, [empty, empty, empty], None),
        (None, [None, None, None], None),
        (Some(0), [p, p, p], Some("vectors")),
        (Some(1), [p, p, p], Some("vectors")),
        (Some(2), [p, p, p], Some("vectors")),
        (None, [q, p, p], Some("payloads")),
        (None, [p, q, p], Some("payloads")),
        (None, [p, p, q], Some("payloads")),
        (None, [p, p, None], Some("payloads")),
        (None, [empty, empty, None], Some("payloads")),
        (None, [None, empty, None], Some("payloads")),
    ];
    for ((odd, payloads, stop), alone) in cases.into_iter().flat_map(|c| [(c, 0), (c, 2)]) {
        let case = format!("{odd:?} {payloads:?} {alone}");
        let src = tempfile::TempDir::new().unwrap();
        three_copies(src.path(), "r", odd, alone, payloads).await;
        let w = write_alone(src.path(), "r").await;
        assert_eq!(w.credit_left, 0, "{case}: the writer kept credit");
        assert_eq!(
            w.reserved, 0,
            "{case}: credit outlived the writer and the destination"
        );
        match (stop, w.result) {
            (None, Ok(())) => {
                let want: BTreeMap<u64, (Vec<f32>, Option<Vec<u8>>)> = [
                    (1, (vec![1.0, 0.0], payloads[0].map(<[u8]>::to_vec))),
                    (alone, (vec![0.0, 1.0], None)),
                ]
                .into();
                assert_eq!(w.rows, want, "{case}");
            }
            (Some(what), Err(WriteError::Io(e))) => {
                assert!(
                    e.to_string().contains(&format!(
                        "copies of row 1 of r differ at the write: their {what}"
                    )),
                    "{case}: {e}"
                );
            }
            (stop, r) => panic!("{case}: {stop:?} against {r:?}"),
        }
    }
}

/// Copies the verdict's digests take for the same - forced to collide, the
/// vectors' in one index and the payloads' in another - pass the verdict and
/// are told apart by the writer's own comparison.
#[tokio::test(flavor = "multi_thread")]
async fn forced_collisions_pass_the_verdict_and_stop_at_the_writer() {
    use crate::convert::copy::{COLLIDING, COLLIDING_PAYLOADS};
    use crate::convert::writer::WriteError;
    let (p, q): (Option<&[u8]>, Option<&[u8]>) = (Some(b"p"), Some(b"q"));
    for (name, odd, payloads, what) in [
        (COLLIDING, Some(2), [p, p, p], "vectors"),
        (COLLIDING_PAYLOADS, None, [p, p, q], "payloads"),
    ] {
        let src = tempfile::TempDir::new().unwrap();
        three_copies(src.path(), name, odd, 2, payloads).await;
        {
            // The verdict decides the copies the same: only the second read,
            // still there, sees them otherwise.
            let locks = lock_reopened(src.path()).unwrap();
            let scratch = tempfile::TempDir::new().unwrap();
            let e = read_source(
                &locks,
                &crate::convert::budget::test_budget(),
                scratch.path(),
            )
            .await
            .map(|_| ())
            .unwrap_err();
            assert!(e.to_string().contains("disagree"), "{name}: {e}");
        }
        let w = write_alone(src.path(), name).await;
        match w.result {
            Err(WriteError::Io(e)) => assert!(
                e.to_string()
                    .contains(&format!("differ at the write: their {what}")),
                "{name}: {e}"
            ),
            r => panic!("{name}: {r:?}"),
        }
        assert_eq!((w.credit_left, w.reserved), (0, 0), "{name}");
    }
}

/// A shard whose index holds rows of another width than the first shard's -
/// changed since the whole read - is refused before any copy of it is put
/// into the record made for the first's.
#[tokio::test(flavor = "multi_thread")]
async fn a_shard_of_another_width_is_refused_before_its_copy_is_taken() {
    use crate::convert::writer::WriteError;
    let p: Option<&[u8]> = Some(b"p");
    let src = tempfile::TempDir::new().unwrap();
    three_copies(src.path(), "r", None, 2, [p, p, p]).await;
    // Shard 2's index rewritten at dim 3, its row 1 the same in its first two.
    let wide = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); 3];
    shards[2].push((1u64, vec![1.0f32, 0.0, 0.0]));
    test_store::write(
        wide.path(),
        3,
        &[Index {
            name: "r",
            dim: 3,
            shards,
        }],
    );
    let (from, to) = (wide.path().join("shard-2"), src.path().join("shard-2"));
    std::fs::remove_dir_all(to.join("vindex-r")).unwrap();
    std::fs::rename(from.join("vindex-r"), to.join("vindex-r")).unwrap();
    std::fs::copy(from.join("vindexes.registry"), to.join("vindexes.registry")).unwrap();
    let w = write_alone(src.path(), "r").await;
    match w.result {
        Err(WriteError::Io(e)) => assert!(
            e.to_string()
                .contains("row 1 of r on shard-2 is 12 bytes wide, the index's rows 8"),
            "{e}"
        ),
        r => panic!("{r:?}"),
    }
    assert_eq!((w.credit_left, w.reserved), (0, 0));
}

/// A routed write the destination's shards hold - every converted write of
/// the index parked with its credit - keeps that credit reserved, and the
/// writer does not return, until the shards are done with it, its merge
/// thread stopped and let go meanwhile: when every copy agrees; when the
/// merge stops on copies that differ with a row already handed on; and when
/// that held row's write fails as well, its error the one returned. Once it
/// returns the writer owns nothing, and the run's budget is back to nothing
/// once the destination closes.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_write_held_by_the_shards_keeps_its_credit_and_does_not_return_until_they_are_done()
 {
    use crate::convert::writer::{WriteError, WriterStats, write_routed};
    use crate::failpoint::PlacementFailpoint::{
        ConvertedWriteHeld as HELD, RoutedMergeStopped as STOPPED,
    };
    use crate::failpoint::WriteFailpoint::VectorCommit;
    use crate::failpoint::{
        arm_at, arm_gate_at, disarm_at, fired_at, fired_gate_at, release_gate_at,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    // A name of its own: the gate and the failpoint are the process's.
    const NAME: &str = "held-routed";
    /// Lets both gates go - and disarms the failpoint, once the write is
    /// over - however its holder ends, a panic included: nothing stays
    /// parked for the tests after it.
    struct Released {
        disarm: bool,
    }
    impl Drop for Released {
        fn drop(&mut self) {
            release_gate_at(HELD, NAME);
            release_gate_at(STOPPED, NAME);
            if self.disarm {
                disarm_at(VectorCommit, NAME);
            }
        }
    }
    let p: Option<&[u8]> = Some(b"p");
    // (the copy one ulp apart, the row of one copy, the held write failing)
    for (odd, alone, failing) in [(None, 2, false), (Some(2), 0, false), (Some(2), 0, true)] {
        let case = format!("{odd:?} {alone} {failing}");
        let src = tempfile::TempDir::new().unwrap();
        three_copies(src.path(), NAME, odd, alone, [p, p, p]).await;
        let locks = lock_reopened(src.path()).unwrap();
        let out = tempfile::TempDir::new().unwrap();
        let dest = out.path().join("converted");
        std::fs::create_dir(&dest).unwrap();
        std::fs::write(
            dest.join(crate::conversion_marker::CONVERTING),
            b"a conversion in progress\n",
        )
        .unwrap();
        let plan = source072::plan::plan_vectors(&locks, &Budget::new(64 << 20).unwrap()).unwrap();
        let budget = Arc::new(Budget::new(1 << 30).unwrap());
        let s =
            ShardSet::open_for_conversion(&dest, locks.shards().len(), false, budget.governor())
                .unwrap();
        let kind = plan
            .indexes
            .iter()
            .find(|ix| ix.name == NAME)
            .unwrap()
            .kind
            .unwrap_or(DEFAULT_KIND);
        s.vindex_create_scoped(NAME, 2, kind, DISK_BACKEND)
            .await
            .unwrap();
        let before = budget.reserved();
        let stats = Arc::new(WriterStats::default());
        let done = Arc::new(AtomicBool::new(false));
        let _released = Released { disarm: true };
        arm_gate_at(HELD, NAME);
        arm_gate_at(STOPPED, NAME);
        if failing {
            arm_at(VectorCommit, NAME);
        }
        // A write held by a shard and the merge thread stopped, its channel
        // closed and its error decided: the merge is let go, and the writer
        // is given the time to return early - past the parked thread's poll
        // of its release, 250 ms - before the shards let theirs go. What the
        // budget holds then, against the credit handed on.
        let watcher = tokio::spawn({
            let (budget, stats, done) = (budget.clone(), stats.clone(), done.clone());
            async move {
                let _released = Released { disarm: false };
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
                while !(done.load(Relaxed)
                    || (fired_gate_at(HELD, NAME) && fired_gate_at(STOPPED, NAME)))
                {
                    if std::time::Instant::now() > deadline {
                        return None;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                release_gate_at(STOPPED, NAME);
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                let held = (
                    budget.reserved().saturating_sub(before),
                    stats.credit_to_shards.load(Relaxed),
                    done.load(Relaxed),
                );
                release_gate_at(HELD, NAME);
                Some(held)
            }
        });
        let r = write_routed(&s, &locks, &plan, NAME, &budget, out.path(), &stats).await;
        done.store(true, Relaxed);
        let Some((reserved, handed, returned)) = watcher.await.unwrap() else {
            panic!("{case}: no write held and merge stopped in 60 s: {r:?}")
        };
        let failed = fired_at(VectorCommit, NAME);
        disarm_at(VectorCommit, NAME);
        assert!(
            fired_gate_at(HELD, NAME),
            "{case}: no write was held: {r:?}"
        );
        assert!(
            fired_gate_at(STOPPED, NAME),
            "{case}: the merge was never seen stopped: {r:?}"
        );
        assert!(
            handed > 0,
            "{case}: no credit was handed on: the hold proves nothing"
        );
        assert!(
            !returned,
            "{case}: the writer returned while the shards held its writes"
        );
        assert!(
            reserved >= handed,
            "{case}: {reserved} reserved while the shards held {handed} handed on"
        );
        assert_eq!(failed, failing, "{case}");
        match (odd, failing, &r) {
            (None, false, Ok(())) => {}
            (Some(_), false, Err(WriteError::Io(e))) => assert!(
                e.to_string().contains("differ at the write: their vectors"),
                "{case}: {e}"
            ),
            (Some(_), true, Err(WriteError::Io(e))) => assert!(
                e.to_string().contains(&format!("writing rows of {NAME}")),
                "{case}: not the held write's error: {e}"
            ),
            _ => panic!("{case}: {r:?}"),
        }
        assert_eq!(
            stats.writer_credit.load(Relaxed),
            0,
            "{case}: the writer kept credit"
        );
        s.shutdown().await.unwrap();
        assert_eq!(
            budget.reserved(),
            0,
            "{case}: credit outlived the writer and the destination"
        );
    }
}

const WRITE_WATCH_CHILD: &str = "SKEG_TEST_ROUTED_WRITE_WATCH_CHILD";
/// How far the emission's growth and the destination's alone part with
/// nothing held: two measurements, each moving run to run by some 30-40 KB
/// at its peak (the index's build and the writes in flight interleave
/// differently), their difference by some 50 KB. Above three times that;
/// a copy of the rows held, a row's worth at ten thousand rows, adds some
/// 500 KB.
const WRITE_JITTER: i64 = 160 << 10;
/// How many times each side is measured at each size, the least kept. The
/// destination flushes its index in the background and reopens the segment
/// it built; whether that reopen is live at the phase's peak varies run to
/// run, by some 330 KB, on either side. A copy the write holds is there in
/// every repeat, so the least of them keeps it; the reopen stays in it only
/// if every repeat catches it, which on macOS, where one run in two does, is
/// one in 2048. At ten thousand rows the repeats spread over some 400 KB on
/// Linux, near a copy's size: the more of them, the steadier their least.
const WRITE_REPEATS: usize = 11;
/// How far below the median of its repeats the destination's measurement
/// may fall and still be one of them. Now and then a phase's heap is read
/// from a start taken while something of the run before it was still live,
/// and reads up to 1.3 MB low; the repeats otherwise sit within some 150 KB
/// of one another, or 330 KB above with the reopen. A copy the write holds
/// raises every repeat of its size, the median with them.
const WRITE_LOW_READ: i64 = 500 << 10;

/// The least of `heaps` once those read low ([`WRITE_LOW_READ`]) are set
/// aside; most of them are kept.
fn least_read(mut heaps: Vec<i64>, what: &str) -> i64 {
    heaps.sort_unstable();
    let median = heaps[heaps.len() / 2];
    let kept: Vec<i64> = heaps
        .iter()
        .copied()
        .filter(|h| *h >= median - WRITE_LOW_READ)
        .collect();
    assert!(
        kept.len() > heaps.len() / 2,
        "{what}: most repeats read low: {heaps:?}"
    );
    kept[0]
}

/// The runs of the routed write's watch: the sorts small, so that both
/// sizes spill, at ten times the rows; and the sorts as a conversion has
/// them, measured.
const WRITE_RUNS: [(&str, u64); 3] = [("small", 1_000), ("small", 10_000), ("production", 10_000)];

/// What the destination holds for `rows` routed rows, written to it alone
/// as the conversion writes them: three shards, the source's records `kv`
/// first, then the index, then every row with its payload, as many in
/// flight as the writer keeps. The rows' writes are a phase of their own,
/// `destination-alone`, measured as the emission's is: its line carries the
/// heap they add at their most.
fn destination_alone(
    rt: &tokio::runtime::Runtime,
    kv: &std::collections::BTreeMap<Vec<u8>, Vec<u8>>,
    rows: u64,
) {
    use futures_util::StreamExt;
    let out = tempfile::TempDir::new().unwrap();
    let dest = out.path().join("converted");
    std::fs::create_dir(&dest).unwrap();
    std::fs::write(
        dest.join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(&dest, 3, false, budget.governor()).unwrap();
    rt.block_on(async {
        futures_util::stream::iter(kv)
            .for_each_concurrent(WRITES_IN_FLIGHT, |(k, v)| {
                let credit = budget
                    .charge("a record", 1 << 16)
                    .unwrap()
                    .into_reservation();
                let s = &s;
                async move {
                    s.set_converted(
                        bytes::Bytes::copy_from_slice(k),
                        bytes::Bytes::copy_from_slice(v),
                        credit,
                    )
                    .await
                    .unwrap()
                }
            })
            .await;
        s.vindex_create_scoped("r", 4, DEFAULT_KIND, DISK_BACKEND)
            .await
            .unwrap();
    });
    let governor = budget.governor();
    let mut alone = crate::convert::trace::phase("destination-alone", Some(&governor));
    alone.add("rows", rows);
    rt.block_on(futures_util::stream::iter(1..=rows).for_each_concurrent(
        crate::convert::writer::IN_FLIGHT,
        |id| {
            let credit = budget.charge("a row", 1 << 16).unwrap().into_reservation();
            let payload = bytes::Bytes::from(id.to_le_bytes().to_vec());
            let s = &s;
            async move {
                s.vset_converted(
                    "r",
                    id,
                    vec![id as f32, 1.0, 0.0, 0.5],
                    0,
                    None,
                    Some(payload),
                    credit,
                )
                .await
                .unwrap()
            }
        },
    ));
    alone.ok();
    drop(alone);
    rt.block_on(s.shutdown()).unwrap();
}

/// The routed write of a source decided whole, each writer, in a child of
/// its own, phase by phase: the verdict and its read, measured - the whole
/// read it still makes is not charged; the write, under the floor and the
/// inboxes the run charges before it, within its credit at every allocation
/// of every thread; and its vectors' phase - where the routed rows are
/// written in either writer - its sorts spilling at both sizes, for ten
/// times the rows its heap at its most grown by no more than a destination
/// grows holding those rows, written to it alone, within [`WRITE_JITTER`],
/// each side the least of [`WRITE_REPEATS`]: no copy held. Nothing reserved
/// once it is over.
#[test]
fn the_routed_write_holds_no_copy_whatever_the_rows() {
    if std::env::var_os(WRITE_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::routed_tests::the_routed_write_holds_no_copy_whatever_the_rows",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(WRITE_WATCH_CHILD, "1")
            .env("SKEG_CONVERT_TRACE", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{stderr}"
        );
        // Each run's line on stderr after its phases': the vectors' phase
        // heap of the run it follows, added to the line.
        let mut lines = Vec::new();
        let mut vectors = Vec::new();
        let mut emitted = Vec::new();
        let mut alone = std::collections::BTreeMap::new();
        let mut alone_runs = 0;
        for l in stderr.lines() {
            if let Some(at) = l.find("convert-phase name=destination-alone ") {
                let f = |k: &str| -> i64 {
                    l[at..]
                        .split(' ')
                        .find_map(|w| w.strip_prefix(k))
                        .unwrap_or_else(|| panic!("{l}"))
                        .parse()
                        .unwrap()
                };
                let (rows, heap) = (f("rows="), f("heap_peak="));
                alone_runs += 1;
                alone.entry(rows).or_insert_with(Vec::new).push(heap);
            }
            if let Some(at) = l.find("convert-phase name=write-routed-emit ") {
                emitted.push(
                    l[at..]
                        .split(' ')
                        .find_map(|f| f.strip_prefix("heap_peak="))
                        .unwrap_or_else(|| panic!("{l}"))
                        .to_owned(),
                );
            } else if let Some(at) = l.find("convert-phase name=write-vectors-streamed ") {
                vectors.push(
                    l[at..]
                        .split(' ')
                        .find_map(|f| f.strip_prefix("heap_peak="))
                        .unwrap_or_else(|| panic!("{l}"))
                        .to_owned(),
                );
            } else if let Some(at) = l.find("ROUTED-WRITE-WATCH ") {
                assert_eq!(
                    (vectors.len(), emitted.len()),
                    (1, 1),
                    "the vectors' and the emission's phase of: {l}"
                );
                lines.push(format!(
                    "{} vectors_heap={} emit_heap={}",
                    &l[at..],
                    vectors.pop().unwrap(),
                    emitted.pop().unwrap()
                ));
            }
        }
        // Every line, before any is judged: the run's numbers kept whatever fails.
        println!("{}\nDESTINATION-ALONE {alone:?}", lines.join("\n"));
        let small_runs = WRITE_RUNS.iter().filter(|(s, _)| *s == "small").count();
        assert_eq!(
            lines.len(),
            WRITE_RUNS.len() + small_runs * (WRITE_REPEATS - 1),
            "{stdout}\n{stderr}"
        );
        assert_eq!(alone_runs, small_runs * WRITE_REPEATS, "{stderr}");
        let alone: std::collections::BTreeMap<i64, i64> = alone
            .into_iter()
            .map(|(rows, heaps)| (rows, least_read(heaps, &format!("alone at {rows}"))))
            .collect();
        let (small, large) = (WRITE_RUNS[0].1 as i64, WRITE_RUNS[1].1 as i64);
        let grown = alone[&large] - alone[&small];
        assert!(
            grown > 0,
            "the destination alone did not grow: the bound proves nothing: {alone:?}"
        );
        let field = |l: &str, k: &str| -> i64 {
            l.split(' ')
                .find_map(|f| f.strip_prefix(&format!("{k}=")))
                .unwrap_or_else(|| panic!("{k}: {l}"))
                .parse()
                .unwrap()
        };
        for l in &lines {
            assert!(l.contains(" ok=true "), "{l}");
            assert_eq!(field(l, "deficit"), 0, "{l}");
            assert_eq!(field(l, "reserved"), 0, "{l}");
        }
        // The emission's low reads carry their sign: the vectors' phase they
        // fall in rose no higher than the verdict's heap, so it saw no write.
        // A copy the write holds raises that phase, so such a repeat cannot
        // be one that holds it. Most of the repeats are kept.
        let least_emitted = |rows: i64| -> i64 {
            let runs: Vec<&String> = lines
                .iter()
                .filter(|l| l.contains("sorts=small ") && field(l, "rows") == rows)
                .collect();
            assert_eq!(runs.len(), WRITE_REPEATS, "{rows}: {lines:?}");
            let heaps: Vec<i64> = runs
                .iter()
                .filter(|l| field(l, "vectors_heap") > field(l, "verdict_heap"))
                .map(|l| field(l, "emit_heap"))
                .collect();
            assert!(
                heaps.len() > WRITE_REPEATS / 2,
                "{rows}: most repeats saw no write: {lines:?}"
            );
            heaps.into_iter().min().unwrap()
        };
        let small = [least_emitted(small), least_emitted(large)];
        let excess = small[1] - small[0] - grown - WRITE_JITTER;
        println!(
            "ROUTED-WRITE-GROWTH grew={} bound={} excess={excess}",
            small[1] - small[0],
            grown + WRITE_JITTER
        );
        assert!(
            excess <= 0,
            "the routed emission's heap grew past the destination's by {excess}: {lines:?}"
        );
        return;
    }
    use crate::counting_allocator::{ProcessWatch, process_peak_bytes, process_reset_peak};
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    for (sorts, rows) in WRITE_RUNS {
        crate::convert::classify::SMALL_SORTS
            .store(sorts == "small", std::sync::atomic::Ordering::Release);
        {
            let src = tempfile::TempDir::new().unwrap();
            super::classify_tests::routed_rows(src.path(), rows, false);
            let locks = lock_reopened(src.path()).unwrap();
            let n = locks.shards().len();
            let budget = Budget::new(1 << 30).unwrap();
            let governor = budget.governor();
            let out = tempfile::TempDir::new().unwrap();
            governor.reset_peak();
            let (counts, verdict, verdict_heap) = crate::convert::unrecorded(|| {
                rt.block_on(async {
                    let watch = ProcessWatch::arm(&governor);
                    process_reset_peak();
                    let read =
                        counted_verdict(&locks, &budget, out.path(), PrefixedKeys::Undeclared)
                            .await;
                    let heap = process_peak_bytes();
                    let seen = watch.finish();
                    (read, seen, heap - seen.unwatched)
                })
            });
            let verdict_credit = budget.peak();
            let counts = match counts {
                Ok(Ok(c)) => c,
                other => panic!(
                    "{sorts} {rows}: not decided whole: {:?}",
                    other.map(|r| r.map(|_| ()).map_err(|r| r.lines().to_vec()))
                ),
            };
            if sorts == "small" {
                // The reference: the destination of these records alone, from
                // the whole read.
                let content = rt
                    .block_on(read_source(&locks, &budget, out.path()))
                    .unwrap()
                    .unwrap();
                let (kv, _) = destination_kv(&content, PrefixedKeys::Undeclared).unwrap();
                for _ in 0..WRITE_REPEATS {
                    destination_alone(&rt, &kv, rows);
                }
            }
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
                    crate::shard::inbox_bytes(WRITES_IN_FLIGHT)
                        .and_then(|b| b.checked_mul(n as u64)),
                )
                .unwrap();
            // What the run holds before it writes - the floor, the inboxes,
            // the verdict's counts - stays charged across the repeats: what
            // a write left is what is reserved past it.
            let held = budget.reserved();
            let repeats = if sorts == "small" { WRITE_REPEATS } else { 1 };
            for repeat in 0..repeats {
                let dest =
                    create_destination(&locks, &out.path().join(format!("converted-{repeat}")))
                        .unwrap();
                governor.reset_peak();
                let (ok, seen, heap) = crate::convert::unrecorded(|| {
                    rt.block_on(async {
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
                eprintln!(
                    "ROUTED-WRITE-WATCH sorts={sorts} rows={rows} ok={ok} deficit={} heap={heap} credit_peak={credit} verdict_deficit={} verdict_heap={verdict_heap} verdict_credit_peak={verdict_credit} reserved={}",
                    seen.deficit,
                    verdict.deficit,
                    budget.reserved() - held
                );
            }
            drop((floor, inboxes, counts));
            assert_eq!(budget.reserved(), 0, "{sorts} {rows}: credit left");
        }
    }
}

/// The routed conversion, every ask for credit refused in turn
/// - the verdict's and the read's, the write's, the routed writer's among
/// them: a refusal, never another error or an outcome; the credit back,
/// nothing published, the scratch empty.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_conversion_refused_at_any_ask_is_a_refusal() {
    let p: Option<&[u8]> = Some(b"p");
    let src = tempfile::TempDir::new().unwrap();
    three_copies(src.path(), "r", None, 2, [p, p, p]).await;
    {
        let roomy = Budget::new(1 << 30).unwrap();
        let out = tempfile::TempDir::new().unwrap();
        let c = convert_with(src.path(), &out.path().join("converted"), &roomy)
            .await
            .unwrap();
        assert!(matches!(c, Converted::Verified(_)));
        let asks = roomy.asks().seen.load(std::sync::atomic::Ordering::Acquire);
        // The verdict alone: the asks past it are the write's.
        let read = Budget::new(1 << 30).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        drop(
            counted_verdict(
                &lock_reopened(src.path()).unwrap(),
                &read,
                scratch.path(),
                PrefixedKeys::Undeclared,
            )
            .await
            .unwrap()
            .unwrap(),
        );
        let reading = read.asks().seen.load(std::sync::atomic::Ordering::Acquire);
        assert!(asks > reading, "no ask past the verdict: {asks} {reading}");
        eprintln!("REFUSE-EACH asks={asks} reading={reading}");
        for k in 0..asks {
            let budget = Budget::new(1 << 30).unwrap();
            budget
                .asks()
                .refuse
                .store(k, std::sync::atomic::Ordering::Release);
            let out = tempfile::TempDir::new().unwrap();
            let to = out.path().join("converted");
            match convert_with(src.path(), &to, &budget).await {
                Ok(Converted::OutOfBudget(_)) => {}
                other => panic!(
                    "ask {k} of {asks}: {:?}",
                    other.map(|c| matches!(c, Converted::Verified(_)))
                ),
            }
            assert_eq!(budget.reserved(), 0, "ask {k}: credit left");
            assert!(
                !to.join(crate::conversion_marker::CONVERTED).exists(),
                "ask {k}: published"
            );
            let left: Vec<_> = std::fs::read_dir(out.path())
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .filter(|n| n != "converted")
                .collect();
            assert!(left.is_empty(), "ask {k}: scratch left {left:?}");
        }
    }
}

/// A payload past the largest the routed writer measured - a shard grown
/// between its measure and its replay - is refused before it is copied into
/// the record, and the writer gives its credit back.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_payload_past_the_largest_measured_is_refused() {
    use crate::convert::writer::WriteError;
    use crate::failpoint::{
        WriteFailpoint::RoutedLargestUnderstated as UNDERSTATED, arm_at, disarm_at, fired_at,
    };
    // A name of its own: the failpoint is the process's.
    const NAME: &str = "grown-routed";
    let p: Option<&[u8]> = Some(b"p");
    let src = tempfile::TempDir::new().unwrap();
    three_copies(src.path(), NAME, None, 2, [p, p, p]).await;
    arm_at(UNDERSTATED, NAME);
    let w = write_alone(src.path(), NAME).await;
    let fired = fired_at(UNDERSTATED, NAME);
    disarm_at(UNDERSTATED, NAME);
    assert!(fired, "the measure was never understated");
    match &w.result {
        Err(WriteError::Refused(Refusal::Exceeds {
            what, requested, ..
        })) => {
            assert!(what.contains("past the largest its shards held"), "{what}");
            assert_eq!(*requested, 1);
        }
        r => panic!("{r:?}"),
    }
    assert_eq!(w.credit_left, 0, "the writer kept credit");
    assert_eq!(
        w.reserved, 0,
        "credit outlived the writer and the destination"
    );
}

/// A routed row is counted once, however many copies hold it, and its
/// payload once, on the shard its id routes to; the payload's key, which a
/// GET reaches on one shard, once as a record.
#[tokio::test(flavor = "multi_thread")]
async fn the_floor_counts_a_routed_row_and_its_payload_once() {
    use crate::convert::budget::KeyTable;
    let p: Option<&[u8]> = Some(b"p");
    let src = tempfile::TempDir::new().unwrap();
    three_copies(src.path(), "r", None, 2, [p, p, p]).await;
    let locks = lock_reopened(src.path()).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let (_, counts) = read_counted(
        &locks,
        &crate::convert::budget::test_budget(),
        scratch.path(),
        PrefixedKeys::Tenant,
    )
    .await
    .unwrap()
    .unwrap();
    let mut want = vec![KeyTable::default(); 3];
    want[shard_for(&1u64.to_le_bytes(), 3)] = KeyTable {
        keys: 1,
        key_bytes: (16 + 3 + 16 + 1 + 8 + 8) as u64,
    };
    let mut record = vec![0u8; 16];
    record.extend_from_slice(&test_store::payload_key("r", 1));
    assert!(
        want[shard_for(&record, 3)]
            .add(record.len() as u64)
            .is_some()
    );
    assert_eq!(counts.tables, want);
    assert_eq!(counts.rows, vec![("r".to_owned(), 2)]);
}
