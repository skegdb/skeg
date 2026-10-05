//! A routed index - rows placed by a semantic router, boundary rows copied on
//! a second shard - is carried to a destination placed by hash: one logical
//! row per id, after checking every copy of it agrees, vector and payload,
//! absent and empty told apart. Copies that disagree, a router that does not
//! read, a payload record on a shard holding no copy of its row: INCOMPLETE.

use std::path::Path;

use super::*;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_source};

const N: usize = 2;

fn routed_rows() -> Vec<Vec<(u64, Vec<f32>)>> {
    vec![
        // shard 0: id 1 (also on 1), id 2 (only here), id 3 (also on 1)
        vec![(1, vec![1.0, 0.0]), (2, vec![0.0, 1.0]), (3, vec![0.6, 0.8])],
        // shard 1: the copies of 1 and 3, and id 4 only here
        vec![(1, vec![1.0, 0.0]), (3, vec![0.6, 0.8]), (4, vec![0.8, -0.6])],
    ]
}

fn hash_rows() -> Vec<Vec<(u64, Vec<f32>)>> {
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&10u64.to_le_bytes(), N)].push((10, vec![0.5, 0.5]));
    shards
}

/// The store, routed index `r` and hash-placed `h`, with the payload of each
/// copy on that copy's shard: 1 → "p1" on both, 2 → none, 3 → empty on both,
/// 4 → "p4". Then `damage` on the files before the records go in.
async fn store(root: &Path, rows: Vec<Vec<(u64, Vec<f32>)>>, router: Vec<u8>, extra: &[(usize, Vec<u8>, Vec<u8>)]) {
    test_store::write(
        root,
        N,
        &[Index { name: "r", dim: 2, shards: rows }, Index { name: "h", dim: 2, shards: hash_rows() }],
    );
    std::fs::write(root.join("router-r.bin"), router).unwrap();
    let pk = test_store::payload_key;
    test_store::put(root, 0, &[(pk("r", 1), b"p1".to_vec()), (pk("r", 3), Vec::new())]).await;
    test_store::put(root, 1, &[(pk("r", 1), b"p1".to_vec()), (pk("r", 3), Vec::new()), (pk("r", 4), b"p4".to_vec())])
        .await;
    // A hash-placed index keeps its blob on its row's shard.
    test_store::put(root, shard_for(&10u64.to_le_bytes(), N), &[(pk("h", 10), b"h10".to_vec())]).await;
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
    let locks = lock_source(root).unwrap();
    let dest = create_destination(&locks, out).unwrap();
    convert(&locks, &dest, PrefixedKeys::Undeclared, &crate::convert::budget::test_budget(), Writer::Materialised).await.unwrap()
}

fn incomplete(c: Converted) -> Vec<String> {
    match c {
        Converted::Incomplete(why) => why,
        Converted::Verified(v) => panic!("verified: {v:?}"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_routed_index_is_carried_by_hash_one_row_per_id() {
    let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
    store(src.path(), routed_rows(), router(), &[]).await;
    let to = out.path().join("converted");
    let carried = match convert_at(src.path(), &to).await {
        Converted::Verified(c) => c,
        Converted::Incomplete(why) => panic!("{why:?}"),
        Converted::OutOfBudget(r) => panic!("{r}"),
    };
    assert_eq!(carried.rows, 4 + 1, "one row per id");
    assert_eq!(carried.routed, vec![RoutedCarried { name: "r".into(), epoch: 7, copies_collapsed: 2, ids: 4 }]);
    let s = ShardSet::open_for_conversion(&to, N, true, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap();
    let mut payloads = BTreeMap::new();
    for (shard, c) in s.contents().await.unwrap().into_iter().enumerate() {
        for ix in c.indexes {
            for (id, _, p) in ix.rows {
                assert_eq!(shard_for(&id.to_le_bytes(), N), shard, "{} {id} is not on its hash shard", ix.name);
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
        assert_eq!(v, routed_rows().into_iter().flatten().find(|(i, _)| *i == id).unwrap().1, "row {id}");
    }
    // Anonymous keys, kept whole under the anonymous owner.
    let anon = |k: &[u8]| skeg_core::keyspace::stored(0, k);
    assert_eq!(s.get(&anon(b"plain")).await.unwrap().as_deref(), Some(&b"v"[..]));
    // The payload record a GET reached in the source is still a GET away.
    let pk1 = test_store::payload_key("r", 1);
    assert_eq!(s.get(&anon(&pk1)).await.unwrap().as_deref(), Some(&b"p1"[..]), "the KV observation of a copy's payload");
    s.shutdown().await.unwrap();
    let text = report_text(&carried, &[0; 32]);
    assert!(text.contains("index r was routed") && text.contains("placed by hash"), "{text}");
    assert!(text.contains("recall and cost"), "{text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn copies_that_disagree_are_never_reduced_to_one() {
    // A vector one ulp apart on the second copy.
    let mut rows = routed_rows();
    rows[1][0].1[1] = f32::from_bits(1);
    let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
    store(src.path(), rows, router(), &[]).await;
    let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
    assert!(why.iter().any(|w| w.contains("copies of row 1 of r differ")), "{why:?}");
    // A payload empty on one copy and absent on the other.
    let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
    test_store::write(
        src.path(),
        N,
        &[Index { name: "r", dim: 2, shards: routed_rows() }, Index { name: "h", dim: 2, shards: hash_rows() }],
    );
    std::fs::write(src.path().join("router-r.bin"), router()).unwrap();
    let pk = test_store::payload_key;
    test_store::put(src.path(), 0, &[(pk("r", 1), b"p1".to_vec()), (pk("r", 3), Vec::new())]).await;
    test_store::put(src.path(), 1, &[(pk("r", 1), b"p1".to_vec()), (pk("r", 4), b"p4".to_vec())]).await;
    test_store::ensure_logs(src.path(), N).await;
    let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
    assert!(why.iter().any(|w| w.contains("payloads of row 3 of r differ")), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_router_that_does_not_read_leaves_the_conversion_incomplete() {
    let mut bad_crc = router();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 1;
    for (what, r) in [
        ("crc", bad_crc),
        ("dim", test_store::router_v1(2, 3, 7, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0])),
        ("k", test_store::router_v1(3, 2, 7, &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5])),
        ("cut", router()[..20].to_vec()),
    ] {
        let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
        store(src.path(), routed_rows(), r, &[]).await;
        let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
        assert!(why.iter().any(|w| w.contains("router-r.bin")), "{what}: {why:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_record_where_no_copy_of_its_row_is_leaves_the_conversion_incomplete() {
    let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
    // Row 2 has its one copy on shard 0; a blob of it on shard 1.
    store(src.path(), routed_rows(), router(), &[(1, test_store::payload_key("r", 2), b"stale".to_vec())]).await;
    let why = incomplete(convert_at(src.path(), &out.path().join("c")).await);
    assert!(why.iter().any(|w| w.contains("shard-1 holds no copy of row 2 of r")), "{why:?}");
    // One undecided record, the report says: its example and its count.
    assert_eq!(why.last().map(String::as_str), Some("undecided in all: 1"), "{why:?}");
}
