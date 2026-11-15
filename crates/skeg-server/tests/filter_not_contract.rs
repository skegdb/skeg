// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What `NOT` matches in a served, filtered search, written out by hand.
//!
//! `NOT p` answers the ids that HAVE at least one field the filters can read
//! and do not satisfy `p`. A row stored without a payload, or with one no
//! filter can read (free text, no `key=value` token), matches no `NOT`:
//! it is outside the filtered universe, not outside `p`. `A AND NOT B` is the
//! same universe cut by `A`.
//!
//! This pins the behaviour as it is served today; whether it is the wanted
//! contract (against "every live row not matching `p`") is a product decision
//! recorded apart.

use bytes::Bytes;
use skeg_server::payload::parse_filter;
use skeg_server::shard::ShardSet;

const DIM: u32 = 4;

fn v(id: u64) -> Vec<f32> {
    vec![1.0, id as f32 * 0.01, 0.5, 0.25]
}

async fn served(s: &ShardSet, filter: &str) -> Vec<u64> {
    let hits = s
        .vsearch(
            "idx",
            v(0),
            100,
            0,
            0,
            false,
            Some(parse_filter(filter).unwrap()),
        )
        .await
        .unwrap();
    let mut ids: Vec<u64> = hits.into_iter().map(|(id, _, _)| id).collect();
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn not_matches_only_rows_with_a_readable_field() {
    let dir = tempfile::tempdir().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create("idx", DIM, 1, 1).await.unwrap();
    let rows: [(u64, Option<&'static [u8]>); 6] = [
        (1, Some(b"g=1")),
        (2, Some(b"g=2")),
        (3, Some(b"h=5")),
        (4, None),
        (5, Some(b"free text")),
        (6, Some(b"g=1 h=5")),
    ];
    for (id, blob) in rows {
        s.vset("idx", id, v(id), 0, None, blob.map(Bytes::from_static))
            .await
            .unwrap();
    }
    assert_eq!(served(&s, "g = 1").await, vec![1, 6]);
    // Rows 4 (no payload) and 5 (no readable field) are in no NOT.
    assert_eq!(served(&s, "NOT g = 1").await, vec![2, 3]);
    assert_eq!(served(&s, "NOT g EXISTS").await, vec![3]);
    assert_eq!(served(&s, "h = 5 AND NOT g = 1").await, vec![3]);
    assert_eq!(
        served(&s, "NOT (g = 1 OR g = 2 OR h = 5)").await,
        Vec::<u64>::new()
    );
    s.shutdown().await.unwrap();
}
