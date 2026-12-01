// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A search walk adds the CPU it spent to the window folds are sized by.
use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn a_search_walk_counts_its_cpu() {
    let dir = tempfile::TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create("q", 4, 1, 1).await.unwrap();
    s.vset("q", 1, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
        .await
        .unwrap();
    let before = super::fold_pace::search_cpu_spent();
    s.vsearch("q", vec![1.0, 0.0, 0.0, 0.0], 1, 16, 0, false, None)
        .await
        .unwrap();
    assert!(super::fold_pace::search_cpu_spent() > before);
    s.shutdown().await.unwrap();
}
