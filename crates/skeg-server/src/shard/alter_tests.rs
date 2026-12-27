// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An alter of an index's contract: every shard serves the new one or every
//! shard serves the old one, wherever the alter stops.
//!
//! The states a crash can leave are built on closed stores from the two facts
//! that make them: whether the alter is still recorded, and which shards'
//! registries name the new contract. Syncs are not observed.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use skeg_vector::contract::{ContractChange, GraphKind, IndexContract};
use skeg_vector::{QuantKind, Space};
use tempfile::TempDir;

use super::registry::{VINDEX_REGISTRY, read_registry, restore_contract, write_registry};
use super::{IdentityAnswer, ShardError, ShardReq, ShardResp, ShardSet};
use crate::catalog_intent::{self, Op};
use crate::failpoint::PlacementFailpoint::{
    AlterBeforeTurn, ConsolidateHeld, RecodeBuild, ReopenBeforePublish, VindexAlterHeld,
    VindexDropHeld,
};
use crate::failpoint::{arm_gate_at, release_gate_at, wait_reached};

const NAME: &str = "docs";
const DIM: usize = 8;
const ROWS: u64 = 120;

/// Shard directories whose next registry writes are refused, and
/// how many of them.
static REFUSALS: parking_lot::Mutex<Vec<(PathBuf, usize)>> = parking_lot::Mutex::new(Vec::new());

pub(super) fn refuses(dir: &Path) -> bool {
    let mut refusals = REFUSALS.lock();
    match refusals.iter_mut().find(|(d, left)| d == dir && *left > 0) {
        Some((_, left)) => {
            *left -= 1;
            true
        }
        None => false,
    }
}

fn refuse_next(root: &Path, shard: usize, times: usize) {
    REFUSALS.lock().push((shard_dir(root, shard), times));
}

fn shard_dir(root: &Path, shard: usize) -> PathBuf {
    root.join(format!("shard-{shard}"))
}

/// Rows whose norms differ, so cosine and the inner product score them apart.
fn row(id: u64) -> Vec<f32> {
    (0..DIM as u64)
        .map(|d| (((id * 31 + d * 17) % 23) as f32 - 11.0) * (1.0 + (id % 5) as f32))
        .collect()
}

fn query() -> Vec<f32> {
    (0..DIM).map(|d| 1.0 + d as f32).collect()
}

const TQ2: QuantKind = QuantKind::TurboQuant { bits: 2 };

fn cosine() -> IndexContract {
    IndexContract::legacy_cosine(TQ2, 100)
}

fn mixed() -> IndexContract {
    IndexContract::with_defaults(Space::Dot, GraphKind::Vamana, Space::Cosine, TQ2, 100)
}

/// `METRIC dot GRAPHSPACE cosine`.
fn to_dot() -> ContractChange {
    ContractChange {
        space: Some(Space::Dot),
        graph_space: Some(Space::Cosine),
        ..ContractChange::default()
    }
}

const TQ4: QuantKind = QuantKind::TurboQuant { bits: 4 };

fn contract_of(space: Space, code: QuantKind) -> IndexContract {
    IndexContract::with_defaults(space, GraphKind::Vamana, space, code, 100)
}

/// `METRIC space KIND code`: other codes, and other edges when the space
/// changes.
fn to(space: Space, code: QuantKind) -> ContractChange {
    ContractChange {
        space: Some(space),
        code: Some(code),
        ..ContractChange::default()
    }
}

async fn dirty(s: &ShardSet) -> bool {
    let info = s.vindex_info_scoped(NAME).await.unwrap().unwrap();
    info.dirty
}

async fn filled(root: &Path, shards: usize) -> Arc<ShardSet> {
    let s = ShardSet::open(root, shards).unwrap();
    s.vindex_create_scoped_with_contract(NAME, DIM as u32, cosine())
        .await
        .unwrap();
    for id in 0..ROWS {
        s.vset(NAME, id, row(id), 0, None, None).await.unwrap();
    }
    s.vindex_consolidate(NAME).await.unwrap();
    Arc::new(s)
}

async fn evict(s: &ShardSet, shard: usize) {
    let req = ShardReq::Evict {
        name: NAME.to_owned(),
    };
    assert!(matches!(
        s.call(shard, req).await.unwrap(),
        ShardResp::Evicted(true)
    ));
}

/// Every hit is scored in `space`, whichever shard it came from.
async fn scores_in(s: &ShardSet, space: Space, when: &str) {
    let found = s
        .vsearch(NAME, query(), 10, 0, 0, false, None)
        .await
        .unwrap_or_else(|e| panic!("{when}: {e}"));
    assert_eq!(found.hits.len(), 10, "{when}");
    for hit in &found.hits {
        let want = space.similarity(&query(), &row(hit.0));
        assert!(
            (hit.1 - want).abs() <= 1e-4 * want.abs().max(1.0),
            "{when}: row {} scored {}, {space:?} gives {want}",
            hit.0,
            hit.1
        );
    }
}

/// What the shards hold in memory and what their registries record.
async fn contracts(s: &ShardSet, root: &Path) -> (Vec<IndexContract>, Vec<IndexContract>) {
    let mut held = Vec::new();
    for shard in 0..s.inner.n {
        let req = ShardReq::VindexIdentity {
            name: NAME.to_owned(),
        };
        match s.call(shard, req).await.unwrap() {
            ShardResp::VindexIdentity(IdentityAnswer::Present(i)) => {
                held.push(i.contract.unwrap());
            }
            _ => panic!("shard {shard} has no copy"),
        }
    }
    (held, recorded(root, s.inner.n))
}

fn recorded(root: &Path, n: usize) -> Vec<IndexContract> {
    (0..n)
        .map(|shard| {
            read_registry(&shard_dir(root, shard))
                .unwrap()
                .into_iter()
                .find(|e| e.name == NAME)
                .unwrap()
                .contract
                .unwrap()
        })
        .collect()
}

async fn all_are(s: &ShardSet, root: &Path, want: IndexContract, when: &str) {
    let every = vec![want; s.inner.n];
    assert_eq!(contracts(s, root).await, (every.clone(), every), "{when}");
    assert!(catalog_intent::pending(root).unwrap().is_empty(), "{when}");
}

#[tokio::test]
async fn an_alter_changes_the_scores_and_survives_every_reopen() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    scores_in(&s, Space::Cosine, "before").await;
    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    all_are(&s, dir.path(), mixed(), "after the alter").await;
    scores_in(&s, Space::Dot, "after the alter").await;
    for shard in 0..2 {
        evict(&s, shard).await;
    }
    scores_in(&s, Space::Dot, "after an evict").await;
    s.vindex_consolidate(NAME).await.unwrap();
    scores_in(&s, Space::Dot, "after a fold").await;
    s.shutdown().await.unwrap();

    let s = ShardSet::open(dir.path(), 2).unwrap();
    scores_in(&s, Space::Dot, "after a restart").await;
    let back = ContractChange {
        space: Some(Space::Cosine),
        ..ContractChange::default()
    };
    s.vindex_alter_scoped(NAME, back).await.unwrap();
    all_are(&s, dir.path(), cosine(), "altered back").await;
    scores_in(&s, Space::Cosine, "altered back").await;
    s.shutdown().await.unwrap();
}

/// Rows 0, 1 and 2 against the query `[1, 0]`: cosine ranks them 0 2 1, the
/// inner product 1 0 2 and the Euclidean distance 2 0 1, at distances 2, 5
/// and 0.125. Every value is zero past the second coordinate.
#[tokio::test]
async fn each_metric_ranks_and_scores_its_own_way_across_reopens() {
    let pad = |a: f32, b: f32| {
        let mut v = vec![0.0; DIM];
        (v[0], v[1]) = (a, b);
        v
    };
    for shards in [1, 2] {
        let dir = TempDir::new().unwrap();
        let s = ShardSet::open(dir.path(), shards).unwrap();
        s.vindex_create_scoped_with_contract(NAME, DIM as u32, cosine())
            .await
            .unwrap();
        for (id, (a, b)) in (0u64..).zip([(3.0, 0.0), (4.0, 4.0), (1.0, 0.125)]) {
            s.vset(NAME, id, pad(a, b), 0, None, None).await.unwrap();
        }
        let ranked = async |s: &ShardSet, when: &str| {
            let found = s
                .vsearch(NAME, pad(1.0, 0.0), 3, 0, 0, false, None)
                .await
                .unwrap_or_else(|e| panic!("{when}: {e}"));
            found.hits.iter().map(|h| (h.0, h.1)).collect::<Vec<_>>()
        };
        let ids = |hits: &[(u64, f32)]| hits.iter().map(|h| h.0).collect::<Vec<_>>();
        let alter = |space| ContractChange {
            space: Some(space),
            graph_space: Some(Space::Cosine),
            ..ContractChange::default()
        };
        let l2 = [(2, -0.125), (0, -2.0), (1, -5.0)];
        let dot = [(1, 4.0), (0, 3.0), (2, 1.0)];

        assert_eq!(ids(&ranked(&s, "cosine").await), [0, 2, 1]);
        s.vindex_alter_scoped(NAME, alter(Space::L2)).await.unwrap();
        assert_eq!(ranked(&s, "in the delta").await, l2, "{shards}");
        s.vindex_consolidate(NAME).await.unwrap();
        assert_eq!(ranked(&s, "in a segment").await, l2, "{shards}");
        s.shutdown().await.unwrap();

        let s = ShardSet::open(dir.path(), shards).unwrap();
        assert_eq!(ranked(&s, "after a restart").await, l2, "{shards}");
        s.vindex_alter_scoped(NAME, alter(Space::Dot))
            .await
            .unwrap();
        assert_eq!(ranked(&s, "dot").await, dot, "{shards}");
        s.vindex_alter_scoped(NAME, alter(Space::Cosine))
            .await
            .unwrap();
        assert_eq!(ids(&ranked(&s, "back").await), [0, 2, 1]);
        s.shutdown().await.unwrap();
    }
}

/// Equal rows tie in every space, on whichever shard they are, and ties come
/// back by id: the walk each search seeds for the next must not show.
#[tokio::test]
async fn ties_across_shards_come_back_by_id_in_every_space() {
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create_scoped_with_contract(NAME, DIM as u32, cosine())
        .await
        .unwrap();
    for id in 0..12 {
        s.vset(NAME, id, row(1), 0, None, None).await.unwrap();
    }
    s.vindex_consolidate(NAME).await.unwrap();
    for space in [Space::Cosine, Space::Dot, Space::L2] {
        let change = ContractChange {
            space: Some(space),
            graph_space: Some(Space::Cosine),
            ..ContractChange::default()
        };
        s.vindex_alter_scoped(NAME, change).await.unwrap();
        for _ in 0..4 {
            let found = s
                .vsearch(NAME, query(), 12, 0, 0, false, None)
                .await
                .unwrap();
            let ids: Vec<u64> = found.hits.iter().map(|h| h.0).collect();
            assert_eq!(ids, (0..12).collect::<Vec<_>>(), "{space:?}");
        }
    }
    s.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_evicted_index_is_altered() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    evict(&s, 1).await;
    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    all_are(&s, dir.path(), mixed(), "one shard evicted").await;
    scores_in(&s, Space::Dot, "one shard evicted").await;
    s.shutdown().await.unwrap();
}

/// A reopen that read the registry before the alter does not serve what it
/// read.
#[tokio::test]
async fn a_reopen_an_alter_overtakes_serves_the_new_contract() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 1).await;
    evict(&s, 0).await;
    let key = key(dir.path(), 0);
    arm_gate_at(ReopenBeforePublish, &key);
    let search = tokio::spawn({
        let s = s.clone();
        async move { scores_in(&s, Space::Dot, "the search that reopened it").await }
    });
    wait_reached(ReopenBeforePublish, &key).await;
    restore_contract(&shard_dir(dir.path(), 0), NAME, &mixed()).unwrap();
    release_gate_at(ReopenBeforePublish, &key);
    search.await.unwrap();
    s.shutdown().await.unwrap();
}

/// A registry from before contracts names none: the index is cosine, and an
/// alter of it is undone to cosine.
#[tokio::test]
async fn an_index_with_no_recorded_contract_is_altered() {
    let dir = TempDir::new().unwrap();
    filled(dir.path(), 2).await.shutdown().await.unwrap();
    for shard in 0..2 {
        let sdir = shard_dir(dir.path(), shard);
        let entries = read_registry(&sdir).unwrap();
        let rows: Vec<super::registry::RegistryRecord<'_>> = entries
            .iter()
            .map(|e| (e.name.as_str(), e.dim, e.kind.unwrap(), e.generation, None))
            .collect();
        write_registry(&sdir, &rows).unwrap();
    }
    let s = ShardSet::open(dir.path(), 2).unwrap();
    refuse_next(dir.path(), 1, 1);
    assert!(s.vindex_alter_scoped(NAME, to_dot()).await.is_err());
    all_are(&s, dir.path(), cosine(), "undone").await;
    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    all_are(&s, dir.path(), mixed(), "altered").await;
    scores_in(&s, Space::Dot, "altered").await;
    s.shutdown().await.unwrap();
}

/// An alter every shard made, whose record cannot be cleared, is reported as
/// failed and undone: the next open would undo it anyway.
#[cfg(unix)]
#[tokio::test]
async fn an_alter_whose_record_stays_is_undone() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let writable = |yes| {
        let mode = if yes { 0o755 } else { 0o555 };
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let key = key(dir.path(), 1);
    arm_gate_at(VindexAlterHeld, &key);
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to_dot()).await }
    });
    wait_reached(VindexAlterHeld, &key).await;
    writable(false);
    release_gate_at(VindexAlterHeld, &key);
    let failed = op.await.unwrap();
    writable(true);
    assert!(failed.is_err());
    let old = vec![cosine(); 2];
    assert_eq!(contracts(&s, dir.path()).await, (old.clone(), old));
    assert_eq!(catalog_intent::pending(dir.path()).unwrap().len(), 1);
    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    all_are(&s, dir.path(), mixed(), "asked again").await;
    s.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_alter_of_l_keeps_the_rest() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    let l = ContractChange {
        l: Some(321),
        ..ContractChange::default()
    };
    s.vindex_alter_scoped(NAME, l).await.unwrap();
    let mut want = mixed();
    want.search.l = 321;
    all_are(&s, dir.path(), want, "L altered").await;
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    let info = s.vindex_info_scoped(NAME).await.unwrap().unwrap();
    assert_eq!((info.l, info.contract), (321, Some(want)));
    s.shutdown().await.unwrap();
}

/// The rerank budget is only reachable through a template.
#[tokio::test]
async fn an_alter_of_the_rerank_alone_outlives_a_restart() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let mut want = cosine();
    want.rerank.mult = 5;
    want.rerank.floor = 90;
    assert_ne!(want, cosine());
    let template = ContractChange {
        template: Some(want),
        ..ContractChange::default()
    };
    s.vindex_alter_scoped(NAME, template).await.unwrap();
    all_are(&s, dir.path(), want, "rerank altered").await;
    scores_in(&s, Space::Cosine, "rerank altered").await;
    s.shutdown().await.unwrap();

    let s = ShardSet::open(dir.path(), 2).unwrap();
    all_are(&s, dir.path(), want, "after a restart").await;
    scores_in(&s, Space::Cosine, "after a restart").await;
    s.shutdown().await.unwrap();
}

#[tokio::test]
async fn what_an_alter_cannot_do_changes_nothing() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let registry = |shard| std::fs::read(shard_dir(dir.path(), shard).join(VINDEX_REGISTRY));
    let before = [registry(0).unwrap(), registry(1).unwrap()];
    let none = ContractChange::default();
    for (case, change) in [
        (
            "a code a dot graph has no form of",
            ContractChange {
                space: Some(Space::Dot),
                code: Some(QuantKind::TurboQuant { bits: 1 }),
                ..none
            },
        ),
        (
            "a code of no disk index",
            ContractChange {
                code: Some(QuantKind::F32),
                ..none
            },
        ),
        (
            "an L past the limit",
            ContractChange {
                l: Some(skeg_vector::MAX_L_SEARCH as u32 + 1),
                ..none
            },
        ),
    ] {
        let err = s.vindex_alter_scoped(NAME, change).await.unwrap_err();
        assert!(
            matches!(err, ShardError::InvalidRequest(_)),
            "{case}: {err}"
        );
    }
    let same = ContractChange {
        l: Some(100),
        space: Some(Space::Cosine),
        ..none
    };
    s.vindex_alter_scoped(NAME, same).await.unwrap();
    assert_eq!([registry(0).unwrap(), registry(1).unwrap()], before);
    all_are(&s, dir.path(), cosine(), "refused or unchanged").await;

    assert!(matches!(
        s.vindex_alter_scoped("nothing", to_dot()).await,
        Err(ShardError::NotFound { .. })
    ));
    s.vindex_create("flat", DIM as u32, 1, 0).await.unwrap();
    assert!(matches!(
        s.vindex_alter_scoped("flat", to_dot()).await,
        Err(ShardError::InvalidRequest(_))
    ));
    s.shutdown().await.unwrap();
}

/// A shard that cannot record the new contract fails the alter, and the
/// shards that did record it go back.
#[tokio::test]
async fn an_alter_one_shard_refuses_is_undone_on_the_others() {
    for refusing in 0..3 {
        let dir = TempDir::new().unwrap();
        let s = filled(dir.path(), 3).await;
        refuse_next(dir.path(), refusing, 1);
        let when = format!("shard {refusing} refused");
        assert!(
            s.vindex_alter_scoped(NAME, to_dot()).await.is_err(),
            "{when}"
        );
        all_are(&s, dir.path(), cosine(), &when).await;
        scores_in(&s, Space::Cosine, &when).await;
        s.shutdown().await.unwrap();
    }
}

/// An alter shard 1 refused and shard 0 could not go back from: the shards
/// record different contracts, and the alter is still recorded.
async fn left_apart(s: &Arc<ShardSet>, root: &Path) {
    // Shard 1 refuses the alter, then shard 0 refuses to go back.
    arm_gate_at(VindexAlterHeld, &key(root, 1));
    refuse_next(root, 1, 1);
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to_dot()).await }
    });
    wait_reached(VindexAlterHeld, &key(root, 1)).await;
    until_shard_0(s, mixed()).await;
    refuse_next(root, 0, 1);
    release_gate_at(VindexAlterHeld, &key(root, 1));
    assert!(op.await.unwrap().is_err());
    assert_eq!(
        recorded(root, 2),
        vec![mixed(), cosine()],
        "the undo was meant to fail"
    );
}

/// A drop every shard refuses keeps the index, under one contract: its record
/// must not have replaced the unfinished alter's.
#[tokio::test]
async fn a_refused_drop_leaves_no_half_altered_index() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    left_apart(&s, dir.path()).await;
    for shard in 0..2 {
        arm_gate_at(VindexDropHeld, &key(dir.path(), shard));
    }
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_drop(NAME, 0).await }
    });
    for shard in 0..2 {
        wait_reached(VindexDropHeld, &key(dir.path(), shard)).await;
        refuse_next(dir.path(), shard, 1);
        release_gate_at(VindexDropHeld, &key(dir.path(), shard));
    }
    assert!(op.await.unwrap().is_err());
    s.shutdown().await.unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    all_are(&s, dir.path(), cosine(), "after the refused drop").await;
    s.shutdown().await.unwrap();
}

/// When the undo fails too, the shards disagree until something meets it: a
/// search, another alter, a drop, or the next open.
#[tokio::test]
async fn an_undo_that_failed_is_finished_by_whoever_meets_it() {
    for meeting in ["search", "info", "alter", "drop", "open"] {
        let dir = TempDir::new().unwrap();
        let s = filled(dir.path(), 2).await;
        left_apart(&s, dir.path()).await;
        match meeting {
            "search" => scores_in(&s, Space::Cosine, meeting).await,
            "info" => {
                let info = s.vindex_info_scoped(NAME).await.unwrap().unwrap();
                assert_eq!(info.contract, Some(cosine()));
            }
            "alter" => {
                s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
                all_are(&s, dir.path(), mixed(), meeting).await;
                s.shutdown().await.unwrap();
                continue;
            }
            "drop" => {
                s.vindex_drop(NAME, 0).await.unwrap();
                assert!(s.vindex_info_scoped(NAME).await.unwrap().is_none());
                assert!(catalog_intent::pending(dir.path()).unwrap().is_empty());
                s.shutdown().await.unwrap();
                continue;
            }
            _ => {
                s.shutdown().await.unwrap();
                let s = ShardSet::open(dir.path(), 2).unwrap();
                all_are(&s, dir.path(), cosine(), meeting).await;
                s.shutdown().await.unwrap();
                continue;
            }
        }
        all_are(&s, dir.path(), cosine(), meeting).await;
        s.shutdown().await.unwrap();
    }
}

fn key(root: &Path, shard: usize) -> String {
    shard_dir(root, shard).display().to_string()
}

async fn until_shard_0(s: &ShardSet, want: IndexContract) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let req = ShardReq::VindexIdentity {
            name: NAME.to_owned(),
        };
        if let ShardResp::VindexIdentity(IdentityAnswer::Present(i)) = s.call(0, req).await.unwrap()
            && i.contract == Some(want)
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "shard 0 never got there"
        );
        tokio::task::yield_now().await;
    }
}

/// A search that meets an alter done on one shard of two waits for it: its
/// scores are all of one space, never of both.
#[tokio::test(flavor = "multi_thread")]
async fn a_search_during_an_alter_answers_in_one_space() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let key = key(dir.path(), 1);
    arm_gate_at(VindexAlterHeld, &key);
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to_dot()).await }
    });
    wait_reached(VindexAlterHeld, &key).await;
    until_shard_0(&s, mixed()).await;
    let search = tokio::spawn({
        let s = s.clone();
        async move { scores_in(&s, Space::Dot, "during the alter").await }
    });
    let info = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_info_scoped(NAME).await }
    });
    // Too short only lets a broken build pass; a fixed one answers the same.
    tokio::time::sleep(Duration::from_millis(50)).await;
    release_gate_at(VindexAlterHeld, &key);
    op.await.unwrap().unwrap();
    search.await.unwrap();
    assert_eq!(
        info.await.unwrap().unwrap().unwrap().contract,
        Some(mixed())
    );
    s.shutdown().await.unwrap();
}

/// A caller that goes away halfway leaves the alter recorded and the shards
/// apart: the next search puts them back together.
#[tokio::test(flavor = "multi_thread")]
async fn an_alter_whose_caller_went_away_is_undone() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let key = key(dir.path(), 1);
    arm_gate_at(VindexAlterHeld, &key);
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to_dot()).await }
    });
    wait_reached(VindexAlterHeld, &key).await;
    until_shard_0(&s, mixed()).await;
    op.abort();
    assert!(op.await.unwrap_err().is_cancelled());
    release_gate_at(VindexAlterHeld, &key);
    scores_in(&s, Space::Cosine, "after the caller went away").await;
    all_are(&s, dir.path(), cosine(), "after the caller went away").await;
    s.shutdown().await.unwrap();
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

/// Every state a crash can leave: recorded or not, and each shard's registry
/// before or after its own change. A writable open serves the old contract
/// everywhere when the alter is recorded, and what is there when it is not. A
/// read-only open writes nothing and refuses only shards that disagree.
#[tokio::test]
async fn an_open_undoes_a_recorded_alter_wherever_it_stopped() {
    for new in [
        mixed(),
        contract_of(Space::Dot, TQ2),
        contract_of(Space::Cosine, TQ4),
        contract_of(Space::L2, TQ2),
    ] {
        an_open_undoes_a_recorded_alter_to(new).await;
    }
}

async fn an_open_undoes_a_recorded_alter_to(new: IndexContract) {
    const SHARDS: usize = 3;
    let fixture = TempDir::new().unwrap();
    filled(fixture.path(), SHARDS)
        .await
        .shutdown()
        .await
        .unwrap();
    let work = TempDir::new().unwrap();
    for done in 0..1usize << SHARDS {
        let on = |shard: usize| done >> shard & 1 == 1;
        let state = |tag: &str, intent: bool| {
            let root = work.path().join(format!("{done}-{tag}"));
            copy_tree(fixture.path(), &root);
            for shard in (0..SHARDS).filter(|s| on(*s)) {
                restore_contract(&shard_dir(&root, shard), NAME, &new).unwrap();
            }
            if intent {
                catalog_intent::record(&root, Op::Alter(cosine()), NAME).unwrap();
            }
            root
        };
        let agree = done == 0 || done == (1 << SHARDS) - 1;

        let root = state("writable", true);
        for pass in ["first open", "second open"] {
            let s = ShardSet::open(&root, SHARDS).unwrap();
            let when = format!("{pass}, done {done:03b}");
            all_are(&s, &root, cosine(), &when).await;
            scores_in(&s, Space::Cosine, &when).await;
            s.shutdown().await.unwrap();
        }

        let root = state("read-only", true);
        let before = recorded(&root, SHARDS);
        let opened = ShardSet::open_mode(&root, SHARDS, true, TQ2);
        assert_eq!(opened.is_ok(), agree, "read-only, done {done:03b}");
        if let Ok(s) = opened {
            let space = if done == 0 { Space::Cosine } else { new.space };
            scores_in(&s, space, "read-only").await;
            s.shutdown().await.unwrap();
        }
        assert_eq!(recorded(&root, SHARDS), before);
        assert_eq!(catalog_intent::pending(&root).unwrap().len(), 1);
    }

    // Acknowledged: the record is gone, and the new contract stays.
    let root = work.path().join("acknowledged");
    copy_tree(fixture.path(), &root);
    for shard in 0..SHARDS {
        restore_contract(&shard_dir(&root, shard), NAME, &new).unwrap();
    }
    let s = ShardSet::open(&root, SHARDS).unwrap();
    all_are(&s, &root, new, "acknowledged").await;
    scores_in(&s, new.space, "acknowledged").await;
    s.shutdown().await.unwrap();
}

/// The results are of the new space as soon as the alter returns. The edges
/// are owed only when their space changed, and a fold settles them.
#[tokio::test]
async fn an_alter_that_needs_codes_serves_at_once_and_a_fold_builds_the_edges() {
    for shards in 1..=3 {
        let dir = TempDir::new().unwrap();
        let mut s = filled(dir.path(), shards).await;
        for (space, code, edges_owed) in [
            (Space::Dot, TQ2, true),
            (Space::Dot, TQ4, false),
            (Space::Cosine, TQ4, true),
            (Space::Cosine, QuantKind::Int8, false),
            (Space::Dot, TQ2, true),
            (Space::L2, TQ2, true),
            (Space::Dot, TQ2, true),
            (Space::L2, TQ4, true),
            (Space::L2, TQ2, false),
            (Space::Cosine, TQ2, true),
        ] {
            let when = format!("{shards} shards, {space:?} {code:?}");
            let want = contract_of(space, code);
            s.vindex_alter_scoped(NAME, to(space, code)).await.unwrap();
            all_are(&s, dir.path(), want, &when).await;
            scores_in(&s, space, &when).await;
            assert_eq!(dirty(&s).await, edges_owed, "{when}");

            s.shutdown().await.unwrap();
            s = Arc::new(ShardSet::open(dir.path(), shards).unwrap());
            all_are(&s, dir.path(), want, &when).await;
            scores_in(&s, space, &when).await;
            assert_eq!(dirty(&s).await, edges_owed, "{when}, reopened");

            s.vindex_consolidate(NAME).await.unwrap();
            scores_in(&s, space, &when).await;
            assert!(!dirty(&s).await, "{when}, folded");
            let info = s.vindex_info_scoped(NAME).await.unwrap().unwrap();
            assert_eq!((info.kind, info.count), (code.to_wire().unwrap(), ROWS));
        }
        s.shutdown().await.unwrap();
    }
}

/// An alter of `s` to a dot graph, parked on `shard` before it builds a code.
async fn building(
    s: &Arc<ShardSet>,
    root: &Path,
    shard: usize,
) -> tokio::task::JoinHandle<Result<(), ShardError>> {
    arm_gate_at(RecodeBuild, &key(root, shard));
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to(Space::Dot, TQ2)).await }
    });
    wait_reached(RecodeBuild, &key(root, shard)).await;
    op
}

#[tokio::test(flavor = "multi_thread")]
async fn the_index_is_in_service_while_its_codes_are_built() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let op = building(&s, dir.path(), 1).await;
    scores_in(&s, Space::Cosine, "while the codes are built").await;
    all_are(&s, dir.path(), cosine(), "while the codes are built").await;
    for id in ROWS..ROWS + 20 {
        s.vset(NAME, id, row(id), 0, None, None).await.unwrap();
    }
    s.vdel(NAME, 0, 0).await.unwrap();
    release_gate_at(RecodeBuild, &key(dir.path(), 1));
    op.await.unwrap().unwrap();
    scores_in(&s, Space::Dot, "after").await;
    let info = s.vindex_info_scoped(NAME).await.unwrap().unwrap();
    assert_eq!(info.count, ROWS + 19);
    s.shutdown().await.unwrap();
}

/// The index is as it was, and its heavy work is free to run again.
async fn untouched(s: &ShardSet, root: &Path, when: &str) {
    all_are(s, root, cosine(), when).await;
    scores_in(s, Space::Cosine, when).await;
    s.vset(NAME, 1, row(1), 0, None, None).await.unwrap();
    tokio::time::timeout(Duration::from_secs(60), s.vindex_consolidate(NAME))
        .await
        .unwrap_or_else(|_| panic!("{when}: the codes were never let go"))
        .unwrap();
    assert!(!dirty(s).await, "{when}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_caller_gone_while_the_codes_are_built_leaves_nothing() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let op = building(&s, dir.path(), 1).await;
    op.abort();
    assert!(op.await.unwrap_err().is_cancelled());
    release_gate_at(RecodeBuild, &key(dir.path(), 1));
    untouched(&s, dir.path(), "the caller went away").await;
    s.shutdown().await.unwrap();
}

/// Each shard in turn cannot record the contract it already has codes for.
#[tokio::test]
async fn codes_one_shard_refuses_to_record_are_taken_back_everywhere() {
    for refusing in 0..3 {
        let dir = TempDir::new().unwrap();
        let s = filled(dir.path(), 3).await;
        refuse_next(dir.path(), refusing, 1);
        let when = format!("shard {refusing} refused");
        let change = to(Space::Dot, TQ4);
        assert!(s.vindex_alter_scoped(NAME, change).await.is_err(), "{when}");
        untouched(&s, dir.path(), &when).await;
        s.shutdown().await.unwrap();
    }
}

/// The caller left between one shard's change and the other's. Whoever puts
/// the old contract back has no codes for it, and the shard builds them.
#[tokio::test(flavor = "multi_thread")]
async fn codes_half_given_when_the_caller_went_away_are_undone() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let key = key(dir.path(), 1);
    arm_gate_at(VindexAlterHeld, &key);
    let op = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to(Space::Dot, TQ4)).await }
    });
    wait_reached(VindexAlterHeld, &key).await;
    until_shard_0(&s, contract_of(Space::Dot, TQ4)).await;
    op.abort();
    assert!(op.await.unwrap_err().is_cancelled());
    release_gate_at(VindexAlterHeld, &key);
    scores_in(&s, Space::Cosine, "the search that undoes it").await;
    untouched(&s, dir.path(), "the caller went away").await;
    s.shutdown().await.unwrap();
}

/// An alter waits behind one that changes some shards and is then abandoned.
/// Undoing the first may take the heavy permits the second needs, so the
/// second does it before it takes any.
#[tokio::test(flavor = "multi_thread")]
async fn an_alter_behind_an_abandoned_one_finishes() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let key = key(dir.path(), 1);
    let first = building(&s, dir.path(), 1).await;
    let root = dir.path().display().to_string();
    arm_gate_at(AlterBeforeTurn, &root);
    let second = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to(Space::L2, TQ2)).await }
    });
    wait_reached(AlterBeforeTurn, &root).await;
    release_gate_at(AlterBeforeTurn, &root);
    arm_gate_at(VindexAlterHeld, &key);
    release_gate_at(RecodeBuild, &key);
    wait_reached(VindexAlterHeld, &key).await;
    until_shard_0(&s, contract_of(Space::Dot, TQ2)).await;
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    release_gate_at(VindexAlterHeld, &key);
    tokio::time::timeout(Duration::from_secs(30), second)
        .await
        .expect("the second alter waits for a permit it holds")
        .unwrap()
        .unwrap();
    all_are(&s, dir.path(), contract_of(Space::L2, TQ2), "after").await;
    scores_in(&s, Space::L2, "after").await;
    s.shutdown().await.unwrap();
}

/// An alter that needs no codes is abandoned halfway while another builds
/// some. Undoing it takes no heavy permit, so the one that holds them can.
#[tokio::test(flavor = "multi_thread")]
async fn an_alter_undoes_one_abandoned_while_its_codes_are_built() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let key = key(dir.path(), 1);
    let builds = building(&s, dir.path(), 1).await;
    arm_gate_at(VindexAlterHeld, &key);
    let quick = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_alter_scoped(NAME, to_dot()).await }
    });
    wait_reached(VindexAlterHeld, &key).await;
    until_shard_0(&s, mixed()).await;
    quick.abort();
    assert!(quick.await.unwrap_err().is_cancelled());
    release_gate_at(VindexAlterHeld, &key);
    release_gate_at(RecodeBuild, &key);
    tokio::time::timeout(Duration::from_secs(30), builds)
        .await
        .expect("the undo waits for a permit its caller holds")
        .unwrap()
        .unwrap();
    all_are(&s, dir.path(), contract_of(Space::Dot, TQ2), "after").await;
    s.shutdown().await.unwrap();
}

/// More consolidates than a shard has places wait for the permit an alter
/// holds. The shards still take the request that lets the alter finish, and
/// a consolidate of another index does not wait at all.
#[tokio::test(flavor = "multi_thread")]
async fn consolidates_waiting_for_an_alter_hold_up_nothing_else() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    s.vindex_create_scoped_with_contract("other", DIM as u32, cosine())
        .await
        .unwrap();
    let alter = building(&s, dir.path(), 1).await;
    let mut callers = tokio::task::JoinSet::new();
    for _ in 0..=super::MAX_INFLIGHT_PER_SHARD {
        let s = s.clone();
        callers.spawn(async move { s.vindex_consolidate(NAME).await });
    }
    // Time for them to reach the shards. Too short only lets a broken build
    // pass.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let limit = Duration::from_secs(30);
    let other = tokio::time::timeout(limit, s.vindex_consolidate("other")).await;
    release_gate_at(RecodeBuild, &key(dir.path(), 1));
    other
        .expect("a consolidate waited for another index's alter")
        .unwrap();
    tokio::time::timeout(limit, alter)
        .await
        .expect("the consolidates took every place on a shard")
        .unwrap()
        .unwrap();
    callers.shutdown().await;
    tokio::time::timeout(limit, s.vindex_consolidate(NAME))
        .await
        .expect("the turn of a caller that left never came back")
        .unwrap();
    s.shutdown().await.unwrap();
}

/// A caller that leaves does not free its turn while a shard still works on
/// its consolidate.
#[tokio::test(flavor = "multi_thread")]
async fn a_consolidate_keeps_its_turn_when_its_caller_leaves() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let key = key(dir.path(), 1);
    arm_gate_at(ConsolidateHeld, &key);
    let caller = tokio::spawn({
        let s = s.clone();
        async move { s.vindex_consolidate(NAME).await }
    });
    wait_reached(ConsolidateHeld, &key).await;
    caller.abort();
    assert!(caller.await.unwrap_err().is_cancelled());
    assert!(
        s.consolidate_turn(NAME).try_acquire().is_err(),
        "the turn was free while a shard works"
    );
    release_gate_at(ConsolidateHeld, &key);
    tokio::time::timeout(Duration::from_secs(30), s.vindex_consolidate(NAME))
        .await
        .expect("the turn never came back")
        .unwrap();
    s.shutdown().await.unwrap();
}

/// The codes were built for an index that is no longer the one there.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_changed_while_its_codes_are_built_is_left_alone() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let op = building(&s, dir.path(), 1).await;
    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    release_gate_at(RecodeBuild, &key(dir.path(), 1));
    let err = op.await.unwrap().unwrap_err();
    assert!(matches!(err, ShardError::InvalidRequest(_)), "{err}");
    all_are(&s, dir.path(), mixed(), "altered meanwhile").await;
    s.shutdown().await.unwrap();

    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let op = building(&s, dir.path(), 1).await;
    s.vindex_drop(NAME, 0).await.unwrap();
    s.vindex_create_scoped_with_contract(NAME, DIM as u32, cosine())
        .await
        .unwrap();
    release_gate_at(RecodeBuild, &key(dir.path(), 1));
    assert!(op.await.unwrap().is_err());
    for id in 0..ROWS {
        s.vset(NAME, id, row(id), 0, None, None).await.unwrap();
    }
    untouched(&s, dir.path(), "dropped and created meanwhile").await;
    s.shutdown().await.unwrap();
}

/// Nothing written since, yet the ladder owes the fold that builds the edges.
#[tokio::test]
async fn maintenance_folds_an_index_whose_edges_are_outdated() {
    use skeg_vector::{DiskVamanaIndex, Placement};
    let dir = TempDir::new().unwrap();
    let place = Placement::default();
    let mut idx =
        DiskVamanaIndex::create_empty_with_contract(dir.path(), DIM, &cosine(), place).unwrap();
    for id in 0..ROWS {
        idx.insert(id, &row(id)).unwrap();
    }
    idx.consolidate().unwrap().expect_clean();
    let plan = |idx: DiskVamanaIndex| {
        let backend = super::VectorBackend::Disk(Box::new(idx));
        let state = super::maintenance::LsmState::of(&backend, 0, false);
        super::maintenance::ladder_plan(&state, 4096)
    };
    drop(idx);
    let open = |c| DiskVamanaIndex::open_with_contract(dir.path(), &c, place, false).unwrap();
    assert!(plan(open(cosine())).is_empty());
    assert!(plan(open(contract_of(Space::Cosine, TQ4))).is_empty());
    assert_eq!(
        plan(open(contract_of(Space::Dot, TQ2))),
        [super::maintenance::Rung::Consolidate]
    );
}

/// The semantic router picks shards by angle, and a longer row at a wider
/// angle can have the higher inner product: once the index scores by it, a
/// search asks every shard whatever probe it was given.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dot_index_is_searched_on_every_shard_whatever_the_probe() {
    let dir = TempDir::new().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    s.vindex_create_scoped_with_contract(NAME, DIM as u32, cosine())
        .await
        .unwrap();
    // Even rows short and along the query, odd ones long and away from it.
    let row = |id: u64| {
        let mut v = vec![0.01 * (id % 7) as f32; DIM];
        if id.is_multiple_of(2) {
            v[0] = 1.0;
        } else {
            v[0] = 6.0;
            v[1] = 20.0;
        }
        v
    };
    for id in 0..ROWS {
        s.vset(NAME, id, row(id), 0, None, None).await.unwrap();
    }
    s.reshard(NAME, 0.25, 10, 0).await.unwrap();
    s.vindex_consolidate(NAME).await.unwrap();
    let mut query = vec![0.0; DIM];
    query[0] = 1.0;
    let search =
        |probe| s.vsearch_explained(NAME, query.clone(), 5, 0, 0, false, None, probe, true);

    let (_, cosine) = search(1).await.unwrap();
    assert_eq!(cosine.shards.len(), 1, "a cosine index follows its router");

    s.vindex_alter_scoped(NAME, to_dot()).await.unwrap();
    let (found, dot) = search(1).await.unwrap();
    assert_eq!(dot.shards.len(), 2);
    assert_eq!(found.hits.len(), 5);
    assert!(found.hits.iter().all(|h| !h.0.is_multiple_of(2)));
}
