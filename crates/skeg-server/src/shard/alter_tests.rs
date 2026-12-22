// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An alter of an index's contract over the files it has: every shard serves
//! the new one or every shard serves the old one, wherever the alter stops.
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
use crate::failpoint::PlacementFailpoint::{ReopenBeforePublish, VindexAlterHeld, VindexDropHeld};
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

#[tokio::test]
async fn what_an_alter_cannot_do_changes_nothing() {
    let dir = TempDir::new().unwrap();
    let s = filled(dir.path(), 2).await;
    let registry = |shard| std::fs::read(shard_dir(dir.path(), shard).join(VINDEX_REGISTRY));
    let before = [registry(0).unwrap(), registry(1).unwrap()];
    let none = ContractChange::default();
    for (case, change) in [
        (
            "a dot graph",
            ContractChange {
                space: Some(Space::Dot),
                ..none
            },
        ),
        (
            "other codes",
            ContractChange {
                code: Some(QuantKind::TurboQuant { bits: 4 }),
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
    refuse_next(dir.path(), 1, 1);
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
                restore_contract(&shard_dir(&root, shard), NAME, &mixed()).unwrap();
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
            let space = if done == 0 { Space::Cosine } else { Space::Dot };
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
        restore_contract(&shard_dir(&root, shard), NAME, &mixed()).unwrap();
    }
    let s = ShardSet::open(&root, SHARDS).unwrap();
    all_are(&s, &root, mixed(), "acknowledged").await;
    s.shutdown().await.unwrap();
}
