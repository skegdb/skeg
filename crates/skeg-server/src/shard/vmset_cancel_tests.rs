// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A VMSET dropped while one of its items is waiting: its other items may be
//! done or not (VMSET is not atomic across items), but every item, after
//! the drain and again after a reopen, answers one version across `vget`,
//! a vector search and a filtered search, its vector and its payload
//! together; and the tenant's disk charge is what its logs hold, old copies
//! included.
use super::*;
use crate::failpoint::{PlacementFailpoint, arm_gate_at, release_gate_at, wait_reached};
use crate::payload::{Filter, Value};

const DIM: usize = 16;
const TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };
const N: u64 = 200;
const LIMIT: Option<u64> = Some(1000);
const WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Two orthogonal clusters with a per-id fingerprint: a routed index puts
/// them on different shards, and each row is its own nearest neighbour.
fn cluster_vec(id: u64, cluster: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[cluster] = 1.0;
    let mut s = (id << 1) | 1;
    for slot in v.iter_mut().skip(2) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *slot = if s % 2 == 0 { 0.5 } else { -0.5 };
    }
    v
}

fn vec_for(id: u64) -> Vec<f32> {
    cluster_vec(id, (id % 2) as usize)
}

fn other_cluster(id: u64) -> Vec<f32> {
    cluster_vec(id, ((id + 1) % 2) as usize)
}

fn tag(id: u64, version: &str) -> String {
    format!("{version}{id}")
}

fn payload(id: u64, version: &str) -> Bytes {
    Bytes::from(format!("tag={}", tag(id, version)))
}

/// An armed gate, released however the test ends.
struct Gate(PlacementFailpoint, String);

impl Gate {
    fn arm(fp: PlacementFailpoint, key: String) -> Self {
        arm_gate_at(fp, &key);
        Self(fp, key)
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        release_gate_at(self.0, &self.1);
    }
}

fn open(dir: &std::path::Path) -> ShardSet {
    ShardSet::open_mode_with_workers(dir, 2, false, TIER, 1).unwrap()
}

/// `name` with N rows, each `tag=o<id>`; routed when `routed`.
async fn seeded(dir: &std::path::Path, name: &str, routed: bool) -> ShardSet {
    let shards = open(dir);
    shards.vindex_create(name, DIM as u32, 4, 1).await.unwrap();
    for id in 0..N {
        shards
            .vset(name, id, vec_for(id), 0, LIMIT, Some(payload(id, "o")))
            .await
            .unwrap();
    }
    if routed {
        shards.reshard(name, 0.25, 10, 0).await.expect("reshard");
    }
    shards
}

async fn search(
    shards: &ShardSet,
    name: &str,
    query: &[f32],
    filter: Option<Filter>,
) -> Vec<(u64, f32, Option<Bytes>)> {
    let answer = shards
        .vsearch(name, query.to_vec(), 10, 0, 0, true, filter)
        .await
        .unwrap();
    answer
        .iter()
        .map(|(id, score, p)| (*id, *score, p.clone()))
        .collect()
}

/// `id` answers one version - `(vector, payload version)`, the old or the
/// new - across `vget`, a search for its own vector (and the payload that
/// search returns), a search for the other version's vector, and a filtered
/// search on either payload.
async fn one_version(shards: &ShardSet, name: &str, id: u64, old: &[f32], new: &[f32], when: &str) {
    let got = shards
        .vget(name, id)
        .await
        .unwrap()
        .unwrap_or_else(|| panic!("{when}: {id} is gone"));
    let (mine, theirs, v, w) = if got == new {
        (new, old, "n", "o")
    } else {
        (old, new, "o", "n")
    };
    assert_eq!(got, mine, "{when}: vget of {id} answered neither version");
    let own = search(shards, name, mine, None).await;
    let hit = own.iter().find(|h| h.0 == id);
    assert_eq!(
        hit.map(|h| h.2.clone()),
        Some(Some(payload(id, v))),
        "an item answered from two versions: {when}, {id}'s search for its own vector: {own:?}"
    );
    if let Some(h) = search(shards, name, theirs, None)
        .await
        .into_iter()
        .find(|h| h.0 == id)
    {
        assert!(
            h.1 < 0.9,
            "an item answered from two versions: {when}, {id} matched the other vector exactly: {h:?}"
        );
    }
    let by = |version: &str| Some(Filter::Eq("tag".into(), Value::Keyword(tag(id, version))));
    let found = search(shards, name, mine, by(v)).await;
    assert!(
        found.iter().any(|h| h.0 == id),
        "an item answered from two versions: {when}, {id} not found by its own payload: {found:?}"
    );
    let other = search(shards, name, mine, by(w)).await;
    assert!(
        !other.iter().any(|h| h.0 == id),
        "an item answered from two versions: {when}, {id} found by the other payload: {other:?}"
    );
}

/// Until `vget` of `id` answers `want`.
async fn reads(shards: &ShardSet, name: &str, id: u64, want: &[f32], what: &str) {
    tokio::time::timeout(WAIT, async {
        while shards.vget(name, id).await.unwrap().as_deref() != Some(want) {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{what}"));
}

/// `write`, waiting at `fp` for `parked` once the rows `done` answer their
/// new vectors, and dropped there. Routed, the admitted write keeps its
/// row's stripe while the gate holds it; released, it completes - `vget`
/// answers `new` - and the stripe comes free. Returns the tenant's disk
/// charge while the write was waiting.
#[allow(clippy::too_many_arguments)]
async fn dropped_at<F: std::future::Future>(
    shards: &ShardSet,
    name: &str,
    fp: PlacementFailpoint,
    parked: u64,
    new: &[f32],
    done: &[(u64, Vec<f32>)],
    write: F,
    routed: bool,
) -> u64 {
    let key = format!("{name}#{parked}");
    let gate = Gate::arm(fp, key.clone());
    let mut write = Box::pin(write);
    tokio::select! {
        _ = &mut write => panic!("fixture: the write ended before its gate"),
        () = async {
            tokio::time::timeout(WAIT, wait_reached(fp, &key)).await.expect("fixture: the gate was not reached");
            for (id, v) in done {
                reads(shards, name, *id, v, "fixture: an item beside the waiting one did not finish").await;
            }
        } => {}
    }
    drop(write);
    let at_gate = shards.tenant_disk_bytes(0);
    if routed {
        // Time for an abort to land, if the drop aborts anything.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            shards.owner_stripe(name, parked).try_lock().is_err(),
            "the dropped write gave up its row before completing"
        );
    }
    drop(gate);
    reads(
        shards,
        name,
        parked,
        new,
        "the dropped write was not completed",
    )
    .await;
    if routed {
        let _ = tokio::time::timeout(WAIT, shards.owner_stripe(name, parked).lock())
            .await
            .expect("the completed write kept its row");
    }
    at_gate
}

/// What the tenant is charged and holds, after every shard has answered.
async fn held(shards: &ShardSet, name: &str) -> (u64, u64, u64) {
    let blobs = shards.payload_blobs_held(0, name).await.unwrap();
    (
        shards.tenant_vector_count(0),
        shards.tenant_disk_bytes(0),
        blobs,
    )
}

/// The quota after the drain against the one rebuilt from the logs at the
/// reopen: the rows the tenant owns, and every record it holds.
fn same_charge(drained: (u64, u64, u64), reopened: (u64, u64, u64)) {
    assert_eq!(
        drained.0, N,
        "the tenant's row count is not the rows it owns: {drained:?}"
    );
    assert_eq!(
        reopened.0, N,
        "the tenant's row count after the reopen: {reopened:?}"
    );
    assert_eq!(
        (drained.1, drained.2),
        (reopened.1, reopened.2),
        "the tenant's disk charge is not what its logs hold: drained {drained:?}, rebuilt {reopened:?}"
    );
}

/// A routed index, row 7 about to move to the other shard: the moved vector.
async fn routed_victim(dir: &std::path::Path, name: &str) -> (ShardSet, Vec<f32>) {
    let shards = seeded(dir, name, true).await;
    let moved = other_cluster(VICTIM);
    let new_owner = shards.router(name).expect("fixture: routed").assign(&moved);
    let old_owner = {
        let g = shards.placement_shared(name).await.unwrap();
        shards
            .owner_entry_at(&g, name, VICTIM)
            .expect("fixture: the row is mapped")
            .0
    };
    assert_ne!(
        usize::from(old_owner),
        new_owner,
        "fixture: the overwrite stays on its shard"
    );
    (shards, moved)
}

const VICTIM: u64 = 7;
const BESIDE: u64 = 10;

/// Row 10's new vector, in its own cluster: an overwrite in place.
fn in_place() -> Vec<f32> {
    cluster_vec(BESIDE + 1000, (BESIDE % 2) as usize)
}

/// Both rows answer one version, the new one, drained and reopened, and the
/// charge is what the logs hold.
async fn settled(dir: &std::path::Path, shards: ShardSet, name: &str, moved: &[f32], beside: bool) {
    let drained = held(&shards, name).await;
    one_version(&shards, name, VICTIM, &vec_for(VICTIM), moved, "drained").await;
    if beside {
        one_version(
            &shards,
            name,
            BESIDE,
            &vec_for(BESIDE),
            &in_place(),
            "drained",
        )
        .await;
    }
    drop(shards);
    let shards = open(dir);
    one_version(&shards, name, VICTIM, &vec_for(VICTIM), moved, "reopened").await;
    if beside {
        one_version(
            &shards,
            name,
            BESIDE,
            &vec_for(BESIDE),
            &in_place(),
            "reopened",
        )
        .await;
    }
    same_charge(drained, held(&shards, name).await);
}

/// A routed VMSET dropped after the new owner wrote row 7 and before the
/// owner map names it; its other item, an overwrite in place, done.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routed_vmset_dropped_after_done_completes_its_write() {
    const NAME: &str = "va";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    let before = shards.tenant_disk_bytes(0);
    let items = vec![
        (VICTIM, moved.clone(), Some(payload(VICTIM, "n"))),
        (BESIDE, in_place(), Some(payload(BESIDE, "n"))),
    ];
    let write = shards.vmset(NAME, items, 0, LIMIT);
    let at_gate = dropped_at(
        &shards,
        NAME,
        PlacementFailpoint::RoutedVsetBeforePublish,
        VICTIM,
        &moved,
        &[(BESIDE, in_place())],
        write,
        true,
    )
    .await;
    assert!(
        at_gate > before,
        "the old copy was not charged beside the new one: {before} -> {at_gate}"
    );
    settled(dir.path(), shards, NAME, &moved, true).await;
}

/// The same, dropped while the new owner holds the request and has not
/// written it: accepted, not done.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routed_vmset_dropped_before_done_completes_its_write() {
    const NAME: &str = "vb";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    let items = vec![
        (VICTIM, moved.clone(), Some(payload(VICTIM, "n"))),
        (BESIDE, in_place(), Some(payload(BESIDE, "n"))),
    ];
    let write = shards.vmset(NAME, items, 0, LIMIT);
    dropped_at(
        &shards,
        NAME,
        PlacementFailpoint::VsetHeld,
        VICTIM,
        &moved,
        &[(BESIDE, in_place())],
        write,
        true,
    )
    .await;
    settled(dir.path(), shards, NAME, &moved, true).await;
}

/// A single routed VSET dropped after `Done`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routed_vset_dropped_after_done_completes_its_write() {
    const NAME: &str = "vs";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    let before = shards.tenant_disk_bytes(0);
    let write = shards.vset(
        NAME,
        VICTIM,
        moved.clone(),
        0,
        LIMIT,
        Some(payload(VICTIM, "n")),
    );
    let at_gate = dropped_at(
        &shards,
        NAME,
        PlacementFailpoint::RoutedVsetBeforePublish,
        VICTIM,
        &moved,
        &[],
        write,
        true,
    )
    .await;
    assert!(
        at_gate > before,
        "the old copy was not charged beside the new one: {before} -> {at_gate}"
    );
    settled(dir.path(), shards, NAME, &moved, false).await;
}

/// A shutdown started while a routed write is waiting returns only after the
/// write completed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shutdown_waits_for_a_routed_write_to_complete() {
    const NAME: &str = "vd";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    let before = held(&shards, NAME).await;
    let credit_before = shards.inner.memory.reserved_bytes();
    let fp = PlacementFailpoint::RoutedVsetBeforePublish;
    let key = format!("{NAME}#{VICTIM}");
    let gate = Gate::arm(fp, key.clone());
    let writer = shards.clone();
    let wrote = tokio::spawn({
        let moved = moved.clone();
        async move {
            writer
                .vset(NAME, VICTIM, moved, 0, LIMIT, Some(payload(VICTIM, "n")))
                .await
        }
    });
    tokio::time::timeout(WAIT, wait_reached(fp, &key))
        .await
        .expect("fixture: the gate was not reached");
    let stopper = shards.clone();
    let mut stopped = tokio::spawn(async move { stopper.shutdown().await });
    let early = tokio::time::timeout(std::time::Duration::from_millis(300), &mut stopped).await;
    assert!(
        early.is_err(),
        "shutdown returned while a routed write was running"
    );
    let parked = shards.inner.memory.reserved_bytes();
    assert!(
        parked >= credit_before + admission_bytes(&shards, NAME),
        "a routed write lost its credit when the shutdown started: {credit_before} -> {parked}"
    );
    drop(gate);
    wrote.await.unwrap().expect("the waiting write");
    stopped.await.unwrap().expect("the shutdown");
    drop(shards);
    let shards = open(dir.path());
    one_version(&shards, NAME, VICTIM, &vec_for(VICTIM), &moved, "reopened").await;
    // The old copy's removal ran through the shutdown: one blob a row, and
    // the charge of the rows the tenant holds, as before the overwrite.
    let reopened = held(&shards, NAME).await;
    assert_eq!(
        reopened, before,
        "the shutdown lost the old copy's cleanup: before {before:?}, reopened {reopened:?}"
    );
}

/// What an admitted routed write on `name` holds for its own buffers: every
/// shard's sender and the index's name.
fn admission_bytes(shards: &ShardSet, name: &str) -> u64 {
    routed_write_bytes(shards.n_shards(), name) as u64
}

/// The guard: an unrouted index, the item waiting in its shard worker before
/// it writes. The worker finishes the request the caller dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unrouted_vmset_dropped_in_its_worker_answers_one_version_per_item() {
    const NAME: &str = "vu";
    let dir = tempfile::TempDir::new().unwrap();
    let shards = seeded(dir.path(), NAME, false).await;
    let moved = other_cluster(VICTIM);
    let items = vec![
        (VICTIM, moved.clone(), Some(payload(VICTIM, "n"))),
        (BESIDE, other_cluster(BESIDE), Some(payload(BESIDE, "n"))),
    ];
    let write = shards.vmset(NAME, items, 0, LIMIT);
    // The drain is the worker's end, its superseded blob reclaimed: `vget`
    // answering the new copy only says the row was published.
    let done = format!("{NAME}#{VICTIM}");
    let finished = Gate::arm(PlacementFailpoint::VsetDone, done.clone());
    dropped_at(
        &shards,
        NAME,
        PlacementFailpoint::VsetHeld,
        VICTIM,
        &moved,
        &[(BESIDE, other_cluster(BESIDE))],
        write,
        false,
    )
    .await;
    tokio::time::timeout(WAIT, wait_reached(PlacementFailpoint::VsetDone, &done))
        .await
        .expect("the dropped write's worker did not finish");
    drop(finished);
    let drained = held(&shards, NAME).await;
    one_version(&shards, NAME, VICTIM, &vec_for(VICTIM), &moved, "drained").await;
    one_version(
        &shards,
        NAME,
        BESIDE,
        &vec_for(BESIDE),
        &other_cluster(BESIDE),
        "drained",
    )
    .await;
    drop(shards);
    let shards = open(dir.path());
    one_version(&shards, NAME, VICTIM, &vec_for(VICTIM), &moved, "reopened").await;
    one_version(
        &shards,
        NAME,
        BESIDE,
        &vec_for(BESIDE),
        &other_cluster(BESIDE),
        "reopened",
    )
    .await;
    same_charge(drained, held(&shards, NAME).await);
}

/// A routed overwrite of row 7 whose old copy's removal is lost: the write
/// answers `Ok`, the old copy stays on its shard. Returns the moved vector
/// and the tenant's charge before the write.
async fn lost_cleanup(dir: &std::path::Path, name: &str) -> (ShardSet, Vec<f32>, (u64, u64, u64)) {
    let (shards, moved) = routed_victim(dir, name).await;
    let before = held(&shards, name).await;
    crate::failpoint::arm(crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete);
    shards
        .vset(
            name,
            VICTIM,
            moved.clone(),
            0,
            LIMIT,
            Some(payload(VICTIM, "n")),
        )
        .await
        .unwrap();
    crate::failpoint::disarm(crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete);
    assert!(
        crate::failpoint::fired(crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete),
        "fixture: the cleanup was not lost"
    );
    (shards, moved, before)
}

/// Runs `test` alone in a child, on a current-thread runtime: the write
/// failpoint is armed per thread, and a routed write runs on a task of its
/// own, which this runtime keeps on the thread that armed it.
fn in_a_child<F: std::future::Future<Output = ()>>(path: &str, test: impl FnOnce() -> F) {
    if crate::convert::alone_in_a_child(path) {
        return;
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(test());
}

/// The guard on the disk: a routed overwrite whose old copy's removal is
/// lost keeps both copies charged - the new one answering, the old one
/// still held - after the write and as the logs rebuild them at the reopen.
#[test]
fn a_routed_overwrite_whose_cleanup_is_lost_keeps_both_copies_charged() {
    in_a_child(
        "shard::vmset_cancel_tests::a_routed_overwrite_whose_cleanup_is_lost_keeps_both_copies_charged",
        || async {
            const NAME: &str = "vl";
            let dir = tempfile::TempDir::new().unwrap();
            let (shards, _, before) = lost_cleanup(dir.path(), NAME).await;
            let drained = held(&shards, NAME).await;
            assert_eq!(
                drained.2,
                N + 1,
                "the old copy's blob is not held: {drained:?}"
            );
            assert!(
                drained.1 > before.1,
                "the old copy was refunded before its removal: {before:?} -> {drained:?}"
            );
            drop(shards);
            let shards = open(dir.path());
            let reopened = held(&shards, NAME).await;
            assert_eq!(
                reopened.2,
                N + 1,
                "the old copy's blob is not held after the reopen: {reopened:?}"
            );
            same_charge(drained, reopened);
        },
    );
}

/// The copy a lost cleanup left answers no search, drained and reopened:
/// not for the replaced vector, and not when it is the only row the
/// filter on the replaced payload matches.
#[test]
fn a_copy_left_by_a_lost_cleanup_answers_no_search() {
    in_a_child(
        "shard::vmset_cancel_tests::a_copy_left_by_a_lost_cleanup_answers_no_search",
        || async {
            const NAME: &str = "vf";
            let dir = tempfile::TempDir::new().unwrap();
            let (shards, moved, _) = lost_cleanup(dir.path(), NAME).await;
            one_version(&shards, NAME, VICTIM, &vec_for(VICTIM), &moved, "drained").await;
            drop(shards);
            let shards = open(dir.path());
            one_version(&shards, NAME, VICTIM, &vec_for(VICTIM), &moved, "reopened").await;
        },
    );
}

/// A search for the replaced vector with `k = 1` answers the best row that
/// is not the left copy: the copy holds no slot of its shard's answer.
async fn one_slot(shards: &ShardSet, name: &str, when: &str) {
    let replaced = vec_for(VICTIM);
    let ask = |k| shards.vsearch(name, replaced.clone(), k, 0, 0, false, None);
    let wide: Vec<(u64, f32)> = ask(10).await.unwrap().iter().map(|h| (h.0, h.1)).collect();
    let want = wide
        .iter()
        .find(|h| h.0 != VICTIM)
        .unwrap_or_else(|| panic!("fixture: {when}, nothing beside {VICTIM}: {wide:?}"))
        .0;
    let one: Vec<u64> = ask(1).await.unwrap().iter().map(|h| h.0).collect();
    assert_eq!(
        one,
        vec![want],
        "a left copy took the slot of a valid row: {when}, k=1 answered {one:?}, k=10 {wide:?}"
    );
}

/// The same with `k = 1`, drained and reopened; reopened, searched before
/// any point op rebuilds the owner map.
#[test]
fn a_copy_left_by_a_lost_cleanup_takes_no_slot_of_a_one_hit_search() {
    in_a_child(
        "shard::vmset_cancel_tests::a_copy_left_by_a_lost_cleanup_takes_no_slot_of_a_one_hit_search",
        || async {
            const NAME: &str = "vk";
            let dir = tempfile::TempDir::new().unwrap();
            let (shards, _, _) = lost_cleanup(dir.path(), NAME).await;
            one_slot(&shards, NAME, "drained").await;
            drop(shards);
            let shards = open(dir.path());
            one_slot(&shards, NAME, "reopened").await;
        },
    );
}

/// Row 900, the replaced vector of 7 with one coordinate moved: closer to
/// it than any other row, in its cluster, so on the shard of 7's old copy.
const WINNER: u64 = 900;

fn winner() -> Vec<f32> {
    let mut v = vec_for(VICTIM);
    v[2] *= 0.8;
    v
}

/// What each shard's engine ran: `(shard, plan, rerank budget, candidates)`.
fn plans(explain: &SearchExplain) -> Vec<String> {
    explain
        .shards
        .iter()
        .map(|(s, st)| {
            format!(
                "{s}:{:?}",
                st.engine
                    .as_ref()
                    .map(|e| (e.plan, e.rerank_budget, e.candidates))
            )
        })
        .collect()
}

/// `k = 1` for the replaced vector answers the known winner, which the wide
/// search shows the walk reaches.
async fn known_winner(shards: &ShardSet, name: &str, when: &str) {
    let ask = |k| shards.vsearch_explain(name, vec_for(VICTIM), k, 0, 0, false, None);
    let (wide, wide_x) = ask(10).await.unwrap();
    let wide: Vec<(u64, f32)> = wide.iter().map(|h| (h.0, h.1)).collect();
    assert!(
        wide.iter().any(|h| h.0 == WINNER),
        "fixture: {when}, the walk does not reach the winner: {wide:?}, {:?}",
        plans(&wide_x)
    );
    let (one, one_x) = ask(1).await.unwrap();
    let one: Vec<u64> = one.iter().map(|h| h.0).collect();
    assert_eq!(
        one,
        vec![WINNER],
        "a left copy took the slot of a known winner: {when}, k=1 {one:?} {:?}, k=10 {wide:?} {:?}",
        plans(&one_x),
        plans(&wide_x)
    );
}

/// The `k = 1` case on a known winner: row 900, placed on the shard that
/// keeps 7's left copy, must answer a one-hit search for the replaced
/// vector, drained and reopened (reopened, before any point op).
#[test]
fn a_left_copy_takes_no_slot_of_a_known_winner() {
    in_a_child(
        "shard::vmset_cancel_tests::a_left_copy_takes_no_slot_of_a_known_winner",
        || async {
            const NAME: &str = "vw";
            let dir = tempfile::TempDir::new().unwrap();
            let (shards, moved) = routed_victim(dir.path(), NAME).await;
            shards
                .vset(NAME, WINNER, winner(), 0, LIMIT, Some(payload(WINNER, "w")))
                .await
                .unwrap();
            {
                let g = shards.placement_shared(NAME).await.unwrap();
                let left = shards.owner_entry_at(&g, NAME, VICTIM).unwrap().0;
                let at = shards.owner_entry_at(&g, NAME, WINNER).unwrap().0;
                assert_eq!(
                    at, left,
                    "fixture: the winner is not on the shard of the left copy"
                );
            }
            crate::failpoint::arm(crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete);
            shards
                .vset(NAME, VICTIM, moved, 0, LIMIT, Some(payload(VICTIM, "n")))
                .await
                .unwrap();
            crate::failpoint::disarm(crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete);
            assert!(
                crate::failpoint::fired(crate::failpoint::WriteFailpoint::OverwriteOldCopyDelete),
                "fixture: the cleanup was not lost"
            );
            known_winner(&shards, NAME, "drained").await;
            drop(shards);
            let shards = open(dir.path());
            known_winner(&shards, NAME, "reopened").await;
        },
    );
}

/// While a routed write of `id` is waiting before its publication, its new
/// copy answers no search: not for its vector, not by its payload. `vget`
/// answers `old` (`None` for a new row).
async fn unpublished(
    shards: &ShardSet,
    name: &str,
    id: u64,
    old: Option<&[f32]>,
    new: &[f32],
    when: &str,
) {
    assert_eq!(
        shards.vget(name, id).await.unwrap().as_deref(),
        old,
        "fixture: {when}, vget of {id}"
    );
    if let Some(h) = search(shards, name, new, None)
        .await
        .into_iter()
        .find(|h| h.0 == id)
    {
        assert!(
            h.1 < 0.9 && h.2 != Some(payload(id, "n")),
            "an unpublished copy answered a search: {when}, {h:?}"
        );
    }
    let by = search(
        shards,
        name,
        new,
        Some(Filter::Eq("tag".into(), Value::Keyword(tag(id, "n")))),
    )
    .await;
    assert!(
        !by.iter().any(|h| h.0 == id),
        "an unpublished copy answered a filter: {when}, {by:?}"
    );
}

/// `vset` of `id` waiting after its new owner wrote it, `check` run while
/// waiting, then released and awaited.
async fn parked<C: std::future::Future<Output = ()>>(
    shards: &ShardSet,
    name: &'static str,
    id: u64,
    vector: Vec<f32>,
    check: C,
) {
    let fp = PlacementFailpoint::RoutedVsetBeforePublish;
    let key = format!("{name}#{id}");
    let gate = Gate::arm(fp, key.clone());
    let writer = shards.clone();
    let wrote = tokio::spawn(async move {
        writer
            .vset(name, id, vector, 0, LIMIT, Some(payload(id, "n")))
            .await
    });
    tokio::time::timeout(WAIT, wait_reached(fp, &key))
        .await
        .expect("fixture: the gate was not reached");
    check.await;
    drop(gate);
    wrote.await.unwrap().expect("the waiting write");
}

/// A routed overwrite waiting before its publication: the new copy, at a
/// version above the map's, answers no search while the map names the old.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_parked_before_its_publication_answers_no_search() {
    const NAME: &str = "vp";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    let old = vec_for(VICTIM);
    parked(
        &shards,
        NAME,
        VICTIM,
        moved.clone(),
        unpublished(
            &shards,
            NAME,
            VICTIM,
            Some(&old),
            &moved,
            "waiting overwrite",
        ),
    )
    .await;
    reads(&shards, NAME, VICTIM, &moved, "the released write").await;
}

/// A routed insert waiting before its publication: a row the map does not
/// name answers no search.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_row_parked_before_its_publication_answers_no_search() {
    const NAME: &str = "vi";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, _) = routed_victim(dir.path(), NAME).await;
    // An id `vget` hashes away from the shard its vector routes to, so the
    // point read of the unmapped row cannot land on the waiting copy.
    let router = shards.router(NAME).unwrap();
    let new = (600..700)
        .find(|&id| shard_for(&u64::to_le_bytes(id), 2) != router.assign(&cluster_vec(id, 0)))
        .expect("fixture: no id hashes away from its owner");
    let v = cluster_vec(new, 0);
    parked(
        &shards,
        NAME,
        new,
        v.clone(),
        unpublished(&shards, NAME, new, None, &v, "waiting insert"),
    )
    .await;
    reads(&shards, NAME, new, &v, "the released insert").await;
}

/// After a reopen the rebuild names the left copy as the row's replica, at
/// the version it holds, below the entry's: it answers no search.
#[test]
fn an_older_replica_after_a_reopen_answers_no_search() {
    in_a_child(
        "shard::vmset_cancel_tests::an_older_replica_after_a_reopen_answers_no_search",
        || async {
            const NAME: &str = "vr";
            let dir = tempfile::TempDir::new().unwrap();
            let (shards, moved, _) = lost_cleanup(dir.path(), NAME).await;
            drop(shards);
            let shards = open(dir.path());
            {
                let g = shards.placement_shared(NAME).await.unwrap();
                let (primary, replica, _) = shards.owner_entry_at(&g, NAME, VICTIM).unwrap();
                assert_eq!(
                    usize::from(primary),
                    shards.router(NAME).unwrap().assign(&moved),
                    "fixture: the reopen named another primary"
                );
                assert_eq!(
                    replica,
                    Some(1 - primary),
                    "fixture: the reopen did not put the left copy in the replica slot"
                );
            }
            let old = vec_for(VICTIM);
            let by = search(
                &shards,
                NAME,
                &old,
                Some(Filter::Eq("tag".into(), Value::Keyword(tag(VICTIM, "o")))),
            )
            .await;
            assert!(
                !by.iter().any(|h| h.0 == VICTIM),
                "an older replica answered a search: reopened, filter: {by:?}"
            );
            if let Some(h) = search(&shards, NAME, &old, None)
                .await
                .into_iter()
                .find(|h| h.0 == VICTIM)
            {
                assert!(
                    h.1 < 0.9,
                    "an older replica answered a search: reopened, its vector: {h:?}"
                );
            }
        },
    );
}

/// Guard: a boundary replica - the same copy at the same version, on the
/// second shard - answers a search routed to that shard alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_admitted_replica_answers_a_search_routed_to_it() {
    const NAME: &str = "vo";
    let dir = tempfile::TempDir::new().unwrap();
    let shards = seeded(dir.path(), NAME, true).await;
    shards.overlap(NAME, 4.0, 0).await.expect("overlap");
    let (id, replica) = {
        let g = shards.placement_shared(NAME).await.unwrap();
        (0..N)
            .find_map(|id| {
                shards
                    .owner_entry_at(&g, NAME, id)
                    .and_then(|e| e.1.map(|r| (id, usize::from(r))))
            })
            .expect("fixture: no row has a replica")
    };
    let router = shards.router(NAME).unwrap();
    let centroid = router.centroids[replica * router.dim..(replica + 1) * router.dim].to_vec();
    let q = (1..=40)
        .map(|step| {
            vec_for(id)
                .iter()
                .zip(&centroid)
                .map(|(x, c)| x + 0.25 * step as f32 * c)
                .collect::<Vec<f32>>()
        })
        .find(|q| router.assign(q) == replica)
        .expect("fixture: no query routes to the replica's shard");
    let hits = shards
        .vsearch_with_probe(NAME, q, 10, 0, 0, true, None, 1)
        .await
        .unwrap();
    assert!(
        hits.iter()
            .any(|h| h.0 == id && h.2 == Some(payload(id, "o"))),
        "an admitted replica did not answer a search routed to its shard: {id} on {replica}, {:?}",
        hits.iter().map(|h| (h.0, h.1)).collect::<Vec<_>>()
    );
}

/// Row 7 answers its rewrite `back`, by `vget` and by its payload.
async fn rewrite_answers(shards: &ShardSet, name: &str, back: &[f32], when: &str) {
    assert_eq!(
        shards.vget(name, VICTIM).await.unwrap().as_deref(),
        Some(back),
        "{when}: vget of the rewrite"
    );
    let by = search(
        shards,
        name,
        back,
        Some(Filter::Eq(
            "tag".into(),
            Value::Keyword(format!("r{VICTIM}")),
        )),
    )
    .await;
    assert!(
        by.iter().any(|h| h.0 == VICTIM && h.1 > 0.99),
        "a newer rewrite on the left copy's shard is hidden: {when}, {by:?}"
    );
}

/// Guard: once 7's left copy is replaced by a newer rewrite on its own
/// shard, that copy answers, drained and reopened.
#[test]
fn a_newer_rewrite_on_the_left_copys_shard_answers() {
    in_a_child(
        "shard::vmset_cancel_tests::a_newer_rewrite_on_the_left_copys_shard_answers",
        || async {
            const NAME: &str = "vn";
            let dir = tempfile::TempDir::new().unwrap();
            let (shards, moved, _) = lost_cleanup(dir.path(), NAME).await;
            let back = cluster_vec(VICTIM + 2000, (VICTIM % 2) as usize);
            assert_ne!(
                shards.router(NAME).unwrap().assign(&back),
                shards.router(NAME).unwrap().assign(&moved),
                "fixture: the rewrite stays on the new owner"
            );
            shards
                .vset(
                    NAME,
                    VICTIM,
                    back.clone(),
                    0,
                    LIMIT,
                    Some(Bytes::from(format!("tag=r{VICTIM}"))),
                )
                .await
                .unwrap();
            rewrite_answers(&shards, NAME, &back, "drained").await;
            drop(shards);
            rewrite_answers(&open(dir.path()), NAME, &back, "reopened").await;
        },
    );
}

/// The authority rule, entry by entry: a copy answers iff the map names
/// the row, at the copy's version, on the copy's shard as primary or replica.
#[test]
fn the_authority_of_a_copy_is_its_entry_version_and_shard() {
    let e = Some((1u8, Some(2u8), 5u64));
    let cases = [
        ("absent", None, 1, 5, false),
        ("primary at the version", e, 1, 5, true),
        ("primary above the version", e, 1, 6, false),
        ("primary below the version", e, 1, 4, false),
        ("replica at the version", e, 2, 5, true),
        ("older replica", e, 2, 4, false),
        ("same version off the entry", e, 0, 5, false),
        (
            "same version, no replica slot",
            Some((1, None, 5)),
            2,
            5,
            false,
        ),
    ];
    let wrong: Vec<&str> = cases
        .iter()
        .filter(|c| super::vector::authoritative(c.1, c.2, c.3) != c.4)
        .map(|c| c.0)
        .collect();
    assert!(
        wrong.is_empty(),
        "the authority rule is wrong for: {wrong:?}"
    );
}

/// The merge keeps the copies the map, as the merge reads it, calls
/// authoritative - whatever the shards checked before - and a routed index
/// whose map is gone at the merge answers none.
#[test]
fn the_merge_keeps_only_copies_the_map_names_when_it_reads_it() {
    let map: OwnerMap = [(7, (1, Some(2), 5)), (8, (0, None, 3))]
        .into_iter()
        .collect();
    let hit = |id: u64, shard: usize, v: u64| (id, 0.5f32, None, shard, v);
    let all = vec![
        hit(7, 1, 5),
        hit(7, 2, 5),
        hit(7, 0, 5),
        hit(7, 1, 4),
        hit(8, 0, 4),
        hit(9, 0, 1),
        hit(8, 0, 3),
    ];
    let mut merged = all.clone();
    super::vector::authorise_merged(&mut merged, Some(&map), true);
    let kept: Vec<(u64, usize, u64)> = merged.iter().map(|h| (h.0, h.3, h.4)).collect();
    assert_eq!(
        kept,
        vec![(7, 1, 5), (7, 2, 5), (8, 0, 3)],
        "the merge kept a copy the map does not name"
    );
    let mut gone = all;
    super::vector::authorise_merged(&mut gone, None, true);
    assert!(
        gone.is_empty(),
        "a routed merge with no map kept {} copies",
        gone.len()
    );
}

/// A search waiting after its walk, an overwrite of the row it scored landing
/// meanwhile: the hit answers the version it was scored at, or not at all;
/// never the old score under the new version's payload.
async fn scored_then_overwritten(workers: usize, name: &'static str, route: &str) {
    use crate::failpoint::{
        SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
    };
    struct Parked(&'static str);
    impl Drop for Parked {
        fn drop(&mut self) {
            release_search_gate_at(SearchFailpoint::WalkReleasedTheIndex, self.0);
        }
    }
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open_mode_with_workers(dir.path(), 2, false, TIER, workers).unwrap();
    shards.vindex_create(name, DIM as u32, 4, 1).await.unwrap();
    for id in 0..N {
        shards
            .vset(name, id, vec_for(id), 0, LIMIT, Some(payload(id, "o")))
            .await
            .unwrap();
    }
    arm_search_gate_at(SearchFailpoint::WalkReleasedTheIndex, name);
    let gate = Parked(name);
    let searcher = shards.clone();
    let searching = tokio::spawn(async move {
        searcher
            .vsearch(name, vec_for(VICTIM), 1, 0, 0, true, None)
            .await
    });
    tokio::time::timeout(
        WAIT,
        wait_search_reached(SearchFailpoint::WalkReleasedTheIndex, name),
    )
    .await
    .expect("fixture: the walk did not reach the gate");
    tokio::time::timeout(
        WAIT,
        shards.vset(
            name,
            VICTIM,
            other_cluster(VICTIM),
            0,
            LIMIT,
            Some(payload(VICTIM, "n")),
        ),
    )
    .await
    .unwrap_or_else(|_| {
        panic!("{route}: the overwrite did not complete while the search was waiting")
    })
    .unwrap();
    drop(gate);
    let answer = tokio::time::timeout(WAIT, searching)
        .await
        .expect("the search")
        .unwrap()
        .unwrap();
    let hits: Vec<(u64, f32, Option<Bytes>)> = answer
        .iter()
        .map(|(id, s, p)| (*id, *s, p.clone()))
        .collect();
    if let Some(h) = hits.iter().find(|h| h.0 == VICTIM) {
        assert_eq!(
            h.2,
            Some(payload(VICTIM, "o")),
            "a hit was relabelled past its score: {route}, {h:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pooled_search_answers_the_version_it_scored() {
    scored_then_overwritten(1, "vsp", "pooled").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_inline_search_answers_the_version_it_scored() {
    scored_then_overwritten(0, "vsi", "inline").await;
}

/// A search on a routed index whose owner map is cold builds it within the
/// search's own deadline: the rebuild held at its publication, the search
/// answers the deadline's refusal instead of an answer without the map.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cold_owner_map_is_built_within_the_search_deadline() {
    const NAME: &str = "vc";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, _) = routed_victim(dir.path(), NAME).await;
    drop(shards);
    let shards = open(dir.path());
    shards.set_vsearch_deadline(std::time::Duration::from_millis(300));
    let _gate = Gate::arm(PlacementFailpoint::OwnerMapPublish, NAME.to_owned());
    let out = tokio::time::timeout(
        WAIT,
        shards.vsearch(NAME, vec_for(VICTIM), 10, 0, 0, false, None),
    )
    .await
    .expect("the search outlived its deadline");
    match out {
        Err(e) => assert!(
            e.to_string().contains("within"),
            "a cold-map search refused for another reason: {e}"
        ),
        Ok(a) => panic!(
            "a search answered without the owner map: {:?}",
            a.iter().map(|h| h.0).collect::<Vec<_>>()
        ),
    }
}

/// What a routed write is charged for its buffers covers what making them
/// allocates: a sender per shard and the index's name. The credit is taken
/// before they are made by the pool (`routed_pool`'s own test).
#[test]
fn a_routed_writes_charge_covers_its_buffers() {
    let (tx, _rx) = tokio::sync::mpsc::channel::<ShardMsg>(1);
    let senders = parking_lot::Mutex::new(vec![tx.clone(), tx.clone(), tx]);
    let name = "an index name long enough to need its own buffer ".repeat(4);
    let none = crate::memory::MemoryGovernor::unlimited_for_tests();
    let mut made = None;
    let bytes = crate::counting_allocator::excess_over(&none, || {
        made = Some(routed_write_buffers(&senders, 3, &name))
    });
    assert!(
        made.expect("ran").is_ok(),
        "fixture: the buffers were refused"
    );
    assert!(
        bytes as usize <= routed_write_bytes(3, &name),
        "a routed write's credit does not cover its buffers: {bytes} bytes made, {} charged",
        routed_write_bytes(3, &name)
    );
    assert!(
        matches!(
            routed_write_buffers(&senders, 2, &name),
            Err(ShardError::Unavailable)
        ),
        "buffers made for another shard count"
    );
}

/// A routed write whose caller went away keeps its whole credit while it
/// runs: its future, task, senders and the index's name.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropped_routed_write_keeps_its_credit() {
    const NAME: &str = "vm";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    let before = shards.inner.memory.reserved_bytes();
    let fp = PlacementFailpoint::RoutedVsetBeforePublish;
    let key = format!("{NAME}#{VICTIM}");
    let gate = Gate::arm(fp, key.clone());
    let mut write = Box::pin(shards.vset(
        NAME,
        VICTIM,
        moved.clone(),
        0,
        LIMIT,
        Some(payload(VICTIM, "n")),
    ));
    tokio::select! {
        _ = &mut write => panic!("fixture: the write ended before its gate"),
        r = tokio::time::timeout(WAIT, wait_reached(fp, &key)) => r.expect("fixture: the gate was not reached"),
    }
    drop(write);
    let parked = shards.inner.memory.reserved_bytes();
    assert!(
        parked >= before + admission_bytes(&shards, NAME),
        "a dropped routed write does not hold its credit: {before} -> {parked}, owed {}",
        admission_bytes(&shards, NAME)
    );
    drop(gate);
    reads(
        &shards,
        NAME,
        VICTIM,
        &moved,
        "the dropped write was not completed",
    )
    .await;
}

/// A routed write admitted before a shutdown reaches every shard through the
/// senders it kept, the owner map's cold build included.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_admitted_write_builds_a_cold_map_through_its_own_senders() {
    const NAME: &str = "vh";
    let dir = tempfile::TempDir::new().unwrap();
    let (shards, moved) = routed_victim(dir.path(), NAME).await;
    drop(shards);
    let shards = open(dir.path());
    let kept = shards.inner.senders.lock()[0].strong_count();
    // Held so the write's map build waits behind it, admitted.
    let placement = shards.placement_exclusive(NAME).await;
    let writer = shards.clone();
    let wrote = tokio::spawn({
        let moved = moved.clone();
        async move {
            writer
                .vset(NAME, VICTIM, moved, 0, LIMIT, Some(payload(VICTIM, "n")))
                .await
        }
    });
    tokio::time::timeout(WAIT, async {
        while shards.inner.senders.lock()[0].strong_count() == kept {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fixture: the write was not admitted");
    let stopper = shards.clone();
    let stopped = tokio::spawn(async move { stopper.shutdown().await });
    tokio::time::timeout(WAIT, async {
        while !shards.inner.senders.lock().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fixture: the shutdown did not start");
    drop(placement);
    let out = tokio::time::timeout(WAIT, wrote)
        .await
        .expect("the admitted write")
        .unwrap();
    assert!(
        out.is_ok(),
        "an admitted write lost its shards to the shutdown building the owner map: {out:?}"
    );
    stopped.await.unwrap().expect("the shutdown");
    drop(shards);
    let shards = open(dir.path());
    assert_eq!(
        shards.vget(NAME, VICTIM).await.unwrap().as_deref(),
        Some(&moved[..]),
        "the admitted write is not durable"
    );
}

/// One open of the routed store at `dir` on `memory`: `writes` routed writes
/// at once (rows 7, 9, 11, ...; `back` puts each back on its own cluster), a
/// shutdown, and the store dropped.
async fn routed_cycle(
    dir: &std::path::Path,
    name: &str,
    memory: &Arc<crate::memory::MemoryGovernor>,
    back: bool,
) -> Result<(), ShardError> {
    routed_writes(dir, name, memory, 1, back).await
}

async fn routed_writes(
    dir: &std::path::Path,
    name: &str,
    memory: &Arc<crate::memory::MemoryGovernor>,
    writes: u64,
    back: bool,
) -> Result<(), ShardError> {
    let shards =
        ShardSet::open_full_with_memory(dir, 2, false, TIER, 1, false, false, memory.clone())
            .unwrap();
    let items: Vec<(u64, Vec<f32>, Option<Bytes>)> = (0..writes)
        .map(|i| {
            let id = VICTIM + 2 * i;
            (
                id,
                if back { vec_for(id) } else { other_cluster(id) },
                Some(payload(id, "c")),
            )
        })
        .collect();
    let out = shards
        .vmset(name, items, 0, LIMIT)
        .await
        .into_iter()
        .collect::<Result<Vec<()>, _>>()
        .map(|_| ());
    shards.shutdown().await.expect("the shutdown");
    drop(shards);
    out
}

/// Reopening a routed store again and again on one governor - unused, used,
/// and with more writes at once - leaves the governor at the routed scope's
/// first charge once it is made, and does not hold the governor.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_opens_of_a_routed_store_hold_a_bounded_reservation() {
    const NAME: &str = "vy";
    let dir = tempfile::TempDir::new().unwrap();
    drop(routed_victim(dir.path(), NAME).await);
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let mut after = Vec::new();
    for (cycle, writes) in [0u64, 1, 0, 1, 4, 4].into_iter().enumerate() {
        routed_writes(dir.path(), NAME, &g, writes, cycle % 2 == 1)
            .await
            .expect("the routed writes");
        after.push(g.reserved_bytes());
    }
    assert_eq!(
        after[0], 0,
        "a store that wrote nothing routed charged a scope: {after:?}"
    );
    assert!(
        after[1..].iter().all(|&a| a == after[1]),
        "a routed store's reopen moved off the scope's first charge: {after:?}"
    );
    assert_eq!(
        Arc::strong_count(&g),
        1,
        "a closed routed store holds its governor: {after:?}"
    );
}

/// A runtime, its own: to own a routed scope, or to call from.
fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
}

/// Once the runtime that owns a governor's routed scope has ended, a routed
/// write on that governor, from a store opened on another runtime, answers
/// `Unavailable` and charges nothing: no new pool, no move.
#[test]
fn a_routed_write_after_its_scopes_runtime_ended_is_refused() {
    const NAME: &str = "vz";
    let dir = tempfile::TempDir::new().unwrap();
    runtime().block_on(async { drop(routed_victim(dir.path(), NAME).await) });
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let owner = runtime();
    open_routed_scope(&g, owner.handle().clone()).expect("the scope opens");
    owner
        .block_on(routed_cycle(dir.path(), NAME, &g, false))
        .expect("a write on the owner runtime");
    let charged = g.reserved_bytes();
    owner.shutdown_timeout(WAIT);
    let out = runtime()
        .block_on(async {
            tokio::time::timeout(WAIT, routed_cycle(dir.path(), NAME, &g, true)).await
        })
        .expect("a routed write after its scope's owner runtime ended waited past its bound");
    assert!(
        matches!(out, Err(ShardError::Unavailable)),
        "a routed write was served after its scope's owner runtime ended: {out:?}"
    );
    assert_eq!(
        g.reserved_bytes(),
        charged,
        "the scope charged again after its owner runtime ended"
    );
}

/// A routed write on a governor whose scope's owner runtime ended before its
/// first pool answers `Unavailable` and leaves charged only the sentinel's
/// cell.
#[test]
fn a_routed_write_whose_scopes_runtime_ended_before_its_pool_is_refused_uncharged() {
    const NAME: &str = "vy";
    let dir = tempfile::TempDir::new().unwrap();
    runtime().block_on(async { drop(routed_victim(dir.path(), NAME).await) });
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let owner = runtime();
    open_routed_scope(&g, owner.handle().clone()).expect("the scope opens");
    owner.shutdown_timeout(WAIT);
    let out = runtime()
        .block_on(async {
            tokio::time::timeout(WAIT, routed_cycle(dir.path(), NAME, &g, true)).await
        })
        .expect("a routed write after its scope's owner runtime ended waited past its bound");
    assert!(
        matches!(out, Err(ShardError::Unavailable)),
        "a routed write was served after its scope's owner runtime ended: {out:?}"
    );
    assert_eq!(
        g.reserved_bytes(),
        super::routed_pool::sentinel_cell::<super::vector::RoutedWrite>() as u64,
        "a refused scope kept more or less than its sentinel's cell"
    );
}

/// Guard: a routed write waiting when its scope's owner runtime ends gets an
/// outcome within the wait, whatever it is.
#[test]
fn a_parked_routed_write_gets_an_outcome_when_its_scopes_runtime_ends() {
    const NAME: &str = "vx";
    let dir = tempfile::TempDir::new().unwrap();
    runtime().block_on(async { drop(routed_victim(dir.path(), NAME).await) });
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let owner = runtime();
    open_routed_scope(&g, owner.handle().clone()).expect("the scope opens");
    runtime().block_on(async {
        let shards =
            ShardSet::open_full_with_memory(dir.path(), 2, false, TIER, 1, false, false, g.clone())
                .unwrap();
        let fp = PlacementFailpoint::RoutedVsetBeforePublish;
        let key = format!("{NAME}#{VICTIM}");
        let gate = Gate::arm(fp, key.clone());
        let writer = shards.clone();
        let wrote = tokio::spawn(async move {
            writer
                .vset(
                    NAME,
                    VICTIM,
                    other_cluster(VICTIM),
                    0,
                    LIMIT,
                    Some(payload(VICTIM, "n")),
                )
                .await
        });
        tokio::time::timeout(WAIT, wait_reached(fp, &key))
            .await
            .expect("fixture: the gate was not reached");
        tokio::task::spawn_blocking(move || owner.shutdown_timeout(WAIT))
            .await
            .unwrap();
        drop(gate);
        let out = tokio::time::timeout(WAIT, wrote)
            .await
            .expect("a waiting routed write got no outcome when its scope's runtime ended");
        let _ = out.unwrap();
        shards.shutdown().await.expect("the shutdown");
    });
}
