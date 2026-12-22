// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::needless_range_loop)]

//! An unfinished catalogue operation is judged twice: by the preflight, which
//! skips the files of a name it expects the open to remove, and by the
//! writable open, which decides and removes. A finite table at two shards -
//! intent x where the name is listed x the state of its directory and registry
//! on shard-1 x a directory beyond the layout - drives the product and
//! observes each phase through test probes, against a reference written from
//! the contract, never from the product's functions.
//!
//! Each row runs on three independent copies of one fixture: the preflight
//! alone, a writable open, a read-only open. What is claimed, per row:
//! - where the writable open reached its decision, the preflight decided the
//!   same removal, and both equal the reference;
//! - a writable open refused before it decided leaves the persistent state -
//!   names, entry types, file contents - as it found it; a read-only open
//!   leaves it so whatever its outcome;
//! - on a fixture otherwise admissible (no directory beyond the layout), the
//!   preflight refuses exactly where the reference does, and a writable open
//!   the reference admits succeeds: a removed name is in no registry and has
//!   no directory, a kept name is still listed where it was, no intent is
//!   left;
//! - a read-only open refuses whenever a name not settled is still listed,
//!   and refuses over intents only then;
//! - a read-only open of an intent on a name no shard lists opens without
//!   resolving it: no registry certified, the state as found;
//! - a removed name whose directory on a shard is a file in its place is
//!   refused by the preflight, before the open decides anything.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use tempfile::TempDir;

use super::ShardSet;
use super::legacy_store_tests::{made, without_generations};
use super::registry::{VINDEX_REGISTRY, read_registry, write_registry};
use crate::catalog_intent::{self, Op};

const SHARDS: usize = 2;
const NAME: &str = "docs";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Dir {
    Healthy,
    Missing,
    File,
    Unversioned,
}

#[derive(Clone, Copy, Debug)]
struct Row {
    intent: Option<Op>,
    listed: [bool; 2],
    dir1: Dir,
    registry1: bool,
    extra: bool,
}

/// The contract's reference: (removed, blocked, preflight refuses).
fn reference(r: Row) -> (bool, bool, bool) {
    let listed = r.listed.iter().filter(|l| **l).count();
    let removed = match r.intent {
        Some(Op::Create) => true,
        Some(Op::Drop) => listed < SHARDS,
        Some(Op::Alter(_)) | None => false,
    };
    let blocked = removed && listed > 0;
    let orphan =
        !r.registry1 && r.dir1 != Dir::Missing && !matches!(r.intent, Some(Op::Create | Op::Drop));
    let judged = !removed && r.listed[1] && r.dir1 != Dir::Healthy;
    let in_place = removed && r.dir1 == Dir::File;
    (removed, blocked, orphan || judged || in_place)
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let kind = e.file_type().unwrap();
        assert!(!kind.is_symlink(), "fixture holds a link");
        if kind.is_dir() {
            copy_tree(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

/// Every entry of the tree by path: its type, and a file's length and digest.
/// Empty directories count. Times and permissions do not.
fn state(dir: &Path) -> BTreeMap<String, String> {
    use std::hash::Hasher;
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap();
            let (p, kind) = (e.path(), e.file_type().unwrap());
            let key = p.strip_prefix(dir).unwrap().display().to_string();
            let v = if kind.is_dir() {
                stack.push(p);
                "dir".to_owned()
            } else if kind.is_symlink() {
                format!("link {}", std::fs::read_link(&p).unwrap().display())
            } else {
                let bytes = std::fs::read(&p).unwrap();
                let mut h = std::collections::hash_map::DefaultHasher::new();
                h.write(&bytes);
                format!("file {} {:x}", bytes.len(), h.finish())
            };
            out.insert(key, v);
        }
    }
    out
}

fn shard(root: &Path, id: usize) -> PathBuf {
    root.join(format!("shard-{id}"))
}

fn lists(root: &Path, id: usize) -> bool {
    read_registry(&shard(root, id))
        .unwrap()
        .iter()
        .any(|e| e.name == NAME)
}

fn unlist(root: &Path, id: usize) {
    let sdir = shard(root, id);
    let entries = read_registry(&sdir).unwrap();
    let rows: Vec<crate::shard::registry::RegistryRecord<'_>> = entries
        .iter()
        .filter(|e| e.name != NAME)
        .map(|e| {
            (
                e.name.as_str(),
                e.dim,
                e.kind.unwrap_or(0),
                e.generation,
                e.contract.as_ref(),
            )
        })
        .collect();
    write_registry(&sdir, &rows).unwrap();
}

fn apply(root: &Path, r: Row) {
    for id in 0..SHARDS {
        if !r.listed[id] {
            unlist(root, id);
        }
    }
    let vdir = shard(root, 1).join(format!("vindex-{NAME}"));
    match r.dir1 {
        Dir::Healthy => {}
        Dir::Missing => std::fs::remove_dir_all(&vdir).unwrap(),
        Dir::File => {
            std::fs::remove_dir_all(&vdir).unwrap();
            std::fs::write(&vdir, b"not an index").unwrap();
        }
        Dir::Unversioned => std::fs::remove_file(vdir.join("delta.log")).unwrap(),
    }
    if !r.registry1 {
        std::fs::remove_file(shard(root, 1).join(VINDEX_REGISTRY)).unwrap();
    }
    if r.extra {
        std::fs::create_dir(shard(root, SHARDS)).unwrap();
    }
    if let Some(op) = r.intent {
        catalog_intent::record(root, op, NAME).unwrap();
    }
}

fn take<T>(probes: &parking_lot::Mutex<Vec<(PathBuf, T)>>, at: &Path) -> Option<T> {
    let mut probes = probes.lock();
    let i = probes.iter().position(|(p, _)| p == at)?;
    Some(probes.remove(i).1)
}

type Decision = (Vec<String>, Vec<String>);

fn decision(at: &Path) -> Option<Decision> {
    let mut probes = super::OPEN_DECISIONS.lock();
    let i = probes.iter().position(|(p, ..)| p == at)?;
    let (_, removed, blocked) = probes.remove(i);
    Some((removed, blocked))
}

/// Registry certifications recovery made under `root`.
fn certified(root: &Path) -> usize {
    super::recovery::CERTIFIED
        .lock()
        .iter()
        .filter(|(dir, ..)| dir.starts_with(root))
        .count()
}

fn names(yes: bool) -> Vec<String> {
    if yes {
        vec![NAME.to_owned()]
    } else {
        Vec::new()
    }
}

fn rows(intent: Option<Op>, listed: [bool; 2]) -> Vec<Row> {
    let mut out = Vec::new();
    {
        {
            for dir1 in [Dir::Healthy, Dir::Missing, Dir::File, Dir::Unversioned] {
                for registry1 in [true, false] {
                    if listed[1] && !registry1 {
                        continue;
                    }
                    for extra in [false, true] {
                        out.push(Row {
                            intent,
                            listed,
                            dir1,
                            registry1,
                            extra,
                        });
                    }
                }
            }
        }
    }
    out
}

macro_rules! table {
    ($($test:ident: $intent:expr, $listed:expr;)*) => {$(
        #[tokio::test]
        async fn $test() {
            table($intent, $listed).await;
        }
    )*};
}

table! {
    no_intent_listed_on_both: None, [true, true];
    no_intent_listed_on_shard_0: None, [true, false];
    no_intent_listed_on_shard_1: None, [false, true];
    no_intent_listed_nowhere: None, [false, false];
    create_listed_on_both: Some(Op::Create), [true, true];
    create_listed_on_shard_0: Some(Op::Create), [true, false];
    create_listed_on_shard_1: Some(Op::Create), [false, true];
    create_listed_nowhere: Some(Op::Create), [false, false];
    drop_listed_on_both: Some(Op::Drop), [true, true];
    drop_listed_on_shard_0: Some(Op::Drop), [true, false];
    drop_listed_on_shard_1: Some(Op::Drop), [false, true];
    drop_listed_nowhere: Some(Op::Drop), [false, false];
    alter_listed_on_both: Some(alter()), [true, true];
    alter_listed_on_shard_0: Some(alter()), [true, false];
    alter_listed_on_shard_1: Some(alter()), [false, true];
    alter_listed_nowhere: Some(alter()), [false, false];
}

/// An alter of the fixture's index: what it is undone to is judged where the
/// contracts are, not here.
fn alter() -> Op {
    Op::Alter(skeg_vector::contract::IndexContract::legacy_cosine(
        skeg_vector::QuantKind::Int8,
        100,
    ))
}

async fn table(intent: Option<Op>, listed: [bool; 2]) {
    let fixture = TempDir::new().unwrap();
    made(fixture.path(), SHARDS, NAME).await;
    let work = TempDir::new().unwrap();
    let mut failures = Vec::new();
    let mut seen = Vec::new();
    for (i, r) in rows(intent, listed).into_iter().enumerate() {
        let (removed, blocked, refuses) = reference(r);
        let unlisted_intent = removed && !r.listed.contains(&true);
        let copy = |tag: &str| {
            let root = work.path().join(format!("{i}-{tag}"));
            copy_tree(fixture.path(), &root);
            apply(&root, r);
            root
        };
        let mut fail = |what: String| failures.push(format!("{r:?}: {what}"));

        // The preflight alone.
        let a = copy("preflight");
        let pf = super::recovery::refuse_stores_needing_conversion(&a);
        let pf_removed = take(&super::recovery::PREFLIGHT_REMOVED, &a);
        if !r.extra && pf.is_err() != refuses {
            fail(format!(
                "preflight {:?}, the reference refuses: {refuses}",
                pf.as_ref().err()
            ));
        }

        // The writable open.
        let b = copy("writable");
        let before = state(&b);
        let opened = ShardSet::open(&b, SHARDS);
        let decided = decision(&b);
        let _ = take(&super::recovery::PREFLIGHT_REMOVED, &b);
        if let Some((in_flight, _)) = &decided {
            if pf_removed.as_ref() != Some(in_flight) {
                fail(format!(
                    "preflight decided {pf_removed:?}, the open {in_flight:?}"
                ));
            }
            if *in_flight != names(removed) {
                fail(format!(
                    "the open decided {in_flight:?}, the reference removed={removed}"
                ));
            }
        }
        let phase = match (&opened, &decided) {
            (Ok(s), _) => {
                s.shutdown().await.unwrap();
                for id in 0..SHARDS {
                    let dir = shard(&b, id).join(format!("vindex-{NAME}"));
                    let listed = std::fs::metadata(shard(&b, id).join(VINDEX_REGISTRY)).is_ok()
                        && lists(&b, id);
                    if removed && (listed || dir.exists()) {
                        fail(format!(
                            "shard {id} keeps the removed name (listed {listed})"
                        ));
                    }
                    if !removed && r.listed[id] && !listed {
                        fail(format!("shard {id} lost the kept name"));
                    }
                }
                if !catalog_intent::pending(&b).unwrap().is_empty() {
                    fail("an intent is left after the open".into());
                }
                "opened"
            }
            (Err(_), None) => {
                if state(&b) != before {
                    fail("refused before deciding, the persistent state changed".into());
                }
                if pf.is_ok() {
                    "refused-after-preflight"
                } else {
                    "refused-by-preflight"
                }
            }
            (Err(_), Some(_)) => "failed-after-deciding",
        };
        if !r.extra && !refuses && opened.is_err() {
            fail(format!(
                "the reference admits it, the open failed: {}",
                opened.as_ref().err().unwrap()
            ));
        }

        // The read-only open.
        let c = copy("read-only");
        let before = state(&c);
        let ro =
            ShardSet::open_mode_with_workers(&c, SHARDS, true, super::legacy_store_tests::TIER, 0);
        let ro_decided = decision(&c);
        let over_intents = match &ro {
            Ok(s) => {
                s.shutdown().await.unwrap();
                false
            }
            Err(e) => e.to_string().contains("unfinished catalogue operations"),
        };
        if blocked && ro.is_ok() {
            fail("a read-only open served a name not settled".into());
        }
        if over_intents != (blocked && ro_decided.is_some()) {
            fail(format!(
                "refused over intents {over_intents}, the reference blocks {blocked}"
            ));
        }
        if let Some((_, b)) = &ro_decided
            && *b != names(blocked)
        {
            fail(format!("blocked {b:?}, the reference {blocked}"));
        }
        if unlisted_intent && ro_decided.is_some() {
            if let Err(e) = &ro {
                fail(format!(
                    "a read-only open of an unlisted intent failed: {e}"
                ));
            }
            if certified(&c) > 0 {
                fail("a read-only open certified a registry".into());
            }
        }
        if state(&c) != before {
            fail("a read-only open changed the persistent state".into());
        }
        seen.push(format!(
            "{r:?} -> preflight {} removed {pf_removed:?}; writable {phase} {decided:?}; read-only {}",
            if pf.is_ok() { "ok" } else { "refused" },
            if ro.is_ok() { "ok" } else if over_intents { "refused-over-intents" } else { "refused" }
        ));
    }

    for line in &seen {
        eprintln!("{line}");
    }
    assert!(
        failures.is_empty(),
        "{} row(s) off the contract:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[tokio::test]
async fn guard_rows_are_refused_before_any_intent_is_weighed() {
    let fixture = TempDir::new().unwrap();
    made(fixture.path(), SHARDS, NAME).await;
    let work = TempDir::new().unwrap();
    let mut failures = Vec::new();
    // Guard rows: a legacy entry, a registry that does not parse. Refused by
    // the preflight before any intent is weighed, and by the writable open
    // before it decides, the state as found.
    for guard in ["legacy", "unparseable"] {
        let root = work.path().join(guard);
        copy_tree(fixture.path(), &root);
        match guard {
            "legacy" => without_generations(&root, SHARDS, NAME),
            _ => std::fs::write(shard(&root, 1).join(VINDEX_REGISTRY), b"\x00garbage").unwrap(),
        }
        catalog_intent::record(&root, Op::Drop, NAME).unwrap();
        let before = state(&root);
        if super::recovery::refuse_stores_needing_conversion(&root).is_ok() {
            failures.push(format!("{guard}: the preflight passed"));
        }
        let _ = take(&super::recovery::PREFLIGHT_REMOVED, &root);
        if ShardSet::open(&root, SHARDS).is_ok() {
            failures.push(format!("{guard}: the writable open succeeded"));
        }
        let _ = take(&super::recovery::PREFLIGHT_REMOVED, &root);
        if decision(&root).is_some() {
            failures.push(format!("{guard}: the writable open decided"));
        }
        if state(&root) != before {
            failures.push(format!("{guard}: the persistent state changed"));
        }
    }

    assert!(
        failures.is_empty(),
        "{} guard row(s) off the contract:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A read-only open resolves no catalogue operation. With an intent on a name
/// no shard lists any more - its directories still there - it opens without
/// acting on it: no registry certified, no directory removed, the intent
/// kept, the persistent state as found, for a writable open to resolve.
#[tokio::test]
async fn a_read_only_open_leaves_an_unlisted_intent_as_found() {
    for op in [Op::Create, Op::Drop] {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, NAME).await;
        for id in 0..SHARDS {
            unlist(d.path(), id);
        }
        catalog_intent::record(d.path(), op, NAME).unwrap();
        let before = state(d.path());
        let s = ShardSet::open_mode_with_workers(
            d.path(),
            SHARDS,
            true,
            super::legacy_store_tests::TIER,
            0,
        )
        .unwrap_or_else(|e| panic!("{op:?}: the read-only open failed: {e}"));
        s.shutdown().await.unwrap();
        assert_eq!(
            certified(d.path()),
            0,
            "{op:?}: the read-only open certified a registry"
        );
        for id in 0..SHARDS {
            assert!(
                shard(d.path(), id)
                    .join(format!("vindex-{NAME}"))
                    .join("delta.log")
                    .is_file(),
                "{op:?}: shard {id}: the read-only open removed the index's directory"
            );
        }
        assert_eq!(
            state(d.path()),
            before,
            "{op:?}: the read-only open changed the persistent state"
        );
        assert_eq!(
            catalog_intent::pending(d.path()).unwrap(),
            vec![(op, NAME.to_owned())],
            "{op:?}: the intent"
        );
    }
}

/// Recovery itself refuses to resolve anything for a read-only open, whatever
/// it is handed: given a name to remove, it fails before certifying the
/// registry or removing the index's directory.
#[tokio::test]
async fn read_only_recovery_refuses_names_to_resolve() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, NAME).await;
    unlist(d.path(), 0);
    let sdir = shard(d.path(), 0);
    let before = state(d.path());
    let got = super::recovery::recover_vindexes(
        0,
        &sdir,
        super::legacy_store_tests::TIER,
        false,
        false,
        true,
        &[NAME.to_owned()],
        &crate::memory::MemoryGovernor::unlimited_for_tests(),
        &mut None,
    );
    assert!(
        got.is_err(),
        "a read-only recovery resolved a name it was handed"
    );
    assert_eq!(
        certified(&sdir),
        0,
        "a read-only recovery certified the registry"
    );
    assert!(
        sdir.join(format!("vindex-{NAME}"))
            .join("delta.log")
            .is_file(),
        "a read-only recovery removed the directory"
    );
    assert_eq!(
        state(d.path()),
        before,
        "a read-only recovery changed the persistent state"
    );
}

/// An index the open is about to remove, whose directory on a shard is
/// something else - a file in its place - is refused before recovery: the
/// open decides nothing, and the file, the registries and the intent stay
/// as found. Whatever the registries say: listed everywhere, on one shard,
/// or nowhere with shard-1's registry missing.
#[tokio::test]
async fn a_file_in_place_of_a_removed_index_is_refused_before_recovery() {
    for (op, listed, registry1) in [
        (Op::Create, [true, true], true),
        (Op::Drop, [true, false], true),
        (Op::Create, [false, false], false),
    ] {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, NAME).await;
        apply(
            d.path(),
            Row {
                intent: Some(op),
                listed,
                dir1: Dir::File,
                registry1,
                extra: false,
            },
        );
        // The fixture's own opens left their probes for this path.
        while decision(d.path()).is_some() {}
        while take(&super::recovery::PREFLIGHT_REMOVED, d.path()).is_some() {}
        let before = state(d.path());
        let Err(e) = ShardSet::open(d.path(), SHARDS) else {
            panic!("{op:?} {listed:?}: opened over a file in place of the index's directory");
        };
        let _ = take(&super::recovery::PREFLIGHT_REMOVED, d.path());
        assert!(
            decision(d.path()).is_none(),
            "{op:?} {listed:?}: the open reached its decision: {e}"
        );
        assert!(
            e.to_string().contains("is not its directory"),
            "{op:?} {listed:?}: {e}"
        );
        assert_eq!(
            state(d.path()),
            before,
            "{op:?} {listed:?}: the refused open changed the persistent state"
        );
    }
}
