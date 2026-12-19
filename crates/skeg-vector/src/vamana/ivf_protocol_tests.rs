// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The IVF sidecar's decoder and its publish and remove protocol, on each path
//! that replaces a base. A body the checksum vouches for is still input from disk: every way
//! it can be malformed gets its own refusal. The operations are recorded by
//! [`super::fsx`] and asked of [`super::crash_model`]: what a crash at each
//! point can leave, under that model's assumptions on the file system. That a
//! sync makes anything durable is one of those assumptions, not shown here.

use std::collections::BTreeMap;
use std::path::Path;

use super::base_protocol_trace::{Caller, maintain, replay_matches_disk};
use super::crash_model::{Op, Tree, explore};
use super::fsx::record;
use super::ivf::{
    self, BaseIdentity, IvfSidecarVerdict as V, SidecarPublish, base_generation_id, check_sidecar,
    encode_sidecar, sidecar_limit,
};
use super::{DiskVamanaIndex, VamanaConfig, VamanaIndex};
use crate::failpoint::{self, WriteFailpoint};
use crate::ivf_router::IvfRouter;

const DIM: usize = 4;
const ROWS: usize = 16;
const CELLS: usize = 3;
const ID: [u8; 16] = [7; 16];
const LIVE: BaseIdentity = BaseIdentity {
    id: Some(ID),
    n: ROWS,
    dim: DIM,
    space: crate::Space::Cosine,
};
const BUDGET: usize = 2_000_000;

fn router() -> IvfRouter {
    let data: Vec<f32> = (0..ROWS * DIM)
        .map(|i| ((i * 13) % 31) as f32 / 31.0 + 0.01)
        .collect();
    IvfRouter::build(&data, ROWS as u32, DIM, CELLS, 2, crate::Space::Cosine)
}

/// A sidecar of `id` around `body`, its checksum right whatever the body is.
fn sealed(id: [u8; 16], body: &[u8]) -> Vec<u8> {
    let mut b = encode_sidecar(&router(), id)[..24].to_vec();
    b.extend_from_slice(body);
    let crc = crc32c::crc32c(&b);
    b.extend_from_slice(&crc.to_le_bytes());
    b
}

fn head(cells: u32, dim: u32, n: u32) -> Vec<u8> {
    [cells, dim, n]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// Where in a router's bytes a centroid or a row's cell is.
fn centroid_at(i: usize) -> usize {
    12 + i * 4
}
fn cell_at(row: usize) -> usize {
    12 + CELLS * DIM * 4 + row * 4
}

fn edited(f: impl Fn(&mut Vec<u8>)) -> Vec<u8> {
    let mut b = router().to_bytes();
    f(&mut b);
    b
}

/// The controls first: the table below refuses for what it edits, not for the
/// fixture.
#[test]
fn an_intact_sidecar_and_the_body_s_limits_are_adopted() {
    assert!(check_sidecar(&sealed(ID, &router().to_bytes()), LIVE).is_ok());
    let last_cell = edited(|b| {
        let o = cell_at(ROWS - 1);
        b[o..o + 4].copy_from_slice(&(CELLS as u32 - 1).to_le_bytes());
    });
    assert!(
        check_sidecar(&sealed(ID, &last_cell), LIVE).is_ok(),
        "the last cell is a cell"
    );
    // The largest component the limit admits beside the fixture's others.
    let largest = (f32::MAX * 0.49).sqrt();
    for (what, value) in [
        ("zero", 0.0f32),
        ("negative zero", -0.0),
        ("subnormal", 1e-42),
        ("largest", largest),
    ] {
        let body = edited(|b| b[12..16].copy_from_slice(&value.to_le_bytes()));
        assert!(
            check_sidecar(&sealed(ID, &body), LIVE).is_ok(),
            "{what} is a finite centroid"
        );
    }
}

/// Header and checksum right, the body not: refused as the body.
#[test]
fn a_body_the_checksum_vouches_for_is_still_checked() {
    let good = router().to_bytes();
    let nan = |i: usize| {
        edited(move |b| {
            b[centroid_at(i)..centroid_at(i) + 4].copy_from_slice(&f32::NAN.to_le_bytes())
        })
    };
    let cell =
        |c: u32| edited(move |b| b[cell_at(0)..cell_at(0) + 4].copy_from_slice(&c.to_le_bytes()));
    let rows = good[cell_at(0)..].to_vec();
    let table: [(&str, Vec<u8>); 19] = [
        ("empty", vec![]),
        ("shorter than its header", good[..11].to_vec()),
        (
            "no cells",
            [head(0, DIM as u32, ROWS as u32), good[12..].to_vec()].concat(),
        ),
        ("no cells, its length right", head(0, DIM as u32, 0)),
        (
            "no dimensions",
            [head(CELLS as u32, 0, ROWS as u32), good[12..].to_vec()].concat(),
        ),
        (
            "no dimensions, its length right",
            [head(CELLS as u32, 0, ROWS as u32), rows].concat(),
        ),
        (
            "a table whose size wraps to nothing",
            head(1 << 31, 1 << 31, 0),
        ),
        ("a table past its length", head(u32::MAX, 1, 0)),
        (
            "rows past its length",
            head(CELLS as u32, DIM as u32, u32::MAX),
        ),
        ("a byte short", good[..good.len() - 1].to_vec()),
        ("a byte long", [good.clone(), vec![0]].concat()),
        ("a NaN centroid, first", nan(0)),
        ("a NaN centroid, last", nan(CELLS * DIM - 1)),
        (
            "an infinite centroid",
            edited(|b| b[12..16].copy_from_slice(&f32::INFINITY.to_le_bytes())),
        ),
        (
            "a negative infinite centroid",
            edited(|b| b[12..16].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes())),
        ),
        (
            "a component whose square overflows",
            edited(|b| b[12..16].copy_from_slice(&f32::MAX.to_le_bytes())),
        ),
        (
            "a norm only the sum puts over the limit",
            edited(|b| {
                for i in 0..DIM {
                    b[centroid_at(i)..centroid_at(i) + 4]
                        .copy_from_slice(&(f32::MAX * 0.75).sqrt().to_le_bytes());
                }
            }),
        ),
        ("the first cell past the table", cell(CELLS as u32)),
        ("the last cell id", cell(u32::MAX)),
    ];
    for (what, body) in table {
        assert_eq!(
            check_sidecar(&sealed(ID, &body), LIVE).err(),
            Some(V::Body),
            "{what}"
        );
    }
}

/// A well-formed router that is not this base's is a shape refusal; the same
/// bytes with another id are a generation refusal, and a base with no id owns
/// no sidecar at all.
#[test]
fn a_well_formed_body_is_held_to_its_base() {
    let good = sealed(ID, &router().to_bytes());
    assert_eq!(
        check_sidecar(
            &good,
            BaseIdentity {
                n: ROWS + 1,
                ..LIVE
            }
        )
        .err(),
        Some(V::Shape),
        "rows"
    );
    assert_eq!(
        check_sidecar(
            &good,
            BaseIdentity {
                n: ROWS - 1,
                ..LIVE
            }
        )
        .err(),
        Some(V::Shape),
        "rows"
    );
    assert_eq!(
        check_sidecar(
            &good,
            BaseIdentity {
                dim: DIM + 1,
                ..LIVE
            }
        )
        .err(),
        Some(V::Shape),
        "dimensions"
    );
    assert_eq!(
        check_sidecar(
            &good,
            BaseIdentity {
                id: Some([8; 16]),
                ..LIVE
            }
        )
        .err(),
        Some(V::Generation)
    );
    assert_eq!(
        check_sidecar(&good, BaseIdentity { id: None, ..LIVE }).err(),
        Some(V::Generation)
    );
}

/// The checks' order is part of the answer: damage is told from another
/// generation, and a body is read only under a checksum and an id.
#[test]
fn the_sidecar_s_checks_answer_in_their_order() {
    let mut other_version = sealed(ID, &router().to_bytes());
    other_version[4] = 9;
    assert_eq!(check_sidecar(&other_version, LIVE).err(), Some(V::Version));
    let mut damaged_id = sealed(ID, &router().to_bytes());
    damaged_id[8] ^= 1;
    assert_eq!(
        check_sidecar(&damaged_id, LIVE).err(),
        Some(V::Checksum),
        "an id the checksum does not vouch for"
    );
    assert_eq!(
        check_sidecar(&sealed([8; 16], &[]), LIVE).err(),
        Some(V::Generation),
        "another's id, before its body"
    );
}

fn saved(dir: &Path) -> DiskVamanaIndex {
    let vectors = (0..64 * 8).map(|i| (i % 97) as f32 / 97.0).collect();
    VamanaIndex::build(vectors, (0..64).collect(), 8, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    DiskVamanaIndex::open(dir).unwrap()
}

/// A router built, published and live.
fn routed(dir: &Path) -> DiskVamanaIndex {
    let mut idx = saved(dir);
    idx.build_ivf(4, 2).unwrap().expect_clean();
    idx
}

/// The consumer: an index opening over a malformed body serves without a
/// router, and says why.
#[test]
fn an_index_opening_over_a_malformed_body_serves_without_it_and_says_so() {
    let tmp = tempfile::tempdir().unwrap();
    drop(routed(tmp.path()));
    let path = ivf::sidecar_path(tmp.path());
    let id = base_generation_id(tmp.path()).unwrap().unwrap();
    let body = {
        let bytes = std::fs::read(&path).unwrap();
        bytes[24..bytes.len() - 4].to_vec()
    };
    let cell = 12 + 4 * 8 * 4;
    let damaged: [(&str, Vec<u8>); 3] = [
        ("a NaN centroid", {
            let mut b = body.clone();
            b[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
            b
        }),
        ("a cell past the table", {
            let mut b = body.clone();
            b[cell..cell + 4].copy_from_slice(&9u32.to_le_bytes());
            b
        }),
        ("a byte short", body[..body.len() - 1].to_vec()),
    ];
    for (what, b) in damaged {
        std::fs::write(&path, sealed(id, &b)).unwrap();
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(idx.ivf_sidecar_verdict(), V::Body, "{what}");
        assert!(idx.ivf.is_none(), "{what}: a router from a refused sidecar");
        assert!(
            idx.get(0).unwrap().is_some(),
            "{what}: the index does not serve"
        );
    }
}

/// `check` over every state a crash at each point of `f` on `root` can leave,
/// given what `f` returned; the exploration must finish, and `last` is the last
/// point.
fn every_crash_of<T>(
    root: &Path,
    f: impl FnOnce() -> T,
    check: &mut dyn FnMut(&T, bool, &Tree) -> Result<(), String>,
) {
    let rec = record(root);
    let found = f();
    let trace = rec.finish();
    let ops = replay_matches_disk(root, &trace, "the recorded protocol");
    assert!(!ops.is_empty(), "nothing recorded");
    let last = ops.len();
    let report = explore(&trace.initial, &ops, BUDGET, &mut |point, tree| {
        check(&found, point == last, tree)
    });
    assert!(report.complete, "the exploration stopped early: {report:?}");
    assert!(report.violations.is_empty(), "{:?}", report.violations);
    // Right after an entry is created, renamed or removed, and before any sync, a
    // crash has at least two states to choose between. A global count would be
    // satisfied by one choice anywhere; this holds at every such point.
    for (i, op) in ops.iter().enumerate() {
        if matches!(
            op,
            Op::Create { .. }
                | Op::Mkdir { .. }
                | Op::Rename { .. }
                | Op::Unlink { .. }
                | Op::Rmdir { .. }
        ) {
            assert!(
                report.states_by_point[i + 1] > 1,
                "after {op:?}, a crash had nothing to choose between: {:?}",
                report.states_by_point
            );
        }
    }
}

/// Replacing a router: a crash leaves the old sidecar or the new, whole; the
/// temporary is never the name an open reads. Once the publish has returned,
/// only the new.
#[test]
fn a_crash_during_a_publish_leaves_one_router_whole() {
    let tmp = tempfile::tempdir().unwrap();
    drop(routed(tmp.path()));
    let before = std::fs::read(ivf::sidecar_path(tmp.path())).unwrap();
    let id = base_generation_id(tmp.path()).unwrap().unwrap();
    let vectors: Vec<f32> = (0..64 * 8).map(|i| ((i * 7) % 89) as f32 / 89.0).collect();
    let next = encode_sidecar(
        &IvfRouter::build(&vectors, 64, 8, 5, 2, crate::Space::Cosine),
        id,
    );
    assert_ne!(before, next);
    let identity = BaseIdentity {
        id: Some(id),
        n: 64,
        dim: 8,
        space: crate::Space::Cosine,
    };
    every_crash_of(
        tmp.path(),
        || {
            assert!(matches!(
                ivf::publish_ivf_sidecar(tmp.path(), &next),
                SidecarPublish::Durable
            ))
        },
        &mut |(), last, tree| {
            let found = tree
                .files
                .get("ivf.bin")
                .ok_or("no sidecar: the old one was lost")?;
            if *found != before && *found != next {
                return Err(format!("{} bytes, neither router", found.len()));
            }
            check_sidecar(found, identity).map_err(|v| format!("refused whole: {v:?}"))?;
            if last && *found != next {
                return Err("published, and a crash takes it back".into());
            }
            Ok(())
        },
    );
}

/// The first router of a base with an id: absent or whole, and present once
/// the build has returned.
#[test]
fn a_crash_during_the_first_publish_leaves_none_or_the_router() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = saved(tmp.path());
    assert!(!ivf::sidecar_path(tmp.path()).exists());
    let id = base_generation_id(tmp.path()).unwrap().unwrap();
    let identity = BaseIdentity {
        id: Some(id),
        n: 64,
        dim: 8,
        space: crate::Space::Cosine,
    };
    every_crash_of(
        tmp.path(),
        || idx.build_ivf(4, 2).unwrap().expect_clean(),
        &mut |(), last, tree| match tree.files.get("ivf.bin") {
            None if last => Err("built, and a crash takes the router".into()),
            None => Ok(()),
            Some(found) => check_sidecar(found, identity)
                .map(drop)
                .map_err(|v| format!("{} bytes refused: {v:?}", found.len())),
        },
    );
}

/// A base from before generation ids gets one first: no state holds a sidecar
/// whose id is not the base's, and the id is whole or absent.
#[test]
fn a_crash_while_a_legacy_base_gets_its_id_leaves_no_sidecar_without_it() {
    let tmp = tempfile::tempdir().unwrap();
    drop(saved(tmp.path()));
    std::fs::remove_file(tmp.path().join("base.id")).unwrap();
    let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
    every_crash_of(
        tmp.path(),
        || idx.build_ivf(4, 2).unwrap().expect_clean(),
        &mut |(), last, tree| {
            let id = tree.files.get("base.id");
            if id.is_some_and(|b| b.len() != 16) {
                return Err(format!(
                    "an id of {} bytes refuses every open",
                    id.unwrap().len()
                ));
            }
            match (tree.files.get("ivf.bin"), id) {
                (Some(_), None) => Err("a sidecar bound to an id a crash took back".into()),
                (Some(found), Some(id)) => {
                    let id = <[u8; 16]>::try_from(id.as_slice()).unwrap();
                    check_sidecar(
                        found,
                        BaseIdentity {
                            id: Some(id),
                            n: 64,
                            dim: 8,
                            space: crate::Space::Cosine,
                        },
                    )
                    .map(drop)
                    .map_err(|v| format!("{v:?}"))
                }
                (None, _) if last => Err("built, and a crash takes the router".into()),
                (None, _) => Ok(()),
            }
        },
    );
}

/// What an open reads in `tree`: the base `CURRENT` names, or the flat one.
fn live_base(tree: &Tree) -> Result<String, String> {
    match tree.files.get("CURRENT") {
        None => Ok(String::new()),
        Some(name) => {
            let slot = std::str::from_utf8(name)
                .ok()
                .and_then(super::Slot::parse)
                .ok_or("CURRENT names no slot")?;
            Ok(format!("{}/", slot.dir_name()))
        }
    }
}

/// The work `caller` needs: a row to fold, or a base row to reclaim.
fn work_for(idx: &mut DiskVamanaIndex, caller: Caller, id: u64) {
    if caller == Caller::DeletePatch {
        assert!(idx.delete(id % 64).unwrap(), "no base row to reclaim");
    } else {
        idx.insert(id, &[0.25; 8]).unwrap();
    }
}

/// One generation of a base: its slot, and the bytes of what an open needs.
#[derive(Debug, Clone, PartialEq)]
struct Generation {
    prefix: String,
    files: BTreeMap<&'static str, Vec<u8>>,
}

/// The generation live on disk under `root`.
fn generation(root: &Path) -> Generation {
    let bdir = super::base_dir(root).unwrap();
    let prefix = match bdir.strip_prefix(root).unwrap().to_str().unwrap() {
        "" => String::new(),
        slot => format!("{slot}/"),
    };
    let files: BTreeMap<_, _> = ["graph.vmn", "vectors.bin", "versions.bin", "base.id"]
        .into_iter()
        .filter_map(|f| Some((f, std::fs::read(bdir.join(f)).ok()?)))
        .collect();
    for needed in ["graph.vmn", "vectors.bin", "base.id"] {
        assert!(
            files.get(needed).is_some_and(|b| !b.is_empty()),
            "{prefix}{needed}: the fixture's base is not whole"
        );
    }
    Generation { prefix, files }
}

/// The generation a replacement left: another base from `before`, and the one
/// the index serves.
fn replacing(idx: &DiskVamanaIndex, root: &Path, before: &Generation) -> Generation {
    let after = generation(root);
    assert_ne!(
        after.files["base.id"], before.files["base.id"],
        "the replacement left the same base"
    );
    let id = <[u8; 16]>::try_from(after.files["base.id"].as_slice()).unwrap();
    assert_eq!(
        idx.base.id,
        super::BaseId::Known(id),
        "the index serves another base than the disk's"
    );
    after
}

/// `CURRENT`, or its absence, reaches one of `known`, whole, byte for byte; at
/// the last point the final one.
fn reaches<'a>(known: &'a [Generation], last: bool, tree: &Tree) -> Result<&'a Generation, String> {
    let base = live_base(tree)?;
    let whole = |g: &&Generation| {
        g.prefix == base
            && g.files
                .iter()
                .all(|(f, b)| tree.files.get(&format!("{base}{f}")) == Some(b))
    };
    let found = known
        .iter()
        .find(whole)
        .ok_or_else(|| format!("{base:?} is not a whole base"))?;
    let end = known.last().unwrap();
    if last && found != end {
        return Err(format!(
            "returned, and a crash reaches {:?}, not the final base {:?}",
            found.prefix, end.prefix
        ));
    }
    Ok(found)
}

/// The base replaced under a flat router: the flat sidecar is dead once
/// `CURRENT` exists, and no state gives the new base a router. Once the
/// replacement has returned, the new base is what a crash reaches and the file
/// cannot come back.
fn flat_base_replaced(caller: Caller) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut idx = routed(root);
    let old = std::fs::read(ivf::sidecar_path(root)).unwrap();
    let before = generation(root);
    work_for(&mut idx, caller, 1_000);
    every_crash_of(
        root,
        || {
            maintain(&mut idx, root, caller).unwrap().expect_clean();
            vec![before.clone(), replacing(&idx, root, &before)]
        },
        &mut |known: &Vec<Generation>, last, tree| {
            let found = reaches(known, last, tree)?;
            if found.prefix.is_empty() {
                let router = tree
                    .files
                    .get("ivf.bin")
                    .ok_or("the live flat base lost its router")?;
                return if *router == old {
                    Ok(())
                } else {
                    Err("the live flat base's router changed".into())
                };
            }
            if tree.files.contains_key(&format!("{}ivf.bin", found.prefix)) {
                return Err("a new base has a router it did not build".into());
            }
            if last && tree.files.contains_key("ivf.bin") {
                return Err("removed, and a crash brings the dead sidecar back".into());
            }
            Ok(())
        },
    );
}

/// The base replaced under a slot's router: `CURRENT` on the old slot finds
/// its router whole; on the new slot, none. Once the replacement has returned,
/// the new base is what a crash reaches and the old slot's files stay gone.
fn slot_replaced(caller: Caller) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut idx = saved(root);
    idx.insert(1_000, &[0.25; 8]).unwrap();
    idx.consolidate().unwrap().expect_clean();
    idx.build_ivf(4, 2).unwrap().expect_clean();
    let before = generation(root);
    let old = std::fs::read(ivf::sidecar_path(&super::base_dir(root).unwrap())).unwrap();
    work_for(&mut idx, caller, 1_001);
    every_crash_of(
        root,
        || {
            maintain(&mut idx, root, caller).unwrap().expect_clean();
            vec![before.clone(), replacing(&idx, root, &before)]
        },
        &mut |known: &Vec<Generation>, last, tree| {
            let found = reaches(known, last, tree)?;
            let router = tree.files.get(&format!("{}ivf.bin", found.prefix));
            if *found == known[0] {
                return if router == Some(&old) {
                    Ok(())
                } else {
                    Err("the live slot lost its router".into())
                };
            }
            if router.is_some() {
                return Err("a new slot has a router it did not build".into());
            }
            if last && tree.files.keys().any(|f| f.starts_with(&known[0].prefix)) {
                return Err("removed, and a crash brings the old slot's files back".into());
            }
            Ok(())
        },
    );
}

/// An install whose `CURRENT` was not made durable, and then the next one: that
/// next one removes the other slot, which a crash can still come back to, so it
/// certifies `CURRENT` first. Every state reaches a whole base of the three.
fn replaced_after_an_uncertified_install(slotted: bool, caller: Caller) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut idx = saved(root);
    if slotted {
        idx.insert(1_000, &[0.25; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
    }
    let before = generation(root);
    work_for(&mut idx, caller, 1_001);
    every_crash_of(
        root,
        || {
            failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
            let first = maintain(&mut idx, root, caller);
            failpoint::disarm_all();
            assert!(
                failpoint::fired(WriteFailpoint::BaseCurrentDirSync),
                "window never entered"
            );
            assert!(
                first.unwrap().cleanup_error().is_some(),
                "an uncertified install reported clean"
            );
            let uncertified = replacing(&idx, root, &before);
            work_for(&mut idx, caller, 1_002);
            maintain(&mut idx, root, caller).unwrap().expect_clean();
            let end = replacing(&idx, root, &uncertified);
            vec![before.clone(), uncertified, end]
        },
        &mut |known: &Vec<Generation>, last, tree| reaches(known, last, tree).map(drop),
    );
}

/// One test per path that replaces a base, the last two the server's: a failure
/// on one does not hide the others.
macro_rules! on_each_path {
    ($($name:ident = $scenario:expr;)*) => {$(
        mod $name {
            use super::*;
            #[test]
            fn inline() {
                ($scenario)(Caller::Inline);
            }
            #[test]
            fn finish() {
                ($scenario)(Caller::Finish);
            }
            #[test]
            fn delete_patch() {
                ($scenario)(Caller::DeletePatch);
            }
        }
    )*};
}

on_each_path! {
    a_crash_while_a_flat_base_is_replaced = flat_base_replaced;
    a_crash_while_a_slot_is_replaced = slot_replaced;
    a_crash_after_an_uncertified_install_of_a_flat_base = |c| replaced_after_an_uncertified_install(false, c);
    a_crash_after_an_uncertified_install_of_a_slot = |c| replaced_after_an_uncertified_install(true, c);
}

/// The install on its own, without what a consolidate does after it: once it
/// has returned, its slot is what a crash reaches and what it removed stays
/// removed, on its own directory syncs.
#[test]
fn a_crash_after_an_install_reaches_its_slot_and_not_what_it_removed() {
    let built = |root: &Path| {
        let b = root.join("built.tmp");
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(b.join("new.marker"), b"new").unwrap();
        b
    };
    let new_slot = |tree: &Tree, base: &str| {
        if tree
            .files
            .get(&format!("{base}new.marker"))
            .is_some_and(|m| m == b"new")
        {
            Ok(())
        } else {
            Err(format!(
                "CURRENT names {base:?}, without the base it was given"
            ))
        }
    };
    let flat = tempfile::tempdir().unwrap();
    std::fs::write(flat.path().join("ivf.bin"), b"dead").unwrap();
    std::fs::write(flat.path().join("graph.vmn"), b"dead").unwrap();
    let staged = built(flat.path());
    every_crash_of(
        flat.path(),
        || {
            assert!(matches!(
                super::install_base_generation(flat.path(), &staged).unwrap(),
                super::Installed::Certified { cleanup: None }
            ))
        },
        &mut |(), last, tree| {
            let base = live_base(tree)?;
            if last && base != "g0/" {
                return Err(format!(
                    "returned, and a crash reaches {base:?}, not its slot"
                ));
            }
            for file in ["ivf.bin", "graph.vmn"] {
                if base.is_empty() && !tree.files.contains_key(file) {
                    return Err(format!("the live flat base lost {file}"));
                }
                if last && tree.files.contains_key(file) {
                    return Err(format!("{file} came back"));
                }
            }
            if base.is_empty() {
                Ok(())
            } else {
                new_slot(tree, &base)
            }
        },
    );
    let slotted = tempfile::tempdir().unwrap();
    let old = slotted.path().join("g0");
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join("ivf.bin"), b"old").unwrap();
    super::set_current_slot(slotted.path(), super::Slot::G0).unwrap();
    let staged = built(slotted.path());
    every_crash_of(
        slotted.path(),
        || {
            assert!(matches!(
                super::install_base_generation(slotted.path(), &staged).unwrap(),
                super::Installed::Certified { cleanup: None }
            ))
        },
        &mut |(), last, tree| {
            let base = live_base(tree)?;
            if last && base != "g1/" {
                return Err(format!(
                    "returned, and a crash reaches {base:?}, not its slot"
                ));
            }
            if base == "g0/" {
                return if tree.files.get("g0/ivf.bin").is_some_and(|b| b == b"old") {
                    Ok(())
                } else {
                    Err("the live slot lost its router".into())
                };
            }
            if last && tree.dirs.contains("g0") {
                return Err("the old slot came back".into());
            }
            new_slot(tree, &base)
        },
    );
}

/// A fold brings memory in line with what it published, whatever fails after
/// its commit: a row that was only in a run answers right after, the next fold
/// keeps it, and a restart finds it. There is no reopen after the commit to fail.
#[test]
fn a_row_of_a_run_answers_through_a_fold_and_what_fails_after_its_commit() {
    let cases = [
        ("a clean fold", None),
        (
            "CURRENT not certified",
            Some(WriteFailpoint::BaseCurrentDirSync),
        ),
        (
            "a retirement refused",
            Some(WriteFailpoint::DroppedRunRemove),
        ),
    ];
    for (what, fault) in cases {
        let tmp = tempfile::tempdir().unwrap();
        let mut idx = saved(tmp.path());
        idx.insert(1_000, &[0.25; 8]).unwrap();
        let built = idx
            .flush_begin()
            .unwrap()
            .expect("a delta to flush")
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        assert_eq!(idx.runs.len(), 1, "{what}: the row is in a run");
        if let Some(fault) = fault {
            failpoint::arm(fault);
        }
        failpoint::arm(WriteFailpoint::ReopenRunListing);
        let out = idx.consolidate();
        failpoint::disarm_all();
        assert!(
            !failpoint::fired(WriteFailpoint::ReopenRunListing),
            "{what}: a reopen after the commit"
        );
        if let Some(fault) = fault {
            assert!(failpoint::fired(fault), "{what}: window never entered");
        }
        assert!(out.is_ok(), "{what}: the commit is not a failure: {out:?}");
        assert!(
            idx.get(1_000).unwrap().is_some(),
            "{what}: the live index lost a committed row"
        );
        idx.insert(1_001, &[0.5; 8]).unwrap();
        let _ = idx.consolidate().unwrap();
        assert!(
            idx.get(1_000).unwrap().is_some(),
            "{what}: the next fold lost it"
        );
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(
            idx.get(1_000).unwrap().is_some(),
            "{what}: a restart lost it"
        );
        assert!(
            idx.get(1_001).unwrap().is_some(),
            "{what}: a restart lost the later row"
        );
    }
}

/// The attribute column is by base row: another base has no column, whichever
/// path made it and whatever its row count, and a restart finds none.
fn a_replaced_base_has_no_column(caller: Caller) {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = saved(tmp.path());
    idx.set_attr(&(0..64).collect::<Vec<u64>>()).unwrap();
    assert!(idx.delete(3).unwrap());
    if caller == Caller::DeletePatch {
        maintain(&mut idx, tmp.path(), caller)
            .unwrap()
            .expect_clean();
    } else {
        idx.insert(1_000, &[0.25; 8]).unwrap();
        maintain(&mut idx, tmp.path(), caller)
            .unwrap()
            .expect_clean();
        assert_eq!(idx.base.main_n, 64, "the fixture keeps the row count");
    }
    assert!(idx.attr.is_none(), "the index kept the old base's column");
    assert!(
        !tmp.path().join("attr.bin").exists(),
        "the flat column outlived the flat base"
    );
    drop(idx);
    let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
    assert!(
        idx.attr.is_none(),
        "a restart adopted the old base's column"
    );
}

on_each_path! {
    an_attribute_column_does_not_outlive_its_base = a_replaced_base_has_no_column;
}

/// A column at the index level beside slots is from before the column moved:
/// not this base's, whatever its length.
#[test]
fn a_column_beside_the_slots_is_not_read() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = saved(tmp.path());
    idx.insert(1_000, &[0.25; 8]).unwrap();
    idx.consolidate().unwrap().expect_clean();
    let n = idx.base.main_n as usize;
    drop(idx);
    std::fs::write(tmp.path().join("attr.bin"), vec![0u8; n * 8]).unwrap();
    assert!(DiskVamanaIndex::open(tmp.path()).unwrap().attr.is_none());
}

/// The column of the live base survives its own restart, flat and in a slot.
#[test]
fn a_column_stays_with_its_base() {
    for slotted in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let mut idx = saved(tmp.path());
        if slotted {
            idx.insert(1_000, &[0.25; 8]).unwrap();
            idx.consolidate().unwrap().expect_clean();
        }
        let column: Vec<u64> = (0..u64::from(idx.base.main_n)).rev().collect();
        idx.set_attr(&column).unwrap();
        drop(idx);
        assert_eq!(
            DiskVamanaIndex::open(tmp.path()).unwrap().attr.as_deref(),
            Some(&column[..]),
            "slotted {slotted}"
        );
    }
}

/// Replacing a column: a crash leaves the old one or the new, whole, and once
/// it has returned the new one.
#[test]
fn a_crash_during_set_attr_leaves_one_column_whole() {
    for slotted in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let mut idx = saved(root);
        if slotted {
            idx.insert(1_000, &[0.25; 8]).unwrap();
            idx.consolidate().unwrap().expect_clean();
        }
        let n = u64::from(idx.base.main_n);
        idx.set_attr(&(0..n).collect::<Vec<u64>>()).unwrap();
        let bdir = super::base_dir(root).unwrap();
        let old = std::fs::read(bdir.join("attr.bin")).unwrap();
        let name = format!(
            "{}attr.bin",
            if slotted {
                format!("{}/", bdir.strip_prefix(root).unwrap().display())
            } else {
                String::new()
            }
        );
        let next: Vec<u64> = (n..2 * n).collect();
        let new: Vec<u8> = next.iter().flat_map(|v| v.to_le_bytes()).collect();
        every_crash_of(
            root,
            || idx.set_attr(&next).unwrap(),
            &mut |(), last, tree| {
                let found = tree.files.get(&name).ok_or("the column was lost")?;
                if *found != old && *found != new {
                    return Err(format!("{} bytes, neither column", found.len()));
                }
                if last && *found != new {
                    return Err("returned, and a crash takes it back".into());
                }
                Ok(())
            },
        );
    }
}

/// `body` of two cells of `dim`, `c` and the unit vector on the first axis, a
/// row in each.
fn two_cells(c: &[f32]) -> Vec<u8> {
    let dim = c.len();
    let mut other = vec![0.0f32; dim];
    other[0] = 1.0;
    let mut b = head(2, dim as u32, 2);
    b.extend(c.iter().chain(&other).flat_map(|x| x.to_le_bytes()));
    b.extend([0u32, 1].iter().flat_map(|x| x.to_le_bytes()));
    b
}

/// `c` as a unit vector, through `f64`, for a query in its own direction.
fn direction(c: &[f32]) -> Vec<f32> {
    let norm = c
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    c.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
}

/// A centroid can be finite and its norm not. This one's squares sum to a finite
/// number in the scalar kernel's order, and to infinity in NEON's lanes.
#[test]
fn a_centroid_finite_in_one_kernel_s_order_and_not_in_another_s_is_refused() {
    let bits = [
        1582664078u32,
        1566915964,
        1577759030,
        1586753495,
        1574847990,
        1585177475,
        1540509947,
        1590000910,
        1589977758,
        1566245053,
        1588451734,
        1590121473,
        1584022913,
        1589163919,
        1570116344,
        1579196985,
    ];
    let c = bits.map(f32::from_bits);
    assert!(
        c.iter().map(|x| x * x).sum::<f32>().is_finite(),
        "the fixture is finite in the scalar order"
    );
    assert!(IvfRouter::from_bytes(&two_cells(&c), crate::Space::Cosine).is_none());
    let two = BaseIdentity {
        id: Some(ID),
        n: 2,
        dim: 16,
        space: crate::Space::Cosine,
    };
    assert_eq!(
        check_sidecar(&sealed(ID, &two_cells(&c)), two).err(),
        Some(V::Body)
    );
}

/// Around the kernels' block sizes, with magnitudes that differ widely: just
/// under the limit a centroid is admitted, scores near 1 with its own direction
/// on the scalar kernel and the dispatched one, and its cell ranks first. Just
/// over, it is refused.
#[test]
fn a_centroid_at_the_limit_ranks_right_on_every_kernel_and_past_it_is_refused() {
    const LIMIT: f64 = f32::MAX as f64 / 2.0;
    for dim in [
        1usize, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 1024,
    ] {
        for seed in 0..64u64 {
            let mixed: Vec<f64> = (0..dim as u64)
                .map(|i| {
                    let h = (i + 1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    let h = (h ^ (h >> 29)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    1.0 + (h % 1000) as f64
                })
                .collect();
            let squared: f64 = mixed.iter().map(|x| x * x).sum();
            let scaled = |to: f64| -> Vec<f32> {
                mixed
                    .iter()
                    .map(|x| (x * (to / squared).sqrt()) as f32)
                    .collect()
            };
            let c = scaled(LIMIT * (1.0 - 1e-6));
            let q = direction(&c);
            let what = format!("dim {dim}, seed {seed}");
            let router = IvfRouter::from_bytes(&two_cells(&c), crate::Space::Cosine)
                .unwrap_or_else(|| panic!("{what}: under the limit, refused"));
            for (kernel, score) in [
                ("scalar", skeg_simd::cosine_f32_scalar(&q, &c)),
                ("dispatched", skeg_simd::cosine_f32(&q, &c)),
            ] {
                assert!(
                    score > 0.99,
                    "{what}: {kernel} scores {score} with its own direction"
                );
            }
            if dim > 1 {
                let (_, order) = router.ranked_cells(&q, &[0, 1]);
                assert_eq!(order[0], 0, "{what}: its cell is not first: {order:?}");
            }
            assert!(
                IvfRouter::from_bytes(
                    &two_cells(&scaled(LIMIT * (1.0 + 1e-6))),
                    crate::Space::Cosine
                )
                .is_none(),
                "{what}: over the limit, admitted"
            );
        }
    }
}

/// A non-finite component is over any limit, whichever the others are.
#[test]
fn a_centroid_whose_norm_overflows_is_refused_and_the_largest_admitted_ranks_right() {
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let body = |far: f32| {
        let mut b = head(2, 4, 2);
        b.extend(
            [[far; 4], [h, h, 0.0, 0.0]]
                .iter()
                .flatten()
                .flat_map(|c| c.to_le_bytes()),
        );
        b.extend([0u32, 1].iter().flat_map(|c| c.to_le_bytes()));
        b
    };
    assert!(
        IvfRouter::from_bytes(&body(f32::MAX), crate::Space::Cosine).is_none(),
        "a norm that overflows"
    );
    let two = BaseIdentity {
        id: Some(ID),
        n: 2,
        dim: 4,
        space: crate::Space::Cosine,
    };
    assert_eq!(
        check_sidecar(&sealed(ID, &body(f32::MAX)), two).err(),
        Some(V::Body)
    );
    let far = (f32::MAX * 0.49 / 4.0).sqrt();
    let router = IvfRouter::from_bytes(&body(far), crate::Space::Cosine)
        .expect("the largest admitted centroid");
    let (_, order) = router.ranked_cells(&[h, h, 0.0, 0.0], &[0, 1]);
    assert_eq!(
        order[0], 1,
        "the cell the query lies on is not first: {order:?}"
    );
}

/// A cell per row is the most `build` makes: one more is another shape, and the
/// limit itself is adopted.
#[test]
fn more_cells_than_rows_is_not_this_base_s_shape() {
    let body = |cells: usize| {
        let mut b = head(cells as u32, DIM as u32, ROWS as u32);
        b.extend(std::iter::repeat_n(0.5f32.to_le_bytes(), cells * DIM).flatten());
        b.extend(std::iter::repeat_n(0u32.to_le_bytes(), ROWS).flatten());
        b
    };
    assert!(
        IvfRouter::from_bytes(&body(ROWS + 1), crate::Space::Cosine).is_some(),
        "the body is well formed"
    );
    assert_eq!(
        check_sidecar(&sealed(ID, &body(ROWS + 1)), LIVE).err(),
        Some(V::Shape)
    );
    assert!(check_sidecar(&sealed(ID, &body(ROWS)), LIVE).is_ok());
}

/// The file is measured before it is read. At the limit it is adopted; a byte
/// past it is `Shape`, which only that check can answer: read whole, the same
/// bytes would fail their checksum.
#[test]
fn a_sidecar_past_what_the_base_allows_is_refused_before_it_is_read() {
    let tmp = tempfile::tempdir().unwrap();
    drop(routed(tmp.path()));
    let path = ivf::sidecar_path(tmp.path());
    let id = base_generation_id(tmp.path()).unwrap().unwrap();
    let vectors: Vec<f32> = (0..64 * 8)
        .map(|i| ((i * 7) % 89) as f32 / 89.0 + 0.01)
        .collect();
    let mut full = encode_sidecar(
        &IvfRouter::build(&vectors, 64, 8, 64, 2, crate::Space::Cosine),
        id,
    );
    assert_eq!(
        full.len() as u64,
        sidecar_limit(64, 8),
        "the fixture's router has a cell per row"
    );
    std::fs::write(&path, &full).unwrap();
    assert_eq!(
        DiskVamanaIndex::open(tmp.path())
            .unwrap()
            .ivf_sidecar_verdict(),
        V::Adopted,
        "at the limit"
    );
    full.push(0);
    std::fs::write(&path, &full).unwrap();
    assert_eq!(
        check_sidecar(
            &full,
            BaseIdentity {
                id: Some(id),
                n: 64,
                dim: 8,
                space: crate::Space::Cosine,
            }
        )
        .err(),
        Some(V::Checksum),
        "read whole"
    );
    assert_eq!(
        DiskVamanaIndex::open(tmp.path())
            .unwrap()
            .ivf_sidecar_verdict(),
        V::Shape,
        "a byte past it"
    );
}
