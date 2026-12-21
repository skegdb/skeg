// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The plan and the streamed replay against [`read_vectors`] and the whole
//! replays, on every qualified store and on damage made for them: the same
//! defects, and for each index the same live rows - vectors read back by
//! their position, bit for bit - versions, tombstones and payload references.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::NAME_MAX;
use super::plan::SMALL_FILE_LIMIT;
use super::*;
use crate::convert::budget::Budget;
use crate::convert::fold;

#[derive(Debug, Default, PartialEq, Eq)]
struct Index {
    rows: BTreeMap<u64, (Vec<u32>, u64)>,
    tombstones: BTreeMap<u64, u64>,
    refs: BTreeMap<u64, PayloadRef>,
}

type Read = (BTreeMap<(usize, String), Index>, BTreeSet<String>);

fn named(d: &Defect) -> String {
    format!(
        "{:?} {} {:?} {}",
        d.kind,
        d.file.display(),
        d.offset,
        d.detail
    )
}

/// What the whole-file reader and the replays make of a store.
fn whole(locks: &SourceLocks) -> Read {
    let src = read_vectors(locks).unwrap();
    let mut defects: BTreeSet<String> = src.defects.iter().map(named).collect();
    let mut out = BTreeMap::new();
    for ix in &src.indexes {
        let mut index = Index::default();
        if ix.generation == 0 {
            index.rows = replay(&ix.base.rows, &ix.wal)
                .into_iter()
                .map(|(id, v)| (id, (v, 0)))
                .collect();
        } else {
            match replay_versioned(Path::new(&ix.name), &ix.base, &ix.runs, &ix.wal) {
                Ok(r) => {
                    index.rows = r.rows;
                    index.tombstones = r.tombstones;
                    index.refs = r.refs;
                }
                Err(d) => {
                    defects.insert(named(&d));
                    continue;
                }
            }
        }
        out.insert((ix.shard, ix.name.clone()), index);
    }
    (out, defects)
}

/// What the plan and the streamed replays make of it.
fn streamed(locks: &SourceLocks, budget: &Budget) -> Read {
    let plan = plan::plan_vectors(locks, budget).unwrap();
    // The plan's own credit, held while it lives; the replays' comes back.
    let plan_held = budget.reserved();
    let mut defects = stream::Defects::default();
    let scratch = tempfile::TempDir::new().unwrap();
    let mut out = BTreeMap::new();
    for p in &plan.indexes {
        let mut index = Index::default();
        let mut row = vec![0u8; p.dim as usize * 4];
        let before = defects.len();
        let memory = plan::ReplayMemory {
            sort: 64 << 10,
            window: 4 << 10,
        };
        plan::replay_index(
            locks,
            p,
            budget,
            scratch.path(),
            memory,
            &mut defects,
            |id, decided| {
                let mut vector_of = |at| {
                    plan::read_vector(locks, p, at, &mut row).unwrap();
                    row.chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<u32>>()
                };
                match decided {
                    plan::Decided::Legacy(Some(at)) => {
                        index.rows.insert(id, (vector_of(at), 0));
                    }
                    plan::Decided::Legacy(None) => {}
                    plan::Decided::Versioned(s) => {
                        if let Some((at, v)) = s.live {
                            index.rows.insert(id, (vector_of(at), v));
                        }
                        if let Some(t) = s.tombstone {
                            index.tombstones.insert(id, t);
                        }
                        if let Some(r) = s.payload {
                            index.refs.insert(id, r);
                        }
                    }
                }
                Ok(())
            },
        )
        .unwrap();
        // An index with a defect of its own is not read on, as a whole read
        // leaves it out; a torn tail alone still reads, as there.
        let own: Vec<&Defect> = defects[before..].iter().collect();
        if own.iter().all(|d| d.kind == DefectKind::WalTornTail) {
            out.insert((p.shard, p.name.clone()), index);
        }
    }
    let named_all = plan
        .defects
        .iter()
        .chain(defects.iter())
        .map(named)
        .collect();
    drop(defects);
    assert_eq!(budget.reserved(), plan_held, "credit kept past the replays");
    drop(plan);
    assert_eq!(budget.reserved(), 0, "the plan's credit outlived it");
    (out, named_all)
}

fn unpack(tgz: &str) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{tgz}"));
    let st = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(path)
        .arg("-C")
        .arg(d.path())
        .status()
        .unwrap();
    assert!(st.success());
    d
}

/// Locked once for both reads: a lock released and taken again can find a
/// forked child of another test still holding it. With `damaged`, the
/// whole read must find a defect, or the case proves nothing.
fn same(root: &Path, what: &str, damaged: bool) {
    let locks = crate::convert::lock_source(root).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let (old_rows, old_defects) = whole(&locks);
    assert!(
        !damaged || !old_defects.is_empty(),
        "{what}: the damage made no defect, the case proves nothing"
    );
    let (new_rows, new_defects) = streamed(&locks, &budget);
    assert_eq!(new_defects, old_defects, "{what}: defects");
    assert_eq!(
        new_rows.keys().collect::<Vec<_>>(),
        old_rows.keys().collect::<Vec<_>>(),
        "{what}: indexes read"
    );
    for (k, old) in &old_rows {
        assert_eq!(&new_rows[k], old, "{what}: index {k:?}");
    }
}

#[test]
fn every_qualified_store_replays_as_it_reads_whole() {
    for tgz in [
        "store-0.7.2.tgz",
        "store-0.7.0-history.tgz",
        "store-0.7.2-history.tgz",
        "store-0.7.2-tenants.tgz",
    ] {
        let d = unpack(tgz);
        same(&d.path().join("data"), tgz, false);
    }
    let d = unpack("store-0.8pre-mixed.tgz");
    for variant in ["M-ab", "M-c", "M-d"] {
        same(&d.path().join(variant).join("data"), variant, false);
    }
}

/// Every file named `name` under `root`, sorted.
fn find(root: &Path, name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(root).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(find(&p, name));
        } else if p.file_name().is_some_and(|n| n == name) {
            out.push(p);
        }
    }
    out.sort();
    out
}

#[test]
fn damage_made_for_the_qualified_stores_reads_the_same_streamed() {
    type Damage = fn(&Path);
    let cases: [(&str, &str, Damage); 7] = [
        (
            "a base naming an id twice",
            "store-0.7.2-history.tgz",
            |root| {
                let g = &find(root, "graph.vmn")[0];
                let mut b = std::fs::read(g).unwrap();
                let id: [u8; 8] = b[64..72].try_into().unwrap();
                b[72..80].copy_from_slice(&id);
                std::fs::write(g, b).unwrap();
            },
        ),
        (
            "a log cut in its last record",
            "store-0.7.2-history.tgz",
            |root| {
                let l = find(root, "delta.log")
                    .into_iter()
                    .find(|p| std::fs::metadata(p).unwrap().len() > 20)
                    .unwrap();
                let len = std::fs::metadata(&l).unwrap().len();
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(&l)
                    .unwrap()
                    .set_len(len - 3)
                    .unwrap();
            },
        ),
        ("a log checksum", "store-0.7.2-history.tgz", |root| {
            let l = find(root, "delta.log")
                .into_iter()
                .find(|p| std::fs::metadata(p).unwrap().len() > 20)
                .unwrap();
            let mut b = std::fs::read(&l).unwrap();
            let at = b.len() - 1;
            b[at] ^= 0xff;
            std::fs::write(&l, b).unwrap();
        }),
        ("a vectors file one byte short", "store-0.7.2.tgz", |root| {
            let v = &find(root, "vectors.bin")[0];
            let len = std::fs::metadata(v).unwrap().len();
            std::fs::OpenOptions::new()
                .write(true)
                .open(v)
                .unwrap()
                .set_len(len - 1)
                .unwrap();
        }),
        ("a log missing", "store-0.7.2.tgz", |root| {
            std::fs::remove_file(&find(root, "delta.log")[0]).unwrap()
        }),
        ("a slot naming nothing", "store-0.8pre-mixed.tgz", |root| {
            std::fs::write(&find(&root.join("M-ab/data"), "CURRENT")[0], b"7\n").unwrap();
        }),
        (
            "a current index's run older than its base",
            "store-0.8pre-mixed.tgz",
            |root| {
                // The base copied as a marked run whose every row is at version
                // zero, the base's at five: a newer layer with an older copy.
                for slot in find(&root.join("M-ab/data"), "base.id") {
                    let g = slot.parent().unwrap();
                    let run = g.parent().unwrap().join("run-1");
                    std::fs::create_dir(&run).unwrap();
                    for f in ["graph.vmn", "vectors.bin"] {
                        std::fs::copy(g.join(f), run.join(f)).unwrap();
                    }
                    let len = std::fs::metadata(g.join("versions.bin")).unwrap().len() as usize;
                    std::fs::write(run.join("versions.bin"), vec![0u8; len]).unwrap();
                    std::fs::write(
                        g.join("versions.bin"),
                        (0..len / 8)
                            .flat_map(|_| 5u64.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    )
                    .unwrap();
                    std::fs::write(run.join("run.ok"), b"").unwrap();
                }
            },
        ),
    ];
    for (what, tgz, damage) in cases {
        let d = unpack(tgz);
        damage(d.path());
        let root = if tgz.contains("mixed") {
            d.path().join("M-ab/data")
        } else {
            d.path().join("data")
        };
        same(&root, what, true);
    }
}

fn svi3_entry(name: &str, dim: u32, generation: u128) -> Vec<u8> {
    let mut e = (name.len() as u16).to_le_bytes().to_vec();
    e.extend_from_slice(name.as_bytes());
    e.extend_from_slice(&dim.to_le_bytes());
    e.push(1);
    e.extend_from_slice(&generation.to_le_bytes());
    e
}

/// A store of `shards` shards, each with `indexes` legacy indexes and one
/// current index whose directory holds `runs` marked runs; nothing in them
/// is read by a plan.
fn wide_store(shards: usize, indexes: usize, runs: usize) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    for s in 0..shards {
        let sd = d.path().join(format!("shard-{s}"));
        std::fs::create_dir_all(&sd).unwrap();
        std::fs::write(sd.join(skeg_platform::LOCK_FILE), b"").unwrap();
        let mut reg = b"SVI3".to_vec();
        reg.extend_from_slice(&(indexes as u32 + 1).to_le_bytes());
        for i in 0..indexes {
            let name = format!("index-with-a-long-name-{i:05}");
            reg.extend(svi3_entry(&name, 4, 0));
            let id = sd.join(format!("vindex-{name}"));
            std::fs::create_dir(&id).unwrap();
            std::fs::write(id.join("delta.log"), WAL_V2_HEADER).unwrap();
        }
        reg.extend(svi3_entry("current", 4, 7));
        let cd = sd.join("vindex-current");
        std::fs::create_dir_all(cd.join("g1")).unwrap();
        std::fs::write(cd.join("CURRENT"), b"1\n").unwrap();
        std::fs::write(cd.join("delta.log"), b"SKWL\x03").unwrap();
        for r in 0..runs {
            let rd = cd.join(format!("run-{r}"));
            std::fs::create_dir(&rd).unwrap();
            std::fs::write(rd.join("run.ok"), b"").unwrap();
        }
        std::fs::write(sd.join("vindexes.registry"), reg).unwrap();
    }
    d
}

#[test]
fn a_control_file_past_its_limit_is_refused_never_read_as_its_prefix() {
    // A registry whose first sixteen bytes are one valid entry, a slot whose
    // first byte names one, a catalogue: each followed by more than a
    // control file may hold.
    let past = |mut b: Vec<u8>| {
        b.resize((SMALL_FILE_LIMIT + 100) as usize, b' ');
        b
    };
    for which in ["registry", "slot", "catalogue"] {
        let d = wide_store(1, 1, 0);
        let sd = d.path().join("shard-0");
        match which {
            "registry" => {
                let mut reg = b"SVI2".to_vec();
                reg.extend_from_slice(&1u32.to_le_bytes());
                reg.extend_from_slice(&1u16.to_le_bytes());
                reg.push(b'i');
                reg.extend_from_slice(&4u32.to_le_bytes());
                reg.push(1);
                std::fs::write(sd.join("vindexes.registry"), past(reg)).unwrap();
                std::fs::create_dir(sd.join("vindex-i")).unwrap();
            }
            "slot" => {
                std::fs::write(sd.join("vindex-current/CURRENT"), past(b"1".to_vec())).unwrap()
            }
            _ => {
                std::fs::write(d.path().join("catalog-intents"), past(b"SCI1\n".to_vec())).unwrap()
            }
        }
        let locks = crate::convert::lock_source(d.path()).unwrap();
        let budget = Budget::new(64 << 20).unwrap();
        match plan::plan_vectors(&locks, &budget) {
            Err(stream::StreamError::Refused(r)) => {
                assert!(r.to_string().contains("control file"), "{which}: {r}")
            }
            other => panic!("{which}: {other:?}"),
        }
        assert_eq!(budget.reserved(), 0, "{which}: credit kept");
    }
}

#[test]
fn a_vector_buffer_of_another_length_than_a_row_is_refused() {
    let d = unpack("store-0.7.2.tgz");
    let locks = crate::convert::lock_source(&d.path().join("data")).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let plan = plan::plan_vectors(&locks, &budget).unwrap();
    let p = &plan.indexes[0];
    let row = p.dim as usize * 4;
    let at = fold::Location::Segment { run: None, row: 1 };
    let mut right = vec![0u8; row];
    plan::read_vector(&locks, p, at, &mut right).unwrap();
    for len in [0, 4, row - 1, row + 1, 2 * row] {
        let mut buf = vec![0u8; len];
        let e = plan::read_vector(&locks, p, at, &mut buf).unwrap_err();
        assert_eq!(
            e.kind(),
            std::io::ErrorKind::InvalidInput,
            "a buffer of {len} for a row of {row}: {e}"
        );
    }
}

/// The plan of `root`, measured: at every allocation its building makes,
/// what it holds is inside the credit it holds then; and what the plan
/// keeps is inside what it keeps of the credit.
fn plan_memory(root: &Path, what: &str) {
    use crate::counting_allocator::{excess_over, live_bytes};
    let locks = crate::convert::lock_source(root).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let before = live_bytes();
    let mut plan = None;
    let governor = budget.governor();
    let excess = crate::convert::unrecorded(|| {
        excess_over(&governor, || {
            plan = Some(plan::plan_vectors(&locks, &budget).unwrap())
        })
    });
    let kept = u64::try_from(live_bytes() - before).unwrap();
    assert_eq!(
        excess, 0,
        "{what}: the plan held up to {excess} B past its credit"
    );
    assert!(
        kept <= budget.reserved(),
        "{what}: the plan keeps {kept} B on a credit of {} B",
        budget.reserved()
    );
    drop(plan);
    assert_eq!(budget.reserved(), 0, "{what}");
}

#[test]
fn the_plan_holds_no_memory_outside_its_credit() {
    // Each part of a plan made to outweigh the others, so that one left
    // uncharged would pass the credit.
    plan_memory(wide_store(1, 0, 4_000).path(), "many runs");
    plan_memory(wide_store(1, 2_000, 0).path(), "many indexes");
    let d = wide_store(1, 0, 0);
    for i in 0..3_000 {
        std::fs::create_dir(
            d.path()
                .join(format!("shard-0/vindex-orphan-with-a-long-name-{i:05}")),
        )
        .unwrap();
    }
    plan_memory(d.path(), "many defects");
    plan_memory(wide_store(2, 150, 120).path(), "a bit of everything");
}

#[test]
fn a_plan_past_its_budget_is_refused_before_it_allocates_past_it() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let d = wide_store(2, 150, 120);
    let locks = crate::convert::lock_source(d.path()).unwrap();
    let small = Budget::new(32 << 10).unwrap();
    let before = live_bytes();
    reset_peak();
    let got = crate::convert::unrecorded(|| plan::plan_vectors(&locks, &small));
    let peak = u64::try_from(peak_bytes() - before).unwrap();
    assert!(
        matches!(got, Err(stream::StreamError::Refused(_))),
        "{got:?}"
    );
    assert!(peak <= 32 << 10, "{peak} B allocated before the refusal");
    assert_eq!(small.reserved(), 0);
}

#[test]
fn the_plan_s_defects_and_decodings_hold_no_memory_outside_its_credit() {
    // Catalogues that disagree: every index of shard 0 missing from the
    // seven others, seven defects a name.
    let d = wide_store(8, 0, 0);
    let mut reg = b"SVI3".to_vec();
    reg.extend_from_slice(&3_001u32.to_le_bytes());
    for i in 0..3_000 {
        let name = format!("only-on-shard-zero-{i:05}");
        reg.extend(svi3_entry(&name, 4, 0));
        let id = d.path().join(format!("shard-0/vindex-{name}"));
        std::fs::create_dir(&id).unwrap();
        std::fs::write(id.join("delta.log"), WAL_V2_HEADER).unwrap();
    }
    reg.extend(svi3_entry("current", 4, 7));
    std::fs::write(d.path().join("shard-0/vindexes.registry"), reg).unwrap();
    plan_memory(d.path(), "catalogues that disagree");

    // A registry naming one index thousands of times: as many defects of
    // its decoding.
    let d = wide_store(1, 0, 0);
    let mut reg = b"SVI3".to_vec();
    reg.extend_from_slice(&4_001u32.to_le_bytes());
    reg.extend(svi3_entry("current", 4, 7));
    for _ in 0..4_000 {
        reg.extend(svi3_entry("current", 4, 7));
    }
    std::fs::write(d.path().join("shard-0/vindexes.registry"), reg).unwrap();
    plan_memory(d.path(), "a registry naming one index again and again");

    // A catalogue of many short operations.
    let d = wide_store(1, 0, 0);
    let body: String = (0..20_000).map(|i| format!("drop {}\n", i % 10)).collect();
    let mut cat = format!("SCI1\n{body}");
    cat.push_str(&format!("crc={:x}\n", crc32c::crc32c(body.as_bytes())));
    std::fs::write(d.path().join("catalog-intents"), cat).unwrap();
    plan_memory(d.path(), "many catalogue operations");
}

#[test]
fn a_panic_in_a_watched_or_unrecorded_call_leaves_the_thread_as_it_was() {
    use crate::counting_allocator::{excess_over, watching};
    let budget = Budget::new(1 << 20).unwrap();
    let governor = budget.governor();
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        excess_over(&governor, || panic!("inside the watch"));
    }));
    assert!(unwound.is_err());
    assert!(!watching(), "the watch outlived its call");
    let unwound = std::panic::catch_unwind(|| crate::convert::unrecorded(|| panic!("inside")));
    assert!(unwound.is_err());
    assert!(crate::convert::recording(), "recording stayed off");
}

#[test]
fn runs_with_long_paths_hold_no_memory_outside_the_plan_s_credit() {
    // The longest name an index can have, thousands of marked runs: their
    // paths outweigh the rest of the plan.
    let d = wide_store(1, 0, 0);
    let long = "n".repeat(NAME_MAX);
    let sd = d.path().join("shard-0");
    let mut reg = b"SVI3".to_vec();
    reg.extend_from_slice(&2u32.to_le_bytes());
    reg.extend(svi3_entry("current", 4, 7));
    reg.extend(svi3_entry(&long, 4, 9));
    std::fs::write(sd.join("vindexes.registry"), reg).unwrap();
    let cd = sd.join(format!("vindex-{long}"));
    std::fs::create_dir_all(cd.join("g1")).unwrap();
    std::fs::write(cd.join("CURRENT"), b"1\n").unwrap();
    std::fs::write(cd.join("delta.log"), b"SKWL\x03").unwrap();
    for r in 0..4_000 {
        let rd = cd.join(format!("run-{r}"));
        std::fs::create_dir(&rd).unwrap();
        std::fs::write(rd.join("run.ok"), b"").unwrap();
    }
    plan_memory(d.path(), "runs of the longest index name");
}

#[test]
fn nested_watches_are_refused_and_nested_unrecorded_sections_restore_what_was() {
    use crate::counting_allocator::{excess_over, watching};
    let budget = Budget::new(1 << 20).unwrap();
    let governor = budget.governor();
    let mut inner_refused = false;
    // The refusal's own panic allocates inside the outer watch: what it
    // measures here is not asked.
    let _ = excess_over(&governor, || {
        let nested = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            excess_over(&governor, || {})
        }));
        inner_refused = nested.is_err();
        assert!(watching(), "a refused inner watch disarmed the outer one");
    });
    assert!(inner_refused, "a watch inside a watch was taken");
    assert!(!watching());
    crate::convert::unrecorded(|| {
        crate::convert::unrecorded(|| {});
        assert!(
            !crate::convert::recording(),
            "an inner section turned recording back on"
        );
    });
    assert!(crate::convert::recording());
}

/// One run past what a conversion lists: the index is a defect that names
/// the limit, the listing stopped before that run is probed, and nothing the
/// plan made on the way is outside its credit.
#[test]
fn an_index_past_the_runs_a_conversion_lists_is_a_defect_within_the_plan_s_credit() {
    let d = wide_store(1, 0, plan::MAX_RUNS_LISTED + 1);
    plan_memory(d.path(), "one run past the limit");
    let locks = crate::convert::lock_reopened(d.path()).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let p = plan::plan_vectors(&locks, &budget).unwrap();
    assert!(
        p.indexes.iter().all(|ix| ix.name != "current"),
        "an index past the limit is not planned"
    );
    let named = format!("more than {} runs", plan::MAX_RUNS_LISTED);
    assert!(
        p.defects.iter().any(|d| d.detail.contains(&named)),
        "{:?}",
        p.defects
    );
    // At the limit itself the index is planned, every run listed.
    let d = wide_store(1, 0, plan::MAX_RUNS_LISTED);
    let locks = crate::convert::lock_source(d.path()).unwrap();
    let p = plan::plan_vectors(&locks, &budget).unwrap();
    let current = p
        .indexes
        .iter()
        .find(|ix| ix.name == "current")
        .expect("planned at the limit");
    assert_eq!(current.runs.len(), plan::MAX_RUNS_LISTED);
}

/// Two runs of one sequence (`run-1` and `run-01`) behind thousands of others:
/// a defect of the index, and the listing given up before its credit.
#[test]
fn two_runs_of_one_sequence_are_a_defect_within_the_plan_s_credit() {
    let d = wide_store(1, 0, 2_000);
    let rd = d
        .path()
        .join("shard-0")
        .join("vindex-current")
        .join("run-01");
    std::fs::create_dir(&rd).unwrap();
    std::fs::write(rd.join("run.ok"), b"").unwrap();
    plan_memory(d.path(), "two runs of one sequence");
    let locks = crate::convert::lock_reopened(d.path()).unwrap();
    let p = plan::plan_vectors(&locks, &Budget::new(64 << 20).unwrap()).unwrap();
    assert!(
        p.defects
            .iter()
            .any(|d| d.detail.contains("are both sequence 1")),
        "{:?}",
        p.defects
    );
}

/// The plan's first defect, at the limit and one byte short of it: the
/// vector's first buffer (four slots) and the strings are charged before
/// the push, so one byte short is refused with nothing kept, and at the
/// limit what is kept is inside the charge.
#[test]
fn a_plan_s_first_defect_is_charged_as_the_vector_allocates_it() {
    use crate::counting_allocator::live_bytes;
    let mk = || {
        defect(
            Path::new("vindex-a/wal.log"),
            None,
            DefectKind::MissingFile,
            "an index always has it",
        )
    };
    let strings = {
        let d = mk();
        d.file.capacity() + d.detail.capacity()
    };
    let need = PLAN_WORK + (4 * std::mem::size_of::<Defect>() + strings) as u64;

    let budget = Budget::new(need - 1).unwrap();
    let mut held = Held(budget.charge("the source's plan", PLAN_WORK).unwrap());
    let mut list = Vec::new();
    match held.defect(&mut list, mk()) {
        Err(StreamError::Refused(_)) => {}
        other => panic!("one byte short: {other:?}"),
    }
    assert!(list.is_empty() && list.capacity() == 0);

    let budget = Budget::new(need).unwrap();
    let mut held = Held(budget.charge("the source's plan", PLAN_WORK).unwrap());
    let mut list = Vec::new();
    let d = mk();
    let before = live_bytes();
    crate::convert::unrecorded(|| held.defect(&mut list, d)).unwrap();
    let buffer = u64::try_from(live_bytes() - before).unwrap();
    assert_eq!(list.len(), 1);
    assert!(
        buffer + strings as u64 <= budget.reserved() - PLAN_WORK,
        "{buffer} B of slots and {strings} B of strings on a charge of {} B",
        budget.reserved() - PLAN_WORK
    );
}

/// An `SVI4` entry whose contract passes its CRC but names a value this
/// build does not know is a defect of that index, and the index is not
/// planned: it is never carried under a contract derived from its tier byte.
#[test]
fn a_contract_this_build_cannot_read_is_a_defect_of_its_index() {
    let d = tempfile::TempDir::new().unwrap();
    let sd = d.path().join("shard-0");
    std::fs::create_dir_all(&sd).unwrap();
    std::fs::write(sd.join(skeg_platform::LOCK_FILE), b"").unwrap();
    let mut c = skeg_vector::contract::IndexContract::legacy_cosine(
        skeg_vector::QuantKind::TurboQuant { bits: 2 },
        64,
    )
    .encode()
    .unwrap();
    // The first entry's space byte, then a CRC that covers it.
    c[2 + 3] = 0xEE;
    let n = c.len();
    let crc = crc32c::crc32c(&c[..n - 4]);
    c[n - 4..].copy_from_slice(&crc.to_le_bytes());
    let mut reg = b"SVI4".to_vec();
    reg.extend_from_slice(&1u32.to_le_bytes());
    reg.extend(svi3_entry("current", 4, 7));
    reg.extend_from_slice(&c);
    std::fs::write(sd.join("vindexes.registry"), reg).unwrap();
    let cd = sd.join("vindex-current");
    std::fs::create_dir_all(cd.join("g1")).unwrap();
    std::fs::write(cd.join("CURRENT"), b"1\n").unwrap();
    std::fs::write(cd.join("delta.log"), b"SKWL\x03").unwrap();
    let locks = crate::convert::lock_source(d.path()).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let p = plan::plan_vectors(&locks, &budget).unwrap();
    assert!(p.indexes.is_empty(), "{:?}", p.indexes);
    assert!(
        p.defects
            .iter()
            .any(|x| x.kind == DefectKind::RegistryBadContract),
        "{:?}",
        p.defects
    );
}
