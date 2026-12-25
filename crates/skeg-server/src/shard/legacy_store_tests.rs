// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A vindex the 0.8 server cannot vouch for takes no write. Two shapes
//! of it: registered before index generations (a store created by 0.7), and
//! a delta log older than V3 - or none - which records no row versions.
//!
//! A writable open of a store holding one refuses before it writes anything,
//! and names the conversion; a read-only open reads it and leaves every byte
//! as it found it. Should the files change under a running server, every
//! mutation of such a copy is still refused before it has any effect, and
//! maintenance leaves it alone. A vindex created by this server takes writes
//! as before.

use std::collections::BTreeMap;
use std::path::Path;

use bytes::Bytes;
use skeg_vector::QuantKind;
use tempfile::TempDir;

use super::registry::{VINDEX_REGISTRY, read_registry, write_registry};
use super::{LegacyForm, ShardSet};

const SHARDS: usize = 2;
pub(super) const DIM: u32 = 4;
pub(super) const TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };

pub(super) fn v(id: u64) -> Vec<f32> {
    let x = id as f32;
    vec![1.0, x * 1e-3, (x * 7.0).sin(), (x * 3.0).cos()]
}

/// A store this server made: `name`, 40 rows with payloads folded into the
/// base, 10 more still in the delta.
pub(super) async fn made(dir: &Path, shards: usize, name: &str) {
    let s = ShardSet::open(dir, shards).unwrap();
    s.vindex_create(name, DIM, 1, 1).await.unwrap();
    for id in 0..40u64 {
        s.vset(
            name,
            id,
            v(id),
            0,
            None,
            Some(Bytes::from(format!("tag={}", id % 3))),
        )
        .await
        .unwrap();
    }
    s.vindex_consolidate(name).await.unwrap();
    for id in 40..50u64 {
        s.vset(name, id, v(id), 0, None, None).await.unwrap();
    }
    s.shutdown().await.unwrap();
}

/// The registries record no generation for `name`, as a 0.7 store's do.
pub(super) fn without_generations(dir: &Path, shards: usize, name: &str) {
    for shard in 0..shards {
        let sdir = dir.join(format!("shard-{shard}"));
        let entries = read_registry(&sdir).unwrap();
        let rows: Vec<crate::shard::registry::RegistryRecord<'_>> = entries
            .iter()
            .map(|e| {
                let generation = if e.name == name {
                    super::IndexGeneration::LEGACY
                } else {
                    e.generation
                };
                (
                    e.name.as_str(),
                    e.dim,
                    e.kind.unwrap_or(0),
                    generation,
                    e.contract.as_ref(),
                )
            })
            .collect();
        write_registry(&sdir, &rows).unwrap();
    }
}

/// `log` in place of every shard's delta log of `name`; `None` removes it.
fn with_log(dir: &Path, shards: usize, name: &str, log: Option<&[u8]>) {
    for shard in 0..shards {
        let path = dir
            .join(format!("shard-{shard}"))
            .join(format!("vindex-{name}"))
            .join("delta.log");
        match log {
            Some(bytes) => std::fs::write(&path, bytes).unwrap(),
            None => std::fs::remove_file(&path).unwrap(),
        }
    }
}

/// Every regular file of the store by path with a digest of its bytes,
/// nothing left out - the value log's segments and snapshot, the layout,
/// the registries, every vindex file, every cache - and every symbolic link
/// with its target. Directories count only through what they hold (an empty
/// one is not recorded); metadata - times, permissions - is outside it. Any
/// error reading the tree fails the test: an invariance check must not skip
/// a file it could not read.
fn every_file(dir: &Path) -> BTreeMap<String, (u64, u64)> {
    use std::hash::Hasher;
    use std::io::Read;
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    let mut buf = vec![0u8; 1 << 20];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap();
            let (p, kind) = (e.path(), e.file_type().unwrap());
            if kind.is_dir() {
                stack.push(p);
                continue;
            }
            if kind.is_symlink() {
                use std::os::unix::ffi::OsStrExt;
                let target = std::fs::read_link(&p).unwrap();
                let mut h = std::collections::hash_map::DefaultHasher::new();
                h.write(target.as_os_str().as_bytes());
                let key = p.strip_prefix(dir).unwrap().display().to_string();
                out.insert(key, (u64::MAX, h.finish()));
                continue;
            }
            assert!(
                kind.is_file(),
                "{} is neither a file, a directory nor a link",
                p.display()
            );
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let mut f = std::fs::File::open(&p).unwrap();
            let mut len = 0u64;
            loop {
                let n = f.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                h.write(&buf[..n]);
                len += n as u64;
            }
            out.insert(
                p.strip_prefix(dir).unwrap().display().to_string(),
                (len, h.finish()),
            );
        }
    }
    out
}

fn differences<V: PartialEq>(a: &BTreeMap<String, V>, b: &BTreeMap<String, V>) -> Vec<String> {
    let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .filter(|k| a.get(*k) != b.get(*k))
        .cloned()
        .collect()
}

/// The refusal says what the index is and the remedy for that form, and no
/// other form's remedy.
fn names(msg: &str, form: LegacyForm) -> bool {
    let others = [LegacyForm::Of07, LegacyForm::Rewritten]
        .into_iter()
        .filter(|f| f.remedy() != form.remedy());
    msg.contains(form.what())
        && msg.contains(form.remedy())
        && others.into_iter().all(|f| !msg.contains(f.remedy()))
}

/// A named way of turning a store this server made into one it cannot write.
type Shape = (&'static str, fn(&Path));

/// A writable open refuses, twice, naming `form`, and the store is as it
/// was, byte for byte.
fn writable_open_refused(dir: &Path, shards: usize, shape: &str, form: LegacyForm) {
    let untouched = every_file(dir);
    for attempt in 0..2 {
        let Err(e) = ShardSet::open(dir, shards) else {
            panic!("{shape}: a writable open accepted the store (attempt {attempt})");
        };
        assert!(names(&e.to_string(), form), "{shape}: {e}");
    }
    let changed = differences(&untouched, &every_file(dir));
    assert!(
        changed.is_empty(),
        "{shape}: a refused open changed {changed:?}"
    );
}

#[tokio::test]
async fn a_writable_open_refuses_a_store_that_needs_conversion() {
    // `made` folds the base into a generation slot and logs in V3: without
    // its generation it is not in the layout 0.7 wrote.
    let shapes: [(Shape, LegacyForm); 4] = [
        (
            ("no generation", |d| without_generations(d, SHARDS, "docs")),
            LegacyForm::Rewritten,
        ),
        (
            ("V2 log", |d| with_log(d, SHARDS, "docs", Some(b"SKWL\x02"))),
            LegacyForm::Unversioned,
        ),
        (
            ("headerless log", |d| with_log(d, SHARDS, "docs", Some(b""))),
            LegacyForm::Unversioned,
        ),
        (
            ("no log", |d| with_log(d, SHARDS, "docs", None)),
            LegacyForm::Unversioned,
        ),
    ];
    for ((shape, make_legacy), form) in shapes {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, "docs").await;
        make_legacy(d.path());
        writable_open_refused(d.path(), SHARDS, shape, form);
    }
}

/// A store with an index this server created beside one it cannot write:
/// the open refuses the whole store, so it collects nothing either - not
/// the current index's garbage, not a blob the legacy one may own.
#[tokio::test]
async fn a_mixed_store_is_refused_whole() {
    for (shape, legacy_log, form) in [
        ("no generation", None, LegacyForm::Rewritten),
        ("V2 log", Some(&b"SKWL\x02"[..]), LegacyForm::Unversioned),
    ] {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, "cur").await;
        made(d.path(), SHARDS, "docs").await;
        match legacy_log {
            None => without_generations(d.path(), SHARDS, "docs"),
            Some(log) => with_log(d.path(), SHARDS, "docs", Some(log)),
        }
        writable_open_refused(d.path(), SHARDS, &format!("mixed, {shape}"), form);
    }
}

#[tokio::test]
async fn a_store_this_server_created_opens_for_writing() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    assert!(
        s.vindex_flush_scoped("docs").await.unwrap(),
        "the delta flushes"
    );
    s.vset("docs", 7, v(1000), 0, None, None).await.unwrap();
    assert_eq!(s.vget("docs", 7).await.unwrap(), Some(v(1000)));
    assert!(s.vdel("docs", 7, 0).await.unwrap());
    s.vindex_consolidate("docs").await.unwrap();
    s.shutdown().await.unwrap();
}

// ── Files changed under a running server ──────────────────────────────────
//
// The open's check runs once. A copy whose files are replaced afterwards -
// evicted, rewritten, reopened on demand - reaches the request path, which
// refuses on its own.

/// Every file of the store except `payload.idx`, a cache of the payload
/// index that a running shard's snapshot pass may write at any moment,
/// whatever is or is not written.
fn store_files(dir: &Path) -> BTreeMap<String, (u64, u64)> {
    every_file(dir)
        .into_iter()
        .filter(|(k, _)| !k.contains("payload.idx"))
        .collect()
}

/// Every mutation refused naming the conversion, no flush, nothing on disk
/// moved, the quota where it was, the rows as they were.
async fn refuses_every_write(s: &ShardSet, dir: &Path, shape: &str, form: LegacyForm) {
    let mut rows_before = Vec::new();
    for id in [0u64, 7, 39, 45] {
        rows_before.push(s.vget("docs", id).await.unwrap());
    }
    let files_before = store_files(dir);
    let counted = s.tenant_vector_count(0);

    let named = |e: &super::ShardError| {
        matches!(e, super::ShardError::IndexNeedsConversion { form: f, .. } if *f == form)
            && names(&e.to_string(), form)
    };
    let change = skeg_vector::contract::ContractChange {
        l: Some(77),
        ..Default::default()
    };
    let e = s.vindex_alter_scoped("docs", change).await.unwrap_err();
    // Over several shards the copies cannot even be told to be one index.
    let apart = matches!(e, super::ShardError::IndexPredatesGenerations { .. });
    assert!(named(&e) || apart, "{shape}, alter: {e}");
    let e = s
        .vset(
            "docs",
            7,
            v(1000),
            0,
            None,
            Some(Bytes::from_static(b"tag=9")),
        )
        .await
        .unwrap_err();
    assert!(named(&e), "{shape}: VSET: {e}");
    let e = s
        .vset("docs", 5000, v(5000), 0, None, None)
        .await
        .unwrap_err();
    assert!(named(&e), "{shape}: VSET of a new id: {e}");
    for r in s
        .vmset(
            "docs",
            vec![(8, v(1008), None), (6000, v(6000), None)],
            0,
            None,
        )
        .await
    {
        let e = r.unwrap_err();
        assert!(named(&e), "{shape}: VMSET: {e}");
    }
    let e = s.vdel("docs", 7, 0).await.unwrap_err();
    assert!(named(&e), "{shape}: VDEL: {e}");
    let e = s.vindex_consolidate("docs").await.unwrap_err();
    assert!(named(&e), "{shape}: CONSOLIDATE: {e}");
    assert!(
        !s.vindex_flush_scoped("docs").await.unwrap(),
        "{shape}: a flush ran"
    );

    assert_eq!(
        s.tenant_vector_count(0),
        counted,
        "{shape}: a refused write moved the quota"
    );
    let mut rows_after = Vec::new();
    for id in [0u64, 7, 39, 45] {
        rows_after.push(s.vget("docs", id).await.unwrap());
    }
    assert_eq!(
        rows_after, rows_before,
        "{shape}: a refused write changed a row"
    );
    assert_eq!(
        s.vget("docs", 5000).await.unwrap(),
        None,
        "{shape}: a refused write added a row"
    );
    let changed = differences(&files_before, &store_files(dir));
    assert!(
        changed.is_empty(),
        "{shape}: refused writes changed {changed:?}"
    );
}

async fn evict(s: &ShardSet, shards: usize) {
    for shard in 0..shards {
        let r = s
            .call(
                shard,
                super::ShardReq::Evict {
                    name: "docs".into(),
                },
            )
            .await
            .unwrap();
        assert!(matches!(r, super::ShardResp::Evicted(_)));
    }
}

#[tokio::test]
async fn a_copy_replaced_under_a_running_server_takes_no_write() {
    let shapes: [(Shape, LegacyForm); 2] = [
        (
            ("no generation", |d| without_generations(d, SHARDS, "docs")),
            LegacyForm::Rewritten,
        ),
        (
            ("V2 log", |d| with_log(d, SHARDS, "docs", Some(b"SKWL\x02"))),
            LegacyForm::Unversioned,
        ),
    ];
    for ((shape, make_legacy), form) in shapes {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, "docs").await;
        let s = ShardSet::open(d.path(), SHARDS).unwrap();
        evict(&s, SHARDS).await;
        make_legacy(d.path());
        refuses_every_write(&s, d.path(), shape, form).await;
        evict(&s, SHARDS).await;
        refuses_every_write(
            &s,
            d.path(),
            &format!("{shape}, evicted and reopened"),
            form,
        )
        .await;
        s.shutdown().await.unwrap();
    }
}

// ── A store written by skeg 0.7.2 ─────────────────────────────────────────
//
// `tests/fixtures/store-0.7.2.tgz`: eight shards, one disk vindex `docs`
// of dimension 4, written through the 0.7.2 server - 200 rows with
// payloads, folded; ids 0..50 overwritten, 50..70 deleted, 200..230 added
// to the delta and 200..210 overwritten there; one plain KV key. Its
// registries carry no generations and its delta logs are V2. What 0.7.2
// reads back from it is recorded beside its generator.

const SHARDS_072: usize = 8;

fn unpack_072() -> TempDir {
    let d = TempDir::new().unwrap();
    let tgz = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store-0.7.2.tgz");
    let st = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(&tgz)
        .arg("-C")
        .arg(d.path())
        .status()
        .unwrap();
    assert!(st.success(), "unpacking {}", tgz.display());
    d
}

/// The vector 0.7.2 was last given for `id`, `None` for a deleted one.
fn written_072(id: u64) -> Option<Vec<f32>> {
    let generation = match id {
        0..50 => 1.0,
        70..200 => 0.0,
        200..210 => 3.0,
        210..230 => 2.0,
        _ => return None,
    };
    let x = id as f64;
    Some(vec![
        1.0,
        (x * 1e-3) as f32,
        (generation + 0.01 * (id % 7) as f64) as f32,
        0.5,
    ])
}

async fn rows_as_written(s: &ShardSet, when: &str) {
    for id in 0..240u64 {
        assert_eq!(
            s.vget("docs", id).await.unwrap(),
            written_072(id),
            "{when}: row {id}"
        );
    }
}

#[tokio::test]
async fn a_store_written_by_072_is_refused_for_writing() {
    let d = unpack_072();
    let dir = d.path().join("data");
    let registries = every_file(&dir)
        .keys()
        .filter(|k| k.ends_with(VINDEX_REGISTRY))
        .count();
    assert_eq!(registries, SHARDS_072, "the fixture");
    writable_open_refused(&dir, SHARDS_072, "0.7.2", LegacyForm::Of07);
}

#[tokio::test]
async fn a_store_written_by_072_reads_and_is_left_as_it_was() {
    let d = unpack_072();
    let dir = d.path().join("data");
    let untouched = every_file(&dir);

    let s = ShardSet::open_mode_with_workers(&dir, SHARDS_072, true, TIER, 0).unwrap();
    rows_as_written(&s, "opened").await;
    evict(&s, SHARDS_072).await;
    rows_as_written(&s, "evicted and reopened").await;
    s.shutdown().await.unwrap();
    let s = ShardSet::open_mode_with_workers(&dir, SHARDS_072, true, TIER, 0).unwrap();
    rows_as_written(&s, "restarted").await;
    s.shutdown().await.unwrap();

    let changed = differences(&untouched, &every_file(&dir));
    assert!(changed.is_empty(), "a read-only open changed {changed:?}");
}

// ── The open's count of unclaimed blobs ───────────────────────────────────
//
// Nothing is collected on a key's shape: every blob below is kept. What the
// open counts as unclaimed is what no live row names - never a blob under a
// name whose index predates generations (which blob a row owns cannot be
// told: rows a V2 log replays carry no versions).

#[tokio::test]
async fn the_open_keeps_every_blob_and_counts_the_unclaimed() {
    use super::{IndexGeneration, payload_blob_key, payload_key};
    use std::collections::{BTreeSet, HashMap};
    let d = TempDir::new().unwrap();
    let vlog = skeg_core::VLog::open(d.path()).await.unwrap();
    let current = IndexGeneration::new(9);
    let blobs = [
        ("legacy key, id not live", payload_key(0, "docs", 5), true),
        (
            "generation zero, a version no row holds",
            payload_blob_key(0, IndexGeneration::LEGACY, "docs", 5, 7),
            true,
        ),
        (
            "another generation, under the legacy name",
            payload_blob_key(0, current, "docs", 5, 1),
            true,
        ),
        (
            "current index, a version no row took",
            payload_blob_key(0, current, "cur", 1, 999),
            false,
        ),
        (
            "current index, the live row",
            payload_blob_key(0, current, "cur", 1, 1),
            true,
        ),
        (
            "no such index",
            payload_blob_key(0, current, "gone", 1, 1),
            false,
        ),
    ];
    for (_, key, _) in &blobs {
        vlog.set(key, b"tag=x", skeg_core::Durability::Kernel)
            .await
            .unwrap();
    }
    let live = HashMap::from([
        (
            "docs".to_owned(),
            (IndexGeneration::LEGACY, BTreeSet::from([(9u64, 0u64)])),
        ),
        ("cur".to_owned(), (current, BTreeSet::from([(1u64, 1u64)]))),
    ]);
    let unclaimed = blobs.iter().filter(|(_, _, claimed)| !claimed).count() as u64;
    assert_eq!(super::blobs::count_unclaimed_blobs(&vlog, &live), unclaimed);
    for (what, key, _) in blobs {
        assert!(vlog.get(&key).await.unwrap().is_some(), "{what}: kept");
    }
}

// ── A conversion's destination ────────────────────────────────────────────
//
// A store an offline conversion is still writing - or left - is not opened,
// in any mode, and the refusal writes nothing.

#[tokio::test]
async fn an_unconcluded_conversion_is_not_opened_in_any_mode() {
    use crate::conversion_marker::{
        CONVERTED, CONVERTED_TMP, CONVERTING, Declared, Manifest, Security,
    };
    let declared = Manifest {
        converter: "test".into(),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security {
            auth: Declared::None,
            quotas: Declared::None,
        },
    };
    let undeclared = Manifest {
        security: Security {
            auth: Declared::None,
            quotas: Declared::Undeclared,
        },
        ..declared.clone()
    };
    // (state, markers written at the root, what the refusal says)
    type State = (&'static str, Vec<(&'static str, Vec<u8>)>, &'static str);
    let states: [State; 4] = [
        (
            "converting",
            vec![(CONVERTING, Vec::new())],
            "did not conclude",
        ),
        (
            "tmp",
            vec![(CONVERTED_TMP, declared.encode().unwrap())],
            "did not conclude",
        ),
        (
            "both",
            vec![
                (CONVERTING, Vec::new()),
                (CONVERTED, declared.encode().unwrap()),
            ],
            "did not conclude",
        ),
        (
            "undeclared",
            vec![(CONVERTED, undeclared.encode().unwrap())],
            "activation is blocked",
        ),
    ];
    for (state, markers, says) in states {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, "docs").await;
        for (name, bytes) in &markers {
            std::fs::write(d.path().join(name), bytes).unwrap();
        }
        let untouched = every_file(d.path());
        for read_only in [false, true] {
            let Err(e) = ShardSet::open_mode_with_workers(d.path(), SHARDS, read_only, TIER, 0)
            else {
                panic!("{state}: opened (read_only {read_only})");
            };
            assert!(e.to_string().contains(says), "{state}: {e}");
        }
        let changed = differences(&untouched, &every_file(d.path()));
        assert!(
            changed.is_empty(),
            "{state}: a refused open changed {changed:?}"
        );
    }
}

// ── A registered index the preflight cannot verify ────────────────────────
//
// The refusal comes before the open writes anything - layout, recovery,
// anything - whatever the path to the index looks like: a legacy entry is
// refused by its registry alone, and a registered index whose files cannot
// be checked is refused, not skipped.

#[tokio::test]
async fn a_legacy_entry_is_refused_even_without_its_directory() {
    let d = unpack_072();
    let dir = d.path().join("data");
    for shard in 0..SHARDS_072 {
        std::fs::remove_dir_all(dir.join(format!("shard-{shard}")).join("vindex-docs")).unwrap();
    }
    writable_open_refused(
        &dir,
        SHARDS_072,
        "0.7.2 without its index directories",
        LegacyForm::Rewritten,
    );
}

#[tokio::test]
async fn a_registered_index_without_its_directory_is_refused_before_any_write() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    std::fs::remove_dir_all(d.path().join("shard-1").join("vindex-docs")).unwrap();
    let untouched = every_file(d.path());
    let Err(e) = ShardSet::open(d.path(), SHARDS) else {
        panic!("a registered index without its directory opened");
    };
    assert!(e.to_string().contains("docs"), "{e}");
    let changed = differences(&untouched, &every_file(d.path()));
    assert!(changed.is_empty(), "a refused open changed {changed:?}");
}

#[tokio::test]
async fn an_index_whose_files_cannot_be_read_is_refused_before_any_write() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    // Its WAL swapped for a directory: it opens and cannot be read, for
    // every user.
    let wal = d
        .path()
        .join("shard-0")
        .join("vindex-docs")
        .join("delta.log");
    std::fs::remove_file(&wal).unwrap();
    std::fs::create_dir(&wal).unwrap();
    let untouched = every_file(d.path());
    let opened = ShardSet::open(d.path(), SHARDS);
    let Err(e) = opened else {
        panic!("an index whose files cannot be read opened");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::IsADirectory, "{e}");
    let changed = differences(&untouched, &every_file(d.path()));
    assert!(changed.is_empty(), "a refused open changed {changed:?}");
}

// ── One exclusion from the preflight to the open ──────────────────────────
//
// What the preflight judged is what the open opens: the shards' locks are
// taken before it and handed to the shards, never released in between.

#[tokio::test]
async fn a_busy_shard_leaves_a_store_without_its_layout_untouched() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    // A store from before the layout manifest: a writable open refuses it.
    std::fs::remove_file(d.path().join("LAYOUT")).unwrap();
    let held = skeg_platform::DirLock::acquire_exclusive(&d.path().join("shard-1")).unwrap();
    let untouched = every_file(d.path());
    let Err(e) = ShardSet::open(d.path(), SHARDS) else {
        panic!("opened a store another process holds");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::WouldBlock, "{e}");
    let changed = differences(&untouched, &every_file(d.path()));
    assert!(changed.is_empty(), "a refused open changed {changed:?}");
    // The refused open released the shards it had taken: once the other
    // holder lets go, the next open gets past the locks to the store's own
    // refusal (the old key space), and still changes nothing.
    drop(held);
    let Err(e) = ShardSet::open(d.path(), SHARDS) else {
        panic!("opened a store of the old key space for writing");
    };
    assert!(e.to_string().contains("key space"), "{e}");
    let changed = differences(&untouched, &every_file(d.path()));
    assert!(changed.is_empty(), "a refused open changed {changed:?}");
}

#[tokio::test]
async fn no_other_writer_gets_in_between_the_preflight_and_the_shards() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    let seen: std::sync::Arc<parking_lot::Mutex<Vec<String>>> = Default::default();
    let (dir, record) = (d.path().to_path_buf(), seen.clone());
    super::OPEN_PROBES.lock().push((
        d.path().to_path_buf(),
        Box::new(move || {
            let mut r = record.lock();
            for shard in 0..SHARDS {
                let lock =
                    skeg_platform::DirLock::acquire_exclusive(&dir.join(format!("shard-{shard}")));
                r.push(format!(
                    "lock shard-{shard}: {}",
                    lock.map_or_else(|e| format!("{:?}", e.kind()), |_| "taken".into())
                ));
            }
            let other = ShardSet::open(&dir, SHARDS);
            r.push(format!(
                "second open: {}",
                other.map_or_else(|e| format!("{:?}", e.kind()), |_| "opened".into())
            ));
        }),
    ));
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
    let seen = seen.lock().clone();
    assert_eq!(seen.len(), SHARDS + 1, "the probe ran: {seen:?}");
    for line in &seen {
        assert!(
            line.ends_with("WouldBlock"),
            "another writer got in: {seen:?}"
        );
    }
}

/// The lock a shard opens its value log under is the one the opener took
/// before the preflight: at the moment the shard is about to open, nobody
/// else can take it.
#[tokio::test]
async fn a_shard_opens_under_the_lock_the_preflight_held() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    let seen: std::sync::Arc<parking_lot::Mutex<Vec<String>>> = Default::default();
    for shard in 0..SHARDS {
        let (sdir, record) = (d.path().join(format!("shard-{shard}")), seen.clone());
        super::OPEN_PROBES.lock().push((
            sdir.clone(),
            Box::new(move || {
                let lock = skeg_platform::DirLock::acquire_exclusive(&sdir);
                record
                    .lock()
                    .push(lock.map_or_else(|e| format!("{:?}", e.kind()), |_| "taken".into()));
            }),
        ));
    }
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
    let seen = seen.lock().clone();
    assert_eq!(seen, vec!["WouldBlock".to_owned(); SHARDS], "{seen:?}");
}

/// No crash leaves a registered index without its directory, so an
/// unfinished catalogue operation naming it does not make that state one the
/// open may walk into: refused before any write, like any other damage.
#[tokio::test]
async fn an_unfinished_drop_does_not_excuse_a_missing_directory() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    crate::catalog_intent::record(d.path(), crate::catalog_intent::Op::Drop, "docs").unwrap();
    std::fs::remove_dir_all(d.path().join("shard-1").join("vindex-docs")).unwrap();
    let untouched = every_file(d.path());
    let Err(e) = ShardSet::open(d.path(), SHARDS) else {
        panic!("opened a store with a registered index missing its directory");
    };
    assert!(e.to_string().contains("is missing"), "{e}");
    let changed = differences(&untouched, &every_file(d.path()));
    assert!(changed.is_empty(), "a refused open changed {changed:?}");
}

/// An unfinished CREATE is the open's to undo: whatever a crash left of the
/// index's files - no directory, an empty delta log - is not a store to
/// refuse but an index the open removes. A DROP refused on every shard keeps
/// its index, so a missing directory there is damage, and refused.
#[tokio::test]
async fn an_unfinished_create_is_undone_whatever_a_crash_left_of_its_files() {
    type Left = (&'static str, fn(&Path));
    let lefts: [Left; 2] = [
        ("no directory", |d| {
            std::fs::remove_dir_all(d.join("shard-1").join("vindex-docs")).unwrap()
        }),
        ("an empty delta log", |d| {
            std::fs::write(d.join("shard-1").join("vindex-docs").join("delta.log"), b"").unwrap()
        }),
    ];
    for (left, make) in lefts {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, "docs").await;
        crate::catalog_intent::record(d.path(), crate::catalog_intent::Op::Create, "docs").unwrap();
        make(d.path());
        let s = ShardSet::open(d.path(), SHARDS).unwrap_or_else(|e| panic!("{left}: {e}"));
        s.shutdown().await.unwrap();
        for shard in 0..SHARDS {
            let names: Vec<String> = read_registry(&d.path().join(format!("shard-{shard}")))
                .unwrap()
                .into_iter()
                .map(|e| e.name)
                .collect();
            assert!(
                !names.contains(&"docs".to_owned()),
                "{left}: shard {shard} still names it"
            );
        }
    }
}

/// A shard directory that is a link - a shard on another disk - is a shard
/// like any other: locked before the store is judged, judged like the rest.
/// A legacy registry behind the link refuses the store; a healthy one opens
/// as it did, with the linked shard held from before the preflight.
#[tokio::test]
async fn a_linked_shard_is_locked_and_judged_like_the_others() {
    let elsewhere = TempDir::new().unwrap();
    let link = |root: &Path| {
        let moved = elsewhere.path().join(format!(
            "shard-1-of-{}",
            root.file_name().unwrap().to_string_lossy()
        ));
        std::fs::rename(root.join("shard-1"), &moved).unwrap();
        std::os::unix::fs::symlink(&moved, root.join("shard-1")).unwrap();
    };

    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    link(d.path());
    without_generations(d.path(), SHARDS, "docs");
    std::fs::remove_file(d.path().join("LAYOUT")).unwrap();
    // Only shard-1's registry is legacy: shard-0's is put back.
    let entries = read_registry(&d.path().join("shard-0")).unwrap();
    let rows: Vec<crate::shard::registry::RegistryRecord<'_>> = entries
        .iter()
        .map(|e| {
            (
                e.name.as_str(),
                e.dim,
                e.kind.unwrap_or(0),
                super::IndexGeneration::new(7),
                e.contract.as_ref(),
            )
        })
        .collect();
    write_registry(&d.path().join("shard-0"), &rows).unwrap();
    let untouched = every_file(elsewhere.path());
    let root_before = every_file(d.path());
    let Err(e) = ShardSet::open(d.path(), SHARDS) else {
        panic!("a legacy registry behind a linked shard opened for writing");
    };
    assert!(names(&e.to_string(), LegacyForm::Rewritten), "{e}");
    assert_eq!(
        differences(&untouched, &every_file(elsewhere.path())),
        Vec::<String>::new()
    );
    assert_eq!(
        differences(&root_before, &every_file(d.path())),
        Vec::<String>::new(),
        "LAYOUT or anything else written"
    );

    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    link(d.path());
    let seen: std::sync::Arc<parking_lot::Mutex<Option<String>>> = Default::default();
    let (shard1, record) = (d.path().join("shard-1"), seen.clone());
    super::OPEN_PROBES.lock().push((
        d.path().to_path_buf(),
        Box::new(move || {
            let r = skeg_platform::DirLock::acquire_exclusive(&shard1);
            *record.lock() = Some(r.map_or_else(|e| format!("{:?}", e.kind()), |_| "taken".into()));
        }),
    ));
    let s = ShardSet::open(d.path(), SHARDS).expect("a healthy store with a linked shard opens");
    assert_eq!(s.vget("docs", 1).await.unwrap(), Some(v(1)));
    s.shutdown().await.unwrap();
    assert_eq!(
        seen.lock().as_deref(),
        Some("WouldBlock"),
        "the linked shard was not held from the preflight"
    );
}

/// A conversion's destination is refused before the open takes any lock:
/// locking creates a shard's missing lock file, and an unconcluded
/// destination is not a store for the open to write into.
#[tokio::test]
async fn an_unconcluded_destination_gets_no_lock_file() {
    let d = TempDir::new().unwrap();
    std::fs::create_dir(d.path().join("shard-0")).unwrap();
    std::fs::write(d.path().join(crate::conversion_marker::CONVERTING), b"").unwrap();
    let untouched = every_file(d.path());
    let Err(e) = ShardSet::open(d.path(), 1) else {
        panic!("an unconcluded destination opened");
    };
    assert!(e.to_string().contains("did not conclude"), "{e}");
    assert_eq!(
        differences(&untouched, &every_file(d.path())),
        Vec::<String>::new(),
        "a lock file was made"
    );
}

// ── A catalogue that went missing ──────────────────────────────────────────

/// A shard whose registry is gone still holds its indexes' directories and
/// their payload blobs. Opened writable, it would serve none of them and
/// collect every blob as an orphan: the open is refused before anything is
/// written - and with the registry put back, every payload is still there.
/// On one shard as on all of them.
#[tokio::test]
async fn a_shard_without_its_registry_is_refused_before_any_write() {
    for missing in [vec![0usize, 1], vec![1]] {
        let d = TempDir::new().unwrap();
        made(d.path(), SHARDS, "docs").await;
        let held = |dir: &Path| {
            let dir = dir.to_path_buf();
            async move {
                let s = ShardSet::open(&dir, SHARDS).unwrap();
                let n = s.payload_blobs_held(0, "docs").await.unwrap();
                s.shutdown().await.unwrap();
                n
            }
        };
        let before = held(d.path()).await;
        assert_eq!(
            before, 40,
            "fixture: one blob per row written with a payload"
        );
        let registry = |shard: usize| {
            d.path()
                .join(format!("shard-{shard}"))
                .join(VINDEX_REGISTRY)
        };
        for &shard in &missing {
            std::fs::rename(registry(shard), registry(shard).with_extension("aside")).unwrap();
        }
        let files = every_file(d.path());
        let Err(e) = ShardSet::open(d.path(), SHARDS) else {
            panic!("{missing:?}: a store missing its registry opened for writing");
        };
        assert!(
            e.to_string().contains(VINDEX_REGISTRY) && e.to_string().contains("docs"),
            "{e}"
        );
        assert_eq!(
            differences(&files, &every_file(d.path())),
            Vec::<String>::new(),
            "{missing:?}: written before refusing"
        );
        for &shard in &missing {
            std::fs::rename(registry(shard).with_extension("aside"), registry(shard)).unwrap();
        }
        assert_eq!(held(d.path()).await, before, "{missing:?}: payloads lost");
    }
}

/// A shard with no registry and no index is a store with nothing in it yet:
/// it opens.
#[tokio::test]
async fn a_shard_with_no_registry_and_no_index_opens() {
    let d = TempDir::new().unwrap();
    ShardSet::open(d.path(), SHARDS)
        .unwrap()
        .shutdown()
        .await
        .unwrap();
    for shard in 0..SHARDS {
        let _ = std::fs::remove_file(
            d.path()
                .join(format!("shard-{shard}"))
                .join(VINDEX_REGISTRY),
        );
    }
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.vindex_create("docs", DIM, 1, 1).await.unwrap();
    s.shutdown().await.unwrap();
}

/// A create a crash cut short before any registry was written leaves the
/// index's directory and its intent: the open undoes it - directory
/// included, or the next open would find an index nothing catalogues - and
/// the store opens again after.
#[tokio::test]
async fn an_unfinished_first_create_is_undone_without_its_registry() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    for shard in 0..SHARDS {
        std::fs::remove_file(
            d.path()
                .join(format!("shard-{shard}"))
                .join(VINDEX_REGISTRY),
        )
        .unwrap();
    }
    crate::catalog_intent::record(d.path(), crate::catalog_intent::Op::Create, "docs").unwrap();
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
    for shard in 0..SHARDS {
        assert!(
            !d.path()
                .join(format!("shard-{shard}"))
                .join("vindex-docs")
                .exists(),
            "shard {shard}: left behind"
        );
    }
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
}

/// A drop refused on every shard leaves its index, and the open keeps it: its
/// files are judged like any other's. The preflight counts the shards on disk
/// and the open the store's; a directory beyond them would tell the two
/// apart, and the store is refused over it before anything is written.
#[tokio::test]
async fn a_settled_drop_is_judged_whatever_lies_beyond_the_shards() {
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    std::fs::create_dir(d.path().join(format!("shard-{SHARDS}"))).unwrap();
    crate::catalog_intent::record(d.path(), crate::catalog_intent::Op::Drop, "docs").unwrap();
    std::fs::remove_dir_all(d.path().join("shard-1").join("vindex-docs")).unwrap();
    let before = every_file(d.path());
    let Err(_) = ShardSet::open(d.path(), SHARDS) else {
        panic!("a kept index without its directory opened");
    };
    assert_eq!(
        differences(&before, &every_file(d.path())),
        Vec::<String>::new(),
        "written before refusing"
    );
}

/// A first create that fails its registry commit is undone: the shard that
/// wrote the directory removes it, since no catalogue names it, and the
/// store opens again. If the directory will not go, nothing adopts it: with
/// no registry on that shard, the next writable open is refused, naming it,
/// until it is dealt with by hand.
#[tokio::test]
async fn a_create_that_fails_its_first_registry_leaves_nothing_unresolved() {
    use crate::failpoint::{WriteFailpoint, arm_at, disarm_at};
    for dir_stays in [false, true] {
        let d = TempDir::new().unwrap();
        let s = ShardSet::open(d.path(), SHARDS).unwrap();
        let shard1 = d.path().join("shard-1");
        let blocked = shard1.join(format!("{VINDEX_REGISTRY}.tmp"));
        std::fs::create_dir(&blocked).unwrap();
        if dir_stays {
            arm_at(WriteFailpoint::DropDirRemove, "first-docs");
        }
        assert!(
            s.vindex_create("first-docs", DIM, 1, 1).await.is_err(),
            "the commit failed"
        );
        if dir_stays {
            disarm_at(WriteFailpoint::DropDirRemove, "first-docs");
        }
        assert!(
            crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
            "the undo is done"
        );
        s.shutdown().await.unwrap();
        std::fs::remove_dir(&blocked).unwrap();
        assert_eq!(
            shard1.join("vindex-first-docs").exists(),
            dir_stays,
            "dir_stays={dir_stays}"
        );
        match ShardSet::open(d.path(), SHARDS) {
            Ok(s) if !dir_stays => s.shutdown().await.unwrap(),
            Err(e) if dir_stays => assert!(e.to_string().contains("first-docs"), "{e}"),
            Ok(_) => panic!("an index directory nothing catalogues was opened over"),
            Err(e) => panic!("{e}"),
        }
    }
}

/// A registry whose rename published it but whose directory sync failed is
/// on disk all the same: a CREATE that hit that is not "not committed". Its
/// undo has to remove what the disk now records - entry and directory - and
/// the store opens again after, with no index nothing resolves.
#[tokio::test]
async fn a_create_whose_registry_is_published_but_not_certified_is_undone_on_disk() {
    use crate::failpoint::{WriteFailpoint, arm_at};
    let d = TempDir::new().unwrap();
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.vindex_create("keep", DIM, 1, 1).await.unwrap();
    let shard1 = d.path().join("shard-1");
    arm_at(
        WriteFailpoint::RegistryDirSync,
        &shard1.display().to_string(),
    );
    assert!(
        s.vindex_create("docs", DIM, 1, 1).await.is_err(),
        "the create reports the failure"
    );
    s.shutdown().await.unwrap();
    let s = ShardSet::open(d.path(), SHARDS)
        .unwrap_or_else(|e| panic!("the store no longer opens: {e}"));
    s.shutdown().await.unwrap();
    for shard in 0..SHARDS {
        let sdir = d.path().join(format!("shard-{shard}"));
        let names: Vec<String> = read_registry(&sdir)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert!(
            !names.contains(&"docs".to_owned()),
            "shard {shard} still lists the undone create"
        );
        assert!(
            names.contains(&"keep".to_owned()),
            "shard {shard} lost an index"
        );
        assert!(
            !sdir.join("vindex-docs").exists(),
            "shard {shard}: directory left"
        );
    }
}

/// The same failure in a DROP: the registry no longer lists the index, so
/// the process must not go on serving it, and the drop is not certified, so
/// its intent stays for the next open to finish.
#[tokio::test]
async fn a_drop_whose_registry_is_published_but_not_certified_stays_dropped() {
    use crate::failpoint::{WriteFailpoint, arm_at};
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    let shard1 = d.path().join("shard-1");
    arm_at(
        WriteFailpoint::RegistryDirSync,
        &shard1.display().to_string(),
    );
    let dropped = s.vindex_drop("docs", 0).await;
    assert!(dropped.is_err(), "an uncertified drop is reported");
    let listed = s
        .vindex_list()
        .await
        .unwrap()
        .into_iter()
        .any(|r| r.name == "docs");
    assert!(!listed, "the dropped index is still listed");
    for id in 0..50u64 {
        assert!(
            s.vget("docs", id).await.unwrap_or(None).is_none(),
            "row {id} of the dropped index is still served"
        );
    }
    assert!(
        !crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "the drop's intent is gone before it is certified"
    );
    s.shutdown().await.unwrap();
    let s = ShardSet::open(d.path(), SHARDS)
        .unwrap_or_else(|e| panic!("the store no longer opens: {e}"));
    s.shutdown().await.unwrap();
    for shard in 0..SHARDS {
        let sdir = d.path().join(format!("shard-{shard}"));
        let names: Vec<String> = read_registry(&sdir)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert!(
            !names.contains(&"docs".to_owned()),
            "shard {shard} lists the dropped index"
        );
        assert!(
            !sdir.join("vindex-docs").exists(),
            "shard {shard}: directory left"
        );
    }
    assert!(
        crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "the next open finished the drop"
    );
}

/// Resolving an unfinished create removes its directory; a removal that
/// fails is not a resolution. The open fails and the intent stays, so the
/// directory is never left without the record that explains it; once the
/// fault is gone, the next open finishes the job.
#[tokio::test]
async fn a_resolution_that_cannot_remove_the_directory_keeps_its_intent() {
    use crate::failpoint::{WriteFailpoint, arm_at, disarm_at};
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "unfinished").await;
    for shard in 0..SHARDS {
        std::fs::remove_file(
            d.path()
                .join(format!("shard-{shard}"))
                .join(VINDEX_REGISTRY),
        )
        .unwrap();
    }
    crate::catalog_intent::record(d.path(), crate::catalog_intent::Op::Create, "unfinished")
        .unwrap();
    arm_at(WriteFailpoint::DropDirRemove, "unfinished");
    let opened = ShardSet::open(d.path(), SHARDS);
    disarm_at(WriteFailpoint::DropDirRemove, "unfinished");
    match opened {
        Ok(s) => {
            s.shutdown().await.unwrap();
            panic!("opened with the directory of an unfinished create not removed");
        }
        Err(e) => assert!(e.to_string().contains("unfinished"), "{e}"),
    }
    assert!(
        !crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "the intent was dropped"
    );
    let s = ShardSet::open(d.path(), SHARDS).unwrap_or_else(|e| panic!("{e}"));
    s.shutdown().await.unwrap();
    for shard in 0..SHARDS {
        assert!(
            !d.path()
                .join(format!("shard-{shard}"))
                .join("vindex-unfinished")
                .exists(),
            "shard {shard}"
        );
    }
    assert!(crate::catalog_intent::pending(d.path()).unwrap().is_empty());
}

/// A drop whose registry was published but not certified leaves its intent;
/// the next open finishes it - and finishing includes certifying: the
/// registry no longer naming the index is what the uncertified rename left,
/// not proof that it is durable. The shard's directory is synced by the
/// resolution whether or not the entry was still there.
#[tokio::test]
async fn resolving_a_drop_the_registry_already_omits_certifies_it() {
    use crate::failpoint::{WriteFailpoint, arm_at};
    use std::os::unix::fs::MetadataExt;
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "certify").await;
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    let shard1 = d.path().join("shard-1");
    arm_at(
        WriteFailpoint::RegistryDirSync,
        &shard1.display().to_string(),
    );
    assert!(
        s.vindex_drop("certify", 0).await.is_err(),
        "fixture: an uncertified drop"
    );
    s.shutdown().await.unwrap();
    let names: Vec<String> = read_registry(&shard1)
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert!(
        !names.contains(&"certify".to_owned()),
        "fixture: the published registry omits it"
    );
    assert!(
        !crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "fixture: the intent stays"
    );
    let m = std::fs::metadata(&shard1).unwrap();
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
    // Within the resolution itself: the open syncs the shard directory
    // elsewhere too, which would certify by coincidence of order.
    let (from, to) = super::recovery::CERTIFIED
        .lock()
        .iter()
        .find(|(dir, name, ..)| *dir == shard1 && name == "certify")
        .map(|(_, _, from, to)| (*from, *to))
        .expect("the resolution ran on shard-1");
    let id = [(m.dev(), m.ino())];
    let synced = skeg_platform::sync_log::since(from, &id).len()
        - skeg_platform::sync_log::since(to, &id).len();
    assert!(
        synced > 0,
        "the resolution finished the drop without syncing the shard directory the rename was left in"
    );
    assert!(crate::catalog_intent::pending(d.path()).unwrap().is_empty());
}

/// A second DROP of a name whose first DROP was published but not
/// certified: the name is gone from the catalogue, so the shard answers "not
/// found" - and the coordinator then clears the intent. That intent is the
/// debt of certifying the registry; it may only go once the shard directory
/// has been synced, here, by this drop.
#[tokio::test]
async fn a_retried_drop_certifies_before_its_intent_goes() {
    use crate::failpoint::{WriteFailpoint, arm_at};
    use std::os::unix::fs::MetadataExt;
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "retried").await;
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    let shard1 = d.path().join("shard-1");
    arm_at(
        WriteFailpoint::RegistryDirSync,
        &shard1.display().to_string(),
    );
    assert!(
        s.vindex_drop("retried", 0).await.is_err(),
        "fixture: an uncertified drop"
    );
    assert!(
        !crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "fixture: its intent stays"
    );
    let m = std::fs::metadata(&shard1).unwrap();
    let id = [(m.dev(), m.ino())];
    let mark = skeg_platform::sync_log::mark();
    let retried = s.vindex_drop("retried", 0).await;
    let synced = !skeg_platform::sync_log::since(mark, &id).is_empty();
    let pending = !crate::catalog_intent::pending(d.path()).unwrap().is_empty();
    assert!(
        synced || pending,
        "the intent went with the registry of shard-1 never certified"
    );
    assert!(synced, "the retry did not certify shard-1's registry");
    assert!(
        matches!(retried, Err(super::ShardError::NotFound { .. })),
        "the retry: {retried:?}"
    );
    assert!(!pending, "certified, and the intent is still there");
    s.shutdown().await.unwrap();
}

/// The same, with the certifying sync failing every time: the retry cannot
/// certify, so it fails and the intent stays; once the fault is gone, the
/// next open certifies and clears it.
#[tokio::test]
async fn a_retried_drop_that_cannot_certify_keeps_its_intent() {
    use crate::failpoint::{WriteFailpoint, arm_at, disarm_at};
    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "stuck").await;
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    let key = d.path().join("shard-1").display().to_string();
    arm_at(WriteFailpoint::RegistryDirSyncPersistent, &key);
    assert!(
        s.vindex_drop("stuck", 0).await.is_err(),
        "fixture: an uncertified drop"
    );
    let retried = s.vindex_drop("stuck", 0).await;
    assert!(
        matches!(retried, Err(ref e) if !matches!(e, super::ShardError::NotFound { .. })),
        "a retry that cannot certify must be a storage error, not success or not-found: {retried:?}"
    );
    assert!(
        !crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "the intent went uncertified"
    );
    s.shutdown().await.unwrap();
    disarm_at(WriteFailpoint::RegistryDirSyncPersistent, &key);
    let s = ShardSet::open(d.path(), SHARDS).unwrap();
    s.shutdown().await.unwrap();
    assert!(
        crate::catalog_intent::pending(d.path()).unwrap().is_empty(),
        "the next open did not finish it"
    );
}

// ── The remedy by form ────────────────────────────────────────────────────
//
// `skeg convert` reads only the layout 0.7 wrote. A copy names it as the
// remedy only in that layout; a copy a 0.8 build wrote into, and one whose
// log records no versions, name loading the rows from their source.

/// The form a copy opened from `vdir` under `generation` refuses a write with,
/// and the incarnation it answers with.
fn copy_form(vdir: &Path, generation: super::IndexGeneration) -> (LegacyForm, super::Incarnation) {
    let idx = skeg_vector::DiskVamanaIndex::open_with_tier_full_read_only(vdir, TIER, false, false)
        .unwrap();
    let entry = super::Vindex::new_at(
        super::VectorBackend::Disk(Box::new(idx)),
        4,
        generation,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    );
    let Err(super::ShardError::IndexNeedsConversion { form, .. }) = entry.writable("docs") else {
        panic!(
            "{}: a copy that takes no write was writable",
            vdir.display()
        );
    };
    (form, entry.identity().incarnation)
}

#[tokio::test]
async fn a_copy_names_the_conversion_only_in_the_layout_07_wrote() {
    let d = unpack_072();
    let vdir = d.path().join("data").join("shard-0").join("vindex-docs");
    assert!(
        !vdir.join("CURRENT").exists() && !skeg_vector::delta_log_records_versions(&vdir).unwrap(),
        "the fixture"
    );
    assert_eq!(
        copy_form(&vdir, super::IndexGeneration::LEGACY),
        (
            LegacyForm::Of07,
            super::Incarnation::LegacyUnknown(LegacyForm::Of07)
        )
    );

    let d = TempDir::new().unwrap();
    made(d.path(), SHARDS, "docs").await;
    let vdir = d.path().join("shard-0").join("vindex-docs");
    assert!(
        vdir.join("CURRENT").exists(),
        "the fixture folds into a generation slot"
    );
    assert_eq!(
        copy_form(&vdir, super::IndexGeneration::LEGACY),
        (
            LegacyForm::Rewritten,
            super::Incarnation::LegacyUnknown(LegacyForm::Rewritten)
        )
    );

    with_log(d.path(), SHARDS, "docs", Some(b"SKWL\x02"));
    let (form, _) = copy_form(&vdir, super::IndexGeneration::new(7));
    assert_eq!(form, LegacyForm::Unversioned);
}

/// A store 0.7.2 wrote, served read-only: its copies name no incarnation and
/// every one is in the layout 0.7 wrote, so the check and a search's refusal
/// both name `skeg convert`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copies_written_by_072_name_the_conversion() {
    let d = unpack_072();
    let dir = d.path().join("data");
    let s = ShardSet::open_mode_with_workers(&dir, SHARDS_072, true, TIER, 1).unwrap();
    let report = s.check("docs").await.unwrap();
    assert!(
        report.iter().any(|l| l.contains(super::convert_remedy!())),
        "{report:?}"
    );
    assert!(
        report.iter().all(|l| !l.contains(super::legacy_remedy!())),
        "{report:?}"
    );
    let refused = s
        .vsearch_with_probe("docs", vec![1.0, 0.0, 0.5, 0.5], 5, 0, 0, false, None, 1)
        .await;
    match refused {
        Err(
            e @ super::ShardError::IndexPredatesGenerations {
                convertible: true, ..
            },
        ) => {
            assert!(e.to_string().contains(super::convert_remedy!()), "{e}");
        }
        other => panic!("{other:?}"),
    }
    s.shutdown().await.unwrap();
}
