// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What reading the source decides, one branch at a time, on stores built
//! byte by byte: each undecided case named as the run names it.

use std::path::Path;

use super::*;
use crate::convert::diagnostics::{EXAMPLES, Undecided};
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};

const N: usize = 3;
const T: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
const OTHER: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;

fn name() -> String {
    let hex: String = T.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect();
    format!("{hex}::docs")
}

/// Rows `ids`, each on the shard its id reaches.
fn on_their_shards(ids: &[u64]) -> Vec<Vec<(u64, Vec<f32>)>> {
    let mut shards = vec![Vec::new(); N];
    for &id in ids {
        shards[shard_for(&id.to_le_bytes(), N)].push((id, vec![id as f32, 0.0, 0.0, 0.0]));
    }
    shards
}

/// The 0.7 key of row `id`'s payload under `tenant`.
fn blob(tenant: u128, id: u64) -> Vec<u8> {
    let key = test_store::payload_key(&name(), id);
    [&tenant.to_le_bytes()[..], &key[16..]].concat()
}

/// The source as the conversion reads it and as its reference does: the
/// same verdict, the same set of undecided lines, the same content.
async fn reads_as_its_reference(root: &Path) {
    let locks = lock_reopened(root).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let read = read_source(
        &locks,
        &crate::convert::budget::test_budget(),
        scratch.path(),
    )
    .await
    .unwrap();
    let reference = reference::read_source(&locks).await.unwrap();
    match (read, reference) {
        (Ok(a), Ok(b)) => assert!(
            a == b,
            "{}: the content differs from the reference's",
            root.display()
        ),
        (Err(report), Err(lines)) => {
            // Every kind counted as the reference's lines count it, by an
            // oracle of their text alone.
            let mut want: BTreeMap<Undecided, u64> = BTreeMap::new();
            for l in &lines {
                *want.entry(kind_of(l)).or_default() += 1;
            }
            for k in Undecided::ALL {
                assert_eq!(
                    report.count(k),
                    want.get(&k).copied().unwrap_or(0),
                    "{}: {k:?} counted otherwise",
                    root.display()
                );
            }
            assert_eq!(report.total(), lines.len() as u64, "{}", root.display());
            let examples: BTreeSet<&String> = report.examples().iter().collect();
            let reference: BTreeSet<&String> = lines.iter().collect();
            assert!(
                examples.is_subset(&reference),
                "{}: an example the reference does not say: {examples:?}",
                root.display()
            );
            if lines.len() <= EXAMPLES {
                assert_eq!(
                    examples,
                    reference,
                    "{}: undecided otherwise than the reference",
                    root.display()
                );
            }
        }
        (Ok(_), Err(_)) => panic!(
            "{}: decided where the reference is undecided",
            root.display()
        ),
        (Err(r), Ok(_)) => panic!(
            "{}: undecided where the reference decides: {:?}",
            root.display(),
            r.lines()
        ),
    }
}

/// The kind of one of the reference's undecided lines, by its text: an
/// oracle of the counts that owes nothing to the product's records.
fn kind_of(line: &str) -> Undecided {
    use Undecided::*;
    let has = |p: &str| line.contains(p);
    if has(": VersionOrder: ") {
        VersionOrder
    } else if has("router-") && has(".bin") {
        RouterDamage
    } else if has("names no tenant") {
        IndexWithoutTenant
    } else if has(" has dim ") && has(" elsewhere") {
        IndexOfTwoDims
    } else if has(" has kind ") && has(" elsewhere") {
        IndexOfTwoKinds
    } else if has(" has generation ") && has(" elsewhere") {
        IndexOfTwoGenerations
    } else if has("is a routed current index") {
        RoutedCurrentIndex
    } else if has("where no read of it goes") {
        RowOffShard
    } else if has("where no write of it goes") {
        TombstoneOffShard
    } else if has("copies of row") && has(" differ (") {
        RoutedCopiesDiffer
    } else if has("the value log is") {
        ValueLogNotIntact
    } else if has("at generation zero") {
        BlobAtGenerationZero
    } else if has("holds a payload of row") && has("under tenant") {
        BlobOfAnotherTenant
    } else if has("an orphan blob") {
        OrphanBlob
    } else if has("which no index of the source has") {
        BlobOfNoIndexGeneration
    } else if has("0.7 payload key") {
        LegacyKeyOfCurrentIndex
    } else if has("keyed like the payload") && has("under tenant") {
        LegacyBlobOfAnotherTenant
    } else if has("holds no copy of row") {
        LegacyBlobWithoutCopy
    } else if has("which is not live") {
        LegacyBlobOfNoLiveRow
    } else if has("payload-shaped record") {
        PayloadShapedUnreached
    } else if has("no GET reaches") {
        RecordUnreached
    } else if has("payloads of row") && has("differ between its copies") {
        RoutedPayloadsDiffer
    } else if has("the log declares the payload") {
        DeclaredBlobMissing
    } else if has("the log clears the payload") {
        ClearedBlobHeld
    } else if line.split(": ").nth(1).is_some_and(|k| {
        k.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && k.chars().all(|c| c.is_ascii_alphanumeric())
    }) {
        IndexDamage
    } else {
        panic!("a reference line no kind names: {line}")
    }
}

/// What the run leaves undecided; it must be INCOMPLETE.
async fn undecided(root: &Path) -> Vec<String> {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    test_store::ensure_logs(root, N).await;
    reads_as_its_reference(root).await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(root).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    match convert(
        &locks,
        &dest,
        PrefixedKeys::Tenant,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap()
    {
        Converted::Incomplete(why) => why.examples,
        other => panic!("not left undecided: {other:?}"),
    }
}

fn names(why: &[String], all: &[&str]) -> bool {
    why.iter().any(|w| all.iter().all(|p| w.contains(p)))
}

/// The fixture's reopen waits for a lock on its way out: a store held when
/// it looks is let go by its own first refusal, and the reading goes on.
#[tokio::test(flavor = "multi_thread")]
async fn the_fixtures_reopen_waits_for_a_lock_on_its_way_out() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&[1]),
        }],
    );
    test_store::ensure_logs(src.path(), N).await;
    let held = lock_reopened(src.path()).unwrap();
    crate::convert::SHARD_BUSY
        .lock()
        .push((src.path().to_path_buf(), Box::new(move || drop(held))));
    reads_as_its_reference(src.path()).await;
    assert!(
        crate::convert::SHARD_BUSY
            .lock()
            .iter()
            .all(|(r, _)| r != src.path()),
        "the store was never found held"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_row_on_a_shard_no_read_of_it_reaches_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); N];
    let wrong = (shard_for(&1u64.to_le_bytes(), N) + 1) % N;
    shards[wrong].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards,
        }],
    );
    let why = undecided(src.path()).await;
    assert!(
        names(
            &why,
            &[
                "row 1 of",
                &format!("is on shard-{wrong}, where no read of it goes")
            ]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_under_another_tenant_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&[1]),
        }],
    );
    test_store::put(
        src.path(),
        shard_for(&1u64.to_le_bytes(), N),
        &[(blob(OTHER, 1), b"p".to_vec())],
    )
    .await;
    let why = undecided(src.path()).await;
    assert!(
        names(
            &why,
            &[
                "keyed like the payload of row 1 of",
                &format!("under tenant {OTHER:#x}")
            ]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_of_a_row_not_live_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&[1]),
        }],
    );
    test_store::put(
        src.path(),
        shard_for(&2u64.to_le_bytes(), N),
        &[(blob(T, 2), b"p".to_vec())],
    )
    .await;
    let why = undecided(src.path()).await;
    assert!(
        names(
            &why,
            &[
                "keyed like the payload of row 2 of",
                "which is not live: a stale blob or a user's record"
            ]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_shaped_record_no_read_reaches_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&[1]),
        }],
    );
    let key = blob(T, 1);
    let (row, get) = (shard_for(&1u64.to_le_bytes(), N), shard_for(&key, N));
    let nowhere = (0..N)
        .find(|s| *s != row && *s != get)
        .expect("three shards");
    test_store::put(src.path(), nowhere, &[(key, b"p".to_vec())]).await;
    let why = undecided(src.path()).await;
    assert!(
        names(
            &why,
            &[
                &format!("shard-{nowhere} holds a payload-shaped record of"),
                " 1 no read reaches"
            ]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_index_of_two_kinds_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&[1, 2, 3]),
        }],
    );
    // Shard-1's registry gives the index another kind: the byte after its dim.
    let reg = src.path().join("shard-1").join("vindexes.registry");
    let mut bytes = std::fs::read(&reg).unwrap();
    let kind_at = 4 + 4 + 2 + name().len() + 4;
    bytes[kind_at] = 0;
    std::fs::write(&reg, bytes).unwrap();
    let why = undecided(src.path()).await;
    assert!(
        names(&why, &[&format!("index {} has kind", name()), "on shard-1"]),
        "{why:?}"
    );
}

const MIXED: usize = 8;

/// The mixed store unpacked, and its `M-ab` data.
fn mixed() -> (tempfile::TempDir, std::path::PathBuf) {
    let d = tempfile::TempDir::new().unwrap();
    let tgz = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/store-0.8pre-mixed.tgz");
    assert!(
        std::process::Command::new("tar")
            .arg("-xzf")
            .arg(tgz)
            .arg("-C")
            .arg(d.path())
            .status()
            .unwrap()
            .success()
    );
    let data = d.path().join("M-ab").join("data");
    (d, data)
}

/// `fresh` as the source reads it: its generation, dim, and every live
/// row's version.
async fn fresh(data: &Path) -> (u128, u32, BTreeMap<u64, u64>) {
    let locks = lock_reopened(data).unwrap();
    let content = reference::read_source(&locks).await.unwrap().unwrap();
    let ix = &content.indexes["fresh"];
    (ix.generation, ix.dim, ix.versions.clone())
}

/// What the run leaves undecided on the mixed store; it must be INCOMPLETE.
async fn mixed_undecided(data: &Path) -> Vec<String> {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    reads_as_its_reference(data).await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(data).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    match convert(
        &locks,
        &dest,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    .unwrap()
    {
        Converted::Incomplete(why) => why.examples,
        other => panic!("not left undecided: {other:?}"),
    }
}

/// A V3 insert of row `id` at `version`: op 0, id, version, the payload's
/// reference - 2 and the blob's version, or 1 for cleared - the vector,
/// crc32c.
fn v3_insert(id: u64, version: u64, dim: u32, blob: Option<u64>) -> Vec<u8> {
    let mut rec = vec![0u8];
    rec.extend_from_slice(&id.to_le_bytes());
    rec.extend_from_slice(&version.to_le_bytes());
    match blob {
        Some(v) => {
            rec.push(2);
            rec.extend_from_slice(&v.to_le_bytes());
        }
        None => rec.push(1),
    }
    for _ in 0..dim {
        rec.extend_from_slice(&1.0f32.to_le_bytes());
    }
    let crc = crc32c::crc32c(&rec);
    rec.extend_from_slice(&crc.to_le_bytes());
    rec
}

/// A V3 delete of row `id` at `version`: op 1, id, version, crc32c.
fn v3_delete(id: u64, version: u64) -> Vec<u8> {
    let mut rec = vec![1u8];
    rec.extend_from_slice(&id.to_le_bytes());
    rec.extend_from_slice(&version.to_le_bytes());
    let crc = crc32c::crc32c(&rec);
    rec.extend_from_slice(&crc.to_le_bytes());
    rec
}

/// `rec` appended to `fresh`'s log on `shard`.
fn append_v3(data: &Path, shard: usize, rec: &[u8]) {
    let log = data
        .join(format!("shard-{shard}"))
        .join("vindex-fresh")
        .join("delta.log");
    let mut bytes = std::fs::read(&log).unwrap();
    assert!(bytes.starts_with(b"SKWL\x03"), "a V3 log");
    bytes.extend_from_slice(rec);
    std::fs::write(&log, bytes).unwrap();
}

/// An id no row of `fresh` has whose shard is not `shard`, and the version
/// after every one the index gave.
fn elsewhere(versions: &BTreeMap<u64, u64>, shard: usize) -> (u64, u64) {
    let id = (1_000_000u64..)
        .find(|id| !versions.contains_key(id) && shard_for(&id.to_le_bytes(), MIXED) != shard)
        .unwrap();
    (id, versions.values().max().copied().unwrap_or(0) + 1)
}

fn v2(tenant: u128, generation: u128, id: u64, version: u64) -> Vec<u8> {
    crate::shard::payload_blob_key(
        tenant,
        crate::shard::IndexGeneration::new(generation),
        "fresh",
        id,
        version,
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_under_another_tenant_is_undecided() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    test_store::put(
        &data,
        shard_for(&id.to_le_bytes(), MIXED),
        &[(v2(OTHER, generation, id, version), b"p".to_vec())],
    )
    .await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!(
                "a payload of row {id} of fresh under tenant {OTHER:#x}"
            )]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_at_a_version_not_live_is_an_orphan() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    test_store::put(
        &data,
        shard_for(&id.to_le_bytes(), MIXED),
        &[(v2(0, generation, id, version + 5), b"p".to_vec())],
    )
    .await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[
                &format!("payload of row {id} of fresh at version {}", version + 5),
                "an orphan blob"
            ]
        ),
        "{why:?}"
    );
}

/// A generation ignored, on the product path, with no second read: a
/// payload of the row's live version on the row's own shard, at a generation
/// no index has. The verdict leaves it undecided; a verdict that took it for
/// the row's payload would be found out by the verification, the run an
/// error - never VERIFIED.
#[tokio::test(flavor = "multi_thread")]
async fn a_payload_of_another_generation_on_its_rows_shard_never_verifies() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    let other = generation ^ 0x5eed;
    test_store::put(
        &data,
        shard_for(&id.to_le_bytes(), MIXED),
        &[(v2(0, other, id, version), b"p".to_vec())],
    )
    .await;
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(&data).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    match convert(
        &locks,
        &dest,
        PrefixedKeys::Undeclared,
        &crate::convert::budget::test_budget(),
    )
    .await
    {
        Ok(Converted::Incomplete(why)) => {
            assert!(
                names(
                    &why.examples,
                    &[
                        &format!("row {id} of fresh for generation {other:#x}"),
                        "which no index of the source has"
                    ]
                ),
                "{why:?}"
            );
        }
        other => panic!("not left undecided: {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_of_a_generation_no_index_has_is_undecided() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    let other = generation ^ 0x5eed;
    test_store::put_routed(&data, MIXED, &[(v2(0, other, id, version), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[
                &format!("row {id} of fresh for generation {other:#x}"),
                "which no index of the source has"
            ]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_0_7_payload_key_of_a_current_index_is_undecided() {
    let (_d, data) = mixed();
    let (_, _, versions) = fresh(&data).await;
    let &id = versions.keys().next().unwrap();
    test_store::put_routed(
        &data,
        MIXED,
        &[(test_store::payload_key("fresh", id), b"p".to_vec())],
    )
    .await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!(
                "a 0.7 payload key of row {id} of fresh, a current index"
            )]
        ),
        "{why:?}"
    );
}

/// A new row of `fresh` whose log record clears its payload, and a blob at
/// its version all the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_blob_where_the_log_clears_the_payload_is_undecided() {
    let (_d, data) = mixed();
    let (generation, dim, versions) = fresh(&data).await;
    // An id no row has, past every version the index gave.
    let id = (1_000_000u64..)
        .find(|id| !versions.contains_key(id))
        .unwrap();
    let version = versions.values().max().copied().unwrap_or(0);
    let shard = shard_for(&id.to_le_bytes(), MIXED);
    append_v3(&data, shard, &v3_insert(id, version + 1, dim, None));
    test_store::put(
        &data,
        shard,
        &[(v2(0, generation, id, version + 1), b"p".to_vec())],
    )
    .await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!("the log clears the payload of row {id} of fresh")]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_routed_current_index_is_undecided() {
    let (_d, data) = mixed();
    let (_, dim, _) = fresh(&data).await;
    std::fs::write(
        data.join("router-fresh.bin"),
        test_store::router_v1(MIXED as u32, dim, 1, &vec![0.0; MIXED * dim as usize]),
    )
    .unwrap();
    let why = mixed_undecided(&data).await;
    assert!(
        names(&why, &["index fresh is a routed current index"]),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_row_on_a_shard_no_read_of_it_reaches_is_undecided() {
    let (_d, data) = mixed();
    let (_, dim, versions) = fresh(&data).await;
    let (id, version) = elsewhere(&versions, 2);
    append_v3(&data, 2, &v3_insert(id, version, dim, None));
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!(
                "row {id} of fresh is on shard-2, where no read of it goes"
            )]
        ),
        "{why:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_tombstone_on_a_shard_no_write_of_it_reaches_is_undecided() {
    let (_d, data) = mixed();
    let (_, _, versions) = fresh(&data).await;
    let (id, version) = elsewhere(&versions, 2);
    append_v3(&data, 2, &v3_delete(id, version));
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!(
                "a tombstone of {id} of fresh is on shard-2, where no write of it goes"
            )]
        ),
        "{why:?}"
    );
}

/// Shard-3's registry gives `fresh` another generation than every other.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_of_two_generations_is_undecided() {
    let (_d, data) = mixed();
    let file = data.join("shard-3").join("vindexes.registry");
    let (reg, defects) = source072::decode_registry(Path::new("r"), &std::fs::read(&file).unwrap());
    assert!(defects.is_empty());
    let mut b = b"SVI3".to_vec();
    b.extend_from_slice(&(reg.entries.len() as u32).to_le_bytes());
    for e in &reg.entries {
        b.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
        b.extend_from_slice(e.name.as_bytes());
        b.extend_from_slice(&e.dim.to_le_bytes());
        b.push(e.kind.unwrap());
        let generation = if e.name == "fresh" {
            e.generation ^ 1
        } else {
            e.generation
        };
        b.extend_from_slice(&generation.to_le_bytes());
    }
    std::fs::write(&file, b).unwrap();
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &["index fresh has generation", "on shard-3", "elsewhere"]
        ),
        "{why:?}"
    );
}

/// Every file under `root` and a checksum of its bytes.
fn tree(root: &Path) -> BTreeMap<std::path::PathBuf, u32> {
    let mut files = BTreeMap::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
            } else {
                files.insert(p.clone(), crc32c::crc32c(&std::fs::read(&p).unwrap()));
            }
        }
    }
    files
}

/// A current row off its shard whose log record names a blob: undecided,
/// never a failure, whether the blob is there or not - the source as it
/// was, and the destination still a conversion no ordinary open activates.
#[tokio::test(flavor = "multi_thread")]
async fn a_current_row_off_its_shard_naming_a_blob_is_undecided() {
    for blob in [false, true] {
        let (_d, data) = mixed();
        let (generation, dim, versions) = fresh(&data).await;
        let (id, version) = elsewhere(&versions, 2);
        append_v3(&data, 2, &v3_insert(id, version, dim, Some(version)));
        if blob {
            test_store::put(
                &data,
                shard_for(&id.to_le_bytes(), MIXED),
                &[(v2(0, generation, id, version), b"p".to_vec())],
            )
            .await;
        }
        reads_as_its_reference(&data).await;
        let before = tree(&data);
        let _one_destination = crate::convert::DESTINATIONS.lock().await;
        let out = tempfile::TempDir::new().unwrap();
        let locks = lock_reopened(&data).unwrap();
        let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
        let outcome = convert(
            &locks,
            &dest,
            PrefixedKeys::Undeclared,
            &crate::convert::budget::test_budget(),
        )
        .await
        .unwrap();
        let Converted::Incomplete(why) = outcome else {
            panic!("blob {blob}: not left undecided: {outcome:?}")
        };
        assert!(
            names(
                &why.examples,
                &[&format!(
                    "row {id} of fresh is on shard-2, where no read of it goes"
                )]
            ),
            "blob {blob}: {why:?}"
        );
        drop(locks);
        assert_eq!(tree(&data), before, "blob {blob}: the source changed");
        assert!(
            dest.path()
                .join(crate::conversion_marker::CONVERTING)
                .exists(),
            "blob {blob}: no longer a conversion in progress"
        );
        assert!(
            ShardSet::open(dest.path(), MIXED).is_err(),
            "blob {blob}: an ordinary open activated the destination"
        );
    }
}

/// Every qualified store, as it is - decided or not - reads as its
/// reference reads it.
#[tokio::test(flavor = "multi_thread")]
async fn every_qualified_store_reads_as_its_reference() {
    let fixture = |name: &str| {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    };
    let (mut roots, mut kept) = (Vec::new(), Vec::new());
    for tgz in [
        "store-0.7.2.tgz",
        "store-0.7.2-history.tgz",
        "store-0.7.0-history.tgz",
        "store-0.7.2-tenants.tgz",
        "store-0.8pre-mixed.tgz",
    ] {
        let d = tempfile::TempDir::new().unwrap();
        assert!(
            std::process::Command::new("tar")
                .arg("-xzf")
                .arg(fixture(tgz))
                .arg("-C")
                .arg(d.path())
                .status()
                .unwrap()
                .success()
        );
        if tgz.contains("mixed") {
            for variant in ["M-ab", "M-c", "M-d"] {
                roots.push(d.path().join(variant).join("data"));
            }
        } else {
            roots.push(d.path().join("data"));
        }
        kept.push(d);
    }
    assert_eq!(roots.len(), 7);
    for root in &roots {
        reads_as_its_reference(root).await;
    }
}

/// A run newer than `fresh`'s base on shard-0 holding its rows at an older
/// version: the index's replay out of order, that index undecided - as the
/// whole read's replay leaves it - and the rest of the source still read.
#[tokio::test(flavor = "multi_thread")]
async fn a_newer_run_holding_an_older_version_leaves_its_index_undecided() {
    let (_d, data) = mixed();
    let index = data.join("shard-0").join("vindex-fresh");
    let run = index.join("run-1");
    std::fs::create_dir(&run).unwrap();
    for f in ["graph.vmn", "vectors.bin", "versions.bin"] {
        std::fs::copy(index.join("g1").join(f), run.join(f)).unwrap();
    }
    let versions = std::fs::read(run.join("versions.bin")).unwrap();
    assert!(
        versions
            .chunks_exact(8)
            .any(|v| u64::from_le_bytes(v.try_into().unwrap()) > 0),
        "the base holds a version past zero"
    );
    std::fs::write(run.join("versions.bin"), vec![0u8; versions.len()]).unwrap();
    std::fs::write(run.join("run.ok"), b"").unwrap();
    let why = mixed_undecided(&data).await;
    assert!(
        names(&why, &["shard-0", "VersionOrder", "over an older layer's"]),
        "{why:?}"
    );
}

/// A row of `fresh` live on its own shard, and a copy of it off its shard
/// whose log names another blob: the copy is undecided, and what it names
/// is not taken for the row's own payload.
#[tokio::test(flavor = "multi_thread")]
async fn a_copy_off_its_shard_names_nothing_for_the_row_on_its_own() {
    let (_d, data) = mixed();
    let (_, dim, versions) = fresh(&data).await;
    let (&id, &version) = versions
        .iter()
        .find(|(id, _)| shard_for(&id.to_le_bytes(), MIXED) == 0)
        .expect("a row on shard-0");
    let wrong = MIXED - 1;
    append_v3(
        &data,
        wrong,
        &v3_insert(id, version, dim, Some(version + 7)),
    );
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!(
                "row {id} of fresh is on shard-{wrong}, where no read of it goes"
            )]
        ),
        "{why:?}"
    );
    assert!(
        !names(&why, &[&format!("payload of row {id} of fresh")]),
        "the copy off its shard spoke for the row: {why:?}"
    );
}

/// The source at `root` read on this thread under `budget`: the outcome,
/// the heap's peak over the read, and the credit's.
fn read_measured(
    root: &Path,
    budget: &Budget,
) -> (
    io::Result<Result<SourceContent, crate::convert::diagnostics::Report>>,
    u64,
    u64,
) {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(test_store::ensure_logs(root, N));
    let locks = lock_reopened(root).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let before = live_bytes();
    reset_peak();
    let read = rt.block_on(read_source(&locks, budget, scratch.path()));
    let heap = u64::try_from(peak_bytes() - before).unwrap();
    (read, heap, budget.peak())
}

/// A registry giving the index a dim its base does not have - wide past
/// anything the budget holds: damage, found before a row of that width is
/// made; the heap within the credit throughout.
#[test]
fn a_poisoned_dim_is_damage_and_no_row_of_it_is_made() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&[1, 2, 3]),
        }],
    );
    let dim_at = 4 + 4 + 2 + name().len();
    for s in 0..N {
        let reg = src
            .path()
            .join(format!("shard-{s}"))
            .join("vindexes.registry");
        let mut bytes = std::fs::read(&reg).unwrap();
        bytes[dim_at..dim_at + 4].copy_from_slice(&(1u32 << 28).to_le_bytes());
        std::fs::write(&reg, bytes).unwrap();
    }
    let budget = Budget::new(1 << 30).unwrap();
    let (read, heap, credit) = read_measured(src.path(), &budget);
    let why = read.unwrap().unwrap_err();
    assert!(names(why.lines(), &["DimMismatch"]), "{:?}", why.lines());
    assert!(
        heap <= credit,
        "the read held {heap} B on a credit of {credit} B"
    );
}

/// An index of no row, as wide as a poisoned one but consistent: read, and
/// no row's buffer made for it.
#[test]
fn an_index_of_no_row_makes_no_row_buffer() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 1 << 28,
            shards: vec![Vec::new(); N],
        }],
    );
    let budget = Budget::new(1 << 30).unwrap();
    let (read, heap, credit) = read_measured(src.path(), &budget);
    let content = read.unwrap().unwrap();
    assert!(content.indexes[&name()].rows.is_empty());
    assert!(
        heap <= credit,
        "the read held {heap} B on a credit of {credit} B"
    );
}

/// A row wider than what the budget has left once the sort is charged: the
/// refusal names the row's buffer, before it is made.
#[test]
fn a_row_the_budget_cannot_hold_is_refused_before_it_is_made() {
    let src = tempfile::TempDir::new().unwrap();
    // Wider than the verdict's two sorts and their read windows together:
    // the read's peak is the row's.
    let dim = (1u32 << 23) + (1u32 << 21);
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![0.5f32; dim as usize]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim,
            shards,
        }],
    );
    let roomy = Budget::new(1 << 30).unwrap();
    let (read, _, needed) = read_measured(src.path(), &roomy);
    assert!(read.unwrap().is_ok());
    let short = Budget::new(needed - 1).unwrap();
    let (read, heap, credit) = read_measured(src.path(), &short);
    let e = read.unwrap_err();
    match e.get_ref().and_then(|i| i.downcast_ref::<Refusal>()) {
        Some(Refusal::Exceeds { what, .. }) => assert_eq!(what, "a source row's buffer"),
        other => panic!("not a refusal of the row: {other:?} ({e})"),
    }
    assert!(
        heap <= credit,
        "the read held {heap} B on a credit of {credit} B"
    );
    assert_eq!(short.reserved(), 0);
}

const ROW_ERROR_CHILD: &str = "SKEG_TEST_ROW_BUFFER_ERROR_CHILD";

/// A read failing once a row's buffer is made: the buffer goes before its
/// credit on that way out too - every thread watched against the credit,
/// in a child of its own - and the error is the read's, the credit back.
#[test]
fn a_read_failing_after_the_row_buffer_frees_it_before_its_credit() {
    if std::env::var_os(ROW_ERROR_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["convert::copy::classify_tests::a_read_failing_after_the_row_buffer_frees_it_before_its_credit", "--exact", "--nocapture", "--test-threads=1"])
            .env(ROW_ERROR_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("ROW-BUFFER-ERROR"))
            .collect();
        assert_eq!(lines.len(), 1, "{stdout}");
        assert!(
            lines[0].ends_with("ROW-BUFFER-ERROR failed=true deficit=0 reserved=0"),
            "{}",
            lines[0]
        );
        return;
    }
    struct Failing;
    impl Drop for Failing {
        fn drop(&mut self) {
            FAIL_AFTER_ROW_BUFFER.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    let src = tempfile::TempDir::new().unwrap();
    // A row of 4 MiB: past every credit the read holds besides it.
    let dim = 1u32 << 20;
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![0.5f32; dim as usize]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim,
            shards,
        }],
    );
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(test_store::ensure_logs(src.path(), N));
    let locks = lock_reopened(src.path()).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let (failed, seen) = {
        let _failing = Failing;
        FAIL_AFTER_ROW_BUFFER.store(true, std::sync::atomic::Ordering::Release);
        // Unrecorded: the record of every test's source events is not the
        // read's memory.
        let (read, seen) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                let read = read_source(&locks, &budget, scratch.path()).await;
                (read, watch.finish())
            })
        });
        // Looked at once the watch is over: the test's own strings are not
        // the read's.
        let failed =
            read.is_err_and(|e| e.kind() == io::ErrorKind::Unsupported && e.get_ref().is_none());
        (failed, seen)
    };
    println!(
        "ROW-BUFFER-ERROR failed={failed} deficit={} reserved={}",
        seen.deficit,
        budget.reserved()
    );
}

/// A blob at the row's live version, on a shard that is not the row's:
/// the version alone does not make it the row's payload.
#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_at_the_live_version_off_the_row_s_shard_is_an_orphan() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    let elsewhere = (shard_for(&id.to_le_bytes(), MIXED) + 1) % MIXED;
    test_store::put(
        &data,
        elsewhere,
        &[(v2(0, generation, id, version), b"p".to_vec())],
    )
    .await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[
                &format!(
                    "shard-{elsewhere} holds a payload of row {id} of fresh at version {version}"
                ),
                "an orphan blob"
            ]
        ),
        "{why:?}"
    );
}

/// An index named `suffix` under tenant `T`.
fn named(suffix: &str) -> String {
    let hex: String = T.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect();
    format!("{hex}::{suffix}")
}

/// Shard `shard`'s registry naming no index, and no index directory there.
fn without_indexes(root: &Path, shard: usize, names: &[&str]) {
    let dir = root.join(format!("shard-{shard}"));
    std::fs::write(
        dir.join("vindexes.registry"),
        [&b"SVI2"[..], &0u32.to_le_bytes()].concat(),
    )
    .unwrap();
    for n in names {
        std::fs::remove_dir_all(dir.join(format!("vindex-{n}"))).unwrap();
    }
}

/// An index of no row anywhere, with a record keyed like a payload of it;
/// and an index on some shards only, its rows' payloads where they are.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_of_no_row_or_on_some_shards_reads_as_its_reference() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: vec![Vec::new(); N],
        }],
    );
    test_store::put(
        src.path(),
        shard_for(&1u64.to_le_bytes(), N),
        &[(blob(T, 1), b"p".to_vec())],
    )
    .await;
    let why = undecided(src.path()).await;
    assert!(
        names(
            &why,
            &["keyed like the payload of row 1 of", "which is not live"]
        ),
        "{why:?}"
    );

    let src = tempfile::TempDir::new().unwrap();
    let ids: Vec<u64> = (0..64u64)
        .filter(|id| shard_for(&id.to_le_bytes(), N) != 2)
        .take(6)
        .collect();
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&ids),
        }],
    );
    without_indexes(src.path(), 2, &[&name()]);
    let records: Vec<(Vec<u8>, Vec<u8>)> =
        ids.iter().map(|&id| (blob(T, id), b"p".to_vec())).collect();
    for (k, v) in &records {
        let id = u64::from_le_bytes(k[k.len() - 8..].try_into().unwrap());
        test_store::put(
            src.path(),
            shard_for(&id.to_le_bytes(), N),
            &[(k.clone(), v.clone())],
        )
        .await;
    }
    test_store::ensure_logs(src.path(), N).await;
    reads_as_its_reference(src.path()).await;
}

/// A row off its shard with a record keyed like its payload on the row's
/// own shard and on the row's: the row undecided, its payload never taken
/// for a live row's.
#[tokio::test(flavor = "multi_thread")]
async fn a_row_off_its_shard_makes_no_payload_of_its_own_live() {
    let src = tempfile::TempDir::new().unwrap();
    let right = shard_for(&1u64.to_le_bytes(), N);
    let wrong = (right + 1) % N;
    let mut shards = vec![Vec::new(); N];
    shards[wrong].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards,
        }],
    );
    test_store::put(src.path(), right, &[(blob(T, 1), b"p".to_vec())]).await;
    test_store::put(src.path(), wrong, &[(blob(T, 1), b"q".to_vec())]).await;
    let why = undecided(src.path()).await;
    assert!(
        names(
            &why,
            &[&format!(
                "row 1 of {} is on shard-{wrong}, where no read of it goes",
                name()
            )]
        ),
        "{why:?}"
    );
    assert!(
        names(
            &why,
            &[
                &format!("shard-{right} holds a record keyed like the payload of row 1 of"),
                "which is not live"
            ]
        ),
        "{why:?}"
    );
}

/// A row of `fresh` live on its shard and a tombstone of the same id on
/// another: the tombstone undecided, the row as it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_live_row_and_a_tombstone_of_it_elsewhere_read_as_their_reference() {
    let (_d, data) = mixed();
    let (_, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    let elsewhere = (shard_for(&id.to_le_bytes(), MIXED) + 1) % MIXED;
    append_v3(&data, elsewhere, &v3_delete(id, version + 1));
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[&format!(
                "a tombstone of {id} of fresh is on shard-{elsewhere}, where no write of it goes"
            )]
        ),
        "{why:?}"
    );
}

/// Shard-0 of `fresh` out of version order at an id past every one it
/// holds: two runs naming that id, the newer at an older version. The
/// replay hands every id below it - all of shard-0's rows - before it finds
/// the order broken; that id returned.
fn version_order_past_every_id_of_shard_0(data: &Path, versions: &BTreeMap<u64, u64>) -> u64 {
    let index = data.join("shard-0").join("vindex-fresh");
    let late = (1_000_000u64..)
        .find(|id| !versions.contains_key(id) && shard_for(&id.to_le_bytes(), MIXED) == 0)
        .unwrap();
    assert!(versions.keys().all(|id| *id < late));
    for (seq, version) in [(1u64, 5u64), (2, 0)] {
        let run = index.join(format!("run-{seq}"));
        std::fs::create_dir(&run).unwrap();
        for f in ["graph.vmn", "vectors.bin", "versions.bin"] {
            std::fs::copy(index.join("g1").join(f), run.join(f)).unwrap();
        }
        // The base's one row, renamed and given its version.
        let mut g = std::fs::read(run.join("graph.vmn")).unwrap();
        assert_eq!(
            u32::from_le_bytes(g[8..12].try_into().unwrap()),
            1,
            "a base of one row"
        );
        g[64..72].copy_from_slice(&late.to_le_bytes());
        std::fs::write(run.join("graph.vmn"), g).unwrap();
        std::fs::write(run.join("versions.bin"), version.to_le_bytes()).unwrap();
        std::fs::write(run.join("run.ok"), b"").unwrap();
    }
    late
}

/// On shard-0 of `fresh`, a row and a tombstone off their shard - copies of
/// ids other shards hold, below the id where the order breaks, so handed
/// before it is found - and the shard's replay out of version order: that
/// replay is not taken at all, its order said and nothing it held off its
/// shard.
#[tokio::test(flavor = "multi_thread")]
async fn a_replay_out_of_order_says_nothing_of_what_it_held_off_its_shard() {
    let (_d, data) = mixed();
    let (_, dim, versions) = fresh(&data).await;
    let next = versions.values().max().copied().unwrap_or(0) + 1;
    let broken = version_order_past_every_id_of_shard_0(&data, &versions);
    let mut elsewhere_ids = versions
        .keys()
        .copied()
        .filter(|id| *id < broken && shard_for(&id.to_le_bytes(), MIXED) != 0);
    let (row, tombstone) = (elsewhere_ids.next().unwrap(), elsewhere_ids.next().unwrap());
    append_v3(&data, 0, &v3_insert(row, next, dim, None));
    append_v3(&data, 0, &v3_delete(tombstone, next + 1));
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &["shard-0", "VersionOrder"]), "{why:?}");
    assert!(
        !names(&why, &["where no read of it goes"]),
        "a row of the replay not taken was said: {why:?}"
    );
    assert!(
        !names(&why, &["where no write of it goes"]),
        "a tombstone of the replay not taken was said: {why:?}"
    );
}

/// Shard-0's replay out of order, a blob at the live version of one of its
/// rows and of a row on shard-1: the first no live row's - an orphan - the
/// second decided.
#[tokio::test(flavor = "multi_thread")]
async fn a_replay_out_of_order_keeps_no_row_and_the_other_shards_do() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let broken = version_order_past_every_id_of_shard_0(&data, &versions);
    // A row of shard-0 below the id where the order breaks: handed before
    // it is found.
    let below = |s: usize| {
        versions
            .iter()
            .find(|(id, _)| shard_for(&id.to_le_bytes(), MIXED) == s && **id < broken)
            .map(|(i, v)| (*i, *v))
    };
    let ((id0, v0), (id1, v1)) = (
        below(0).expect("the case proves nothing"),
        below(1).unwrap(),
    );
    test_store::put(&data, 0, &[(v2(0, generation, id0, v0), b"p".to_vec())]).await;
    test_store::put(&data, 1, &[(v2(0, generation, id1, v1), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(
            &why,
            &[
                &format!("payload of row {id0} of fresh at version {v0}"),
                "an orphan blob"
            ]
        ),
        "{why:?}"
    );
    assert!(
        !names(&why, &[&format!("payload of row {id1} of fresh")]),
        "the row on shard-1 was not kept: {why:?}"
    );
}

/// Two indexes, the last one the plan replays damaged: the damage alone is
/// said, the credit is back and the scratch is empty.
#[test]
fn damage_in_the_last_index_replayed_is_all_that_is_said() {
    let src = tempfile::TempDir::new().unwrap();
    let (a, b) = (named("a"), named("b"));
    let ids = [1u64, 2, 3, 4, 5, 6];
    test_store::write(
        src.path(),
        N,
        &[
            Index {
                name: &a,
                dim: 4,
                shards: on_their_shards(&ids),
            },
            Index {
                name: &b,
                dim: 4,
                shards: on_their_shards(&ids),
            },
        ],
    );
    // The second entry's dim on the last shard: its base disagrees.
    let reg = src
        .path()
        .join(format!("shard-{}", N - 1))
        .join("vindexes.registry");
    let mut bytes = std::fs::read(&reg).unwrap();
    let dim_at = 4 + 4 + (2 + a.len() + 4 + 1) + 2 + b.len();
    bytes[dim_at..dim_at + 4].copy_from_slice(&8u32.to_le_bytes());
    std::fs::write(&reg, bytes).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(test_store::ensure_logs(src.path(), N));
    rt.block_on(reads_as_its_reference(src.path()));
    let locks = lock_reopened(src.path()).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let report = rt
        .block_on(read_source(&locks, &budget, scratch.path()))
        .unwrap()
        .unwrap_err();
    assert!(
        report.total() > 0 && report.count(Undecided::IndexDamage) == report.total(),
        "{:?}",
        report.lines()
    );
    drop(report);
    assert_eq!(budget.reserved(), 0, "credit left after the damage");
    assert_eq!(
        std::fs::read_dir(scratch.path()).unwrap().count(),
        0,
        "scratch left after the damage"
    );
}

/// An index whose name names no tenant, records keyed like its payloads -
/// one a GET reaches, one none does: ordinary records, as its reference
/// reads them; and a routed current index with a blob of one of its rows.
#[tokio::test(flavor = "multi_thread")]
async fn an_index_set_aside_reads_as_its_reference() {
    let src = tempfile::TempDir::new().unwrap();
    let bad = "zz::docs";
    test_store::write(
        src.path(),
        N,
        &[Index {
            name: bad,
            dim: 4,
            shards: on_their_shards(&[1, 2]),
        }],
    );
    let key = test_store::payload_key(bad, 1);
    let get = shard_for(&key, N);
    test_store::put(src.path(), get, &[(key.clone(), b"p".to_vec())]).await;
    let key2 = test_store::payload_key(bad, 2);
    test_store::put(
        src.path(),
        (shard_for(&key2, N) + 1) % N,
        &[(key2, b"p".to_vec())],
    )
    .await;
    let why = undecided(src.path()).await;
    assert!(names(&why, &[bad, "names no tenant"]), "{why:?}");
    assert!(names(&why, &["no GET reaches"]), "{why:?}");

    let (_d, data) = mixed();
    let (generation, dim, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    test_store::put(
        &data,
        shard_for(&id.to_le_bytes(), MIXED),
        &[(v2(0, generation, id, version), b"p".to_vec())],
    )
    .await;
    std::fs::write(
        data.join("router-fresh.bin"),
        test_store::router_v1(MIXED as u32, dim, 1, &vec![0.0; MIXED * dim as usize]),
    )
    .unwrap();
    let why = mixed_undecided(&data).await;
    assert!(
        names(&why, &["index fresh is a routed current index"]),
        "{why:?}"
    );
}

/// `fresh` of one generation on shard-0 and another everywhere else, a blob
/// under each: the first shard's generation is the index's - the plan's
/// order, never the last's - and the other's blob belongs to no index.
#[tokio::test(flavor = "multi_thread")]
async fn the_first_shard_s_generation_is_the_index_s() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let on = |s: usize| {
        versions
            .iter()
            .find(|(id, _)| shard_for(&id.to_le_bytes(), MIXED) == s)
            .map(|(i, v)| (*i, *v))
            .unwrap()
    };
    let ((id0, v0), (id3, v3)) = (on(0), on(3));
    let file = data.join("shard-0").join("vindexes.registry");
    let (reg, defects) = source072::decode_registry(Path::new("r"), &std::fs::read(&file).unwrap());
    assert!(defects.is_empty());
    let mut b = b"SVI3".to_vec();
    b.extend_from_slice(&(reg.entries.len() as u32).to_le_bytes());
    for e in &reg.entries {
        b.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
        b.extend_from_slice(e.name.as_bytes());
        b.extend_from_slice(&e.dim.to_le_bytes());
        b.push(e.kind.unwrap());
        let g = if e.name == "fresh" {
            e.generation ^ 1
        } else {
            e.generation
        };
        b.extend_from_slice(&g.to_le_bytes());
    }
    std::fs::write(&file, b).unwrap();
    // Shard-0's generation is the index's: its blob decided, shard-3's not.
    // More lines than the examples keep: the counts by kind against the
    // reference's are what tell the generation taken.
    test_store::put(&data, 0, &[(v2(0, generation ^ 1, id0, v0), b"p".to_vec())]).await;
    test_store::put(&data, 3, &[(v2(0, generation, id3, v3), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(&why, &["index fresh has generation", "elsewhere"]),
        "{why:?}"
    );
}

const VERDICT_WATCH_CHILD: &str = "SKEG_TEST_VERDICT_WATCH_CHILD";
/// How much the heap at its most moves between sizes with nothing growing:
/// the sorts' buffers full to slightly different points at their spills.
const VERDICT_JITTER: i64 = 16 << 10;

/// The keys of each shard of the routed verdict's store at every scale.
const ROUTED_KEYS: u64 = 8_400;

/// A legacy store of `rows` rows on their shards, left undecided by one
/// record keyed like the payload of a row not live.
fn undecided_rows(root: &Path, rows: u64) {
    let ids: Vec<u64> = (1..=rows).collect();
    test_store::write(
        root,
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(&ids),
        }],
    );
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(test_store::ensure_logs(root, N));
    let stale = rows + 1;
    rt.block_on(test_store::put(
        root,
        shard_for(&stale.to_le_bytes(), N),
        &[(blob(T, stale), b"p".to_vec())],
    ));
}

/// The verdict of a source left undecided, read in a child of its own:
/// within its credit at every allocation of every thread, and for ten times
/// the rows the process's heap at its most within [`VERDICT_JITTER`] - no
/// row held to decide it. The verdict's sorts are small, so that both sizes
/// spill and a sort's buffer filling is not taken for rows held.
#[test]
fn the_verdict_holds_no_row_whatever_the_rows() {
    if std::env::var_os(VERDICT_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::classify_tests::the_verdict_holds_no_row_whatever_the_rows",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(VERDICT_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("VERDICT-WATCH "))
            .collect();
        assert_eq!(lines.len(), 2, "{stdout}");
        let heap = |l: &str| -> i64 { l.split("heap=").nth(1).unwrap().trim().parse().unwrap() };
        for l in &lines {
            assert!(l.contains(" undecided=true deficit=0 "), "{l}");
        }
        assert!(
            heap(lines[1]) <= heap(lines[0]) + VERDICT_JITTER,
            "the heap grew with the rows: {lines:?}"
        );
        return;
    }
    // Sorts that spill at both sizes: what grows is then held outside them.
    crate::convert::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for rows in [2_000u64, 20_000] {
        let src = tempfile::TempDir::new().unwrap();
        undecided_rows(src.path(), rows);
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let (undecided, (seen, heap)) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                crate::counting_allocator::process_reset_peak();
                let read = read_source(&locks, &budget, scratch.path()).await;
                let undecided = matches!(read, Ok(Err(_)));
                drop(read);
                let heap = crate::counting_allocator::process_peak_bytes();
                let seen = watch.finish();
                (undecided, (seen, heap - seen.unwatched))
            })
        });
        println!(
            "VERDICT-WATCH rows={rows} undecided={undecided} deficit={} heap={heap}",
            seen.deficit
        );
    }
}

/// A routed legacy store of `rows` rows, every fourth copied the same on the
/// next shard, each copy with its payload - left undecided, when `stray`, by
/// a record keyed like the payload of a row on a shard holding no copy of
/// it. Records of no index, each on the shard that reaches it, bring every
/// shard to [`ROUTED_KEYS`] keys of one length and values of one length
/// whatever the rows: each shard's key index the same at every scale.
pub(super) fn routed_rows(root: &Path, rows: u64, stray: bool) {
    let mut shards = vec![Vec::new(); N];
    // Each copy's payload on its shard, the same on every copy.
    let mut payloads = vec![Vec::new(); N];
    for id in 1..=rows {
        let v = vec![id as f32, 1.0, 0.0, 0.5];
        let home = (id % N as u64) as usize;
        shards[home].push((id, v.clone()));
        let payload = (test_store::payload_key("r", id), id.to_le_bytes().to_vec());
        if id % 4 == 0 {
            shards[(home + 1) % N].push((id, v));
            payloads[(home + 1) % N].push(payload.clone());
        }
        payloads[home].push(payload);
    }
    // Row 1 is on shard 1 alone.
    if stray {
        payloads[2].push((test_store::payload_key("r", 1), 1u64.to_le_bytes().to_vec()));
    }
    for i in 0.. {
        if payloads.iter().all(|p| p.len() as u64 >= ROUTED_KEYS) {
            break;
        }
        let key = test_store::payload_key("q", i);
        let on = &mut payloads[shard_for(&key, N)];
        if (on.len() as u64) < ROUTED_KEYS {
            on.push((key, i.to_le_bytes().to_vec()));
        }
    }
    let (key_len, value_len) = (payloads[0][0].0.len(), payloads[0][0].1.len());
    for p in &payloads {
        assert_eq!(p.len() as u64, ROUTED_KEYS, "the keys of a shard");
        assert!(
            p.iter()
                .all(|(k, v)| k.len() == key_len && v.len() == value_len),
            "a record of another length"
        );
    }
    test_store::write(
        root,
        N,
        &[Index {
            name: "r",
            dim: 4,
            shards,
        }],
    );
    std::fs::write(
        root.join("router-r.bin"),
        test_store::router_v1(
            N as u32,
            4,
            7,
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ),
    )
    .unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (shard, records) in payloads.iter().enumerate() {
        rt.block_on(test_store::put(root, shard, records));
    }
    rt.block_on(test_store::ensure_logs(root, N));
}

/// The verdict of a routed source left undecided, read in a child of its
/// own: within its credit at every allocation, and for ten times the rows
/// the process's heap at its most within [`VERDICT_JITTER`] - no copy held
/// to tell the copies the same.
#[test]
fn the_routed_verdict_holds_no_copy_whatever_the_rows() {
    if std::env::var_os(VERDICT_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::classify_tests::the_routed_verdict_holds_no_copy_whatever_the_rows",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(VERDICT_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("ROUTED-VERDICT-WATCH "))
            .collect();
        assert_eq!(lines.len(), 2, "{stdout}");
        let heap = |l: &str| -> i64 { l.split("heap=").nth(1).unwrap().trim().parse().unwrap() };
        for l in &lines {
            assert!(l.contains(" undecided=true deficit=0 "), "{l}");
        }
        assert!(
            heap(lines[1]) <= heap(lines[0]) + VERDICT_JITTER,
            "the heap grew with the rows: {lines:?}"
        );
        return;
    }
    crate::convert::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for rows in [2_000u64, 20_000] {
        let src = tempfile::TempDir::new().unwrap();
        routed_rows(src.path(), rows, true);
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let (undecided, (seen, heap)) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                crate::counting_allocator::process_reset_peak();
                let read = read_source(&locks, &budget, scratch.path()).await;
                let undecided = matches!(&read, Ok(Err(r)) if r.count(Undecided::LegacyBlobWithoutCopy) == 1 && r.total() == 1);
                drop(read);
                let heap = crate::counting_allocator::process_peak_bytes();
                let seen = watch.finish();
                (undecided, (seen, heap - seen.unwatched))
            })
        });
        println!(
            "ROUTED-VERDICT-WATCH rows={rows} undecided={undecided} deficit={} heap={heap}",
            seen.deficit
        );
    }
}

/// A legacy store of rows `ids` on their shards. The caller runs
/// `ensure_logs`.
fn decided_rows(root: &Path, ids: &[u64]) {
    test_store::write(
        root,
        N,
        &[Index {
            name: &name(),
            dim: 4,
            shards: on_their_shards(ids),
        }],
    );
}

/// A source the verdict decides whole and that changes before it is read
/// again with its values - a row moved off its shard: the read is an error,
/// the two disagreeing, never a verdict.
#[tokio::test(flavor = "multi_thread")]
async fn a_source_changed_between_the_verdict_and_its_read_is_an_error() {
    let src = tempfile::TempDir::new().unwrap();
    let ids = [1u64, 2, 3, 4, 5, 6];
    decided_rows(src.path(), &ids);
    test_store::ensure_logs(src.path(), N).await;
    reads_as_its_reference(src.path()).await;
    // First row of its shard's base, given an id another shard reads.
    let shard = shard_for(&ids[0].to_le_bytes(), N);
    let graph = src
        .path()
        .join(format!("shard-{shard}"))
        .join(format!("vindex-{}", name()))
        .join("graph.vmn");
    let moved = (100u64..)
        .find(|id| shard_for(&id.to_le_bytes(), N) != shard)
        .unwrap();
    let locks = lock_reopened(src.path()).unwrap();
    crate::convert::CLASSIFIED.lock().push((
        locks.named.clone(),
        Box::new(move || {
            let mut g = std::fs::read(&graph).unwrap();
            g[64..72].copy_from_slice(&moved.to_le_bytes());
            std::fs::write(&graph, g).unwrap();
        }),
    ));
    let scratch = tempfile::TempDir::new().unwrap();
    let read = read_source(&locks, &Budget::new(1 << 30).unwrap(), scratch.path()).await;
    assert!(
        crate::convert::CLASSIFIED
            .lock()
            .iter()
            .all(|(p, _)| p != &locks.named),
        "the probe never ran"
    );
    match read {
        Err(e) => {
            let e = e.to_string();
            assert!(
                e.contains("the streamed verdict and the whole read disagree")
                    && e.contains("where no read of it goes"),
                "{e}"
            );
        }
        Ok(r) => panic!(
            "a verdict on a source that changed under it: {:?}",
            r.map(|_| ()).map_err(|r| r.lines().to_vec())
        ),
    }
}

/// The product's verdict, every ask for credit refused in turn, on a store
/// left undecided and on one decided whole: a refusal,
/// never another error or an outcome; the credit back and the scratch
/// empty.
#[test]
fn a_read_refused_at_any_ask_is_a_refusal() {
    let ids: Vec<u64> = (1..=30).collect();
    let stores = [
        ("undecided", tempfile::TempDir::new().unwrap()),
        ("decided", tempfile::TempDir::new().unwrap()),
    ];
    undecided_rows(stores[0].1.path(), 30);
    decided_rows(stores[1].1.path(), &ids);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(test_store::ensure_logs(stores[1].1.path(), N));
    for (what, src) in &stores {
        let locks = lock_reopened(src.path()).unwrap();
        let roomy = Budget::new(1 << 30).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let read = rt
            .block_on(counted_verdict(
                &locks,
                &roomy,
                scratch.path(),
                PrefixedKeys::Undeclared,
            ))
            .unwrap();
        assert_eq!(read.is_ok(), *what == "decided", "{what}");
        drop(read);
        let asks = roomy.asks().seen.load(std::sync::atomic::Ordering::Acquire);
        assert!(asks > 0, "{what}");
        for k in 0..asks {
            let budget = Budget::new(1 << 30).unwrap();
            budget
                .asks()
                .refuse
                .store(k, std::sync::atomic::Ordering::Release);
            let scratch = tempfile::TempDir::new().unwrap();
            match rt.block_on(counted_verdict(&locks, &budget, scratch.path(), PrefixedKeys::Undeclared)) {
                Err(e) if e.get_ref().is_some_and(<dyn std::error::Error + std::marker::Send + std::marker::Sync + 'static>::is::<Refusal>) => {}
                other => panic!("{what}, ask {k} of {asks}: {:?}", other.map(|r| r.map(|_| ()).map_err(|r| r.lines().to_vec()))),
            }
            assert_eq!(budget.reserved(), 0, "{what}, ask {k}: credit left");
            assert_eq!(
                std::fs::read_dir(scratch.path()).unwrap().count(),
                0,
                "{what}, ask {k}: scratch left"
            );
        }
    }
}

/// A router that cannot be read - a directory where its file goes: with an
/// index damaged, the damage alone decides, as the whole read decides it;
/// without, the read is an I/O error, never a verdict.
#[tokio::test(flavor = "multi_thread")]
async fn index_damage_decides_before_a_router_that_cannot_be_read() {
    for damaged in [true, false] {
        let src = tempfile::TempDir::new().unwrap();
        let ids = [1u64, 2, 3, 4, 5, 6];
        test_store::write(
            src.path(),
            N,
            &[Index {
                name: &name(),
                dim: 4,
                shards: on_their_shards(&ids),
            }],
        );
        test_store::ensure_logs(src.path(), N).await;
        std::fs::create_dir(src.path().join(format!("router-{}.bin", name()))).unwrap();
        if damaged {
            // The registry's dim on the last shard: its base disagrees.
            let reg = src
                .path()
                .join(format!("shard-{}", N - 1))
                .join("vindexes.registry");
            let mut bytes = std::fs::read(&reg).unwrap();
            let dim_at = 4 + 4 + 2 + name().len();
            bytes[dim_at..dim_at + 4].copy_from_slice(&8u32.to_le_bytes());
            std::fs::write(&reg, bytes).unwrap();
        }
        let locks = lock_reopened(src.path()).unwrap();
        let reference = reference::read_source(&locks).await;
        let scratch = tempfile::TempDir::new().unwrap();
        let read = read_source(&locks, &Budget::new(1 << 30).unwrap(), scratch.path()).await;
        if damaged {
            let want = reference.unwrap().unwrap_err();
            let report = read.unwrap().unwrap_err();
            assert_eq!(
                report.count(Undecided::IndexDamage),
                want.len() as u64,
                "{:?}",
                report.lines()
            );
            assert_eq!(report.total(), want.len() as u64, "{:?}", report.lines());
        } else {
            assert!(
                reference.is_err(),
                "the reference decided past a router it cannot read"
            );
            assert!(read.is_err(), "a verdict past a router that cannot be read");
        }
    }
}

/// What outlives the verdict: a source left undecided - by a record or by
/// damage - hands back its report and nothing else. While the report lives
/// the run's credit is exactly the report's; the sorts, their scratch and
/// every replay are gone. Dropped, nothing is left.
#[test]
fn only_the_report_outlives_the_verdict() {
    use crate::convert::diagnostics::DIAGNOSTICS_BYTES;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let cases: [(&str, fn(&Path)); 2] = [
        (
            "a record keyed like the payload of a row not live",
            |root| undecided_rows(root, 300),
        ),
        ("damage in the last index replayed", |root| {
            let ids: Vec<u64> = (1..=30).collect();
            test_store::write(
                root,
                N,
                &[
                    Index {
                        name: &named("a"),
                        dim: 4,
                        shards: on_their_shards(&ids),
                    },
                    Index {
                        name: &named("b"),
                        dim: 4,
                        shards: on_their_shards(&ids),
                    },
                ],
            );
            let reg = root
                .join(format!("shard-{}", N - 1))
                .join("vindexes.registry");
            let mut bytes = std::fs::read(&reg).unwrap();
            let dim_at = 4 + 4 + (2 + named("a").len() + 4 + 1) + 2 + named("b").len();
            bytes[dim_at..dim_at + 4].copy_from_slice(&8u32.to_le_bytes());
            std::fs::write(&reg, bytes).unwrap();
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(test_store::ensure_logs(root, N));
        }),
    ];
    for (what, make) in cases {
        let src = tempfile::TempDir::new().unwrap();
        make(src.path());
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let report = rt
            .block_on(read_source(&locks, &budget, scratch.path()))
            .unwrap()
            .unwrap_err();
        assert!(report.total() > 0, "{what}");
        assert_eq!(
            budget.reserved(),
            DIAGNOSTICS_BYTES,
            "{what}: the report is not all that outlives the verdict"
        );
        assert_eq!(
            std::fs::read_dir(scratch.path()).unwrap().count(),
            0,
            "{what}: scratch outlived the verdict"
        );
        drop(report);
        assert_eq!(
            budget.reserved(),
            0,
            "{what}: credit left once the report is gone"
        );
    }
}

/// An I/O error part way through the verdict - a shard's value log that
/// cannot be read once the replays and both sorts are under way: an error,
/// never an outcome; every credit released and the scratch removed.
#[test]
fn an_io_error_in_the_verdict_releases_every_credit() {
    use std::os::unix::fs::PermissionsExt;
    let src = tempfile::TempDir::new().unwrap();
    undecided_rows(src.path(), 300);
    // The last shard's first value-log segment, unreadable: the verdict
    // meets it when it verifies that shard, after every replay.
    let seg = src
        .path()
        .join(format!("shard-{}", N - 1))
        .join(skeg_core::segment::segment_file_name(0));
    assert!(seg.exists(), "no segment to spoil: the test proves nothing");
    std::fs::set_permissions(&seg, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&seg).is_ok() {
        // Running as a user permissions do not stop: nothing to show.
        std::fs::set_permissions(&seg, std::fs::Permissions::from_mode(0o644)).unwrap();
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let locks = lock_reopened(src.path()).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let read = rt.block_on(read_source(&locks, &budget, scratch.path()));
    std::fs::set_permissions(&seg, std::fs::Permissions::from_mode(0o644)).unwrap();
    match read {
        Err(e) => assert!(
            e.get_ref().is_none_or(|i| !i.is::<Refusal>()),
            "a refusal, not the I/O error: {e}"
        ),
        Ok(r) => panic!(
            "an outcome past an unreadable value log: {:?}",
            r.map(|_| ()).map_err(|r| r.lines().to_vec())
        ),
    }
    assert_eq!(budget.reserved(), 0, "credit left after the error");
    assert_eq!(
        std::fs::read_dir(scratch.path()).unwrap().count(),
        0,
        "scratch left after the error"
    );
}

/// The sorts a routed verdict keeps alive together - the classifier's,
/// the routed copies', a replay's - share one sort's charge, with the
/// production sorts: the verdict's peak credit stays under two sorts' (three
/// of them held whole are three).
#[test]
fn a_routed_verdict_keeps_its_sorts_within_one_sorts_charge() {
    assert!(
        !crate::convert::classify::SMALL_SORTS.load(std::sync::atomic::Ordering::Acquire),
        "small sorts set in this process: the production charge is not measured"
    );
    let src = tempfile::TempDir::new().unwrap();
    routed_rows(src.path(), 2_000, false);
    let locks = lock_reopened(src.path()).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let counts = rt
        .block_on(counted_verdict(
            &locks,
            &budget,
            scratch.path(),
            PrefixedKeys::Undeclared,
        ))
        .unwrap();
    assert!(counts.is_ok(), "the routed source is decided whole");
    drop(counts);
    let (peak, sort) = (budget.peak(), crate::convert::classify::sort_charge());
    println!("ROUTED-VERDICT-PEAK peak={peak} sort={sort}");
    assert!(
        peak < 2 * sort,
        "the verdict's credit peaked at {peak}, past two sorts of {sort}"
    );
    assert_eq!(budget.reserved(), 0);
}

/// The verdict's sorts are admitted as one phase before any of them is
/// made - refused by that name, not by whichever sort would have run out.
#[test]
fn the_verdict_s_sorts_are_refused_as_their_phase_before_any_is_made() {
    let src = tempfile::TempDir::new().unwrap();
    routed_rows(src.path(), 2_000, false);
    let locks = lock_reopened(src.path()).unwrap();
    // Less than what reads a replay's sort takes beside the sorts.
    let budget = Budget::new(256 << 10).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let e = match rt.block_on(counted_verdict(
        &locks,
        &budget,
        scratch.path(),
        PrefixedKeys::Undeclared,
    )) {
        Err(e) => e,
        Ok(r) => panic!(
            "decided within 256 KiB: {:?}",
            r.map(|_| ()).map_err(|r| r.lines().to_vec())
        ),
    };
    let refused = e
        .get_ref()
        .and_then(|i| i.downcast_ref::<Refusal>())
        .unwrap_or_else(|| panic!("not a refusal: {e}"));
    assert!(
        matches!(refused, Refusal::Exceeds { what, .. } if what == "the verdict's sorts"),
        "{refused}"
    );
    assert_eq!(budget.reserved(), 0, "credit left after the refusal");
}
