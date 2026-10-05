//! What reading the source decides, one branch at a time, on stores built
//! byte by byte: each undecided case named as the run names it. Pinned
//! before the decision is taken anywhere else.

use std::path::Path;

use super::*;
use crate::convert::diagnostics::{EXAMPLES, Undecided};
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_source};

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
    let locks = lock_source(root).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let read = read_source(&locks, &crate::convert::budget::test_budget(), scratch.path()).await.unwrap();
    let reference = reference::read_source(&locks).await.unwrap();
    match (read, reference) {
        (Ok(a), Ok(b)) => assert!(a == b, "{}: the content differs from the reference's", root.display()),
        (Err(report), Err(lines)) => {
            // Every kind counted as the reference's lines count it, by an
            // oracle of their text alone.
            let mut want: BTreeMap<Undecided, u64> = BTreeMap::new();
            for l in &lines {
                *want.entry(kind_of(l)).or_default() += 1;
            }
            for k in Undecided::ALL {
                assert_eq!(report.count(k), want.get(&k).copied().unwrap_or(0), "{}: {k:?} counted otherwise", root.display());
            }
            assert_eq!(report.total(), lines.len() as u64, "{}", root.display());
            let examples: BTreeSet<&String> = report.examples().iter().collect();
            let reference: BTreeSet<&String> = lines.iter().collect();
            assert!(examples.is_subset(&reference), "{}: an example the reference does not say: {examples:?}", root.display());
            if lines.len() <= EXAMPLES {
                assert_eq!(examples, reference, "{}: undecided otherwise than the reference", root.display());
            }
        }
        (Ok(_), Err(_)) => panic!("{}: decided where the reference is undecided", root.display()),
        (Err(r), Ok(_)) => panic!("{}: undecided where the reference decides: {:?}", root.display(), r.lines()),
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
    } else if line.split(": ").nth(1).is_some_and(|k| k.chars().next().is_some_and(|c| c.is_ascii_uppercase()) && k.chars().all(|c| c.is_ascii_alphanumeric())) {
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
    let locks = lock_source(root).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    match convert(&locks, &dest, PrefixedKeys::Tenant, &crate::convert::budget::test_budget(), Writer::Materialised).await.unwrap() {
        Converted::Incomplete(why) => why,
        other => panic!("not left undecided: {other:?}"),
    }
}

fn names(why: &[String], all: &[&str]) -> bool {
    why.iter().any(|w| all.iter().all(|p| w.contains(p)))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_row_on_a_shard_no_read_of_it_reaches_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); N];
    let wrong = (shard_for(&1u64.to_le_bytes(), N) + 1) % N;
    shards[wrong].push((1u64, vec![1.0, 0.0, 0.0, 0.0]));
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 4, shards }]);
    let why = undecided(src.path()).await;
    assert!(names(&why, &["row 1 of", &format!("is on shard-{wrong}, where no read of it goes")]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_under_another_tenant_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 4, shards: on_their_shards(&[1]) }]);
    test_store::put(src.path(), shard_for(&1u64.to_le_bytes(), N), &[(blob(OTHER, 1), b"p".to_vec())]).await;
    let why = undecided(src.path()).await;
    assert!(names(&why, &["keyed like the payload of row 1 of", &format!("under tenant {OTHER:#x}")]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_of_a_row_not_live_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 4, shards: on_their_shards(&[1]) }]);
    test_store::put(src.path(), shard_for(&2u64.to_le_bytes(), N), &[(blob(T, 2), b"p".to_vec())]).await;
    let why = undecided(src.path()).await;
    assert!(names(&why, &["keyed like the payload of row 2 of", "which is not live: a stale blob or a user's record"]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_payload_shaped_record_no_read_reaches_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 4, shards: on_their_shards(&[1]) }]);
    let key = blob(T, 1);
    let (row, get) = (shard_for(&1u64.to_le_bytes(), N), shard_for(&key, N));
    let nowhere = (0..N).find(|s| *s != row && *s != get).expect("three shards");
    test_store::put(src.path(), nowhere, &[(key, b"p".to_vec())]).await;
    let why = undecided(src.path()).await;
    assert!(names(&why, &[&format!("shard-{nowhere} holds a payload-shaped record of"), " 1 no read reaches"]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_index_of_two_kinds_is_undecided() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 4, shards: on_their_shards(&[1, 2, 3]) }]);
    // Shard-1's registry gives the index another kind: the byte after its dim.
    let reg = src.path().join("shard-1").join("vindexes.registry");
    let mut bytes = std::fs::read(&reg).unwrap();
    let kind_at = 4 + 4 + 2 + name().len() + 4;
    bytes[kind_at] = 0;
    std::fs::write(&reg, bytes).unwrap();
    let why = undecided(src.path()).await;
    assert!(names(&why, &[&format!("index {} has kind", name()), "on shard-1"]), "{why:?}");
}

// ── Current indexes: the mixed store's `M-ab`, eight shards, the current
// index `fresh`, anonymous. ──────────────────────────────────────────────

const MIXED: usize = 8;

/// The mixed store unpacked, and its `M-ab` data.
fn mixed() -> (tempfile::TempDir, std::path::PathBuf) {
    let d = tempfile::TempDir::new().unwrap();
    let tgz = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store-0.8pre-mixed.tgz");
    assert!(std::process::Command::new("tar").arg("-xzf").arg(tgz).arg("-C").arg(d.path()).status().unwrap().success());
    let data = d.path().join("M-ab").join("data");
    (d, data)
}

/// `fresh` as the source reads it: its generation, dim, and every live
/// row's version.
async fn fresh(data: &Path) -> (u128, u32, BTreeMap<u64, u64>) {
    let locks = lock_source(data).unwrap();
    let content = reference::read_source(&locks).await.unwrap().unwrap();
    let ix = &content.indexes["fresh"];
    (ix.generation, ix.dim, ix.versions.clone())
}

/// What the run leaves undecided on the mixed store; it must be INCOMPLETE.
async fn mixed_undecided(data: &Path) -> Vec<String> {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    reads_as_its_reference(data).await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_source(data).unwrap();
    let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
    match convert(&locks, &dest, PrefixedKeys::Undeclared, &crate::convert::budget::test_budget(), Writer::Materialised).await.unwrap() {
        Converted::Incomplete(why) => why,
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
    let log = data.join(format!("shard-{shard}")).join("vindex-fresh").join("delta.log");
    let mut bytes = std::fs::read(&log).unwrap();
    assert!(bytes.starts_with(b"SKWL\x03"), "a V3 log");
    bytes.extend_from_slice(rec);
    std::fs::write(&log, bytes).unwrap();
}

/// An id no row of `fresh` has whose shard is not `shard`, and the version
/// after every one the index gave.
fn elsewhere(versions: &BTreeMap<u64, u64>, shard: usize) -> (u64, u64) {
    let id = (1_000_000u64..).find(|id| !versions.contains_key(id) && shard_for(&id.to_le_bytes(), MIXED) != shard).unwrap();
    (id, versions.values().max().copied().unwrap_or(0) + 1)
}

fn v2(tenant: u128, generation: u128, id: u64, version: u64) -> Vec<u8> {
    crate::shard::payload_blob_key(tenant, crate::shard::IndexGeneration::new(generation), "fresh", id, version)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_under_another_tenant_is_undecided() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    test_store::put(&data, shard_for(&id.to_le_bytes(), MIXED), &[(v2(OTHER, generation, id, version), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("a payload of row {id} of fresh under tenant {OTHER:#x}")]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_at_a_version_not_live_is_an_orphan() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    test_store::put(&data, shard_for(&id.to_le_bytes(), MIXED), &[(v2(0, generation, id, version + 5), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("payload of row {id} of fresh at version {}", version + 5), "an orphan blob"]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_of_a_generation_no_index_has_is_undecided() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    let other = generation ^ 0x5eed;
    test_store::put_routed(&data, MIXED, &[(v2(0, other, id, version), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("row {id} of fresh for generation {other:#x}"), "which no index of the source has"]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_0_7_payload_key_of_a_current_index_is_undecided() {
    let (_d, data) = mixed();
    let (_, _, versions) = fresh(&data).await;
    let &id = versions.keys().next().unwrap();
    test_store::put_routed(&data, MIXED, &[(test_store::payload_key("fresh", id), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("a 0.7 payload key of row {id} of fresh, a current index")]), "{why:?}");
}

/// A new row of `fresh` whose log record clears its payload, and a blob at
/// its version all the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_blob_where_the_log_clears_the_payload_is_undecided() {
    let (_d, data) = mixed();
    let (generation, dim, versions) = fresh(&data).await;
    // An id no row has, past every version the index gave.
    let id = (1_000_000u64..).find(|id| !versions.contains_key(id)).unwrap();
    let version = versions.values().max().copied().unwrap_or(0);
    let shard = shard_for(&id.to_le_bytes(), MIXED);
    append_v3(&data, shard, &v3_insert(id, version + 1, dim, None));
    test_store::put(&data, shard, &[(v2(0, generation, id, version + 1), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("the log clears the payload of row {id} of fresh")]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_routed_current_index_is_undecided() {
    let (_d, data) = mixed();
    let (_, dim, _) = fresh(&data).await;
    std::fs::write(data.join("router-fresh.bin"), test_store::router_v1(MIXED as u32, dim, 1, &vec![0.0; MIXED * dim as usize])).unwrap();
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &["index fresh is a routed current index"]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_row_on_a_shard_no_read_of_it_reaches_is_undecided() {
    let (_d, data) = mixed();
    let (_, dim, versions) = fresh(&data).await;
    let (id, version) = elsewhere(&versions, 2);
    append_v3(&data, 2, &v3_insert(id, version, dim, None));
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("row {id} of fresh is on shard-2, where no read of it goes")]), "{why:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_current_tombstone_on_a_shard_no_write_of_it_reaches_is_undecided() {
    let (_d, data) = mixed();
    let (_, _, versions) = fresh(&data).await;
    let (id, version) = elsewhere(&versions, 2);
    append_v3(&data, 2, &v3_delete(id, version));
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("a tombstone of {id} of fresh is on shard-2, where no write of it goes")]), "{why:?}");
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
        let generation = if e.name == "fresh" { e.generation ^ 1 } else { e.generation };
        b.extend_from_slice(&generation.to_le_bytes());
    }
    std::fs::write(&file, b).unwrap();
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &["index fresh has generation", "on shard-3", "elsewhere"]), "{why:?}");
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
            test_store::put(&data, shard_for(&id.to_le_bytes(), MIXED), &[(v2(0, generation, id, version), b"p".to_vec())]).await;
        }
        reads_as_its_reference(&data).await;
        let before = tree(&data);
        let _one_destination = crate::convert::DESTINATIONS.lock().await;
        let out = tempfile::TempDir::new().unwrap();
        let locks = lock_source(&data).unwrap();
        let dest = create_destination(&locks, &out.path().join("converted")).unwrap();
        let outcome = convert(&locks, &dest, PrefixedKeys::Undeclared, &crate::convert::budget::test_budget(), Writer::Materialised).await.unwrap();
        let Converted::Incomplete(why) = outcome else { panic!("blob {blob}: not left undecided: {outcome:?}") };
        assert!(names(&why, &[&format!("row {id} of fresh is on shard-2, where no read of it goes")]), "blob {blob}: {why:?}");
        drop(locks);
        assert_eq!(tree(&data), before, "blob {blob}: the source changed");
        assert!(dest.path().join(crate::conversion_marker::CONVERTING).exists(), "blob {blob}: no longer a conversion in progress");
        assert!(ShardSet::open(dest.path(), MIXED).is_err(), "blob {blob}: an ordinary open activated the destination");
    }
}

/// Every qualified store, as it is - decided or not - reads as its
/// reference reads it.
#[tokio::test(flavor = "multi_thread")]
async fn every_qualified_store_reads_as_its_reference() {
    let fixture = |name: &str| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    let (mut roots, mut kept) = (Vec::new(), Vec::new());
    for tgz in ["store-0.7.2.tgz", "store-0.7.2-history.tgz", "store-0.7.0-history.tgz", "store-0.7.2-tenants.tgz", "store-0.8pre-mixed.tgz"] {
        let d = tempfile::TempDir::new().unwrap();
        assert!(std::process::Command::new("tar").arg("-xzf").arg(fixture(tgz)).arg("-C").arg(d.path()).status().unwrap().success());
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
    assert!(versions.chunks_exact(8).any(|v| u64::from_le_bytes(v.try_into().unwrap()) > 0), "the base holds a version past zero");
    std::fs::write(run.join("versions.bin"), vec![0u8; versions.len()]).unwrap();
    std::fs::write(run.join("run.ok"), b"").unwrap();
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &["shard-0", "VersionOrder", "over an older layer's"]), "{why:?}");
}

/// A row of `fresh` live on its own shard, and a copy of it off its shard
/// whose log names another blob: the copy is undecided, and what it names
/// is not taken for the row's own payload.
#[tokio::test(flavor = "multi_thread")]
async fn a_copy_off_its_shard_names_nothing_for_the_row_on_its_own() {
    let (_d, data) = mixed();
    let (_, dim, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().find(|(id, _)| shard_for(&id.to_le_bytes(), MIXED) == 0).expect("a row on shard-0");
    let wrong = MIXED - 1;
    append_v3(&data, wrong, &v3_insert(id, version, dim, Some(version + 7)));
    let why = mixed_undecided(&data).await;
    assert!(names(&why, &[&format!("row {id} of fresh is on shard-{wrong}, where no read of it goes")]), "{why:?}");
    assert!(!names(&why, &[&format!("payload of row {id} of fresh")]), "the copy off its shard spoke for the row: {why:?}");
}

// ── What reading the indexes holds, on this thread's allocator. ───────────

/// The source at `root` read on this thread under `budget`: the outcome,
/// the heap's peak over the read, and the credit's.
fn read_measured(root: &Path, budget: &Budget) -> (io::Result<Result<SourceContent, crate::convert::diagnostics::Report>>, u64, u64) {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(test_store::ensure_logs(root, N));
    let locks = lock_source(root).unwrap();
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
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 4, shards: on_their_shards(&[1, 2, 3]) }]);
    let dim_at = 4 + 4 + 2 + name().len();
    for s in 0..N {
        let reg = src.path().join(format!("shard-{s}")).join("vindexes.registry");
        let mut bytes = std::fs::read(&reg).unwrap();
        bytes[dim_at..dim_at + 4].copy_from_slice(&(1u32 << 28).to_le_bytes());
        std::fs::write(&reg, bytes).unwrap();
    }
    let budget = Budget::new(1 << 30).unwrap();
    let (read, heap, credit) = read_measured(src.path(), &budget);
    let why = read.unwrap().unwrap_err();
    assert!(names(why.lines(), &["DimMismatch"]), "{:?}", why.lines());
    assert!(heap <= credit, "the read held {heap} B on a credit of {credit} B");
}

/// An index of no row, as wide as a poisoned one but consistent: read, and
/// no row's buffer made for it.
#[test]
fn an_index_of_no_row_makes_no_row_buffer() {
    let src = tempfile::TempDir::new().unwrap();
    test_store::write(src.path(), N, &[Index { name: &name(), dim: 1 << 28, shards: vec![Vec::new(); N] }]);
    let budget = Budget::new(1 << 30).unwrap();
    let (read, heap, credit) = read_measured(src.path(), &budget);
    let content = read.unwrap().unwrap();
    assert!(content.indexes[&name()].rows.is_empty());
    assert!(heap <= credit, "the read held {heap} B on a credit of {credit} B");
}

/// A row wider than what the budget has left once the sort is charged: the
/// refusal names the row's buffer, before it is made.
#[test]
fn a_row_the_budget_cannot_hold_is_refused_before_it_is_made() {
    let src = tempfile::TempDir::new().unwrap();
    // Wider than the sort's whole charge and the read windows together:
    // the read's peak is the row's.
    let dim = 1u32 << 23;
    let mut shards = vec![Vec::new(); N];
    shards[shard_for(&1u64.to_le_bytes(), N)].push((1u64, vec![0.5f32; dim as usize]));
    test_store::write(src.path(), N, &[Index { name: &name(), dim, shards }]);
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
    assert!(heap <= credit, "the read held {heap} B on a credit of {credit} B");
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
        assert!(output.status.success(), "the child failed\n{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
        let lines: Vec<&str> = stdout.lines().filter(|l| l.contains("ROW-BUFFER-ERROR")).collect();
        assert_eq!(lines.len(), 1, "{stdout}");
        assert!(lines[0].ends_with("ROW-BUFFER-ERROR failed=true deficit=0 reserved=0"), "{}", lines[0]);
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
    test_store::write(src.path(), N, &[Index { name: &name(), dim, shards }]);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(test_store::ensure_logs(src.path(), N));
    let locks = lock_source(src.path()).unwrap();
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
        let failed = read.is_err_and(|e| e.kind() == io::ErrorKind::Unsupported && e.get_ref().is_none());
        (failed, seen)
    };
    println!("ROW-BUFFER-ERROR failed={failed} deficit={} reserved={}", seen.deficit, budget.reserved());
}

/// A blob at the row's live version, on a shard that is not the row's:
/// the version alone does not make it the row's payload.
#[tokio::test(flavor = "multi_thread")]
async fn a_current_payload_at_the_live_version_off_the_row_s_shard_is_an_orphan() {
    let (_d, data) = mixed();
    let (generation, _, versions) = fresh(&data).await;
    let (&id, &version) = versions.iter().next().unwrap();
    let elsewhere = (shard_for(&id.to_le_bytes(), MIXED) + 1) % MIXED;
    test_store::put(&data, elsewhere, &[(v2(0, generation, id, version), b"p".to_vec())]).await;
    let why = mixed_undecided(&data).await;
    assert!(
        names(&why, &[&format!("shard-{elsewhere} holds a payload of row {id} of fresh at version {version}"), "an orphan blob"]),
        "{why:?}"
    );
}
