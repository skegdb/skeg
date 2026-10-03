//! The streamed vector writer against the materialised one, on every store
//! the conversion is qualified on; its refusals; the files and memory it
//! holds.

use std::path::{Path, PathBuf};

use super::*;
use crate::convert::copy::{PrefixedKeys, Writer};
use crate::convert::run::Outcome;

fn unpack(tgz: &str) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{tgz}"));
    let st = std::process::Command::new("tar").arg("-xzf").arg(path).arg("-C").arg(d.path()).status().unwrap();
    assert!(st.success());
    d
}

fn run(src: &Path, prefixed: PrefixedKeys, writer: Writer) -> crate::convert::run::Report {
    let out = tempfile::TempDir::new().unwrap();
    crate::convert::run::run_with_writer(src, &out.path().join("converted"), prefixed, 1 << 30, writer)
}

/// A store with a known history without its one undecidable record, as the
/// history tests carry it.
fn decided(store: &str) -> (tempfile::TempDir, PathBuf) {
    let d = unpack(&format!("{store}.tgz"));
    let data = d.path().join("data");
    let e: serde_json::Value = serde_json::from_slice(
        &std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{store}.expected.json"))).unwrap(),
    )
    .unwrap();
    let da3 = e["records"].as_array().unwrap().iter().find(|r| r["ambiguous"] == true).unwrap().clone();
    let shard = data.join(format!("shard-{}", da3["shard"].as_u64().unwrap()));
    let hex = da3["key"].as_str().unwrap();
    let key: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
        let vlog = skeg_core::vlog::VLog::open(&shard).await.unwrap();
        assert!(vlog.del(&key, skeg_core::Durability::Kernel).await.unwrap());
        vlog.flush().await.unwrap();
    });
    (d, data)
}

/// Every qualified store, streamed: the outcome the materialised writer
/// reaches, and for every VERIFIED one the same carried - VERIFIED being the
/// destination read back equal to the source read whole, row by row,
/// payload by payload.
#[test]
fn every_qualified_store_streamed_is_verified_and_carries_what_the_whole_write_does() {
    let mut stores: Vec<(String, tempfile::TempDir, PathBuf, PrefixedKeys)> = Vec::new();
    let d = unpack("store-0.7.2.tgz");
    let data = d.path().join("data");
    stores.push(("store-0.7.2".to_owned(), d, data, PrefixedKeys::Undeclared));
    for store in ["store-0.7.2-history", "store-0.7.0-history"] {
        let (d, data) = decided(store);
        stores.push((store.to_owned(), d, data, PrefixedKeys::Undeclared));
    }
    let d = unpack("store-0.7.2-tenants.tgz");
    let data = d.path().join("data");
    stores.push(("store-0.7.2-tenants".to_owned(), d, data, PrefixedKeys::Tenant));
    for variant in ["M-ab", "M-c", "M-d"] {
        let d = unpack("store-0.8pre-mixed.tgz");
        let data = d.path().join(variant).join("data");
        stores.push((variant.to_owned(), d, data, PrefixedKeys::Undeclared));
    }
    let mut verified = 0;
    for (what, _keep, data, prefixed) in &stores {
        let whole = run(data, *prefixed, Writer::Materialised);
        let streamed = run(data, *prefixed, Writer::Streaming);
        // A store the whole read leaves undecided is undecided streamed too,
        // for the same reasons: the writer never runs on it.
        match (&whole.outcome, &streamed.outcome) {
            (Outcome::Verified(a), Outcome::Verified(b)) => assert_eq!(a, b, "{what}: carried"),
            (Outcome::Incomplete(a), Outcome::Incomplete(b)) => assert_eq!(a, b, "{what}: undecided"),
            (a, b) => panic!("{what}: materialised {a:?} ({:?}), streamed {b:?} ({:?})", whole.stopped, streamed.stopped),
        }
        verified += usize::from(matches!(streamed.outcome, Outcome::Verified(_)));
    }
    assert_eq!(verified, 5, "the stores expected VERIFIED");
}

/// A source shard whose key index cannot fit is refused before anything of
/// it is allocated: RESOURCES, the credit back where it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_source_shard_whose_index_does_not_fit_is_refused_before_it_is_opened() {
    let d = unpack("store-0.7.2-history.tgz");
    let locks = crate::convert::lock_source(&d.path().join("data")).unwrap();
    let shard = locks.shards()[0];
    let (path, _) = locks.shard_held(shard).unwrap();
    let (_, opening) = super::super::source_kv::shard_open_bytes(&path).unwrap().unwrap();
    // The open's charge is taken while the measurement's window is still
    // held: one byte short of both, then exactly both.
    let opening = opening + skeg_core::segment::SCAN_WINDOW as u64;
    let short = Budget::new(opening - 1).unwrap();
    match super::super::source_kv::SourceKv::open(&locks, shard, &short).await {
        Err(StreamError::Refused(r)) => assert!(r.to_string().contains("source shard"), "{r}"),
        Err(StreamError::Io(e)) => panic!("an I/O error, not a refusal: {e}"),
        Ok(_) => panic!("opened past its credit"),
    }
    assert_eq!(short.reserved(), 0);
    let enough = Budget::new(opening).unwrap();
    let kv = super::super::source_kv::SourceKv::open(&locks, shard, &enough).await.map_err(|_| "refused").unwrap();
    assert!(enough.reserved() <= opening);
    drop(kv);
    assert_eq!(enough.reserved(), 0);
}

const CHILD: &str = "SKEG_TEST_SOURCE_KV_WATCH";

/// Opening a source shard and reading every value of it, every thread
/// watched against the budget: what the open and the reads hold is inside
/// what they charged.
#[test]
fn opening_a_source_shard_and_reading_it_stays_inside_its_charge() {
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::writer::tests::opening_a_source_shard_and_reading_it_stays_inside_its_charge",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let seen: Vec<&str> = stdout.lines().filter_map(|l| l.split_once("KV-WATCH ").map(|(_, m)| m)).collect();
        assert!(!seen.is_empty(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
        // The store's group committer is a task that ends after the store is
        // let go and the runtime next runs it; its cell can outlive the
        // credit by a few dozen bytes (see `SourceKv::close`). Bounded here,
        // and every value shown; zero waits for a close that joins it.
        for line in seen {
            let deficit: i64 = line.split(' ').find_map(|f| f.strip_prefix("deficit=")).unwrap().parse().unwrap();
            assert!(deficit <= 4096, "{line}");
        }
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for tgz in ["store-0.7.2.tgz", "store-0.7.2-history.tgz", "store-0.7.2-tenants.tgz"] {
        let d = unpack(tgz);
        let locks = crate::convert::lock_source(&d.path().join("data")).unwrap();
        for shard in locks.shards() {
            let (path, lock) = locks.shard_held(shard).unwrap();
            // The keys, from a read of the shard outside the watch.
            let keys = rt.block_on(async {
                let v = skeg_core::vlog::VLog::open_read_only_held(&path, lock).await.unwrap();
                v.keys()
            });
            let budget = Budget::new(1 << 30).unwrap();
            let governor = budget.governor();
            // Armed inside the runtime: entering it allocates its own.
            let (read, seen) = rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                let kv = super::super::source_kv::SourceKv::open(&locks, shard, &budget).await.map_err(|_| "open").unwrap();
                let mut n = 0u64;
                for k in &keys {
                    if let Some((v, charge)) = kv.value(k, &budget).await.map_err(|_| "read").unwrap() {
                        n += v.len() as u64;
                        drop((v, charge));
                    }
                }
                kv.close().await;
                (n, watch.finish())
            });
            println!("KV-WATCH {tgz} shard-{shard} deficit={} unwatched={} credit={} bytes={read}", seen.deficit, seen.unwatched, seen.credit);
        }
    }
}

/// An index of many runs read row after row holds at most `OPEN_FILES`
/// descriptors, and reads what a fresh open reads.
#[test]
fn a_writer_over_many_runs_holds_a_bounded_number_of_files() {
    use super::super::source072::plan::{IndexPlan, OPEN_FILES, VectorFiles, read_vector};
    use crate::convert::fold::Location;
    let d = unpack("store-0.7.2-history.tgz");
    let data = d.path().join("data");
    let locks = crate::convert::lock_source(&data).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let plan = super::super::source072::plan::plan_vectors(&locks, &budget).unwrap();
    let ix = plan.indexes.first().expect("an index").clone();
    // Twenty runs, each the base again under another sequence.
    let mut many = IndexPlan { runs: Vec::new(), ..ix.clone() };
    for seq in 0..20u64 {
        many.runs.push((seq, ix.base.clone()));
    }
    let mut files = VectorFiles::new(&locks, &many);
    let mut a = vec![0u8; ix.dim as usize * 4];
    let mut b = vec![0u8; ix.dim as usize * 4];
    for round in 0..3 {
        for seq in 0..20u64 {
            let at = Location::Segment { run: Some(seq), row: round };
            files.read(at, &mut a).unwrap();
            read_vector(&locks, &many, Location::Segment { run: None, row: round }, &mut b).unwrap();
            assert_eq!(a, b, "run {seq} row {round}");
            assert!(files.held() <= OPEN_FILES, "{} files held", files.held());
        }
    }
    assert_eq!(files.held(), OPEN_FILES);
}

/// The destination engine's refusal of memory is the run's RESOURCES, its
/// numbers kept: never an I/O error's prose.
#[test]
fn an_engine_refusal_of_memory_stays_a_refusal() {
    let rejected = crate::memory::MemoryRejected::NoHeadroom { reserved: 10, requested: 20, usable: 25 };
    let e = ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(rejected));
    match shard_error("writing rows of docs", e, 1 << 20) {
        WriteError::Refused(Refusal::Exceeds { requested, reserved, cap, .. }) => assert_eq!((requested, reserved, cap), (20, 10, 1 << 20)),
        other => panic!("{other:?}"),
    }
    match shard_error("writing rows of docs", ShardError::Unavailable, 1 << 20) {
        WriteError::Io(_) => {}
        other => panic!("an unavailable shard is not a refusal: {other:?}"),
    }
}
