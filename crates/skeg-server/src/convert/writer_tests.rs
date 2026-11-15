// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The streamed conversion against the whole read, on every store the
//! conversion is qualified on; the writer's refusals; the files and memory it
//! holds.

use std::path::{Path, PathBuf};

use super::*;
use crate::convert::copy::PrefixedKeys;
use crate::convert::run::Outcome;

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

fn run(src: &Path, prefixed: PrefixedKeys) -> crate::convert::run::Report {
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let out = tempfile::TempDir::new().unwrap();
    crate::convert::run::run_with(src, &out.path().join("converted"), prefixed, 1 << 30)
}

/// What the whole read of `src` says is carried, or why it is undecided.
fn whole(
    src: &Path,
    prefixed: PrefixedKeys,
) -> Result<crate::convert::Carried, crate::convert::NotDecided> {
    let locks = crate::convert::lock_reopened(src).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(crate::convert::copy::carried_by_whole_read(
        &locks,
        &crate::convert::budget::test_budget(),
        scratch.path(),
        prefixed,
    ))
    .unwrap()
}

/// A store with a known history without its one undecidable record, as the
/// history tests carry it.
fn decided(store: &str) -> (tempfile::TempDir, PathBuf) {
    let d = unpack(&format!("{store}.tgz"));
    let data = d.path().join("data");
    let e: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join(format!("tests/fixtures/{store}.expected.json")),
        )
        .unwrap(),
    )
    .unwrap();
    let da3 = e["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["ambiguous"] == true)
        .unwrap()
        .clone();
    let shard = data.join(format!("shard-{}", da3["shard"].as_u64().unwrap()));
    let hex = da3["key"].as_str().unwrap();
    let key: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let vlog = skeg_core::vlog::VLog::open(&shard).await.unwrap();
            assert!(vlog.del(&key, skeg_core::Durability::Kernel).await.unwrap());
            vlog.flush().await.unwrap();
        });
    (d, data)
}

/// Every qualified store, streamed: the outcome the whole read reaches, and
/// for every VERIFIED one what it says is carried - VERIFIED being the
/// destination read back equal to the source, row by row, payload by
/// payload.
#[test]
fn every_qualified_store_streamed_is_verified_and_carries_what_the_whole_read_does() {
    if crate::convert::alone_in_a_child(
        "convert::writer::tests::every_qualified_store_streamed_is_verified_and_carries_what_the_whole_read_does",
    ) {
        return;
    }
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
    stores.push((
        "store-0.7.2-tenants".to_owned(),
        d,
        data,
        PrefixedKeys::Tenant,
    ));
    for variant in ["M-ab", "M-c", "M-d"] {
        let d = unpack("store-0.8pre-mixed.tgz");
        let data = d.path().join(variant).join("data");
        stores.push((variant.to_owned(), d, data, PrefixedKeys::Undeclared));
    }
    let mut verified = 0;
    for (what, _keep, data, prefixed) in &stores {
        let whole = whole(data, *prefixed);
        let streamed = run(data, *prefixed);
        // A store the whole read leaves undecided is undecided streamed too,
        // for the same reasons: the writer never runs on it.
        match (&whole, &streamed.outcome) {
            (Ok(a), Outcome::Verified(b)) => assert_eq!(a, b, "{what}: carried"),
            (Err(a), Outcome::Incomplete(b)) => assert_eq!(a, b, "{what}: undecided"),
            (a, b) => panic!(
                "{what}: the whole read {a:?}, streamed {b:?} ({:?})",
                streamed.stopped
            ),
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
    let shard = locks.shards().next().unwrap();
    // The most the open ever charges, measured on a budget with room: the
    // open's charge is taken while the measure's is still held.
    let roomy = Budget::new(1 << 30).unwrap();
    drop(
        super::super::source_kv::SourceKv::open(&locks, shard, &roomy)
            .await
            .map_err(|_| "refused")
            .unwrap(),
    );
    let opening = roomy.peak();
    // One byte short of it, then exactly it.
    let short = Budget::new(opening - 1).unwrap();
    match super::super::source_kv::SourceKv::open(&locks, shard, &short).await {
        Err(StreamError::Refused(r)) => assert!(r.to_string().contains("source shard"), "{r}"),
        Err(StreamError::Io(e)) => panic!("an I/O error, not a refusal: {e}"),
        Ok(_) => panic!("opened past its credit"),
    }
    assert_eq!(short.reserved(), 0);
    let enough = Budget::new(opening).unwrap();
    let kv = super::super::source_kv::SourceKv::open(&locks, shard, &enough)
        .await
        .map_err(|_| "refused")
        .unwrap();
    assert!(enough.reserved() <= opening);
    drop(kv);
    assert_eq!(enough.reserved(), 0);
}

const CHILD: &str = "SKEG_TEST_SOURCE_KV_WATCH";

/// The stores the watched opens run on: each of its shards opened once.
const WATCHED: [&str; 16] = [
    "store-0.7.2.tgz",
    "store-0.7.2-history.tgz",
    "store-0.7.2-tenants.tgz",
    "poisoned",
    "large",
    "large-crc",
    "large-kind",
    "large-cut",
    "large-crc-after-snapshot",
    "many-segments",
    "many-named",
    "long-path",
    "overwrite-delete",
    "batches",
    "batch-cut",
    "damaged-snapshot",
];

/// Shards of every watched store.
const WATCHED_SHARDS: usize = 8;

/// The parent's verdict on the child's run: it exited well, and reported
/// every store's every shard exactly once - none missing, none twice, none
/// not asked for - each with no deficit, the heap's peak within the
/// credit's, and nothing reserved once the shard was let go.
fn judge_watch(succeeded: bool, stdout: &str) -> Result<(), String> {
    if !succeeded {
        return Err("the child failed".to_owned());
    }
    let mut seen = std::collections::BTreeMap::new();
    for line in stdout
        .lines()
        .filter_map(|l| l.split_once("KV-WATCH ").map(|(_, m)| m))
    {
        let mut words = line.split(' ');
        let (Some(store), Some(shard)) = (
            words.next(),
            words.next().and_then(|w| w.strip_prefix("shard-")),
        ) else {
            return Err(format!("a line not understood: {line}"));
        };
        let field = |k: &str| -> Result<i64, String> {
            line.split(' ')
                .find_map(|f| f.strip_prefix(k))
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("no {k} in: {line}"))
        };
        if !WATCHED.contains(&store) {
            return Err(format!("a store not asked for: {line}"));
        }
        if seen
            .insert((store.to_owned(), shard.to_owned()), ())
            .is_some()
        {
            return Err(format!("reported twice: {line}"));
        }
        if field("deficit=")? != 0 {
            return Err(format!("a deficit: {line}"));
        }
        if field("heap_peak=")? > field("credit_peak=")? {
            return Err(format!("the heap's peak past the credit's: {line}"));
        }
        if field("reserved=")? != 0 {
            return Err(format!("credit left once the shard was let go: {line}"));
        }
    }
    let want = WATCHED.len() * WATCHED_SHARDS;
    for store in WATCHED {
        for shard in 0..WATCHED_SHARDS {
            if !seen.contains_key(&(store.to_owned(), shard.to_string())) {
                return Err(format!(
                    "{store} shard-{shard} not reported ({} of {want})",
                    seen.len()
                ));
            }
        }
    }
    if seen.len() != want {
        return Err(format!("{} reported, {want} asked for", seen.len()));
    }
    Ok(())
}

/// The verdict refuses a run that is not whole: a child that failed after
/// good lines, output cut short, a line twice, credit left, a deficit.
#[test]
fn the_watched_opens_verdict_refuses_what_is_not_a_whole_good_run() {
    let line = |store: &str, shard: usize, deficit: i64, reserved: i64| {
        format!(
            "KV-WATCH {store} shard-{shard} deficit={deficit} unwatched=1 credit=0 bytes=1 heap_peak=10 credit_peak=20 reserved={reserved}\n"
        )
    };
    let whole: String = WATCHED
        .iter()
        .flat_map(|s| (0..WATCHED_SHARDS).map(move |n| line(s, n, 0, 0)))
        .collect();
    assert_eq!(judge_watch(true, &whole), Ok(()));
    assert!(judge_watch(false, &whole).is_err(), "a failed child passed");
    let cut: String = whole.lines().take(95).map(|l| format!("{l}\n")).collect();
    assert!(judge_watch(true, &cut).is_err(), "a run cut short passed");
    assert!(judge_watch(true, "").is_err(), "an empty run passed");
    assert!(
        judge_watch(true, &format!("{cut}{}", line(WATCHED[0], 0, 0, 0))).is_err(),
        "a line twice passed"
    );
    let with = |bad: String| {
        let mut lines: Vec<String> = whole.lines().map(|l| format!("{l}\n")).collect();
        lines[40] = bad;
        lines.concat()
    };
    let (s40, n40) = (WATCHED[40 / WATCHED_SHARDS], 40 % WATCHED_SHARDS);
    assert!(
        judge_watch(true, &with(line(s40, n40, 1, 0))).is_err(),
        "a deficit passed"
    );
    assert!(
        judge_watch(true, &with(line(s40, n40, 0, 64))).is_err(),
        "credit left passed"
    );
    let over = format!(
        "KV-WATCH {s40} shard-{n40} deficit=0 unwatched=1 credit=0 bytes=1 heap_peak=30 credit_peak=20 reserved=0\n"
    );
    assert!(
        judge_watch(true, &with(over)).is_err(),
        "a heap past its credit passed"
    );
    assert!(
        judge_watch(true, &format!("{whole}{}", line("not-asked", 0, 0, 0))).is_err(),
        "a store not asked for passed"
    );
}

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
        if let Err(why) = judge_watch(out.status.success(), &stdout) {
            panic!("{why}\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
        }
        return;
    }
    // A store holds a descriptor per segment, and `many-segments` has 4097
    // on one shard: the limit raised as the server raises it at boot.
    let fds = skeg_platform::raise_fd_limit(8192);
    assert!(
        fds >= 8192,
        "the descriptor limit stays at {fds}, short of the 4097 segments of one shard"
    );
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let scenarios = WATCHED;
    for tgz in scenarios {
        let scenario = tgz;
        let poisoned = tgz == "poisoned";
        let large = tgz.starts_with("large");
        let tgz = if tgz.ends_with(".tgz") {
            tgz
        } else {
            "store-0.7.2.tgz"
        };
        let d = unpack(tgz);
        let mut data = d.path().join("data");
        let shard0 = data.join("shard-0");
        if scenario == "large-crc-after-snapshot" {
            rt.block_on(async {
                let v = skeg_core::vlog::VLog::open(&shard0).await.unwrap();
                v.write_snapshot().await.unwrap();
            });
        }
        if large {
            // A record three times the scan's chunk: its window is charged
            // before the measure and the open grow for it - and, damaged,
            // before it is found not to decode.
            rt.block_on(async {
                let v = skeg_core::vlog::VLog::open(&shard0).await.unwrap();
                v.set(
                    b"a-large-record",
                    &vec![5u8; 3 << 20],
                    skeg_core::Durability::Kernel,
                )
                .await
                .unwrap();
                v.flush().await.unwrap();
            });
            let seg = shard0.join("0000000000.seg");
            let bytes = std::fs::read(&seg).unwrap();
            let key = bytes
                .windows(14)
                .position(|w| w == b"a-large-record")
                .unwrap();
            let at = (key - 21) as u64;
            use std::os::unix::fs::FileExt;
            let f = std::fs::OpenOptions::new().write(true).open(&seg).unwrap();
            // The segment ends a little past the record, as a crash leaves it:
            // what follows a damaged record is read to tell zeros from data.
            let end = at + skeg_core::record::padded_record_size(14, 3 << 20) as u64 + 4096;
            match scenario {
                "large-crc" | "large-crc-after-snapshot" => {
                    f.write_all_at(&[0xAA], at + 21 + 14 + 1000).unwrap();
                    f.set_len(end).unwrap();
                }
                "large-kind" => {
                    f.write_all_at(&[0x7F], at + 20).unwrap();
                    f.set_len(end).unwrap();
                }
                "large-cut" => f.set_len(at + (2 << 20)).unwrap(),
                _ => {}
            }
        }
        match scenario {
            // Many versions of few keys, half of them deleted, and no
            // snapshot: the full scan compares versions and rereads them.
            "overwrite-delete" => rt.block_on(async {
                let v = skeg_core::vlog::VLog::open(&shard0).await.unwrap();
                for round in 0..40u32 {
                    for k in 0..50u32 {
                        v.set(
                            format!("ow-{k}").as_bytes(),
                            &vec![round as u8; 100 + k as usize],
                            skeg_core::Durability::Relaxed,
                        )
                        .await
                        .unwrap();
                    }
                    for k in (0..50u32).filter(|k| (k + round) % 2 == 0) {
                        v.del(format!("ow-{k}").as_bytes(), skeg_core::Durability::Relaxed)
                            .await
                            .unwrap();
                    }
                }
                v.flush().await.unwrap();
            }),
            // Batches of many members, held by recovery until each is whole;
            // cut, the last one is held as the file's end is checked.
            "batches" | "batch-cut" => {
                rt.block_on(async {
                    let v = skeg_core::vlog::VLog::open(&shard0).await.unwrap();
                    for b in 0..6u32 {
                        let keys: Vec<Vec<u8>> = (0..300u32)
                            .map(|m| format!("batch-{b}-{m:03}").into_bytes())
                            .collect();
                        let value = vec![b as u8; 2048];
                        let pairs: Vec<(&[u8], &[u8])> = keys
                            .iter()
                            .map(|k| (k.as_slice(), value.as_slice()))
                            .collect();
                        v.set_many(&pairs, skeg_core::Durability::Kernel)
                            .await
                            .unwrap();
                    }
                    v.flush().await.unwrap();
                });
                if scenario == "batch-cut" {
                    let seg = shard0.join("0000000000.seg");
                    let bytes = std::fs::read(&seg).unwrap();
                    let at = bytes.windows(11).position(|w| w == b"batch-5-299").unwrap();
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(&seg)
                        .unwrap()
                        .set_len(at as u64)
                        .unwrap();
                }
            }
            // A snapshot the checksum refuses: the open scans every segment.
            "damaged-snapshot" => {
                rt.block_on(async {
                    let v = skeg_core::vlog::VLog::open(&shard0).await.unwrap();
                    v.write_snapshot().await.unwrap();
                });
                let snap = shard0.join("index.snapshot");
                let mut bytes = std::fs::read(&snap).unwrap();
                let at = bytes.len() / 2;
                bytes[at] ^= 0xff;
                std::fs::write(&snap, bytes).unwrap();
            }
            _ => {}
        }
        if matches!(scenario, "overwrite-delete" | "batches" | "batch-cut") {
            let _ = std::fs::remove_file(shard0.join("index.snapshot"));
        }
        if scenario == "many-segments" || scenario == "many-named" {
            // Thousands of segments, empty: the measure lists them all.
            for id in 1..=4096u32 {
                std::fs::write(shard0.join(format!("{id:010}.seg")), b"").unwrap();
            }
        }
        if scenario == "many-named" {
            // A snapshot naming every one of them.
            let mut b = Vec::new();
            b.extend_from_slice(&0x534B_5350u32.to_le_bytes());
            b.push(2);
            b.extend_from_slice(&4096u16.to_le_bytes());
            b.extend_from_slice(&[0u8; 8 + 8]);
            b.extend_from_slice(&4096u32.to_le_bytes());
            for id in 1..=4096u16 {
                let key = format!("named-{id}");
                b.extend_from_slice(&(key.len() as u32).to_le_bytes());
                b.extend_from_slice(key.as_bytes());
                b.extend_from_slice(&0u32.to_le_bytes());
                b.extend_from_slice(&id.to_le_bytes());
                b.extend_from_slice(&0u32.to_le_bytes());
                b.extend_from_slice(&128u32.to_le_bytes());
            }
            let crc = crc32c::crc32c(&b);
            b.extend_from_slice(&crc.to_le_bytes());
            std::fs::write(shard0.join("index.snapshot"), b).unwrap();
        }
        if scenario == "long-path" {
            let mut deep = d.path().to_path_buf();
            for i in 0..7 {
                deep = deep.join(format!("{i}-{}", "p".repeat(100)));
            }
            std::fs::create_dir_all(&deep).unwrap();
            std::fs::rename(&data, deep.join("data")).unwrap();
            data = deep.join("data");
        }
        if poisoned {
            // A snapshot the checksum vouches for and the structure does not:
            // 300,001 entries declared, 300,000 there. Refused - and what
            // reading it costs has to be inside the open's charge.
            let mut b = Vec::new();
            b.extend_from_slice(&0x534B_5350u32.to_le_bytes());
            b.push(2);
            b.extend_from_slice(&[0u8; 2 + 8 + 8]);
            b.extend_from_slice(&300_001u32.to_le_bytes());
            for _ in 0..300_000 {
                b.extend_from_slice(&[0u8; 4 + 14]);
            }
            let crc = crc32c::crc32c(&b);
            b.extend_from_slice(&crc.to_le_bytes());
            std::fs::write(shard0.join("index.snapshot"), b).unwrap();
        }
        let read_values = scenario != "many-named";
        let locks = crate::convert::lock_reopened(&data).unwrap();
        for shard in locks.shards() {
            let (path, lock) = locks.shard_held(shard).unwrap();
            // The keys, from a read of the shard outside the watch.
            let keys = rt.block_on(async {
                let v = skeg_core::vlog::VLog::open_read_only_held(&path, lock)
                    .await
                    .unwrap();
                v.keys()
            });
            let budget = Budget::new(1 << 30).unwrap();
            let governor = budget.governor();
            // Armed inside the runtime: entering it allocates its own.
            let (read, (seen, heap_peak)) = rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                // The heap's peak, by the allocator's own process counters - a
                // second measure beside the watch's margin.
                let heap_before = crate::counting_allocator::process_live_bytes();
                crate::counting_allocator::process_reset_peak();
                let kv = super::super::source_kv::SourceKv::open(&locks, shard, &budget)
                    .await
                    .map_err(|_| "open")
                    .unwrap();
                let mut n = 0u64;
                for k in keys.iter().filter(|_| read_values) {
                    if let Some(held) = kv.value(k, &budget).map_err(|_| "read").unwrap() {
                        n += held.bytes().len() as u64;
                        drop(held);
                    }
                }
                drop(kv);
                let heap_peak = crate::counting_allocator::process_peak_bytes() - heap_before;
                (n, (watch.finish(), heap_peak))
            });
            println!(
                "KV-WATCH {scenario} shard-{shard} deficit={} unwatched={} credit={} bytes={read} heap_peak={heap_peak} credit_peak={} reserved={}",
                seen.deficit,
                seen.unwatched,
                seen.credit,
                budget.peak(),
                budget.reserved()
            );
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
    let mut many = IndexPlan {
        runs: Vec::new(),
        ..ix.clone()
    };
    for seq in 0..20u64 {
        many.runs.push((seq, ix.base.clone()));
    }
    let mut files = VectorFiles::new(&locks, &many);
    let mut a = vec![0u8; ix.dim as usize * 4];
    let mut b = vec![0u8; ix.dim as usize * 4];
    for round in 0..3 {
        for seq in 0..20u64 {
            let at = Location::Segment {
                run: Some(seq),
                row: round,
            };
            files.read(at, &mut a).unwrap();
            read_vector(
                &locks,
                &many,
                Location::Segment {
                    run: None,
                    row: round,
                },
                &mut b,
            )
            .unwrap();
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
    let rejected = crate::memory::MemoryRejected::NoHeadroom {
        reserved: 10,
        requested: 20,
        usable: 25,
    };
    let e = ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(rejected));
    match shard_error("writing rows of docs", e, 1 << 20) {
        WriteError::Refused(Refusal::Exceeds {
            requested,
            reserved,
            cap,
            ..
        }) => assert_eq!((requested, reserved, cap), (20, 10, 1 << 20)),
        other => panic!("{other:?}"),
    }
    match shard_error("writing rows of docs", ShardError::Unavailable, 1 << 20) {
        WriteError::Io(_) => {}
        other => panic!("an unavailable shard is not a refusal: {other:?}"),
    }
}

/// `SourceKv::open` of shard `shard` on a thread of its own: its outcome,
/// or `None` if it has not returned within five seconds - an open that
/// waits on a FIFO. Such a thread is left behind, holding its locks.
fn open_in_time(
    data: &Path,
    shard: usize,
    before: impl FnOnce(&Path),
) -> Option<Result<(), String>> {
    let locks = crate::convert::lock_reopened(data).unwrap();
    // The locks are taken; only now is the shard tampered with.
    before(&data.join(format!("shard-{shard}")));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let r = rt.block_on(super::super::source_kv::SourceKv::open(
            &locks, shard, &budget,
        ));
        let _ = tx.send(r.map(|_| ()).map_err(|e| match e {
            StreamError::Io(e) => e.to_string(),
            StreamError::Refused(r) => r.to_string(),
        }));
    });
    rx.recv_timeout(std::time::Duration::from_secs(5)).ok()
}

fn mkfifo(path: &Path) {
    assert!(
        std::process::Command::new("mkfifo")
            .arg(path)
            .status()
            .unwrap()
            .success()
    );
}

/// The source's KV, entered after the locks are taken, through names that
/// no longer are what the locks hold: a FIFO is refused at once, a link is
/// not followed, a shard directory put in place of the held one is not seen
/// at all - the held one is read. The source the locks hold stays as it was.
#[test]
fn a_source_shard_changed_after_its_locks_are_taken_is_refused_never_followed_or_waited_on() {
    type Tamper = fn(&Path);
    // `Some`: refused, saying so; `None`: the held shard opened.
    let cases: [(&str, Tamper, Option<&str>); 4] = [
        (
            "the snapshot replaced with a FIFO",
            |shard| {
                std::fs::remove_file(shard.join("index.snapshot")).unwrap();
                mkfifo(&shard.join("index.snapshot"));
            },
            Some("not a regular file"),
        ),
        (
            "the snapshot replaced with a link to a snapshot elsewhere",
            |shard| {
                let elsewhere = shard
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("elsewhere.snapshot");
                std::fs::rename(shard.join("index.snapshot"), &elsewhere).unwrap();
                std::os::unix::fs::symlink(&elsewhere, shard.join("index.snapshot")).unwrap();
            },
            Some("symbolic links"),
        ),
        (
            "a segment replaced with a FIFO",
            |shard| {
                std::fs::remove_file(shard.join("0000000000.seg")).unwrap();
                mkfifo(&shard.join("0000000000.seg"));
            },
            Some("regular file"),
        ),
        (
            "the shard directory replaced by another",
            |shard| {
                let held = shard.with_file_name("shard-held");
                std::fs::rename(shard, &held).unwrap();
                // Another store under the same name: its own lock, a snapshot
                // that does not decode - read, it could not be opened.
                std::fs::create_dir(shard).unwrap();
                for e in std::fs::read_dir(&held).unwrap() {
                    let e = e.unwrap();
                    if e.file_type().unwrap().is_file() && e.file_name() != skeg_platform::LOCK_FILE
                    {
                        std::fs::copy(e.path(), shard.join(e.file_name())).unwrap();
                    }
                }
                std::fs::write(shard.join("index.snapshot"), b"not a snapshot").unwrap();
                std::fs::write(shard.join(skeg_platform::LOCK_FILE), b"").unwrap();
            },
            None,
        ),
    ];
    let mut wrong = Vec::new();
    for (what, tamper, says) in cases {
        let d = unpack("store-0.7.2.tgz");
        let data = d.path().join("data");
        // A snapshot to repoint, written before the locks are taken.
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let v = skeg_core::vlog::VLog::open(&data.join("shard-0"))
                    .await
                    .unwrap();
                v.write_snapshot().await.unwrap();
            });
        assert!(
            data.join("shard-0").join("index.snapshot").exists(),
            "{what}: no snapshot to repoint"
        );
        match open_in_time(&data, 0, tamper) {
            None => wrong.push(format!("{what}: the open waited")),
            Some(Ok(())) if says.is_some() => wrong.push(format!("{what}: opened")),
            Some(Ok(())) => {}
            Some(Err(e)) => match says {
                Some(says) if e.contains(says) => {}
                _ => wrong.push(format!("{what}: {e}")),
            },
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A writer stopped by a refusal part way through owns no credit when it
/// returns - its counter, kept by the charges' lifetimes, says 0 - and the
/// run's budget is back to nothing once the destination is closed.
#[tokio::test(flavor = "multi_thread")]
async fn a_writer_stopped_part_way_owns_no_credit_when_it_returns() {
    let d = unpack("store-0.7.2.tgz");
    let data = d.path().join("data");
    let locks = crate::convert::lock_source(&data).unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = out.path().join("converted");
    std::fs::create_dir(&dest).unwrap();
    std::fs::write(
        dest.join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    // Room for the largest shard's KV open and its measure, then, beside the
    // open shard's index, the replay's sort at its least, its pipeline and a
    // window - not the engine's first promise of a chunk: refused after rows
    // were taken.
    let plan = {
        let scratch = Budget::new(64 << 20).unwrap();
        super::super::source072::plan::plan_vectors(&locks, &scratch).unwrap()
    };
    // The replay as the writer sizes it: its sort at the least that merges,
    // beside the larger of a read window and the pipeline's bound.
    let (mut opening, mut held, mut piped, mut read, mut tasked) = (0, 0, 0, 0, 0);
    for shard in locks.shards() {
        let roomy = Budget::new(1 << 30).unwrap();
        let kv = super::super::source_kv::SourceKv::open(&locks, shard, &roomy)
            .await
            .map_err(|_| "refused")
            .unwrap();
        held = held.max(roomy.reserved());
        for ix in plan.indexes.iter().filter(|ix| ix.shard == shard) {
            let ids =
                usize::try_from(super::super::source072::plan::facts_bound(&locks, ix).unwrap())
                    .unwrap();
            tasked = tasked.max((2 * IN_FLIGHT + 1).min(ids));
            let pipeline = pipeline_bytes(ix, ix.dim as usize, Some(&kv), &roomy, ids)
                .unwrap()
                .unwrap();
            let record = super::super::source072::stream::wal_record_max(ix.dim).unwrap() as u64;
            let reading = (REPLAY.window as u64 + record).max(2 * REPLAY.window as u64);
            piped = piped.max(pipeline);
            read = read.max(reading);
        }
        drop(kv);
        opening = opening.max(roomy.peak());
    }
    let create = |s: ShardSet| {
        let plan = &plan;
        async move {
            let mut created = std::collections::BTreeSet::new();
            for ix in &plan.indexes {
                if created.insert(ix.name.clone()) {
                    s.vindex_create_scoped(&ix.name, ix.dim, ix.kind.unwrap_or(4), 1)
                        .await
                        .unwrap();
                }
            }
            s
        }
    };
    // What the destination keeps once its indexes are made, and what their
    // making needs at its peak, measured on a twin destination.
    let (made, making) = {
        // As long a path as the destination's: a request's task copies it.
        let twin = out.path().join("twin-dest");
        std::fs::create_dir(&twin).unwrap();
        std::fs::write(
            twin.join(crate::conversion_marker::CONVERTING),
            b"a conversion in progress\n",
        )
        .unwrap();
        let roomy = Budget::new(1 << 30).unwrap();
        let s = create(
            ShardSet::open_for_conversion(&twin, locks.shards().len(), false, roomy.governor())
                .unwrap(),
        )
        .await;
        let made = roomy.reserved();
        s.shutdown().await.unwrap();
        (made, roomy.peak())
    };
    // The replay as the writer sizes it, once a destination's workers have
    // said what a request's task takes on a shard.
    let least = super::super::spill::least_charge(super::super::source072::plan::FACT_MAX).unwrap();
    let tasks = crate::shard::request_tasks_bytes(tasked).unwrap();
    let replay = least + (piped + tasks).max(read) + REPLAY.window as u64 + (64 << 10);
    // The source shard opens beside the destination's made indexes.
    // And the consumer's set of writes in flight, charged before the
    // producer sizes its sort: its nodes, past what the replay's slack holds.
    let cap = (made + opening)
        .max(held + made + replay + (16 << 10) * 4 + (256 << 10))
        .max(making);
    let budget = Budget::new(cap).unwrap();
    let s = create(
        ShardSet::open_for_conversion(&dest, locks.shards().len(), false, budget.governor())
            .unwrap(),
    )
    .await;
    let stats = WriterStats::default();
    let r = write_vectors(
        &s,
        &locks,
        &plan,
        &std::collections::BTreeSet::new(),
        &|_| true,
        &budget,
        out.path(),
        &stats,
    )
    .await;
    assert!(
        matches!(r, Err(WriteError::Refused(_))),
        "not refused part way: {r:?} under {cap} B (made {made}, opening {opening}, held {held}, replay {replay}, making {making})"
    );
    use std::sync::atomic::Ordering::Relaxed;
    assert!(
        stats.writer_credit_peak.load(Relaxed) > 0,
        "the writer never held a row: it proves nothing ({r:?} under {cap} B: made {made}, opening {opening}, held {held}, replay {replay}, making {making})"
    );
    assert_eq!(
        stats.writer_credit.load(Relaxed),
        0,
        "the counter kept credit no charge holds"
    );
    s.shutdown().await.unwrap();
    assert_eq!(
        budget.reserved(),
        0,
        "credit outlived the writer and the destination"
    );

    // The other side: the destination fails a write while rows wait in the
    // channel and others are in flight - the consumer stops, and what it and
    // the channel held is dropped, not handed over. Failpoints are the
    // process's: the index has a name no other test writes.
    let name = "writer-stopped-part-way".to_owned();
    let src = tempfile::TempDir::new().unwrap();
    let shards = (0..8u64)
        .map(|s| {
            (0..64u64)
                .map(|i| (s * 64 + i, vec![i as f32, 1.0, 0.5, 0.25]))
                .collect()
        })
        .collect();
    crate::convert::test_store::write(
        src.path(),
        8,
        &[crate::convert::test_store::Index {
            name: &name,
            dim: 4,
            shards,
        }],
    );
    crate::convert::test_store::ensure_logs(src.path(), 8).await;
    let locks = crate::convert::lock_reopened(src.path()).unwrap();
    let plan = super::super::source072::plan::plan_vectors(&locks, &Budget::new(64 << 20).unwrap())
        .unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let dest = out.path().join("converted");
    std::fs::create_dir(&dest).unwrap();
    std::fs::write(
        dest.join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(&dest, locks.shards().len(), false, budget.governor())
        .unwrap();
    let ix = &plan.indexes[0];
    s.vindex_create_scoped(&ix.name, ix.dim, ix.kind.unwrap_or(4), 1)
        .await
        .unwrap();
    // Disarmed when dropped, a failing assertion included.
    struct Armed(String);
    impl Drop for Armed {
        fn drop(&mut self) {
            crate::failpoint::disarm_at(crate::failpoint::WriteFailpoint::VectorCommit, &self.0);
        }
    }
    crate::failpoint::arm_at(crate::failpoint::WriteFailpoint::VectorCommit, &name);
    let armed = Armed(name);
    let stats = WriterStats::default();
    let r = write_vectors(
        &s,
        &locks,
        &plan,
        &std::collections::BTreeSet::new(),
        &|_| true,
        &budget,
        out.path(),
        &stats,
    )
    .await;
    drop(armed);
    assert!(
        matches!(r, Err(WriteError::Io(_))),
        "the failed write did not stop the writer: {r:?}"
    );
    assert!(stats.writer_credit_peak.load(Relaxed) > 0);
    assert_eq!(
        stats.writer_credit.load(Relaxed),
        0,
        "the counter kept credit the dropped charges no longer hold"
    );
    s.shutdown().await.unwrap();
    assert_eq!(
        budget.reserved(),
        0,
        "credit outlived the writer and the destination"
    );
}

/// The writer's counter follows its charges: up when one is taken or grown,
/// down when one is handed to a shard - counted there instead - or dropped.
#[test]
fn the_writer_counter_follows_its_charges_through_hand_over_and_drop() {
    use std::sync::atomic::Ordering::Relaxed;
    let budget = Budget::new(1 << 20).unwrap();
    let stats = WriterStats::default();
    let mut a = Tracked::new(budget.charge("a", 100).unwrap(), &stats);
    a.absorb(budget.charge("b", 50).unwrap());
    let c = Tracked::new(budget.charge("c", 30).unwrap(), &stats);
    assert_eq!(stats.writer_credit.load(Relaxed), 180);
    let handed = a.hand_over();
    assert_eq!(
        (
            stats.writer_credit.load(Relaxed),
            stats.credit_to_shards.load(Relaxed)
        ),
        (30, 150)
    );
    drop(c);
    assert_eq!(
        stats.writer_credit.load(Relaxed),
        0,
        "a dropped charge stayed counted"
    );
    assert_eq!(stats.writer_credit_peak.load(Relaxed), 180);
    assert_eq!(
        budget.reserved(),
        150,
        "the handed credit is the shard's now"
    );
    drop(handed);
    assert_eq!(budget.reserved(), 0);
}

/// A record past the scan's chunk whose window the budget cannot hold: the
/// open is RESOURCES, refused when the record's header gave its size, not
/// after the window was allocated.
#[tokio::test(flavor = "multi_thread")]
async fn a_record_whose_scan_window_does_not_fit_refuses_the_open_before_it_is_read() {
    let d = unpack("store-0.7.2.tgz");
    let shard = d.path().join("data/shard-0");
    {
        let v = skeg_core::vlog::VLog::open(&shard).await.unwrap();
        v.set(
            b"a-large-record",
            &vec![5u8; 3 << 20],
            skeg_core::Durability::Kernel,
        )
        .await
        .unwrap();
        v.flush().await.unwrap();
    }
    let locks = crate::convert::lock_reopened(&d.path().join("data")).unwrap();
    let budget = Budget::new(2 << 20).unwrap();
    match super::super::source_kv::SourceKv::open(&locks, 0, &budget).await {
        Err(StreamError::Refused(r)) => assert!(r.to_string().contains("measuring"), "{r}"),
        Err(StreamError::Io(e)) => panic!("an I/O error, not a refusal: {e}"),
        Ok(_) => panic!("opened past its budget"),
    }
    assert_eq!(budget.reserved(), 0);
}

/// A routed copy's bounds: refused where a sum or a conversion does not
/// fit, or the name a copy's key; a copy fits only at the index's width and
/// a payload at most the largest measured.
#[test]
fn routed_bounds_refuse_what_does_not_fit_and_fit_only_the_width() {
    let b = routed_bounds(1, 2, 5).unwrap();
    assert_eq!(
        b,
        RoutedBounds {
            width: 8,
            record: 14,
            sorted: 1 + 12 + 14
        }
    );
    assert!(b.fits(8, None) && b.fits(8, Some(0)) && b.fits(8, Some(5)));
    assert!(!b.fits(8, Some(6)) && !b.fits(12, None) && !b.fits(4, Some(0)));
    assert_eq!(
        routed_bounds(usize::from(u16::MAX), 0, 0).map(|b| b.sorted),
        Some(u64::from(u16::MAX) + 12 + 1)
    );
    assert_eq!(routed_bounds(usize::from(u16::MAX) + 1, 0, 0), None);
    assert_eq!(routed_bounds(1, usize::MAX / 4 + 1, 0), None);
    assert_eq!(routed_bounds(1, usize::MAX / 4, 0), None);
    assert_eq!(routed_bounds(1, 0, u64::MAX), None);
}

/// Set in the producer test's child: small sorts are the process's.
const PRODUCER_CHILD: &str = "SKEG_TEST_PRODUCER_REPLAY";

/// The producer's replay takes the replay memory the run selects: with the
/// test's small sorts, an index of a few thousand rows spills its replay sort
/// on the producer's own thread. In production that memory is `REPLAY`,
/// unchanged.
#[test]
fn the_producer_replays_with_the_selected_memory() {
    assert_eq!(
        (REPLAY.sort, REPLAY.window),
        (16 << 20, 256 << 10),
        "the production replay changed"
    );
    if std::env::var_os(PRODUCER_CHILD).is_some() {
        producer_spills_in_this_process();
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "convert::writer::tests::the_producer_replays_with_the_selected_memory",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(PRODUCER_CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let spilled: u64 = stdout
        .lines()
        .find_map(|l| l.split_once("PRODUCER-REPLAY spilled=").map(|(_, n)| n))
        .unwrap_or_else(|| panic!("no measure from the child: {stdout}"))
        .trim()
        .parse()
        .unwrap();
    assert!(
        spilled > 0,
        "the producer's replay sort never spilled under small sorts: it did not take the selected memory"
    );
}

/// In the child: one shard, one index of 4000 rows, the producer run on this
/// thread against a consumer that drops every row.
fn producer_spills_in_this_process() {
    use std::sync::atomic::Ordering;
    super::super::classify::SMALL_SORTS.store(true, Ordering::Release);
    let name = "producer-replay-memory";
    let src = tempfile::TempDir::new().unwrap();
    let rows = vec![(0..4000u64).map(|i| (i, vec![i as f32, 1.0])).collect()];
    crate::convert::test_store::write(
        src.path(),
        1,
        &[crate::convert::test_store::Index {
            name,
            dim: 2,
            shards: rows,
        }],
    );
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(crate::convert::test_store::ensure_logs(src.path(), 1));
    let locks = crate::convert::lock_reopened(src.path()).unwrap();
    let budget = Budget::new(64 << 20).unwrap();
    let plan = super::super::source072::plan::plan_vectors(&locks, &budget).unwrap();
    let ix = &plan.indexes[0];
    let tenant = super::super::copy::index_tenant(&ix.name).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let stats = WriterStats::default();
    let pipeline = Pipeline::default();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Item<'_>>(IN_FLIGHT);
    let before = super::super::spill::events().0;
    let produced = std::thread::scope(|scope| {
        scope.spawn(move || while rx.blocking_recv().is_some() {});
        produce(
            &locks,
            ix,
            tenant,
            ix.dim as usize,
            Some(skeg_core::partition::KeyPartition::WHOLE),
            &budget,
            scratch.path(),
            &stats,
            &pipeline,
            0,
            tx,
        )
    });
    assert!(produced.is_ok(), "{produced:?}");
    println!(
        "PRODUCER-REPLAY spilled={}",
        super::super::spill::events().0 - before
    );
}

/// One index's pipeline with the destination's writes held: every owner
/// reaches its bound at once and stays there - `IN_FLIGHT` writes in the
/// consumer, `IN_FLIGHT` rows in the channel, and the one row the producer
/// has built and is sending - each with its credit; released, all of it
/// drains and the credit comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_pipeline_fills_to_its_bound_and_drains() {
    use crate::shard::hold;
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Acquire;
    let name = "pipeline-held-full";
    let rows = 4 * IN_FLIGHT as u64;
    let src = tempfile::TempDir::new().unwrap();
    let shard_rows = vec![(0..rows).map(|i| (i, vec![i as f32, 1.0])).collect()];
    crate::convert::test_store::write(
        src.path(),
        1,
        &[crate::convert::test_store::Index {
            name,
            dim: 2,
            shards: shard_rows,
        }],
    );
    crate::convert::test_store::ensure_logs(src.path(), 1).await;
    let locks = crate::convert::lock_reopened(src.path()).unwrap();
    let plan = super::super::source072::plan::plan_vectors(&locks, &Budget::new(64 << 20).unwrap())
        .unwrap();
    let ix = &plan.indexes[0];
    let out = tempfile::TempDir::new().unwrap();
    let dest = out.path().join("converted");
    std::fs::create_dir(&dest).unwrap();
    std::fs::write(
        dest.join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let s = ShardSet::open_for_conversion(&dest, 1, false, budget.governor()).unwrap();
    s.vindex_create_scoped(&ix.name, ix.dim, ix.kind.unwrap_or(4), 1)
        .await
        .unwrap();
    let kv = super::super::source_kv::SourceKv::open(&locks, 0, &budget)
        .await
        .unwrap();
    let stats = Arc::new(WriterStats::default());
    hold::arm(&ix.name);
    // Released however the test ends: nothing stays held for another.
    struct Release(String);
    impl Drop for Release {
        fn drop(&mut self) {
            hold::release(&self.0);
        }
    }
    let release = Release(ix.name.clone());
    let watcher = {
        let (stats, budget, name) = (stats.clone(), budget.clone(), ix.name.clone());
        std::thread::spawn(move || {
            // (consumer's held writes, rows taken, in the channel, the producer's own)
            let state = || {
                let (begun, done, taken) = (
                    stats.sends_begun.load(Acquire),
                    stats.sends_done.load(Acquire),
                    stats.taken.load(Acquire),
                );
                (
                    hold::waiting(&name) as u64,
                    taken,
                    done - taken,
                    begun - done,
                )
            };
            let full = (IN_FLIGHT as u64, IN_FLIGHT as u64, IN_FLIGHT as u64, 1);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            let seen = loop {
                let now = state();
                if now == full || std::time::Instant::now() > deadline {
                    break now;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            };
            // Held, nothing can move: the state is a fixpoint, not a moment.
            std::thread::sleep(std::time::Duration::from_millis(200));
            let after = state();
            let reserved = budget.reserved();
            hold::release(&name);
            (seen, after, reserved)
        })
    };
    let scratch = tempfile::TempDir::new().unwrap();
    let written = write_index(&s, &locks, ix, Some(&kv), &budget, scratch.path(), &stats).await;
    drop(release);
    let (seen, after, reserved) = watcher.join().unwrap();
    let full = (IN_FLIGHT as u64, IN_FLIGHT as u64, IN_FLIGHT as u64, 1);
    assert_eq!(
        seen, full,
        "(held writes, taken, in the channel, the producer's) never reached the pipeline's bound"
    );
    assert_eq!(after, full, "the held pipeline moved");
    let row = crate::shard::row_write_bytes(&ix.name, 2, None).unwrap()
        + crate::shard::blob_key_bytes(&ix.name).unwrap();
    assert!(
        reserved >= (2 * IN_FLIGHT as u64 + 1) * row,
        "held full, the budget had {reserved} reserved, short of every owner's row ({row} each)"
    );
    assert!(written.is_ok(), "{written:?}");
    assert_eq!(stats.rows.load(Acquire), rows);
    drop(kv);
    s.shutdown().await.unwrap();
    assert_eq!(budget.reserved(), 0, "credit outlived the drained pipeline");
}

/// What reads a replay's sort full: a segment's two windows, or the log's
/// window and its longest record from the dim at which that is longer.
#[test]
fn a_replay_reads_two_windows_or_a_window_and_the_longest_record() {
    let window = REPLAY.window;
    let two = 2 * window as u64;
    assert_eq!(window, 256 << 10, "the dims below are this window's");
    assert_eq!(replay_reading_bytes(window, 16), Some(two));
    // A record of 4·dim + 30 B passes the window at dim 65 529.
    assert_eq!(replay_reading_bytes(window, 65_528), Some(two));
    assert_eq!(replay_reading_bytes(window, 65_529), Some(two + 2));
    assert_eq!(
        replay_reading_bytes(window, skeg_vector::MAX_VECTOR_DIM),
        Some(two + 30)
    );
    assert_eq!(replay_reading_bytes(64, 16), Some(64 + 4 * 16 + 30));
    assert_eq!(replay_reading_bytes(usize::MAX, 16), None);
}

/// A shard none of whose indexes has a payload, as the verdict counted, is
/// written without opening its source keys: every row written, none with a
/// payload. Told it may hold some, the writer opens it.
#[tokio::test(flavor = "multi_thread")]
async fn a_shard_whose_indexes_have_no_payload_is_written_without_its_keys() {
    use std::sync::atomic::Ordering::Relaxed;
    let name = "writer-no-payloads".to_owned();
    let src = tempfile::TempDir::new().unwrap();
    let shards = (0..8u64)
        .map(|s| {
            (0..64u64)
                .map(|i| (s * 64 + i, vec![i as f32, 1.0, 0.5, 0.25]))
                .collect()
        })
        .collect();
    crate::convert::test_store::write(
        src.path(),
        8,
        &[crate::convert::test_store::Index {
            name: &name,
            dim: 4,
            shards,
        }],
    );
    crate::convert::test_store::ensure_logs(src.path(), 8).await;
    let locks = crate::convert::lock_reopened(src.path()).unwrap();
    let plan = super::super::source072::plan::plan_vectors(&locks, &Budget::new(64 << 20).unwrap())
        .unwrap();
    for may_hold in [false, true] {
        let out = tempfile::TempDir::new().unwrap();
        let dest = out.path().join("converted");
        std::fs::create_dir(&dest).unwrap();
        std::fs::write(
            dest.join(crate::conversion_marker::CONVERTING),
            b"a conversion in progress\n",
        )
        .unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let s =
            ShardSet::open_for_conversion(&dest, locks.shards().len(), false, budget.governor())
                .unwrap();
        let ix = &plan.indexes[0];
        s.vindex_create_scoped(&ix.name, ix.dim, ix.kind.unwrap_or(4), 1)
            .await
            .unwrap();
        let stats = WriterStats::default();
        write_vectors(
            &s,
            &locks,
            &plan,
            &std::collections::BTreeSet::new(),
            &|_| may_hold,
            &budget,
            out.path(),
            &stats,
        )
        .await
        .unwrap();
        assert_eq!(
            stats.rows.load(Relaxed),
            512,
            "may hold payloads: {may_hold}"
        );
        assert_eq!(
            stats.payloads.load(Relaxed),
            0,
            "may hold payloads: {may_hold}"
        );
        assert_eq!(
            stats.source_shards.load(Relaxed),
            if may_hold { 8 } else { 0 },
            "may hold payloads: {may_hold}"
        );
        s.shutdown().await.unwrap();
        assert_eq!(budget.reserved(), 0);
    }
}
