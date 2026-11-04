// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Release gate for bounded payload memory: fold, warm and rebuild
//! under a real Linux cgroup, in each of the three states a restart can find
//! `payload.idx` in.
//!
//! Ignored: run via `scripts/check-payload-memory-cgroup.sh`, which supplies
//! the container's real `memory.max`/`memory.peak`/`memory.events`,
//! `memory.stat` and PSI. Running this on a developer shell without
//! `memory.max` proves nothing about a bound - only that the process did not
//! crash on whatever this host happened to have free.
//!
//! The fixture is sized to approach the declared budget, not merely survive
//! it: a payload too small to matter would exercise recovery under a cgroup
//! rather than the governor under real pressure, which is the risk this gate
//! exists for. Each row's payload is one field whose value is
//! [`payload_value`] - deterministic, high-cardinality (unique per id) and
//! high-entropy (a SplitMix64 stream, not a repeating pattern), so its cost
//! is dominated by its own length rather than by fixed per-entry overhead,
//! and a rerun of the same env vars reproduces the identical fixture (see
//! `fixture_digest` in the runner script).

use bytes::Bytes;
use skeg_server::memory::Budget;
use skeg_server::payload::{Filter, Value};
use skeg_server::shard::ShardSet;

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn vector(id: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|column| ((id.wrapping_mul(31) ^ column.wrapping_mul(17)) % 997) as f32 / 997.0)
        .collect()
}

/// `bytes` hex characters (`bytes / 2` bytes' worth) of a SplitMix64 stream
/// seeded from `id`. Deterministic - the same `id` always yields the same
/// text - and, unlike `format!("v{id}")`, long and irregular enough that its
/// cost in `PayloadIndex` is the text length, not the fixed per-entry
/// overhead the estimator would otherwise dominate.
fn payload_value(id: usize, hex_chars: usize) -> String {
    let mut state = (id as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xA5A5_A5A5_A5A5_A5A5);
    let mut out = String::with_capacity(hex_chars);
    while out.len() < hex_chars {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push_str(&format!("{z:016x}"));
    }
    out.truncate(hex_chars);
    out
}

/// `memory.current` and the `anon`/`file` split from `memory.stat`, read
/// directly rather than through the governor: the first real run found a
/// `memory.peak` far above anything `reserved_bytes()` tracked, and the
/// governor's OWN headroom already charges `file` the same as `anon` (see
/// `skeg-platform`'s cgroup reader) - so telling them apart here, per
/// phase, is what turns "something untracked grew" into "which phase, and
/// was it page cache or anonymous memory."
fn cgroup_reading() -> Option<(u64, u64, u64)> {
    let current: u64 = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let stat = std::fs::read_to_string("/sys/fs/cgroup/memory.stat").ok()?;
    let field = |name: &str| {
        stat.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    };
    Some((current, field("anon"), field("file")))
}

/// One phase's reservation and cgroup reading, logged so the receipt's log
/// carries the trajectory (ingest growing it, each fold folding it back
/// down) even when nothing downstream asserts on the exact number.
fn log_phase(label: &str, reserved_bytes: u64) {
    match cgroup_reading() {
        Some((current, anon, file)) => println!(
            "phase {label}: reserved_bytes={reserved_bytes} cgroup_current={current} \
             cgroup_anon={anon} cgroup_file={file}"
        ),
        None => println!("phase {label}: reserved_bytes={reserved_bytes} (no cgroup reading)"),
    }
}

/// Ingest `rows` payload-carrying vectors in three phases, forcing a real
/// snapshot+fold between each of the first two: the plan's "at least two
/// snapshot/fold cycles during ingest," not one fold after ingest stopped.
///
/// Returns the ingested ids and the reservation right after ingest ends -
/// the caller's final snapshot/shutdown checkpoint is its own concern.
async fn ingest_with_two_folds(
    shards: &ShardSet,
    name: &str,
    dim: usize,
    rows: usize,
    hex_chars: usize,
) -> Vec<usize> {
    let batch = (rows / 3).max(1);
    let mut ids = Vec::with_capacity(rows);
    for phase in 0..3 {
        for i in 0..batch {
            let id = phase * batch + i;
            let payload = Bytes::from(format!("tag={}", payload_value(id, hex_chars)));
            if let Err(e) = shards
                .vset(name, id as u64, vector(id, dim), 0, None, Some(payload))
                .await
            {
                log_phase(
                    &format!("ingest-{phase}-refused-at-row-{i}"),
                    shards.memory().reserved_bytes(),
                );
                panic!("ingest must be admitted under the declared budget: {e:?}");
            }
            ids.push(id);
        }
        let after_ingest = shards.memory().reserved_bytes();
        log_phase(&format!("ingest-{phase}"), after_ingest);
        if phase < 2 {
            shards.write_snapshot_and_payload_indexes().await;
            let after_fold = shards.memory().reserved_bytes();
            log_phase(&format!("fold-{phase}"), after_fold);
            // The fold moves the payload delta this phase just grew into a
            // mapped file; a credit that is not released after a fold would
            // show here as a reservation the fold did not shrink at all.
            assert!(
                after_fold < after_ingest,
                "fold-{phase} did not release any payload credit: \
                 after_ingest={after_ingest} after_fold={after_fold}"
            );
        }
    }
    ids
}

/// What a restart can find `payload.idx` in.
#[derive(Clone, Copy, Debug)]
enum Cache {
    /// The file the last clean shutdown wrote: current stamp, valid CRC.
    Valid,
    /// Missing entirely - a snapshot that never made it, or a fresh volume.
    Absent,
    /// Present but damaged: a truncated write, a bit flip, a wrong host's
    /// leftover. `DiskPostings::open`'s CRC and span checks must refuse it,
    /// not serve it.
    Corrupted,
}

/// Slack absorbed by chunked (1 MiB) reservation rounding inside the
/// governor: a real leak grows by many rows' worth of payload, not by one
/// chunk of rounding noise, so this stays far tighter than the growth this
/// gate exists to catch.
const SETTLED_SLACK_BYTES: u64 = 2 * 1024 * 1024;

async fn run_case(cache: Cache) {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let dim = setting("SKEG_CGROUP_DIM", 16);
    // Calibrated by MEASUREMENT on the gate's own cgroup, not by formula.
    //
    // The previous numbers (3.600 at 256 MiB, 8.600 at 512) came from
    // `rows * hex_chars * 2` against ~60% of usable room, and they were
    // derived while the payload accounting under-counted what a `BTreeMap`
    // really costs. With the accounting corrected the same rows need
    // materially more admitted credit, and both cells failed for it: at 512
    // the ingest itself was refused mid-phase, at 256 the FOLD was refused
    // because it must now admit its candidate BESIDE the live payload
    // rather than shrinking the live promise into it.
    //
    // What decides feasibility is therefore not the peak but whether the
    // fold's candidate still fits beside everything already held. Measured
    // on Linux at hex_chars 16.000, `memory.peak` against the declared
    // limit, every phase passing: 1.200 rows at 256 MiB peaks at 67% for a
    // valid cache, 77% for the corrupted rebuild - the most expensive of
    // the three; 2.800 rows at 512 MiB peaks at 75%. 3.200 at 512 also
    // passes but peaks at 85%, which leaves no room for the spread between
    // cases, so it is not the number chosen.
    //
    // These leave room, in the order they are spent: the Disk/Vamana index
    // and its re-rank cache, the live payload and its credit, the snapshot
    // plus the page cache it leaves charged, the fold's candidate, and the
    // margin above. Retune here AND in the runner script together - they
    // are two copies of one decision - and retune by re-measuring, not by
    // scaling the old formula.
    let hex_chars = setting("SKEG_CGROUP_PAYLOAD_HEX", 16_000);
    let rows = setting(
        "SKEG_CGROUP_ROWS",
        if declared_limit == 256 { 1_200 } else { 2_800 },
    );

    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let Budget::Room(room) = shards.memory().budget() else {
        panic!("the process is not observing a finite readable cgroup budget");
    };
    assert!(
        room < declared_limit as u64 * 1024 * 1024,
        "the governor did not subtract live usage and its reserve: room={room}"
    );
    println!("phase start: governor_room={room}");
    log_phase("start", shards.memory().reserved_bytes());

    // `backend=1` is Disk/Vamana, required: a flat vindex (`0`) is never
    // written to the on-disk registry (`shard/registry.rs` tracks
    // disk-backed VINDEXes only), so it does not survive ANY restart,
    // clean or otherwise - already documented in `getting-started.md`, not
    // something this gate can route around, and this gate's whole second
    // half (Cache::Absent/Corrupted, warm reopen) IS a restart.
    //
    // The disk backend brings its own resident cost - graph, tier, and a
    // re-rank row cache sized by `SKEG_RERANK_CACHE_MB` - that this gate
    // deliberately does not fold into `reserved_bytes()`'s payload-specific
    // assertions below: measured on a diagnostic-scale fixture, that cost
    // showed up entirely as cgroup anon at the first post-reopen touch
    // (`after-vget`, ~20 MiB here) while `reserved_bytes()` stayed exactly
    // at the payload credit throughout - it is backend-owned memory, not
    // payload's to admit, and it has its own bound.
    // The qualification script's `memory.max` sizing must have headroom for
    // it on top of the payload-only formula below.
    shards
        .vindex_create("gate", dim as u32, 1, 1)
        .await
        .unwrap();
    let ids = ingest_with_two_folds(&shards, "gate", dim, rows, hex_chars).await;
    // A final snapshot, matching what a real shutdown-adjacent write leaves:
    // the case's cache-state manipulation below acts on THIS file.
    shards.write_snapshot_and_payload_indexes().await;

    shards.shutdown().await.expect("durable shutdown barrier");

    let payload_idx = dir
        .path()
        .join("shard-0")
        .join("vindex-gate")
        .join("payload.idx");
    match cache {
        Cache::Valid => {
            assert!(
                payload_idx.is_file(),
                "the clean shutdown must have persisted a cache"
            );
        }
        Cache::Absent => {
            std::fs::remove_file(&payload_idx)
                .expect("the cache the clean shutdown wrote must exist to remove");
        }
        Cache::Corrupted => {
            let mut bytes = std::fs::read(&payload_idx).unwrap();
            let start = bytes.len() / 2;
            let end = (start + 32).min(bytes.len());
            for byte in &mut bytes[start..end] {
                *byte ^= 0xFF;
            }
            std::fs::write(&payload_idx, bytes).unwrap();
        }
    }

    // Reopen. For Absent/Corrupted this is where `warm_payload_indexes`
    // itself runs the bounded rebuild (its cache path finds nothing to
    // trust and falls through, before this call returns) - so whatever
    // that legitimately costs is already inside `after_reopen`, and
    // nothing below may add to it again.
    let reopened = ShardSet::open(dir.path(), 1).unwrap();
    let after_reopen = reopened.memory().reserved_bytes();
    log_phase("reopen", after_reopen);

    for &id in &[ids[0], ids[ids.len() / 2], *ids.last().unwrap()] {
        assert!(
            reopened.vget("gate", id as u64).await.unwrap().is_some(),
            "row {id} missing after reopen under {cache:?}"
        );
    }
    log_phase("after-vget", reopened.memory().reserved_bytes());

    let probe = ids[0];
    // `k` is small and fixed: exactly one row can ever match this filter (a
    // per-row unique tag), so a large `k` would only make the disk
    // backend's graph traversal and re-rank pass work harder for an answer
    // that can never grow past one row - there is nothing to gain from
    // asking for more results back than the filter could ever return.
    let search = |reopened: &ShardSet, dim: usize, probe: usize| {
        let reopened = reopened.clone();
        async move {
            reopened
                .vsearch(
                    "gate",
                    vector(probe, dim),
                    10,
                    0,
                    0,
                    false,
                    Some(Filter::Eq(
                        "tag".into(),
                        Value::Keyword(payload_value(probe, hex_chars)),
                    )),
                )
                .await
                .unwrap()
        }
    };

    // First filtered search: under Absent/Corrupted this ordinarily finds
    // the index already loaded (warm did it); under a hypothetical warm
    // failure it would be this call's own fallback rebuild instead. Either
    // way, the assertion below is the same: nothing past `after_reopen`.
    let hits_1 = search(&reopened, dim, probe).await;
    assert_eq!(
        hits_1.iter().map(|(id, ..)| *id).collect::<Vec<_>>(),
        vec![probe as u64],
        "the first filtered search under {cache:?} did not find exactly the tagged row"
    );
    let after_first_search = reopened.memory().reserved_bytes();
    log_phase("first-search", after_first_search);
    assert!(
        after_first_search <= after_reopen.saturating_add(SETTLED_SLACK_BYTES),
        "a filtered search grew the reserved credit past what reopen already settled \
         under {cache:?}: after_reopen={after_reopen} after_first_search={after_first_search}"
    );

    // Second, identical search: the payload index is now loaded either way,
    // so this must be a pure read with no admission at all.
    let hits_2 = search(&reopened, dim, probe).await;
    assert_eq!(
        hits_2, hits_1,
        "a repeated identical search under {cache:?} returned a different answer"
    );
    let after_second_search = reopened.memory().reserved_bytes();
    log_phase("second-search", after_second_search);
    assert!(
        after_second_search <= after_first_search.saturating_add(SETTLED_SLACK_BYTES),
        "a second identical search grew the reserved credit under {cache:?}: \
         first={after_first_search} second={after_second_search}"
    );

    // No half-published state anywhere under the shard directory: a `.tmp`
    // left behind is a fold, a warm-cache write or a snapshot that did not
    // complete atomically.
    for entry in walk(dir.path()) {
        assert!(
            entry.extension().is_none_or(|ext| ext != "tmp"),
            "leftover .tmp file after reopen under {cache:?}: {entry:?}"
        );
    }

    reopened.shutdown().await.unwrap();
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out
}

#[tokio::test]
#[ignore = "must run through scripts/check-payload-memory-cgroup.sh"]
async fn payload_cache_valid_survives_the_cgroup_budget() {
    run_case(Cache::Valid).await;
}

#[tokio::test]
#[ignore = "must run through scripts/check-payload-memory-cgroup.sh"]
async fn payload_cache_absent_rebuild_survives_the_cgroup_budget() {
    run_case(Cache::Absent).await;
}

#[tokio::test]
#[ignore = "must run through scripts/check-payload-memory-cgroup.sh"]
async fn payload_cache_corrupted_rebuild_survives_the_cgroup_budget() {
    run_case(Cache::Corrupted).await;
}

/// Not ignored: the fixture generator is the one part of this gate that
/// needs no cgroup, no shard set and no Linux host to get wrong, so it is
/// checked on every host that runs this crate's tests at all.
#[test]
fn payload_value_is_deterministic_high_cardinality_and_the_right_length() {
    assert_eq!(payload_value(42, 16_000).len(), 16_000);
    assert_eq!(payload_value(0, 0).len(), 0);
    assert_eq!(
        payload_value(7, 200),
        payload_value(7, 200),
        "the same id must reproduce the same fixture"
    );
    assert_ne!(
        payload_value(7, 200),
        payload_value(8, 200),
        "two different ids must not collide on a fixture this long"
    );
    // Not a compression proof - just a floor against an accidental
    // degenerate generator (a stuck state, all zeros, one repeated byte).
    let sample = payload_value(123, 4_000);
    assert!(
        sample
            .chars()
            .collect::<std::collections::HashSet<_>>()
            .len()
            > 10,
        "the generator produced a near-constant stream: {sample}"
    );
}
