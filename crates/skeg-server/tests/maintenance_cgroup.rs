//! Release gate for the composition of ingest and graph maintenance.
//!
//! This test is ignored because its assertion is environmental: run it under
//! a real Linux cgroup, via `scripts/check-maintenance-cgroup.sh`. Running it
//! on a developer shell without `memory.max` would prove nothing.

use std::time::Duration;

use futures_util::StreamExt;
use skeg_core::vlog::{MAX_TOMBSTONE_LEDGER_BYTES, MAX_TRACKED_TAIL_BYTES, VLog};
use skeg_core::{Durability, S3Fifo};
use skeg_server::memory::Budget;
use skeg_server::shard::{ShardError, ShardSet};

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn row(id: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|column| ((id.wrapping_mul(31) ^ column.wrapping_mul(17)) % 997) as f32 / 997.0)
        .collect()
}

/// What the cgroup says it is charged for, right now.
///
/// `anon` is the memory the processes own - what a table costs - while `file` is
/// page cache the kernel can drop, which writing hundreds of megabytes of log
/// necessarily charges here too. `max_hits` counts how many times the group has
/// run into `memory.max`: the kernel then reclaims, which is normal for page
/// cache and a warning for anything else.
///
/// `None` off a cgroup v2 host, so a developer shell can still run these cases;
/// the runner executes them on Linux, where the files are required.
#[derive(Clone, Copy, Debug)]
struct Charge {
    anon: u64,
    file: u64,
    current: u64,
    max_hits: u64,
}

fn charge() -> Option<Charge> {
    let stat = std::fs::read_to_string("/sys/fs/cgroup/memory.stat").ok()?;
    let field = |name: &str| -> u64 {
        stat.lines()
            .find_map(|line| line.strip_prefix(name)?.trim().parse().ok())
            .unwrap_or(0)
    };
    let events = std::fs::read_to_string("/sys/fs/cgroup/memory.events").unwrap_or_default();
    Some(Charge {
        anon: field("anon "),
        file: field("file "),
        current: std::fs::read_to_string("/sys/fs/cgroup/memory.current")
            .ok()
            .and_then(|text| text.trim().parse().ok())
            .unwrap_or(0),
        max_hits: events
            .lines()
            .find_map(|line| line.strip_prefix("max ")?.trim().parse().ok())
            .unwrap_or(0),
    })
}

/// On Linux the runner's container always has these files; a case that silently
/// skipped its memory assertions there would be a gate that measures nothing.
fn charge_required() -> Option<Charge> {
    let observed = charge();
    #[cfg(target_os = "linux")]
    assert!(
        observed.is_some(),
        "no cgroup v2 files: this case cannot certify anything without them"
    );
    observed
}

/// Watch `anon` while a phase runs, and judge what the phase OWNS.
///
/// The cgroup's `memory.peak` is the peak of everything the case did, page cache
/// and fixture building included, and it cannot be reset from inside the
/// container (the sysfs mount is read-only). So a phase is measured by its own
/// deltas: the highest `anon` seen while it ran.
///
/// Running into `memory.max` is recorded, not failed. Measured on the short-key
/// reclaim at 256 MiB: 55 hits while `file` fell from 193 MB to 67 MB and `anon`
/// peaked at 75 MB - the kernel dropping the page cache of the segments the pass
/// was reading, which is the kernel working. What would be a defect is the pass
/// OWNING that much, so the assertion is on `anon` against a declared half of
/// the budget: a maintenance pass that needs half the container for itself has
/// outgrown the design, whatever the cache does.
async fn watching<F, T>(label: &str, limit_mib: usize, work: F) -> T
where
    F: std::future::Future<Output = T>,
{
    let before = charge_required();
    let peak_anon = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(
        before.map_or(0, |c| c.anon),
    ));
    let sampling = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let sampler = {
        let peak_anon = std::sync::Arc::clone(&peak_anon);
        let sampling = std::sync::Arc::clone(&sampling);
        tokio::spawn(async move {
            while sampling.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(now) = charge() {
                    peak_anon.fetch_max(now.anon, std::sync::atomic::Ordering::Relaxed);
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
    };
    let outcome = work.await;
    sampling.store(false, std::sync::atomic::Ordering::Relaxed);
    let _ = sampler.await;
    let after = charge_required();
    if let (Some(before), Some(after)) = (before, after) {
        let peak = peak_anon.load(std::sync::atomic::Ordering::Relaxed);
        println!(
            "phase {label}: anon_before={} anon_peak={peak} anon_after={} \
             file_before={} file_after={} current_after={} limit_hits={}",
            before.anon,
            after.anon,
            before.file,
            after.file,
            after.current,
            after.max_hits - before.max_hits
        );
        let owned_ceiling = (limit_mib * 1024 * 1024 / 2) as u64;
        assert!(
            peak <= owned_ceiling,
            "phase {label} owned {peak} bytes at its peak, over the declared half \
             of the {limit_mib} MiB budget ({owned_ceiling}): page cache is the \
             kernel's to reclaim, this is not"
        );
    }
    outcome
}

/// The hot-key cache's queues, under invalidation that never evicts.
///
/// Two million distinct keys inserted and removed, with one sentinel entry kept
/// alive so the cache never empties - an empty cache drops its queues whole,
/// which would hide exactly what this measures. Live bytes stay under a
/// mebibyte throughout: anything the container spends beyond that is structure,
/// and before the queues were bounded the tokens alone passed 512 MiB.
#[test]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
fn cache_remove_churn_stays_alive_under_the_cgroup_budget() {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let cycles = setting("SKEG_CGROUP_CACHE_CYCLES", 2_000_000);
    let key_len = setting("SKEG_CGROUP_CACHE_KEY_BYTES", 256);

    let mut cache: S3Fifo<u32> = S3Fifo::new(4 << 20);
    // The sentinel: one entry that is never removed, so the map is never empty.
    cache.insert(b"sentinel", 1, 4);

    let mut peak_live = 0usize;
    let mut peak_stale = 0usize;
    let mut peak_structural = 0usize;
    let mut key = vec![b'k'; key_len];
    for i in 0..cycles {
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        cache.insert(&key, 2, 4);
        cache.remove(&key);
        let (_tokens, structural, stale, ceiling) = cache.queue_state();
        peak_live = peak_live.max(cache.current_bytes());
        peak_stale = peak_stale.max(stale);
        peak_structural = peak_structural.max(structural);
        assert!(
            stale <= ceiling,
            "cycle {i}: stale queue bytes {stale} over the declared ceiling {ceiling}"
        );
    }

    assert_eq!(
        cache.get(b"sentinel"),
        Some(1),
        "the sentinel must survive the churn"
    );
    assert!(
        peak_live < (1 << 20),
        "the live set must stay under a mebibyte: peaked at {peak_live}"
    );
    println!(
        "cache churn: cycles={cycles} key_bytes={key_len} \
         peak_live={peak_live} peak_stale={peak_stale} peak_structural={peak_structural}"
    );
}

#[tokio::test]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn ingest_and_fold_stay_alive_under_the_cgroup_budget() {
    let dim = setting("SKEG_CGROUP_DIM", 128);
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let base_rows = setting(
        "SKEG_CGROUP_BASE_ROWS",
        if declared_limit == 256 {
            20_000
        } else {
            40_000
        },
    );
    let ingest_rows = setting("SKEG_CGROUP_INGEST_ROWS", 5_000);

    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let Budget::Room(room) = shards.memory().budget() else {
        panic!("the process is not observing a finite readable cgroup budget");
    };
    assert!(
        room < declared_limit as u64 * 1024 * 1024,
        "the governor did not subtract live usage and its reserve: room={room}"
    );

    shards
        .vindex_create("bounded", dim as u32, 0, 1)
        .await
        .unwrap();
    for id in 0..base_rows {
        shards
            .vset("bounded", id as u64, row(id, dim), 0, None, None)
            .await
            .unwrap();
    }

    let fold_shards = shards.clone();
    let fold = tokio::spawn(async move { fold_shards.vindex_consolidate("bounded").await });

    // Do not merely race two futures and call that concurrency. The byte
    // reservation is acquired before the fold snapshot and lives through the
    // blocking build, so a non-zero value proves ingest starts inside that
    // window. A conservative estimate may refuse the fold under 256 MiB; that
    // is also a valid bounded outcome, but this release gate deliberately uses
    // a shape which must fit so it exercises the composed peak.
    tokio::time::timeout(Duration::from_secs(30), async {
        while shards.memory().reserved_bytes() == 0 && !fold.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fold did not enter admission in 30 seconds");
    assert!(
        shards.memory().reserved_bytes() > 0,
        "fold was refused or completed before the overlap window"
    );

    let mut accepted = Vec::new();
    for id in base_rows..base_rows + ingest_rows {
        match shards
            .vset("bounded", id as u64, row(id, dim), 0, None, None)
            .await
        {
            Ok(()) => accepted.push(id),
            Err(ShardError::Admission(_)) => {
                // A typed refusal is the governor protecting the cgroup. The
                // process remaining alive and the previously accepted rows
                // remaining readable are the contract under pressure.
            }
            Err(other) => panic!("ingest failed outside admission: {other}"),
        }
    }
    fold.await.unwrap().expect("admitted fold failed");
    assert!(!accepted.is_empty(), "fold starved every concurrent write");
    assert!(
        shards.vget("bounded", 0).await.unwrap().is_some(),
        "fold lost a row accepted before its snapshot"
    );
    let last = *accepted.last().unwrap();
    assert!(
        shards.vget("bounded", last as u64).await.unwrap().is_some(),
        "fold lost a row accepted during its build"
    );

    shards.shutdown().await.expect("durable shutdown barrier");
    let reopened = ShardSet::open(dir.path(), 1).unwrap();
    assert!(reopened.vget("bounded", 0).await.unwrap().is_some());
    assert!(
        reopened
            .vget("bounded", last as u64)
            .await
            .unwrap()
            .is_some()
    );
    reopened.shutdown().await.unwrap();
}

/// The reclaim's tombstone ledger, on a store built to fill it.
///
/// A reclaim remembers, per deleted key, which tombstone keeps that key buried,
/// so the older copies can be dropped instead of copied forward. What it owns
/// is capped at 16 MiB - key buffers plus the slots its tables allocate - and a
/// cap only holds if the pass that reaches it keeps working inside a budget it
/// cannot exceed.
///
/// Two shapes, because they fill the ledger differently: long keys, where the
/// key buffers dominate, and short keys, where the TABLE does - a 16 MiB ledger
/// of 16-byte keys allocates far more slots than one of 1 KiB keys, which is
/// exactly the cost an accounting per live key used to miss.
///
/// Every run: the ledger must actually FILL (a pass that never reached the cap
/// proves nothing about it), what it owns must stay inside the ceiling, the
/// live key must survive, and - after a reopen - every deleted key must still
/// be deleted. The last one is the consequence of the capped branch that
/// matters: tombstones the ledger could not deduplicate are carried forward,
/// which costs space, never a resurrection.
async fn reclaim_ledger_case(key_len: usize) {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    // Enough distinct deleted keys to fill the ledger twice over, whichever
    // side of its accounting dominates: 49 bytes a slot, roughly 1.5 slots
    // allocated per entry, plus the key itself.
    let per_entry = key_len + 3 * 49 / 2;
    let keys = setting("SKEG_CGROUP_RECLAIM_KEYS", 2 * (16 << 20) / per_entry);
    let value_len = setting("SKEG_CGROUP_RECLAIM_VALUE_BYTES", 64);
    // Small segments so the pass has many to read and rewrite, which is where
    // its own working set comes from.
    let segment_bytes = setting("SKEG_CGROUP_RECLAIM_SEGMENT_BYTES", 8 << 20) as u64;
    // Each deleted key is deleted, rewritten and deleted again, so more than
    // one tombstone exists for it: past the cap those duplicates are the ones
    // the ledger cannot deduplicate.
    let duplicate_rounds = setting("SKEG_CGROUP_RECLAIM_TOMBSTONE_ROUNDS", 2);

    let dir = tempfile::tempdir().expect("tempdir");
    let value = vec![b'v'; value_len];
    let key_at = |i: usize| {
        let mut key = vec![b'k'; key_len];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        key
    };
    // Built in batches: the store is the fixture, and one round trip per record
    // spends the gate's minutes on the write path instead of on the pass under
    // test.
    let batch = setting("SKEG_CGROUP_RECLAIM_BATCH", 4096);
    {
        let vlog = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("open the value log");
        for round in 0..duplicate_rounds {
            let mut made: Vec<Vec<u8>> = Vec::with_capacity(batch);
            for start in (0..keys).step_by(batch) {
                made.clear();
                for i in start..(start + batch).min(keys) {
                    made.push(key_at(i));
                }
                let pairs: Vec<(&[u8], &[u8])> = made
                    .iter()
                    .map(|key| (key.as_slice(), value.as_slice()))
                    .collect();
                vlog.set_many(&pairs, Durability::Relaxed)
                    .await
                    .expect("write the batch");
            }
            if round == 0 {
                // One key that stays: a store with nothing live in it lets the
                // pass drop whole segments without relocating anything, which
                // is the cheap path.
                vlog.set(b"resident", &value, Durability::Relaxed)
                    .await
                    .expect("write the resident key");
            }
            // Every delete is confirmed - a key that was not there would make
            // the ledger's size a number about nothing - but they are confirmed
            // in flight rather than one round trip at a time: the group commit
            // batches what arrives together, and a quarter of a million
            // sequential awaits is most of this gate's wall clock.
            let concurrency = setting("SKEG_CGROUP_RECLAIM_CONCURRENCY", 64);
            futures_util::stream::iter(0..keys)
                .map(|i| {
                    let key = key_at(i);
                    let vlog = &vlog;
                    async move {
                        let existed = vlog.del(&key, Durability::Relaxed).await.expect("delete");
                        assert!(existed, "key {i} was not there to delete in round {round}");
                    }
                })
                .buffer_unordered(concurrency)
                .for_each(|()| async {})
                .await;
        }

        let stats = watching("reclaim", declared_limit, vlog.reclaim_all_dead_stats())
            .await
            .expect("the reclaim must finish, not be killed");
        assert!(
            stats.ledger_capped,
            "the ledger never filled, so this run says nothing about its \
             ceiling: {} bytes over {keys} keys of {key_len} bytes",
            stats.ledger_bytes
        );
        assert!(
            stats.ledger_bytes <= MAX_TOMBSTONE_LEDGER_BYTES,
            "ledger owned {} bytes, over the declared {MAX_TOMBSTONE_LEDGER_BYTES}",
            stats.ledger_bytes
        );
        assert_eq!(
            vlog.get(b"resident").await.expect("read").as_deref(),
            Some(value.as_slice()),
            "the live key must survive the pass"
        );
        println!(
            "reclaim ledger: keys={keys} key_bytes={key_len} \
             tombstone_rounds={duplicate_rounds} segments_completed={} \
             ledger_bytes={} ledger_ceiling={MAX_TOMBSTONE_LEDGER_BYTES} \
             capped={} scanned_bytes={} reclaimed_bytes={} limit_mib={declared_limit}",
            stats.completed_segments,
            stats.ledger_bytes,
            stats.ledger_capped,
            stats.scanned_bytes,
            stats.reclaimed_bytes
        );
    }

    // After a reopen: what the pass decided has to be what the store says. A
    // tombstone dropped by mistake would bring its key back here.
    let reopened = VLog::open_with_max_segment(dir.path(), segment_bytes)
        .await
        .expect("reopen after the reclaim");
    assert_eq!(
        reopened.get(b"resident").await.expect("read").as_deref(),
        Some(value.as_slice()),
        "the live key must survive the reopen"
    );
    let checks = setting("SKEG_CGROUP_RECLAIM_CHECKS", 4096);
    for i in (0..keys).step_by((keys / checks).max(1)) {
        assert_eq!(
            reopened.get(&key_at(i)).await.expect("read"),
            None,
            "key {i} came back from the dead after the reclaim"
        );
    }
    assert_eq!(
        reopened.len(),
        1,
        "only the resident key may be live after the pass"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn reclaim_ledger_stays_bounded_under_the_cgroup_budget() {
    reclaim_ledger_case(setting("SKEG_CGROUP_RECLAIM_KEY_BYTES", 1024)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn reclaim_ledger_with_short_keys_stays_bounded_under_the_cgroup_budget() {
    // Where the table dominates: 16-byte keys fill 16 MiB with hundreds of
    // thousands of slots, and an accounting that charged only live keys let
    // that table allocate 26 MiB.
    reclaim_ledger_case(setting("SKEG_CGROUP_RECLAIM_SHORT_KEY_BYTES", 16)).await;
}

/// Recovery's fallback: the snapshot is abandoned and the whole log is read.
///
/// The risk this measures is two tables at once: the index recovery has ALREADY
/// sized from the snapshot's own cardinality, and the full scan's winners map
/// built beside it. So the snapshot here holds a declared, significant number of
/// keys - a fixture with one key in the snapshot would never build the first
/// table at all - and the tail then crosses the 64 MiB summary ceiling with many
/// short keys. Many short keys and not one enormous key: both cross the ceiling,
/// and the cheap one would say nothing about the table's cost.
///
/// Three claims, because the fallback alone is not one of them:
///  - the snapshot is USED before the ceiling is crossed (the positive control:
///    `recovered_from()` returning `None` proves a fallback only if the same
///    snapshot is otherwise honoured);
///  - the tail's winners win - overwrites and deletes of keys the snapshot
///    holds, checked by value, not by counting;
///  - the store comes back whole, inside the container's budget.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn recovery_fallback_stays_within_the_cgroup_budget() {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let key_len = setting("SKEG_CGROUP_TAIL_KEY_BYTES", 16);
    // The model the ceiling is written in: what summarising one key costs
    // beyond nothing, per distinct key of the tail.
    let modelled_per_key = 2 * key_len + 128;
    let tail_keys = setting(
        "SKEG_CGROUP_TAIL_KEYS",
        MAX_TRACKED_TAIL_BYTES / modelled_per_key + 1024,
    );
    // The snapshot's own cardinality, declared: the index recovery sizes from
    // it is the first of the two tables this case exists to hold at once.
    let snapshot_keys = setting("SKEG_CGROUP_SNAPSHOT_KEYS", 200_000);
    let value_len = setting("SKEG_CGROUP_TAIL_VALUE_BYTES", 16);
    let batch = setting("SKEG_CGROUP_TAIL_BATCH", 4096);
    // One segment for the lot: the tail's length is the point, and rotation
    // would only add files.
    let segment_bytes = setting("SKEG_CGROUP_TAIL_SEGMENT_BYTES", 512 << 20) as u64;

    // Values that name what wrote them, so a winner can be checked instead of
    // counted. Generated, never held: a second map of expectations would be the
    // very allocation this case is measuring.
    // The id goes in the first eight bytes and the writer's mark AFTER it: with
    // an eight-byte value the id overwrote the mark, so the snapshot's value and
    // the tail's were the same bytes and a recovery that kept the OLD one passed.
    assert!(
        value_len >= 9,
        "a value must have room for the id and the mark that tells the writers \
         apart: {value_len} bytes"
    );
    let marked = |i: usize, mark: u8| {
        let mut value = vec![mark; value_len];
        value[..8].copy_from_slice(&(i as u64).to_le_bytes());
        value
    };
    let snapshot_value = |i: usize| marked(i, b's');
    let tail_value = |i: usize| marked(i, b't');
    let snapshot_key = |i: usize| {
        let mut key = vec![b'S'; key_len];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        key
    };
    let tail_key = |i: usize| {
        let mut key = vec![b'T'; key_len];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        key
    };
    // Of the snapshot's keys: every third is overwritten by the tail, and every
    // seventh of the rest is deleted by it.
    let overwritten = |i: usize| i % 3 == 0;
    let deleted = |i: usize| !overwritten(i) && i % 7 == 0;

    let dir = tempfile::tempdir().expect("tempdir");
    let write_batches = async |vlog: &VLog,
                               count: usize,
                               key: &dyn Fn(usize) -> Vec<u8>,
                               value: &dyn Fn(usize) -> Vec<u8>| {
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(batch);
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(batch);
        for start in (0..count).step_by(batch) {
            keys.clear();
            values.clear();
            for i in start..(start + batch).min(count) {
                keys.push(key(i));
                values.push(value(i));
            }
            let pairs: Vec<(&[u8], &[u8])> = keys
                .iter()
                .zip(values.iter())
                .map(|(key, value)| (key.as_slice(), value.as_slice()))
                .collect();
            vlog.set_many(&pairs, Durability::Relaxed)
                .await
                .expect("write the batch");
        }
    };

    {
        let vlog = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("open the value log");
        write_batches(&vlog, snapshot_keys, &snapshot_key, &snapshot_value).await;
        vlog.write_snapshot().await.expect("snapshot");
    }

    // The positive control, on the same snapshot, before any tail exists: it is
    // honoured, so a `None` later is the fallback and not a snapshot that is
    // always ignored.
    {
        let reopened = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("reopen over the snapshot");
        assert!(
            reopened.recovered_from().is_some(),
            "the snapshot is not usable even on its own, so nothing below \
             measures a fallback"
        );
        assert_eq!(
            reopened.len(),
            snapshot_keys,
            "the snapshot must seed every key it holds"
        );
    }

    {
        let vlog = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("reopen to write the tail");
        // The tail: fresh keys past the ceiling, plus overwrites and deletes of
        // keys the snapshot holds, so recovery has to prefer the tail's version.
        write_batches(&vlog, tail_keys, &tail_key, &tail_value).await;
        // Overwrites in batches, deletes one at a time: a delete is asserted to
        // have found its key, and a batch cannot say which of its keys was
        // missing.
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(batch);
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(batch);
        for start in (0..snapshot_keys).step_by(batch) {
            keys.clear();
            values.clear();
            for i in start..(start + batch).min(snapshot_keys) {
                if overwritten(i) {
                    keys.push(snapshot_key(i));
                    values.push(tail_value(i));
                }
            }
            let pairs: Vec<(&[u8], &[u8])> = keys
                .iter()
                .zip(values.iter())
                .map(|(key, value)| (key.as_slice(), value.as_slice()))
                .collect();
            vlog.set_many(&pairs, Durability::Relaxed)
                .await
                .expect("overwrite the batch");
        }
        for i in 0..snapshot_keys {
            if deleted(i) {
                assert!(
                    vlog.del(&snapshot_key(i), Durability::Relaxed)
                        .await
                        .expect("delete"),
                    "snapshot key {i} was not there to delete"
                );
            }
        }
    }

    let reopened = watching(
        "recovery-fallback",
        declared_limit,
        VLog::open_with_max_segment(dir.path(), segment_bytes),
    )
    .await
    .expect("recovery must finish, not be killed");
    assert!(
        reopened.recovered_from().is_none(),
        "the tail was short enough to summarise, so this run never took the \
         fallback it exists to measure: {tail_keys} keys of {key_len} bytes"
    );

    let deletions = (0..snapshot_keys).filter(|i| deleted(*i)).count();
    assert_eq!(
        reopened.len(),
        snapshot_keys + tail_keys - deletions,
        "the index must hold the snapshot's keys plus the tail's, less the \
         {deletions} the tail deleted"
    );
    // Winners, by value: every third snapshot key must read as the tail wrote
    // it, every seventh of the rest must be gone, the others must be as the
    // snapshot had them.
    // The three classes are sampled separately and counted. One stride over all
    // the keys landed only on multiples of three - every sample an overwrite,
    // no deletion and no untouched key checked at all.
    assert_ne!(
        snapshot_value(0),
        tail_value(0),
        "the two writers must be distinguishable, or an overwrite proves nothing"
    );
    let checks = setting("SKEG_CGROUP_WINNER_CHECKS", 1024);
    let mut checked = [0usize; 3];
    for (class, checked) in checked.iter_mut().enumerate() {
        let mut taken = 0;
        for i in 0..snapshot_keys {
            let is_class = match class {
                0 => overwritten(i),
                1 => deleted(i),
                _ => !overwritten(i) && !deleted(i),
            };
            if !is_class {
                continue;
            }
            taken += 1;
            // Spread over the range instead of the first N: a class checked
            // only at its start says nothing about the rest of the log.
            if taken % ((snapshot_keys / (checks * 3)).max(1)) != 0 {
                continue;
            }
            let got = reopened.get(&snapshot_key(i)).await.expect("read");
            match class {
                0 => assert_eq!(
                    got.as_deref(),
                    Some(tail_value(i).as_slice()),
                    "snapshot key {i} must read as the tail overwrote it"
                ),
                1 => assert_eq!(got, None, "snapshot key {i} was deleted by the tail"),
                _ => assert_eq!(
                    got.as_deref(),
                    Some(snapshot_value(i).as_slice()),
                    "snapshot key {i} must survive untouched"
                ),
            }
            *checked += 1;
        }
    }
    assert!(
        checked.iter().all(|count| *count > 0),
        "every class must be checked: overwritten={}, deleted={}, untouched={}",
        checked[0],
        checked[1],
        checked[2]
    );
    for i in (0..tail_keys).step_by((tail_keys / checks).max(1)) {
        assert_eq!(
            reopened.get(&tail_key(i)).await.expect("read").as_deref(),
            Some(tail_value(i).as_slice()),
            "tail key {i} must read as the tail wrote it"
        );
    }

    // The cgroup's peak, not the recovery's own cost: it is charged for
    // everything this case did, file cache included. It shows the case
    // completed inside the limit and nothing more.
    let peak = std::fs::read_to_string("/sys/fs/cgroup/memory.peak")
        .map(|text| text.trim().to_owned())
        .unwrap_or_else(|_| "unavailable".to_owned());
    println!(
        "recovery fallback: snapshot_keys={snapshot_keys} tail_keys={tail_keys} \
         key_bytes={key_len} overwritten={} deleted={deletions} \
         modelled_summary_bytes={} tail_ceiling={MAX_TRACKED_TAIL_BYTES} \
         checked_overwritten={} checked_deleted={} checked_untouched={} \
         cgroup_peak_bytes={peak} limit_mib={declared_limit}",
        (0..snapshot_keys).filter(|i| overwritten(*i)).count(),
        tail_keys * modelled_per_key,
        checked[0],
        checked[1],
        checked[2]
    );
}
