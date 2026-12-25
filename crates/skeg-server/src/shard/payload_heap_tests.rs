// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The payload index's working sets (the fold's persist, the rebuild from the
//! log, the load from `payload.idx`) are admitted before they are allocated.
//! Each case runs alone in a child process under a process watch. A few
//! fixed-size allocations stay outside any credit, so a case is run at two
//! sizes: what the credit does not cover must not grow with the corpus.
// `watched` deliberately awaits fixture setup, arms the allocator, then
// awaits the returned measurement future. Awaiting it at the call site
// would move the measured work outside that boundary.
#![allow(clippy::async_yields_async)]

use super::*;
use crate::payload::Value;

const CHILD: &str = "SKEG_TEST_PAYLOAD_HEAP";
const SIZE: &str = "SKEG_TEST_PAYLOAD_HEAP_SIZE";
/// What the uncovered part may differ by between two sizes of one case: the
/// noise of fixed-size allocations, never a share of the corpus.
const NOISE: i64 = 64 << 10;

#[derive(Debug)]
struct FixedRoom(u64);

impl crate::memory::MemorySource for FixedRoom {
    fn headroom(&self) -> crate::memory::Headroom {
        crate::memory::Headroom::Known(self.0)
    }
}

fn governor(bytes: u64) -> Arc<crate::memory::MemoryGovernor> {
    Arc::new(crate::memory::MemoryGovernor::new(Arc::new(FixedRoom(bytes)), None, Some(0)).unwrap())
}

/// The deficit `test` saw, run alone in a child at `size`.
fn deficit_in_child(test: &str, size: u64) -> i64 {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            &format!("shard::payload_heap_tests::{test}"),
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env(SIZE, size.to_string())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        // The child's own message first: it is the reason.
        let stderr = String::from_utf8_lossy(&output.stderr);
        let why = stderr
            .lines()
            .skip_while(|l| !l.contains("panicked at"))
            .nth(1)
            .unwrap_or("");
        panic!("{test} at {size}: {why}\n{stdout}\n{stderr}");
    }
    stdout
        .lines()
        .find_map(|l| {
            l.split_once("HEAP-WATCH deficit=")
                .map(|(_, d)| d.trim().parse().unwrap())
        })
        .unwrap_or_else(|| panic!("{test} at {size}: no watch\n{stdout}"))
}

/// In the child: the size asked for, or `None` in the parent.
fn child_size() -> Option<u64> {
    std::env::var_os(CHILD).map(|_| std::env::var(SIZE).unwrap().parse().unwrap())
}

/// Run `case` (its fixture first, then the watched part) on a current-thread
/// runtime and print what the watch saw. What the watched part returns is
/// dropped after the watch ends: its teardown is not the case's.
fn watched<F, W, T>(governor: &Arc<crate::memory::MemoryGovernor>, case: F)
where
    F: std::future::Future<Output = W>,
    W: std::future::Future<Output = T>,
{
    watched_on(
        tokio::runtime::Builder::new_current_thread().enable_all(),
        governor,
        case,
    );
}

fn watched_on<F, W, T>(
    runtime: &mut tokio::runtime::Builder,
    governor: &Arc<crate::memory::MemoryGovernor>,
    case: F,
) where
    F: std::future::Future<Output = W>,
    W: std::future::Future<Output = T>,
{
    let rt = runtime.build().unwrap();
    let seen = rt.block_on(async {
        let work = case.await;
        let watch = crate::counting_allocator::ProcessWatch::arm(governor);
        let kept = work.await;
        let seen = watch.finish();
        drop(kept);
        seen
    });
    println!("HEAP-WATCH deficit={}", seen.deficit);
}

/// `small` and `large` sizes of `test`: the uncovered part must not grow.
fn does_not_grow(test: &str, small: u64, large: u64) {
    let (a, b) = (deficit_in_child(test, small), deficit_in_child(test, large));
    assert!(
        b - a <= NOISE,
        "{test}: the uncovered heap grows with the corpus: deficit {a} at {small}, {b} at {large}"
    );
}

/// A durable flat index of `n` rows, every one with a distinct keyword and a
/// shared one, as the fold finds it. Its payload's credit is the heap the
/// rows actually took, not the estimate's wider bound, so nothing the fold
/// allocates hides in the estimate's margin.
fn folded_entry(memory: &Arc<crate::memory::MemoryGovernor>, n: u64, name: &str) -> VectorEntry {
    let mut index = Vindex::new_at(
        VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(4, QuantKind::F32))),
        0,
        IndexGeneration::LEGACY,
        memory.clone(),
    )
    .with_persistence(super::Persistence::Durable);
    let before = crate::counting_allocator::live_bytes();
    for id in 0..n {
        index.payload.upsert(
            id,
            vec![
                ("k".into(), Value::Keyword(format!("{id:08x}"))),
                ("t".into(), Value::Int((id % 4) as i64)),
            ],
        );
    }
    let live = (crate::counting_allocator::live_bytes() - before) as u64;
    index.payload_memory = Some(memory.try_reserve(live).unwrap());
    Arc::new(index_lock::IndexLock::new(name, index))
}

/// A cold index of `n` rows whose blobs, `tag=v<id>` and `pad` bytes no
/// field is parsed from, are in the log: what the rebuild reads back.
async fn cold_entry(
    vlog: &VLog,
    memory: &Arc<crate::memory::MemoryGovernor>,
    n: u64,
    pad: usize,
) -> VectorEntry {
    let scope = BlobScope {
        tenant: 0,
        generation: IndexGeneration::LEGACY,
        name: "heap",
    };
    let mut backend = skeg_vector::FlatIndex::new(4, QuantKind::F32);
    for id in 0..n {
        backend.insert(id, &[1.0; 4]);
        let blob = format!("tag=v{id} {}", "x".repeat(pad));
        vlog.tenant(0)
            .set(&scope.key(id, 0), blob.as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    let vindex = Vindex::recovered(
        "v",
        VectorBackend::Flat(Box::new(backend)),
        1,
        IndexGeneration::LEGACY,
        Arc::clone(memory),
    );
    Arc::new(index_lock::IndexLock::new("heap", vindex))
}

/// The fold's persist of `n` rows.
#[test]
fn the_fold_s_persist_is_admitted() {
    let Some(n) = child_size() else {
        return does_not_grow("the_fold_s_persist_is_admitted", 40_000, 160_000);
    };
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let dir = tempfile::TempDir::new().unwrap();
    let (m, path) = (memory.clone(), dir.path().to_path_buf());
    watched(&memory, async move {
        let vlog = VLog::open(path.as_path()).await.unwrap();
        vlog.set(b"seed", b"value", Durability::Relaxed)
            .await
            .unwrap();
        let entry = folded_entry(&m, n, "fold");
        let indexes = RwLock::new(HashMap::from([("fold".to_owned(), entry)]));
        async move {
            let mut written = HashMap::new();
            snapshot_and_payload_indexes(&vlog, &indexes, path.as_path(), 0, &mut written, false)
                .await;
            assert!(
                path.as_path().join("vindex-fold/payload.idx").exists(),
                "the fold wrote nothing"
            );
            (vlog, indexes, written)
        }
    });
}

/// A persist the budget refuses writes nothing, allocates nothing the
/// corpus' size, and is written by a later tick once there is room.
#[test]
fn a_refused_persist_writes_nothing_and_is_retried() {
    if child_size().is_none() {
        let d = deficit_in_child("a_refused_persist_writes_nothing_and_is_retried", 40_000);
        assert!(
            d <= NOISE,
            "a refused persist allocated past its credit: deficit {d}"
        );
        return;
    }
    let other_bytes = 256 << 20;
    let probe = crate::memory::MemoryGovernor::unlimited_for_tests();
    let live =
        Vindex::reservation_bytes(&folded_entry(&probe, 40_000, "probe").read().payload_memory);
    drop(probe);
    let memory = governor(live + MEMORY_CHUNK + other_bytes);
    let dir = tempfile::TempDir::new().unwrap();
    let file = dir.path().join("vindex-refused/payload.idx");
    let (m, path) = (memory.clone(), dir.path().to_path_buf());
    watched(&memory, async move {
        let vlog = VLog::open(path.as_path()).await.unwrap();
        vlog.set(b"seed", b"value", Durability::Relaxed)
            .await
            .unwrap();
        let entry = folded_entry(&m, 40_000, "refused");
        let other = m.try_reserve(other_bytes).unwrap();
        let indexes = RwLock::new(HashMap::from([("refused".to_owned(), entry)]));
        let mut written = HashMap::new();
        async move {
            snapshot_and_payload_indexes(&vlog, &indexes, path.as_path(), 0, &mut written, false)
                .await;
            assert!(
                !file.exists(),
                "a persist past the budget was written on no credit"
            );
            drop(other);
            snapshot_and_payload_indexes(&vlog, &indexes, path.as_path(), 0, &mut written, false)
                .await;
            assert!(
                file.exists(),
                "the deferred persist was not retried once there was room"
            );
            (vlog, indexes, written)
        }
    });
}

/// The rebuild from the log of `n` small rows.
#[test]
fn the_rebuild_s_row_list_is_admitted() {
    let Some(n) = child_size() else {
        return does_not_grow("the_rebuild_s_row_list_is_admitted", 10_000, 40_000);
    };
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let dir = tempfile::TempDir::new().unwrap();
    let (m, path) = (memory.clone(), dir.path().to_path_buf());
    watched(&memory, async move {
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let entry = cold_entry(&vlog, &m, n, 0).await;
        let vdir = path.as_path().join("vindex-heap");
        async move {
            assert!(
                ensure_payload_loaded(&vlog, &vdir, &entry, 0, "heap", false, &m)
                    .await
                    .unwrap()
            );
            (vlog, entry)
        }
    });
}

/// The rebuild of 64 rows whose blobs are `size` bytes, its reads held
/// until all the ones in flight have their blobs: what a backend whose reads
/// are pending holds at once.
#[test]
fn the_rebuild_s_reads_in_flight_are_admitted() {
    let Some(pad) = child_size() else {
        return does_not_grow(
            "the_rebuild_s_reads_in_flight_are_admitted",
            4 << 10,
            256 << 10,
        );
    };
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let dir = tempfile::TempDir::new().unwrap();
    let (m, path) = (memory.clone(), dir.path().to_path_buf());
    watched(&memory, async move {
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let entry = cold_entry(&vlog, &m, 64, pad as usize).await;
        // Reopened: the log's write-through cache would answer every read
        // without reading, or allocating, anything.
        drop(vlog);
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let vdir = path.as_path().join("vindex-heap");
        super::read_hold::hold_until(PAYLOAD_READ_CONCURRENCY);
        async move {
            assert!(
                ensure_payload_loaded(&vlog, &vdir, &entry, 0, "heap", false, &m)
                    .await
                    .unwrap()
            );
            (vlog, entry)
        }
    });
}

/// The load of `n` rows from a valid `payload.idx`.
#[test]
fn the_load_from_the_file_is_admitted() {
    let Some(n) = child_size() else {
        return does_not_grow("the_load_from_the_file_is_admitted", 10_000, 40_000);
    };
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let dir = tempfile::TempDir::new().unwrap();
    let (m, path) = (memory.clone(), dir.path().to_path_buf());
    watched(&memory, async move {
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "heap",
        };
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let mut backend = skeg_vector::FlatIndex::new(4, QuantKind::F32);
        let mut payload = PayloadIndex::default();
        for id in 0..n {
            backend.insert(id, &[1.0; 4]);
            vlog.tenant(0)
                .set(
                    &scope.key(id, 0),
                    format!("tag=v{id}").as_bytes(),
                    Durability::Relaxed,
                )
                .await
                .unwrap();
            payload.upsert(id, vec![("tag".into(), Value::Keyword(format!("v{id}")))]);
        }
        let stamp = vlog.write_snapshot().await.unwrap();
        drop(vlog);
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let vdir = path.as_path().join("vindex-heap");
        std::fs::create_dir_all(&vdir).unwrap();
        payload
            .persist(&vdir, stamp, IndexGeneration::LEGACY.get())
            .unwrap();
        drop(payload);
        let vindex = Vindex::recovered(
            "v",
            VectorBackend::Flat(Box::new(backend)),
            1,
            IndexGeneration::LEGACY,
            Arc::clone(&m),
        );
        let entry = Arc::new(index_lock::IndexLock::new("heap", vindex));
        async move {
            // `false`: read from the file, not rebuilt from the log.
            assert!(
                !ensure_payload_loaded(&vlog, &vdir, &entry, 0, "heap", true, &m)
                    .await
                    .unwrap()
            );
            assert!(entry.read().payload_loaded);
            (vlog, entry)
        }
    });
}

/// An index dropped frees its payload heap before it gives back the
/// credit that covered it.
#[test]
fn a_dropped_index_frees_its_payload_before_its_credit() {
    if child_size().is_none() {
        let d = deficit_in_child(
            "a_dropped_index_frees_its_payload_before_its_credit",
            40_000,
        );
        assert!(
            d <= NOISE,
            "the credit went back while the payload it covered was still allocated: deficit {d}"
        );
        return;
    }
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    // Built inside the watch, on credit taken first: heap from before the
    // watch is not its to judge, and its release would hide what is judged.
    watched(&memory, async move {
        async move {
            let mut index = Vindex::new_at(
                VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(4, QuantKind::F32))),
                0,
                IndexGeneration::LEGACY,
                m.clone(),
            );
            index.payload_memory = Some(m.try_reserve(40_000 * 1024).unwrap());
            for id in 0..40_000u64 {
                index
                    .payload
                    .upsert(id, vec![("k".into(), Value::Keyword(format!("{id:08x}")))]);
            }
            assert!(
                index.payload.payload_heap_bytes() < 40_000 * 1024,
                "the credit taken does not cover the rows"
            );
            drop(index);
        }
    });
}

/// The row list on its own credit, with no other credit in the process
/// to hide in: the cases above run under an index whose chunked credits have
/// room the list fits in.
#[test]
fn the_row_list_is_listed_on_its_own_credit() {
    if child_size().is_none() {
        let d = deficit_in_child("the_row_list_is_listed_on_its_own_credit", 40_000);
        assert!(
            d <= NOISE,
            "the row list was built past its credit: deficit {d}"
        );
        return;
    }
    let mut backend = skeg_vector::FlatIndex::new(4, QuantKind::F32);
    for id in 0..40_000u64 {
        backend.insert(id, &[1.0; 4]);
    }
    let backend = VectorBackend::Flat(Box::new(backend));
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    watched(&memory, async move {
        async move {
            let rows = live_ids_admitted(&backend, &m).unwrap();
            assert_eq!(rows.ids.len(), 40_000);
            (rows, backend)
        }
    });
}

/// A rebuild refused half-way gives back every credit it took, each only
/// once what it covered is freed. The call runs on its own tight governor,
/// with room for the row list and the reads but not for the payload's chunk.
#[test]
fn a_refused_rebuild_gives_back_what_it_took() {
    if child_size().is_none() {
        let d = deficit_in_child("a_refused_rebuild_gives_back_what_it_took", 40_000);
        assert!(
            d <= NOISE,
            "a refused rebuild held heap past its credit: deficit {d}"
        );
        return;
    }
    let tight = governor(40_000 * 16 + (512 << 10));
    let t = tight.clone();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    watched(&tight, async move {
        let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let entry = cold_entry(&vlog, &memory, 40_000, 0).await;
        let vdir = path.as_path().join("vindex-heap");
        async move {
            let refused = ensure_payload_loaded(&vlog, &vdir, &entry, 0, "heap", false, &t).await;
            assert!(
                refused.is_err(),
                "the rebuild was admitted on a budget without its chunk"
            );
            assert_eq!(t.reserved_bytes(), 0, "a refused rebuild kept credit");
            (vlog, entry)
        }
    });
}

/// A rebuild dropped half-way, its reads in flight holding their blobs,
/// gives back every credit it took, each only once what it covered is freed.
#[test]
fn a_dropped_rebuild_gives_back_what_it_took() {
    if child_size().is_none() {
        let d = deficit_in_child("a_dropped_rebuild_gives_back_what_it_took", 256 << 10);
        assert!(
            d <= NOISE,
            "a dropped rebuild held heap past its credit: deficit {d}"
        );
        return;
    }
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    watched(&memory, async move {
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let entry = cold_entry(&vlog, &m, 64, 256 << 10).await;
        // Reopened, so the reads read (see L2).
        drop(vlog);
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let vdir = path.as_path().join("vindex-heap");
        let before = m.reserved_bytes();
        // Never released: every read waits once its blob is in hand.
        super::read_hold::hold_until(usize::MAX);
        async move {
            let mut rebuild = Box::pin(ensure_payload_loaded(
                &vlog, &vdir, &entry, 0, "heap", false, &m,
            ));
            let first =
                std::future::poll_fn(|cx| std::task::Poll::Ready(rebuild.as_mut().poll(cx))).await;
            assert!(first.is_pending(), "the held rebuild finished");
            assert!(m.reserved_bytes() > before, "the held reads took no credit");
            drop(rebuild);
            // The queued reads run to their end, each on the credit that
            // travels with it: the promise is back once the last one is.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while m.reserved_bytes() != before {
                assert!(
                    std::time::Instant::now() < deadline,
                    "a dropped rebuild kept credit: {} past {before}",
                    m.reserved_bytes()
                );
                tokio::task::yield_now().await;
            }
            (vlog, entry)
        }
    });
}

/// One blob's fields are promised before they are parsed: a blob of
/// many short fields parses into far more than the chunk an index's credit
/// rounds to.
#[test]
fn a_blob_s_fields_are_promised_before_they_are_parsed() {
    if child_size().is_none() {
        let d = deficit_in_child("a_blob_s_fields_are_promised_before_they_are_parsed", 1);
        assert!(
            d <= NOISE,
            "the fields were parsed past their credit: deficit {d}"
        );
        return;
    }
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    let blob: String = (0..100_000).map(|i| format!("k{}=v ", i % 7)).collect();
    watched(&memory, async move {
        async move {
            let (mut payload, mut credit) = (PayloadIndex::default(), None);
            parsed_upsert(&mut payload, &mut credit, &m, 1, blob.as_bytes()).unwrap();
            (payload, credit, blob)
        }
    });
}

const SCALE: u64 = 320_000;

/// The ids a load withdraws (in the file, no longer live) are promised
/// before they are listed and shadowed. The file holds 160 000 ids under one
/// tag, 80 000 of them still live.
#[test]
fn withdrawn_ids_are_promised_before_they_are_shadowed() {
    if child_size().is_none() {
        let d = deficit_in_child("withdrawn_ids_are_promised_before_they_are_shadowed", 1);
        assert!(
            d <= NOISE,
            "the withdrawn ids were shadowed past their credit: deficit {d}"
        );
        return;
    }
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    watched(&memory, async move {
        let vlog = VLog::open(path.as_path()).await.unwrap();
        vlog.set(b"seed", b"value", Durability::Relaxed)
            .await
            .unwrap();
        let stamp = vlog.write_snapshot().await.unwrap();
        drop(vlog);
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let vdir = path.as_path().join("vindex-heap");
        let mut payload = PayloadIndex::default();
        for id in 0..SCALE * 2 {
            payload.upsert(id, vec![("tag".into(), Value::Int(1))]);
        }
        payload
            .persist(&vdir, stamp, IndexGeneration::LEGACY.get())
            .unwrap();
        drop(payload);
        let mut backend = skeg_vector::FlatIndex::new(4, QuantKind::F32);
        for id in 0..SCALE {
            backend.insert(id, &[1.0; 4]);
        }
        let vindex = Vindex::recovered(
            "v",
            VectorBackend::Flat(Box::new(backend)),
            1,
            IndexGeneration::LEGACY,
            Arc::clone(&m),
        );
        let entry = Arc::new(index_lock::IndexLock::new("heap", vindex));
        async move {
            assert!(
                !ensure_payload_loaded(&vlog, &vdir, &entry, 0, "heap", true, &m)
                    .await
                    .unwrap()
            );
            assert_eq!(
                crate::payload::Filter::Eq("tag".into(), Value::Int(1))
                    .evaluate(&entry.read().payload)
                    .len(),
                SCALE as usize
            );
            (vlog, entry)
        }
    });
}

/// What persist allocates stays inside `persist_bytes_bound`, with no
/// other credit in the process to hide in: an index all in memory, then one
/// with a disk half, shadowed ids and a delta over it.
#[test]
fn persist_stays_inside_its_bound() {
    if child_size().is_none() {
        let d = deficit_in_child("persist_stays_inside_its_bound", 1);
        assert!(d <= NOISE, "persist allocated past its bound: deficit {d}");
        return;
    }
    let mut payload = PayloadIndex::default();
    for id in 0..160_000u64 {
        payload.upsert(
            id,
            vec![
                ("k".into(), Value::Keyword(format!("{id:08x}"))),
                ("t".into(), Value::Int((id % 4) as i64)),
            ],
        );
    }
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    watched(&memory, async move {
        async move {
            let first = m.try_reserve(payload.persist_bytes_bound()).unwrap();
            payload.persist(&path, (1, 0), 7).unwrap();
            drop(first);
            // The file's directory, read back on its own credit, as a load
            // takes it: not persist's to cover.
            let read =
                crate::payload_disk::DiskPostings::peek_directory_heap_bytes(&path, (1, 0), 7)
                    .unwrap();
            let directory = m.try_reserve(read).unwrap();
            let disk = crate::payload_disk::DiskPostings::open(&path, (1, 0), 7).unwrap();
            let mut layered = PayloadIndex::from_disk(disk);
            for id in 0..1_000u64 {
                layered.remove(id);
                layered.upsert(200_000 + id, vec![("t".into(), Value::Int(9))]);
            }
            let second = m.try_reserve(layered.persist_bytes_bound()).unwrap();
            layered.persist(&path, (2, 0), 7).unwrap();
            drop(second);
            (payload, layered, directory)
        }
    });
}

/// The row list is freed before the credit it was listed on goes back.
#[test]
fn the_row_list_goes_before_its_credit() {
    if child_size().is_none() {
        let d = deficit_in_child("the_row_list_goes_before_its_credit", 1);
        assert!(
            d <= NOISE,
            "the row list's credit went back before the list: deficit {d}"
        );
        return;
    }
    let mut backend = skeg_vector::FlatIndex::new(4, QuantKind::F32);
    for id in 0..40_000u64 {
        backend.insert(id, &[1.0; 4]);
    }
    let backend = VectorBackend::Flat(Box::new(backend));
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    watched(&memory, async move {
        async move {
            drop(live_ids_admitted(&backend, &m).unwrap());
            backend
        }
    });
}

/// A rebuild dropped after its private payload is built, before
/// publication, frees that payload before its credit goes back. Unlike a rebuild dropped
/// half-way, there is accumulated payload heap to destroy. Judged at two
/// sizes, as its siblings are: a payload that outlives its credit grows with
/// the rows, the process's own allocations around it do not.
#[test]
fn a_built_private_rebuild_frees_heap_before_returning_credit() {
    let Some(rows) = child_size() else {
        return does_not_grow(
            "a_built_private_rebuild_frees_heap_before_returning_credit",
            2_000,
            8_000,
        );
    };
    let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
    let m = memory.clone();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().to_path_buf();
    // One thread for the reads: each one started keeps some heap of its own,
    // and how many start is a matter of timing.
    let mut runtime = tokio::runtime::Builder::new_current_thread();
    runtime.enable_all().max_blocking_threads(1);
    watched_on(&mut runtime, &memory, async move {
        // Existing backend memory is outside the rebuild governor, so it
        // cannot mask the private payload's release ordering.
        let fixture = crate::memory::MemoryGovernor::unlimited_for_tests();
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let entry = cold_entry(&vlog, &fixture, rows, 0).await;
        // Reopened, so the reads read (see L2): served from the write-through
        // cache, every value read is promoted to a shared `Bytes` once, and
        // that header stays with the cache's entry, not with the rebuild.
        drop(vlog);
        let vlog = VLog::open(path.as_path()).await.unwrap();
        let vdir = path.join("vindex-heap");
        async move {
            use crate::failpoint::{
                SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
            };
            let fp = SearchFailpoint::PayloadRebuildBeforePublish;
            arm_search_gate_at(fp, "heap");
            let mut rebuild = Box::pin(ensure_payload_loaded(
                &vlog, &vdir, &entry, 0, "heap", false, &m,
            ));
            tokio::select! {
                result = &mut rebuild => panic!("rebuild did not park: {result:?}"),
                () = wait_search_reached(fp, "heap") => {}
            }
            assert!(m.reserved_bytes() > 0, "private rebuild took no credit");
            drop(rebuild);
            release_search_gate_at(fp, "heap");
            assert_eq!(m.reserved_bytes(), 0, "cancelled rebuild kept credit");
            (vlog, entry, fixture)
        }
    });
}
