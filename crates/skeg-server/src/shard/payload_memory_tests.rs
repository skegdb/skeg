// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Cross-path admission probes: successful accounting is insufficient if the
//! allocation precedes admission, or a supposedly shrinking mutation grows.
use super::*;
use crate::payload::Value;
use crate::payload_disk::DiskPostings;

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

/// Flat is the cheapest backend to build; these tests are about the memory
/// the PERSISTED payload index costs and releases, so the fixture declares
/// durable rather than inheriting flat's ephemeral default and writing to a
/// scratch root none of them is asking about.
fn flat(memory: &Arc<crate::memory::MemoryGovernor>) -> Vindex {
    Vindex::new_at(
        VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(4, QuantKind::F32))),
        0,
        IndexGeneration::LEGACY,
        memory.clone(),
    )
    .with_persistence(super::Persistence::Durable)
}

/// Room for a one-row index's `payload.idx` write
/// ([`PayloadIndex::persist_bytes_bound`]) and less than a chunk.
const WRITE_ROOM: u64 = 128 << 10;

/// A skipped fold must remain pending independently of a successful file write.
/// Use the real periodic coordinator and its memo, not a copied fold sequence.
#[tokio::test]
async fn fold_refused_at_full_budget_retries_when_room_returns() {
    let dir = tempfile::TempDir::new().unwrap();
    let vlog = VLog::open(dir.path()).await.unwrap();
    vlog.set(b"seed", b"value", Durability::Relaxed)
        .await
        .unwrap();
    let memory = governor(2 * MEMORY_CHUNK);
    let mut index = flat(&memory);
    index.payload.upsert(1, vec![("tag".into(), Value::Int(7))]);
    let live = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(&memory, live).unwrap();
    let entry = Arc::new(index_lock::IndexLock::new("fold-retry-room", index));
    let indexes = RwLock::new(HashMap::from([(
        "fold-retry-room".to_owned(),
        entry.clone(),
    )]));
    // Room for the file's write, which is promised first, but not for the
    // candidate's chunk.
    let other = memory.try_reserve(MEMORY_CHUNK - WRITE_ROOM).unwrap();
    let mut written = HashMap::new();
    snapshot_and_payload_indexes(&vlog, &indexes, dir.path(), 0, &mut written, false).await;
    {
        let g = entry.read();
        assert_eq!(
            g.payload.memory_bytes().1,
            0,
            "full budget must refuse the candidate"
        );
        assert_eq!(g.payload.payload_heap_bytes(), live);
        assert_eq!(
            Vindex::reservation_bytes(&g.payload_memory),
            MEMORY_CHUNK,
            "a refused candidate must not reduce the live reservation"
        );
    }
    assert_eq!(memory.reserved_bytes(), 2 * MEMORY_CHUNK - WRITE_ROOM);
    assert!(
        dir.path()
            .join("vindex-fold-retry-room/payload.idx")
            .exists()
    );
    drop(other);
    // No write and no forced snapshot: room alone becomes available.
    snapshot_and_payload_indexes(&vlog, &indexes, dir.path(), 0, &mut written, false).await;
    let g = entry.read();
    assert!(
        g.payload.memory_bytes().1 > 0,
        "a persisted-but-unfolded payload was skipped after credit became available"
    );
    assert_eq!(g.payload.memory_bytes().2, 0);
    assert_eq!(
        crate::payload::Filter::Eq("tag".into(), Value::Int(7)).evaluate(&g.payload),
        vec![1]
    );
}

/// Serialized bytes are not an upper bound on parsed tree allocations.
/// Many one-value fields exercise the sparse-node case, not long strings.
#[test]
fn directory_admission_covers_many_short_fields() {
    let dir = tempfile::TempDir::new().unwrap();
    let stamp = (1, 0);
    let generation = IndexGeneration::LEGACY.get();
    let mut payload = PayloadIndex::default();
    payload.upsert(
        1,
        (0..4000)
            .map(|n| (format!("f{n}"), Value::Int(1)))
            .collect(),
    );
    payload.persist(dir.path(), stamp, generation).unwrap();
    drop(payload);
    let estimate = DiskPostings::peek_directory_heap_bytes(dir.path(), stamp, generation).unwrap();
    let admitted = Vindex::chunked_memory(estimate);
    let before = crate::counting_allocator::live_bytes();
    let disk = DiskPostings::open(dir.path(), stamp, generation).unwrap();
    let allocated = crate::counting_allocator::live_bytes() - before;
    assert!(
        admitted >= allocated as u64,
        "directory parse exceeds admission: estimate={estimate}, admitted={admitted}, allocated={allocated}, reported={}",
        disk.directory_heap_bytes()
    );
}

/// The published directory's estimate must cover sparse nodes as well.
#[test]
fn directory_admission_covers_chunk_boundaries() {
    for fields in [4600, 4700, 10_000, 50_000] {
        let dir = tempfile::TempDir::new().unwrap();
        let generation = IndexGeneration::LEGACY.get();
        let mut payload = PayloadIndex::default();
        payload.upsert(
            1,
            (0..fields)
                .map(|n| (format!("f{n}"), Value::Int(1)))
                .collect(),
        );
        payload.persist(dir.path(), (1, 0), generation).unwrap();
        drop(payload);
        let estimate =
            DiskPostings::peek_directory_heap_bytes(dir.path(), (1, 0), generation).unwrap();
        let admitted = Vindex::chunked_memory(estimate);
        let before = crate::counting_allocator::live_bytes();
        let disk = DiskPostings::open(dir.path(), (1, 0), generation).unwrap();
        let allocated = crate::counting_allocator::live_bytes() - before;
        assert!(
            admitted >= allocated as u64,
            "chunk slack does not cover directory: fields={fields}, estimate={estimate}, admitted={admitted}, allocated={allocated}, reported={}",
            disk.directory_heap_bytes()
        );
    }
}

/// A governor shared by shards can grant released room to another index.
/// Reproduce that ordering deterministically, without scheduler timing.
///
/// Room is 5 MiB, because at 3 MiB the three requirements cannot hold at
/// once and no implementation can make them: `live` chunks to the whole 3
/// MiB, so the only way another debtor can take 2 MiB is if preparing the
/// candidate first RELEASES it, and once released into a full governor no
/// restore can demand it back (`NoHeadroom { reserved: 3145728, requested:
/// 2097152, usable: 3145728 }` is the failure, and it is arithmetic, not a
/// defect in the restore). That is the proof a shrink-then-restore shape is
/// wrong rather than mistuned, and why the candidate holds a separate
/// promise. With room for both promises the same ordering is exercised: a
/// live promise, a candidate beside it, another debtor taking what is
/// genuinely left, a refused swap - and nothing to buy back.
#[test]
fn skipped_fold_can_restore_credit_when_another_shard_takes_released_room() {
    let dir = tempfile::TempDir::new().unwrap();
    let memory = governor(5 * MEMORY_CHUNK);
    let mut index = flat(&memory);
    let generation = index.generation.get();
    index.payload.upsert(1, vec![("f".into(), Value::Int(1))]);
    let epoch = index.payload.epoch().unwrap();
    index
        .payload
        .persist(dir.path(), (1, 0), generation)
        .unwrap();
    index
        .payload
        .upsert(2, vec![("g".repeat(1024 * 1024), Value::Int(2))]);
    let live = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(&memory, live).unwrap();
    assert_eq!(memory.reserved_bytes(), 3 * MEMORY_CHUNK);
    let estimate = DiskPostings::peek_directory_heap_bytes(dir.path(), (1, 0), generation).unwrap();
    // The candidate's OWN credit, separate from the live index's: preparing
    // it must not reduce what covers the live payload, which is the whole
    // reason a later restore is never needed.
    let candidate = memory
        .try_reserve(Vindex::chunked_memory(estimate))
        .expect("the candidate's own credit fits beside the live index's");
    assert_eq!(
        Vindex::reservation_bytes(&index.payload_memory),
        3 * MEMORY_CHUNK,
        "preparing a candidate must not release the live index's credit"
    );
    // Other shards use the same governor and need no lock on this index.
    // What is left is genuinely free room, not room taken from under the
    // live payload.
    let other = memory.try_reserve(MEMORY_CHUNK).unwrap();
    let disk = DiskPostings::open(dir.path(), (1, 0), generation).unwrap();
    assert_eq!(
        index.try_fold_payload(generation, epoch, disk, candidate),
        Err(FoldRefusal::Stale)
    );
    // Nothing to buy back: the refusal released only the candidate's own
    // credit, so this is a no-op resize to the size already held.
    let settled = index.reserve_payload_memory(&memory, live);
    assert!(
        settled.is_ok(),
        "settle-back can fail after releasing live credit: {settled:?}; other={}",
        other.bytes()
    );
    assert!(index.payload_memory.as_ref().unwrap().bytes() >= live);
}

/// The published directory's estimate must cover sparse nodes as well.
#[test]
fn directory_report_covers_sparse_nodes() {
    let dir = tempfile::TempDir::new().unwrap();
    let generation = IndexGeneration::LEGACY.get();
    let mut payload = PayloadIndex::default();
    payload.upsert(1, vec![("f".into(), Value::Int(1))]);
    payload.persist(dir.path(), (1, 0), generation).unwrap();
    drop(payload);
    let before = crate::counting_allocator::live_bytes();
    let disk = DiskPostings::open(dir.path(), (1, 0), generation).unwrap();
    let allocated = crate::counting_allocator::live_bytes() - before;
    assert!(
        disk.directory_heap_bytes() >= allocated as u64,
        "directory report undercounts sparse nodes: reported={}, allocated={allocated}",
        disk.directory_heap_bytes()
    );
}

/// Exercise the preparation and rejection sequence used by the periodic
/// fold, INCLUDING the settle-back this test originally found missing: a
/// `try_fold_payload` that returns `false` - an epoch/generation race, same
/// as here, or its own admission refusing the real parsed size - must not
/// leave the provisional reservation stuck at an estimate sized for a
/// candidate that never replaced anything, while the live (un-folded)
/// index it left untouched needs its own, possibly larger or smaller,
/// credit. This is a component test, not a scheduler/race test.
#[test]
fn skipped_fold_preserves_the_live_payload_reservation() {
    let dir = tempfile::TempDir::new().unwrap();
    let memory = governor(16 * MEMORY_CHUNK);
    let mut index = flat(&memory);
    let generation = index.generation.get();
    index.payload.upsert(1, vec![("f".into(), Value::Int(1))]);
    let epoch = index.payload.epoch().unwrap();
    index
        .payload
        .persist(dir.path(), (1, 0), generation)
        .unwrap();
    // A write lands after capture; the old file must not replace this state.
    index
        .payload
        .upsert(2, vec![("g".repeat(1024 * 1024), Value::Int(2))]);
    let live = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(&memory, live).unwrap();
    assert!(memory.reserved_bytes() >= live);
    let estimate = DiskPostings::peek_directory_heap_bytes(dir.path(), (1, 0), generation).unwrap();
    // The candidate's own promise, beside the live one rather than carved
    // out of it - so a refused swap needs no settle-back at all.
    let candidate = memory
        .try_reserve(Vindex::chunked_memory(estimate))
        .expect("the candidate's own credit");
    let disk = DiskPostings::open(dir.path(), (1, 0), generation).unwrap();
    let folded = index.try_fold_payload(generation, epoch, disk, candidate);
    assert_eq!(folded, Err(FoldRefusal::Stale));
    assert_eq!(index.payload.payload_heap_bytes(), live);
    assert!(
        memory.reserved_bytes() >= live,
        "skipped fold left live heap uncovered: live={live}, reserved={}",
        memory.reserved_bytes()
    );
}

/// Long field names are owned both by the field map and the canonical blob.
/// Comparing the estimate only to `memory_bytes` would miss their shared omission.
#[test]
fn payload_heap_estimate_covers_owned_long_field_names() {
    let mut payload = PayloadIndex::default();
    let before = crate::counting_allocator::live_bytes();
    payload.upsert(1, vec![("f".repeat(512 * 1024), Value::Int(1))]);
    let owned = crate::counting_allocator::live_bytes() - before;
    let reported = payload.payload_heap_bytes();
    assert!(
        owned > 512 * 1024,
        "the fixture must retain a long field name"
    );
    assert!(
        reported >= owned as u64,
        "payload upper bound omits owned heap: reported={reported}, allocator_live={owned}"
    );
}

/// A valid cache must be refused before parsing its corpus-sized directory.
/// This current-thread future takes the cache branch without a pending read;
/// the allocator window therefore measures the thread that parses it.
#[tokio::test]
async fn refused_cache_load_does_not_allocate_the_directory_first() {
    let dir = tempfile::TempDir::new().unwrap();
    let vdir = dir.path().join("vindex-cache-admission-check");
    let vlog = VLog::open(dir.path()).await.unwrap();
    vlog.set(b"seed", b"value", Durability::Relaxed)
        .await
        .unwrap();
    let stamp = vlog.write_snapshot().await.unwrap();
    drop(vlog);
    let vlog = VLog::open(dir.path()).await.unwrap();
    assert_eq!(vlog.recovered_from().unwrap().stamp, stamp);
    {
        let mut payload = PayloadIndex::default();
        for id in 0..512 {
            payload.upsert(
                id,
                vec![(
                    "tag".into(),
                    Value::Keyword(format!("{id:08x}{}", "x".repeat(4096))),
                )],
            );
        }
        payload
            .persist(&vdir, stamp, IndexGeneration::LEGACY.get())
            .unwrap();
    }
    // Verify that the file is valid and its directory, independently of the
    // postings mapping, dwarfs the permitted scratch window.
    let disk = DiskPostings::open(&vdir, stamp, IndexGeneration::LEGACY.get()).unwrap();
    assert!(disk.directory_heap_bytes() > 2 * MEMORY_CHUNK);
    drop(disk);
    let memory = governor(100);
    let mut index = flat(&memory);
    index.payload_loaded = false;
    let entry = Arc::new(index_lock::IndexLock::new("cache-admission-check", index));
    let before = crate::counting_allocator::live_bytes();
    crate::counting_allocator::reset_peak();
    let result = ensure_payload_loaded(
        &vlog,
        &vdir,
        &entry,
        0,
        "cache-admission-check",
        true,
        &memory,
    )
    .await;
    let peak = crate::counting_allocator::peak_bytes() - before;
    assert!(
        result.is_err(),
        "the 100-byte budget must reject the directory"
    );
    assert!(!entry.read().payload_loaded);
    assert_eq!(memory.reserved_bytes(), 0);
    assert!(
        peak < 256 * 1024,
        "refusal came after allocating the directory: peak={peak} bytes with only 100 bytes of budget"
    );
}

/// Deleting a mapped posting inserts into `shadowed`; this can cross the
/// reservation boundary even though no new payload blob was supplied.
#[tokio::test]
async fn vdel_of_folded_row_does_not_publish_unadmitted_shadow_heap() {
    let dir = tempfile::TempDir::new().unwrap();
    let vlog = VLog::open(dir.path()).await.unwrap();
    let memory = governor(MEMORY_CHUNK);
    let mut index = flat(&memory);
    let ids: Vec<u64> = (0..20_000).collect();
    if let VectorBackend::Flat(backend) = &mut index.backend {
        for &id in &ids {
            backend.insert(id, &[1.0; 4]);
        }
    }
    let value = Value::Keyword("shared".into());
    let vdir = dir.path().join("vindex-delete-admission-check");
    crate::payload_disk::write(
        &vdir,
        (1, 0),
        index.generation.get(),
        &ids,
        std::iter::once(("tag", &value, ids.as_slice())),
    )
    .unwrap();
    index.payload =
        PayloadIndex::from_disk(DiskPostings::open(&vdir, (1, 0), index.generation.get()).unwrap());
    // Learn one shadow entry's increment, then seed a valid state immediately
    // below the chunk boundary. The actual crossing uses the real VDEL worker.
    let directory = index.payload.payload_heap_bytes();
    index.payload.remove(0);
    let increment = index.payload.payload_heap_bytes() - directory;
    assert!(increment > 0);
    let mut victim = 1;
    while index.payload.payload_heap_bytes() + increment <= MEMORY_CHUNK {
        index.payload.remove(victim);
        victim += 1;
    }
    assert!(victim < 20_000);
    let heap_before = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(&memory, heap_before).unwrap();
    let entry = Arc::new(index_lock::IndexLock::new("delete-admission-check", index));
    let indexes = RwLock::new(HashMap::from([(
        "delete-admission-check".into(),
        entry.clone(),
    )]));
    let catalogue = RwLock::new(IdentityCatalogue::default());
    let provenance = parking_lot::Mutex::new(super::provenance::Provenance::load(dir.path()));
    let quota = Arc::new(crate::quota::TenantVectorQuota::new());
    let _response = worker::vector::on_vdel(
        worker::WorkerCx {
            vlog: &vlog,
            vindexes: &indexes,
            catalogue: &catalogue,
            provenance: &provenance,
            dir: dir.path(),
            vsearch_pool: None,
            quota: &quota,
            memory: &memory,
            tier: QuantKind::F32,
            mmap_tier: false,
            mmap_graph: false,
            read_only: false,
            pressure: None,
        },
        "delete-admission-check".into(),
        victim,
        0,
        crate::quota::QuotaEffect::Delete,
        None,
    )
    .await;
    let g = entry.read();
    let heap = g.payload.payload_heap_bytes();
    let held = Vindex::reservation_bytes(&g.payload_memory);
    assert!(
        held >= heap,
        "VDEL left published heap outside its credit: held={held}, heap={heap}, before={heap_before}"
    );
}

/// The fold call site (`snapshot_and_payload_indexes`) had the same
/// allocate-before-admit shape as the fast path: `DiskPostings::open` ran
/// unconditionally, so a candidate too large for the budget still landed on
/// the heap before the refusal. Exercises the same sequence the call site
/// now uses (peek, reserve against the peek, open only if that succeeds)
/// directly rather than through `snapshot_and_payload_indexes`: that
/// function's own persist (building and writing the same body this test's
/// setup does) shares the measured allocator window with any fold attempt
/// inside it, so measuring around the whole call cannot isolate the
/// candidate parse's cost the way this test needs to.
#[tokio::test]
async fn refused_fold_does_not_allocate_the_candidate_directory_first() {
    let dir = tempfile::TempDir::new().unwrap();
    let vdir = dir.path().join("vindex-fold-admission-check");
    let memory = governor(100);
    let index = flat(&memory);
    let generation = index.generation.get();
    let stamp = (1u64, 0u64);
    {
        let mut payload = PayloadIndex::default();
        for id in 0..512u64 {
            payload.upsert(
                id,
                vec![(
                    "tag".into(),
                    Value::Keyword(format!("{id:08x}{}", "x".repeat(4096))),
                )],
            );
        }
        payload.persist(&vdir, stamp, generation).unwrap();
    }
    let estimate = DiskPostings::peek_directory_heap_bytes(&vdir, stamp, generation)
        .expect("the file just persisted must be readable");

    let before = crate::counting_allocator::live_bytes();
    crate::counting_allocator::reset_peak();
    let mut index = index;
    let admitted = index.reserve_payload_memory(&memory, Vindex::chunked_memory(estimate));
    let opened = admitted
        .is_ok()
        .then(|| DiskPostings::open(&vdir, stamp, generation))
        .flatten();
    let peak = crate::counting_allocator::peak_bytes() - before;

    assert!(
        admitted.is_err(),
        "the 100-byte budget must reject estimate={estimate}"
    );
    assert!(
        opened.is_none(),
        "a refused peek-based reservation must never reach open"
    );
    assert_eq!(memory.reserved_bytes(), 0);
    assert!(
        peak < 256 * 1024,
        "refusal came after allocating the candidate directory: peak={peak} bytes with only 100 bytes of budget"
    );
}

/// The delta's own estimate, across the shapes the directory test covers for
/// the mapped side: many short fields, several values per field, several ids
/// per value, and insertion orders that build the same trees differently.
/// `payload_heap_bytes` is what every admission site reserves against, so it
/// must bound the allocator at each of these shapes, not just the one where
/// a huge field name dominates everything else.
#[test]
fn payload_heap_estimate_covers_many_short_fields_and_cardinalities() {
    for (label, fields, values, ids, reversed) in [
        ("many short fields", 4600usize, 1usize, 1usize, false),
        ("past the first split", 12, 1, 1, false),
        ("values per field", 200, 12, 1, false),
        ("ids per value", 200, 1, 12, false),
        ("reverse insertion", 4600, 1, 1, true),
    ] {
        let mut payload = PayloadIndex::default();
        let before = crate::counting_allocator::live_bytes();
        let order: Vec<usize> = if reversed {
            (0..fields).rev().collect()
        } else {
            (0..fields).collect()
        };
        let mut id = 0u64;
        for f in order {
            for v in 0..values {
                for _ in 0..ids {
                    payload.upsert(id, vec![(format!("f{f}"), Value::Int(v as i64))]);
                    id += 1;
                }
            }
        }
        let owned = crate::counting_allocator::live_bytes() - before;
        let reported = payload.payload_heap_bytes();
        assert!(
            reported >= owned as u64,
            "{label}: delta estimate undercounts the allocator: reported={reported}, allocator_live={owned}"
        );
    }
}

/// The other half of retrying a pending fold: the file on disk describes the
/// epoch it was WRITTEN at, so a retry must be held to that epoch and not to
/// whatever the index looks like when room finally returns. A write landing
/// between the refusal and the retry makes the candidate obsolete; adopting
/// it anyway would drop that write from every filtered search.
#[tokio::test]
async fn a_pending_fold_is_not_adopted_after_a_write_overtakes_its_file() {
    let dir = tempfile::TempDir::new().unwrap();
    let vlog = VLog::open(dir.path()).await.unwrap();
    vlog.set(b"seed", b"value", Durability::Relaxed)
        .await
        .unwrap();
    let memory = governor(2 * MEMORY_CHUNK);
    let mut index = flat(&memory);
    index.payload.upsert(1, vec![("tag".into(), Value::Int(7))]);
    index
        .reserve_payload_memory(&memory, index.payload.payload_heap_bytes())
        .unwrap();
    let entry = Arc::new(index_lock::IndexLock::new("fold-stale-retry", index));
    let indexes = RwLock::new(HashMap::from([(
        "fold-stale-retry".to_owned(),
        entry.clone(),
    )]));
    let other = memory.try_reserve(MEMORY_CHUNK - WRITE_ROOM).unwrap();
    let mut written = HashMap::new();
    snapshot_and_payload_indexes(&vlog, &indexes, dir.path(), 0, &mut written, false).await;
    assert!(
        dir.path()
            .join("vindex-fold-stale-retry/payload.idx")
            .exists(),
        "the pass must have persisted a candidate to retry"
    );

    // Lands after the file was written, so the file no longer describes the
    // index: the epoch moves with it.
    entry
        .write()
        .payload
        .upsert(2, vec![("tag".into(), Value::Int(9))]);
    drop(other);
    snapshot_and_payload_indexes(&vlog, &indexes, dir.path(), 0, &mut written, false).await;

    let g = entry.read();
    assert_eq!(
        crate::payload::Filter::Eq("tag".into(), Value::Int(9)).evaluate(&g.payload),
        vec![2],
        "the write that overtook the candidate was dropped by the retry"
    );
    assert_eq!(
        crate::payload::Filter::Eq("tag".into(), Value::Int(7)).evaluate(&g.payload),
        vec![1],
        "the row the candidate did describe must survive too"
    );
}

/// The governor does not know what persistence is, and must not learn.
///
/// An ephemeral index holds its rows in the same RAM as a durable one, so
/// admission is the same question with the same answer. Pinned here because
/// the cheap mistake is the one this release has already made twice - a
/// check that asks what KIND of index it is looking at - and memory is the
/// worst place to make it: the way out would be "write to a flat index to
/// escape the budget", which is an OOM with extra steps.
#[tokio::test]
async fn admission_does_not_care_whether_the_index_survives_a_restart() {
    const CHUNK: u64 = 8 * 1024 * 1024;
    let mut refusals = Vec::new();
    for persistence in [super::Persistence::Durable, super::Persistence::Ephemeral] {
        let memory = governor(CHUNK);
        let mut idx = Vindex::new_with_governor(
            VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(4, QuantKind::F32))),
            0,
            memory.clone(),
        )
        .with_persistence(persistence);
        // The vectors take the budget; the payload then has nowhere to go,
        // so the whole admission is refused and neither half is kept.
        let refused = idx
            .reserve_write_memory(&memory, CHUNK, Some(CHUNK))
            .is_err();
        refusals.push((persistence, refused, memory.reserved_bytes()));
    }
    assert_eq!(
        refusals[0].1, refusals[1].1,
        "admission answered differently for the same request: {refusals:?}"
    );
    assert!(
        refusals[0].1,
        "the fixture admitted the write, so it tested nothing: {refusals:?}"
    );
    assert_eq!(
        (refusals[0].2, refusals[1].2),
        (0, 0),
        "a refused admission left a reservation behind: {refusals:?}"
    );
}

/// What `memory` held at each `DiskPostings` freed while `f` ran.
fn freed_postings_during<T>(
    memory: &Arc<crate::memory::MemoryGovernor>,
    f: impl FnOnce() -> T,
) -> (T, Vec<u64>) {
    crate::payload_disk::FREED_POSTINGS
        .with(|w| *w.borrow_mut() = Some((memory.clone(), Vec::new())));
    let out = f();
    let held = crate::payload_disk::FREED_POSTINGS
        .with(|w| w.borrow_mut().take())
        .map(|(_, held)| held)
        .unwrap_or_default();
    (out, held)
}

/// A refused candidate is freed while its credit is still held, the live
/// index's credit is left as it was, and nothing stays reserved once the
/// index is gone.
fn refused_candidate_is_freed_on_its_credit(
    memory: &Arc<crate::memory::MemoryGovernor>,
    mut index: Vindex,
    why: FoldRefusal,
    fold: impl FnOnce(&mut Vindex) -> Result<(), FoldRefusal>,
) {
    let live = Vindex::reservation_bytes(&index.payload_memory);
    let before = memory.reserved_bytes();
    let (folded, held) = freed_postings_during(memory, || fold(&mut index));
    assert_eq!(folded, Err(why), "the refusal named another reason");
    assert_eq!(
        held.len(),
        1,
        "fixture: the candidate was freed once in the fold"
    );
    assert_eq!(
        held[0], before,
        "a refused candidate was freed off its credit: {} held, {before} before the fold",
        held[0]
    );
    assert_eq!(
        Vindex::reservation_bytes(&index.payload_memory),
        live,
        "a refused fold moved the live credit"
    );
    drop(index);
}

/// Generation/epoch refusal: a write moved the epoch after the snapshot.
#[test]
fn a_candidate_refused_for_its_epoch_is_freed_on_its_credit() {
    let dir = tempfile::TempDir::new().unwrap();
    let memory = governor(16 * MEMORY_CHUNK);
    let mut index = flat(&memory);
    let generation = index.generation.get();
    index.payload.upsert(1, vec![("f".into(), Value::Int(1))]);
    let epoch = index.payload.epoch().unwrap();
    index
        .payload
        .persist(dir.path(), (1, 0), generation)
        .unwrap();
    index.payload.upsert(2, vec![("g".into(), Value::Int(2))]);
    let live = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(&memory, live).unwrap();
    let estimate = DiskPostings::peek_directory_heap_bytes(dir.path(), (1, 0), generation).unwrap();
    let candidate = memory
        .try_reserve(Vindex::chunked_memory(estimate))
        .unwrap();
    let disk = DiskPostings::open(dir.path(), (1, 0), generation).unwrap();
    refused_candidate_is_freed_on_its_credit(&memory, index, FoldRefusal::Stale, |index| {
        index.try_fold_payload(generation, epoch, disk, candidate)
    });
    assert_eq!(
        memory.reserved_bytes(),
        0,
        "a reservation outlived the fold and its index"
    );
}

/// Resize refusal: the parsed candidate needs more than its credit and the
/// governor has no room left to grow it.
#[test]
fn a_candidate_refused_its_growth_is_freed_on_its_credit() {
    let dir = tempfile::TempDir::new().unwrap();
    let memory = governor(64 * MEMORY_CHUNK);
    let mut index = flat(&memory);
    let generation = index.generation.get();
    for id in 0..512_u64 {
        index.payload.upsert(
            id,
            vec![(
                "tag".into(),
                Value::Keyword(format!("{id:04x}-{}", "x".repeat(4096))),
            )],
        );
    }
    let epoch = index.payload.epoch().unwrap();
    index
        .payload
        .persist(dir.path(), (1, 0), generation)
        .unwrap();
    let live = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(&memory, live).unwrap();
    let directory = DiskPostings::open(dir.path(), (1, 0), generation)
        .unwrap()
        .directory_heap_bytes();
    assert!(
        directory > MEMORY_CHUNK,
        "fixture: the directory must outgrow one chunk: {directory}"
    );
    let candidate = memory.try_reserve(MEMORY_CHUNK).unwrap();
    let other = memory
        .try_reserve(64 * MEMORY_CHUNK - memory.reserved_bytes())
        .unwrap();
    let disk = DiskPostings::open(dir.path(), (1, 0), generation).unwrap();
    refused_candidate_is_freed_on_its_credit(
        &memory,
        index,
        FoldRefusal::CandidateGrowth,
        |index| index.try_fold_payload(generation, epoch, disk, candidate),
    );
    drop(other);
    assert_eq!(
        memory.reserved_bytes(),
        0,
        "a reservation outlived the fold and its index"
    );
}
