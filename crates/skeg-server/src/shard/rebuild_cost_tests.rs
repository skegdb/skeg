// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What the payload index's rebuild costs in accounting work, through the
//! real `ensure_payload_loaded`: from the log alone, and from a cached
//! `payload.idx` plus the rows written after its stamp. The measurement is
//! run by the lab one size per process; the two checks bound the work.
use super::*;

const ROWS: &str = "SKEG_REBUILD_COST_ROWS";
const SCOPE: BlobScope<'static> = BlobScope {
    tenant: 0,
    generation: IndexGeneration::LEGACY,
    name: "cost",
};

fn blob(id: u64) -> String {
    format!("tag=v{id}")
}

/// Rows `ids` into the log, one field each and a value of their own.
async fn log_rows(vlog: &VLog, ids: std::ops::Range<u64>) {
    for id in ids {
        vlog.tenant(0)
            .set(&SCOPE.key(id, 0), blob(id).as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
}

/// An unloaded index over rows `0..n`.
fn cold(memory: &Arc<crate::memory::MemoryGovernor>, n: u64) -> VectorEntry {
    let mut backend = skeg_vector::FlatIndex::new(4, QuantKind::F32);
    for id in 0..n {
        backend.insert(id, &[1.0; 4]);
    }
    let vindex = Vindex::recovered(
        "v",
        VectorBackend::Flat(Box::new(backend)),
        1,
        IndexGeneration::LEGACY,
        Arc::clone(memory),
    );
    Arc::new(index_lock::IndexLock::new("cost", vindex))
}

fn reset() {
    crate::payload::ACCOUNTING_WORK.with(|w| w.set((0, 0)));
}

fn work() -> (u64, u64) {
    crate::payload::ACCOUNTING_WORK.with(std::cell::Cell::get)
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

#[test]
#[ignore = "measurement: the lab runs it with SKEG_REBUILD_COST_ROWS set"]
fn the_rebuild_s_work_at_n_rows() {
    let n: u64 = std::env::var(ROWS).expect(ROWS).parse().unwrap();
    runtime().block_on(async {
        let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        log_rows(&vlog, 0..n).await;
        let entry = cold(&memory, n);
        let vdir = dir.path().join("vindex-cost");
        reset();
        let started = std::time::Instant::now();
        assert!(
            ensure_payload_loaded(&vlog, &vdir, &entry, 0, "cost", false, &memory)
                .await
                .unwrap(),
            "the rebuild did not run"
        );
        let micros = started.elapsed().as_micros();
        let (calls, visits) = work();
        assert_eq!(
            entry.read().payload.len() as u64,
            n,
            "the rebuild did not index every row"
        );
        println!("REBUILD-COST rows={n} calls={calls} visits={visits} micros={micros}");
    });
}

/// The rebuild from the log of N rows: one set term and one text per row.
#[test]
fn the_rebuild_s_accounting_is_linear() {
    const N: u64 = 2000;
    runtime().block_on(async {
        let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        log_rows(&vlog, 0..N).await;
        let entry = cold(&memory, N);
        reset();
        assert!(
            ensure_payload_loaded(
                &vlog,
                &dir.path().join("vindex-cost"),
                &entry,
                0,
                "cost",
                false,
                &memory
            )
            .await
            .unwrap()
        );
        assert_eq!(
            entry.read().payload.len() as u64,
            N,
            "fixture: every row indexed"
        );
        let (_, units) = work();
        assert!(
            units <= 2 * N + 8,
            "the accounting work grew past its linear bound: {units} for {N} rows"
        );
    });
}

/// A cache of N rows stamped, T rows written after it, the store reopened:
/// the directory walked once at open, then one set term and one text per
/// tail row - not the directory again for each of them.
#[test]
fn a_cached_tail_s_accounting_is_linear() {
    const N: u64 = 2000;
    const T: u64 = 64;
    runtime().block_on(async {
        let memory = crate::memory::MemoryGovernor::unlimited_for_tests();
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-cost");
        {
            let vlog = VLog::open(dir.path()).await.unwrap();
            log_rows(&vlog, 0..N).await;
            let stamp = vlog.write_snapshot().await.unwrap();
            let mut cached = PayloadIndex::default();
            for id in 0..N {
                cached.upsert(id, crate::payload::parse_fields(blob(id).as_bytes()));
            }
            cached.persist(&vdir, stamp, IndexGeneration::LEGACY.get()).unwrap();
            log_rows(&vlog, N..N + T).await;
            vlog.flush().await.unwrap();
        }
        let vlog = VLog::open(dir.path()).await.unwrap();
        assert!(vlog.recovered_from().is_some(), "fixture: the reopen did not start from the snapshot");
        let entry = cold(&memory, N + T);
        reset();
        // `false`: not rebuilt from the log. The cache taken is checked next.
        ensure_payload_loaded(&vlog, &vdir, &entry, 0, "cost", true, &memory).await.unwrap();
        let (_, mapped, _) = entry.read().payload.memory_bytes();
        assert!(mapped > 0, "fixture: the cache was not taken");
        assert_eq!(entry.read().payload.len() as u64, N + T, "fixture: every row indexed");
        let (_, units) = work();
        assert!(units <= N + 1 + 2 * T + 8, "the accounting work grew past its linear bound: {units} for {N} cached and {T} tail rows");
    });
}
