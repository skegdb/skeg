// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A full-scan recovery under a byte limit: the same index as the unbounded
//! scan, from as many passes as the limit makes necessary, the segments'
//! counters as the single pass leaves them, the index without spare capacity,
//! and a refusal that names its numbers when the live index alone does not fit.

use std::collections::BTreeMap;

use super::*;
use tempfile::TempDir;

const SEGMENT: u64 = 4096;

fn key(i: u64) -> Vec<u8> {
    format!("k{i:06}").into_bytes()
}

/// Keys written, overwritten, deleted, written again and deleted again over
/// several small segments, with no snapshot to start from.
async fn churned(dir: &Path) {
    let v = VLog::open_with_max_segment(dir, SEGMENT).await.unwrap();
    for i in 0..300 {
        v.set(&key(i), format!("a{i}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (0..300).step_by(3) {
        v.del(&key(i), Durability::Relaxed).await.unwrap();
    }
    for i in (0..300).step_by(2) {
        v.set(&key(i), format!("b{i}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (0..300).step_by(5) {
        v.del(&key(i), Durability::Relaxed).await.unwrap();
    }
    let batch: Vec<(Vec<u8>, Vec<u8>)> = (300..306)
        .map(|i| (key(i), format!("c{i}").into_bytes()))
        .collect();
    let pairs: Vec<(&[u8], &[u8])> = batch.iter().map(|(k, v)| (&k[..], &v[..])).collect();
    v.set_many(&pairs, Durability::Relaxed).await.unwrap();
    v.flush().await.unwrap();
    assert!(
        v.inner.read_segments.borrow().len() > 8,
        "the fixture needs many segments"
    );
}

async fn open_limited(dir: &Path, limit: Option<u64>) -> Result<VLog> {
    let disk = new_shared_disk();
    if let Some(limit) = limit {
        disk.lock().set_scan_limit(limit);
    }
    VLog::open_shared_mode(dir, SEGMENT, disk, false, None).await
}

async fn state(v: &VLog) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut out = BTreeMap::new();
    for i in 0..340 {
        if let Some(value) = v.get(&key(i)).await.unwrap() {
            out.insert(key(i), value.to_vec());
        }
    }
    out
}

fn counters(v: &VLog) -> Vec<(u16, u64, u64, u64, bool)> {
    v.inner
        .read_segments
        .borrow()
        .iter()
        .map(|s| {
            (
                s.id,
                s.used.get(),
                s.tombs.get(),
                s.live.get(),
                s.verified.get(),
            )
        })
        .collect()
}

#[tokio::test]
async fn a_scan_under_a_limit_recovers_what_the_unbounded_scan_does() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let whole = open_limited(dir.path(), None).await.unwrap();
    assert!(whole.recovery_cost().full_scan, "no snapshot: a full scan");
    assert_eq!(whole.recovery_cost().passes, 1, "no limit, one pass");
    let want = state(&whole).await;
    drop(whole);
    // The live index alone is 170 keys of ~7 bytes plus an entry each; the
    // limit leaves a fraction of the scan's own table.
    let limit = 24 * 1024;
    let bounded = open_limited(dir.path(), Some(limit)).await.unwrap();
    let cost = bounded.recovery_cost();
    assert!(cost.full_scan);
    assert!(cost.passes > 1, "the limit must force several passes");
    assert!(
        cost.peak_bytes <= limit,
        "the scan held {} bytes under a limit of {limit}",
        cost.peak_bytes
    );
    assert_eq!(state(&bounded).await, want, "a different index");
    assert_eq!(bounded.len(), want.len());
}

#[tokio::test]
async fn a_scan_under_a_limit_leaves_the_segments_counters_as_one_pass_does() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let whole = counters(&open_limited(dir.path(), None).await.unwrap());
    let bounded = open_limited(dir.path(), Some(24 * 1024)).await.unwrap();
    assert!(bounded.recovery_cost().passes > 1);
    assert_eq!(
        counters(&bounded),
        whole,
        "used, tombstone and live bytes drift when a segment is read once per pass"
    );
}

#[tokio::test]
async fn a_bounded_open_gives_back_the_capacity_the_scan_needed() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let v = open_limited(dir.path(), None).await.unwrap();
    let (len, capacity) = {
        let index = v.inner.index.borrow();
        (index.len(), index.capacity())
    };
    assert!(len > 100);
    assert!(
        capacity <= len + len / 7 + 8,
        "the index keeps room for {capacity} keys for {len}"
    );
}

#[tokio::test]
async fn a_live_index_that_does_not_fit_is_refused_with_its_numbers() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let Err(refused) = open_limited(dir.path(), Some(6 * 1024)).await else {
        panic!("the open went on with a limit its live index cannot meet");
    };
    let Error::Io(e) = refused else {
        panic!("a refusal is an I/O error of kind OutOfMemory: {refused:?}");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
    let msg = e.to_string();
    assert!(
        msg.contains("6144") && msg.contains("live"),
        "the refusal must name the limit and the live index: {msg}"
    );
}

#[tokio::test]
async fn the_work_a_scan_may_do_is_bounded_and_refused_past_it() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let disk = new_shared_disk();
    {
        let mut d = disk.lock();
        d.set_scan_limit(24 * 1024);
        d.set_scan_max_passes(2);
    }
    let Err(refused) = VLog::open_shared_mode(dir.path(), SEGMENT, disk, false, None).await else {
        panic!("two passes cannot cover this store under this limit");
    };
    let msg = refused.to_string();
    assert!(
        msg.contains("passes"),
        "the refusal names the work limit: {msg}"
    );
}

#[test]
fn winners_past_their_limit_say_so_and_stop_growing() {
    let mut winners = RecoveryWinners::new(0);
    winners.set_limit(4096);
    let entry = IndexEntry {
        fingerprint: 0,
        segment_id: 0,
        _pad: 0,
        offset: 0,
        size: 0,
    };
    for i in 0..10_000u64 {
        winners
            .offer(&key(i), entry, i + 1, RecordKind::Scalar, &[])
            .unwrap();
        if winners.overflowed() {
            break;
        }
    }
    assert!(winners.overflowed(), "10,000 keys under 4 KiB");
    assert!(winners.peak_bytes() <= 4096, "{}", winners.peak_bytes());
    let held = winners.len();
    winners
        .offer(&key(99_999), entry, 1, RecordKind::Scalar, &[])
        .unwrap();
    assert_eq!(winners.len(), held, "an overflowed table takes no more");
}

/// A credit that lends up to `cap` bytes in all and records the most it held at once.
struct Lender {
    cap: u64,
    asked_most: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Loans opened and not yet dropped.
    open_loans: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Resizes asked of the loans, granted or not.
    asks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

struct Loan {
    cap: u64,
    asked_most: std::sync::Arc<std::sync::atomic::AtomicU64>,
    open_loans: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    asks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Drop for Loan {
    fn drop(&mut self) {
        self.open_loans
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl ScanLoan for Loan {
    fn resize(&mut self, bytes: u64) -> std::io::Result<()> {
        self.asks.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if bytes > self.cap {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                "no room",
            ));
        }
        self.asked_most
            .fetch_max(bytes, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

fn lent_by(lender: &Lender) -> SharedTenantDisk {
    let disk = new_shared_disk();
    let (cap, asked_most, open_loans, asks) = (
        lender.cap,
        lender.asked_most.clone(),
        lender.open_loans.clone(),
        lender.asks.clone(),
    );
    disk.lock().set_scan_credit(std::sync::Arc::new(move || {
        open_loans.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::new(Loan {
            cap,
            asked_most: asked_most.clone(),
            open_loans: open_loans.clone(),
            asks: asks.clone(),
        }) as Box<dyn ScanLoan>
    }));
    disk
}

#[tokio::test]
async fn a_scan_asks_its_credit_for_what_it_holds_and_not_for_its_limit() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let lender = Lender {
        cap: u64::MAX,
        asked_most: Default::default(),
        open_loans: Default::default(),
        asks: Default::default(),
    };
    let disk = lent_by(&lender);
    let v = VLog::open_shared_mode(dir.path(), SEGMENT, disk, false, None)
        .await
        .unwrap();
    let asked = lender.asked_most.load(std::sync::atomic::Ordering::SeqCst);
    assert!(asked > 0, "a scan that holds a table asked for nothing");
    assert!(
        asked < 256 * 1024,
        "{asked} bytes asked for a store of 340 keys: the default limit is {DEFAULT_SCAN_LIMIT}"
    );
    assert_eq!(v.recovery_cost().passes, 1);
}

#[tokio::test]
async fn a_credit_that_lends_little_makes_the_scan_take_more_passes_to_the_same_index() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let want = state(&open_limited(dir.path(), None).await.unwrap()).await;
    let lender = Lender {
        cap: 24 * 1024,
        asked_most: Default::default(),
        open_loans: Default::default(),
        asks: Default::default(),
    };
    let v = VLog::open_shared_mode(dir.path(), SEGMENT, lent_by(&lender), false, None)
        .await
        .unwrap();
    assert!(v.recovery_cost().passes > 1, "{:?}", v.recovery_cost());
    assert!(lender.asked_most.load(std::sync::atomic::Ordering::SeqCst) <= 24 * 1024 + 4096);
    assert_eq!(state(&v).await, want);
}

#[tokio::test]
async fn a_credit_that_lends_nothing_refuses_the_open_with_its_numbers() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    let lender = Lender {
        cap: 0,
        asked_most: Default::default(),
        open_loans: Default::default(),
        asks: Default::default(),
    };
    let Err(refused) =
        VLog::open_shared_mode(dir.path(), SEGMENT, lent_by(&lender), false, None).await
    else {
        panic!("the open went on with no memory lent");
    };
    let Error::Io(e) = refused else {
        panic!("{refused:?}")
    };
    assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
    assert!(e.to_string().contains("recovery refused"), "{e}");
}

#[tokio::test]
async fn a_loan_is_given_back_whether_the_open_succeeds_or_is_refused() {
    let dir = TempDir::new().unwrap();
    churned(dir.path()).await;
    for cap in [u64::MAX, 24 * 1024, 0] {
        let lender = Lender {
            cap,
            asked_most: Default::default(),
            open_loans: Default::default(),
            asks: Default::default(),
        };
        let opened =
            VLog::open_shared_mode(dir.path(), SEGMENT, lent_by(&lender), false, None).await;
        assert_eq!(opened.is_ok(), cap != 0, "cap {cap}");
        // The store stays open: what the scan held is not the store's to keep.
        assert_eq!(
            lender.open_loans.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "cap {cap}: the loan was still held after the open ({})",
            if opened.is_ok() { "opened" } else { "refused" }
        );
        drop(opened);
    }
}

#[tokio::test]
async fn a_loan_grows_by_doubling_and_not_by_the_key() {
    let dir = TempDir::new().unwrap();
    {
        let v = VLog::open_with_max_segment(dir.path(), SEGMENT)
            .await
            .unwrap();
        for i in 0..4000 {
            v.set(&key(i), b"v", Durability::Relaxed).await.unwrap();
        }
        v.flush().await.unwrap();
    }
    let lender = Lender {
        cap: u64::MAX,
        asked_most: Default::default(),
        open_loans: Default::default(),
        asks: Default::default(),
    };
    let v = VLog::open_shared_mode(dir.path(), SEGMENT, lent_by(&lender), false, None)
        .await
        .unwrap();
    assert_eq!(v.recovery_cost().passes, 1);
    let asks = lender.asks.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        (2..=12).contains(&asks),
        "{asks} asks for a table of 4000 keys: it is asked for by doubling, a few times"
    );
}
