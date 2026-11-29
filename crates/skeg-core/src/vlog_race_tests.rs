// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Interleavings of requests on one store, driven by hand: a request is
//! polled until it waits on IO, another runs to completion meanwhile, then
//! the first resumes. What each test checks is the state LEFT for the
//! requests that begin after both - not what the overlapping one returned.

use std::future::Future;
use std::pin::Pin;
use std::task::Poll;

use super::*;

/// Poll `f` once; it must be waiting - on the read or the commit - for the
/// interleaving the test describes to be the one it runs.
async fn park<F: Future>(f: Pin<&mut F>) {
    assert!(
        parked(f).await,
        "fixture: the request did not wait, so nothing overlapped it"
    );
}

/// Poll `f` once: whether it is waiting.
async fn parked<F: Future>(f: Pin<&mut F>) -> bool {
    let mut f = f;
    std::future::poll_fn(|cx| Poll::Ready(f.as_mut().poll(cx).is_pending())).await
}

/// A store holding `k = A` on disk and nothing of it in the cache.
async fn cold(dir: &Path) -> VLog {
    {
        let v = VLog::open(dir).await.unwrap();
        v.set(b"k", b"A", Durability::Kernel).await.unwrap();
    }
    VLog::open(dir).await.unwrap()
}

/// The live bytes every segment counts, against the records the index
/// holds: the same copies, released once each.
fn assert_live_bytes(v: &VLog, keys: &[&[u8]]) {
    let counted: u64 = v
        .inner
        .read_segments
        .borrow()
        .iter()
        .map(|s| s.live.get())
        .sum();
    let held: u64 = keys
        .iter()
        .filter_map(|k| v.record_size(k))
        .map(u64::from)
        .sum();
    assert_eq!(
        counted, held,
        "the segments' live bytes against the records held"
    );
}

enum Then {
    Overwrite,
    Delete,
}

/// A read that found `A` and waits on its read while the key is overwritten
/// or deleted must not leave `A` in the cache: a read begun after the write
/// completed would be answered with it.
///
/// The read waits on a blocking-pool task, which can finish before the first
/// poll when the file is in the page cache. Such an attempt overlaps nothing,
/// so the store is made cold again and the read retried, up to `ATTEMPTS`.
async fn a_read_overtaken_by_a_write(bounded: bool, then: Then) {
    const ATTEMPTS: usize = 20;
    let mut overlapped = None;
    for _ in 0..ATTEMPTS {
        let dir = tempfile::TempDir::new().unwrap();
        let v = cold(dir.path()).await;
        let waited = {
            let mut get = std::pin::pin!(async {
                if bounded {
                    let _ = v.get_bounded(b"k", 1 << 20).await.unwrap();
                } else {
                    let _ = v.get(b"k").await.unwrap();
                }
            });
            // A read that finished on its first poll is complete: it is not
            // polled again.
            let waited = parked(get.as_mut()).await;
            if waited {
                match then {
                    Then::Overwrite => v.set(b"k", b"B", Durability::Kernel).await.unwrap(),
                    Then::Delete => assert!(v.del(b"k", Durability::Kernel).await.unwrap()),
                }
                get.await;
            }
            waited
        };
        if waited {
            overlapped = Some((dir, v));
            break;
        }
    }
    let Some((_dir, v)) = overlapped else {
        panic!("fixture: the read never waited in {ATTEMPTS} attempts, so nothing overlapped it");
    };
    let expected = match then {
        Then::Overwrite => Some(Bytes::from_static(b"B")),
        Then::Delete => None,
    };
    assert_eq!(
        v.get(b"k").await.unwrap(),
        expected,
        "a later read answered from a superseded copy"
    );
    let bounded_now = match v.get_bounded(b"k", 1 << 20).await.unwrap() {
        BoundedGet::Found(b) => Some(b),
        _ => None,
    };
    assert_eq!(
        bounded_now, expected,
        "a later bounded read answered from a superseded copy"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_read_overtaken_by_an_overwrite_leaves_no_stale_copy() {
    a_read_overtaken_by_a_write(false, Then::Overwrite).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_read_overtaken_by_a_delete_leaves_no_stale_copy() {
    a_read_overtaken_by_a_write(false, Then::Delete).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_bounded_read_overtaken_by_an_overwrite_leaves_no_stale_copy() {
    a_read_overtaken_by_a_write(true, Then::Overwrite).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_bounded_read_overtaken_by_a_delete_leaves_no_stale_copy() {
    a_read_overtaken_by_a_write(true, Then::Delete).await;
}

/// Two overwrites of one key in flight at once each replace ONE copy: the
/// tenant's counter ends equal to what it holds - the sum of its live
/// records - not below it by a copy subtracted twice.
#[tokio::test(flavor = "current_thread")]
async fn concurrent_overwrites_of_one_key_are_charged_once() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    v.set(b"other", &[2u8; 1000], Durability::Kernel)
        .await
        .unwrap();
    {
        let mut a = std::pin::pin!(v.set(b"k", &[3u8; 100], Durability::Kernel));
        let mut b = std::pin::pin!(v.set(b"k", &[4u8; 100], Durability::Kernel));
        park(a.as_mut()).await;
        park(b.as_mut()).await;
        a.await.unwrap();
        b.await.unwrap();
    }
    let live: u64 = [&b"k"[..], b"other"]
        .iter()
        .map(|k| u64::from(v.record_size(k).unwrap()))
        .sum();
    assert_eq!(
        v.tenant_disk_bytes(0),
        live,
        "the counter against what the tenant holds"
    );
    assert_live_bytes(&v, &[b"k", b"other"]);
    drained_and_reopened(dir.path(), v, &[b"k", b"other"]).await;
}

/// A delete and an overwrite of one key issued together: the key's stripe
/// makes them serial, and whichever copy the delete finds current when it
/// lands is the one it releases.
#[tokio::test(flavor = "current_thread")]
async fn a_delete_overtaken_by_an_overwrite_releases_the_copy_it_removes() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    v.set(b"other", &[2u8; 1000], Durability::Kernel)
        .await
        .unwrap();
    {
        let mut del = std::pin::pin!(v.del(b"k", Durability::Kernel));
        let mut set = std::pin::pin!(v.set(b"k", &[3u8; 100], Durability::Kernel));
        park(del.as_mut()).await;
        park(set.as_mut()).await;
        let (deleted, set) = tokio::join!(del, set);
        set.unwrap();
        assert!(deleted.unwrap());
    }
    let live: u64 = [&b"k"[..], b"other"]
        .iter()
        .filter_map(|k| v.record_size(k))
        .map(u64::from)
        .sum();
    assert_eq!(
        v.tenant_disk_bytes(0),
        live,
        "the counter against what the tenant holds"
    );
    assert_live_bytes(&v, &[b"k", b"other"]);
    drained_and_reopened(dir.path(), v, &[b"k", b"other"]).await;
}

/// A batch overtaken by an overwrite of one of its keys settles like a
/// single write: the copy it replaced is the one current when it landed.
#[tokio::test(flavor = "current_thread")]
async fn a_batch_overtaken_by_an_overwrite_is_charged_once() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    {
        let small = [4u8; 100];
        let pairs: [(&[u8], &[u8]); 2] = [(b"k", &small), (b"j", &small)];
        let mut batch = std::pin::pin!(v.set_many(&pairs, Durability::Kernel));
        let mut set = std::pin::pin!(v.set(b"k", &[3u8; 100], Durability::Kernel));
        park(batch.as_mut()).await;
        park(set.as_mut()).await;
        batch.await.unwrap();
        set.await.unwrap();
    }
    let live: u64 = [&b"k"[..], b"j"]
        .iter()
        .filter_map(|k| v.record_size(k))
        .map(u64::from)
        .sum();
    assert_eq!(
        v.tenant_disk_bytes(0),
        live,
        "the counter against what the tenant holds"
    );
    assert_live_bytes(&v, &[b"k", b"j"]);
    drained_and_reopened(dir.path(), v, &[b"k", b"j"]).await;
}

/// Two deletes of one key in flight at once remove one copy, released once.
#[tokio::test(flavor = "current_thread")]
async fn concurrent_deletes_of_one_key_release_it_once() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    v.set(b"other", &[2u8; 1000], Durability::Kernel)
        .await
        .unwrap();
    {
        let mut a = std::pin::pin!(v.del(b"k", Durability::Kernel));
        let mut b = std::pin::pin!(v.del(b"k", Durability::Kernel));
        park(a.as_mut()).await;
        park(b.as_mut()).await;
        a.await.unwrap();
        b.await.unwrap();
    }
    assert_eq!(v.record_size(b"k"), None);
    let live = u64::from(v.record_size(b"other").unwrap());
    assert_eq!(
        v.tenant_disk_bytes(0),
        live,
        "the counter against what the tenant holds"
    );
    assert_live_bytes(&v, &[b"other"]);
    drained_and_reopened(dir.path(), v, &[b"k", b"other"]).await;
}

/// The tenant's counter, once no request is in flight, against the records
/// the index holds for `keys` - its only keys.
fn counter_is_live(v: &VLog, keys: &[&[u8]], when: &str) -> u64 {
    let live: u64 = keys
        .iter()
        .filter_map(|k| v.record_size(k))
        .map(u64::from)
        .sum();
    assert_eq!(
        v.tenant_disk_bytes(0),
        live,
        "{when}: the counter is not what the tenant holds"
    );
    live
}

/// Under a limit of the live records plus the room for one write to a new
/// `probe` key, that write is admitted and one a record larger refused: the
/// counter is neither under what the tenant holds nor over it.
async fn admits_exactly_the_room(v: &VLog, live: u64, probe: &[u8], when: &str) {
    const V: usize = 300;
    let limit = live + padded_record_size(probe.len(), V) as u64;
    let past = v
        .set_scoped(probe, &[9u8; V + 128], Durability::Kernel, 0, Some(limit))
        .await;
    assert!(
        matches!(past, Err(Error::DiskQuota)),
        "{when}: a write past the room was admitted: {past:?}"
    );
    let within = v
        .set_scoped(probe, &[9u8; V], Durability::Kernel, 0, Some(limit))
        .await;
    assert!(
        within.is_ok(),
        "{when}: a write within the room was refused: {within:?}"
    );
}

/// Reopened from `dir`: the counter rebuilt from the records is what the
/// tenant holds, and admits exactly the room they leave.
async fn reopened(dir: &Path, keys: &[&[u8]]) {
    let v = VLog::open(dir).await.unwrap();
    let live = counter_is_live(&v, keys, "reopened");
    admits_exactly_the_room(&v, live, b"probe-reopened", "reopened").await;
}

/// Once every request has ended - completed, failed or dropped - and again
/// after a reopen, the counter is what the tenant holds and a later write is
/// admitted exactly into the room left.
async fn drained_and_reopened(dir: &Path, v: VLog, keys: &[&[u8]]) {
    // A barrier of the shared committer answers for its whole batch: a test
    // failing its own writes there must not run beside this one.
    let _model = crate::failpoint::DURABILITY_MODEL_LOCK.read().await;
    v.flush().await.expect("the queued writes reach the disk");
    let live = counter_is_live(&v, keys, "drained");
    assert_live_bytes(&v, keys);
    admits_exactly_the_room(&v, live, b"probe-drained", "drained").await;
    drop(v);
    let mut keys = keys.to_vec();
    keys.push(b"probe-drained");
    reopened(dir, &keys).await;
}

/// A store holding `k` and `other`, 1000 bytes each.
async fn two_keys(dir: &Path) -> VLog {
    let v = VLog::open(dir).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    v.set(b"other", &[2u8; 1000], Durability::Kernel)
        .await
        .unwrap();
    v
}

/// An overwrite dropped while its write is queued: it published nothing,
/// so it holds nothing of the counter. Its record may still land, and be
/// the key's copy after a reopen.
#[tokio::test(flavor = "current_thread")]
async fn a_cancelled_overwrite_leaves_nothing_on_the_counter() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = two_keys(dir.path()).await;
    {
        let mut set = std::pin::pin!(v.set(b"k", &[3u8; 100], Durability::Kernel));
        park(set.as_mut()).await;
    }
    drained_and_reopened(dir.path(), v, &[b"k", b"other"]).await;
}

/// A batch dropped while its write is queued, the same.
#[tokio::test(flavor = "current_thread")]
async fn a_cancelled_batch_leaves_nothing_on_the_counter() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = two_keys(dir.path()).await;
    {
        let small = [4u8; 100];
        let pairs: [(&[u8], &[u8]); 2] = [(b"k", &small), (b"j", &small)];
        let mut batch = std::pin::pin!(v.set_many(&pairs, Durability::Kernel));
        park(batch.as_mut()).await;
    }
    drained_and_reopened(dir.path(), v, &[b"k", b"j", b"other"]).await;
}

/// A delete dropped while its tombstone is queued removed nothing it
/// published; after a reopen the tombstone may have removed the key.
#[tokio::test(flavor = "current_thread")]
async fn a_cancelled_delete_leaves_the_counter_on_what_is_held() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = two_keys(dir.path()).await;
    {
        let mut del = std::pin::pin!(v.del(b"k", Durability::Kernel));
        park(del.as_mut()).await;
    }
    drained_and_reopened(dir.path(), v, &[b"k", b"other"]).await;
}

/// An overwrite, or a batch, whose write fails returns what it reserved, on
/// the commit path of `model`. The log may refuse writes after the failure:
/// the room is probed after a reopen.
async fn a_failed_write_on(
    model: skeg_platform::durability::DurabilityModel,
    point: crate::failpoint::CommitFailpoint,
    batch: bool,
) {
    use skeg_platform::durability;
    struct ResetModel;
    impl Drop for ResetModel {
        fn drop(&mut self) {
            durability::reset_durability_model_cache_for_tests();
        }
    }
    let _model = crate::failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = crate::failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    durability::set_durability_model_for_tests(model);
    let _reset = ResetModel;
    let dir = tempfile::TempDir::new().unwrap();
    let v = two_keys(dir.path()).await;
    let at = v.active_file_key();
    crate::failpoint::arm_at(point, at);
    let small = [3u8; 100];
    let failed = if batch {
        let pairs: [(&[u8], &[u8]); 2] = [(b"k", &small), (b"j", &small)];
        v.set_many(&pairs, Durability::Kernel).await
    } else {
        v.set(b"k", &small, Durability::Kernel).await
    };
    let fired = crate::failpoint::fired_at(point, at);
    crate::failpoint::disarm_at(point, at);
    assert!(
        fired,
        "fixture: {point:?} did not fire on the active file under {model:?}"
    );
    assert!(
        failed.is_err(),
        "fixture: the write did not fail under {model:?}: {failed:?}"
    );
    counter_is_live(&v, &[b"k", b"other"], "failed");
    drop(v);
    reopened(dir.path(), &[b"k", b"other"]).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_per_file_overwrite_leaves_nothing_on_the_counter() {
    use skeg_platform::durability::DurabilityModel;
    a_failed_write_on(
        DurabilityModel::PerFile,
        crate::failpoint::CommitFailpoint::PerFileBatchWrite,
        false,
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_shared_overwrite_leaves_nothing_on_the_counter() {
    use skeg_platform::durability::DurabilityModel;
    a_failed_write_on(
        DurabilityModel::DeviceGlobal,
        crate::failpoint::CommitFailpoint::SharedBatchWrite,
        false,
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_per_file_batch_leaves_nothing_on_the_counter() {
    use skeg_platform::durability::DurabilityModel;
    a_failed_write_on(
        DurabilityModel::PerFile,
        crate::failpoint::CommitFailpoint::PerFileBatchWrite,
        true,
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_shared_batch_leaves_nothing_on_the_counter() {
    use skeg_platform::durability::DurabilityModel;
    a_failed_write_on(
        DurabilityModel::DeviceGlobal,
        crate::failpoint::CommitFailpoint::SharedBatchWrite,
        true,
    )
    .await;
}
