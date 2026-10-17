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
    let mut f = f;
    let first = std::future::poll_fn(|cx| Poll::Ready(f.as_mut().poll(cx).is_pending())).await;
    assert!(first, "fixture: the request did not wait, so nothing overlapped it");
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
    let counted: u64 = v.inner.read_segments.borrow().iter().map(|s| s.live.get()).sum();
    let held: u64 = keys.iter().filter_map(|k| v.record_size(k)).map(u64::from).sum();
    assert_eq!(counted, held, "the segments' live bytes against the records held");
}

enum Then {
    Overwrite,
    Delete,
}

/// A read that found `A` and waits on its read while the key is overwritten
/// or deleted must not leave `A` in the cache: a read begun after the write
/// completed would be answered with it.
async fn a_read_overtaken_by_a_write(bounded: bool, then: Then) {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path()).await;
    {
        let mut get = std::pin::pin!(async {
            if bounded {
                let _ = v.get_bounded(b"k", 1 << 20).await.unwrap();
            } else {
                let _ = v.get(b"k").await.unwrap();
            }
        });
        park(get.as_mut()).await;
        match then {
            Then::Overwrite => v.set(b"k", b"B", Durability::Kernel).await.unwrap(),
            Then::Delete => assert!(v.del(b"k", Durability::Kernel).await.unwrap()),
        }
        get.await;
    }
    let expected = match then {
        Then::Overwrite => Some(Bytes::from_static(b"B")),
        Then::Delete => None,
    };
    assert_eq!(v.get(b"k").await.unwrap(), expected, "a later read answered from a superseded copy");
    let bounded_now = match v.get_bounded(b"k", 1 << 20).await.unwrap() {
        BoundedGet::Found(b) => Some(b),
        _ => None,
    };
    assert_eq!(bounded_now, expected, "a later bounded read answered from a superseded copy");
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
    v.set(b"other", &[2u8; 1000], Durability::Kernel).await.unwrap();
    {
        let mut a = std::pin::pin!(v.set(b"k", &[3u8; 100], Durability::Kernel));
        let mut b = std::pin::pin!(v.set(b"k", &[4u8; 100], Durability::Kernel));
        park(a.as_mut()).await;
        park(b.as_mut()).await;
        a.await.unwrap();
        b.await.unwrap();
    }
    let live: u64 = [&b"k"[..], b"other"].iter().map(|k| u64::from(v.record_size(k).unwrap())).sum();
    assert_eq!(v.tenant_disk_bytes(0), live, "the counter against what the tenant holds");
    assert_live_bytes(&v, &[b"k", b"other"]);
}

/// A delete and an overwrite of one key issued together: the key's stripe
/// makes them serial, and whichever copy the delete finds current when it
/// lands is the one it releases.
#[tokio::test(flavor = "current_thread")]
async fn a_delete_overtaken_by_an_overwrite_releases_the_copy_it_removes() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    v.set(b"other", &[2u8; 1000], Durability::Kernel).await.unwrap();
    {
        let mut del = std::pin::pin!(v.del(b"k", Durability::Kernel));
        let mut set = std::pin::pin!(v.set(b"k", &[3u8; 100], Durability::Kernel));
        park(del.as_mut()).await;
        park(set.as_mut()).await;
        let (deleted, set) = tokio::join!(del, set);
        set.unwrap();
        assert!(deleted.unwrap());
    }
    let live: u64 = [&b"k"[..], b"other"].iter().filter_map(|k| v.record_size(k)).map(u64::from).sum();
    assert_eq!(v.tenant_disk_bytes(0), live, "the counter against what the tenant holds");
    assert_live_bytes(&v, &[b"k", b"other"]);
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
    let live: u64 = [&b"k"[..], b"j"].iter().filter_map(|k| v.record_size(k)).map(u64::from).sum();
    assert_eq!(v.tenant_disk_bytes(0), live, "the counter against what the tenant holds");
    assert_live_bytes(&v, &[b"k", b"j"]);
}

/// Two deletes of one key in flight at once remove one copy, released once.
#[tokio::test(flavor = "current_thread")]
async fn concurrent_deletes_of_one_key_release_it_once() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    v.set(b"k", &[1u8; 1000], Durability::Kernel).await.unwrap();
    v.set(b"other", &[2u8; 1000], Durability::Kernel).await.unwrap();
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
    assert_eq!(v.tenant_disk_bytes(0), live, "the counter against what the tenant holds");
    assert_live_bytes(&v, &[b"other"]);
}
