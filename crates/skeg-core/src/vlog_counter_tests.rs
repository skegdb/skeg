// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A counter update of one key against every other writer of it, driven by
//! hand: one request is polled until it waits on IO, the other is issued,
//! then both run to the end. Each story's replies and final value must be one
//! of its serial orders - never an update lost between a read and its write.

use std::future::Future;
use std::pin::{Pin, pin};
use std::task::Poll;

use super::*;
use crate::counter::Refused;

/// Poll `f` once; it must be waiting, for the interleaving the test describes
/// to be the one it runs.
async fn park<F: Future>(f: Pin<&mut F>) {
    let mut f = f;
    let first = std::future::poll_fn(|cx| Poll::Ready(f.as_mut().poll(cx).is_pending())).await;
    assert!(
        first,
        "fixture: the request did not wait, so nothing overlapped it"
    );
}

/// The times a writer of `v` found its key's stripe held.
fn waits(v: &VLog) -> u64 {
    v.inner.stripe_waits.get()
}

/// Drive `f` alone - the parked request not polled - until it ends or waits
/// on its key's stripe: `Some` with its output if it ended.
async fn alone<F: Future>(v: &VLog, f: Pin<&mut F>) -> Option<F::Output> {
    let mut f = f;
    let before = waits(v);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if let Poll::Ready(out) = std::future::poll_fn(|cx| Poll::Ready(f.as_mut().poll(cx))).await
        {
            return Some(out);
        }
        if waits(v) > before {
            return None;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "fixture: the request neither ended nor waited on its key"
        );
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
}

/// `first` parked on its IO, then `second` alone until it ends or waits on
/// the key, then whatever is left of both.
async fn overlap<A: Future, B: Future>(
    v: &VLog,
    mut first: Pin<&mut A>,
    mut second: Pin<&mut B>,
) -> (A::Output, B::Output) {
    park(first.as_mut()).await;
    if let Some(b) = alone(v, second.as_mut()).await {
        (first.await, b)
    } else {
        tokio::join!(first, second)
    }
}

/// A store holding `pairs` on disk and none of them in the cache, so a read
/// of one waits on IO.
async fn cold(dir: &Path, pairs: &[(&[u8], &[u8])]) -> VLog {
    {
        let v = VLog::open(dir).await.unwrap();
        for (k, val) in pairs {
            v.set(k, val, Durability::Kernel).await.unwrap();
        }
    }
    VLog::open(dir).await.unwrap()
}

async fn value(v: &VLog, key: &[u8]) -> Option<String> {
    v.get(key)
        .await
        .unwrap()
        .map(|b| String::from_utf8(b.to_vec()).unwrap())
}

fn counted(r: Result<std::result::Result<i64, Refused>>) -> i64 {
    r.expect("no storage error")
        .expect("the update is a counter's")
}

#[tokio::test]
async fn two_updates_of_one_counter_both_count() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"0")]).await;
    let (a, b) = overlap(
        &v,
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
    )
    .await;
    let mut got = [counted(a), counted(b)];
    got.sort_unstable();
    assert_eq!(got, [1, 2]);
    assert_eq!(value(&v, b"c").await.as_deref(), Some("2"));
}

#[tokio::test]
async fn an_update_and_a_set_are_serial() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"0")]).await;
    let (incr, set) = overlap(
        &v,
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
        pin!(v.set(b"c", b"10", Durability::Kernel)),
    )
    .await;
    set.unwrap();
    let story = (counted(incr), value(&v, b"c").await);
    assert!(
        matches!(&story, (1, Some(s)) if s == "10") || matches!(&story, (11, Some(s)) if s == "11"),
        "not a serial order of INCR and SET 10 on c=0: {story:?}"
    );
}

#[tokio::test]
async fn a_set_waiting_on_its_commit_then_an_update_are_serial() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"0")]).await;
    let (set, incr) = overlap(
        &v,
        pin!(v.set(b"c", b"10", Durability::Kernel)),
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
    )
    .await;
    set.unwrap();
    let story = (counted(incr), value(&v, b"c").await);
    assert!(
        matches!(&story, (1, Some(s)) if s == "10") || matches!(&story, (11, Some(s)) if s == "11"),
        "not a serial order of SET 10 and INCR on c=0: {story:?}"
    );
}

#[tokio::test]
async fn an_update_and_a_delete_are_serial() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"5")]).await;
    let (incr, del) = overlap(
        &v,
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
        pin!(v.del(b"c", Durability::Kernel)),
    )
    .await;
    assert!(del.unwrap(), "c existed in either order");
    let story = (counted(incr), value(&v, b"c").await);
    assert!(
        matches!(&story, (6, None)) || matches!(&story, (1, Some(s)) if s == "1"),
        "not a serial order of INCR and DEL on c=5: {story:?}"
    );
}

#[tokio::test]
async fn an_update_and_an_append_are_serial() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"1")]).await;
    let (incr, append) = overlap(
        &v,
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
        pin!(v.append(b"c", b"0", Durability::Kernel)),
    )
    .await;
    let story = (counted(incr), append.unwrap(), value(&v, b"c").await);
    assert!(
        matches!(&story, (2, 2, Some(s)) if s == "20")
            || matches!(&story, (11, 2, Some(s)) if s == "11"),
        "not a serial order of INCR and APPEND 0 on c=1: {story:?}"
    );
}

#[tokio::test]
async fn an_append_and_a_set_are_serial() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"1")]).await;
    let (append, set) = overlap(
        &v,
        pin!(v.append(b"c", b"0", Durability::Kernel)),
        pin!(v.set(b"c", b"x", Durability::Kernel)),
    )
    .await;
    set.unwrap();
    let story = (append.unwrap(), value(&v, b"c").await);
    assert!(
        matches!(&story, (2, Some(s)) if s == "x") || matches!(&story, (2, Some(s)) if s == "x0"),
        "not a serial order of APPEND 0 and SET x on c=1: {story:?}"
    );
}

#[tokio::test]
async fn an_update_and_a_batch_member_are_serial() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"0"), (b"o", b"before")]).await;
    let pairs: [(&[u8], &[u8]); 2] = [(b"c", b"10"), (b"o", b"after")];
    let (incr, batch) = overlap(
        &v,
        pin!(v.incr_by(b"c", 1, Durability::Kernel)),
        pin!(v.set_many(&pairs, Durability::Kernel)),
    )
    .await;
    batch.unwrap();
    let story = (counted(incr), value(&v, b"c").await);
    assert!(
        matches!(&story, (1, Some(s)) if s == "10") || matches!(&story, (11, Some(s)) if s == "11"),
        "not a serial order of INCR and MSET c=10 on c=0: {story:?}"
    );
    assert_eq!(
        value(&v, b"o").await.as_deref(),
        Some("after"),
        "the batch's other member"
    );
}

/// Two keys whose authority is one stripe, in one batch, and two batches
/// naming the same stripes in opposite orders: every batch ends.
#[tokio::test]
async fn batches_of_colliding_and_crossed_keys_end() {
    let keys: Vec<Vec<u8>> = (0..10_000u32)
        .map(|i| format!("k{i}").into_bytes())
        .collect();
    let (a, b) = keys
        .iter()
        .enumerate()
        .find_map(|(i, a)| {
            keys[i + 1..]
                .iter()
                .find(|b| key_stripe(a) == key_stripe(b))
                .map(|b| (a, b))
        })
        .expect("two keys on one stripe among ten thousand");
    let c = keys
        .iter()
        .find(|k| key_stripe(k) != key_stripe(a))
        .unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    let colliding: [(&[u8], &[u8]); 2] = [(a, b"1"), (b, b"2")];
    let forward: [(&[u8], &[u8]); 2] = [(a, b"3"), (c, b"4")];
    let backward: [(&[u8], &[u8]); 2] = [(c, b"5"), (a, b"6")];
    let ended = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        v.set_many(&colliding, Durability::Kernel).await.unwrap();
        let mut first = pin!(v.set_many(&forward, Durability::Kernel));
        park(first.as_mut()).await;
        let (x, y) = tokio::join!(first, v.set_many(&backward, Durability::Kernel));
        x.unwrap();
        y.unwrap();
    })
    .await;
    assert!(
        ended.is_ok(),
        "a batch never ended: its authority waits on itself or on a crossed batch"
    );
    assert_eq!(value(&v, b).await.as_deref(), Some("2"));
}

#[test]
fn a_batch_takes_each_stripe_once_in_ascending_order() {
    let keys: Vec<Vec<u8>> = (0..500u32)
        .map(|i| format!("key-{i}").into_bytes())
        .collect();
    let refs: Vec<&[u8]> = keys
        .iter()
        .rev()
        .map(Vec::as_slice)
        .chain(keys.iter().map(Vec::as_slice))
        .collect();
    let stripes = batch_stripes(refs.iter().copied());
    assert!(
        stripes.windows(2).all(|w| w[0] < w[1]),
        "ascending, each once: {stripes:?}"
    );
    let mut named: Vec<usize> = refs.iter().map(|k| key_stripe(k)).collect();
    named.sort_unstable();
    named.dedup();
    assert_eq!(stripes, named, "every stripe the batch names, no other");
}

#[tokio::test]
async fn a_refused_update_leaves_the_counter_as_it_was() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    let max = i64::MAX.to_string();
    let below = (i64::MAX - 1).to_string();
    let min = i64::MIN.to_string();
    v.set(b"top", below.as_bytes(), Durability::Kernel)
        .await
        .unwrap();
    v.set(b"bottom", min.as_bytes(), Durability::Kernel)
        .await
        .unwrap();
    v.set(b"word", b"abc", Durability::Kernel).await.unwrap();
    v.set(b"spaced", b" 1", Durability::Kernel).await.unwrap();

    assert_eq!(
        counted(v.incr_by(b"top", 1, Durability::Kernel).await),
        i64::MAX
    );
    for (key, delta, why, was) in [
        (b"top".as_slice(), 1, Refused::Overflow, Some(max.as_str())),
        (b"bottom", -1, Refused::Overflow, Some(min.as_str())),
        (b"word", 1, Refused::NotInteger, Some("abc")),
        (b"spaced", 1, Refused::NotInteger, Some(" 1")),
    ] {
        let before = v.write_seq();
        let got = v.incr_by(key, delta, Durability::Kernel).await.unwrap();
        assert_eq!(got, Err(why), "{key:?}");
        assert_eq!(value(&v, key).await.as_deref(), was, "{key:?} unchanged");
        assert_eq!(
            v.write_seq(),
            before,
            "{key:?}: a refused update wrote nothing"
        );
    }
    assert_eq!(
        counted(v.incr_by(b"absent", -3, Durability::Kernel).await),
        -3,
        "an absent counter is 0"
    );
}

/// A key whose record of a one-byte value fills its 128-byte padding
/// exactly, so a two-byte value takes a second unit.
fn boundary_key(tenant: u128) -> Vec<u8> {
    let key = crate::keyspace::stored(
        tenant,
        &[b'q'; 128 - crate::record::HEADER_SIZE - 1 - crate::keyspace::OWNER_LEN],
    );
    assert_eq!(padded_record_size(key.len(), 1), 128);
    assert_eq!(padded_record_size(key.len(), 2), 256);
    key
}

#[tokio::test]
async fn an_update_is_held_to_the_tenant_s_disk_limit() {
    const T: u128 = 0xC05;
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    let key = boundary_key(T);
    v.tenant(T)
        .set(&key, b"9", Durability::Kernel)
        .await
        .unwrap();
    let used = v.tenant_disk_bytes(T);
    for limit in [used, used + 127] {
        let got = v
            .tenant(T)
            .with_disk_limit(Some(limit))
            .incr_by(&key, 1, Durability::Kernel)
            .await;
        assert!(
            matches!(got, Err(Error::DiskQuota)),
            "9 -> 10 at limit {limit} (used {used}): {got:?}"
        );
        assert_eq!(value(&v, &key).await.as_deref(), Some("9"));
        assert_eq!(
            v.tenant_disk_bytes(T),
            used,
            "a refused update charged nothing"
        );
    }
    let got = v
        .tenant(T)
        .with_disk_limit(Some(used + 128))
        .incr_by(&key, 1, Durability::Kernel)
        .await;
    assert_eq!(counted(got), 10);

    let neg = boundary_key(T + 1);
    v.tenant(T + 1)
        .set(&neg, b"0", Durability::Kernel)
        .await
        .unwrap();
    let used = v.tenant_disk_bytes(T + 1);
    let got = v
        .tenant(T + 1)
        .with_disk_limit(Some(used))
        .incr_by(&neg, -1, Durability::Kernel)
        .await;
    assert!(
        matches!(got, Err(Error::DiskQuota)),
        "0 -> -1 at its limit: {got:?}"
    );
    assert_eq!(value(&v, &neg).await.as_deref(), Some("0"));
}

/// Two counters of one tenant, room for one of them to grow: the tenant's
/// ledger, not the keys' authority, decides, and only one grows.
#[tokio::test]
async fn updates_of_two_keys_share_their_tenant_s_room() {
    const T: u128 = 0xC06;
    let dir = tempfile::TempDir::new().unwrap();
    let mut a = boundary_key(T);
    let mut b = a.clone();
    *a.last_mut().unwrap() = b'a';
    *b.last_mut().unwrap() = b'b';
    let v = cold(dir.path(), &[(&a, b"9"), (&b, b"9")]).await;
    let used = v.tenant_disk_bytes(T);
    let view = v.tenant(T).with_disk_limit(Some(used + 128));
    let (x, y) = overlap(
        &v,
        pin!(view.incr_by(&a, 1, Durability::Kernel)),
        pin!(view.incr_by(&b, 1, Durability::Kernel)),
    )
    .await;
    let grown = [&x, &y].iter().filter(|r| matches!(r, Ok(Ok(10)))).count();
    let refused = [&x, &y]
        .iter()
        .filter(|r| matches!(r, Err(Error::DiskQuota)))
        .count();
    assert_eq!((grown, refused), (1, 1), "{x:?} {y:?}");
    assert!(v.tenant_disk_bytes(T) <= used + 128);
}

/// A compaction that relocates the counter's record while an update of it
/// waits on its read: the update's value is the one left, not the relocated
/// copy of the old one.
#[tokio::test]
async fn a_compaction_during_an_update_keeps_the_update() {
    let dir = tempfile::TempDir::new().unwrap();
    {
        let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        v.set(b"c", b"1", Durability::Kernel).await.unwrap();
        for i in 0..64u32 {
            v.set(
                format!("dead{i}").as_bytes(),
                &[0u8; 64],
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.del(format!("dead{i}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
    }
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    let seg = v
        .inner
        .index
        .borrow()
        .get(b"c")
        .copied()
        .unwrap()
        .segment_id;
    {
        let (incr, moved) = overlap(
            &v,
            pin!(v.incr_by(b"c", 1, Durability::Kernel)),
            pin!(v.compact_segment(seg)),
        )
        .await;
        assert!(
            moved.unwrap() >= 1,
            "the compaction relocated the counter's record"
        );
        assert_eq!(counted(incr), 2);
    }
    assert_eq!(value(&v, b"c").await.as_deref(), Some("2"));
    drop(v);
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    assert_eq!(value(&v, b"c").await.as_deref(), Some("2"), "after reopen");
}

/// A shard set routes by the same hash modulo its shard count: the keys one
/// shard of four holds still reach every stripe.
#[test]
fn one_shard_s_keys_reach_every_stripe() {
    let mut hit = [false; KEY_STRIPES];
    for i in 0..100_000u32 {
        let key = format!("k{i}");
        if xxhash_rust::xxh3::xxh3_64(key.as_bytes()) % 4 == 0 {
            hit[key_stripe(key.as_bytes())] = true;
        }
    }
    assert!(
        hit.iter().all(|h| *h),
        "stripes never reached: {:?}",
        hit.iter()
            .enumerate()
            .filter(|(_, h)| !**h)
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    );
}

/// Blind writes of one key share its stripe: a SET waiting on its commit
/// does not hold another SET of the key out of the same commit.
#[tokio::test]
async fn blind_writes_of_one_key_do_not_wait_on_each_other() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"0")]).await;
    let pairs: [(&[u8], &[u8]); 1] = [(b"c", b"3")];
    let mut first = pin!(v.set(b"c", b"1", Durability::Kernel));
    park(first.as_mut()).await;
    let before = waits(&v);
    let mut second = pin!(v.set(b"c", b"2", Durability::Kernel));
    let mut batch = pin!(v.set_many(&pairs, Durability::Kernel));
    park(second.as_mut()).await;
    park(batch.as_mut()).await;
    assert_eq!(
        waits(&v),
        before,
        "a blind write waited on another's stripe"
    );
    let (a, b, c) = tokio::join!(first, second, batch);
    a.unwrap();
    b.unwrap();
    c.unwrap();
    assert!(matches!(
        value(&v, b"c").await.as_deref(),
        Some("1" | "2" | "3")
    ));
}

/// DEL reads the key before it writes: of two deletes of one key, one finds
/// it and the other does not.
#[tokio::test]
async fn two_deletes_of_one_key_answer_once() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = cold(dir.path(), &[(b"c", b"5")]).await;
    let (a, b) = overlap(
        &v,
        pin!(v.del(b"c", Durability::Kernel)),
        pin!(v.del(b"c", Durability::Kernel)),
    )
    .await;
    let mut found = [a.unwrap(), b.unwrap()];
    found.sort_unstable();
    assert_eq!(found, [false, true], "both deletes found the key");
    assert_eq!(value(&v, b"c").await, None);
}

/// An update whose write fails after its reservation: an error, the credit
/// given back, the counter as it was (on reopen too), and the key's next
/// writers run - the stripe went with the failed update.
#[tokio::test]
async fn an_update_whose_write_fails_after_its_reservation_leaves_nothing_held() {
    use crate::failpoint::{self, CommitFailpoint};
    use skeg_platform::durability::{self, DurabilityModel};
    let _model = failpoint::DURABILITY_MODEL_LOCK.write().await;
    let _counter = failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
    struct ResetModel;
    impl Drop for ResetModel {
        fn drop(&mut self) {
            durability::reset_durability_model_cache_for_tests();
        }
    }
    durability::set_durability_model_for_tests(DurabilityModel::PerFile);
    let _reset = ResetModel;
    const T: u128 = 0xC07;
    let key = crate::keyspace::stored(T, b"c");
    let dir = tempfile::TempDir::new().unwrap();
    {
        let v = VLog::open(dir.path()).await.unwrap();
        v.tenant(T)
            .set(&key, b"5", Durability::Power)
            .await
            .unwrap();
        let used = v.tenant_disk_bytes(T);
        let file = v.inner.read_segments.borrow()[0].file.clone();
        let fp = failpoint::file_key(&file);
        failpoint::arm_at(CommitFailpoint::PerFileBatchWrite, fp);
        let failed = v
            .tenant(T)
            .with_disk_limit(Some(1 << 20))
            .incr_by(&key, 1, Durability::Power)
            .await;
        assert!(
            failpoint::fired_at(CommitFailpoint::PerFileBatchWrite, fp),
            "the write must actually fail"
        );
        failpoint::disarm_at(CommitFailpoint::PerFileBatchWrite, fp);
        assert!(failed.is_err(), "a failed write answered {failed:?}");
        assert_eq!(
            v.tenant_disk_bytes(T),
            used,
            "the reservation was given back"
        );
        assert_eq!(value(&v, &key).await.as_deref(), Some("5"));
        let next = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            let incr = v.tenant(T).incr_by(&key, 1, Durability::Power).await;
            v.tenant(T)
                .set(b"other", b"x", Durability::Power)
                .await
                .unwrap();
            incr
        })
        .await
        .expect("the key's next writer waited on the failed update's stripe");
        assert_eq!(counted(next), 6);
        assert_eq!(
            v.tenant_disk_bytes(T),
            used,
            "one record of the counter, charged once"
        );
    }
    let v = VLog::open(dir.path()).await.unwrap();
    assert_eq!(value(&v, &key).await.as_deref(), Some("6"), "after reopen");
}
