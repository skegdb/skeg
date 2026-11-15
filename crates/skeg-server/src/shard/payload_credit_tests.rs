// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A search's payloads on the governor's credit: a read is charged before
//! its buffer exists, the answer holds the credit of every blob it carries,
//! and a search the credit cannot cover is refused whole.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::failpoint::{
    SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
};

const Q: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// What a read's credit may hold past its payload: the read buffer is the
/// whole record, its framing and key included, and the credit is for the
/// buffer.
const FRAMING: u64 = 256;

/// The gates and the read slots are process-wide: one case at a time.
static ONE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug)]
struct Room(AtomicU64);

impl crate::memory::MemorySource for Room {
    fn headroom(&self) -> crate::memory::Headroom {
        crate::memory::Headroom::Known(self.0.load(Ordering::Relaxed))
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    shards: ShardSet,
    governor: Arc<crate::memory::MemoryGovernor>,
    room: Arc<Room>,
}

impl Fixture {
    /// What the governor holds once a search without payloads has run: the
    /// index's own reservations, nothing of any answer.
    async fn baseline(&self, name: &str) -> u64 {
        self.shards
            .vsearch(name, Q.to_vec(), 4, 0, 0, false, None)
            .await
            .unwrap();
        self.governor.reserved_bytes()
    }

    /// Room for `bytes` more than the governor holds now.
    fn room_for(&self, bytes: u64) {
        self.room
            .0
            .store(self.governor.reserved_bytes() + bytes, Ordering::Relaxed);
    }
}

fn open(dir: &Path, n: usize, governor: &Arc<crate::memory::MemoryGovernor>) -> ShardSet {
    ShardSet::open_full_with_memory(
        dir,
        n,
        false,
        QuantKind::Int8,
        0,
        false,
        false,
        Arc::clone(governor),
    )
    .unwrap()
}

/// `rows` (id, vector, payload size) written to `name` over `n` shards, then
/// the store reopened: nothing of them in any cache.
async fn fixture(n: usize, name: &str, rows: &[(u64, [f32; 4], usize)]) -> Fixture {
    let dir = tempfile::TempDir::new().unwrap();
    let room = Arc::new(Room(AtomicU64::new(1 << 40)));
    let governor =
        Arc::new(crate::memory::MemoryGovernor::new(room.clone(), None, Some(0)).unwrap());
    {
        let s = open(dir.path(), n, &governor);
        s.vindex_create(name, 4, 1, 1).await.unwrap();
        for (id, v, size) in rows {
            s.vset(
                name,
                *id,
                v.to_vec(),
                0,
                None,
                Some(Bytes::from(vec![*id as u8; *size])),
            )
            .await
            .unwrap();
        }
        s.shutdown().await.unwrap();
    }
    let shards = open(dir.path(), n, &governor);
    Fixture {
        _dir: dir,
        shards,
        governor,
        room,
    }
}

async fn reached(key: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !fired_search_gate_at(SearchFailpoint::PayloadReadHolds, key) {
        assert!(
            std::time::Instant::now() < deadline,
            "the read of {key} never reached its gate"
        );
        tokio::task::yield_now().await;
    }
}

fn blob_bytes(hits: &[(u64, f32, Option<Bytes>)]) -> u64 {
    hits.iter()
        .filter_map(|h| h.2.as_ref())
        .map(|b| b.len() as u64)
        .sum()
}

fn overhead_of(answer: &PayloadAnswer) -> u64 {
    answer
        .overhead
        .as_ref()
        .map_or(0, crate::memory::MemoryReservation::bytes)
}

impl Fixture {
    /// What the governor holds for `answer`'s payloads: all it holds over
    /// `base`, less the answer's overhead.
    fn payload_credit(&self, base: u64, answer: &PayloadAnswer) -> u64 {
        self.governor
            .reserved_bytes()
            .saturating_sub(base)
            .saturating_sub(overhead_of(answer))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_payload_read_in_flight_is_charged_to_the_governor() {
    let _one = ONE.lock().await;
    let f = fixture(1, "credit-read", &[(11, Q, 64 << 10)]).await;
    let base = f.baseline("credit-read").await;
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, "11");
    let s = f.shards.clone();
    let search = tokio::spawn(async move {
        s.vsearch("credit-read", Q.to_vec(), 1, 0, 0, true, None)
            .await
            .map(|h| h.len())
    });
    reached("11").await;
    let during = f.governor.reserved_bytes();
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, "11");
    search.await.unwrap().unwrap();
    assert!(
        during >= base + (64 << 10),
        "the read in flight is not on the governor: {during} over a baseline of {base}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_answer_holds_the_credit_of_its_payloads() {
    let _one = ONE.lock().await;
    let f = fixture(
        1,
        "credit-answer",
        &[
            (21, Q, 10 << 10),
            (22, [0.9, 0.1, 0.0, 0.0], 20 << 10),
            (23, [0.8, 0.2, 0.0, 0.0], 30 << 10),
        ],
    )
    .await;
    let base = f.baseline("credit-answer").await;
    let answer = f
        .shards
        .vsearch_held("credit-answer", Q.to_vec(), 3, 0, 0, true, None)
        .await
        .unwrap();
    let blobs = blob_bytes(&answer.hits);
    assert_eq!(blobs, 60 << 10, "fixture: three blobs");
    let credit = f.payload_credit(base, &answer);
    assert!(
        credit >= blobs,
        "the answer holds no credit for its payloads: {credit} for {blobs}"
    );
    assert!(
        credit <= blobs + 3 * FRAMING,
        "the answer holds more than its payloads' records: {credit} for {blobs}"
    );
    drop(answer);
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "the answer's credit outlived it"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_whose_payloads_exceed_the_credit_is_refused_whole() {
    let _one = ONE.lock().await;
    let f = fixture(1, "credit-over", &[(31, Q, 1 << 20)]).await;
    let base = f.baseline("credit-over").await;
    f.room_for(256 << 10);
    let searched = f
        .shards
        .vsearch("credit-over", Q.to_vec(), 1, 0, 0, true, None)
        .await;
    let refused = match searched {
        Ok(hits) => panic!(
            "a search over its credit answered: {} hits, {} payload bytes",
            hits.len(),
            blob_bytes(&hits)
        ),
        Err(e) => e.to_string(),
    };
    assert!(
        refused.contains("memory"),
        "refused, but not for memory: {refused}"
    );
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a refused search kept credit"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cached_payload_keeps_its_credit_after_the_cache_lets_it_go() {
    let _one = ONE.lock().await;
    let f = fixture(
        1,
        "credit-cached",
        &[(41, Q, 32 << 10), (42, [0.0, 1.0, 0.0, 0.0], 1)],
    )
    .await;
    // The delete below charges the index for its first tombstone: taken
    // before the baseline, so that only the answer moves it.
    f.shards.vdel("credit-cached", 42, 0).await.unwrap();
    let base = f.baseline("credit-cached").await;
    // The first search reads the blob and leaves it in the cache.
    f.shards
        .vsearch("credit-cached", Q.to_vec(), 1, 0, 0, true, None)
        .await
        .unwrap();
    // The second must not read it: a read would stop at the gate.
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, "41");
    let held = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        f.shards
            .vsearch_held("credit-cached", Q.to_vec(), 1, 0, 0, true, None),
    )
    .await;
    let read = fired_search_gate_at(SearchFailpoint::PayloadReadHolds, "41");
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, "41");
    assert!(
        !read,
        "the second search read the blob: not served from the cache"
    );
    let answer = held.expect("served from the cache").unwrap();
    assert_eq!(blob_bytes(&answer.hits), 32 << 10, "fixture: one blob");
    // The row deleted: its blob leaves the cache, the answer keeps it.
    f.shards.vdel("credit-cached", 41, 0).await.unwrap();
    let credit = f.payload_credit(base, &answer);
    assert!(
        credit >= 32 << 10,
        "the answer holds no credit for its payloads: {credit}"
    );
    assert!(
        credit <= (32 << 10) + FRAMING,
        "the answer holds more than its payload's record: {credit}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_read_left_running_by_a_cancelled_search_keeps_its_credit_until_it_ends() {
    let _one = ONE.lock().await;
    let f = fixture(1, "credit-cancel", &[(51, Q, 64 << 10)]).await;
    let base = f.baseline("credit-cancel").await;
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, "51");
    let s = f.shards.clone();
    let search = tokio::spawn(async move {
        s.vsearch("credit-cancel", Q.to_vec(), 1, 0, 0, true, None)
            .await
            .map(|h| h.len())
    });
    reached("51").await;
    search.abort();
    assert!(search.await.unwrap_err().is_cancelled());
    let parked = f.governor.reserved_bytes();
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, "51");
    assert!(
        parked >= base + (64 << 10),
        "the abandoned read's credit was let go before it ended: {parked} over {base}"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while f.governor.reserved_bytes() != base {
        assert!(
            std::time::Instant::now() < deadline,
            "the credit of a read that ended was not given back: {}",
            f.governor.reserved_bytes()
        );
        tokio::task::yield_now().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_failing_after_some_payloads_gives_every_credit_back() {
    let _one = ONE.lock().await;
    let rows = [
        (61, Q, 100 << 10),
        (62, [0.9, 0.1, 0.0, 0.0], 100 << 10),
        (63, [0.8, 0.2, 0.0, 0.0], 100 << 10),
    ];
    let f = fixture(1, "credit-midway", &rows).await;
    let base = f.baseline("credit-midway").await;
    // Room for the first read - its record, decode and job - not for the
    // first blob and the second read (see the midway test below).
    f.room_for(250 << 10);
    let searched = f
        .shards
        .vsearch("credit-midway", Q.to_vec(), 3, 0, 0, true, None)
        .await;
    if let Ok(hits) = &searched {
        panic!(
            "a search over its credit answered: {} hits, {} payload bytes",
            hits.len(),
            blob_bytes(hits)
        );
    }
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a search refused midway kept credit"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_multi_shard_answer_holds_exactly_the_payloads_it_returns() {
    let _one = ONE.lock().await;
    let on = |shard: usize| {
        (100u64..)
            .find(|id| shard_for(&id.to_le_bytes(), 2) == shard)
            .unwrap()
    };
    let (near, far) = (on(0), on(1));
    let f = fixture(
        2,
        "credit-merge",
        &[(near, Q, 40 << 10), (far, [0.9, 0.1, 0.0, 0.0], 70 << 10)],
    )
    .await;
    let base = f.baseline("credit-merge").await;
    let answer = f
        .shards
        .vsearch_held("credit-merge", Q.to_vec(), 1, 0, 0, true, None)
        .await
        .unwrap();
    assert_eq!(
        answer.hits.iter().map(|h| h.0).collect::<Vec<_>>(),
        vec![near],
        "fixture: the nearer row"
    );
    let payload = f.payload_credit(base, &answer);
    assert!(payload != 0, "the answer holds no credit for its payloads");
    assert!(
        (40 << 10..=(40 << 10) + FRAMING).contains(&payload),
        "the merge kept the credit of a blob it dropped: {payload}"
    );
}

/// The answer's containers are on a credit of their own: some, for every
/// hit, and none of it counted as payload.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_overhead_of_a_payload_answer_is_on_its_own_credit() {
    let _one = ONE.lock().await;
    let rows: Vec<(u64, [f32; 4], usize)> = (0..64u64)
        .map(|i| (300 + i, [1.0, i as f32 / 64.0, 0.0, 0.0], 1))
        .collect();
    let f = fixture(1, "credit-overhead", &rows).await;
    let base = f.baseline("credit-overhead").await;
    let answer = f
        .shards
        .vsearch_held("credit-overhead", Q.to_vec(), 64, 64, 0, true, None)
        .await
        .unwrap();
    assert_eq!(
        blob_bytes(&answer.hits),
        64,
        "fixture: 64 one-byte payloads"
    );
    let per_hit = std::mem::size_of::<(u64, f32, Option<Bytes>)>() as u64;
    assert!(
        overhead_of(&answer) >= 64 * per_hit,
        "the answer's containers are on no credit: {}",
        overhead_of(&answer)
    );
    let payload = f.payload_credit(base, &answer);
    assert!(
        (64..=64 + 64 * FRAMING).contains(&payload),
        "payload and overhead are not counted apart: {payload}"
    );
}

/// In a child: what the payload path allocates past the governor, with and
/// without payloads, on the same search: the difference is what the
/// payloads and their containers would hold uncovered.
#[test]
fn a_payload_answer_allocates_nothing_its_credit_does_not_cover() {
    const WANT: &str = "SKEG_TEST_PAYLOAD_CREDIT_WANT";
    const NOISE: i64 = 64 << 10;
    if let Ok(want) = std::env::var(WANT) {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let seen = rt.block_on(async {
            let rows: Vec<(u64, [f32; 4], usize)> = (0..2048u64)
                .map(|i| (1000 + i, [1.0, i as f32 / 2048.0, 0.0, 0.0], 64))
                .collect();
            let f = fixture(1, "credit-watch", &rows).await;
            f.baseline("credit-watch").await;
            let watch = crate::counting_allocator::ProcessWatch::arm(&f.governor);
            let answer = f
                .shards
                .vsearch_held("credit-watch", Q.to_vec(), 2048, 2048, 0, want == "1", None)
                .await
                .unwrap();
            let seen = watch.finish();
            assert_eq!(answer.hits.len(), 2048, "fixture: every row");
            drop(answer);
            seen
        });
        println!("PAYLOAD-CREDIT deficit={}", seen.deficit);
        return;
    }
    let deficit = |want: &str| -> i64 {
        let name = "shard::payload_credit_tests::a_payload_answer_allocates_nothing_its_credit_does_not_cover";
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(WANT, want);
        let (code, out, err, _) =
            crate::test_child::run_within(child, std::time::Duration::from_secs(300));
        assert_eq!(code, 0, "the child failed:\n{out}\n{err}");
        out.lines()
            .find_map(|l| {
                l.split_once("PAYLOAD-CREDIT deficit=")
                    .map(|(_, d)| d.trim().parse().unwrap())
            })
            .expect("a measure")
    };
    let (with, without) = (deficit("1"), deficit("0"));
    assert!(
        with - without <= NOISE,
        "the payload path allocates past its credit: {with} with payloads, {without} without"
    );
}

/// In a child, slots installed at 2: of five searches each reading one
/// blob, two reads are in flight and three wait for a slot.
#[test]
fn the_read_slots_bound_the_reads_in_flight() {
    if crate::convert::alone_in_a_child(
        "shard::payload_credit_tests::the_read_slots_bound_the_reads_in_flight",
    ) {
        return;
    }
    payload_budget::install_read_slots(2).expect("the first install");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let ids: Vec<u64> = (500..505).collect();
        let rows: Vec<(u64, [f32; 4], usize)> = ids
            .iter()
            .map(|&i| (i, [1.0, (i - 500) as f32, 0.0, 0.0], 1024))
            .collect();
        let f = fixture(1, "credit-slots", &rows).await;
        f.baseline("credit-slots").await;
        let keys: Vec<String> = ids.iter().map(u64::to_string).collect();
        for k in &keys {
            arm_search_gate_at(SearchFailpoint::PayloadReadHolds, k);
        }
        let searches: Vec<_> = ids
            .iter()
            .map(|&i| {
                let s = f.shards.clone();
                tokio::spawn(async move {
                    s.vsearch(
                        "credit-slots",
                        vec![1.0, (i - 500) as f32, 0.0, 0.0],
                        1,
                        0,
                        0,
                        true,
                        None,
                    )
                    .await
                    .map(|h| h.len())
                })
            })
            .collect();
        let fired = || {
            keys.iter()
                .filter(|k| fired_search_gate_at(SearchFailpoint::PayloadReadHolds, k))
                .count()
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let settled = loop {
            let (in_flight, waiting) = (
                fired(),
                payload_budget::SLOT_WAITERS.load(Ordering::Acquire),
            );
            if in_flight > 2
                || (in_flight == 2 && waiting == 3)
                || std::time::Instant::now() >= deadline
            {
                break (in_flight, waiting);
            }
            tokio::task::yield_now().await;
        };
        // Released before any verdict: a parked read outlives a failed test.
        for k in &keys {
            release_search_gate_at(SearchFailpoint::PayloadReadHolds, k);
        }
        for s in searches {
            s.await.unwrap().unwrap();
        }
        assert!(
            settled.0 <= 2,
            "more reads in flight than slots: {}",
            settled.0
        );
        assert_eq!(
            settled,
            (2, 3),
            "the reads did not settle: {} in flight, {} waiting",
            settled.0,
            settled.1
        );
    });
}

fn events_of(ids: &[u64]) -> Vec<(u64, ReadEvent)> {
    READ_EVENTS
        .lock()
        .iter()
        .filter(|(id, _)| ids.contains(id))
        .copied()
        .collect()
}

/// A read whose credit is refused never starts, whatever a later stage
/// would refuse. The room left covers the attach's own containers - one
/// hit's overhead and the reorder window, a few KiB - and not the 1 MiB
/// blob, so the read's admission is the first credit refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_read_refused_its_credit_never_starts() {
    let _one = ONE.lock().await;
    let f = fixture(1, "credit-never", &[(71, Q, 1 << 20)]).await;
    let base = f.baseline("credit-never").await;
    f.room_for(256 << 10);
    let searched = f
        .shards
        .vsearch("credit-never", Q.to_vec(), 1, 0, 0, true, None)
        .await
        .map(|h| h.len());
    let events = events_of(&[71]);
    assert!(
        !events.contains(&(71, ReadEvent::Started)),
        "the refused read started: {events:?}"
    );
    assert_eq!(
        events,
        vec![(71, ReadEvent::Refused)],
        "the read's admission was not the stage refused: {events:?}"
    );
    assert!(
        searched.is_err(),
        "a search over its credit answered: {searched:?}"
    );
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a refused search kept credit"
    );
}

/// A search refused midway: the reads before the refusal ran to their end,
/// the refused one never started and nothing after it was begun. The hits
/// are read in rank order, one at a time. A read is admitted for its
/// record, its decode and its job - 2 x 100 KiB + 512 - and keeps only the
/// record once it returns: 250 KiB covers the attach's containers and the
/// first read (about 206 KiB), not the first blob and the second read
/// (about 306 KiB).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_refused_midway_completes_its_prefix_and_starts_nothing_after() {
    let _one = ONE.lock().await;
    let rows = [
        (81, Q, 100 << 10),
        (82, [0.9, 0.1, 0.0, 0.0], 100 << 10),
        (83, [0.8, 0.2, 0.0, 0.0], 100 << 10),
    ];
    let f = fixture(1, "credit-prefix", &rows).await;
    let base = f.baseline("credit-prefix").await;
    f.room_for(250 << 10);
    let searched = f
        .shards
        .vsearch("credit-prefix", Q.to_vec(), 3, 0, 0, true, None)
        .await
        .map(|h| h.len());
    let events = events_of(&[81, 82, 83]);
    assert_eq!(
        events,
        vec![
            (81, ReadEvent::Started),
            (81, ReadEvent::Ended),
            (82, ReadEvent::Refused)
        ],
        "the refusal midway is not where the reads stopped: {events:?}"
    );
    assert!(
        searched.is_err(),
        "a search over its credit answered: {searched:?}"
    );
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a search refused midway kept credit"
    );
}

/// In a child: payloads that, read without credit, would exceed every slack
/// the watch can start with. Declared before the run: 512 rows of 8 KiB,
/// 4 MiB of values read cold, against the governor's credit when the watch
/// is armed plus the containers' overhead plus the noise, which the child
/// checks is smaller before it judges. The payload path then allocates no
/// more past its credit than the same search without payloads.
#[test]
fn payloads_past_every_slack_are_on_their_credit() {
    const WANT: &str = "SKEG_TEST_PAYLOAD_SLACK_WANT";
    const NOISE: i64 = 64 << 10;
    const ROWS: u64 = 512;
    const PAYLOAD: usize = 8 << 10;
    if let Ok(want) = std::env::var(WANT) {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let rows: Vec<(u64, [f32; 4], usize)> = (0..ROWS)
                .map(|i| (5000 + i, [1.0, i as f32 / ROWS as f32, 0.0, 0.0], PAYLOAD))
                .collect();
            let f = fixture(1, "credit-slack", &rows).await;
            f.baseline("credit-slack").await;
            let watch = crate::counting_allocator::ProcessWatch::arm(&f.governor);
            let answer = f
                .shards
                .vsearch_held(
                    "credit-slack",
                    Q.to_vec(),
                    ROWS as usize,
                    ROWS as u32,
                    0,
                    want == "1",
                    None,
                )
                .await
                .unwrap();
            let seen = watch.finish();
            assert_eq!(answer.hits.len(), ROWS as usize, "fixture: every row");
            if want == "1" {
                let ids: Vec<u64> = (5000..5000 + ROWS).collect();
                let started = events_of(&ids)
                    .iter()
                    .filter(|(_, e)| *e == ReadEvent::Started)
                    .count();
                assert_eq!(
                    started, ROWS as usize,
                    "fixture: every payload read cold, none from the cache"
                );
                let values = blob_bytes(&answer.hits) as i64;
                let slack = seen.credit + overhead_of(&answer) as i64 + NOISE;
                println!(
                    "PAYLOAD-SLACK values={values} credit_at_arm={} overhead={} noise={NOISE}",
                    seen.credit,
                    overhead_of(&answer)
                );
                assert!(
                    values > slack,
                    "fixture: the payloads do not exceed the watch's slack ({values} <= {slack})"
                );
            }
            drop(answer);
            println!("PAYLOAD-SLACK deficit={}", seen.deficit);
        });
        return;
    }
    let deficit = |want: &str| -> i64 {
        let name = "shard::payload_credit_tests::payloads_past_every_slack_are_on_their_credit";
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(WANT, want);
        let (code, out, err, _) =
            crate::test_child::run_within(child, std::time::Duration::from_secs(300));
        assert_eq!(code, 0, "the child failed:\n{err}\n{out}");
        for l in out.lines().filter(|l| l.contains("PAYLOAD-SLACK")) {
            println!("want={want} {l}");
        }
        out.lines()
            .find_map(|l| {
                l.split_once("PAYLOAD-SLACK deficit=")
                    .map(|(_, d)| d.trim().parse().unwrap())
            })
            .expect("a measure")
    };
    let (with, without) = (deficit("1"), deficit("0"));
    assert!(
        with - without <= NOISE,
        "payloads past the slack allocate past their credit: {with} with payloads, {without} without"
    );
}

/// In a child: one cold 8 MiB payload, read and decoded. The decode copies
/// the value out of the record buffer while that buffer is still alive, so
/// the read's peak is both; the payload path must allocate no more past its
/// credit than the same search without payloads. Declared before the run:
/// the value exceeds the watch's credit at arm plus the containers'
/// overhead plus the noise, checked in the child before it judges.
#[test]
fn a_payload_read_decodes_within_its_credit() {
    const WANT: &str = "SKEG_TEST_PAYLOAD_DECODE_WANT";
    const NOISE: i64 = 64 << 10;
    const VALUE: usize = 8 << 20;
    if let Ok(want) = std::env::var(WANT) {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let f = fixture(1, "credit-decode", &[(6000, Q, VALUE)]).await;
            f.baseline("credit-decode").await;
            let watch = crate::counting_allocator::ProcessWatch::arm(&f.governor);
            let answer = f
                .shards
                .vsearch_held("credit-decode", Q.to_vec(), 1, 0, 0, want == "1", None)
                .await
                .unwrap();
            let seen = watch.finish();
            if want == "1" {
                let events = events_of(&[6000]);
                assert!(
                    events.contains(&(6000, ReadEvent::Started)),
                    "fixture: the payload read cold: {events:?}"
                );
                let slack = seen.credit + overhead_of(&answer) as i64 + NOISE;
                println!(
                    "PAYLOAD-DECODE value={VALUE} credit_at_arm={} overhead={}",
                    seen.credit,
                    overhead_of(&answer)
                );
                assert!(
                    VALUE as i64 > slack,
                    "fixture: the value does not exceed the watch's slack ({VALUE} <= {slack})"
                );
            }
            drop(answer);
            println!("PAYLOAD-DECODE deficit={}", seen.deficit);
        });
        return;
    }
    let deficit = |want: &str| -> i64 {
        let name = "shard::payload_credit_tests::a_payload_read_decodes_within_its_credit";
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(WANT, want);
        let (code, out, err, _) =
            crate::test_child::run_within(child, std::time::Duration::from_secs(300));
        assert_eq!(code, 0, "the child failed:\n{err}\n{out}");
        for l in out.lines().filter(|l| l.contains("PAYLOAD-DECODE")) {
            println!("want={want} {l}");
        }
        out.lines()
            .find_map(|l| {
                l.split_once("PAYLOAD-DECODE deficit=")
                    .map(|(_, d)| d.trim().parse().unwrap())
            })
            .expect("a measure")
    };
    let (with, without) = (deficit("1"), deficit("0"));
    assert!(
        with - without <= NOISE,
        "a payload read decodes past its credit: {with} with payloads, {without} without"
    );
}

/// The payloads of `governor` freed with `len`, in the order they were
/// freed, and what it held at each.
fn freed(governor: &Arc<crate::memory::MemoryGovernor>, len: usize) -> Vec<u64> {
    let at = Arc::as_ptr(governor) as usize;
    CHARGED_DROPS
        .lock()
        .iter()
        .filter(|(g, l, _)| *g == at && *l == len)
        .map(|(_, _, held)| *held)
        .collect()
}

/// One shard answers with 32 hits while the other refuses its 8 MiB
/// payload: the search fails after the first fragment is in the merge. Its
/// hits must be freed while their containers' credit is still held - at
/// each payload freed, the governor holds the containers' overhead and
/// every payload not yet freed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fragment_held_while_another_shard_refuses_keeps_its_credit_until_freed() {
    const LEN: usize = 7777;
    let _one = ONE.lock().await;
    let on = |shard: usize, from: u64| {
        (from..).filter(move |id| shard_for(&id.to_le_bytes(), 2) == shard)
    };
    let mut rows: Vec<(u64, [f32; 4], usize)> = on(0, 7000)
        .take(32)
        .enumerate()
        .map(|(i, id)| (id, [1.0, i as f32 / 64.0, 0.0, 0.0], LEN))
        .collect();
    rows.push((on(1, 7000).next().unwrap(), [0.5, 0.5, 0.0, 0.0], 8 << 20));
    let f = fixture(2, "credit-fragment", &rows).await;
    let base = f.baseline("credit-fragment").await;
    f.room_for(6 << 20);
    let searched = f
        .shards
        .vsearch("credit-fragment", Q.to_vec(), 32, 64, 0, true, None)
        .await
        .map(|h| h.len());
    assert!(
        searched.is_err(),
        "fixture: the other shard's payload was not refused: {searched:?}"
    );
    let held = freed(&f.governor, LEN);
    assert_eq!(
        held.len(),
        32,
        "fixture: the first shard's 32 payloads were read and freed"
    );
    let containers = 32 * HIT_OVERHEAD;
    for (i, at) in held.iter().enumerate() {
        let floor = base + containers + (32 - i as u64) * LEN as u64;
        assert!(
            *at >= floor,
            "a fragment's hits outlived their containers' credit: {at} held at the {i}th, under {floor}"
        );
    }
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a refused search kept credit"
    );
}

/// A search result held by a caller of the public search keeps its
/// containers on credit, beside the payloads' own, until it is dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_public_search_result_held_by_its_caller_keeps_its_containers_credit() {
    let _one = ONE.lock().await;
    let rows: Vec<(u64, [f32; 4], usize)> = (0..64u64)
        .map(|i| (8000 + i, [1.0, i as f32 / 64.0, 0.0, 0.0], 100))
        .collect();
    let f = fixture(1, "credit-public", &rows).await;
    let base = f.baseline("credit-public").await;
    let hits = f
        .shards
        .vsearch("credit-public", Q.to_vec(), 64, 64, 0, true, None)
        .await
        .unwrap();
    let n = hits.len() as u64;
    let payloads = hits
        .iter()
        .filter_map(|h| h.2.as_ref())
        .map(|b| b.len() as u64)
        .sum::<u64>()
        + n * FRAMING;
    let containers = n * std::mem::size_of::<(u64, f32, Option<Bytes>)>() as u64;
    let held = f.governor.reserved_bytes().saturating_sub(base);
    assert!(
        held >= payloads + containers,
        "the caller's hits are on no credit: {held} held for {payloads} of payloads and {containers} of containers"
    );
    drop(hits);
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a dropped result kept credit"
    );
}

/// In a child, with one blocking thread and that thread occupied: a payload
/// read queued in the pool outlives the search that asked for it. Its
/// buffer and its job - the hold and the task the value log keeps for it -
/// stay on credit until the read itself ends, and nothing stays after.
#[test]
fn a_cancelled_read_queued_in_the_pool_keeps_its_job_on_credit() {
    if crate::convert::alone_in_a_child(
        "shard::payload_credit_tests::a_cancelled_read_queued_in_the_pool_keeps_its_job_on_credit",
    ) {
        return;
    }
    use std::sync::mpsc;
    use std::time::{Duration, Instant};
    let rt = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = tempfile::tempdir().unwrap();
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "credit-job",
        };
        {
            let vlog = VLog::open(dir.path()).await.unwrap();
            vlog.tenant(0)
                .set(
                    &scope.key(9001, 1),
                    &[3u8; 8192],
                    skeg_core::Durability::Relaxed,
                )
                .await
                .unwrap();
        }
        // Reopened: the value on the disk and not in the cache.
        let vlog = VLog::open(dir.path()).await.unwrap();
        let record = u64::from(vlog.tenant(0).record_size(&scope.key(9001, 1)).unwrap());
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (busy_tx, busy_rx) = mpsc::channel::<()>();
        let (occupied_tx, occupied_rx) = mpsc::channel::<()>();
        let occupier = tokio::task::spawn_blocking(move || {
            occupied_tx.send(()).unwrap();
            busy_rx.recv().unwrap();
        });
        occupied_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut work = Box::pin(attach_payloads(
            &vlog,
            scope,
            vec![(9001, 1.0, 1)],
            true,
            None,
            &governor,
        ));
        let waker = std::task::Waker::noop();
        assert!(
            std::future::Future::poll(work.as_mut(), &mut std::task::Context::from_waker(waker))
                .is_pending(),
            "the read cannot finish while the pool is occupied"
        );
        drop(work);
        let queued = governor.reserved_bytes();
        busy_tx.send(()).unwrap();
        occupier.await.unwrap();
        let since = Instant::now();
        while governor.reserved_bytes() > 0 && since.elapsed() < Duration::from_secs(5) {
            tokio::task::yield_now().await;
        }
        assert!(
            queued > record,
            "the queued read's job is on no credit: {queued} held for a record of {record}"
        );
        assert_eq!(
            governor.reserved_bytes(),
            0,
            "the finished read kept credit"
        );
    });
}

/// 64 hits with a `len`-byte payload each from the public search, read
/// through a borrow, with the baseline and the answer's overhead.
async fn public_answer(name: &str, from: u64, len: usize) -> (Fixture, u64, PayloadAnswer, u64) {
    let rows: Vec<(u64, [f32; 4], usize)> = (0..64u64)
        .map(|i| (from + i, [1.0, i as f32 / 64.0, 0.0, 0.0], len))
        .collect();
    let f = fixture(1, name, &rows).await;
    let base = f.baseline(name).await;
    let answer = f
        .shards
        .vsearch(name, Q.to_vec(), 64, 64, 0, true, None)
        .await
        .unwrap();
    assert_eq!(answer.len(), 64, "fixture: every row");
    assert_eq!(
        (&answer)
            .into_iter()
            .filter(|h| h.2.as_ref().is_some_and(|b| b.len() == len))
            .count(),
        64,
        "fixture: every payload"
    );
    let overhead = overhead_of(&answer);
    assert!(
        overhead >= 64 * std::mem::size_of::<(u64, f32, Option<Bytes>)>() as u64,
        "fixture: the containers are on credit: {overhead}"
    );
    (f, base, answer, overhead)
}

/// At each payload freed while `live` hits were still alive, the governor
/// held the containers' overhead and every one of those payloads.
fn freed_on_credit(f: &Fixture, len: usize, base: u64, overhead: u64, live: u64) {
    let held = freed(&f.governor, len);
    assert_eq!(
        held.len() as u64,
        live,
        "fixture: every hit left in the iterator was freed"
    );
    for (i, at) in held.iter().enumerate() {
        let floor = base + overhead + (live - i as u64) * len as u64;
        assert!(
            *at >= floor,
            "an iterator's hits outlived their containers' credit: {at} held at the {i}th, under {floor}"
        );
    }
}

/// An iterator dropped before its first hit frees every hit before the
/// containers' credit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_iterator_dropped_unread_frees_its_hits_before_their_credit() {
    const LEN: usize = 7101;
    let _one = ONE.lock().await;
    let (f, base, answer, overhead) = public_answer("credit-iter-unread", 9100, LEN).await;
    drop(answer.into_iter());
    freed_on_credit(&f, LEN, base, overhead, 64);
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a dropped iterator kept credit"
    );
}

/// An iterator dropped after a few hits frees the rest before the
/// containers' credit; a hit taken out keeps only its payload's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_partly_iterated_answer_frees_the_rest_before_their_credit() {
    const LEN: usize = 7102;
    let _one = ONE.lock().await;
    let (f, base, answer, overhead) = public_answer("credit-iter-part", 9200, LEN).await;
    let mut hits = answer.into_iter();
    let kept = hits.next().unwrap();
    drop(hits.next());
    assert_eq!(hits.len(), 62, "fixture: two hits taken");
    drop(hits);
    let held = freed(&f.governor, LEN);
    assert_eq!(
        held.len(),
        63,
        "fixture: the hit dropped and the 62 left were freed"
    );
    for (i, at) in held.iter().enumerate() {
        let floor = base + overhead + (64 - i as u64) * LEN as u64;
        assert!(
            *at >= floor,
            "an iterator's hits outlived their containers' credit: {at} held at the {i}th, under {floor}"
        );
    }
    let alone = f.governor.reserved_bytes() - base;
    assert!(
        (LEN as u64..=LEN as u64 + FRAMING).contains(&alone),
        "the hit taken out holds other than its payload: {alone}"
    );
    drop(kept);
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "the hit taken out kept credit"
    );
}

/// An exhausted iterator holds the containers' credit until it is dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_exhausted_iterator_holds_its_containers_credit_until_dropped() {
    const LEN: usize = 7103;
    let _one = ONE.lock().await;
    let (f, base, answer, overhead) = public_answer("credit-iter-done", 9300, LEN).await;
    let mut hits = answer.into_iter();
    hits.by_ref().for_each(drop);
    assert!(hits.next().is_none(), "fixture: exhausted");
    freed_on_credit(&f, LEN, base, overhead, 64);
    let held = f.governor.reserved_bytes() - base;
    assert!(
        held >= overhead,
        "an exhausted iterator dropped its containers' credit: {held} held for {overhead}"
    );
    drop(hits);
    assert_eq!(
        f.governor.reserved_bytes(),
        base,
        "a dropped iterator kept credit"
    );
}
