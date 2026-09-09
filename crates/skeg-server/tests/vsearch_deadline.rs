//! A shard that never answers must not hold a VSEARCH - and the pool permit
//! it took - forever.
//!
//! `vsearch_with_probe` scatters to every shard and awaits each reply. With
//! no bound on that wait, one worker stuck in a fold or a channel that does
//! not drain keeps the search open indefinitely, and with the admission pool
//! on, keeps its permit: the service exhausts one search at a time. This is
//! the server-side face of the failure class audit 33 recorded for tests.
//!
//! The stall is produced, not simulated: a keyed gate parks the worker after
//! it resolved the vindex and before it answers.

use std::time::{Duration, Instant};

use skeg_server::failpoint::{
    SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
};
use skeg_server::shard::{ShardError, ShardSet};
use skeg_vector::QuantKind;

/// If the deadline does not exist, `vsearch` never returns and an unbounded
/// await would hang the suite instead of failing it. The bound is generous
/// against the deadline under test so a slow machine cannot confuse the two.
const TEST_BOUND: Duration = Duration::from_secs(5);
const DEADLINE: Duration = Duration::from_millis(200);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shard_that_never_answers_does_not_hold_the_search_forever() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let shards = ShardSet::open_mode_with_workers(dir.path(), 2, false, QuantKind::Int8, 1)
        .expect("a two-shard store");
    shards.vindex_create("idx", 4, 0, 0).await.expect("create");
    shards
        .vset("idx", 1, vec![1.0; 4], 0, None, None)
        .await
        .expect("one row, so the search has something to walk");

    shards.set_vsearch_deadline(DEADLINE);
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "idx");

    let started = Instant::now();
    let outcome = tokio::time::timeout(
        TEST_BOUND,
        shards.vsearch("idx", vec![1.0; 4], 1, 16, 0, false, None),
    )
    .await;
    let elapsed = started.elapsed();

    // Release before any assertion can panic: a parked worker outlives the
    // test otherwise, and the store's Drop joins it.
    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "idx");
    assert!(
        fired_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "idx"),
        "the gate never parked a worker, so this test proved nothing"
    );

    let outcome = outcome.expect(
        "vsearch did not return within the test bound: a shard that never \
         answers held the search open",
    );
    match outcome {
        Err(ShardError::Storage(message)) => assert!(
            message.contains("did not answer") && message.contains("200ms"),
            "the error must name what expired and the bound it ran under: {message}"
        ),
        other => panic!(
            "a search one shard never answered must fail closed with a named \
             storage error, not return the hits the other shards had: {other:?}"
        ),
    }
    assert!(
        elapsed < DEADLINE * 5,
        "the deadline is {DEADLINE:?} but the search returned after {elapsed:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_permit_comes_back_when_the_deadline_fires() {
    // The point of the deadline is not the caller's latency, it is the pool:
    // a search that times out must give its permit back, or the pool drains
    // one stuck shard at a time. With a pool of one, the second search only
    // runs if the first returned its permit - and `workers = 1` is a pool of one.
    let dir = tempfile::TempDir::new().expect("tempdir");
    let shards = ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::Int8, 1)
        .expect("a one-shard store");
    shards
        .vindex_create("permit", 4, 0, 0)
        .await
        .expect("create");
    shards
        .vset("permit", 1, vec![1.0; 4], 0, None, None)
        .await
        .expect("one row");

    shards.set_vsearch_deadline(DEADLINE);
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "permit");

    let first = tokio::time::timeout(
        TEST_BOUND,
        shards.vsearch("permit", vec![1.0; 4], 1, 16, 0, false, None),
    )
    .await
    .expect("the first search must return at the deadline");
    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "permit");
    assert!(
        matches!(&first, Err(ShardError::Storage(m)) if m.contains("did not answer")),
        "the first search must have failed at the deadline: {first:?}"
    );

    // The released worker is still finishing the first search, whose job
    // sits in its bounded queue; until it drains, `submit` refuses with
    // "queue is full", a different bound from the permit under test. Retry
    // that one refusal within the same bound: a permit the first search
    // kept would show as a wait on the pool's semaphore, which this loop
    // does not absorb. Measured under the parallel qualification of d455b52:
    // one refusal, then the search ran.
    let started = Instant::now();
    let second = loop {
        let outcome = tokio::time::timeout(
            TEST_BOUND,
            shards.vsearch("permit", vec![1.0; 4], 1, 16, 0, false, None),
        )
        .await
        .expect("the second search must not wait on a permit the first one kept");
        match outcome {
            Err(ShardError::Storage(ref m)) if m.contains("queue is full") => {
                assert!(
                    started.elapsed() < TEST_BOUND,
                    "the worker never drained the first search: {m}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            other => break other,
        }
    };
    assert!(
        second.is_ok(),
        "with the gate released the second search must run, which it can only \
         do if the first gave its permit back: {second:?}"
    );
}

/// The deadline has to cover the SEND, not only the reply. A shard's mailbox
/// holds 4,096 requests and its worker admits 1,024 in flight; once both are
/// full, `send().await` parks the caller until the worker drains. With the
/// worker parked, a reply-only deadline never fires for those callers,
/// because they never reach the reply. Measured before the fix: 5,600
/// searches against a parked worker with a 100 ms deadline left 479 of them
/// inside `send` 600 ms later.
///
/// No pool here on purpose (`workers = 0`): a pool caps concurrency at its
/// size and the mailbox never fills, which is the one configuration where
/// this defect cannot show.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_saturated_mailbox_does_not_hold_searches_past_the_deadline() {
    const SEARCHES: usize = 5_600; // > 4,096 queued + 1,024 in flight
    const SHORT: Duration = Duration::from_millis(100);
    // Every search must be back well inside this, or some sat in send.
    const ALL_BACK_BY: Duration = Duration::from_secs(5);

    let dir = tempfile::TempDir::new().expect("tempdir");
    let shards = std::sync::Arc::new(
        ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::Int8, 0)
            .expect("a one-shard store with no pool"),
    );
    shards.vindex_create("sat", 4, 0, 0).await.expect("create");
    shards
        .vset("sat", 1, vec![1.0; 4], 0, None, None)
        .await
        .expect("one row");
    shards.set_vsearch_deadline(SHORT);
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "sat");

    let started = Instant::now();
    let tasks: Vec<_> = (0..SEARCHES)
        .map(|_| {
            let shards = std::sync::Arc::clone(&shards);
            tokio::spawn(async move {
                shards
                    .vsearch("sat", vec![1.0; 4], 1, 16, 0, false, None)
                    .await
            })
        })
        .collect();
    let all = tokio::time::timeout(ALL_BACK_BY, futures_util::future::join_all(tasks)).await;
    let elapsed = started.elapsed();

    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "sat");
    assert!(
        fired_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "sat"),
        "the gate never parked the worker, so this test proved nothing"
    );

    let all = all.unwrap_or_else(|_| {
        panic!(
            "not every search was back after {elapsed:?}: some sat inside send past the deadline"
        )
    });
    let mut expired_in_send = 0;
    for outcome in all {
        match outcome.expect("a search task must not panic") {
            Err(ShardError::Storage(m)) if m.contains("did not answer") => {}
            Err(ShardError::Storage(m)) if m.contains("did not accept") => expired_in_send += 1,
            other => panic!("every search must fail closed at the deadline: {other:?}"),
        }
    }
    assert!(
        expired_in_send > 0,
        "no search expired inside send: the mailbox was not saturated and this \
         test did not exercise the path it exists for"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explain_changes_nothing_about_the_deadline() {
    // `EXPLAIN` asks for the probes back; it must not add a path around the
    // deadline: a shard that never answers fails the explained search the
    // same way, with the same error, in the same time.
    let dir = tempfile::TempDir::new().expect("tempdir");
    let shards = ShardSet::open_mode_with_workers(dir.path(), 2, false, QuantKind::Int8, 1)
        .expect("a two-shard store");
    shards
        .vindex_create("explained", 4, 0, 0)
        .await
        .expect("create");
    shards
        .vset("explained", 1, vec![1.0; 4], 0, None, None)
        .await
        .expect("one row");

    shards.set_vsearch_deadline(DEADLINE);
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "explained");

    let started = Instant::now();
    let outcome = tokio::time::timeout(
        TEST_BOUND,
        shards.vsearch_explain("explained", vec![1.0; 4], 1, 16, 0, false, None),
    )
    .await;
    let elapsed = started.elapsed();
    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "explained");
    assert!(
        fired_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "explained"),
        "the gate never parked a worker, so this test proved nothing"
    );
    let outcome = outcome.expect("the explained search did not return within the test bound");
    match outcome {
        Err(ShardError::Storage(message)) => assert!(
            message.contains("did not answer") && message.contains("200ms"),
            "the same error as without EXPLAIN: {message}"
        ),
        other => panic!("an explained search must fail closed like a plain one: {other:?}"),
    }
    assert!(
        elapsed < DEADLINE * 5,
        "the deadline is {DEADLINE:?} but the explained search returned after {elapsed:?}"
    );
}
