// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a reclaim costs, as the counters report it.
//!
//! Its own test binary on purpose: the counters are process-global, so a
//! delta asserted exactly can only be trusted where nothing else in the
//! process reclaims. One test function, one process - two `#[test]`
//! functions here would run on two threads and read each other's deltas.

use skeg_core::{Durability, VLog};
use skeg_telemetry::{Counter, counter_value};
use tempfile::TempDir;

/// Read all four at once, so a pass cannot be observed half way.
fn counters() -> (u64, u64, u64, u64) {
    (
        counter_value(Counter::ReclaimSegments),
        counter_value(Counter::ReclaimScannedBytes),
        counter_value(Counter::ReclaimDestinationBytes),
        counter_value(Counter::ReclaimReclaimedBytes),
    )
}

#[tokio::test]
async fn the_counters_follow_the_work_and_only_the_work() {
    let dir = TempDir::new().unwrap();
    // Segments that hold several records each, so a source segment carries
    // live bytes as well as dead ones: with a segment per record the two
    // numbers would be equal and the test could not tell them apart.
    let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
    for i in 0..24u32 {
        let key = format!("k{i:02}");
        v.set(
            key.as_bytes(),
            b"a-value-of-known-length",
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    // Overwrite every third key: their old copies are dead bytes inside
    // segments that still hold live ones, and no tombstone is carried
    // anywhere, so a second pass has nothing to do.
    for i in (0..24u32).step_by(3) {
        let key = format!("k{i:02}");
        v.set(
            key.as_bytes(),
            b"a-longer-replacement-value",
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    v.flush().await.unwrap();

    let before = counters();
    let stats = v.reclaim_all_dead_stats().await.unwrap();
    let after = counters();

    assert!(stats.completed_segments > 0, "{stats:?}");
    // The point of the receipt: what was read is not what came back.
    assert!(
        stats.source_bytes > stats.reclaimed_bytes,
        "a source segment held live bytes too: {stats:?}"
    );
    assert!(
        stats.scanned_bytes >= stats.source_bytes,
        "every completed segment was read: {stats:?}"
    );
    assert_eq!(
        after.0 - before.0,
        stats.completed_segments as u64,
        "segments counted: {stats:?}"
    );
    // Against `scanned_bytes`, not `source_bytes`: the counter is the read
    // cost of the pass, and a pass that reads a segment and leaves it there
    // has still read it.
    assert_eq!(
        after.1 - before.1,
        stats.scanned_bytes,
        "scanned: {stats:?}"
    );
    assert_eq!(
        after.2 - before.2,
        stats.destination_bytes,
        "written: {stats:?}"
    );
    assert_eq!(
        after.3 - before.3,
        stats.reclaimed_bytes,
        "reclaimed: {stats:?}"
    );

    // A pass with nothing to do moves nothing: the counters are for work
    // done, not for requests made.
    let again = v.reclaim_all_dead_stats().await.unwrap();
    assert_eq!(again.completed_segments, 0, "{again:?}");
    assert_eq!(counters(), after, "an empty pass moved a counter");

    // And the bytes do not become reclaimable again across a reopen.
    drop(v);
    let v = VLog::open_with_max_segment(dir.path(), 1).await.unwrap();
    let reopened = v.reclaim_all_dead_stats().await.unwrap();
    assert_eq!(reopened.reclaimed_bytes, 0, "{reopened:?}");
    for i in 0..24u32 {
        let key = format!("k{i:02}");
        let want: &[u8] = if i % 3 == 0 {
            b"a-longer-replacement-value"
        } else {
            b"a-value-of-known-length"
        };
        assert_eq!(
            v.get(key.as_bytes()).await.unwrap().as_deref(),
            Some(want),
            "{key}"
        );
    }

    // A verification scan is work too.  After a restart every segment that
    // holds a tombstone is deliberately read once to decide whether the key
    // came back before shutdown, and those bytes are counted as the reclaim
    // reports them.
    let tomb_dir = TempDir::new().unwrap();
    let tombs = VLog::open_with_max_segment(tomb_dir.path(), 256)
        .await
        .unwrap();
    tombs
        .set(b"still-deleted", b"value", Durability::Kernel)
        .await
        .unwrap();
    assert!(
        tombs
            .del(b"still-deleted", Durability::Kernel)
            .await
            .unwrap()
    );
    tombs.flush().await.unwrap();
    drop(tombs);

    let tombs = VLog::open_with_max_segment(tomb_dir.path(), 256)
        .await
        .unwrap();
    let before_sweep = counters();
    let swept = tombs.reclaim_all_dead_stats().await.unwrap();
    let scanned = counters().1 - before_sweep.1;
    assert!(
        swept.reclaimed_bytes > 0,
        "the reclaim gives the value back"
    );
    assert!(swept.scanned_bytes > 0);
    assert_eq!(
        scanned, swept.scanned_bytes,
        "the counter follows the bytes the reclaim reports reading"
    );

    #[cfg(feature = "failpoints")]
    a_restart_verification_that_frees_nothing_is_still_counted().await;
    #[cfg(feature = "failpoints")]
    a_pass_that_fails_part_way_credits_only_what_finished().await;
}

/// Needs `--features failpoints`, which also compiles in the rewrite half of
/// a reclaim on its own: the only way to keep a tombstone that is still
/// needed, since a full reclaim sweeps it. After a restart its segment is
/// read once, nothing is freed, and the bytes read still advance the counter.
#[cfg(feature = "failpoints")]
async fn a_restart_verification_that_frees_nothing_is_still_counted() {
    let dir = TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
    v.set(b"still-deleted", b"value", Durability::Kernel)
        .await
        .unwrap();
    assert!(v.del(b"still-deleted", Durability::Kernel).await.unwrap());
    v.flush().await.unwrap();
    let first = v.reclaim_rewrite_phase_stats().await.unwrap();
    assert!(first.reclaimed_bytes > 0, "fixture must remove the value");
    drop(v);

    let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
    let before = counters();
    let verified = v.reclaim_rewrite_phase_stats().await.unwrap();
    let delta = counters().1 - before.1;
    assert_eq!(verified.reclaimed_bytes, 0, "the tombstone is still needed");
    assert!(
        v.tombstone_bytes().0 > 0,
        "the verification must have found the tombstone it kept"
    );
    assert!(delta > 0, "the verification read bytes the counter missed");
    assert_eq!(delta, verified.scanned_bytes);
}

/// Needs `--features failpoints`: arming the unlink failure is what makes
/// "part way" reachable at all, and the feature is what compiles the
/// registry in. Run by the pre-commit gates, not by the default suite.
///
/// Called from the test above rather than being one itself, so it never runs
/// beside it.
#[cfg(feature = "failpoints")]
async fn a_pass_that_fails_part_way_credits_only_what_finished() {
    // The receipt is withheld on failure, so the counters are the only place
    // that says what was really done. They must name the segment that
    // completed and not the one that did not.
    use skeg_core::failpoint::{
        ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at, file_key, fired_reclaim_at,
    };
    let dir = TempDir::new().unwrap();
    // Two-record segments, each holding a key that stays and one that is
    // overwritten: every one of them has something to give back.
    let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
    for i in 0..4u32 {
        v.set(
            format!("keep{i}").as_bytes(),
            b"a-value-of-known-length",
            Durability::Kernel,
        )
        .await
        .unwrap();
        v.set(
            format!("drop{i}").as_bytes(),
            b"a-value-of-known-length",
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    for i in 0..4u32 {
        v.set(
            format!("drop{i}").as_bytes(),
            b"a-longer-replacement-value",
            Durability::Kernel,
        )
        .await
        .unwrap();
    }
    v.flush().await.unwrap();

    // Stop the second segment the pass would finish, asking the store for the
    // order rather than assuming one. The active segment holds only live
    // records here, so sealing it adds nothing ahead of this plan.
    let plan = v.reclaim_plan();
    assert!(
        plan.len() >= 2,
        "two segments to work on, got {}",
        plan.len()
    );
    let (first_id, _) = plan[0];
    let (stopped_id, stopped_file) = &plan[1];
    let key = file_key(stopped_file);
    arm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
    let before = counters();

    let failed = v.reclaim_all_dead_stats().await;
    disarm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
    assert!(failed.is_err(), "{failed:?}");
    assert!(fired_reclaim_at(ReclaimFailpoint::SourceUnlink, key));

    let after = counters();
    assert_eq!(
        after.0 - before.0,
        1,
        "one segment completed: {first_id} before {stopped_id}"
    );
    assert!(after.1 > before.1, "its bytes were read");
    assert!(after.3 > before.3, "its dead bytes were given back");

    // A failure on the FIRST source has no completed segment to hide behind.
    // The source was nevertheless scanned and its live record was appended
    // before the unlink failed, so the cost counters must describe that work
    // even though no success receipt is returned.
    let dir = TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
    v.set(b"keep", b"a-value-of-known-length", Durability::Kernel)
        .await
        .unwrap();
    v.set(b"drop", b"a-value-of-known-length", Durability::Kernel)
        .await
        .unwrap();
    v.set(b"drop", b"a-longer-replacement-value", Durability::Kernel)
        .await
        .unwrap();
    v.flush().await.unwrap();

    let plan = v.reclaim_plan();
    assert!(!plan.is_empty(), "one source to reclaim");
    let key = file_key(&plan[0].1);
    arm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
    let before = counters();
    let failed = v.reclaim_all_dead_stats().await;
    disarm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
    assert!(failed.is_err(), "{failed:?}");
    assert!(fired_reclaim_at(ReclaimFailpoint::SourceUnlink, key));
    let after = counters();
    assert_eq!(after.0, before.0, "the source was not unlinked");
    assert!(
        after.1 > before.1,
        "the failed source was scanned but scanned_bytes did not move"
    );
    assert!(
        after.2 > before.2,
        "the failed source wrote a relocation but destination_bytes did not move"
    );
    assert_eq!(
        after.3, before.3,
        "an unlink failure did not reclaim the source"
    );
}
