// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The KV writer against the credit its records carry: nothing of a record
//! outlives its credit on the writer's side, however the write ends.

use std::sync::Arc;

use super::*;
use crate::convert::budget::Refusal;
use crate::counting_allocator::{
    ProcessWatch, Watched, process_live_bytes, process_peak_bytes, process_reset_peak,
};
use crate::failpoint::PlacementFailpoint::ConvertedRecordAcked as ACKED;
use crate::failpoint::WriteFailpoint::ConvertedRecordWrite;

const CHILD: &str = "SKEG_TEST_KV_STREAM_WATCH";

/// Records written at once, every one parked once its shard has answered.
const RECORDS: usize = IN_FLIGHT;

/// Each record's key: all of them together far past every other charge the
/// writer holds, the sort's whole charge included.
const KEY: usize = 128 << 10;

/// How the watched write ends.
const ENDINGS: [&str; 3] = ["written", "failed", "cancelled"];

/// Every record's write answered by its shard, the writer kept from
/// resuming until all of them are: whatever the writer still holds of a
/// record then is past the record's credit. The child must exit well and
/// report every ending once, each with no deficit, the heap's peak within
/// the credit's, and nothing reserved once the destination is closed.
#[test]
fn nothing_of_a_record_outlives_its_credit_on_the_writers_side() {
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::kv_stream::tests::nothing_of_a_record_outlives_its_credit_on_the_writers_side",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let seen: Vec<&str> = stdout
            .lines()
            .filter_map(|l| l.split_once("KV-STREAM-WATCH ").map(|(_, m)| m))
            .collect();
        assert_eq!(seen.len(), ENDINGS.len(), "{stdout}");
        for (line, ending) in seen.iter().zip(ENDINGS) {
            let field = |name: &str| -> u64 {
                let v = line
                    .split(' ')
                    .find_map(|f| f.strip_prefix(&format!("{name}=")))
                    .unwrap_or_else(|| panic!("{name}: {line}"));
                v.parse().unwrap_or_else(|_| panic!("{name}: {line}"))
            };
            assert!(
                line.starts_with(&format!("{ending} outcome={ending} ")),
                "{line}"
            );
            assert_eq!(field("deficit"), 0, "{line}");
            assert!(field("heap_peak") <= field("credit_peak"), "{line}");
            assert_eq!(field("reserved"), 0, "{line}");
        }
        return;
    }
    for ending in ENDINGS {
        let (w, heap_peak, credit_peak, reserved, outcome) = watched(ending);
        println!(
            "KV-STREAM-WATCH {ending} outcome={outcome} deficit={} unwatched={} credit={} heap_peak={heap_peak} credit_peak={credit_peak} reserved={reserved}",
            w.deficit, w.unwatched, w.credit
        );
    }
}

/// One source shard of [`RECORDS`] long-keyed records written by
/// [`write_kv`] under a watch, ending as `ending` says: what the watch saw,
/// the heap's peak and the credit's, what the budget held once the
/// destination was closed, and how the write ended.
fn watched(ending: &str) -> (Watched, u64, u64, u64, String) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    let records: Vec<(Vec<u8>, Vec<u8>)> = (0..RECORDS)
        .map(|i| {
            let mut k = format!("k{i:06}").into_bytes();
            k.resize(KEY, b'x');
            (k, b"v".to_vec())
        })
        .collect();
    rt.block_on(crate::convert::test_store::put(&data, 0, &records));
    let locks = crate::convert::lock_reopened(&data).unwrap();
    let dest = crate::convert::create_destination(&locks, &d.path().join("converted")).unwrap();
    let budget = Budget::new(1 << 30).unwrap();
    let governor = budget.governor();
    let s = ShardSet::open_for_conversion(dest.path(), 1, false, Arc::clone(&governor)).unwrap();
    let failing =
        String::from_utf8_lossy(&skeg_core::keyspace::stored(0, &records[7].0)).into_owned();
    if ending == "failed" {
        crate::failpoint::arm_at(ConvertedRecordWrite, &failing);
    }
    crate::failpoint::arm_gate_at(ACKED, "");
    let stats = KvStats::default();
    // The destination's key index for these records and its shard's inbox,
    // charged before the watch as a conversion charges them: what the shard
    // keeps once a record is written is not the writer's.
    let to = (KEY + skeg_core::keyspace::OWNER_LEN) as u64;
    // The record that fails never gets there.
    let landed = RECORDS as u64 - u64::from(ending == "failed");
    let index = crate::convert::budget::key_index_bytes(landed, landed * to).unwrap();
    let inbox = crate::shard::inbox_bytes(IN_FLIGHT).unwrap();
    let floor = budget
        .charge("the destination's key index and inbox", index + inbox)
        .unwrap();
    // Armed inside the runtime: entering it allocates its own.
    let (seen, heap_peak, outcome) = rt.block_on(async {
        let watch = ProcessWatch::arm(&governor);
        let heap_before = process_live_bytes();
        process_reset_peak();
        let write = write_kv(
            &s,
            &locks,
            &budget,
            PrefixedKeys::Anonymous,
            d.path(),
            &stats,
        );
        let parked = crate::failpoint::wait_entries_at(ACKED, "", RECORDS as u64);
        let outcome = if ending == "cancelled" {
            // Dropped with every record parked: the writer gives up.
            tokio::select! {
                r = write => panic!("the write ended with every record parked: {:?}", r.err()),
                () = parked => {}
            }
            crate::failpoint::release_gate_at(ACKED, "");
            "cancelled"
        } else {
            let release = async {
                parked.await;
                crate::failpoint::release_gate_at(ACKED, "");
            };
            match futures_util::future::join(write, release).await.0 {
                Ok(()) => "written",
                Err(_) => "failed",
            }
        };
        let heap_peak = process_peak_bytes() - heap_before;
        (watch.finish(), heap_peak, outcome.to_owned())
    });
    drop(floor);
    crate::failpoint::disarm_at(ConvertedRecordWrite, &failing);
    rt.block_on(s.shutdown()).unwrap();
    (
        seen,
        u64::try_from(heap_peak).unwrap(),
        budget.peak(),
        budget.reserved(),
        outcome,
    )
}

const HANDOFF_CHILD: &str = "SKEG_TEST_KV_HANDOFF";

/// Past the sort's whole charge, which the writer holds meanwhile: a value
/// left uncovered for an instant cannot hide in its spare credit.
const HANDOFF_VALUE: usize = 24 << 20;

/// One record whose value is read and whose write's credit is then refused,
/// before anything is sent: the value stays covered until it is freed,
/// nothing reaches the destination, and nothing is held once it is closed.
/// Each ask for credit is refused in turn until the refused one is that
/// credit's growth by the value's record, after the value's read.
#[test]
fn a_value_read_then_its_write_refused_stays_covered_and_is_not_sent() {
    if std::env::var_os(HANDOFF_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["convert::kv_stream::tests::a_value_read_then_its_write_refused_stays_covered_and_is_not_sent", "--exact", "--nocapture", "--test-threads=1"])
            .env(HANDOFF_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let line = stdout
            .lines()
            .find_map(|l| l.split_once("KV-HANDOFF ").map(|(_, m)| m.to_owned()))
            .unwrap_or_else(|| panic!("no handoff refused\n{stdout}"));
        println!("KV-HANDOFF {line}");
        let field = |name: &str| -> u64 {
            line.split(' ')
                .find_map(|f| f.strip_prefix(&format!("{name}=")))
                .unwrap()
                .parse()
                .unwrap()
        };
        assert_eq!(field("deficit"), 0, "the value outlived its credit: {line}");
        assert_eq!(
            field("sent"),
            0,
            "a write sent after its credit was refused: {line}"
        );
        assert_eq!(field("reserved"), 0, "{line}");
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    let key = b"k-handoff".to_vec();
    rt.block_on(crate::convert::test_store::put(
        &data,
        0,
        &[(key.clone(), vec![7u8; HANDOFF_VALUE])],
    ));
    let locks = crate::convert::lock_reopened(&data).unwrap();
    let to_len = destination_key_len(&key, PrefixedKeys::Anonymous).unwrap();
    let first = kv_write_bytes(to_len, 0).unwrap();
    // The growth the write's credit asks once the value is read, its own
    // credit carried along.
    let growth = kv_write_bytes(to_len, HANDOFF_VALUE).unwrap() - HANDOFF_VALUE as u64 - first;
    for refuse in 0u64.. {
        let dest = crate::convert::create_destination(
            &locks,
            &d.path().join(format!("converted-{refuse}")),
        )
        .unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let s =
            ShardSet::open_for_conversion(dest.path(), 1, false, Arc::clone(&governor)).unwrap();
        // The worker's own startup is not the write's: watched only once it
        // serves.
        crate::shard::serving::wait(
            &[dest.path().join("shard-0")],
            std::time::Duration::from_secs(30),
        );
        let stats = KvStats::default();
        budget
            .asks()
            .refuse
            .store(refuse, std::sync::atomic::Ordering::Release);
        let (seen, r) = rt.block_on(async {
            let watch = ProcessWatch::arm(&governor);
            let r = write_kv(
                &s,
                &locks,
                &budget,
                PrefixedKeys::Anonymous,
                d.path(),
                &stats,
            )
            .await;
            (watch.finish(), r)
        });
        budget
            .asks()
            .refuse
            .store(u64::MAX, std::sync::atomic::Ordering::Release);
        rt.block_on(s.shutdown()).unwrap();
        match r {
            Ok(()) => {
                panic!("every ask up to {refuse} refused in turn, and none was the write's growth")
            }
            Err(WriteError::Refused(Refusal::Exceeds {
                what, requested, ..
            })) if what == "a converted record in flight" && requested == growth => {
                println!(
                    "KV-HANDOFF refuse={refuse} requested={requested} deficit={} sent={} reserved={}",
                    seen.deficit,
                    stats.records.load(std::sync::atomic::Ordering::Relaxed),
                    budget.reserved()
                );
                return;
            }
            Err(_) => {}
        }
    }
}
