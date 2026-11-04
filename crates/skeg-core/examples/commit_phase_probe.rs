// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a small batch's milliseconds go INSIDE the committer.
//!
//! The caller's side was measured first and came to 36-42 us of poll time out
//! of 9-10 ms, so the rest is between handing the batch over and being
//! answered. This splits that: grouping wait, write phase, sync phase, and
//! the acks, one line per flushed batch.
//!
//! Requires `--features commit-phases` and the shared-committer durability
//! model. Run in isolation: diagnostic rows are process-global, not tagged
//! by request. A per-file committer supplies no rows and fails the probe.
use skeg_core::commit_phases;
use skeg_core::{group_commit::Durability, vlog::VLog};
use std::time::Instant;

async fn collect_batch(
    mut read: impl FnMut() -> (Vec<commit_phases::Row>, u64),
    timeout: std::time::Duration,
) -> Result<Vec<commit_phases::Row>, &'static str> {
    // The committer publishes diagnostics AFTER sending the ack. Waiting
    // here is outside total_us and does not change the commit protocol.
    // This isolated probe issues exactly one entry, with no other writers.
    tokio::time::timeout(timeout, async {
        loop {
            let (rows, missed) = read();
            if missed != 0 {
                return Err("diagnostic rows were dropped: the recorder filled up");
            }
            if !rows.is_empty() {
                if rows.len() != 1 || rows[0].entries != 1 || rows[0].bytes == 0 {
                    return Err("ambiguous diagnostic: expected one nonempty single-entry batch");
                }
                return Ok(rows);
            }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await
    .map_err(|_| "missing diagnostic row: commit-phases instruments only the shared committer")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn an_ack_before_the_diagnostic_row_does_not_lose_the_sample() {
        let mut reads = 0;
        let rows = collect_batch(
            || {
                reads += 1;
                if reads == 1 {
                    (Vec::new(), 0)
                } else {
                    (
                        vec![commit_phases::Row {
                            entries: 1,
                            bytes: 512,
                            waited: Duration::ZERO,
                            write: Duration::ZERO,
                            sync: Duration::ZERO,
                            ack: Duration::ZERO,
                        }],
                        0,
                    )
                }
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert_eq!(
            rows.len(),
            1,
            "an acknowledged write is not a published diagnostic row"
        );
    }

    #[tokio::test]
    async fn an_uninstrumented_committer_is_not_a_successful_empty_measurement() {
        assert!(
            collect_batch(|| (Vec::new(), 0), Duration::from_millis(5))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn a_multi_entry_batch_is_not_attributed_to_this_single_entry_call() {
        let result = collect_batch(
            || {
                (
                    vec![commit_phases::Row {
                        entries: 2,
                        bytes: 512,
                        waited: Duration::ZERO,
                        write: Duration::ZERO,
                        sync: Duration::ZERO,
                        ack: Duration::ZERO,
                    }],
                    0,
                )
            },
            Duration::from_secs(2),
        )
        .await;
        assert!(result.is_err());
    }
}

fn main() {
    // The caller-side probe this follows used a current-thread runtime, so
    // that is the default here too; `SKEG_PHASE_THREADS` runs the same shape
    // on a worker pool, because the grouping timer is what a small batch
    // mostly waits for and a timer is not obviously flavour-independent.
    let threads: usize = std::env::var("SKEG_PHASE_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let rt = if threads == 0 {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    } else {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(threads)
            .enable_all()
            .build()
            .unwrap()
    };
    rt.block_on(async {
        println!(
            "n,durability,round,batch,entries,bytes,total_us,waited_us,write_us,sync_us,ack_us"
        );
        for n in [10usize, 100] {
            for round in 0..14 {
                for i in 0..2 {
                    let (label, durability) = if (round + i) % 2 == 0 {
                        ("relaxed", Durability::Relaxed)
                    } else {
                        ("kernel", Durability::Kernel)
                    };
                    let dir = tempfile::tempdir().unwrap();
                    let store = VLog::open(dir.path()).await.unwrap();
                    let keys: Vec<_> = (0..n).map(|i| format!("k{i:06}").into_bytes()).collect();
                    let value = [7u8; 512];
                    let pairs: Vec<_> = keys
                        .iter()
                        .map(|k| (k.as_slice(), value.as_slice()))
                        .collect();
                    // Anything the open itself committed is not this batch.
                    let _ = commit_phases::drain();
                    let start = Instant::now();
                    store.set_many(&pairs, durability).await.unwrap();
                    let total = start.elapsed().as_micros();
                    let rows =
                        collect_batch(commit_phases::drain, std::time::Duration::from_secs(2))
                            .await
                            .expect("incomplete commit-phase measurement");
                    for key in &keys {
                        assert_eq!(
                            store.get(key).await.unwrap().as_deref(),
                            Some(value.as_slice())
                        );
                    }
                    if round >= 2 {
                        for (at, row) in rows.iter().enumerate() {
                            println!(
                                "{n},{label},{},{at},{},{},{total},{},{},{},{}",
                                round - 2,
                                row.entries,
                                row.bytes,
                                row.waited.as_micros(),
                                row.write.as_micros(),
                                row.sync.as_micros(),
                                row.ack.as_micros(),
                            );
                        }
                    }
                }
            }
        }
    });
}
