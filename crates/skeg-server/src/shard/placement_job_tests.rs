// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A placement job's training holds no more than the credit it took: the
//! samples at their capacity and the most the process allocates while the
//! k-means runs, against the job's own reservation, at two scales of rows.
//! Run in a child process of its own: the peak is the process's.

use super::ShardSet;
use crate::failpoint::PlacementFailpoint::{
    PlacementBeforeArbitration as BEFORE, PlacementTraining as TRAINING,
};

const WATCH_CHILD: &str = "SKEG_TEST_PLACEMENT_TRAINING_WATCH";
const DIM: usize = 16;

#[test]
fn a_training_s_working_set_is_inside_its_credit_at_both_scales() {
    if std::env::var_os(WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::placement_job_tests::a_training_s_working_set_is_inside_its_credit_at_both_scales",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let seen: Vec<&str> = stdout
            .lines()
            .filter_map(|l| l.split_once("TRAINING-WATCH ").map(|(_, m)| m))
            .collect();
        assert_eq!(
            seen.len(),
            2,
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for line in seen {
            assert!(line.contains(" deficit=0 "), "{line}");
        }
        return;
    }
    for rows in [600u64, 6000] {
        let (uncovered, grown, credit) = watched_training(rows);
        println!(
            "TRAINING-WATCH rows={rows} deficit={} grown={grown} credit={credit} uncovered={uncovered}",
            uncovered.max(0)
        );
    }
}

/// What the training's credit leaves unexplained: the samples at the
/// capacity charged plus the most the process allocated past what it held
/// while the training ran, minus the credit the job took. Positive is a
/// working set the credit did not cover.
fn watched_training(rows: u64) -> (i64, i64, i64) {
    use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let name = format!("{:032x}::watched-{rows}", 0xC07u128);
    let shards =
        ShardSet::open_mode_with_workers(dir.path(), 2, false, skeg_vector::QuantKind::Int8, 1)
            .unwrap();
    rt.block_on(async {
        shards
            .vindex_create_scoped(&name, DIM as u32, 4, 1)
            .await
            .unwrap();
        for id in 0..rows {
            let mut v = vec![0.1f32; DIM];
            v[(id % 2) as usize] = 1.0;
            v[2 + (id % 13) as usize] = (id % 7) as f32 / 7.0;
            shards
                .vset(&name, id, v, 0xC07, Some(u64::MAX), None)
                .await
                .unwrap();
        }
    });
    crate::failpoint::arm_gate_at(TRAINING, &name);
    crate::failpoint::arm_gate_at(BEFORE, &name);
    let before = shards.memory().reserved_bytes() as i64;
    let job = {
        let (s, n) = (shards.clone(), name.clone());
        rt.spawn(async move { s.train_router(&n, 0.25, 10).await })
    };
    rt.block_on(crate::failpoint::wait_reached(TRAINING, &name));
    let credit = shards.memory().reserved_bytes() as i64 - before;
    let held = process_live_bytes();
    process_reset_peak();
    crate::failpoint::release_gate_at(TRAINING, &name);
    rt.block_on(crate::failpoint::wait_reached(BEFORE, &name));
    let grown = (process_peak_bytes() - held) as i64;
    crate::failpoint::release_gate_at(BEFORE, &name);
    rt.block_on(job).unwrap().unwrap();
    rt.block_on(shards.shutdown()).unwrap();
    let samples = (4096 * 2 * DIM * std::mem::size_of::<f32>()) as i64;
    (samples + grown - credit, grown, credit)
}
