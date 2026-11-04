// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Caller work versus time pending on set_many. Diagnostic, not an I/O profiler.
use skeg_core::{group_commit::Durability, vlog::VLog};
use std::future::{Future, poll_fn};
use std::time::Instant;

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        println!("n,durability,round,total_ns,caller_poll_ns,polls");
        for n in [10, 100] {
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
                    let mut work = std::pin::pin!(store.set_many(&pairs, durability));
                    let mut poll_ns = 0;
                    let mut polls = 0;
                    let start = Instant::now();
                    poll_fn(|cx| {
                        let at = Instant::now();
                        let result = work.as_mut().poll(cx);
                        poll_ns += at.elapsed().as_nanos();
                        polls += 1;
                        result
                    })
                    .await
                    .unwrap();
                    let total = start.elapsed().as_nanos();
                    for key in &keys {
                        assert_eq!(
                            store.get(key).await.unwrap().as_deref(),
                            Some(value.as_slice())
                        );
                    }
                    if round >= 2 {
                        println!("{n},{label},{},{total},{poll_ns},{polls}", round - 2);
                    }
                }
            }
        }
    });
}
