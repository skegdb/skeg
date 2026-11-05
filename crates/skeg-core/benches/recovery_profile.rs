// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a cold reopen spends its time: raw scan against the whole open.
//!
//! The scan reads every record off the segment; the open does that plus
//! building the index. Run both over one fixture to say which one the time
//! belongs to.
//!
//! `harness = false`, custom main, min-of-rounds ms.

use std::time::Instant;

use skeg_core::VLog;
use skeg_core::group_commit::Durability;
use tempfile::TempDir;

fn main() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let n = 100_000u32;
    let dir = TempDir::new().unwrap();
    let bytes = rt.block_on(async {
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0..n {
            v.set(
                format!("k:{i:08}").as_bytes(),
                b"value-bytes",
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        v.flush().await.unwrap();
        std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .map(|e| e.metadata().map_or(0, |m| m.len()))
            .sum::<u64>()
    });

    let mut scan_best = f64::MAX;
    let mut open_best = f64::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut seen = 0u64;
        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("seg") {
                continue;
            }
            let file = skeg_platform::PlatformFile::open(&path).unwrap();
            skeg_core::segment::scan_file(&file, |_, _| seen += 1).unwrap();
        }
        scan_best = scan_best.min(t0.elapsed().as_secs_f64() * 1e3);
        assert!(seen >= u64::from(n), "scanned {seen} records");

        let ms = rt.block_on(async {
            let t0 = Instant::now();
            let v = VLog::open(dir.path()).await.unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(v.len(), n as usize);
            ms
        });
        open_best = open_best.min(ms);
    }

    println!("cold reopen profile, {n} keys, {} bytes on disk", bytes);
    println!(
        "  raw scan   {scan_best:>10.1} ms  {:>8.3} us/key",
        scan_best * 1e3 / f64::from(n)
    );
    println!(
        "  full open  {open_best:>10.1} ms  {:>8.3} us/key",
        open_best * 1e3 / f64::from(n)
    );
}
