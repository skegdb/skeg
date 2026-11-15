// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Offline: for a copy of a store, per vindex directory, how many run rows
//! repeat the base's `(id, version)` (a copy nothing needs) against how many
//! are newer versions or ids the base lacks (data). Read-only on a copy.
//!
//!   `SKEG_LAYERS_DIR`=<copy of a data dir> cargo test -p skeg-vector --test `layers_report` -- --ignored --nocapture
#![cfg(unix)]

use std::collections::HashMap;

use skeg_vector::DiskVamanaIndex;

#[test]
#[ignore = "needs SKEG_LAYERS_DIR"]
fn layers_of_a_store_copy() {
    let root =
        std::path::PathBuf::from(std::env::var("SKEG_LAYERS_DIR").expect("set SKEG_LAYERS_DIR"));
    let mut dirs: Vec<std::path::PathBuf> = walk(&root)
        .into_iter()
        .filter(|d| d.join("delta.log").exists())
        .collect();
    dirs.sort();
    for d in dirs {
        let idx = match DiskVamanaIndex::open(&d) {
            Ok(i) => i,
            Err(e) => {
                println!("{}: does not open: {e}", d.display());
                continue;
            }
        };
        let (base, runs, delta) = idx.layers_for_tests();
        let base: HashMap<u64, u64> = base.into_iter().collect();
        let (mut dup, mut newer, mut new_id, mut older) = (0, 0, 0, 0);
        for &(id, v) in runs.iter().flatten().chain(delta.iter()) {
            match base.get(&id) {
                Some(&b) if b == v => dup += 1,
                Some(&b) if v > b => newer += 1,
                Some(_) => older += 1,
                None => new_id += 1,
            }
        }
        println!(
            "{}: base {} runs {:?} delta {} | same version as the base {dup}, newer {newer}, ids the base lacks {new_id}, older {older}",
            d.strip_prefix(&root).unwrap_or(&d).display(),
            base.len(),
            runs.iter().map(Vec::len).collect::<Vec<_>>(),
            delta.len()
        );
    }
}

fn walk(p: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = vec![p.to_path_buf()];
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            if e.path().is_dir() {
                out.extend(walk(&e.path()));
            }
        }
    }
    out
}
