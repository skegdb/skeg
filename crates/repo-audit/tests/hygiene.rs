// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Repository hygiene: every source file carries the license header.

use std::path::{Path, PathBuf};

/// Recursively collect `*.rs` files under `dir`, skipping `target/`.
fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// Every source file opens with the copyright notice and the SPDX identifier.
/// Vendored snapshots are excluded: they must stay byte-identical to their
/// origin. So are the fixtures that record how an old store was generated.
#[test]
fn every_source_file_carries_the_license() {
    const HEADER: &str =
        "// Copyright 2026 skeg contributors\n// SPDX-License-Identifier: Apache-2.0\n";

    let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir");
    let root = crates_dir.parent().expect("workspace root");
    let mut files = Vec::new();
    rs_files(crates_dir, &mut files);
    rs_files(&root.join("fuzz"), &mut files);
    files.retain(|p| !p.components().any(|c| c.as_os_str() == "fixtures"));
    assert!(
        files.len() > 400,
        "the scan found only {} files",
        files.len()
    );

    let missing: Vec<String> = files
        .iter()
        .filter(|f| !std::fs::read_to_string(f).is_ok_and(|s| s.starts_with(HEADER)))
        .map(|f| f.strip_prefix(root).unwrap_or(f).display().to_string())
        .collect();
    assert!(
        missing.is_empty(),
        "{} file(s) without the license header:\n{}",
        missing.len(),
        missing.join("\n")
    );
}
