// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Regression contract for the IVF begin/build/finish handoff.
//! Run serially: descriptor observations are process-local.
#![cfg(unix)]

use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

fn fixture(dir: &Path) -> DiskVamanaIndex {
    let vectors = (0..64 * 8).map(|i| (i % 97) as f32 / 97.0).collect();
    VamanaIndex::build(vectors, (0..64).collect(), 8, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut index = DiskVamanaIndex::open(dir).unwrap();
    index.build_ivf(4, 2).unwrap().expect_clean();
    index
}

fn identity(path: &Path) -> (u64, u64) {
    let m = std::fs::metadata(path).unwrap();
    (m.dev(), m.ino())
}

fn open_handles(target: (u64, u64)) -> usize {
    // Enumerate descriptors without opening another handle to the target.
    // fstat observes the actual file, including one no longer linked by name.
    std::fs::read_dir("/dev/fd")
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().to_str().unwrap().parse::<i32>().ok())
        .filter(|&fd| {
            let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
            // SAFETY: fstat writes a valid stat on success; it does not own fd.
            if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } != 0 {
                return false;
            }
            // SAFETY: the successful fstat initialized the structure.
            let stat = unsafe { stat.assume_init() };
            // libc field widths differ across Unix targets (Darwin dev_t is
            // signed 32-bit, ino_t is already u64). Keep MetadataExt's u64
            // comparison on every target, allowing only redundant casts here.
            #[allow(clippy::unnecessary_cast)]
            let observed = (stat.st_dev as u64, stat.st_ino as u64);
            observed == target
        })
        .count()
}

#[test]
fn built_keeps_source_file_alive_until_consumed_or_dropped() {
    let tmp = tempfile::tempdir().unwrap();
    let index = fixture(tmp.path());
    let source = identity(&tmp.path().join("vectors.bin"));
    let job = index.ivf_begin(4, 2).unwrap().unwrap();
    drop(index);
    assert!(
        open_handles(source) > 0,
        "positive control: job must own source fd"
    );
    let built = job.build().unwrap();
    let retained = open_handles(source);
    drop(built);
    let released = open_handles(source);
    assert!(
        retained > 0,
        "IvfBuilt lost the source fd before ivf_finish; inode reuse is no longer prevented"
    );
    assert_eq!(released, 0, "dropping IvfBuilt leaked the source fd");
}

#[test]
fn stale_finish_rejects_without_touching_sidecar_even_at_same_cardinality() {
    for build_before_swap in [false, true] {
        for keep_current_sidecar in [false, true] {
            let tmp = tempfile::tempdir().unwrap();
            let mut index = fixture(tmp.path());
            let source = identity(&tmp.path().join("vectors.bin"));
            let job = index.ivf_begin(4, 2).unwrap().unwrap();
            let (job, built) = if build_before_swap {
                (None, Some(job.build().unwrap()))
            } else {
                (Some(job), None)
            };
            // Overwrite, not insert: the replacement keeps the row count.
            index.insert(7, &[0.25; 8]).unwrap();
            index.consolidate().unwrap().expect_clean();
            assert_eq!(index.len(), 64);
            // A rebuilt router is a valid sidecar for the replacement base.
            index.build_ivf(3, 2).unwrap().expect_clean();
            // The sidecar lives in the live base slot `g<CURRENT>`.
            let slot = std::fs::read_to_string(tmp.path().join("CURRENT")).unwrap();
            let path = tmp.path().join(format!("g{}", slot.trim())).join("ivf.bin");
            let bytes = std::fs::read(&path).unwrap();
            if !keep_current_sidecar {
                std::fs::remove_file(&path).unwrap();
            }
            let built = built.unwrap_or_else(|| job.unwrap().build().unwrap());
            let result = index.ivf_finish(built);
            assert!(
                result.is_err(),
                "stale finish accepted: early_build={build_before_swap}"
            );
            if keep_current_sidecar {
                assert_eq!(
                    std::fs::read(&path).unwrap(),
                    bytes,
                    "rejected job overwrote valid sidecar"
                );
            } else {
                assert!(!path.exists(), "rejected job created a sidecar");
            }
            assert_eq!(
                open_handles(source),
                0,
                "rejected job retained its old base fd"
            );
        }
    }
}

#[test]
fn unchanged_base_finish_succeeds_and_releases_job_handle() {
    let tmp = tempfile::tempdir().unwrap();
    let mut index = fixture(tmp.path());
    let source = identity(&tmp.path().join("vectors.bin"));
    let before = open_handles(source);
    let built = index.ivf_begin(4, 2).unwrap().unwrap().build().unwrap();
    index.ivf_finish(built).unwrap().expect_clean();
    assert_eq!(
        open_handles(source),
        before,
        "successful finish leaked a handle"
    );
    assert!(
        !std::fs::read(tmp.path().join("ivf.bin"))
            .unwrap()
            .is_empty()
    );
}
