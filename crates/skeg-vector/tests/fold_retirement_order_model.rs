// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A hand-written protocol witness, not a trace of production I/O.
//! Both base slots already exist durably; only the new slot contains row x.
#[path = "../src/vamana/crash_model.rs"]
mod crash_model;

use crash_model::{Initial, Op, explore};

#[test]
fn retiring_a_run_requires_a_certified_base_pointer_in_this_model() {
    let initial = Initial {
        dirs: vec![("run-0".into(), 10)],
        files: vec![
            ("CURRENT".into(), 1, b"old".to_vec()),
            ("CURRENT.tmp".into(), 2, b"new".to_vec()),
            ("run-0/run.ok".into(), 11, b"ok".to_vec()),
        ],
    };
    for certify in [false, true] {
        let mut trace = vec![Op::Rename {
            dir: 0,
            from: "CURRENT.tmp".into(),
            to: "CURRENT".into(),
        }];
        if certify {
            trace.push(Op::SyncDir { ino: 0 });
        }
        trace.push(Op::Unlink {
            dir: 10,
            name: "run.ok".into(),
        });
        trace.push(Op::SyncDir { ino: 10 });
        let mut lost = false;
        let report = explore(&initial, &trace, 10_000, &mut |_, tree| {
            // The old base lacks x, and an unmarked run is not recovered.
            if tree.files.get("CURRENT").map(Vec::as_slice) == Some(b"old".as_slice())
                && !tree.files.contains_key("run-0/run.ok")
            {
                lost = true;
            }
            Ok(())
        });
        assert!(report.complete, "incomplete exploration: {report:?}");
        assert_eq!(lost, !certify, "root certification={certify}: {report:?}");
    }
}
