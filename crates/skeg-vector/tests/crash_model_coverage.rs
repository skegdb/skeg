// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Coverage contract for the test-only persistence model.
//! Import the actual model: no duplicate implementation of its semantics.
#[path = "../src/vamana/crash_model.rs"]
mod crash_model;

use crash_model::{BLOCK, Initial, Op, explore};

#[test]
fn omitted_torn_prefixes_cannot_be_reported_as_exhaustive() {
    let initial = Initial {
        files: vec![("f".into(), 1, Vec::new())],
        dirs: vec![],
    };
    let trace = [Op::Write {
        ino: 1,
        off: 0,
        data: vec![7; 8 * BLOCK],
    }];
    let mut saw_one_block = false;
    let report = explore(&initial, &trace, 100_000, &mut |point, tree| {
        if point == 1 {
            let bytes = &tree.files["f"];
            if bytes.len() == 8 * BLOCK
                && bytes[..BLOCK].iter().all(|&b| b == 7)
                && bytes[BLOCK..].iter().all(|&b| b == 0)
            {
                saw_one_block = true;
            }
        }
        Ok(())
    });
    assert!(
        saw_one_block || !report.complete,
        "the model admits the one-block prefix: explore it or report incomplete; {report:?}"
    );
}

#[test]
fn a_complete_write_exploration_contains_exactly_the_declared_prefixes() {
    for len in [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 8 * BLOCK + 3] {
        let initial = Initial {
            files: vec![("f".into(), 1, Vec::new())],
            dirs: vec![],
        };
        let trace = [Op::Write {
            ino: 1,
            off: 0,
            data: vec![7; len],
        }];
        let mut observed = std::collections::BTreeSet::new();
        let report = explore(&initial, &trace, 1_000, &mut |point, tree| {
            if point == 1 {
                observed.insert(tree.files["f"].clone());
            }
            Ok(())
        });
        let mut expected = std::collections::BTreeSet::new();
        expected.insert(Vec::new());
        expected.insert(vec![7; len]);
        for prefix in (0..len).step_by(BLOCK) {
            let mut bytes = vec![0; len];
            bytes[..prefix].fill(7);
            expected.insert(bytes);
        }
        assert!(report.complete, "length {len}: {report:?}");
        assert_eq!(observed, expected, "length {len}");
    }
}

#[test]
fn replacing_a_name_does_not_redirect_an_old_open_handle() {
    let initial = Initial {
        files: vec![("f".into(), 1, b"old".to_vec())],
        dirs: vec![],
    };
    let trace = [
        Op::Create {
            dir: 0,
            name: "tmp".into(),
            ino: 2,
        },
        Op::Write {
            ino: 2,
            off: 0,
            data: b"new".to_vec(),
        },
        Op::SyncFile { ino: 2 },
        Op::Rename {
            dir: 0,
            from: "tmp".into(),
            to: "f".into(),
        },
        Op::SyncDir { ino: 0 },
        // The old handle is still open after its last name disappeared.
        Op::Write {
            ino: 1,
            off: 0,
            data: b"BAD".to_vec(),
        },
        Op::SyncFile { ino: 1 },
    ];
    let report = explore(&initial, &trace, 10_000, &mut |point, tree| {
        if point >= 5 && tree.files.get("f").map(Vec::as_slice) != Some(b"new") {
            return Err(format!("old handle changed the replacement: {tree:?}"));
        }
        Ok(())
    });
    assert!(report.complete, "{report:?}");
    assert!(report.violations.is_empty(), "{report:?}");
}

#[test]
fn zero_budget_checks_nothing_and_exact_budget_can_finish() {
    let initial = Initial {
        files: vec![],
        dirs: vec![],
    };
    let mut calls = 0;
    let zero = explore(&initial, &[], 0, &mut |_, _| {
        calls += 1;
        Ok(())
    });
    assert_eq!(calls, 0);
    assert_eq!(zero.work, 0);
    assert!(!zero.complete);
    let exact = explore(&initial, &[], 1, &mut |_, _| Ok(()));
    assert_eq!(exact.work, 1);
    assert_eq!(exact.states, 1);
    assert!(exact.complete, "{exact:?}");
}

#[test]
fn increasing_budget_preserves_observed_states_and_violations() {
    let initial = Initial {
        files: vec![],
        dirs: vec![],
    };
    let trace = [
        Op::Create {
            dir: 0,
            name: "a".into(),
            ino: 1,
        },
        Op::Create {
            dir: 0,
            name: "b".into(),
            ino: 2,
        },
    ];
    let mut previous = std::collections::HashSet::new();
    let mut previously_complete = false;
    for budget in [0, 1, 2, 3, 5, 10, 100] {
        let mut observed = std::collections::HashSet::new();
        let report = explore(&initial, &trace, budget, &mut |point, tree| {
            observed.insert((point, tree.clone()));
            if tree.files.contains_key("a") {
                Err("witness".into())
            } else {
                Ok(())
            }
        });
        assert!(
            previous.is_subset(&observed),
            "lost a state at budget {budget}"
        );
        if previously_complete {
            assert!(report.complete);
            assert_eq!(previous, observed);
        }
        let witness = observed
            .iter()
            .any(|(_, tree)| tree.files.contains_key("a"));
        assert_eq!(!report.violations.is_empty(), witness);
        assert!(report.work <= report.points * budget);
        previous = observed;
        previously_complete = report.complete;
    }
    assert!(previously_complete);
}
