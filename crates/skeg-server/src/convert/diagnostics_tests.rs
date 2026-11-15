// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The diagnostics against their contract: every occurrence counted by its
//! kind, the first examples kept in order and bounded, the rest only counted
//! - never formatted - and their memory inside the charge they take first.

use std::cell::Cell;

use super::*;
use crate::convert::budget::{Budget, Refusal};
use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};

fn roomy() -> std::sync::Arc<Budget> {
    Budget::new(1 << 30).unwrap()
}

/// Record `n` occurrences of `kind`, each rendered as its number.
fn record_n(d: &mut Diagnostics, kind: Undecided, n: u64) {
    for i in 0..n {
        d.record(kind, |w| write!(w, "occurrence {i}")).unwrap();
    }
}

#[test]
fn the_examples_stop_at_their_limit_and_the_counts_do_not() {
    for n in [0u64, 1, 63, 64, 65, 1000] {
        let b = roomy();
        let mut d = Diagnostics::new(&b).unwrap();
        record_n(&mut d, Undecided::RecordUnreached, n);
        let shown = n.min(EXAMPLES as u64);
        assert_eq!(d.total(), n, "{n}");
        assert_eq!(d.count(Undecided::RecordUnreached), n, "{n}");
        assert_eq!(d.examples().len() as u64, shown, "{n}");
        assert_eq!(d.omitted(), n - shown, "{n}");
        assert_eq!(d.is_empty(), n == 0, "{n}");
        // In the order they came.
        for (i, e) in d.examples().iter().enumerate() {
            assert_eq!(e, &format!("occurrence {i}"));
        }
    }
}

#[test]
fn a_discarded_occurrence_is_counted_and_never_formatted() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    let rendered = Cell::new(0u64);
    let kinds = [
        Undecided::RowOffShard,
        Undecided::OrphanBlob,
        Undecided::RecordUnreached,
    ];
    for i in 0..300_000u64 {
        let kind = kinds[(i % 3) as usize];
        d.record(kind, |w| {
            rendered.set(rendered.get() + 1);
            write!(w, "{kind:?} {i}")
        })
        .unwrap();
    }
    assert_eq!(
        rendered.get(),
        EXAMPLES as u64,
        "an occurrence past the examples was formatted"
    );
    assert_eq!(d.total(), 300_000);
    for k in kinds {
        assert_eq!(d.count(k), 100_000, "{k:?}");
    }
    assert_eq!(d.omitted(), 300_000 - EXAMPLES as u64);
}

#[test]
fn a_rare_kind_after_the_examples_are_full_is_still_counted_and_reported() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    record_n(&mut d, Undecided::RecordUnreached, EXAMPLES as u64);
    d.record(Undecided::ClearedBlobHeld, |w| w.write_str("rare"))
        .unwrap();
    assert_eq!(d.count(Undecided::ClearedBlobHeld), 1);
    assert!(d.examples().iter().all(|e| e != "rare"));
    let report = d.into_report();
    let lines = report.lines();
    assert!(
        lines
            .iter()
            .any(|l| l.contains(Undecided::ClearedBlobHeld.name()) && l.contains('1')),
        "{lines:?}"
    );
    assert!(lines.iter().any(|l| l == "and 1 more"), "{lines:?}");
    assert!(
        lines
            .iter()
            .any(|l| l == &format!("undecided in all: {}", EXAMPLES + 1)),
        "{lines:?}"
    );
}

#[test]
fn every_kind_is_reported_by_its_own_count() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    for (i, k) in Undecided::ALL.iter().enumerate() {
        record_n(&mut d, *k, i as u64 + 1);
    }
    let report = d.into_report();
    let lines = report.lines();
    for (i, k) in Undecided::ALL.iter().enumerate() {
        assert_eq!(report.count(*k), i as u64 + 1, "{k:?}");
        let want = format!("{}: {}", k.name(), i + 1);
        assert!(lines.contains(&want), "{want} missing from {lines:?}");
    }
    let names: std::collections::BTreeSet<&str> = Undecided::ALL.iter().map(|k| k.name()).collect();
    assert_eq!(names.len(), Undecided::ALL.len(), "two kinds share a name");
}

#[test]
fn a_long_example_is_cut_at_its_limit_on_a_character_and_says_so() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    // Three-byte characters, so the limit falls inside one.
    let long: String = std::iter::repeat_n('€', EXAMPLE_BYTES).collect();
    d.record(Undecided::RecordUnreached, |w| w.write_str(&long))
        .unwrap();
    let e = &d.examples()[0];
    assert!(e.len() <= EXAMPLE_BYTES, "{} bytes", e.len());
    assert!(e.ends_with(TRUNCATED), "{e}");
    assert!(e.trim_end_matches(TRUNCATED).chars().all(|c| c == '€'));
    // One that fits is whole and unmarked.
    d.record(Undecided::RecordUnreached, |w| w.write_str("short"))
        .unwrap();
    assert_eq!(d.examples()[1], "short");
}

#[test]
fn bytes_are_written_escaped_whatever_they_hold() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    let key = [b'k', b'-', 0xff, 0x00, b'\n', 0xc3];
    d.record(Undecided::RecordUnreached, |w| escaped(w, &key))
        .unwrap();
    assert_eq!(d.examples()[0], "k-\\xff\\x00\\x0a\\xc3");
    let wide = vec![0xfeu8; 4 * EXAMPLE_BYTES];
    d.record(Undecided::RecordUnreached, |w| escaped(w, &wide))
        .unwrap();
    assert!(d.examples()[1].len() <= EXAMPLE_BYTES && d.examples()[1].ends_with(TRUNCATED));
}

#[test]
fn a_count_that_would_wrap_is_refused_and_changes_nothing() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    d.record(Undecided::OrphanBlob, |w| w.write_str("one"))
        .unwrap();
    d.set_count_for_test(Undecided::OrphanBlob, u64::MAX);
    match d.record(Undecided::OrphanBlob, |w| w.write_str("two")) {
        Err(Refusal::Overflow { .. }) => {}
        other => panic!("{other:?}"),
    }
    assert_eq!(d.count(Undecided::OrphanBlob), u64::MAX);
    assert_eq!(d.examples().len(), 1);
    // The total, too.
    let mut d = Diagnostics::new(&b).unwrap();
    d.set_total_for_test(u64::MAX);
    assert!(matches!(
        d.record(Undecided::RowOffShard, |w| w.write_str("x")),
        Err(Refusal::Overflow { .. })
    ));
    assert_eq!(d.count(Undecided::RowOffShard), 0);
}

#[test]
fn a_budget_that_cannot_hold_the_diagnostics_refuses_them_before_anything_is_made() {
    let b = Budget::new(DIAGNOSTICS_BYTES - 1).unwrap();
    let before = live_bytes();
    reset_peak();
    let made = Diagnostics::new(&b);
    let held = u64::try_from(peak_bytes() - before).unwrap();
    assert!(
        matches!(made, Err(Refusal::Exceeds { .. })),
        "{:?}",
        made.as_ref().err()
    );
    assert_eq!(b.reserved(), 0);
    assert!(held < 1024, "{held} B made for refused diagnostics");
    let b = Budget::new(DIAGNOSTICS_BYTES).unwrap();
    assert!(Diagnostics::new(&b).is_ok());
}

#[test]
fn what_the_diagnostics_hold_is_inside_their_charge() {
    let b = roomy();
    let before = live_bytes();
    reset_peak();
    {
        let mut d = Diagnostics::new(&b).unwrap();
        assert_eq!(b.reserved(), DIAGNOSTICS_BYTES);
        let long = "x".repeat(4 * EXAMPLE_BYTES);
        for i in 0..10_000u64 {
            d.record(
                Undecided::ALL[(i % Undecided::ALL.len() as u64) as usize],
                |w| w.write_str(&long),
            )
            .unwrap();
        }
    }
    // The test's own string is outside: measured with it.
    let held = u64::try_from(peak_bytes() - before).unwrap();
    assert!(
        held <= DIAGNOSTICS_BYTES + 4 * EXAMPLE_BYTES as u64,
        "{held} B held on a charge of {DIAGNOSTICS_BYTES} B"
    );
    assert_eq!(b.reserved(), 0);
}

/// The report made from the diagnostics: the examples moved into it, its
/// summary inside the same charge, and all of it gone with the report.
#[test]
fn the_report_is_made_and_released_inside_the_charge() {
    let b = roomy();
    let before = live_bytes();
    reset_peak();
    let mut d = Diagnostics::new(&b).unwrap();
    for i in 0..1000u64 {
        d.record(
            Undecided::ALL[(i % Undecided::ALL.len() as u64) as usize],
            |w| {
                for _ in 0..200 {
                    w.write_str("xxxxx")?;
                }
                Ok(())
            },
        )
        .unwrap();
    }
    let report = d.into_report();
    assert_eq!(report.total(), 1000);
    assert_eq!(report.lines().len(), EXAMPLES + SUMMARY_LINES);
    assert_eq!(
        b.reserved(),
        DIAGNOSTICS_BYTES,
        "the charge left the report"
    );
    let held = u64::try_from(peak_bytes() - before).unwrap();
    assert!(
        held <= DIAGNOSTICS_BYTES,
        "{held} B held on a charge of {DIAGNOSTICS_BYTES} B"
    );
    drop(report);
    assert_eq!(b.reserved(), 0);
    assert_eq!(live_bytes(), before, "the report left something behind");
}

/// Every summary line whole, the largest counts included.
#[test]
fn every_summary_line_fits_whole() {
    let b = roomy();
    let mut d = Diagnostics::new(&b).unwrap();
    for k in Undecided::ALL {
        d.set_count_for_test(k, u64::MAX);
    }
    d.set_total_for_test(u64::MAX);
    let report = d.into_report();
    assert_eq!(report.lines().len(), SUMMARY_LINES);
    for line in report.lines() {
        assert!(
            !line.ends_with(TRUNCATED) && line.len() <= SUMMARY_LINE_BYTES,
            "{line}"
        );
    }
    assert!(
        report
            .lines()
            .contains(&format!("undecided in all: {}", u64::MAX))
    );
}

const WATCH_CHILD: &str = "SKEG_TEST_DIAGNOSTICS_WATCH_CHILD";

/// Recording, reporting and letting the report go, every thread watched
/// against the charge in a child of its own: the lines freed before the
/// charge, and nothing outside it at any instant.
#[test]
fn the_report_holds_nothing_past_its_charge_at_any_instant() {
    if std::env::var_os(WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["convert::diagnostics::tests::the_report_holds_nothing_past_its_charge_at_any_instant", "--exact", "--nocapture", "--test-threads=1"])
            .env(WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("DIAGNOSTICS-WATCH"))
            .collect();
        assert_eq!(lines.len(), 1, "{stdout}");
        assert!(
            lines[0].ends_with("DIAGNOSTICS-WATCH deficit=0 reserved=0"),
            "{}",
            lines[0]
        );
        return;
    }
    let b = roomy();
    let governor = b.governor();
    let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
    {
        let mut d = Diagnostics::new(&b).unwrap();
        for i in 0..1000u64 {
            d.record(
                Undecided::ALL[(i % Undecided::ALL.len() as u64) as usize],
                |w| write!(w, "{i:>1000}"),
            )
            .unwrap();
        }
        let report = d.into_report();
        assert_eq!(report.total(), 1000);
    }
    let seen = watch.finish();
    println!(
        "DIAGNOSTICS-WATCH deficit={} reserved={}",
        seen.deficit,
        b.reserved()
    );
}

/// The outcome a run hands back keeps the examples, each kind's count and
/// the total apart, at and past the examples' limit, over two kinds.
#[test]
fn the_outcome_keeps_examples_kinds_and_total_apart() {
    for (unreached, orphans) in [
        (0u64, 1u64),
        (3, 2),
        (EXAMPLES as u64, 0),
        (EXAMPLES as u64 - 1, 2),
        (70, 3),
    ] {
        let b = roomy();
        let mut d = Diagnostics::new(&b).unwrap();
        record_n(&mut d, Undecided::RecordUnreached, unreached);
        record_n(&mut d, Undecided::OrphanBlob, orphans);
        let n = d.into_report().into_not_decided();
        let total = unreached + orphans;
        assert_eq!(n.total, total, "{unreached}+{orphans}");
        assert_eq!(
            n.examples.len() as u64,
            total.min(EXAMPLES as u64),
            "{unreached}+{orphans}"
        );
        assert!(
            n.examples.iter().all(|e| e.starts_with("occurrence ")),
            "a summary line among the examples: {n:?}"
        );
        let kinds: Vec<_> = [
            (Undecided::OrphanBlob, orphans),
            (Undecided::RecordUnreached, unreached),
        ]
        .into_iter()
        .filter(|(_, c)| *c > 0)
        .map(|(k, c)| (k.name(), c))
        .collect();
        assert_eq!(n.kinds, kinds, "{unreached}+{orphans}");
    }
}

/// What a terminal shows: at most twenty examples, the omitted number
/// against the total - not against the examples kept - and each kind.
#[test]
fn the_terminal_shows_twenty_examples_and_how_many_more() {
    for total in [1u64, 19, 20, 21, EXAMPLES as u64, EXAMPLES as u64 + 1, 1000] {
        let b = roomy();
        let mut d = Diagnostics::new(&b).unwrap();
        record_n(&mut d, Undecided::RecordUnreached, total - 1);
        record_n(&mut d, Undecided::ClearedBlobHeld, 1);
        let lines = d.into_report().into_not_decided().summary(20);
        let shown = total.min(20);
        assert_eq!(
            lines
                .iter()
                .filter(|l| l.starts_with("not decided: "))
                .count() as u64,
            shown,
            "{total}: {lines:?}"
        );
        let more: Vec<_> = lines
            .iter()
            .filter(|l| l.contains(" more not decided"))
            .collect();
        if total > shown {
            assert_eq!(
                more,
                [&format!("... and {} more not decided", total - shown)],
                "{total}"
            );
        } else {
            assert!(more.is_empty(), "{total}: {lines:?}");
        }
        let kinds: Vec<_> = lines
            .iter()
            .filter(|l| !l.starts_with("not decided: ") && !l.starts_with("... and "))
            .cloned()
            .collect();
        let mut want = vec![
            format!("{}: {}", Undecided::RecordUnreached.name(), total - 1),
            format!("{}: 1", Undecided::ClearedBlobHeld.name()),
        ];
        want.retain(|l| !l.ends_with(": 0"));
        assert_eq!(kinds, want, "{total}");
    }
    let listed = crate::convert::NotDecided::listed(vec!["a".into(), "b".into()]);
    assert_eq!(listed.total, 2);
    assert_eq!(listed.summary(20), ["not decided: a", "not decided: b"]);
    assert_eq!(
        listed.summary(1),
        ["not decided: a", "... and 1 more not decided"]
    );
}
