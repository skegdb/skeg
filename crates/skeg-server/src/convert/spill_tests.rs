// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The conversion's spilling sorter: order among keys, what it holds against its
//! charge, and the records it refuses.

use super::*;
use crate::convert::budget::Budget;
use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};

const KIB: u64 = 1 << 10;
/// The largest record the tests' sorters admit, key and value together.
const MAX: u64 = 256;

fn records(n: usize, seed: u64) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut rng = crate::convert::test_store::Rng(seed);
    (0..n)
        .map(|i| {
            let x = rng.next();
            let key = (x % 5_000).to_be_bytes().to_vec();
            let value = vec![(i % 251) as u8; (x % 200) as usize];
            (key, value)
        })
        .collect()
}

/// Every record a merge lends, copied out.
fn drain(mut m: Merge) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    while let Some(r) = m.next() {
        let (k, v) = r.unwrap();
        out.push((k.to_vec(), v.to_vec()));
    }
    out
}

fn files_under(dir: &std::path::Path) -> usize {
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        n += if p.is_dir() { files_under(&p) } else { 1 };
    }
    n
}

fn for_each_run(dir: &std::path::Path, mut f: impl FnMut(&std::path::Path)) {
    fn walk(dir: &std::path::Path, f: &mut dyn FnMut(&std::path::Path)) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, f);
            } else {
                f(&p);
            }
        }
    }
    walk(dir, &mut f);
}

#[test]
fn sorts_by_key_and_keeps_push_order_among_equal_keys() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    // Small enough to spill many runs and compact them more than once.
    let mut s = Sorter::new(&b, dir.path(), 32 * KIB, MAX).unwrap();
    let input = records(20_000, 7);
    for (k, v) in &input {
        s.push(k, v).unwrap();
    }
    let mut want = input.clone();
    want.sort_by(|a, b| a.0.cmp(&b.0)); // stable: push order among equal keys
    assert_eq!(drain(s.finish().unwrap()), want);
}

#[test]
fn what_it_holds_stays_within_its_charge_whatever_the_corpus() {
    // One charge, ten and a hundred times the records - and with them
    // the runs: nothing it holds may grow with them.
    for n in [1_000usize, 10_000, 100_000] {
        let b = Budget::new(1 << 30).unwrap();
        let dir = tempfile::TempDir::new().unwrap();
        let input = records(n, 11);
        let before = live_bytes();
        reset_peak();
        let mut s = Sorter::new(&b, dir.path(), 16 * KIB, MAX).unwrap();
        for (k, v) in &input {
            s.push(k, v).unwrap();
        }
        let mut m = s.finish().unwrap();
        let mut seen = 0;
        while let Some(r) = m.next() {
            r.unwrap();
            seen += 1;
        }
        drop(m);
        assert_eq!(seen, n);
        let held = u64::try_from(peak_bytes() - before).unwrap();
        assert!(
            held <= 16 * KIB,
            "{n} records: the sorter held {held} B on a charge of {} B",
            16 * KIB
        );
        assert_eq!(b.reserved(), 0, "the charge outlived the merge");
    }
}

#[test]
fn a_charge_that_cannot_merge_two_runs_is_refused_when_the_sorter_is_made() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    assert!(matches!(
        Sorter::new(&b, dir.path(), KIB, 4 * KIB),
        Err(SpillError::Refused(Refusal::Exceeds { .. }))
    ));
    assert_eq!(b.reserved(), 0);
}

#[test]
fn a_record_larger_than_the_sorter_admits_is_refused_before_it_is_held() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let mut s = Sorter::new(&b, dir.path(), 4 * KIB, MAX).unwrap();
    let big = vec![1u8; (MAX + 1) as usize];
    match s.push(b"", &big) {
        Err(SpillError::Refused(r)) => assert!(r.to_string().contains("record"), "{r}"),
        other => panic!("{other:?}"),
    }
    s.push(b"a", b"1").unwrap();
    assert_eq!(
        drain(s.finish().unwrap()),
        vec![(b"a".to_vec(), b"1".to_vec())]
    );
}

#[test]
fn its_charge_comes_from_the_run_budget() {
    let b = Budget::new(10 * KIB).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let _held = b.charge("engine floor", 8 * KIB).unwrap();
    assert!(matches!(
        Sorter::new(&b, dir.path(), 4 * KIB, MAX),
        Err(SpillError::Refused(Refusal::Exceeds { .. }))
    ));
}

#[test]
fn two_sorters_in_one_directory_never_touch_each_others_runs() {
    // Interleaved, both spilling; one dropped half way.
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let mut first = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    let mut second = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    let (a, c) = (records(4_000, 3), records(4_000, 5));
    for ((ka, va), (kc, vc)) in a.iter().zip(&c) {
        first.push(ka, va).unwrap();
        second.push(kc, vc).unwrap();
    }
    let mut m = second.finish().unwrap();
    let _one = m.next().map(|r| r.map(|(k, v)| (k.to_vec(), v.to_vec())));
    drop(m);
    let mut want = a.clone();
    want.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(
        drain(first.finish().unwrap()),
        want,
        "the second sorter took the first's runs"
    );
}

#[test]
fn a_file_already_in_the_directory_is_left_as_it_was() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    // What the sorter would name its runs, and some other file.
    let names = [
        format!("sort-{}-1.run", std::process::id()),
        "other".to_owned(),
    ];
    for name in &names {
        std::fs::write(dir.path().join(name), b"not the sorter's").unwrap();
    }
    let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    for (k, v) in records(4_000, 9) {
        s.push(&k, &v).unwrap();
    }
    drop(s.finish().unwrap());
    for name in &names {
        assert_eq!(
            std::fs::read(dir.path().join(name)).unwrap(),
            b"not the sorter's",
            "{name}"
        );
    }
    assert_eq!(files_under(dir.path()), 2, "scratch left behind");
}

#[test]
fn its_scratch_is_gone_once_it_is_and_a_failed_cleanup_is_said() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    for (k, v) in records(5_000, 3) {
        s.push(&k, &v).unwrap();
    }
    assert!(
        files_under(dir.path()) > 0,
        "nothing spilled: the test proves nothing"
    );
    let mut m = s.finish().unwrap();
    let _first = m.next().map(|r| r.map(|(k, _)| k.len()));
    drop(m); // abandoned half way: an error path
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        0,
        "scratch left behind"
    );

    // The explicit close says when it could not remove what it made.
    let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    for (k, v) in records(5_000, 4) {
        s.push(&k, &v).unwrap();
    }
    let m = s.finish().unwrap();
    let own = std::fs::read_dir(dir.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    assert!(
        own.is_dir(),
        "the sorter's scratch is not its own directory"
    );
    let mut perms = std::fs::metadata(&own).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o500);
    std::fs::set_permissions(&own, perms.clone()).unwrap();
    let closed = m.close();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o700);
    std::fs::set_permissions(&own, perms).unwrap();
    assert!(
        closed.is_err(),
        "a cleanup that removed nothing reported success"
    );
}

#[test]
fn a_damaged_run_is_an_error_not_a_shorter_stream() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    for (k, v) in records(5_000, 5) {
        s.push(&k, &v).unwrap();
    }
    let mut m = s.finish().unwrap();
    for_each_run(dir.path(), |p| {
        let len = std::fs::metadata(p).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(p)
            .unwrap()
            .set_len(len / 2)
            .unwrap();
    });
    let mut failed = false;
    while let Some(r) = m.next() {
        if r.is_err() {
            failed = true;
            break;
        }
    }
    assert!(failed, "a truncated run read as the end of the data");
}

#[test]
fn a_run_naming_lengths_past_what_the_sorter_admits_is_refused_before_allocating() {
    // Lengths up to u32 from a file must not size an allocation.
    for (klen, vlen) in [
        (0u32, (MAX + 1) as u32),
        (MAX as u32, 1),
        (u32::MAX, u32::MAX),
        (0, u32::MAX),
    ] {
        let b = Budget::new(1 << 30).unwrap();
        let dir = tempfile::TempDir::new().unwrap();
        let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
        for (k, v) in records(5_000, 6) {
            s.push(&k, &v).unwrap();
        }
        // Rewritten before the merge opens them: a record whose tag and
        // lengths are well formed, past the cap.
        for_each_run(dir.path(), |p| {
            let mut forged = vec![TAG_RECORD];
            forged.extend_from_slice(&klen.to_le_bytes());
            forged.extend_from_slice(&vlen.to_le_bytes());
            forged.extend(std::iter::repeat_n(0u8, 512));
            let mut data = std::fs::read(p).unwrap();
            data.splice(0..0, forged);
            std::fs::write(p, data).unwrap();
        });
        let before = live_bytes();
        reset_peak();
        let refused = match s.finish() {
            Err(SpillError::Io(e)) => {
                assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{e}");
                true
            }
            Err(other) => panic!("{other:?}"),
            Ok(mut m) => {
                let mut refused = false;
                while let Some(r) = m.next() {
                    if let Err(e) = r {
                        assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{e}");
                        refused = true;
                        break;
                    }
                }
                refused
            }
        };
        let held = u64::try_from(peak_bytes() - before).unwrap();
        assert!(refused, "lengths {klen}+{vlen} were read as a record");
        assert!(held <= 8 * KIB, "lengths {klen}+{vlen}: {held} B allocated");
    }
}

#[test]
fn a_lent_record_is_inside_the_charge_until_the_next_one() {
    // What the merge hands out is its own output slot, in its charge;
    // the borrow ends before the merge can, so nothing outlives the credit.
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    for (k, v) in records(5_000, 8) {
        s.push(&k, &v).unwrap();
    }
    let mut m = s.finish().unwrap();
    let charge = b.reserved();
    let (k, v) = m.next().unwrap().unwrap();
    let lent = (k.len() + v.len()) as u64;
    assert!(b.reserved() >= lent, "the lent record is past the charge");
    assert!(b.reserved() <= charge, "lending a record grew the charge");
    drop(m);
    assert_eq!(b.reserved(), 0);
}

/// The last merge's charge follows what it can still hold: never below what
/// it holds, falling as records are lent and runs run out, and down to its
/// fixed part once the last record is gone - not the sort's whole charge
/// until it is closed. Records of one size, so what a head can hold is what
/// it holds; once in memory, once spilled.
#[test]
fn the_last_merge_charges_what_it_can_still_hold() {
    let record = |i: u64| {
        (
            (i * 7_919 % 100_003).to_be_bytes().to_vec(),
            vec![(i % 251) as u8; (MAX - 8) as usize],
        )
    };
    for (charge, n) in [(1 << 20, 1_000u64), (16 * KIB, 2_000)] {
        let b = Budget::new(1 << 30).unwrap();
        let dir = tempfile::TempDir::new().unwrap();
        let before = live_bytes();
        let mut s = Sorter::new(&b, dir.path(), charge, MAX).unwrap();
        let numbers = s.shape.fan_in as u64 * 16;
        for i in 0..n {
            let (k, v) = record(i);
            s.push(&k, &v).unwrap();
        }
        let mut m = s.finish().unwrap();
        let runs = m.readers.len() as u64;
        assert_eq!(runs > 0, charge == 16 * KIB, "charge {charge}: {runs} runs");
        let fixed = FIXED + numbers + runs * READER;
        let mut seen = 0u64;
        let mut last = b.reserved();
        loop {
            let held = u64::try_from(live_bytes() - before).unwrap();
            let now = b.reserved();
            assert!(
                now >= held,
                "charge {charge}, {seen} lent: {now} B charged, {held} B held"
            );
            assert!(
                now <= last,
                "charge {charge}, {seen} lent: the charge grew from {last} B to {now} B"
            );
            last = now;
            if seen == n / 2 {
                // Half lent: what is left, a record per run and one out, at most.
                let left = (n - seen) * MAX + (runs + 1) * (MAX + HELD) + fixed;
                let slots = if runs == 0 {
                    2 * n * std::mem::size_of::<Buffered>() as u64
                } else {
                    runs * BUF
                };
                assert!(
                    now <= left + slots,
                    "charge {charge}, half lent: {now} B charged for {} B",
                    left + slots
                );
            }
            match m.next() {
                Some(r) => {
                    r.unwrap();
                    seen += 1;
                }
                None => break,
            }
        }
        assert_eq!(seen, n);
        assert!(
            b.reserved() <= fixed,
            "charge {charge}: {} B still charged once all is lent, past its fixed {fixed} B",
            b.reserved()
        );
        m.close().unwrap();
        assert_eq!(b.reserved(), 0);
    }
}

#[test]
fn a_compaction_that_cannot_open_its_runs_leaves_them_to_the_cleanup() {
    // The list of runs is the cleanup's only record of what is on disk:
    // a merge that fails to open must not have taken it away - neither on
    // its first reader nor after opening some.
    for spoiled in [0usize, 1] {
        let b = Budget::new(1 << 30).unwrap();
        let dir = tempfile::TempDir::new().unwrap();
        let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
        let mut input = records(50_000, 13).into_iter();
        // Up to one run short of a compaction.
        while s.scratch.runs.len() < s.shape.fan_in - 1 {
            let (k, v) = input.next().unwrap();
            s.push(&k, &v).unwrap();
        }
        let victim = s.scratch.path(s.scratch.runs[spoiled]);
        let mut perms = std::fs::metadata(&victim).unwrap().permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o000);
        std::fs::set_permissions(&victim, perms).unwrap();
        let failed = loop {
            let (k, v) = input.next().expect("the compaction never came");
            if let Err(e) = s.push(&k, &v) {
                break e;
            }
        };
        assert!(matches!(failed, SpillError::Io(_)), "{failed:?}");
        drop(s);
        assert_eq!(
            files_under(dir.path()),
            0,
            "run {spoiled} spoiled: the cleanup lost runs it owned"
        );
    }
}

/// A crate of the real `spill.rs` with a budget of stand-ins, and `body` as a
/// function of it, compiled by rustc: its exit status and what it said.
fn compile_with_spill(body: &str) -> (bool, String) {
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(dir.path().join("spill.rs"), include_str!("spill.rs")).unwrap();
    std::fs::write(
        dir.path().join("budget.rs"),
        "#[derive(Debug, Clone, PartialEq, Eq)]\n\
         pub enum Refusal { Exceeds { what: String, requested: u64, reserved: u64, cap: u64 }, Overflow { what: String } }\n\
         #[derive(Debug)] pub struct Charge(pub u64);\n\
         impl Charge { pub fn bytes(&self) -> u64 { self.0 } pub fn resize(&mut self, bytes: u64) -> Result<(), Refusal> { self.0 = bytes; Ok(()) } }\n\
         pub struct Budget;\n\
         impl Budget { pub fn charge(&self, _what: &str, bytes: u64) -> Result<Charge, Refusal> { Ok(Charge(bytes)) } pub fn cap(&self) -> u64 { u64::MAX } pub fn reserved(&self) -> u64 { 0 } }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("lib.rs"),
        format!("#![allow(dead_code, unused)]\nmod budget;\nmod spill;\npub fn probe(budget: &budget::Budget, dir: &std::path::Path) {{\n{body}\n}}\n"),
    )
    .unwrap();
    let out =
        std::process::Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned()))
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit",
                "metadata",
                "-o",
            ])
            .arg(dir.path().join("out.rmeta"))
            .arg(dir.path().join("lib.rs"))
            .output()
            .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn a_lent_record_cannot_outlive_its_merge() {
    // Kept by the type: a record used after its merge (and the charge
    // it is in) is gone does not compile; used before, it does.
    let head = "let mut s = spill::Sorter::new(budget, dir, 1 << 20, 64).unwrap();\n\
                s.push(b\"k\", b\"v\").unwrap();\n\
                let mut m = s.finish().unwrap();\n\
                let row = m.next();\n";
    let (escaped, said) = compile_with_spill(&format!("{head}drop(m);\nlet _kept = row;"));
    assert!(!escaped, "a record outlived its merge and compiled");
    assert!(
        said.contains("E0505"),
        "refused for another reason:\n{said}"
    );
    let (twin, said) = compile_with_spill(&format!(
        "{head}let _used = row.map(|r| r.map(|(k, _)| k.len()));\ndrop(m);"
    ));
    assert!(
        twin,
        "the record used within its merge did not compile:\n{said}"
    );
}

/// The directory a sorter would take already there - another's, with
/// something in it: the sorter takes another, and what was there is left
/// as it was once the sorter is gone.
#[test]
fn a_scratch_directory_already_there_is_never_taken() {
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    // The next names this process's sorters would take - a range wide
    // enough that sorters of tests running alongside do not carry the
    // counter past it.
    let next = SORTERS.load(Ordering::Relaxed);
    let theirs: Vec<std::path::PathBuf> = (next..next + 256)
        .map(|n| dir.path().join(format!("sort-{}-{n}", std::process::id())))
        .collect();
    for d in &theirs {
        std::fs::create_dir(d).unwrap();
        std::fs::write(d.join("1.run"), b"not the sorter's").unwrap();
    }
    let mut s = Sorter::new(&b, dir.path(), 8 * KIB, MAX).unwrap();
    let input = records(4_000, 21);
    for (k, v) in &input {
        s.push(k, v).unwrap();
    }
    let mut want = input.clone();
    want.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(drain(s.finish().unwrap()), want);
    for d in &theirs {
        assert_eq!(
            std::fs::read(d.join("1.run")).unwrap(),
            b"not the sorter's",
            "{}",
            d.display()
        );
    }
    assert_eq!(
        files_under(dir.path()),
        theirs.len(),
        "scratch left behind, or another's taken away"
    );
}

/// A charge that holds the merge of one run and not two is refused when
/// the sorter is made - at the exact boundary, and nothing charged.
#[test]
fn a_charge_for_a_single_run_is_refused_at_its_boundary() {
    let max = MAX;
    // The charge at which the fan-in is exactly two, found from the shape.
    let two = (1..1u64 << 20)
        .find(|&c| shape(c, max).is_some_and(|s| s.fan_in == 2))
        .expect("a charge for two runs");
    assert!(
        shape(two - 1, max).is_none(),
        "one byte short of two runs is still admitted"
    );
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    assert!(matches!(
        Sorter::new(&b, dir.path(), two - 1, max),
        Err(SpillError::Refused(Refusal::Exceeds { .. }))
    ));
    assert_eq!(b.reserved(), 0);
    assert!(Sorter::new(&b, dir.path(), two, max).is_ok());
}

/// Corpora from none to many - in memory, one run, many runs and
/// compactions - merged exactly: sorted by key, equal keys in push order,
/// nothing lost, nothing twice.
#[test]
fn every_corpus_merges_exactly_whatever_its_size() {
    for (n, seed) in [
        (0usize, 1u64),
        (1, 2),
        (2, 3),
        (7, 4),
        (60, 5),
        (600, 6),
        (6_000, 7),
    ] {
        let b = Budget::new(1 << 30).unwrap();
        let dir = tempfile::TempDir::new().unwrap();
        let mut s = Sorter::new(&b, dir.path(), 4 * KIB, MAX).unwrap();
        // Few distinct keys: ties everywhere.
        let input: Vec<(Vec<u8>, Vec<u8>)> = records(n, seed)
            .into_iter()
            .map(|(k, v)| (vec![k[7] % 4], v))
            .collect();
        for (k, v) in &input {
            s.push(k, v).unwrap();
        }
        let mut want = input.clone();
        want.sort_by(|x, y| x.0.cmp(&y.0));
        assert_eq!(drain(s.finish().unwrap()), want, "{n} records");
        assert_eq!(b.reserved(), 0, "{n} records: credit left");
        assert_eq!(files_under(dir.path()), 0, "{n} records: scratch left");
    }
}

/// A run cut short at every byte - between records, inside one, inside
/// its lengths, before its end tag: the merge fails at some point, never
/// completes as if the data ended there.
#[test]
fn a_run_cut_at_any_byte_is_never_a_complete_merge() {
    let input: Vec<(Vec<u8>, Vec<u8>)> = records(400, 17)
        .into_iter()
        .map(|(k, v)| (k, v[..v.len().min(24)].to_vec()))
        .collect();
    // The runs a sorter of this charge leaves before its last merge.
    let sorter = |dir: &std::path::Path, b: &Budget| {
        let mut s = Sorter::new(b, dir, 4 * KIB, MAX).unwrap();
        for (k, v) in &input {
            s.push(k, v).unwrap();
        }
        s
    };
    let probe = tempfile::TempDir::new().unwrap();
    let b = Budget::new(1 << 30).unwrap();
    let s = sorter(probe.path(), &b);
    assert!(
        !s.scratch.runs.is_empty(),
        "nothing spilled: the test proves nothing"
    );
    let first = s.scratch.path(s.scratch.runs[0]);
    let len = std::fs::metadata(&first).unwrap().len();
    drop(s);
    for cut in 0..len {
        let dir = tempfile::TempDir::new().unwrap();
        let b = Budget::new(1 << 30).unwrap();
        let s = sorter(dir.path(), &b);
        let run = s.scratch.path(s.scratch.runs[0]);
        assert_eq!(
            std::fs::metadata(&run).unwrap().len(),
            len,
            "runs differ between sorters"
        );
        std::fs::OpenOptions::new()
            .write(true)
            .open(&run)
            .unwrap()
            .set_len(cut)
            .unwrap();
        let failed = match s.finish() {
            Err(_) => true,
            Ok(mut m) => {
                let mut failed = false;
                while let Some(r) = m.next() {
                    if r.is_err() {
                        failed = true;
                        break;
                    }
                }
                failed
            }
        };
        assert!(failed, "cut at byte {cut} of {len}: the merge completed");
        assert_eq!(b.reserved(), 0, "cut at byte {cut}: credit left");
        assert_eq!(
            files_under(dir.path()),
            0,
            "cut at byte {cut}: scratch left after the error"
        );
    }
}

/// Where the fixed part of the charge cannot hide them: records of
/// 4 KiB and tens of runs read at once - every reader's slots and the lent
/// record each past what the fixed part leaves over. At every record lent,
/// what the merge holds is inside what it is charged.
#[test]
fn every_reader_and_the_lent_record_are_charged_past_the_fixed_part() {
    const BIG: u64 = 4 * KIB;
    let b = Budget::new(1 << 30).unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    // A fan-in of about seventy: some sixty runs open at the last merge.
    let charge = 600 * KIB;
    let before = live_bytes();
    let mut s = Sorter::new(&b, dir.path(), charge, BIG).unwrap();
    let fan_in = s.shape.fan_in;
    let per_run = s.shape.allowance / BIG;
    let n = (fan_in as u64 - 8) * per_run;
    for i in 0..n {
        let key = (i * 7_919 % 1_000_003).to_be_bytes().to_vec();
        s.push(&key, &vec![(i % 251) as u8; (BIG - 8) as usize])
            .unwrap();
    }
    let mut m = s.finish().unwrap();
    let runs = m.readers.len();
    assert!(
        runs * (READER as usize) > FIXED as usize,
        "{runs} runs: the readers fit in the fixed part, the test proves nothing"
    );
    let mut seen = 0u64;
    loop {
        let held = u64::try_from(live_bytes() - before).unwrap();
        let now = b.reserved();
        assert!(
            now >= held,
            "{seen} lent of {n}, {runs} runs: {now} B charged, {held} B held"
        );
        match m.next() {
            Some(r) => {
                r.unwrap();
                seen += 1;
            }
            None => break,
        }
    }
    assert_eq!(seen, n);
    m.close().unwrap();
    assert_eq!(b.reserved(), 0);
}

const SORTER_DROP_CHILD: &str = "SKEG_SORTER_DROP_CHILD";

/// A sorter dropped with records in its buffer - as an error leaves it -
/// gives back its credit only once the records are freed: every thread of a
/// child of its own watched, within the credit at every allocation and every
/// release of it.
#[test]
fn a_sorter_dropped_with_records_lets_its_credit_go_last() {
    if std::env::var_os(SORTER_DROP_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::spill::tests::a_sorter_dropped_with_records_lets_its_credit_go_last",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(SORTER_DROP_CHILD, "1")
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
            .filter(|l| l.contains("SORTER-DROP "))
            .collect();
        assert_eq!(lines.len(), 1, "{stdout}");
        assert!(
            lines[0].contains(" held>0=true deficit=0 after=0"),
            "{}",
            lines[0]
        );
        return;
    }
    let b = Budget::new(1 << 30).unwrap();
    let governor = b.governor();
    let dir = tempfile::TempDir::new().unwrap();
    let records = records(100, 7);
    let (held, seen) = crate::convert::unrecorded(|| {
        let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
        let mut s = Sorter::new(&b, dir.path(), 32 * KIB, MAX).unwrap();
        for (k, v) in &records {
            s.push(k, v).unwrap();
        }
        let held = !s.buf.is_empty();
        drop(s);
        (held, watch.finish())
    });
    println!(
        "SORTER-DROP held>0={held} deficit={} after={}",
        seen.deficit,
        b.reserved()
    );
}

// ---- the quota of a phase's sorts ----

const MIB: u64 = 1 << 20;

fn refused_as(r: Result<u64, Refusal>, phase: &str) -> (u64, u64, u64) {
    match r {
        Err(Refusal::Exceeds {
            what,
            requested,
            reserved,
            cap,
        }) => {
            assert_eq!(what.to_string(), phase);
            (requested, reserved, cap)
        }
        other => panic!("not refused as exceeding: {other:?}"),
    }
}

#[test]
fn with_room_each_sort_gets_its_share_of_the_ceiling() {
    let budget = Budget::new(1 << 32).unwrap();
    assert_eq!(
        sort_quota(&budget, "the verdict's sorts", 16 * MIB, 3, 0, MAX),
        Ok(16 * MIB / 3)
    );
    assert_eq!(
        sort_quota(&budget, "the verdict's sorts", 16 * MIB, 2, 0, MAX),
        Ok(8 * MIB)
    );
    assert_eq!(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, 5 * MIB, MAX),
        Ok(16 * MIB)
    );
}

#[test]
fn what_is_held_and_what_the_phase_will_charge_lower_the_quota() {
    let budget = Budget::new(24 * MIB).unwrap();
    let _held = budget.charge("the destination's floor", 18 * MIB).unwrap();
    assert_eq!(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, 0, MAX),
        Ok(6 * MIB)
    );
    assert_eq!(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, MIB, MAX),
        Ok(5 * MIB)
    );
    assert_eq!(
        sort_quota(&budget, "the verdict's sorts", 16 * MIB, 3, MIB, MAX),
        Ok(5 * MIB / 3)
    );
}

#[test]
fn at_its_minimum_a_quota_runs_and_one_byte_under_it_is_refused_naming_the_phase() {
    let least = least_charge(MAX).unwrap();
    let others = 1000;
    let budget = Budget::new(2 * least + others).unwrap();
    assert_eq!(
        sort_quota(&budget, "the verdict's sorts", 16 * MIB, 2, others, MAX),
        Ok(least)
    );
    let budget = Budget::new(2 * least + others - 1).unwrap();
    let (requested, reserved, cap) = refused_as(
        sort_quota(&budget, "the verdict's sorts", 16 * MIB, 2, others, MAX),
        "the verdict's sorts",
    );
    assert_eq!(
        (requested, reserved, cap),
        (2 * least + others, 0, 2 * least + others - 1)
    );
}

#[test]
fn the_minimum_is_the_largest_records() {
    let least = least_charge(4 * KIB).unwrap();
    assert!(least > least_charge(MAX).unwrap());
    let budget = Budget::new(least - 1).unwrap();
    refused_as(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, 0, 4 * KIB),
        "the KV sort",
    );
    let budget = Budget::new(least).unwrap();
    assert_eq!(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, 0, 4 * KIB),
        Ok(least)
    );
}

#[test]
fn others_past_what_is_free_and_no_sorts_are_refused_never_wrapped() {
    let budget = Budget::new(MIB).unwrap();
    let _held = budget.charge("held", MIB / 2).unwrap();
    refused_as(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, MIB, MAX),
        "the KV sort",
    );
    assert!(matches!(
        sort_quota(&budget, "the KV sort", 16 * MIB, 0, 0, MAX),
        Err(Refusal::Overflow { .. })
    ));
    assert!(matches!(
        sort_quota(&budget, "the KV sort", 16 * MIB, 1, u64::MAX, MAX),
        Err(Refusal::Exceeds { .. } | Refusal::Overflow { .. })
    ));
}

/// A sorter set aside gives its charge back down to its run list, takes
/// another when it goes on, and merges what was pushed before and after in
/// the one order; a charge that cannot merge the runs it has is refused.
#[test]
fn a_parked_sorter_gives_its_charge_back_and_goes_on_within_another() {
    let d = tempfile::TempDir::new().unwrap();
    let budget = Budget::new(1 << 20).unwrap();
    let all = records(4_000, 11);
    let mut s = Sorter::new(&budget, d.path(), 64 * KIB, MAX).unwrap();
    for (k, v) in &all[..1_500] {
        s.push(k, v).unwrap();
    }
    s.park().unwrap();
    let parked = budget.reserved();
    assert!(parked < 4 * KIB, "a parked sorter still holds {parked} B");
    // Too small to merge the runs written at 64 KiB, with one more.
    let e = s.resume(least_charge(MAX).unwrap()).unwrap_err();
    assert!(
        matches!(e, SpillError::Refused(Refusal::Exceeds { .. })),
        "{e:?}"
    );
    assert_eq!(
        budget.reserved(),
        parked,
        "a refused resume changed the charge"
    );
    s.resume(48 * KIB).unwrap();
    assert_eq!(budget.reserved(), 48 * KIB);
    for (k, v) in &all[1_500..] {
        s.push(k, v).unwrap();
    }
    s.park().unwrap();
    s.resume(96 * KIB).unwrap();
    let mut expected: Vec<(usize, &(Vec<u8>, Vec<u8>))> = all.iter().enumerate().collect();
    expected.sort_by(|a, b| a.1.0.cmp(&b.1.0).then(a.0.cmp(&b.0)));
    let expected: Vec<(Vec<u8>, Vec<u8>)> = expected.into_iter().map(|(_, r)| r.clone()).collect();
    assert_eq!(drain(s.finish().unwrap()), expected);
    assert_eq!(budget.reserved(), 0);
}
