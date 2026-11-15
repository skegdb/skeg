// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The payload index's accounting against the walk it must equal, after
//! every step of seeded traces, and the work it costs: a getter walks
//! nothing, an update adjusts only what it touches.
use super::*;

fn reset() {
    ACCOUNTING_WORK.with(|w| w.set((0, 0)));
}

fn work() -> (u64, u64) {
    ACCOUNTING_WORK.with(std::cell::Cell::get)
}

/// A small xorshift: the traces are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Up to three pairs over three fields: `Int`, empty, shared and
    /// distinct keywords, and now and then a pair repeated.
    fn pairs(&mut self) -> Vec<(String, Value)> {
        let mut out: Vec<(String, Value)> = Vec::new();
        for _ in 0..self.next() % 4 {
            if let Some(last) = out.last().filter(|_| self.next() % 4 == 0) {
                out.push(last.clone());
                continue;
            }
            let field = ["a", "b", "cc"][(self.next() % 3) as usize].to_owned();
            let value = match self.next() % 4 {
                0 => Value::Int((self.next() % 3) as i64),
                1 => Value::Keyword(String::new()),
                2 => Value::Keyword(format!("k{}", self.next() % 5)),
                _ => Value::Keyword("shared".into()),
            };
            out.push((field, value));
        }
        out
    }
}

fn agrees(idx: &PayloadIndex, seed: u64, step: usize, what: &str) {
    assert_eq!(
        idx.memory_bytes(),
        idx.memory_bytes_walked(),
        "the totals drifted from the walk: seed {seed}, step {step}, {what}"
    );
}

/// Inserts, overwrites, removes and repeated pairs on an index of 40 ids;
/// twice a persist and an overlay on what was written, each followed by a
/// withdraw of a third of the file's ids and further edits.
#[test]
fn traces_match_the_walk_after_every_step() {
    for seed in 1..=8u64 {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = PayloadIndex::default();
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        for step in 0..400usize {
            let what = if r.next() % 10 < 7 {
                let (id, pairs) = (r.next() % 40, r.pairs());
                let what = format!("upsert {id} {pairs:?}");
                idx.upsert(id, pairs);
                what
            } else {
                let id = r.next() % 40;
                idx.remove(id);
                format!("remove {id}")
            };
            agrees(&idx, seed, step, &what);
            if step == 150 || step == 300 {
                let stamp = (step as u64, 0);
                idx.persist(dir.path(), stamp, 7).unwrap();
                let disk = crate::payload_disk::DiskPostings::open(dir.path(), stamp, 7)
                    .expect("the persisted file opens");
                idx = PayloadIndex::from_disk(disk);
                agrees(&idx, seed, step, "from_disk");
            }
            if step == 200 || step == 350 {
                let live = |id: u64| id % 3 != 0;
                let n = idx.disk_ids_not_in(live);
                idx.withdraw_disk_ids_not_in(live, n);
                agrees(&idx, seed, step, "withdraw");
            }
        }
    }
}

/// An overlay reports the file's directory as heap and its postings as
/// mapped, apart from the delta written over it.
#[test]
fn a_disk_overlay_reports_mapped_apart_from_heap() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut idx = PayloadIndex::default();
    for id in 0..100u64 {
        idx.upsert(id, vec![("tag".into(), Value::Keyword(format!("v{id}")))]);
    }
    idx.persist(dir.path(), (1, 0), 7).unwrap();
    let disk = crate::payload_disk::DiskPostings::open(dir.path(), (1, 0), 7).unwrap();
    let (directory, mapped) = (disk.directory_heap_walked(), disk.mapped_len());
    let mut idx = PayloadIndex::from_disk(disk);
    assert_eq!(
        idx.memory_bytes(),
        (directory, mapped, 0),
        "a fresh overlay reports other than its file"
    );
    idx.upsert(7, vec![("tag".into(), Value::Int(1))]);
    let (d, m, delta) = idx.memory_bytes();
    assert_eq!(
        (d, m),
        (directory, mapped),
        "a write moved the file's share"
    );
    assert!(delta > 0, "a write over the file reported no delta");
}

/// N upserts of new ids, the heap read after each as the rebuild's
/// admission reads it: one set term and one text per upsert, nothing walked.
#[test]
fn n_upserts_account_linearly() {
    const N: u64 = 4000;
    let mut idx = PayloadIndex::default();
    reset();
    for id in 0..N {
        idx.upsert(id, vec![("tag".into(), Value::Keyword(format!("v{id}")))]);
        let _ = idx.payload_heap_bytes();
    }
    let (calls, units) = work();
    assert_eq!(calls, N, "fixture: one read per upsert");
    assert!(
        units <= 2 * N + 8,
        "the accounting work grew past its linear bound: {units} for {N} upserts"
    );
}

/// Reading the accounting of a large index walks none of it.
#[test]
fn a_getter_walks_nothing() {
    let mut idx = PayloadIndex::default();
    for id in 0..4000u64 {
        idx.upsert(id, vec![("tag".into(), Value::Keyword(format!("v{id}")))]);
    }
    reset();
    let _ = idx.memory_bytes();
    let (calls, units) = work();
    assert_eq!(calls, 1, "fixture: one read");
    assert_eq!(
        units, 0,
        "the accounting work grew past its linear bound: a read walked {units} entries"
    );
}
