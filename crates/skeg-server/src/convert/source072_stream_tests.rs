// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The streamed readers against the whole-file decoders: the same rows,
//! versions and records in the same order, or the same defect.

use std::path::{Path, PathBuf};

use super::*;
use crate::convert::budget::Budget;
use crate::convert::fold::Fact;
use crate::convert::test_store;
use crate::convert::test_store::Rng;
use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};

const DIM: u32 = 4;

/// A store of one index, one shard, its base of `rows` rows.
fn store(rows: u64) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let shard: Vec<(u64, Vec<f32>)> = (0..rows)
        .map(|i| (i * 3 + 1, vec![i as f32; DIM as usize]))
        .collect();
    test_store::write(
        d.path(),
        1,
        &[test_store::Index {
            name: "docs",
            dim: DIM,
            shards: vec![shard],
        }],
    );
    d
}

fn seg_dir() -> PathBuf {
    PathBuf::from("shard-0/vindex-docs")
}

/// What the whole-file decoders make of the segment.
fn decoded(root: &Path) -> Result<(Vec<u64>, Vec<u64>), Defect> {
    let dir = seg_dir();
    let read = |name: &str| std::fs::read(root.join(&dir).join(name)).ok();
    let (Some(graph), Some(vectors)) = (read(GRAPH), read(VECTORS)) else {
        let missing = if read(GRAPH).is_none() {
            GRAPH
        } else {
            VECTORS
        };
        return Err(defect(
            &dir.join(missing),
            None,
            DefectKind::MissingFile,
            "a segment always has it",
        ));
    };
    let base = decode_base(&dir.join(GRAPH), &graph, &dir.join(VECTORS), &vectors)?;
    let base = with_versions(base, &dir.join(VERSIONS), read(VERSIONS).as_deref())?;
    Ok((base.rows.iter().map(|(id, _)| *id).collect(), base.versions))
}

/// What the streamed reader makes of it.
fn streamed(root: &Path) -> Result<(Vec<u64>, Vec<u64>), Defect> {
    let locks = crate::convert::lock_source(root).unwrap();
    let mut defects = Defects::default();
    let mut rows = Vec::new();
    let budget = Budget::new(1 << 20).unwrap();
    let shape = segment_facts(
        &locks,
        &seg_dir(),
        None,
        &budget,
        64,
        &mut defects,
        |id, row, f| {
            let Fact::Row {
                run: None,
                row: r,
                version,
            } = f
            else {
                panic!("{f:?}")
            };
            assert_eq!(r, row);
            rows.push((id, version));
            Ok(())
        },
    )
    .unwrap();
    if let Some(s) = shape {
        assert!(defects.is_empty());
        assert_eq!(s.rows, rows.len() as u64);
        Ok(rows.into_iter().unzip())
    } else {
        assert_eq!(defects.len(), 1, "{defects:?}");
        assert!(rows.is_empty(), "rows emitted before a defect: {rows:?}");
        Err(defects[0].clone())
    }
}

fn file(root: &Path, name: &str) -> PathBuf {
    root.join(seg_dir()).join(name)
}

fn patch(p: &Path, at: usize, bytes: &[u8]) {
    let mut b = std::fs::read(p).unwrap();
    b[at..at + bytes.len()].copy_from_slice(bytes);
    std::fs::write(p, b).unwrap();
}

#[test]
fn a_segment_streams_as_it_decodes_intact_and_damaged() {
    let cases: Vec<(&str, Box<dyn Fn(&Path)>)> = vec![
        ("intact", Box::new(|_: &Path| {})),
        (
            "versions",
            Box::new(|r: &Path| {
                let v: Vec<u8> = (0..300u64)
                    .flat_map(|i| (i * 7 % 13).to_le_bytes())
                    .collect();
                std::fs::write(file(r, VERSIONS), v).unwrap();
            }),
        ),
        (
            "versions too short",
            Box::new(|r: &Path| std::fs::write(file(r, VERSIONS), vec![0u8; 300 * 8 - 1]).unwrap()),
        ),
        (
            "graph magic",
            Box::new(|r: &Path| patch(&file(r, GRAPH), 0, b"XXXX")),
        ),
        (
            "vectors version",
            Box::new(|r: &Path| patch(&file(r, VECTORS), 4, &2u32.to_le_bytes())),
        ),
        (
            "dim zero",
            Box::new(|r: &Path| patch(&file(r, GRAPH), 12, &0u32.to_le_bytes())),
        ),
        (
            "dims disagree",
            Box::new(|r: &Path| patch(&file(r, VECTORS), 12, &(DIM + 1).to_le_bytes())),
        ),
        (
            "counts disagree",
            Box::new(|r: &Path| patch(&file(r, VECTORS), 8, &299u32.to_le_bytes())),
        ),
        (
            "graph short",
            Box::new(|r: &Path| {
                let p = file(r, GRAPH);
                let len = std::fs::metadata(&p).unwrap().len();
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(&p)
                    .unwrap()
                    .set_len(len - 1)
                    .unwrap();
            }),
        ),
        (
            "vectors long",
            Box::new(|r: &Path| {
                let p = file(r, VECTORS);
                let mut b = std::fs::read(&p).unwrap();
                b.push(0);
                std::fs::write(&p, b).unwrap();
            }),
        ),
        (
            "graph header cut",
            Box::new(|r: &Path| {
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(file(r, GRAPH))
                    .unwrap()
                    .set_len(10)
                    .unwrap();
            }),
        ),
        (
            "vectors missing",
            Box::new(|r: &Path| std::fs::remove_file(file(r, VECTORS)).unwrap()),
        ),
        (
            "graph missing",
            Box::new(|r: &Path| std::fs::remove_file(file(r, GRAPH)).unwrap()),
        ),
    ];
    for (what, damage) in cases {
        let d = store(300);
        damage(d.path());
        let (old, new) = (decoded(d.path()), streamed(d.path()));
        assert_eq!(new, old, "{what}");
    }
}

#[test]
fn a_duplicate_id_streams_as_two_rows_for_the_grouping_to_refuse() {
    let d = store(10);
    // Row 4 takes row 2's id.
    let id = u64::from_le_bytes(
        std::fs::read(file(d.path(), GRAPH)).unwrap()[64 + 2 * 8..64 + 3 * 8]
            .try_into()
            .unwrap(),
    );
    patch(&file(d.path(), GRAPH), 64 + 4 * 8, &id.to_le_bytes());
    assert!(matches!(
        decoded(d.path()),
        Err(Defect {
            kind: DefectKind::DuplicateBaseId,
            ..
        })
    ));
    let (ids, _) = streamed(d.path()).unwrap();
    assert_eq!(ids.iter().filter(|i| **i == id).count(), 2);
}

fn encode_log(rng: &mut Rng, format: WalFormat, n: usize) -> Vec<u8> {
    let mut b = match format {
        WalFormat::V1 => Vec::new(),
        WalFormat::V2 => WAL_V2_HEADER.to_vec(),
        WalFormat::V3 => WAL_V3_HEADER.to_vec(),
    };
    for _ in 0..n {
        let mut rec = Vec::new();
        let insert = rng.below(3) != 0;
        rec.push(if insert { WAL_INSERT } else { WAL_DELETE });
        rec.extend_from_slice(&rng.below(50).to_le_bytes());
        if format == WalFormat::V3 {
            rec.extend_from_slice(&rng.below(9).to_le_bytes());
        }
        if insert {
            if format == WalFormat::V3 {
                match rng.below(3) {
                    0 => rec.push(WAL_REF_UNCHANGED),
                    1 => rec.push(WAL_REF_CLEARED),
                    _ => {
                        rec.push(WAL_REF_BLOB);
                        rec.extend_from_slice(&rng.below(9).to_le_bytes());
                    }
                }
            }
            for _ in 0..DIM {
                rec.extend_from_slice(&(rng.next() as u32).to_le_bytes());
            }
        }
        let crc = crc32c::crc32c(&rec);
        b.extend_from_slice(&rec);
        if format != WalFormat::V1 {
            b.extend_from_slice(&crc.to_le_bytes());
        }
    }
    b
}

/// The facts a decoded log stands for.
fn facts_of(wal: &Wal) -> Vec<(u64, u64, Fact)> {
    wal.records
        .iter()
        .enumerate()
        .map(|(i, r)| match &r.op {
            WalOp::Insert { id, .. } => (
                *id,
                i as u64,
                Fact::Insert {
                    offset: r.offset,
                    version: r.version,
                    payload: r.payload_ref,
                },
            ),
            WalOp::Delete { id } => (*id, i as u64, Fact::Delete { version: r.version }),
        })
        .collect()
}

type Streamed = Result<(WalFormat, Vec<(u64, u64, Fact)>, Option<(u64, u64)>), Defect>;

fn stream_log(bytes: &[u8]) -> Streamed {
    let d = tempfile::TempDir::new().unwrap();
    let p = d.path().join("delta.log");
    std::fs::write(&p, bytes).unwrap();
    let mut facts = Vec::new();
    let budget = Budget::new(1 << 20).unwrap();
    let shape = log_facts(
        Path::new("delta.log"),
        std::fs::File::open(&p).unwrap(),
        bytes.len() as u64,
        DIM,
        &budget,
        16,
        |id, i, f| {
            facts.push((id, i, f));
            Ok(())
        },
    )
    .unwrap();
    shape.map(|s| {
        assert_eq!(s.records, facts.len() as u64);
        (s.format, facts, s.torn_tail)
    })
}

fn decode_log(bytes: &[u8]) -> Streamed {
    decode_wal(Path::new("delta.log"), bytes, DIM).map(|w| (w.format, facts_of(&w), w.torn_tail))
}

#[test]
fn a_log_streams_as_it_decodes_whole_cut_and_damaged() {
    let mut rng = Rng(0x51_7cc1_b727_220a);
    let mut checked = 0;
    for format in [WalFormat::V1, WalFormat::V2, WalFormat::V3] {
        for _ in 0..40 {
            let n = rng.below(12) as usize;
            let log = encode_log(&mut rng, format, n);
            // Whole, then cut at every length.
            for cut in 0..=log.len() {
                let bytes = &log[..cut];
                assert_eq!(
                    stream_log(bytes),
                    decode_log(bytes),
                    "{format:?} cut at {cut} of {}",
                    log.len()
                );
                checked += 1;
            }
            // One byte changed anywhere: a checksum, an op, a tag, a header.
            if !log.is_empty() {
                for _ in 0..20 {
                    let mut bytes = log.clone();
                    let at = rng.below(bytes.len() as u64) as usize;
                    bytes[at] ^= 1 << rng.below(8);
                    assert_eq!(
                        stream_log(&bytes),
                        decode_log(&bytes),
                        "{format:?} bit flipped at {at}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 5_000, "{checked}");
}

#[test]
fn a_log_whose_header_is_neither_is_refused_as_the_decoder_refuses_it() {
    for bytes in [&b"SKWL\x09rest"[..], &b"SKWL"[..], &[7u8, 0, 0][..]] {
        let (s, d) = (stream_log(bytes), decode_log(bytes));
        assert_eq!(s, d);
        assert!(
            matches!(
                s,
                Err(Defect {
                    kind: DefectKind::WalBadHeader,
                    ..
                })
            ),
            "{s:?}"
        );
    }
}

const WINDOW: usize = 512;

/// A reader of `bytes` that fails after `fail_at` bytes, or retries an
/// interruption at that point.
struct Failing {
    bytes: Vec<u8>,
    at: usize,
    fail_at: usize,
    interrupt: bool,
}

impl std::io::Read for Failing {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.at == self.fail_at {
            if self.interrupt {
                // Once: the read after it goes on as if nothing happened.
                self.interrupt = false;
                self.fail_at = usize::MAX;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            return Err(std::io::Error::other("injected EIO"));
        }
        let n = buf
            .len()
            .min(self.bytes.len() - self.at)
            .min(self.fail_at.saturating_sub(self.at).max(1));
        if n == 0 {
            return Ok(0);
        }
        buf[..n].copy_from_slice(&self.bytes[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

fn log_with(
    budget: &Budget,
    r: impl std::io::Read,
    total: u64,
    dim: u32,
) -> (Result<Result<LogShape, Defect>, StreamError>, usize) {
    let mut n = 0;
    let got = log_facts(
        Path::new("delta.log"),
        r,
        total,
        dim,
        budget,
        WINDOW,
        |_, _, _| {
            n += 1;
            Ok(())
        },
    );
    (got, n)
}

#[test]
fn an_empty_log_of_a_huge_dim_allocates_no_record() {
    // The largest record of dim 2^28 is a GiB; a log of a header alone, or of
    // deletes alone, never needs it.
    let b = Budget::new(1 << 20).unwrap();
    let dim = 1 << 28;
    let mut deletes = WAL_V2_HEADER.to_vec();
    for id in 0..3u64 {
        let mut rec = vec![WAL_DELETE];
        rec.extend_from_slice(&id.to_le_bytes());
        let crc = crc32c::crc32c(&rec);
        deletes.extend_from_slice(&rec);
        deletes.extend_from_slice(&crc.to_le_bytes());
    }
    for (what, bytes) in [("a header", WAL_V2_HEADER.to_vec()), ("deletes", deletes)] {
        let before = live_bytes();
        reset_peak();
        let (got, _) = log_with(&b, &bytes[..], bytes.len() as u64, dim);
        let held = peak_bytes() - before;
        assert!(matches!(got, Ok(Ok(_))), "{what}: {got:?}");
        assert!(held <= 4 * WINDOW as isize, "{what}: {held} B allocated");
        assert!(
            b.peak() <= 2 * WINDOW as u64,
            "{what}: {} B charged",
            b.peak()
        );
        assert_eq!(b.reserved(), 0, "{what}: credit kept");
    }
}

#[test]
fn an_insert_that_does_not_fit_is_refused_before_its_buffer_exists() {
    let b = Budget::new(64 << 10).unwrap();
    let dim = 1 << 20; // a 4 MiB record
    let mut log = WAL_V2_HEADER.to_vec();
    log.push(WAL_INSERT);
    log.extend_from_slice(&1u64.to_le_bytes());
    log.extend(std::iter::repeat_n(0u8, 64)); // as far as the stream reads before refusing
    let before = live_bytes();
    reset_peak();
    let (got, _) = log_with(
        &b,
        &log[..],
        (WAL_V2_HEADER.len() + 9 + 4 * dim as usize + 4) as u64,
        dim as u32,
    );
    let held = peak_bytes() - before;
    assert!(matches!(got, Err(StreamError::Refused(_))), "{got:?}");
    assert!(
        held <= 4 * WINDOW as isize,
        "{held} B allocated before the refusal"
    );
    assert_eq!(b.reserved(), 0, "credit kept after the refusal");
}

#[test]
fn a_window_that_does_not_fit_is_refused() {
    let b = Budget::new(WINDOW as u64 - 1).unwrap();
    let (got, _) = log_with(&b, WAL_V2_HEADER, WAL_V2_HEADER.len() as u64, DIM);
    assert!(matches!(got, Err(StreamError::Refused(_))), "{got:?}");
}

#[test]
fn a_read_that_fails_after_valid_records_is_an_error_never_a_torn_tail() {
    let mut rng = Rng(0xfeed);
    let log = encode_log(&mut rng, WalFormat::V3, 6);
    let b = Budget::new(1 << 20).unwrap();
    for fail_at in [2, WAL_V3_HEADER.len() + 3, log.len() / 2, log.len() - 2] {
        let r = Failing {
            bytes: log.clone(),
            at: 0,
            fail_at,
            interrupt: false,
        };
        let (got, _) = log_with(&b, r, log.len() as u64, DIM);
        assert!(
            matches!(got, Err(StreamError::Io(_))),
            "failing at {fail_at}: {got:?}"
        );
        assert_eq!(b.reserved(), 0, "failing at {fail_at}: credit kept");
        // An interruption is retried: the same log reads whole.
        let r = Failing {
            bytes: log.clone(),
            at: 0,
            fail_at,
            interrupt: true,
        };
        let (got, n) = log_with(&b, r, log.len() as u64, DIM);
        assert!(
            matches!(
                got,
                Ok(Ok(LogShape {
                    records: 6,
                    torn_tail: None,
                    ..
                }))
            ),
            "interrupted at {fail_at}: {got:?}"
        );
        assert_eq!(n, 6);
    }
    // Shorter than its length when opened: changed, not torn.
    let (got, _) = log_with(&b, &log[..log.len() - 3], log.len() as u64, DIM);
    assert!(matches!(got, Err(StreamError::Io(_))), "{got:?}");
}

#[test]
fn a_callback_that_fails_after_a_prefix_stops_the_log_and_keeps_no_credit() {
    let mut rng = Rng(0xbeef);
    let log = encode_log(&mut rng, WalFormat::V2, 6);
    let b = Budget::new(1 << 20).unwrap();
    let mut seen = 0;
    let got = log_facts(
        Path::new("delta.log"),
        &log[..],
        log.len() as u64,
        DIM,
        &b,
        WINDOW,
        |_, _, _| {
            seen += 1;
            if seen == 3 {
                Err(StreamError::Io(std::io::Error::other("the sort failed")))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(got, Err(StreamError::Io(_))), "{got:?}");
    assert_eq!(seen, 3, "records read past the failure");
    assert_eq!(b.reserved(), 0);
}

#[test]
fn a_segment_charges_its_windows_and_releases_them() {
    let d = store(300);
    let v: Vec<u8> = (0..300u64).flat_map(u64::to_le_bytes).collect();
    std::fs::write(file(d.path(), VERSIONS), v).unwrap();
    let locks = crate::convert::lock_source(d.path()).unwrap();
    // Two windows needed, one available.
    let b = Budget::new(WINDOW as u64 + 1).unwrap();
    let got = segment_facts(
        &locks,
        &seg_dir(),
        None,
        &b,
        WINDOW,
        &mut Defects::default(),
        |_, _, _| Ok(()),
    );
    assert!(matches!(got, Err(StreamError::Refused(_))), "{got:?}");
    let b = Budget::new(1 << 20).unwrap();
    let mut n = 0;
    let got = segment_facts(
        &locks,
        &seg_dir(),
        None,
        &b,
        WINDOW,
        &mut Defects::default(),
        |_, _, _| {
            n += 1;
            if n == 10 {
                Err(StreamError::Io(std::io::Error::other("the sort failed")))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(got, Err(StreamError::Io(_))), "{got:?}");
    assert_eq!(b.reserved(), 0);
    assert_eq!(b.peak(), 2 * WINDOW as u64);
}

#[test]
fn a_growing_record_buffer_holds_no_more_than_its_credit() {
    // A delete, then an insert, then a larger one: the buffer grows twice.
    // The credit is the window and the largest record; what the allocator
    // gives - capacity, and both buffers during a growth - may not pass it.
    let dim = 256;
    let mut log = WAL_V3_HEADER.to_vec();
    let mut push = |rec: Vec<u8>| {
        let crc = crc32c::crc32c(&rec);
        log.extend_from_slice(&rec);
        log.extend_from_slice(&crc.to_le_bytes());
    };
    let mut delete = vec![WAL_DELETE];
    delete.extend_from_slice(&1u64.to_le_bytes());
    delete.extend_from_slice(&3u64.to_le_bytes());
    push(delete);
    for blob in [false, true] {
        let mut insert = vec![WAL_INSERT];
        insert.extend_from_slice(&2u64.to_le_bytes());
        insert.extend_from_slice(&4u64.to_le_bytes());
        if blob {
            insert.push(WAL_REF_BLOB);
            insert.extend_from_slice(&4u64.to_le_bytes());
        } else {
            insert.push(WAL_REF_UNCHANGED);
        }
        insert.extend(std::iter::repeat_n(7u8, dim * 4));
        push(insert);
    }
    let largest = (1 + 8 + 8 + 9 + dim * 4 + 4) as u64;
    let cap = WINDOW as u64 + largest;
    let b = Budget::new(cap).unwrap();
    let before = live_bytes();
    reset_peak();
    let (got, n) = log_with(&b, &log[..], log.len() as u64, dim as u32);
    let held = u64::try_from(peak_bytes() - before).unwrap();
    assert!(
        matches!(got, Ok(Ok(LogShape { records: 3, .. }))),
        "{got:?}"
    );
    assert_eq!(n, 3);
    assert!(
        held <= cap,
        "the allocator gave {held} B on a credit of {cap} B"
    );
}

/// A defect found is kept on the budget, its slot and strings inside its
/// charge until it is let go; one the budget has no room for is a refusal
/// that names it, never a defect dropped.
#[test]
fn a_defect_found_is_kept_on_the_budget_or_refused() {
    let d = store(3);
    std::fs::remove_file(file(d.path(), GRAPH)).unwrap();
    let locks = crate::convert::lock_source(d.path()).unwrap();
    let b = Budget::new(1 << 20).unwrap();
    let mut defects = Defects::default();
    let before = live_bytes();
    let got = crate::convert::unrecorded(|| {
        segment_facts(
            &locks,
            &seg_dir(),
            None,
            &b,
            WINDOW,
            &mut defects,
            |_, _, _| Ok(()),
        )
    });
    let kept = u64::try_from(live_bytes() - before).unwrap();
    assert!(matches!(got, Ok(None)), "{got:?}");
    assert_eq!(defects.len(), 1);
    assert_eq!(defects[0].kind, DefectKind::MissingFile);
    assert!(
        kept > 0 && kept <= b.reserved(),
        "{kept} B kept on a charge of {} B",
        b.reserved()
    );
    defects.clear();
    assert!(defects.is_empty());
    assert_eq!(b.reserved(), 0);

    let b = Budget::new(1).unwrap();
    let mut defects = Defects::default();
    let got = segment_facts(
        &locks,
        &seg_dir(),
        None,
        &b,
        WINDOW,
        &mut defects,
        |_, _, _| Ok(()),
    );
    match got {
        Err(StreamError::Refused(r)) => {
            assert!(r.to_string().contains("a replay's defects"), "{r}")
        }
        other => panic!("{other:?}"),
    }
    assert!(defects.is_empty());
    assert_eq!(b.reserved(), 0);
}
