// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic only: historical whole-file encoder versus production streaming.
//! `cargo run --release --locked -p skeg-core --example snapshot_tradeoff`
//! Capture is excluded. Every sample is printed; no timing is a test verdict.
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::time::Instant;

use skeg_core::{index::IndexEntry, snapshot};

type Entries = [(Vec<u8>, IndexEntry)];

fn entries(count: usize, len: usize) -> Vec<(Vec<u8>, IndexEntry)> {
    (0..count)
        .map(|i| {
            let mut key = vec![b'k'; len];
            for (to, from) in key.iter_mut().zip((i as u64).to_le_bytes()) {
                *to = from;
            }
            (
                key,
                IndexEntry {
                    fingerprint: i as u32,
                    segment_id: 1,
                    _pad: 0,
                    offset: i as u32 * 128,
                    size: 128,
                },
            )
        })
        .collect()
}

// The whole-file encoder, written out here rather than called: a baseline
// that shares code with what it measures is not a baseline.
fn legacy(entries: &Entries) -> Vec<u8> {
    let mut b = Vec::with_capacity(27 + entries.len() * 32 + 4);
    b.extend_from_slice(&0x534B_5350u32.to_le_bytes());
    b.push(2);
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&4096u64.to_le_bytes());
    b.extend_from_slice(&99u64.to_le_bytes());
    b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (k, e) in entries {
        b.extend_from_slice(&(k.len() as u32).to_le_bytes());
        b.extend_from_slice(k);
        b.extend_from_slice(&e.fingerprint.to_le_bytes());
        b.extend_from_slice(&e.segment_id.to_le_bytes());
        b.extend_from_slice(&e.offset.to_le_bytes());
        b.extend_from_slice(&e.size.to_le_bytes());
    }
    let crc = crc32c::crc32c(&b);
    b.extend_from_slice(&crc.to_le_bytes());
    b
}

fn emit<W: Write>(variant: usize, out: &mut W, entries: &Entries) -> io::Result<()> {
    match variant {
        0 => out.write_all(&legacy(entries)),
        1 => snapshot::stream(out, 1, 4096, 99, entries),
        2 => fast_stream(out, entries),
        _ => unreachable!(),
    }
}

const BUFFER: usize = 256 << 10;

fn feed<W: Write>(out: &mut W, b: &mut Vec<u8>, crc: &mut u32, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        let take = (BUFFER - b.len()).min(data.len());
        b.extend_from_slice(&data[..take]);
        data = &data[take..];
        if b.len() == BUFFER {
            *crc = crc32c::crc32c_append(*crc, b);
            out.write_all(b)?;
            b.clear();
        }
    }
    Ok(())
}

// Experimental only: same buffer and output block sizes, one capacity decision
// for a complete entry. Oversized or boundary-crossing entries still use feed.
fn fast_stream<W: Write>(out: &mut W, entries: &Entries) -> io::Result<()> {
    let mut b = Vec::with_capacity(BUFFER);
    let mut crc = 0;
    b.extend_from_slice(&0x534B_5350u32.to_le_bytes());
    b.push(2);
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&4096u64.to_le_bytes());
    b.extend_from_slice(&99u64.to_le_bytes());
    b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (k, e) in entries {
        // Strict inequality leaves a full block to feed, preserving spill
        // behavior at exact entry boundaries without an extra fast-path branch.
        if k.len().saturating_add(18) < BUFFER - b.len() {
            b.extend_from_slice(&(k.len() as u32).to_le_bytes());
            b.extend_from_slice(k);
            b.extend_from_slice(&e.fingerprint.to_le_bytes());
            b.extend_from_slice(&e.segment_id.to_le_bytes());
            b.extend_from_slice(&e.offset.to_le_bytes());
            b.extend_from_slice(&e.size.to_le_bytes());
        } else {
            feed(out, &mut b, &mut crc, &(k.len() as u32).to_le_bytes())?;
            feed(out, &mut b, &mut crc, k)?;
            feed(out, &mut b, &mut crc, &e.fingerprint.to_le_bytes())?;
            feed(out, &mut b, &mut crc, &e.segment_id.to_le_bytes())?;
            feed(out, &mut b, &mut crc, &e.offset.to_le_bytes())?;
            feed(out, &mut b, &mut crc, &e.size.to_le_bytes())?;
        }
        assert!(b.capacity() <= BUFFER, "experimental buffer grew");
    }
    crc = crc32c::crc32c_append(crc, &b);
    out.write_all(&b)?;
    out.write_all(&crc.to_le_bytes())
}

struct Count<W> {
    inner: W,
    calls: usize,
    bytes: usize,
}
impl<W: Write> Write for Count<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.calls += 1;
        let n = self.inner.write(bytes)?;
        self.bytes += n;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

// The bytes escape through black_box, unlike a sink which can erase work.
struct Observe;
impl Write for Observe {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        black_box(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn main() -> io::Result<()> {
    let variants = ["legacy", "stream256", "fast256"];
    // Validate bytes independently before timing, including giant keys.
    let mut cases = vec![(0, 0), (1, 0), (3, 16), (1, 8 << 20), (20_000, 16)];
    for offset in -20isize..=20 {
        cases.push((2, (BUFFER as isize - 45 + offset) as usize));
    }
    for (n, len) in cases {
        let e = entries(n, len);
        let expected = legacy(&e);
        for (v, name) in variants.iter().enumerate() {
            let mut actual = Vec::new();
            emit(v, &mut actual, &e)?;
            assert_eq!(actual, expected, "variant {name}");
        }
    }
    println!(
        "kind,keys,key_bytes,round,variant,encode_write_us,sync_us,publish_us,total_us,calls,bytes"
    );
    for (n, len) in [(200_000, 16), (20_000, 256), (2_000, 4096)] {
        let e = entries(n, len);
        let expected_len = 31 + n * (len + 18);
        let dir = tempfile::tempdir()?;
        let tmp = dir.path().join("index.snapshot.tmp");
        let dst = dir.path().join("index.snapshot");
        // Two discarded warmups, then twelve interleaved, rotating rounds.
        for round in 0..14 {
            for i in 0..variants.len() {
                let v = (i + round) % variants.len();
                let mut out = Count {
                    inner: Observe,
                    calls: 0,
                    bytes: 0,
                };
                let start = Instant::now();
                emit(v, &mut out, black_box(&e))?;
                let elapsed = start.elapsed().as_micros();
                assert_eq!(out.bytes, expected_len);
                if round >= 2 {
                    println!(
                        "memory,{n},{len},{},{},{elapsed},0,0,{elapsed},{},{}",
                        round - 2,
                        variants[v],
                        out.calls,
                        out.bytes
                    );
                }
            }
        }
        for round in 0..14 {
            for i in 0..variants.len() {
                let v = (i + round) % variants.len();
                let start = Instant::now();
                let f = OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&tmp)?;
                let mut out = Count {
                    inner: f,
                    calls: 0,
                    bytes: 0,
                };
                emit(v, &mut out, black_box(&e))?;
                let encoded = Instant::now();
                out.inner.sync_all()?;
                let synced = Instant::now();
                let (calls, bytes) = (out.calls, out.bytes);
                drop(out);
                fs::rename(&tmp, &dst)?;
                skeg_platform::sync_dir(dir.path())?;
                let end = Instant::now();
                assert_eq!(bytes, expected_len);
                if round >= 2 {
                    println!(
                        "disk,{n},{len},{},{},{},{},{},{},{},{}",
                        round - 2,
                        variants[v],
                        (encoded - start).as_micros(),
                        (synced - encoded).as_micros(),
                        (end - synced).as_micros(),
                        (end - start).as_micros(),
                        calls,
                        bytes
                    );
                }
            }
        }
        assert_eq!(fs::read(&dst)?, legacy(&e));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Short {
        bytes: Vec<u8>,
        calls: usize,
    }
    impl Write for Short {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.calls += 1;
            if self.calls % 2 == 1 {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let n = b.len().min(37);
            self.bytes.extend_from_slice(&b[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn prototype_preserves_bytes_through_short_writes_and_interruptions() {
        let e = entries(2, BUFFER + 31);
        let mut out = Short {
            bytes: Vec::new(),
            calls: 0,
        };
        fast_stream(&mut out, &e).unwrap();
        assert_eq!(out.bytes, legacy(&e));
    }

    struct Refuse {
        written: usize,
        failed: bool,
        zero: bool,
    }
    impl Write for Refuse {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            assert!(!self.failed, "writer called again after terminal failure");
            if self.written >= BUFFER {
                self.failed = true;
                return if self.zero {
                    Ok(0)
                } else {
                    Err(io::ErrorKind::Other.into())
                };
            }
            let n = b.len().min(BUFFER - self.written);
            self.written += n;
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn prototype_stops_on_error_or_zero_after_a_real_spill() {
        for zero in [false, true] {
            let mut out = Refuse {
                written: 0,
                failed: false,
                zero,
            };
            let error = fast_stream(&mut out, &entries(2, BUFFER)).unwrap_err();
            assert_eq!(
                error.kind(),
                if zero {
                    io::ErrorKind::WriteZero
                } else {
                    io::ErrorKind::Other
                }
            );
            assert_eq!(out.written, BUFFER);
            assert!(out.failed);
        }
    }

    struct Blocks(Vec<Vec<u8>>);
    impl Write for Blocks {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if !b.is_empty() {
                self.0.push(b.to_vec());
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn prototype_preserves_block_boundaries_and_wire_bytes() {
        for delta in -20isize..=20 {
            let e = entries(3, (BUFFER as isize - 45 + delta) as usize);
            let mut actual = Blocks(Vec::new());
            let mut current = Blocks(Vec::new());
            fast_stream(&mut actual, &e).unwrap();
            snapshot::stream(&mut current, 1, 4096, 99, &e).unwrap();
            assert_eq!(actual.0, current.0);
            assert_eq!(actual.0.concat(), legacy(&e));
        }
    }
}
