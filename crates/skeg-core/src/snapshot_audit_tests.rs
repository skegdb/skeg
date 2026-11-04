// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Snapshot contract probes with directory-scoped failpoints:
//! `cargo test -p skeg-core --lib snapshot:: -- --test-threads=1`.
use super::*;
use std::io::{Error, ErrorKind};
use tempfile::TempDir;

#[test]
fn streaming_emits_full_blocks_and_a_bounded_tail_not_one_write_per_field() {
    struct Calls {
        lengths: Vec<usize>,
        bytes: Vec<u8>,
    }
    impl Write for Calls {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.lengths.push(bytes.len());
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    // A one-entry body is 45 bytes plus the key. Include no tail, a tiny
    // tail and a near-full tail, with a key spanning several buffers.
    for tail in [0, 1, STREAM_BUFFER - 1] {
        let body = STREAM_BUFFER * 3 + tail;
        let records = entries(body - 45);
        let mut writer = Calls {
            lengths: Vec::new(),
            bytes: Vec::new(),
        };
        stream(&mut writer, 7, 4096, 99, &records).unwrap();
        let mut expected_calls = vec![STREAM_BUFFER; 3];
        if tail != 0 {
            expected_calls.push(tail);
        }
        expected_calls.push(4); // CRC trailer, outside the checksum.
        assert_eq!(writer.lengths, expected_calls, "tail={tail}");
        assert_eq!(writer.bytes, legacy_bytes(&records));
    }
}

#[test]
fn streaming_peak_stays_near_one_buffer_for_short_keys_and_giant_keys() {
    let mut small = entries(16);
    small.resize(20_000, small[0].clone());
    for records in [small, entries(STREAM_BUFFER * 32)] {
        let file_size = 31 + records.iter().map(|(key, _)| 18 + key.len()).sum::<usize>();
        // The input must distinguish streaming from buffering the entire file.
        assert!(
            file_size > STREAM_BUFFER * 2,
            "fixture is too small to discriminate"
        );
        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        stream(&mut std::io::sink(), 7, 4096, 99, &records).unwrap();
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert!(
            peak <= (STREAM_BUFFER + 4096) as isize,
            "{file_size} byte snapshot allocated {peak} beyond its capture; expected one buffer plus 4 KiB scratch"
        );
    }
}

#[tokio::test]
async fn directory_failpoints_follow_workers_and_disarm_independently() {
    async fn on_worker(dir: &Path) -> std::io::Result<()> {
        let dir = dir.to_path_buf();
        tokio::task::spawn_blocking(move || write(&dir, 7, 4096, 99, &[]))
            .await
            .unwrap()
    }
    let first = TempDir::new().unwrap();
    let second = TempDir::new().unwrap();
    let first_guard = fail_after::bytes(first.path(), 0);
    let second_guard = fail_after::bytes(second.path(), 0);
    assert!(on_worker(first.path()).await.is_err());
    assert!(on_worker(second.path()).await.is_err());
    drop(first_guard);
    on_worker(first.path()).await.unwrap();
    assert!(
        on_worker(second.path()).await.is_err(),
        "dropping one target disarmed another"
    );
    drop(second_guard);
    on_worker(second.path()).await.unwrap();
}

fn entries(key_len: usize) -> Vec<(Vec<u8>, IndexEntry)> {
    vec![(
        (0..key_len).map(|n| (n % 251) as u8).collect(),
        IndexEntry {
            fingerprint: 0x12345678,
            segment_id: 9,
            _pad: 0,
            offset: 1024,
            size: 128,
        },
    )]
}

// Independent v2 layout; deliberately not encode(), stream(), MAGIC or VERSION.
fn legacy_bytes(entries: &[(Vec<u8>, IndexEntry)]) -> Vec<u8> {
    let mut out = vec![0x50, 0x53, 0x4b, 0x53, 2];
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&4096u64.to_le_bytes());
    out.extend_from_slice(&99u64.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (key, e) in entries {
        out.extend_from_slice(&(key.len() as u32).to_le_bytes());
        out.extend_from_slice(key);
        out.extend_from_slice(&e.fingerprint.to_le_bytes());
        out.extend_from_slice(&e.segment_id.to_le_bytes());
        out.extend_from_slice(&e.offset.to_le_bytes());
        out.extend_from_slice(&e.size.to_le_bytes());
    }
    out.extend_from_slice(&crc32c(&out).to_le_bytes());
    out
}

#[test]
fn every_field_can_cross_a_spill_without_changing_v2_bytes() {
    // A one-entry body is 45 bytes plus its key. Move the boundary across
    // every trailing scalar, including exact-full and one-byte-tail cases.
    for body_len in (STREAM_BUFFER - 20)..=(STREAM_BUFFER + 20) {
        let entries = entries(body_len - 45);
        let mut out = Vec::new();
        stream(&mut out, 7, 4096, 99, &entries).unwrap();
        assert_eq!(out, legacy_bytes(&entries), "body length {body_len}");
        let decoded = decode(&out).unwrap();
        assert_eq!(decoded.entries[0].0, entries[0].0);
        assert_eq!(decoded.hwm_offset, 4096);
    }
}

struct ShortWriter {
    bytes: Vec<u8>,
    interrupt_next: bool,
}
impl Write for ShortWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.interrupt_next {
            self.interrupt_next = false;
            return Err(ErrorKind::Interrupted.into());
        }
        self.interrupt_next = true;
        let n = data.len().min(37);
        self.bytes.extend_from_slice(&data[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn streaming_retries_interrupts_and_short_writes_without_crc_drift() {
    let entries = entries(STREAM_BUFFER * 3 + 7);
    let mut writer = ShortWriter {
        bytes: Vec::new(),
        interrupt_next: true,
    };
    stream(&mut writer, 7, 4096, 99, &entries).unwrap();
    assert_eq!(writer.bytes, legacy_bytes(&entries));
}

#[test]
fn limited_writer_retries_interrupted_without_spending_credit() {
    let mut writer = Limited {
        inner: ShortWriter {
            bytes: Vec::new(),
            interrupt_next: true,
        },
        left: 4,
    };
    writer
        .write_all(b"abcd")
        .expect("Interrupted did not accept any bytes");
    assert_eq!(writer.inner.bytes, b"abcd");
    assert_eq!(writer.left, 0);
}

fn assert_unaccepted_write_keeps_credit(error: bool) {
    struct Refuses(bool);
    impl Write for Refuses {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            if self.0 {
                Err(ErrorKind::PermissionDenied.into())
            } else {
                Ok(0)
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    {
        let mut writer = Limited {
            inner: Refuses(error),
            left: 4,
        };
        let result = writer.write(b"abcd");
        if error {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::PermissionDenied);
        } else {
            assert_eq!(result.unwrap(), 0);
        }
        assert_eq!(writer.left, 4, "no accepted bytes, error={error}");
    }
}

#[test]
fn limited_writer_preserves_credit_on_error() {
    assert_unaccepted_write_keeps_credit(true);
}

#[test]
fn limited_writer_preserves_credit_on_zero_write() {
    assert_unaccepted_write_keeps_credit(false);
}

#[test]
fn exact_file_limit_includes_crc_and_permits_publication() {
    let entries = entries(STREAM_BUFFER * 2 + 3);
    let expected = legacy_bytes(&entries);
    let dir = TempDir::new().unwrap();
    {
        let _armed = fail_after::bytes(dir.path(), expected.len());
        write(dir.path(), 7, 4096, 99, &entries).unwrap();
    }
    let actual = std::fs::read(snapshot_path(dir.path())).unwrap();
    assert_eq!(actual, expected);
    assert!(decode(&actual).is_some());
    assert!(!snapshot_tmp_path(dir.path()).exists());
}

#[test]
fn streaming_reports_write_zero_instead_of_success() {
    struct Zero;
    impl Write for Zero {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Ok(0)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    assert_eq!(
        stream(&mut Zero, 7, 4096, 99, &[]).unwrap_err().kind(),
        ErrorKind::WriteZero
    );
}

#[test]
fn failure_at_each_output_stage_preserves_snapshot_and_retry_replaces_it() {
    let entries = entries(STREAM_BUFFER * 2 + 13);
    let expected = legacy_bytes(&entries);
    for existing in [false, true] {
        for limit in [
            0,
            STREAM_BUFFER,
            STREAM_BUFFER * 2,
            expected.len() - 4,
            expected.len() - 1,
        ] {
            let dir = TempDir::new().unwrap();
            let old = if existing {
                write(dir.path(), 1, 0, 1, &[]).unwrap();
                Some(std::fs::read(snapshot_path(dir.path())).unwrap())
            } else {
                None
            };
            {
                let _armed = fail_after::bytes(dir.path(), limit);
                assert!(
                    write(dir.path(), 7, 4096, 99, &entries).is_err(),
                    "limit {limit}"
                );
            }
            let partial = std::fs::read(snapshot_tmp_path(dir.path())).unwrap();
            assert!(partial.len() <= limit);
            if limit >= STREAM_BUFFER {
                assert!(partial.len() >= STREAM_BUFFER);
            }
            assert_eq!(
                partial,
                expected[..partial.len()],
                "temporary must be an exact prefix"
            );
            match old {
                Some(bytes) => {
                    let current = std::fs::read(snapshot_path(dir.path())).unwrap();
                    assert_eq!(current, bytes, "published at limit {limit}");
                    assert!(decode(&current).is_some());
                }
                None => assert!(!snapshot_path(dir.path()).exists()),
            }
            write(dir.path(), 7, 4096, 99, &entries).unwrap();
            assert_eq!(std::fs::read(snapshot_path(dir.path())).unwrap(), expected);
            assert!(!snapshot_tmp_path(dir.path()).exists());
        }
    }
}

#[test]
fn failpoint_disarms_on_unwind_and_next_write_succeeds() {
    let dir = TempDir::new().unwrap();
    let armed_for = dir.path().to_path_buf();
    let panic = std::panic::catch_unwind(|| {
        let _armed = fail_after::bytes(&armed_for, 0);
        panic!("abandon the injected failure");
    });
    assert!(panic.is_err());
    write(dir.path(), 7, 4096, 99, &[]).unwrap();
    assert!(read(dir.path()).is_some());
}

#[test]
fn stream_stops_after_first_terminal_writer_error() {
    struct Stops {
        calls: usize,
    }
    impl Write for Stops {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.calls += 1;
            match self.calls {
                1 => Ok(bytes.len()),
                2 => Err(Error::new(ErrorKind::PermissionDenied, "terminal")),
                _ => panic!("stream kept writing after an error"),
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Stops { calls: 0 };
    let err = stream(&mut writer, 7, 4096, 99, &entries(STREAM_BUFFER * 3)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    assert_eq!(writer.calls, 2);
}
