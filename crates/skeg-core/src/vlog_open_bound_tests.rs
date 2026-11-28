// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! [`open_bound`] against what an open then holds: never fewer keys or key
//! bytes than the index, from the snapshot and its tail or from a full scan,
//! whatever the preallocation.

use super::*;

async fn store(dir: &Path, before: u64, after: u64) {
    let v = VLog::open(dir).await.unwrap();
    for i in 0..before {
        v.set(
            format!("k{i:06}").as_bytes(),
            &[7u8; 40],
            Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    if before > 0 {
        v.write_snapshot().await.unwrap();
    }
    for i in 0..after {
        // Overwrites and new keys: a tail counts each record.
        v.set(
            format!("k{:06}", i * 3).as_bytes(),
            &[9u8; 40],
            Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    v.flush().await.unwrap();
}

async fn held(dir: &Path) -> (u64, u64) {
    let v = VLog::open(dir).await.unwrap();
    let keys = v.keys();
    (keys.len() as u64, keys.iter().map(|k| k.len() as u64).sum())
}

#[tokio::test]
async fn the_bound_covers_the_index_from_a_snapshot_and_its_tail() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), 500, 200).await;
    let b = open_bound(d.path()).unwrap();
    let (keys, key_bytes) = held(d.path()).await;
    assert!(b.from_snapshot, "{b:?}");
    assert!(
        b.keys >= keys && b.key_bytes >= key_bytes,
        "{b:?} for {keys} keys of {key_bytes} bytes"
    );
    // At most every record written - not a segment's preallocated length
    // divided by anything.
    assert!(b.keys <= 700, "{b:?}");
}

#[tokio::test]
async fn without_a_usable_snapshot_the_bound_is_the_full_scan() {
    for damage in ["absent", "checksum"] {
        let d = tempfile::TempDir::new().unwrap();
        store(d.path(), 300, 50).await;
        let snap = snapshot::snapshot_path(d.path());
        if damage == "absent" {
            std::fs::remove_file(&snap).unwrap()
        } else {
            let mut bytes = std::fs::read(&snap).unwrap();
            let at = bytes.len() / 2;
            bytes[at] ^= 0xff;
            std::fs::write(&snap, bytes).unwrap();
        }
        let b = open_bound(d.path()).unwrap();
        let (keys, key_bytes) = held(d.path()).await;
        assert!(!b.from_snapshot, "{damage}: {b:?}");
        assert!(
            b.keys >= keys && b.key_bytes >= key_bytes,
            "{damage}: {b:?}"
        );
        // Every record of every segment, and no more: 350 written.
        assert!(b.keys <= 350, "{damage}: {b:?}");
    }
}

/// A read on the calling thread reads what the runtime's read reads, and
/// refuses past its ceiling before allocating, as that one does.
#[tokio::test]
async fn a_bounded_read_on_the_calling_thread_agrees_with_the_runtime_s() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), 50, 10).await;
    let v = VLog::open(d.path()).await.unwrap();
    for k in v.keys() {
        let size = v.record_size(&k).unwrap();
        let sync = v.get_bounded_sync(&k, size).unwrap();
        let async_ = v.get_bounded(&k, size).await.unwrap();
        match (sync, async_) {
            (BoundedGet::Found(a), BoundedGet::Found(b)) => assert_eq!(a, b),
            (a, b) => panic!("{a:?} against {b:?}"),
        }
        assert!(
            matches!(v.get_bounded_sync(&k, size - 1).unwrap(), BoundedGet::Oversize { record_bytes } if record_bytes == size)
        );
    }
    assert!(matches!(
        v.get_bounded_sync(b"absent", 1 << 20).unwrap(),
        BoundedGet::Missing
    ));
}

/// A record past the scan's chunk: the scan asks for its window - the size
/// its header gives - before allocating it, and stops there when refused,
/// having allocated nothing for it. Allowed, the window holds that size and
/// no more.
#[tokio::test]
async fn a_record_past_the_chunk_is_asked_for_before_its_window_is_allocated() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    use std::ops::ControlFlow;
    let d = tempfile::TempDir::new().unwrap();
    let v = VLog::open(d.path()).await.unwrap();
    v.set(b"small", &[1u8; 100], Durability::Kernel)
        .await
        .unwrap();
    v.set(b"large", &vec![2u8; 2 << 20], Durability::Kernel)
        .await
        .unwrap();
    v.flush().await.unwrap();
    drop(v);
    let pf = PlatformFile::open_read_only(&segment_path(d.path(), 0)).unwrap();
    let wide = padded_record_size(5, 2 << 20);
    for allow in [false, true] {
        let mut asked = Vec::new();
        let before = live_bytes();
        reset_peak();
        let (_, stop) = crate::segment::for_each_record_within(
            &pf,
            0,
            |want| {
                asked.push(want);
                if allow || want <= crate::segment::SCAN_WINDOW {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            },
            |_, _| ControlFlow::Continue(()),
        )
        .unwrap();
        let held = peak_bytes() - before;
        // The first chunk is asked for too, before the wide record's window;
        // after it, the window is let go and the next chunk asked again.
        let chunk = crate::segment::SCAN_WINDOW;
        let expected = if allow {
            vec![chunk, wide, chunk]
        } else {
            vec![chunk, wide]
        };
        assert_eq!(asked, expected, "allow {allow}");
        if allow {
            assert!(
                !matches!(stop, crate::segment::ScanStop::WindowRefused { .. }),
                "{stop:?}"
            );
            assert!(
                held as usize <= wide + 4096,
                "held {held} for a window of {wide}"
            );
        } else {
            assert_eq!(
                stop,
                crate::segment::ScanStop::WindowRefused { window: wide }
            );
            assert!(
                (held as usize) < crate::segment::SCAN_WINDOW + 4096,
                "held {held} before the window was allowed"
            );
        }
    }
}

/// The tail check reads its range through a buffer no wider than the range -
/// nothing for an empty one - and still reads all of it: a byte far into a
/// preallocated tail is found.
#[test]
fn the_zero_check_holds_no_more_than_the_range_it_reads() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let d = tempfile::TempDir::new().unwrap();
    let path = d.path().join("tail");
    let mut bytes = vec![0u8; 3 << 20];
    std::fs::write(&path, &bytes).unwrap();
    let pf = PlatformFile::open_read_only(&path).unwrap();
    for (from, to) in [
        (0u64, 0u64),
        (3000, 3000),
        (0, 100),
        (1000, 3000),
        (0, 3 << 20),
    ] {
        let before = live_bytes();
        reset_peak();
        assert!(
            crate::verify::zeros(&pf, from, to).unwrap(),
            "[{from}, {to})"
        );
        let held = (peak_bytes() - before) as u64;
        assert!(
            held <= (to - from).min(crate::segment::ZERO_CHECK as u64),
            "[{from}, {to}): {held} B held"
        );
    }
    bytes[(5 << 19) + 3] = 1;
    std::fs::write(&path, &bytes).unwrap();
    let pf = PlatformFile::open_read_only(&path).unwrap();
    assert!(
        !crate::verify::zeros(&pf, 0, 3 << 20).unwrap(),
        "a byte past the first window was skipped"
    );
}

/// A scan's window is no wider than what is left of the file: nothing asked
/// and nothing held for an empty one, the file for a short one.
#[test]
fn a_scan_window_is_no_wider_than_what_is_left_of_the_file() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    use crate::record::{RecordKind, encode_record};
    use std::ops::ControlFlow;
    let d = tempfile::TempDir::new().unwrap();
    let one = encode_record(b"k", b"value", RecordKind::Scalar, 7);
    for (name, content) in [("empty", Vec::new()), ("one", one.clone())] {
        let path = d.path().join(name);
        std::fs::write(&path, &content).unwrap();
        let pf = PlatformFile::open_read_only(&path).unwrap();
        // Made before the measure: its own growth is not the scan's.
        let mut asked = Vec::with_capacity(4);
        let mut seen = 0;
        let before = live_bytes();
        reset_peak();
        let (end, stop) = crate::segment::for_each_record_within(
            &pf,
            0,
            |want| {
                asked.push(want);
                ControlFlow::Continue(())
            },
            |_, _| {
                seen += 1;
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        let held = (peak_bytes() - before) as usize;
        assert_eq!(stop, crate::segment::ScanStop::EndOfFile, "{name}");
        assert_eq!(end, content.len() as u64, "{name}");
        assert_eq!(seen, usize::from(name == "one"), "{name}");
        let expected: Vec<usize> = if content.is_empty() {
            Vec::new()
        } else {
            vec![content.len()]
        };
        assert_eq!(asked, expected, "{name}");
        assert!(
            held <= content.len(),
            "{name}: {held} B held for a file of {}",
            content.len()
        );
    }
}

/// The winners' cache holds a slot per key offered whose timestamp the table
/// cannot carry, rounded up, never past its ceiling, and nothing before the
/// first; versions of one key add none. A carried timestamp needs no cache.
#[test]
fn the_winners_cache_grows_with_the_records_offered() {
    let entry = |i: u32| IndexEntry {
        fingerprint: 0,
        segment_id: 0,
        _pad: 0,
        offset: i * 128,
        size: 128,
    };
    for (ceiling, records, slots) in [
        (RECOVERY_META_SLOTS, 0u32, 0usize),
        (RECOVERY_META_SLOTS, 1, 64),
        (RECOVERY_META_SLOTS, 100, 128),
        (64, 100, 64),
        (0, 100, 0),
    ] {
        let mut w = RecoveryWinners::new(ceiling);
        for i in 0..records {
            w.offer(
                format!("k{i}").as_bytes(),
                entry(i),
                RECOVERY_CARRIED_TS_LIMIT,
                RecordKind::Scalar,
                &[],
            )
            .unwrap();
        }
        assert_eq!(
            w.meta.slots.len(),
            slots,
            "ceiling {ceiling}, {records} records"
        );
        assert_eq!(
            w.meta.slots.len(),
            recovery_cache_slots(u64::from(records), ceiling)
        );
    }
    // The held version's time comes from the cache: no segment is read.
    let mut w = RecoveryWinners::new(RECOVERY_META_SLOTS);
    let base = RECOVERY_CARRIED_TS_LIMIT;
    for (i, ts) in [(0u32, base + 1), (1, base + 2), (2, base + 3)] {
        w.offer(b"k0", entry(i), ts, RecordKind::Scalar, &[])
            .unwrap();
    }
    assert_eq!(
        w.meta.slots.len(),
        recovery_cache_slots(1, RECOVERY_META_SLOTS),
        "a second version grew the cache"
    );
    // A timestamp the table carries is never looked up, so nothing is kept.
    let mut w = RecoveryWinners::new(RECOVERY_META_SLOTS);
    for (i, ts) in [(0u32, 1u64), (1, 2)] {
        w.offer(b"k0", entry(i), ts, RecordKind::Scalar, &[])
            .unwrap();
    }
    assert_eq!(w.meta.slots.len(), 0, "a carried timestamp was remembered");
}

/// A store with no segment is opened without a scan: no window, no cache -
/// in the bound and in the open.
#[tokio::test]
async fn an_empty_store_opens_with_no_recovery_scratch() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let d = tempfile::TempDir::new().unwrap();
    let b = open_bound(d.path()).unwrap();
    assert_eq!((b.keys, b.key_bytes, b.scratch), (0, 0, 0), "{b:?}");
    assert_eq!(
        b,
        empty_open_bound(),
        "a store not there yet opens as an empty one"
    );
    let before = live_bytes();
    reset_peak();
    let v = VLog::open(d.path()).await.unwrap();
    let held = (peak_bytes() - before) as u64;
    drop(v);
    assert!(
        held <= b.resident,
        "the open held {held} B past a bound of {} B resident",
        b.resident
    );
}

/// The full scan's scratch, by what it holds at once: a record copied out
/// of its window, the window and a record read back - or, once the window
/// is gone, the check of the preallocated tail, never both - and the
/// winners' cache for the records read.
#[tokio::test]
async fn the_full_scan_scratch_is_its_widest_buffer_its_cache_and_a_record() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path(), 300, 50).await;
    std::fs::remove_file(snapshot::snapshot_path(d.path())).unwrap();
    let b = open_bound(d.path()).unwrap();
    assert!(!b.from_snapshot);
    let cache = (recovery_cache_slots(b.keys, RECOVERY_META_SLOTS)
        * std::mem::size_of::<(u64, u64, RecordKind)>()) as u64;
    let window = crate::segment::SCAN_WINDOW as u64;
    let copied = 7 + 40;
    let reread = padded_record_size(7, 40) as u64;
    assert_eq!(
        b.scratch,
        copied + (window + reread).max(crate::segment::ZERO_CHECK as u64) + cache,
        "{b:?}"
    );
}

/// A cache sized to a few keys still spreads aligned positions: consecutive
/// records of one segment land in many cells, not a handful.
#[test]
fn a_small_cache_spreads_aligned_positions_too() {
    for slots in [64usize, 128, 1 << 12] {
        let mut cache = RecordMetaCache::with_ceiling(slots);
        cache.grow_for(slots as u64);
        let cells: std::collections::HashSet<usize> = (0..slots as u32)
            .map(|i| cache.slot_of(record_position(0, i * 128)))
            .collect();
        assert!(
            cells.len() > slots / 2,
            "{slots} aligned positions reached {} of {slots} cells",
            cells.len()
        );
    }
}

/// What the bound counts of a scan's records, against the real gate fed the
/// same records as the scan copies them, its allocations counted: never
/// less, at any record. A batch cut short and followed by another holds
/// the old members while the new header is copied.
#[test]
fn the_bound_holds_what_the_batch_gate_holds() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    use crate::record::Record;
    let header = |members: u32, key: usize| {
        (
            RecordKind::BatchBegin,
            vec![b'h'; key],
            members.to_le_bytes().to_vec(),
        )
    };
    let member = |value: usize| (RecordKind::Scalar, b"member".to_vec(), vec![7u8; value]);
    let shapes: Vec<(&str, Vec<(RecordKind, Vec<u8>, Vec<u8>)>)> = vec![
        ("plain", (0..5).map(|_| member(3 << 20)).collect()),
        (
            "one batch",
            std::iter::once(header(4, 8))
                .chain((0..4).map(|_| member(2 << 20)))
                .collect(),
        ),
        // Four members of a batch of six, then another header - a wide one.
        (
            "cut, then another",
            std::iter::once(header(6, 8))
                .chain((0..4).map(|_| member(4 << 20)))
                .chain([header(2, 10 << 20), member(1 << 20), member(1 << 20)])
                .collect(),
        ),
        (
            "many small",
            std::iter::once(header(300, 8))
                .chain((0..300).map(|_| member(2048)))
                .collect(),
        ),
    ];
    for (name, records) in shapes {
        let mut gate = BatchGate::default();
        let mut held = GateHeld::default();
        let mut bound = 0u64;
        let before = live_bytes();
        reset_peak();
        for (offset, (kind, key, value)) in records.iter().enumerate() {
            bound = bound.max(held.feed(*kind, key.len(), value));
            // As the scan does: the record copied out of its window, then fed.
            let rec = Record {
                ts: 1,
                kind: *kind,
                key: key.clone(),
                value: value.clone(),
            };
            gate.feed(offset as u64, rec, |_, r| drop(r));
        }
        let measured = (peak_bytes() - before) as u64;
        assert!(
            measured <= bound,
            "{name}: the gate held {measured} B, the bound counts {bound} B"
        );
    }
}

/// A batch cut short by another header, in a snapshot's tail and in a full
/// scan: the bound counts at least what the gate holds of those records.
#[tokio::test]
async fn a_cut_batch_followed_by_another_is_in_the_bound_from_a_snapshot_and_without() {
    use crate::record::encode_record;
    use std::os::unix::fs::FileExt;
    let member = vec![7u8; 4 << 20];
    // A header whose value is wide past its count: its copy, not its key,
    // is what the tail's summary does not count.
    let mut wide_value = 2u32.to_le_bytes().to_vec();
    wide_value.resize(6 << 20, 0);
    for snapshot in [true, false] {
        let d = tempfile::TempDir::new().unwrap();
        {
            let v = VLog::open(d.path()).await.unwrap();
            v.set(b"before", b"1", Durability::Kernel).await.unwrap();
            if snapshot {
                v.write_snapshot().await.unwrap();
            }
            let keys: Vec<Vec<u8>> = (0..4).map(|i| format!("member-{i}").into_bytes()).collect();
            let pairs: Vec<(&[u8], &[u8])> = keys
                .iter()
                .map(|k| (k.as_slice(), member.as_slice()))
                .collect();
            v.set_many(&pairs, Durability::Kernel).await.unwrap();
            v.flush().await.unwrap();
        }
        // The fourth member overwritten by another header and two members:
        // the first batch is cut after three.
        let seg = segment_path(d.path(), 0);
        let bytes = std::fs::read(&seg).unwrap();
        let at =
            bytes.windows(8).position(|w| w == b"member-3").unwrap() - crate::record::HEADER_SIZE;
        let mut tail = encode_record(b"h", &wide_value, RecordKind::BatchBegin, 1 << 40);
        for i in 0..2 {
            tail.extend(encode_record(
                format!("other-{i}").as_bytes(),
                b"v",
                RecordKind::Scalar,
                (1 << 40) + 1 + i,
            ));
        }
        // What is left of the old member, zeros: the log ends there.
        let old = padded_record_size(8, member.len());
        tail.resize(tail.len().max(old), 0);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&seg)
            .unwrap()
            .write_all_at(&tail, at as u64)
            .unwrap();
        // Held at once when the new header is copied: three members, the
        // gate's four slots, the header's copy, and the window it is in.
        let slots = 4 * std::mem::size_of::<(u64, crate::record::Record)>() as u64;
        let header = 1 + wide_value.len() as u64;
        let held = 3 * (8 + member.len() as u64)
            + slots
            + header
            + padded_record_size(1, wide_value.len()) as u64;
        let b = open_bound(d.path()).unwrap();
        assert_eq!(b.from_snapshot, snapshot, "{b:?}");
        assert!(held > 24 << 20, "the fixture holds {held} B");
        assert!(
            b.scratch >= held,
            "snapshot {snapshot}: a scratch of {} B for {held} B held by the gate",
            b.scratch
        );
    }
}

/// A store with a one-byte value cache, as a conversion's destination keeps
/// it, holds its own structures, a first read's buffer, its cache and its
/// index inside [`OpenBound::resident`] once written and read: the cache
/// takes no share of the allowance the rest needs. Bytes of the whole
/// process, so run alone.
#[tokio::test]
async fn a_store_with_a_one_byte_cache_holds_it_inside_the_resident_allowance() {
    use crate::counting_allocator::{global_live_bytes, global_peak_bytes, reset_global_peak};
    const KEYS: usize = 64;
    const VALUE: usize = 8 << 10;
    let d = tempfile::TempDir::new().unwrap();
    let before = global_live_bytes();
    reset_global_peak();
    let v = VLog::open(d.path()).await.unwrap();
    v.set_cache_budget(1);
    let opened = global_peak_bytes() - before;
    for round in 0..3u8 {
        for i in 0..KEYS {
            v.set(
                format!("k{i:04}").as_bytes(),
                &vec![round; VALUE],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
    }
    v.flush().await.unwrap();
    for i in 0..KEYS {
        assert_eq!(
            v.get(format!("k{i:04}").as_bytes())
                .await
                .unwrap()
                .map(|b| b.len()),
            Some(VALUE)
        );
    }
    let held = (global_live_bytes() - before) as u64;
    let (cached, _, keys, budget) = v.cache_stats();
    let allowance = OPEN_FIXED + OPEN_PER_SEGMENT * v.segment_count() as u64;
    println!(
        "RESIDENT opened={opened} held={held} allowance={allowance} segments={} keys={keys}",
        v.segment_count()
    );
    drop(v);
    assert_eq!((cached, budget), (0, 1), "the cache keeps nothing");
    assert!(
        held <= allowance,
        "the store held {held} B past an allowance of {allowance} B"
    );
}

/// What one store with a one-byte cache holds once written, flushed and read
/// back, by what grows it: `keys` keys of `value` bytes over `tenants`
/// tenants, in segments of `max_seg` bytes. Process bytes, so run alone.
async fn held_by(max_seg: u64, keys: usize, tenants: usize, value: usize) -> (u64, usize) {
    use crate::counting_allocator::global_live_bytes;
    let d = tempfile::TempDir::new().unwrap();
    let written = vec![1u8; value];
    let key = |i: usize| {
        let mut k = (1 + (i % tenants) as u128).to_le_bytes().to_vec();
        k.extend_from_slice(format!("k{i:06}").as_bytes());
        k
    };
    let before = global_live_bytes();
    let v = VLog::open_with_max_segment(d.path(), max_seg)
        .await
        .unwrap();
    v.set_cache_budget(1);
    for i in 0..keys {
        v.set(&key(i), &written, Durability::Relaxed).await.unwrap();
    }
    v.flush().await.unwrap();
    assert_eq!(v.get(&key(0)).await.unwrap().map(|b| b.len()), Some(value));
    let held = (global_live_bytes() - before) as u64;
    let segments = v.segment_count();
    drop(v);
    (held, segments)
}

/// The resident allowance by its parts: the fixed part of one store against
/// [`OPEN_FIXED`], and the growth per key, per tenant and per segment, each
/// measured with the others held still.
#[tokio::test]
async fn a_store_s_resident_bytes_by_what_grows_them() {
    const SEG: u64 = MAX_SEGMENT_SIZE;
    // Once, what the process keeps for good from its first store: not the
    // store's.
    held_by(SEG, 1025, 257, 8 << 10).await;
    let (fixed, one) = held_by(SEG, 1, 1, 64).await;
    let (keyed, _) = held_by(SEG, 1025, 1, 64).await;
    let (one_tenant, _) = held_by(SEG, 257, 1, 64).await;
    let (tenanted, _) = held_by(SEG, 257, 257, 64).await;
    let (unrotated, _) = held_by(SEG, 256, 1, 8 << 10).await;
    let (rotated, segments) = held_by(64 << 10, 256, 1, 8 << 10).await;
    let per = |grown: u64, base: u64, n: usize| (grown as f64 - base as f64) / n as f64;
    println!(
        "PARTS fixed={fixed} segments={one} per_key={:.1} per_tenant={:.1} per_segment={:.1} rotated_segments={segments} unrotated={unrotated} rotated={rotated}",
        per(keyed, fixed, 1024),
        per(tenanted, one_tenant, 256),
        per(rotated, unrotated, segments - 1),
    );
    assert_eq!(one, 1);
    assert!(
        fixed <= OPEN_FIXED,
        "one store's fixed part {fixed} B past {OPEN_FIXED} B"
    );
    assert!(
        per(rotated, unrotated, segments - 1) <= OPEN_PER_SEGMENT as f64,
        "a segment's growth past {OPEN_PER_SEGMENT} B"
    );
}

/// The credits a store's rotations hold cover, under `model`, the most the
/// process holds while each write runs. A write's own bytes are measured,
/// not assumed: the most any write before the first rotation peaks over
/// what was live before it. From the window's start, every write's peak is
/// then at most the most credit held during it plus that. A credit counts
/// while its holder keeps it. One key overwritten, so nothing else grows;
/// after one discarded store, so the process's one-time bytes are out of the
/// window. Process bytes, so run alone.
async fn rotations_cover_every_write_s_peak(model: skeg_platform::DurabilityModel) {
    use crate::counting_allocator::{global_live_bytes, global_peak_bytes, reset_global_peak};
    skeg_platform::durability::set_durability_model_for_tests(model);
    held_by(MAX_SEGMENT_SIZE, 1025, 257, 8 << 10).await;
    let d = tempfile::TempDir::new().unwrap();
    let value = vec![7u8; 8 << 10];
    let v = VLog::open_with_max_segment(d.path(), 64 << 10)
        .await
        .unwrap();
    v.set_cache_budget(1);
    v.set(b"k", &value, Durability::Relaxed).await.unwrap();
    let credits = std::sync::Arc::new(Credits::default());
    v.hold_growth(asking(&credits));
    // (peak, live before, most credit, rotated) per write; made before the
    // window opens.
    let mut writes = Vec::with_capacity(200);
    let (start, at_start) = (global_live_bytes(), v.segment_count());
    for _ in 0..200 {
        let (before, segments) = (global_live_bytes() - start, v.segment_count());
        reset_global_peak();
        credits.reset_most();
        v.set(b"k", &value, Durability::Relaxed).await.unwrap();
        writes.push((
            global_peak_bytes() - start,
            before,
            credits.most() as isize,
            v.segment_count() > segments,
        ));
    }
    let first = writes.iter().position(|w| w.3).expect("a rotation");
    assert!(first >= 2, "{first} writes before the first rotation");
    let own = writes[..first]
        .iter()
        .map(|&(peak, before, _, _)| peak - before)
        .max()
        .unwrap();
    let mut least = isize::MAX;
    for (i, &(peak, _, most, rotated)) in writes.iter().enumerate() {
        least = least.min(most + own - peak);
        assert!(
            peak <= most + own,
            "{model:?} write {i} (rotated: {rotated}): peaked {peak} B, credits {most} B and its own {own} B"
        );
    }
    let past_own = writes
        .iter()
        .filter(|w| w.3)
        .map(|&(peak, before, _, _)| peak - before - own)
        .max()
        .unwrap();
    let rotations = v.segment_count() - at_start;
    println!(
        "PEAKS {model:?} rotations={rotations} own={own} held={} least_margin={least} rotation_past_own={past_own}",
        credits.held()
    );
    assert!(rotations >= 20, "{rotations} rotations");
}

/// A store's hold for a test: every credit it hands out counted by `credits`,
/// those for the runtime kept by `credits` itself.
fn asking(
    credits: &std::sync::Arc<Credits>,
) -> impl FnMut(u64, Keeper) -> std::io::Result<Box<dyn Send>> + 'static {
    let credits = std::sync::Arc::clone(credits);
    move |bytes, keeper| {
        let credit = credits.hold(bytes);
        match keeper {
            Keeper::Store => Ok(credit),
            Keeper::Runtime => {
                credits
                    .for_runtime
                    .fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
                credits.kept.lock().unwrap().push(credit);
                Ok(Box::new(()))
            }
        }
    }
}

/// The credits a test's hold hands out: what is held now, and the most held
/// since the last reset; the committer shares held now; once watched, what
/// each release left.
#[derive(Default)]
struct Credits {
    held: std::sync::atomic::AtomicU64,
    most: std::sync::atomic::AtomicU64,
    committers: std::sync::atomic::AtomicU64,
    watching: std::sync::atomic::AtomicBool,
    /// Per release while watched: the process's live bytes, then after it
    /// the credit the store's structures hold, the credit kept for the
    /// runtime, and the committer shares.
    releases: std::sync::Mutex<Vec<(isize, u64, u64, u64)>>,
    /// What the hold keeps for the runtime: the test's runtime outlives it.
    kept: std::sync::Mutex<Vec<Box<dyn Send>>>,
    /// Bytes of those.
    for_runtime: std::sync::atomic::AtomicU64,
}

impl Credits {
    fn hold(self: &std::sync::Arc<Self>, bytes: u64) -> Box<dyn Send> {
        use std::sync::atomic::Ordering::SeqCst;
        let now = self.held.fetch_add(bytes, SeqCst) + bytes;
        self.most.fetch_max(now, SeqCst);
        if bytes == SEGMENT_COMMITTER {
            self.committers.fetch_add(1, SeqCst);
        }
        Box::new(Credit(std::sync::Arc::clone(self), bytes))
    }

    /// From here on, each release records what it left; room made first.
    fn watch(&self) {
        self.releases.lock().unwrap().reserve(1024);
        self.watching
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn releases(&self) -> Vec<(isize, u64, u64, u64)> {
        self.releases.lock().unwrap().clone()
    }

    /// What the store's structures keep: all held but the runtime's.
    fn by_store(&self) -> u64 {
        self.held() - self.for_runtime.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn committers(&self) -> u64 {
        self.committers.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn held(&self) -> u64 {
        self.held.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn most(&self) -> u64 {
        self.most.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn reset_most(&self) {
        self.most
            .store(self.held(), std::sync::atomic::Ordering::SeqCst);
    }
}

struct Credit(std::sync::Arc<Credits>, u64);

impl Drop for Credit {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::SeqCst;
        self.0.held.fetch_sub(self.1, SeqCst);
        if self.1 == SEGMENT_COMMITTER {
            self.0.committers.fetch_sub(1, SeqCst);
        }
        if self.0.watching.load(SeqCst) {
            // Its own box is freed right after: not what it covered.
            let live = crate::counting_allocator::global_live_bytes()
                - std::mem::size_of::<Self>() as isize;
            let after = (
                self.0.by_store(),
                self.0.for_runtime.load(SeqCst),
                self.0.committers(),
            );
            self.0
                .releases
                .lock()
                .unwrap()
                .push((live, after.0, after.1, after.2));
        }
    }
}

/// A store of 64 KiB segments holding `credits`, and an 8 KiB value.
async fn rotating(dir: &std::path::Path, credits: &std::sync::Arc<Credits>) -> (VLog, Vec<u8>) {
    let v = VLog::open_with_max_segment(dir, 64 << 10).await.unwrap();
    v.set_cache_budget(1);
    v.hold_growth(asking(credits));
    (v, vec![7u8; 8 << 10])
}

/// A rotation whose preparation fails leaves the segment list's grown
/// capacity paid: the list keeps the capacity, so a credit stays for it.
#[tokio::test]
async fn a_failed_preparation_leaves_the_list_s_growth_paid() {
    use crate::failpoint::{ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at};
    let d = tempfile::TempDir::new().unwrap();
    let credits = std::sync::Arc::new(Credits::default());
    let (v, value) = rotating(d.path(), &credits).await;
    let full = |v: &VLog| {
        let segs = v.inner.read_segments.borrow();
        segs.len() == segs.capacity()
    };
    for _ in 0..400 {
        if full(&v) {
            break;
        }
        v.set(b"k", &value, Durability::Relaxed).await.unwrap();
    }
    assert!(full(&v), "the list never filled");
    let (capacity, held) = (
        v.inner.read_segments.borrow().capacity(),
        credits.by_store(),
    );
    arm_reclaim_at(ReclaimFailpoint::RotationSync, 0);
    let mut failed = false;
    for _ in 0..20 {
        if v.set(b"k", &value, Durability::Relaxed).await.is_err() {
            failed = true;
            break;
        }
    }
    disarm_reclaim_at(ReclaimFailpoint::RotationSync, 0);
    assert!(failed, "no rotation was tried");
    let grown = v.inner.read_segments.borrow().capacity() - capacity;
    assert!(grown > 0, "the failed rotation did not grow the list");
    let paid = credits.by_store() - held;
    let owed = (grown * std::mem::size_of::<ReadSegment>()) as u64;
    assert!(
        paid >= owed,
        "the list grew by {owed} B and {paid} B of credit stayed after its rotation failed"
    );
}

/// A write abandoned while its rotation's preparation is waiting leaves the
/// preparation its credit: held while the preparation runs, given back once
/// it is done.
#[tokio::test]
// The failpoint gate is a std guard held across awaits on purpose: the test
// parks a background task on it. One test at a time, no other holder.
#[allow(clippy::await_holding_lock)]
async fn an_abandoned_preparation_keeps_its_credit_while_it_runs() {
    use crate::failpoint::rotation_gate;
    let d = tempfile::TempDir::new().unwrap();
    let credits = std::sync::Arc::new(Credits::default());
    let (v, value) = rotating(d.path(), &credits).await;
    let held = credits.by_store();
    let gate = rotation_gate::close();
    let entered = rotation_gate::entered();
    {
        let mut writing = Box::pin(async {
            loop {
                v.set(b"k", &value, Durability::Relaxed).await.unwrap();
            }
        });
        while rotation_gate::entered() == entered {
            tokio::select! {
                biased;
                _ = &mut writing => unreachable!(),
                () = tokio::task::yield_now() => {}
            }
        }
    }
    // The write is gone; its preparation is waiting at the gate.
    let parked = credits.by_store();
    drop(gate);
    assert!(
        parked >= held + SEGMENT_STORE,
        "the preparation runs on {} B of credit, past the {held} B held before it",
        parked - held
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while credits.by_store() > parked - SEGMENT_STORE {
        assert!(
            std::time::Instant::now() < deadline,
            "the preparation's credit stayed after it ended: {} B",
            credits.by_store()
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Under `model`, every credit a store's rotations hold outlives what it
/// covers. From the store's end, each release leaves held at least what is
/// live then and freed by the time every committer of the store is gone -
/// the task cell a scheduler frees after its future, the table a shared
/// committer keeps. What counts as held: the store's credits, and of those
/// kept for the runtime only the cells of the committers still there and
/// of the one going, which are all that can be live in the window: every
/// preparation ended before it. Detaches are held back until the store is
/// dropped, so what the store frees itself is out of the window. Process
/// bytes, so run alone.
async fn credits_outlive_what_they_cover(model: skeg_platform::DurabilityModel) {
    use crate::failpoint::detach_gate;
    skeg_platform::durability::set_durability_model_for_tests(model);
    let device_global = model == skeg_platform::DurabilityModel::DeviceGlobal;
    let d = tempfile::TempDir::new().unwrap();
    let credits = std::sync::Arc::new(Credits::default());
    let detached = detach_gate::counts().1;
    let (v, value) = rotating(d.path(), &credits).await;
    for _ in 0..120 {
        v.set(b"k", &value, Durability::Relaxed).await.unwrap();
    }
    v.flush().await.unwrap();
    // The open's segment and each rotation's: each attached once.
    let attached = v.segment_count() as u64;
    assert!(attached > MAX_SEALING as u64 + 2, "{attached} segments");
    let gate = detach_gate::close();
    drop(v);
    credits.watch();
    drop(gate);
    while credits.committers() > 0 || device_global && detach_gate::counts().1 < detached + attached
    {
        tokio::task::yield_now().await;
        std::thread::yield_now();
    }
    let after = crate::counting_allocator::global_live_bytes();
    let releases = credits.releases();
    assert!(!releases.is_empty(), "nothing released after the store");
    let cell = GroupCommitter::task_cell();
    for (i, &(live, by_store, for_runtime, committers)) in releases.iter().enumerate() {
        let held = by_store + for_runtime.min((committers + 1) * cell);
        assert!(
            live - after <= held as isize,
            "{model:?} release {i} of {}: {} B live then and freed later, {held} B of credit held",
            releases.len(),
            live - after
        );
    }
    if device_global {
        let (files, room) = detach_gate::table();
        assert_eq!(files, 0, "files left in the shared committer");
        assert!(
            room == 0 || credits.by_store() > 0,
            "the shared committer's empty table keeps room for {room} files on no credit"
        );
    }
}

#[tokio::test]
async fn credits_outlive_what_they_cover_per_file() {
    credits_outlive_what_they_cover(skeg_platform::DurabilityModel::PerFile).await;
}

#[tokio::test]
async fn credits_outlive_what_they_cover_device_global() {
    credits_outlive_what_they_cover(skeg_platform::DurabilityModel::DeviceGlobal).await;
}

#[tokio::test]
async fn rotations_cover_every_write_s_peak_per_file() {
    rotations_cover_every_write_s_peak(skeg_platform::DurabilityModel::PerFile).await;
}

#[tokio::test]
async fn rotations_cover_every_write_s_peak_device_global() {
    rotations_cover_every_write_s_peak(skeg_platform::DurabilityModel::DeviceGlobal).await;
}

/// A key of `tenant`.
fn owned(tenant: usize) -> Vec<u8> {
    let mut k = (1 + tenant as u128).to_le_bytes().to_vec();
    k.extend_from_slice(b"k");
    k
}

/// One growth of a tenant table as its hold saw it, on the growing thread:
/// the credit before it, the credit asked for it, the most the thread
/// allocated past where it started, its net change, the credit after.
#[derive(Clone, Copy, Debug)]
struct Growth {
    old: u64,
    asked: u64,
    peak: isize,
    net: isize,
    settled: u64,
}

/// A test's table hold: refuses from ask `refuse_at` on, sees each growth.
#[derive(Debug)]
struct TableProbe {
    credit: u64,
    asks: usize,
    refuse_at: usize,
    growing: Option<(u64, u64, isize)>,
    growths: Vec<Growth>,
}

/// Dropped with the hold: the thread's live bytes at that moment.
struct HoldGone(std::sync::Arc<std::sync::atomic::AtomicIsize>);

impl Drop for HoldGone {
    fn drop(&mut self) {
        self.0.store(
            crate::counting_allocator::live_bytes(),
            std::sync::atomic::Ordering::SeqCst,
        );
    }
}

type Probed = std::sync::Arc<std::sync::Mutex<TableProbe>>;

/// A held shared disk and what its hold sees; `gone` set when the hold goes.
fn probed_disk(
    refuse_at: usize,
) -> (
    SharedTenantDisk,
    Probed,
    std::sync::Arc<std::sync::atomic::AtomicIsize>,
) {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let probe = std::sync::Arc::new(std::sync::Mutex::new(TableProbe {
        credit: 0,
        asks: 0,
        refuse_at,
        growing: None,
        growths: Vec::with_capacity(64),
    }));
    let gone = std::sync::Arc::new(std::sync::atomic::AtomicIsize::new(isize::MIN));
    let (seen, guard) = (
        std::sync::Arc::clone(&probe),
        HoldGone(std::sync::Arc::clone(&gone)),
    );
    let disk = new_shared_disk_held(Box::new(move |total| {
        let _guard = &guard;
        let mut t = seen.lock().unwrap();
        t.asks += 1;
        if t.asks >= t.refuse_at {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                "the test's table hold refuses",
            ));
        }
        if total > t.credit {
            let old = t.credit;
            t.credit = total;
            t.growing = Some((old, total, live_bytes()));
            reset_peak();
        } else {
            let (peak, live) = (peak_bytes(), live_bytes());
            t.credit = total;
            if let Some((old, asked, mark)) = t.growing.take() {
                t.growths.push(Growth {
                    old,
                    asked,
                    peak: peak - mark,
                    net: live - mark,
                    settled: total,
                });
            }
        }
        Ok(())
    }));
    (disk, probe, gone)
}

/// Each growth a hold saw covered: the new table fits what was asked beside
/// the old one, at its peak, and the credit left covers the table left.
fn check_growths(probe: &Probed, at_least: usize) {
    let t = probe.lock().unwrap();
    assert!(
        t.growths.len() >= at_least,
        "{} growths reached the hold, at least {at_least} expected: {t:?}",
        t.growths.len()
    );
    assert_eq!(
        t.growths[0].old, 0,
        "the first growth was not from nothing: {:?}",
        t.growths[0]
    );
    for g in &t.growths {
        assert!(g.peak > 0, "a growth that allocated nothing: {g:?}");
        assert!(
            g.peak as u64 <= g.asked - g.old,
            "the new table past what was asked beside the old one: {g:?}"
        );
        let (paid, grew) = ((g.settled - g.old) as isize, g.net);
        assert!(
            grew <= paid && paid - grew <= 16,
            "the credit left does not follow the table left: {g:?}"
        );
    }
}

/// A read-only open's recovery asks for the table as it fills it, from its
/// first entry, each resize covered at its peak, both tables together.
#[tokio::test]
async fn recovery_pays_for_the_tenant_table_as_it_grows() {
    let d = tempfile::TempDir::new().unwrap();
    {
        let v = VLog::open(d.path()).await.unwrap();
        for t in 0..300 {
            v.set(&owned(t), b"v", Durability::Relaxed).await.unwrap();
        }
        v.flush().await.unwrap();
    }
    let (disk, probe, _) = probed_disk(usize::MAX);
    let v = VLog::open_read_only_with_shared_disk(d.path(), disk.clone())
        .await
        .unwrap();
    check_growths(&probe, 8);
    let (room, credit) = disk.lock().table();
    assert!(room >= 300, "room for {room} tenants");
    assert_eq!(credit, probe.lock().unwrap().credit);
    drop(v);
}

/// A write for a new tenant asks before its table grows. A refusal fails the
/// write, as what the hold said, with nothing of it counted or written; the
/// table and its credit stay as they were, and tenants already in it write on.
#[tokio::test]
async fn a_new_tenant_past_the_hold_is_refused_before_it_is_counted() {
    let d = tempfile::TempDir::new().unwrap();
    // Two asks for each of the first two growths: the third refused.
    let (disk, probe, _) = probed_disk(5);
    let v = VLog::open_with_shared_disk(d.path(), disk.clone())
        .await
        .unwrap();
    let mut refused = None;
    for t in 0..64 {
        if let Err(e) = v.set(&owned(t), b"v", Durability::Relaxed).await {
            refused = Some((t, e));
            break;
        }
    }
    let (t, e) = refused.expect("no write was refused although the hold refuses");
    assert!(
        matches!(&e, Error::Io(io) if io.kind() == std::io::ErrorKind::OutOfMemory),
        "tenant {t}: {e}"
    );
    assert_eq!(
        v.tenant_disk_bytes(1 + t as u128),
        0,
        "the refused tenant was counted"
    );
    assert_eq!(
        v.get(&owned(t)).await.unwrap(),
        None,
        "the refused write landed"
    );
    check_growths(&probe, 2);
    let (room, credit) = disk.lock().table();
    assert_eq!(room, t, "the refused growth moved the table");
    assert_eq!(credit, probe.lock().unwrap().credit);
    v.set(&owned(0), b"again", Durability::Relaxed)
        .await
        .unwrap();
}

/// A tenant's entry going at zero gives nothing of the table back: the
/// capacity stays, on all of its credit, until the table itself goes, and
/// only then does the hold.
#[tokio::test]
async fn tenants_leaving_give_nothing_of_the_table_back() {
    use crate::counting_allocator::live_bytes;
    let d = tempfile::TempDir::new().unwrap();
    let (disk, probe, gone) = probed_disk(usize::MAX);
    let v = VLog::open_with_shared_disk(d.path(), disk.clone())
        .await
        .unwrap();
    for t in 0..300 {
        v.set(&owned(t), b"v", Durability::Relaxed).await.unwrap();
    }
    check_growths(&probe, 8);
    let (asks, credit) = {
        let t = probe.lock().unwrap();
        (t.asks, t.credit)
    };
    for t in 0..300 {
        v.del(&owned(t), Durability::Relaxed).await.unwrap();
        assert_eq!(v.tenant_disk_bytes(1 + t as u128), 0, "tenant {t} stayed");
    }
    assert_eq!(
        probe.lock().unwrap().asks,
        asks,
        "a tenant leaving asked its hold for something"
    );
    assert_eq!(
        disk.lock().table().1,
        credit,
        "the table's credit moved with its entries"
    );
    assert!(disk.lock().table().0 >= 300, "the table shrank");
    drop(v);
    assert_eq!(
        gone.load(std::sync::atomic::Ordering::SeqCst),
        isize::MIN,
        "the hold went while its table is there"
    );
    drop(disk);
    let left = gone.load(std::sync::atomic::Ordering::SeqCst) - live_bytes();
    assert!(
        left < credit as isize / 2,
        "{left} B still live when the hold went, of a table of {credit} B: it went before the table"
    );
}

/// A write that grew the table and then failed, or was abandoned, takes its
/// tenant's entry with it and leaves the capacity, which stays paid.
#[tokio::test]
// The failpoint gate is a std guard held across awaits on purpose: the test
// parks a background task on it. One test at a time, no other holder.
#[allow(clippy::await_holding_lock)]
async fn a_failed_or_abandoned_write_leaves_its_table_growth_paid() {
    use crate::failpoint::{ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at, rotation_gate};
    let d = tempfile::TempDir::new().unwrap();
    let (disk, probe, _) = probed_disk(usize::MAX);
    let v = VLog::open_shared_mode(d.path(), 64 << 10, disk.clone(), false, None)
        .await
        .unwrap();
    // Every write past the first rotates.
    let value = vec![9u8; 40 << 10];
    let mut next = 0;
    let room = |disk: &SharedTenantDisk, used: usize| disk.lock().table().0 - used;
    let fill = async |next: &mut usize| {
        while *next == 0 || room(&disk, *next) > 0 {
            v.set(&owned(*next), &value, Durability::Relaxed)
                .await
                .unwrap();
            *next += 1;
        }
    };
    fill(&mut next).await;
    // The tenant that grows the table fails at its rotation.
    let before = disk.lock().table();
    arm_reclaim_at(ReclaimFailpoint::RotationSync, 0);
    let failed = v.set(&owned(next), &value, Durability::Relaxed).await;
    disarm_reclaim_at(ReclaimFailpoint::RotationSync, 0);
    assert!(
        failed.is_err(),
        "the rotation failpoint did not fail the write"
    );
    let after = disk.lock().table();
    assert!(
        after.0 > before.0,
        "the failed write did not grow the table: {before:?} {after:?}"
    );
    assert_eq!(
        v.tenant_disk_bytes(1 + next as u128),
        0,
        "the failed write's tenant stayed"
    );
    assert!(
        after.1 > before.1,
        "the grown table's credit went with the failed write: {before:?} {after:?}"
    );
    check_growths(&probe, 2);
    fill(&mut next).await;
    // The tenant that grows it next is abandoned at its rotation.
    let before = disk.lock().table();
    let gate = rotation_gate::close();
    let entered = rotation_gate::entered();
    {
        let key = owned(next);
        let mut writing = Box::pin(v.set(&key, &value, Durability::Relaxed));
        while rotation_gate::entered() == entered {
            tokio::select! {
                biased;
                _ = &mut writing => panic!("the write ended before its rotation"),
                () = tokio::task::yield_now() => {}
            }
        }
    }
    let after = disk.lock().table();
    drop(gate);
    assert!(
        after.0 > before.0,
        "the abandoned write did not grow the table: {before:?} {after:?}"
    );
    assert_eq!(
        v.tenant_disk_bytes(1 + next as u128),
        0,
        "the abandoned write's tenant stayed"
    );
    assert!(
        after.1 > before.1,
        "the grown table's credit went with the abandoned write: {before:?} {after:?}"
    );
}
