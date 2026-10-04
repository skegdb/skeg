//! [`open_bound`] against what an open then holds: never fewer keys or key
//! bytes than the index, from the snapshot and its tail or from a full scan,
//! whatever the preallocation.

use super::*;

async fn store(dir: &Path, before: u64, after: u64) {
    let v = VLog::open(dir).await.unwrap();
    for i in 0..before {
        v.set(format!("k{i:06}").as_bytes(), &[7u8; 40], Durability::Relaxed).await.unwrap();
    }
    if before > 0 {
        v.write_snapshot().await.unwrap();
    }
    for i in 0..after {
        // Overwrites and new keys: a tail counts each record.
        v.set(format!("k{:06}", i * 3).as_bytes(), &[9u8; 40], Durability::Relaxed).await.unwrap();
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
    assert!(b.keys >= keys && b.key_bytes >= key_bytes, "{b:?} for {keys} keys of {key_bytes} bytes");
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
        match damage {
            "absent" => std::fs::remove_file(&snap).unwrap(),
            _ => {
                let mut bytes = std::fs::read(&snap).unwrap();
                let at = bytes.len() / 2;
                bytes[at] ^= 0xff;
                std::fs::write(&snap, bytes).unwrap();
            }
        }
        let b = open_bound(d.path()).unwrap();
        let (keys, key_bytes) = held(d.path()).await;
        assert!(!b.from_snapshot, "{damage}: {b:?}");
        assert!(b.keys >= keys && b.key_bytes >= key_bytes, "{damage}: {b:?}");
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
        assert!(matches!(v.get_bounded_sync(&k, size - 1).unwrap(), BoundedGet::Oversize { record_bytes } if record_bytes == size));
    }
    assert!(matches!(v.get_bounded_sync(b"absent", 1 << 20).unwrap(), BoundedGet::Missing));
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
    v.set(b"small", &[1u8; 100], Durability::Kernel).await.unwrap();
    v.set(b"large", &vec![2u8; 2 << 20], Durability::Kernel).await.unwrap();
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
                if allow || want <= crate::segment::SCAN_WINDOW { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
            },
            |_, _| ControlFlow::Continue(()),
        )
        .unwrap();
        let held = peak_bytes() - before;
        // The first chunk is asked for too, before the wide record's window;
        // after it, the window is let go and the next chunk asked again.
        let chunk = crate::segment::SCAN_WINDOW;
        let expected = if allow { vec![chunk, wide, chunk] } else { vec![chunk, wide] };
        assert_eq!(asked, expected, "allow {allow}");
        if allow {
            assert!(!matches!(stop, crate::segment::ScanStop::WindowRefused { .. }), "{stop:?}");
            assert!(held as usize <= wide + 4096, "held {held} for a window of {wide}");
        } else {
            assert_eq!(stop, crate::segment::ScanStop::WindowRefused { window: wide });
            assert!((held as usize) < crate::segment::SCAN_WINDOW + 4096, "held {held} before the window was allowed");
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
    for (from, to) in [(0u64, 0u64), (3000, 3000), (0, 100), (1000, 3000), (0, 3 << 20)] {
        let before = live_bytes();
        reset_peak();
        assert!(crate::verify::zeros(&pf, from, to).unwrap(), "[{from}, {to})");
        let held = (peak_bytes() - before) as u64;
        assert!(held <= (to - from).min(crate::segment::ZERO_CHECK as u64), "[{from}, {to}): {held} B held");
    }
    bytes[(5 << 19) + 3] = 1;
    std::fs::write(&path, &bytes).unwrap();
    let pf = PlatformFile::open_read_only(&path).unwrap();
    assert!(!crate::verify::zeros(&pf, 0, 3 << 20).unwrap(), "a byte past the first window was skipped");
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
        let expected: Vec<usize> = if content.is_empty() { Vec::new() } else { vec![content.len()] };
        assert_eq!(asked, expected, "{name}");
        assert!(held <= content.len(), "{name}: {held} B held for a file of {}", content.len());
    }
}

/// The winners' cache holds a slot per key offered, rounded up, never past
/// its ceiling, and nothing before the first; versions of one key add none.
#[test]
fn the_winners_cache_grows_with_the_records_offered() {
    let entry = |i: u32| IndexEntry { fingerprint: 0, segment_id: 0, _pad: 0, offset: i * 128, size: 128 };
    for (ceiling, records, slots) in [(RECOVERY_META_SLOTS, 0u32, 0usize), (RECOVERY_META_SLOTS, 1, 64), (RECOVERY_META_SLOTS, 100, 128), (64, 100, 64), (0, 100, 0)] {
        let mut w = RecoveryWinners::new(ceiling);
        for i in 0..records {
            w.offer(format!("k{i}").as_bytes(), entry(i), 1, RecordKind::Scalar, &[]).unwrap();
        }
        assert_eq!(w.meta.slots.len(), slots, "ceiling {ceiling}, {records} records");
        assert_eq!(w.meta.slots.len(), recovery_cache_slots(u64::from(records), ceiling));
    }
    // The held version's time comes from the cache: no segment is read.
    let mut w = RecoveryWinners::new(RECOVERY_META_SLOTS);
    for (i, ts) in [(0u32, 1u64), (1, 2), (2, 3)] {
        w.offer(b"k0", entry(i), ts, RecordKind::Scalar, &[]).unwrap();
    }
    assert_eq!(w.meta.slots.len(), recovery_cache_slots(1, RECOVERY_META_SLOTS), "a second version grew the cache");
}

/// A store with no segment is opened without a scan: no window, no cache -
/// in the bound and in the open.
#[tokio::test]
async fn an_empty_store_opens_with_no_recovery_scratch() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    let d = tempfile::TempDir::new().unwrap();
    let b = open_bound(d.path()).unwrap();
    assert_eq!((b.keys, b.key_bytes, b.scratch), (0, 0, 0), "{b:?}");
    assert_eq!(b, empty_open_bound(), "a store not there yet opens as an empty one");
    let before = live_bytes();
    reset_peak();
    let v = VLog::open(d.path()).await.unwrap();
    let held = (peak_bytes() - before) as u64;
    drop(v);
    assert!(held <= b.resident, "the open held {held} B past a bound of {} B resident", b.resident);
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
    let cache = (recovery_cache_slots(b.keys, RECOVERY_META_SLOTS) * std::mem::size_of::<(u64, u64, RecordKind)>()) as u64;
    let window = crate::segment::SCAN_WINDOW as u64;
    let copied = 7 + 40;
    let reread = padded_record_size(7, 40) as u64;
    assert_eq!(b.scratch, copied + (window + reread).max(crate::segment::ZERO_CHECK as u64) + cache, "{b:?}");
}

/// A cache sized to a few keys still spreads aligned positions: consecutive
/// records of one segment land in many cells, not a handful.
#[test]
fn a_small_cache_spreads_aligned_positions_too() {
    for slots in [64usize, 128, 1 << 12] {
        let mut cache = RecordMetaCache::with_ceiling(slots);
        cache.grow_for(slots as u64);
        let cells: std::collections::HashSet<usize> = (0..slots as u32).map(|i| cache.slot_of(record_position(0, i * 128))).collect();
        assert!(cells.len() > slots / 2, "{slots} aligned positions reached {} of {slots} cells", cells.len());
    }
}
