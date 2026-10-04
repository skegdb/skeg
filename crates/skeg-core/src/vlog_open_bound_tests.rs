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
