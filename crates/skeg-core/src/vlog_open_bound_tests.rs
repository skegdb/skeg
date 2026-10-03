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
