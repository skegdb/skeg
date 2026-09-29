//! A lock handed to a writable open is judged before the open reads any
//! data. The error a refused open reports cannot prove it - an open could
//! read, discard what it found and report the lock anyway - so the proof is
//! the probe that records every open reaching its data.

use super::*;
use crate::failpoint::data_reached;

async fn store(dir: &Path) {
    let v = VLog::open(dir).await.unwrap();
    v.set(b"k", b"v", Durability::Kernel).await.unwrap();
}

#[tokio::test]
async fn a_refused_lock_is_refused_before_the_data_is_read() {
    let (a, b) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
    store(a.path()).await;
    store(b.path()).await;
    let lock_a = skeg_platform::ExclusiveDirLock::acquire(a.path()).unwrap();
    // Creating the store reached its data once already.
    let reached_before = data_reached(b.path());
    let opened = VLog::open_with_shared_disk_locked(b.path(), new_shared_disk(), lock_a).await;
    assert!(opened.is_err(), "opened B under A's lock");
    assert_eq!(data_reached(b.path()), reached_before, "the refused open read B's data");

    // The probe is not mute: a lock that is B's reaches the data.
    let lock_b = skeg_platform::ExclusiveDirLock::acquire(b.path()).unwrap();
    let v = VLog::open_with_shared_disk_locked(b.path(), new_shared_disk(), lock_b).await.unwrap();
    assert_eq!(data_reached(b.path()), reached_before + 1, "the open read B's data");
    drop(v);
}
