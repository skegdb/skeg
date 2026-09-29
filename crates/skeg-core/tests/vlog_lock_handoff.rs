//! A writable open handed a lock opens only under the exclusive lock of the
//! directory it opens: that lock is what keeps two writers off one value
//! log, and a lock of another directory, or a shared one, or one whose lock
//! file is no longer the directory's, authorizes nothing there.

use std::path::Path;

use skeg_core::{Durability, VLog, new_shared_disk};
use skeg_platform::{DirLock, ExclusiveDirLock};

/// Every file under `dir`, with its bytes.
fn files(dir: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(files(&p));
        } else {
            out.insert(p.clone(), std::fs::read(&p).unwrap());
        }
    }
    out
}

async fn store(dir: &Path) {
    let v = VLog::open(dir).await.unwrap();
    v.set(b"k", b"v", Durability::Kernel).await.unwrap();
    drop(v);
}

#[tokio::test]
async fn a_lock_of_another_directory_opens_nothing() {
    let (a, b) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
    store(a.path()).await;
    store(b.path()).await;
    // B is open for writing elsewhere; A's lock must not let a second writer in.
    let writer = VLog::open(b.path()).await.unwrap();
    let lock_a = ExclusiveDirLock::acquire(a.path()).unwrap();
    let before = files(b.path());
    let opened = VLog::open_with_shared_disk_locked(b.path(), new_shared_disk(), lock_a).await;
    assert!(opened.is_err(), "a second writer opened B under A's lock");
    assert_eq!(files(b.path()), before, "the refused open touched B");
    drop(writer);
}

#[tokio::test]
async fn a_lock_whose_file_was_replaced_opens_nothing() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path()).await;
    let lock = ExclusiveDirLock::acquire(d.path()).unwrap();
    // The lock file is replaced: another process can now lock the new one,
    // so the old lock excludes nobody.
    let path = d.path().join(skeg_platform::LOCK_FILE);
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, b"").unwrap();
    let before = files(d.path());
    let opened = VLog::open_with_shared_disk_locked(d.path(), new_shared_disk(), lock).await;
    assert!(opened.is_err(), "opened under a lock of a file no longer the directory's");
    assert_eq!(files(d.path()), before, "the refused open touched the store");
}

#[tokio::test]
async fn the_directory_by_another_name_is_the_same_directory() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path()).await;
    let alias = tempfile::TempDir::new().unwrap();
    let link = alias.path().join("store");
    std::os::unix::fs::symlink(d.path(), &link).unwrap();
    let lock = ExclusiveDirLock::acquire(&link).unwrap();
    let v = VLog::open_with_shared_disk_locked(d.path(), new_shared_disk(), lock)
        .await
        .expect("the same directory by another name");
    assert_eq!(v.get(b"k").await.unwrap().as_deref(), Some(&b"v"[..]));
}

#[tokio::test]
async fn a_handed_lock_is_held_without_a_gap() {
    let d = tempfile::TempDir::new().unwrap();
    store(d.path()).await;
    let lock = ExclusiveDirLock::acquire(d.path()).unwrap();
    assert!(DirLock::acquire_exclusive(d.path()).is_err(), "held before the open");
    let v = VLog::open_with_shared_disk_locked(d.path(), new_shared_disk(), lock).await.unwrap();
    assert!(DirLock::acquire_exclusive(d.path()).is_err(), "held by the open store");
    drop(v);
}
