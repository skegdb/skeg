// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A writable open handed a lock opens only under the exclusive lock of the
//! directory it opens: that lock is what keeps two writers off one value
//! log, and a lock of another directory, or a shared one, or one whose lock
//! file is no longer the directory's, authorizes nothing there.

use std::path::Path;

use skeg_core::{Durability, VLog, new_shared_disk};
use skeg_platform::{DirLock, ExclusiveDirLock};

/// Length and a digest of a file's bytes, read a block at a time: a value
/// log segment is hundreds of megabytes, and holding every one in memory is
/// what exhausts a small machine.
fn digest(p: &Path) -> (u64, u64) {
    use std::hash::Hasher;
    use std::io::Read;
    let mut f = std::fs::File::open(p).unwrap();
    let (mut h, mut len, mut buf) = (
        std::collections::hash_map::DefaultHasher::new(),
        0u64,
        vec![0u8; 1 << 20],
    );
    loop {
        let n = f.read(&mut buf).unwrap();
        if n == 0 {
            return (len, h.finish());
        }
        h.write(&buf[..n]);
        len += n as u64;
    }
}

/// One entry of a store as the invariance oracle sees it: a regular file
/// by its length and a digest of its bytes, a link by its target - kept as
/// the bytes the filesystem holds, never through a lossy display - and never
/// one for the other.
#[derive(Debug, PartialEq, Eq)]
enum Entry {
    File(u64, u64),
    Symlink(Vec<u8>),
}

/// Every regular file and every symbolic link under `dir`, by path: what
/// "the store is unchanged" compares. Directories count only through what
/// they hold (an empty one is not recorded); metadata (times, permissions)
/// is outside it. Any error reading the tree, or an entry of another kind,
/// fails the test: an invariance check must not skip what it could not read.
fn files(dir: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Entry> {
    use std::os::unix::ffi::OsStrExt;
    let mut out = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let (p, kind) = (e.path(), e.file_type().unwrap());
        if kind.is_dir() {
            out.extend(files(&p));
        } else if kind.is_file() {
            let (len, hash) = digest(&p);
            out.insert(p.clone(), Entry::File(len, hash));
        } else if kind.is_symlink() {
            let target = std::fs::read_link(&p).unwrap();
            out.insert(
                p.clone(),
                Entry::Symlink(target.as_os_str().as_bytes().to_vec()),
            );
        } else {
            panic!("{} is neither a file, a directory nor a link", p.display());
        }
    }
    out
}

#[test]
fn the_oracle_tells_a_file_from_a_link_and_one_target_from_another() {
    use std::os::unix::ffi::OsStrExt;
    let d = tempfile::TempDir::new().unwrap();
    let p = d.path().join("x");
    std::fs::write(&p, b"-> target").unwrap();
    let as_file = files(d.path());
    std::fs::remove_file(&p).unwrap();
    std::os::unix::fs::symlink("target", &p).unwrap();
    assert_ne!(
        files(d.path()),
        as_file,
        "a link read as the file that spells it"
    );

    let t = |b: &[u8]| std::ffi::OsStr::from_bytes(b).to_owned();
    std::fs::remove_file(&p).unwrap();
    std::os::unix::fs::symlink(t(b"tar\xffget"), &p).unwrap();
    let one = files(d.path());
    std::fs::remove_file(&p).unwrap();
    std::os::unix::fs::symlink(t(b"tar\xfeget"), &p).unwrap();
    assert_ne!(files(d.path()), one, "two targets that display alike");
}

async fn store(dir: &Path) {
    let v = VLog::open(dir).await.unwrap();
    v.set(b"k", b"v", Durability::Kernel).await.unwrap();
    drop(v);
}

#[tokio::test]
async fn a_lock_of_another_directory_opens_nothing() {
    let (a, b) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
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
    assert!(
        opened.is_err(),
        "opened under a lock of a file no longer the directory's"
    );
    assert_eq!(
        files(d.path()),
        before,
        "the refused open touched the store"
    );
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
    assert!(
        DirLock::acquire_exclusive(d.path()).is_err(),
        "held before the open"
    );
    let v = VLog::open_with_shared_disk_locked(d.path(), new_shared_disk(), lock)
        .await
        .unwrap();
    assert!(
        DirLock::acquire_exclusive(d.path()).is_err(),
        "held by the open store"
    );
    drop(v);
}
