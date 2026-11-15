// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Locking the conversion's source: nothing is read before the locks are held,
//! and a failure midway releases what it took.

use std::path::Path;

use super::*;
use crate::shard::ShardSet;

const SHARDS: usize = 3;

async fn made(dir: &Path) {
    let s = ShardSet::open(dir, SHARDS).unwrap();
    s.vindex_create("docs", 4, 1, 1).await.unwrap();
    for id in 0..30u64 {
        s.vset("docs", id, vec![1.0, id as f32, 0.5, 0.25], 0, None, None)
            .await
            .unwrap();
    }
    s.shutdown().await.unwrap();
    // A store closed in this process can hold its lock a moment longer, a
    // rotation's preparation on its way out: the fixture is handed over only
    // once every shard is free, as it would be after the server process
    // exited.
    for id in 0..SHARDS {
        drop(acquire_eventually(&shard(dir, id)));
    }
}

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

/// Every regular file under `dir` by path with its length and a digest of
/// its bytes: what "the source is unchanged" compares. Any error reading the
/// tree, or an entry that is not a file or a directory, fails the test.
fn files(dir: &Path) -> std::collections::BTreeMap<PathBuf, (u64, u64)> {
    let mut out = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let (p, kind) = (e.path(), e.file_type().unwrap());
        if kind.is_dir() {
            out.extend(files(&p));
        } else {
            assert!(kind.is_file(), "{} is not a file", p.display());
            out.insert(p.clone(), digest(&p));
        }
    }
    out
}

/// The lock of `dir`, once it is free. A lock released a moment ago can
/// still be held briefly when another test spawns a process: the child gets
/// a copy of the descriptor table, and the open file description behind the
/// lock lives until the child's copy is closed at its exec (measured: 0 of
/// 3000 relocks found it held with no spawning, 52 of 3000 with a thread
/// spawning processes). A lock never released still fails the test here,
/// and so does any error but a held lock: only `WouldBlock` is waited out.
pub(crate) fn acquire_eventually(dir: &Path) -> skeg_platform::DirLock {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        match skeg_platform::DirLock::acquire_exclusive(dir) {
            Ok(l) => return l,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} never released: {e}",
                    dir.display()
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => panic!("{}: {e}", dir.display()),
        }
    }
}

fn shard(root: &Path, id: usize) -> PathBuf {
    root.join(format!("shard-{id}"))
}

/// A source whose every file but the shards' lock files is a FIFO: opening
/// one for reading without `O_NONBLOCK` blocks until a writer comes, so a
/// blocking open of any of them - through any path, any API - hangs instead
/// of passing unseen. It does not see metadata calls, non-blocking opens or
/// a reader that refuses non-regular files. Locking must finish without
/// blocking on one.
fn trapped_source(root: &Path, shards: usize) {
    let fifo = |p: &Path| {
        let made = std::process::Command::new("mkfifo")
            .arg(p)
            .status()
            .unwrap();
        assert!(made.success(), "mkfifo {}", p.display());
    };
    // No LAYOUT, as in a store from before the manifest: it is read after the
    // locks, through the one way in, which refuses a FIFO without waiting.
    for id in 0..shards {
        let s = shard(root, id);
        std::fs::create_dir_all(s.join("vindex-docs")).unwrap();
        std::fs::write(s.join(skeg_platform::LOCK_FILE), b"").unwrap();
        for f in [
            "vindexes.registry",
            "0000000000.seg",
            "index.snapshot",
            "vindex-docs/delta.log",
        ] {
            fifo(&s.join(f));
        }
    }
}

/// Run `f` off this thread; a blocking read of a trapped source under `root`
/// hangs it, and that is the failure. What the trap proves is exactly that:
/// no blocking open of a prepared file - not the absence of every access
/// (a metadata call, a non-blocking open, a reader refusing non-regular
/// files all pass it). Past the deadline every FIFO under `root` is opened
/// for writing, which releases a reader blocked on one before failing.
fn within<T: Send + 'static>(root: &Path, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    if let Ok(v) = rx.recv_timeout(std::time::Duration::from_secs(5)) {
        v
    } else {
        release_fifos(root);
        panic!("the source was read: an open of one of its files blocked");
    }
}

fn release_fifos(dir: &Path) {
    use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let kind = e.file_type().unwrap();
        if kind.is_dir() {
            release_fifos(&e.path());
        } else if kind.is_fifo() {
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(e.path());
        }
    }
}

/// Two properties of one failure, on a source that traps every read: a lock
/// that cannot be had midway returns at once with no file of the source
/// opened, and the locks already taken are released.
#[test]
fn locking_reads_nothing_and_a_failure_midway_releases_what_it_took() {
    let d = tempfile::TempDir::new().unwrap();
    trapped_source(d.path(), SHARDS);
    let held = skeg_platform::DirLock::acquire_exclusive(&shard(d.path(), 1)).unwrap();
    let root = d.path().to_path_buf();
    let e = within(d.path(), move || lock_source(&root)).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::WouldBlock, "{e}");
    drop(acquire_eventually(&shard(d.path(), 0)));
    drop(held);

    // And with every shard free: all locked, still nothing read.
    let root = d.path().to_path_buf();
    let locks = within(d.path(), move || lock_source(&root)).expect("every shard locked");
    assert_eq!(
        locks.shards().collect::<Vec<_>>(),
        (0..SHARDS).collect::<Vec<_>>()
    );
}

/// Two properties of one failure: a lock that cannot be had midway leaves no
/// file of the source opened, and releases the locks already taken.
#[tokio::test]
async fn a_lock_that_cannot_be_had_opens_nothing_and_releases_the_rest() {
    let d = tempfile::TempDir::new().unwrap();
    made(d.path()).await;
    let untouched = files(d.path());
    let held = skeg_platform::DirLock::acquire_exclusive(&shard(d.path(), 1)).unwrap();

    let e = lock_source(d.path()).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::WouldBlock, "{e}");

    // Nothing of the source was opened.
    let events = events_of(d.path());
    assert!(
        events.iter().all(|e| matches!(e, SourceEvent::Locked(_))),
        "a file was opened: {events:?}"
    );
    // Every lock taken before the failure was released.
    for id in (0..SHARDS).filter(|&id| id != 1) {
        drop(acquire_eventually(&shard(d.path(), id)));
    }
    drop(held);
    assert_eq!(files(d.path()), untouched, "the source changed");
}

#[tokio::test]
async fn a_shard_without_its_lock_file_is_refused_and_nothing_is_created() {
    let d = tempfile::TempDir::new().unwrap();
    made(d.path()).await;
    std::fs::remove_file(shard(d.path(), 2).join(skeg_platform::LOCK_FILE)).unwrap();
    let untouched = files(d.path());

    let e = lock_source(d.path()).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::NotFound, "{e}");
    assert_eq!(
        files(d.path()),
        untouched,
        "a lock file was created or the source changed"
    );
    for id in 0..2 {
        drop(acquire_eventually(&shard(d.path(), id)));
    }
}

#[tokio::test]
async fn every_file_is_opened_after_the_last_lock() {
    let d = tempfile::TempDir::new().unwrap();
    made(d.path()).await;
    let locks = lock_source(d.path()).unwrap();
    assert_eq!(
        locks.shards().collect::<Vec<_>>(),
        (0..SHARDS).collect::<Vec<_>>()
    );
    for id in 0..SHARDS {
        // Another process cannot open the source now.
        assert!(skeg_platform::DirLock::acquire_exclusive(&shard(d.path(), id)).is_err());
        drop(
            locks
                .open(&Path::new(&format!("shard-{id}")).join("vindexes.registry"))
                .unwrap(),
        );
    }
    let events = events_of(d.path());
    let last_lock = events
        .iter()
        .rposition(|e| matches!(e, SourceEvent::Locked(_)))
        .unwrap();
    let first_open = events
        .iter()
        .position(|e| matches!(e, SourceEvent::Opened(_)))
        .unwrap();
    assert_eq!(last_lock, SHARDS - 1, "{events:?}");
    assert!(first_open > last_lock, "{events:?}");
    assert_eq!(
        events[first_open],
        SourceEvent::Opened("LAYOUT".into()),
        "the layout, first"
    );
}

#[tokio::test]
async fn only_the_source_is_opened_and_never_through_a_link() {
    let d = tempfile::TempDir::new().unwrap();
    made(d.path()).await;
    let outside = tempfile::TempDir::new().unwrap();
    std::fs::write(outside.path().join("secret"), b"x").unwrap();
    let link = shard(d.path(), 0).join("link");
    std::os::unix::fs::symlink(outside.path().join("secret"), &link).unwrap();
    let locks = lock_source(d.path()).unwrap();
    assert!(
        locks.open(&outside.path().join("secret")).is_err(),
        "an absolute path outside"
    );
    assert!(locks.open(Path::new("shard-0/link")).is_err(), "a link");
    assert!(
        locks.open(Path::new("shard-0/../../x")).is_err(),
        "a path climbing out"
    );
}

#[tokio::test]
async fn a_root_without_shards_is_not_a_source() {
    let d = tempfile::TempDir::new().unwrap();
    assert!(lock_source(d.path()).is_err());
    assert!(lock_source(&d.path().join("missing")).is_err());
}

/// Anything named like a shard that is not a plain shard directory - a link,
/// a file, a FIFO, a name spelled another way - is refused, not skipped: a
/// skipped shard is a shard nobody locked. Refused before any read, with the
/// locks already taken released.
#[test]
fn every_entry_named_like_a_shard_is_a_shard_or_a_refusal() {
    // (what the entry is, how it is made, what the refusal names)
    type Shape = (&'static str, fn(&Path), &'static str);
    let shapes: [Shape; 5] = [
        (
            "a link",
            |root| {
                let other = root.join("other");
                std::fs::create_dir(&other).unwrap();
                std::fs::write(other.join(skeg_platform::LOCK_FILE), b"").unwrap();
                std::os::unix::fs::symlink(&other, shard(root, 1)).unwrap();
            },
            "shard-1 is not a directory",
        ),
        (
            "a file",
            |root| std::fs::write(shard(root, 1), b"").unwrap(),
            "shard-1 is not a directory",
        ),
        (
            "a fifo",
            |root| {
                let made = std::process::Command::new("mkfifo")
                    .arg(shard(root, 1))
                    .status()
                    .unwrap();
                assert!(made.success());
            },
            "shard-1 is not a directory",
        ),
        (
            "another spelling",
            |root| {
                std::fs::create_dir(root.join("shard-01")).unwrap();
                std::fs::write(root.join("shard-01").join(skeg_platform::LOCK_FILE), b"").unwrap();
            },
            "shard-01 is not a shard's name",
        ),
        (
            "a gap",
            |root| {
                std::fs::create_dir(shard(root, 2)).unwrap();
                std::fs::write(shard(root, 2).join(skeg_platform::LOCK_FILE), b"").unwrap();
            },
            "numbered in order",
        ),
    ];
    for (shape, make, says) in shapes {
        let d = tempfile::TempDir::new().unwrap();
        trapped_source(d.path(), 1);
        make(d.path());
        let root = d.path().to_path_buf();
        let e = within(d.path(), move || lock_source(&root)).expect_err(shape);
        assert!(e.to_string().contains(says), "{shape}: {e}");
        drop(acquire_eventually(&shard(d.path(), 0)));
    }
}

/// A store that declares its shard count is held to it.
#[tokio::test]
async fn a_layout_that_counts_other_shards_is_refused() {
    let d = tempfile::TempDir::new().unwrap();
    made(d.path()).await;
    std::fs::remove_dir_all(shard(d.path(), 2)).unwrap();
    let e = lock_source(d.path()).unwrap_err();
    assert!(e.to_string().contains("LAYOUT"), "{e}");
}

/// No link is followed on the way to a file of the source - not one that
/// leaves it, not one that stays inside.
#[tokio::test]
async fn a_link_inside_the_source_is_not_a_way_in() {
    let d = tempfile::TempDir::new().unwrap();
    made(d.path()).await;
    std::os::unix::fs::symlink(shard(d.path(), 0), d.path().join("alias")).unwrap();
    let locks = lock_source(d.path()).unwrap();
    assert!(
        locks.open(Path::new("alias/vindexes.registry")).is_err(),
        "through an inner link"
    );
    assert!(
        locks.open(Path::new("shard-0/vindexes.registry")).is_ok(),
        "the plain path"
    );
}

/// What is enumerated is what is locked and read: the directory the source's
/// root was opened as, whatever its name points at afterwards. An alias
/// repointed from a two-shard store to a one-shard store right after the
/// root is opened: either both of the first store's shards are locked, or
/// the source is refused - never one of them.
#[test]
fn the_shards_enumerated_are_those_of_the_root_held() {
    let d = tempfile::TempDir::new().unwrap();
    let (a, b) = (d.path().join("a"), d.path().join("b"));
    for (root, n) in [(&a, 2), (&b, 1)] {
        std::fs::create_dir(root).unwrap();
        for id in 0..n {
            std::fs::create_dir(shard(root, id)).unwrap();
            std::fs::write(shard(root, id).join(skeg_platform::LOCK_FILE), b"").unwrap();
        }
    }
    let alias = d.path().join("alias");
    std::os::unix::fs::symlink(&a, &alias).unwrap();
    let (repoint, target) = (alias.clone(), b.clone());
    super::ROOT_OPENED.lock().push((
        alias.clone(),
        Box::new(move || {
            std::fs::remove_file(&repoint).unwrap();
            std::os::unix::fs::symlink(&target, &repoint).unwrap();
        }),
    ));
    match lock_source(&alias) {
        Ok(locks) => {
            assert_eq!(
                locks.shards().collect::<Vec<_>>(),
                vec![0, 1],
                "the shards of the root held"
            );
            for id in 0..2 {
                assert!(
                    skeg_platform::DirLock::acquire_exclusive(&shard(&a, id)).is_err(),
                    "shard-{id} of the root held is not locked"
                );
            }
        }
        Err(e) => eprintln!("refused, which is allowed: {e}"),
    }
}

/// Only a held lock is waited out: a missing path fails at once.
#[test]
fn acquire_eventually_waits_only_for_a_held_lock() {
    let d = tempfile::TempDir::new().unwrap();
    let t = std::time::Instant::now();
    let r = std::panic::catch_unwind(|| acquire_eventually(&d.path().join("missing")));
    assert!(r.is_err(), "a missing path was locked");
    assert!(
        t.elapsed() < std::time::Duration::from_millis(500),
        "a missing path was retried for {:?}",
        t.elapsed()
    );
}
