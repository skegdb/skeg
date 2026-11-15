// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The source digest: a stable listing of a locked tree, changed by every
//! recorded change, following nothing.

use std::path::Path;

use crate::convert::{SourceEvent, events_of, lock_source};

// Lock once per test: relocking right after a release can meet it still under
// way when another test spawns a process (see `acquire_eventually`).
/// A minimal source: one shard directory with its lock file.
fn source() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    std::fs::create_dir(d.path().join("shard-0")).unwrap();
    std::fs::write(d.path().join("shard-0").join(skeg_platform::LOCK_FILE), b"").unwrap();
    d
}

fn listing(locks: &crate::convert::SourceLocks) -> Vec<u8> {
    let mut out = Vec::new();
    locks.digest(Some(&mut out)).unwrap();
    out
}

#[test]
fn the_same_tree_twice_is_the_same_digest_and_listing() {
    let d = source();
    std::fs::create_dir_all(d.path().join("shard-0/vindex-a/g0")).unwrap();
    for (p, b) in [
        ("shard-0/x", &b"1"[..]),
        ("shard-0/vindex-a/g0/y", b"22"),
        ("ROOT-FILE", b""),
    ] {
        std::fs::write(d.path().join(p), b).unwrap();
    }
    let locks = lock_source(d.path()).unwrap();
    assert_eq!(listing(&locks), listing(&locks));
    assert_eq!(
        locks.digest(None).unwrap().sha256,
        locks.digest(None).unwrap().sha256
    );
}

#[test]
fn the_listing_starts_with_its_version_and_the_root() {
    let d = source();
    let l = listing(&lock_source(d.path()).unwrap());
    assert_eq!(&l[..4], b"SKDG");
    assert_eq!(
        u32::from_le_bytes(l[4..8].try_into().unwrap()),
        1,
        "version"
    );
    assert_eq!(l[8], 1, "the root is a directory");
    assert_eq!(
        u32::from_le_bytes(l[9..13].try_into().unwrap()),
        0,
        "with no component"
    );
}

/// Every change the digest is meant to see changes it.
#[test]
fn every_recorded_change_changes_the_digest() {
    type Change = (&'static str, fn(&Path));
    let changes: [Change; 7] = [
        ("a byte of a file", |r| {
            std::fs::write(r.join("shard-0/f"), b"y").unwrap()
        }),
        ("a file's mode", |r| {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(r.join("shard-0/f"), std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }),
        ("an empty directory added", |r| {
            std::fs::create_dir(r.join("shard-0/empty-2")).unwrap()
        }),
        ("an empty directory removed", |r| {
            std::fs::remove_dir(r.join("shard-0/empty")).unwrap()
        }),
        ("a link's target", |r| {
            std::fs::remove_file(r.join("shard-0/l")).unwrap();
            std::os::unix::fs::symlink("elsewhere", r.join("shard-0/l")).unwrap();
        }),
        ("a file where a link spelled it", |r| {
            std::fs::remove_file(r.join("shard-0/l")).unwrap();
            std::fs::write(r.join("shard-0/l"), b"somewhere").unwrap();
        }),
        ("the mtime of a file whose bytes stay", |r| {
            let f = std::fs::File::options()
                .write(true)
                .open(r.join("shard-0/f"))
                .unwrap();
            f.set_modified(
                std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(12345),
            )
            .unwrap();
        }),
    ];
    for (what, change) in changes {
        let d = source();
        let r = d.path();
        std::fs::write(r.join("shard-0/f"), b"x").unwrap();
        std::fs::create_dir(r.join("shard-0/empty")).unwrap();
        std::os::unix::fs::symlink("somewhere", r.join("shard-0/l")).unwrap();
        let locks = lock_source(r).unwrap();
        let before = locks.digest(None).unwrap().sha256;
        change(r);
        assert_ne!(
            locks.digest(None).unwrap().sha256,
            before,
            "{what} went unseen"
        );
    }
}

/// A link is recorded by its target, never followed: what it points at can
/// change without the digest changing, and a FIFO is recorded without being
/// opened - the digest finishes instead of waiting on it.
#[test]
fn nothing_is_followed_and_nothing_but_a_file_is_opened() {
    let d = source();
    let outside = tempfile::TempDir::new().unwrap();
    std::fs::write(outside.path().join("f"), b"1").unwrap();
    std::os::unix::fs::symlink(outside.path(), d.path().join("shard-0/out")).unwrap();
    let fifo = d.path().join("shard-0/fifo");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    // Off this thread: a digest that opened the FIFO would wait on it.
    let (tx, rx) = std::sync::mpsc::channel();
    let root = d.path().to_path_buf();
    std::thread::spawn(move || {
        let locks = lock_source(&root).unwrap();
        let d = locks.digest(None).unwrap();
        let _ = tx.send((d.sha256, d.special, locks));
    });
    let Ok((before, special, locks)) = rx.recv_timeout(std::time::Duration::from_secs(5)) else {
        use std::os::unix::fs::OpenOptionsExt;
        let _ = std::fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&fifo);
        panic!("the digest opened the FIFO and waited on it");
    };
    assert_eq!(
        special,
        vec![
            std::path::PathBuf::from("shard-0/fifo"),
            std::path::PathBuf::from("shard-0/out")
        ],
        "the FIFO and the link, reported"
    );
    std::fs::write(outside.path().join("f"), b"2").unwrap();
    std::fs::write(outside.path().join("g"), b"3").unwrap();
    assert_eq!(
        locks.digest(None).unwrap().sha256,
        before,
        "the link was followed"
    );
}

/// The files read by the digest are read after every lock, and recorded.
#[test]
fn the_digest_reads_after_the_locks() {
    let d = source();
    std::fs::write(d.path().join("shard-0/f"), b"x").unwrap();
    let locks = lock_source(d.path()).unwrap();
    locks.digest(None).unwrap();
    let events = events_of(d.path());
    let last_lock = events
        .iter()
        .rposition(|e| matches!(e, SourceEvent::Locked(_)))
        .unwrap();
    let read = events
        .iter()
        .position(|e| *e == SourceEvent::Opened("shard-0/f".into()))
        .expect("the digest's read is recorded");
    assert!(read > last_lock, "{events:?}");
}

/// Names are recorded as the bytes the filesystem holds: two that display
/// alike are two names. (APFS refuses names that are not UTF-8, so this is a
/// property of filesystems that allow them, and runs there.)
#[cfg(target_os = "linux")]
#[test]
fn names_are_bytes() {
    use std::os::unix::ffi::OsStrExt;
    let d = source();
    let r = d.path();
    std::fs::write(r.join(std::ffi::OsStr::from_bytes(b"n\xff")), b"").unwrap();
    let locks = lock_source(r).unwrap();
    let before = locks.digest(None).unwrap().sha256;
    std::fs::rename(
        r.join(std::ffi::OsStr::from_bytes(b"n\xff")),
        r.join(std::ffi::OsStr::from_bytes(b"n\xfe")),
    )
    .unwrap();
    assert_ne!(
        locks.digest(None).unwrap().sha256,
        before,
        "a name that differs in bytes only went unseen"
    );
}

/// One entry of a listing, read back field by field.
#[derive(Debug)]
struct Listed {
    tag: u8,
    path: Vec<Vec<u8>>,
    mode: u32,
    uid: u32,
    gid: u32,
    size: u64,
    mtime: (i64, u32),
    ctime: (i64, u32),
    nlink: u64,
    /// A file's length read and SHA-256.
    content: Option<(u64, [u8; 32])>,
    /// A link's target.
    target: Option<Vec<u8>>,
}

fn parse(listing: &[u8]) -> Vec<Listed> {
    let mut out = Vec::new();
    let mut i = 8usize;
    let u32_at = |i: usize| u32::from_le_bytes(listing[i..i + 4].try_into().unwrap());
    let u64_at = |i: usize| u64::from_le_bytes(listing[i..i + 8].try_into().unwrap());
    while i < listing.len() {
        let tag = listing[i];
        i += 1;
        let n = u32_at(i) as usize;
        i += 4;
        let mut path = Vec::new();
        for _ in 0..n {
            let len = u32_at(i) as usize;
            path.push(listing[i + 4..i + 4 + len].to_vec());
            i += 4 + len;
        }
        let mode = u32_at(i);
        let (uid, gid) = (u32_at(i + 4), u32_at(i + 8));
        let size = u64_at(i + 12);
        let mtime = (u64_at(i + 20) as i64, u32_at(i + 28));
        let ctime = (u64_at(i + 32) as i64, u32_at(i + 40));
        let nlink = u64_at(i + 44);
        // mode, uid, gid, size, mtime, ctime, nlink
        i += 4 + 4 + 4 + 8 + 12 + 12 + 8;
        let (mut content, mut target) = (None, None);
        match tag {
            2 => {
                content = Some((u64_at(i), listing[i + 8..i + 40].try_into().unwrap()));
                i += 40;
            }
            3 => {
                let len = u32_at(i) as usize;
                target = Some(listing[i + 4..i + 4 + len].to_vec());
                i += 4 + len;
            }
            _ => {}
        }
        out.push(Listed {
            tag,
            path,
            mode,
            uid,
            gid,
            size,
            mtime,
            ctime,
            nlink,
            content,
            target,
        });
    }
    assert_eq!(i, listing.len(), "the listing parses to its end");
    out
}

fn paths(listing: &[u8]) -> Vec<Vec<Vec<u8>>> {
    parse(listing).into_iter().map(|l| l.path).collect()
}

/// Each field is what the file system says, not merely something that
/// changes along with it (a ctime changes with almost everything, and would
/// hide a field left out).
#[test]
fn each_entry_records_what_the_file_system_holds() {
    use sha2::Digest as _;
    use std::os::unix::fs::MetadataExt;
    let d = source();
    let r = d.path().join("shard-0");
    std::fs::write(r.join("f"), b"some bytes").unwrap();
    // A second name for `f`: its link count is 2, which a constant 1 misses.
    std::fs::hard_link(r.join("f"), r.join("f-again")).unwrap();
    std::os::unix::fs::symlink("a/target", r.join("l")).unwrap();
    let listed = parse(&listing(&lock_source(d.path()).unwrap()));
    let find = |name: &[u8]| {
        listed
            .iter()
            .find(|l| l.path.last().map(Vec::as_slice) == Some(name))
            .unwrap()
    };

    let (f, m) = (find(b"f"), std::fs::symlink_metadata(r.join("f")).unwrap());
    assert_eq!(f.tag, 2);
    assert_eq!(f.mode, m.mode());
    assert_eq!(f.size, m.size());
    assert_eq!(f.mtime, (m.mtime(), m.mtime_nsec() as u32));
    assert_eq!(f.ctime, (m.ctime(), m.ctime_nsec() as u32));
    assert_eq!((f.uid, f.gid), (m.uid(), m.gid()));
    assert_eq!(f.nlink, 2, "the hard link");
    assert_eq!(f.nlink, m.nlink());
    let sha: [u8; 32] = sha2::Sha256::digest(b"some bytes").into();
    assert_eq!(f.content, Some((10, sha)), "the file's bytes");

    let l = find(b"l");
    assert_eq!(l.tag, 3);
    assert_eq!(
        l.target.as_deref(),
        Some(&b"a/target"[..]),
        "the link's target"
    );
    assert_eq!(l.content, None);
}

/// Entries come in one order whatever order the directory lists them in:
/// lexicographic over their names as bytes, parents before children.
#[test]
fn the_listing_is_ordered_by_name_bytes() {
    let d = source();
    let r = d.path().join("shard-0");
    for name in ["zeta", "Zeta", "alpha", "beta/gamma", "beta/alpha", "b"] {
        let p = r.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"").unwrap();
    }
    let got = paths(&listing(&lock_source(d.path()).unwrap()));
    let mut sorted = got.clone();
    sorted.sort();
    assert_eq!(got, sorted, "not in byte order");
    assert!(got[0].is_empty(), "the root first");
    assert_eq!(got.iter().filter(|p| p.is_empty()).count(), 1, "one root");
}

/// The digest returned is the SHA-256 of the listing written, and the same
/// whether a listing is asked for or not.
#[test]
fn the_digest_is_the_hash_of_the_listing() {
    use sha2::Digest as _;
    let d = source();
    std::fs::write(d.path().join("shard-0/f"), b"x").unwrap();
    let locks = lock_source(d.path()).unwrap();
    let mut out = Vec::new();
    let with = locks.digest(Some(&mut out)).unwrap().sha256;
    let hashed: [u8; 32] = sha2::Sha256::digest(&out).into();
    assert_eq!(with, hashed, "the hash of the listing written");
    assert_eq!(
        locks.digest(None).unwrap().sha256,
        with,
        "the same without a listing"
    );
}

/// A listing that cannot be written in full is an error, never a digest
/// over a listing cut short.
#[test]
fn a_listing_that_cannot_be_written_is_an_error() {
    struct FailsAfter(usize);
    impl std::io::Write for FailsAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.0 == 0 {
                return Err(std::io::Error::other("the listing's disk is full"));
            }
            let n = buf.len().min(self.0);
            self.0 -= n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let d = source();
    std::fs::write(d.path().join("shard-0/f"), b"x").unwrap();
    let locks = lock_source(d.path()).unwrap();
    for n in [0, 3, 9, 40, 120] {
        let mut w = FailsAfter(n);
        assert!(
            locks.digest(Some(&mut w)).is_err(),
            "a write failing after {n} bytes went unreported"
        );
    }
}

/// Metadata and bytes come from one file: a file replaced by another between
/// its stat and its open is an error, never one's metadata with the other's
/// bytes.
#[test]
fn a_file_replaced_between_stat_and_open_is_an_error() {
    let d = source();
    std::fs::write(d.path().join("shard-0/f"), b"first").unwrap();
    let locks = lock_source(d.path()).unwrap();
    let f = d.path().join("shard-0/f");
    let armed = crate::convert::digest::arm_between_stat_and_open(
        d.path(),
        std::path::Path::new("shard-0/f"),
        move || {
            let tmp = f.with_extension("new");
            std::fs::write(&tmp, b"second").unwrap();
            std::fs::rename(&tmp, &f).unwrap();
        },
    );
    assert!(
        locks.digest(None).is_err(),
        "one file's metadata with another's bytes"
    );
    assert!(!armed.is_armed(), "the replacement happened in this walk");
}

#[test]
fn a_probe_armed_for_one_source_is_left_to_it() {
    let (a, b) = (source(), source());
    for d in [&a, &b] {
        std::fs::write(d.path().join("shard-0/f"), b"x").unwrap();
    }
    let armed = crate::convert::digest::arm_between_stat_and_open(
        a.path(),
        std::path::Path::new("shard-0/f"),
        || {},
    );
    lock_source(b.path()).unwrap().digest(None).unwrap();
    assert!(
        armed.is_armed(),
        "another source with the same file took the probe"
    );
    lock_source(a.path()).unwrap().digest(None).unwrap();
    assert!(!armed.is_armed(), "its own source ran it");
}

/// Two listings of one source name every entry that differs, by path, with
/// how: here a file rewritten, one added, one removed - and their directory,
/// whose metadata the adding and removing changed.
#[test]
fn two_listings_name_what_differs() {
    use crate::convert::{Change, differences};
    let d = source();
    let s = d.path().join("shard-0");
    std::fs::write(s.join("a"), b"one").unwrap();
    std::fs::write(s.join("gone"), b"x").unwrap();
    let locks = lock_source(d.path()).unwrap();
    let first = listing(&locks);
    assert_eq!(
        differences(&first, &first).unwrap(),
        Vec::new(),
        "a listing against itself"
    );
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(s.join("a"), b"two").unwrap();
    std::fs::remove_file(s.join("gone")).unwrap();
    std::fs::write(s.join("new"), b"y").unwrap();
    let second = listing(&locks);
    let p = |n: &str| std::path::PathBuf::from(n);
    assert_eq!(
        differences(&first, &second).unwrap(),
        vec![
            (p("shard-0"), Change::Modified),
            (p("shard-0/a"), Change::Modified),
            (p("shard-0/gone"), Change::Removed),
            (p("shard-0/new"), Change::Added),
        ]
    );
}

/// A listing that is not a whole version-1 listing is an error, never "no
/// difference".
#[test]
fn a_listing_that_is_not_whole_is_refused() {
    use crate::convert::differences;
    let d = source();
    let locks = lock_source(d.path()).unwrap();
    let whole = listing(&locks);
    for (what, bad) in [
        ("cut short", whole[..whole.len() - 1].to_vec()),
        (
            "another version",
            [&b"SKDG"[..], &2u32.to_le_bytes(), &whole[8..]].concat(),
        ),
        ("not a listing", b"hello".to_vec()),
    ] {
        assert!(differences(&whole, &bad).is_err(), "{what}");
        assert!(differences(&bad, &whole).is_err(), "{what}");
    }
}

/// A sparse file - a preallocated segment - is hashed as the bytes it reads
/// as, holes as zeros, and its holes are not read.
#[test]
fn a_sparse_file_is_hashed_whole_and_its_holes_are_not_read() {
    use sha2::Digest as _;
    use std::os::unix::fs::FileExt;
    const MB: u64 = 1 << 20;
    let d = source();
    let p = d.path().join("shard-0/segment");
    let f = std::fs::File::create(&p).unwrap();
    f.set_len(64 * MB).unwrap();
    f.write_all_at(b"head", 0).unwrap();
    f.write_all_at(b"middle", 30 * MB).unwrap();
    drop(f);
    let covered = {
        let f = std::fs::File::open(&p).unwrap();
        let (mut at, mut covered) = (0, 0);
        while let Some((s, e)) = skeg_platform::next_data(&f, at).unwrap() {
            let e = e.min(64 * MB);
            covered += e - s;
            if e >= 64 * MB {
                break;
            }
            at = e;
        }
        covered
    };
    assert!(covered < 8 * MB, "fixture: the filesystem reports no holes");
    let logical = std::fs::read(&p).unwrap();
    let record = [
        &(logical.len() as u64).to_le_bytes()[..],
        &sha2::Sha256::digest(&logical)[..],
    ]
    .concat();
    let locks = lock_source(d.path()).unwrap();
    crate::convert::digest::BYTES_READ.with(|b| b.set(0));
    let out = listing(&locks);
    let read = crate::convert::digest::BYTES_READ.with(std::cell::Cell::get);
    assert!(
        out.windows(record.len()).any(|w| w == record),
        "the listing does not hold the file's length and SHA-256"
    );
    assert!(
        read <= covered,
        "{read} bytes read for {covered} bytes of data"
    );
}
