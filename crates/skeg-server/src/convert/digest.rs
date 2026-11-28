// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Digest of a source: every entry of its tree (root, directories including
//! empty ones, files, links, anything else) with its metadata, files by the
//! SHA-256 of their bytes, in one canonical stream. Taken at the start and
//! end of a conversion: tells whether the source changed while read; the
//! listing tells where.
//!
//! Stream version 1, numbers little-endian, fixed width:
//!
//! - `SKDG`, `u32` version;
//! - per entry, depth-first, each directory's names sorted as bytes (so
//!   lexicographic over name components, root first with none): `u8` tag
//!   (1 directory, 2 file, 3 link, 4 other); `u32` component count, then per
//!   component a `u32` length and its bytes; `u32` mode, `u32` uid, `u32`
//!   gid, `u64` size, `i64` + `u32` mtime, `i64` + `u32` ctime, `u64` link
//!   count; then for a file the `u64` length read and the 32-byte SHA-256,
//!   for a link a `u32` length and its target's bytes.
//!
//! Left out on purpose: atime (reading changes it), inode and device numbers
//! (not content), ACLs and xattrs (skeg neither writes nor reads them; a
//! change to one goes unseen).
//!
//! The walk is anchored to descriptors: each directory opened relative to
//! its parent's, no link followed, only regular files opened, only with the
//! source's locks held. It uses `skeg_platform::Dir` directly (the anchored
//! opens `SourceLocks::open` makes) and checks that what it opened is what
//! it `stat`ed: a name replaced in between is an error. The listing is
//! streamed. The walk holds the sorted name lists of the directories from
//! the root to the current one, plus one read buffer. Holes are hashed as
//! zeros without being read.

use std::ffi::OsString;
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

use sha2::{Digest as _, Sha256};
use skeg_platform::{Dir, Kind, Stat};

use super::SourceLocks;

const VERSION: u32 = 1;

/// A source's digest, plus the entries found that a store never writes and a
/// conversion does not carry: links, FIFOs, sockets, devices. The hash alone
/// would not show them; the command refuses on these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceDigest {
    pub sha256: [u8; 32],
    /// Recorded in the listing, never followed nor opened.
    pub special: Vec<PathBuf>,
}

/// Test probes. Each is armed for one file of one source (root identity plus
/// path) and runs once, after the walk `stat`s that file and before it opens
/// it. Walks of other sources leave it armed.
#[cfg(test)]
type StatProbe = ((u64, u64), PathBuf, Box<dyn FnOnce() + Send>);
#[cfg(test)]
static BETWEEN_STAT_AND_OPEN: parking_lot::Mutex<Vec<StatProbe>> =
    parking_lot::Mutex::new(Vec::new());

/// An armed probe; disarmed when dropped, if it has not run.
#[cfg(test)]
#[must_use]
pub(crate) struct Armed((u64, u64), PathBuf);

#[cfg(test)]
impl Drop for Armed {
    fn drop(&mut self) {
        BETWEEN_STAT_AND_OPEN
            .lock()
            .retain(|(id, p, _)| (*id, p) != (self.0, &self.1));
    }
}

#[cfg(test)]
impl Armed {
    pub(crate) fn is_armed(&self) -> bool {
        BETWEEN_STAT_AND_OPEN
            .lock()
            .iter()
            .any(|(id, p, _)| (*id, p) == (self.0, &self.1))
    }
}

/// Arm a probe for `file`, a path under the source `root`.
#[cfg(test)]
pub(crate) fn arm_between_stat_and_open(
    root: &std::path::Path,
    file: &std::path::Path,
    probe: impl FnOnce() + Send + 'static,
) -> Armed {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(root).unwrap();
    let id = (m.dev(), m.ino());
    BETWEEN_STAT_AND_OPEN
        .lock()
        .push((id, file.to_path_buf(), Box::new(probe)));
    Armed(id, file.to_path_buf())
}

// Bytes the walk read from files on this thread, for tests that check what
// was not read.
#[cfg(test)]
thread_local! {
    pub(crate) static BYTES_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The file or directory opened by name is the one `stat` described.
fn same(opened: (u64, u64), st: &Stat, path: &[OsString]) -> io::Result<()> {
    if opened == (st.dev, st.ino) {
        return Ok(());
    }
    Err(io::Error::other(format!(
        "{} changed between its stat and its open: the source is changing while it is read",
        path.iter().collect::<PathBuf>().display()
    )))
}

/// Where the listing goes: always into the hash, and into `copy` when one
/// was asked for.
struct Out<'a> {
    hash: Sha256,
    copy: Option<&'a mut dyn Write>,
}

impl Out<'_> {
    fn put(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.hash.update(bytes);
        match self.copy.as_mut() {
            Some(w) => w.write_all(bytes),
            None => Ok(()),
        }
    }
}

impl SourceLocks {
    /// SHA-256 of the source's listing; the listing is also written to
    /// `listing` when given.
    ///
    /// # Errors
    /// Walking or reading the source, or writing the listing.
    pub fn digest(&self, listing: Option<&mut dyn Write>) -> io::Result<SourceDigest> {
        let mut out = Out {
            hash: Sha256::new(),
            copy: listing,
        };
        out.put(b"SKDG")?;
        out.put(&VERSION.to_le_bytes())?;
        let mut path = Vec::new();
        let mut special = Vec::new();
        entry(&mut out, &path, &self.root.stat()?)?;
        self.walk(&self.root, &mut path, &mut out, &mut special)?;
        Ok(SourceDigest {
            sha256: out.hash.finalize().into(),
            special,
        })
    }

    // Outside tests `self` is passed down only: the probes read it.
    #[allow(clippy::only_used_in_recursion)]
    fn walk(
        &self,
        dir: &Dir,
        path: &mut Vec<OsString>,
        out: &mut Out<'_>,
        special: &mut Vec<PathBuf>,
    ) -> io::Result<()> {
        let mut names: Vec<OsString> = dir.entries()?.into_iter().map(|(n, _)| n).collect();
        names.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        for name in names {
            let st = dir.stat_at(&name)?;
            path.push(name.clone());
            entry(out, path, &st)?;
            match st.kind {
                Kind::Dir => {
                    let sub = dir.subdir(&name)?;
                    same(sub.identity()?, &st, path)?;
                    self.walk(&sub, path, out, special)?;
                }
                Kind::File => {
                    #[cfg(test)]
                    super::record(
                        &self.named,
                        super::SourceEvent::Opened(path.iter().collect::<PathBuf>()),
                    );
                    #[cfg(test)]
                    {
                        let (here, root): (PathBuf, _) =
                            (path.iter().collect(), self.root.identity()?);
                        let probe = {
                            let mut probes = BETWEEN_STAT_AND_OPEN.lock();
                            let i = probes
                                .iter()
                                .position(|(id, p, _)| (*id, p) == (root, &here));
                            i.map(|i| probes.remove(i).2)
                        };
                        if let Some(probe) = probe {
                            probe();
                        }
                    }
                    let file = dir.open_beneath(std::path::Path::new(&name))?;
                    let size = {
                        use std::os::unix::fs::MetadataExt;
                        let m = file.metadata()?;
                        same((m.dev(), m.ino()), &st, path)?;
                        m.len()
                    };
                    let (sha, len) = hash_file(&file, size, path)?;
                    out.put(&len.to_le_bytes())?;
                    out.put(&sha)?;
                }
                Kind::Symlink => {
                    let target = dir.read_link_at(&name)?;
                    out.put(&len32(target.len())?.to_le_bytes())?;
                    out.put(&target)?;
                    special.push(path.iter().collect());
                }
                Kind::Other => special.push(path.iter().collect()),
            }
            path.pop();
        }
        Ok(())
    }
}

/// How an entry differs between two listings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// In the second listing only.
    Added,
    /// In the first listing only.
    Removed,
    /// In both, with different metadata or content.
    Modified,
}

/// Entries two listings of one source disagree on, by path, in listing
/// order.
///
/// # Errors
/// `InvalidData` if either is not a whole version-1 listing.
pub fn differences(first: &[u8], second: &[u8]) -> io::Result<Vec<(PathBuf, Change)>> {
    use std::collections::BTreeMap;
    // Components compared as bytes, one by one: the listing's own order.
    let (a, b): (BTreeMap<_, _>, BTreeMap<_, _>) = (
        records(first)?.into_iter().collect(),
        records(second)?.into_iter().collect(),
    );
    let mut paths: Vec<&Vec<&[u8]>> = a.keys().chain(b.keys()).collect();
    paths.sort();
    paths.dedup();
    Ok(paths
        .into_iter()
        .filter_map(|path| {
            let change = match (a.get(path), b.get(path)) {
                (Some(x), Some(y)) if x == y => return None,
                (Some(_), Some(_)) => Change::Modified,
                (Some(_), None) => Change::Removed,
                (None, _) => Change::Added,
            };
            let named: PathBuf = path
                .iter()
                .map(|c| std::ffi::OsStr::from_bytes(c))
                .collect();
            Some((
                if named.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    named
                },
                change,
            ))
        })
        .collect())
}

/// An entry of a listing: its path components and its whole record.
type Record<'a> = (Vec<&'a [u8]>, &'a [u8]);

/// Each entry of a version-1 listing, as `entry` and the walk wrote them.
fn records(listing: &[u8]) -> io::Result<Vec<Record<'_>>> {
    struct Cursor<'a>(&'a [u8], usize);
    impl<'a> Cursor<'a> {
        fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
            let end = self
                .1
                .checked_add(n)
                .filter(|&e| e <= self.0.len())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "not a whole version-1 source listing",
                    )
                })?;
            let taken = &self.0[self.1..end];
            self.1 = end;
            Ok(taken)
        }
        fn u32(&mut self) -> io::Result<usize> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")) as usize)
        }
    }
    // mode, uid, gid, size, mtime, ctime, link count.
    const METADATA: usize = 4 + 4 + 4 + 8 + (8 + 4) + (8 + 4) + 8;
    let bad = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "not a whole version-1 source listing",
        )
    };
    let mut c = Cursor(listing, 0);
    if c.take(4)? != b"SKDG" || c.u32()? != VERSION as usize {
        return Err(bad());
    }
    let mut out = Vec::new();
    while c.1 < listing.len() {
        let start = c.1;
        let tag = c.take(1)?[0];
        let mut path = Vec::new();
        for _ in 0..c.u32()? {
            let n = c.u32()?;
            path.push(c.take(n)?);
        }
        c.take(METADATA)?;
        match tag {
            1 | 4 => {}
            2 => {
                c.take(8 + 32)?;
            }
            3 => {
                let n = c.u32()?;
                c.take(n)?;
            }
            _ => return Err(bad()),
        }
        out.push((path, &listing[start..c.1]));
    }
    Ok(out)
}

/// SHA-256 of a file's `size` bytes as read, and their count.
///
/// Holes are hashed as zeros without being read: a value log preallocates
/// its segments, so a young store is mostly hole. The hash covers the
/// logical content either way.
fn hash_file(file: &std::fs::File, size: u64, path: &[OsString]) -> io::Result<([u8; 32], u64)> {
    use std::os::unix::fs::FileExt;
    static ZEROS: [u8; 1 << 16] = [0; 1 << 16];
    let (mut sha, mut len, mut buf) = (Sha256::new(), 0u64, vec![0u8; 1 << 16]);
    while len < size {
        let (start, end) = match skeg_platform::next_data(file, len)? {
            Some((start, end)) => (start.min(size), end.min(size)),
            None => (size, size),
        };
        while len < start {
            let n = (start - len).min(ZEROS.len() as u64) as usize;
            sha.update(&ZEROS[..n]);
            len += n as u64;
        }
        while len < end {
            let want = (end - len).min(buf.len() as u64) as usize;
            let n = match file.read_at(&mut buf[..want], len) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "{} shrank while it was read: the source is changing",
                            path.iter().collect::<PathBuf>().display()
                        ),
                    ));
                }
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            sha.update(&buf[..n]);
            len += n as u64;
            #[cfg(test)]
            BYTES_READ.with(|b| b.set(b.get() + n as u64));
        }
    }
    Ok((sha.finalize().into(), len))
}

fn len32(n: usize) -> io::Result<u32> {
    u32::try_from(n).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "a length past u32"))
}

/// An entry's tag, path and metadata.
fn entry(out: &mut Out<'_>, path: &[OsString], st: &Stat) -> io::Result<()> {
    let tag: u8 = match st.kind {
        Kind::Dir => 1,
        Kind::File => 2,
        Kind::Symlink => 3,
        Kind::Other => 4,
    };
    out.put(&[tag])?;
    out.put(&len32(path.len())?.to_le_bytes())?;
    for c in path {
        out.put(&len32(c.as_bytes().len())?.to_le_bytes())?;
        out.put(c.as_bytes())?;
    }
    out.put(&st.mode.to_le_bytes())?;
    out.put(&st.uid.to_le_bytes())?;
    out.put(&st.gid.to_le_bytes())?;
    out.put(&st.size.to_le_bytes())?;
    out.put(&st.mtime.0.to_le_bytes())?;
    out.put(&st.mtime.1.to_le_bytes())?;
    out.put(&st.ctime.0.to_le_bytes())?;
    out.put(&st.ctime.1.to_le_bytes())?;
    out.put(&st.nlink.to_le_bytes())
}

#[cfg(test)]
#[path = "digest_tests.rs"]
mod tests;
