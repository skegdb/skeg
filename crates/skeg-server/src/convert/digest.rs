//! The digest of a source: every entry of its tree - the root, every
//! directory (empty ones too), file, link and anything else - with its
//! metadata, files by the SHA-256 of their bytes, in one canonical stream.
//! Taken at the start and at the end of a conversion, it tells whether the
//! source changed while it was read, and the listing tells where.
//!
//! The stream, version 1, every number little-endian and of fixed width:
//!
//! - `SKDG`, `u32` version;
//! - per entry, in depth-first order with each directory's names sorted as
//!   bytes (so the order is lexicographic over the sequence of name
//!   components, the root first, with none): `u8` tag (1 directory, 2 file,
//!   3 link, 4 anything else); `u32` component count, then per component a
//!   `u32` length and its bytes; `u32` mode, `u32` uid, `u32` gid, `u64`
//!   size, `i64` + `u32` mtime, `i64` + `u32` ctime, `u64` link count; then
//!   for a file the `u64` length read and the 32-byte SHA-256 of its bytes,
//!   for a link a `u32` length and the bytes of its target.
//!
//! Left out, deliberately: atime (reading changes it), inode and device
//! numbers (not properties of the content), ACLs and extended attributes
//! (skeg neither writes nor reads them; a change to one goes unseen).
//!
//! The walk is anchored to descriptors: every directory is opened relative to
//! its parent's, no link is followed, nothing but a regular file is opened,
//! and only with the source's locks held. The listing is streamed, never
//! held; what the walk holds is the sorted name list of every directory on
//! the path from the root to the one being read - the sum of those lists, not
//! the size of the tree - and one read buffer.

use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

use sha2::{Digest as _, Sha256};
use skeg_platform::{Dir, Kind, Stat};

use super::SourceLocks;

const VERSION: u32 = 1;

/// A source's digest, and what the walk found that a conversion cannot
/// carry: entries that are neither a directory, a file nor a link. The hash
/// alone would not say so; the command refuses on these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceDigest {
    pub sha256: [u8; 32],
    /// FIFOs, sockets, devices: recorded, never opened.
    pub special: Vec<PathBuf>,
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
    /// The SHA-256 of the source's listing, which is also written to
    /// `listing` when one is given.
    ///
    /// # Errors
    ///
    /// Any error walking or reading the source, or writing the listing.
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
                Kind::Dir => self.walk(&dir.subdir(&name)?, path, out, special)?,
                Kind::File => {
                    #[cfg(test)]
                    super::record(&self.named, super::SourceEvent::Opened(path.iter().collect::<PathBuf>()));
                    let mut file = dir.open_beneath(std::path::Path::new(&name))?;
                    let (mut sha, mut len, mut buf) = (Sha256::new(), 0u64, vec![0u8; 1 << 16]);
                    loop {
                        let n = file.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        sha.update(&buf[..n]);
                        len += n as u64;
                    }
                    out.put(&len.to_le_bytes())?;
                    out.put(&sha.finalize())?;
                }
                Kind::Symlink => {
                    let target = dir.read_link_at(&name)?;
                    out.put(&len32(target.len())?.to_le_bytes())?;
                    out.put(&target)?;
                }
                // Recorded by its metadata; never opened.
                Kind::Other => special.push(path.iter().collect()),
            }
            path.pop();
        }
        Ok(())
    }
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
