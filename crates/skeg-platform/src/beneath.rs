// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Opening files beneath a directory without following any link.
//!
//! `O_NOFOLLOW` protects only the last component of a path: every directory
//! on the way is still resolved through whatever links it holds. A reader
//! that must stay inside one tree and never pass through a link - the
//! offline conversion's reader of a source store - walks the path one
//! component at a time from a descriptor of the tree's root, each step an
//! `openat` that refuses a link, so what it opens is what the tree holds
//! under those names, and nothing a link points at.

use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::{Component, Path};

/// An open directory, the anchor of [`Dir::open_beneath`] and
/// [`Dir::entries`]: everything read through it is read from the directory
/// opened, whatever its path names afterwards.
#[derive(Debug)]
pub struct Dir(File);

/// What `stat` says of an entry, read without following it: the fields a
/// digest of a tree records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stat {
    pub kind: Kind,
    /// Permission and type bits.
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub size: u64,
    pub mtime: (i64, u32),
    pub ctime: (i64, u32),
    pub nlink: u64,
    /// The file's identity - not part of what a digest records, but what
    /// ties a later open of the name to this `stat`.
    pub dev: u64,
    pub ino: u64,
}

/// What an entry of a directory is, read without following it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Dir,
    File,
    Symlink,
    /// A FIFO, a socket, a device.
    Other,
}

impl Dir {
    /// Open the directory at `path` (the path itself is resolved as given:
    /// the anchor may be named through a link, what lies beneath it may not).
    ///
    /// # Errors
    ///
    /// The open's error, or `path` not being a directory.
    pub fn open(path: &Path) -> io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        // `O_DIRECTORY`: anything else - a FIFO above all, whose open would
        // wait for a writer - is refused by the open itself.
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(path)?;
        Ok(Self(file))
    }

    /// The directory named `name` beneath this one, opened without following
    /// a link.
    ///
    /// # Errors
    ///
    /// A name that is not a plain name, a link or anything but a directory
    /// (`ELOOP` / `ENOTDIR`), or the open's own error.
    pub fn subdir(&self, name: &std::ffi::OsStr) -> io::Result<Self> {
        plain(name)?;
        Ok(Self(openat(
            &self.0,
            name.as_bytes(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )?))
    }

    /// What `name` beneath this directory is, without following it.
    ///
    /// # Errors
    ///
    /// A name that is not a plain name, or the `fstatat` error.
    pub fn stat_at(&self, name: &std::ffi::OsStr) -> io::Result<Stat> {
        plain(name)?;
        stat_at(&self.0, name.as_bytes())
    }

    /// What this directory itself is.
    ///
    /// # Errors
    ///
    /// The `fstat` error.
    pub fn stat(&self) -> io::Result<Stat> {
        stat_at(&self.0, b"")
    }

    /// The target of the link `name` beneath this directory, as the bytes
    /// the filesystem holds.
    ///
    /// # Errors
    ///
    /// A name that is not a plain name, not a link, or the `readlinkat` error.
    pub fn read_link_at(&self, name: &std::ffi::OsStr) -> io::Result<Vec<u8>> {
        plain(name)?;
        let c = cstr(name.as_bytes())?;
        let mut buf = vec![0u8; libc::PATH_MAX as usize + 1];
        // SAFETY: valid descriptor, NUL-terminated name, a buffer of the
        // length given.
        let n = unsafe {
            libc::readlinkat(
                self.0.as_raw_fd(),
                c.as_ptr(),
                buf.as_mut_ptr().cast(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        let n = n as usize;
        if n == buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "a link target longer than PATH_MAX",
            ));
        }
        buf.truncate(n);
        Ok(buf)
    }

    /// This directory's identity on the filesystem: device and inode.
    ///
    /// # Errors
    ///
    /// The `fstat` error.
    pub fn identity(&self) -> io::Result<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let m = self.0.metadata()?;
        Ok((m.dev(), m.ino()))
    }

    /// The directory above this one, reached through this one's `..`: its
    /// parent as the filesystem holds it, whatever path named this one.
    ///
    /// # Errors
    ///
    /// The open's error.
    pub fn parent(&self) -> io::Result<Self> {
        Ok(Self(openat(
            &self.0,
            b"..",
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )?))
    }

    /// Create the directory `name` beneath this one.
    ///
    /// # Errors
    ///
    /// A name that is not a plain name, or the `mkdirat` error (an existing
    /// entry of that name included).
    pub fn mkdir(&self, name: &std::ffi::OsStr, mode: u32) -> io::Result<()> {
        plain(name)?;
        let c = cstr(name.as_bytes())?;
        // SAFETY: valid descriptor and NUL-terminated name.
        if unsafe { libc::mkdirat(self.0.as_raw_fd(), c.as_ptr(), mode as libc::mode_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Create the file `name` beneath this one for writing; it must not
    /// exist, and a link in its place is refused.
    ///
    /// # Errors
    ///
    /// A name that is not a plain name, or the open's error (`EEXIST` for an
    /// entry already there).
    pub fn create_new(&self, name: &std::ffi::OsStr) -> io::Result<File> {
        plain(name)?;
        let c = cstr(name.as_bytes())?;
        // SAFETY: valid descriptor, NUL-terminated name; `openat` returns a new
        // descriptor we own, or -1.
        let fd = unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                c.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` was just returned by `openat` and is owned by nothing else.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    /// Make this directory's entries durable, as `sync_dir` does (on macOS a
    /// full sync to the device, not only to the drive's cache).
    ///
    /// # Errors
    ///
    /// The `fsync` error.
    pub fn sync(&self) -> io::Result<()> {
        // Recorded in `sync_log` by `sync_dir_fd` itself.
        crate::file::sync_dir_fd(&self.0)
    }

    /// Rename `from` to `to`, both beneath this directory, only if nothing is
    /// named `to` - never replacing what is there, however it got there.
    ///
    /// # Errors
    ///
    /// Names that are not plain, `EEXIST` when `to` exists, or the rename's
    /// own error.
    pub fn rename_noreplace(&self, from: &std::ffi::OsStr, to: &std::ffi::OsStr) -> io::Result<()> {
        plain(from)?;
        plain(to)?;
        let (f, t) = (cstr(from.as_bytes())?, cstr(to.as_bytes())?);
        let fd = self.0.as_raw_fd();
        #[cfg(target_os = "macos")]
        // SAFETY: valid descriptors and NUL-terminated names.
        let rc = unsafe { libc::renameatx_np(fd, f.as_ptr(), fd, t.as_ptr(), libc::RENAME_EXCL) };
        #[cfg(target_os = "linux")]
        // SAFETY: valid descriptors and NUL-terminated names.
        let rc = unsafe { libc::renameat2(fd, f.as_ptr(), fd, t.as_ptr(), libc::RENAME_NOREPLACE) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Rename `from` to `to`, both beneath this directory, replacing `to` if
    /// it exists - atomically, one name or the other. For a file whose new
    /// version must take the old one's place; `rename_noreplace` is the one
    /// for a name that must not be taken from anyone.
    ///
    /// # Errors
    ///
    /// Names that are not plain, or the rename's own error.
    pub fn rename_replacing(&self, from: &std::ffi::OsStr, to: &std::ffi::OsStr) -> io::Result<()> {
        plain(from)?;
        plain(to)?;
        let (f, t) = (cstr(from.as_bytes())?, cstr(to.as_bytes())?);
        let fd = self.0.as_raw_fd();
        // SAFETY: valid descriptors and NUL-terminated names.
        if unsafe { libc::renameat(fd, f.as_ptr(), fd, t.as_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Remove the file `name` beneath this directory.
    ///
    /// # Errors
    ///
    /// A name that is not plain, or the `unlinkat` error.
    pub fn remove_file(&self, name: &std::ffi::OsStr) -> io::Result<()> {
        self.unlink(name, 0)
    }

    /// Remove the empty directory `name` beneath this directory.
    ///
    /// # Errors
    ///
    /// A name that is not plain, or the `unlinkat` error.
    pub fn remove_dir(&self, name: &std::ffi::OsStr) -> io::Result<()> {
        self.unlink(name, libc::AT_REMOVEDIR)
    }

    fn unlink(&self, name: &std::ffi::OsStr, flags: libc::c_int) -> io::Result<()> {
        plain(name)?;
        let c = cstr(name.as_bytes())?;
        // SAFETY: valid descriptor and NUL-terminated name.
        if unsafe { libc::unlinkat(self.0.as_raw_fd(), c.as_ptr(), flags) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// The entries of this directory - `.` and `..` left out - each with
    /// what it is, read from the directory held (never re-resolving its
    /// path) and without following links.
    ///
    /// # Errors
    ///
    /// Any error reading the directory or examining an entry.
    pub fn entries(&self) -> io::Result<Vec<(std::ffi::OsString, Kind)>> {
        use std::os::unix::ffi::OsStringExt;
        let mut out = Vec::new();
        self.for_each_entry(|name, kind| {
            out.push((std::ffi::OsString::from_vec(name.to_vec()), kind));
            Ok(())
        })?;
        Ok(out)
    }

    /// [`entries`](Self::entries) one at a time, the name lent for the
    /// call: nothing of an entry is kept unless `f` keeps it. An error from
    /// `f` stops the enumeration and is returned.
    ///
    /// # Errors
    ///
    /// Any error reading the directory or examining an entry, or `f`'s.
    pub fn for_each_entry(
        &self,
        mut f: impl FnMut(&[u8], Kind) -> io::Result<()>,
    ) -> io::Result<()> {
        // Each enumeration opens the directory afresh, relative to the one
        // held: a new open file description, so a position of its own. A
        // duplicate of the held descriptor would share one position among
        // every enumeration, and two at once would move each other.
        let own = openat(
            &self.0,
            b".",
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )?;
        let fd = std::os::unix::io::IntoRawFd::into_raw_fd(own);
        // SAFETY: `fd` is a valid, owned directory descriptor; on success the
        // stream owns it and `closedir` below closes both.
        let stream = unsafe { libc::fdopendir(fd) };
        if stream.is_null() {
            let e = io::Error::last_os_error();
            // SAFETY: `fdopendir` failed, so `fd` is still ours to close.
            unsafe { libc::close(fd) };
            return Err(e);
        }
        let result = loop {
            // `readdir` reports its errors through errno only.
            // SAFETY: resetting this thread's errno.
            unsafe { *errno_location() = 0 };
            // SAFETY: `stream` is open; the entry stays valid until the next
            // call on it, and is used only before that.
            let entry = unsafe { libc::readdir(stream) };
            if entry.is_null() {
                let e = io::Error::last_os_error();
                break if e.raw_os_error() == Some(0) {
                    Ok(())
                } else {
                    Err(e)
                };
            }
            // SAFETY: `d_name` is a NUL-terminated string inside the entry,
            // read before the next call on the stream.
            let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) }.to_bytes();
            if name == b"." || name == b".." {
                continue;
            }
            #[cfg(test)]
            after_an_entry(&self.0);
            let kind = match kind_at(&self.0, name) {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            if let Err(e) = f(name, kind) {
                break Err(e);
            }
        };
        // SAFETY: `stream` is open and closed exactly once.
        unsafe { libc::closedir(stream) };
        result
    }

    /// Open the regular file at `rel` beneath this directory for reading.
    /// `rel` is relative and made only of plain names; every directory on
    /// the way and the file itself must be what the tree holds under that
    /// name, not a link. Opened without blocking, so a FIFO or a device is
    /// refused instead of waited on.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] for a path that is not relative and
    /// plain, a link anywhere on the way (`ELOOP` / `ENOTDIR`), anything but
    /// a regular file at the end, or the open's own error.
    pub fn open_beneath(&self, rel: &Path) -> io::Result<File> {
        let mut names = Vec::new();
        for c in rel.components() {
            match c {
                Component::Normal(name) => names.push(name),
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("{} is not a plain relative path", rel.display()),
                    ));
                }
            }
        }
        let Some((last, dirs)) = names.split_last() else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "an empty path"));
        };
        let mut at: Option<File> = None;
        for name in dirs {
            let parent = at.as_ref().unwrap_or(&self.0);
            at = Some(openat(
                parent,
                name.as_bytes(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )?);
        }
        let parent = at.as_ref().unwrap_or(&self.0);
        let file = openat(
            parent,
            last.as_bytes(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY | libc::O_CLOEXEC,
        )?;
        if !file.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is not a regular file", rel.display()),
            ));
        }
        Ok(file)
    }
}

/// Test probes, each armed for one directory (by its identity on the
/// filesystem) and run once, by the next enumeration OF THAT DIRECTORY, right
/// after it read an entry - a place to park it mid-listing. An enumeration of
/// any other directory, in any other test, leaves it armed.
#[cfg(test)]
type EntryProbe = ((u64, u64), Box<dyn FnOnce() + Send>);
#[cfg(test)]
static AFTER_AN_ENTRY: std::sync::Mutex<Vec<EntryProbe>> = std::sync::Mutex::new(Vec::new());

/// An armed probe; disarmed when dropped, if it has not run.
#[cfg(test)]
#[must_use]
struct Armed((u64, u64));

#[cfg(test)]
impl Drop for Armed {
    fn drop(&mut self) {
        AFTER_AN_ENTRY
            .lock()
            .unwrap()
            .retain(|(id, _)| *id != self.0);
    }
}

#[cfg(test)]
impl Armed {
    fn is_armed(&self) -> bool {
        AFTER_AN_ENTRY
            .lock()
            .unwrap()
            .iter()
            .any(|(id, _)| *id == self.0)
    }
}

#[cfg(test)]
fn dir_identity(f: &File) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let m = f.metadata().unwrap();
    (m.dev(), m.ino())
}

/// Arm a probe for the next enumeration of `dir`.
#[cfg(test)]
fn arm_after_an_entry(dir: &Dir, probe: impl FnOnce() + Send + 'static) -> Armed {
    let id = dir_identity(&dir.0);
    AFTER_AN_ENTRY.lock().unwrap().push((id, Box::new(probe)));
    Armed(id)
}

#[cfg(test)]
fn after_an_entry(dir: &File) {
    let id = dir_identity(dir);
    let probe = {
        let mut probes = AFTER_AN_ENTRY.lock().unwrap();
        let i = probes.iter().position(|(p, _)| *p == id);
        i.map(|i| probes.remove(i).1)
    };
    if let Some(probe) = probe {
        probe();
    }
}

/// Make a file's data and metadata durable (`File::sync_all`).
///
/// # Errors
///
/// The sync's error.
pub fn sync_file(file: &File) -> io::Result<()> {
    file.sync_all()?;
    #[cfg(any(test, feature = "testing"))]
    sync_log::record(file);
    Ok(())
}

/// Every successful [`sync_file`], [`Dir::sync`] and directory sync
/// (`crate::file::sync_dir_fd`), by the identity of the
/// resource synced, in order: what a test reads to see that a sync was made
/// on the resource it names, which an event beside the call cannot show.
#[cfg(any(test, feature = "testing"))]
pub mod sync_log {
    use std::fs::File;

    static LOG: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

    pub(crate) fn record(f: &File) {
        use std::os::unix::fs::MetadataExt;
        if let Ok(m) = f.metadata() {
            LOG.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((m.dev(), m.ino()));
        }
    }

    /// Where the log stands now: a test takes it before the work it
    /// observes and reads only what came [`since`] - no clearing, which would
    /// take entries from tests running beside it.
    #[must_use]
    pub fn mark() -> usize {
        LOG.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// The syncs recorded since `mark` of the resources in `ids`, in the
    /// order made. Entries from before the mark - of a file whose inode an
    /// earlier fixture used - are not included.
    #[must_use]
    pub fn since(mark: usize, ids: &[(u64, u64)]) -> Vec<(u64, u64)> {
        LOG.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .skip(mark)
            .filter(|id| ids.contains(id))
            .copied()
            .collect()
    }
}

/// A name as a NUL-terminated string on the stack. A name beneath a
/// directory is at most 255 bytes on Linux and macOS, so working by name
/// takes no heap: a reader charged for its memory needs no credit for it.
struct CName([u8; 256]);

impl CName {
    fn as_ptr(&self) -> *const libc::c_char {
        self.0.as_ptr().cast()
    }
}

fn cstr(b: &[u8]) -> io::Result<CName> {
    if b.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a NUL in a name",
        ));
    }
    let mut buf = [0u8; 256];
    if b.len() >= buf.len() {
        return Err(io::Error::from_raw_os_error(libc::ENAMETOOLONG));
    }
    buf[..b.len()].copy_from_slice(b);
    Ok(CName(buf))
}

/// A single plain name: not empty, no separator, not `.` or `..`.
fn plain(name: &std::ffi::OsStr) -> io::Result<()> {
    let b = name.as_bytes();
    if b.is_empty() || b == b"." || b == b".." || b.contains(&b'/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a plain name", name.display()),
        ));
    }
    Ok(())
}

/// What `name` in `dir` is, without following it.
fn kind_at(dir: &File, name: &[u8]) -> io::Result<Kind> {
    Ok(stat_at(dir, name)?.kind)
}

/// `stat` of `name` in `dir` without following it; of `dir` itself for an
/// empty name.
fn stat_at(dir: &File, name: &[u8]) -> io::Result<Stat> {
    let c = cstr(name)?;
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    let rc = if name.is_empty() {
        // SAFETY: valid descriptor and a buffer `fstat` fills on success.
        unsafe { libc::fstat(dir.as_raw_fd(), st.as_mut_ptr()) }
    } else {
        // SAFETY: valid descriptor, NUL-terminated name, and a buffer
        // `fstatat` fills entirely on success.
        unsafe {
            libc::fstatat(
                dir.as_raw_fd(),
                c.as_ptr(),
                st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        }
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: filled by the successful call above.
    let st = unsafe { st.assume_init() };
    let kind = match st.st_mode & libc::S_IFMT {
        libc::S_IFDIR => Kind::Dir,
        libc::S_IFREG => Kind::File,
        libc::S_IFLNK => Kind::Symlink,
        _ => Kind::Other,
    };
    // The stat fields differ in width by platform: `from` and `as` widen on one and are
    // the identity on another.
    #[allow(clippy::unnecessary_cast, clippy::useless_conversion)]
    Ok(Stat {
        kind,
        mode: u32::from(st.st_mode),
        uid: st.st_uid as u32,
        gid: st.st_gid as u32,
        size: st.st_size as u64,
        mtime: (st.st_mtime as i64, st.st_mtime_nsec as u32),
        ctime: (st.st_ctime as i64, st.st_ctime_nsec as u32),
        nlink: u64::from(st.st_nlink),
        dev: st.st_dev as u64,
        ino: st.st_ino as u64,
    })
}

#[cfg(target_os = "macos")]
fn errno_location() -> *mut libc::c_int {
    // SAFETY: returns this thread's errno slot.
    unsafe { libc::__error() }
}

#[cfg(not(target_os = "macos"))]
fn errno_location() -> *mut libc::c_int {
    // SAFETY: returns this thread's errno slot.
    unsafe { libc::__errno_location() }
}

fn openat(dir: &File, name: &[u8], flags: libc::c_int) -> io::Result<File> {
    let name = cstr(name)?;
    // SAFETY: `dir` is an open descriptor, `name` a NUL-terminated string
    // that outlives the call; `openat` returns a new descriptor we own, or -1.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was just returned by `openat` and is owned by nothing else.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    /// The longest name keeps its terminator; one byte more is refused
    /// before it could take the terminator's place.
    #[test]
    fn a_name_keeps_its_terminator_up_to_the_limit() {
        let c = cstr(&[b'n'; 255]).unwrap();
        assert_eq!(c.0[255], 0);
        let err = cstr(&[b'n'; 256]).err().unwrap();
        assert_eq!(err.raw_os_error(), Some(libc::ENAMETOOLONG));
    }

    fn tree() -> tempfile::TempDir {
        let d = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(d.path().join("a/b")).unwrap();
        std::fs::write(d.path().join("a/b/f"), b"inside").unwrap();
        d
    }

    #[test]
    fn a_plain_path_opens() {
        let d = tree();
        let mut s = String::new();
        Dir::open(d.path())
            .unwrap()
            .open_beneath(Path::new("a/b/f"))
            .unwrap()
            .read_to_string(&mut s)
            .unwrap();
        assert_eq!(s, "inside");
    }

    #[test]
    fn no_link_is_followed_anywhere_on_the_way() {
        let d = tree();
        let outside = tempfile::TempDir::new().unwrap();
        std::fs::write(outside.path().join("f"), b"outside").unwrap();
        std::os::unix::fs::symlink(d.path().join("a"), d.path().join("alias")).unwrap();
        std::os::unix::fs::symlink(outside.path(), d.path().join("out")).unwrap();
        std::os::unix::fs::symlink(d.path().join("a/b/f"), d.path().join("a/b/link")).unwrap();
        let dir = Dir::open(d.path()).unwrap();
        for rel in ["alias/b/f", "out/f", "a/b/link"] {
            assert!(
                dir.open_beneath(Path::new(rel)).is_err(),
                "{rel} went through a link"
            );
        }
    }

    #[test]
    fn only_plain_relative_paths_are_taken() {
        let d = tree();
        let dir = Dir::open(d.path()).unwrap();
        let abs = d.path().join("a/b/f");
        for rel in [
            abs.as_path(),
            Path::new("a/../a/b/f"),
            Path::new("./a/b/f"),
            Path::new(""),
        ] {
            assert_eq!(
                dir.open_beneath(rel).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "{}",
                rel.display()
            );
        }
    }

    #[test]
    fn a_fifo_is_refused_without_waiting() {
        let d = tree();
        let fifo = d.path().join("a/fifo");
        let c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let e = Dir::open(d.path())
            .unwrap()
            .open_beneath(Path::new("a/fifo"))
            .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
    }

    /// A FIFO in place of the root is refused at once, not waited on.
    #[test]
    fn a_fifo_is_not_a_root() {
        let d = tempfile::TempDir::new().unwrap();
        let fifo = d.path().join("root");
        let c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        let p = fifo.clone();
        std::thread::spawn(move || {
            let _ = tx.send(Dir::open(&p).is_err());
        });
        let refused = rx.recv_timeout(std::time::Duration::from_secs(5));
        if refused.is_err() {
            // Release the opener blocked on the FIFO before failing.
            use std::os::unix::fs::OpenOptionsExt;
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&fifo);
        }
        assert_eq!(
            refused,
            Ok(true),
            "a FIFO root blocked the open or was taken"
        );
        // A root named through a link to a directory is still a root.
        std::fs::create_dir(d.path().join("real")).unwrap();
        std::os::unix::fs::symlink(d.path().join("real"), d.path().join("alias")).unwrap();
        Dir::open(&d.path().join("alias")).expect("an alias of a directory");
    }

    #[test]
    fn an_error_from_the_visitor_stops_the_enumeration_and_is_returned() {
        let d = tempfile::TempDir::new().unwrap();
        for n in ["a", "b", "c", "d"] {
            std::fs::write(d.path().join(n), b"").unwrap();
        }
        let dir = Dir::open(d.path()).unwrap();
        let mut seen = 0;
        let got = dir.for_each_entry(|_, _| {
            seen += 1;
            if seen == 2 {
                Err(io::Error::other("enough"))
            } else {
                Ok(())
            }
        });
        assert_eq!(got.unwrap_err().to_string(), "enough");
        assert_eq!(seen, 2, "entries visited past the error");
        let mut all = Vec::new();
        dir.for_each_entry(|n, k| {
            all.push((n.to_vec(), k));
            Ok(())
        })
        .unwrap();
        all.sort();
        assert_eq!(all.len(), 4);
    }

    #[test]
    fn entries_are_read_from_the_directory_held_not_the_path() {
        let d = tempfile::TempDir::new().unwrap();
        let (a, b) = (d.path().join("a"), d.path().join("b"));
        for (dir, names) in [(&a, ["x", "y"].as_slice()), (&b, ["z"].as_slice())] {
            std::fs::create_dir(dir).unwrap();
            for n in names {
                std::fs::write(dir.join(n), b"").unwrap();
            }
        }
        std::fs::create_dir(a.join("sub")).unwrap();
        std::os::unix::fs::symlink(&b, a.join("link")).unwrap();
        let alias = d.path().join("alias");
        std::os::unix::fs::symlink(&a, &alias).unwrap();
        let dir = Dir::open(&alias).unwrap();
        std::fs::remove_file(&alias).unwrap();
        std::os::unix::fs::symlink(&b, &alias).unwrap();
        let mut got: Vec<(String, Kind)> = dir
            .entries()
            .unwrap()
            .into_iter()
            .map(|(n, k)| (n.to_string_lossy().into_owned(), k))
            .collect();
        got.sort();
        assert_eq!(
            got,
            vec![
                ("link".into(), Kind::Symlink),
                ("sub".into(), Kind::Dir),
                ("x".into(), Kind::File),
                ("y".into(), Kind::File),
            ],
            "the directory opened, not the one the path names now"
        );
    }

    fn many(n: usize) -> tempfile::TempDir {
        let d = tempfile::TempDir::new().unwrap();
        for i in 0..n {
            std::fs::write(d.path().join(format!("entry-with-a-long-name-{i:05}")), b"").unwrap();
        }
        d
    }

    fn names(dir: &Dir) -> Vec<std::ffi::OsString> {
        let mut v: Vec<_> = dir.entries().unwrap().into_iter().map(|(n, _)| n).collect();
        v.sort();
        v
    }

    /// Each enumeration has its own position in the directory: one parked
    /// mid-listing while another runs to the end resumes where it was, and
    /// both see every entry once. (Enough entries that a listing takes more
    /// than one fill of the kernel's buffer.)
    #[test]
    fn an_enumeration_is_not_moved_by_another() {
        const N: usize = 3000;
        let d = many(N);
        let dir = std::sync::Arc::new(Dir::open(d.path()).unwrap());
        let (inner, seen) = (
            dir.clone(),
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        );
        let record = seen.clone();
        let armed = arm_after_an_entry(&dir, move || {
            record.lock().unwrap().extend(names(&inner));
        });
        // Another directory's enumeration does not take it.
        let other = many(3);
        names(&Dir::open(other.path()).unwrap());
        assert!(armed.is_armed(), "an unrelated enumeration took the probe");
        let outer = names(&dir);
        assert!(
            !armed.is_armed(),
            "the probe did not run in the listing it was armed for"
        );
        let inner = seen.lock().unwrap().clone();
        for (which, got) in [("parked", &outer), ("run through", &inner)] {
            let mut unique = got.clone();
            unique.dedup();
            assert_eq!(unique.len(), got.len(), "{which}: an entry twice");
            assert_eq!(got.len(), N, "{which}: entries missing");
        }
        assert_eq!(names(&dir).len(), N, "and once more, in sequence");
    }

    #[test]
    fn concurrent_enumerations_each_see_everything_once() {
        const N: usize = 2000;
        let d = many(N);
        let dir = std::sync::Arc::new(Dir::open(d.path()).unwrap());
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    for _ in 0..10 {
                        let got = names(&dir);
                        let mut unique = got.clone();
                        unique.dedup();
                        assert_eq!((unique.len(), got.len()), (N, N));
                    }
                })
            })
            .collect();
        for t in threads {
            t.join()
                .expect("an enumeration saw a partial or repeated listing");
        }
    }

    #[test]
    fn a_replacing_rename_takes_the_old_name_and_never_leaves_a_link_followed() {
        let d = tempfile::TempDir::new().unwrap();
        let dir = Dir::open(d.path()).unwrap();
        let o = |s: &str| std::ffi::OsString::from(s);
        std::fs::write(d.path().join("new"), b"new").unwrap();
        std::fs::write(d.path().join("old"), b"old").unwrap();
        dir.rename_replacing(&o("new"), &o("old")).unwrap();
        assert_eq!(std::fs::read(d.path().join("old")).unwrap(), b"new");
        assert!(!d.path().join("new").exists());
        // The name is replaced, not what a link there points to.
        let outside = tempfile::TempDir::new().unwrap();
        std::fs::write(outside.path().join("target"), b"untouched").unwrap();
        std::os::unix::fs::symlink(outside.path().join("target"), d.path().join("link")).unwrap();
        std::fs::write(d.path().join("next"), b"next").unwrap();
        dir.rename_replacing(&o("next"), &o("link")).unwrap();
        assert_eq!(
            std::fs::read(outside.path().join("target")).unwrap(),
            b"untouched"
        );
        assert_eq!(std::fs::read(d.path().join("link")).unwrap(), b"next");
        assert!(
            dir.rename_replacing(&o("a/b"), &o("c")).is_err(),
            "a name, not a path"
        );
    }

    #[test]
    fn a_rename_never_replaces_what_is_there() {
        let d = tempfile::TempDir::new().unwrap();
        let dir = Dir::open(d.path()).unwrap();
        let o = |s: &str| std::ffi::OsString::from(s);
        dir.mkdir(&o("from"), 0o700).unwrap();
        dir.mkdir(&o("empty-dir"), 0o700).unwrap();
        std::fs::write(d.path().join("a-file"), b"kept").unwrap();
        for to in ["empty-dir", "a-file"] {
            let e = dir.rename_noreplace(&o("from"), &o(to)).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::AlreadyExists, "{to}: {e}");
        }
        assert_eq!(std::fs::read(d.path().join("a-file")).unwrap(), b"kept");
        dir.rename_noreplace(&o("from"), &o("to")).unwrap();
        assert!(d.path().join("to").is_dir() && !d.path().join("from").exists());
    }

    #[test]
    fn create_new_takes_nothing_already_named() {
        let d = tempfile::TempDir::new().unwrap();
        let dir = Dir::open(d.path()).unwrap();
        let name = std::ffi::OsString::from("f");
        drop(dir.create_new(&name).unwrap());
        assert_eq!(
            dir.create_new(&name).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        std::os::unix::fs::symlink(d.path().join("f"), d.path().join("l")).unwrap();
        assert!(
            dir.create_new(&std::ffi::OsString::from("l")).is_err(),
            "a link in its place"
        );
    }

    #[test]
    fn the_parent_is_the_directory_above_whatever_named_this_one() {
        let d = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(d.path().join("a/b")).unwrap();
        std::os::unix::fs::symlink(d.path().join("a/b"), d.path().join("alias")).unwrap();
        let via_alias = Dir::open(&d.path().join("alias")).unwrap();
        let a = Dir::open(&d.path().join("a")).unwrap();
        assert_eq!(
            via_alias.parent().unwrap().identity().unwrap(),
            a.identity().unwrap()
        );
    }
}
