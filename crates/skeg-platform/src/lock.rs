// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Advisory whole-directory lock, so two processes cannot open the same store
//! at once. Concurrent opens would let both append to the same value log and
//! diverge their in-memory key indexes, corrupting the segment files.
//!
//! Backed by `flock(2)`. The lock is bound to the open file description, and the
//! kernel drops it when the process exits, a crash included. So a crashed
//! process leaves no stale lock and the next open acquires cleanly. A
//! lock-by-existence marker file would survive the crash and need manual
//! cleanup or a PID-liveness check.
//!
//! The lock is advisory: it only excludes other processes that also take it.
//! skeg takes it on every store open, so two skeg instances coordinate; a
//! foreign process writing the files raw is not stopped. That matches the threat
//! model, a second skeg on the same directory, not arbitrary writers.
//!
//! Semantics are reliable on local filesystems (APFS, ext4, xfs, btrfs). On
//! networked filesystems (NFS, SMB) `flock` behaviour has historically varied,
//! so those are out of the supported set; a caller can check the filesystem
//! before relying on the lock.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// Filename of the lock inside a store directory. Not a segment (`.seg`), so
/// `list_segments` ignores it.
pub const LOCK_FILE: &str = ".skeg.lock";

/// Holds a store's advisory lock for as long as the store is open. Dropping it,
/// or the process exiting, releases the lock.
#[derive(Debug)]
pub struct DirLock {
    // Keeping the `File` alive keeps its fd open, which keeps the flock held.
    _file: File,
}

impl DirLock {
    /// Take an exclusive advisory lock on `LOCK_FILE` inside `dir` (created if
    /// absent). `dir` must already exist.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::WouldBlock`] if another process already holds
    /// the lock (the store is open elsewhere), or an I/O error if the lock file
    /// cannot be opened.
    pub fn acquire_exclusive(dir: &Path) -> io::Result<Self> {
        let path = dir.join(LOCK_FILE);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false) // lock file holds no content; never clobber
            .open(&path)?;
        // SAFETY: `flock` is a syscall on a valid fd owned by `file`. LOCK_NB
        // makes it non-blocking: it returns 0 on success, or -1 with errno
        // EWOULDBLOCK when another open file description already holds the lock.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!("store already open by another process: {}", dir.display()),
                ));
            }
            return Err(err);
        }
        Ok(Self { _file: file })
    }
}

impl DirLock {
    /// Take a SHARED advisory lock on `LOCK_FILE` inside `dir`: many readers
    /// may hold it at once, and it excludes (and is excluded by) the
    /// exclusive lock a writer takes. For read-only opens of a store that is
    /// not being written - N reader replicas over one directory.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::WouldBlock`] if a writer holds the exclusive
    /// lock, or an I/O error if the pre-existing lock file cannot be opened.
    /// A shared open deliberately does not create the file: a completed store
    /// already has one, and creation / write access would make a genuine
    /// read-only mount impossible to serve.
    pub fn acquire_shared(dir: &Path) -> io::Result<Self> {
        let path = dir.join(LOCK_FILE);
        let file = OpenOptions::new().read(true).open(&path)?;
        // SAFETY: `flock` on a valid fd owned by `file`; LOCK_NB as above.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!("store is open for writing elsewhere: {}", dir.display()),
                ));
            }
            return Err(err);
        }
        Ok(Self { _file: file })
    }

    /// A shared lock on a lock file the caller opened (read-only, without
    /// creating it, by a path the caller trusts): many holders at once, none
    /// while an exclusive one is held. Refused, not waited for.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::WouldBlock`] while an exclusive lock is held, or the
    /// error of locking.
    pub fn lock_shared_existing(file: File) -> io::Result<Self> {
        // SAFETY: `flock` on a valid fd owned by `file`; LOCK_NB as above.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "held exclusively by another process",
                ));
            }
            return Err(err);
        }
        Ok(Self { _file: file })
    }
}

/// The exclusive lock of one store directory, carried from the moment it is
/// taken to the open that relies on it: the only lock a writable open can be
/// handed. An open checks - before it touches any data - that the lock file
/// this lock holds is the one in the directory it opens, the file every
/// other writer of that directory contends on: so not a shared lock (the
/// type cannot be built from one), not another directory's, not a lock file
/// since replaced.
#[derive(Debug)]
pub struct ExclusiveDirLock {
    lock: DirLock,
}

impl ExclusiveDirLock {
    /// Take the exclusive lock of `dir` (see [`DirLock::acquire_exclusive`]).
    ///
    /// # Errors
    ///
    /// As [`DirLock::acquire_exclusive`], or the directory's metadata.
    pub fn acquire(dir: &Path) -> io::Result<Self> {
        Ok(Self {
            lock: DirLock::acquire_exclusive(dir)?,
        })
    }

    /// Take the exclusive lock of a store that already exists, on its lock
    /// file as the caller opened it - read-only, without creating it, by a
    /// path the caller trusts. Two system calls on one descriptor: the file
    /// is opened, then locked; the lock is on that file and no other. A store
    /// another process holds is refused, not waited for.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::WouldBlock`] for a store another process holds, or
    /// the error of locking.
    pub fn lock_existing(file: File) -> io::Result<Self> {
        // SAFETY: `flock` on a valid fd owned by `file`; LOCK_NB as above. An
        // exclusive flock does not need the file open for writing.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "store already open by another process",
                ));
            }
            return Err(err);
        }
        Ok(Self {
            lock: DirLock { _file: file },
        })
    }

    /// The lock, once it is proven to be `dir`'s: the lock file in `dir`,
    /// however `dir` is spelled, is the file this lock holds.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::PermissionDenied`] for a lock that does not exclude
    /// other writers from `dir`, or the metadata of either.
    pub fn for_dir(self, dir: &Path) -> io::Result<DirLock> {
        let file_now = identity(&std::fs::metadata(dir.join(LOCK_FILE))?);
        let file_held = identity(&self.lock._file.metadata()?);
        if file_now != file_held {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "the lock handed to this open does not exclude other writers from {}",
                    dir.display()
                ),
            ));
        }
        Ok(self.lock)
    }
}

impl ExclusiveDirLock {
    /// A second handle on this lock, for a reader of `dir` while the lock is
    /// held: the descriptor duplicated, so it is the same lock, and closing
    /// the copy releases nothing. Proven to be `dir`'s as [`Self::for_dir`].
    ///
    /// # Errors
    ///
    /// As [`Self::for_dir`], or the duplication's.
    pub fn shared_for_dir(&self, dir: &Path) -> io::Result<DirLock> {
        if identity(&std::fs::metadata(dir.join(LOCK_FILE))?)
            != identity(&self.lock._file.metadata()?)
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "the lock handed to this open is not the lock of {}",
                    dir.display()
                ),
            ));
        }
        Ok(DirLock {
            _file: self.lock._file.try_clone()?,
        })
    }
}

impl ExclusiveDirLock {
    /// [`Self::shared_for_dir`] for a directory held open: the lock file
    /// found beneath THAT directory, not beneath whatever a path names now.
    ///
    /// # Errors
    ///
    /// The lock beneath `dir` is not this one, or the `fstatat` or the
    /// duplication's error.
    pub fn shared_beneath(&self, dir: &crate::Dir) -> io::Result<DirLock> {
        let there = dir.stat_at(std::ffi::OsStr::new(LOCK_FILE))?;
        if (there.dev, there.ino) != identity(&self.lock._file.metadata()?) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the lock handed to this open is not the lock of the directory held",
            ));
        }
        Ok(DirLock {
            _file: self.lock._file.try_clone()?,
        })
    }
}

fn identity(m: &std::fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (m.dev(), m.ino())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_acquire_on_same_dir_is_refused() {
        let dir = tempfile::TempDir::new().unwrap();
        let _held = DirLock::acquire_exclusive(dir.path()).unwrap();
        // A second live handle on the same directory (this process stands in for
        // a second one; flock is per open file description, so it contends).
        let err = DirLock::acquire_exclusive(dir.path()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    }

    #[test]
    fn shared_locks_coexist_but_exclude_the_writer() {
        let dir = tempfile::TempDir::new().unwrap();
        // Readers open an existing completed store; they must not create its lock.
        drop(DirLock::acquire_exclusive(dir.path()).unwrap());
        let _r1 = DirLock::acquire_shared(dir.path()).unwrap();
        let _r2 = DirLock::acquire_shared(dir.path()).unwrap();
        let err = DirLock::acquire_exclusive(dir.path()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        drop((_r1, _r2));
        let _w = DirLock::acquire_exclusive(dir.path()).unwrap();
        let err = DirLock::acquire_shared(dir.path()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    }

    /// A replica may be mounted truly read-only. Its lock file was created by
    /// the writer that produced the store, so taking a shared flock must not
    /// require `O_RDWR` or permission to create that file.
    #[cfg(unix)]
    #[test]
    fn shared_lock_opens_an_existing_read_only_lock_file() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        DirLock::acquire_exclusive(dir.path()).unwrap();
        let path = dir.path().join(LOCK_FILE);
        let saved = std::fs::metadata(&path).unwrap().permissions();
        std::fs::set_permissions(&path, PermissionsExt::from_mode(0o400)).unwrap();

        let reader = DirLock::acquire_shared(dir.path())
            .expect("a shared lock needs only read access to an existing lock file");
        drop(reader);
        std::fs::set_permissions(&path, saved).unwrap();
    }

    #[test]
    fn releases_on_drop() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let _held = DirLock::acquire_exclusive(dir.path()).unwrap();
        }
        // Prior handle dropped, so the lock is free again.
        DirLock::acquire_exclusive(dir.path()).expect("lock free after drop");
    }
}
