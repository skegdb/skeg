//! Opening files beneath a directory without following any link.
//!
//! `O_NOFOLLOW` protects only the last component of a path: every directory
//! on the way is still resolved through whatever links it holds. A reader
//! that must stay inside one tree and never pass through a link - the
//! offline conversion's reader of a source store - walks the path one
//! component at a time from a descriptor of the tree's root, each step an
//! `openat` that refuses a link, so what it opens is what the tree holds
//! under those names, and nothing a link points at.

use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::{Component, Path};

/// An open directory, the anchor of [`Dir::open_beneath`].
#[derive(Debug)]
pub struct Dir(File);

impl Dir {
    /// Open the directory at `path` (the path itself is resolved as given:
    /// the anchor may be named through a link, what lies beneath it may not).
    ///
    /// # Errors
    ///
    /// The open's error, or `path` not being a directory.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        if !file.metadata()?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                format!("{} is not a directory", path.display()),
            ));
        }
        Ok(Self(file))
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
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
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

fn openat(dir: &File, name: &[u8], flags: libc::c_int) -> io::Result<File> {
    let name = CString::new(name).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "a NUL in a name"))?;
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
        Dir::open(d.path()).unwrap().open_beneath(Path::new("a/b/f")).unwrap().read_to_string(&mut s).unwrap();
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
            assert!(dir.open_beneath(Path::new(rel)).is_err(), "{rel} went through a link");
        }
    }

    #[test]
    fn only_plain_relative_paths_are_taken() {
        let d = tree();
        let dir = Dir::open(d.path()).unwrap();
        let abs = d.path().join("a/b/f");
        for rel in [abs.as_path(), Path::new("a/../a/b/f"), Path::new("./a/b/f"), Path::new("")] {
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
        let c = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let e = Dir::open(d.path()).unwrap().open_beneath(Path::new("a/fifo")).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
    }
}
