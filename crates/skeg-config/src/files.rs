// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Who may have written a configuration file, judged on the descriptor that
//! is read, never on a path looked at before or after.
//!
//! The user file may be reached through a link, resolved once by the open;
//! the auto file is opened beneath its directory without following one.
//! Either way the opened descriptor is the one checked and the one read.
//!
//! Permissions are the POSIX bits alone: a file carrying an extended ACL,
//! which can grant writing whatever the bits say, is refused, and an ACL
//! that cannot be read is an error, never taken for none. Nothing here
//! changes a file's mode or ACL.

use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

use crate::document::MAX_BYTES;

/// A file's permissions and owner, as `fstat` reports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Owner {
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
}

impl Owner {
    #[must_use]
    pub fn of(meta: &std::fs::Metadata) -> Self {
        Self {
            mode: meta.mode(),
            uid: meta.uid(),
            gid: meta.gid(),
        }
    }
}

/// The process the file is read for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Process {
    pub euid: u32,
    pub egid: u32,
    pub groups: Vec<u32>,
}

impl Process {
    /// This process.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn current() -> Self {
        // SAFETY: geteuid and getegid take no arguments, cannot fail and
        // touch no memory. getgroups writes at most `n` ids into a buffer
        // of `n`, and reports how many it wrote.
        let (euid, egid) = unsafe { (libc::geteuid(), libc::getegid()) };
        let n = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
        let mut groups = vec![0; usize::try_from(n).unwrap_or(0)];
        let got = unsafe { libc::getgroups(n.max(0), groups.as_mut_ptr()) };
        groups.truncate(usize::try_from(got).unwrap_or(0));
        Self { euid, egid, groups }
    }

    fn in_group(&self, gid: u32) -> bool {
        gid == self.egid || self.groups.contains(&gid)
    }
}

/// The user file's policy: not writable by everyone; group-writable only by
/// a group of the process; under root, owned by root.
pub fn user_file_policy(f: Owner, p: &Process) -> Result<(), String> {
    if f.mode & 0o002 != 0 {
        return Err(format!(
            "mode {:o}: writable by every user",
            f.mode & 0o7777
        ));
    }
    if f.mode & 0o020 != 0 && !p.in_group(f.gid) {
        return Err(format!(
            "mode {:o}: writable by group {}, not one of this process's",
            f.mode & 0o7777,
            f.gid
        ));
    }
    if p.euid == 0 && f.uid != 0 {
        return Err(format!(
            "running as root, and the file belongs to uid {}",
            f.uid
        ));
    }
    Ok(())
}

/// The auto file's policy: mode exactly 0600, no special bits, owned by the
/// process user.
pub fn auto_file_policy(f: Owner, p: &Process) -> Result<(), String> {
    if f.mode & 0o7777 != 0o600 {
        return Err(format!("mode {:o}: must be exactly 0600", f.mode & 0o7777));
    }
    if f.uid != p.euid {
        return Err(format!(
            "owned by uid {}, not the process user {}",
            f.uid, p.euid
        ));
    }
    Ok(())
}

/// Whether the opened file carries an extended ACL.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn extended_acl(fd: std::os::fd::RawFd) -> std::io::Result<bool> {
    unsafe extern "C" {
        fn acl_get_fd_np(fd: libc::c_int, ty: libc::c_int) -> *mut libc::c_void;
        fn acl_free(obj: *mut libc::c_void) -> libc::c_int;
    }
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    // SAFETY: acl_get_fd_np reads the descriptor's ACL into memory it
    // allocates, or returns null and sets errno; a non-null result is freed
    // once with acl_free.
    let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
    if acl.is_null() {
        let e = std::io::Error::last_os_error();
        return if e.raw_os_error() == Some(libc::ENOENT) {
            Ok(false)
        } else {
            Err(e)
        };
    }
    unsafe { acl_free(acl) };
    Ok(true)
}

/// Whether the opened file carries an access ACL beyond its mode.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
pub fn extended_acl(fd: std::os::fd::RawFd) -> std::io::Result<bool> {
    // SAFETY: a size query: a null buffer of length 0, nothing is written.
    let n = unsafe {
        libc::fgetxattr(
            fd,
            c"system.posix_acl_access".as_ptr(),
            std::ptr::null_mut(),
            0,
        )
    };
    xattr_acl(n, std::io::Error::last_os_error())
}

/// What `fgetxattr(system.posix_acl_access)` returning `n` (and, when
/// negative, `error`) says about the ACL. Only ENODATA is an ACL known to be
/// absent: ENOTSUP says the attribute could not be inspected, and like any
/// other error it is not taken for none.
pub fn xattr_acl(n: isize, error: std::io::Error) -> std::io::Result<bool> {
    if n >= 0 {
        return Ok(true);
    }
    match error.raw_os_error() {
        Some(libc::ENODATA) => Ok(false),
        _ => Err(error),
    }
}

/// Elsewhere an ACL cannot be inspected, so none is assumed absent.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn extended_acl(_fd: std::os::fd::RawFd) -> std::io::Result<bool> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "ACL inspection is not implemented on this platform",
    ))
}

/// What an ACL inspection allows: only a file known to carry none.
pub fn acl_verdict(acl: std::io::Result<bool>) -> Result<(), String> {
    match acl {
        Ok(false) => Ok(()),
        Ok(true) => Err(
            "it carries an extended ACL, which may grant writing beyond its mode: refused".into(),
        ),
        Err(e) => Err(format!("cannot read its ACL: {e}")),
    }
}

/// The bytes of an opened file within the loader's limit, once it is a
/// regular file with no extended ACL that `policy` allows.
pub fn read_checked(
    file: File,
    policy: impl FnOnce(Owner, &Process) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    use std::os::fd::AsRawFd;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot inspect file: {e}"))?;
    if !meta.is_file() {
        return Err("configuration must be a regular file".into());
    }
    acl_verdict(extended_acl(file.as_raw_fd()))?;
    policy(Owner::of(&meta), &Process::current())?;
    let mut bytes = Vec::new();
    file.take((MAX_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > MAX_BYTES {
        return Err(format!("file exceeds {MAX_BYTES} bytes"));
    }
    Ok(bytes)
}

/// The user file at `path`: opened once, without blocking on a FIFO, then
/// checked and read through that descriptor.
pub fn read_user_file(path: &Path) -> Result<Vec<u8>, String> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)
        .map_err(|e| format!("cannot open file: {e}"))?;
    read_checked(file, user_file_policy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn me() -> Process {
        Process {
            euid: 501,
            egid: 20,
            groups: vec![20, 12, 61],
        }
    }

    fn file(mode: u32, uid: u32, gid: u32) -> Owner {
        Owner {
            mode: 0o100000 | mode,
            uid,
            gid,
        }
    }

    #[test]
    fn the_user_file_is_refused_writable_by_others() {
        let p = me();
        assert!(user_file_policy(file(0o644, 501, 20), &p).is_ok());
        assert!(
            user_file_policy(file(0o444, 0, 0), &p).is_ok(),
            "a read-only mount, root's"
        );
        assert!(
            user_file_policy(file(0o666, 501, 20), &p)
                .unwrap_err()
                .contains("every user")
        );
        assert!(user_file_policy(file(0o602, 501, 20), &p).is_err());
        assert!(
            user_file_policy(file(0o664, 501, 12), &p).is_ok(),
            "a group of the process"
        );
        assert!(
            user_file_policy(file(0o664, 501, 99), &p)
                .unwrap_err()
                .contains("group 99")
        );
        let root = Process {
            euid: 0,
            egid: 0,
            groups: vec![0],
        };
        assert!(user_file_policy(file(0o644, 0, 0), &root).is_ok());
        assert!(
            user_file_policy(file(0o644, 501, 20), &root)
                .unwrap_err()
                .contains("uid 501")
        );
    }

    #[test]
    fn the_auto_file_is_exactly_0600_and_the_process_users() {
        let p = me();
        assert!(auto_file_policy(file(0o600, 501, 20), &p).is_ok());
        for mode in [0o400, 0o700, 0o640, 0o604, 0o644, 0o4600, 0o2600, 0o1600] {
            assert!(
                auto_file_policy(file(mode, 501, 20), &p)
                    .unwrap_err()
                    .contains("exactly 0600"),
                "{mode:o}"
            );
        }
        assert!(
            auto_file_policy(file(0o600, 502, 20), &p)
                .unwrap_err()
                .contains("uid 502")
        );
        assert!(
            auto_file_policy(file(0o600, 0, 0), &p).is_err(),
            "root's file under another user"
        );
    }

    /// The Linux syscall's answer, mapped as the loader maps it.
    #[test]
    fn only_enodata_is_an_acl_known_absent() {
        let err = std::io::Error::from_raw_os_error;
        assert!(xattr_acl(28, err(0)).unwrap());
        assert!(!xattr_acl(-1, err(libc::ENODATA)).unwrap());
        for errno in [libc::ENOTSUP, libc::EIO, libc::EBADF, libc::EACCES] {
            assert!(
                xattr_acl(-1, err(errno)).is_err(),
                "errno {errno} taken for no ACL"
            );
            assert!(acl_verdict(xattr_acl(-1, err(errno))).is_err());
        }
    }

    #[test]
    fn only_a_file_known_to_carry_no_acl_is_taken() {
        assert!(acl_verdict(Ok(false)).is_ok());
        assert!(acl_verdict(Ok(true)).unwrap_err().contains("extended ACL"));
        let e = acl_verdict(Err(std::io::Error::from_raw_os_error(libc::EIO))).unwrap_err();
        assert!(e.contains("cannot read its ACL"), "{e}");
    }

    #[test]
    fn the_process_is_read_from_the_os() {
        use std::os::unix::fs::MetadataExt;
        let d = tempfile_dir();
        let f = d.join("probe");
        std::fs::write(&f, b"x").unwrap();
        let meta = std::fs::metadata(&f).unwrap();
        let p = Process::current();
        assert_eq!(p.euid, meta.uid(), "a file this process made is its own");
        assert!(p.in_group(meta.gid()));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// The same file, the same owner and bits: no ACL is read as none, a
    /// write grant to everyone as one, and a descriptor whose ACL cannot be
    /// read as an error.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_extended_acl_is_seen_on_the_descriptor() {
        use std::os::fd::AsRawFd;
        let d = tempfile_dir();
        let f = d.join("acl");
        std::fs::write(&f, b"x").unwrap();
        assert!(!extended_acl(File::open(&f).unwrap().as_raw_fd()).unwrap());
        let granted = std::process::Command::new("chmod")
            .args(["+a", "everyone allow write"])
            .arg(&f)
            .status()
            .unwrap();
        assert!(granted.success());
        assert!(extended_acl(File::open(&f).unwrap().as_raw_fd()).unwrap());
        assert!(
            read_checked(File::open(&f).unwrap(), |_, _| Ok(()))
                .unwrap_err()
                .contains("extended ACL")
        );
        assert!(extended_acl(-1).is_err(), "a failed read taken for no ACL");
        std::fs::remove_dir_all(d).unwrap();
    }

    fn tempfile_dir() -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("skeg-config-files-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}
