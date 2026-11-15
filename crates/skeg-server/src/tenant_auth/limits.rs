// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Persisted per-tenant quota limits: a small text sidecar next to `auth.kdb`.
//!
//! One line per tenant: `<tenant-id-u128> <max_vectors|*> <max_disk_bytes|*>`.
//! `*` means unlimited. Kept separate from `auth.kdb` so the security-critical
//! auth format is untouched. Text so an operator can read/edit it.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use super::commit::Commit;

/// One tenant's limits: `(max_vectors, max_disk_bytes)`, `None` = unlimited.
pub type Limits = (Option<u64>, Option<u64>);

/// On-disk map of tenant id to limits. Writes go through
/// [`super::commit::replace`].
#[derive(Debug, Default)]
pub struct LimitsStore {
    path: PathBuf,
    by_tenant: HashMap<[u8; 16], Limits>,
}

impl LimitsStore {
    /// Open the store at `path`, with the file the limits were read from,
    /// still open (see `AuthStore::open_identified`); `None` when no file
    /// existed. Only a missing file is an
    /// empty store: one that exists and cannot be read is an error, never
    /// "no limits".
    ///
    /// # Errors
    ///
    /// Returns an IO error on read failure or a malformed line.
    #[cfg(test)]
    pub(crate) fn open_identified(
        path: impl AsRef<Path>,
    ) -> io::Result<(Self, Option<std::fs::File>)> {
        use std::io::Read;
        let path = path.as_ref().to_path_buf();
        let mut by_tenant = HashMap::new();
        let (text, identity) = match std::fs::File::open(&path) {
            Ok(mut file) => {
                let mut text = String::new();
                file.read_to_string(&mut text)?;
                (Some(text), Some(file))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => (None, None),
            Err(e) => return Err(e),
        };
        if let Some(text) = text {
            by_tenant = parse_limits(&text)?;
        }
        Ok((Self { path, by_tenant }, identity))
    }

    /// No limits for `path`, nothing read: see `AuthStore::empty`.
    pub(crate) fn empty(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            by_tenant: HashMap::new(),
        }
    }

    /// The limits `file` holds, read through that descriptor - never by
    /// opening `path` again; the decoding is [`open_identified`]'s.
    ///
    /// # Errors
    ///
    /// As [`open_identified`].
    ///
    /// [`open_identified`]: LimitsStore::open_identified
    pub(crate) fn read_open(path: impl AsRef<Path>, file: &mut std::fs::File) -> io::Result<Self> {
        use std::io::Read;
        let mut text = String::new();
        file.read_to_string(&mut text)?;
        Ok(Self {
            path: path.as_ref().to_path_buf(),
            by_tenant: parse_limits(&text)?,
        })
    }

    /// Every row, by tenant: what a test compares with the rows it expects.
    #[cfg(test)]
    pub(crate) fn rows(&self) -> std::collections::BTreeMap<[u8; 16], Limits> {
        self.by_tenant.iter().map(|(t, l)| (*t, *l)).collect()
    }

    /// Limits for `tenant` (both `None` if untracked).
    #[must_use]
    pub fn get(&self, tenant: [u8; 16]) -> Limits {
        self.by_tenant.get(&tenant).copied().unwrap_or((None, None))
    }

    /// Set `tenant`'s limits and persist them. Applied once the file is
    /// renamed into place, durable or not; on an error nothing changed.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be written.
    pub(crate) fn set(&mut self, tenant: [u8; 16], limits: Limits) -> io::Result<Commit> {
        let mut next = self.by_tenant.clone();
        next.insert(tenant, limits);
        self.commit(next)
    }

    /// Drop `tenant`'s limits and persist. Still persists if the tenant had
    /// no entry. Applied as [`set`](Self::set) is.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be written.
    pub(crate) fn remove(&mut self, tenant: [u8; 16]) -> io::Result<Commit> {
        let mut next = self.by_tenant.clone();
        next.remove(&tenant);
        self.commit(next)
    }

    /// Write `next` out, then make it the table in force. The rename is the
    /// commit: nothing changes in memory before it.
    fn commit(&mut self, next: HashMap<[u8; 16], Limits>) -> io::Result<Commit> {
        let body: String = next
            .iter()
            .map(|(t, (mv, md))| format!("{} {} {}\n", u128::from_le_bytes(*t), opt(*mv), opt(*md)))
            .collect();
        let committed = super::commit::replace(&self.path, body.as_bytes())?;
        self.by_tenant = next;
        Ok(committed)
    }
}

fn parse_limits(text: &str) -> io::Result<HashMap<[u8; 16], Limits>> {
    let mut by_tenant = HashMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut f = line.split_whitespace();
        let (Some(t), Some(mv), Some(md), None) = (f.next(), f.next(), f.next(), f.next()) else {
            return Err(bad("malformed quota line"));
        };
        let tid = t
            .parse::<u128>()
            .map_err(|_| bad("bad tenant id"))?
            .to_le_bytes();
        by_tenant.insert(tid, (parse_opt(mv)?, parse_opt(md)?));
    }
    Ok(by_tenant)
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

fn opt(v: Option<u64>) -> String {
    v.map_or_else(|| "*".to_string(), |x| x.to_string())
}

fn parse_opt(s: &str) -> io::Result<Option<u64>> {
    if s == "*" {
        return Ok(None);
    }
    s.parse::<u64>().map(Some).map_err(|_| bad("bad limit"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Only a missing file is an empty store. One that exists and cannot be
    /// read is not "no quotas": that would lift every limit without a word.
    #[test]
    fn an_unreadable_quota_file_is_an_error_not_an_empty_store() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new().unwrap();
        let p = dir.path().join("auth.kdb.quotas");
        std::fs::write(&p, "1 10 *\n").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
        let opened = LimitsStore::open_identified(&p);
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(
            opened.is_err(),
            "an unreadable quota file opened as an empty store"
        );
        assert!(
            LimitsStore::open_identified(dir.path().join("missing")).is_ok(),
            "a missing file is empty"
        );
    }

    /// Malformed content is an error too, never degraded to fewer limits.
    #[test]
    fn a_malformed_quota_file_is_an_error_not_an_empty_store() {
        let dir = TempDir::new().unwrap();
        let p = dir.path().join("auth.kdb.quotas");
        for bad in [
            "1 10\n",
            "x 10 *\n",
            "1 ten *\n",
            "1 10 * extra\n",
            "1 10 *\n2 -3 *\n",
        ] {
            std::fs::write(&p, bad).unwrap();
            assert!(LimitsStore::open_identified(&p).is_err(), "{bad:?} opened");
        }
    }

    #[test]
    fn set_get_roundtrip() {
        let dir = TempDir::new().unwrap();
        let p = dir.path().join("auth.kdb.quotas");
        let mut s = LimitsStore::open_identified(&p).unwrap().0;
        assert_eq!(s.get([1u8; 16]), (None, None));
        s.set([1u8; 16], (Some(100), None)).unwrap();
        s.set([2u8; 16], (None, Some(4096))).unwrap();
        assert_eq!(s.get([1u8; 16]), (Some(100), None));
        assert_eq!(s.get([2u8; 16]), (None, Some(4096)));
    }

    #[test]
    fn persists_across_reopen() {
        let dir = TempDir::new().unwrap();
        let p = dir.path().join("auth.kdb.quotas");
        {
            let mut s = LimitsStore::open_identified(&p).unwrap().0;
            s.set([7u8; 16], (Some(5), Some(9))).unwrap();
        }
        let s = LimitsStore::open_identified(&p).unwrap().0;
        assert_eq!(s.get([7u8; 16]), (Some(5), Some(9)));
        assert_eq!(s.get([8u8; 16]), (None, None));
    }

    #[test]
    fn missing_file_is_empty() {
        let dir = TempDir::new().unwrap();
        let s = LimitsStore::open_identified(dir.path().join("nope.quotas"))
            .unwrap()
            .0;
        assert_eq!(s.get([1u8; 16]), (None, None));
    }

    /// A change that could not be saved is not applied: the limits in force
    /// stay the ones on disk, which a restart would load anyway.
    #[test]
    fn a_change_that_cannot_be_saved_is_not_applied() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new().unwrap();
        let p = dir.path().join("auth.kdb.quotas");
        let t = 7u128.to_le_bytes();
        let mut store = LimitsStore::open_identified(&p).unwrap().0;
        store.set(t, (Some(10), Some(100))).unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
        let set = store.set(t, (None, None));
        let removed = store.remove(t);
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(set.is_err() && removed.is_err(), "fixture: the saves fail");
        assert_eq!(
            store.get(t),
            (Some(10), Some(100)),
            "limits lifted in memory by a change not saved"
        );
        assert_eq!(
            LimitsStore::open_identified(&p).unwrap().0.get(t),
            (Some(10), Some(100))
        );
    }
}
