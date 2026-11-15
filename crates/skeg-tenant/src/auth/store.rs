// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Durable user→tenant mapping.
//!
//! `AuthStore` keeps an in-memory `HashMap<String, AuthRecord>` and
//! persists by writing a full snapshot to `auth.kdb.tmp` and renaming
//! atomically over `auth.kdb`. Snapshot-on-write keeps the format
//! trivial and recovery boils down to "open, parse, done". This is
//! deliberate: the user table is small (tens to thousands of entries),
//! so paying for an append-only log + compactor here would be over-design.
//!
//! Format:
//!
//! ```text
//! header: [magic 8B "SKEGAUTH"][version u32 LE][n_records u32 LE]
//! body:   per record: [crc32c 4B][tenant 16B][user_len u32][hash_len u32][user][hash]
//! ```
//!
//! `crc32c` is computed over `tenant || user_len || hash_len || user || hash`.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use thiserror::Error;
use tracing::warn;

use crate::auth::password::{PasswordError, PasswordHash, verify_password};
use crate::id::TenantId;

const MAGIC: &[u8; 8] = b"SKEGAUTH";
const VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic: file is not an auth.kdb")]
    BadMagic,
    #[error("unsupported version: {0}")]
    BadVersion(u32),
    #[error("truncated record at offset {0}")]
    Truncated(usize),
    #[error("crc mismatch at record {0}")]
    BadCrc(usize),
    #[error("user already exists: {0}")]
    DuplicateUser(String),
    #[error(
        "user {0} is bound to tenant id zero, the anonymous owner of every stored key: no tenant has it"
    )]
    ZeroTenant(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthRecord {
    pub tenant: TenantId,
    pub hash: PasswordHash,
}

#[derive(Debug, Clone)]
pub struct AuthStore {
    path: PathBuf,
    by_user: HashMap<String, AuthRecord>,
}

impl AuthStore {
    /// Open or create a store at `path`. Missing file is treated as an
    /// empty store; callers must call `save` to persist.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::Io` on read failure, or one of the format
    /// errors on a corrupt file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Ok(Self::open_identified(path)?.0)
    }

    /// [`AuthStore::open`], and the file the records were read from, still
    /// open: it names the bytes read even if the path is replaced
    /// meanwhile, and while it is held its inode cannot be reused. `None`
    /// when no file existed.
    ///
    /// # Errors
    ///
    /// As [`AuthStore::open`].
    pub fn open_identified(
        path: impl AsRef<Path>,
    ) -> Result<(Self, Option<std::fs::File>), StoreError> {
        use std::io::Read;
        let path = path.as_ref().to_path_buf();
        let mut store = Self {
            path: path.clone(),
            by_user: HashMap::new(),
        };
        let mut file = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((store, None)),
            Err(e) => return Err(e.into()),
        };
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        store.parse_into(&bytes)?;
        Ok((store, Some(file)))
    }

    /// An empty store for `path`, nothing read: for a caller that has seen
    /// no file there itself and must not open the path again.
    #[must_use]
    pub fn empty(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            by_user: HashMap::new(),
        }
    }

    /// The store `file` holds, read through that descriptor - never by
    /// opening `path` again. For a caller that has already opened and
    /// checked the file itself; the decoding is [`open_identified`]'s.
    ///
    /// # Errors
    ///
    /// As [`AuthStore::open`].
    ///
    /// [`open_identified`]: AuthStore::open_identified
    pub fn read_open(path: impl AsRef<Path>, file: &mut std::fs::File) -> Result<Self, StoreError> {
        use std::io::Read;
        let mut store = Self {
            path: path.as_ref().to_path_buf(),
            by_user: HashMap::new(),
        };
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        store.parse_into(&bytes)?;
        Ok(store)
    }

    fn parse_into(&mut self, bytes: &[u8]) -> Result<(), StoreError> {
        if bytes.len() < 16 || &bytes[0..8] != MAGIC {
            return Err(StoreError::BadMagic);
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(StoreError::BadVersion(version));
        }
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut off = 16usize;
        for idx in 0..n {
            // Each record: 4B crc + 16B tenant + 4B user_len + 4B hash_len + user + hash
            if off + 4 + 16 + 4 + 4 > bytes.len() {
                return Err(StoreError::Truncated(off));
            }
            let crc_stored = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            off += 4;
            let body_start = off;

            let mut tid = [0u8; 16];
            tid.copy_from_slice(&bytes[off..off + 16]);
            off += 16;
            let user_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let hash_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + user_len + hash_len > bytes.len() {
                return Err(StoreError::Truncated(off));
            }
            let user = std::str::from_utf8(&bytes[off..off + user_len])
                .map_err(|_| StoreError::Truncated(off))?
                .to_string();
            off += user_len;
            let hash = std::str::from_utf8(&bytes[off..off + hash_len])
                .map_err(|_| StoreError::Truncated(off))?
                .to_string();
            off += hash_len;

            let crc_calc = crc32c::crc32c(&bytes[body_start..off]);
            if crc_calc != crc_stored {
                return Err(StoreError::BadCrc(idx));
            }

            let tenant = TenantId::from_bytes(tid);
            if tenant.is_zero() {
                return Err(StoreError::ZeroTenant(user));
            }
            self.by_user.insert(
                user,
                AuthRecord {
                    tenant,
                    hash: PasswordHash(hash),
                },
            );
        }
        Ok(())
    }

    /// Add or update a user. Returns the prior record if present.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::ZeroTenant` for tenant id zero, the anonymous
    /// owner of every stored key; nothing is stored.
    pub fn upsert(
        &mut self,
        user: impl Into<String>,
        tenant: TenantId,
        hash: PasswordHash,
    ) -> Result<Option<AuthRecord>, StoreError> {
        let user = user.into();
        if tenant.is_zero() {
            return Err(StoreError::ZeroTenant(user));
        }
        Ok(self.by_user.insert(user, AuthRecord { tenant, hash }))
    }

    /// Insert a user, refusing to overwrite an existing one.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::DuplicateUser` if `user` is already present.
    pub fn insert(
        &mut self,
        user: impl Into<String>,
        tenant: TenantId,
        hash: PasswordHash,
    ) -> Result<(), StoreError> {
        let user = user.into();
        if tenant.is_zero() {
            return Err(StoreError::ZeroTenant(user));
        }
        if self.by_user.contains_key(&user) {
            return Err(StoreError::DuplicateUser(user));
        }
        self.by_user.insert(user, AuthRecord { tenant, hash });
        Ok(())
    }

    /// Drop a user.
    pub fn remove(&mut self, user: &str) -> Option<AuthRecord> {
        self.by_user.remove(user)
    }

    /// Drop every user bound to `tenant` (a tenant may own several logins).
    /// Returns how many were removed. Linear in the user count, like
    /// [`has_tenant`](Self::has_tenant); the store is small.
    pub fn remove_tenant(&mut self, tenant: TenantId) -> usize {
        let before = self.by_user.len();
        self.by_user.retain(|_, r| r.tenant != tenant);
        before - self.by_user.len()
    }

    #[must_use]
    pub fn get(&self, user: &str) -> Option<&AuthRecord> {
        self.by_user.get(user)
    }

    /// True if any record is bound to `tenant`. Linear in the user count;
    /// the auth store is small (tens to thousands of entries) so the cost
    /// is irrelevant.
    #[must_use]
    pub fn has_tenant(&self, tenant: TenantId) -> bool {
        self.by_user.values().any(|r| r.tenant == tenant)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.by_user.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_user.is_empty()
    }

    /// Verify a username + password pair, returning the bound tenant.
    /// Constant-time when the user exists; when the user is missing we
    /// still pay the verify cost against a throwaway hash to avoid a
    /// user-enumeration side channel.
    ///
    /// # Errors
    ///
    /// Returns `PasswordError::VerifyFailed` for any mismatch (wrong
    /// password, unknown user, malformed stored hash) so callers cannot
    /// distinguish these cases from each other.
    pub fn verify_login(
        &self,
        user: &str,
        password: &[u8],
        decoy: &PasswordHash,
    ) -> Result<TenantId, PasswordError> {
        if let Some(rec) = self.by_user.get(user) {
            verify_password(password, &rec.hash).map(|()| rec.tenant)
        } else {
            // Pay the cost anyway against a known-good hash, then return
            // a generic failure. Without this the timing of an unknown
            // user is shorter than a wrong password.
            let _ = verify_password(password, decoy);
            Err(PasswordError::VerifyFailed)
        }
    }

    /// Persist a full snapshot atomically. Uses tmp + rename. The
    /// caller is responsible for any `F_FULLFSYNC` it wants on the
    /// containing directory.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::Io` if any filesystem operation fails.
    pub fn save(&self) -> Result<(), StoreError> {
        let bytes = self.encode();
        let tmp = self.path.with_extension("kdb.tmp");
        {
            let mut opts = std::fs::OpenOptions::new();
            opts.create(true).truncate(true).write(true);
            // The store holds password hashes and the user/tenant list. Create
            // the file 0600 so other local users cannot read it; the atomic
            // rename below carries these perms onto `auth.kdb`. Without this the
            // file inherits the process umask (often world-readable).
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    /// The snapshot [`save`](Self::save) writes: for a caller that commits
    /// the file itself and applies the store only once it is published.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.by_user.len() * 64);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        let n = u32::try_from(self.by_user.len()).unwrap_or_else(|_| {
            warn!(
                n = self.by_user.len(),
                "auth store size truncated for serialization"
            );
            u32::MAX
        });
        out.extend_from_slice(&n.to_le_bytes());

        for (user, rec) in &self.by_user {
            let user_bytes = user.as_bytes();
            let hash_bytes = rec.hash.0.as_bytes();
            // Skip records whose lengths overflow u32 to keep the file
            // internally consistent. Application policy keeps them well
            // under 4 GiB so this should never fire.
            let Ok(user_len) = u32::try_from(user_bytes.len()) else {
                warn!(
                    user,
                    len = user_bytes.len(),
                    "username > u32::MAX, skipping"
                );
                continue;
            };
            let Ok(hash_len) = u32::try_from(hash_bytes.len()) else {
                warn!(user, len = hash_bytes.len(), "hash > u32::MAX, skipping");
                continue;
            };
            let mut body = Vec::with_capacity(16 + 8 + user_bytes.len() + hash_bytes.len());
            body.extend_from_slice(rec.tenant.as_bytes());
            body.extend_from_slice(&user_len.to_le_bytes());
            body.extend_from_slice(&hash_len.to_le_bytes());
            body.extend_from_slice(user_bytes);
            body.extend_from_slice(hash_bytes);
            let crc = crc32c::crc32c(&body);
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::password::{hash_password_with, test_cost};
    use tempfile::tempdir;

    fn mk_hash(p: &[u8]) -> PasswordHash {
        hash_password_with(p, test_cost()).unwrap()
    }

    #[test]
    fn open_missing_file_yields_empty_store() {
        let d = tempdir().unwrap();
        let s = AuthStore::open(d.path().join("auth.kdb")).unwrap();
        assert!(s.is_empty());
    }

    /// The file of one user whose tenant id is zero: the API writes none, so
    /// the bytes are patched - the id, then the record's crc.
    pub(crate) fn file_with_a_zero_tenant(path: &std::path::Path) {
        let mut s = AuthStore::open(path).unwrap();
        s.upsert("z", TenantId::from_name("x"), mk_hash(b"pw"))
            .unwrap();
        s.save().unwrap();
        let mut bytes = std::fs::read(path).unwrap();
        bytes[20..36].fill(0);
        let crc = crc32c::crc32c(&bytes[20..]);
        bytes[16..20].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    /// No tenant id is zero: zero is the anonymous owner of every stored key
    /// (`skeg_core::keyspace`). Neither insert nor upsert takes it, and a file
    /// naming it is refused when read.
    #[test]
    fn a_zero_tenant_id_is_refused_on_insert_upsert_and_when_the_file_is_read() {
        let d = tempdir().unwrap();
        let path = d.path().join("auth.kdb");
        let mut s = AuthStore::open(&path).unwrap();
        assert!(
            matches!(s.insert("z", TenantId::ZERO, mk_hash(b"pw")), Err(StoreError::ZeroTenant(u)) if u == "z")
        );
        assert!(
            matches!(s.upsert("z", TenantId::ZERO, mk_hash(b"pw")), Err(StoreError::ZeroTenant(u)) if u == "z")
        );
        assert!(s.get("z").is_none(), "a refused upsert stored the user");
        file_with_a_zero_tenant(&path);
        assert!(matches!(AuthStore::open(&path), Err(StoreError::ZeroTenant(u)) if u == "z"));
    }

    #[test]
    fn upsert_save_reopen_roundtrip() {
        let d = tempdir().unwrap();
        let path = d.path().join("auth.kdb");
        let alice = TenantId::from_name("alice");
        {
            let mut s = AuthStore::open(&path).unwrap();
            s.upsert("alice", alice, mk_hash(b"hunter2")).unwrap();
            s.save().unwrap();
        }
        let s2 = AuthStore::open(&path).unwrap();
        let rec = s2.get("alice").unwrap();
        assert_eq!(rec.tenant, alice);
    }

    #[cfg(unix)]
    #[test]
    fn saved_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempdir().unwrap();
        let path = d.path().join("auth.kdb");
        let mut s = AuthStore::open(&path).unwrap();
        s.upsert("alice", TenantId::from_name("alice"), mk_hash(b"hunter2"))
            .unwrap();
        s.save().unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "auth.kdb holds password hashes; must be 0600, got {mode:o}"
        );
    }

    #[test]
    fn insert_rejects_duplicate() {
        let mut s = AuthStore::open("/tmp/skeg_auth_test_dup.kdb").unwrap_or_else(|_| {
            // path may have content from a previous run; tolerate
            AuthStore {
                path: "/tmp/skeg_auth_test_dup.kdb".into(),
                by_user: HashMap::new(),
            }
        });
        let alice = TenantId::from_name("alice");
        s.insert("alice", alice, mk_hash(b"x")).unwrap();
        let e = s.insert("alice", alice, mk_hash(b"x")).unwrap_err();
        matches!(e, StoreError::DuplicateUser(_));
    }

    #[test]
    fn verify_login_succeeds_with_right_password() {
        let alice = TenantId::from_name("alice");
        let mut s = AuthStore {
            path: PathBuf::from("/tmp/skeg_auth_unused.kdb"),
            by_user: HashMap::new(),
        };
        s.upsert("alice", alice, mk_hash(b"hunter2")).unwrap();
        let decoy = mk_hash(b"decoy-not-used");
        let t = s.verify_login("alice", b"hunter2", &decoy).unwrap();
        assert_eq!(t, alice);
    }

    #[test]
    fn verify_login_rejects_wrong_password() {
        let alice = TenantId::from_name("alice");
        let mut s = AuthStore {
            path: PathBuf::from("/tmp/skeg_auth_unused.kdb"),
            by_user: HashMap::new(),
        };
        s.upsert("alice", alice, mk_hash(b"hunter2")).unwrap();
        let decoy = mk_hash(b"decoy-not-used");
        let e = s.verify_login("alice", b"wrong", &decoy).unwrap_err();
        assert!(matches!(e, PasswordError::VerifyFailed));
    }

    #[test]
    fn verify_login_rejects_unknown_user() {
        let s = AuthStore {
            path: PathBuf::from("/tmp/skeg_auth_unused.kdb"),
            by_user: HashMap::new(),
        };
        let decoy = mk_hash(b"decoy-not-used");
        let e = s.verify_login("ghost", b"any", &decoy).unwrap_err();
        assert!(matches!(e, PasswordError::VerifyFailed));
    }

    #[test]
    fn corrupted_crc_rejected_on_open() {
        let d = tempdir().unwrap();
        let path = d.path().join("auth.kdb");
        {
            let mut s = AuthStore::open(&path).unwrap();
            s.upsert("alice", TenantId::from_name("alice"), mk_hash(b"x"))
                .unwrap();
            s.save().unwrap();
        }
        // Flip a byte inside the record body (after header) to corrupt CRC.
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(&path, &bytes).unwrap();
        let e = AuthStore::open(&path).unwrap_err();
        match e {
            StoreError::BadCrc(_) | StoreError::Truncated(_) => {}
            other => panic!("expected BadCrc or Truncated, got {other:?}"),
        }
    }

    #[test]
    fn bad_magic_rejected() {
        let d = tempdir().unwrap();
        let path = d.path().join("auth.kdb");
        std::fs::write(&path, b"NOTSKEGA\x01\x00\x00\x00\x00\x00\x00\x00").unwrap();
        let e = AuthStore::open(&path).unwrap_err();
        assert!(matches!(e, StoreError::BadMagic));
    }
}
