// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The authenticated multi-tenant profile of the RESP3 server.
//!
//! Implements [`crate::TenantBackend`] on top of the
//! `skeg-tenant` primitives (auth store, tenant ids, argon2 password
//! hashing), plus a persisted per-tenant quota store an admin writes via
//! `SKEG.QUOTA.SET`.
//!
//! It lives here, behind the `tenant-auth` feature, rather than in a separate
//! crate with its own binary: one executable per protocol is the product
//! decision, so an operator cannot start the wrong one. `skeg-server-tenant`
//! remains as a compatibility shim that re-exports this module.

mod commit;
#[cfg(test)]
mod commit_tests;
pub(crate) mod limits;

use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use crate::tenant::{Admission, AdmitGuard, AdmitRejected};
use crate::{AnonymousPolicy, QuotaAdminError, TenantBackend, TenantId, TenantLimits};
use parking_lot::{Mutex, RwLock};
use skeg_tenant::auth::{Argon2Params, PasswordHash, hash_password_with};
use skeg_tenant::{AuthStore, TenantId as TenantTenantId};

use self::commit::Commit;
use self::limits::LimitsStore;

/// `TenantBackend` implementation backed by an on-disk `auth.kdb` (identity)
/// and a sidecar quota store (per-tenant limits).
pub struct AuthStoreBackend {
    auth: Arc<RwLock<AuthStore>>,
    limits: RwLock<LimitsStore>,
    decoy: PasswordHash,
    strict: bool,
    /// Tenant allowed to run admin commands, if any (`--admin-tenant`).
    admin: Option<TenantTenantId>,
    /// The files read, held open for as long as the backend lives: `auth.kdb`
    /// and its `.quotas` beside it.
    auth_file: Option<std::fs::File>,
    quotas_file: Option<std::fs::File>,
    /// Opened for a serve-mode server: nothing of the credentials or the
    /// quotas is changed, in memory or on disk.
    read_only: bool,
    gate: Arc<Mutex<Gate>>,
    /// The lease on `<auth>.lock`, exclusive or shared, held while the
    /// backend lives.
    _lease: Box<dyn Send + Sync>,
}

/// The lease on the credentials: a lock on `<auth>.lock` beside the auth
/// file, the one authority every user of these credentials takes. A writer
/// (a writable server, a skeg-cli auth command) takes it exclusive; a
/// read-only server, which still authenticates with what it read, takes it
/// shared - so no writer changes the credentials under a running server, and
/// several read-only servers can share them. Refused, not waited for. A writer
/// makes the marker owner-only if it is absent; a reader does not make it and
/// refuses without it. An existing marker is used as it is, its mode
/// unchecked. Never reached through a link. Cooperative: a writer that ignores
/// it is not stopped.
fn credentials_lease(auth: &Path, read_only: bool) -> std::io::Result<Box<dyn Send + Sync>> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut name = auth
        .file_name()
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the auth path has no file name",
            )
        })?
        .to_owned();
    name.push(".lock");
    let path = auth.with_file_name(name);
    if !read_only {
        // O_EXCL: made here owner-only, or already there; a link is not followed.
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => return Err(e),
            _ => {}
        }
    }
    let file = skeg_platform::open_regular_nofollow(&path).map_err(|e| {
        let why = if e.kind() == std::io::ErrorKind::NotFound {
            "no lease marker, and a read-only server does not make one: start a writer once (a writable server or a skeg-cli auth command)".to_owned()
        } else {
            e.to_string()
        };
        std::io::Error::new(e.kind(), format!("{}: {why}", path.display()))
    })?;
    let held = |e: std::io::Error| {
        std::io::Error::new(
            e.kind(),
            format!(
                "{} is held by another user of these credentials (a server or a skeg-cli auth command): {e}",
                path.display()
            ),
        )
    };
    Ok(if read_only {
        Box::new(skeg_platform::DirLock::lock_shared_existing(file).map_err(held)?)
    } else {
        Box::new(skeg_platform::ExclusiveDirLock::lock_existing(file).map_err(held)?)
    })
}

/// `path` opened by its own name: a regular file reached through no link and
/// with no other name, so the lease beside it is the only one that guards it;
/// `None` when there is none.
fn open_own(path: &Path) -> std::io::Result<Option<std::fs::File>> {
    use std::os::unix::fs::MetadataExt;
    match skeg_platform::open_regular_nofollow(path) {
        Ok(file) => {
            let names = file.metadata()?.nlink();
            if names > 1 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "{}: the credentials have {names} names; they are kept under one",
                        path.display()
                    ),
                ));
            }
            Ok(Some(file))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(std::io::Error::new(
            e.kind(),
            format!(
                "{}: credentials are a regular file opened by its own name, not through a link: {e}",
                path.display()
            ),
        )),
    }
}

/// Admission's view of the tenants: those removed while this backend lives,
/// refused from the rename of their removal on, and the commands of each
/// admitted and not yet ended. A tenant created again under a removed name
/// is read at the next start, which begins with nothing revoked.
// One lock taken twice per command; per-tenant counters if it shows in profiles.
#[derive(Default)]
struct Gate {
    revoked: std::collections::HashSet<TenantId>,
    running: std::collections::HashMap<TenantId, u64>,
}

/// One admitted command of `tenant`, counted until it is dropped.
struct Running {
    gate: Arc<Mutex<Gate>>,
    tenant: TenantId,
}

impl Drop for Running {
    fn drop(&mut self) {
        let mut gate = self.gate.lock();
        if let Some(n) = gate.running.get_mut(&self.tenant) {
            *n -= 1;
            if *n == 0 {
                gate.running.remove(&self.tenant);
            }
        }
    }
}

impl AuthStoreBackend {
    /// Open `auth.kdb` at `path` plus its `<path>.quotas` sidecar.
    ///
    /// `strict = true` rejects anonymous `HELLO 3`. `admin_tenant` names the
    /// tenant permitted to run `SKEG.QUOTA.SET/GET`; `None` means no admin.
    ///
    /// # Errors
    ///
    /// Returns the underlying store / hashing error.
    pub fn open(
        path: impl AsRef<Path>,
        strict: bool,
        admin_tenant: Option<&str>,
    ) -> Result<Arc<Self>, Box<dyn Error>> {
        Self::open_as(path.as_ref(), strict, admin_tenant, false)
    }

    /// [`open`](Self::open) for a serve-mode server: logins and quotas are
    /// read, and every mutation is refused before it touches memory or disk.
    /// The auth file must exist (an absent one is an error, decided on what
    /// was read, nothing created); an absent quota sidecar is no limits.
    ///
    /// # Errors
    ///
    /// No auth file, or the underlying store / hashing error.
    pub fn open_read_only(
        path: impl AsRef<Path>,
        strict: bool,
        admin_tenant: Option<&str>,
    ) -> Result<Arc<Self>, Box<dyn Error>> {
        Self::open_as(path.as_ref(), strict, admin_tenant, true)
    }

    fn open_as(
        path: &Path,
        strict: bool,
        admin_tenant: Option<&str>,
        read_only: bool,
    ) -> Result<Arc<Self>, Box<dyn Error>> {
        // Taken before anything is read: what this backend holds is what no
        // writer changes after.
        let lease = credentials_lease(path, read_only)?;
        // An absence seen is not looked at again by path: that second look
        // could follow a link put there meanwhile.
        let (store, auth_file) = match open_own(path)? {
            Some(mut file) => (AuthStore::read_open(path, &mut file)?, Some(file)),
            None if read_only => {
                return Err(format!(
                    "{}: no auth file, and a read-only server creates none",
                    path.display()
                )
                .into());
            }
            None => (AuthStore::empty(path), None),
        };
        let quotas_path: std::path::PathBuf = format!("{}.quotas", path.to_string_lossy()).into();
        let (limits, quotas_file) = match open_own(&quotas_path)? {
            Some(mut file) => (LimitsStore::read_open(&quotas_path, &mut file)?, Some(file)),
            None => (LimitsStore::empty(&quotas_path), None),
        };
        // Precomputed decoy hash used when verifying an unknown user, so the
        // timing of "wrong password" and "unknown user" is the same.
        let decoy = hash_password_with(b"skeg-decoy", Argon2Params::default())?;
        Ok(Arc::new(Self {
            auth: Arc::new(RwLock::new(store)),
            limits: RwLock::new(limits),
            decoy,
            strict,
            admin: admin_tenant.map(TenantTenantId::from_name),
            auth_file,
            quotas_file,
            read_only,
            gate: Arc::default(),
            _lease: lease,
        }))
    }
}

fn not_saved(e: impl std::fmt::Display) -> QuotaAdminError {
    QuotaAdminError::NotSaved(e.to_string())
}

fn durable(committed: Commit) -> Result<(), QuotaAdminError> {
    match committed {
        Commit::Durable => Ok(()),
        Commit::NotDurable(e) => Err(QuotaAdminError::NotDurable(e.to_string())),
    }
}

fn tid_to_engine(t: TenantTenantId) -> TenantId {
    TenantId::from_bytes(*t.as_bytes())
}

fn tid_from_engine(t: TenantId) -> TenantTenantId {
    TenantTenantId::from_bytes(*t.as_bytes())
}

impl TenantBackend for AuthStoreBackend {
    fn loaded_files(&self) -> Option<crate::conversion_marker::LoadedFiles<'_>> {
        Some(crate::conversion_marker::LoadedFiles {
            auth: self.auth_file.as_ref(),
            quotas: self.quotas_file.as_ref(),
        })
    }

    fn login_memory_bytes(&self, user: &str) -> u64 {
        let auth = self.auth.read();
        let hash = auth.get(user).map_or(&self.decoy, |record| &record.hash);
        // PHC stores Argon2's memory cost in KiB. Malformed/overflowing costs
        // fail closed before hashing; verification still validates the full PHC.
        hash.0
            .split('$')
            .nth(3)
            .and_then(|params| params.split(',').find_map(|p| p.strip_prefix("m=")))
            .and_then(|m| m.parse::<u64>().ok())
            .and_then(|m| m.checked_mul(1024))
            .and_then(|bytes| bytes.checked_add(8 * 1024 * 1024))
            .unwrap_or(u64::MAX)
    }

    fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
        self.auth
            .read()
            .verify_login(user, password, &self.decoy)
            .ok()
            .map(tid_to_engine)
    }

    fn has_tenant(&self, id: TenantId) -> bool {
        self.auth.read().has_tenant(tid_from_engine(id))
    }

    fn anonymous_policy(&self) -> AnonymousPolicy {
        if self.strict {
            AnonymousPolicy::Strict
        } else {
            AnonymousPolicy::Lenient
        }
    }

    fn limits(&self, id: TenantId) -> TenantLimits {
        let (max_vectors, max_disk_bytes) = self.limits.read().get(*tid_from_engine(id).as_bytes());
        TenantLimits {
            max_vectors,
            max_disk_bytes,
        }
    }

    fn is_admin(&self, id: TenantId) -> bool {
        !id.is_zero() && self.admin == Some(tid_from_engine(id))
    }

    fn resolve_tenant(&self, name: &str) -> Option<TenantId> {
        let t = TenantTenantId::from_name(name);
        self.auth.read().has_tenant(t).then(|| tid_to_engine(t))
    }

    fn admit(&self, admission: Admission) -> Result<AdmitGuard, AdmitRejected> {
        let tenant = admission.tenant;
        if tenant.is_zero() {
            return Ok(AdmitGuard::allow());
        }
        let mut gate = self.gate.lock();
        if gate.revoked.contains(&tenant) {
            return Err(AdmitRejected {
                message: "NOAUTH tenant removed".into(),
            });
        }
        *gate.running.entry(tenant).or_default() += 1;
        Ok(AdmitGuard::holding(Running {
            gate: Arc::clone(&self.gate),
            tenant,
        }))
    }

    fn in_flight(&self, id: TenantId) -> u64 {
        self.gate.lock().running.get(&id).copied().unwrap_or(0)
    }

    fn tenant_id_of(&self, name: &str) -> Option<TenantId> {
        Some(tid_to_engine(TenantTenantId::from_name(name)))
    }

    fn set_limits(&self, id: TenantId, limits: TenantLimits) -> Result<(), QuotaAdminError> {
        if self.read_only {
            return Err(QuotaAdminError::Unsupported);
        }
        let committed = self
            .limits
            .write()
            .set(
                *tid_from_engine(id).as_bytes(),
                (limits.max_vectors, limits.max_disk_bytes),
            )
            .map_err(not_saved)?;
        durable(committed)
    }

    /// The tenant's logins, then its limits row, each file committed in
    /// turn. Logins first: once they are gone the tenant can no longer
    /// authenticate, which holds even if the limits write fails. Run again
    /// on a tenant already absent it rewrites both files, which finishes a
    /// removal left not durable or with its row.
    fn remove_tenant(&self, id: TenantId) -> Result<u64, QuotaAdminError> {
        if self.read_only {
            return Err(QuotaAdminError::Unsupported);
        }
        let engine_tid = tid_from_engine(id);
        let (removed, auth_durable) = {
            let mut auth = self.auth.write();
            let mut next = auth.clone();
            let n = next.remove_tenant(engine_tid);
            // The gate is held from before the rename to the revocation, so
            // an admission is ordered before the rename or refused after it;
            // a rename that fails revokes nothing. Lock order: auth, gate.
            // Every admission waits out this commit's syncs; a per-tenant pending mark if removals become frequent.
            let mut gate = self.gate.lock();
            let committed = commit::replace(next.path(), &next.encode()).map_err(not_saved)?;
            *auth = next;
            gate.revoked.insert(id);
            (n, matches!(committed, Commit::Durable))
        };
        // A quota rename syncs the same directory, which makes the auth
        // rename durable too; one that fails leaves the auth outcome to say.
        let committed = self
            .limits
            .write()
            .remove(*engine_tid.as_bytes())
            .map_err(|e| QuotaAdminError::LimitsLeft {
                why: e.to_string(),
                durable: auth_durable,
            })?;
        durable(committed).map(|()| removed as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Write an `auth.kdb` binding each `(user, tenant_name)`.
    fn write_auth(dir: &Path, users: &[(&str, &str)]) -> std::path::PathBuf {
        let path = dir.join("auth.kdb");
        let mut store = AuthStore::open(&path).unwrap();
        let hash = hash_password_with(b"pw", Argon2Params::default()).unwrap();
        for (user, tenant) in users {
            store
                .upsert(*user, TenantTenantId::from_name(tenant), hash.clone())
                .unwrap();
        }
        store.save().unwrap();
        path
    }

    /// An auth file binding a user to tenant id zero - the anonymous owner of
    /// every stored key - is refused: the server does not start with it.
    #[test]
    fn an_auth_file_with_a_zero_tenant_id_is_refused() {
        let dir = TempDir::new().unwrap();
        // The API writes no zero id: one user's id bytes patched, then the
        // record's crc (4 bytes at 16, over the record after it).
        let path = write_auth(dir.path(), &[("z", "x")]);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[20..36].fill(0);
        let crc = crc32c::crc32c(&bytes[20..]);
        bytes[16..20].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        let Err(e) = AuthStoreBackend::open(&path, false, None) else {
            panic!("a backend bound tenant zero");
        };
        assert!(e.to_string().contains("tenant id zero"), "{e}");
    }

    #[test]
    fn admin_sets_and_persists_tenant_limits() {
        let dir = TempDir::new().unwrap();
        let path = write_auth(dir.path(), &[("admin", "admin"), ("u", "acme")]);
        let be = AuthStoreBackend::open(&path, false, Some("admin")).unwrap();

        let admin_id = tid_to_engine(TenantTenantId::from_name("admin"));
        let acme_id = tid_to_engine(TenantTenantId::from_name("acme"));

        // admin gating
        assert!(be.is_admin(admin_id));
        assert!(!be.is_admin(acme_id));
        assert!(!be.is_admin(TenantId::ZERO));

        // name resolution
        assert_eq!(be.resolve_tenant("acme"), Some(acme_id));
        assert_eq!(be.resolve_tenant("nobody"), None);

        // default unlimited, then a set the engine can read back
        assert_eq!(be.limits(acme_id), TenantLimits::default());
        be.set_limits(
            acme_id,
            TenantLimits {
                max_vectors: Some(1000),
                max_disk_bytes: Some(1 << 20),
            },
        )
        .unwrap();
        assert_eq!(be.limits(acme_id).max_vectors, Some(1000));
        assert_eq!(be.limits(acme_id).max_disk_bytes, Some(1 << 20));

        // persisted: a fresh backend over the same files sees it
        drop(be);
        let be2 = AuthStoreBackend::open(&path, false, Some("admin")).unwrap();
        assert_eq!(be2.limits(acme_id).max_vectors, Some(1000));
    }

    #[test]
    fn remove_tenant_drops_all_its_logins_and_limits_and_spares_others() {
        let dir = TempDir::new().unwrap();
        // acme owns two logins; globex one. Removing acme must take both of its
        // logins and leave globex untouched.
        let path = write_auth(
            dir.path(),
            &[
                ("admin", "admin"),
                ("acme-a", "acme"),
                ("acme-b", "acme"),
                ("gx", "globex"),
            ],
        );
        let be = AuthStoreBackend::open(&path, false, Some("admin")).unwrap();
        let acme_id = tid_to_engine(TenantTenantId::from_name("acme"));
        let globex_id = tid_to_engine(TenantTenantId::from_name("globex"));
        be.set_limits(
            acme_id,
            TenantLimits {
                max_vectors: Some(500),
                max_disk_bytes: None,
            },
        )
        .unwrap();

        assert!(be.has_tenant(acme_id));
        let removed = be.remove_tenant(acme_id).unwrap();
        assert_eq!(removed, 2, "both acme logins removed");

        assert!(!be.has_tenant(acme_id), "acme gone");
        assert!(be.has_tenant(globex_id), "globex spared");
        assert_eq!(be.resolve_tenant("acme"), None);
        assert_eq!(
            be.limits(acme_id),
            TenantLimits::default(),
            "acme limits dropped"
        );

        // Removing an absent tenant is a no-op, not an error.
        assert_eq!(be.remove_tenant(acme_id).unwrap(), 0);

        // Persisted: a fresh backend over the same files still has acme gone,
        // globex present.
        drop(be);
        let be2 = AuthStoreBackend::open(&path, false, Some("admin")).unwrap();
        assert!(!be2.has_tenant(acme_id), "acme stays gone after reopen");
        assert!(be2.has_tenant(globex_id), "globex stays after reopen");
    }

    #[test]
    fn no_admin_configured_means_no_admin() {
        let dir = TempDir::new().unwrap();
        let path = write_auth(dir.path(), &[("u", "acme")]);
        let be = AuthStoreBackend::open(&path, false, None).unwrap();
        let acme_id = tid_to_engine(TenantTenantId::from_name("acme"));
        assert!(!be.is_admin(acme_id));
        assert!(be.set_limits(acme_id, TenantLimits::default()).is_ok());
    }
}

/// The backend opened read-only: every mutation refused before memory or disk
/// changes, the auth file required, nothing created.
#[cfg(test)]
mod read_only_tests {
    use super::*;

    fn fixture(root: &Path) -> std::path::PathBuf {
        let path = root.join("auth.kdb");
        let mut store = AuthStore::open(&path).unwrap();
        let hash = hash_password_with(b"pw", Argon2Params::default()).unwrap();
        store
            .upsert("alice", TenantTenantId::from_name("acme"), hash)
            .unwrap();
        store.save().unwrap();
        let writable = AuthStoreBackend::open(&path, true, None).unwrap();
        let id = writable.resolve_tenant("acme").unwrap();
        writable
            .set_limits(
                id,
                TenantLimits {
                    max_vectors: Some(17),
                    max_disk_bytes: Some(65536),
                },
            )
            .unwrap();
        path
    }

    fn files(root: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut out: Vec<(std::path::PathBuf, Vec<u8>)> = std::fs::read_dir(root)
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                let bytes = std::fs::read(&path).unwrap();
                (path.file_name().unwrap().into(), bytes)
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    #[test]
    fn direct_read_only_quota_set_is_refused_before_ram_or_disk_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = fixture(dir.path());
        let before = files(dir.path());
        let ro = AuthStoreBackend::open_read_only(&path, true, None).unwrap();
        let id = ro.resolve_tenant("acme").unwrap();
        let old = ro.limits(id);
        let refused = ro.set_limits(id, TenantLimits::default());
        assert!(
            refused.is_err(),
            "direct read-only backend accepted quota mutation"
        );
        assert_eq!(ro.limits(id), old, "refused quota mutation changed RAM");
        assert!(
            files(dir.path()) == before,
            "refused quota mutation changed files"
        );
    }

    #[test]
    fn direct_read_only_tenant_delete_preserves_logins_and_quotas() {
        let dir = tempfile::tempdir().unwrap();
        let path = fixture(dir.path());
        let before = files(dir.path());
        let ro = AuthStoreBackend::open_read_only(&path, true, None).unwrap();
        let id = ro.resolve_tenant("acme").unwrap();
        let old = ro.limits(id);
        let refused = ro.remove_tenant(id);
        assert!(
            refused.is_err(),
            "direct read-only backend accepted tenant deletion"
        );
        assert_eq!(
            ro.verify_login("alice", b"pw"),
            Some(id),
            "refused deletion changed RAM"
        );
        assert_eq!(ro.limits(id), old, "refused deletion changed quotas");
        assert!(
            files(dir.path()) == before,
            "refused deletion changed files"
        );
        drop(ro);
        let reopened = AuthStoreBackend::open_read_only(&path, true, None).unwrap();
        assert_eq!(reopened.verify_login("alice", b"pw"), Some(id));
        assert_eq!(reopened.limits(id), old);
    }

    #[test]
    fn read_only_open_requires_an_existing_auth_file_and_creates_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent/credentials/auth.kdb");
        assert!(
            AuthStoreBackend::open_read_only(&path, true, None).is_err(),
            "missing auth file opened in serve mode"
        );
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "failed open created files or directories"
        );
    }

    #[test]
    fn read_only_open_does_not_replace_a_malformed_quota_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = fixture(dir.path());
        std::fs::write(dir.path().join("auth.kdb.quotas"), "broken quota row\n").unwrap();
        let before = files(dir.path());
        assert!(
            AuthStoreBackend::open_read_only(&path, true, None).is_err(),
            "malformed quotas lifted the limits"
        );
        assert!(
            files(dir.path()) == before,
            "failed open changed credential files"
        );
    }
    #[test]
    fn read_only_open_without_quota_sidecar_creates_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = fixture(dir.path());
        std::fs::remove_file(dir.path().join("auth.kdb.quotas")).unwrap();
        let before = files(dir.path());
        let ro = AuthStoreBackend::open_read_only(&path, true, None).unwrap();
        let id = ro.resolve_tenant("acme").unwrap();
        assert_eq!(ro.limits(id), TenantLimits::default());
        assert_eq!(ro.verify_login("alice", b"pw"), Some(id));
        drop(ro);
        assert!(
            files(dir.path()) == before,
            "read-only open created a sidecar"
        );
    }
}
