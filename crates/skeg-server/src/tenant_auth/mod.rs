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

pub(crate) mod limits;

use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use crate::{AnonymousPolicy, QuotaAdminError, TenantBackend, TenantId, TenantLimits};
use parking_lot::RwLock;
use skeg_tenant::auth::{Argon2Params, PasswordHash, hash_password_with};
use skeg_tenant::{AuthStore, TenantId as TenantTenantId};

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
        let path = path.as_ref();
        let (store, auth_file) = AuthStore::open_identified(path)?;
        let quotas_path: std::path::PathBuf = format!("{}.quotas", path.to_string_lossy()).into();
        let (limits, quotas_file) = LimitsStore::open_identified(&quotas_path)?;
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
        }))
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

    fn set_limits(&self, id: TenantId, limits: TenantLimits) -> Result<(), QuotaAdminError> {
        self.limits
            .write()
            .set(
                *tid_from_engine(id).as_bytes(),
                (limits.max_vectors, limits.max_disk_bytes),
            )
            .map_err(|_| QuotaAdminError::Unsupported)
    }

    fn remove_tenant(&self, id: TenantId) -> Result<u64, QuotaAdminError> {
        let engine_tid = tid_from_engine(id);
        // Auth first, persisted: once its logins are gone the tenant can no
        // longer authenticate, which must hold even if the limits write below
        // fails.
        let removed = {
            let mut auth = self.auth.write();
            let n = auth.remove_tenant(engine_tid);
            auth.save().map_err(|_| QuotaAdminError::Unsupported)?;
            n
        };
        // Best-effort: a leftover limits row maps to no login, so it is inert.
        let _ = self.limits.write().remove(*engine_tid.as_bytes());
        Ok(removed as u64)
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
            store.upsert(*user, TenantTenantId::from_name(tenant), hash.clone()).unwrap();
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
