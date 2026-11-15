// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The commit of a credentials or quotas write: the temporary written and
//! synced, renamed over the file, the directory synced. Nothing is in force
//! before the rename; an error after it never reads as "nothing changed".
//! Each failing phase is checked in memory, on disk and after a reopen
//! (a process restart, not a power loss).

use super::*;
use crate::failpoint::{WriteFailpoint as W, arm_at, disarm_at, fired_at};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::PathBuf;
use tempfile::TempDir;

const BEFORE_RENAME: [W; 3] = [
    W::CredentialWrite,
    W::CredentialFileSync,
    W::CredentialRename,
];
const TEN: TenantLimits = TenantLimits {
    max_vectors: Some(10),
    max_disk_bytes: None,
};
const TWENTY: TenantLimits = TenantLimits {
    max_vectors: Some(20),
    max_disk_bytes: Some(4096),
};

struct Fixture {
    dir: TempDir,
    auth: PathBuf,
    quotas: PathBuf,
    be: Arc<AuthStoreBackend>,
    acme: TenantId,
    globex: TenantId,
}

/// admin, acme with two logins and limited to TEN, globex with one login.
fn fixture() -> Fixture {
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    let mut store = AuthStore::open(&auth).unwrap();
    let hash = hash_password_with(b"pw", Argon2Params::default()).unwrap();
    for (user, tenant) in [
        ("admin", "admin"),
        ("acme-a", "acme"),
        ("acme-b", "acme"),
        ("gx", "globex"),
    ] {
        store
            .upsert(user, TenantTenantId::from_name(tenant), hash.clone())
            .unwrap();
    }
    store.save().unwrap();
    let be = AuthStoreBackend::open(&auth, false, Some("admin")).unwrap();
    let acme = be.resolve_tenant("acme").unwrap();
    let globex = be.resolve_tenant("globex").unwrap();
    be.set_limits(acme, TEN).unwrap();
    let quotas = dir.path().join("auth.kdb.quotas");
    Fixture {
        dir,
        auth,
        quotas,
        be,
        acme,
        globex,
    }
}

fn key(p: &Path) -> String {
    p.display().to_string()
}

fn id(p: &Path) -> (u64, u64) {
    let m = std::fs::metadata(p).unwrap();
    (m.dev(), m.ino())
}

fn bytes(p: &Path) -> Vec<u8> {
    std::fs::read(p).unwrap()
}

/// What the directory holds besides the two files: a temporary left behind.
fn strays(f: &Fixture) -> Vec<String> {
    std::fs::read_dir(f.dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n != "auth.kdb" && n != "auth.kdb.quotas" && n != "auth.kdb.lock")
        .collect()
}

/// What a restart would read, read from the files directly: no second backend while the fixture's writer
/// holds them, and no way around the lease on the server's path.
struct Reader {
    store: AuthStore,
    limits: super::limits::LimitsStore,
}

impl Reader {
    fn has_tenant(&self, id: TenantId) -> bool {
        self.store.has_tenant(tid_from_engine(id))
    }

    fn limits(&self, id: TenantId) -> TenantLimits {
        let (max_vectors, max_disk_bytes) = self.limits.get(*tid_from_engine(id).as_bytes());
        TenantLimits {
            max_vectors,
            max_disk_bytes,
        }
    }

    fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
        let decoy = hash_password_with(b"decoy", Argon2Params::default()).unwrap();
        self.store
            .verify_login(user, password, &decoy)
            .ok()
            .map(tid_to_engine)
    }
}

fn reopen(f: &Fixture) -> Reader {
    Reader {
        store: AuthStore::open(&f.auth).unwrap(),
        limits: super::limits::LimitsStore::open_identified(&f.quotas)
            .unwrap()
            .0,
    }
}

/// `fp` armed for `file` around `op`, which must reach it.
fn failing<T>(fp: W, file: &Path, op: impl FnOnce() -> T) -> T {
    arm_at(fp, &key(file));
    let out = op();
    disarm_at(fp, &key(file));
    assert!(
        fired_at(fp, &key(file)),
        "{fp:?} never reached for {}",
        file.display()
    );
    out
}

#[test]
fn a_quota_write_syncs_its_file_then_its_directory() {
    let f = fixture();
    let mark = skeg_platform::sync_log::mark();
    f.be.set_limits(f.acme, TWENTY).unwrap();
    let ids = [id(&f.quotas), id(f.dir.path())];
    assert_eq!(
        skeg_platform::sync_log::since(mark, &ids),
        ids.to_vec(),
        "file sync, then directory sync"
    );
}

#[test]
fn a_tenant_removal_syncs_each_file_before_a_directory_sync() {
    let f = fixture();
    let mark = skeg_platform::sync_log::mark();
    f.be.remove_tenant(f.acme).unwrap();
    let (auth, quotas, dir) = (id(&f.auth), id(&f.quotas), id(f.dir.path()));
    assert_eq!(
        skeg_platform::sync_log::since(mark, &[auth, quotas, dir]),
        vec![auth, dir, quotas, dir],
        "each file synced before its rename, the directory after it"
    );
}

#[test]
fn a_quota_write_failing_before_its_rename_changes_nothing() {
    let f = fixture();
    let before = bytes(&f.quotas);
    for fp in BEFORE_RENAME {
        let r = failing(fp, &f.quotas, || f.be.set_limits(f.acme, TWENTY));
        assert!(
            matches!(r, Err(QuotaAdminError::NotSaved(_))),
            "{fp:?}: {r:?}"
        );
        assert_eq!(f.be.limits(f.acme), TEN, "{fp:?}: limits changed in memory");
        assert_eq!(bytes(&f.quotas), before, "{fp:?}: quota file changed");
        assert!(strays(&f).is_empty(), "{fp:?}: left {:?}", strays(&f));
        assert_eq!(
            reopen(&f).limits(f.acme),
            TEN,
            "{fp:?}: changed after a restart"
        );
    }
}

#[test]
fn a_quota_write_whose_directory_sync_fails_is_applied_and_not_durable() {
    let f = fixture();
    let r = failing(W::CredentialDirSync, &f.quotas, || {
        f.be.set_limits(f.acme, TWENTY)
    });
    assert!(matches!(r, Err(QuotaAdminError::NotDurable(_))), "{r:?}");
    assert_eq!(f.be.limits(f.acme), TWENTY, "a renamed file not in force");
    assert_eq!(
        reopen(&f).limits(f.acme),
        TWENTY,
        "a restart reads the renamed file"
    );
    // The same write again: rewritten, renamed, the directory synced.
    let mark = skeg_platform::sync_log::mark();
    f.be.set_limits(f.acme, TWENTY).unwrap();
    assert_eq!(
        skeg_platform::sync_log::since(mark, &[id(f.dir.path())]),
        vec![id(f.dir.path())]
    );
}

#[test]
fn a_tenant_removal_failing_before_the_auth_rename_changes_nothing() {
    let f = fixture();
    let (auth, quotas) = (bytes(&f.auth), bytes(&f.quotas));
    for fp in BEFORE_RENAME {
        let r = failing(fp, &f.auth, || f.be.remove_tenant(f.acme));
        assert!(
            matches!(r, Err(QuotaAdminError::NotSaved(_))),
            "{fp:?}: {r:?}"
        );
        assert_eq!(
            f.be.verify_login("acme-a", b"pw"),
            Some(f.acme),
            "{fp:?}: login gone from memory"
        );
        assert!(f.be.has_tenant(f.acme), "{fp:?}");
        assert_eq!(f.be.limits(f.acme), TEN, "{fp:?}");
        assert_eq!(
            (bytes(&f.auth), bytes(&f.quotas)),
            (auth.clone(), quotas.clone()),
            "{fp:?}: files changed"
        );
        assert!(strays(&f).is_empty(), "{fp:?}: left {:?}", strays(&f));
        let again = reopen(&f);
        assert_eq!(
            again.verify_login("acme-b", b"pw"),
            Some(f.acme),
            "{fp:?}: after a restart"
        );
        assert_eq!(again.limits(f.acme), TEN, "{fp:?}: after a restart");
    }
}

/// The auth file's directory sync failing alone: the quota file's commit
/// that follows syncs the same directory, which makes both renames durable.
#[test]
fn a_tenant_removal_whose_auth_directory_sync_fails_is_made_durable_by_the_next_sync() {
    let f = fixture();
    let mark = skeg_platform::sync_log::mark();
    let r = failing(W::CredentialDirSync, &f.auth, || f.be.remove_tenant(f.acme));
    assert_eq!(r, Ok(2));
    assert_eq!(
        skeg_platform::sync_log::since(mark, &[id(f.dir.path())]),
        vec![id(f.dir.path())]
    );
    let again = reopen(&f);
    assert!(!again.has_tenant(f.acme) && again.has_tenant(f.globex));
    assert_eq!(again.limits(f.acme), TenantLimits::default());
}

#[test]
fn a_tenant_removal_with_no_directory_sync_is_applied_and_not_durable_until_retried() {
    let f = fixture();
    arm_at(W::CredentialDirSync, &key(&f.auth));
    let r = failing(W::CredentialDirSync, &f.quotas, || {
        f.be.remove_tenant(f.acme)
    });
    disarm_at(W::CredentialDirSync, &key(&f.auth));
    assert!(fired_at(W::CredentialDirSync, &key(&f.auth)));
    assert!(matches!(r, Err(QuotaAdminError::NotDurable(_))), "{r:?}");
    assert!(!f.be.has_tenant(f.acme), "removed logins still in memory");
    assert_eq!(f.be.limits(f.acme), TenantLimits::default());
    assert!(
        !reopen(&f).has_tenant(f.acme),
        "a restart reads the renamed file"
    );
    // Again, on the tenant now absent: both rewritten, the directory synced.
    let mark = skeg_platform::sync_log::mark();
    assert_eq!(f.be.remove_tenant(f.acme), Ok(0));
    assert_eq!(
        skeg_platform::sync_log::since(mark, &[id(f.dir.path())]).last(),
        Some(&id(f.dir.path()))
    );
}

/// Logins removed and committed, the limits row not: reported as such, and
/// the same removal again takes the row. A tenant created again under the
/// name would otherwise inherit it.
#[test]
fn a_tenant_removal_whose_limits_are_not_saved_reports_the_row_left() {
    for fp in BEFORE_RENAME {
        let f = fixture();
        let r = failing(fp, &f.quotas, || f.be.remove_tenant(f.acme));
        assert!(
            matches!(r, Err(QuotaAdminError::LimitsLeft { durable: true, .. })),
            "{fp:?}: {r:?}"
        );
        assert!(
            !f.be.has_tenant(f.acme) && !reopen(&f).has_tenant(f.acme),
            "{fp:?}: logins kept"
        );
        assert!(strays(&f).is_empty(), "{fp:?}: left {:?}", strays(&f));
        assert_eq!(f.be.remove_tenant(f.acme), Ok(0), "{fp:?}: retry");
        assert_eq!(
            reopen(&f).limits(f.acme),
            TenantLimits::default(),
            "{fp:?}: row kept after the retry"
        );
    }
}

#[test]
fn a_quota_file_written_by_the_server_is_owner_only() {
    let f = fixture();
    f.be.set_limits(f.globex, TWENTY).unwrap();
    for p in [&f.quotas, &f.auth] {
        assert_eq!(
            std::fs::metadata(p).unwrap().permissions().mode() & 0o777,
            0o600,
            "{}",
            p.display()
        );
    }
    f.be.remove_tenant(f.globex).unwrap();
    for p in [&f.quotas, &f.auth] {
        assert_eq!(
            std::fs::metadata(p).unwrap().permissions().mode() & 0o777,
            0o600,
            "{}",
            p.display()
        );
    }
}

/// Writers on several threads: each one's limits in force and on disk.
#[test]
fn concurrent_quota_writes_all_survive_a_restart() {
    let f = fixture();
    let ids: Vec<TenantId> = (1..=8u8).map(|i| TenantId::from_bytes([i; 16])).collect();
    std::thread::scope(|s| {
        for (n, t) in ids.iter().enumerate() {
            let be = &f.be;
            s.spawn(move || {
                be.set_limits(
                    *t,
                    TenantLimits {
                        max_vectors: Some(n as u64),
                        max_disk_bytes: None,
                    },
                )
                .unwrap()
            });
        }
    });
    let again = reopen(&f);
    for (n, t) in ids.iter().enumerate() {
        assert_eq!(f.be.limits(*t).max_vectors, Some(n as u64));
        assert_eq!(again.limits(*t).max_vectors, Some(n as u64));
    }
    assert_eq!(again.limits(f.acme), TEN);
}

fn admission(tenant: TenantId) -> crate::tenant::Admission {
    crate::tenant::Admission {
        tenant,
        op: crate::tenant::CommandKind::KvWrite,
        cost: 1,
    }
}

/// Once the removal's rename is done no command of the tenant is admitted;
/// other tenants are not affected.
#[test]
fn a_removed_tenant_is_refused_at_admission() {
    let f = fixture();
    assert!(f.be.admit(admission(f.acme)).is_ok());
    f.be.remove_tenant(f.acme).unwrap();
    let refused = f.be.admit(admission(f.acme));
    assert!(
        matches!(&refused, Err(r) if r.message.starts_with("NOAUTH")),
        "{refused:?}"
    );
    assert!(f.be.admit(admission(f.globex)).is_ok());
    assert!(
        f.be.admit(admission(TenantId::ZERO)).is_ok(),
        "the anonymous tenant is not a removed one"
    );
}

#[test]
fn a_removal_not_saved_revokes_nothing() {
    let f = fixture();
    let r = failing(W::CredentialRename, &f.auth, || f.be.remove_tenant(f.acme));
    assert!(matches!(r, Err(QuotaAdminError::NotSaved(_))), "{r:?}");
    assert!(
        f.be.admit(admission(f.acme)).is_ok(),
        "a removal that changed nothing revoked the tenant"
    );
}

/// A command admitted before the removal is counted until it ends, so the
/// removal can wait for it.
#[test]
fn an_admitted_command_is_counted_until_it_ends() {
    let f = fixture();
    let first = f.be.admit(admission(f.acme)).unwrap();
    let second = f.be.admit(admission(f.acme)).unwrap();
    assert_eq!(f.be.in_flight(f.acme), 2);
    assert_eq!(f.be.in_flight(f.globex), 0);
    f.be.remove_tenant(f.acme).unwrap();
    assert_eq!(
        f.be.in_flight(f.acme),
        2,
        "a removal does not end what was admitted"
    );
    drop(first);
    assert_eq!(f.be.in_flight(f.acme), 1);
    drop(second);
    assert_eq!(f.be.in_flight(f.acme), 0);
}

/// A removal held between its rename and its return: an admission of the
/// tenant meanwhile waits for it and is then refused; it is never admitted
/// once the rename is done.
#[test]
fn an_admission_during_the_removal_after_its_rename_waits_and_is_refused() {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    let f = fixture();
    let (reached, release) = super::commit::pause::hold(&key(&f.auth));
    std::thread::scope(|s| {
        // Dropped with this closure if an assertion fails, so the held
        // removal is let go and the scope can end.
        let release = release;
        let removal = s.spawn(|| f.be.remove_tenant(f.acme));
        reached.recv().unwrap();
        let (tx, rx) = channel();
        let be = &f.be;
        let acme = f.acme;
        s.spawn(move || {
            tx.send(be.admit(admission(acme)).map(drop).map_err(|r| r.message))
                .unwrap()
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(200)).is_err(),
            "admitted after the rename, before the removal returned"
        );
        release.send(()).unwrap();
        let admitted = rx.recv().unwrap();
        assert!(
            matches!(&admitted, Err(m) if m.starts_with("NOAUTH")),
            "{admitted:?}"
        );
        assert_eq!(removal.join().unwrap(), Ok(2));
    });
}

/// The auth file renamed with its directory sync failing, then the quota
/// file failing before its rename: no directory sync succeeded, so the
/// logins' removal is in force and not durable, and the row is left.
#[test]
fn a_removal_whose_auth_is_not_durable_and_whose_limits_are_not_saved_says_both() {
    let f = fixture();
    let (auth_before, quotas_before) = (bytes(&f.auth), bytes(&f.quotas));
    arm_at(W::CredentialDirSync, &key(&f.auth));
    let r = failing(W::CredentialRename, &f.quotas, || {
        f.be.remove_tenant(f.acme)
    });
    disarm_at(W::CredentialDirSync, &key(&f.auth));
    assert!(fired_at(W::CredentialDirSync, &key(&f.auth)));
    assert!(
        matches!(r, Err(QuotaAdminError::LimitsLeft { durable: false, .. })),
        "{r:?}"
    );
    assert!(
        !f.be.has_tenant(f.acme) && f.be.admit(admission(f.acme)).is_err(),
        "removal not in force"
    );
    assert_eq!(f.be.limits(f.acme), TEN, "row gone from memory");
    assert_ne!(bytes(&f.auth), auth_before, "auth file not renamed");
    assert_eq!(bytes(&f.quotas), quotas_before, "quota file changed");
    assert!(strays(&f).is_empty(), "left {:?}", strays(&f));
    assert_eq!(f.be.remove_tenant(f.acme), Ok(0), "retry");
    assert_eq!(reopen(&f).limits(f.acme), TenantLimits::default());
}

/// One case of the crash model's corpus (`scripts/auth_crash_model.py --expect`), validated.
#[derive(Debug, Clone, PartialEq)]
struct Case {
    id: String,
    remove: bool,
    faults: Vec<Option<W>>,
    reply: String,
    memory: (String, String),
    visible: (String, String),
    log: Vec<(String, String)>,
}

fn fault(name: &str) -> Result<Option<W>, String> {
    Ok(match name {
        "none" => None,
        "write" => Some(W::CredentialWrite),
        "filesync" => Some(W::CredentialFileSync),
        "rename" => Some(W::CredentialRename),
        "dirsync" => Some(W::CredentialDirSync),
        other => return Err(format!("unknown fault {other}")),
    })
}

fn exactly<'a>(
    v: &'a serde_json::Value,
    keys: &[&str],
    what: &str,
) -> Result<&'a serde_json::Map<String, serde_json::Value>, String> {
    let o = v.as_object().ok_or(format!("{what}: not an object"))?;
    let mut got: Vec<&str> = o.keys().map(String::as_str).collect();
    got.sort_unstable();
    let mut want = keys.to_vec();
    want.sort_unstable();
    if got != want {
        return Err(format!("{what}: fields {got:?}, expected {want:?}"));
    }
    Ok(o)
}

fn text<'a>(v: &'a serde_json::Value, what: &str) -> Result<&'a str, String> {
    v.as_str().ok_or(format!("{what}: not a string"))
}

fn pair(v: &serde_json::Value, what: &str) -> Result<(String, String), String> {
    let o = exactly(v, &["auth", "quotas"], what)?;
    Ok((
        text(&o["auth"], what)?.to_owned(),
        text(&o["quotas"], what)?.to_owned(),
    ))
}

/// The corpus in `body`: version 1, exactly `count` cases with unique ids, each scenario known and with as many
/// faults as it has commits, every field known. `sha256` is the digest the model's receipt names for the file.
fn corpus(body: &[u8], sha256: &str) -> Result<Vec<Case>, String> {
    use sha2::Digest;
    let digest: String = sha2::Sha256::digest(body)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if digest != sha256 {
        return Err(format!(
            "corpus sha256 {digest}, the receipt names {sha256}"
        ));
    }
    let v: serde_json::Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let top = exactly(&v, &["version", "count", "cases"], "corpus")?;
    if top["version"] != 1 {
        return Err(format!("corpus version {}", top["version"]));
    }
    let rows = top["cases"].as_array().ok_or("cases: not a list")?;
    let count = top["count"].as_u64().ok_or("count: not a number")?;
    if rows.is_empty() || rows.len() as u64 != count {
        return Err(format!("{} cases, the corpus counts {count}", rows.len()));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for r in rows {
        let o = exactly(
            r,
            &[
                "id", "scenario", "faults", "reply", "memory", "visible", "log",
            ],
            "case",
        )?;
        let id = text(&o["id"], "id")?.to_owned();
        if !seen.insert(id.clone()) {
            return Err(format!("duplicate case {id}"));
        }
        let remove = match text(&o["scenario"], "scenario")? {
            "set" => false,
            "remove" => true,
            other => return Err(format!("{id}: unknown scenario {other}")),
        };
        let faults = o["faults"].as_array().ok_or(format!("{id}: faults"))?;
        if faults.len() != if remove { 2 } else { 1 } {
            return Err(format!("{id}: {} faults for its scenario", faults.len()));
        }
        let faults = faults
            .iter()
            .map(|f| text(f, "fault").and_then(fault))
            .collect::<Result<Vec<_>, _>>()?;
        let log = o["log"]
            .as_array()
            .ok_or(format!("{id}: log"))?
            .iter()
            .map(|op| {
                let op = op.as_array().ok_or("op: not a list")?;
                let kind = text(op.first().ok_or("op: empty")?, "op")?.to_owned();
                // The model names a file once (a rename names its source); the directory sync names none.
                let file = op
                    .get(1)
                    .map(|f| text(f, "op file").map(str::to_owned))
                    .transpose()?
                    .unwrap_or_default();
                Ok::<_, String>((kind, file))
            })
            .collect::<Result<Vec<_>, _>>()?;
        out.push(Case {
            id,
            remove,
            faults,
            reply: text(&o["reply"], "reply")?.to_owned(),
            memory: pair(&o["memory"], "memory")?,
            visible: pair(&o["visible"], "visible")?,
            log,
        });
    }
    Ok(out)
}

/// What one case did on the engine.
#[derive(Debug, Clone, PartialEq)]
struct Observed {
    reply: String,
    memory: (String, String),
    visible: (String, String),
    log: Vec<(String, String)>,
    fired: Vec<bool>,
    before: Reread,
    reopened: Reread,
}

/// The two files read again: every login record (tenant and hash) under the names the fixture made, how many
/// logins the file holds in all (so one more is seen), and the quota rows.
#[derive(Debug, Clone, PartialEq)]
struct Reread {
    logins: std::collections::BTreeMap<String, ([u8; 16], String)>,
    count: usize,
    rows: std::collections::BTreeMap<[u8; 16], (Option<u64>, Option<u64>)>,
}

/// What a file's "old" and "new" are, made apart from the commit under test: the records read before the
/// command, and those it is meant to leave (only the target tenant's logins gone, only its row changed).
fn expected(f: &Fixture, before: &Reread, remove: bool, which: (&str, &str)) -> Reread {
    let acme = *tid_from_engine(f.acme).as_bytes();
    let mut logins = before.logins.clone();
    if which.0 == "new" && remove {
        logins.retain(|_, (t, _)| *t != acme);
    }
    let mut rows =
        std::collections::BTreeMap::from([(acme, (TEN.max_vectors, TEN.max_disk_bytes))]);
    if which.1 == "new" {
        if remove {
            rows.remove(&acme);
        } else {
            rows.insert(acme, (TWENTY.max_vectors, TWENTY.max_disk_bytes));
        }
    }
    let count = logins.len();
    Reread {
        logins,
        count,
        rows,
    }
}

fn reread(f: &Fixture) -> Reread {
    let store = AuthStore::open(&f.auth).unwrap();
    let logins = ["admin", "acme-a", "acme-b", "gx"]
        .iter()
        .filter_map(|u| {
            store
                .get(u)
                .map(|r| ((*u).to_owned(), (*r.tenant.as_bytes(), r.hash.0.clone())))
        })
        .collect();
    let rows = super::limits::LimitsStore::open_identified(&f.quotas)
        .unwrap()
        .0
        .rows();
    Reread {
        logins,
        count: store.len(),
        rows,
    }
}

/// The model's file names in the engine's spelling.
fn engine_name(model: &str) -> String {
    match model {
        "" => String::new(),
        m => m
            .replacen("auth", "auth.kdb", 1)
            .replacen("quotas", "auth.kdb.quotas", 1),
    }
}

/// `Ok` when what the engine did is what the case says, the files read again included.
fn compare(case: &Case, seen: &Observed, f: &Fixture) -> Result<(), String> {
    let id = &case.id;
    if seen.reply != case.reply {
        return Err(format!(
            "{id}: reply {}, the model says {}",
            seen.reply, case.reply
        ));
    }
    if seen.memory != case.memory {
        return Err(format!(
            "{id}: memory {:?}, the model says {:?}",
            seen.memory, case.memory
        ));
    }
    if seen.visible != case.visible {
        return Err(format!(
            "{id}: files {:?}, the model says {:?}",
            seen.visible, case.visible
        ));
    }
    let want: Vec<(String, String)> = case
        .log
        .iter()
        .map(|(k, n)| {
            (
                k.clone(),
                if k == "syncdir" {
                    String::new()
                } else {
                    engine_name(n)
                },
            )
        })
        .collect();
    let got: Vec<(String, String)> = seen
        .log
        .iter()
        .map(|(k, n)| {
            (
                k.clone(),
                if k == "syncdir" {
                    String::new()
                } else {
                    n.clone()
                },
            )
        })
        .collect();
    if got != want {
        return Err(format!("{id}: operations {got:?}, the model says {want:?}"));
    }
    if seen.fired.iter().any(|f| !f) {
        return Err(format!(
            "{id}: an armed fault was not reached: {:?}",
            seen.fired
        ));
    }
    let wanted = expected(
        f,
        &seen.before,
        case.remove,
        (&case.visible.0, &case.visible.1),
    );
    if seen.reopened != wanted {
        return Err(format!(
            "{id}: read again {:?}, expected {:?}",
            seen.reopened, wanted
        ));
    }
    Ok(())
}

/// One case run on the engine, its faults armed (and disarmed however it ends).
fn observe(case: &Case, f: &Fixture) -> Observed {
    struct Armed(Vec<(W, String)>);
    impl Drop for Armed {
        fn drop(&mut self) {
            for (w, k) in &self.0 {
                disarm_at(*w, k);
            }
        }
    }
    let files: Vec<&Path> = if case.remove {
        vec![&f.auth, &f.quotas]
    } else {
        vec![&f.quotas]
    };
    let before = (bytes(&f.auth), bytes(&f.quotas));
    let records = reread(f);
    let armed = Armed(
        files
            .iter()
            .zip(&case.faults)
            .filter_map(|(p, w)| w.map(|w| (w, key(p))))
            .collect(),
    );
    for (w, k) in &armed.0 {
        arm_at(*w, k);
    }
    super::commit::trace::start();
    let reply = if case.remove {
        f.be.remove_tenant(f.acme).map(drop)
    } else {
        f.be.set_limits(f.acme, TWENTY).map(drop)
    };
    let log = super::commit::trace::take();
    let fired = armed.0.iter().map(|(w, k)| fired_at(*w, k)).collect();
    drop(armed);
    let reply = match reply {
        Ok(()) => "Ok".to_owned(),
        Err(QuotaAdminError::NotSaved(_)) => "NotSaved".to_owned(),
        Err(QuotaAdminError::NotDurable(_)) => "NotDurable".to_owned(),
        Err(QuotaAdminError::LimitsLeft { durable, .. }) => {
            format!("LimitsLeft{{durable:{durable}}}")
        }
        Err(e) => format!("{e:?}"),
    };
    let quotas_new = if case.remove {
        f.be.limits(f.acme) == TenantLimits::default()
    } else {
        f.be.limits(f.acme) == TWENTY
    };
    let state = |new: bool| if new { "new" } else { "old" }.to_owned();
    Observed {
        reply,
        memory: (state(!f.be.has_tenant(f.acme)), state(quotas_new)),
        visible: (
            state(bytes(&f.auth) != before.0),
            state(bytes(&f.quotas) != before.1),
        ),
        log,
        fired,
        before: records,
        reopened: reread(f),
    }
}

/// The bridge of `scripts/auth_crash_model.py`: every case of its corpus run on the engine and compared on the
/// reply, the memory, which files changed, the files' contents read again (the other tenants' logins and rows
/// included), the faults reached and the commit's operations in order. The operation logs are written to
/// `SKEG_AUTH_CRASH_OBSERVED` for the model's `--replay`, which judges the crash points of what the engine did.
/// This runs each case to its return and reads the files back in the same process: no power loss is simulated.
/// Needs `SKEG_AUTH_CRASH_EXPECT` and `SKEG_AUTH_CRASH_SHA256`; ignored otherwise.
#[test]
#[ignore = "bridge: needs SKEG_AUTH_CRASH_EXPECT, SKEG_AUTH_CRASH_SHA256, SKEG_AUTH_CRASH_OBSERVED"]
fn crash_cases_run_as_the_model_says() {
    let path = std::env::var("SKEG_AUTH_CRASH_EXPECT").expect("SKEG_AUTH_CRASH_EXPECT");
    let sha = std::env::var("SKEG_AUTH_CRASH_SHA256").expect("SKEG_AUTH_CRASH_SHA256");
    let out = std::env::var("SKEG_AUTH_CRASH_OBSERVED").expect("SKEG_AUTH_CRASH_OBSERVED");
    let cases = corpus(&std::fs::read(path).unwrap(), &sha).unwrap();
    let mut replay = Vec::new();
    for case in &cases {
        let f = fixture();
        let seen = observe(case, &f);
        compare(case, &seen, &f).unwrap();
        assert!(strays(&f).is_empty(), "{}: left {:?}", case.id, strays(&f));
        let model_names = |(k, n): &(String, String)| {
            let n = n
                .replacen("auth.kdb.quotas", "quotas", 1)
                .replacen("auth.kdb", "auth", 1);
            if k == "rename" {
                serde_json::json!([k, n, n.trim_end_matches(".tmp")])
            } else if k == "syncdir" {
                serde_json::json!([k])
            } else {
                serde_json::json!([k, n])
            }
        };
        replay.push(serde_json::json!({
            "id": case.id,
            "scenario": if case.remove { "remove" } else { "set" },
            "reply": seen.reply,
            "memory": {"auth": seen.memory.0, "quotas": seen.memory.1},
            "log": seen.log.iter().map(model_names).collect::<Vec<_>>(),
        }));
    }
    assert_eq!(replay.len(), cases.len());
    std::fs::write(out, serde_json::to_vec_pretty(&replay).unwrap()).unwrap();
    println!("auth crash cases checked: {}", cases.len());
}

/// The bridge's own refusals, without the corpus: each altered input is caught for its reason.
#[test]
fn the_crash_bridge_refuses_what_it_cannot_judge() {
    use sha2::Digest;
    let digest = |b: &[u8]| -> String {
        sha2::Sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect()
    };
    let case = serde_json::json!({"id": "set/none", "scenario": "set", "faults": ["none"], "reply": "Ok",
        "memory": {"auth": "old", "quotas": "new"}, "visible": {"auth": "old", "quotas": "new"},
        "log": [["create", "quotas.tmp"], ["write", "quotas.tmp"], ["sync", "quotas.tmp"], ["rename", "quotas.tmp", "quotas"], ["syncdir"]]});
    let body = |cases: Vec<serde_json::Value>, count: usize| {
        serde_json::to_vec(&serde_json::json!({"version": 1, "count": count, "cases": cases}))
            .unwrap()
    };
    let refused = |b: Vec<u8>, why: &str| {
        let e = corpus(&b, &digest(&b)).expect_err(why);
        assert!(e.contains(why), "{why}: {e}");
    };
    let good = body(vec![case.clone()], 1);
    assert_eq!(corpus(&good, &digest(&good)).unwrap().len(), 1);
    assert!(
        corpus(&good, &digest(b"other"))
            .unwrap_err()
            .contains("sha256")
    );
    refused(body(vec![], 0), "0 cases");
    refused(body(vec![case.clone()], 2), "the corpus counts 2");
    refused(body(vec![case.clone(), case.clone()], 2), "duplicate case");
    let mut c = case.clone();
    c["scenario"] = "drop".into();
    refused(body(vec![c], 1), "unknown scenario");
    let mut c = case.clone();
    c["faults"] = serde_json::json!(["none", "none"]);
    refused(body(vec![c], 1), "2 faults");
    let mut c = case.clone();
    c["extra"] = 1.into();
    refused(body(vec![c], 1), "fields");

    // The comparison, on what the fixture's quota set really does.
    let f = fixture();
    let cases = corpus(&good, &digest(&good)).unwrap();
    let seen = observe(&cases[0], &f);
    compare(&cases[0], &seen, &f).unwrap();
    let mut wrong = seen.clone();
    wrong
        .reopened
        .rows
        .insert(*tid_from_engine(f.acme).as_bytes(), (Some(11), None));
    assert!(
        compare(&cases[0], &wrong, &f)
            .unwrap_err()
            .contains("read again")
    );
    let mut other = seen.clone();
    other.reopened.logins.remove("gx");
    assert!(
        compare(&cases[0], &other, &f)
            .unwrap_err()
            .contains("read again"),
        "another tenant's login lost"
    );
    let mut order = seen.clone();
    order.log.swap(2, 3);
    assert!(
        compare(&cases[0], &order, &f)
            .unwrap_err()
            .contains("operations")
    );
    let mut reply = seen.clone();
    reply.reply = "NotDurable".into();
    assert!(
        compare(&cases[0], &reply, &f)
            .unwrap_err()
            .contains("reply")
    );
    let mut unreached = seen.clone();
    unreached.fired = vec![false];
    assert!(
        compare(&cases[0], &unreached, &f)
            .unwrap_err()
            .contains("not reached")
    );

    // Alterations written into the auth file itself, each a valid file the store opens: the comparison of
    // contents and count refuses them, not a checksum.
    let saved = bytes(&f.auth);
    let alter = |change: &dyn Fn(&mut AuthStore)| {
        std::fs::write(&f.auth, &saved).unwrap();
        let mut store = AuthStore::open(&f.auth).unwrap();
        change(&mut store);
        store.save().unwrap();
        let mut altered = seen.clone();
        altered.reopened = reread(&f);
        compare(&cases[0], &altered, &f).unwrap_err()
    };
    let other_hash = hash_password_with(b"another", Argon2Params::default()).unwrap();
    let gx = |store: &AuthStore| store.get("gx").unwrap().clone();
    for (what, e) in [
        (
            "one login more",
            alter(&|s| {
                s.upsert(
                    "intruder",
                    TenantTenantId::from_name("globex"),
                    other_hash.clone(),
                )
                .unwrap();
            }),
        ),
        (
            "gx's hash",
            alter(&|s| {
                let r = gx(s);
                s.upsert("gx", r.tenant, other_hash.clone()).unwrap();
            }),
        ),
        (
            "gx's tenant",
            alter(&|s| {
                let r = gx(s);
                s.upsert("gx", TenantTenantId::from_name("acme2"), r.hash)
                    .unwrap();
            }),
        ),
    ] {
        assert!(e.contains("read again"), "{what}: {e}");
    }
    std::fs::write(&f.auth, &saved).unwrap();
}

/// The retry the crash model calls for, run on the engine: each readable state a crash may leave (each file
/// old or new, auth new with quotas old among them) written out, a backend opened on it, the same command
/// again without faults; every login record, the login count and the quota rows are then the command's.
#[test]
fn a_retry_from_every_readable_crash_state_finishes() {
    let base = fixture();
    let before = reread(&base);
    let old = (bytes(&base.auth), bytes(&base.quotas));
    for remove in [true, false] {
        let Fixture {
            dir: _done_dir,
            auth: done_auth,
            quotas: done_quotas,
            be: done_be,
            ..
        } = fixture();
        drop(done_be);
        let done = (done_auth, done_quotas);
        std::fs::write(&done.0, &old.0).unwrap();
        std::fs::write(&done.1, &old.1).unwrap();
        let be = AuthStoreBackend::open(&done.0, false, Some("admin")).unwrap();
        if remove {
            be.remove_tenant(base.acme).map(drop)
        } else {
            be.set_limits(base.acme, TWENTY)
        }
        .unwrap();
        let new = (bytes(&done.0), bytes(&done.1));
        let states: Vec<(&str, &str)> = if remove {
            vec![
                ("old", "old"),
                ("new", "old"),
                ("old", "new"),
                ("new", "new"),
            ]
        } else {
            vec![("old", "old"), ("old", "new")]
        };
        for (a, q) in states {
            let Fixture {
                dir,
                auth,
                quotas,
                acme,
                globex,
                be: writer,
            } = fixture();
            drop(writer);
            std::fs::write(&auth, if a == "new" { &new.0 } else { &old.0 }).unwrap();
            std::fs::write(&quotas, if q == "new" { &new.1 } else { &old.1 }).unwrap();
            let be = AuthStoreBackend::open(&auth, false, Some("admin")).unwrap();
            let f = Fixture {
                dir,
                auth,
                quotas,
                acme,
                globex,
                be: Arc::clone(&be),
            };
            let r = if remove {
                be.remove_tenant(base.acme).map(drop)
            } else {
                be.set_limits(base.acme, TWENTY)
            };
            assert_eq!(r, Ok(()), "remove {remove}, from auth {a} quotas {q}");
            let want = expected(
                &base,
                &before,
                remove,
                (if remove { "new" } else { "old" }, "new"),
            );
            assert_eq!(
                reread(&f),
                want,
                "remove {remove}, from auth {a} quotas {q}: not finished"
            );
        }
    }
}

/// The writer's lease, `<auth>.lock`: one writer of the credentials at a time, across processes; a skeg-cli auth
/// command takes the same lock. Held for as long as the writable backend lives.
#[test]
fn a_second_writer_of_the_same_credentials_is_refused_until_the_first_goes() {
    let Fixture {
        dir: _dir,
        auth,
        be,
        ..
    } = fixture();
    let second = AuthStoreBackend::open(&auth, false, Some("admin"));
    let Err(e) = second else {
        panic!("two writers of {} at once", auth.display())
    };
    assert!(e.to_string().contains("auth.kdb.lock"), "{e}");
    let mode = std::fs::metadata(auth.with_file_name("auth.kdb.lock"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "lock file mode");
    drop(be);
    assert!(
        AuthStoreBackend::open(&auth, false, Some("admin")).is_ok(),
        "the lease outlived its backend"
    );
}

/// A holder of the lock that is not a server - a skeg-cli auth command - refuses the server's start.
#[test]
fn a_held_credentials_lock_refuses_a_writable_server() {
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    AuthStore::open(&auth).unwrap().save().unwrap();
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.path().join("auth.kdb.lock"))
        .unwrap();
    let held = skeg_platform::ExclusiveDirLock::lock_existing(lock).unwrap();
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_err(),
        "a server started beside a held lock"
    );
    drop(held);
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_ok(),
        "the lock, let go, still refused"
    );
}

/// A link planted at the lock's name is not followed: the server refuses rather than lock a file elsewhere.
#[test]
fn a_link_at_the_lock_name_is_refused() {
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    AuthStore::open(&auth).unwrap().save().unwrap();
    let elsewhere = dir.path().join("elsewhere");
    std::fs::write(&elsewhere, b"").unwrap();
    std::os::unix::fs::symlink(&elsewhere, dir.path().join("auth.kdb.lock")).unwrap();
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_err(),
        "the lease followed a link"
    );
}

/// The credentials reached by another name than their own: a link at the auth file's name. Its lock would be
/// another file than the one a writer on the real name takes, so it is refused, writable or read-only, and
/// nothing is changed.
#[test]
fn credentials_reached_through_a_link_are_refused() {
    let f = fixture();
    let alias = f.dir.path().join("alias.kdb");
    std::os::unix::fs::symlink(&f.auth, &alias).unwrap();
    let before = (bytes(&f.auth), bytes(&f.quotas));
    let Err(e) = AuthStoreBackend::open(&alias, false, None) else {
        panic!("a writer through a link")
    };
    assert!(e.to_string().contains("link"), "{e}");
    assert!(
        AuthStoreBackend::open_read_only(&alias, false, None).is_err(),
        "a reader through a link"
    );
    assert_eq!(
        (bytes(&f.auth), bytes(&f.quotas)),
        before,
        "a refused open changed the credentials"
    );
    // A link at the quota file's name, the auth file real: refused too.
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    AuthStore::open(&auth).unwrap().save().unwrap();
    std::os::unix::fs::symlink(&f.quotas, dir.path().join("auth.kdb.quotas")).unwrap();
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_err(),
        "quotas through a link"
    );
}

/// A second name for the credentials (a hard link) is refused: two names that later part with a rename.
#[test]
fn credentials_with_a_second_name_are_refused() {
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    AuthStore::open(&auth).unwrap().save().unwrap();
    std::fs::hard_link(&auth, dir.path().join("copy.kdb")).unwrap();
    let Err(e) = AuthStoreBackend::open(&auth, false, None) else {
        panic!("credentials with two names")
    };
    assert!(e.to_string().contains("names"), "{e}");
    std::fs::remove_file(dir.path().join("copy.kdb")).unwrap();
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_ok(),
        "the file by its one name"
    );
}

/// The read-only server's lease: shared. Readers go together; a writer waits out the last of them; a reader is
/// refused while a writer holds the credentials.
#[test]
fn readers_share_the_credentials_and_exclude_a_writer() {
    let Fixture {
        dir: _dir,
        auth,
        be: writer,
        ..
    } = fixture();
    assert!(
        AuthStoreBackend::open_read_only(&auth, false, None).is_err(),
        "a reader beside the writer"
    );
    drop(writer);
    let one = AuthStoreBackend::open_read_only(&auth, false, None).unwrap();
    let two = AuthStoreBackend::open_read_only(&auth, false, None).unwrap();
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_err(),
        "a writer beside two readers"
    );
    drop(one);
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_err(),
        "a writer beside one reader"
    );
    drop(two);
    assert!(
        AuthStoreBackend::open(&auth, false, None).is_ok(),
        "a writer once the readers are gone"
    );
}

/// A read-only server does not make the lease's marker: without it, it refuses, and leaves the directory as it
/// was.
#[test]
fn a_reader_without_the_marker_refuses_and_makes_nothing() {
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    AuthStore::open(&auth).unwrap().save().unwrap();
    let listing = || {
        let mut v: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        v.sort();
        v
    };
    let before = listing();
    let Err(e) = AuthStoreBackend::open_read_only(&auth, false, None) else {
        panic!("a reader with no marker")
    };
    assert!(e.to_string().contains("auth.kdb.lock"), "{e}");
    assert_eq!(listing(), before, "a refused reader made a file");
}

/// No auth file where the lease stands: a reader refuses at once; a writer starts with no logins and makes no
/// auth file (nothing is saved until a command writes).
#[test]
fn an_absent_auth_file_is_refused_by_a_reader_and_empty_for_a_writer() {
    let dir = TempDir::new().unwrap();
    let auth = dir.path().join("auth.kdb");
    drop(AuthStoreBackend::open(&auth, false, None).unwrap());
    assert!(!auth.exists(), "a writer's open made the auth file");
    let Err(e) = AuthStoreBackend::open_read_only(&auth, false, None) else {
        panic!("a reader with no auth file")
    };
    assert!(e.to_string().contains("no auth file"), "{e}");
    let be = AuthStoreBackend::open(&auth, false, None).unwrap();
    assert!(!be.has_tenant(tid_to_engine(TenantTenantId::from_name("acme"))));
    assert_eq!(
        be.limits(tid_to_engine(TenantTenantId::from_name("acme"))),
        TenantLimits::default()
    );
}
