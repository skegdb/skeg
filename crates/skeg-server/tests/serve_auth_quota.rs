// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Serve mode: no write of credentials or quotas, through the listener or the backend.
#![cfg(feature = "tenant-auth")]

use skeg_server::shard::ShardSet;
use skeg_server::tenant_auth::AuthStoreBackend;
use skeg_server::{QuotaAdminError, Server, TenantBackend, TenantLimits, TenantQos};
use skeg_tenant::auth::{Argon2Params, hash_password_with};
use skeg_tenant::{AuthStore, TenantId};
use skeg_vector::QuantKind;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

/// Every file under `root` and its bytes, the writer's lease `<auth>.lock` aside: a writable backend creates it,
/// empty and owner-only, which [`lease_is_all_the_open_made`] checks on its own.
fn inventory(root: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(Result::unwrap)
            .collect();
        entries.sort_by_key(std::fs::DirEntry::path);
        for entry in entries {
            let path = entry.path();
            assert!(
                !entry.file_type().unwrap().is_symlink(),
                "fixture has no symlinks"
            );
            let relative = path.strip_prefix(root).unwrap().to_owned();
            if path.extension().is_some_and(|e| e == "lock") {
                continue;
            }
            if path.is_dir() {
                out.push((relative, None));
                walk(root, &path, out);
            } else {
                out.push((relative, Some(std::fs::read(path).unwrap())));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out
}

fn auth(root: &Path) -> PathBuf {
    std::fs::create_dir(root.join("credentials")).unwrap();
    let path = root.join("credentials/auth.kdb");
    let mut store = AuthStore::open(&path).unwrap();
    let hash = hash_password_with(b"pw", Argon2Params::default()).unwrap();
    store
        .upsert("admin", TenantId::from_name("admin"), hash.clone())
        .unwrap();
    store
        .upsert("alice", TenantId::from_name("acme"), hash)
        .unwrap();
    store.save().unwrap();
    path
}

#[derive(Debug, PartialEq)]
enum Reply {
    Simple(String),
    Error(String),
    Bulk(Vec<u8>),
    Integer(i64),
    Array(Vec<Self>),
    Map(Vec<Self>),
    Null,
    Boolean(bool),
}
struct Conn {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}
impl Conn {
    fn new(addr: SocketAddr) -> Self {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        Self {
            reader: BufReader::new(stream.try_clone().unwrap()),
            stream,
        }
    }
    fn call(&mut self, args: &[&str]) -> Reply {
        write!(self.stream, "*{}\r\n", args.len()).unwrap();
        for arg in args {
            write!(self.stream, "${}\r\n{}\r\n", arg.len(), arg).unwrap();
        }
        self.stream.flush().unwrap();
        self.reply(0)
    }
    fn reply(&mut self, depth: usize) -> Reply {
        assert!(depth < 32, "fixture reply too deep");
        let mut line = String::new();
        assert!(
            self.reader.read_line(&mut line).unwrap() > 0,
            "EOF before reply"
        );
        assert!(line.ends_with("\r\n"), "reply without CRLF");
        let body = &line[1..line.len() - 2];
        match line.as_bytes()[0] {
            b'+' => Reply::Simple(body.into()),
            b'-' => Reply::Error(body.into()),
            b':' => Reply::Integer(body.parse().unwrap()),
            b'_' => Reply::Null,
            b'#' => match body {
                "t" => Reply::Boolean(true),
                "f" => Reply::Boolean(false),
                _ => panic!("invalid RESP3 boolean"),
            },
            b'$' => {
                let n: i64 = body.parse().unwrap();
                if n == -1 {
                    return Reply::Null;
                }
                assert!((0..=65536).contains(&n));
                let mut bytes = vec![0; n as usize];
                self.reader.read_exact(&mut bytes).unwrap();
                let mut crlf = [0; 2];
                self.reader.read_exact(&mut crlf).unwrap();
                assert_eq!(&crlf, b"\r\n");
                Reply::Bulk(bytes)
            }
            marker @ (b'*' | b'%') => {
                let n: usize = body.parse().unwrap();
                assert!(n <= 1024);
                let count = if marker == b'%' { n * 2 } else { n };
                let items = (0..count).map(|_| self.reply(depth + 1)).collect();
                if marker == b'%' {
                    Reply::Map(items)
                } else {
                    Reply::Array(items)
                }
            }
            _ => panic!("unexpected reply {line:?}"),
        }
    }
    fn login(&mut self, user: &str) {
        let reply = self.call(&["HELLO", "3", "AUTH", user, "pw"]);
        assert!(
            matches!(reply, Reply::Map(_)),
            "authenticated HELLO must succeed: {reply:?}"
        );
    }
}

async fn fixture(root: &Path) -> PathBuf {
    let path = auth(root);
    let set =
        ShardSet::open_mode_with_workers(&root.join("data"), 1, false, QuantKind::Int8, 1).unwrap();
    set.shutdown().await.unwrap();
    let backend = AuthStoreBackend::open(&path, true, Some("admin")).unwrap();
    let target = backend.resolve_tenant("acme").unwrap();
    backend
        .set_limits(
            target,
            TenantLimits {
                max_vectors: Some(17),
                max_disk_bytes: Some(65536),
            },
        )
        .unwrap();
    path
}

// Observe the actual extension boundary. A serve-only handler guard must
// reject before invoking mutators even on a custom backend mounted by API.
struct ObservedBackend {
    inner: Arc<AuthStoreBackend>,
    mutations: AtomicUsize,
}
impl TenantBackend for ObservedBackend {
    fn verify_login(&self, user: &str, password: &[u8]) -> Option<skeg_server::TenantId> {
        self.inner.verify_login(user, password)
    }
    fn has_tenant(&self, id: skeg_server::TenantId) -> bool {
        self.inner.has_tenant(id)
    }
    fn is_admin(&self, id: skeg_server::TenantId) -> bool {
        self.inner.is_admin(id)
    }
    fn resolve_tenant(&self, name: &str) -> Option<skeg_server::TenantId> {
        self.inner.resolve_tenant(name)
    }
    fn limits(&self, id: skeg_server::TenantId) -> TenantLimits {
        self.inner.limits(id)
    }
    fn set_limits(
        &self,
        id: skeg_server::TenantId,
        limits: TenantLimits,
    ) -> Result<(), QuotaAdminError> {
        self.mutations.fetch_add(1, Ordering::SeqCst);
        self.inner.set_limits(id, limits)
    }
    fn remove_tenant(&self, id: skeg_server::TenantId) -> Result<u64, QuotaAdminError> {
        self.mutations.fetch_add(1, Ordering::SeqCst);
        self.inner.remove_tenant(id)
    }
    fn set_qos(&self, id: skeg_server::TenantId, qos: TenantQos) -> Result<(), QuotaAdminError> {
        self.mutations.fetch_add(1, Ordering::SeqCst);
        self.inner.set_qos(id, qos)
    }
}

/// The authentication workers are the process's, not one server's: two of
/// these logins at once can find them busy. One login scenario at a time.
static LOGINS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn mutation_is_refused(command: &'static [&'static str]) {
    let _one_at_a_time = LOGINS.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path()).await;
    let before = inventory(dir.path());
    // Uses the current public constructor deliberately: catches a guard added
    // only to the CLI, and proves custom/server admission must be checked too.
    let backend = AuthStoreBackend::open(&path, true, Some("admin")).unwrap();
    let target = backend.resolve_tenant("acme").unwrap();
    let original = backend.limits(target);
    let observed = Arc::new(ObservedBackend {
        inner: backend.clone(),
        mutations: AtomicUsize::new(0),
    });
    let server = Server::bind_serve_full_mmap(
        "127.0.0.1:0",
        &dir.path().join("data"),
        QuantKind::Int8,
        1,
        false,
        false,
    )
    .await
    .unwrap()
    .with_tenant_backend(observed.clone());
    let addr = server.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let mut task = tokio::spawn(server.run_resp3_until(async {
        let _ = stopped.await;
        Ok(())
    }));
    let result = tokio::task::spawn_blocking(move || {
        let mut conn = Conn::new(addr);
        conn.login("admin");
        let quota_before = conn.call(&["SKEG.QUOTA.GET", "acme"]);
        assert_eq!(
            quota_before,
            Reply::Array(vec![
                Reply::Bulk(b"17".to_vec()),
                Reply::Bulk(b"65536".to_vec())
            ])
        );
        let answer = conn.call(command);
        // Read again even when the mutation unexpectedly succeeds: the caller
        // below checks RAM and persistent data after the server is drained.
        let quota_after = conn.call(&["SKEG.QUOTA.GET", "acme"]);
        (answer, quota_after)
    })
    .await;
    let _ = stop.send(());
    let shutdown = tokio::time::timeout(Duration::from_secs(20), &mut task).await;
    if shutdown.is_err() {
        task.abort();
        let _ = task.await;
        panic!("listener did not drain in 20 seconds");
    }
    assert!(
        matches!(shutdown, Ok(Ok(Ok(())))),
        "listener did not drain: {shutdown:?}"
    );
    let (answer, quota_after) = result.expect("wire probe panicked");
    assert!(
        matches!(&answer, Reply::Error(text) if text.contains("read-only")),
        "mutation was not refused as read-only: {answer:?}"
    );
    assert_eq!(
        observed.mutations.load(Ordering::SeqCst),
        0,
        "serve invoked a backend mutator"
    );
    assert_eq!(
        backend.limits(target),
        original,
        "refused mutation changed in-memory quotas"
    );
    assert!(
        backend.verify_login("alice", b"pw").is_some(),
        "refused mutation removed a login"
    );
    assert_eq!(
        quota_after,
        Reply::Array(vec![
            Reply::Bulk(b"17".to_vec()),
            Reply::Bulk(b"65536".to_vec())
        ])
    );
    assert!(
        inventory(dir.path()) == before,
        "serve changed data or external credential files"
    );
    drop(observed);
    drop(backend);
    let reopened = AuthStoreBackend::open(&path, true, Some("admin")).unwrap();
    assert!(
        reopened.verify_login("alice", b"pw").is_some(),
        "login lost after reopen"
    );
    assert_eq!(
        reopened.limits(target),
        original,
        "quotas changed after reopen"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_quota_set_changes_neither_ram_nor_external_files() {
    mutation_is_refused(&["SKEG.QUOTA.SET", "acme", "1", "2"]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_tenant_delete_preserves_credentials_and_limits() {
    mutation_is_refused(&["SKEG.TENANT.DELETE", "acme"]).await;
}

#[test]
fn opening_auth_without_a_quota_sidecar_creates_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = auth(dir.path());
    let before = inventory(dir.path());
    let backend = AuthStoreBackend::open(&path, true, Some("admin")).unwrap();
    let target = backend.resolve_tenant("acme").unwrap();
    assert_eq!(backend.limits(target), TenantLimits::default());
    drop(backend);
    assert!(
        inventory(dir.path()) == before,
        "opening created a quota sidecar or temporary file"
    );
    lease_is_all_the_open_made(&path);
}

/// The writer's lease beside `auth`: there, empty, owner-only.
fn lease_is_all_the_open_made(auth: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let lease = auth.with_file_name("auth.kdb.lock");
    let m = std::fs::symlink_metadata(&lease).expect("the writer's lease");
    assert!(
        m.is_file() && m.len() == 0,
        "{} not an empty file",
        lease.display()
    );
    assert_eq!(
        m.permissions().mode() & 0o777,
        0o600,
        "{} mode",
        lease.display()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_qos_set_does_not_invoke_a_custom_backend_mutator() {
    mutation_is_refused(&["SKEG.QOS.SET", "acme", "1", "2", "3"]).await;
}
