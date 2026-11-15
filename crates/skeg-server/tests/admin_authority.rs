// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Admin commands need a verified login and an admin tenant together: a
//! lenient backend that would call the anonymous tenant an admin must still
//! not let a connection that never signed in run them.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use skeg_server::{
    AnonymousPolicy, QuotaAdminError, Server, TenantBackend, TenantId, TenantLimits, TenantQos,
};

/// A backend whose admin check answers yes for every tenant, the anonymous
/// one included: the server must not take that as the login it never saw.
struct EveryoneAdmin;

impl TenantBackend for EveryoneAdmin {
    fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
        None
    }
    fn has_tenant(&self, _: TenantId) -> bool {
        true
    }
    fn anonymous_policy(&self) -> AnonymousPolicy {
        AnonymousPolicy::Lenient
    }
    fn is_admin(&self, _: TenantId) -> bool {
        true
    }
    fn tenant_id_of(&self, _: &str) -> Option<TenantId> {
        Some(TenantId::from_bytes([7; 16]))
    }
}

fn command(args: &[&str]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend(format!("${}\r\n{a}\r\n", a.len()).into_bytes());
    }
    out
}

fn reply(s: &mut TcpStream, buf: &mut Vec<u8>) -> skeg_resp3::Frame {
    loop {
        if let Ok(Some((f, used))) = skeg_resp3::parse_frame(buf) {
            buf.drain(..used);
            return f;
        }
        let mut b = [0u8; 4096];
        let n = s.read(&mut b).expect("a reply");
        assert!(n > 0, "the server closed the connection");
        buf.extend_from_slice(&b[..n]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_admin_command_needs_a_verified_login() {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap()
        .with_tenant_backend(Arc::new(EveryoneAdmin));
    let addr = server.local_addr().unwrap();
    let (stop, rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        let _ = server
            .run_resp3_until_with_timeout(
                async move {
                    let _ = rx.await;
                    Ok(())
                },
                Duration::from_millis(0),
            )
            .await;
    });
    let replies = tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut buf = Vec::new();
        s.write_all(&command(&["HELLO", "3"])).unwrap();
        let hello = reply(&mut s, &mut buf);
        let mut out = vec![format!("{hello:?}")];
        for args in [
            &["SKEG.QUOTA.GET", "acme"][..],
            &["SKEG.QUOTA.SET", "acme", "1", "1"],
            &["SKEG.TENANT.ERASE", "acme"],
        ] {
            s.write_all(&command(args)).unwrap();
            out.push(format!("{:?}", reply(&mut s, &mut buf)));
        }
        out
    })
    .await
    .unwrap();
    assert!(
        replies[0].starts_with("Map"),
        "the anonymous HELLO on a lenient server: {}",
        replies[0]
    );
    for r in &replies[1..] {
        assert!(
            r.contains("admin privileges required"),
            "an admin command ran without a verified login: {r}"
        );
    }
    let _ = stop.send(());
    let _ = task.await;
}

fn acme() -> TenantId {
    TenantId::from_bytes([1; 16])
}

fn root() -> TenantId {
    TenantId::from_bytes([2; 16])
}

/// `acme` is a plain tenant, `root` the admin; the admin check answers yes
/// for every id but acme's, so an anonymous connection that reached it would
/// pass. Every write the admin commands make is counted.
struct Staff {
    policy: AnonymousPolicy,
    writes: AtomicUsize,
}

impl TenantBackend for Staff {
    fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
        match (user, password) {
            ("acme", b"pw") => Some(acme()),
            ("root", b"pw") => Some(root()),
            _ => None,
        }
    }
    fn has_tenant(&self, _: TenantId) -> bool {
        true
    }
    fn anonymous_policy(&self) -> AnonymousPolicy {
        self.policy
    }
    fn is_admin(&self, t: TenantId) -> bool {
        t != acme()
    }
    fn resolve_tenant(&self, name: &str) -> Option<TenantId> {
        (name == "acme").then(acme)
    }
    fn set_limits(&self, _: TenantId, _: TenantLimits) -> Result<(), QuotaAdminError> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn supports_qos(&self) -> bool {
        true
    }
    fn set_qos(&self, _: TenantId, _: TenantQos) -> Result<(), QuotaAdminError> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn remove_tenant(&self, _: TenantId) -> Result<u64, QuotaAdminError> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        Ok(1)
    }
}

const READS: [&[&str]; 2] = [&["SKEG.QUOTA.GET", "acme"], &["SKEG.QOS.GET", "acme"]];
const WRITES: [&[&str]; 4] = [
    &["SKEG.QUOTA.SET", "acme", "1", "1"],
    &["SKEG.QOS.SET", "acme", "1", "1", "1"],
    &["SKEG.TENANT.ERASE", "acme"],
    &["SKEG.TENANT.DELETE", "acme"],
];

/// One connection: an optional login, then each command; the replies, the
/// login's first.
fn session(addr: std::net::SocketAddr, login: Option<&str>, commands: &[&[&str]]) -> Vec<String> {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut buf = Vec::new();
    let hello = match login {
        Some(user) => command(&["HELLO", "3", "AUTH", user, "pw"]),
        None => command(&["HELLO", "3"]),
    };
    s.write_all(&hello).unwrap();
    let mut out = vec![format!("{:?}", reply(&mut s, &mut buf))];
    for args in commands {
        s.write_all(&command(args)).unwrap();
        out.push(format!("{:?}", reply(&mut s, &mut buf)));
    }
    out
}

/// Anonymous, tenant and admin callers on a lenient and on a strict server:
/// only the verified admin runs an admin command, and a refused one changes
/// nothing, neither the backend's store nor acme's data.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_verified_admin_runs_admin_commands() {
    for policy in [AnonymousPolicy::Lenient, AnonymousPolicy::Strict] {
        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(Staff {
            policy,
            writes: AtomicUsize::new(0),
        });
        let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
            .await
            .unwrap()
            .with_tenant_backend(backend.clone());
        let addr = server.local_addr().unwrap();
        let (stop, rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(server.run_resp3_until_with_timeout(
            async move {
                let _ = rx.await;
                Ok(())
            },
            // This test asserts a clean stop, and its last session may still be closing.
            Duration::from_secs(5),
        ));
        let anonymous_refusal = match policy {
            AnonymousPolicy::Lenient => "admin privileges required",
            AnonymousPolicy::Strict => "NOAUTH",
        };
        let all: Vec<&[&str]> = READS.iter().chain(WRITES.iter()).copied().collect();
        let (kept, admin) = tokio::task::spawn_blocking(move || {
            let set = session(addr, Some("acme"), &[&["SET", "k", "kept-value"]]);
            assert!(set[1].contains("OK"), "{policy:?}: acme's SET: {set:?}");
            for (who, login, refusal) in [
                ("anonymous", None, anonymous_refusal),
                ("tenant", Some("acme"), "admin privileges required"),
            ] {
                let replies = session(addr, login, &all);
                for (args, r) in all.iter().zip(&replies[1..]) {
                    assert!(
                        r.contains(refusal),
                        "{policy:?}: the {who} ran {args:?}: {r}"
                    );
                }
            }
            let kept = session(addr, Some("acme"), &[&["GET", "k"]]);
            (
                kept,
                session(
                    addr,
                    Some("root"),
                    &[READS[0], READS[1], WRITES[0], WRITES[1]],
                ),
            )
        })
        .await
        .unwrap();
        assert!(
            kept[1].contains("kept-value"),
            "{policy:?}: a refused admin command erased acme's data: {kept:?}"
        );
        for r in &admin[1..] {
            assert!(
                !r.contains("Error"),
                "{policy:?}: the verified admin was refused: {admin:?}"
            );
        }
        assert_eq!(
            backend.writes.load(Ordering::SeqCst),
            2,
            "{policy:?}: only the admin's two writes reach the store"
        );
        let _ = stop.send(());
        task.await.unwrap().unwrap();
    }
}
