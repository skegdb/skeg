// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Unauthenticated connections to a strict backend, on real RESP3 listeners:
//! a cap over all of them and one per peer address, a place taken at accept
//! before the connection's task runs, given back once at the first
//! successful login or at the connection's end, whichever comes first.
//!
//! Each scenario has its own listener and so its own places; the password
//! slots are the process's, so the scenarios that verify take `SERIAL`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use skeg_server::memory::{Headroom, MemoryGovernor, MemorySource};
use skeg_server::{
    AnonymousPolicy, IngressBudget, PreAuthConnections, Server, TenantBackend, TenantId,
};

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Verifies `right`, parked while `released` is false.
struct Strict {
    inside: AtomicUsize,
    released: AtomicBool,
}

impl TenantBackend for Strict {
    fn verify_login(&self, _user: &str, password: &[u8]) -> Option<TenantId> {
        self.inside.fetch_add(1, Ordering::SeqCst);
        let give_up = Instant::now() + Duration::from_secs(10);
        while !self.released.load(Ordering::Acquire) && Instant::now() < give_up {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.inside.fetch_sub(1, Ordering::SeqCst);
        (password == b"right").then(|| TenantId::from_bytes([7; 16]))
    }
    fn login_memory_bytes(&self, _user: &str) -> u64 {
        1 << 20
    }
    fn has_tenant(&self, _: TenantId) -> bool {
        true
    }
    fn anonymous_policy(&self) -> AnonymousPolicy {
        AnonymousPolicy::Strict
    }
}

fn strict(released: bool) -> Arc<Strict> {
    Arc::new(Strict {
        inside: AtomicUsize::new(0),
        released: AtomicBool::new(released),
    })
}

/// Releases parked verifications when the test ends, failed or not.
struct Release(Arc<Strict>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.released.store(true, Ordering::Release);
    }
}

struct Running {
    addr: SocketAddr,
    places: PreAuthConnections,
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

impl Running {
    async fn stop(self) {
        let _ = self.stop.send(());
        let _ = self.task.await;
    }
}

async fn listener(
    bind: &str,
    backend: Arc<Strict>,
    global: usize,
    per_source: usize,
    pre_auth: Duration,
    ingress: Option<Arc<IngressBudget>>,
) -> Running {
    listener_limits(
        bind,
        backend,
        32,
        Some((global, per_source)),
        pre_auth,
        ingress,
    )
    .await
}

/// `limits` `None`: the ones derived from `connections`.
async fn listener_limits(
    bind: &str,
    backend: Arc<Strict>,
    connections: usize,
    limits: Option<(usize, usize)>,
    pre_auth: Duration,
    ingress: Option<Arc<IngressBudget>>,
) -> Running {
    let dir = tempfile::tempdir().unwrap();
    let mut server = Server::bind_with_shards(bind, dir.path(), 1, 0)
        .await
        .unwrap()
        .with_tenant_backend(backend)
        .with_max_connections(connections)
        .with_pre_auth_deadline(pre_auth);
    if let Some((global, per_source)) = limits {
        server = server.with_pre_auth_limits(global, per_source);
    }
    if let Some(i) = ingress {
        server = server.with_ingress_budget(i);
    }
    let addr = server.local_addr().unwrap();
    let places = server.pre_auth_connections();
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
    Running {
        addr,
        places,
        stop,
        task,
        _dir: dir,
    }
}

const LONG: Duration = Duration::from_secs(10);

fn command(args: &[&str]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend(format!("${}\r\n{a}\r\n", a.len()).into_bytes());
    }
    out
}

/// A connection to the listener's port at `ip`.
fn connect(ip: &str, port: u16) -> TcpStream {
    TcpStream::connect(SocketAddr::new(ip.parse().unwrap(), port)).unwrap()
}

/// The first line the server sends on `s` within `within`, "" if none.
fn line(s: &mut TcpStream, within: Duration) -> String {
    s.set_read_timeout(Some(within)).unwrap();
    let mut buf = [0u8; 512];
    let n = s.read(&mut buf).unwrap_or(0);
    String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_owned()
}

fn wait(what: &str, until: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !until() {
        assert!(Instant::now() < deadline, "never: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn counts(p: &PreAuthConnections) -> (usize, usize) {
    (p.held(), p.sources())
}

/// The contract's refusal: a NOAUTH line, best effort, then the close.
const REFUSED: &str = "-NOAUTH too many unauthenticated connections";

/// A source at its cap is refused while another passes, as long as
/// the global cap has room; then the global cap refuses every source. IPv4
/// and IPv4-mapped IPv6 from one host are one source.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_saturated_source_is_refused_while_another_passes() {
    let server = listener("[::]:0", strict(true), 3, 2, LONG, None).await;
    let (port, places) = (server.addr.port(), server.places.clone());
    tokio::task::spawn_blocking(move || {
        let a = [
            connect("127.0.0.1", port),
            connect("::ffff:127.0.0.1", port),
        ];
        wait("two places at one source", || counts(&places) == (2, 1));
        let mut third = connect("127.0.0.1", port);
        let refused = line(&mut third, Duration::from_secs(5));
        assert!(
            refused.starts_with(REFUSED) && refused.contains("from this address"),
            "a third from a full source: {refused:?}"
        );
        let b = connect("::1", port);
        wait("another source passes", || counts(&places) == (3, 2));
        let mut over = connect("::1", port);
        let refused = line(&mut over, Duration::from_secs(5));
        assert!(
            refused.starts_with(REFUSED) && !refused.contains("from this address"),
            "past the global cap: {refused:?}"
        );
        assert_eq!(counts(&places), (3, 2), "a refusal took a place");
        drop((a, b, third, over));
        wait("all places back", || counts(&places) == (0, 0));
    })
    .await
    .unwrap();
    server.stop().await;
}

/// The source is the accepted peer's address: what the client sends
/// once connected, a name or a claimed origin, does not move it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nothing_the_client_sends_moves_its_source() {
    let server = listener("127.0.0.1:0", strict(true), 4, 1, LONG, None).await;
    let (port, places) = (server.addr.port(), server.places.clone());
    tokio::task::spawn_blocking(move || {
        let mut first = connect("127.0.0.1", port);
        first
            .write_all(&command(&["HELLO", "3", "SETNAME", "from-10.9.9.9"]))
            .unwrap();
        first
            .write_all(&command(&["CLIENT", "SETNAME", "10.9.9.9"]))
            .unwrap();
        let _ = line(&mut first, Duration::from_secs(5));
        wait("one place", || counts(&places) == (1, 1));
        let mut second = connect("127.0.0.1", port);
        let refused = line(&mut second, Duration::from_secs(5));
        assert!(
            refused.starts_with(REFUSED),
            "the first connection's words moved its source: {refused:?}"
        );
        drop((first, second));
        wait("all places back", || counts(&places) == (0, 0));
    })
    .await
    .unwrap();
    server.stop().await;
}

/// The place is taken at accept, before the connection's task runs: a
/// task held at its start already holds it, and gives it back once released
/// and closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_place_is_taken_before_the_connection_s_task_runs() {
    use skeg_server::failpoint::{
        PlacementFailpoint::ConnectionStarting, arm_gate_at, release_gate_at, wait_reached,
    };
    let server = listener("127.0.0.1:0", strict(true), 4, 1, LONG, None).await;
    let (port, places, key) = (
        server.addr.port(),
        server.places.clone(),
        server.addr.port().to_string(),
    );
    arm_gate_at(ConnectionStarting, &key);
    let first = tokio::task::spawn_blocking(move || connect("127.0.0.1", port))
        .await
        .unwrap();
    wait_reached(ConnectionStarting, &key).await;
    assert_eq!(
        counts(&places),
        (1, 1),
        "a connection whose task has not run holds no place"
    );
    let refused = tokio::task::spawn_blocking(move || {
        line(&mut connect("127.0.0.1", port), Duration::from_secs(5))
    })
    .await
    .unwrap();
    assert!(
        refused.starts_with(REFUSED),
        "a second while the first's task waits: {refused:?}"
    );
    release_gate_at(ConnectionStarting, &key);
    drop(first);
    let p = places.clone();
    tokio::task::spawn_blocking(move || wait("the place back", || counts(&p) == (0, 0)))
        .await
        .unwrap();
    server.stop().await;
}

/// Only the first successful login gives the place back: a failed one
/// keeps it, and a later login, right or wrong, neither takes nor gives back
/// a place, nor does the signed-in session's end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_the_first_successful_login_gives_the_place_back() {
    let _serial = SERIAL.lock().await;
    let server = listener("127.0.0.1:0", strict(true), 1, 1, LONG, None).await;
    let (port, places) = (server.addr.port(), server.places.clone());
    tokio::task::spawn_blocking(move || {
        let mut a = connect("127.0.0.1", port);
        wait("a holds a place", || counts(&places) == (1, 1));
        a.write_all(&command(&["HELLO", "3", "AUTH", "u", "wrong"]))
            .unwrap();
        let wrong = line(&mut a, Duration::from_secs(5));
        assert!(wrong.starts_with("-WRONGPASS"), "{wrong:?}");
        assert_eq!(
            counts(&places),
            (1, 1),
            "a failed login gave the place back"
        );
        a.write_all(&command(&["HELLO", "3", "AUTH", "u", "right"]))
            .unwrap();
        assert!(
            line(&mut a, Duration::from_secs(5)).starts_with('%'),
            "a's login"
        );
        wait("the first sign-in gives it back", || {
            counts(&places) == (0, 0)
        });
        let b = connect("127.0.0.1", port);
        wait("b takes the place", || counts(&places) == (1, 1));
        for password in ["right", "wrong"] {
            a.write_all(&command(&["HELLO", "3", "AUTH", "u", password]))
                .unwrap();
            let _ = line(&mut a, Duration::from_secs(5));
            assert_eq!(
                counts(&places),
                (1, 1),
                "a's later login ({password}) moved a place"
            );
        }
        drop(a);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            counts(&places),
            (1, 1),
            "the signed-in session's end gave back b's place"
        );
        drop(b);
        wait("b's place back", || counts(&places) == (0, 0));
    })
    .await
    .unwrap();
    server.stop().await;
}

/// A disconnect, the pre-auth deadline and a reconnect storm each give
/// every place back; nothing is left in the table.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnects_deadlines_and_reconnects_leave_nothing_behind() {
    let server = listener(
        "127.0.0.1:0",
        strict(true),
        2,
        2,
        Duration::from_millis(300),
        None,
    )
    .await;
    let (port, places) = (server.addr.port(), server.places.clone());
    tokio::task::spawn_blocking(move || {
        let gone = connect("127.0.0.1", port);
        wait("one place", || counts(&places) == (1, 1));
        drop(gone);
        wait("the disconnect gives it back", || counts(&places) == (0, 0));

        let mut mute = connect("127.0.0.1", port);
        wait("one place", || counts(&places) == (1, 1));
        assert_eq!(
            line(&mut mute, Duration::from_secs(5)),
            "",
            "the deadline closes without a word or the socket stayed open"
        );
        wait("the deadline gives it back", || counts(&places) == (0, 0));

        for _ in 0..200 {
            drop(connect("127.0.0.1", port));
        }
        wait("reconnects leave nothing", || counts(&places) == (0, 0));
    })
    .await
    .unwrap();
    server.stop().await;
}

/// Shutdown, with places held by silent connections and by one whose
/// login is verifying: every place comes back once the server has stopped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_gives_every_place_back() {
    let _serial = SERIAL.lock().await;
    let backend = strict(false);
    let _release = Release(Arc::clone(&backend));
    let server = listener("127.0.0.1:0", Arc::clone(&backend), 4, 4, LONG, None).await;
    let (port, places) = (server.addr.port(), server.places.clone());
    let p = places.clone();
    let held = tokio::task::spawn_blocking(move || {
        let mut verifying = connect("127.0.0.1", port);
        verifying
            .write_all(&command(&["HELLO", "3", "AUTH", "u", "right"]))
            .unwrap();
        wait("the login verifies", || {
            backend.inside.load(Ordering::SeqCst) == 1
        });
        let mute = [connect("127.0.0.1", port), connect("127.0.0.1", port)];
        wait("three places", || counts(&p) == (3, 1));
        (verifying, mute)
    })
    .await
    .unwrap();
    server.stop().await;
    assert_eq!(counts(&places), (0, 0), "a place outlived its server");
    drop(held);
}

#[derive(Debug)]
struct Fixed(Headroom);

impl MemorySource for Fixed {
    fn headroom(&self) -> Headroom {
        self.0
    }
}

/// A connection refused before its task, here by the ingress budget,
/// takes no place.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_connection_refused_at_accept_takes_no_place() {
    let governor = Arc::new(
        MemoryGovernor::new(Arc::new(Fixed(Headroom::Known(1 << 30))), None, Some(0)).unwrap(),
    );
    let ingress = Arc::new(IngressBudget::new(
        governor,
        None,
        Some(1),
        Some(Duration::ZERO),
        u64::from(u32::MAX),
    ));
    let server = listener("127.0.0.1:0", strict(true), 1, 1, LONG, Some(ingress)).await;
    let (port, places) = (server.addr.port(), server.places.clone());
    tokio::task::spawn_blocking(move || {
        for _ in 0..3 {
            let mut s = connect("127.0.0.1", port);
            let refused = line(&mut s, Duration::from_secs(5));
            assert!(
                refused.starts_with('-') && !refused.starts_with(REFUSED),
                "not an ingress refusal: {refused:?}"
            );
            assert_eq!(
                counts(&places),
                (0, 0),
                "a connection refused at accept holds a place"
            );
        }
    })
    .await
    .unwrap();
    server.stop().await;
}

/// C, defaults: none given, half the connections over all sources and at
/// most 16 from one. With 40 connections: 16 from one address, then 4 from
/// another, then nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_derived_limits_are_half_the_connections_and_sixteen_per_source() {
    let server = listener_limits("[::]:0", strict(true), 40, None, LONG, None).await;
    let (port, places) = (server.addr.port(), server.places.clone());
    tokio::task::spawn_blocking(move || {
        let one: Vec<_> = (0..16).map(|_| connect("127.0.0.1", port)).collect();
        wait("16 from one address", || counts(&places) == (16, 1));
        let refused = line(&mut connect("127.0.0.1", port), Duration::from_secs(5));
        assert!(
            refused.starts_with(REFUSED) && refused.contains("from this address"),
            "a 17th from one address: {refused:?}"
        );
        let other: Vec<_> = (0..4).map(|_| connect("::1", port)).collect();
        wait("20 in all", || counts(&places) == (20, 2));
        let refused = line(&mut connect("::1", port), Duration::from_secs(5));
        assert!(
            refused.starts_with(REFUSED) && !refused.contains("from this address"),
            "a 21st: {refused:?}"
        );
        drop((one, other));
        wait("all places back", || counts(&places) == (0, 0));
    })
    .await
    .unwrap();
    server.stop().await;
}
