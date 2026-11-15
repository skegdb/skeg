// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Password verification on real RESP3 listeners: the password slots are the
//! process's, not a listener's, and a login whose caller went away keeps its
//! slot and its memory until the verification ends, and reaches no other
//! session when it does.
//!
//! One process-wide pool is under test, so every scenario takes `SERIAL`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use skeg_server::memory::MemoryGovernor;
use skeg_server::{AnonymousPolicy, Server, TenantBackend, TenantId};

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The password slots the process grants. The listener must not grant more.
const SLOTS: usize = 2;
/// What one login is admitted for.
const LOGIN_BYTES: u64 = 4 << 20;

/// Parks every verification until released, counting how many run at once.
struct Parked {
    inside: AtomicUsize,
    most: AtomicUsize,
    released: AtomicBool,
}

impl TenantBackend for Parked {
    fn verify_login(&self, _user: &str, password: &[u8]) -> Option<TenantId> {
        let now = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        while !self.released.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.inside.fetch_sub(1, Ordering::SeqCst);
        (password == b"right").then(|| TenantId::from_bytes([7; 16]))
    }
    fn login_memory_bytes(&self, _user: &str) -> u64 {
        LOGIN_BYTES
    }
    fn has_tenant(&self, _: TenantId) -> bool {
        true
    }
    fn anonymous_policy(&self) -> AnonymousPolicy {
        AnonymousPolicy::Strict
    }
}

fn parked() -> Arc<Parked> {
    Arc::new(Parked {
        inside: AtomicUsize::new(0),
        most: AtomicUsize::new(0),
        released: AtomicBool::new(false),
    })
}

/// Releases the parked verifications when the test ends, failed or not: the
/// runtime waits for its blocking threads, so a failed assertion would
/// otherwise hang the test instead of reporting.
struct Release(Arc<Parked>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.released.store(true, Ordering::Release);
    }
}

struct Running {
    addr: SocketAddr,
    memory: Arc<MemoryGovernor>,
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

async fn listener(backend: Arc<Parked>) -> Running {
    listener_with(backend, 32, skeg_server::DEFAULT_PRE_AUTH_DEADLINE).await
}

async fn listener_with(backend: Arc<Parked>, connections: usize, pre_auth: Duration) -> Running {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap()
        .with_tenant_backend(backend)
        .with_max_connections(connections)
        .with_pre_auth_deadline(pre_auth);
    let addr = server.local_addr().unwrap();
    let memory = Arc::clone(server.shards().memory());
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
        memory,
        stop,
        task,
        _dir: dir,
    }
}

fn command(args: &[&str]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend(format!("${}\r\n{a}\r\n", a.len()).into_bytes());
    }
    out
}

fn login(addr: SocketAddr, password: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(&command(&["HELLO", "3", "AUTH", "u", password]))
        .unwrap();
    s
}

/// The first line of the next answer on `s`.
fn answer(s: &mut TcpStream) -> String {
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut buf = [0u8; 512];
    let n = s.read(&mut buf).unwrap_or(0);
    String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_owned()
}

/// How long a judge reads one stream, in all, and how many bytes: a peer
/// that keeps sending cannot hold it longer.
const JUDGE: Duration = Duration::from_secs(5);
const JUDGE_BYTES: usize = 1 << 20;

/// The next bytes on `s` within the judge's deadline: `None` once it is
/// closed, or its time or byte allowance is spent.
fn read_judged(
    s: &mut TcpStream,
    deadline: Instant,
    read: &mut usize,
    buf: &mut [u8],
) -> Option<Result<usize, std::io::Error>> {
    let left = deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())?;
    if *read > JUDGE_BYTES {
        return None;
    }
    s.set_read_timeout(Some(left)).unwrap();
    let r = s.read(buf);
    if let Ok(n) = r {
        *read += n;
    }
    Some(r)
}

/// Whether the server closed `s` within the judge's deadline.
fn closed(s: &mut TcpStream) -> bool {
    let (deadline, mut read, mut buf) = (Instant::now() + JUDGE, 0, [0u8; 512]);
    loop {
        match read_judged(s, deadline, &mut read, &mut buf) {
            Some(Ok(0)) => return true,
            Some(Ok(_)) => {}
            Some(Err(e)) => return e.kind() == std::io::ErrorKind::ConnectionReset,
            None => return false,
        }
    }
}

/// The first whole RESP3 frame on `s` that `wanted` accepts, decoded past
/// whatever came before it; `None` if `s` closes first or the judge's
/// deadline or byte allowance is spent.
fn frame(
    s: &mut TcpStream,
    decoder: &mut skeg_resp3::FrameDecoder,
    wanted: impl Fn(&skeg_resp3::Frame) -> bool,
) -> Option<skeg_resp3::Frame> {
    let (deadline, mut read, mut buf) = (Instant::now() + JUDGE, 0, [0u8; 512]);
    loop {
        while let Some(f) = decoder.decode().expect("a RESP3 reply") {
            if wanted(&f) {
                return Some(f);
            }
        }
        match read_judged(s, deadline, &mut read, &mut buf) {
            Some(Ok(n)) if n > 0 => decoder.feed(&buf[..n]),
            _ => return None,
        }
    }
}

/// The pre-auth deadline of the listeners that test it.
const PRE_AUTH: Duration = Duration::from_millis(300);

fn wait(what: &str, until: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !until() {
        assert!(Instant::now() < deadline, "never: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Two listeners in one process share its password slots: with both
/// taken by logins whose clients then disconnected, a storm of new logins on
/// either listener is answered busy, once its wait for a slot ends, without
/// reaching the backend. Listener a
/// is then stopped, which cancels its connection mid-verification: b still
/// answers busy, and a's login memory stays held. Slots and memory come back
/// when the parked verifications end, and a login goes through then.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn password_slots_are_the_process_s_and_outlast_their_callers() {
    let _serial = SERIAL.lock().await;
    let backend = parked();
    let _release = Release(Arc::clone(&backend));
    let (a, b) = (
        listener(Arc::clone(&backend)).await,
        listener(Arc::clone(&backend)).await,
    );
    let (rest_a, rest_b) = (a.memory.reserved_bytes(), b.memory.reserved_bytes());

    let (addr_a, addr_b) = (a.addr, b.addr);
    let backend_ = Arc::clone(&backend);
    let (most, storm) = tokio::task::spawn_blocking(move || {
        // One login parked on each listener, then both callers gone.
        let first = (login(addr_a, "right"), login(addr_b, "right"));
        wait("both slots taken", || {
            backend_.inside.load(Ordering::SeqCst) == SLOTS
        });
        drop(first);
        std::thread::sleep(Duration::from_millis(50));
        let storm: Vec<String> = (0..8)
            .map(|i| {
                let mut s = login(if i % 2 == 0 { addr_a } else { addr_b }, "right");
                answer(&mut s)
            })
            .collect();
        (backend_.most.load(Ordering::SeqCst), storm)
    })
    .await
    .unwrap();
    assert_eq!(
        most, SLOTS,
        "a login reached the backend past the process's slots"
    );
    for (i, line) in storm.iter().enumerate() {
        assert!(
            line.starts_with("-BACKPRESSURE authentication workers busy"),
            "storm login {i}: {line:?}"
        );
    }
    // The parked connection also keeps its own session memory, hence `>=`.
    assert!(
        a.memory.reserved_bytes() >= rest_a + LOGIN_BYTES,
        "listener a's parked login gave its memory back"
    );
    assert!(
        b.memory.reserved_bytes() >= rest_b + LOGIN_BYTES,
        "listener b's parked login gave its memory back"
    );

    // Stopping a cancels its connection task while its verification runs.
    let Running {
        memory: memory_a,
        stop,
        task,
        _dir: dir_a,
        ..
    } = a;
    let _ = stop.send(());
    let _ = task.await;
    let late = tokio::task::spawn_blocking(move || {
        let mut s = login(addr_b, "right");
        answer(&mut s)
    })
    .await
    .unwrap();
    assert!(
        late.starts_with("-BACKPRESSURE authentication workers busy"),
        "after a stopped: {late:?}"
    );
    assert_eq!(
        backend.most.load(Ordering::SeqCst),
        SLOTS,
        "a stopped listener's slot was handed out again"
    );
    assert!(
        memory_a.reserved_bytes() >= rest_a + LOGIN_BYTES,
        "a cancelled login gave its memory back while verifying"
    );

    backend.released.store(true, Ordering::Release);
    let backend_ = Arc::clone(&backend);
    let memory_b = Arc::clone(&b.memory);
    let after = tokio::task::spawn_blocking(move || {
        wait("the parked logins ended", || {
            backend_.inside.load(Ordering::SeqCst) == 0
        });
        wait("their memory came back", || {
            memory_a.reserved_bytes() == rest_a && memory_b.reserved_bytes() == rest_b
        });
        let mut s = login(addr_b, "right");
        answer(&mut s)
    })
    .await
    .unwrap();
    assert!(
        after.starts_with('%'),
        "a login after the slots came back: {after:?}"
    );

    let _ = b.stop.send(());
    let _ = b.task.await;
    drop(dir_a);
}

/// A login whose caller went away completes into nothing: a session
/// opened meanwhile on the same listener is not authenticated by it, before
/// or after it succeeds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_login_whose_caller_left_authenticates_no_other_session() {
    let _serial = SERIAL.lock().await;
    let backend = parked();
    let _release = Release(Arc::clone(&backend));
    let server = listener(Arc::clone(&backend)).await;
    let addr = server.addr;
    let backend_ = Arc::clone(&backend);
    let (before, after) = tokio::task::spawn_blocking(move || {
        let gone = login(addr, "right");
        wait("the login is verifying", || {
            backend_.inside.load(Ordering::SeqCst) == 1
        });
        drop(gone);
        let mut other = TcpStream::connect(addr).unwrap();
        other.write_all(&command(&["GET", "k"])).unwrap();
        let before = answer(&mut other);
        backend_.released.store(true, Ordering::Release);
        wait("the login ended", || {
            backend_.inside.load(Ordering::SeqCst) == 0
        });
        other.write_all(&command(&["GET", "k"])).unwrap();
        (before, answer(&mut other))
    })
    .await
    .unwrap();
    assert!(
        before.starts_with("-NOAUTH"),
        "while the other login ran: {before:?}"
    );
    assert!(
        after.starts_with("-NOAUTH"),
        "after the other login succeeded: {after:?}"
    );
    let _ = server.stop.send(());
    let _ = server.task.await;
}

/// A connection that does not authenticate is closed at the pre-auth
/// deadline, not before, and its slot serves the next client: here the only
/// one, held by a client that sends nothing while a login waits in the
/// backlog. A session that authenticated outlives the deadline.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unauthenticated_connection_is_closed_at_the_pre_auth_deadline() {
    let _serial = SERIAL.lock().await;
    let backend = parked();
    backend.released.store(true, Ordering::Release);
    let server = listener_with(Arc::clone(&backend), 1, PRE_AUTH).await;
    let addr = server.addr;
    let (mute_closed, after, line, kept) = tokio::task::spawn_blocking(move || {
        let start = Instant::now();
        let mut mute = TcpStream::connect(addr).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let mut session = login(addr, "right");
        let mut decoder = skeg_resp3::FrameDecoder::new();
        let hello = frame(&mut session, &mut decoder, |_| true);
        let mute_closed = closed(&mut mute);
        let after = start.elapsed();
        std::thread::sleep(PRE_AUTH * 2);
        session.write_all(&command(&["PING"])).unwrap();
        let pong = frame(&mut session, &mut decoder, |_| true);
        (
            mute_closed,
            after,
            hello,
            pong == Some(skeg_resp3::Frame::Simple("PONG".into())),
        )
    })
    .await
    .unwrap();
    assert!(
        mute_closed,
        "a connection that never authenticated was kept"
    );
    assert!(after >= PRE_AUTH, "closed before its deadline: {after:?}");
    assert!(
        matches!(line, Some(skeg_resp3::Frame::Map(_))),
        "the login waiting for the slot: {line:?}"
    );
    assert!(
        kept,
        "an authenticated session was closed past the deadline"
    );
    let _ = server.stop.send(());
    let _ = server.task.await;
}

/// The deadline closes connections whose logins are still verifying,
/// and leaves those verifications their password slots and memory until
/// they end: a login meanwhile waits for a slot and is refused at its own
/// pre-auth deadline, and goes through after.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_pre_auth_deadline_mid_verification_keeps_the_password_slots() {
    let _serial = SERIAL.lock().await;
    let backend = parked();
    let _release = Release(Arc::clone(&backend));
    let server = listener_with(Arc::clone(&backend), 32, PRE_AUTH).await;
    let (addr, rest) = (server.addr, server.memory.reserved_bytes());
    let backend_ = Arc::clone(&backend);
    let (both_closed, busy) = tokio::task::spawn_blocking(move || {
        let (mut a, mut b) = (login(addr, "right"), login(addr, "right"));
        wait("both slots taken", || {
            backend_.inside.load(Ordering::SeqCst) == SLOTS
        });
        let both_closed = closed(&mut a) && closed(&mut b);
        let mut s = login(addr, "right");
        (both_closed, answer(&mut s))
    })
    .await
    .unwrap();
    assert!(
        both_closed,
        "connections verifying past the deadline were kept"
    );
    assert!(
        busy.starts_with("-NOAUTH authentication deadline expired"),
        "a closed login's slot was handed out: {busy:?}"
    );
    assert_eq!(backend.most.load(Ordering::SeqCst), SLOTS);
    assert!(
        server.memory.reserved_bytes() >= rest + SLOTS as u64 * LOGIN_BYTES,
        "a closed login gave its memory back while verifying"
    );

    backend.released.store(true, Ordering::Release);
    let backend_ = Arc::clone(&backend);
    let memory = Arc::clone(&server.memory);
    let after = tokio::task::spawn_blocking(move || {
        wait("the parked logins ended", || {
            backend_.inside.load(Ordering::SeqCst) == 0
        });
        wait("their memory came back", || memory.reserved_bytes() == rest);
        let mut s = login(addr, "right");
        answer(&mut s)
    })
    .await
    .unwrap();
    assert!(
        after.starts_with('%'),
        "a login after the slots came back: {after:?}"
    );
    let _ = server.stop.send(());
    let _ = server.task.await;
}

/// The deadline counts from the accept, not from when the
/// connection's task first runs: a task held past it closes its connection
/// at its first poll, and a login that arrived before the deadline, read only
/// after it, starts no verification.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_connection_whose_task_starts_late_keeps_its_accept_deadline() {
    use skeg_server::failpoint::{
        PlacementFailpoint::ConnectionStarting, arm_gate_at, release_gate_at, wait_reached,
    };
    let _serial = SERIAL.lock().await;
    let backend = parked();
    let _release = Release(Arc::clone(&backend));
    let server = listener_with(Arc::clone(&backend), 32, PRE_AUTH).await;
    let (addr, key) = (server.addr, server.addr.port().to_string());
    for sends_login in [false, true] {
        arm_gate_at(ConnectionStarting, &key);
        let mut s = tokio::task::spawn_blocking(move || {
            if sends_login {
                login(addr, "right")
            } else {
                TcpStream::connect(addr).unwrap()
            }
        })
        .await
        .unwrap();
        wait_reached(ConnectionStarting, &key).await;
        tokio::time::sleep(PRE_AUTH + Duration::from_millis(100)).await;
        release_gate_at(ConnectionStarting, &key);
        let released = Instant::now();
        let (was_closed, s) = tokio::task::spawn_blocking(move || (closed(&mut s), s))
            .await
            .unwrap();
        drop(s);
        assert!(
            was_closed,
            "login={sends_login}: a connection past its accept deadline was kept"
        );
        assert!(
            released.elapsed() < PRE_AUTH / 2,
            "login={sends_login}: closed {:?} after its task started, not at once",
            released.elapsed()
        );
    }
    assert_eq!(
        backend.most.load(Ordering::SeqCst),
        0,
        "a login read past its deadline started a verification"
    );
    let _ = server.stop.send(());
    let _ = server.task.await;
}

/// At the boundary, on a listener whose runtime is starved across the
/// deadline: a login whose verification ended before the deadline signs in
/// though the connection is seen only after it; one that ended after the
/// deadline does not, though the connection is polled before the timer.
#[test]
fn a_login_counts_from_when_its_verification_ended() {
    let backend = parked();
    let _release = Release(Arc::clone(&backend));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let handle = rt.handle().clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let backend_ = Arc::clone(&backend);
    let driver = std::thread::spawn(move || {
        rt.block_on(async move {
            let _serial = SERIAL.lock().await;
            let server = listener_with(backend_, 32, PRE_AUTH).await;
            tx.send(server.addr).unwrap();
            let _ = stopped.await;
            let _ = server.stop.send(());
            let _ = server.task.await;
        });
    });
    let addr = rx.recv().unwrap();
    let mut seen = Vec::new();
    for ends_after in [false, true] {
        backend.released.store(false, Ordering::Release);
        let mut s = login(addr, "right");
        let sent = Instant::now();
        wait("the login is verifying", || {
            backend.inside.load(Ordering::SeqCst) == 1
        });
        // The listener's only thread, blocked past the deadline.
        handle.spawn(async { std::thread::sleep(PRE_AUTH + Duration::from_millis(300)) });
        let ends = if ends_after {
            PRE_AUTH + Duration::from_millis(100)
        } else {
            Duration::from_millis(60)
        };
        std::thread::sleep(ends.saturating_sub(sent.elapsed()));
        backend.released.store(true, Ordering::Release);
        let mut decoder = skeg_resp3::FrameDecoder::new();
        seen.push((ends_after, frame(&mut s, &mut decoder, |_| true)));
    }
    let _ = stop.send(());
    driver.join().unwrap();
    for (ends_after, reply) in seen {
        if ends_after {
            assert!(
                !matches!(reply, Some(skeg_resp3::Frame::Map(_))),
                "a login that ended past the deadline signed in: {reply:?}"
            );
        } else {
            assert!(
                matches!(reply, Some(skeg_resp3::Frame::Map(_))),
                "a login that ended in time was refused: {reply:?}"
            );
        }
    }
}

/// The pre-auth deadline ends with the first sign-in: a session past
/// it logs in again, and a second login that fails leaves it signed in as
/// the tenant it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_signed_in_session_logs_in_again_past_its_pre_auth_deadline() {
    let _serial = SERIAL.lock().await;
    let backend = parked();
    backend.released.store(true, Ordering::Release);
    let server = listener_with(Arc::clone(&backend), 32, PRE_AUTH).await;
    let addr = server.addr;
    let (first, set, again, wrong, got) = tokio::task::spawn_blocking(move || {
        let mut s = login(addr, "right");
        let mut decoder = skeg_resp3::FrameDecoder::new();
        let first = frame(&mut s, &mut decoder, |_| true);
        s.write_all(&command(&["SET", "k", "v"])).unwrap();
        let set = frame(&mut s, &mut decoder, |_| true);
        std::thread::sleep(PRE_AUTH * 2);
        s.write_all(&command(&["HELLO", "3", "AUTH", "u", "right"]))
            .unwrap();
        let again = frame(&mut s, &mut decoder, |_| true);
        s.write_all(&command(&["HELLO", "3", "AUTH", "u", "wrong"]))
            .unwrap();
        let wrong = frame(&mut s, &mut decoder, |_| true);
        s.write_all(&command(&["GET", "k"])).unwrap();
        (
            first,
            set,
            again,
            wrong,
            frame(&mut s, &mut decoder, |_| true),
        )
    })
    .await
    .unwrap();
    assert!(
        matches!(first, Some(skeg_resp3::Frame::Map(_))),
        "the first login: {first:?}"
    );
    assert!(
        !matches!(set, Some(skeg_resp3::Frame::Error(_)) | None),
        "the session's write: {set:?}"
    );
    assert!(
        matches!(again, Some(skeg_resp3::Frame::Map(_))),
        "a second login past the deadline: {again:?}"
    );
    assert!(
        matches!(&wrong, Some(skeg_resp3::Frame::Error(e)) if e.starts_with("WRONGPASS")),
        "a wrong second login: {wrong:?}"
    );
    assert!(
        matches!(&got, Some(skeg_resp3::Frame::Bulk(b)) if &b[..] == b"v"),
        "the session after a failed second login: {got:?}"
    );
    let _ = server.stop.send(());
    let _ = server.task.await;
}
