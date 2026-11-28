// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Pre-auth on real RESP3 listeners: one password-queue authority per process, and
//! the fixed-cardinality counters of the pre-auth places and of the queue.
//!
//! The queue and the counters are the process's, so every scenario takes
//! `SERIAL` and reads counters as deltas over its own run, gauges as levels.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use skeg_server::{AnonymousPolicy, Server, TenantBackend, TenantId};
use skeg_telemetry::{Counter, Gauge, counter_value, gauge_value};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Parked {
    inside: AtomicUsize,
    released: AtomicBool,
}

impl TenantBackend for Parked {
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

fn parked() -> Arc<Parked> {
    Arc::new(Parked {
        inside: AtomicUsize::new(0),
        released: AtomicBool::new(false),
    })
}

/// Releases parked verifications when the test ends, failed or not.
struct Release(Arc<Parked>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.released.store(true, Ordering::Release);
    }
}

/// The password queue's settings: waiters, per source, wait.
type Queue = (usize, usize, Duration);

struct Running {
    addr: SocketAddr,
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
    _dir: tempfile::TempDir,
}

/// How a scenario expects its listener's run to end.
#[derive(Debug)]
enum Ends {
    /// Every connection gone before the drain ends: the run is `Ok`.
    Drained,
    /// A connection still live at the drain's end, by the scenario's design
    /// (a login parked in its job): the run reports exactly that.
    Cut,
}

impl Running {
    /// Stop the listener and judge how its run ended: a panic, a drain that
    /// did not end as the scenario expects, or any other failure fails the
    /// test.
    async fn stop(self, ends: Ends) {
        let _ = self.stop.send(());
        let run = self.task.await.expect("the listener's task panicked");
        match (&ends, &run) {
            (Ends::Drained, Ok(())) => {}
            (Ends::Cut, Err(e))
                if e.to_string()
                    .starts_with("connection drain deadline expired") => {}
            _ => panic!("the listener's run ended as {run:?}, expected {ends:?}"),
        }
    }
}

/// Long enough for connections the scenario closed to end on their own.
const DRAIN: Duration = Duration::from_secs(2);

async fn listener(
    bind: &str,
    backend: Arc<Parked>,
    queue: Queue,
    places: (usize, usize),
    pre_auth: Duration,
) -> Running {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind_with_shards(bind, dir.path(), 1, 0)
        .await
        .unwrap()
        .with_tenant_backend(backend)
        .with_max_connections(64)
        .with_pre_auth_limits(places.0, places.1)
        .with_pre_auth_deadline(pre_auth)
        .with_password_queue(queue.0, queue.1, queue.2);
    let addr = server.local_addr().unwrap();
    let (stop, rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        server
            .run_resp3_until_with_timeout(
                async move {
                    let _ = rx.await;
                    Ok(())
                },
                DRAIN,
            )
            .await
    });
    Running {
        addr,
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

fn connect(ip: &str, port: u16) -> TcpStream {
    TcpStream::connect(SocketAddr::new(ip.parse().unwrap(), port)).unwrap()
}

fn login(ip: &str, port: u16) -> TcpStream {
    let mut s = connect(ip, port);
    s.write_all(&command(&["HELLO", "3", "AUTH", "u", "right"]))
        .unwrap();
    s
}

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

/// Counters as deltas from the scenario's start.
struct Since(Vec<(Counter, u64)>);

impl Since {
    fn now(counters: &[Counter]) -> Self {
        Self(counters.iter().map(|c| (*c, counter_value(*c))).collect())
    }
    fn delta(&self, c: Counter) -> u64 {
        let (_, at) = self
            .0
            .iter()
            .find(|(k, _)| *k == c)
            .expect("counter not taken at the start");
        counter_value(c) - at
    }
}

const LONG: Duration = Duration::from_secs(10);

/// Listeners of one process share one password queue: one with the same
/// settings joins it, one with other settings is refused before it accepts.
#[test]
fn listeners_share_one_password_queue_or_are_refused() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let backend = parked();
        let _release = Release(Arc::clone(&backend));
        let x: Queue = (8, 2, Duration::from_millis(1000));
        let a = listener("127.0.0.1:0", Arc::clone(&backend), x, (16, 16), LONG).await;
        let b = listener("127.0.0.1:0", Arc::clone(&backend), x, (16, 16), LONG).await;
        let other = listener(
            "127.0.0.1:0",
            Arc::clone(&backend),
            (9, 2, Duration::from_millis(1000)),
            (16, 16),
            LONG,
        )
        .await;
        let refused = tokio::time::timeout(Duration::from_secs(5), other.task)
            .await
            .expect("a listener with other queue settings kept running")
            .unwrap();
        let e = refused.expect_err("a listener with other queue settings ran");
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{e}");
        assert!(e.to_string().contains("password"), "{e}");
        // Shared: a job parked on each takes both slots; a third login, on
        // a, waits in the one queue.
        let (pa, pb) = (a.addr.port(), b.addr.port());
        let held = tokio::task::spawn_blocking(move || {
            let first = (login("127.0.0.1", pa), login("127.0.0.1", pb));
            let third = login("127.0.0.1", pa);
            (first, third)
        })
        .await
        .unwrap();
        tokio::task::spawn_blocking(|| {
            wait("two jobs and one waiter", || {
                gauge_value(Gauge::PasswordJobsHolding) == 2
                    && gauge_value(Gauge::PasswordWaiters) == 1
            })
        })
        .await
        .unwrap();
        backend.released.store(true, Ordering::Release);
        drop(held);
        a.stop(Ends::Drained).await;
        b.stop(Ends::Drained).await;
        tokio::task::spawn_blocking(|| {
            wait("drained", || {
                gauge_value(Gauge::PasswordJobsHolding) == 0
                    && gauge_value(Gauge::PasswordWaiters) == 0
            })
        })
        .await
        .unwrap();
    });
}

/// The queue outlives its listeners while anything still uses it: a job
/// still verifying after its listener stopped keeps the old settings in
/// force, and a listener with other settings is refused until that job has
/// ended; then it is taken. Two queues never run side by side.
#[test]
fn the_queue_outlives_its_listeners_while_a_job_runs() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let backend = parked();
        let _release = Release(Arc::clone(&backend));
        let (x, y): (Queue, Queue) = (
            (8, 2, Duration::from_millis(1000)),
            (9, 2, Duration::from_millis(1000)),
        );
        let a = listener("127.0.0.1:0", Arc::clone(&backend), x, (16, 16), LONG).await;
        let port = a.addr.port();
        let b = Arc::clone(&backend);
        let held = tokio::task::spawn_blocking(move || {
            let s = login("127.0.0.1", port);
            wait("the job runs", || b.inside.load(Ordering::SeqCst) == 1);
            s
        })
        .await
        .unwrap();
        // Its connection waits on the parked job: the drain is cut short.
        a.stop(Ends::Cut).await;
        drop(held);
        assert_eq!(
            gauge_value(Gauge::PasswordJobsHolding),
            1,
            "the job did not outlive its listener"
        );
        for _ in 0..3 {
            let other = listener("127.0.0.1:0", Arc::clone(&backend), y, (16, 16), LONG).await;
            let r = tokio::time::timeout(Duration::from_secs(5), other.task)
                .await
                .expect("other settings ran beside a running job")
                .unwrap();
            assert_eq!(
                r.expect_err("other settings ran beside a running job")
                    .kind(),
                std::io::ErrorKind::InvalidInput
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        backend.released.store(true, Ordering::Release);
        tokio::task::spawn_blocking(|| {
            wait("the job ended", || {
                gauge_value(Gauge::PasswordJobsHolding) == 0
            })
        })
        .await
        .unwrap();
        let later = listener("127.0.0.1:0", Arc::clone(&backend), y, (16, 16), LONG).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !later.task.is_finished(),
            "other settings refused after the last job ended"
        );
        later.stop(Ends::Drained).await;
    });
}

/// The pre-auth places' counters: refusals by the global and by the source
/// cap, closes at the deadline, and the places gauge back to zero.
#[test]
fn the_pre_auth_counters_move_once_per_event() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let backend = parked();
        backend.released.store(true, Ordering::Release);
        let since = Since::now(&[
            Counter::PreAuthRefusedGlobal,
            Counter::PreAuthRefusedSource,
            Counter::PreAuthDeadlineCloses,
        ]);
        let server = listener(
            "[::]:0",
            backend,
            (64, 4, Duration::from_millis(2000)),
            (2, 1),
            Duration::from_millis(300),
        )
        .await;
        let port = server.addr.port();
        tokio::task::spawn_blocking(move || {
            let a = connect("127.0.0.1", port);
            wait("one place", || gauge_value(Gauge::PreAuthConnections) == 1);
            let _ = line(&mut connect("127.0.0.1", port), Duration::from_secs(5));
            let b = connect("::1", port);
            wait("two places", || gauge_value(Gauge::PreAuthConnections) == 2);
            let _ = line(&mut connect("::1", port), Duration::from_secs(5));
            assert_eq!(since.delta(Counter::PreAuthRefusedSource), 1);
            assert_eq!(since.delta(Counter::PreAuthRefusedGlobal), 1);
            wait("both closed at the deadline", || {
                since.delta(Counter::PreAuthDeadlineCloses) == 2
            });
            wait("the gauge back to zero", || {
                gauge_value(Gauge::PreAuthConnections) == 0
            });
            drop((a, b));
            // A disconnect is not a deadline close.
            drop(connect("127.0.0.1", port));
            std::thread::sleep(Duration::from_millis(500));
            assert_eq!(since.delta(Counter::PreAuthDeadlineCloses), 2);
        })
        .await
        .unwrap();
        server.stop(Ends::Drained).await;
    });
}

/// The queue's counters: the global and the source cap refuse, each counted
/// apart; waits that end at their limit are counted expired; gauges return
/// to zero after the drain.
#[test]
fn the_queue_counters_keep_global_source_and_expiry_apart() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let backend = parked();
        let _release = Release(Arc::clone(&backend));
        let since = Since::now(&[
            Counter::PasswordWaitRefusedGlobal,
            Counter::PasswordWaitRefusedSource,
            Counter::PasswordWaitRefusedNoWait,
            Counter::PasswordWaitExpired,
        ]);
        let server = listener(
            "[::]:0",
            Arc::clone(&backend),
            (2, 1, Duration::from_millis(300)),
            (16, 16),
            LONG,
        )
        .await;
        let port = server.addr.port();
        let b = Arc::clone(&backend);
        tokio::task::spawn_blocking(move || {
            let jobs = (login("127.0.0.1", port), login("::1", port));
            wait("both slots", || b.inside.load(Ordering::SeqCst) == 2);
            let mut w1 = login("127.0.0.1", port);
            wait("one waiter", || gauge_value(Gauge::PasswordWaiters) == 1);
            let mut same = login("127.0.0.1", port);
            assert!(line(&mut same, Duration::from_secs(5)).starts_with("-BACKPRESSURE"));
            assert_eq!(since.delta(Counter::PasswordWaitRefusedSource), 1);
            let mut w2 = login("::1", port);
            wait("two waiters", || gauge_value(Gauge::PasswordWaiters) == 2);
            // Full, and its source at its cap too: the global cap is checked
            // first, so this is a global refusal.
            let mut full = login("127.0.0.1", port);
            assert!(line(&mut full, Duration::from_secs(5)).starts_with("-BACKPRESSURE"));
            assert_eq!(since.delta(Counter::PasswordWaitRefusedGlobal), 1);
            assert_eq!(
                since.delta(Counter::PasswordWaitRefusedSource),
                1,
                "a refusal with both caps full counted by source"
            );
            assert!(line(&mut w1, Duration::from_secs(5)).starts_with("-BACKPRESSURE"));
            assert!(line(&mut w2, Duration::from_secs(5)).starts_with("-BACKPRESSURE"));
            assert_eq!(since.delta(Counter::PasswordWaitExpired), 2);
            assert_eq!(since.delta(Counter::PasswordWaitRefusedNoWait), 0);
            assert_eq!(gauge_value(Gauge::PasswordWaiters), 0);
            b.released.store(true, Ordering::Release);
            drop(jobs);
            wait("no job left", || {
                gauge_value(Gauge::PasswordJobsHolding) == 0
                    && gauge_value(Gauge::PasswordVerificationsRunning) == 0
            });
            // Places of the signed-in and of the refused alike back.
            drop((w1, w2, same, full));
            wait("no pre-auth place left", || {
                gauge_value(Gauge::PreAuthConnections) == 0
            });
        })
        .await
        .unwrap();
        server.stop(Ends::Drained).await;
    });
}

/// Wait zero: with both slots taken a login is refused at once, counted as
/// a no-wait refusal and not as a full queue.
#[test]
fn a_zero_wait_refusal_is_its_own_counter() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let backend = parked();
        let _release = Release(Arc::clone(&backend));
        let since = Since::now(&[
            Counter::PasswordWaitRefusedGlobal,
            Counter::PasswordWaitRefusedSource,
            Counter::PasswordWaitRefusedNoWait,
        ]);
        let server = listener(
            "127.0.0.1:0",
            Arc::clone(&backend),
            (8, 4, Duration::ZERO),
            (16, 16),
            LONG,
        )
        .await;
        let port = server.addr.port();
        let b = Arc::clone(&backend);
        tokio::task::spawn_blocking(move || {
            let jobs = (login("127.0.0.1", port), login("127.0.0.1", port));
            wait("both slots", || b.inside.load(Ordering::SeqCst) == 2);
            let mut third = login("127.0.0.1", port);
            assert!(line(&mut third, Duration::from_secs(5)).starts_with("-BACKPRESSURE"));
            assert_eq!(since.delta(Counter::PasswordWaitRefusedNoWait), 1);
            assert_eq!(
                since.delta(Counter::PasswordWaitRefusedGlobal)
                    + since.delta(Counter::PasswordWaitRefusedSource),
                0
            );
            b.released.store(true, Ordering::Release);
            drop(jobs);
        })
        .await
        .unwrap();
        server.stop(Ends::Drained).await;
    });
}

/// A job that holds its slot and memory but waits for a blocking thread is
/// counted holding, not running; it runs once a thread is free. The pool is
/// the runtime's and serves other work too (recovery, maintenance, index
/// operations): the test takes its one thread itself, confirmed running,
/// and claims only what holds whatever else is queued.
#[test]
fn a_job_waiting_for_a_blocking_thread_holds_but_does_not_run() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let backend = parked();
        let _release = Release(Arc::clone(&backend));
        let server = listener(
            "127.0.0.1:0",
            Arc::clone(&backend),
            (64, 4, Duration::from_millis(2000)),
            (16, 16),
            LONG,
        )
        .await;
        let port = server.addr.port();
        let (pool_free, occupied) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let occupier = tokio::task::spawn_blocking({
            let (pool_free, occupied) = (Arc::clone(&pool_free), Arc::clone(&occupied));
            move || {
                occupied.store(true, Ordering::Release);
                let give_up = Instant::now() + Duration::from_secs(10);
                while !pool_free.load(Ordering::Acquire) && Instant::now() < give_up {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        });
        // The test's own blocking pool is taken: connect from a plain thread.
        let b = Arc::clone(&backend);
        let pf = Arc::clone(&pool_free);
        let taken = Arc::clone(&occupied);
        let checker = std::thread::spawn(move || {
            wait("the test holds the pool's thread", || {
                taken.load(Ordering::Acquire)
            });
            let s = login("127.0.0.1", port);
            wait("the job holds its slot", || {
                gauge_value(Gauge::PasswordJobsHolding) == 1
            });
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(
                gauge_value(Gauge::PasswordVerificationsRunning),
                0,
                "a job waiting for a thread counted running"
            );
            pf.store(true, Ordering::Release);
            // Other work queued meanwhile may run first: eventually, not at once.
            wait("it runs", || {
                gauge_value(Gauge::PasswordVerificationsRunning) == 1
                    && b.inside.load(Ordering::SeqCst) == 1
            });
            b.released.store(true, Ordering::Release);
            wait("drained", || {
                gauge_value(Gauge::PasswordJobsHolding) == 0
                    && gauge_value(Gauge::PasswordVerificationsRunning) == 0
            });
            s
        });
        while !checker.is_finished() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let s = checker.join().unwrap();
        occupier.await.unwrap();
        drop(s);
        server.stop(Ends::Drained).await;
    });
}
