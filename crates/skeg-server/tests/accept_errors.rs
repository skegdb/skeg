// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The accept loop keeps serving through the errors `accept()` returns for
//! one connection or for a resource that frees itself, backs off while they
//! repeat, still stops at once on shutdown, and stops on the others.
//!
//! Errors are injected before the socket is reached (`inject_accept_errors`),
//! except in the descriptor test, which runs out of descriptors for real in a
//! child process with its own limit.

#![cfg(unix)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use skeg_server::Server;
use skeg_server::failpoint::{
    accept_attempts, accept_retries, clear_accept_errors, inject_accept_errors,
};
use skeg_server::ingress::IngressBudget;
use skeg_server::memory::{Headroom, MemoryGovernor, MemorySource};

#[path = "support/child.rs"]
mod child;

/// The bound on every network step and every stop of the fixture.
const STEP: Duration = Duration::from_secs(10);

/// `f` within [`STEP`], or the test fails naming `what`.
async fn within<T>(what: &str, f: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(STEP, f)
        .await
        .unwrap_or_else(|_| panic!("{what}: no end within {STEP:?}"))
}

#[derive(Debug)]
struct Fixed(Headroom);

impl MemorySource for Fixed {
    fn headroom(&self) -> Headroom {
        self.0
    }
}

fn budget() -> Arc<IngressBudget> {
    let governor = Arc::new(
        MemoryGovernor::new(Arc::new(Fixed(Headroom::Known(1 << 30))), None, Some(0))
            .expect("a governor over a fixed headroom"),
    );
    Arc::new(IngressBudget::new(
        governor,
        None,
        Some(1 << 26),
        Some(Duration::ZERO),
        u64::from(u32::MAX),
    ))
}

/// A RESP3 server with one connection slot; `stop` ends it and returns what `run` returned.
///
/// `faults` are queued between bind and run: the loop's first accepts take
/// them. Queued later they would wait behind an accept already waiting on
/// the socket.
struct Running {
    addr: std::net::SocketAddr,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
    _dir: tempfile::TempDir,
}

impl Running {
    async fn start(ingress: &Arc<IngressBudget>, faults: &[i32]) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let server = Server::bind("127.0.0.1:0", dir.path())
            .await
            .expect("bind")
            .with_ingress_budget(Arc::clone(ingress))
            .with_max_connections(1);
        let addr = server.local_addr().expect("addr");
        inject_accept_errors(&addr.port().to_string(), faults.iter().copied());
        let (stop, rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            server
                .run_resp3_until_with_timeout(
                    async move {
                        let _ = rx.await;
                        Ok(())
                    },
                    Duration::from_secs(5),
                )
                .await
        });
        Self {
            addr,
            stop: Some(stop),
            task,
            _dir: dir,
        }
    }

    /// Wait until every shard has finished the snapshot it writes after opening: its temporary file is closed and the snapshot is in
    /// place. Until then the shard holds a descriptor it will give back, which is one more than a test that fills the table
    /// can count on.
    async fn wait_for_the_startup_snapshots(&self) {
        let root = self._dir.path().to_path_buf();
        let settled = || {
            let shards: Vec<_> = std::fs::read_dir(&root)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_string_lossy().starts_with("shard-"))
                .map(|e| e.path())
                .collect();
            !shards.is_empty()
                && shards.iter().all(|s| {
                    s.join("index.snapshot").is_file() && !s.join("index.snapshot.tmp").exists()
                })
        };
        let deadline = Instant::now() + Duration::from_secs(20);
        while !settled() {
            assert!(
                Instant::now() < deadline,
                "the shards did not finish their startup snapshots"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn key(&self) -> String {
        self.addr.port().to_string()
    }

    async fn stop(mut self) -> std::io::Result<()> {
        let _ = self.stop.take().expect("stopped once").send(());
        within("the server's stop", &mut self.task)
            .await
            .expect("the server task")
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.task.abort();
        clear_accept_errors(&self.key());
    }
}

async fn ping(addr: std::net::SocketAddr) -> String {
    let mut s = within("connect", TcpStream::connect(addr))
        .await
        .expect("connect");
    within("write", s.write_all(b"*1\r\n$4\r\nPING\r\n"))
        .await
        .expect("write");
    let mut buf = [0u8; 64];
    let n = within("the answer", s.read(&mut buf)).await.expect("read");
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// Errors every Unix `accept(2)` documents for one connection or for a
/// resource that frees itself, and on Linux the pending network errors it
/// reports from accept. The classifier's own tables are tested in
/// skeg-platform; this is the loop's answer to a sample of each side.
fn transient() -> Vec<i32> {
    #[allow(unused_mut)]
    let mut codes = vec![
        libc::ECONNABORTED,
        libc::EINTR,
        libc::EMFILE,
        libc::ENFILE,
        libc::ENOMEM,
    ];
    #[cfg(target_os = "linux")]
    codes.extend([
        libc::EPROTO,
        libc::ENETDOWN,
        libc::EOPNOTSUPP,
        libc::ENOBUFS,
        libc::EPERM,
        libc::ENONET,
    ]);
    codes
}

/// Errors that say the listener itself cannot accept; on macOS EOPNOTSUPP
/// is one of them.
fn permanent() -> Vec<i32> {
    #[allow(unused_mut)]
    let mut codes = vec![libc::EBADF, libc::EINVAL, libc::ENOTSOCK];
    #[cfg(target_os = "macos")]
    codes.push(libc::EOPNOTSUPP);
    codes
}

/// After each such error the loop accepts again, holding its slot, and the
/// connection that follows is served.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transient_accept_error_is_retried_and_the_next_connection_is_served() {
    for code in transient() {
        let ingress = budget();
        let srv = Running::start(&ingress, &[code]).await;
        assert_eq!(ping(srv.addr).await, "+PONG\r\n", "after errno {code}");
        assert!(
            accept_attempts(&srv.key()) >= 2,
            "errno {code}: not retried"
        );
        srv.stop()
            .await
            .expect("a transient error is not a failure of the run");
    }
}

/// Errors that keep coming are retried with a growing wait, not in a hot
/// loop; a shutdown during the wait ends the loop at once, and the run is
/// not failed by them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_accept_errors_back_off_and_a_shutdown_ends_the_wait() {
    let ingress = budget();
    let faults = vec![libc::EMFILE; 100_000];
    let srv = Running::start(&ingress, &faults).await;
    let key = srv.key();
    // The waits double from 1 ms to the 1 s cap, which the eleventh failure
    // starts at about 1 s in: stopped at 1.3 s, waiting it out takes some
    // 700 ms more, well past what a stop costs on a loaded host.
    tokio::time::sleep(Duration::from_millis(1300)).await;
    let attempts = accept_attempts(&key);
    assert!(attempts >= 8, "{attempts} accepts in 1.3 s: not retried");
    assert!(attempts <= 14, "{attempts} accepts in 1.3 s: no backoff");
    let start = Instant::now();
    srv.stop().await.expect("a run stopped while backing off");
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "the shutdown waited out the backoff: {:?}",
        start.elapsed()
    );
}

/// An error that says the listener itself is gone stops the server, with
/// its cause.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_permanent_accept_error_stops_the_server_with_its_cause() {
    for code in permanent() {
        let ingress = budget();
        let srv = Running::start(&ingress, &[code]).await;
        let task = tokio::time::timeout(STEP, async {
            let mut srv = srv;
            let r = (&mut srv.task).await.expect("the server task");
            drop(srv);
            r
        });
        let e = task
            .await
            .expect("the server stopped by itself")
            .expect_err("a failed run");
        assert!(
            e.to_string().contains("listener accept failed"),
            "errno {code}: {e}"
        );
    }
}

const CHILD: &str = "SKEG_ACCEPT_EMFILE_CHILD";
const LIMIT: libc::rlim_t = 256;

/// Out of descriptors for real: the accept fails with EMFILE while the
/// process is full and the loop retries it, the run going on. Once
/// descriptors are free, the connection that failed is served on Linux,
/// which keeps it queued; macOS closes it at the failed accept. Then the slot
/// and the ingress budget are back: the next connection is served on the one
/// slot, and nothing is held.
///
/// In a child with its own descriptor limit, so the test process keeps its own.
#[test]
fn running_out_of_descriptors_is_survived() {
    if std::env::var_os(CHILD).is_some() {
        return emfile_child();
    }
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "running_out_of_descriptors_is_survived",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1");
    let (code, stdout, stderr, _) = child::run_within(command, Duration::from_secs(60));
    assert_eq!(code, 0, "child failed:\n{stdout}\n{stderr}");
    assert!(
        stdout.contains("running 1 test") && stdout.contains("emfile child: served after"),
        "{stdout}\n{stderr}"
    );
}

/// The child runner ends what does not end by itself, within its limit, and
/// leaves nothing alive: a child that never exits, and one that exits at
/// once leaving a descendant that holds its stdout. Gone is checked on the
/// process group the runner names, and again by command line.
#[test]
fn the_child_runner_ends_a_stuck_child_and_a_descendant_holding_its_pipe() {
    for (what, script) in [
        ("stuck", "sleep 62.{pid}"),
        ("held pipe", "sleep 61.{pid} & exit 0"),
    ] {
        let mark = std::process::id();
        let script = script.replace("{pid}", &mark.to_string());
        let mut command = std::process::Command::new("sh");
        command.args(["-c", &script]);
        let started = Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            child::run_within(command, Duration::from_secs(1))
        }));
        let message = r
            .err()
            .and_then(|e| e.downcast::<String>().ok())
            .unwrap_or_else(|| panic!("{what}: the runner returned"));
        assert!(
            started.elapsed() < Duration::from_secs(1) + child::DRAIN,
            "{what}: {:?}",
            started.elapsed()
        );
        let group: u32 = message
            .strip_prefix("group ")
            .and_then(|m| m.split(':').next())
            .and_then(|g| g.parse().ok())
            .unwrap_or_else(|| panic!("{what}: no group in {message:?}"));
        assert!(
            !child::group_alive(group),
            "{what}: group {group} still alive"
        );
        let sleeping = format!("sleep {}", script.split_whitespace().nth(1).unwrap());
        let alive = std::process::Command::new("pgrep")
            .args(["-f", &sleeping])
            .output()
            .unwrap();
        assert!(!alive.status.success(), "{what}: {sleeping} still alive");
    }
}

/// The child of `drain_fatal_child_` tests runs these in name order.
const DRAIN_FATAL_CHILD: &str = "SKEG_DRAIN_FATAL_CHILD";

/// A drain not confirmed stops the test process: the diagnostic is written,
/// the process ends on SIGABRT, and the test after it in the same process
/// never runs. The failed drain is stated, not staged: nothing is made
/// unkillable.
#[test]
fn a_drain_not_confirmed_stops_the_test_process() {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args(["drain_fatal_child_", "--nocapture", "--test-threads=1"])
        .env(DRAIN_FATAL_CHILD, "1");
    let (code, stdout, stderr, _) = child::run_within(command, Duration::from_secs(30));
    assert_eq!(
        code, -1,
        "ended by a signal, not an exit:\n{stdout}\n{stderr}"
    );
    assert!(
        stderr.contains("still alive") && stderr.contains("stopping the test process"),
        "{stderr}"
    );
    assert!(
        stdout.contains("drain fatal: before"),
        "the fatal test did not run:\n{stdout}"
    );
    assert!(
        !stdout.contains("drain fatal: after"),
        "the test process went on:\n{stdout}"
    );
}

#[test]
fn drain_fatal_child_a_unconfirmed() {
    if std::env::var_os(DRAIN_FATAL_CHILD).is_none() {
        return;
    }
    println!("drain fatal: before");
    child::gone_or_abort(std::process::id(), false);
    println!("drain fatal: after, in the same test");
}

#[test]
fn drain_fatal_child_b_sentinel() {
    if std::env::var_os(DRAIN_FATAL_CHILD).is_none() {
        return;
    }
    println!("drain fatal: after, in the next test");
}

/// The drain check sees a live group: a group not killed is not gone, and
/// the same group is gone once killed and reaped.
#[test]
fn the_drain_check_sees_a_live_group() {
    let mut command = std::process::Command::new("sh");
    command
        .args(["-c", "sleep 30 & sleep 30"])
        .stdin(std::process::Stdio::null());
    child::in_own_group(&mut command);
    let mut c = command.spawn().expect("spawn");
    let pid = c.id();
    let live = child::group_gone_within(pid, Duration::from_millis(200));
    child::kill_group(pid);
    let _ = c.wait();
    assert!(!live, "a live group read as gone");
    assert!(
        child::group_gone_within(pid, child::DRAIN),
        "group {pid} still alive after SIGKILL"
    );
}

/// Retries the EMFILE child waits for: one. Linux keeps the connection
/// queued and fails each accept until a descriptor is free, but the server's
/// own background work may free one at any retry; macOS fails it once and
/// drops it. Retries one after another are the injected errors' test.
const RETRIES_OUT_OF_DESCRIPTORS: u64 = 1;

fn emfile_child() {
    let lim = libc::rlimit {
        rlim_cur: LIMIT,
        rlim_max: LIMIT,
    };
    // SAFETY: setrlimit reads the struct it is given.
    assert_eq!(
        unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &lim) },
        0,
        "setrlimit"
    );
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let ingress = budget();
        let srv = Running::start(&ingress, &[]).await;
        let key = srv.key();
        srv.wait_for_the_startup_snapshots().await;
        // Fill the table, then give one descriptor back for the client. The
        // server may close a file of its own in between and serve that
        // client: fill again and try with another.
        let mut filler = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut client = loop {
            while let Ok(f) = std::fs::File::open("/dev/null") {
                filler.push(f);
            }
            assert!(filler.len() > 8, "only {} descriptors to fill", filler.len());
            filler.pop();
            let client = within("connect", TcpStream::connect(srv.addr)).await.expect("connect with the one free descriptor");
            // The accept fails with EMFILE and is retried, the run going on.
            let served = Instant::now() + Duration::from_secs(1);
            while accept_retries(&key).0 < RETRIES_OUT_OF_DESCRIPTORS && Instant::now() < served {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            if accept_retries(&key).0 >= RETRIES_OUT_OF_DESCRIPTORS {
                break client;
            }
            assert!(
                Instant::now() < deadline,
                "the accept was not retried while out of descriptors: {} accepts, run ended {}, {} descriptors filled",
                accept_attempts(&key),
                srv.task.is_finished(),
                filler.len()
            );
        };
        let (retried, last) = accept_retries(&key);
        assert_eq!(last, Some(libc::EMFILE), "the error retried");
        assert!(!srv.task.is_finished(), "the server stopped on EMFILE");
        drop(filler);
        // Linux keeps the connection queued through EMFILE, so the same one is
        // served once descriptors are free. XNU closes the connection an
        // accept could not give a descriptor to: the client reads its end.
        let wrote = within("write", client.write_all(b"*1\r\n$4\r\nPING\r\n")).await;
        let mut buf = [0u8; 16];
        let n = within("read once descriptors were free", client.read(&mut buf)).await;
        if cfg!(target_os = "macos") {
            assert!(matches!(n, Ok(0) | Err(_)), "macOS served a connection its accept dropped: {wrote:?} {n:?}");
        } else {
            wrote.expect("write");
            let n = n.expect("read");
            assert_eq!(&buf[..n], b"+PONG\r\n", "served once descriptors were free");
        }
        drop(client);
        assert_eq!(ping(srv.addr).await, "+PONG\r\n", "the next connection is served on the one slot");
        let deadline = Instant::now() + Duration::from_secs(5);
        while ingress.held_bytes() != 0 {
            assert!(Instant::now() < deadline, "ingress still holds {} bytes", ingress.held_bytes());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        srv.stop().await.expect("a run that survived EMFILE");
        println!("emfile child: served after {retried} retries");
    });
}
