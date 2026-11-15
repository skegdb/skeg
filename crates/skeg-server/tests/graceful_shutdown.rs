// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Shutdown as the process sees it: the final flush, the connection deadline,
//! SIGTERM, the store lock and the exit code.

use std::io;
use std::time::Duration;

use skeg_core::Durability;
use skeg_server::Server;
#[cfg(unix)]
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// The endpoint the server bound, once it answers PING there. It is asked
/// for port 0 and reports the port in `SKEG_LISTEN_FILE`: no other test can
/// take it between a probe and the bind. Past the deadline the test fails
/// with the process's state and everything it wrote, so a slow start is a
/// diagnosis and not a bare timeout.
#[cfg(unix)]
async fn wait_listening(
    dir: &std::path::Path,
    child: &mut std::process::Child,
) -> std::net::SocketAddr {
    let listen = listen_file(dir);
    let listening = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            // Written whole once its line ends.
            let addr = std::fs::read_to_string(&listen).ok().and_then(|text| {
                text.strip_suffix('\n')?
                    .replacen(' ', ":", 1)
                    .parse::<std::net::SocketAddr>()
                    .ok()
            });
            if let Some(addr) = addr
                && let Ok(mut stream) = TcpStream::connect(addr).await
                && stream.write_all(b"*1\r\n$4\r\nPING\r\n").await.is_ok()
            {
                let mut reply = [0; 7];
                if stream.read_exact(&mut reply).await.is_ok() && reply == *b"+PONG\r\n" {
                    return addr;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    if let Ok(addr) = listening {
        let _ = std::fs::remove_file(&listen);
        return addr;
    }
    let state = match child.try_wait() {
        Ok(Some(status)) => format!("exited on its own: {status}"),
        Ok(None) => {
            let _ = child.kill();
            format!("still running at the deadline, killed: {:?}", child.wait())
        }
        Err(e) => format!("state unknown: {e}"),
    };
    let mut out = String::new();
    let mut err = String::new();
    {
        use std::io::Read;
        if let Some(mut s) = child.stdout.take() {
            let _ = s.read_to_string(&mut out);
        }
        if let Some(mut s) = child.stderr.take() {
            let _ = s.read_to_string(&mut err);
        }
    }
    panic!("server listen deadline: {state}\n--- stdout ---\n{out}\n--- stderr ---\n{err}");
}

#[cfg(unix)]
fn sigterm(child: &std::process::Child) {
    // SAFETY: `id` is the live child we just spawned; kill does not borrow or
    // dereference process memory.
    let rc = unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) };
    assert_eq!(rc, 0, "SIGTERM failed: {}", io::Error::last_os_error());
}

/// Beside the data directory, not in it.
#[cfg(unix)]
fn listen_file(dir: &std::path::Path) -> std::path::PathBuf {
    dir.with_extension("listen")
}

#[cfg(unix)]
fn process_server(dir: &std::path::Path) -> std::process::Command {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_skeg"));
    command
        .args(["--addr", "127.0.0.1:0", "--data-dir"])
        .arg(dir)
        .env("SKEG_LISTEN_FILE", listen_file(dir))
        .env("SKEG_SHARDS", "1")
        .env("RUST_LOG", "off")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    command
}

#[tokio::test]
async fn clean_shutdown_flushes_joins_and_releases_the_store_lock() {
    let started_before = skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownStarted);
    let completed_before =
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownCompleted);
    let dir = tempfile::TempDir::new().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 2, 0)
        .await
        .unwrap();
    server
        .shards()
        .set(b"confirmed", b"value", Durability::Relaxed)
        .await
        .unwrap();
    server
        .shards()
        .vindex_create("durable", 4, 1, 1)
        .await
        .unwrap();
    server
        .shards()
        .vset("durable", 7, vec![1.0; 4], 0, None, None)
        .await
        .unwrap();

    server
        .run_resp3_until_with_timeout(async { Ok(()) }, Duration::from_secs(2))
        .await
        .expect("clean shutdown barrier");
    assert!(
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownStarted) > started_before
    );
    assert!(
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownCompleted)
            > completed_before
    );

    let reopened = skeg_server::shard::ShardSet::open(dir.path(), 2).unwrap();
    assert_eq!(
        reopened.get(b"confirmed").await.unwrap().as_deref(),
        Some(b"value".as_slice())
    );
    assert_eq!(
        reopened.vget("durable", 7).await.unwrap(),
        Some(vec![1.0; 4]),
        "the vector delta WAL is part of the shutdown barrier"
    );
}

/// One RESP command, as a client writes it.
fn resp(args: &[&[u8]]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend(format!("${}\r\n", a.len()).into_bytes());
        out.extend_from_slice(a);
        out.extend_from_slice(b"\r\n");
    }
    out
}

/// A connection the server has accepted and answered once, then left idle.
async fn idle_resp3(addr: std::net::SocketAddr) -> TcpStream {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut c = TcpStream::connect(addr).await.unwrap();
    c.write_all(&resp(&[b"PING"])).await.unwrap();
    let mut pong = [0; 7];
    c.read_exact(&mut pong).await.unwrap();
    assert_eq!(&pong, b"+PONG\r\n");
    c
}

/// The server's end of `c` closed within `within`: reads reach EOF, or a
/// reset. Bytes still in flight before it are skipped.
async fn closed_by_server(c: &mut TcpStream, within: Duration) -> bool {
    use tokio::io::AsyncReadExt;
    let mut b = [0; 4096];
    tokio::time::timeout(within, async {
        loop {
            match c.read(&mut b).await {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
        }
    })
    .await
    .is_ok()
}

/// A run whose shutdown the test starts, and when it started it.
fn run_resp3(
    server: Server,
    deadline: Duration,
) -> (
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<io::Result<()>>,
) {
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let run = tokio::spawn(server.run_resp3_until_with_timeout(
        async move {
            stop_rx.await.map_err(io::Error::other)?;
            Ok(())
        },
        deadline,
    ));
    (stop_tx, run)
}

/// An idle connection does not hold the shutdown: it is closed as soon as the
/// server is closing, the barrier lands, and the run ends well inside its
/// drain deadline with no failure.
#[tokio::test]
async fn an_idle_connection_is_closed_at_shutdown_and_the_barrier_lands() {
    let dir = tempfile::TempDir::new().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap();
    server
        .shards()
        .set(b"before", b"stop", Durability::Relaxed)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop, run) = run_resp3(server, Duration::from_secs(5));
    let mut idle = idle_resp3(addr).await;
    let started = std::time::Instant::now();
    stop.send(()).unwrap();
    assert!(
        closed_by_server(&mut idle, Duration::from_secs(2)).await,
        "the idle connection was not closed at shutdown"
    );
    run.await
        .unwrap()
        .expect("an idle connection is not a shutdown failure");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "shutdown waited {:?} on an idle connection",
        started.elapsed()
    );
    let reopened = skeg_server::shard::ShardSet::open(dir.path(), 1)
        .expect("shards joined, store lock released");
    assert_eq!(
        reopened.get(b"before").await.unwrap().as_deref(),
        Some(b"stop".as_slice())
    );
}

/// The same for the native protocol.
#[tokio::test]
async fn an_idle_native_connection_is_closed_at_shutdown() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let dir = tempfile::TempDir::new().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let run = tokio::spawn(server.run_until_with_timeout(
        async move {
            stop_rx.await.map_err(io::Error::other)?;
            Ok(())
        },
        Duration::from_secs(5),
    ));
    let mut idle = TcpStream::connect(addr).await.unwrap();
    idle.write_all(&skeg_proto::encode_frame(
        skeg_proto::Op::Ping,
        skeg_proto::Flags::empty(),
        1,
        &[],
    ))
    .await
    .unwrap();
    let mut reply = [0; 8];
    idle.read_exact(&mut reply).await.unwrap();
    let started = std::time::Instant::now();
    stop_tx.send(()).unwrap();
    assert!(
        closed_by_server(&mut idle, Duration::from_secs(2)).await,
        "the idle native connection was not closed at shutdown"
    );
    run.await
        .unwrap()
        .expect("an idle connection is not a shutdown failure");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "shutdown waited {:?} on an idle connection",
        started.elapsed()
    );
    skeg_server::shard::ShardSet::open(dir.path(), 1).expect("shards joined, store lock released");
}

/// A write already admitted when the shutdown starts - held in its shard - is
/// finished: its client gets the answer, and the row is there after a reopen.
#[tokio::test]
async fn an_admitted_write_completes_and_persists_across_the_shutdown() {
    use skeg_server::failpoint::{
        PlacementFailpoint as P, arm_gate_at, fired_gate_at, release_gate_at, wait_reached,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let dir = tempfile::TempDir::new().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap();
    server
        .shards()
        .vindex_create("admitted", 4, 1, 1)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop, run) = run_resp3(server, Duration::from_secs(10));
    let key = "admitted#7";
    arm_gate_at(P::VsetHeld, key);
    let mut c = idle_resp3(addr).await;
    let row: Vec<u8> = [0.5f32; 4].iter().flat_map(|x| x.to_le_bytes()).collect();
    c.write_all(&resp(&[b"SKEG.VSET", b"admitted", b"7", &row]))
        .await
        .unwrap();
    wait_reached(P::VsetHeld, key).await;
    stop.send(()).unwrap();
    // The listener is gone once the server is closing.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while TcpStream::connect(addr).await.is_ok() {
        assert!(
            std::time::Instant::now() < deadline,
            "the listener outlived the shutdown"
        );
        tokio::task::yield_now().await;
    }
    release_gate_at(P::VsetHeld, key);
    let mut reply = [0; 5];
    c.read_exact(&mut reply)
        .await
        .expect("the admitted write was answered");
    assert_eq!(&reply, b"+OK\r\n");
    assert!(fired_gate_at(P::VsetHeld, key));
    run.await
        .unwrap()
        .expect("an admitted write that ends inside the deadline is a clean shutdown");
    let reopened = skeg_server::shard::ShardSet::open(dir.path(), 1).unwrap();
    assert_eq!(
        reopened.vget("admitted", 7).await.unwrap(),
        Some(vec![0.5; 4]),
        "the admitted write did not survive the shutdown"
    );
}

/// A client that stops reading its answers holds its connection in a write
/// the server cannot finish. The shutdown still ends at the drain deadline,
/// and says so: a failure, counted, with the shards joined.
#[tokio::test]
async fn a_client_that_stops_reading_is_bounded_by_the_deadline_and_fails_the_shutdown() {
    use tokio::io::AsyncWriteExt;
    let failures_before = skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownFailures);
    let timeouts_before =
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownConnectionTimeouts);
    let dir = tempfile::TempDir::new().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop, run) = run_resp3(server, Duration::from_millis(300));
    let mut c = idle_resp3(addr).await;
    c.write_all(&resp(&[b"SET", b"big", &vec![b'x'; 16 << 20]]))
        .await
        .unwrap();
    let mut ok = [0; 5];
    tokio::io::AsyncReadExt::read_exact(&mut c, &mut ok)
        .await
        .unwrap();
    assert_eq!(&ok, b"+OK\r\n");
    c.write_all(&resp(&[b"GET", b"big"])).await.unwrap();
    // The answer is on its way, more than the socket buffers hold: the
    // server is inside a write it cannot finish.
    let mut first = [0; 1];
    c.peek(&mut first).await.unwrap();
    assert_eq!(
        &first, b"$",
        "the fixture needs the value itself coming back"
    );
    let started = std::time::Instant::now();
    stop.send(()).unwrap();
    let err = run
        .await
        .unwrap()
        .expect_err("a connection still writing at the deadline is a failed shutdown");
    assert!(
        err.to_string()
            .contains("connection drain deadline expired"),
        "{err}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the shutdown took {:?} with a 300 ms deadline",
        started.elapsed()
    );
    assert!(
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownFailures) > failures_before
    );
    assert!(
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownConnectionTimeouts)
            > timeouts_before
    );
    skeg_server::shard::ShardSet::open(dir.path(), 1).expect("shards joined, store lock released");
    drop(c);
}

#[cfg(unix)]
#[tokio::test]
async fn sigterm_waits_for_the_barrier_and_exits_zero_when_it_lands() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut command = process_server(dir.path());
    command.env("SKEG_TEST_SHUTDOWN_FLUSH_DELAY_MS", "300");
    let mut child = command.spawn().unwrap();
    wait_listening(dir.path(), &mut child).await;
    sigterm(&child);
    tokio::time::sleep(Duration::from_millis(75)).await;
    assert!(
        child.try_wait().unwrap().is_none(),
        "SIGTERM bypassed the controlled flush barrier"
    );
    let output = tokio::time::timeout(
        Duration::from_secs(10),
        tokio::task::spawn_blocking(move || child.wait_with_output()),
    )
    .await
    .expect("process shutdown deadline")
    .unwrap()
    .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(unix)]
#[tokio::test]
async fn eio_and_enospc_in_the_final_flush_reach_the_process_exit_code() {
    for kind in ["EIO", "ENOSPC"] {
        let dir = tempfile::TempDir::new().unwrap();
        let mut command = process_server(dir.path());
        command
            .env("SKEG_SHARDS", "2")
            .env("SKEG_TEST_SHUTDOWN_FLUSH_ERROR", kind);
        let mut child = command.spawn().unwrap();
        wait_listening(dir.path(), &mut child).await;
        sigterm(&child);
        let output = tokio::time::timeout(
            Duration::from_secs(10),
            tokio::task::spawn_blocking(move || child.wait_with_output()),
        )
        .await
        .expect("process shutdown deadline")
        .unwrap()
        .unwrap();
        assert!(
            !output.status.success(),
            "a failed {kind} flush exited zero"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("final flush"),
            "{kind} was not propagated: {stderr}"
        );
        assert!(
            stderr.contains("shard 0") && stderr.contains("shard 1"),
            "shutdown stopped at the first {kind} shard error: {stderr}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn connection_deadline_reaches_the_process_exit_code_after_shards_join() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut command = process_server(dir.path());
    command.env("SKEG_SHUTDOWN_TIMEOUT_MS", "300");
    let mut child = command.spawn().unwrap();
    let addr = wait_listening(dir.path(), &mut child).await;
    // A client that stops reading: its answers cannot all be written.
    let mut stuck = idle_resp3(addr).await;
    let value = vec![b'x'; 16 << 20];
    stuck
        .write_all(&resp(&[b"SET", b"big", &value]))
        .await
        .unwrap();
    let mut ok = [0; 5];
    stuck.read_exact(&mut ok).await.unwrap();
    assert_eq!(&ok, b"+OK\r\n");
    stuck.write_all(&resp(&[b"GET", b"big"])).await.unwrap();
    let mut first = [0; 1];
    stuck.peek(&mut first).await.unwrap();
    assert_eq!(
        &first, b"$",
        "the fixture needs the value itself coming back"
    );
    sigterm(&child);
    let output = tokio::time::timeout(
        Duration::from_secs(10),
        tokio::task::spawn_blocking(move || child.wait_with_output()),
    )
    .await
    .expect("process shutdown deadline")
    .unwrap()
    .unwrap();
    drop(stuck);
    assert!(!output.status.success(), "a drain timeout exited zero");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("connection drain deadline expired"),
        "deadline did not reach the process result: {stderr}"
    );
    skeg_server::shard::ShardSet::open(dir.path(), 1)
        .expect("the process joined its shards before returning the failure");
}

/// Readiness is the listen file written or the banner on stdout, and a
/// supervisor may stop the server the moment it sees either. That stop is an
/// orderly one - the barrier runs and the process exits 0 - never the default
/// action of a SIGTERM nobody handles. `SKEG_TEST_AFTER_READY_DELAY_MS` holds
/// the process between readiness and its run loop, so the signal lands there
/// every time; the plain rounds land wherever the race puts them. Both of the
/// child's streams are read to their end throughout: a full pipe must not
/// hold the process.
#[cfg(unix)]
#[test]
fn sigterm_at_readiness_is_an_orderly_shutdown() {
    use std::io::{BufRead, Read};
    use std::time::Instant;
    for (via, held, rounds) in [
        ("listen file", true, 1),
        ("banner", true, 1),
        ("listen file", false, 10),
        ("banner", false, 10),
    ] {
        for round in 0..rounds {
            let dir = tempfile::TempDir::new().unwrap();
            let mut command = process_server(dir.path());
            if held {
                command.env("SKEG_TEST_AFTER_READY_DELAY_MS", "300");
            }
            let mut child = command.spawn().unwrap();
            let (stdout, mut stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
            let (banner_tx, banner_rx) = std::sync::mpsc::channel();
            let out = std::thread::spawn(move || {
                let mut all = String::new();
                for line in std::io::BufReader::new(stdout)
                    .lines()
                    .map_while(Result::ok)
                {
                    if line.contains(" listening on ") {
                        let _ = banner_tx.send(());
                    }
                    all.push_str(&line);
                    all.push('\n');
                }
                all
            });
            let err = std::thread::spawn(move || {
                let mut all = String::new();
                let _ = stderr.read_to_string(&mut all);
                all
            });
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let ready = match via {
                    "listen file" => std::fs::read_to_string(listen_file(dir.path()))
                        .is_ok_and(|t| t.ends_with('\n')),
                    _ => banner_rx.recv_timeout(Duration::from_millis(1)).is_ok(),
                };
                if ready {
                    break;
                }
                assert!(
                    child.try_wait().unwrap().is_none(),
                    "{via}: the server exited before readiness"
                );
                assert!(Instant::now() < deadline, "{via}: no readiness in 10 s");
            }
            sigterm(&child);
            let deadline = Instant::now() + Duration::from_secs(10);
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("{via}, round {round}: still running 10 s after SIGTERM at readiness");
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            let (out, err) = (out.join().unwrap(), err.join().unwrap());
            assert!(
                status.success(),
                "{via}{}, round {round}: SIGTERM at readiness ended the process with {status}\n--- stdout ---\n{out}--- stderr ---\n{err}",
                if held { " (held after readiness)" } else { "" }
            );
        }
    }
}

/// The operator's case: a pool's idle connection open, SIGTERM. The process
/// closes it, lands the barrier, and exits 0 well inside the drain deadline.
#[cfg(unix)]
#[tokio::test]
async fn sigterm_with_an_idle_client_exits_zero_promptly() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut command = process_server(dir.path());
    command.env("SKEG_SHUTDOWN_TIMEOUT_MS", "10000");
    let mut child = command.spawn().unwrap();
    let addr = wait_listening(dir.path(), &mut child).await;
    let mut idle = idle_resp3(addr).await;
    let started = std::time::Instant::now();
    sigterm(&child);
    let output = tokio::time::timeout(
        Duration::from_secs(20),
        tokio::task::spawn_blocking(move || child.wait_with_output()),
    )
    .await
    .expect("process shutdown deadline")
    .unwrap()
    .unwrap();
    assert!(
        output.status.success(),
        "{}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "SIGTERM took {:?} with an idle client",
        started.elapsed()
    );
    assert!(closed_by_server(&mut idle, Duration::from_secs(1)).await);
    skeg_server::shard::ShardSet::open(dir.path(), 1).expect("the store lock was released");
}
