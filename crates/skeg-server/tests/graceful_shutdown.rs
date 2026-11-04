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
async fn wait_listening(dir: &std::path::Path, child: &mut std::process::Child) -> std::net::SocketAddr {
    let listen = listen_file(dir);
    let listening = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            // Written whole once its line ends.
            let addr = std::fs::read_to_string(&listen)
                .ok()
                .and_then(|text| text.strip_suffix('\n')?.replacen(' ', ":", 1).parse::<std::net::SocketAddr>().ok());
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

#[tokio::test]
async fn an_idle_connection_past_the_deadline_makes_shutdown_fail() {
    let failures_before = skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownFailures);
    let timeouts_before =
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownConnectionTimeouts);
    let dir = tempfile::TempDir::new().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
    let run = tokio::spawn(server.run_resp3_until_with_timeout(
        async move {
            stop_rx.await.map_err(io::Error::other)?;
            Ok(())
        },
        Duration::from_millis(50),
    ));
    let _idle = TcpStream::connect(addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    stop_tx.send(()).unwrap();

    let err = run.await.unwrap().unwrap_err();
    assert!(
        err.to_string().contains("deadline"),
        "deadline failure was not named: {err}"
    );
    assert!(
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownFailures) > failures_before
    );
    assert!(
        skeg_telemetry::counter_value(skeg_telemetry::Counter::ShutdownConnectionTimeouts)
            > timeouts_before
    );
    skeg_server::shard::ShardSet::open(dir.path(), 1)
        .expect("workers were joined and the store lock released");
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
    command.env("SKEG_SHUTDOWN_TIMEOUT_MS", "50");
    let mut child = command.spawn().unwrap();
    let addr = wait_listening(dir.path(), &mut child).await;
    let _idle = TcpStream::connect(addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    sigterm(&child);
    let output = tokio::time::timeout(
        Duration::from_secs(10),
        tokio::task::spawn_blocking(move || child.wait_with_output()),
    )
    .await
    .expect("process shutdown deadline")
    .unwrap()
    .unwrap();
    assert!(!output.status.success(), "a drain timeout exited zero");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("connection drain deadline expired"),
        "deadline did not reach the process result: {stderr}"
    );
    skeg_server::shard::ShardSet::open(dir.path(), 1)
        .expect("the process joined its shards before returning the failure");
}
