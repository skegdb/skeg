// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The vendored RESP adapter against a real `skeg` server: ensure creates the
//! index, records go in, a tenant opened afresh reads dim and count back
//! through INFO and finds them by search; a second ensure takes the existing
//! index, one of another dimension is refused. The server is the binary named
//! by `SKEG_E2E_BIN`, started on a free port over a fresh directory.
//!
//!   `SKEG_E2E_BIN=target/debug/skeg` cargo test -p skeg-multi-tenant \
//!       --features live-attach --test `adapter_e2e` -- --ignored
#![cfg(feature = "live-attach")]

use skeg_rigging::{QueryFiltered, RecordId, RecordMeta, TenantId};
use skeg_rigging_net::NetError;
use skeg_rigging_net_resp3::{Resp3Connection, Resp3Tenant, Resp3Writer};
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Server {
    child: Child,
    endpoint: String,
    _dir: tempfile::TempDir,
}

impl Server {
    fn start() -> Self {
        let bin =
            std::env::var("SKEG_E2E_BIN").expect("SKEG_E2E_BIN names the skeg binary under test");
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let dir = tempfile::tempdir().unwrap();
        let endpoint = format!("127.0.0.1:{port}");
        let child = Command::new(bin)
            .args(["--addr", &endpoint, "--data-dir"])
            .arg(dir.path())
            .env("SKEG_SHARDS", "2")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while std::net::TcpStream::connect(&endpoint).is_err() {
            assert!(Instant::now() < deadline, "the server did not listen");
            std::thread::sleep(Duration::from_millis(50));
        }
        Self {
            child,
            endpoint,
            _dir: dir,
        }
    }
    fn connect(&self) -> Resp3Connection {
        Resp3Connection::connect(&self.endpoint, None).unwrap()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn basis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; 4];
    v[i % 4] = 1.0;
    v
}

#[test]
#[ignore = "needs SKEG_E2E_BIN: a skeg binary to start"]
fn the_adapter_round_trips_against_the_real_server() {
    let server = Server::start();
    let mut writer =
        Resp3Writer::ensure(server.connect(), 4, "e2e").expect("ensure creates the index");
    for i in 0..3u64 {
        writer
            .insert(
                RecordId(i),
                &basis(i as usize),
                true,
                vec![format!("t{i}")],
                format!("payload-{i}").into_bytes(),
            )
            .expect("insert");
    }
    drop(writer);

    let tenant = Resp3Tenant::from_connection(server.connect(), TenantId([0; 16]), "e2e")
        .expect("INFO read");
    assert_eq!(skeg_rigging::IterVectors::embedding_dim(&tenant), 4);
    assert_eq!(skeg_rigging::IterVectors::record_count(&tenant), 3);
    let all = |_: &RecordMeta<'_>| true;
    let hits = tenant.query_filtered(&basis(1), 3, &all).expect("search");
    assert_eq!(
        hits.first().map(|h| h.record_id),
        Some(RecordId(1)),
        "{hits:?}"
    );

    Resp3Writer::ensure(server.connect(), 4, "e2e").expect("ensure takes the existing index");
    // The server refuses IFNOTEXISTS over an index of another dimension;
    // the adapter's INFO check is the second line, for a server that would not.
    match Resp3Writer::ensure(server.connect(), 8, "e2e") {
        Err(NetError::Remote(message)) => assert!(message.contains("different dim"), "{message}"),
        Err(NetError::Protocol(message)) => assert!(message.contains("dim 4"), "{message}"),
        other => panic!("an index of another dimension was taken: {:?}", other.err()),
    }
    match Resp3Tenant::from_connection(server.connect(), TenantId([0; 16]), "absent") {
        Err(NetError::Remote(message)) => assert!(message.contains("not found"), "{message}"),
        other => panic!("a missing index: {:?}", other.err()),
    }
}
