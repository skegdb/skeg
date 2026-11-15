// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A reply held in the shard while its connection closes never reaches the
//! connection that comes after it - on the native wire with the same `req_id`,
//! on RESP for another tenant - and the next connection's own replies are
//! its own. The shard holds the first read at `SearchFailpoint::ShardHoldsTheRead`
//! (keyed by the key as its owner wrote it).

use bytes::BytesMut;
use skeg_proto::{FrameParser, Op, decode_value_response, encode_get, encode_set};
use skeg_server::failpoint::{
    SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
};
use skeg_server::{AnonymousPolicy, Server, TenantBackend, TenantId};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

const HOLD: SearchFailpoint = SearchFailpoint::ShardHoldsTheRead;

fn native_frame(s: &mut TcpStream) -> Option<skeg_proto::Frame> {
    let mut parser = FrameParser::new();
    let mut buf = BytesMut::new();
    let mut tmp = [0u8; 4096];
    loop {
        if let Some(f) = parser.feed(&mut buf).unwrap() {
            return Some(f);
        }
        match s.read(&mut tmp) {
            Ok(0) => return None,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return None;
            }
            Err(e) => panic!("{e}"),
        }
    }
}

async fn serving(
    server: Server,
    native: bool,
) -> (
    SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<std::io::Result<()>>,
) {
    let addr = server.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let until = async move {
        let _ = stopped.await;
        Ok(())
    };
    let task = if native {
        tokio::spawn(server.run_until(until))
    } else {
        tokio::spawn(server.run_resp3_until(until))
    };
    (addr, stop, task)
}

/// The native wire: Alice's GET 7 held, Alice gone; Bob's GET 7 answers
/// Bob's value, and nothing more reaches Bob once Alice's read is let go.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_native_reply_never_reaches_the_next_connection_with_its_req_id() {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 1)
        .await
        .unwrap();
    let (addr, stop, task) = serving(server, true).await;
    let (alice_key, bob_key) = (
        format!("rc-alice-{}", addr.port()),
        format!("rc-bob-{}", addr.port()),
    );
    {
        let (a, b) = (alice_key.clone(), bob_key.clone());
        tokio::task::spawn_blocking(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            for (id, k, v) in [(1, &a, "alice"), (2, &b, "bob")] {
                s.write_all(&encode_set(
                    id,
                    k.as_bytes(),
                    v.as_bytes(),
                    skeg_proto::Flags::empty(),
                ))
                .unwrap();
                assert_eq!(native_frame(&mut s).unwrap().header.op, Op::Ok);
            }
        })
        .await
        .unwrap();
    }
    arm_search_gate_at(HOLD, &alice_key);
    let alice = {
        let k = alice_key.clone();
        tokio::task::spawn_blocking(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(&encode_get(7, k.as_bytes())).unwrap();
            s
        })
        .await
        .unwrap()
    };
    wait_search_reached(HOLD, &alice_key).await;
    drop(alice);
    let k = bob_key.clone();
    let mut bob = tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(&encode_get(7, k.as_bytes())).unwrap();
        let first = native_frame(&mut s).expect("Bob's own reply");
        (s, first)
    })
    .await
    .unwrap();
    assert_eq!(bob.1.header.req_id, 7);
    assert_eq!(
        decode_value_response(&bob.1.payload).as_deref(),
        Some(b"bob".as_slice()),
        "Bob read someone else's value"
    );
    release_search_gate_at(HOLD, &alice_key);
    let late = tokio::task::spawn_blocking(move || {
        bob.0
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        native_frame(&mut bob.0)
    })
    .await
    .unwrap();
    assert!(
        late.is_none(),
        "a reply reached Bob after his own: {late:?}"
    );
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(20), task).await;
}

struct Backend;
fn tenant(user: &str) -> TenantId {
    TenantId::from_bytes([if user == "alice" { 1 } else { 2 }; 16])
}
impl TenantBackend for Backend {
    fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
        ((user == "alice" || user == "bob") && password == b"pw").then(|| tenant(user))
    }
    fn has_tenant(&self, t: TenantId) -> bool {
        t == tenant("alice") || t == tenant("bob")
    }
    fn anonymous_policy(&self) -> AnonymousPolicy {
        AnonymousPolicy::Strict
    }
}

struct Resp {
    s: TcpStream,
    r: BufReader<TcpStream>,
}
impl Resp {
    fn new(addr: SocketAddr, user: &str) -> Self {
        let s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut c = Self {
            r: BufReader::new(s.try_clone().unwrap()),
            s,
        };
        assert!(
            c.call(&["HELLO", "3", "AUTH", user, "pw"]).starts_with('%'),
            "login"
        );
        c
    }
    fn send(&mut self, args: &[&str]) {
        write!(self.s, "*{}\r\n", args.len()).unwrap();
        for a in args {
            write!(self.s, "${}\r\n{}\r\n", a.len(), a).unwrap();
        }
    }
    fn call(&mut self, args: &[&str]) -> String {
        self.send(args);
        self.read()
    }
    /// One reply as text: a bulk's body, or the first line.
    fn read(&mut self) -> String {
        let mut line = String::new();
        self.r.read_line(&mut line).unwrap();
        let (marker, rest) = line.trim_end().split_at(1);
        match marker {
            "$" => {
                let n: usize = rest.parse().unwrap();
                let mut body = vec![0u8; n + 2];
                self.r.read_exact(&mut body).unwrap();
                String::from_utf8_lossy(&body[..n]).into_owned()
            }
            "*" | "%" => {
                let n: usize = rest.parse().unwrap();
                for _ in 0..n * if marker == "%" { 2 } else { 1 } {
                    self.read();
                }
                line
            }
            _ => line,
        }
    }
}

/// RESP: Alice's GET held, Alice gone; Bob - another tenant - reads his own
/// key and is Bob, and Alice's reply never arrives once let go.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_resp_reply_never_reaches_the_next_tenant_s_connection() {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 1)
        .await
        .unwrap()
        .with_tenant_backend(Arc::new(Backend));
    let (addr, stop, task) = serving(server, false).await;
    let port = addr.port();
    let (alice_key, bob_key) = (format!("rc-a-{port}"), format!("rc-b-{port}"));
    {
        let (a, b) = (alice_key.clone(), bob_key.clone());
        tokio::task::spawn_blocking(move || {
            assert!(
                Resp::new(addr, "alice")
                    .call(&["SET", &a, "alice-value"])
                    .starts_with("+OK")
            );
            assert!(
                Resp::new(addr, "bob")
                    .call(&["SET", &b, "bob-value"])
                    .starts_with("+OK")
            );
        })
        .await
        .unwrap();
    }
    arm_search_gate_at(HOLD, &alice_key);
    let alice = {
        let k = alice_key.clone();
        tokio::task::spawn_blocking(move || {
            let mut c = Resp::new(addr, "alice");
            c.send(&["GET", &k]);
            c
        })
        .await
        .unwrap()
    };
    wait_search_reached(HOLD, &alice_key).await;
    drop(alice);
    let k = bob_key.clone();
    let mut bob = tokio::task::spawn_blocking(move || {
        let mut c = Resp::new(addr, "bob");
        let got = c.call(&["GET", &k]);
        let who = c.call(&["SKEG.WHOAMI"]);
        (c, got, who)
    })
    .await
    .unwrap();
    assert_eq!(bob.1, "bob-value", "Bob read someone else's reply");
    assert!(
        bob.2.contains(&tenant("bob").to_string()),
        "Bob is not Bob: {}",
        bob.2
    );
    release_search_gate_at(HOLD, &alice_key);
    let late = tokio::task::spawn_blocking(move || {
        bob.0
            .s
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let mut line = String::new();
        bob.0.r.read_line(&mut line).map(|_| line)
    })
    .await
    .unwrap();
    if let Ok(line) = &late {
        assert!(
            line.is_empty(),
            "a reply reached Bob after his own: {line:?}"
        );
    }
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(20), task).await;
}
