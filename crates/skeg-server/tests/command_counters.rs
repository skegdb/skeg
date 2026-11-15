// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! INCR/DECR/INCRBY/DECRBY on the real listener and shard set: concurrent
//! updates of one counter from many connections all count, a refused update
//! leaves the counter as it was, the tenant's disk limit holds, and a serve
//! server writes nothing. The interleavings against SET, DEL, APPEND and
//! MSET are driven by hand in `skeg-core` (`vlog_counter_tests.rs`).
use skeg_server::Server;
use skeg_server::admission::AdmissionError;
use skeg_server::shard::{ShardError, ShardSet};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

#[derive(Debug, PartialEq)]
enum Reply {
    Simple(String),
    Error(String),
    Bulk(Vec<u8>),
    Integer(i64),
    Null,
}

struct Conn {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}

impl Conn {
    fn new(addr: SocketAddr) -> Self {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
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
        let mut line = String::new();
        assert!(
            self.reader.read_line(&mut line).unwrap() > 0,
            "EOF before reply"
        );
        let body = line.trim_end_matches("\r\n").to_owned();
        match line.as_bytes()[0] {
            b'+' => Reply::Simple(body[1..].into()),
            b'-' => Reply::Error(body[1..].into()),
            b':' => Reply::Integer(body[1..].parse().unwrap()),
            b'_' => Reply::Null,
            b'$' if &body[1..] == "-1" => Reply::Null,
            b'$' => {
                let n: usize = body[1..].parse().unwrap();
                let mut bytes = vec![0; n + 2];
                std::io::Read::read_exact(&mut self.reader, &mut bytes).unwrap();
                bytes.truncate(n);
                Reply::Bulk(bytes)
            }
            _ => panic!("unexpected reply {line:?}"),
        }
    }
}

/// Run `scenario` against a listener over a fresh store of `shards` shards.
async fn on_listener(shards: usize, scenario: impl FnOnce(SocketAddr) + Send + 'static) {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), shards, 1)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let mut task = tokio::spawn(server.run_resp3_until(async move {
        let _ = stopped.await;
        Ok(())
    }));
    let result = tokio::task::spawn_blocking(move || scenario(addr)).await;
    let _ = stop.send(());
    let shutdown = tokio::time::timeout(Duration::from_secs(20), &mut task).await;
    if shutdown.is_err() {
        task.abort();
        let _ = task.await;
        panic!("listener did not drain in 20 seconds");
    }
    result.expect("counter scenario failed");
}

/// Eight connections, five hundred increments each, one counter: every reply
/// a distinct value from 1 to 4000 and the counter 4000 at the end. Two
/// shards, so the counter's shard serves the other's keys' traffic too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_increments_of_one_counter_all_count() {
    on_listener(2, |addr| {
        const CONNS: usize = 8;
        const EACH: usize = 500;
        let workers: Vec<_> = (0..CONNS)
            .map(|i| {
                std::thread::spawn(move || {
                    let mut c = Conn::new(addr);
                    (0..EACH)
                        .map(|n| {
                            if n % 50 == 0 {
                                let other = format!("other-{i}-{n}");
                                assert_eq!(
                                    c.call(&["SET", &other, "x"]),
                                    Reply::Simple("OK".into())
                                );
                            }
                            match c.call(&["INCR", "hits"]) {
                                Reply::Integer(v) => v,
                                other => panic!("INCR answered {other:?}"),
                            }
                        })
                        .collect::<Vec<i64>>()
                })
            })
            .collect();
        let mut seen: Vec<i64> = workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect();
        seen.sort_unstable();
        let total = (CONNS * EACH) as i64;
        let lost = (1..=total)
            .filter(|v| seen.binary_search(v).is_err())
            .count();
        assert_eq!(lost, 0, "{lost} increments lost: values never answered");
        assert_eq!(
            seen,
            (1..=total).collect::<Vec<_>>(),
            "every value answered once"
        );
        let mut c = Conn::new(addr);
        assert_eq!(
            c.call(&["GET", "hits"]),
            Reply::Bulk(total.to_string().into_bytes())
        );
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_update_leaves_the_counter_as_it_was() {
    on_listener(1, |addr| {
        let mut c = Conn::new(addr);
        let max = i64::MAX.to_string();
        let below = (i64::MAX - 1).to_string();
        let min = i64::MIN.to_string();
        assert_eq!(c.call(&["SET", "top", &below]), Reply::Simple("OK".into()));
        assert_eq!(c.call(&["INCR", "top"]), Reply::Integer(i64::MAX));
        let overflow =
            Reply::Error("ERR [INTEGER_OVERFLOW] increment or decrement would overflow".into());
        assert_eq!(c.call(&["INCR", "top"]), overflow);
        assert_eq!(c.call(&["INCRBY", "top", "1"]), overflow);
        assert_eq!(
            c.call(&["GET", "top"]),
            Reply::Bulk(max.clone().into_bytes())
        );

        assert_eq!(c.call(&["SET", "bottom", &min]), Reply::Simple("OK".into()));
        assert_eq!(c.call(&["DECR", "bottom"]), overflow);
        assert_eq!(c.call(&["DECRBY", "bottom", "1"]), overflow);
        assert_eq!(
            c.call(&["GET", "bottom"]),
            Reply::Bulk(min.clone().into_bytes())
        );

        // -1 - MIN is MAX, which fits: DECRBY MIN is refused for its delta.
        assert_eq!(c.call(&["SET", "d", "-1"]), Reply::Simple("OK".into()));
        assert_eq!(
            c.call(&["DECRBY", "d", &min]),
            Reply::Error("ERR [INTEGER_OVERFLOW] value out of range".into())
        );
        assert_eq!(c.call(&["GET", "d"]), Reply::Bulk(b"-1".to_vec()));
        assert_eq!(c.call(&["DECRBY", "d", "7"]), Reply::Integer(-8));

        assert_eq!(c.call(&["SET", "word", "abc"]), Reply::Simple("OK".into()));
        let not_integer =
            Reply::Error("ERR [NOT_INTEGER] value is not an integer or out of range".into());
        assert_eq!(c.call(&["INCR", "word"]), not_integer);
        assert_eq!(c.call(&["DECRBY", "word", "1"]), not_integer);
        assert_eq!(c.call(&["GET", "word"]), Reply::Bulk(b"abc".to_vec()));

        assert_eq!(
            c.call(&["INCRBY", "fresh", "-4"]),
            Reply::Integer(-4),
            "an absent counter is 0"
        );
        assert_eq!(c.call(&["DECR", "fresh"]), Reply::Integer(-5));
    })
    .await;
}

/// The tenant's disk limit reaches the shard with the update: a counter whose
/// next value takes another record unit is refused at the limit, typed.
#[tokio::test]
async fn an_update_is_held_to_the_tenant_s_disk_limit() {
    const T: u128 = 0xC05;
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    // A key whose record of a one-byte value fills its 128-byte unit.
    let mut key = T.to_le_bytes().to_vec();
    key.resize(128 - skeg_core::record::HEADER_SIZE - 1, b'q');
    let view = |limit| shards.tenant(T).with_disk_limit(limit);
    view(None)
        .set(&key, b"9", skeg_core::Durability::Kernel)
        .await
        .unwrap();
    let used = shards.tenant_disk_bytes(T);
    match view(Some(used))
        .incr_by(&key, 1, skeg_core::Durability::Kernel)
        .await
    {
        Err(ShardError::Admission(AdmissionError::DiskQuota { tenant, limit, .. })) => {
            assert_eq!((tenant, limit), (T, used));
        }
        other => panic!("9 -> 10 at the limit: {other:?}"),
    }
    assert_eq!(
        view(None).get(&key).await.unwrap().as_deref(),
        Some(b"9".as_slice())
    );
    assert_eq!(shards.tenant_disk_bytes(T), used);
    assert_eq!(
        view(Some(used + 128))
            .incr_by(&key, 1, skeg_core::Durability::Kernel)
            .await
            .unwrap(),
        Ok(10)
    );
}

/// A serve server answers no counter update and changes nothing on disk.
#[tokio::test]
async fn a_serve_server_writes_no_counter() {
    let dir = tempfile::TempDir::new().unwrap();
    {
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards
            .tenant(0)
            .set(b"c", b"1", skeg_core::Durability::Kernel)
            .await
            .unwrap();
        shards.write_snapshot_and_payload_indexes().await;
    }
    let before = inventory(dir.path());
    let addr = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let server = Server::bind_serve_full_mmap(
        &addr.to_string(),
        dir.path(),
        skeg_vector::QuantKind::TurboQuant { bits: 2 },
        1,
        false,
        false,
    )
    .await
    .unwrap();
    let got = server
        .shards()
        .tenant(0)
        .incr_by(b"c", 1, skeg_core::Durability::Kernel)
        .await;
    assert!(got.is_err(), "serve answered a counter update: {got:?}");
    assert_eq!(
        server
            .shards()
            .tenant(0)
            .get(b"c")
            .await
            .unwrap()
            .as_deref(),
        Some(b"1".as_slice())
    );
    drop(server);
    assert!(
        inventory(dir.path()) == before,
        "a serve counter update changed the store"
    );
}

fn inventory(root: &std::path::Path) -> Vec<(std::path::PathBuf, Option<Vec<u8>>)> {
    fn walk(
        root: &std::path::Path,
        dir: &std::path::Path,
        out: &mut Vec<(std::path::PathBuf, Option<Vec<u8>>)>,
    ) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let relative = path.strip_prefix(root).unwrap().to_owned();
            if path.is_dir() {
                out.push((relative, None));
                walk(root, &path, out);
            } else {
                out.push((relative, Some(std::fs::read(&path).unwrap())));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
