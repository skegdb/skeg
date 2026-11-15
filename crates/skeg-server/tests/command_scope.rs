// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The store-wide operator commands on both listeners: global SKEG.STATS,
//! SKEG.SHARDS and SKEG.RECLAIM over RESP, Stats and Shards on the native
//! wire. With a tenant backend only its verified admin runs them, whatever
//! the admin channel; without one, only a loopback peer of a server started
//! with the loopback channel, and by default nobody. The peer's facts come
//! from the accepted socket; remote and unknown peers are the predicate's
//! unit tests (`admin_channel.rs`), a public port is not opened here.
use bytes::BytesMut;
use skeg_proto::{
    ErrCode, FrameParser, HEADER_LEN, Op, decode_err_response, encode_shards, encode_stats,
};
use skeg_server::{AdminChannel, AnonymousPolicy, Server, TenantBackend, TenantId};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_skeg");

#[derive(Debug)]
enum Reply {
    Ok(String),
    Error(String),
}

struct Conn {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}

impl Conn {
    fn new(addr: SocketAddr) -> Self {
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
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
        let mut text = String::new();
        let error = self.read(&mut text, 0);
        if error {
            Reply::Error(text)
        } else {
            Reply::Ok(text)
        }
    }

    /// One reply, its text appended to `out`; true if it is an error.
    fn read(&mut self, out: &mut String, depth: usize) -> bool {
        assert!(depth < 8, "fixture reply too deep");
        let mut line = String::new();
        assert!(
            self.reader.read_line(&mut line).unwrap() > 0,
            "EOF before reply"
        );
        let body = line.trim_end_matches("\r\n");
        let (marker, rest) = body.split_at(1);
        match marker {
            "-" => {
                out.push_str(rest);
                true
            }
            "+" | ":" | "_" | "#" | "," => {
                out.push_str(rest);
                false
            }
            "$" | "=" | "!" => {
                let n: usize = rest.parse().unwrap();
                let mut bytes = vec![0; n + 2];
                self.reader.read_exact(&mut bytes).unwrap();
                out.push_str(&String::from_utf8_lossy(&bytes[..n]));
                marker == "!"
            }
            "*" | "%" | "~" => {
                let n: usize = rest.parse().unwrap();
                let items = if marker == "%" { n * 2 } else { n };
                for _ in 0..items {
                    out.push(' ');
                    self.read(out, depth + 1);
                }
                false
            }
            _ => panic!("unexpected reply {line:?}"),
        }
    }
}

struct Backend {
    strict: bool,
}

fn tenant(name: &str) -> TenantId {
    TenantId::from_bytes([if name == "ops" { 9 } else { 1 }; 16])
}

impl TenantBackend for Backend {
    fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
        ((user == "ops" || user == "a") && password == b"pw").then(|| tenant(user))
    }
    fn has_tenant(&self, id: TenantId) -> bool {
        id == tenant("ops") || id == tenant("a")
    }
    fn is_admin(&self, id: TenantId) -> bool {
        id == tenant("ops")
    }
    fn anonymous_policy(&self) -> AnonymousPolicy {
        if self.strict {
            AnonymousPolicy::Strict
        } else {
            AnonymousPolicy::Lenient
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Profile {
    Absent,
    Lenient,
    Strict,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Caller {
    Anonymous,
    Tenant,
    Admin,
}

/// What an operator's answer holds: content, not only the absence of an error.
fn holds_figures(command: &str, text: &str) -> bool {
    match command {
        "SKEG.STATS" => text.contains("n_keys="),
        "SKEG.SHARDS" => text.contains("shard"),
        "SKEG.RECLAIM" => text.parse::<i64>().is_ok_and(|n| n >= 0),
        _ => unreachable!(),
    }
}

fn sweep(addr: SocketAddr, profile: Profile, channel: AdminChannel) {
    for caller in [Caller::Anonymous, Caller::Tenant, Caller::Admin] {
        if profile == Profile::Absent && caller != Caller::Anonymous {
            continue; // no backend: no login to be anyone else
        }
        let mut c = Conn::new(addr);
        let hello = match caller {
            Caller::Anonymous => c.call(&["HELLO", "3"]),
            Caller::Tenant => c.call(&["HELLO", "3", "AUTH", "a", "pw"]),
            Caller::Admin => c.call(&["HELLO", "3", "AUTH", "ops", "pw"]),
        };
        let strict_anonymous = profile == Profile::Strict && caller == Caller::Anonymous;
        if !strict_anonymous {
            assert!(
                matches!(hello, Reply::Ok(_)),
                "{profile:?} {caller:?}: {hello:?}"
            );
        }
        let operator = match profile {
            Profile::Absent => channel == AdminChannel::Loopback,
            _ => caller == Caller::Admin,
        };
        for command in ["SKEG.STATS", "SKEG.SHARDS", "SKEG.RECLAIM"] {
            let context = format!("{profile:?}, {channel:?}, {caller:?}, {command}");
            match c.call(&[command]) {
                Reply::Ok(text) if operator => {
                    assert!(holds_figures(command, text.trim()), "{context}: {text}")
                }
                Reply::Error(text) if !operator => {
                    let why = if strict_anonymous {
                        "NOAUTH"
                    } else {
                        "admin privileges required"
                    };
                    assert!(text.contains(why), "{context}: {text}");
                    assert!(!text.contains("n_keys="), "{context}: figures in a refusal");
                }
                other => panic!("{context}: operator={operator}, answered {other:?}"),
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_the_operator_runs_the_store_wide_commands_on_resp() {
    for profile in [Profile::Absent, Profile::Lenient, Profile::Strict] {
        for channel in [AdminChannel::None, AdminChannel::Loopback] {
            let dir = tempfile::tempdir().unwrap();
            let mut server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 1)
                .await
                .unwrap()
                .with_admin_channel(channel);
            if profile != Profile::Absent {
                server = server.with_tenant_backend(Arc::new(Backend {
                    strict: profile == Profile::Strict,
                }));
            }
            let addr = server.local_addr().unwrap();
            let (stop, stopped) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(server.run_resp3_until(async move {
                let _ = stopped.await;
                Ok(())
            }));
            let result = tokio::task::spawn_blocking(move || sweep(addr, profile, channel)).await;
            let _ = stop.send(());
            let _ = tokio::time::timeout(Duration::from_secs(20), task)
                .await
                .expect("listener drained");
            result.expect("scope sweep failed");
        }
    }
}

fn native_call(addr: SocketAddr, request: &[u8]) -> skeg_proto::Frame {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(request).unwrap();
    let mut header = [0u8; HEADER_LEN];
    s.read_exact(&mut header).unwrap();
    let length = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    let mut bytes = BytesMut::from(header.as_slice());
    bytes.resize(HEADER_LEN + length, 0);
    s.read_exact(&mut bytes[HEADER_LEN..]).unwrap();
    FrameParser::new().feed(&mut bytes).unwrap().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_the_operator_reads_the_store_wide_figures_on_the_native_wire() {
    for channel in [AdminChannel::None, AdminChannel::Loopback] {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 1)
            .await
            .unwrap()
            .with_admin_channel(channel);
        let addr = server.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(server.run_until(async move {
            let _ = stopped.await;
            Ok(())
        }));
        let result = tokio::task::spawn_blocking(move || {
            for (name, request) in [("Stats", encode_stats(7)), ("Shards", encode_shards(7))] {
                let reply = native_call(addr, &request);
                if channel == AdminChannel::Loopback {
                    assert_eq!(reply.header.op, Op::Ok, "{name} on the loopback channel");
                    assert!(!reply.payload.is_empty(), "{name}: figures");
                } else {
                    assert_eq!(reply.header.op, Op::Err, "{name} answered with no operator");
                    let error = decode_err_response(&reply.payload).expect("typed error");
                    assert_eq!(error.code, Some(ErrCode::InvalidRequest));
                    assert!(
                        error.message.contains("admin privileges required"),
                        "{name}: {error:?}"
                    );
                }
            }
        })
        .await;
        let _ = stop.send(());
        let _ = tokio::time::timeout(Duration::from_secs(20), task)
            .await
            .expect("listener drained");
        result.expect("native scope sweep failed");
    }
}

#[test]
fn admin_channel_with_a_tenant_backend_refuses_to_start() {
    let dir = tempfile::tempdir().unwrap();
    let auth = dir.path().join("auth.kdb");
    std::fs::write(&auth, b"").unwrap();
    for (args, why) in [
        (
            vec![
                "--admin-channel",
                "loopback",
                "--tenant-auth",
                auth.to_str().unwrap(),
            ],
            "--admin-channel is for a server without --tenant-auth",
        ),
        (
            vec![
                "--admin-channel",
                "none",
                "--tenant-auth",
                auth.to_str().unwrap(),
            ],
            "--admin-channel is for a server without --tenant-auth",
        ),
        (vec!["--admin-channel", "everyone"], "unknown admin channel"),
        (vec!["--admin-channel"], "--admin-channel"),
    ] {
        let out = std::process::Command::new(BIN)
            .args(&args)
            .args([
                "--addr",
                "127.0.0.1:0",
                "--data-dir",
                dir.path().join("data").to_str().unwrap(),
            ])
            .env_remove("SKEG_ADMIN_CHANNEL")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(why), "{args:?}: {stderr}");
    }
}
