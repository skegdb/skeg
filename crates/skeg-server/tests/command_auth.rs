// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! HELLO AUTH on the listener: refused without a backend, and a refused authentication leaves the session as it was.
use skeg_server::{AnonymousPolicy, Server, TenantBackend, TenantId};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, PartialEq)]
enum Reply {
    Simple(String),
    Error(String),
    Bulk(Vec<u8>),
    Integer(i64),
    Array(Vec<Reply>),
    Map(Vec<Reply>),
    Null,
    Boolean(bool),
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
        stream
            .set_write_timeout(Some(Duration::from_secs(10)))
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
        self.reply(0)
    }
    fn reply(&mut self, depth: usize) -> Reply {
        assert!(depth < 32, "fixture reply too deep");
        let mut line = String::new();
        assert!(
            self.reader.read_line(&mut line).unwrap() > 0,
            "EOF before reply"
        );
        assert!(line.ends_with("\r\n"), "reply without CRLF");
        let body = &line[1..line.len() - 2];
        match line.as_bytes()[0] {
            b'+' => Reply::Simple(body.into()),
            b'-' => Reply::Error(body.into()),
            b':' => Reply::Integer(body.parse().unwrap()),
            b'_' => Reply::Null,
            b'#' => match body {
                "t" => Reply::Boolean(true),
                "f" => Reply::Boolean(false),
                _ => panic!("invalid RESP3 boolean"),
            },
            b'$' => {
                let n: i64 = body.parse().unwrap();
                if n == -1 {
                    return Reply::Null;
                }
                assert!((0..=65536).contains(&n));
                let mut bytes = vec![0; n as usize];
                self.reader.read_exact(&mut bytes).unwrap();
                let mut crlf = [0; 2];
                self.reader.read_exact(&mut crlf).unwrap();
                assert_eq!(&crlf, b"\r\n");
                Reply::Bulk(bytes)
            }
            marker @ (b'*' | b'%') => {
                let n: usize = body.parse().unwrap();
                assert!(n <= 1024);
                let count = if marker == b'%' { n * 2 } else { n };
                let items = (0..count).map(|_| self.reply(depth + 1)).collect();
                if marker == b'%' {
                    Reply::Map(items)
                } else {
                    Reply::Array(items)
                }
            }
            _ => panic!("unexpected reply {line:?}"),
        }
    }
}

// Authentication result is controlled; listener, dispatch, protocol encoding,
// tenant scoping and storage are real. This does not test Argon2 or auth.kdb.
struct Backend {
    strict: bool,
}
fn owner(user: &str) -> TenantId {
    TenantId::from_bytes([if user == "u" { 1 } else { 2 }; 16])
}
impl TenantBackend for Backend {
    fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
        ((user == "u" || user == "v") && password == b"valid-password").then(|| owner(user))
    }
    fn has_tenant(&self, id: TenantId) -> bool {
        id == owner("u") || id == owner("v")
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
enum Credentials {
    Absent,
    Valid,
    Invalid,
}

fn expect_protocol(reply: &Reply, version: u8, context: &str) {
    assert!(
        if version == 3 {
            matches!(reply, Reply::Map(_))
        } else {
            matches!(reply, Reply::Array(_))
        },
        "wrong negotiated protocol in {context}: {reply:?}"
    );
}
fn noauth(reply: &Reply) -> bool {
    matches!(reply, Reply::Error(message) if message.starts_with("NOAUTH"))
}
fn whoami(id: TenantId, enabled: bool) -> Reply {
    Reply::Bulk(
        format!(
            "tenant={id} mode={}",
            if enabled {
                "tenant-aware"
            } else {
                "single-tenant"
            }
        )
        .into_bytes(),
    )
}

fn matrix(addr: SocketAddr, profile: Profile) {
    for version in [2, 3] {
        for credentials in [
            Credentials::Absent,
            Credentials::Valid,
            Credentials::Invalid,
        ] {
            let mut c = Conn::new(addr);
            let version_text = version.to_string();
            let password = if credentials == Credentials::Valid {
                "valid-password"
            } else {
                "unique-rejected-secret"
            };
            let answer = match credentials {
                Credentials::Absent => c.call(&["HELLO", &version_text]),
                _ => c.call(&["HELLO", &version_text, "AUTH", "u", password]),
            };
            // Clear the process-wide per-IP failure counter using a separate
            // successful login before assertions. Tests never disable the
            // production throttle or infer authentication from elapsed time.
            if profile != Profile::Absent && credentials == Credentials::Invalid {
                let mut recovery = Conn::new(addr);
                let cleared = recovery.call(&["HELLO", "3", "AUTH", "u", "valid-password"]);
                expect_protocol(&cleared, 3, "throttle reset via successful login");
            }
            let success = match profile {
                Profile::Absent => credentials == Credentials::Absent,
                Profile::Lenient => credentials != Credentials::Invalid,
                Profile::Strict => credentials == Credentials::Valid,
            };
            let context = format!("{profile:?}, HELLO {version}, {credentials:?}");
            if success {
                expect_protocol(&answer, version, &context);
            } else {
                match (&answer, profile, credentials) {
                    (Reply::Error(text), Profile::Absent, _) => assert!(
                        text.contains("without --tenant-auth"),
                        "{context}: {answer:?}"
                    ),
                    (Reply::Error(text), Profile::Strict, Credentials::Absent) => {
                        assert!(text.starts_with("NOAUTH"), "{context}: {answer:?}")
                    }
                    (Reply::Error(text), _, Credentials::Invalid) => {
                        assert!(text.starts_with("WRONGPASS"), "{context}: {answer:?}")
                    }
                    _ => panic!("HELLO was not rejected as required: {context}: {answer:?}"),
                }
                assert!(
                    !format!("{answer:?}").contains(password),
                    "error disclosed the supplied password"
                );
            }
            let authenticated = profile != Profile::Absent && credentials == Credentials::Valid;
            let identity = c.call(&["SKEG.WHOAMI"]);
            let next = c.call(&["PING"]);
            let caps = c.call(&["SKEG.CAPABILITIES"]);
            if profile == Profile::Strict && !authenticated {
                assert!(
                    noauth(&identity) && noauth(&next) && noauth(&caps),
                    "strict unauthenticated session was admitted: {context}"
                );
            } else {
                assert_eq!(
                    identity,
                    whoami(
                        if authenticated {
                            owner("u")
                        } else {
                            TenantId::ZERO
                        },
                        profile != Profile::Absent
                    ),
                    "{context}"
                );
                assert_eq!(next, Reply::Simple("PONG".into()), "{context}");
                // Unlike PONG, map/array encoding distinguishes RESP3/RESP2.
                expect_protocol(&caps, if success { version } else { 2 }, &context);
            }
        }
    }
}

fn reauthentication(addr: SocketAddr, profile: Profile) {
    assert_ne!(profile, Profile::Absent);
    for original in [2u8, 3] {
        let mut c = Conn::new(addr);
        let original_text = original.to_string();
        let before = c.call(&[
            "HELLO",
            &original_text,
            "AUTH",
            "u",
            "valid-password",
            "SETNAME",
            "old-name",
        ]);
        expect_protocol(&before, original, "initial login");
        assert_eq!(
            c.call(&["SET", "private", "owned-by-u"]),
            Reply::Simple("OK".into())
        );
        let requested = if original == 2 { "3" } else { "2" };
        let refused = c.call(&[
            "HELLO",
            requested,
            "AUTH",
            "v",
            "unique-rejected-secret",
            "SETNAME",
            "new-name",
        ]);
        let identity = c.call(&["SKEG.WHOAMI"]);
        let value = c.call(&["GET", "private"]);
        let caps = c.call(&["SKEG.CAPABILITIES"]);
        // Successful auth on another connection both resets the throttle and
        // shows that the private record is not visible to the other owner.
        let mut other = Conn::new(addr);
        let switched = other.call(&["HELLO", "3", "AUTH", "v", "valid-password"]);
        expect_protocol(&switched, 3, "second tenant login");
        assert_eq!(
            other.call(&["GET", "private"]),
            Reply::Null,
            "tenant v can read u's private record"
        );
        assert!(
            matches!(&refused, Reply::Error(text) if text.starts_with("WRONGPASS")),
            "failed reauth not refused: {refused:?}"
        );
        assert!(
            !format!("{refused:?}").contains("unique-rejected-secret"),
            "password exposed"
        );
        assert_eq!(
            identity,
            whoami(owner("u"), true),
            "failed reauth changed tenant"
        );
        assert_eq!(
            value,
            Reply::Bulk(b"owned-by-u".to_vec()),
            "failed reauth changed storage scope"
        );
        expect_protocol(&caps, original, "failed reauth must preserve protocol");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hello_auth_matrix_and_failed_reauthentication_preserve_the_session() {
    // One test owns the scenario order: failed login has a process-global IP
    // throttle. Do not split these cases into concurrent Rust tests.
    for profile in [Profile::Absent, Profile::Lenient, Profile::Strict] {
        let dir = tempfile::tempdir().unwrap();
        let mut server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 1)
            .await
            .unwrap();
        if profile != Profile::Absent {
            server = server.with_tenant_backend(Arc::new(Backend {
                strict: profile == Profile::Strict,
            }));
        }
        let addr = server.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let mut task = tokio::spawn(server.run_resp3_until(async move {
            let _ = stopped.await;
            Ok(())
        }));
        let result = tokio::task::spawn_blocking(move || {
            matrix(addr, profile);
            if profile != Profile::Absent {
                reauthentication(addr, profile);
            }
        })
        .await;
        let _ = stop.send(());
        let shutdown = tokio::time::timeout(Duration::from_secs(20), &mut task).await;
        if shutdown.is_err() {
            task.abort();
            let _ = task.await;
            panic!("listener did not drain in 20 seconds");
        }
        assert!(
            matches!(shutdown, Ok(Ok(Ok(())))),
            "listener failed: {shutdown:?}"
        );
        result.expect("HELLO scenario failed");
    }
}
