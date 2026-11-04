// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The one server binary serves both profiles, and the bind guard tells
//! them apart.
//!
//! There used to be a second binary for the authenticated profile, in its own
//! crate, which an operator could start by mistake - or, worse, forget to
//! start, serving the unauthenticated engine on the port the multi-tenant
//! deployment was meant to be on. Now `skeg` is both: no tenant flags is the
//! single profile, `--tenant-auth --tenant-strict` is the authenticated
//! multi-tenant one, and only the second counts as authenticated for the
//! non-loopback guard.

use std::process::{Command, Stdio};

use skeg_tenant::AuthStore;
use skeg_tenant::TenantId;
use skeg_tenant::auth::{Argon2Params, hash_password_with};

struct ChildGuard {
    child: std::process::Child,
    _log: tempfile::NamedTempFile,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        eprintln!("phase: reaped pid={}", self.child.id());
    }
}

impl std::ops::Deref for ChildGuard {
    type Target = std::process::Child;
    fn deref(&self) -> &Self::Target {
        &self.child
    }
}

impl std::ops::DerefMut for ChildGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.child
    }
}

#[cfg(unix)]
#[test]
fn child_fixture_reaps_after_assertion_unwinds() {
    let child = Command::new("sleep").arg("30").spawn().unwrap();
    let pid = child.id() as libc::pid_t;
    let guard = ChildGuard {
        child,
        _log: tempfile::NamedTempFile::new().unwrap(),
    };
    let result = std::panic::catch_unwind(move || {
        let _guard = guard;
        panic!("simulated assertion after spawn");
    });
    assert!(result.is_err());
    let mut status = 0;
    // SAFETY: waitpid only writes to this stack integer; this is our child PID.
    let reaped = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
    if reaped == 0 {
        // Clean up even on the red regression test, not just the passing path.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
            libc::waitpid(pid, &mut status, 0);
        }
    }
    assert_eq!(reaped, -1, "fixture left a live or unreaped child");
}

/// Run `skeg-server --addr 0.0.0.0:0` (plus `extra_args`) against a scratch
/// data dir, wait for it to exit, and return (success, stderr).
fn run_and_wait(extra_args: &[&str]) -> (bool, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let log = tempfile::NamedTempFile::new().expect("child log");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_skeg"));
    cmd.arg("--addr")
        .arg("0.0.0.0:0")
        .arg("--data-dir")
        .arg(dir.path())
        .args(extra_args)
        .env_remove(skeg_server::ALLOW_ENV)
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::from(log.reopen().expect("stdout log")))
        .stderr(Stdio::from(log.reopen().expect("stderr log")));
    let mut child = ChildGuard {
        child: cmd.spawn().expect("spawn binary"),
        _log: log,
    };
    eprintln!("phase: spawned pid={}", child.id());
    // A refused bind exits at once. A regression that lets the server start
    // would otherwise block here forever (it listens until killed), so a
    // process still alive at the deadline is reported as "started".
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let started = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status.success(),
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                break true;
            }
            None => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    };
    child.wait().expect("wait for exit");
    let stderr = std::fs::read_to_string(child._log.path()).expect("read child log");
    (started, stderr)
}

#[test]
fn resp3_binary_without_tenant_auth_refuses_unauthenticated_network_bind() {
    let (success, stderr) = run_and_wait(&[]);
    assert!(!success, "expected non-zero exit; stderr: {stderr}");
    assert!(
        stderr.contains("--allow-unauthenticated-network"),
        "stderr: {stderr}"
    );
}

/// Write a one-user `auth.kdb` into `dir` and return its path.
fn write_auth_store(dir: &std::path::Path) -> std::path::PathBuf {
    eprintln!("phase: write_auth_store start");
    let auth_path = dir.join("auth.kdb");
    let mut store = AuthStore::open(&auth_path).expect("open auth store");
    let hash = hash_password_with(b"pw", Argon2Params::default()).expect("hash password");
    store.upsert("u", TenantId::from_name("acme"), hash).unwrap();
    store.save().expect("save auth store");
    eprintln!("phase: write_auth_store saved");
    auth_path
}

#[test]
fn resp3_binary_with_lenient_tenant_auth_refuses_unauthenticated_network_bind() {
    let dir = tempfile::tempdir().expect("tempdir");
    let auth_path = write_auth_store(dir.path());
    let (success, stderr) = run_and_wait(&["--tenant-auth", auth_path.to_str().unwrap()]);
    assert!(!success, "expected non-zero exit; stderr: {stderr}");
    assert!(
        stderr.contains("--allow-unauthenticated-network"),
        "stderr: {stderr}"
    );
}

/// A free port, taken and released: the child binds it a moment later. A
/// port can be claimed by another process before spawn; the child exit check
/// and per-run logs make that race a bounded failure, never a blind retry.
fn free_port() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    l.local_addr().expect("addr").port()
}

/// Start the binary and wait until it ANSWERS, not until it says it will.
///
/// The old shape of this test scraped "listening on" out of the child's log:
/// a gate that depends on a log line's wording, on the log level, and on the
/// pipe being drained fast enough. A connect loop asks the thing the test
/// actually needs.
fn spawn_ready(args: &[&str], port: u16) -> ChildGuard {
    eprintln!("phase: spawn_ready port={port}");
    let log = tempfile::NamedTempFile::new().expect("child log");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_skeg"));
    cmd.args(args)
        .env_remove(skeg_server::ALLOW_ENV)
        .env("RUST_LOG", "info")
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::from(log.reopen().expect("stdout log")))
        .stderr(Stdio::from(log.reopen().expect("stderr log")));
    let mut child = ChildGuard {
        child: cmd.spawn().expect("spawn binary"),
        _log: log,
    };
    eprintln!("phase: spawned pid={} port={port}", child.id());
    let addr = format!("127.0.0.1:{port}");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            let log = std::fs::read_to_string(child._log.path()).unwrap_or_default();
            panic!("server exited before it listened: {status:?}\n{log}");
        }
        if std::net::TcpStream::connect(&addr).is_ok() {
            eprintln!("phase: ready pid={} port={port}", child.id());
            return child;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            panic!("server did not accept a connection on {addr} within 20s");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// One RESP3 connection with a reader that survives between commands.
///
/// A `BufReader` built per command would swallow whatever it read past the
/// first line and drop it, so the next reply would never arrive.
struct Conn {
    sock: std::net::TcpStream,
    reader: std::io::BufReader<std::net::TcpStream>,
}

impl Conn {
    fn connect(addr: &str) -> Self {
        let sock = std::net::TcpStream::connect(addr).expect("connect");
        sock.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .expect("read timeout");
        let reader = std::io::BufReader::new(sock.try_clone().expect("clone"));
        Self { sock, reader }
    }

    /// Send one command as an array of bulk strings; return the first reply
    /// line, trimmed.
    fn cmd(&mut self, args: &[&str]) -> String {
        use std::io::Write;
        let mut out = format!("*{}\r\n", args.len());
        for a in args {
            out.push_str(&format!("${}\r\n{a}\r\n", a.len()));
        }
        self.sock.write_all(out.as_bytes()).expect("write");
        self.sock.flush().expect("flush");
        self.line()
    }

    /// One command on a fresh connection, for a single-shot check.
    fn cmd_once(mut self, args: &[&str]) -> String {
        self.cmd(args)
    }

    /// A RESP3 `HELLO` answers a map; read the rest of it. The map nests
    /// (the `skeg` capabilities value is a map with arrays and a map
    /// inside), so this walks frames, not a fixed count of lines.
    fn drain_hello(&mut self, header: &str) {
        self.skip_rest_of_frame(header);
    }

    /// The rest of a frame whose first line was read, as its lines joined
    /// by `\r\n`, for matching on the wire text.
    fn rest_of_frame(&mut self, first_line: &str) -> String {
        let mut out = String::new();
        self.collect_rest_of_frame(first_line, &mut out);
        out
    }

    fn collect_rest_of_frame(&mut self, first_line: &str, out: &mut String) {
        let (marker, rest) = match first_line.chars().next() {
            Some(m) => (m, &first_line[1..]),
            None => return,
        };
        let count = |rest: &str| rest.parse::<i64>().unwrap_or(-1);
        let take = |this: &mut Self, out: &mut String| {
            let l = this.line();
            out.push_str(&l);
            out.push_str("\r\n");
            l
        };
        match marker {
            '$' => {
                if count(rest) >= 0 {
                    let _ = take(self, out);
                }
            }
            '*' | '~' | '>' => {
                for _ in 0..count(rest).max(0) {
                    let l = take(self, out);
                    self.collect_rest_of_frame(&l, out);
                }
            }
            '%' | '|' => {
                for _ in 0..count(rest).max(0) * 2 {
                    let l = take(self, out);
                    self.collect_rest_of_frame(&l, out);
                }
            }
            _ => {}
        }
    }

    /// Having read the first line of a frame, consume whatever else it
    /// spans: the payload line of a bulk string, the elements of an array,
    /// the pairs of a map, recursively. Scalars span one line.
    fn skip_rest_of_frame(&mut self, first_line: &str) {
        let (marker, rest) = match first_line.chars().next() {
            Some(m) => (m, &first_line[1..]),
            None => return,
        };
        let count = |rest: &str| rest.parse::<i64>().unwrap_or(-1);
        match marker {
            '$' => {
                if count(rest) >= 0 {
                    let _ = self.line();
                }
            }
            '*' | '~' | '>' => {
                for _ in 0..count(rest).max(0) {
                    let l = self.line();
                    self.skip_rest_of_frame(&l);
                }
            }
            '%' | '|' => {
                for _ in 0..count(rest).max(0) * 2 {
                    let l = self.line();
                    self.skip_rest_of_frame(&l);
                }
            }
            _ => {}
        }
    }

    fn line(&mut self) -> String {
        use std::io::BufRead;
        let mut line = String::new();
        self.reader.read_line(&mut line).expect("read line");
        line.trim_end().to_owned()
    }
}

#[test]
fn resp3_binary_with_strict_tenant_auth_does_not_check() {
    let dir = tempfile::tempdir().expect("tempdir");
    let auth_path = write_auth_store(dir.path());
    let data_dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();
    // 0.0.0.0 with strict auth: the guard must NOT refuse it, and the proof
    // is that the server accepts a connection.
    let mut child = spawn_ready(
        &[
            "--addr",
            &format!("0.0.0.0:{port}"),
            "--data-dir",
            data_dir.path().to_str().unwrap(),
            "--tenant-auth",
            auth_path.to_str().unwrap(),
            "--tenant-strict",
        ],
        port,
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// The multi-tenant profile, served by the same binary that serves the single
/// one: an anonymous client is refused, two authenticated tenants use the same
/// key name and do not see each other's value.
#[test]
fn one_binary_serves_two_isolated_tenants_and_refuses_the_anonymous() {
    let dir = tempfile::tempdir().expect("tempdir");
    let auth_path = dir.path().join("auth.kdb");
    let mut store = AuthStore::open(&auth_path).expect("open auth store");
    for (user, tenant) in [("alice", "acme"), ("bob", "globex")] {
        eprintln!("phase: hash {user} start");
        let hash = hash_password_with(user.as_bytes(), Argon2Params::default()).expect("hash");
        eprintln!("phase: hash {user} complete");
        store.upsert(user, TenantId::from_name(tenant), hash).unwrap();
    }
    store.save().expect("save auth store");
    eprintln!("phase: Alice/Bob store saved");

    let data_dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();
    let mut child = spawn_ready(
        &[
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--data-dir",
            data_dir.path().to_str().unwrap(),
            "--tenant-auth",
            auth_path.to_str().unwrap(),
            "--tenant-strict",
        ],
        port,
    );
    let addr = format!("127.0.0.1:{port}");

    let anon = Conn::connect(&addr).cmd_once(&["HELLO", "3"]);
    assert!(
        anon.starts_with("-NOAUTH"),
        "strict mode must refuse an anonymous HELLO: {anon}"
    );

    let mut sessions = Vec::new();
    for user in ["alice", "bob"] {
        let mut c = Conn::connect(&addr);
        let hello = c.cmd(&["HELLO", "3", "AUTH", user, user]);
        assert!(
            !hello.starts_with('-'),
            "{user} could not authenticate: {hello}"
        );
        // HELLO 3 answers a map; drain it so the next reply is this
        // connection's, not the tail of the handshake.
        c.drain_hello(&hello);
        // Every tenant writes the SAME key name with its own value.
        let set = c.cmd(&["SET", "shared", user]);
        assert_eq!(set, "+OK", "{user} could not write: {set}");
        sessions.push((user, c));
    }
    for (user, c) in &mut sessions {
        let header = c.cmd(&["GET", "shared"]);
        assert_eq!(
            header,
            format!("${}", user.len()),
            "{user} read a value of the wrong length - tenants are not isolated"
        );
        assert_eq!(c.line(), *user, "{user} read another tenant's value");
    }

    let _ = child.kill();
    let _ = child.wait();
}

/// The strict
/// policy was checked inside the `HELLO` handler only, so a connection that
/// never said `HELLO` ran `GET`, `SKEG.CAPABILITIES` and the rest as the
/// anonymous tenant. The barrier now sits before both execution paths.
#[test]
fn a_strict_server_answers_noauth_to_everything_but_hello_before_authentication() {
    let dir = tempfile::tempdir().expect("tempdir");
    let auth_path = write_auth_store(dir.path());
    let data_dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();
    let mut child = spawn_ready(
        &[
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--data-dir",
            data_dir.path().to_str().unwrap(),
            "--tenant-auth",
            auth_path.to_str().unwrap(),
            "--tenant-strict",
        ],
        port,
    );
    let addr = format!("127.0.0.1:{port}");
    let noauth = |reply: &str, what: &str| {
        assert!(
            reply.starts_with("-NOAUTH"),
            "{what} before authentication must be -NOAUTH, got {reply}"
        );
    };

    // The serial path, on a fresh connection that never said HELLO: a Meta
    // command, data-plane reads and writes, an index command, a bare HELLO,
    // an unknown name and a command the parser refuses, every one -NOAUTH.
    let mut c = Conn::connect(&addr);
    noauth(&c.cmd(&["SKEG.CAPABILITIES"]), "SKEG.CAPABILITIES");
    noauth(&c.cmd(&["GET", "x"]), "GET");
    noauth(&c.cmd(&["SET", "leak", "anonymous"]), "SET");
    noauth(&c.cmd(&["SKEG.VGET", "docs", "1"]), "SKEG.VGET");
    noauth(&c.cmd(&["PING"]), "PING");
    noauth(&c.cmd(&["SKEG.VINDEX.LIST"]), "SKEG.VINDEX.LIST");
    noauth(&c.cmd(&["HELLO", "3"]), "a bare HELLO");
    noauth(&c.cmd(&["NOSUCHCOMMAND", "x"]), "an unknown command");
    noauth(
        &c.cmd(&["SKEG.STATS", "too", "many"]),
        "a command the parser refuses",
    );
    // The pipelined path: two data-plane commands in one write, then a
    // read pipelined in front of the AUTH that would have allowed it.
    {
        use std::io::Write;
        c.sock
            .write_all(b"*1\r\n$4\r\nPING\r\n*2\r\n$3\r\nGET\r\n$1\r\nx\r\n")
            .expect("write");
        c.sock.flush().expect("flush");
    }
    noauth(&c.line(), "pipelined PING");
    noauth(&c.line(), "pipelined GET");
    // Wrong credentials change no state.
    let wrong = c.cmd(&["HELLO", "3", "AUTH", "u", "not-the-password"]);
    assert!(wrong.starts_with("-WRONGPASS"), "{wrong}");
    noauth(&c.cmd(&["GET", "x"]), "GET after a failed AUTH");
    {
        use std::io::Write;
        c.sock
            .write_all(
                b"*2\r\n$3\r\nGET\r\n$1\r\nx\r\n*5\r\n$5\r\nHELLO\r\n$1\r\n3\r\n$4\r\nAUTH\r\n$1\r\nu\r\n$2\r\npw\r\n",
            )
            .expect("write");
        c.sock.flush().expect("flush");
    }
    noauth(&c.line(), "GET pipelined in front of the AUTH");
    // A verified AUTH opens the connection: the map, then normal commands.
    let hello = c.line();
    assert!(hello.starts_with('%'), "{hello}");
    c.skip_rest_of_frame(&hello);
    let caps = c.cmd(&["SKEG.CAPABILITIES"]);
    assert!(caps.starts_with('%'), "{caps}");
    c.skip_rest_of_frame(&caps);
    assert_eq!(c.cmd(&["SET", "mine", "1"]), "+OK");
    assert_eq!(c.cmd(&["PING"]), "+PONG");
    // A bare HELLO after the login keeps the session and its tenant; a
    // wrong password after it neither drops the session nor moves it.
    let again = c.cmd(&["HELLO", "3"]);
    assert!(
        again.starts_with('%'),
        "a bare HELLO after AUTH is answered: {again}"
    );
    c.skip_rest_of_frame(&again);
    let wrong = c.cmd(&["HELLO", "3", "AUTH", "u", "not-the-password"]);
    assert!(wrong.starts_with("-WRONGPASS"), "{wrong}");
    assert_eq!(
        c.cmd(&["GET", "mine"]),
        "$1",
        "still the same tenant: {}",
        "mine"
    );
    assert_eq!(c.line(), "1");
    // The state lives on the socket: a new connection starts over.
    let mut fresh = Conn::connect(&addr);
    noauth(&fresh.cmd(&["GET", "mine"]), "GET on a new connection");
    // A frame the decoder itself cannot read, before authentication: the
    // same -NOAUTH, then the connection closes as a protocol error always
    // did; after authentication it is the protocol error it always was.
    {
        use std::io::Write;
        let mut raw = Conn::connect(&addr);
        raw.sock.write_all(b"!broken\r\n").expect("write");
        raw.sock.flush().expect("flush");
        noauth(&raw.line(), "a frame the decoder rejects");
        assert_eq!(raw.line(), "", "the connection is closed after it");
    }
    {
        use std::io::Write;
        let mut authed = Conn::connect(&addr);
        let hello = authed.cmd(&["HELLO", "3", "AUTH", "u", "pw"]);
        authed.skip_rest_of_frame(&hello);
        authed.sock.write_all(b"!broken\r\n").expect("write");
        authed.sock.flush().expect("flush");
        let reply = authed.line();
        assert!(reply.starts_with("-ERR protocol"), "after AUTH: {reply}");
    }
    // Authentication is `HELLO 2|3 AUTH`: a RESP2 client logs in too, and
    // gets the seven-field array HELLO 2 always answered.
    let mut v2 = Conn::connect(&addr);
    noauth(&v2.cmd(&["GET", "mine"]), "GET on the RESP2 connection");
    let hello = v2.cmd(&["HELLO", "2", "AUTH", "u", "pw"]);
    assert_eq!(hello, "*14", "HELLO 2 AUTH answers the flat array: {hello}");
    v2.skip_rest_of_frame(&hello);
    assert_eq!(v2.cmd(&["GET", "mine"]), "$1");
    assert_eq!(v2.line(), "1");
    let _ = child.kill();
    let _ = child.wait();

    // Nothing was written in the anonymous namespace: the same data directory
    // served without auth, where the anonymous tenant IS reachable, has no
    // `leak`.
    let port = free_port();
    let mut child = spawn_ready(
        &[
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--data-dir",
            data_dir.path().to_str().unwrap(),
        ],
        port,
    );
    let mut c = Conn::connect(&format!("127.0.0.1:{port}"));
    assert_eq!(
        c.cmd(&["GET", "leak"]),
        "$-1",
        "the refused SET must not have written"
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// The three authentication policies a process can run with, as the map
/// reports them: absent (no backend), lenient, strict. Absent is covered
/// in `cli_defaults`; here the two with a backend.
#[test]
fn capabilities_report_the_auth_policy_of_the_process() {
    let dir = tempfile::tempdir().expect("tempdir");
    let auth_path = write_auth_store(dir.path());
    let wants = |reply: &str, supported: &str, required: &str| {
        let want = format!(
            "$4\r\nauth\r\n%2\r\n$9\r\nsupported\r\n#{supported}\r\n$8\r\nrequired\r\n#{required}\r\n"
        );
        assert!(reply.contains(&want), "want {want:?} in {reply}");
    };
    // Lenient: a backend, anonymous connections allowed.
    let data_dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();
    let mut child = spawn_ready(
        &[
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--data-dir",
            data_dir.path().to_str().unwrap(),
            "--tenant-auth",
            auth_path.to_str().unwrap(),
        ],
        port,
    );
    let mut c = Conn::connect(&format!("127.0.0.1:{port}"));
    // Anonymous HELLO 3 is allowed on lenient, and puts the connection on
    // RESP3 so the map comes as a map.
    let hello = c.cmd(&["HELLO", "3"]);
    assert!(hello.starts_with('%'), "{hello}");
    c.skip_rest_of_frame(&hello);
    let caps = c.cmd(&["SKEG.CAPABILITIES"]);
    assert!(caps.starts_with('%'), "{caps}");
    let rest = c.rest_of_frame(&caps);
    wants(&rest, "t", "f");
    // A frame the decoder cannot read, on a lenient server: the protocol
    // error, never NOAUTH, and the connection closes after it.
    {
        use std::io::Write;
        let mut raw = Conn::connect(&format!("127.0.0.1:{port}"));
        raw.sock.write_all(b"!broken\r\n").expect("write");
        raw.sock.flush().expect("flush");
        let reply = raw.line();
        assert!(reply.starts_with("-ERR protocol"), "lenient: {reply}");
        assert_eq!(raw.line(), "", "the connection is closed after it");
    }
    let _ = child.kill();
    let _ = child.wait();
    // Strict: the same backend, and the map only after AUTH.
    let data_dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();
    let mut child = spawn_ready(
        &[
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--data-dir",
            data_dir.path().to_str().unwrap(),
            "--tenant-auth",
            auth_path.to_str().unwrap(),
            "--tenant-strict",
        ],
        port,
    );
    let mut c = Conn::connect(&format!("127.0.0.1:{port}"));
    assert!(c.cmd(&["SKEG.CAPABILITIES"]).starts_with("-NOAUTH"));
    let hello = c.cmd(&["HELLO", "3", "AUTH", "u", "pw"]);
    assert!(hello.starts_with('%'), "{hello}");
    let rest = c.rest_of_frame(&hello);
    wants(&rest, "t", "t");
    let _ = child.kill();
    let _ = child.wait();
}
