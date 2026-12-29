// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What the one server binary does when a flag is NOT passed, and what it
//! refuses, read off the process.
//!
//! The help text, the docs and the 0.7 changelog all say the default tier is
//! `tq2`. Measured, both of the then two binaries logged
//! `tier Int8` in serve mode without `--tier`: `Config` started from `Int8`
//! and only `--tier` reached `parse_tier`, whose `None` arm returns tq2 and
//! was never taken. Two mains drifted from one contract in silence; since
//! the merge there is one main, and these tests read its contract off the
//! process so the next drift fails here.
//!
//! Serve mode over an empty directory is used where a log line is enough:
//! the server logs what it will serve, then refuses the unknown layout and
//! exits, so the test needs no data and no listener.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_skeg");

/// Kills the child on every exit path, the failing ones included, and only
/// then lets the data directory go: `mem::forget` would leak it, and the
/// qualification runner counts leftover fixtures.
struct Guard {
    child: Child,
    /// `None` when the caller owns the data directory and outlives the
    /// process, so a second process can be started over the same files.
    _data: Option<tempfile::TempDir>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Run the binary to completion and return stdout and stderr together: the
/// fmt layer writes to stdout, a refusal to stderr.
fn run(args: &[&str]) -> (bool, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = Command::new(BIN)
        .args(args)
        .arg("--data-dir")
        .arg(dir.path())
        .env("RUST_LOG", "info")
        .env_remove("SKEG_ADDR")
        .env_remove("SKEG_RESP3_ADDR")
        .env_remove("SKEG_L_BUILD")
        .output()
        .expect("spawn the server");
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    (out.status.success(), text)
}

fn serve_log(extra: &[&str]) -> String {
    let (ok, log) = run(&[&["--mode", "serve", "--addr", "127.0.0.1:0"], extra].concat());
    assert!(
        !ok,
        "serve over an empty directory must refuse the unknown layout"
    );
    log
}

#[test]
fn the_server_serves_tq2_when_no_tier_is_passed() {
    let log = serve_log(&[]);
    assert!(
        log.contains("tier TurboQuant { bits: 2 }"),
        "without --tier the server must serve tq2, the documented default; it logged:\n{log}"
    );
    let log = serve_log(&["--tier", "int8"]);
    assert!(
        log.contains("tier Int8"),
        "--tier int8 must still select int8; it logged:\n{log}"
    );
}

#[test]
fn tenant_auth_on_the_native_wire_is_refused_before_any_bind() {
    // The native wire has no authentication step and no key scoping, so the
    // combination cannot be honoured; the library refuses it too,
    // but a published crate's consumer is not the operator typing flags.
    // The listen address is a port this test already holds: a server that
    // reached the bind would fail with "address in use", so the error that
    // comes back tells which check ran first.
    let held = std::net::TcpListener::bind("127.0.0.1:0").expect("hold a port");
    let addr = held.local_addr().unwrap().to_string();
    let auth = tempfile::NamedTempFile::new().expect("a path that exists");
    let (ok, log) = run(&[
        "--protocol",
        "native",
        "--tenant-auth",
        auth.path().to_str().expect("utf-8 path"),
        "--addr",
        &addr,
    ]);
    assert!(!ok, "the server must exit non-zero");
    assert!(
        log.contains("--tenant-auth") && log.contains("--protocol native"),
        "the refusal must name both flags; it printed:\n{log}"
    );
    assert!(
        !log.contains("listening on") && !log.to_lowercase().contains("address already in use"),
        "the refusal must come before the bind; it printed:\n{log}"
    );
}

/// Like `run`, with extra environment.
fn run_env(args: &[&str], env: &[(&str, &str)]) -> (bool, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .arg("--data-dir")
        .arg(dir.path())
        .env("RUST_LOG", "info")
        .env_remove("SKEG_ADDR")
        .env_remove("SKEG_RESP3_ADDR")
        .env_remove("SKEG_PROTOCOL")
        .env_remove("SKEG_L_BUILD");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn the server");
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    (out.status.success(), text)
}

#[test]
fn a_cli_protocol_wins_over_a_bad_env_protocol() {
    // The contract is "CLI flags override the SKEG_* environment". The first
    // merged main parsed SKEG_PROTOCOL before looking at --protocol and
    // exited 2 on a value the flag was about to replace.
    let log = serve_log_env(&["--protocol", "native"], &[("SKEG_PROTOCOL", "bogus")]);
    assert!(
        log.contains("native serve mode"),
        "--protocol native must win over SKEG_PROTOCOL=bogus; it printed:\n{log}"
    );
}

#[test]
fn a_cli_flag_wins_over_a_bad_env_value_for_every_field() {
    // Only --protocol had the
    // precedence; every other field validated the environment first and
    // exited 2 on a value the flag was about to replace.
    let log = serve_log_env(&["--workers", "1"], &[("SKEG_WORKERS", "bogus")]);
    assert!(
        log.contains("serve mode"),
        "--workers 1 must win over SKEG_WORKERS=bogus:\n{log}"
    );
    #[cfg(feature = "metrics-http")]
    {
        let log = serve_log_env(&["--metrics-port", "0"], &[("SKEG_METRICS_PORT", "bogus")]);
        assert!(
            log.contains("serve mode"),
            "--metrics-port 0 must win over SKEG_METRICS_PORT=bogus:\n{log}"
        );
    }
    let log = serve_log_env(&["--speed"], &[("SKEG_SPEED", "bogus")]);
    assert!(
        log.contains("serve mode"),
        "--speed must win over SKEG_SPEED=bogus:\n{log}"
    );
    #[cfg(feature = "tenant-auth")]
    {
        let auth = tempfile::NamedTempFile::new().expect("a path that exists");
        let log = serve_log_env(
            &[
                "--tenant-auth",
                auth.path().to_str().unwrap(),
                "--tenant-strict",
            ],
            &[("SKEG_TENANT_STRICT", "bogus")],
        );
        assert!(
            log.contains("serve mode"),
            "--tenant-strict must win over SKEG_TENANT_STRICT=bogus:\n{log}"
        );
    }
    // And the environment still counts when the flag is absent.
    refused(
        &[],
        &[("SKEG_WORKERS", "bogus")],
        &["SKEG_WORKERS", "bogus"],
    );
}

#[test]
fn a_bad_env_protocol_with_no_flag_is_refused() {
    let (ok, log) = run_env(
        &["--mode", "serve", "--addr", "127.0.0.1:0"],
        &[("SKEG_PROTOCOL", "bogus")],
    );
    assert!(!ok);
    assert!(
        log.contains("unknown --protocol 'bogus'") && !log.contains("serve mode"),
        "a bad SKEG_PROTOCOL with no flag is a startup error; it printed:\n{log}"
    );
}

#[test]
fn a_repeated_protocol_flag_is_refused() {
    let (ok, log) = run(&[
        "--mode",
        "serve",
        "--protocol",
        "resp3",
        "--protocol",
        "native",
    ]);
    assert!(!ok);
    assert!(
        log.contains("--protocol") && log.contains("twice") && !log.contains("listening on"),
        "two --protocol flags must be refused, not resolved by position; it printed:\n{log}"
    );
}

fn serve_log_env(extra: &[&str], env: &[(&str, &str)]) -> String {
    // No --addr: these tests read the address the server chose.
    let (ok, log) = run_env(&[&["--mode", "serve"], extra].concat(), env);
    assert!(
        !ok,
        "serve over an empty directory must refuse the unknown layout"
    );
    log
}

#[test]
fn the_default_address_follows_the_protocol() {
    // Read off the process, not the help: the server logs the address it
    // will bind before it refuses the empty directory in serve mode.
    let log = serve_log_env(&[], &[]);
    assert!(
        log.contains("127.0.0.1:6379"),
        "RESP3 by default binds 6379; it printed:\n{log}"
    );
    let log = serve_log_env(&["--protocol", "native"], &[]);
    assert!(
        log.contains("127.0.0.1:7379"),
        "native binds 7379 by default; it printed:\n{log}"
    );
    let log = serve_log_env(&[], &[("SKEG_RESP3_ADDR", "127.0.0.1:6380")]);
    assert!(
        log.contains("127.0.0.1:6380"),
        "SKEG_RESP3_ADDR is still honoured under RESP3; it printed:\n{log}"
    );
    // Two environment names for the address are one opinion: agreeing they
    // are that address, disagreeing they are refused, naming both.
    let log = serve_log_env(
        &[],
        &[
            ("SKEG_RESP3_ADDR", "127.0.0.1:6381"),
            ("SKEG_ADDR", "127.0.0.1:6381"),
        ],
    );
    assert!(
        log.contains("127.0.0.1:6381"),
        "SKEG_ADDR and SKEG_RESP3_ADDR agreeing; it printed:\n{log}"
    );
    refused(
        &[],
        &[
            ("SKEG_RESP3_ADDR", "127.0.0.1:6380"),
            ("SKEG_ADDR", "127.0.0.1:6381"),
        ],
        &["SKEG_ADDR", "SKEG_RESP3_ADDR"],
    );
    let (ok, help) = run(&["--help"]);
    assert!(ok);
    assert!(
        help.contains("--protocol"),
        "the help must document --protocol; it printed:\n{help}"
    );
    let (ok, version) = run(&["--version"]);
    assert!(ok);
    assert!(
        version.starts_with("skeg "),
        "one binary, one name: {version:?}"
    );
}

/// Start the server on an ephemeral port with a metrics exporter and return
/// the exporter's port, read from the log line that announces it.
#[cfg(feature = "metrics-http")]
fn start_with_metrics(protocol: &str) -> (Guard, u16) {
    let dir = tempfile::tempdir().expect("tempdir");
    let child = Command::new(BIN)
        .args([
            "--protocol",
            protocol,
            "--addr",
            "127.0.0.1:0",
            "--metrics-port",
            "0",
            "--data-dir",
        ])
        .arg(dir.path())
        .env("RUST_LOG", "info")
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn the server");
    let mut guard = Guard {
        child,
        _data: Some(dir),
    };
    let stdout = guard.child.stdout.take().expect("piped stdout");
    let mut lines = BufReader::new(stdout).lines();
    let deadline = Instant::now() + Duration::from_secs(20);
    let port = loop {
        assert!(Instant::now() < deadline, "no exporter announcement in 20s");
        let line = lines
            .next()
            .expect("stdout closed before the exporter was announced")
            .expect("read");
        if let Some(rest) = line.split("http://127.0.0.1:").nth(1) {
            break rest
                .split('/')
                .next()
                .unwrap()
                .parse::<u16>()
                .expect("port");
        }
    };
    // keep draining in the background so the child never blocks on a full pipe
    std::thread::spawn(move || for _ in lines {});
    (guard, port)
}

#[cfg(feature = "metrics-http")]
fn get_metrics(port: u16) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to the exporter");
    stream
        .write_all(b"GET /metrics HTTP/1.0\r\nHost: localhost\r\n\r\n")
        .expect("send");
    let mut body = String::new();
    stream.read_to_string(&mut body).expect("read");
    body
}

#[test]
fn a_metrics_port_that_cannot_bind_stops_the_server() {
    // Decided for 0.8: an operator who asks for the exporter asks for the
    // alarms; a server that starts without it is the "alarms not reachable
    // from what ships" failure the merge exists to close. Fail fast, name
    // the flag, and do not listen.
    let held = std::net::TcpListener::bind("127.0.0.1:0").expect("hold the metrics port");
    let port = held.local_addr().unwrap().port().to_string();
    // The listen address is held too: a server that bound its listener
    // before the exporter would fail with "address in use" instead.
    let app = std::net::TcpListener::bind("127.0.0.1:0").expect("hold the listen port");
    let addr = app.local_addr().unwrap().to_string();
    let (ok, log) = run(&["--addr", &addr, "--metrics-port", &port]);
    assert!(!ok, "the server must exit non-zero; it printed:\n{log}");
    // The exporter's own refusal is an "address in use" on the metrics
    // port; what must be absent is the listen address, which a server that
    // bound its listener first would have named in its own error.
    assert!(
        log.contains(&format!("--metrics-port {port}"))
            && !log.contains("listening on")
            && !log.contains(&addr),
        "the refusal must name the flag and come before the listener on {addr}; it printed:\n{log}"
    );
}

/// A configuration the server must refuse before it touches the store or
/// a socket: serve mode over an empty directory would otherwise log
/// "serve mode" and then refuse the layout, so that line is the tell.
fn refused(args: &[&str], env: &[(&str, &str)], names: &[&str]) {
    let mode: &[&str] = if args.contains(&"--mode") {
        &[]
    } else {
        &["--mode", "serve"]
    };
    let (ok, log) = run_env(&[mode, args].concat(), env);
    assert!(
        !ok,
        "{args:?} {env:?} must exit non-zero; it printed:\n{log}"
    );
    assert!(
        !log.contains("serve mode") && !log.contains("listening on"),
        "{args:?} {env:?} must be refused before the store is opened; it printed:\n{log}"
    );
    for name in names {
        assert!(
            log.contains(name),
            "the refusal of {args:?} {env:?} must name {name}; it printed:\n{log}"
        );
    }
}

#[test]
fn a_metrics_port_that_is_not_a_port_is_a_configuration_error() {
    // Both became "metrics off" and
    // the server went on to open the store, around the fail-fast decision.
    refused(
        &["--metrics-port", "nope"],
        &[],
        &["--metrics-port", "nope"],
    );
    refused(
        &["--metrics-port", "70000"],
        &[],
        &["--metrics-port", "70000"],
    );
    refused(&["--metrics-port"], &[], &["--metrics-port"]);
    refused(
        &[],
        &[("SKEG_METRICS_PORT", "nope")],
        &["SKEG_METRICS_PORT", "nope"],
    );
}

#[test]
fn an_unknown_flag_is_a_configuration_error() {
    // `--protcol native` must not run as RESP3 in silence.
    refused(&["--protcol", "native"], &[], &["--protcol"]);
}

#[test]
fn a_value_option_without_a_value_is_a_configuration_error() {
    refused(&["--addr"], &[], &["--addr"]);
    refused(&["--addr", "--tier", "int8"], &[], &["--addr"]);
    refused(&["--tenant-auth"], &[], &["--tenant-auth"]);
}

#[test]
fn an_invalid_value_is_a_configuration_error() {
    refused(&["--mode", "bogus"], &[], &["--mode", "bogus"]);
    refused(&["--workers", "many"], &[], &["--workers", "many"]);
    refused(&["--tier", "int7"], &[], &["--tier", "int7"]);
    refused(&[], &[("SKEG_WORKERS", "many")], &["SKEG_WORKERS", "many"]);
    refused(&[], &[("SKEG_SPEED", "maybe")], &["SKEG_SPEED", "maybe"]);
    refused(&[], &[("SKEG_SHARDS", "some")], &["SKEG_SHARDS", "some"]);
    refused(&[], &[("SKEG_SHARDS", "0")], &["SKEG_SHARDS"]);
    refused(
        &[],
        &[("SKEG_L_BUILD", "8193")],
        &["SKEG_L_BUILD", "8193", "8192"],
    );
    refused(&[], &[("SKEG_L_BUILD", "many")], &["SKEG_L_BUILD", "many"]);
}

#[test]
fn tenant_flags_without_tenant_auth_are_a_configuration_error() {
    // The dangerous case: --tenant-auth intended, --tenant-strict typed
    // alone or misspelled, and a lenient server where a strict one was
    // meant. Neither flag means anything without the auth store.
    refused(
        &["--tenant-strict"],
        &[],
        &["--tenant-strict", "--tenant-auth"],
    );
    refused(
        &["--admin-tenant", "ops"],
        &[],
        &["--admin-tenant", "--tenant-auth"],
    );
}

#[test]
fn any_tenant_flag_on_the_native_wire_is_a_configuration_error() {
    refused(
        &["--protocol", "native", "--tenant-strict"],
        &[],
        &["--tenant-strict", "--protocol native"],
    );
    refused(
        &["--protocol", "native", "--admin-tenant", "ops"],
        &[],
        &["--admin-tenant", "--protocol native"],
    );
}

#[cfg(feature = "metrics-http")]
#[test]
fn metrics_are_exported_under_resp3() {
    // The RESP3 binary is the one the deployment contract names for production,
    // so it must export metrics too.
    let (_guard, port) = start_with_metrics("resp3");
    let body = get_metrics(port);
    assert!(
        body.starts_with("HTTP/1.") && body.contains("skeg_"),
        "GET /metrics must answer with the skeg counters; got:\n{body}"
    );
}

#[cfg(feature = "metrics-http")]
#[test]
fn metrics_are_exported_under_native() {
    let (_guard, port) = start_with_metrics("native");
    let body = get_metrics(port);
    assert!(
        body.starts_with("HTTP/1.") && body.contains("skeg_"),
        "GET /metrics must answer with the skeg counters; got:\n{body}"
    );
}

/// Start a RESP3 server on an ephemeral port with `extra` flags and return
/// the port it announced.
fn start_resp3(extra: &[&str]) -> (Guard, u16) {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut guard, port) = start_resp3_at(dir.path(), extra);
    guard._data = Some(dir);
    (guard, port)
}

/// [`start_resp3`] over a data directory the caller owns and outlives, so a
/// second process can be started over what the first one wrote.
fn start_resp3_at(dir: &std::path::Path, extra: &[&str]) -> (Guard, u16) {
    let child = Command::new(BIN)
        .args(["--protocol", "resp3", "--addr", "127.0.0.1:0", "--data-dir"])
        .arg(dir)
        .args(extra)
        .env("RUST_LOG", "info")
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn the server");
    let mut guard = Guard { child, _data: None };
    let stdout = guard.child.stdout.take().expect("piped stdout");
    let mut lines = BufReader::new(stdout).lines();
    let deadline = Instant::now() + Duration::from_secs(20);
    let port = loop {
        assert!(Instant::now() < deadline, "no listen announcement in 20s");
        let line = lines
            .next()
            .expect("stdout closed before the server listened")
            .expect("read");
        if let Some(rest) = line.split("listening on 127.0.0.1:").nth(1) {
            break rest
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap()
                .parse::<u16>()
                .expect("port");
        }
    };
    std::thread::spawn(move || for _ in lines {});
    (guard, port)
}

/// Send one RESP command and read the reply until the stream goes quiet;
/// string matching on the wire bytes is all these tests need.
fn resp(stream: &mut TcpStream, parts: &[&str]) -> String {
    let mut out = format!("*{}\r\n", parts.len());
    for p in parts {
        out.push_str(&format!("${}\r\n{p}\r\n", p.len()));
    }
    stream.write_all(out.as_bytes()).expect("send");
    // The reply's first bytes may take a while on a loaded machine (a create
    // touches the disk); the rest of it follows at once.
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                stream
                    .set_read_timeout(Some(Duration::from_millis(500)))
                    .expect("timeout");
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn the_create_default_kind_is_the_one_create_applies_whatever_the_process_tier_is() {
    // The capability map names the kind VINDEX.CREATE uses without a KIND.
    // That is a constant of the handler, not `--tier`, which governs the
    // process's tier and accepts values with no wire name at all: with
    // `--tier int8` both the map and an index created without a kind say tq2.
    let (_guard, port) = start_resp3(&["--tier", "int8"]);
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    let hello = resp(&mut stream, &["HELLO", "3"]);
    assert!(hello.starts_with('%'), "HELLO 3 answers a map: {hello}");
    assert!(
        hello.contains("$4\r\nskeg\r\n%"),
        "HELLO 3 carries the capabilities under `skeg`: {hello}"
    );
    let caps = resp(&mut stream, &["SKEG.CAPABILITIES"]);
    assert!(
        caps.contains("$19\r\ncreate_default_kind\r\n$3\r\ntq2\r\n"),
        "create_default_kind is tq2 under --tier int8: {caps}"
    );
    // A read-write process with no tenant backend: mutations accepted,
    // authentication neither supported nor required.
    assert!(
        caps.contains("$11\r\naccess_mode\r\n$10\r\nread-write\r\n"),
        "{caps}"
    );
    assert!(
        caps.contains("$4\r\nauth\r\n%2\r\n$9\r\nsupported\r\n#f\r\n$8\r\nrequired\r\n#f\r\n"),
        "{caps}"
    );
    let created = resp(&mut stream, &["SKEG.VINDEX.CREATE", "nokind", "4", "disk"]);
    assert!(created.starts_with("+OK"), "{created}");
    let info = resp(&mut stream, &["SKEG.VINDEX.INFO", "nokind"]);
    assert!(
        info.contains("+kind\r\n+tq2\r\n") || info.contains("kind\r\n$3\r\ntq2\r\n"),
        "the index created without a kind is tq2: {info}"
    );
}

#[test]
fn a_serve_process_reports_itself_read_only_and_refuses_the_create_it_still_parses() {
    // The map must not mistake a serve process for a read-write one: the
    // build parses every command, the process refuses every mutation, and
    // `access_mode` is what tells a client which it is talking to.
    let dir = tempfile::tempdir().expect("tempdir");
    {
        // A read-write run writes the layout serve mode requires.
        let (_writer, port) = start_resp3_at(dir.path(), &[]);
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        let caps = resp(&mut stream, &["SKEG.CAPABILITIES"]);
        assert!(
            caps.contains("$11\r\naccess_mode\r\n$10\r\nread-write\r\n"),
            "{caps}"
        );
        assert!(resp(&mut stream, &["SET", "k", "v"]).starts_with("+OK"));
    }
    let (_server, port) = start_resp3_at(dir.path(), &["--mode", "serve"]);
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    // RESP3 first, so maps come as maps and booleans as booleans.
    let hello = resp(&mut stream, &["HELLO", "3"]);
    assert!(hello.starts_with('%'), "{hello}");
    assert!(
        hello.contains("$9\r\nread-only\r\n"),
        "HELLO carries the same map: {hello}"
    );
    let caps = resp(&mut stream, &["SKEG.CAPABILITIES"]);
    assert!(
        caps.contains("$11\r\naccess_mode\r\n$9\r\nread-only\r\n"),
        "serve is read-only: {caps}"
    );
    assert!(
        caps.contains("vindex.create.keywords"),
        "the surface is the build's, whatever the mode: {caps}"
    );
    let refused = resp(&mut stream, &["SKEG.VINDEX.CREATE", "docs", "4", "disk"]);
    assert!(refused.contains("read-only"), "{refused}");
}

#[test]
fn a_frame_the_decoder_cannot_read_is_a_protocol_error_on_a_server_with_no_tenant_backend() {
    // The third row of the decoder matrix (strict pre-auth: NOAUTH; strict
    // post-auth and lenient: ERR protocol, in tenant_cli): with no tenant
    // backend at all the answer is the protocol error, and the connection
    // closes after it.
    let (_guard, port) = start_resp3(&[]);
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.write_all(b"!broken\r\n").expect("write");
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("timeout");
    let mut reply = String::new();
    stream
        .read_to_string(&mut reply)
        .expect("read to the close");
    assert!(reply.starts_with("-ERR protocol"), "{reply}");
    assert_eq!(
        reply.lines().count(),
        1,
        "one line, then the close: {reply:?}"
    );
}

/// Start the server and return the startup summary it printed: the lines up to
/// and including the `next:` one. The environment is the caller's, with
/// `RUST_LOG` removed unless they set it: the summary is a product surface, so
/// the tests read it off a process configured the way an operator's would be.
fn summary_at(dir: &std::path::Path, args: &[&str], env: &[(&str, &str)]) -> (Guard, Vec<String>) {
    let mut cmd = Command::new(BIN);
    cmd.args(["--addr", "127.0.0.1:0", "--data-dir"])
        .arg(dir)
        .args(args)
        .env_remove("RUST_LOG")
        .env_remove("SKEG_ADDR")
        .env_remove("SKEG_RESP3_ADDR")
        .env_remove("SKEG_MODE")
        .env_remove("SKEG_TIER")
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let child = cmd.spawn().expect("spawn the server");
    let mut guard = Guard { child, _data: None };
    let stdout = guard.child.stdout.take().expect("piped stdout");
    // Read on another thread: a server that prints no summary at all stays
    // alive and silent, and a blocking read here would hang the test instead
    // of failing it.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            match line {
                Ok(line) => {
                    if tx.send(line).is_err() {
                        return;
                    }
                }
                Err(_) => return,
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut summary = Vec::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let line = rx
            .recv_timeout(left)
            .unwrap_or_else(|_| panic!("no startup summary in 20s; read so far: {summary:?}"));
        let done = line.starts_with("next:");
        summary.push(line);
        if done {
            break;
        }
    }
    (guard, summary)
}

/// [`summary_at`] over a directory this call owns.
fn summary(args: &[&str], env: &[(&str, &str)]) -> (Guard, Vec<String>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut guard, lines) = summary_at(dir.path(), args, env);
    guard._data = Some(dir);
    (guard, lines)
}

/// The port out of a summary's first line.
fn port_of(summary: &[String]) -> u16 {
    summary[0]
        .split("listening on 127.0.0.1:")
        .nth(1)
        .expect("the first line names the bound address")
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .unwrap()
        .parse()
        .expect("port")
}

/// Like `run_env`, with a deadline. A server that IGNORES the variable under
/// test does not exit at all, and `Command::output` would hang the test
/// instead of failing it.
fn run_env_bounded(args: &[&str], env: &[(&str, &str)]) -> (bool, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .arg("--data-dir")
        .arg(dir.path())
        .env("RUST_LOG", "info")
        .env_remove("SKEG_ADDR")
        .env_remove("SKEG_RESP3_ADDR")
        .env_remove("SKEG_PROTOCOL")
        .env_remove("SKEG_MODE")
        .env_remove("SKEG_TIER")
        .env_remove("SKEG_L_BUILD")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn the server");
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait") {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "{args:?} {env:?}: the process was still running after 20s"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut text = String::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut text);
    }
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut text);
    }
    (status.success(), text)
}

#[test]
fn the_startup_summary_is_printed_with_no_rust_log_set() {
    // Measured before this existed: with RUST_LOG unset the process printed
    // nothing at all, because the subscriber is EnvFilter::from_default_env()
    // and an empty filter passes only ERROR. An operator who runs the binary
    // by hand is the reader these lines are for, and they have no RUST_LOG.
    let (_guard, lines) = summary(&[], &[]);
    assert_eq!(lines.len(), 3, "three lines, no more: {lines:?}");
    let port = port_of(&lines);
    assert!(
        lines[0].contains(concat!("skeg ", env!("CARGO_PKG_VERSION")))
            && lines[0].contains("resp3"),
        "the first line names the version, the address and the wire: {:?}",
        lines[0]
    );
    assert!(
        lines[1].contains("0 indexes") && lines[1].contains("tq2"),
        "the second line names the store: what is in it and the tier a create \
         defaults to: {:?}",
        lines[1]
    );
    assert!(
        lines[2].contains("redis-cli") && lines[2].contains(&port.to_string()),
        "the third line is a command that runs against THIS server: {:?}",
        lines[2]
    );
}

#[test]
fn the_startup_summary_counts_the_indexes_the_store_holds() {
    // "0 indexes" printed over a store with indexes in it would be worse than
    // printing nothing: the number is there to tell an empty data directory
    // (wrong path, empty volume) from a populated one.
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let (mut guard, lines) = summary_at(dir.path(), &[], &[]);
        let port = port_of(&lines);
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        // `disk`: the registry tracks the on-disk vindexes, so a flat index is
        // a resident object that no restart can find - and the count is about
        // what the data directory holds.
        let created = resp(
            &mut stream,
            &["SKEG.VINDEX.CREATE", "docs", "4", "tq2", "disk"],
        );
        assert!(created.starts_with("+OK"), "{created}");
        // Killed, not asked to stop: a create answered OK has published its
        // catalogue entry, so the next open must find the index whatever
        // happened to the process.
        let _ = guard.child.kill();
        let _ = guard.child.wait();
    }
    let (_guard, lines) = summary_at(dir.path(), &[], &[]);
    assert!(
        lines[1].contains("1 index") && !lines[1].contains("1 indexes"),
        "one index is one index: {:?}",
        lines[1]
    );
}

#[test]
fn the_next_line_names_a_client_that_speaks_the_wire_in_use() {
    // redis-cli cannot speak the native wire, and a suggestion that fails is
    // worse than no suggestion.
    let (_guard, lines) = summary(&["--protocol", "native"], &[]);
    assert!(
        lines[0].contains("native"),
        "the wire is named: {:?}",
        lines[0]
    );
    assert!(
        !lines[2].contains("redis-cli"),
        "redis-cli does not speak the native wire: {:?}",
        lines[2]
    );
    assert!(
        lines[2].contains("getting-started"),
        "what is left is where the native clients are documented: {:?}",
        lines[2]
    );
}

#[test]
fn the_mode_comes_from_the_environment_and_a_flag_still_wins() {
    // The container case: a compose file sets SKEG_MODE=serve and passes no
    // flags at all.
    // Not `serve_log_env`: that helper passes `--mode serve` itself, so the
    // variable would never decide anything.
    let (ok, log) = run_env_bounded(&["--addr", "127.0.0.1:0"], &[("SKEG_MODE", "serve")]);
    assert!(
        !ok,
        "serve over an empty directory must refuse the unknown layout: {log}"
    );
    assert!(
        log.contains("serve mode"),
        "SKEG_MODE=serve must select serve mode with no flag: {log}"
    );
    let (_guard, lines) = summary(&["--mode", "rw"], &[("SKEG_MODE", "serve")]);
    assert!(
        !lines[0].contains("serve"),
        "--mode rw must win over SKEG_MODE=serve: {lines:?}"
    );
}

#[test]
fn a_bad_mode_in_the_environment_is_refused_by_name() {
    // Not through `refused`: that helper passes `--mode serve`, and a flag
    // wins over the variable, so the variable would never be read.
    let (ok, log) = run_env_bounded(&["--addr", "127.0.0.1:0"], &[("SKEG_MODE", "bogus")]);
    assert!(
        !ok,
        "a bad SKEG_MODE with no flag must exit non-zero: {log}"
    );
    assert!(
        log.contains("SKEG_MODE") && log.contains("bogus"),
        "the refusal must name the variable and its value: {log}"
    );
    assert!(
        !log.contains("serve mode") && !log.contains("listening on"),
        "and must come before the store is opened: {log}"
    );
}

#[test]
fn the_tier_comes_from_the_environment_and_a_flag_still_wins() {
    let (ok, log) = run_env_bounded(
        &["--mode", "serve", "--addr", "127.0.0.1:0"],
        &[("SKEG_TIER", "int8")],
    );
    assert!(!ok, "serve over an empty directory refuses: {log}");
    assert!(
        log.contains("tier Int8"),
        "SKEG_TIER=int8 must select int8 with no --tier: {log}"
    );
    let log = serve_log_env(&["--tier", "tq2"], &[("SKEG_TIER", "bogus")]);
    assert!(
        log.contains("tier TurboQuant { bits: 2 }"),
        "--tier tq2 must win over SKEG_TIER=bogus: {log}"
    );
}

#[test]
fn a_bad_tier_in_the_environment_names_the_variable_not_the_flag() {
    // The parser is shared with --tier, whose messages name the flag. An
    // operator who set an environment variable must not be sent looking for a
    // flag they never typed.
    let (ok, log) = run_env_bounded(&["--addr", "127.0.0.1:0"], &[("SKEG_TIER", "int7")]);
    assert!(
        !ok,
        "a bad SKEG_TIER with no flag is a startup error: {log}"
    );
    assert!(
        log.contains("SKEG_TIER") && log.contains("int7") && !log.contains("--tier"),
        "the refusal must name the variable and not the flag: {log}"
    );
}

#[test]
fn a_closed_stdout_does_not_stop_the_server() {
    // `skeg | head -3`, or any log reader that exits, closes the pipe. The
    // three startup lines go to stdout with `println!`, which PANICS on a
    // broken pipe - measured before this test existed: the process died with
    // "failed printing to stdout: Broken pipe" before serving anything. A
    // greeting is not a reason to refuse to serve.
    // Port 0, the bound one read back: no other test takes it in between.
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("listen");
    let child = Command::new(BIN)
        .args(["--addr", "127.0.0.1:0", "--data-dir"])
        .arg(dir.path())
        .env("SKEG_LISTEN_FILE", &file)
        .env_remove("RUST_LOG")
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn the server");
    let mut guard = Guard {
        child,
        _data: Some(dir),
    };
    // Dropping the read end is what breaks the pipe.
    drop(guard.child.stdout.take().expect("piped stdout"));

    let deadline = Instant::now() + Duration::from_secs(20);
    let mut last = None;
    let reply = loop {
        assert!(
            Instant::now() < deadline,
            "the server never answered with its stdout closed; last error: {last:?}"
        );
        assert!(
            guard.child.try_wait().expect("wait").is_none(),
            "the server exited instead of serving with a closed stdout"
        );
        let bound = std::fs::read_to_string(&file)
            .ok()
            .filter(|t| t.ends_with('\n'))
            .map(|_| listen_file(&file));
        match bound.map(|(host, port)| TcpStream::connect((host.as_str(), port))) {
            Some(Ok(mut stream)) => break resp(&mut stream, &["PING"]),
            None => std::thread::sleep(Duration::from_millis(100)),
            Some(Err(e)) => {
                last = Some(e);
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    };
    assert!(reply.starts_with("+PONG"), "{reply:?}");
}

/// The endpoint the server recorded in `SKEG_LISTEN_FILE`, as host and port.
fn listen_file(path: &std::path::Path) -> (String, u16) {
    let text = std::fs::read_to_string(path).expect("the server wrote the listen file");
    let mut parts = text.split_whitespace();
    let host = parts.next().expect("a host").to_owned();
    let port = parts
        .next()
        .expect("a port")
        .parse()
        .expect("a port number");
    (host, port)
}

#[test]
fn the_listen_file_records_the_endpoint_that_was_bound_not_the_one_asked_for() {
    // What a container's health check has to probe. It cannot read the flags
    // the entrypoint was given, and SKEG_ADDR is not the answer: `--addr`
    // overrides it, and a wildcard address is not a destination at all. The
    // server knows the endpoint after the bind and nowhere earlier.
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("listen");
    let (_guard, lines) = summary_at(
        dir.path(),
        &[],
        &[
            ("SKEG_LISTEN_FILE", file.to_str().expect("utf-8 path")),
            // A port the server must NOT report, because the flag replaces it.
            ("SKEG_ADDR", "0.0.0.0:6399"),
        ],
    );
    let (host, port) = listen_file(&file);
    assert_eq!(
        port,
        port_of(&lines),
        "the recorded port is the bound one, not SKEG_ADDR's"
    );
    assert_eq!(host, "127.0.0.1", "and a connectable host: {host}");
    let mut stream = TcpStream::connect((host.as_str(), port)).expect("connect");
    assert!(resp(&mut stream, &["PING"]).starts_with("+PONG"));
}

#[test]
fn a_wildcard_or_ipv6_bind_is_recorded_as_a_destination() {
    // `0.0.0.0` and `::` are not addresses anything can connect to, and an
    // IPv6 server is not reachable at 127.0.0.1: a check that assumes either
    // calls a healthy server unhealthy.
    // `[::]` is the case a mapping that always answers 127.0.0.1 would pass
    // silently: an IPv6 wildcard whose loopback is ::1, not 127.0.0.1.
    for (bind, want_host) in [
        ("0.0.0.0:0", "127.0.0.1"),
        ("[::1]:0", "::1"),
        ("[::]:0", "::1"),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("listen");
        let mut cmd = Command::new(BIN);
        cmd.args(["--addr", bind, "--data-dir"])
            .arg(dir.path())
            .env_remove("RUST_LOG")
            .env_remove("SKEG_ADDR")
            .env("SKEG_SHARDS", "1")
            .env("SKEG_LISTEN_FILE", &file)
            // 0.0.0.0 is not loopback, and an unauthenticated server refuses
            // to bind it without the operator saying so.
            .env("SKEG_ALLOW_UNAUTHENTICATED_NETWORK", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let child = cmd.spawn().expect("spawn the server");
        let mut guard = Guard {
            child,
            _data: Some(dir),
        };
        let stdout = guard.child.stdout.take().expect("piped stdout");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let line = rx
                .recv_timeout(left)
                .unwrap_or_else(|_| panic!("{bind}: no startup summary in 20s"));
            if line.starts_with("next:") {
                assert!(
                    line.contains(&format!("-h {want_host}")),
                    "{bind}: the advertised command must name a reachable host: {line}"
                );
                break;
            }
        }
        let (host, port) = listen_file(&file);
        assert_eq!(host, want_host, "{bind}: recorded host");
        let mut stream = TcpStream::connect((host.as_str(), port))
            .unwrap_or_else(|e| panic!("{bind}: the recorded endpoint must answer: {e}"));
        assert!(resp(&mut stream, &["PING"]).starts_with("+PONG"), "{bind}");
    }
}

#[cfg(feature = "tenant-auth")]
#[test]
fn the_next_command_logs_in_on_the_connection_it_then_uses() {
    // Under --tenant-strict every frame but the login is refused, so a command
    // that only names host and port answers NOAUTH. An instruction to log in
    // "afterwards" is worse than useless: it would authenticate a connection
    // the command does not use, and pasted into a shell it is not even valid
    // syntax. What the line must carry is a login on the same connection, and
    // no password.
    use skeg_tenant::auth::{Argon2Params, hash_password_with};
    use skeg_tenant::{AuthStore, TenantId};

    let dir = tempfile::tempdir().expect("tempdir");
    let auth_path = dir.path().join("auth.kdb");
    let mut store = AuthStore::open(&auth_path).expect("open the auth store");
    let hash = hash_password_with(b"pw", Argon2Params::default()).expect("hash");
    store
        .upsert("u", TenantId::from_name("acme"), hash)
        .unwrap();
    store.save().expect("save the auth store");

    let (_guard, lines) = summary_at(
        dir.path(),
        &[
            "--tenant-auth",
            auth_path.to_str().expect("utf-8 path"),
            "--tenant-strict",
        ],
        &[],
    );
    let next = &lines[2];
    assert!(
        next.contains("--user") && next.contains("--askpass"),
        "the command must log in on the connection it uses: {next}"
    );
    assert!(
        !next.contains("pw") && !next.contains("HELLO"),
        "no secret, and no instruction for a second connection: {next}"
    );
    let port = port_of(&lines);
    assert!(next.contains(&port.to_string()), "{next}");
}

/// `skeg healthcheck` with only `env` set: whether it passed, and its stderr.
fn healthcheck(env: &[(&str, &str)]) -> (bool, String) {
    let out = Command::new(BIN)
        .arg("healthcheck")
        .env_remove("SKEG_LISTEN_FILE")
        .env_remove("SKEG_ADDR")
        .envs(env.iter().copied())
        .output()
        .expect("run skeg healthcheck");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_health_check_follows_the_server_and_fails_once_it_is_gone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("listen");
    let file = file.to_str().expect("utf-8 path");
    // A port nothing listens on: bound, read and released.
    let closed = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("a free port")
        .to_string();
    let (guard, lines) = summary_at(dir.path(), &[], &[("SKEG_LISTEN_FILE", file)]);

    // The recorded endpoint wins over the address the environment names.
    let (ok, err) = healthcheck(&[("SKEG_LISTEN_FILE", file), ("SKEG_ADDR", &closed)]);
    assert!(ok, "the server is up: {err}");

    // Without the file the environment's address is probed: a wildcard on its
    // loopback, and a name resolved.
    let missing = dir.path().join("missing");
    for host in ["0.0.0.0", "", "localhost"] {
        let addr = format!("{host}:{}", port_of(&lines));
        let (ok, err) = healthcheck(&[
            ("SKEG_LISTEN_FILE", missing.to_str().expect("utf-8 path")),
            ("SKEG_ADDR", &addr),
        ]);
        assert!(ok, "{addr}: {err}");
    }
    let (ok, err) = healthcheck(&[("SKEG_ADDR", &closed)]);
    assert!(!ok, "nothing listens on {closed}");
    assert!(
        err.contains(&closed),
        "the failure names the address: {err}"
    );
    let (ok, _) = healthcheck(&[]);
    assert!(!ok, "no address to probe is not a healthy server");

    drop(guard);
    let (ok, _) = healthcheck(&[("SKEG_LISTEN_FILE", file)]);
    assert!(!ok, "the file outlives the server and must not pass for it");
}
