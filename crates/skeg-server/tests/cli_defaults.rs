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
/// then lets the data directory go: the first version leaked it with
/// `mem::forget` and the qualification runner counted two leftover fixtures.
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
    // combination cannot be honoured; the library refuses it too (Task A1),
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
    let log = serve_log_env(&["--metrics-port", "0"], &[("SKEG_METRICS_PORT", "bogus")]);
    assert!(
        log.contains("serve mode"),
        "--metrics-port 0 must win over SKEG_METRICS_PORT=bogus:\n{log}"
    );
    let log = serve_log_env(&["--speed"], &[("SKEG_SPEED", "bogus")]);
    assert!(
        log.contains("serve mode"),
        "--speed must win over SKEG_SPEED=bogus:\n{log}"
    );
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
    let log = serve_log_env(
        &[],
        &[
            ("SKEG_RESP3_ADDR", "127.0.0.1:6380"),
            ("SKEG_ADDR", "127.0.0.1:6381"),
        ],
    );
    assert!(
        log.contains("127.0.0.1:6381"),
        "SKEG_ADDR wins over SKEG_RESP3_ADDR; it printed:\n{log}"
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
    let (ok, log) = run_env(&[&["--mode", "serve"], args].concat(), env);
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
    // `--protcol native` used to run as RESP3 in silence.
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

#[test]
fn metrics_are_exported_under_resp3() {
    // Before the merge the RESP3 binary had no exporter at all, and it was
    // the one the deployment contract named for production.
    let (_guard, port) = start_with_metrics("resp3");
    let body = get_metrics(port);
    assert!(
        body.starts_with("HTTP/1.") && body.contains("skeg_"),
        "GET /metrics must answer with the skeg counters; got:\n{body}"
    );
}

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
        if let Some(rest) = line.split("skeg listening on 127.0.0.1:").nth(1) {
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
    stream
        .set_read_timeout(Some(Duration::from_millis(500)))
        .expect("timeout");
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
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
