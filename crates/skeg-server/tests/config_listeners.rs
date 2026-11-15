// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The listeners the configuration asks for, and the ones the server binds:
//! the address grammar, the provenance `config show` gives them, both file
//! formats, precedence, real sockets, failures and a restart.

use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn skeg(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_skeg"));
    for (var, _) in std::env::vars_os() {
        if var
            .to_str()
            .is_some_and(|v| v.starts_with("SKEG_") || v == "RUST_LOG")
        {
            command.env_remove(var);
        }
    }
    command
        .args(args)
        .env("SKEG_SHARDS", "1")
        .stdin(Stdio::null());
    in_own_group(&mut command);
    command
}

/// The child leads a process group of its own, so the fixture can end it
/// and whatever it started together.
fn in_own_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

/// Kill the process group `pid` leads.
fn kill_group(pid: u32) {
    // SAFETY: killpg sends a signal to a group id; no memory is touched.
    #[allow(unsafe_code)]
    unsafe {
        libc::killpg(pid as libc::pid_t, libc::SIGKILL);
    }
}

/// A child killed and reaped however the test ends: installed right after
/// the spawn, before any wait or assertion.
struct Guard(Option<Child>);

impl Guard {
    fn child(&mut self) -> &mut Child {
        self.0.as_mut().expect("a live guard")
    }
    fn pid(&self) -> u32 {
        self.0.as_ref().expect("a live guard").id()
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            kill_group(c.id());
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// A pipe drained while the child is watched, so a full pipe never stalls
/// it; what it read arrives on `tx` once the pipe closes.
fn drain(
    r: impl Read + Send + 'static,
    which: usize,
    tx: std::sync::mpsc::Sender<(usize, String)>,
) {
    std::thread::spawn(move || {
        let mut out = String::new();
        let _ = std::io::BufReader::new(r).read_to_string(&mut out);
        let _ = tx.send((which, out));
    });
}

/// `command` to its end within 30 seconds: its exit code and output.
fn run(command: Command) -> (i32, String, String) {
    run_within(command, Duration::from_secs(30))
}

/// `command` to its end, and both its pipes to theirs, within `limit` in all:
/// past it the child's whole process group is killed and the test fails.
fn run_within(mut command: Command, limit: Duration) -> (i32, String, String) {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let deadline = Instant::now() + limit;
    let mut guard = Guard(Some(command.spawn().unwrap()));
    let (tx, rx) = std::sync::mpsc::channel();
    drain(guard.child().stdout.take().unwrap(), 0, tx.clone());
    drain(guard.child().stderr.take().unwrap(), 1, tx);
    let status = loop {
        if let Some(status) = guard.child().try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "still running after {limit:?}");
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut outputs = [String::new(), String::new()];
    for _ in 0..2 {
        let (which, text) = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap_or_else(|_| {
                panic!("its output still open after {limit:?}: something it started holds the pipe")
            });
        outputs[which] = text;
    }
    // What the child started and left behind is the fixture's to end too.
    drop(guard);
    let [out, err] = outputs;
    (status.code().unwrap_or(-1), out, err)
}

/// The runner's limit covers the pipes: a child that exits at once, leaving
/// a descendant holding its stdout, fails within the limit, and the
/// descendant goes with its group.
#[test]
fn the_runners_limit_covers_a_pipe_held_by_a_descendant() {
    let mark = format!("61.{}", std::process::id());
    let mut command = Command::new("sh");
    command.args(["-c", &format!("sleep {mark} & exit 0")]);
    in_own_group(&mut command);
    let started = Instant::now();
    // In a thread of its own: a runner that hangs fails this test by name.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_within(command, Duration::from_secs(3))
        }));
        let _ = tx.send(r.is_err());
    });
    let failed = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the runner did not return within 10 seconds");
    assert!(failed, "the runner returned with a pipe still held");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the runner took {:?}",
        started.elapsed()
    );
    std::thread::sleep(Duration::from_millis(200));
    let left = Command::new("pgrep")
        .args(["-f", &format!("sleep {mark}")])
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&left.stdout).trim().is_empty(),
        "the descendant outlived the fixture"
    );
}

fn file(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

fn show(args: &[&str], envs: &[(&str, &str)]) -> serde_json::Value {
    let mut c = skeg(
        &[
            &["config", "show", "--format", "json", "--no-config"][..],
            args,
        ]
        .concat(),
    );
    for (k, v) in envs {
        c.env(k, v);
    }
    let (code, out, err) = run(c);
    assert_eq!(code, 0, "{err}");
    serde_json::from_str(&out).unwrap()
}

fn sources(shown: &serde_json::Value, key: &str) -> Vec<String> {
    let s = &shown["settings"][key];
    std::iter::once(s["source"].as_str().unwrap().to_owned())
        .chain(
            s["shadows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["source"].as_str().unwrap().to_owned()),
        )
        .collect()
}

// R-T1-10: the address grammar, on every layer that can be the value.

#[test]
fn check_refuses_an_address_that_is_not_a_socket_address() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    for bad in [
        "not-a-socket",
        "127.0.0.1:70000",
        "127.0.0.1",
        "[::1",
        "::1:6379",
        "localhost:6379",
    ] {
        let (code, _, err) = run(skeg(&[
            "config",
            "check",
            "--no-config",
            "--data-dir",
            data.to_str().unwrap(),
            "--addr",
            bad,
        ]));
        assert_eq!(code, 2, "flag {bad}: {err}");
        assert!(err.contains(bad), "{err}");
        let mut c = skeg(&[
            "config",
            "check",
            "--no-config",
            "--data-dir",
            data.to_str().unwrap(),
        ]);
        c.env("SKEG_ADDR", bad);
        assert_eq!(run(c).0, 2, "env {bad}");
        let f = file(
            d.path(),
            "skeg.yaml",
            &format!("version: 1\nserver:\n  addr: \"{bad}\"\n"),
        );
        assert_eq!(
            run(skeg(&[
                "config",
                "check",
                "--config",
                f.to_str().unwrap(),
                "--data-dir",
                data.to_str().unwrap()
            ]))
            .0,
            2,
            "file {bad}"
        );
    }
    // A shadowed bad value is a diagnostic: the flag's address is the value.
    let mut c = skeg(&[
        "config",
        "check",
        "--no-config",
        "--data-dir",
        data.to_str().unwrap(),
        "--addr",
        "127.0.0.1:0",
    ]);
    c.env("SKEG_ADDR", "not-a-socket");
    let (code, _, err) = run(c);
    assert_eq!(code, 0, "{err}");
    assert!(!data.exists());
}

#[test]
fn check_applies_the_servers_exposure_policy_without_binding() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--no-config",
        "--data-dir",
        data.to_str().unwrap(),
        "--addr",
        "0.0.0.0:7777",
    ]));
    assert_eq!(code, 2);
    assert!(err.contains("no authentication"), "{err}");
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  addr: \"0.0.0.0:7777\"\n",
    );
    assert_eq!(
        run(skeg(&[
            "config",
            "check",
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap()
        ]))
        .0,
        2,
        "from the file"
    );
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--no-config",
        "--data-dir",
        data.to_str().unwrap(),
        "--addr",
        "0.0.0.0:7777",
        "--allow-unauthenticated-network",
    ]));
    assert_eq!(code, 0, "{err}");
}

// R-T1-11: every chain ends at the build's default; absence is the default's value.

#[test]
fn show_carries_every_chain_down_to_the_builds_default() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let dd = data.to_str().unwrap();
    let only = show(&["--data-dir", dd, "server.workers"], &[]);
    assert_eq!(only["settings"]["server.workers"]["value"], 0);
    assert_eq!(
        sources(&only, "server.workers"),
        ["default"],
        "the default is the value, not shadowed by itself"
    );
    let flag = show(&["--data-dir", dd, "--workers", "3"], &[]);
    assert_eq!(
        sources(&flag, "server.workers"),
        ["flag:--workers", "default"]
    );
    assert_eq!(flag["settings"]["server.workers"]["shadows"][0]["raw"], "0");
    let env = show(&["--data-dir", dd], &[("SKEG_WORKERS", "3")]);
    assert_eq!(
        sources(&env, "server.workers"),
        ["env:SKEG_WORKERS", "default"]
    );
    let same = show(&["--data-dir", dd, "--workers", "0"], &[]);
    assert_eq!(
        sources(&same, "server.workers"),
        ["flag:--workers", "default"],
        "a value equal to the default is still an opinion"
    );
    let channel = show(&["--data-dir", dd], &[]);
    assert_eq!(channel["settings"]["auth.admin_channel"]["value"], "none");
    assert_eq!(sources(&channel, "auth.admin_channel"), ["default"]);
    let explicit = show(&["--data-dir", dd, "--admin-channel", "none"], &[]);
    assert_eq!(
        sources(&explicit, "auth.admin_channel"),
        ["flag:--admin-channel", "default"]
    );
    assert_eq!(sources(&channel, "server.addr"), ["default"]);
    assert_eq!(
        channel["settings"]["server.addr"]["value"],
        "127.0.0.1:6379"
    );
}

#[test]
fn show_gives_the_whole_chain_flag_env_auto_file_default() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    std::fs::create_dir(&data).unwrap();
    let auto = file(
        &data,
        "skeg.auto.json",
        r#"{"_note":"n","format":"skeg-auto","meta":{},"revision":7,"settings":{"server.workers":2,"observability.metrics_port":9100},"version":1}"#,
    );
    std::fs::set_permissions(&auto, std::fs::Permissions::from_mode(0o600)).unwrap();
    let cfg = file(
        d.path(),
        "skeg.yaml",
        &format!(
            "version: 1\nserver:\n  workers: 1\n  data_dir: \"{}\"\nobservability:\n  metrics_port: 9200\n",
            data.display()
        ),
    );
    let mut c = skeg(&[
        "config",
        "show",
        "--format",
        "json",
        "--config",
        cfg.to_str().unwrap(),
        "--workers",
        "4",
        "--metrics-port",
        "9400",
    ]);
    c.env("SKEG_WORKERS", "3").env("SKEG_METRICS_PORT", "9300");
    let (code, out, err) = run(c);
    assert_eq!(code, 0, "{err}");
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    let auto_src = format!("auto:{}#rev7", auto.display());
    let file_src = format!("file:{}", cfg.display());
    for key in ["server.workers", "observability.metrics_port"] {
        let env = if key == "server.workers" {
            "env:SKEG_WORKERS"
        } else {
            "env:SKEG_METRICS_PORT"
        };
        let flag = if key == "server.workers" {
            "flag:--workers"
        } else {
            "flag:--metrics-port"
        };
        assert_eq!(
            sources(&shown, key),
            [flag, env, auto_src.as_str(), file_src.as_str(), "default"],
            "{key}"
        );
    }
    let (code, text, _) = run({
        let mut c = skeg(&[
            "config",
            "show",
            "--sources",
            "--config",
            cfg.to_str().unwrap(),
            "--workers",
            "4",
            "server.workers",
        ]);
        c.env("SKEG_WORKERS", "3");
        c
    });
    assert_eq!(code, 0);
    assert!(
        text.contains("shadows 0 (default)"),
        "--sources stops short of the default: {text}"
    );
}

// Both formats resolve the same listeners; bad values are refused in both.

#[test]
fn yaml_and_toml_ask_for_the_same_listeners() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    for (addr, port) in [
        ("127.0.0.1:1", Some(1)),
        ("[::1]:65535", Some(65535)),
        ("127.0.0.1:0", Some(0)),
        ("[::1]:0", None),
    ] {
        let metrics_yaml = port
            .map(|p| format!("observability:\n  metrics_port: {p}\n"))
            .unwrap_or_default();
        let metrics_toml = port
            .map(|p| format!("[observability]\nmetrics_port = {p}\n"))
            .unwrap_or_default();
        let y = file(
            d.path(),
            "skeg.yaml",
            &format!("version: 1\nserver:\n  addr: \"{addr}\"\n{metrics_yaml}"),
        );
        let t = file(
            d.path(),
            "skeg.toml",
            &format!("version = 1\n[server]\naddr = \"{addr}\"\n{metrics_toml}"),
        );
        let read = |f: &Path| {
            let (code, out, err) = run(skeg(&[
                "config",
                "show",
                "--format",
                "json",
                "--config",
                f.to_str().unwrap(),
                "--data-dir",
                data.to_str().unwrap(),
                "server.addr",
                "observability.metrics_port",
            ]));
            assert_eq!(code, 0, "{err}");
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            (
                v["settings"]["server.addr"]["value"].clone(),
                v["settings"]["observability.metrics_port"]["value"].clone(),
            )
        };
        let (ya, yp) = read(&y);
        assert_eq!((ya.clone(), yp.clone()), read(&t), "{addr} {port:?}");
        assert_eq!(
            ya,
            addr.parse::<std::net::SocketAddr>().unwrap().to_string()
        );
        assert_eq!(
            yp,
            port.map_or(serde_json::Value::Null, serde_json::Value::from),
            "zero is not absence, absence is not zero"
        );
    }
    for bad in ["-1", "65536", "\"9100\"", "true"] {
        let y = file(
            d.path(),
            "skeg.yaml",
            &format!("version: 1\nobservability:\n  metrics_port: {bad}\n"),
        );
        let t = file(
            d.path(),
            "skeg.toml",
            &format!("version = 1\n[observability]\nmetrics_port = {bad}\n"),
        );
        for f in [y, t] {
            let (code, _, err) = run(skeg(&[
                "config",
                "check",
                "--config",
                f.to_str().unwrap(),
                "--data-dir",
                data.to_str().unwrap(),
            ]));
            assert_eq!(code, 2, "{bad} in {}: {err}", f.display());
        }
    }
}

// Precedence across layers; the address is never rewritten by the protocol.

#[test]
fn an_explicit_address_survives_a_protocol_from_another_layer() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let dd = data.to_str().unwrap();
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  addr: \"127.0.0.1:6379\"\n",
    );
    let shown = {
        let (code, out, err) = run(skeg(&[
            "config",
            "show",
            "--format",
            "json",
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            dd,
            "--protocol",
            "native",
        ]));
        assert_eq!(code, 0, "{err}");
        serde_json::from_str::<serde_json::Value>(&out).unwrap()
    };
    assert_eq!(
        shown["settings"]["server.addr"]["value"], "127.0.0.1:6379",
        "an explicit default-looking address rewritten"
    );
    assert_eq!(shown["settings"]["server.protocol"]["value"], "native");
    let derived = show(&["--data-dir", dd], &[("SKEG_SERVER__PROTOCOL", "native")]);
    assert_eq!(
        derived["settings"]["server.addr"]["value"], "127.0.0.1:7379",
        "no address anywhere: native's default"
    );
    assert_eq!(sources(&derived, "server.addr"), ["default"]);
    let legacy = show(
        &["--data-dir", dd],
        &[("SKEG_RESP3_ADDR", "127.0.0.1:6400")],
    );
    assert_eq!(
        sources(&legacy, "server.addr"),
        ["env:SKEG_RESP3_ADDR", "default"]
    );
    let native = show(
        &["--data-dir", dd, "--protocol", "native"],
        &[("SKEG_RESP3_ADDR", "127.0.0.1:6400")],
    );
    assert_eq!(
        native["settings"]["server.addr"]["value"], "127.0.0.1:7379",
        "the RESP-only name read under native"
    );
}

// Real listeners on port 0.

struct Started {
    guard: Guard,
    #[cfg_attr(not(feature = "metrics-http"), allow(dead_code))]
    lines: std::sync::mpsc::Receiver<String>,
    listen: PathBuf,
}

/// The server started with `args`, without `RUST_LOG`, once its listen file
/// names its port.
fn start(dir: &Path, args: &[&str]) -> Started {
    start_within(dir, args, Duration::from_secs(20), None)
}

fn start_within(dir: &Path, args: &[&str], wait: Duration, listen: Option<PathBuf>) -> Started {
    let listen = listen.unwrap_or_else(|| {
        dir.join(format!(
            "listen-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    });
    let mut command = skeg(args);
    command
        .env("SKEG_LISTEN_FILE", &listen)
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut guard = Guard(Some(command.spawn().unwrap()));
    let out = std::io::BufReader::new(guard.child().stdout.take().unwrap());
    let (tx, lines) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in out.lines().map_while(Result::ok) {
            let _ = tx.send(line);
        }
    });
    let deadline = Instant::now() + wait;
    while std::fs::read_to_string(&listen).map_or(true, |t| !t.ends_with('\n')) {
        assert!(
            guard.child().try_wait().unwrap().is_none(),
            "the server exited"
        );
        assert!(Instant::now() < deadline, "never listened");
        std::thread::sleep(Duration::from_millis(20));
    }
    Started {
        guard,
        lines,
        listen,
    }
}

impl Started {
    fn api(&self) -> std::net::SocketAddr {
        std::fs::read_to_string(&self.listen)
            .unwrap()
            .trim_end()
            .replacen(' ', ":", 1)
            .parse()
            .unwrap()
    }
    #[cfg(feature = "metrics-http")]
    fn metrics(&self) -> std::net::SocketAddr {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let line = self
                .lines
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("no metrics line on stdout");
            if let Some(at) = line.strip_prefix("skeg metrics on http://") {
                return at.trim_end_matches("/metrics").parse().unwrap();
            }
        }
    }
    fn stop(self) {
        drop(self.guard);
    }
}

fn resp_ping(addr: std::net::SocketAddr) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(b"*1\r\n$4\r\nPING\r\n").unwrap();
    let mut reply = [0u8; 7];
    s.read_exact(&mut reply).unwrap();
    assert_eq!(&reply, b"+PONG\r\n");
}

/// A native reply as PING's success: `Op::Ok`, no flags, `req_id`, and an
/// empty payload. The declared length is checked before anything is read.
fn native_ok(
    header: &[u8; skeg_proto::HEADER_LEN],
    payload: &[u8],
    req_id: u64,
) -> Result<(), String> {
    use skeg_proto::*;
    let mut bytes = bytes::BytesMut::from(&header[..]);
    bytes.extend_from_slice(payload);
    let frame = FrameParser::new()
        .feed(&mut bytes)
        .map_err(|e| format!("{e:?}"))?
        .ok_or("an incomplete frame")?;
    if frame.header.op != Op::Ok {
        return Err(format!("{:?}, not Ok", frame.header.op));
    }
    if frame.header.req_id != req_id || !frame.header.flags.is_empty() || !frame.payload.is_empty()
    {
        return Err(format!(
            "{:?} with {} payload bytes",
            frame.header,
            frame.payload.len()
        ));
    }
    Ok(())
}

#[cfg(feature = "metrics-http")]
fn native_ping(addr: std::net::SocketAddr) {
    use skeg_proto::*;
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(&encode_frame_versioned(
        VERSION_V1,
        Op::Ping,
        Flags::empty(),
        7,
        &[],
    ))
    .unwrap();
    let mut header = [0u8; HEADER_LEN];
    s.read_exact(&mut header).unwrap();
    let len = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    assert!(len <= 64, "a PING reply of {len} bytes");
    let mut payload = vec![0u8; len];
    s.read_exact(&mut payload).unwrap();
    native_ok(&header, &payload, 7).unwrap();
}

/// The judge takes PING's success and nothing else.
#[test]
fn the_native_judge_takes_only_an_empty_ok() {
    use skeg_proto::*;
    let split = |b: bytes::Bytes| {
        let mut h = [0u8; HEADER_LEN];
        h.copy_from_slice(&b[..HEADER_LEN]);
        (h, b[HEADER_LEN..].to_vec())
    };
    let (h, p) = split(encode_ok(7));
    assert!(native_ok(&h, &p, 7).is_ok());
    let (h, p) = split(encode_err(7, ErrCode::Internal, "no"));
    assert!(native_ok(&h, &p, 7).is_err());
    // An error with nothing in it: only the op tells it from success.
    let (h, p) = split(encode_frame_versioned(
        VERSION_V1,
        Op::Err,
        Flags::empty(),
        7,
        &[],
    ));
    assert!(p.is_empty());
    assert!(native_ok(&h, &p, 7).unwrap_err().contains("not Ok"));
    let (h, p) = split(encode_ok(8));
    assert!(native_ok(&h, &p, 7).is_err(), "another request's reply");
    let (h, p) = split(encode_ok_value(7, b"x"));
    assert!(native_ok(&h, &p, 7).is_err(), "a payload");
}

/// GET /metrics, the whole reply within 5 seconds: the reply, or why not.
fn http_get(addr: std::net::SocketAddr) -> std::io::Result<String> {
    let deadline = Instant::now() + Duration::from_secs(5);
    let left = || {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or(std::io::ErrorKind::TimedOut)
    };
    let mut s = std::net::TcpStream::connect_timeout(&addr, left()?)?;
    s.write_all(b"GET /metrics HTTP/1.0\r\n\r\n")?;
    let mut reply = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        s.set_read_timeout(Some(left()?))?;
        match s.read(&mut buf)? {
            0 => return Ok(String::from_utf8_lossy(&reply).into_owned()),
            n => reply.extend_from_slice(&buf[..n]),
        }
    }
}

#[cfg(feature = "metrics-http")]
fn get_metrics(addr: std::net::SocketAddr) {
    let reply = http_get(addr).unwrap();
    assert!(
        reply.starts_with("HTTP/1.") && reply.contains(" 200 "),
        "{}",
        &reply[..reply.len().min(80)]
    );
}

/// A peer that never answers fails the fetch within its timeout.
#[test]
fn a_silent_http_peer_fails_within_the_timeout() {
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = silent.local_addr().unwrap();
    let hold = std::thread::spawn(move || {
        let (_conn, _) = silent.accept().unwrap();
        std::thread::sleep(Duration::from_secs(8));
    });
    let started = Instant::now();
    assert!(http_get(addr).is_err());
    assert!(
        started.elapsed() < Duration::from_secs(7),
        "the fetch waited {:?}",
        started.elapsed()
    );
    hold.join().unwrap();
}

/// A peer that keeps sending, a byte a second, still fails the fetch within
/// its whole limit, not per read.
#[test]
fn a_trickling_http_peer_fails_within_the_whole_limit() {
    let slow = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = slow.local_addr().unwrap();
    let feed = std::thread::spawn(move || {
        let (mut conn, _) = slow.accept().unwrap();
        for _ in 0..12 {
            if conn.write_all(b"x").is_err() {
                return;
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    });
    let started = Instant::now();
    let got = http_get(addr);
    assert!(got.is_err(), "a trickle was taken for a reply: {got:?}");
    assert!(
        started.elapsed() < Duration::from_millis(6500),
        "the fetch waited {:?}",
        started.elapsed()
    );
    feed.join().unwrap();
}

/// Whether `pid` still names a process.
fn alive(pid: u32) -> bool {
    // SAFETY: signal 0 checks for the process only; nothing is delivered.
    #[allow(unsafe_code)]
    unsafe {
        libc::kill(pid as libc::pid_t, 0) == 0
    }
}

/// A test that fails while its server runs, or while waiting for it to
/// listen, leaves no process behind.
#[test]
fn a_failing_test_reaps_its_server() {
    let d = tempfile::TempDir::new().unwrap();
    let pid = std::sync::Mutex::new(0u32);
    let after_bind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let s = start(
            d.path(),
            &[
                "--addr",
                "127.0.0.1:0",
                "--data-dir",
                d.path().join("a").to_str().unwrap(),
            ],
        );
        *pid.lock().unwrap() = s.guard.pid();
        panic!("a controlled failure after the bind");
    }));
    assert!(after_bind.is_err());
    let after = *pid.lock().unwrap();
    assert!(
        after != 0 && !alive(after),
        "pid {after} left running after a failure past the bind"
    );
    // A listen file that cannot be written: the server runs, the wait fails.
    let unwritable = d.path().join("no-such-dir").join("listen");
    let before = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        start_within(
            d.path(),
            &[
                "--addr",
                "127.0.0.1:0",
                "--data-dir",
                d.path().join("b").to_str().unwrap(),
            ],
            Duration::from_secs(2),
            Some(unwritable),
        );
    }));
    assert!(before.is_err(), "the wait did not fail");
    std::thread::sleep(Duration::from_millis(200));
    let leftovers = Command::new("pgrep")
        .args(["-f", d.path().join("b").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&leftovers.stdout).trim().is_empty(),
        "a server left running after a failed wait"
    );
}

/// Metrics asked for and nobody reading stdout: the server still starts and
/// serves.
#[cfg(feature = "metrics-http")]
#[test]
fn a_closed_stdout_does_not_stop_a_server_with_metrics() {
    let d = tempfile::TempDir::new().unwrap();
    let listen = d.path().join("listen");
    let mut command = skeg(&[
        "--addr",
        "127.0.0.1:0",
        "--metrics-port",
        "0",
        "--data-dir",
        d.path().join("a").to_str().unwrap(),
    ]);
    command
        .env("SKEG_LISTEN_FILE", &listen)
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut guard = Guard(Some(command.spawn().unwrap()));
    drop(guard.child().stdout.take());
    let deadline = Instant::now() + Duration::from_secs(20);
    while std::fs::read_to_string(&listen).map_or(true, |t| !t.ends_with('\n')) {
        assert!(
            guard.child().try_wait().unwrap().is_none(),
            "the server exited with stdout closed"
        );
        assert!(Instant::now() < deadline, "never listened");
        std::thread::sleep(Duration::from_millis(20));
    }
    let api = std::fs::read_to_string(&listen)
        .unwrap()
        .trim_end()
        .replacen(' ', ":", 1)
        .parse()
        .unwrap();
    resp_ping(api);
    assert!(guard.child().try_wait().unwrap().is_none());
}

#[cfg(feature = "metrics-http")]
#[test]
fn port_zero_is_bound_by_the_os_and_reported_without_rust_log() {
    let d = tempfile::TempDir::new().unwrap();
    let resp = start(
        d.path(),
        &[
            "--addr",
            "127.0.0.1:0",
            "--metrics-port",
            "0",
            "--data-dir",
            d.path().join("a").to_str().unwrap(),
        ],
    );
    let (api, metrics) = (resp.api(), resp.metrics());
    assert_ne!(api.port(), 0);
    assert_ne!(metrics.port(), 0);
    assert_ne!(
        api.port(),
        metrics.port(),
        "the listen file names the metrics port"
    );
    resp_ping(api);
    get_metrics(metrics);
    resp.stop();
    let native = start(
        d.path(),
        &[
            "--protocol",
            "native",
            "--addr",
            "127.0.0.1:0",
            "--data-dir",
            d.path().join("b").to_str().unwrap(),
        ],
    );
    assert_ne!(native.api().port(), 0);
    native_ping(native.api());
    native.stop();
}

// Failures and security.

#[test]
fn an_occupied_port_fails_the_start_with_no_fallback() {
    let d = tempfile::TempDir::new().unwrap();
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = held.local_addr().unwrap().port().to_string();
    let listen = d.path().join("listen");
    for args in [
        vec!["--addr".to_owned(), format!("127.0.0.1:{port}")],
        vec![
            "--addr".to_owned(),
            "127.0.0.1:0".to_owned(),
            "--metrics-port".to_owned(),
            port.clone(),
        ],
    ] {
        let mut c = skeg(&args.iter().map(String::as_str).collect::<Vec<_>>());
        c.arg("--data-dir")
            .arg(d.path().join("data"))
            .env("SKEG_LISTEN_FILE", &listen);
        let (code, _, err) = run(c);
        assert_eq!(code, 1, "{args:?}: {err}");
        assert!(!listen.exists(), "{args:?}: it listened somewhere else");
    }
    drop(held);
}

#[test]
fn a_network_address_without_authentication_is_refused_from_file_or_environment() {
    let d = tempfile::TempDir::new().unwrap();
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  addr: \"0.0.0.0:0\"\n",
    );
    let (code, _, err) = run(skeg(&[
        "--config",
        f.to_str().unwrap(),
        "--data-dir",
        d.path().join("a").to_str().unwrap(),
    ]));
    assert_eq!(code, 1, "file: {err}");
    assert!(err.contains("no authentication"), "{err}");
    let mut c = skeg(&["--data-dir", d.path().join("b").to_str().unwrap()]);
    c.env("SKEG_SERVER__ADDR", "0.0.0.0:0");
    let (code, _, err) = run(c);
    assert_eq!(code, 1, "env: {err}");
}

#[test]
fn the_address_cannot_be_changed_at_runtime() {
    let d = tempfile::TempDir::new().unwrap();
    let s = start(
        d.path(),
        &[
            "--addr",
            "127.0.0.1:0",
            "--data-dir",
            d.path().join("a").to_str().unwrap(),
        ],
    );
    let mut c = std::net::TcpStream::connect(s.api()).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    c.write_all(b"*5\r\n$15\r\nSKEG.CONFIG.SET\r\n$11\r\nserver.addr\r\n$14\r\n127.0.0.1:6390\r\n$2\r\nAT\r\n$7\r\nRESTART\r\n").unwrap();
    let mut first = [0u8; 1];
    c.read_exact(&mut first).unwrap();
    assert_eq!(
        &first, b"-",
        "SKEG.CONFIG.SET of the address was not refused"
    );
    s.stop();
}

// Lifecycle.

#[test]
fn a_file_edit_waits_for_a_restart_and_the_restart_applies_it() {
    let d = tempfile::TempDir::new().unwrap();
    // Both held at once, so they are two ports; released just before use.
    let (a, b) = (
        std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
        std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
    );
    let (first, second) = (a.local_addr().unwrap(), b.local_addr().unwrap());
    drop((a, b));
    let data = d.path().join("data");
    let f = file(
        d.path(),
        "skeg.yaml",
        &format!("version: 1\nserver:\n  addr: \"{first}\"\n"),
    );
    let s = start(
        d.path(),
        &[
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
        ],
    );
    assert_eq!(s.api(), first);
    file(
        d.path(),
        "skeg.yaml",
        &format!("version: 1\nserver:\n  addr: \"{second}\"\n"),
    );
    std::thread::sleep(Duration::from_millis(300));
    resp_ping(first);
    assert!(
        std::net::TcpStream::connect(second).is_err(),
        "the edit was applied to a running server"
    );
    s.stop();
    let s = start(
        d.path(),
        &[
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
        ],
    );
    assert_eq!(
        s.api(),
        second,
        "the restart did not take the edited address"
    );
    resp_ping(second);
    assert!(
        std::net::TcpStream::connect(first).is_err(),
        "the old listener is still held"
    );
    s.stop();
}

// A build without the exporter or the tenant adapter: what it cannot serve
// is refused before any bind, by the server (exit 1) and by `config check`
// (exit 2) alike, from every layer that can ask for it.

#[cfg(not(feature = "metrics-http"))]
#[test]
fn without_metrics_http_a_metrics_port_is_refused_from_every_layer() {
    let d = tempfile::TempDir::new().unwrap();
    let listen = d.path().join("listen");
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nobservability:\n  metrics_port: 0\n",
    );
    let layers: [(Vec<&str>, Vec<(&str, &str)>); 3] = [
        (vec!["--metrics-port", "0"], vec![]),
        (vec![], vec![("SKEG_METRICS_PORT", "0")]),
        (vec!["--config", f.to_str().unwrap()], vec![]),
    ];
    for (args, envs) in &layers {
        for sub in [&[][..], &["config", "check"]] {
            let mut c = skeg(&[sub, &args[..]].concat());
            c.args(["--addr", "127.0.0.1:0"])
                .arg("--data-dir")
                .arg(d.path().join("data"))
                .env("SKEG_LISTEN_FILE", &listen)
                .envs(envs.iter().copied());
            let (code, _, err) = run(c);
            assert_eq!(
                code,
                if sub.is_empty() { 1 } else { 2 },
                "{sub:?} {args:?} {envs:?}: {err}"
            );
            assert!(
                err.contains("no `metrics-http` feature"),
                "{sub:?} {args:?} {envs:?}: {err}"
            );
            assert!(!listen.exists(), "{args:?} {envs:?}: it listened");
        }
    }
}

#[cfg(not(feature = "metrics-http"))]
#[test]
fn without_metrics_http_a_server_that_asks_for_no_exporter_serves() {
    let d = tempfile::TempDir::new().unwrap();
    let s = start(
        d.path(),
        &[
            "--addr",
            "127.0.0.1:0",
            "--data-dir",
            d.path().join("data").to_str().unwrap(),
        ],
    );
    resp_ping(s.api());
    s.stop();
}

#[cfg(not(feature = "tenant-auth"))]
#[test]
fn without_tenant_auth_the_tenant_settings_are_refused_before_any_bind() {
    let d = tempfile::TempDir::new().unwrap();
    let listen = d.path().join("listen");
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nauth:\n  tenant_auth: \"a.kdb\"\n",
    );
    for args in [
        vec!["--tenant-auth", "a.kdb"],
        vec!["--tenant-auth", "a.kdb", "--tenant-strict"],
        vec!["--config", f.to_str().unwrap()],
    ] {
        for sub in [&[][..], &["config", "check"]] {
            let mut c = skeg(&[sub, &args[..]].concat());
            c.args(["--addr", "127.0.0.1:0"])
                .arg("--data-dir")
                .arg(d.path().join("data"))
                .env("SKEG_LISTEN_FILE", &listen);
            let (code, _, err) = run(c);
            assert_eq!(
                code,
                if sub.is_empty() { 1 } else { 2 },
                "{sub:?} {args:?}: {err}"
            );
            assert!(
                err.contains("no tenant-auth support"),
                "{sub:?} {args:?}: {err}"
            );
            assert!(!listen.exists(), "{args:?}: it listened");
        }
    }
}
