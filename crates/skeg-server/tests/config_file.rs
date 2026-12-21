// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `--config FILE`: the file's settings reach the server's real consumers, a
//! flag or an environment variable replaces them, and a setting the schema
//! designs but this build does not apply is refused before anything opens.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn skeg() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_skeg"));
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            command.env_remove(var);
        }
    }
    command
        .env("SKEG_SHARDS", "1")
        .env("RUST_LOG", "off")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    command
}

fn file(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("skeg.yaml");
    std::fs::write(&path, text).unwrap();
    path
}

/// The process refused to start: it exited unsuccessfully within the
/// deadline, and this is what it said. One still running at the deadline
/// started, and is stopped.
fn refused(mut command: Command) -> String {
    let mut child = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("started: still running after the deadline");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut err = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut err)
        .unwrap();
    assert!(!status.success(), "exited zero: {err}");
    err
}

/// Started, answered PING where it says it listens, then stopped.
fn serves(command: Command, dir: &Path) {
    serving(command, dir, |_| {});
}

/// Started, answered PING where it says it listens, was handed to `talk`,
/// then stopped.
fn serving(mut command: Command, dir: &Path, talk: impl FnOnce(&mut std::net::TcpStream)) {
    let listen = dir.join("listen");
    let mut child = command.env("SKEG_LISTEN_FILE", &listen).spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let addr = loop {
        if let Some(addr) = std::fs::read_to_string(&listen)
            .ok()
            .and_then(|t| t.strip_suffix('\n').map(|l| l.replacen(' ', ":", 1)))
        {
            break addr;
        }
        if let Ok(Some(status)) = child.try_wait() {
            let mut err = String::new();
            child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut err)
                .unwrap();
            panic!("exited {status}: {err}");
        }
        assert!(Instant::now() < deadline, "never listened");
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut stream = std::net::TcpStream::connect(&addr).unwrap();
    stream.write_all(b"*1\r\n$4\r\nPING\r\n").unwrap();
    let mut reply = [0u8; 7];
    stream.read_exact(&mut reply).unwrap();
    assert_eq!(&reply, b"+PONG\r\n");
    talk(&mut stream);
    let _ = child.kill();
    let _ = child.wait();
}

/// Send `args` as one command and read its reply, whole, as text.
fn ask(stream: &mut std::net::TcpStream, args: &[&str]) -> String {
    let mut frame = format!("*{}\r\n", args.len());
    for a in args {
        frame.push_str(&format!("${}\r\n{a}\r\n", a.len()));
    }
    stream.write_all(frame.as_bytes()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let mut reply = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => reply.extend_from_slice(&buf[..n]),
            Err(e) if reply.is_empty() => panic!("no reply: {e}"),
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&reply).into_owned()
}

fn has_store(dir: &Path) -> bool {
    dir.join("shard-0").exists()
}

#[test]
fn the_files_address_and_data_dir_reach_the_server() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("from-file");
    let config = file(
        d.path(),
        &format!(
            "version: 1\nserver:\n  addr: \"127.0.0.1:0\"\n  data_dir: \"{}\"\n",
            data.display()
        ),
    );
    let mut command = skeg();
    command.arg("--config").arg(&config);
    serves(command, d.path());
    assert!(
        has_store(&data),
        "the store was not made where the file said"
    );
}

#[test]
fn a_flag_and_the_environment_replace_the_file() {
    let d = tempfile::TempDir::new().unwrap();
    let (in_file, by_flag, by_env) = (
        d.path().join("file"),
        d.path().join("flag"),
        d.path().join("env"),
    );
    let config = file(
        d.path(),
        &format!(
            "version: 1\nserver:\n  addr: \"127.0.0.1:0\"\n  data_dir: \"{}\"\n",
            in_file.display()
        ),
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(&by_flag);
    serves(command, d.path());
    std::fs::remove_file(d.path().join("listen")).unwrap();
    let mut command = skeg();
    command
        .env("SKEG_CONFIG", &config)
        .env("SKEG_DATA_DIR", &by_env);
    serves(command, d.path());
    assert!(
        has_store(&by_flag) && has_store(&by_env) && !in_file.exists(),
        "the file's data_dir was used over a flag or the environment"
    );
}

/// The file's protocol reaches the server's own wire checks: the checker
/// takes the file, the server refuses tenant flags on the native wire.
#[test]
fn the_files_protocol_reaches_the_servers_wire_checks() {
    let d = tempfile::TempDir::new().unwrap();
    let config = file(d.path(), "version: 1\nserver:\n  protocol: native\n");
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--tenant-auth")
        .arg(d.path().join("auth.kdb"))
        .arg("--data-dir")
        .arg(d.path().join("data"));
    let err = refused(command);
    assert!(err.contains("needs the RESP3 wire"), "{err}");
}

#[test]
fn an_explicit_admin_channel_beside_tenant_auth_is_refused_as_on_the_command_line() {
    let d = tempfile::TempDir::new().unwrap();
    let config = file(
        d.path(),
        "version: 1\nauth:\n  tenant_auth: \"auth.kdb\"\n  admin_channel: none\n",
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(d.path().join("data"));
    let err = refused(command);
    assert!(
        err.contains("--admin-channel is for a server without --tenant-auth"),
        "{err}"
    );
}

#[test]
fn a_setting_this_build_does_not_apply_is_refused_before_anything_opens() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    for (text, key) in [
        (
            "version: 1\nindex_defaults:\n  cache:\n    size_mib: 64\n",
            "index_defaults.cache is not applied by this build",
        ),
        (
            "version: 1\ntemplates:\n  small:\n    cache:\n      size_mib: 64\n",
            "templates.small.cache is not applied by this build",
        ),
        (
            "version: 1\nserver:\n  shards:\n    on_core_mismatch: refuse\n",
            "server.shards.on_core_mismatch is not applied by this build",
        ),
    ] {
        let config = file(d.path(), text);
        let mut command = skeg();
        command
            .arg("--config")
            .arg(&config)
            .arg("--data-dir")
            .arg(&data);
        let err = refused(command);
        assert!(err.contains(key), "{key}: {err}");
        assert!(!data.exists(), "{key}: a store was made");
    }
}

#[test]
fn the_files_index_defaults_and_templates_reach_a_create() {
    let d = tempfile::TempDir::new().unwrap();
    let config = file(
        d.path(),
        "version: 1\nserver:\n  addr: \"127.0.0.1:0\"\nindex_defaults:\n  code:\n    type: tq4\n\
         templates:\n  small:\n    code:\n      type: int8\n",
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(d.path().join("data"));
    serving(command, d.path(), |s| {
        for (name, extra, kind) in [("a", None, "tq4"), ("b", Some("small"), "int8")] {
            let mut create = vec!["SKEG.VINDEX.CREATE", name, "4", "BACKEND", "disk"];
            if let Some(t) = extra {
                create.extend(["TEMPLATE", t]);
            }
            let created = ask(s, &create);
            assert!(created.starts_with("+OK"), "{name}: {created}");
            let info = ask(s, &["SKEG.VINDEX.INFO", name]);
            assert!(info.contains(&format!("{kind}\r\n")), "{name}: {info}");
        }
    });
}

#[test]
fn an_invalid_file_is_refused_with_its_line() {
    let d = tempfile::TempDir::new().unwrap();
    let config = file(d.path(), "version: 1\nserver:\n  port: 1234\n");
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(d.path().join("data"));
    let err = refused(command);
    assert!(
        err.contains("line 3") && err.contains("server.port: unknown key"),
        "{err}"
    );
}

/// The canonical `SKEG_<SECTION>__<KEY>` name is the environment's: it
/// replaces the file.
#[test]
fn the_canonical_environment_name_replaces_the_file() {
    let d = tempfile::TempDir::new().unwrap();
    let (in_file, by_env) = (d.path().join("file"), d.path().join("env"));
    let config = file(
        d.path(),
        &format!(
            "version: 1\nserver:\n  addr: \"127.0.0.1:0\"\n  data_dir: \"{}\"\n",
            in_file.display()
        ),
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .env("SKEG_SERVER__DATA_DIR", &by_env);
    serves(command, d.path());
    assert!(has_store(&by_env) && !in_file.exists());
}

/// A canonical name and the legacy one it replaces are one opinion: the
/// same value once parsed is that value, two different ones are refused,
/// naming both, before anything opens.
#[test]
fn a_canonical_and_a_legacy_name_that_disagree_are_refused() {
    let d = tempfile::TempDir::new().unwrap();
    // No flag: one would replace both names, and neither would be read.
    // In a scratch directory, where the default store would be made.
    let data = d.path().join("data");
    for (canonical, legacy, a, b) in [
        ("SKEG_SERVER__DATA_DIR", "SKEG_DATA_DIR", "x", "y"),
        (
            "SKEG_SERVER__ADDR",
            "SKEG_ADDR",
            "127.0.0.1:0",
            "127.0.0.1:1",
        ),
        ("SKEG_SERVER__WORKERS", "SKEG_WORKERS", "1", "2"),
        ("SKEG_STORAGE__TIER_MMAP", "SKEG_TIER_MMAP", "true", "false"),
        (
            "SKEG_OBSERVABILITY__METRICS_PORT",
            "SKEG_METRICS_PORT",
            "0",
            "9100",
        ),
    ] {
        let mut command = skeg();
        command
            .current_dir(d.path())
            .env(canonical, a)
            .env(legacy, b);
        let err = refused(command);
        assert!(
            err.contains(canonical) && err.contains(legacy),
            "{canonical}/{legacy}: {err}"
        );
        assert!(!data.exists(), "{canonical}: a store was made");
    }
    let mut command = skeg();
    command
        .env("SKEG_SERVER__ADDR", "127.0.0.1:0")
        .env("SKEG_ADDR", "127.0.0.1:00")
        .arg("--data-dir")
        .arg(&data);
    serves(command, d.path());
}

/// Under RESP3 `SKEG_RESP3_ADDR` is an environment name for the address:
/// above the file, and refused beside another that disagrees. Under
/// native it has no opinion.
#[test]
fn the_resp_only_address_is_the_environments_under_resp3_alone() {
    let d = tempfile::TempDir::new().unwrap();
    let config = file(d.path(), "version: 1\nserver:\n  addr: \"127.0.0.1:1\"\n");
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .env("SKEG_RESP3_ADDR", "127.0.0.1:0")
        .arg("--data-dir")
        .arg(d.path().join("a"));
    serves(command, d.path());
    std::fs::remove_file(d.path().join("listen")).unwrap();
    let mut command = skeg();
    command
        .env("SKEG_ADDR", "127.0.0.1:0")
        .env("SKEG_RESP3_ADDR", "127.0.0.1:1")
        .arg("--data-dir")
        .arg(d.path().join("b"));
    let err = refused(command);
    assert!(
        err.contains("SKEG_ADDR") && err.contains("SKEG_RESP3_ADDR"),
        "{err}"
    );
    let mut command = skeg();
    let listen = d.path().join("listen");
    let _ = std::fs::remove_file(&listen);
    command
        .env("SKEG_ADDR", "127.0.0.1:0")
        .env("SKEG_RESP3_ADDR", "127.0.0.1:1")
        .env("SKEG_PROTOCOL", "native")
        .env("SKEG_LISTEN_FILE", &listen)
        .arg("--data-dir")
        .arg(d.path().join("c"));
    let mut child = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !listen.exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "native refused a RESP-only name it should not read"
        );
        assert!(Instant::now() < deadline, "never listened");
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn a_value_flag_given_twice_is_refused() {
    let d = tempfile::TempDir::new().unwrap();
    for flag in [
        "--addr",
        "--data-dir",
        "--workers",
        "--metrics-port",
        "--mode",
        "--tenant-auth",
        "--admin-tenant",
        "--admin-channel",
        "--tier",
    ] {
        let value = match flag {
            "--workers" => "1",
            "--metrics-port" => "0",
            "--mode" => "rw",
            "--admin-channel" => "none",
            "--tier" => "tq2",
            "--addr" => "127.0.0.1:0",
            _ => "x",
        };
        // In a scratch directory: a build that took the second value would
        // make its store under the default `./data`.
        let mut command = skeg();
        command
            .current_dir(d.path())
            .arg(flag)
            .arg(value)
            .arg(flag)
            .arg(value);
        let err = refused(command);
        assert!(
            err.contains(&format!("{flag} given twice")),
            "{flag}: {err}"
        );
    }
}

/// `observability.metrics_port: 0` is a request for a port, not absence:
/// the exporter binds one the OS assigns and says which.
#[cfg(feature = "metrics-http")]
#[test]
fn an_explicit_zero_metrics_port_binds_a_port_the_os_assigns() {
    use std::io::BufRead;
    let d = tempfile::TempDir::new().unwrap();
    let config = file(
        d.path(),
        "version: 1\nserver:\n  addr: \"127.0.0.1:0\"\nobservability:\n  metrics_port: 0\n",
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(d.path().join("data"))
        .env("RUST_LOG", "info")
        .stdout(Stdio::piped());
    let mut child = command.spawn().unwrap();
    let out = std::io::BufReader::new(child.stdout.take().unwrap());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in out.lines().map_while(Result::ok) {
            if let Some(at) = line.split("http://").nth(1) {
                let _ = tx.send(at.trim_end_matches("/metrics").to_owned());
                return;
            }
        }
    });
    let bound = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("no exporter address in the log");
    let addr: std::net::SocketAddr = bound.parse().unwrap();
    assert_ne!(addr.port(), 0, "the port the OS gave was not reported");
    let mut stream = std::net::TcpStream::connect(addr).unwrap();
    stream.write_all(b"GET /metrics HTTP/1.0\r\n\r\n").unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1."), "{reply}");
    let _ = child.kill();
    let _ = child.wait();
}

/// An empty boolean variable has no opinion: the file's `true` stands,
/// under the canonical name and the legacy one alike.
#[test]
fn an_empty_boolean_variable_leaves_the_files_value() {
    use std::io::BufRead;
    for name in ["SKEG_STORAGE__TIER_MMAP", "SKEG_TIER_MMAP"] {
        let d = tempfile::TempDir::new().unwrap();
        let config = file(
            d.path(),
            "version: 1\nserver:\n  addr: \"127.0.0.1:0\"\nstorage:\n  tier_mmap: true\n",
        );
        let mut command = skeg();
        command
            .arg("--config")
            .arg(&config)
            .arg("--data-dir")
            .arg(d.path().join("data"))
            .env(name, "")
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let out = std::io::BufReader::new(child.stdout.take().unwrap());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in out.lines().map_while(Result::ok) {
                let done = line.contains("listening on");
                let _ = tx.send(line);
                if done {
                    return;
                }
            }
        });
        let mut log = Vec::new();
        while let Ok(line) = rx.recv_timeout(Duration::from_secs(20)) {
            let done = line.contains("listening on");
            log.push(line);
            if done {
                break;
            }
        }
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            log.iter().any(|l| l.contains("listening on")),
            "{name}: never listened: {log:?}"
        );
        assert!(
            log.iter().any(|l| l.contains("--tier-mmap:")),
            "{name}= turned the file's tier_mmap off: {log:?}"
        );
    }
}
