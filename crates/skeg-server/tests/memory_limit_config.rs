//! `memory.limit_bytes` and `memory.reserve_bytes` through the server's one
//! resolver: the canonical name, the 0.8 one, the file. A value that does not
//! parse or falls outside the schema's range refuses the start, in the server
//! and in `skeg config check` alike, rather than leave the process without a
//! ceiling. An applied value is read back from the governor, through
//! `SKEG.STATS`.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/child.rs"]
mod child;

const BIN: &str = env!("CARGO_BIN_EXE_skeg");
const LIMIT: u64 = 1 << 30;
/// The governor's reserve for `LIMIT` when none is set: a tenth of it.
const DEFAULT_RESERVE: u64 = LIMIT / 10;

fn skeg(args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut command = Command::new(BIN);
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            command.env_remove(var);
        }
    }
    command.args(args).env("RUST_LOG", "off").stdin(Stdio::null());
    for (k, v) in env {
        command.env(k, v);
    }
    command
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn server(dir: &Path, port: u16, extra: &[&str], env: &[(&str, &str)]) -> Command {
    let data = dir.join("data");
    let addr = format!("127.0.0.1:{port}");
    let args = [&["--addr", addr.as_str(), "--data-dir", data.to_str().unwrap(), "--admin-channel", "loopback"], extra].concat();
    skeg(&args, env)
}

/// The server's start and `config check` both refuse, naming `why`.
fn refused(env: &[(&str, &str)], why: &str) {
    let dir = tempfile::tempdir().unwrap();
    let (code, out, err, _) = child::run_within(server(dir.path(), free_port(), &[], env), Duration::from_secs(10));
    assert_ne!(code, 0, "{env:?}: the server started");
    assert!(out.contains(why) || err.contains(why), "{env:?}: the refusal does not name {why}: {out} {err}");
    let data = dir.path().join("data");
    let check = skeg(&["config", "check", "--no-config", "--data-dir", data.to_str().unwrap()], env);
    let (code, out, err, _) = child::run_within(check, Duration::from_secs(10));
    assert_ne!(code, 0, "{env:?}: config check accepted it");
    assert!(out.contains(why) || err.contains(why), "{env:?}: check does not name {why}: {out} {err}");
}

/// The governor's gauges of a server started so, from `SKEG.STATS`.
fn gauges(extra: &[&str], env: &[(&str, &str)]) -> std::collections::BTreeMap<String, u64> {
    struct Ends(std::process::Child);
    impl Drop for Ends {
        fn drop(&mut self) {
            let pid = self.0.id();
            child::kill_group(pid);
            let _ = self.0.kill();
            let _ = self.0.wait();
            child::gone_or_abort(pid, child::group_gone_within(pid, child::DRAIN));
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let mut command = server(dir.path(), port, extra, env);
    command.env("RUST_LOG", "info");
    child::in_own_group(&mut command);
    let mut running = Ends(command.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap());
    let stdout = running.0.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                return;
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(Ok(line)) if line.contains("server listening") => break,
            Ok(Ok(_)) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let mut err = String::new();
                let _ = running.0.stderr.take().unwrap().read_to_string(&mut err);
                panic!("{extra:?} {env:?}: the server exited before listening: {err}");
            }
            _ => panic!("{extra:?} {env:?}: no server listening within 20s"),
        }
    }
    let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    conn.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    conn.write_all(b"*1\r\n$10\r\nSKEG.STATS\r\n").unwrap();
    let mut buf = Vec::new();
    let body = loop {
        if let Some(end) = buf.windows(2).position(|w| w == b"\r\n") {
            assert_eq!(buf.first(), Some(&b'$'), "SKEG.STATS: {:?}", String::from_utf8_lossy(&buf));
            let len: usize = String::from_utf8_lossy(&buf[1..end]).parse().unwrap();
            if buf.len() >= end + 2 + len {
                break String::from_utf8_lossy(&buf[end + 2..end + 2 + len]).into_owned();
            }
        }
        let mut chunk = [0u8; 65536];
        let n = conn.read(&mut chunk).expect("SKEG.STATS did not answer");
        assert_ne!(n, 0, "SKEG.STATS: connection closed");
        buf.extend_from_slice(&chunk[..n]);
    };
    drop(running);
    body.lines()
        .filter(|l| l.starts_with("skeg_memory_"))
        .filter_map(|l| l.rsplit_once(' ').and_then(|(k, v)| Some((k.to_owned(), v.parse().ok()?))))
        .collect()
}

/// The governor holds `limit` as its ceiling and `reserve` back from it.
fn applied(extra: &[&str], env: &[(&str, &str)], limit: u64, reserve: u64) {
    let g = gauges(extra, env);
    assert_eq!(g.get("skeg_memory_budget_state{state=\"known\"}"), Some(&1), "{extra:?} {env:?}: no ceiling: {g:?}");
    assert_eq!(g.get("skeg_memory_reserve_bytes"), Some(&reserve), "{extra:?} {env:?}: {g:?}");
    let headroom = g.get("skeg_memory_headroom_bytes").copied().unwrap_or(u64::MAX);
    assert!(headroom <= limit - reserve, "{extra:?} {env:?}: headroom {headroom} over {limit} - {reserve}: {g:?}");
}

#[test]
fn an_unparseable_limit_refuses_the_start() {
    refused(&[("SKEG_MEMORY_LIMIT_BYTES", "12x")], "SKEG_MEMORY_LIMIT_BYTES");
}

#[test]
fn a_limit_of_zero_refuses_the_start() {
    refused(&[("SKEG_MEMORY_LIMIT_BYTES", "0")], "SKEG_MEMORY_LIMIT_BYTES");
}

#[test]
fn the_canonical_name_is_applied() {
    applied(&[], &[("SKEG_MEMORY__LIMIT_BYTES", &LIMIT.to_string())], LIMIT, DEFAULT_RESERVE);
}

#[test]
fn the_file_s_limit_is_applied() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("skeg.yaml");
    std::fs::write(&file, format!("version: 1\nmemory:\n  limit_bytes: {LIMIT}\n")).unwrap();
    applied(&["--config", file.to_str().unwrap()], &[], LIMIT, DEFAULT_RESERVE);
}

#[test]
fn the_canonical_and_the_legacy_name_disagreeing_refuse_the_start() {
    let twice = (2 * LIMIT).to_string();
    refused(&[("SKEG_MEMORY__LIMIT_BYTES", &LIMIT.to_string()), ("SKEG_MEMORY_LIMIT_BYTES", &twice)], "disagree");
}

#[test]
fn an_unparseable_reserve_refuses_the_start() {
    refused(&[("SKEG_MEMORY_LIMIT_BYTES", &LIMIT.to_string()), ("SKEG_MEMORY_RESERVE_BYTES", "abc")], "SKEG_MEMORY_RESERVE_BYTES");
}

/// Controls: the 0.8 names keep working, and an empty variable is no opinion.
#[test]
fn the_legacy_names_and_an_empty_variable_keep_their_meaning() {
    let limit = LIMIT.to_string();
    applied(&[], &[("SKEG_MEMORY_LIMIT_BYTES", &limit), ("SKEG_MEMORY_RESERVE_BYTES", "1048576")], LIMIT, 1 << 20);
    applied(&[], &[("SKEG_MEMORY_LIMIT_BYTES", &limit), ("SKEG_MEMORY__LIMIT_BYTES", "")], LIMIT, DEFAULT_RESERVE);
}
