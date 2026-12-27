// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The search, maintenance, process and tracing settings read at start:
//! each layer through `skeg config show`, the refusals, the defaults, an
//! endpoint's credentials never shown, and each value read back from the
//! component it was installed into.

use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Output, Stdio};
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_skeg");

fn skeg(args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut c = Command::new(BIN);
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            c.env_remove(var);
        }
    }
    c.args(args).stdin(Stdio::null());
    for (k, v) in env {
        c.env(k, v);
    }
    c
}

fn show(args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    let dir = tempfile::TempDir::new().unwrap();
    let data = dir.path().join("data");
    let mut c = skeg(
        &[
            &[
                "config",
                "show",
                "--format",
                "json",
                "--sources",
                "--data-dir",
                data.to_str().unwrap(),
            ],
            args,
        ]
        .concat(),
        env,
    );
    let Output {
        status,
        stdout,
        stderr,
    } = c.env("RUST_LOG", "off").output().unwrap();
    (
        status.code().unwrap_or(-1),
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

/// The value and the source `config show` gives for `key`.
fn resolved(key: &str, args: &[&str], env: &[(&str, &str)]) -> (serde_json::Value, String) {
    let (code, out, err) = show(args, env);
    assert_eq!(
        code, 0,
        "{key} was not resolved for {args:?} {env:?}: {out} {err}"
    );
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    let at = &shown["settings"][key];
    (
        at["value"].clone(),
        at["source"]
            .as_str()
            .unwrap_or_else(|| panic!("{key} not shown: {out}"))
            .to_owned(),
    )
}

fn refused(args: &[&str], env: &[(&str, &str)], why: &str) {
    let (code, out, err) = show(args, env);
    assert_ne!(code, 0, "{args:?} {env:?} was accepted: {out}");
    assert!(
        out.contains(why) || err.contains(why),
        "{args:?} {env:?} does not name {why}: {out} {err}"
    );
}

fn file(body: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("skeg.yaml");
    std::fs::write(&path, format!("version: 1\n{body}")).unwrap();
    let path = path.to_str().unwrap().to_owned();
    (dir, path)
}

#[test]
fn the_defaults_are_the_ones_in_force_before() {
    for (key, value) in [
        ("search.deadline_ms", serde_json::json!(30000)),
        ("search.speed_window", serde_json::json!(5)),
        ("maintenance.idle_interval_ms", serde_json::json!(10000)),
        ("maintenance.fold_concurrency", serde_json::json!(2)),
        ("maintenance.consolidate_threads", serde_json::json!("auto")),
        ("maintenance.max_threads", serde_json::json!("auto")),
        ("maintenance.vacuum_garbage", serde_json::json!(0.25)),
        ("server.max_fds", serde_json::json!(65536)),
        ("server.shutdown_timeout_ms", serde_json::json!(30000)),
        ("observability.trace_otlp_endpoint", serde_json::Value::Null),
        ("observability.trace_sample_rate", serde_json::json!(1.0)),
        ("observability.trace_resource_attrs", serde_json::json!({})),
    ] {
        assert_eq!(
            resolved(key, &[], &[]),
            (value, "default".to_owned()),
            "{key}"
        );
    }
}

#[test]
fn the_environment_over_the_file_over_the_default() {
    let (_dir, path) = file(
        "search:\n  deadline_ms: 1500\nmaintenance:\n  consolidate_threads: 6\n  vacuum_garbage: 0.5\nserver:\n  max_fds: 4096\n",
    );
    let config = ["--config", path.as_str()];
    assert_eq!(resolved("search.deadline_ms", &config, &[]).0, 1500);
    assert_eq!(
        resolved("maintenance.consolidate_threads", &config, &[]).0,
        6
    );
    assert_eq!(resolved("maintenance.vacuum_garbage", &config, &[]).0, 0.5);
    assert_eq!(resolved("server.max_fds", &config, &[]).0, 4096);
    for (key, canonical, legacy, value) in [
        (
            "search.deadline_ms",
            "SKEG_SEARCH__DEADLINE_MS",
            "SKEG_VSEARCH_DEADLINE_MS",
            "2500",
        ),
        (
            "maintenance.consolidate_threads",
            "SKEG_MAINTENANCE__CONSOLIDATE_THREADS",
            "SKEG_CONSOLIDATE_THREADS",
            "3",
        ),
        (
            "maintenance.vacuum_garbage",
            "SKEG_MAINTENANCE__VACUUM_GARBAGE",
            "SKEG_VACUUM_GARBAGE",
            "0.75",
        ),
        (
            "server.max_fds",
            "SKEG_SERVER__MAX_FDS",
            "SKEG_MAX_FDS",
            "8192",
        ),
    ] {
        let want: serde_json::Value = serde_json::from_str(value).unwrap();
        assert_eq!(
            resolved(key, &config, &[(canonical, value)]),
            (want.clone(), format!("env:{canonical}")),
            "{key}"
        );
        assert_eq!(
            resolved(key, &config, &[(legacy, value)]),
            (want.clone(), format!("env:{legacy}")),
            "{key}: the 0.8 name"
        );
        assert_eq!(
            resolved(key, &config, &[(canonical, value), (legacy, value)]).0,
            want,
            "{key}: two names that agree"
        );
    }
    refused(
        &[],
        &[
            ("SKEG_SEARCH__DEADLINE_MS", "100"),
            ("SKEG_VSEARCH_DEADLINE_MS", "200"),
        ],
        "disagree",
    );
}

#[test]
fn every_new_setting_comes_from_the_file() {
    let (_dir, path) = file(
        "search:\n  deadline_ms: 11\n  speed_window: 12\nmaintenance:\n  idle_interval_ms: 13\n  fold_concurrency: 14\n  consolidate_threads: auto\n  max_threads: 17\n  vacuum_garbage: 0\n\
         server:\n  max_fds: 15\n  shutdown_timeout_ms: 16\nobservability:\n  trace_otlp_endpoint: \"http://collector:4317\"\n  trace_sample_rate: 0.5\n  trace_resource_attrs:\n    region: eu\n",
    );
    for (key, value) in [
        ("search.deadline_ms", serde_json::json!(11)),
        ("search.speed_window", serde_json::json!(12)),
        ("maintenance.idle_interval_ms", serde_json::json!(13)),
        ("maintenance.fold_concurrency", serde_json::json!(14)),
        ("maintenance.consolidate_threads", serde_json::json!("auto")),
        ("maintenance.max_threads", serde_json::json!(17)),
        ("maintenance.vacuum_garbage", serde_json::json!(0.0)),
        ("server.max_fds", serde_json::json!(15)),
        ("server.shutdown_timeout_ms", serde_json::json!(16)),
        (
            "observability.trace_otlp_endpoint",
            serde_json::json!("http://collector:4317"),
        ),
        ("observability.trace_sample_rate", serde_json::json!(0.5)),
        (
            "observability.trace_resource_attrs",
            serde_json::json!({"region": "eu"}),
        ),
    ] {
        let (got, source) = resolved(key, &["--config", &path], &[]);
        assert_eq!(got, value, "{key}");
        assert!(source.starts_with("file:"), "{key}: {source}");
    }
}

#[test]
fn what_does_not_parse_or_falls_out_of_range_refuses_the_start() {
    for (var, value) in [
        ("SKEG_VSEARCH_DEADLINE_MS", "0"),
        ("SKEG_SEARCH__DEADLINE_MS", "soon"),
        ("SKEG_SPEED_WINDOW", "0"),
        ("SKEG_IDLE_MAINT_MS", "0"),
        ("SKEG_FOLD_CONCURRENCY", "0"),
        ("SKEG_FOLD_CONCURRENCY", "4294967296"),
        ("SKEG_CONSOLIDATE_THREADS", "half"),
        ("SKEG_CONSOLIDATE_THREADS", "-1"),
        ("SKEG_MAINTENANCE__MAX_THREADS", "0"),
        ("SKEG_MAINTENANCE__MAX_THREADS", "half"),
        ("SKEG_VACUUM_GARBAGE", "1.5"),
        ("SKEG_VACUUM_GARBAGE", "-0.1"),
        ("SKEG_VACUUM_GARBAGE", "NaN"),
        ("SKEG_MAX_FDS", "0"),
        ("SKEG_SHUTDOWN_TIMEOUT_MS", "0"),
        ("SKEG_TRACE_SAMPLE_RATE", "2"),
    ] {
        refused(&[], &[(var, value)], var);
    }
    let (_dir, path) = file("maintenance:\n  vacuum_garbage: 1.5\n");
    refused(&["--config", &path], &[], "maintenance.vacuum_garbage");
}

#[test]
fn max_threads_from_the_environment_wins_over_the_file() {
    let (_dir, path) = file("maintenance:\n  max_threads: 6\n");
    let config = ["--config", path.as_str()];
    let key = "maintenance.max_threads";
    assert_eq!(resolved(key, &config, &[]).0, 6);
    for (set, want) in [
        ("3", serde_json::json!(3)),
        ("auto", serde_json::json!("auto")),
    ] {
        assert_eq!(
            resolved(key, &config, &[("SKEG_MAINTENANCE__MAX_THREADS", set)]),
            (want, "env:SKEG_MAINTENANCE__MAX_THREADS".to_owned())
        );
    }
}

#[test]
fn consolidate_threads_is_auto_or_a_count_where_zero_is_no_cap() {
    assert_eq!(
        resolved(
            "maintenance.consolidate_threads",
            &[],
            &[("SKEG_CONSOLIDATE_THREADS", "auto")]
        )
        .0,
        "auto"
    );
    assert_eq!(
        resolved(
            "maintenance.consolidate_threads",
            &[],
            &[("SKEG_CONSOLIDATE_THREADS", "0")]
        )
        .0,
        0
    );
    assert_eq!(
        resolved(
            "maintenance.consolidate_threads",
            &[],
            &[("SKEG_CONSOLIDATE_THREADS", "3")]
        )
        .0,
        3
    );
    assert_eq!(
        resolved(
            "maintenance.vacuum_garbage",
            &[],
            &[("SKEG_VACUUM_GARBAGE", "0")]
        )
        .0,
        0.0
    );
}

#[test]
fn an_endpoint_s_credentials_are_never_shown() {
    let secret = "https://user:secret@collector:4317/v1?token=secret";
    for format in ["json", "text"] {
        let dir = tempfile::TempDir::new().unwrap();
        let data = dir.path().join("data");
        let out = skeg(
            &[
                "config",
                "show",
                "--format",
                format,
                "--sources",
                "--data-dir",
                data.to_str().unwrap(),
            ],
            &[("SKEG_TRACE_OTLP_ENDPOINT", secret)],
        )
        .output()
        .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "{text}");
        assert!(
            text.contains("collector:4317"),
            "the endpoint is not shown: {text}"
        );
        assert!(!text.contains("secret"), "{format}: {text}");
    }
}

struct Running {
    child: Child,
    log: std::sync::Arc<std::sync::Mutex<String>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A server whose log has announced its listener.
fn start(dir: &std::path::Path, extra: &[&str], env: &[(&str, &str)]) -> Running {
    let data = dir.to_str().unwrap();
    let mut c = skeg(
        &[
            &[
                "--protocol",
                "resp3",
                "--addr",
                "127.0.0.1:0",
                "--data-dir",
                data,
            ],
            extra,
        ]
        .concat(),
        env,
    );
    let mut child = c
        .env("RUST_LOG", "info")
        .env("SKEG_SHARDS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let log = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let (tx, rx) = std::sync::mpsc::channel();
    for pipe in [
        Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ] {
        let (log, tx) = (log.clone(), tx.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                log.lock().unwrap().push_str(&format!("{line}\n"));
                if line.contains("listening on 127.0.0.1:") {
                    let _ = tx.send(());
                }
            }
        });
    }
    if rx.recv_timeout(Duration::from_secs(30)).is_err() {
        let _ = child.kill();
        panic!(
            "{extra:?} {env:?}: no listen announcement\n{}",
            log.lock().unwrap()
        );
    }
    Running { child, log }
}

/// The log without its terminal colour sequences.
fn plain(log: &str) -> String {
    let mut out = String::with_capacity(log.len());
    let mut chars = log.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[test]
fn each_value_is_read_back_from_the_component_it_was_installed_into() {
    let (_cfg, path) = file(
        "search:\n  deadline_ms: 1234\n  speed_window: 7\nmaintenance:\n  idle_interval_ms: 4321\n  fold_concurrency: 3\n  consolidate_threads: 2\n  max_threads: 5\n  vacuum_garbage: 0.5\n\
         server:\n  max_fds: 4096\n  shutdown_timeout_ms: 2500\n",
    );
    let dir = tempfile::TempDir::new().unwrap();
    let server = start(
        dir.path(),
        &["--config", &path],
        &[("SKEG_IDLE_MAINT_MS", "4444")],
    );
    let log = plain(&server.log.lock().unwrap());
    let want = "process settings: search.deadline_ms=1234 search.speed_window=7 maintenance.idle_interval_ms=4444 \
                maintenance.fold_concurrency=3 maintenance.consolidate_threads=2 maintenance.max_threads=5 maintenance.vacuum_garbage=0.5 server.max_fds=4096 \
                server.shutdown_timeout_ms=2500";
    assert!(log.contains(want), "{log}");
    drop(server);

    let dir = tempfile::TempDir::new().unwrap();
    let server = start(dir.path(), &[], &[]);
    let log = plain(&server.log.lock().unwrap());
    let want = "process settings: search.deadline_ms=30000 search.speed_window=5 maintenance.idle_interval_ms=10000 \
                maintenance.fold_concurrency=2 maintenance.consolidate_threads=auto maintenance.max_threads=auto maintenance.vacuum_garbage=0.25 server.max_fds=65536 \
                server.shutdown_timeout_ms=30000";
    assert!(log.contains(want), "{log}");
}

#[cfg(feature = "tracing-otlp")]
#[test]
fn the_exporter_takes_the_resolved_endpoint_and_logs_it_without_credentials() {
    let (_cfg, path) = file("observability:\n  trace_sample_rate: 0.25\n");
    let dir = tempfile::TempDir::new().unwrap();
    let server = start(
        dir.path(),
        &["--config", &path],
        &[(
            "SKEG_OBSERVABILITY__TRACE_OTLP_ENDPOINT",
            "http://user:secret@127.0.0.1:9",
        )],
    );
    let log = plain(&server.log.lock().unwrap());
    let line = log
        .lines()
        .find(|l| l.contains("OTLP/gRPC tracing exporter installed"))
        .unwrap_or_else(|| panic!("{log}"));
    assert!(
        line.contains("http://***@127.0.0.1:9") && line.contains("sample_rate=0.25"),
        "{line}"
    );
    assert!(!log.contains("secret"), "{log}");
}
