// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `skeg config check` and `skeg config show`: the server's own resolution,
//! run offline and read-only: no store opened, no socket, nothing written.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn skeg(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_skeg"));
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            command.env_remove(var);
        }
    }
    command
        .args(args)
        .env("RUST_LOG", "off")
        .stdin(Stdio::null());
    command
}

fn run(mut command: Command) -> (i32, String, String) {
    let Output {
        status,
        stdout,
        stderr,
    } = command.output().unwrap();
    (
        status.code().unwrap_or(-1),
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

fn user_file(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("skeg.yaml");
    std::fs::write(&path, text).unwrap();
    path
}

fn auto(dir: &Path, settings: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("skeg.auto.json");
    std::fs::write(&path, format!(r#"{{"_note":"n","format":"skeg-auto","meta":{{}},"revision":3,"settings":{settings},"version":1}}"#)).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    path
}

/// Every file under `dir` with its bytes: what a read-only command must leave.
fn inventory(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push((p.clone(), std::fs::read(&p).unwrap()));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn config_dispatches_before_the_servers_help() {
    let (code, out, _) = run(skeg(&["config", "--help"]));
    assert_eq!(code, 0);
    assert!(
        out.contains("skeg config check") && out.contains("skeg config show"),
        "{out}"
    );
    let (code, out, _) = run(skeg(&["config", "check", "-h"]));
    assert_eq!(code, 0);
    assert!(
        out.contains("skeg config check") && !out.contains("--protocol <WIRE>"),
        "the server's help: {out}"
    );
    let (code, out, _) = run(skeg(&["-h", "config"]));
    assert_eq!(code, 0);
    assert!(out.contains("--protocol <WIRE>"), "{out}");
    let (code, _, err) = run(skeg(&["config"]));
    assert_eq!(code, 2);
    assert!(err.contains("check") && err.contains("show"), "{err}");
    let (code, _, err) = run(skeg(&["config", "bogus"]));
    assert_eq!(code, 2, "{err}");
}

/// A valid configuration: exit 0, the resolved `data_dir` and its source
/// reported, a data dir that does not exist yet left absent.
#[test]
fn check_accepts_a_valid_configuration_without_making_the_store() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("new-store");
    let config = user_file(
        d.path(),
        &format!(
            "version: 1\nserver:\n  workers: 2\n  data_dir: \"{}\"\n",
            data.display()
        ),
    );
    let (code, out, err) = run(skeg(&[
        "config",
        "check",
        "--config",
        config.to_str().unwrap(),
    ]));
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains(&format!("data_dir {} (file:", data.display())),
        "{out}"
    );
    assert!(!data.exists(), "check made the data dir");
}

/// What the server would refuse, check refuses, exit 2, with the reason.
#[test]
fn check_refuses_what_the_server_would() {
    let d = tempfile::TempDir::new().unwrap();
    let bad = user_file(d.path(), "version: 1\nserver:\n  port: 1\n");
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--config",
        bad.to_str().unwrap(),
    ]));
    assert_eq!(code, 2);
    assert!(err.contains("server.port"), "{err}");
    let data = d.path().join("data");
    let path = auto(&data, r#"{"server.addr":"127.0.0.1:1"}"#);
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--data-dir",
        data.to_str().unwrap(),
    ]));
    assert_eq!(code, 2);
    assert!(
        err.contains("security setting") && err.contains(&path.display().to_string()),
        "{err}"
    );
    let mut c = skeg(&["config", "check", "--data-dir", data.to_str().unwrap()]);
    std::fs::remove_file(&path).unwrap();
    c.env("SKEG_SERVER__WORKERS", "1").env("SKEG_WORKERS", "2");
    let (code, _, err) = run(c);
    assert_eq!(code, 2);
    assert!(err.contains("disagree"), "{err}");
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--protocol",
        "native",
        "--tenant-auth",
        "a.kdb",
    ]));
    assert_eq!(code, 2);
    assert!(err.contains("needs the RESP3 wire"), "{err}");
}

/// --no-config ignores `SKEG_CONFIG`; with it, the named file is checked.
#[test]
fn no_config_leaves_skeg_config_unread() {
    let d = tempfile::TempDir::new().unwrap();
    let bad = user_file(d.path(), "version: 1\nserver:\n  port: 1\n");
    let mut c = skeg(&[
        "config",
        "check",
        "--data-dir",
        d.path().join("x").to_str().unwrap(),
    ]);
    c.env("SKEG_CONFIG", &bad);
    assert_eq!(run(c).0, 2);
    let mut c = skeg(&[
        "config",
        "check",
        "--no-config",
        "--data-dir",
        d.path().join("x").to_str().unwrap(),
    ]);
    c.env("SKEG_CONFIG", &bad);
    let (code, _, err) = run(c);
    assert_eq!(code, 0, "{err}");
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--no-config",
        "--config",
        bad.to_str().unwrap(),
    ]));
    assert_eq!(code, 2, "{err}");
}

/// Offline: a requested address another process holds is still valid.
#[test]
fn check_opens_no_socket() {
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = held.local_addr().unwrap().to_string();
    let d = tempfile::TempDir::new().unwrap();
    let (code, _, err) = run(skeg(&[
        "config",
        "check",
        "--addr",
        &addr,
        "--data-dir",
        d.path().join("x").to_str().unwrap(),
    ]));
    assert_eq!(code, 0, "{err}");
}

/// show: each applied setting, its value, where it came from and what it
/// shadows: flag over env over auto over file over default.
#[test]
fn show_reports_values_and_their_sources() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    let auto_path = auto(&data, r#"{"storage.tier_mmap":true,"server.workers":3}"#);
    let config = user_file(
        d.path(),
        &format!(
            "version: 1\nserver:\n  workers: 2\n  data_dir: \"{}\"\nstorage:\n  tier_mmap: false\n",
            data.display()
        ),
    );
    let mut c = skeg(&[
        "config",
        "show",
        "--format",
        "json",
        "--config",
        config.to_str().unwrap(),
        "--metrics-port",
        "0",
    ]);
    c.env("SKEG_SPEED", "1");
    let (code, out, err) = run(c);
    assert_eq!(code, 0, "{err}");
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    let at = |k: &str| shown["settings"][k].clone();
    let auto_src = format!("auto:{}#rev3", auto_path.display());
    let file_src = format!("file:{}", config.display());
    assert_eq!(at("server.workers")["value"], 3);
    assert_eq!(at("server.workers")["source"], auto_src.as_str());
    assert_eq!(
        at("server.workers")["shadows"][0]["source"],
        file_src.as_str()
    );
    assert_eq!(at("storage.tier_mmap")["value"], true);
    assert_eq!(at("storage.tier_mmap")["source"], auto_src.as_str());
    assert_eq!(at("search.speed")["value"], true);
    assert_eq!(at("search.speed")["source"], "env:SKEG_SPEED");
    assert_eq!(
        at("observability.metrics_port")["value"],
        0,
        "an explicit zero shown as zero"
    );
    assert_eq!(
        at("observability.metrics_port")["source"],
        "flag:--metrics-port"
    );
    assert_eq!(at("server.data_dir")["value"], data.display().to_string());
    assert_eq!(at("server.data_dir")["source"], file_src.as_str());
    assert_eq!(at("server.protocol")["source"], "default");
    assert_eq!(shown["auto_revision"], 3);
    // The explicit zero shadows the build's default, no exporter.
    assert_eq!(
        at("observability.metrics_port")["shadows"],
        serde_json::json!([{ "source": "default", "raw": "null" }])
    );
    assert_eq!(
        at("server.workers")["shadows"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["source"],
        "default"
    );
}

/// Named keys alone; an unknown one is refused.
#[test]
fn show_names_keys_and_refuses_unknown_ones() {
    let d = tempfile::TempDir::new().unwrap();
    let dd = d.path().join("x");
    let (code, out, err) = run(skeg(&[
        "config",
        "show",
        "--data-dir",
        dd.to_str().unwrap(),
        "server.workers",
    ]));
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains("server.workers") && !out.contains("server.protocol"),
        "{out}"
    );
    let (code, _, err) = run(skeg(&[
        "config",
        "show",
        "--data-dir",
        dd.to_str().unwrap(),
        "server.port",
    ]));
    assert_eq!(code, 2);
    assert!(err.contains("server.port"), "{err}");
}

/// Designed options this build does not implement are refused, not ignored.
#[test]
fn options_this_build_does_not_support_are_refused() {
    for args in [
        &["config", "check", "--strict"][..],
        &["config", "check", "--require-portable"],
        &["config", "show", "--format", "yaml"],
        &["config", "show", "--format", "toml"],
    ] {
        let (code, _, err) = run(skeg(args));
        assert_eq!(code, 2, "{args:?}");
        assert!(
            err.contains("not supported by this build"),
            "{args:?}: {err}"
        );
    }
}

/// Neither command writes: an existing data dir with its auto file is left
/// byte-identical, and no lock or store file appears.
#[test]
fn check_and_show_leave_the_data_dir_as_they_found_it() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    auto(&data, r#"{"server.workers":1}"#);
    let before = inventory(&data);
    for sub in ["check", "show"] {
        let (code, _, err) = run(skeg(&["config", sub, "--data-dir", data.to_str().unwrap()]));
        assert_eq!(code, 0, "{sub}: {err}");
    }
    assert_eq!(inventory(&data), before, "the data dir changed");
}

/// An empty boolean variable has no opinion, in show as in the server: the
/// file's value and its source stand.
#[test]
fn show_does_not_count_an_empty_boolean_variable() {
    let d = tempfile::TempDir::new().unwrap();
    let config = user_file(d.path(), "version: 1\nstorage:\n  tier_mmap: true\n");
    let mut c = skeg(&[
        "config",
        "show",
        "--format",
        "json",
        "--config",
        config.to_str().unwrap(),
        "--data-dir",
        d.path().join("x").to_str().unwrap(),
        "storage.tier_mmap",
    ]);
    c.env("SKEG_TIER_MMAP", "");
    let (code, out, err) = run(c);
    assert_eq!(code, 0, "{err}");
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(shown["settings"]["storage.tier_mmap"]["value"], true);
    assert_eq!(
        shown["settings"]["storage.tier_mmap"]["source"],
        format!("file:{}", config.display()).as_str()
    );
}
