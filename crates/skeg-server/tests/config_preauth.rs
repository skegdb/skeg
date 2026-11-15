// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The pre-auth and password-queue settings through the one resolver the
//! server, `skeg config check` and `skeg config show` share: defaults derived
//! only when a key is absent, explicit values that disagree refused, the
//! layers' precedence kept, never from the auto file, and the server applying
//! what show reports.

use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/child.rs"]
mod child;

const BIN: &str = env!("CARGO_BIN_EXE_skeg");

/// The seven keys, as show names them.
const KEYS: [&str; 7] = [
    "server.max_connections",
    "auth.pre_auth_deadline_ms",
    "auth.password_waiters",
    "auth.password_waiters_per_source",
    "auth.password_wait_ms",
    "listener.pre_auth_connections",
    "listener.pre_auth_connections_per_source",
];

fn skeg(args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut command = Command::new(BIN);
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            command.env_remove(var);
        }
    }
    command
        .args(args)
        .env("RUST_LOG", "off")
        .stdin(Stdio::null());
    for (k, v) in env {
        command.env(k, v);
    }
    command
}

/// A process expected to exit, run in a group of its own with one deadline
/// for the run and its output: past it the test fails, and the group is
/// killed and confirmed gone, so a server that starts when it should refuse,
/// or something it left holding a pipe, fails the test instead of hanging it.
fn run(command: Command) -> (i32, String, String) {
    run_for(command, std::time::Duration::from_secs(20))
}

fn run_for(command: Command, limit: std::time::Duration) -> (i32, String, String) {
    let (code, out, err, _) = child::run_within(command, limit);
    (code, out, err)
}

/// The first stdout line of `command` that contains `needle`, within one
/// deadline. The process runs in a group of its own; however this ends, the
/// group is killed, the child reaped and the group confirmed gone.
fn line_with(mut command: Command, needle: &str, limit: std::time::Duration) -> String {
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
    child::in_own_group(&mut command);
    let mut running = Ends(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let stdout = running.0.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                return;
            }
        }
    });
    let deadline = std::time::Instant::now() + limit;
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(std::time::Instant::now())) {
            Ok(Ok(line)) if line.contains(needle) => return line,
            Ok(Ok(_)) => {}
            _ => panic!("no line with {needle:?} within {limit:?}"),
        }
    }
}

/// show --format json for these flags and environment: each key's value and source.
fn show(dir: &Path, flags: &[&str], env: &[(&str, &str)]) -> serde_json::Value {
    let data = dir.join("data");
    let args = [
        &[
            "config",
            "show",
            "--no-config",
            "--format",
            "json",
            "--data-dir",
            data.to_str().unwrap(),
        ],
        flags,
    ]
    .concat();
    let (code, out, err) = run(skeg(&args, env));
    assert_eq!(code, 0, "show {flags:?} {env:?}: {err}");
    serde_json::from_str::<serde_json::Value>(&out).unwrap()["settings"].clone()
}

/// check's exit and its message.
fn check(dir: &Path, flags: &[&str], env: &[(&str, &str)]) -> (i32, String) {
    let data = dir.join("data");
    let args = [
        &[
            "config",
            "check",
            "--no-config",
            "--data-dir",
            data.to_str().unwrap(),
        ],
        flags,
    ]
    .concat();
    let (code, _, err) = run(skeg(&args, env));
    (code, err)
}

fn value(shown: &serde_json::Value, key: &str) -> u64 {
    shown[key]["value"]
        .as_u64()
        .unwrap_or_else(|| panic!("{key}: {:?}", shown[key]))
}

/// Absent everywhere: the contract's defaults, derived from the values they
/// depend on, and shown as derived.
#[test]
fn absent_keys_take_the_contract_s_defaults() {
    let d = tempfile::tempdir().unwrap();
    let s = show(d.path(), &[], &[]);
    for (key, want) in [
        ("server.max_connections", 1024),
        ("auth.pre_auth_deadline_ms", 10000),
        ("auth.password_waiters", 64),
        ("auth.password_waiters_per_source", 4),
        ("auth.password_wait_ms", 2000),
        ("listener.pre_auth_connections", 512),
        ("listener.pre_auth_connections_per_source", 16),
    ] {
        assert_eq!(value(&s, key), want, "{key}");
    }
    assert_eq!(s["listener.pre_auth_connections"]["source"], "derived");
    // Derived from what was given, not from the build's constants.
    let s = show(
        d.path(),
        &[
            "--max-connections",
            "10",
            "--password-waiters",
            "2",
            "--pre-auth-deadline-ms",
            "500",
        ],
        &[],
    );
    assert_eq!(value(&s, "listener.pre_auth_connections"), 5);
    assert_eq!(value(&s, "listener.pre_auth_connections_per_source"), 5);
    assert_eq!(value(&s, "auth.password_waiters_per_source"), 2);
    assert_eq!(value(&s, "auth.password_wait_ms"), 500);
    let s = show(d.path(), &["--max-connections", "1"], &[]);
    assert_eq!(
        value(&s, "listener.pre_auth_connections"),
        1,
        "max(1, 1 / 2)"
    );
}

/// Explicit values are kept as given, and their source is the layer.
#[test]
fn explicit_values_are_kept_with_their_source() {
    let d = tempfile::tempdir().unwrap();
    let s = show(
        d.path(),
        &["--pre-auth-connections", "7"],
        &[("SKEG_AUTH__PASSWORD_WAITERS", "9")],
    );
    assert_eq!(value(&s, "listener.pre_auth_connections"), 7);
    assert_eq!(
        s["listener.pre_auth_connections"]["source"],
        "flag:--pre-auth-connections"
    );
    assert_eq!(value(&s, "auth.password_waiters"), 9);
    assert_eq!(
        s["auth.password_waiters"]["source"],
        "env:SKEG_AUTH__PASSWORD_WAITERS"
    );
    assert_eq!(value(&s, "auth.password_wait_ms"), 2000);
    let s = show(d.path(), &["--password-wait-ms", "0"], &[]);
    assert_eq!(
        value(&s, "auth.password_wait_ms"),
        0,
        "zero wait is a setting, not a refusal"
    );
}

/// Explicit values that disagree, or are out of range, are refused by check
/// with the setting named, also when the other side is a derived value.
#[test]
fn explicit_values_that_disagree_are_refused() {
    let d = tempfile::tempdir().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (
            &["--pre-auth-connections", "0"],
            "listener.pre_auth_connections",
        ),
        (
            &["--pre-auth-connections-per-source", "0"],
            "listener.pre_auth_connections_per_source",
        ),
        (&["--password-waiters", "0"], "auth.password_waiters"),
        (&["--password-waiters", "4097"], "auth.password_waiters"),
        (
            &["--password-waiters-per-source", "0"],
            "auth.password_waiters_per_source",
        ),
        (
            &["--pre-auth-deadline-ms", "0"],
            "auth.pre_auth_deadline_ms",
        ),
        (
            &["--pre-auth-deadline-ms", "99"],
            "auth.pre_auth_deadline_ms",
        ),
        (
            &["--pre-auth-deadline-ms", "600001"],
            "auth.pre_auth_deadline_ms",
        ),
        (&["--max-connections", "0"], "server.max_connections"),
        // Against an explicit value.
        (
            &["--max-connections", "8", "--pre-auth-connections", "9"],
            "listener.pre_auth_connections",
        ),
        (
            &[
                "--pre-auth-connections",
                "4",
                "--pre-auth-connections-per-source",
                "5",
            ],
            "listener.pre_auth_connections_per_source",
        ),
        (
            &[
                "--password-waiters",
                "8",
                "--password-waiters-per-source",
                "9",
            ],
            "auth.password_waiters_per_source",
        ),
        (
            &[
                "--pre-auth-deadline-ms",
                "1000",
                "--password-wait-ms",
                "1001",
            ],
            "auth.password_wait_ms",
        ),
        // Against a derived value: 1024 / 2 = 512, deadline 10000, waiters 64.
        (
            &["--pre-auth-connections-per-source", "513"],
            "listener.pre_auth_connections_per_source",
        ),
        (&["--password-wait-ms", "10001"], "auth.password_wait_ms"),
        (
            &["--password-waiters-per-source", "65"],
            "auth.password_waiters_per_source",
        ),
        (
            &["--max-connections", "10", "--pre-auth-connections", "11"],
            "listener.pre_auth_connections",
        ),
    ];
    for (flags, key) in cases {
        let (code, err) = check(d.path(), flags, &[]);
        assert_eq!(code, 2, "{flags:?} was accepted");
        assert!(
            err.contains(key),
            "{flags:?}: the refusal names no {key}: {err}"
        );
    }
    for flags in [
        &["--pre-auth-connections", "1024"][..],
        &["--password-wait-ms", "10000"],
        &["--pre-auth-deadline-ms", "100"],
        &["--password-waiters", "4096"],
    ] {
        let (code, err) = check(d.path(), flags, &[]);
        assert_eq!(code, 0, "{flags:?} at its bound: {err}");
    }
}

/// The environment, canonical names: invalid is refused where it decides,
/// and only diagnostic below a flag that decides. The legacy
/// `SKEG_MAX_CONNECTIONS` is read by the resolver too, and no longer ignored
/// when invalid.
#[test]
fn the_environment_follows_the_layers() {
    let d = tempfile::tempdir().unwrap();
    for (var, key) in [
        (
            "SKEG_AUTH__PRE_AUTH_DEADLINE_MS",
            "auth.pre_auth_deadline_ms",
        ),
        ("SKEG_AUTH__PASSWORD_WAITERS", "auth.password_waiters"),
        (
            "SKEG_AUTH__PASSWORD_WAITERS_PER_SOURCE",
            "auth.password_waiters_per_source",
        ),
        ("SKEG_AUTH__PASSWORD_WAIT_MS", "auth.password_wait_ms"),
        (
            "SKEG_LISTENER__PRE_AUTH_CONNECTIONS",
            "listener.pre_auth_connections",
        ),
        (
            "SKEG_LISTENER__PRE_AUTH_CONNECTIONS_PER_SOURCE",
            "listener.pre_auth_connections_per_source",
        ),
        ("SKEG_SERVER__MAX_CONNECTIONS", "server.max_connections"),
        ("SKEG_MAX_CONNECTIONS", "server.max_connections"),
    ] {
        let (code, err) = check(d.path(), &[], &[(var, "many")]);
        assert_eq!(code, 2, "{var}=many was accepted");
        assert!(err.contains(var) || err.contains(key), "{var}: {err}");
    }
    let s = show(
        d.path(),
        &["--password-waiters", "8"],
        &[("SKEG_AUTH__PASSWORD_WAITERS", "many")],
    );
    assert_eq!(
        value(&s, "auth.password_waiters"),
        8,
        "a flag decides over a bad environment value"
    );
    let s = show(d.path(), &[], &[("SKEG_MAX_CONNECTIONS", "40")]);
    assert_eq!(value(&s, "server.max_connections"), 40);
    assert_eq!(value(&s, "listener.pre_auth_connections"), 20);
}

/// None of the seven comes from the auto file: an auto file holding one is
/// refused, naming it.
#[test]
fn the_auto_file_holds_none_of_them() {
    for key in KEYS {
        let d = tempfile::tempdir().unwrap();
        let data = d.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        let path = data.join("skeg.auto.json");
        std::fs::write(&path, format!(r#"{{"_note":"n","format":"skeg-auto","meta":{{}},"revision":1,"settings":{{"{key}":4}},"version":1}}"#)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let (code, err) = check(d.path(), &[], &[]);
        assert_eq!(code, 2, "{key} taken from the auto file");
        assert!(err.contains(key), "{key}: {err}");
    }
}

/// A user file may give them, and check and show read it as the server does.
#[test]
fn a_user_file_gives_them() {
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("skeg.yaml");
    std::fs::write(
        &file,
        "version: 1\nauth:\n  password_waiters: 12\nlistener:\n  pre_auth_connections: 30\n",
    )
    .unwrap();
    let data = d.path().join("data");
    let (code, out, err) = run(skeg(
        &[
            "config",
            "show",
            "--format",
            "json",
            "--config",
            file.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
        ],
        &[],
    ));
    assert_eq!(code, 0, "{err}");
    let s: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(&out).unwrap()["settings"].clone();
    assert_eq!(value(&s, "auth.password_waiters"), 12);
    assert_eq!(value(&s, "auth.password_waiters_per_source"), 4);
    assert_eq!(value(&s, "listener.pre_auth_connections"), 30);
    assert_eq!(value(&s, "listener.pre_auth_connections_per_source"), 16);
}

/// The server refuses what check refuses, with the same message, and
/// applies what show reports: its listening line carries the values.
#[test]
fn the_server_applies_what_show_reports_and_refuses_what_check_refuses() {
    let d = tempfile::tempdir().unwrap();
    let data = d.path().join("data");
    let bad = [
        "--pre-auth-connections",
        "4",
        "--pre-auth-connections-per-source",
        "5",
    ];
    let (_, check_err) = check(d.path(), &bad, &[]);
    let mut server = skeg(
        &[
            &[
                "--addr",
                "127.0.0.1:0",
                "--data-dir",
                data.to_str().unwrap(),
            ],
            &bad[..],
        ]
        .concat(),
        &[],
    );
    let (code, out, err) = run({
        server.env("RUST_LOG", "info");
        server
    });
    assert_ne!(code, 0, "the server started with what check refuses");
    // The refusal's own line: stderr may carry the allocator's notice first.
    let first = check_err
        .lines()
        .find(|l| l.contains("listener.pre_auth_connections_per_source"))
        .unwrap_or("")
        .to_owned();
    assert!(
        !first.is_empty() && (out.contains(&first) || err.contains(&first)),
        "server and check differ: check {check_err:?}, server {err:?}"
    );

    let flags = [
        "--max-connections",
        "40",
        "--password-waiters",
        "6",
        "--pre-auth-deadline-ms",
        "1500",
    ];
    let s = show(d.path(), &flags, &[]);
    let mut server = skeg(
        &[
            &[
                "--addr",
                "127.0.0.1:0",
                "--data-dir",
                data.to_str().unwrap(),
            ],
            &flags[..],
        ]
        .concat(),
        &[],
    );
    server.env("RUST_LOG", "info");
    let line = line_with(
        server,
        "server listening",
        std::time::Duration::from_secs(20),
    );
    // The log's colours sit between a field and its `=`.
    let line = {
        let mut plain = String::new();
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            if c == '\u{1b}' {
                chars.by_ref().find(|c| *c == 'm');
            } else {
                plain.push(c);
            }
        }
        plain
    };
    for (field, key) in [
        ("max_connections", "server.max_connections"),
        ("pre_auth_deadline_ms", "auth.pre_auth_deadline_ms"),
        ("password_waiters", "auth.password_waiters"),
        (
            "password_waiters_per_source",
            "auth.password_waiters_per_source",
        ),
        ("password_wait_ms", "auth.password_wait_ms"),
        ("pre_auth_connections", "listener.pre_auth_connections"),
        (
            "pre_auth_connections_per_source",
            "listener.pre_auth_connections_per_source",
        ),
    ] {
        let want = format!("{field}={}", value(&s, key));
        assert!(
            line.contains(&want),
            "the server's {field} is not show's {key}: {line}"
        );
    }
}

/// `run` ends what does not end by itself within its limit and leaves
/// nothing alive: a child that never exits and never writes, and one that
/// exits at once leaving a descendant that holds its stdout.
#[test]
fn run_bounds_a_mute_child_and_a_descendant_holding_its_pipe() {
    let limit = std::time::Duration::from_secs(1);
    let mut wrong = Vec::new();
    for (what, script) in [
        ("mute", "sleep 64.{pid}"),
        ("held pipe", "sleep 63.{pid} & exit 0"),
    ] {
        let script = script.replace("{pid}", &std::process::id().to_string());
        let mut command = Command::new("sh");
        command.args(["-c", &script]);
        let started = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_for(command, limit)));
        if let Ok(r) = r {
            wrong.push(format!("{what}: run returned {r:?} instead of failing"));
        }
        if started.elapsed() >= limit + child::DRAIN {
            wrong.push(format!("{what}: ended after {:?}", started.elapsed()));
        }
        let sleeping = format!("sleep {}", script.split_whitespace().nth(1).unwrap());
        if Command::new("pgrep")
            .args(["-f", &sleeping])
            .output()
            .unwrap()
            .status
            .success()
        {
            wrong.push(format!("{what}: {sleeping} still alive"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `line_with` fails within its limit on a process that never writes the
/// line, and leaves nothing of it alive.
#[test]
fn line_with_bounds_a_mute_server() {
    let limit = std::time::Duration::from_secs(1);
    let script = format!("sleep 65.{}", std::process::id());
    let mut command = Command::new("sh");
    command.args(["-c", &script]);
    let started = std::time::Instant::now();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        line_with(command, "server listening", limit)
    }));
    let mut wrong = Vec::new();
    if let Ok(line) = r {
        wrong.push(format!("returned {line:?} instead of failing"));
    }
    if started.elapsed() >= limit + child::DRAIN {
        wrong.push(format!("ended after {:?}", started.elapsed()));
    }
    if Command::new("pgrep")
        .args(["-f", &script])
        .output()
        .unwrap()
        .status
        .success()
    {
        wrong.push(format!("{script} still alive"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
