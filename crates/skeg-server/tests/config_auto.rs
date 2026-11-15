// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `data_dir` resolved on its own, then the one auto file of that directory:
//! `<data_dir>/skeg.auto.json`, below the environment and the flags, above
//! the user file. An auto file the server may not take is refused, exit 2,
//! before the store is opened.

use std::io::{BufRead, Read};
use std::os::unix::fs::PermissionsExt;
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
        .env("RUST_LOG", "info")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

/// An auto file as the server writes it: canonical shape, mode 0600.
fn auto(dir: &Path, settings: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("skeg.auto.json");
    let text = format!(
        r#"{{"_note":"managed by skeg; change with SKEG.CONFIG.SET/RESET","format":"skeg-auto","meta":{{}},"revision":3,"settings":{settings},"version":1}}"#
    );
    std::fs::write(&path, text).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    path
}

fn user_file(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("skeg.yaml");
    std::fs::write(&path, text).unwrap();
    path
}

/// The server's log up to the line saying it listens, then it is stopped.
fn started(mut command: Command) -> Vec<String> {
    let mut child = command.arg("--addr").arg("127.0.0.1:0").spawn().unwrap();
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
    let mut err = String::new();
    let _ = child.stderr.take().unwrap().read_to_string(&mut err);
    let _ = child.wait();
    assert!(
        log.iter().any(|l| l.contains("listening on")),
        "never listened: {log:?} {err}"
    );
    log
}

/// Refused with exit 2 within the deadline, and what it said.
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
    assert_eq!(status.code(), Some(2), "{err}");
    err
}

fn tier_mmap(log: &[String]) -> bool {
    log.iter().any(|l| l.contains("--tier-mmap:"))
}

/// Flag over environment over user file over the default, `data_dir` alone;
/// and the auto file read is only the resolved directory's.
#[test]
fn data_dir_is_resolved_alone_and_only_its_auto_file_is_read() {
    let d = tempfile::TempDir::new().unwrap();
    let (a, b, c) = (d.path().join("a"), d.path().join("b"), d.path().join("c"));
    // a's and c's auto files would refuse the start; b's turns tier_mmap on.
    auto(&a, r#"{"server.data_dir":"/elsewhere"}"#);
    auto(&b, r#"{"storage.tier_mmap":true}"#);
    auto(&c, r#"{"server.data_dir":"/elsewhere"}"#);
    let config = user_file(
        d.path(),
        &format!("version: 1\nserver:\n  data_dir: \"{}\"\n", a.display()),
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(&b)
        .env("SKEG_SERVER__DATA_DIR", &c);
    let log = started(command);
    assert!(tier_mmap(&log), "b's auto file was not read: {log:?}");
    assert!(
        log.iter()
            .any(|l| l.contains(&format!("data_dir {} (flag)", b.display()))
                && l.contains(&format!("shadows {:?} (env)", c.display().to_string()))),
        "{log:?}"
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .env("SKEG_SERVER__DATA_DIR", &b);
    assert!(
        tier_mmap(&started(command)),
        "the environment's data_dir did not lead to its auto file"
    );
    let mut command = skeg();
    command.arg("--config").arg(&config);
    let err = refused(command);
    assert!(
        err.contains("server.data_dir")
            && err.contains(&a.join("skeg.auto.json").display().to_string()),
        "{err}"
    );
}

/// The auto layer is above the user file and below the environment.
#[test]
fn the_auto_file_sits_between_the_user_file_and_the_environment() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    auto(&data, r#"{"storage.tier_mmap":true}"#);
    let config = user_file(d.path(), "version: 1\nstorage:\n  tier_mmap: false\n");
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(&data);
    assert!(
        tier_mmap(&started(command)),
        "the user file's false won over the auto file"
    );
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(&data)
        .env("SKEG_STORAGE__TIER_MMAP", "false");
    assert!(
        !tier_mmap(&started(command)),
        "the auto file won over the environment"
    );
}

/// No data dir yet, or one with no auto file, or only a leftover temporary:
/// an empty auto layer.
#[test]
fn an_absent_auto_file_is_an_empty_layer() {
    let d = tempfile::TempDir::new().unwrap();
    let fresh = d.path().join("fresh");
    let mut command = skeg();
    command.arg("--data-dir").arg(&fresh);
    assert!(!tier_mmap(&started(command)));
    let tmp_only = d.path().join("tmp-only");
    std::fs::create_dir(&tmp_only).unwrap();
    std::fs::write(tmp_only.join("skeg.auto.json.tmp"), b"{ not json").unwrap();
    let mut command = skeg();
    command.arg("--data-dir").arg(&tmp_only);
    started(command);
}

/// A relative `data_dir` is made absolute against the working directory, once,
/// and logged so.
#[test]
fn a_relative_data_dir_is_logged_absolute() {
    let d = tempfile::TempDir::new().unwrap();
    let mut command = skeg();
    command.current_dir(d.path()).arg("--data-dir").arg("rel");
    let log = started(command);
    let abs = d.path().canonicalize().unwrap().join("rel");
    assert!(
        log.iter()
            .any(|l| l.contains(&format!("data_dir {} (flag)", abs.display()))),
        "{log:?}"
    );
}

/// Every auto file the server may not take is refused, exit 2, naming the
/// file, and the store is not opened.
#[test]
fn an_auto_file_the_server_may_not_take_is_refused_before_the_store_opens() {
    let d = tempfile::TempDir::new().unwrap();
    let base =
        r#"{"_note":"n","format":"skeg-auto","meta":{},"revision":1,"settings":{},"version":1}"#;
    let cases: Vec<(&str, String, &str)> = vec![
        ("data_dir", r#"{"_note":"n","format":"skeg-auto","meta":{},"revision":1,"settings":{"server.data_dir":"/x"},"version":1}"#.into(), "server.data_dir is a security setting"),
        ("addr", base.replace(r#""settings":{}"#, r#""settings":{"server.addr":"127.0.0.1:1"}"#), "server.addr is a security setting"),
        ("tenant_auth", base.replace(r#""settings":{}"#, r#""settings":{"auth.tenant_auth":"a.kdb"}"#), "auth.tenant_auth is a security setting"),
        ("unknown key", base.replace(r#""settings":{}"#, r#""settings":{"server.port":1}"#), "server.port"),
        ("unapplied key", base.replace(r#""settings":{}"#, r#""settings":{"memory.limit_bytes":1000000}"#), "memory.limit_bytes"),
        ("unapplied fraction", base.replace(r#""settings":{}"#, r#""settings":{"memory.ingress_fraction":50}"#), "memory.ingress_fraction"),
        ("unapplied budget", base.replace(r#""settings":{}"#, r#""settings":{"memory.ingress_budget_bytes":1000000}"#), "memory.ingress_budget_bytes"),
        ("unapplied stall", base.replace(r#""settings":{}"#, r#""settings":{"memory.ingress_stall_ms":100}"#), "memory.ingress_stall_ms"),
        ("wrong type", base.replace(r#""settings":{}"#, r#""settings":{"server.workers":"many"}"#), "server.workers"),
        ("malformed", "{ not json".into(), "skeg.auto.json"),
        ("duplicate key", r#"{"_note":"n","format":"skeg-auto","meta":{},"revision":1,"revision":2,"settings":{},"version":1}"#.into(), "revision"),
        ("format", base.replace("skeg-auto", "other"), "format"),
        ("version", base.replace(r#""version":1"#, r#""version":2"#), "version"),
        ("unknown field", base.replace(r#""_note":"n""#, r#""_note":"n","extra":1"#), "extra"),
    ];
    for (what, text, names) in cases {
        let data = d.path().join(what.replace(' ', "-"));
        std::fs::create_dir(&data).unwrap();
        let path = data.join("skeg.auto.json");
        std::fs::write(&path, text).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut command = skeg();
        command.arg("--data-dir").arg(&data);
        let err = refused(command);
        assert!(
            err.contains(names) && err.contains(&path.display().to_string()),
            "{what}: {err}"
        );
        assert!(
            !data.join("shard-0").exists(),
            "{what}: the store was opened"
        );
    }
}

/// The auto file is the process user's own, not readable by others, and
/// not a link.
#[test]
fn an_auto_file_open_to_others_or_through_a_link_is_refused() {
    let d = tempfile::TempDir::new().unwrap();
    let open = d.path().join("open");
    let path = auto(&open, "{}");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
    let mut command = skeg();
    command.arg("--data-dir").arg(&open);
    let err = refused(command);
    assert!(err.contains("0600") || err.contains("mode"), "{err}");
    let linked = d.path().join("linked");
    std::fs::create_dir(&linked).unwrap();
    let real = auto(&d.path().join("real"), "{}");
    std::os::unix::fs::symlink(&real, linked.join("skeg.auto.json")).unwrap();
    let mut command = skeg();
    command.arg("--data-dir").arg(&linked);
    let err = refused(command);
    assert!(err.contains("skeg.auto.json"), "{err}");
    assert!(!linked.join("shard-0").exists());
}

fn non_utf8() -> std::ffi::OsString {
    use std::os::unix::ffi::OsStringExt;
    std::ffi::OsString::from_vec(vec![b'/', b't', 0xff, b'x'])
}

/// A user file writable by every user is refused before the store opens.
#[test]
fn a_user_file_writable_by_everyone_is_refused() {
    let d = tempfile::TempDir::new().unwrap();
    let config = user_file(d.path(), "version: 1\n");
    std::fs::set_permissions(&config, std::fs::Permissions::from_mode(0o666)).unwrap();
    let data = d.path().join("data");
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(&data);
    let err = refused(command);
    assert!(err.contains("writable by every user"), "{err}");
    assert!(!data.exists());
}

/// The user file may be a link, resolved once; a FIFO in its place is
/// refused at once, not waited on.
#[test]
fn a_linked_user_file_is_read_and_a_fifo_refused() {
    let d = tempfile::TempDir::new().unwrap();
    let real = user_file(d.path(), "version: 1\n");
    let link = d.path().join("link.yaml");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&link)
        .arg("--data-dir")
        .arg(d.path().join("a"));
    started(command);
    let fifo = d.path().join("fifo.yaml");
    let made = Command::new("mkfifo").arg(&fifo).status().unwrap();
    assert!(made.success());
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&fifo)
        .arg("--data-dir")
        .arg(d.path().join("b"));
    let err = refused(command);
    assert!(err.contains("regular file"), "{err}");
}

/// The auto file's limits hold inside fields that are not settings.
#[test]
fn an_auto_file_past_the_loaders_limits_is_refused() {
    let d = tempfile::TempDir::new().unwrap();
    for (what, meta, names) in [
        (
            "deep",
            format!("{}{}", "[".repeat(40), "]".repeat(40)),
            "deeper",
        ),
        (
            "wide",
            format!("[{}]", vec!["0"; 5000].join(",")),
            "entries",
        ),
    ] {
        let data = d.path().join(what);
        std::fs::create_dir(&data).unwrap();
        let path = data.join("skeg.auto.json");
        std::fs::write(&path, format!(r#"{{"_note":"n","format":"skeg-auto","meta":{{"m":{meta}}},"revision":1,"settings":{{}},"version":1}}"#)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut command = skeg();
        command.arg("--data-dir").arg(&data);
        let err = refused(command);
        assert!(err.contains(names), "{what}: {err}");
        assert!(!data.join("shard-0").exists());
    }
}

/// An auto file's mode is exactly 0600: read-only, executable or
/// group-readable modes are refused too.
#[test]
fn an_auto_file_mode_other_than_0600_is_refused() {
    let d = tempfile::TempDir::new().unwrap();
    for mode in [0o400, 0o700, 0o640] {
        let data = d.path().join(format!("m{mode:o}"));
        let path = auto(&data, "{}");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        let mut command = skeg();
        command.arg("--data-dir").arg(&data);
        let err = refused(command);
        assert!(err.contains("exactly 0600"), "{mode:o}: {err}");
    }
}

/// Any JSON of the auto file's shape is read: indentation and key order are
/// the writer's concern.
#[test]
fn an_indented_auto_file_is_read() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    std::fs::create_dir(&data).unwrap();
    let path = data.join("skeg.auto.json");
    std::fs::write(&path, "{\n  \"version\": 1,\n  \"settings\": {\"storage.tier_mmap\": true},\n  \"revision\": 2,\n  \"meta\": {},\n  \"format\": \"skeg-auto\",\n  \"_note\": \"n\"\n}\n").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    let mut command = skeg();
    command.arg("--data-dir").arg(&data);
    assert!(tier_mmap(&started(command)));
}

/// With --data-dir given, an environment variable it replaces is not read:
/// not UTF-8, empty, or two names that disagree, the flag's directory is
/// used and the start goes on.
#[test]
fn a_data_dir_flag_is_not_refused_for_an_environment_it_replaces() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("data");
    let cases: Vec<Vec<(&str, std::ffi::OsString)>> = vec![
        vec![("SKEG_DATA_DIR", non_utf8())],
        vec![("SKEG_DATA_DIR", "".into())],
        vec![
            ("SKEG_SERVER__DATA_DIR", "/x".into()),
            ("SKEG_DATA_DIR", "/y".into()),
        ],
    ];
    for envs in cases {
        let mut command = skeg();
        command.arg("--data-dir").arg(&data);
        for (k, v) in &envs {
            command.env(k, v);
        }
        let log = started(command);
        assert!(
            log.iter()
                .any(|l| l.contains(&format!("data_dir {} (flag)", data.display()))),
            "{envs:?}: {log:?}"
        );
    }
}

/// Without the flag the environment is the value, and its refusals hold.
#[test]
fn without_the_flag_the_environments_data_dir_is_checked() {
    let d = tempfile::TempDir::new().unwrap();
    for (envs, says) in [
        (vec![("SKEG_DATA_DIR", non_utf8())], "UTF-8"),
        (
            vec![("SKEG_DATA_DIR", std::ffi::OsString::from(""))],
            "data_dir",
        ),
        (
            vec![
                ("SKEG_SERVER__DATA_DIR", "/x".into()),
                ("SKEG_DATA_DIR", "/y".into()),
            ],
            "disagree",
        ),
    ] {
        let mut command = skeg();
        command.current_dir(d.path());
        for (k, v) in &envs {
            command.env(k, v);
        }
        let err = refused(command);
        assert!(err.contains(says), "{envs:?}: {err}");
    }
    assert!(!d.path().join("data").exists());
}

#[cfg(target_os = "macos")]
fn grant_everyone_write(path: &Path) {
    let ok = Command::new("chmod")
        .args(["+a", "everyone allow write"])
        .arg(path)
        .status()
        .unwrap();
    assert!(ok.success(), "chmod +a");
}

/// The same files, the same bits and owner, accepted without an ACL and
/// refused once an ACL grants everyone writing: the bits alone do not say
/// who may write.
#[cfg(target_os = "macos")]
#[test]
fn a_write_grant_in_an_acl_is_refused_on_either_file() {
    let d = tempfile::TempDir::new().unwrap();
    let config = user_file(d.path(), "version: 1\n");
    let data = d.path().join("data");
    let path = auto(&data, r#"{"storage.tier_mmap":true}"#);
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(&data);
    assert!(
        tier_mmap(&started(command)),
        "the control: no ACL, both accepted"
    );

    grant_everyone_write(&config);
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&config)
        .arg("--data-dir")
        .arg(d.path().join("other"));
    let err = refused(command);
    assert!(err.contains("extended ACL"), "user file: {err}");

    std::fs::create_dir(d.path().join("clean")).unwrap();
    let clean = user_file(&d.path().join("clean"), "version: 1\n");
    grant_everyone_write(&path);
    let mut command = skeg();
    command
        .arg("--config")
        .arg(&clean)
        .arg("--data-dir")
        .arg(&data);
    let err = refused(command);
    assert!(
        err.contains("extended ACL") && err.contains("skeg.auto.json"),
        "auto file: {err}"
    );
}
