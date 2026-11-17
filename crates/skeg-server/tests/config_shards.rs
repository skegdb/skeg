// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `server.shards.count`: the shard count is a setting of the file, with
//! `SKEG_SHARDS` as the override that was there first. `config show` gives the
//! count and where it came from, the start says how many shards it opened, a
//! count the engine cannot use is refused on every layer, and a store keeps the
//! layout it was written with.

use std::io::{BufRead, Read};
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
    command.args(args).stdin(Stdio::null());
    command
}

/// Output and exit code of a command that is expected to end by itself.
fn run(mut command: Command) -> (i32, String, String) {
    let out = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn show(args: &[&str], envs: &[(&str, &str)]) -> serde_json::Value {
    let mut c = skeg(&[&["config", "show", "--format", "json"][..], args].concat());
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

fn file(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

const KEY: &str = "server.shards.count";

#[test]
fn the_count_is_auto_by_default_and_show_gives_the_number_it_would_open() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let shown = show(
        &["--no-config", "--data-dir", data.to_str().unwrap(), KEY],
        &[],
    );
    let n = shown["settings"][KEY]["value"].as_u64().unwrap();
    assert!(
        (1..=32).contains(&n),
        "an applied count, not the word auto: {n}"
    );
    assert_eq!(sources(&shown, KEY), ["default"]);
}

#[test]
fn a_file_sets_the_count_and_show_names_the_file() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  shards:\n    count: 3\n",
    );
    let shown = show(
        &[
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
            KEY,
        ],
        &[],
    );
    assert_eq!(shown["settings"][KEY]["value"], 3);
    let chain = sources(&shown, KEY);
    assert!(
        chain[0].starts_with("file:") && chain[0].contains("skeg.yaml"),
        "{chain:?}"
    );
    assert_eq!(chain[1], "default");
    // the default shows as the JSON text of the schema, as every other default does
    assert_eq!(shown["settings"][KEY]["shadows"][0]["raw"], "\"auto\"");
}

#[test]
fn the_toml_file_gives_the_same_count() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let f = file(
        d.path(),
        "skeg.toml",
        "version = 1\n[server.shards]\ncount = 6\n",
    );
    let shown = show(
        &[
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
            KEY,
        ],
        &[],
    );
    assert_eq!(shown["settings"][KEY]["value"], 6);
}

#[test]
fn auto_in_the_file_is_the_default_count() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  shards:\n    count: auto\n",
    );
    let shown = show(
        &[
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
            KEY,
        ],
        &[],
    );
    let n = shown["settings"][KEY]["value"].as_u64().unwrap();
    assert!((1..=32).contains(&n), "{n}");
}

#[test]
fn the_environment_overrides_the_file_and_the_file_shadows_the_default() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  shards:\n    count: 3\n",
    );
    let shown = show(
        &[
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
            KEY,
        ],
        &[("SKEG_SHARDS", "2")],
    );
    assert_eq!(shown["settings"][KEY]["value"], 2);
    let chain = sources(&shown, KEY);
    assert_eq!(chain[0], "env:SKEG_SHARDS", "{chain:?}");
    assert!(chain[1].starts_with("file:"), "{chain:?}");
    assert_eq!(chain[2], "default");
    assert_eq!(shown["settings"][KEY]["shadows"][0]["raw"], "3");
}

#[test]
fn the_canonical_environment_name_works_and_two_names_that_disagree_are_refused() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let dd = data.to_str().unwrap();
    let shown = show(
        &["--no-config", "--data-dir", dd, KEY],
        &[("SKEG_SERVER__SHARDS__COUNT", "5")],
    );
    assert_eq!(shown["settings"][KEY]["value"], 5);
    assert_eq!(
        sources(&shown, KEY)[0],
        "env:SKEG_SERVER__SHARDS__COUNT",
        "the canonical name is named as itself"
    );
    let mut c = skeg(&["config", "check", "--no-config", "--data-dir", dd]);
    c.env("SKEG_SERVER__SHARDS__COUNT", "5")
        .env("SKEG_SHARDS", "2");
    let (code, _, err) = run(c);
    assert_ne!(code, 0);
    assert!(err.contains("disagree"), "{err}");
}

#[test]
fn a_count_the_engine_cannot_use_is_refused_on_every_layer() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("x");
    let dd = data.to_str().unwrap();
    for bad in ["0", "33", "-1", "many", "2.5", ""] {
        let mut c = skeg(&["config", "check", "--no-config", "--data-dir", dd]);
        c.env("SKEG_SHARDS", bad);
        let (code, _, err) = run(c);
        if bad.is_empty() {
            // an empty variable is no opinion, as for the other settings
            assert_eq!(code, 0, "{err}");
            continue;
        }
        assert_ne!(code, 0, "SKEG_SHARDS={bad:?} must be refused");
        assert!(
            err.contains("SKEG_SHARDS") || err.contains(KEY),
            "SKEG_SHARDS={bad:?}: the message names the setting: {err}"
        );
    }
    for bad in ["0", "33", "-1", "\"many\"", "2.5", "true"] {
        let f = file(
            d.path(),
            "bad.yaml",
            &format!("version: 1\nserver:\n  shards:\n    count: {bad}\n"),
        );
        let (code, _, err) = run(skeg(&[
            "config",
            "check",
            "--config",
            f.to_str().unwrap(),
            "--data-dir",
            dd,
        ]));
        assert_ne!(code, 0, "count: {bad} must be refused");
        assert!(err.contains(KEY), "count: {bad}: {err}");
    }
}

/// A guard that ends the server and what it started.
struct Server(Option<Child>);

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// The server's greeting, up to the line that says what to do next, then it is
/// stopped. `None` when it ended before that: its error is in the second part.
fn start(data: &Path, envs: &[(&str, &str)], extra: &[&str]) -> (Option<Vec<String>>, String) {
    let mut c = skeg(
        &[
            &[
                "--data-dir",
                data.to_str().unwrap(),
                "--addr",
                "127.0.0.1:0",
            ][..],
            extra,
        ]
        .concat(),
    );
    c.current_dir(data.parent().unwrap()); // no skeg.yaml of the checkout is found by its location
    for (k, v) in envs {
        c.env(k, v);
    }
    let mut guard = Server(Some(
        c.stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    ));
    let child = guard.0.as_mut().unwrap();
    let out = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut err = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in out.lines().map_while(Result::ok) {
            let done = line.starts_with("next:");
            let _ = tx.send(line);
            if done {
                return;
            }
        }
    });
    let (etx, erx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err.read_to_string(&mut s);
        let _ = etx.send(s);
    });
    let mut log = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(line) => {
                let done = line.starts_with("next:");
                log.push(line);
                if done {
                    return (Some(log), String::new());
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(_) => {
                if guard.0.as_mut().unwrap().try_wait().unwrap().is_some() {
                    break;
                }
            }
        }
    }
    let _ = guard.0.as_mut().unwrap().kill();
    let _ = guard.0.as_mut().unwrap().wait();
    drop(guard);
    (
        None,
        erx.recv_timeout(Duration::from_secs(5)).unwrap_or_default(),
    )
}

fn shards_line(log: &[String]) -> String {
    log.iter()
        .find(|l| l.starts_with("data-dir "))
        .unwrap_or_else(|| panic!("no `data-dir` line in {log:#?}"))
        .clone()
}

#[test]
fn the_start_says_how_many_shards_it_opened_and_why() {
    let d = tempfile::TempDir::new().unwrap();
    let (log, err) = start(&d.path().join("a"), &[("SKEG_SHARDS", "3")], &[]);
    let line = shards_line(&log.unwrap_or_else(|| panic!("did not start: {err}")));
    assert!(line.contains(" 3 shards ("), "{line}");
    assert!(line.contains("SKEG_SHARDS"), "{line}");

    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  shards:\n    count: 2\n",
    );
    let (log, err) = start(&d.path().join("b"), &[], &["--config", f.to_str().unwrap()]);
    let line = shards_line(&log.unwrap_or_else(|| panic!("did not start: {err}")));
    assert!(line.contains(" 2 shards ("), "{line}");
    assert!(line.contains(KEY), "{line}");

    let (log, err) = start(&d.path().join("c"), &[], &[]);
    let line = shards_line(&log.unwrap_or_else(|| panic!("did not start: {err}")));
    assert!(line.contains("auto"), "{line}");
}

#[test]
fn a_store_keeps_its_layout_and_a_different_count_is_refused_without_touching_it() {
    let d = tempfile::TempDir::new().unwrap();
    let data = d.path().join("store");
    let (log, err) = start(&data, &[("SKEG_SHARDS", "2")], &[]);
    assert!(log.is_some(), "did not start: {err}");
    let before = layout_of(&data);
    assert_eq!(before.1, ["shard-0", "shard-1"]);

    let (log, err) = start(&data, &[("SKEG_SHARDS", "3")], &[]);
    assert!(log.is_none(), "a store written with 2 shards opened with 3");
    assert!(err.contains("declares 2 shards"), "{err}");
    assert!(err.contains("asked for 3"), "{err}");
    assert_eq!(
        layout_of(&data),
        before,
        "the refused open touched the store"
    );

    let f = file(
        d.path(),
        "skeg.yaml",
        "version: 1\nserver:\n  shards:\n    count: 4\n",
    );
    let (log, err) = start(&data, &[], &["--config", f.to_str().unwrap()]);
    assert!(log.is_none(), "the file's 4 opened a store of 2");
    assert!(
        err.contains("declares 2 shards") && err.contains("asked for 4"),
        "{err}"
    );
    assert_eq!(layout_of(&data), before);

    let (log, err) = start(&data, &[("SKEG_SHARDS", "2")], &[]);
    let line =
        shards_line(&log.unwrap_or_else(|| panic!("the matching count did not open: {err}")));
    assert!(line.contains(" 2 shards ("), "{line}");
}

/// The layout file's bytes and the shard directories of a store.
fn layout_of(data: &Path) -> (Vec<u8>, Vec<String>) {
    let bytes = std::fs::read(data.join("LAYOUT")).unwrap();
    let mut dirs: Vec<String> = std::fs::read_dir(data)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("shard-"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    (bytes, dirs)
}
