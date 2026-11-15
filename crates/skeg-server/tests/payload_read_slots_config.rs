// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `search.payload_read_slots` through the server's own resolution, offline:
//! every layer and every refusal.

use std::process::{Command, Output, Stdio};

const KEY: &str = "search.payload_read_slots";

fn show(args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_skeg"));
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            command.env_remove(var);
        }
    }
    let dir = tempfile::TempDir::new().unwrap();
    let data = dir.path().join("data");
    command
        .args([
            "config",
            "show",
            "--format",
            "json",
            "--data-dir",
            data.to_str().unwrap(),
        ])
        .args(args)
        .arg(KEY)
        .env("RUST_LOG", "off")
        .stdin(Stdio::null());
    for (k, v) in env {
        command.env(k, v);
    }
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

/// The value and the source `config show` gives for the key.
fn resolved(args: &[&str], env: &[(&str, &str)]) -> (u64, String) {
    let (code, out, err) = show(args, env);
    assert_eq!(
        code, 0,
        "{KEY} was not resolved for {args:?} {env:?}: {out} {err}"
    );
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    let at = &shown["settings"][KEY];
    (
        at["value"]
            .as_u64()
            .unwrap_or_else(|| panic!("{KEY} was not resolved: {out}")),
        at["source"].as_str().unwrap().to_owned(),
    )
}

fn refused(args: &[&str], env: &[(&str, &str)], why: &str) {
    let (code, out, err) = show(args, env);
    assert_ne!(code, 0, "{args:?} {env:?} was accepted");
    assert!(
        out.contains(why) || err.contains(why),
        "{args:?} {env:?}: {out} {err}"
    );
}

#[test]
fn each_layer_gives_the_read_slots() {
    assert_eq!(resolved(&[], &[]), (8, "default".to_owned()));
    assert_eq!(
        resolved(&["--payload-read-slots", "3"], &[]),
        (3, "flag:--payload-read-slots".to_owned())
    );
    assert_eq!(
        resolved(&[], &[("SKEG_SEARCH__PAYLOAD_READ_SLOTS", "5")]),
        (5, "env:SKEG_SEARCH__PAYLOAD_READ_SLOTS".to_owned())
    );
    let dir = tempfile::TempDir::new().unwrap();
    let file = dir.path().join("skeg.yaml");
    std::fs::write(&file, "version: 1\nsearch:\n  payload_read_slots: 6\n").unwrap();
    let config = ["--config", file.to_str().unwrap()];
    assert_eq!(resolved(&config, &[]).0, 6);
    assert_eq!(
        resolved(&config, &[("SKEG_SEARCH__PAYLOAD_READ_SLOTS", "7")]).0,
        7,
        "the environment over the file"
    );
    assert_eq!(
        resolved(
            &[config[0], config[1], "--payload-read-slots", "9"],
            &[("SKEG_SEARCH__PAYLOAD_READ_SLOTS", "7")]
        )
        .0,
        9,
        "the flag over the environment"
    );
}

#[test]
fn zero_and_what_is_not_a_count_are_refused() {
    resolved(&[], &[]);
    refused(&["--payload-read-slots", "0"], &[], "--payload-read-slots");
    refused(
        &["--payload-read-slots", "12x"],
        &[],
        "--payload-read-slots",
    );
    refused(
        &["--payload-read-slots", "1025"],
        &[],
        "--payload-read-slots",
    );
    refused(
        &[],
        &[("SKEG_SEARCH__PAYLOAD_READ_SLOTS", "0")],
        "SKEG_SEARCH__PAYLOAD_READ_SLOTS",
    );
    refused(
        &[],
        &[("SKEG_SEARCH__PAYLOAD_READ_SLOTS", "lots")],
        "SKEG_SEARCH__PAYLOAD_READ_SLOTS",
    );
}
