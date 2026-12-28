// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `memory.query_cache_bytes` through the server's own resolution, offline:
//! every layer, the 0.8 name read as a process total, and every refusal.

use std::process::{Command, Output, Stdio};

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
        .arg("memory.query_cache_bytes")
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
    assert_eq!(code, 0, "{args:?} {env:?}: {err}");
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    let at = &shown["settings"]["memory.query_cache_bytes"];
    (
        at["value"].as_u64().unwrap(),
        at["source"].as_str().unwrap().to_owned(),
    )
}

fn refused(args: &[&str], env: &[(&str, &str)], why: &str) {
    // Under --format json the refusal is the JSON on stdout.
    let (code, out, err) = show(args, env);
    assert_ne!(code, 0, "{args:?} {env:?} was accepted");
    assert!(
        out.contains(why) || err.contains(why),
        "{args:?} {env:?}: {out} {err}"
    );
}

#[test]
fn each_layer_gives_the_process_total() {
    assert_eq!(resolved(&[], &[]), (64 << 20, "default".to_owned()));
    assert_eq!(
        resolved(&["--query-cache-bytes", "5"], &[]),
        (5, "flag:--query-cache-bytes".to_owned())
    );
    assert_eq!(
        resolved(&["--query-cache-bytes", "0"], &[]).0,
        0,
        "zero disables, it is not absent"
    );
    assert_eq!(
        resolved(&[], &[("SKEG_MEMORY__QUERY_CACHE_BYTES", "7")]),
        (7, "env:SKEG_MEMORY__QUERY_CACHE_BYTES".to_owned())
    );
    assert_eq!(
        resolved(&[], &[("SKEG_QUERY_CACHE_BYTES", "9")]),
        (9, "env:SKEG_QUERY_CACHE_BYTES".to_owned())
    );
    // The 0.8 name: mebibytes, once for the process, never per segment.
    assert_eq!(
        resolved(&[], &[("SKEG_RERANK_CACHE_MB", "2")]),
        (2 << 20, "env:SKEG_RERANK_CACHE_MB".to_owned())
    );
    let dir = tempfile::TempDir::new().unwrap();
    let file = dir.path().join("skeg.yaml");
    std::fs::write(&file, "version: 1\nmemory:\n  query_cache_bytes: 11\n").unwrap();
    let config = ["--config", file.to_str().unwrap()];
    assert_eq!(resolved(&config, &[]).0, 11);
    std::fs::write(&file, "version: 1\nmemory:\n  query_cache: 256\n").unwrap();
    assert_eq!(resolved(&config, &[]).0, 256 << 20);
    assert_eq!(
        resolved(&config, &[("SKEG_QUERY_CACHE_BYTES", "13")]).0,
        13,
        "the environment over the file"
    );
    let flag_over_all = [config[0], config[1], "--query-cache-bytes", "17"];
    assert_eq!(
        resolved(&flag_over_all, &[("SKEG_QUERY_CACHE_BYTES", "13")]).0,
        17,
        "the flag over the environment"
    );
}

#[test]
fn a_flag_decides_even_over_an_invalid_environment() {
    assert_eq!(
        resolved(
            &["--query-cache-bytes", "3"],
            &[("SKEG_QUERY_CACHE_BYTES", "lots")]
        )
        .0,
        3
    );
    assert_eq!(
        resolved(
            &["--query-cache-bytes", "3"],
            &[("SKEG_RERANK_CACHE_MB", "-1")]
        )
        .0,
        3
    );
}

#[test]
fn what_is_not_a_byte_count_is_refused() {
    refused(&["--query-cache-bytes", "-1"], &[], "--query-cache-bytes");
    refused(&["--query-cache-bytes", "1MB"], &[], "--query-cache-bytes");
    refused(
        &["--query-cache-bytes", "18446744073709551616"],
        &[],
        "--query-cache-bytes",
    );
    refused(
        &[],
        &[("SKEG_QUERY_CACHE_BYTES", "lots")],
        "SKEG_QUERY_CACHE_BYTES",
    );
    refused(
        &[],
        &[("SKEG_RERANK_CACHE_MB", "-1")],
        "SKEG_RERANK_CACHE_MB",
    );
    // Mebibytes that do not fit a u64 of bytes: refused, not saturated.
    refused(
        &[],
        &[("SKEG_RERANK_CACHE_MB", "17592186044416")],
        "more bytes than a u64 holds",
    );
}

#[test]
fn two_names_that_disagree_are_refused() {
    refused(
        &[],
        &[
            ("SKEG_QUERY_CACHE_BYTES", "1"),
            ("SKEG_RERANK_CACHE_MB", "1"),
        ],
        "disagree",
    );
    // The same total under both names is one opinion.
    assert_eq!(
        resolved(
            &[],
            &[
                ("SKEG_QUERY_CACHE_BYTES", "1048576"),
                ("SKEG_RERANK_CACHE_MB", "1")
            ]
        )
        .0,
        1 << 20
    );
}
