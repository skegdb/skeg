// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `memory.limit_bytes`, `memory.reserve_bytes` and `memory.ingress_*` through
//! the server's one resolver: the canonical name, the 0.8 one, the file. A value
//! that does not parse or falls outside the schema's range refuses the start, in
//! the server and in `skeg config check` alike, rather than leave the process
//! without a ceiling. An applied value is read back from the governor and the
//! ingress budget, through `SKEG.STATS`.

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
    command
        .args(args)
        .env("RUST_LOG", "off")
        .stdin(Stdio::null());
    for (k, v) in env {
        command.env(k, v);
    }
    command
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn server(dir: &Path, port: u16, extra: &[&str], env: &[(&str, &str)]) -> Command {
    let data = dir.join("data");
    let addr = format!("127.0.0.1:{port}");
    let args = [
        &[
            "--addr",
            addr.as_str(),
            "--data-dir",
            data.to_str().unwrap(),
            "--admin-channel",
            "loopback",
        ],
        extra,
    ]
    .concat();
    skeg(&args, env)
}

/// The server's start and `config check` both refuse, naming `why`.
fn refused(env: &[(&str, &str)], why: &str) {
    refused_given(&[], env, why);
}

/// [`refused`], with `extra` arguments; nothing was opened.
fn refused_given(extra: &[&str], env: &[(&str, &str)], why: &str) {
    // `config check` first: it ends by itself, so a value it should refuse fails here
    // by name, and not as a server that outlived the timeout below.
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let source: &[&str] = if extra.is_empty() {
        &["--no-config"]
    } else {
        extra
    };
    let check = skeg(
        &[
            &["config", "check", "--data-dir", data.to_str().unwrap()],
            source,
        ]
        .concat(),
        env,
    );
    let (code, out, err, _) = child::run_within(check, Duration::from_secs(10));
    assert_ne!(code, 0, "{env:?}: config check accepted it");
    assert!(
        out.contains(why) || err.contains(why),
        "{env:?}: check does not name {why}: {out} {err}"
    );
    let (code, out, err, _) = child::run_within(
        server(dir.path(), free_port(), extra, env),
        Duration::from_secs(10),
    );
    assert_ne!(code, 0, "{env:?}: the server started");
    assert!(
        out.contains(why) || err.contains(why),
        "{env:?}: the refusal does not name {why}: {out} {err}"
    );
    assert!(
        !data.exists(),
        "{env:?}: a store was opened before the refusal"
    );
}

/// The governor's and the ingress budget's gauges of a server started so, from
/// `SKEG.STATS`.
fn gauges(extra: &[&str], env: &[(&str, &str)]) -> std::collections::BTreeMap<String, u64> {
    gauges_in(tempfile::tempdir().unwrap().path(), extra, env)
}

/// [`gauges`], over the store in `dir`.
fn gauges_in(
    dir: &Path,
    extra: &[&str],
    env: &[(&str, &str)],
) -> std::collections::BTreeMap<String, u64> {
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
    let port = free_port();
    let mut command = server(dir, port, extra, env);
    command.env("RUST_LOG", "info");
    child::in_own_group(&mut command);
    let mut running = Ends(
        command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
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
    conn.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    conn.write_all(b"*1\r\n$10\r\nSKEG.STATS\r\n").unwrap();
    let mut buf = Vec::new();
    let body = loop {
        if let Some(end) = buf.windows(2).position(|w| w == b"\r\n") {
            assert_eq!(
                buf.first(),
                Some(&b'$'),
                "SKEG.STATS: {:?}",
                String::from_utf8_lossy(&buf)
            );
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
        .filter(|l| l.starts_with("skeg_memory_") || l.starts_with("skeg_ingress_"))
        .filter_map(|l| {
            l.rsplit_once(' ')
                .and_then(|(k, v)| Some((k.to_owned(), v.parse().ok()?)))
        })
        .collect()
}

/// The governor holds `limit` as its ceiling and `reserve` back from it.
fn applied(extra: &[&str], env: &[(&str, &str)], limit: u64, reserve: u64) {
    let g = gauges(extra, env);
    assert_eq!(
        g.get("skeg_memory_budget_state{state=\"known\"}"),
        Some(&1),
        "{extra:?} {env:?}: no ceiling: {g:?}"
    );
    assert_eq!(
        g.get("skeg_memory_reserve_bytes"),
        Some(&reserve),
        "{extra:?} {env:?}: {g:?}"
    );
    let headroom = g
        .get("skeg_memory_headroom_bytes")
        .copied()
        .unwrap_or(u64::MAX);
    assert!(
        headroom <= limit - reserve,
        "{extra:?} {env:?}: headroom {headroom} over {limit} - {reserve}: {g:?}"
    );
}

#[test]
fn an_unparseable_limit_refuses_the_start() {
    refused(
        &[("SKEG_MEMORY_LIMIT_BYTES", "12x")],
        "SKEG_MEMORY_LIMIT_BYTES",
    );
}

#[test]
fn a_limit_of_zero_refuses_the_start() {
    refused(
        &[("SKEG_MEMORY_LIMIT_BYTES", "0")],
        "SKEG_MEMORY_LIMIT_BYTES",
    );
}

#[test]
fn the_canonical_name_is_applied() {
    applied(
        &[],
        &[("SKEG_MEMORY__LIMIT_BYTES", &LIMIT.to_string())],
        LIMIT,
        DEFAULT_RESERVE,
    );
}

#[test]
fn the_file_s_limit_is_applied() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("skeg.yaml");
    std::fs::write(
        &file,
        format!("version: 1\nmemory:\n  limit_bytes: {LIMIT}\n"),
    )
    .unwrap();
    applied(
        &["--config", file.to_str().unwrap()],
        &[],
        LIMIT,
        DEFAULT_RESERVE,
    );
}

#[test]
fn the_canonical_and_the_legacy_name_disagreeing_refuse_the_start() {
    let twice = (2 * LIMIT).to_string();
    refused(
        &[
            ("SKEG_MEMORY__LIMIT_BYTES", &LIMIT.to_string()),
            ("SKEG_MEMORY_LIMIT_BYTES", &twice),
        ],
        "disagree",
    );
}

#[test]
fn an_unparseable_reserve_refuses_the_start() {
    refused(
        &[
            ("SKEG_MEMORY_LIMIT_BYTES", &LIMIT.to_string()),
            ("SKEG_MEMORY_RESERVE_BYTES", "abc"),
        ],
        "SKEG_MEMORY_RESERVE_BYTES",
    );
}

/// Controls: the 0.8 names keep working, and an empty variable is no opinion.
#[test]
fn the_legacy_names_and_an_empty_variable_keep_their_meaning() {
    let limit = LIMIT.to_string();
    applied(
        &[],
        &[
            ("SKEG_MEMORY_LIMIT_BYTES", &limit),
            ("SKEG_MEMORY_RESERVE_BYTES", "1048576"),
        ],
        LIMIT,
        1 << 20,
    );
    applied(
        &[],
        &[
            ("SKEG_MEMORY_LIMIT_BYTES", &limit),
            ("SKEG_MEMORY__LIMIT_BYTES", ""),
        ],
        LIMIT,
        DEFAULT_RESERVE,
    );
}

const BUDGET: u64 = 64 << 20;
const FRACTION: &str = "SKEG_INGRESS_FRACTION";
const BUDGET_BYTES: &str = "SKEG_INGRESS_BUDGET_BYTES";
const STALL: &str = "SKEG_INGRESS_STALL_MS";
const CANONICAL_FRACTION: &str = "SKEG_MEMORY__INGRESS_FRACTION";
const CANONICAL_BUDGET: &str = "SKEG_MEMORY__INGRESS_BUDGET_BYTES";
const CANONICAL_STALL: &str = "SKEG_MEMORY__INGRESS_STALL_MS";

/// A configuration file holding `memory` lines, in `dir`.
fn memory_file(dir: &Path, lines: &str) -> String {
    let file = dir.join("skeg.yaml");
    std::fs::write(&file, format!("version: 1\nmemory:\n{lines}")).unwrap();
    file.to_str().unwrap().to_owned()
}

/// The ingress cap and stall a read-write server took from `file` and `env`,
/// under a known limit so the cap has one reading.
fn effective(
    file: Option<&str>,
    env: &[(&str, &str)],
) -> (u64, u64, std::collections::BTreeMap<String, u64>) {
    let dir = tempfile::tempdir().unwrap();
    let limit = LIMIT.to_string();
    let env = [env, &[("SKEG_MEMORY_LIMIT_BYTES", limit.as_str())]].concat();
    let extra = file
        .map(|f| vec!["--config", memory_file(dir.path(), f).leak()])
        .unwrap_or_default();
    ingress_of(gauges_in(dir.path(), &extra, &env), &env)
}

fn ingress_of(
    g: std::collections::BTreeMap<String, u64>,
    env: &[(&str, &str)],
) -> (u64, u64, std::collections::BTreeMap<String, u64>) {
    assert_eq!(
        g.get("skeg_ingress_state{state=\"known\"}"),
        Some(&1),
        "{env:?}: {g:?}"
    );
    let cap = *g
        .get("skeg_ingress_cap_bytes")
        .unwrap_or_else(|| panic!("{env:?}: no cap: {g:?}"));
    let stall = *g
        .get("skeg_ingress_stall_ms")
        .unwrap_or_else(|| panic!("{env:?}: no stall: {g:?}"));
    (cap, stall, g)
}

/// The cap, as a percent of the headroom the same server reports: `percent`
/// within what the headroom has moved since the budget read it.
fn holds_percent(cap: u64, g: &std::collections::BTreeMap<String, u64>, percent: u64) {
    let headroom = g["skeg_memory_headroom_bytes"];
    let got = cap * 100 / headroom;
    assert!(
        got.abs_diff(percent) <= percent / 10 + 2,
        "cap {cap} is {got}% of {headroom}, not {percent}%"
    );
}

#[test]
fn an_ingress_value_that_is_wrong_refuses_the_start() {
    for (name, values) in [
        (
            FRACTION,
            &["12x", "-1", "0", "101", "500", "18446744073709551616"][..],
        ),
        (CANONICAL_FRACTION, &["12x", "0", "101"]),
        (BUDGET_BYTES, &["12x", "-1", "0", "18446744073709551616"]),
        (CANONICAL_BUDGET, &["12x", "0"]),
        (STALL, &["12x", "-1", "18446744073709551616"]),
        (CANONICAL_STALL, &["12x"]),
    ] {
        for value in values {
            refused(&[(name, value)], name);
        }
    }
}

#[test]
fn an_ingress_value_the_file_gets_wrong_is_refused_with_its_key() {
    let dir = tempfile::tempdir().unwrap();
    for (lines, why) in [
        ("  ingress_fraction: 0\n", "memory.ingress_fraction"),
        ("  ingress_fraction: 101\n", "memory.ingress_fraction"),
        ("  ingress_budget_bytes: 0\n", "memory.ingress_budget_bytes"),
        (
            "  ingress_budget_bytes: 8191\n",
            "memory.ingress_budget_bytes",
        ),
        ("  ingress_stall_ms: -1\n", "memory.ingress_stall_ms"),
    ] {
        refused_given(&["--config", &memory_file(dir.path(), lines)], &[], why);
    }
}

/// Nothing given: the default fraction of the headroom, the default stall.
#[test]
fn no_ingress_opinion_is_the_default() {
    let (cap, stall, g) = effective(None, &[]);
    holds_percent(cap, &g, 25);
    assert_eq!(stall, 500);
}

#[test]
fn the_canonical_ingress_names_are_applied() {
    let budget = BUDGET.to_string();
    let (cap, stall, _) = effective(
        None,
        &[(CANONICAL_BUDGET, &budget), (CANONICAL_STALL, "120")],
    );
    assert_eq!((cap, stall), (BUDGET, 120));
    let (cap, _, g) = effective(None, &[(CANONICAL_FRACTION, "50")]);
    holds_percent(cap, &g, 50);
}

#[test]
fn the_legacy_ingress_names_keep_their_meaning() {
    let budget = BUDGET.to_string();
    let (cap, stall, _) = effective(None, &[(BUDGET_BYTES, &budget), (STALL, "130")]);
    assert_eq!((cap, stall), (BUDGET, 130));
    let (cap, _, g) = effective(None, &[(FRACTION, "50")]);
    holds_percent(cap, &g, 50);
}

#[test]
fn the_file_s_ingress_values_are_applied() {
    let (cap, stall, _) = effective(
        Some(&format!(
            "  ingress_budget_bytes: {BUDGET}\n  ingress_stall_ms: 140\n"
        )),
        &[],
    );
    assert_eq!((cap, stall), (BUDGET, 140));
    let (cap, _, g) = effective(Some("  ingress_fraction: 50\n"), &[]);
    holds_percent(cap, &g, 50);
}

/// The whole headroom and the least of the range are both the operator's to ask.
#[test]
fn the_ingress_fraction_s_bounds_are_applied() {
    let (cap, _, g) = effective(None, &[(FRACTION, "100")]);
    holds_percent(cap, &g, 100);
    let (cap, _, g) = effective(None, &[(FRACTION, "1")]);
    holds_percent(cap, &g, 1);
}

/// Zero is the schema's: no waiting at all, from every layer, and not the default.
#[test]
fn a_stall_of_zero_is_applied() {
    assert_eq!(effective(None, &[(STALL, "0")]).1, 0);
    assert_eq!(effective(None, &[(CANONICAL_STALL, "0")]).1, 0);
    assert_eq!(effective(Some("  ingress_stall_ms: 0\n"), &[]).1, 0);
}

#[test]
fn the_environment_replaces_the_file_s_ingress_values_key_by_key() {
    let file = format!("  ingress_budget_bytes: {BUDGET}\n  ingress_stall_ms: 140\n");
    let half = (BUDGET / 2).to_string();
    for (budget, stall) in [(BUDGET_BYTES, STALL), (CANONICAL_BUDGET, CANONICAL_STALL)] {
        let (cap, replaced, _) = effective(Some(&file), &[(budget, &half), (stall, "150")]);
        assert_eq!((cap, replaced), (BUDGET / 2, 150));
        let (cap, kept, _) = effective(Some(&file), &[(stall, "150")]);
        assert_eq!(
            (cap, kept),
            (BUDGET, 150),
            "the file's budget stays under the environment's stall"
        );
    }
    let (cap, stall, _) = effective(Some(&file), &[(STALL, "")]);
    assert_eq!(
        (cap, stall),
        (BUDGET, 140),
        "an empty variable is no opinion"
    );
}

#[test]
fn canonical_and_legacy_ingress_names_are_one_opinion() {
    let (cap, stall, _) = effective(
        None,
        &[
            (CANONICAL_STALL, "160"),
            (STALL, "160"),
            (CANONICAL_FRACTION, "50"),
            (FRACTION, "50"),
        ],
    );
    assert_eq!(stall, 160);
    assert!(cap > 0);
    for (canonical, legacy, one, other) in [
        (CANONICAL_FRACTION, FRACTION, "50", "60"),
        (CANONICAL_BUDGET, BUDGET_BYTES, "9000", "9001"),
        (CANONICAL_STALL, STALL, "50", "60"),
    ] {
        refused(&[(canonical, one), (legacy, other)], "disagree");
    }
}

/// A fraction and a budget are alternatives, whichever layers name them.
#[test]
fn a_fraction_and_a_budget_together_refuse_the_start() {
    let budget = BUDGET.to_string();
    let why = "mutually exclusive";
    refused(&[(FRACTION, "30"), (BUDGET_BYTES, &budget)], why);
    refused(&[(CANONICAL_FRACTION, "30"), (BUDGET_BYTES, &budget)], why);
    let dir = tempfile::tempdir().unwrap();
    let fraction = memory_file(dir.path(), "  ingress_fraction: 30\n");
    refused_given(&["--config", &fraction], &[(BUDGET_BYTES, &budget)], why);
    let dir = tempfile::tempdir().unwrap();
    let in_file = memory_file(dir.path(), &format!("  ingress_budget_bytes: {BUDGET}\n"));
    refused_given(&["--config", &in_file], &[(FRACTION, "30")], why);
    let dir = tempfile::tempdir().unwrap();
    let both = memory_file(
        dir.path(),
        &format!("  ingress_fraction: 30\n  ingress_budget_bytes: {BUDGET}\n"),
    );
    refused_given(&["--config", &both], &[], why);
}

/// Past the limit and reserve the configuration knows, in any layers; the
/// exact figure is a control.
#[test]
fn a_budget_above_what_the_limit_leaves_refuses_the_start() {
    const RESERVE: u64 = 1 << 20;
    let (limit, reserve, over, exact) = (
        LIMIT.to_string(),
        RESERVE.to_string(),
        (LIMIT - RESERVE + 1).to_string(),
        (LIMIT - RESERVE).to_string(),
    );
    let (l, r) = ("SKEG_MEMORY_LIMIT_BYTES", "SKEG_MEMORY_RESERVE_BYTES");
    let why = "exceeds available memory";
    refused(&[(l, &limit), (r, &reserve), (BUDGET_BYTES, &over)], why);
    let dir = tempfile::tempdir().unwrap();
    let file = memory_file(
        dir.path(),
        &format!("  limit_bytes: {LIMIT}\n  reserve_bytes: {RESERVE}\n"),
    );
    refused_given(&["--config", &file], &[(CANONICAL_BUDGET, &over)], why);
    let dir = tempfile::tempdir().unwrap();
    let file = memory_file(dir.path(), &format!("  ingress_budget_bytes: {over}\n"));
    refused_given(&["--config", &file], &[(l, &limit), (r, &reserve)], why);
    let g = gauges(&[], &[(l, &limit), (r, &reserve), (BUDGET_BYTES, &exact)]);
    assert!(g["skeg_ingress_cap_bytes"] <= LIMIT - RESERVE, "{g:?}");
}

/// The serve-mode constructor takes the same values as the read-write one.
#[test]
fn a_serving_server_takes_the_same_ingress_values() {
    let dir = tempfile::tempdir().unwrap();
    let limit = LIMIT.to_string();
    gauges_in(dir.path(), &[], &[("SKEG_MEMORY_LIMIT_BYTES", &limit)]);
    let serve = ["--mode", "serve"];
    let budget = BUDGET.to_string();
    let env = [
        ("SKEG_MEMORY_LIMIT_BYTES", limit.as_str()),
        (BUDGET_BYTES, budget.as_str()),
        (STALL, "170"),
    ];
    let (cap, stall, _) = ingress_of(gauges_in(dir.path(), &serve, &env), &env);
    assert_eq!((cap, stall), (BUDGET, 170));
    let file = memory_file(
        dir.path(),
        &format!(
            "  ingress_budget_bytes: {}\n  ingress_stall_ms: 0\n",
            BUDGET / 2
        ),
    );
    let env = [("SKEG_MEMORY_LIMIT_BYTES", limit.as_str())];
    let (cap, stall, _) = ingress_of(
        gauges_in(
            dir.path(),
            &[&serve[..], &["--config", &file]].concat(),
            &env,
        ),
        &env,
    );
    assert_eq!((cap, stall), (BUDGET / 2, 0));
    let env = [("SKEG_MEMORY_LIMIT_BYTES", limit.as_str())];
    let (cap, stall, g) = ingress_of(gauges_in(dir.path(), &serve, &env), &env);
    holds_percent(cap, &g, 25);
    assert_eq!(stall, 500);
}

/// `skeg config show` reports what was applied and where it came from: a
/// budget replaces the fraction, so no fraction is reported beside it.
#[test]
fn config_show_reports_the_ingress_values_and_their_sources() {
    let show = |extra: &[&str], env: &[(&str, &str)]| {
        let (code, out, err, _) = child::run_within(
            skeg(
                &[&["config", "show", "--format", "json"], extra].concat(),
                env,
            ),
            Duration::from_secs(10),
        );
        assert_eq!(code, 0, "{err}");
        serde_json::from_str::<serde_json::Value>(&out).unwrap()["settings"].clone()
    };
    let none = show(&["--no-config"], &[]);
    assert_eq!(
        (
            &none["memory.ingress_fraction"]["value"],
            &none["memory.ingress_fraction"]["source"]
        ),
        (&serde_json::json!(25), &serde_json::json!("default"))
    );
    assert_eq!(none["memory.ingress_stall_ms"]["value"], 500);
    assert!(none["memory.ingress_budget_bytes"]["value"].is_null());
    let dir = tempfile::tempdir().unwrap();
    let file = memory_file(
        dir.path(),
        &format!("  ingress_budget_bytes: {BUDGET}\n  ingress_stall_ms: 140\n"),
    );
    let shown = show(&["--config", &file], &[(STALL, "0")]);
    assert_eq!(shown["memory.ingress_budget_bytes"]["value"], BUDGET);
    assert_eq!(
        shown["memory.ingress_budget_bytes"]["source"],
        format!("file:{file}")
    );
    assert_eq!(shown["memory.ingress_stall_ms"]["value"], 0);
    assert_eq!(
        shown["memory.ingress_stall_ms"]["source"],
        format!("env:{STALL}")
    );
    assert!(
        shown["memory.ingress_fraction"]["value"].is_null(),
        "{shown}"
    );
}

/// The parser does not trim: a value with spaces around it is not a number.
#[test]
fn an_ingress_value_with_spaces_around_it_refuses_the_start() {
    for name in [
        FRACTION,
        CANONICAL_FRACTION,
        BUDGET_BYTES,
        CANONICAL_BUDGET,
        STALL,
        CANONICAL_STALL,
    ] {
        refused(&[(name, " 50")], name);
        refused(&[(name, "50 ")], name);
    }
}

/// The schema's largest stall reaches the budget through the resolver.
#[test]
fn the_largest_stall_is_applied() {
    let largest = u64::MAX.to_string();
    let (_, stall, _) = effective(None, &[(CANONICAL_STALL, &largest)]);
    assert_eq!(stall, u64::MAX);
}

/// Two spellings of one number are one opinion, and a disagreement names both.
#[test]
fn canonical_and_legacy_are_compared_as_numbers_and_a_refusal_names_both() {
    let (_, stall, _) = effective(None, &[(CANONICAL_STALL, "160"), (STALL, "0160")]);
    assert_eq!(stall, 160);
    refused(&[(CANONICAL_STALL, "50"), (STALL, "60")], CANONICAL_STALL);
    refused(&[(CANONICAL_STALL, "50"), (STALL, "60")], STALL);
}

#[test]
fn a_serving_server_takes_the_canonical_names() {
    let dir = tempfile::tempdir().unwrap();
    let limit = LIMIT.to_string();
    gauges_in(dir.path(), &[], &[("SKEG_MEMORY_LIMIT_BYTES", &limit)]);
    let budget = BUDGET.to_string();
    let env = [
        ("SKEG_MEMORY_LIMIT_BYTES", limit.as_str()),
        (CANONICAL_BUDGET, budget.as_str()),
        (CANONICAL_STALL, "180"),
    ];
    let (cap, stall, _) = ingress_of(gauges_in(dir.path(), &["--mode", "serve"], &env), &env);
    assert_eq!((cap, stall), (BUDGET, 180));
}

/// The budget's floor: the least that serves a connection.
#[test]
fn a_budget_of_the_floor_serves_a_connection() {
    let (cap, _, _) = effective(None, &[(CANONICAL_BUDGET, "8192")]);
    assert_eq!(cap, 8192);
}

/// `config check` refuses, naming `why`: said before a start that would run on.
fn check_refuses(env: &[(&str, &str)], why: &str) {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let check = skeg(
        &[
            "config",
            "check",
            "--data-dir",
            data.to_str().unwrap(),
            "--no-config",
        ],
        env,
    );
    let (code, out, err, _) = child::run_within(check, Duration::from_secs(10));
    assert_ne!(code, 0, "{env:?}: config check accepted it");
    assert!(
        out.contains(why) || err.contains(why),
        "{env:?}: check does not name {why}: {out} {err}"
    );
}

/// Below the floor every connection would be refused, so the start is.
#[test]
fn a_budget_below_the_floor_refuses_the_start() {
    for name in [BUDGET_BYTES, CANONICAL_BUDGET] {
        for below in ["1", "8191"] {
            check_refuses(&[(name, below)], name);
            refused(&[(name, below)], name);
        }
    }
}

/// With no reserve named the governor holds its default: the budget is checked
/// against that, to the byte.
#[test]
fn a_budget_above_what_the_default_reserve_leaves_refuses_the_start() {
    const MIB: u64 = 1 << 20;
    let above = (36 * MIB + 1).to_string();
    let env = [
        ("SKEG_MEMORY_LIMIT_BYTES", "104857600"),
        (CANONICAL_BUDGET, above.as_str()),
    ];
    check_refuses(&env, "memory.ingress_budget_bytes");
    refused(&env, "memory.ingress_budget_bytes");
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let exact = (36 * MIB).to_string();
    let env = [
        ("SKEG_MEMORY_LIMIT_BYTES", "104857600"),
        (CANONICAL_BUDGET, exact.as_str()),
    ];
    let (code, _, err, _) = child::run_within(
        skeg(
            &[
                "config",
                "check",
                "--data-dir",
                data.to_str().unwrap(),
                "--no-config",
            ],
            &env,
        ),
        Duration::from_secs(10),
    );
    assert_eq!(
        code, 0,
        "what the default reserve leaves is a budget: {err}"
    );
}

/// A limit no larger than the governor's reserve is refused by both alike.
#[test]
fn a_limit_the_governor_would_refuse_is_refused_by_config_check_too() {
    let env = [("SKEG_MEMORY_LIMIT_BYTES", "1000")];
    check_refuses(&env, "memory.limit_bytes");
    refused(&env, "memory.limit_bytes");
}

/// An empty variable is no opinion where resolution says so: the file's value
/// has the file as its source. Where an empty text is a value, it stays one.
#[test]
fn config_show_does_not_credit_an_empty_variable() {
    let show = |file: &str, env: &str| {
        let (code, out, err, _) = child::run_within(
            skeg(
                &["config", "show", "--format", "json", "--config", file],
                &[(env, "")],
            ),
            Duration::from_secs(10),
        );
        assert_eq!(code, 0, "{env}: {err}");
        serde_json::from_str::<serde_json::Value>(&out).unwrap()["settings"].clone()
    };
    let dir = tempfile::tempdir().unwrap();
    for (line, key, names) in [
        (
            "  ingress_stall_ms: 140\n",
            "memory.ingress_stall_ms",
            [STALL, CANONICAL_STALL],
        ),
        (
            "  ingress_fraction: 30\n",
            "memory.ingress_fraction",
            [FRACTION, CANONICAL_FRACTION],
        ),
        (
            "  ingress_budget_bytes: 100000\n",
            "memory.ingress_budget_bytes",
            [BUDGET_BYTES, CANONICAL_BUDGET],
        ),
        (
            "  limit_bytes: 1073741824\n",
            "memory.limit_bytes",
            ["SKEG_MEMORY_LIMIT_BYTES", "SKEG_MEMORY__LIMIT_BYTES"],
        ),
        (
            "  reserve_bytes: 1048576\n",
            "memory.reserve_bytes",
            ["SKEG_MEMORY_RESERVE_BYTES", "SKEG_MEMORY__RESERVE_BYTES"],
        ),
        (
            "  profile: latency\n",
            "memory.profile",
            ["SKEG_MEMORY_PROFILE", "SKEG_MEMORY__PROFILE"],
        ),
    ] {
        let file = memory_file(dir.path(), line);
        for name in names {
            let shown = show(&file, name);
            assert_eq!(
                shown[key]["source"],
                format!("file:{file}"),
                "{name}: {shown}"
            );
        }
    }
    let file = memory_file(dir.path(), "  ingress_stall_ms: 140\n");
    assert_eq!(show(&file, STALL)["memory.ingress_stall_ms"]["value"], 140);
    assert_eq!(
        show(&file, "SKEG_TENANT_AUTH")["auth.tenant_auth"]["source"],
        "env:SKEG_TENANT_AUTH"
    );
}

/// What a server started so logs before it listens, and its gauges.
fn started_log(env: &[(&str, &str)]) -> (String, std::collections::BTreeMap<String, u64>) {
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let mut command = server(dir.path(), port, &[], env);
    command
        .env("RUST_LOG", "info")
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    child::in_own_group(&mut command);
    let mut running = command.spawn().unwrap();
    let mut log = String::new();
    for line in BufReader::new(running.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let up = line.contains("server listening");
        log.push_str(&line);
        log.push('\n');
        if up {
            break;
        }
    }
    let pid = running.id();
    child::kill_group(pid);
    let _ = running.kill();
    let _ = running.wait();
    child::gone_or_abort(pid, child::group_gone_within(pid, child::DRAIN));
    assert!(log.contains("server listening"), "it did not start: {log}");
    (log, gauges(&[], env))
}

/// A fraction of no known headroom is not applied, and the start says so, naming
/// the key and the cap. With a limit known it is applied, and says nothing.
#[test]
fn a_fraction_with_no_limit_known_warns_at_the_start() {
    let unapplied = "memory.ingress_fraction 10 is not applied";
    let (log, g) = started_log(&[(CANONICAL_FRACTION, "10")]);
    if g.get("skeg_ingress_state{state=\"known\"}") == Some(&1) {
        assert!(
            !log.contains(unapplied),
            "this host has a limit, and the fraction applies: {log}"
        );
    } else {
        assert!(log.contains(unapplied), "{log}");
        assert!(log.contains("the ingress cap is"), "{log}");
    }
    let limit = LIMIT.to_string();
    let (log, _) = started_log(&[
        (CANONICAL_FRACTION, "10"),
        ("SKEG_MEMORY_LIMIT_BYTES", &limit),
    ]);
    assert!(!log.contains(unapplied), "with a limit known: {log}");
    let (log, _) = started_log(&[]);
    assert!(
        !log.contains("is not applied"),
        "with no fraction named: {log}"
    );
}

/// `config check` asks the platform what the start would: it reports the cap it
/// read, a named budget as it is and a share of the limit as derived.
#[test]
fn config_check_reports_the_cap_on_this_platform() {
    let checked = |env: &[(&str, &str)]| {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        let (code, out, err, _) = child::run_within(
            skeg(
                &[
                    "config",
                    "check",
                    "--format",
                    "json",
                    "--data-dir",
                    data.to_str().unwrap(),
                    "--no-config",
                ],
                env,
            ),
            Duration::from_secs(10),
        );
        assert_eq!(code, 0, "{env:?}: {err}");
        serde_json::from_str::<serde_json::Value>(&out).unwrap()
    };
    let limit = LIMIT.to_string();
    let budget = BUDGET.to_string();
    let named = checked(&[
        ("SKEG_MEMORY_LIMIT_BYTES", &limit),
        (CANONICAL_BUDGET, &budget),
    ]);
    assert_eq!(named["ingress_cap_bytes"], BUDGET, "{named}");
    assert_eq!(named["ingress_state"], "known", "{named}");
    let derived = checked(&[("SKEG_MEMORY_LIMIT_BYTES", &limit)]);
    let cap = derived["ingress_cap_bytes"].as_u64().expect("a cap");
    assert!(cap > 0 && cap < LIMIT, "{derived}");
}
