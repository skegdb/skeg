// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `memory.profile` (`--memory-profile`, `SKEG_MEMORY__PROFILE`, the 0.8
//! `SKEG_MEMORY_PROFILE`, the file): one resolver, one mapping to a target
//! placement and a query-cache size, the target shown at startup and in
//! `SKEG.CAPABILITIES`, and each index's actual backing in `SKEG.VINDEX.INFO`,
//! fallbacks and tiers with no mapped form included.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use skeg_resp3::{Frame, FrameDecoder};

const BIN: &str = env!("CARGO_BIN_EXE_skeg");
const DIM: usize = 8;
/// Past the delta's flush threshold: a write this long leaves a run.
const PAST_A_FLUSH: u64 = 4200;

struct Running {
    child: Child,
    port: u16,
    log: std::sync::Arc<std::sync::Mutex<String>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Running {
    fn log(&self) -> String {
        self.log.lock().unwrap().clone()
    }

    /// The log once a line of it holds every one of `parts`, or as it is
    /// after ten seconds: a thread copies it here, behind the replies.
    fn log_with(&self, parts: &[&str]) -> String {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let log = self.log();
            let there = log.lines().any(|l| parts.iter().all(|p| l.contains(p)));
            if there || std::time::Instant::now() > deadline {
                return log;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn stream(&self) -> TcpStream {
        TcpStream::connect(("127.0.0.1", self.port)).unwrap()
    }
}

fn skeg(args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut c = Command::new(BIN);
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|v| v.starts_with("SKEG_")) {
            c.env_remove(var);
        }
    }
    c.args(args)
        .env("RUST_LOG", "info")
        .env("SKEG_SHARDS", "1")
        .stdin(Stdio::null());
    for (k, v) in env {
        c.env(k, v);
    }
    c
}

/// A server over `dir`, its log (stdout and stderr) gathered as it runs.
fn start(dir: &Path, extra: &[&str], env: &[(&str, &str)]) -> Running {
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
                if let Some(rest) = line.split("listening on 127.0.0.1:").nth(1) {
                    let _ = tx.send(
                        rest.split(|c: char| !c.is_ascii_digit())
                            .next()
                            .unwrap()
                            .parse::<u16>()
                            .unwrap(),
                    );
                }
            }
        });
    }
    let port = rx
        .recv_timeout(Duration::from_secs(30))
        .unwrap_or_else(|_| {
            let _ = child.kill();
            panic!(
                "{extra:?} {env:?}: no listen announcement\n{}",
                log.lock().unwrap()
            )
        });
    Running { child, port, log }
}

/// The start is refused, naming `why`.
fn refused(extra: &[&str], env: &[(&str, &str)], why: &str) {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().to_str().unwrap();
    let mut c = skeg(
        &[&["--addr", "127.0.0.1:0", "--data-dir", data], extra].concat(),
        env,
    );
    let mut child = c
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("{extra:?} {env:?}: the server started");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut text = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut text)
        .unwrap();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut text)
        .unwrap();
    assert!(
        !status.success() && text.contains(why),
        "{extra:?} {env:?}: the refusal does not name {why}: {text}"
    );
}

/// How long one reply may take to arrive whole.
const REPLY: Duration = Duration::from_secs(30);

/// A reply: its frame, and the bytes it came as.
struct Reply {
    frame: Frame,
    raw: Vec<u8>,
}

impl std::fmt::Debug for Reply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.frame)
    }
}

impl std::fmt::Display for Reply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.frame)
    }
}

/// Exactly one complete RESP frame from `stream`, within `within`: the
/// decoder says when it is whole, not a pause. A close before it, a timeout,
/// bytes that do not parse or bytes past it are errors.
fn read_reply(stream: &mut TcpStream, within: Duration) -> Result<Reply, String> {
    let deadline = Instant::now() + within;
    let mut decoder = FrameDecoder::new();
    let mut raw = Vec::new();
    let mut chunk = [0u8; 65536];
    loop {
        if let Some(frame) = decoder
            .decode()
            .map_err(|e| format!("not RESP: {e:?} after {raw:?}"))?
        {
            if decoder.buffered() != 0 {
                return Err(format!(
                    "{} bytes past one reply: {raw:?}",
                    decoder.buffered()
                ));
            }
            return Ok(Reply { frame, raw });
        }
        let left = deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| format!("no whole reply within {within:?}: {raw:?}"))?;
        stream.set_read_timeout(Some(left)).unwrap();
        match stream.read(&mut chunk) {
            Ok(0) => return Err(format!("closed before a whole reply: {raw:?}")),
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                decoder.feed(&chunk[..n]);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(format!("no whole reply within {within:?}: {raw:?}"));
            }
            Err(e) => return Err(format!("read: {e}")),
        }
    }
}

/// One RESP command, and its one whole reply.
fn resp(stream: &mut TcpStream, parts: &[&[u8]]) -> Reply {
    let mut out = format!("*{}\r\n", parts.len()).into_bytes();
    for p in parts {
        out.extend_from_slice(format!("${}\r\n", p.len()).as_bytes());
        out.extend_from_slice(p);
        out.extend_from_slice(b"\r\n");
    }
    stream.write_all(&out).unwrap();
    read_reply(stream, REPLY)
        .unwrap_or_else(|e| panic!("{}: {e}", String::from_utf8_lossy(parts[0])))
}

fn text(f: &Frame) -> Option<String> {
    match f {
        Frame::Simple(s) => Some(s.clone()),
        Frame::Bulk(b) => Some(String::from_utf8_lossy(b).into_owned()),
        _ => None,
    }
}

/// The value of `key` in a map reply, as text: a RESP3 map, or the flat
/// array of key and value a RESP2 connection gets in its place.
fn field(reply: &Reply, key: &str) -> Option<String> {
    match &reply.frame {
        Frame::Map(entries) => entries
            .iter()
            .find(|(k, _)| text(k).as_deref() == Some(key))
            .and_then(|(_, v)| text(v)),
        Frame::Array(flat) => flat
            .chunks(2)
            .find(|kv| text(&kv[0]).as_deref() == Some(key))
            .and_then(|kv| kv.get(1).and_then(text)),
        _ => None,
    }
}

fn refused_reply(r: &Reply) -> bool {
    matches!(r.frame, Frame::Error(_) | Frame::BlobError { .. })
}

/// A distinct vector per id: no two rows tie, so an answer's order is the
/// index's, not a tie broken one way or the other.
fn vector(id: u64) -> Vec<u8> {
    (0..DIM as u64)
        .flat_map(|j| {
            let mut x = (id + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (j + 1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            x ^= x >> 29;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 32;
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_le_bytes()
        })
        .collect()
}

/// A disk index of `kind` with a consolidated base of `n` rows.
fn index_with_a_base(s: &mut TcpStream, name: &str, kind: &str, n: u64) {
    let made = resp(
        s,
        &[
            b"SKEG.VINDEX.CREATE",
            name.as_bytes(),
            DIM.to_string().as_bytes(),
            kind.as_bytes(),
            b"disk",
        ],
    );
    assert_eq!(
        text(&made.frame).as_deref(),
        Some("OK"),
        "create {name}: {made:?}"
    );
    put(s, name, 1, n);
    let folded = resp(s, &[b"SKEG.VINDEX.CONSOLIDATE", name.as_bytes()]);
    assert!(!refused_reply(&folded), "consolidate {name}: {folded:?}");
}

fn put(s: &mut TcpStream, name: &str, from: u64, n: u64) {
    for id in from..from + n {
        let v = vector(id);
        let set = resp(
            s,
            &[b"SKEG.VSET", name.as_bytes(), id.to_string().as_bytes(), &v],
        );
        assert!(!refused_reply(&set), "vset {name} {id}: {set:?}");
    }
}

fn info(s: &mut TcpStream, name: &str) -> Reply {
    resp(s, &[b"SKEG.VINDEX.INFO", name.as_bytes()])
}

fn backing(s: &mut TcpStream, name: &str) -> (Option<String>, Option<String>) {
    let i = info(s, name);
    (field(&i, "graph_backing"), field(&i, "codes_backing"))
}

fn some(a: &str, b: &str) -> (Option<String>, Option<String>) {
    (Some(a.to_owned()), Some(b.to_owned()))
}

/// Each profile's actual backing, on a materialized base.
#[test]
fn each_profile_backs_a_base_as_it_says() {
    for (profile, want) in [
        (None, some("heap", "heap")),
        (Some("latency"), some("heap", "heap")),
        (Some("balanced"), some("pageable", "heap")),
        (Some("capacity"), some("pageable", "pageable")),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let extra: Vec<&str> = profile
            .map(|p| vec!["--memory-profile", p])
            .unwrap_or_default();
        let server = start(dir.path(), &extra, &[]);
        let mut s = server.stream();
        index_with_a_base(&mut s, "docs", "tq2", 300);
        assert_eq!(
            backing(&mut s, "docs"),
            want,
            "{profile:?}\n{}",
            info(&mut s, "docs")
        );
    }
}

/// The profile's resolver.
#[test]
fn an_invalid_profile_refuses_the_start_and_a_flag_wins_over_the_environment() {
    refused(
        &[],
        &[("SKEG_MEMORY_PROFILE", "bogus")],
        "SKEG_MEMORY_PROFILE",
    );
    refused(
        &[],
        &[("SKEG_MEMORY__PROFILE", "bogus")],
        "SKEG_MEMORY__PROFILE",
    );
    refused(&["--memory-profile", "bogus"], &[], "--memory-profile");
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        &["--memory-profile", "latency"],
        &[("SKEG_MEMORY_PROFILE", "bogus")],
    );
    assert!(
        server.log().contains("memory profile latency"),
        "{}",
        server.log()
    );
}

/// A tier with no mapped form says heap under a profile that maps codes;
/// the graph is still mapped.
#[test]
fn a_tier_with_no_mapped_form_reports_its_codes_on_the_heap() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), &["--memory-profile", "capacity"], &[]);
    let mut s = server.stream();
    index_with_a_base(&mut s, "ints", "int8", 300);
    assert_eq!(
        backing(&mut s, "ints"),
        some("pageable", "heap"),
        "{}",
        info(&mut s, "ints")
    );
    assert!(
        !server.log().contains("tier cache"),
        "a tier with no mapped form was warned as a fallback\n{}",
        server.log()
    );
}

/// The profile's query-cache size, and an explicit one over it.
#[test]
fn a_profile_sizes_the_query_cache_unless_it_is_set() {
    let show = |args: &[&str]| -> String {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        let out = skeg(
            &[
                &[
                    "config",
                    "show",
                    "--format",
                    "json",
                    "--data-dir",
                    data.to_str().unwrap(),
                ],
                args,
                &["memory.query_cache_bytes"],
            ]
            .concat(),
            &[],
        )
        .output()
        .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let shown: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        shown["settings"]["memory.query_cache_bytes"]["value"].to_string()
    };
    assert_eq!(show(&[]), (64u64 << 20).to_string());
    assert_eq!(
        show(&["--memory-profile", "latency"]),
        (64u64 << 20).to_string()
    );
    assert_eq!(
        show(&["--memory-profile", "balanced"]),
        (16u64 << 20).to_string()
    );
    assert_eq!(
        show(&["--memory-profile", "capacity"]),
        (4u64 << 20).to_string()
    );
    assert_eq!(
        show(&["--memory-profile", "capacity", "--query-cache-bytes", "5"]),
        "5"
    );
}

/// The target placement at startup and in CAPABILITIES: what the profile and
/// the flags ask for, which is not any index's backing.
#[test]
fn startup_and_capabilities_show_the_target_placement() {
    for (extra, want) in [
        (
            &["--memory-profile", "balanced"][..],
            ("balanced", "pageable", "heap"),
        ),
        (
            &["--memory-profile", "balanced", "--tier-mmap"][..],
            ("balanced", "pageable", "pageable"),
        ),
        (&["--tier-mmap"][..], ("latency", "heap", "pageable")),
        // A flag on a component the profile already maps: still mapped.
        (
            &["--memory-profile", "capacity", "--tier-mmap"][..],
            ("capacity", "pageable", "pageable"),
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), extra, &[]);
        let caps = resp(&mut server.stream(), &[b"SKEG.CAPABILITIES"]);
        let got = (
            field(&caps, "memory_profile"),
            field(&caps, "graph_placement"),
            field(&caps, "codes_placement"),
        );
        assert_eq!(
            got,
            (
                Some(want.0.into()),
                Some(want.1.into()),
                Some(want.2.into())
            ),
            "{extra:?}\n{caps}"
        );
        let line = format!(
            "memory profile {}: graph {}, codes {}",
            want.0, want.1, want.2
        );
        assert!(
            server.log().contains(&line),
            "{extra:?}: no `{line}` at startup\n{}",
            server.log()
        );
    }
}

/// A serving process that finds a run's tier cache gone or damaged rebuilds
/// those codes in memory, since it writes nothing: the codes are mixed, a
/// warning names the index, and the answers do not move.
#[test]
fn a_serving_fallback_is_mixed_warned_and_answers_the_same() {
    for damage in ["gone", "damaged"] {
        let dir = tempfile::tempdir().unwrap();
        let query = vector(7);
        let ask: [&[u8]; 5] = [b"SKEG.VSEARCH", b"docs", b"10", b"100", &query];
        let before = {
            let server = start(dir.path(), &["--memory-profile", "capacity"], &[]);
            let mut s = server.stream();
            index_with_a_base(&mut s, "docs", "tq2", 300);
            put(&mut s, "docs", 10_000, PAST_A_FLUSH);
            // The maintenance loop flushes the delta into a run on its own
            // tick: waited for on disk, not on a clock.
            let deadline = Instant::now() + Duration::from_secs(120);
            while !walk(dir.path()).iter().any(|p| is_run_cache(p)) {
                assert!(
                    Instant::now() < deadline,
                    "no run with a tier cache was flushed"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
            let before = resp(&mut s, &ask);
            assert!(
                matches!(&before.frame, Frame::Array(hits) if !hits.is_empty()),
                "no answer to compare: {before:?}"
            );
            before.raw
        };
        let runs: Vec<_> = walk(dir.path())
            .into_iter()
            .filter(|p| is_run_cache(p))
            .collect();
        assert!(
            !runs.is_empty(),
            "the fixture left no run with a tier cache"
        );
        for r in &runs {
            match damage {
                "gone" => std::fs::remove_file(r).unwrap(),
                _ => std::fs::write(r, b"not a tier cache").unwrap(),
            }
        }
        let server = start(
            dir.path(),
            &["--mode", "serve", "--memory-profile", "capacity"],
            &[],
        );
        let mut s = server.stream();
        assert_eq!(
            backing(&mut s, "docs"),
            some("pageable", "mixed"),
            "{damage}\n{}",
            info(&mut s, "docs")
        );
        let log = server.log_with(&["tier cache", "docs"]);
        assert!(
            log.lines()
                .any(|l| l.contains("tier cache") && l.contains("docs")),
            "{damage}: no warning naming the index\n{log}"
        );
        assert_eq!(
            resp(&mut s, &ask).raw,
            before,
            "{damage}: the answers moved"
        );
    }
}

/// A run segment's tier cache: `.../run-<seq>/.../tier.cache.bin`.
fn is_run_cache(p: &Path) -> bool {
    p.ends_with("tier.cache.bin")
        && p.ancestors().any(|a| {
            a.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("run-"))
        })
}

fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// The reply reader itself, against a peer that misbehaves on purpose: a
/// frame in pieces is one reply; a frame cut short, nothing at all, silence,
/// and two frames where one was asked for are each an error.
#[test]
fn the_reply_reader_takes_one_whole_frame_or_fails() {
    fn peer(send: Vec<Vec<u8>>, then_close: bool) -> TcpStream {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            for piece in send {
                c.write_all(&piece).unwrap();
                c.flush().unwrap();
                std::thread::sleep(Duration::from_millis(30));
            }
            if !then_close {
                std::thread::sleep(Duration::from_secs(3));
            }
        });
        TcpStream::connect(addr).unwrap()
    }
    let whole = peer(vec![b"*1\r\n$3\r\nab".to_vec(), b"c\r\n".to_vec()], true);
    let r = read_reply(&mut { whole }, Duration::from_secs(5)).expect("a frame in two pieces");
    assert_eq!(r.raw, b"*1\r\n$3\r\nabc\r\n");
    assert!(matches!(&r.frame, Frame::Array(a) if a.len() == 1));
    for (what, send, close) in [
        ("cut short", vec![b"*1\r\n$3\r\nab".to_vec()], true),
        ("nothing, then closed", vec![], true),
        ("silent", vec![], false),
        ("two frames", vec![b"+OK\r\n+OK\r\n".to_vec()], true),
    ] {
        let mut s = peer(send, close);
        let got = read_reply(&mut s, Duration::from_millis(500));
        assert!(got.is_err(), "{what}: read as a reply: {got:?}");
    }
}

/// A tier cache write that fails inside maintenance (a consolidate here):
/// the job still succeeds, the backing reported is the heap it actually is,
/// a warning names the index, and the answers are the same as once the cache
/// is written and mapped.
#[test]
fn a_cache_write_failing_in_maintenance_is_reported_and_answers_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().to_str().unwrap().to_owned();
    let query = vector(7);
    let ask: [&[u8]; 5] = [b"SKEG.VSEARCH", b"docs", b"10", b"100", &query];
    let during = {
        let server = start(
            dir.path(),
            &["--memory-profile", "capacity"],
            &[("SKEG_TEST_FAIL_TIER_CACHE_UNDER", &data)],
        );
        let mut s = server.stream();
        index_with_a_base(&mut s, "docs", "tq2", 300);
        assert_eq!(
            backing(&mut s, "docs"),
            some("pageable", "heap"),
            "{}",
            info(&mut s, "docs")
        );
        let log = server.log_with(&["tier cache", "docs"]);
        assert!(
            log.lines()
                .any(|l| l.contains("tier cache") && l.contains("docs")),
            "no warning naming the index\n{log}"
        );
        let during = resp(&mut s, &ask);
        assert!(
            matches!(&during.frame, Frame::Array(hits) if !hits.is_empty()),
            "no answer to compare: {during:?}"
        );
        during.raw
    };
    let server = start(dir.path(), &["--memory-profile", "capacity"], &[]);
    let mut s = server.stream();
    assert_eq!(
        backing(&mut s, "docs"),
        some("pageable", "pageable"),
        "{}",
        info(&mut s, "docs")
    );
    assert_eq!(
        resp(&mut s, &ask).raw,
        during,
        "the answers moved with the backing"
    );
}

/// No warning where nothing was asked to be mapped: a profile that keeps the
/// codes on the heap, its tier cache writes failing, says nothing.
#[test]
fn a_cache_write_failing_where_codes_are_not_mapped_is_not_warned() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().to_str().unwrap().to_owned();
    let server = start(
        dir.path(),
        &["--memory-profile", "balanced"],
        &[("SKEG_TEST_FAIL_TIER_CACHE_UNDER", &data)],
    );
    let mut s = server.stream();
    index_with_a_base(&mut s, "docs", "tq2", 300);
    assert_eq!(
        backing(&mut s, "docs"),
        some("pageable", "heap"),
        "{}",
        info(&mut s, "docs")
    );
    assert!(
        !server.log().contains("tier cache"),
        "codes never asked to be mapped were warned\n{}",
        server.log()
    );
}

/// Writes refused for memory have rows moved to disk at once, so a client
/// that sends the refused ones again stores more than the limit holds. The
/// periodic maintenance never runs here.
#[test]
fn refused_writes_make_room_for_themselves() {
    const D: usize = 512;
    const ROWS: u64 = 20_000;
    let dir = tempfile::tempdir().unwrap();
    let s = start(
        dir.path(),
        &[],
        &[
            ("SKEG_MEMORY_LIMIT_BYTES", "36000000"),
            ("SKEG_MEMORY_RESERVE_BYTES", "4000000"),
            ("SKEG_IDLE_MAINT_MS", "600000"),
        ],
    );
    assert!(ROWS * D as u64 * 4 > 36_000_000, "the rows fit the limit");
    let mut c = s.stream();
    let dim = D.to_string();
    let made = resp(
        &mut c,
        &[b"SKEG.VINDEX.CREATE", b"x", dim.as_bytes(), b"tq2", b"disk"],
    );
    assert_eq!(text(&made.frame).as_deref(), Some("OK"), "{made:?}");
    let row = |id: u64| -> Vec<u8> { vector(id).repeat(D / DIM) };
    let mut refused = 0;
    let mut stored_at = Instant::now();
    for from in (0..ROWS).step_by(64) {
        let mut left: Vec<u64> = (from..(from + 64).min(ROWS)).collect();
        while !left.is_empty() {
            assert!(
                stored_at.elapsed() < Duration::from_secs(60),
                "stuck at row {from}, {refused} refused\n{}",
                s.log()
            );
            let mut parts = vec![b"SKEG.VMSET".to_vec(), b"x".to_vec(), b"NOPAYLOAD".to_vec()];
            for id in &left {
                parts.push(id.to_string().into_bytes());
                parts.push(row(*id));
            }
            let parts: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            let reply = resp(&mut c, &parts);
            let items = match &reply.frame {
                Frame::Array(items) => items,
                // No room to read the request, while a flush holds it: none of
                // it was applied, and the connection is closed.
                Frame::Error(e) if e.starts_with("BACKPRESSURE") => {
                    refused += left.len();
                    std::thread::sleep(Duration::from_millis(20));
                    c = s.stream();
                    continue;
                }
                _ => panic!("{reply:?}"),
            };
            assert_eq!(items.len(), left.len());
            let sent = left.len();
            let mut outcomes = items.iter();
            left.retain(|_| match outcomes.next().unwrap() {
                Frame::Error(e) => {
                    assert!(e.starts_with("BACKPRESSURE"), "not to be sent again: {e}");
                    true
                }
                _ => false,
            });
            if left.len() < sent {
                stored_at = Instant::now();
            }
            if !left.is_empty() {
                refused += left.len();
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    assert!(refused > 0, "the limit was never met");
    let shown = format!("{:?}", info(&mut c, "x").frame);
    let count = format!("Integer({ROWS})");
    assert!(shown.contains(&count), "rows are missing: {shown}");
}
