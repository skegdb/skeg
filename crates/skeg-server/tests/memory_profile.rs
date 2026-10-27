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
    c.args(args).env("RUST_LOG", "info").env("SKEG_SHARDS", "1").stdin(Stdio::null());
    for (k, v) in env {
        c.env(k, v);
    }
    c
}

/// A server over `dir`, its log (stdout and stderr) gathered as it runs.
fn start(dir: &Path, extra: &[&str], env: &[(&str, &str)]) -> Running {
    let data = dir.to_str().unwrap();
    let mut c = skeg(&[&["--protocol", "resp3", "--addr", "127.0.0.1:0", "--data-dir", data], extra].concat(), env);
    let mut child = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let log = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let (tx, rx) = std::sync::mpsc::channel();
    for pipe in [Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>, Box::new(child.stderr.take().unwrap())] {
        let (log, tx) = (log.clone(), tx.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                log.lock().unwrap().push_str(&format!("{line}\n"));
                if let Some(rest) = line.split("listening on 127.0.0.1:").nth(1) {
                    let _ = tx.send(rest.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse::<u16>().unwrap());
                }
            }
        });
    }
    let port = rx.recv_timeout(Duration::from_secs(30)).unwrap_or_else(|_| {
        let _ = child.kill();
        panic!("{extra:?} {env:?}: no listen announcement\n{}", log.lock().unwrap())
    });
    Running { child, port, log }
}

/// The start is refused, naming `why`.
fn refused(extra: &[&str], env: &[(&str, &str)], why: &str) {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().to_str().unwrap();
    let mut c = skeg(&[&["--addr", "127.0.0.1:0", "--data-dir", data], extra].concat(), env);
    let mut child = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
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
    child.stdout.take().unwrap().read_to_string(&mut text).unwrap();
    child.stderr.take().unwrap().read_to_string(&mut text).unwrap();
    assert!(!status.success() && text.contains(why), "{extra:?} {env:?}: the refusal does not name {why}: {text}");
}

/// One RESP command, its reply as text.
fn resp(stream: &mut TcpStream, parts: &[&[u8]]) -> String {
    let mut out = format!("*{}\r\n", parts.len()).into_bytes();
    for p in parts {
        out.extend_from_slice(format!("${}\r\n", p.len()).as_bytes());
        out.extend_from_slice(p);
        out.extend_from_slice(b"\r\n");
    }
    stream.write_all(&out).unwrap();
    stream.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 65536];
    while let Ok(n) = stream.read(&mut chunk) {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// The value after `key` in a RESP3 map reply, bulk or simple.
fn field(reply: &str, key: &str) -> Option<String> {
    let lines: Vec<&str> = reply.split("\r\n").collect();
    let at = lines.iter().position(|l| *l == key)?;
    lines[at + 1..].iter().find(|l| !l.starts_with('$')).map(|l| l.trim_start_matches(['+', ':']).to_owned())
}

fn vector(id: u64) -> Vec<u8> {
    (0..DIM as u64).flat_map(|j| (((id * 7 + j * 3) % 31) as f32 / 31.0 + 0.01).to_le_bytes()).collect()
}

/// A disk index of `kind` with a consolidated base of `n` rows.
fn index_with_a_base(s: &mut TcpStream, name: &str, kind: &str, n: u64) {
    let made = resp(s, &[b"SKEG.VINDEX.CREATE", name.as_bytes(), DIM.to_string().as_bytes(), kind.as_bytes(), b"disk"]);
    assert!(made.starts_with("+OK"), "create {name}: {made}");
    put(s, name, 1, n);
    let folded = resp(s, &[b"SKEG.VINDEX.CONSOLIDATE", name.as_bytes()]);
    assert!(!folded.starts_with('-'), "consolidate {name}: {folded}");
}

fn put(s: &mut TcpStream, name: &str, from: u64, n: u64) {
    for id in from..from + n {
        let v = vector(id);
        let set = resp(s, &[b"SKEG.VSET", name.as_bytes(), id.to_string().as_bytes(), &v]);
        assert!(!set.starts_with('-'), "vset {name} {id}: {set}");
    }
}

fn info(s: &mut TcpStream, name: &str) -> String {
    resp(s, &[b"SKEG.VINDEX.INFO", name.as_bytes()])
}

fn backing(s: &mut TcpStream, name: &str) -> (Option<String>, Option<String>) {
    let i = info(s, name);
    (field(&i, "graph_backing"), field(&i, "codes_backing"))
}

fn some(a: &str, b: &str) -> (Option<String>, Option<String>) {
    (Some(a.to_owned()), Some(b.to_owned()))
}

/// P3: each profile's actual backing, on a materialized base.
#[test]
fn each_profile_backs_a_base_as_it_says() {
    for (profile, want) in [(None, some("heap", "heap")), (Some("latency"), some("heap", "heap")), (Some("balanced"), some("pageable", "heap")), (Some("capacity"), some("pageable", "pageable"))] {
        let dir = tempfile::tempdir().unwrap();
        let extra: Vec<&str> = profile.map(|p| vec!["--memory-profile", p]).unwrap_or_default();
        let server = start(dir.path(), &extra, &[]);
        let mut s = server.stream();
        index_with_a_base(&mut s, "docs", "tq2", 300);
        assert_eq!(backing(&mut s, "docs"), want, "{profile:?}\n{}", info(&mut s, "docs"));
    }
}

/// P4: the profile's resolver.
#[test]
fn an_invalid_profile_refuses_the_start_and_a_flag_wins_over_the_environment() {
    refused(&[], &[("SKEG_MEMORY_PROFILE", "bogus")], "SKEG_MEMORY_PROFILE");
    refused(&[], &[("SKEG_MEMORY__PROFILE", "bogus")], "SKEG_MEMORY__PROFILE");
    refused(&["--memory-profile", "bogus"], &[], "--memory-profile");
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), &["--memory-profile", "latency"], &[("SKEG_MEMORY_PROFILE", "bogus")]);
    assert!(server.log().contains("memory profile latency"), "{}", server.log());
}

/// P5: a tier with no mapped form says heap under a profile that maps codes;
/// the graph is still mapped.
#[test]
fn a_tier_with_no_mapped_form_reports_its_codes_on_the_heap() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), &["--memory-profile", "capacity"], &[]);
    let mut s = server.stream();
    index_with_a_base(&mut s, "ints", "int8", 300);
    assert_eq!(backing(&mut s, "ints"), some("pageable", "heap"), "{}", info(&mut s, "ints"));
}

/// P6: the profile's query-cache size, and an explicit one over it.
#[test]
fn a_profile_sizes_the_query_cache_unless_it_is_set() {
    let show = |args: &[&str]| -> String {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        let out = skeg(&[&["config", "show", "--format", "json", "--data-dir", data.to_str().unwrap()], args, &["memory.query_cache_bytes"]].concat(), &[])
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        let shown: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        shown["settings"]["memory.query_cache_bytes"]["value"].to_string()
    };
    assert_eq!(show(&[]), (64u64 << 20).to_string());
    assert_eq!(show(&["--memory-profile", "latency"]), (64u64 << 20).to_string());
    assert_eq!(show(&["--memory-profile", "balanced"]), (16u64 << 20).to_string());
    assert_eq!(show(&["--memory-profile", "capacity"]), (4u64 << 20).to_string());
    assert_eq!(show(&["--memory-profile", "capacity", "--query-cache-bytes", "5"]), "5");
}

/// The target placement at startup and in CAPABILITIES: what the profile and
/// the flags ask for, which is not any index's backing.
#[test]
fn startup_and_capabilities_show_the_target_placement() {
    for (extra, want) in [
        (&["--memory-profile", "balanced"][..], ("balanced", "pageable", "heap")),
        (&["--memory-profile", "balanced", "--tier-mmap"][..], ("balanced", "pageable", "pageable")),
        (&["--tier-mmap"][..], ("latency", "heap", "pageable")),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), extra, &[]);
        let caps = resp(&mut server.stream(), &[b"SKEG.CAPABILITIES"]);
        let got = (field(&caps, "memory_profile"), field(&caps, "graph_placement"), field(&caps, "codes_placement"));
        assert_eq!(got, (Some(want.0.into()), Some(want.1.into()), Some(want.2.into())), "{extra:?}\n{caps}");
        let line = format!("memory profile {}: graph {}, codes {}", want.0, want.1, want.2);
        assert!(server.log().contains(&line), "{extra:?}: no `{line}` at startup\n{}", server.log());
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
            resp(&mut s, &ask)
        };
        let runs: Vec<_> = walk(dir.path())
            .into_iter()
            .filter(|p| p.ends_with("tier.cache.bin") && p.parent().is_some_and(|d| d.file_name().unwrap().to_string_lossy().starts_with("run-")))
            .collect();
        assert!(!runs.is_empty(), "the fixture left no run with a tier cache");
        for r in &runs {
            match damage {
                "gone" => std::fs::remove_file(r).unwrap(),
                _ => std::fs::write(r, b"not a tier cache").unwrap(),
            }
        }
        let server = start(dir.path(), &["--mode", "serve", "--memory-profile", "capacity"], &[]);
        let mut s = server.stream();
        assert_eq!(backing(&mut s, "docs"), some("pageable", "mixed"), "{damage}\n{}", info(&mut s, "docs"));
        let log = server.log();
        assert!(log.contains("tier cache") && log.contains("docs"), "{damage}: no warning naming the index\n{log}");
        assert_eq!(resp(&mut s, &ask), before, "{damage}: the answers moved");
    }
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
