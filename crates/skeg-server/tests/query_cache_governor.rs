// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The query caches of every index, shard and segment share one process
//! budget, on the real binary: `SKEG_RERANK_CACHE_MB` names a total for the
//! process, not an allowance per segment.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;

const DIM: usize = 256;
/// Rows per index: more than one mebibyte of cached rows at `DIM`.
const ROWS: u64 = 1_500;
const INDEXES: usize = 4;
const BUDGET_MIB: u64 = 1;

struct KillOnDrop(std::process::Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The real `skeg` binary on `dir`, once it says where it listens.
fn spawn(dir: &std::path::Path, env: &[(&str, &str)]) -> (KillOnDrop, String) {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_skeg"));
    cmd.arg("--addr")
        .arg("127.0.0.1:0")
        .arg("--data-dir")
        .arg(dir)
        .env("SKEG_SHARDS", "1")
        .env_remove("SKEG_RERANK_CACHE_MB")
        .env_remove("SKEG_QUERY_CACHE_BYTES")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut guard = KillOnDrop(cmd.spawn().expect("spawn"));
    let out = guard.0.stdout.take().expect("stdout");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(out).lines() {
            let Ok(line) = line else { break };
            if let Some(rest) = line.split("listening on ").nth(1)
                && let Some(addr) = rest.split_whitespace().next()
            {
                let _ = tx.send(addr.to_owned());
            }
        }
    });
    let addr = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the server never said it was listening");
    (guard, addr)
}

fn command(args: &[&[u8]]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend_from_slice(format!("${}\r\n", a.len()).as_bytes());
        out.extend_from_slice(a);
        out.extend_from_slice(b"\r\n");
    }
    out
}

/// One whole RESP3 reply, as text; errors panic with the command's name.
fn reply(r: &mut BufReader<TcpStream>, what: &str) -> String {
    let mut head = String::new();
    r.read_line(&mut head).expect("reply");
    let head = head.trim_end().to_owned();
    let (kind, rest) = head.split_at(1);
    match kind {
        "-" | "!" => panic!("{what}: {head}"),
        "$" | "=" | "(" => {
            let n: i64 = rest.parse().expect("length");
            if n < 0 {
                return String::new();
            }
            let mut body = vec![0u8; n as usize + 2];
            std::io::Read::read_exact(r, &mut body).expect("bulk");
            String::from_utf8_lossy(&body[..n as usize]).into_owned()
        }
        "*" | "~" | ">" => (0..rest.parse::<usize>().expect("count"))
            .map(|_| reply(r, what))
            .collect::<Vec<_>>()
            .join(" "),
        "%" | "|" => (0..2 * rest.parse::<usize>().expect("count"))
            .map(|_| reply(r, what))
            .collect::<Vec<_>>()
            .join(" "),
        _ => rest.to_owned(),
    }
}

fn vector(seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .flat_map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_le_bytes()
        })
        .collect()
}

/// The value after `field` in a flattened `SKEG.VINDEX.INFO` reply.
fn field(info: &str, field: &str) -> u64 {
    let mut words = info.split(' ');
    words
        .by_ref()
        .find(|w| *w == field)
        .and_then(|_| words.next()?.parse().ok())
        .unwrap_or_else(|| panic!("{field} not in the INFO reply: {info}"))
}

/// Several indexes, each with a base segment whose rows alone would fill the
/// budget, searched until every cache has had the chance to fill. What the
/// caches hold together stays within the one process budget.
#[test]
fn query_caches_share_one_process_budget() {
    let dir = tempfile::TempDir::new().unwrap();
    let mib = BUDGET_MIB.to_string();
    let (_server, addr) = spawn(
        dir.path(),
        &[("SKEG_RERANK_CACHE_MB", &mib), ("SKEG_ENTRY_CACHE", "0")],
    );
    let s = TcpStream::connect(&addr).expect("connect");
    let mut w = s.try_clone().unwrap();
    let mut r = BufReader::new(s);
    for i in 0..INDEXES {
        let name = format!("q{i}");
        w.write_all(&command(&[
            b"SKEG.VINDEX.CREATE",
            name.as_bytes(),
            DIM.to_string().as_bytes(),
            b"KIND",
            b"tq2",
            b"BACKEND",
            b"disk",
        ]))
        .unwrap();
        reply(&mut r, "create");
        for id in 0..ROWS {
            w.write_all(&command(&[
                b"SKEG.VSET",
                name.as_bytes(),
                id.to_string().as_bytes(),
                &vector(id * 7 + i as u64),
            ]))
            .unwrap();
        }
        for _ in 0..ROWS {
            reply(&mut r, "vset");
        }
        w.write_all(&command(&[b"SKEG.VINDEX.CONSOLIDATE", name.as_bytes()]))
            .unwrap();
        reply(&mut r, "consolidate");
    }
    for round in 0..200u64 {
        for i in 0..INDEXES {
            let name = format!("q{i}");
            w.write_all(&command(&[
                b"SKEG.VSEARCH",
                name.as_bytes(),
                b"10",
                b"64",
                &vector(1_000_000 + round),
            ]))
            .unwrap();
            reply(&mut r, "vsearch");
        }
    }
    let mut held = 0;
    for i in 0..INDEXES {
        w.write_all(&command(&[b"SKEG.VINDEX.INFO", format!("q{i}").as_bytes()]))
            .unwrap();
        held += field(&reply(&mut r, "info"), "query_cache_bytes");
    }
    // A budget nothing reached proves nothing: the caches must have filled
    // past half of it.
    assert!(
        held > (BUDGET_MIB << 20) / 2,
        "the caches held only {held} bytes"
    );
    assert!(
        held <= BUDGET_MIB << 20,
        "query caches hold {held} bytes over a {}-byte process budget",
        BUDGET_MIB << 20
    );
}
