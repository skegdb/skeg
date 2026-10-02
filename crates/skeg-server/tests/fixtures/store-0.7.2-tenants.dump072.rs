//! What skeg 0.7.2's own code reads from a store, for confirming a fixture.
//! Built as an example inside the v0.7.2 workspace, with its Cargo.lock, so
//! every decoder here is 0.7.2's. Opening writes (the vector index creates
//! its log, the KV store its files): run it on a copy only.
//!
//!   dump072 route <n_shards> <hex key>...      -> route\t<hex key>\t<shard>
//!   dump072 dump <data> <work> <n_shards> <name:dim>...
//!     kv\t<shard>\t<hex key>\t<hex value>         every live record
//!     vec\t<view>\t<shard>\t<name>\t<id>\t<hex>    f32 LE bytes; view =
//!       merged (as opened), base (vectors.bin alone), delta (delta.log
//!       replayed over an empty index made by 0.7.2)
//!   dump072 wal <vindex dir> <dim> <work> <id>...
//!     wal\t<seq>\t<offset>\t<len>\tinsert|delete\t<id>\t<hex vector|->
//!     Every record of the delta log, as 0.7.2 sees it. In a framed log a
//!     record starts where 0.7.2 reports a checksum mismatch when one byte of
//!     it is flipped; in a headerless one (no checksum) a record ends where
//!     replaying one more byte first changes the view. Its content is what
//!     replaying the log up to its end changes,
//!     over a base where every <id> is live with a sentinel vector (so a
//!     delete is visible too). Rows are compared by their bits (+0.0 and
//!     -0.0 differ).
//!
//!     Not a general WAL verifier: it relies on every record changing
//!     exactly one row of the view. A delete of a row already deleted, or an
//!     insert of the vector already there, changes nothing; such a log stops
//!     the dump on that assertion rather than being reported wrongly. It
//!     holds for the history this was written for.
use std::fmt::Write as _;
use std::path::Path;

use skeg_core::vlog::VLog;
use skeg_server::shard::shard_for;
use skeg_vector::{DiskVamanaIndex, QuantKind};

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        let _ = write!(s, "{x:02x}");
    }
    s
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_file() {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

fn rows(view: &str, shard: usize, name: &str, idx: &DiskVamanaIndex) {
    for id in idx.live_ids() {
        let v = idx.get(id).unwrap().expect("a live id has a vector");
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        println!("vec\t{view}\t{shard}\t{name}\t{id}\t{}", hex(&bytes));
    }
}

const WAL_HEADER: &[u8] = b"SKWL\x02";

fn view(dir: &Path) -> std::collections::BTreeMap<u64, Vec<u32>> {
    let idx = DiskVamanaIndex::open(dir).unwrap();
    idx.live_ids()
        .into_iter()
        .map(|id| (id, idx.get(id).unwrap().unwrap().iter().map(|x| x.to_bits()).collect()))
        .collect()
}

fn wal(vdir: &Path, dim: usize, work: &Path, ids: &[u64]) {
    let log = std::fs::read(vdir.join("delta.log")).unwrap();
    let framed = log.starts_with(WAL_HEADER);
    // A base made by 0.7.2 where every id is live with a sentinel vector.
    let base = work.join("sentinel");
    let sentinel = vec![7.0f32; dim];
    {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&base, dim, 64, QuantKind::Int8).unwrap();
        idx.set_auto_flush(false);
        for &id in ids {
            idx.insert(id, &sentinel).unwrap();
        }
        idx.consolidate().unwrap();
    }
    let probe = work.join("probe");
    let reset = |bytes: &[u8]| {
        let _ = std::fs::remove_dir_all(&probe);
        copy_dir(&base, &probe);
        std::fs::write(probe.join("delta.log"), bytes).unwrap();
    };
    reset(WAL_HEADER);
    let before = view(&probe);
    assert_eq!(before.len(), ids.len(), "the sentinel base");
    // Record starts: 0.7.2 names the record whose checksum a flipped byte
    // breaks; without checksums, a record ends where a longer prefix first
    // changes what 0.7.2 replays.
    let mut starts = std::collections::BTreeSet::new();
    if !framed {
        let (mut start, mut seen) = (0, before.clone());
        for end in 1..=log.len() {
            reset(&log[..end]);
            let now = view(&probe);
            if now != seen {
                starts.insert(start);
                (start, seen) = (end, now);
            }
        }
        assert_eq!(start, log.len(), "bytes after the last record 0.7.2 replays");
    }
    for p in (if framed { WAL_HEADER.len() } else { log.len() })..log.len() {
        let mut bad = log.clone();
        bad[p] ^= 0xff;
        reset(&bad);
        if let Err(e) = DiskVamanaIndex::open(&probe) {
            let msg = e.to_string();
            if let Some(at) = msg.strip_prefix("vector WAL checksum mismatch at byte ") {
                starts.insert(WAL_HEADER.len() + at.trim().parse::<usize>().unwrap());
            }
        }
    }
    let starts: Vec<usize> = starts.into_iter().collect();
    let mut prev = before;
    for (seq, &start) in starts.iter().enumerate() {
        let end = starts.get(seq + 1).copied().unwrap_or(log.len());
        reset(&log[..end]);
        let now = view(&probe);
        let changed: Vec<u64> = prev.keys().chain(now.keys()).copied().collect::<std::collections::BTreeSet<_>>()
            .into_iter().filter(|id| prev.get(id) != now.get(id)).collect();
        assert_eq!(changed.len(), 1, "record at {start} changes exactly one row: {changed:?}");
        let id = changed[0];
        match now.get(&id) {
            Some(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                println!("wal\t{seq}\t{start}\t{}\tinsert\t{id}\t{}", end - start, hex(&bytes));
            }
            None => println!("wal\t{seq}\t{start}\t{}\tdelete\t{id}\t-", end - start),
        }
        prev = now;
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "route" => {
            let n: usize = a[2].parse().unwrap();
            for k in &a[3..] {
                println!("route\t{k}\t{}", shard_for(&unhex(k), n));
            }
        }
        "dump" => {
            let (data, work) = (Path::new(&a[2]), Path::new(&a[3]));
            let n: usize = a[4].parse().unwrap();
            for shard in 0..n {
                let sdir = data.join(format!("shard-{shard}"));
                let vlog = VLog::open(&sdir).await.unwrap();
                let mut keys = vlog.keys();
                keys.sort();
                for k in keys {
                    let v = vlog.get(&k).await.unwrap().expect("a listed key has a value");
                    println!("kv\t{shard}\t{}\t{}", hex(&k), hex(&v));
                }
                drop(vlog);
                for spec in &a[5..] {
                    let (name, dim) = spec.rsplit_once(':').unwrap();
                    let dim: usize = dim.parse().unwrap();
                    let vdir = sdir.join(format!("vindex-{name}"));
                    let merged = work.join(format!("{shard}-{name}-merged"));
                    copy_dir(&vdir, &merged);
                    rows("merged", shard, name, &DiskVamanaIndex::open(&merged).unwrap());
                    let base = work.join(format!("{shard}-{name}-base"));
                    copy_dir(&vdir, &base);
                    std::fs::remove_file(base.join("delta.log")).unwrap();
                    rows("base", shard, name, &DiskVamanaIndex::open(&base).unwrap());
                    let delta = work.join(format!("{shard}-{name}-delta"));
                    drop(DiskVamanaIndex::create_empty_with_tier(&delta, dim, 64, QuantKind::Int8).unwrap());
                    std::fs::copy(vdir.join("delta.log"), delta.join("delta.log")).unwrap();
                    rows("delta", shard, name, &DiskVamanaIndex::open(&delta).unwrap());
                }
            }
        }
        "wal" => {
            let ids: Vec<u64> = a[5..].iter().map(|s| s.parse().unwrap()).collect();
            wal(Path::new(&a[2]), a[3].parse().unwrap(), Path::new(&a[4]), &ids);
        }
        other => panic!("unknown mode {other}"),
    }
}
