// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What "ephemeral" has to mean on disk, not just in the catalogue.
//!
//! A flat index is held in RAM and never recorded in the on-disk registry,
//! so after a restart it is gone from every listing. That is the easy half.
//! The half that decides whether `PERSISTENCE ephemeral` is a promise or a
//! label is what it leaves behind: payload index files, blobs, snapshot
//! entries, a `vindex-<name>/` directory. A "gone" index whose bytes are
//! still on the volume is a storage leak with no owner - nothing lists it,
//! so nothing will ever reclaim it - and, for a name that comes back, a
//! source of rows from an index that no longer exists.
//!
//! So every case here asserts absence twice: the index is not there, AND
//! nothing named after it is on the volume.

use bytes::Bytes;
use skeg_server::shard::{Persistence, ShardSet};

/// Every path under `root` whose name mentions `name`, relative to `root`.
/// The whole tree, not one expected directory: the point is to catch an
/// artifact wherever it was left, including somewhere this test does not
/// know to look.
fn artifacts(root: &std::path::Path, name: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path
                .file_name()
                .and_then(|f| f.to_str())
                .is_some_and(|f| f.contains(name))
            {
                found.push(
                    path.strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .into_owned(),
                );
            }
            if path.is_dir() {
                stack.push(path);
            }
        }
    }
    found.sort();
    found
}

/// Rows with payloads, so the payload index has something to persist: an
/// empty index leaves nothing behind for trivial reasons and would prove
/// nothing.
async fn fill(shards: &ShardSet, name: &str, rows: u64) {
    for id in 0..rows {
        shards
            .vset(
                name,
                id,
                vec![id as f32, 1.0, 2.0, 3.0],
                0,
                None,
                Some(Bytes::from(format!("lic=mit rank={id}"))),
            )
            .await
            .expect("vset");
    }
}

/// The restart case: an ephemeral index does not come back, and neither do
/// its bytes.
#[tokio::test]
async fn a_restart_leaves_no_trace_of_an_ephemeral_index() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards
        .vindex_create_with_persistence("cache", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("create");
    fill(&shards, "cache", 64).await;
    // The blobs have to be there BEFORE the restart, or their absence after
    // it proves nothing about cleanup.
    let staged = shards.payload_blobs_held(0, "cache").await.unwrap();
    assert!(staged > 0, "the fixture staged no payload blobs");
    // The snapshot is where a durable index writes itself down. An ephemeral
    // one must survive being asked to.
    shards.write_snapshot_and_payload_indexes().await;
    drop(shards);

    let reopened = ShardSet::open(dir.path(), 1).unwrap();
    let rows = reopened.vindex_list().await.unwrap();
    assert!(
        !rows.iter().any(|r| r.name == "cache"),
        "an ephemeral index came back from a restart: {rows:?}"
    );
    // The payload blobs are KV keys, invisible to every vector-side listing:
    // an index nothing names any more would leak them silently.
    assert_eq!(
        reopened.payload_blobs_held(0, "cache").await.unwrap(),
        0,
        "the ephemeral index's payload blobs outlived it"
    );
    drop(reopened);

    let left = artifacts(dir.path(), "cache");
    assert!(
        left.is_empty(),
        "the ephemeral index left {} artifact(s) behind: {left:?}",
        left.len()
    );
}

/// The counterexample to the cleanup above: a DURABLE index and its files
/// must come back. A sweep that cannot tell the two apart would pass the
/// test before this one by deleting the store.
#[tokio::test]
async fn a_restart_keeps_a_durable_index_and_its_files() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards
        .vindex_create_with_persistence("kept", 4, 1, 1, Persistence::Durable)
        .await
        .expect("create");
    fill(&shards, "kept", 64).await;
    shards.write_snapshot_and_payload_indexes().await;
    let before = artifacts(dir.path(), "kept");
    // The path, not just the name: a durable index's payload index is a
    // warm-start cache for the NEXT open, so it has to be where the next
    // open looks. Written to scratch it would be swept before anything
    // could read it, and every restart would pay the rebuild instead.
    let durable = dir
        .path()
        .join("shard-0")
        .join("vindex-kept")
        .join("payload.idx");
    assert!(
        durable.is_file(),
        "a durable index's payload index is not where a restart reads it: {before:?}"
    );
    drop(shards);

    let reopened = ShardSet::open(dir.path(), 1).unwrap();
    let rows = reopened.vindex_list().await.unwrap();
    assert!(
        rows.iter().any(|r| r.name == "kept"),
        "a durable index did not come back: {rows:?}"
    );
    assert_eq!(
        reopened.payload_blobs_held(0, "kept").await.unwrap(),
        64,
        "a durable index lost the payload blobs of its live rows"
    );
    drop(reopened);
    assert!(
        durable.is_file(),
        "the restart removed the durable index's payload index"
    );
    assert_eq!(
        artifacts(dir.path(), "kept"),
        before,
        "the restart removed files belonging to a durable index"
    );
}

/// Serve mode opens the same store and must not write to it. An orphan is
/// reported by being left alone: a read-only process that quietly deleted
/// directories would be mutating a store another process may own.
#[tokio::test]
async fn a_read_only_open_removes_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards
        .vindex_create_with_persistence("leftover", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("create");
    fill(&shards, "leftover", 8).await;
    shards.write_snapshot_and_payload_indexes().await;
    drop(shards);
    let orphan = artifacts(dir.path(), "leftover");
    assert!(!orphan.is_empty(), "the fixture left nothing to protect");

    let serve = ShardSet::open_mode(dir.path(), 1, true, skeg_vector::QuantKind::Int8).unwrap();
    drop(serve);
    assert_eq!(
        artifacts(dir.path(), "leftover"),
        orphan,
        "a read-only open wrote to the store"
    );
}

/// DROP frees the name, and a CREATE that reuses it gets an index, not the
/// previous one's remains. Three things have to be true at once: no bytes
/// left from the dead index, a generation that is not the dead one's, and a
/// filtered search that cannot see a row that no longer exists.
#[tokio::test]
async fn a_dropped_ephemeral_index_hands_its_successor_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards
        .vindex_create_with_persistence("reused", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("create");
    fill(&shards, "reused", 32).await;
    // The scratch file has to exist before the drop, or its absence after
    // proves nothing.
    shards.write_snapshot_and_payload_indexes().await;
    let before = artifacts(dir.path(), "reused");
    assert!(!before.is_empty(), "the fixture wrote no payload index");
    let dead = shards
        .vindex_info_scoped("reused")
        .await
        .unwrap()
        .expect("the index exists")
        .generation;

    shards.vindex_drop("reused", 0).await.expect("drop");
    assert_eq!(
        artifacts(dir.path(), "reused"),
        Vec::<String>::new(),
        "the drop left the dead index's files behind"
    );
    assert_eq!(
        shards.payload_blobs_held(0, "reused").await.unwrap(),
        0,
        "the drop left the dead index's payload blobs behind"
    );

    shards
        .vindex_create_with_persistence("reused", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("recreate");
    let fresh = shards
        .vindex_info_scoped("reused")
        .await
        .unwrap()
        .expect("the new index exists");
    assert_ne!(
        fresh.generation, dead,
        "the recreated index inherited the dead one's generation, so a stale \
         file written under it would be accepted as its own"
    );
    assert_eq!(fresh.count, 0, "the recreated index inherited rows");

    // The question a stale posting file would answer wrongly: the old index
    // had 32 rows under `lic=mit`, the new one has none.
    let hits = shards
        .vsearch(
            "reused",
            vec![1.0, 1.0, 2.0, 3.0],
            10,
            0,
            0,
            false,
            Some(skeg_server::payload::parse_filter("lic = mit").unwrap()),
        )
        .await
        .expect("search");
    assert!(
        hits.is_empty(),
        "a filtered search on the new index answered with the dead one's rows: {hits:?}"
    );
}

/// Scratch is per shard, not per tenant.  Its cleanup must nevertheless be
/// exact because two authenticated tenants may choose the same public index
/// name.  This exercises the real scoped keys which reach both the payload
/// file names and the blob keys: an EPHEMERAL Flat index must disappear on a
/// writable restart without taking a DURABLE Disk sibling with it.
#[tokio::test]
async fn a_restart_sweeps_only_the_ephemeral_tenants_same_named_scratch() {
    const EPHEMERAL_TENANT: u128 = 41;
    const DURABLE_TENANT: u128 = 42;
    let dir = tempfile::TempDir::new().unwrap();
    let ephemeral = format!("{EPHEMERAL_TENANT:032x}::shared");
    let durable = format!("{DURABLE_TENANT:032x}::shared");

    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards
        .vindex_create_scoped_with_l(&ephemeral, 4, 0, 0, Persistence::Ephemeral, None)
        .await
        .expect("create ephemeral flat index");
    shards
        .vindex_create_scoped_with_l(&durable, 4, 1, 1, Persistence::Durable, None)
        .await
        .expect("create durable disk index");

    for id in 0..16 {
        shards
            .vset(
                &ephemeral,
                id,
                vec![id as f32, 1.0, 2.0, 3.0],
                EPHEMERAL_TENANT,
                None,
                Some(Bytes::from(format!("tenant=ephemeral id={id}"))),
            )
            .await
            .expect("write ephemeral row");
        shards
            .vset(
                &durable,
                id,
                vec![id as f32, 1.0, 2.0, 3.0],
                DURABLE_TENANT,
                None,
                Some(Bytes::from(format!("tenant=durable id={id}"))),
            )
            .await
            .expect("write durable row");
    }
    shards.write_snapshot_and_payload_indexes().await;

    let shard = dir.path().join("shard-0");
    let ephemeral_file = shard.join("scratch").join(format!("vindex-{ephemeral}"));
    let durable_file = shard.join(format!("vindex-{durable}")).join("payload.idx");
    assert!(ephemeral_file.is_dir(), "fixture did not create scratch");
    assert!(
        durable_file.is_file(),
        "fixture did not create durable payload index"
    );
    drop(shards);

    let reopened = ShardSet::open(dir.path(), 1).expect("writable restart");
    let names: Vec<_> = reopened
        .vindex_list()
        .await
        .expect("list")
        .into_iter()
        .map(|row| row.name)
        .collect();
    assert!(
        !names.contains(&ephemeral),
        "the ephemeral tenant was recovered: {names:?}"
    );
    assert!(
        names.contains(&durable),
        "scratch cleanup removed the durable tenant: {names:?}"
    );
    assert_eq!(
        reopened
            .payload_blobs_held(EPHEMERAL_TENANT, &ephemeral)
            .await
            .expect("count ephemeral blobs"),
        0,
        "orphaned ephemeral blobs survived restart"
    );
    assert_eq!(
        reopened
            .payload_blobs_held(DURABLE_TENANT, &durable)
            .await
            .expect("count durable blobs"),
        16,
        "restart swept blobs belonging to the durable tenant"
    );
    assert!(
        reopened
            .vget(&durable, 7)
            .await
            .expect("durable get")
            .is_some(),
        "the durable sibling was not readable after restart"
    );
    drop(reopened);

    assert!(
        !ephemeral_file.exists(),
        "the previous process's scratch directory survived restart"
    );
    assert!(
        durable_file.is_file(),
        "scratch cleanup deleted the durable payload index"
    );
}

/// A DROP receives a tenant-scoped identity.  It must remove both roots of
/// that identity, never the whole shard scratch root: another tenant may have
/// an equally named Flat index whose warm payload file is still in use.
#[tokio::test]
async fn a_flat_drop_removes_only_its_tenants_same_named_scratch() {
    const LEFT: u128 = 71;
    const RIGHT: u128 = 72;
    let dir = tempfile::TempDir::new().unwrap();
    let left = format!("{LEFT:032x}::shared");
    let right = format!("{RIGHT:032x}::shared");
    let shards = ShardSet::open(dir.path(), 1).unwrap();

    for (tenant, name) in [(LEFT, &left), (RIGHT, &right)] {
        shards
            .vindex_create_scoped_with_l(name, 4, 0, 0, Persistence::Ephemeral, None)
            .await
            .expect("create flat index");
        for id in 0..12 {
            shards
                .vset(
                    name,
                    id,
                    vec![id as f32, 1.0, 2.0, 3.0],
                    tenant,
                    None,
                    Some(Bytes::from(format!("tenant={tenant} id={id}"))),
                )
                .await
                .expect("write row");
        }
    }
    shards.write_snapshot_and_payload_indexes().await;
    let shard = dir.path().join("shard-0");
    let left_scratch = shard.join("scratch").join(format!("vindex-{left}"));
    let right_scratch = shard.join("scratch").join(format!("vindex-{right}"));
    assert!(
        left_scratch.is_dir() && right_scratch.is_dir(),
        "fixture needs both scratch roots"
    );

    shards.vindex_drop(&left, LEFT).await.expect("drop left");
    assert!(!left_scratch.exists(), "DROP left its own scratch behind");
    assert!(
        right_scratch.is_dir(),
        "DROP removed the other tenant's same-named scratch"
    );
    assert_eq!(
        shards.payload_blobs_held(LEFT, &left).await.unwrap(),
        0,
        "DROP left its own payload blobs"
    );
    assert_eq!(
        shards.payload_blobs_held(RIGHT, &right).await.unwrap(),
        12,
        "DROP swept the other tenant's payload blobs"
    );
    assert!(
        shards.vget(&right, 7).await.unwrap().is_some(),
        "DROP removed the other tenant's rows"
    );
}

// ---------------------------------------------------- the real process

/// A child that dies with the test, PASS OR FAIL.
///
/// Without this a failing assertion leaves the server running: the harness
/// unwinds, nobody calls `kill`, and the process keeps its shards and its
/// memory. The next run then competes with it for the machine, starts
/// slower, and is likelier to miss its own deadline - which leaves another
/// orphan. One red test becomes a run of them, and the cause looks like
/// flakiness rather than a test that does not clean up after itself.
struct KillOnDrop(std::process::Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Start the real `skeg` binary on `dir` and return it with the address it
/// says it bound. The gate is the line the server prints when it is
/// listening, not a sleep: the readiness barrier means "listening" is also
/// "recovered", which is the state under test here.
fn spawn_server(dir: &std::path::Path) -> (KillOnDrop, String) {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_skeg"));
    cmd.arg("--addr")
        .arg("127.0.0.1:0")
        .arg("--data-dir")
        .arg(dir)
        // The fixture's store is one shard; the binary would otherwise open
        // as many as this machine has cores, and the layout manifest refuses
        // that disagreement - correctly, which is why it is said here.
        .env("SKEG_SHARDS", "1");
    wait_for_listening(cmd, std::time::Duration::from_secs(60))
}

/// Spawn `cmd` and return it once it says what it bound, or panic.
///
/// The guard is taken on the line after `spawn`, BEFORE anything that can
/// fail. Everything below - the deadline, the child exiting early, a reader
/// that will not read - unwinds through it, so no path out of this function
/// leaves the process running. Wrapping only the success path would protect
/// the one case that needs no protection.
fn wait_for_listening(
    mut cmd: std::process::Command,
    budget: std::time::Duration,
) -> (KillOnDrop, String) {
    use std::io::Read;
    let child = cmd
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut guard = KillOnDrop(child);
    let mut out = guard.0.stdout.take().expect("stdout");
    let mut err = guard.0.stderr.take().expect("stderr");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let tx2 = tx.clone();
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut acc = String::new();
        while let Ok(n) = out.read(&mut buf) {
            if n == 0 {
                break;
            }
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
            if tx2.send(acc.clone()).is_err() {
                break;
            }
        }
    });
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut acc = String::new();
        while let Ok(n) = err.read(&mut buf) {
            if n == 0 {
                break;
            }
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
            if tx.send(acc.clone()).is_err() {
                break;
            }
        }
    });
    let deadline = std::time::Instant::now() + budget;
    let mut seen = String::new();
    loop {
        assert!(
            std::time::Instant::now() < deadline,
            "the server never said it was listening; output: {seen}"
        );
        if let Ok(acc) = rx.recv_timeout(std::time::Duration::from_millis(200)) {
            seen = acc;
            if let Some(rest) = seen.split("listening on ").nth(1)
                && let Some(addr) = rest.split_whitespace().next()
            {
                let addr = addr.to_owned();
                return (guard, addr);
            }
        }
        if let Some(status) = guard.0.try_wait().expect("try_wait") {
            panic!("the server exited before listening ({status:?}); output: {seen}");
        }
    }
}

/// One RESP3 command, one reply, as the bytes it actually carried.
fn ask_bytes(addr: &str, args: &[&str]) -> Vec<u8> {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(addr).expect("connect");
    s.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend_from_slice(format!("${}\r\n{a}\r\n", a.len()).as_bytes());
    }
    s.write_all(&out).expect("write");
    let line = |s: &mut std::net::TcpStream| {
        let mut buf = Vec::new();
        loop {
            let mut b = [0u8; 1];
            match s.read(&mut b) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    buf.push(b[0]);
                    if buf.ends_with(b"\r\n") {
                        break;
                    }
                }
            }
        }
        String::from_utf8_lossy(&buf).trim_end().to_owned()
    };
    let head = line(&mut s);
    // A bulk's first line is its LENGTH. Returning that and asserting on it
    // would make every "the listing does not mention X" pass without ever
    // reading the listing.
    let Some(n) = head.strip_prefix('$').and_then(|n| n.parse::<usize>().ok()) else {
        return head.into_bytes();
    };
    let mut body = vec![0u8; n + 2];
    s.read_exact(&mut body).expect("bulk body");
    body.truncate(n);
    body
}

/// [`ask_bytes`] for a reply that is text. A vector comes back as raw f32
/// bytes, which is why the two are separate: reading those through a lossy
/// string turns every invalid byte into a three-byte replacement character,
/// and an assertion on the length then measures the conversion.
fn ask(addr: &str, args: &[&str]) -> String {
    String::from_utf8_lossy(&ask_bytes(addr, args)).into_owned()
}

/// Environment variable naming the store the helper role must open. Its
/// presence is what tells a test binary it was re-executed as the helper
/// rather than run as part of the suite.
const HELPER_DIR: &str = "SKEG_FLAT_CRASH_HELPER_DIR";

/// The HELPER ROLE, not an assertion: re-executed as its own process by
/// [`a_process_killed_while_owning_its_scratch_leaves_it_for_the_next_one`],
/// which is the only caller that sets `HELPER_DIR`. In the ordinary suite
/// the variable is absent and this returns immediately.
///
/// It opens the real store, creates both kinds of index, writes rows through
/// the ordinary path and runs the production snapshot - so the scratch on
/// disk when it dies is scratch THIS LIVE PROCESS wrote and still owns. Then
/// it says so and waits to be killed: no shutdown, no destructor, nothing
/// that could tidy up on the way out.
#[tokio::test]
async fn flat_crash_helper_role() {
    let Ok(dir) = std::env::var(HELPER_DIR) else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let shards = ShardSet::open(&dir, 1).unwrap();
    shards
        .vindex_create_with_persistence("cache", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("create ephemeral");
    shards
        .vindex_create_with_persistence("kept", 4, 1, 1, Persistence::Durable)
        .await
        .expect("create durable");
    fill(&shards, "cache", 32).await;
    fill(&shards, "kept", 32).await;
    shards.write_snapshot_and_payload_indexes().await;
    assert!(
        !artifacts(&dir, "cache").is_empty(),
        "the helper died owning no scratch, so killing it would prove nothing"
    );
    println!("HELPER-OWNS-SCRATCH");
    use std::io::Write;
    std::io::stdout().flush().expect("flush");
    // Killed from the outside. A helper that reached this line and exited on
    // its own would be a clean shutdown wearing a crash's name, so the wait
    // is unbounded on purpose: the parent's kill is the only way out.
    loop {
        std::thread::park();
    }
}

/// The crash gate: the process that OWNS the scratch is the one that dies.
///
/// A store handed from one process to another proves that a new process
/// consumes scratch it found; it does not prove what a crash leaves. Here
/// the helper holds the store open, with its scratch written and its own
/// destructors pending, until SIGKILL takes it - and what the next process
/// finds is what a real crash left.
#[tokio::test]
async fn a_process_killed_while_owning_its_scratch_leaves_it_for_the_next_one() {
    use std::io::Read;
    let dir = tempfile::TempDir::new().unwrap();
    let mut helper = KillOnDrop(
        std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", "flat_crash_helper_role", "--nocapture"])
            .env(HELPER_DIR, dir.path())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn the helper role"),
    );
    let mut out = helper.0.stdout.take().expect("helper stdout");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut acc = String::new();
        let mut buf = [0u8; 4096];
        while let Ok(n) = out.read(&mut buf) {
            if n == 0 {
                break;
            }
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
            if tx.send(acc.clone()).is_err() {
                break;
            }
        }
    });
    // Readiness is the helper's own word that it wrote scratch and owns it:
    // a gate on the state under test, not a sleep.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let mut seen = String::new();
    while !seen.contains("HELPER-OWNS-SCRATCH") {
        assert!(
            std::time::Instant::now() < deadline,
            "the helper never took ownership of a scratch; output: {seen}"
        );
        if let Ok(acc) = rx.recv_timeout(std::time::Duration::from_millis(200)) {
            seen = acc;
        }
        if let Some(status) = helper.0.try_wait().expect("try_wait") {
            panic!("the helper exited before owning scratch ({status:?}); output: {seen}");
        }
    }

    helper.0.kill().expect("kill the owner");
    let status = helper.0.wait().expect("wait");
    assert!(!status.success(), "the helper exited cleanly, not killed");
    // What a crash leaves: nobody ran a destructor, so the scratch is still
    // there. If this were empty the rest of the test would be vacuous.
    assert!(
        !artifacts(dir.path(), "cache").is_empty(),
        "the killed owner's scratch vanished without a process to remove it"
    );

    let (_server, addr) = spawn_server(dir.path());
    let listing = ask(&addr, &["SKEG.VINDEX.LIST"]);
    assert!(
        listing.contains("name=kept"),
        "the durable index did not survive the crash: {listing}"
    );
    assert!(
        !listing.contains("name=cache"),
        "the ephemeral index of a crashed process came back: {listing}"
    );
    assert_eq!(
        artifacts(dir.path(), "cache"),
        Vec::<String>::new(),
        "the crashed process's scratch outlived it"
    );
    // Not the listing, and not a file that exists: a row read back. A sweep
    // that took the durable root with it would still list the index and
    // still leave a directory - and answer nothing here.
    let vector = ask_bytes(&addr, &["SKEG.VGET", "kept", "7"]);
    let want: Vec<u8> = [7.0f32, 1.0, 2.0, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(
        vector, want,
        "a durable row did not survive the crash: VGET answered {vector:?}"
    );
}

/// Scratch that will not delete does NOT hold the store closed.
///
/// The choice this pins down: an open that cannot remove scratch goes on and
/// says so, rather than refusing a store whose durable data is intact. Bytes
/// that by definition carry nothing must not cost availability - the same
/// trade `remove_vindex_dir` already makes for an orphan directory - and
/// nothing can read what is left anyway: the file is stamped with a log
/// position and a generation no later index has, so `DiskPostings::open`
/// refuses it.
///
/// What an operator is owed is the truth: the counter says disk is owed
/// back, and the ephemeral index is still gone from every listing.
#[tokio::test]
async fn an_unremovable_scratch_does_not_hold_the_store_closed() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::TempDir::new().unwrap();
    {
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards
            .vindex_create_with_persistence("cache", 4, 0, 0, Persistence::Ephemeral)
            .await
            .expect("create ephemeral");
        shards
            .vindex_create_with_persistence("kept", 4, 1, 1, Persistence::Durable)
            .await
            .expect("create durable");
        fill(&shards, "cache", 16).await;
        fill(&shards, "kept", 16).await;
        shards.write_snapshot_and_payload_indexes().await;
        shards.shutdown().await.expect("shutdown");
    }
    let scratch = dir.path().join("shard-0").join("scratch");
    assert!(scratch.is_dir(), "the fixture wrote no scratch to protect");
    // A directory without write permission cannot have its entries unlinked,
    // which is what a permission error on the real path looks like.
    let restore = std::fs::metadata(&scratch).unwrap().permissions();
    std::fs::set_permissions(&scratch, std::fs::Permissions::from_mode(0o500)).unwrap();

    // The counter is what an operator sees instead of a refused open, so it
    // is part of the behaviour, not decoration: read as a delta because the
    // counters are process-wide and this binary runs other tests.
    let before = skeg_telemetry::counter_value(skeg_telemetry::Counter::ScratchNotRemovedAtOpen);
    let fresh_file = scratch.join("vindex-fresh").join("payload.idx");
    let writes_failed =
        skeg_telemetry::counter_value(skeg_telemetry::Counter::PayloadIndexWriteFailures);
    let opened = ShardSet::open(dir.path(), 1);
    let outcome = opened.map(|shards| async move {
        let rows = shards.vindex_list().await.unwrap();
        let listed = rows.iter().any(|r| r.name == "cache");
        let durable = rows.iter().any(|r| r.name == "kept");
        // What an operator is left with while the permissions stay wrong: a
        // new ephemeral index still serves - its rows are in RAM and its
        // blobs are KV keys, neither of which goes through scratch - but its
        // payload index cannot be written, so the snapshot keeps failing and
        // the heap the fold would have released stays held. Exercised rather
        // than asserted in prose, because a documented consequence nobody
        // runs is the kind that quietly stops being true.
        shards
            .vindex_create_with_persistence("fresh", 4, 0, 0, Persistence::Ephemeral)
            .await
            .expect("an unwritable scratch must not refuse a create");
        shards
            .vset(
                "fresh",
                1,
                vec![1.0, 2.0, 3.0, 4.0],
                0,
                None,
                Some(bytes::Bytes::from_static(b"lic=mit")),
            )
            .await
            .expect("an unwritable scratch must not refuse a write");
        // Does not panic, does not hang, and writes nothing it cannot write
        // - observed, not inferred from the absence of a crash.
        shards.write_snapshot_and_payload_indexes().await;
        assert!(
            !fresh_file.exists(),
            "the snapshot wrote into a directory it was denied: {}",
            fresh_file.display()
        );
        // The difference between "the write was refused" and "nothing was
        // ever attempted": an absent file alone cannot tell them apart, and
        // a regression that skipped ephemeral persistence altogether would
        // leave this test green while the documented failure stopped being
        // what happens.
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::PayloadIndexWriteFailures)
                > writes_failed,
            "the snapshot did not even try to write the ephemeral payload index"
        );
        let hits = shards
            .vsearch("fresh", vec![1.0, 2.0, 3.0, 4.0], 1, 0, 0, false, None)
            .await
            .expect("the index still answers");
        assert_eq!(hits.len(), 1, "a served index lost its row");
        shards.shutdown().await.expect("shutdown");
        let ticks = skeg_telemetry::counter_value(skeg_telemetry::Counter::ScratchNotRemovedAtOpen)
            - before;
        (listed, durable, ticks)
    });
    // Permissions back before any assertion: a failure here must not leave a
    // directory the harness cannot clean up.
    let result = match outcome {
        Ok(fut) => Ok(fut.await),
        Err(e) => Err(e),
    };
    std::fs::set_permissions(&scratch, restore).unwrap();

    let (listed, durable, ticks) = result.expect("an unremovable scratch must not refuse the open");
    assert!(
        !listed,
        "the ephemeral index came back because its scratch could not be removed"
    );
    assert!(durable, "the durable index did not survive the open");
    assert!(
        scratch.is_dir(),
        "the fixture did not actually prevent the removal, so nothing was tested"
    );
    assert!(
        ticks >= 1,
        "the open said nothing an operator can see: the counter did not move"
    );
}

/// The promise the fail-open policy rests on, exercised rather than
/// asserted: a scratch file the sweep could not remove is not adoptable by
/// the index that reuses the name.
///
/// Left as the only test of the policy, "the open still works" would be a
/// claim about availability with nothing said about safety. What makes the
/// trade sound is that the file names the incarnation it belongs to: the
/// same file that opens under its own generation is refused under the
/// successor's, so a new index rebuilds from the log instead of serving the
/// dead one's postings.
#[tokio::test]
async fn a_surviving_scratch_file_is_not_adoptable_by_the_next_incarnation() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards
        .vindex_create_with_persistence("reused", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("create");
    fill(&shards, "reused", 32).await;
    shards.write_snapshot_and_payload_indexes().await;
    let old_generation = shards
        .vindex_info_scoped("reused")
        .await
        .unwrap()
        .expect("the index exists")
        .generation;
    let scratch = dir
        .path()
        .join("shard-0")
        .join("scratch")
        .join("vindex-reused");
    assert!(
        scratch.join("payload.idx").is_file(),
        "the fixture wrote no scratch file to test"
    );
    let snap = skeg_core::snapshot::read(&dir.path().join("shard-0")).expect("a log snapshot");
    let stamp = (u64::from(snap.hwm), snap.hwm_offset);

    // Under its own incarnation the file is good: without this the refusal
    // below could be a corrupt file, a wrong stamp, or a bug in the fixture.
    assert!(
        skeg_server::payload_disk::DiskPostings::open(&scratch, stamp, old_generation).is_some(),
        "the file does not open under the generation that wrote it, so a \
         refusal under another one proves nothing"
    );

    // The successor: same name, new incarnation. The drop removes scratch,
    // so the survivor is put back BYTE FOR BYTE - a re-created empty
    // directory would make the refusal below mean "there was no file",
    // which is not what this test is about.
    let survivor = std::fs::read(scratch.join("payload.idx")).expect("read the survivor");
    shards.vindex_drop("reused", 0).await.expect("drop");
    std::fs::create_dir_all(&scratch).expect("re-create the survivor's directory");
    std::fs::write(scratch.join("payload.idx"), &survivor).expect("restore the survivor");
    shards
        .vindex_create_with_persistence("reused", 4, 0, 0, Persistence::Ephemeral)
        .await
        .expect("recreate");
    let new_generation = shards
        .vindex_info_scoped("reused")
        .await
        .unwrap()
        .expect("the new index exists")
        .generation;
    assert_ne!(
        new_generation, old_generation,
        "the fixture reused an incarnation"
    );
    assert_eq!(
        std::fs::read(scratch.join("payload.idx")).expect("the survivor is still there"),
        survivor,
        "the survivor was not the file the refusal is about"
    );
    assert!(
        skeg_server::payload_disk::DiskPostings::open(&scratch, stamp, new_generation).is_none(),
        "the successor adopted the dead index's postings"
    );
}

/// The FAILURE path of the spawn helper leaves no process behind.
///
/// Every test above depends on this: a run that fails must not hand the next
/// one a machine with a server still on it. The helper's guard therefore has
/// to be in place before anything that can panic, and the way to know it is
/// to make the wait fail on purpose and then look for the process.
#[test]
fn a_spawn_that_never_sees_its_address_still_kills_the_child() {
    let dir = tempfile::TempDir::new().unwrap();
    let pidfile = dir.path().join("pid");
    // A child that prints nothing and outlives any deadline. Its own pid,
    // written by itself: the panic carries no value out, so the only way to
    // ask "is it still running" afterwards is to have its number on disk.
    let mut cmd = std::process::Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(format!("echo $$ > {}; exec sleep 600", pidfile.display()));

    // The panic below is expected and will print its message. It is left to
    // print: the hook is process-wide, so silencing it would reach into
    // whatever else the harness is running at the same time - a real
    // interference, traded for cosmetic output. Noise is the cheaper half.
    //
    // `Command` is not `UnwindSafe` on its own; nothing here is read after
    // the unwind except the pid on disk.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        wait_for_listening(cmd, std::time::Duration::from_secs(2))
    }));
    assert!(
        outcome.is_err(),
        "a child that never announces an address must not be reported as ready"
    );

    let pid: i32 = std::fs::read_to_string(&pidfile)
        .expect("the child wrote its pid")
        .trim()
        .parse()
        .expect("a pid");
    // The guard kills AND waits, so by the time the unwind is over the
    // process is reaped: signal 0 finds nothing to signal.
    let alive = unsafe { libc::kill(pid, 0) } == 0;
    assert!(
        !alive,
        "the failing spawn left pid {pid} running - the next test inherits it"
    );
}
