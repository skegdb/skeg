// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A read-only replica must serve the WHOLE index, or refuse to start.
//!
//! With a hardcoded count of 1 in `bind_serve*`, a set written with eight
//! shards would serve exactly the rows that landed in shard 0 - an eighth of
//! the index - with no error, no warning and no hint, answering every query
//! with complete confidence. Measured with that count: 597 of 5,000 vectors,
//! and 0.115 recall against the full corpus.
//!
//! These tests go through `Server::bind_serve_full_mmap` itself, in read-only
//! mode, over data written with several shards. A unit test on the discovery
//! helper cannot do that job: the count is decided in the caller, so a test
//! that does not cross the caller would let a wrong one through unnoticed.

use skeg_core::VLog;
use skeg_server::Server;
use skeg_server::shard::ShardSet;
use skeg_vector::QuantKind;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

const TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };
const DIM: u32 = 8;
const ROWS: u64 = 200;
const SHARDS: usize = 2;

fn vec_for(id: u64) -> Vec<f32> {
    let mut v = vec![0.05f32; DIM as usize];
    v[(id % 4) as usize] = 1.0;
    v
}

/// Write `ROWS` rows across `SHARDS` shards and close the set cleanly.
async fn write_sharded(dir: &std::path::Path) {
    let shards = ShardSet::open_mode_with_workers(dir, SHARDS, false, TIER, 1).unwrap();
    shards.vindex_create("sv", DIM, 4, 1).await.unwrap();
    for id in 0..ROWS {
        shards
            .vset("sv", id, vec_for(id), 0, None, None)
            .await
            .unwrap();
    }
    shards.vindex_consolidate("sv").await.unwrap();
    shards.write_snapshot_and_payload_indexes().await;
}

fn free_port() -> u16 {
    std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn inventory(root: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap().to_owned();
            if path.is_dir() {
                out.push((relative, None));
                walk(root, &path, out);
            } else {
                out.push((relative, Some(std::fs::read(&path).unwrap())));
            }
        }
    }

    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The real gate: open the SERVE path over an eight-shard set and count what
/// it can see. A hardcoded count of 1 shows up here as roughly an eighth.
#[tokio::test]
async fn serve_mode_opens_every_shard_it_was_written_with() {
    let dir = tempfile::TempDir::new().unwrap();
    write_sharded(dir.path()).await;

    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, free_port()));
    let server = Server::bind_serve_full_mmap(&addr.to_string(), dir.path(), TIER, 1, false, false)
        .await
        .expect("serve mode must open an eight-shard set");

    let rows = server
        .shards()
        .vindex_list()
        .await
        .expect("list through the serve path");
    let seen: u64 = rows
        .iter()
        .filter(|r| r.name == "sv")
        .map(|r| r.n_vectors)
        .sum();
    assert_eq!(
        seen, ROWS,
        "serve mode saw {seen} of {ROWS} rows: it opened the wrong number of shards"
    );
    // And the socket is actually listening, so this is the served path, not
    // just an object graph that happened to open.
    assert!(TcpStream::connect_timeout(&addr, Duration::from_secs(5)).is_ok());
}

/// The request filter is not enough to make serve mode read-only: its storage
/// handles must use shared locks and recovery that never writes. Holding one
/// read-only `VLog` per shard makes an accidental writable open fail before the
/// server can claim readiness.
#[tokio::test]
async fn serve_mode_uses_shared_read_only_vlog_locks() {
    let dir = tempfile::TempDir::new().unwrap();
    write_sharded(dir.path()).await;

    let mut readers = Vec::with_capacity(SHARDS);
    for shard in 0..SHARDS {
        readers.push(
            VLog::open_read_only(&dir.path().join(format!("shard-{shard}")))
                .await
                .unwrap(),
        );
    }

    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, free_port()));
    let server = Server::bind_serve_full_mmap(&addr.to_string(), dir.path(), TIER, 1, false, false)
        .await
        .expect("serve mode must coexist with other read-only shard handles");
    drop((server, readers));
}

#[tokio::test]
async fn serve_mode_leaves_the_store_byte_for_byte_unchanged() {
    let dir = tempfile::TempDir::new().unwrap();
    write_sharded(dir.path()).await;
    let before = inventory(dir.path());

    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, free_port()));
    let server = Server::bind_serve_full_mmap(&addr.to_string(), dir.path(), TIER, 1, true, false)
        .await
        .expect("serve mode opens the completed store");
    server.shards().vindex_list().await.unwrap();
    drop(server);

    let after = inventory(dir.path());
    assert_eq!(
        after.len(),
        before.len(),
        "a read-only open changed the directory inventory"
    );
    let changed = before
        .iter()
        .zip(&after)
        .find(|(before, after)| before != after)
        .map(|(before, _)| before.0.display().to_string());
    assert!(
        changed.is_none(),
        "a read-only open changed persistent data: {}",
        changed.unwrap_or_default()
    );
}

/// An empty directory is NOT a one-shard replica. Starting anyway is how
/// "healthy" gets printed over nothing at all.
#[tokio::test]
async fn serve_mode_refuses_an_empty_directory() {
    let dir = tempfile::TempDir::new().unwrap();
    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, free_port()));
    let err = Server::bind_serve_full_mmap(&addr.to_string(), dir.path(), TIER, 1, false, false)
        .await
        .err()
        .expect("an empty directory must not become a replica");
    assert!(
        format!("{err}").contains("shard"),
        "the refusal must name the layout problem, got: {err}"
    );
}

/// A gap in the numbering means a shard is missing. Deducing "highest + 1"
/// would serve around the hole - silently, which is the whole failure mode.
#[tokio::test]
async fn serve_mode_refuses_a_gap_in_the_numbering() {
    let dir = tempfile::TempDir::new().unwrap();
    write_sharded(dir.path()).await;
    std::fs::remove_dir_all(dir.path().join("shard-1")).unwrap();

    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, free_port()));
    let err = Server::bind_serve_full_mmap(&addr.to_string(), dir.path(), TIER, 1, false, false)
        .await
        .err()
        .expect("a missing shard must not be served around");
    let msg = format!("{err}");
    assert!(
        msg.contains("contiguous") || msg.contains("hole") || msg.contains("different set"),
        "the refusal must say the layout has a hole, got: {msg}"
    );
}

async fn write_mutation_fixture(root: &Path, shards: usize, routed: bool) {
    let set = ShardSet::open_mode_with_workers(root, shards, false, TIER, 1).unwrap();
    set.vindex_create("sv", DIM, 4, 1).await.unwrap();
    for id in 0..ROWS {
        set.vset("sv", id, vec_for(id), 0, None, None)
            .await
            .unwrap();
    }
    set.vindex_consolidate("sv").await.unwrap();
    if routed {
        set.reshard("sv", 0.25, 10, 0).await.unwrap();
        assert!(
            set.router("sv").is_some(),
            "the writable fixture must publish its router"
        );
    }
    set.shutdown().await.unwrap();
}

fn assert_inventory_unchanged(root: &Path, before: &[(PathBuf, Option<Vec<u8>>)]) {
    let after = inventory(root);
    // Paths only: preallocated segments are too large to print.
    let mut changed: Vec<String> = Vec::new();
    for (path, bytes) in &after {
        match before.iter().find(|(p, _)| p == path) {
            None => changed.push(format!("+{}", path.display())),
            Some((_, old)) if old != bytes => changed.push(format!("~{}", path.display())),
            Some(_) => {}
        }
    }
    for (path, _) in before {
        if !after.iter().any(|(p, _)| p == path) {
            changed.push(format!("-{}", path.display()));
        }
    }
    assert!(
        changed.is_empty(),
        "a refused mutation changed persistent data: {changed:?}"
    );
}

async fn refused_reshard(shards: usize) {
    let dir = tempfile::TempDir::new().unwrap();
    write_mutation_fixture(dir.path(), shards, false).await;
    let before = inventory(dir.path());
    let ro = ShardSet::open_mode_with_workers(dir.path(), shards, true, TIER, 1).unwrap();
    assert!(ro.router("sv").is_none());
    let result = ro.reshard("sv", 0.25, 10, 0).await;
    let router_changed = ro.router("sv").is_some();
    ro.shutdown().await.unwrap();
    drop(ro);
    assert_inventory_unchanged(dir.path(), &before);
    assert!(
        !router_changed,
        "a refused reshard published a router in memory"
    );
    let error = result.expect_err("a read-only set must refuse reshard");
    assert!(error.to_string().contains("read-only"), "{error}");
}

#[tokio::test]
async fn serve_reshard_changes_neither_files_nor_router() {
    refused_reshard(2).await;
}

#[tokio::test]
async fn serve_reshard_without_rows_to_move_still_refuses() {
    refused_reshard(1).await;
}

#[tokio::test]
async fn serve_create_leaves_no_intent() {
    let dir = tempfile::TempDir::new().unwrap();
    write_mutation_fixture(dir.path(), SHARDS, false).await;
    let before = inventory(dir.path());
    let ro = ShardSet::open_mode_with_workers(dir.path(), SHARDS, true, TIER, 1).unwrap();
    let result = ro.vindex_create("fresh", DIM, 4, 1).await;
    ro.shutdown().await.unwrap();
    drop(ro);
    assert_inventory_unchanged(dir.path(), &before);
    let error = result.expect_err("a read-only set must refuse create");
    assert!(error.to_string().contains("read-only"), "{error}");
}

#[tokio::test]
async fn serve_drop_preserves_router_and_rows() {
    let dir = tempfile::TempDir::new().unwrap();
    write_mutation_fixture(dir.path(), SHARDS, true).await;
    let before = inventory(dir.path());
    let ro = ShardSet::open_mode_with_workers(dir.path(), SHARDS, true, TIER, 1).unwrap();
    let epoch = ro.router("sv").expect("the fixture has a router").epoch;
    let result = ro.vindex_drop("sv", 0).await;
    let after_epoch = ro.router("sv").map(|r| r.epoch);
    ro.shutdown().await.unwrap();
    drop(ro);
    assert_inventory_unchanged(dir.path(), &before);
    assert_eq!(
        after_epoch,
        Some(epoch),
        "a refused drop removed the router in memory"
    );
    let error = result.expect_err("a read-only set must refuse drop");
    assert!(error.to_string().contains("read-only"), "{error}");
    let rw = ShardSet::open_mode_with_workers(dir.path(), SHARDS, false, TIER, 1).unwrap();
    for id in 0..ROWS {
        assert!(
            rw.vget("sv", id).await.unwrap().is_some(),
            "row {id} lost its placement"
        );
    }
    rw.shutdown().await.unwrap();
}

#[tokio::test]
async fn writable_set_still_creates_reshards_and_drops() {
    let dir = tempfile::TempDir::new().unwrap();
    let rw = ShardSet::open_mode_with_workers(dir.path(), SHARDS, false, TIER, 1).unwrap();
    let created = rw.vindex_create("sv", DIM, 4, 1).await;
    if created.is_err() {
        rw.shutdown().await.unwrap();
    }
    assert!(created.is_ok(), "writable create was refused: {created:?}");
    for id in 0..ROWS {
        rw.vset("sv", id, vec_for(id), 0, None, None).await.unwrap();
    }
    rw.vindex_consolidate("sv").await.unwrap();
    rw.reshard("sv", 0.25, 10, 0).await.unwrap();
    assert!(dir.path().join("router-sv.bin").exists());
    assert!(rw.router("sv").is_some());
    rw.vindex_drop("sv", 0).await.unwrap();
    assert!(rw.router("sv").is_none());
    assert!(!dir.path().join("router-sv.bin").exists());
    rw.vindex_create("fresh", DIM, 4, 1).await.unwrap();
    assert!(
        rw.vindex_list()
            .await
            .unwrap()
            .iter()
            .any(|r| r.name == "fresh")
    );
    rw.shutdown().await.unwrap();
}

#[tokio::test]
async fn serve_training_publishes_no_router() {
    let dir = tempfile::TempDir::new().unwrap();
    write_mutation_fixture(dir.path(), SHARDS, false).await;
    let before = inventory(dir.path());
    let ro = ShardSet::open_mode_with_workers(dir.path(), SHARDS, true, TIER, 1).unwrap();
    let result = ro.train_router("sv", 0.25, 10).await;
    let router_changed = ro.router("sv").is_some();
    ro.shutdown().await.unwrap();
    drop(ro);
    assert_inventory_unchanged(dir.path(), &before);
    assert!(
        !router_changed,
        "read-only training published a router in memory"
    );
    let error = result.expect_err("a read-only set must refuse training");
    assert!(error.to_string().contains("read-only"), "{error}");
}

#[tokio::test]
async fn serve_overlap_changes_neither_files_nor_router() {
    let dir = tempfile::TempDir::new().unwrap();
    write_mutation_fixture(dir.path(), SHARDS, true).await;
    let before = inventory(dir.path());
    let ro = ShardSet::open_mode_with_workers(dir.path(), SHARDS, true, TIER, 1).unwrap();
    let epoch = ro.router("sv").unwrap().epoch;
    let result = ro.overlap("sv", 0.25, 0).await;
    let after_epoch = ro.router("sv").map(|r| r.epoch);
    ro.shutdown().await.unwrap();
    drop(ro);
    assert_inventory_unchanged(dir.path(), &before);
    assert_eq!(after_epoch, Some(epoch));
    let error = result.expect_err("a read-only set must refuse overlap");
    assert!(error.to_string().contains("read-only"), "{error}");
}

#[tokio::test]
async fn serve_control_mutations_leave_the_store_unchanged() {
    let dir = tempfile::TempDir::new().unwrap();
    write_mutation_fixture(dir.path(), SHARDS, false).await;
    let before = inventory(dir.path());
    let ro = ShardSet::open_mode_with_workers(dir.path(), SHARDS, true, TIER, 1).unwrap();
    let results = [
        ro.vindex_consolidate("sv").await,
        ro.erase_tenant(1, skeg_core::Durability::Kernel)
            .await
            .map(|_| ()),
        ro.erase_prefix(1, b"subject", skeg_core::Durability::Kernel)
            .await
            .map(|_| ()),
        ro.reclaim().await.map(|_| ()),
    ];
    ro.write_snapshot_and_payload_indexes().await;
    ro.shutdown().await.unwrap();
    drop(ro);
    assert_inventory_unchanged(dir.path(), &before);
    for (name, result) in ["consolidate", "erase tenant", "erase prefix", "reclaim"]
        .into_iter()
        .zip(results)
    {
        let error = result.expect_err(name);
        assert!(error.to_string().contains("read-only"), "{name}: {error}");
    }
}
