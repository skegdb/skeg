// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Stores in the 0.7 formats built byte by byte, for the cases no released
//! binary is made to write on demand: copies that disagree, routers that are
//! damaged, records where no row is.

use std::path::Path;

use crate::shard::shard_for;

/// One index of a store: its name, dim, and per shard the rows of its folded
/// base.
pub(crate) struct Index<'a> {
    pub name: &'a str,
    pub dim: u32,
    pub shards: Vec<Vec<(u64, Vec<f32>)>>,
}

fn header(magic: &[u8; 4], n: u32, dim: u32) -> Vec<u8> {
    let mut h = vec![0u8; 64];
    h[0..4].copy_from_slice(magic);
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    h[8..12].copy_from_slice(&n.to_le_bytes());
    h[12..16].copy_from_slice(&dim.to_le_bytes());
    h
}

/// Write the shards of a store at `root`: lock files, a versioned registry
/// naming every index, each index's graph ids, vectors and an empty framed
/// log.
pub(crate) fn write(root: &Path, n_shards: usize, indexes: &[Index<'_>]) {
    for s in 0..n_shards {
        let dir = root.join(format!("shard-{s}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(skeg_platform::LOCK_FILE), b"").unwrap();
        let mut reg = b"SVI2".to_vec();
        reg.extend_from_slice(&(indexes.len() as u32).to_le_bytes());
        for ix in indexes {
            reg.extend_from_slice(&(ix.name.len() as u16).to_le_bytes());
            reg.extend_from_slice(ix.name.as_bytes());
            reg.extend_from_slice(&ix.dim.to_le_bytes());
            // int8: any dim (tq2 needs one divisible by 4).
            reg.push(1);
            legacy_index(
                &dir.join(format!("vindex-{}", ix.name)),
                ix.dim,
                &ix.shards[s],
            );
        }
        std::fs::write(dir.join("vindexes.registry"), reg).unwrap();
    }
}

/// A 0.7 index's directory at `idir`: graph ids, vectors and an empty framed
/// log.
pub(crate) fn legacy_index(idir: &Path, dim: u32, rows: &[(u64, Vec<f32>)]) {
    std::fs::create_dir_all(idir).unwrap();
    let mut g = header(b"GVMN", rows.len() as u32, dim);
    for (id, _) in rows {
        g.extend_from_slice(&id.to_le_bytes());
    }
    g.resize(g.len() + rows.len() * (4 + 64 * 4), 0);
    std::fs::write(idir.join("graph.vmn"), g).unwrap();
    let mut v = header(b"VBIN", rows.len() as u32, dim);
    for (_, row) in rows {
        for x in row {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(idir.join("vectors.bin"), v).unwrap();
    std::fs::write(idir.join("delta.log"), b"SKWL\x02").unwrap();
}

/// The router sidecar of the release that routed: `SKRT`, version 1, k, dim,
/// epoch, centroids, crc32c of what precedes it.
pub(crate) fn router_v1(k: u32, dim: u32, epoch: u64, centroids: &[f32]) -> Vec<u8> {
    let mut b = b"SKRT".to_vec();
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&dim.to_le_bytes());
    b.extend_from_slice(&epoch.to_le_bytes());
    for c in centroids {
        b.extend_from_slice(&c.to_le_bytes());
    }
    let crc = crc32c::crc32c(&b);
    b.extend_from_slice(&crc.to_le_bytes());
    b
}

/// The 0.7 key of a payload blob.
pub(crate) fn payload_key(name: &str, id: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k.extend_from_slice(b"\0vp");
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_le_bytes());
    k
}

/// Records written into shard `shard`'s log.
pub(crate) async fn put(root: &Path, shard: usize, records: &[(Vec<u8>, Vec<u8>)]) {
    put_within(root, shard, records, skeg_core::segment::MAX_SEGMENT_SIZE).await;
}

/// Records written into shard `shard`'s log, its segments preallocated to
/// `max_segment` bytes: a source every pass over it reads in little. Each
/// record is written `Relaxed` and the closing flush makes them all durable,
/// one sync for the batch instead of one per record (on macOS a full sync
/// costs about 17 ms).
pub(crate) async fn put_within(
    root: &Path,
    shard: usize,
    records: &[(Vec<u8>, Vec<u8>)],
    max_segment: u64,
) {
    let vlog = skeg_core::vlog::VLog::open_with_max_segment(
        &root.join(format!("shard-{shard}")),
        max_segment,
    )
    .await
    .unwrap();
    for (k, v) in records {
        vlog.set(k, v, skeg_core::Durability::Relaxed)
            .await
            .unwrap();
    }
    vlog.flush().await.unwrap();
}

/// Records written each on the shard its key routes to: what a GET reaches.
/// A shard's records keep their order.
pub(crate) async fn put_routed(root: &Path, n_shards: usize, records: &[(Vec<u8>, Vec<u8>)]) {
    let mut by_shard = vec![Vec::new(); n_shards];
    for (k, v) in records {
        by_shard[shard_for(k, n_shards)].push((k.clone(), v.clone()));
    }
    for (shard, records) in by_shard.iter().enumerate() {
        if !records.is_empty() {
            put(root, shard, records).await;
        }
    }
}

/// Every shard needs a log for the conversion to open: an empty one where no
/// record went.
pub(crate) async fn ensure_logs(root: &Path, n_shards: usize) {
    for s in 0..n_shards {
        put(root, s, &[]).await;
    }
}

/// A xorshift sequence from `seed`: the tests' shuffles and sizes, the same
/// on every run.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}
