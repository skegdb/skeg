// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Per-vindex semantic router sidecar: the balanced-k-means centroids that
//! give every shard a semantic identity (one centroid per shard), plus the
//! epoch that says which reshard produced them. Lives at the shard-set
//! root (`router-<name>.bin`), not inside a shard: the partition is a
//! property of the set.
//!
//! Layout, V2: magic "SKRT", version u32, k u32, dim u32, epoch u64,
//! generation u128, k*dim f32 LE centroids, crc32c of everything before it.
//! V1 is the same without the generation, and is only adopted by an index
//! that predates generations - see [`Router::load`].

use std::io;
use std::path::{Path, PathBuf};

use crate::failpoint::WriteFailpoint;

const MAGIC: &[u8; 4] = b"SKRT";
/// The shipped format: no generation, so it says which SET it partitions but
/// not which INCARNATION of the name. Read, never written.
const VERSION_V1: u32 = 1;
/// Adds the generation. Written by every save.
const VERSION_V2: u32 = 2;
/// Bytes before the centroids: V1 stops after the epoch, V2 carries the
/// generation too.
const HEAD_V1: usize = 24;
const HEAD_V2: usize = HEAD_V1 + 16;

/// What the caller knows about the index this sidecar is supposed to serve.
///
/// Passed in rather than read from the file: these are the facts the FILE has
/// to agree with, and a file cannot be its own witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Expected {
    /// Shards in this store. A sidecar partitions exactly this many.
    pub shards: usize,
    /// The index's vector dimension, from the registries that name it. Not
    /// an option: a sidecar whose index no registry names is not loaded at
    /// all, so there is no caller who has to say "I do not know".
    pub dim: usize,
    /// Which incarnation of the name the store holds. A sidecar describes the
    /// partition of ONE incarnation: same name, same set, same width, and
    /// still the wrong centroids if the index was dropped and created again.
    pub generation: crate::shard::IndexGeneration,
}

/// A loaded semantic router: `assign` maps a vector to its owner shard.
#[derive(Debug, Clone, PartialEq)]
pub struct Router {
    pub k: usize,
    pub dim: usize,
    pub epoch: u64,
    /// The incarnation this partition was trained for. `LEGACY` for a router
    /// read from a V1 file, which named none.
    pub generation: crate::shard::IndexGeneration,
    pub centroids: Vec<f32>,
}

impl Router {
    /// Owner shard for `x`: nearest centroid by cosine.
    ///
    /// A vector of the wrong dimension answers shard 0 rather than panicking:
    /// callers validate the dim first, and under `panic=abort` a mismatch that
    /// reached here would take the process down for every tenant. Shard 0 is
    /// not a guess at the right answer - there is none - it is the one that
    /// keeps a client error a client error.
    #[must_use]
    pub fn assign(&self, x: &[f32]) -> usize {
        // Callers validate the dim first (a mismatch is a clean client error,
        // never a panic under panic=abort); a mismatched vector here degrades
        // to shard 0 rather than aborting.
        if x.len() != self.dim {
            return 0;
        }
        skeg_vector::nearest_centroid(
            x,
            &self.centroids,
            self.k,
            self.dim,
            skeg_vector::Space::Cosine,
        )
    }

    /// Serialise to `path` (write + rename, fsynced). Always V2: a file this
    /// build writes names the incarnation it was trained for, so the next
    /// open can tell it from one the same name held before.
    ///
    /// # Errors
    ///
    /// I/O error from the filesystem.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut b = Vec::with_capacity(HEAD_V2 + self.centroids.len() * 4 + 4);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION_V2.to_le_bytes());
        b.extend_from_slice(&(self.k as u32).to_le_bytes());
        b.extend_from_slice(&(self.dim as u32).to_le_bytes());
        b.extend_from_slice(&self.epoch.to_le_bytes());
        b.extend_from_slice(&self.generation.get().to_le_bytes());
        for x in &self.centroids {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let crc = crc32c::crc32c(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        save_through(&mut RealIo { key: path }, path, &b)
    }

    /// Load from `path`, for the set and the index that are about to USE it.
    ///
    /// A sidecar is only meaningful next to the index it partitions: `k` is a
    /// count of shards and the centroids have the index's dimension, so a
    /// file that is internally perfect and belongs to another store still
    /// places rows on shards this one does not have, or compares vectors of
    /// the wrong width. Integrity is checked here; so is whether this is the
    /// right file at all.
    ///
    /// The header is read and validated BEFORE the body is read, and the
    /// body's length is the one the header implies - not whatever size the
    /// file happens to have. Reading first and checking after would let a
    /// corrupt or foreign file size an allocation at open.
    ///
    /// # Errors
    ///
    /// `InvalidData` for a torn, truncated, foreign or mismatched file; other
    /// I/O errors from the filesystem.
    pub fn load(path: &Path, expect: Expected) -> io::Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let why = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
        let bad = || why("corrupt router sidecar".to_owned());

        let mut head = [0u8; HEAD_V2];
        file.read_exact(&mut head[..HEAD_V1]).map_err(|_| bad())?;
        if &head[0..4] != MAGIC {
            return Err(bad());
        }
        let version = u32::from_le_bytes(head[4..8].try_into().expect("4 bytes"));
        let head_len = match version {
            VERSION_V1 => HEAD_V1,
            VERSION_V2 => {
                file.read_exact(&mut head[HEAD_V1..HEAD_V2])
                    .map_err(|_| bad())?;
                HEAD_V2
            }
            _ => return Err(bad()),
        };
        let u32_at = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().expect("4 bytes"));
        let k = u32_at(8) as usize;
        let dim = u32_at(12) as usize;
        let epoch = u64::from_le_bytes(head[16..24].try_into().expect("8 bytes"));
        if k == 0 || dim == 0 {
            return Err(bad());
        }
        if k != expect.shards {
            return Err(why(format!(
                "router sidecar {} partitions {k} shards, this store has {}: it \
                 describes another set and would place rows on shards that do \
                 not exist here",
                path.display(),
                expect.shards
            )));
        }
        if dim != expect.dim {
            return Err(why(format!(
                "router sidecar {} has {dim}-dimensional centroids, its index \
                 has {}",
                path.display(),
                expect.dim
            )));
        }
        // Which incarnation this partition belongs to, and whether it may be
        // used by the one the store holds.
        //
        // V2 names it, so the answer is an equality. V1 does not, and there
        // is exactly one case where "unnamed" is not a gap: an index that
        // predates generations, whose registry reads LEGACY. For anything
        // minted since, a V1 sidecar is a file that CANNOT say whether it
        // describes this index or the one that held the name before it - and
        // the two differ precisely when it matters, after a drop and a
        // create. Refused, naming the reshard that produces a file which can.
        let generation = if head_len == HEAD_V2 {
            crate::shard::IndexGeneration::new(u128::from_le_bytes(
                head[24..40].try_into().expect("16 bytes"),
            ))
        } else if expect.generation.is_legacy() {
            crate::shard::IndexGeneration::LEGACY
        } else {
            return Err(why(format!(
                "router sidecar {} predates index generations and its index is \
                 {}: it cannot say which incarnation of the name it partitions. \
                 Reshard the index to write one that can",
                path.display(),
                expect.generation
            )));
        };
        if generation != expect.generation {
            return Err(why(format!(
                "router sidecar {} partitions incarnation {generation} of the \
                 name, this store holds {}: its centroids describe rows that \
                 no longer exist",
                path.display(),
                expect.generation
            )));
        }
        let need = head_len
            .checked_add(
                k.checked_mul(dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(bad)?,
            )
            .and_then(|n| n.checked_add(4))
            .ok_or_else(bad)?;
        // The file is the size the header says, and nothing is read until it
        // is: this is the check that keeps a declared `k * dim` from sizing a
        // read of a file that is nothing of the sort.
        if file.metadata()?.len() != need as u64 {
            return Err(bad());
        }
        let mut b = vec![0u8; need];
        b[..head_len].copy_from_slice(&head[..head_len]);
        file.read_exact(&mut b[head_len..]).map_err(|_| bad())?;
        let crc = u32::from_le_bytes(b[need - 4..need].try_into().expect("4 bytes"));
        if crc32c::crc32c(&b[..need - 4]) != crc {
            return Err(bad());
        }
        let centroids: Vec<f32> = b[head_len..need - 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Integrity is not meaning: a crc says the bytes are the bytes that
        // were written, not that they are numbers a router can compare.
        // `nearest_centroid` keeps the best score so far and compares with
        // `>`, and every comparison against NaN is false - so a NaN centroid
        // is never chosen, and a table of them sends every row to shard 0
        // while the file looks intact. Refused here, where the answer is
        // still "this file cannot be used", rather than discovered later as
        // rows placed on a shard nobody will look for them on. A finite centroid
        // whose norm overflows does the same, and the decoder of the IVF sidecar
        // holds the same limit.
        if !skeg_vector::centroids_admitted(&centroids, dim) {
            return Err(bad());
        }
        Ok(Self {
            k,
            dim,
            epoch,
            generation,
            centroids,
        })
    }
}

/// The four operations a sidecar's replacement is made of.
trait SaveIo {
    fn write(&mut self, tmp: &Path, bytes: &[u8]) -> io::Result<()>;
    fn sync_file(&mut self, tmp: &Path) -> io::Result<()>;
    fn rename(&mut self, tmp: &Path, path: &Path) -> io::Result<()>;
    fn sync_dir(&mut self, dir: &Path) -> io::Result<()>;
}

/// The whole file reaches the disk before its name does, and the name before
/// this returns: a reshard moves rows only after it does.
fn save_through(io: &mut impl SaveIo, path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("bin.tmp");
    io.write(&tmp, bytes)?;
    io.sync_file(&tmp)?;
    io.rename(&tmp, path)?;
    // The file's own sync makes its CONTENT durable; the directory entry
    // the rename created is metadata, and survives a power loss only once
    // the directory is synced too. Without this a crash just after a
    // reshard can leave no sidecar at all - and an index with no sidecar
    // opens as unrouted, placing its point ops by hash over rows the
    // reshard moved. `load_routers` refuses a sidecar it cannot READ for
    // exactly that reason; a missing one is the same fault with no
    // evidence left to refuse. Same rule as the registry, the layout
    // manifest and the payload index.
    io.sync_dir(path.parent().unwrap_or_else(|| Path::new(".")))
}

struct RealIo<'a> {
    /// The sidecar's path, which keys the failpoints.
    key: &'a Path,
}

impl RealIo<'_> {
    fn key(&self) -> std::borrow::Cow<'_, str> {
        self.key.to_string_lossy()
    }
}

impl SaveIo for RealIo<'_> {
    fn write(&mut self, tmp: &Path, bytes: &[u8]) -> io::Result<()> {
        std::fs::write(tmp, bytes)?;
        crate::fp_at!(
            WriteFailpoint::RouterWrite,
            &self.key(),
            Err(injected("write"))
        );
        Ok(())
    }

    fn sync_file(&mut self, tmp: &Path) -> io::Result<()> {
        crate::fp_at!(
            WriteFailpoint::RouterFileSync,
            &self.key(),
            Err(injected("file sync"))
        );
        std::fs::File::open(tmp)?.sync_all()
    }

    fn rename(&mut self, tmp: &Path, path: &Path) -> io::Result<()> {
        crate::fp_at!(
            WriteFailpoint::RouterRename,
            &self.key(),
            Err(injected("rename"))
        );
        std::fs::rename(tmp, path)
    }

    fn sync_dir(&mut self, dir: &Path) -> io::Result<()> {
        crate::fp_at!(
            WriteFailpoint::RouterDirSync,
            &self.key(),
            Err(injected("directory sync"))
        );
        skeg_platform::sync_dir(dir)
    }
}

#[cfg(any(test, feature = "failpoints"))]
fn injected(step: &str) -> io::Error {
    io::Error::other(format!("failpoint: {step}"))
}

/// Sidecar path for `name` under the shard-set root.
#[must_use]
pub fn router_path(root: &Path, name: &str) -> PathBuf {
    root.join(format!("router-{name}.bin"))
}

#[cfg(test)]
mod tests {
    use super::{Expected, HEAD_V1, HEAD_V2, MAGIC, Router, VERSION_V1, VERSION_V2, router_path};
    use crate::shard::IndexGeneration;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// What a store with `k` shards expects of a sidecar for a `dim`-wide index.
    /// The generation every fixture below is written for, unless it says
    /// otherwise: a non-zero one, because zero means "predates generations"
    /// and would quietly take the compatibility path.
    const GEN: u128 = 0x5eed;

    fn expect(k: usize, dim: usize) -> Expected {
        Expected {
            shards: k,
            dim,
            generation: IndexGeneration::new(GEN),
        }
    }

    fn router(k: usize, dim: usize) -> Router {
        Router {
            k,
            dim,
            epoch: 7,
            generation: IndexGeneration::new(GEN),
            centroids: (0..k * dim).map(|i| i as f32 / 10.0).collect(),
        }
    }

    /// The shipped V1 shape of the same router: no generation, and re-sealed
    /// so it is a file the old build would have written, not a damaged one.
    fn v1_bytes(r: &Router) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION_V1.to_le_bytes());
        b.extend_from_slice(&(r.k as u32).to_le_bytes());
        b.extend_from_slice(&(r.dim as u32).to_le_bytes());
        b.extend_from_slice(&r.epoch.to_le_bytes());
        for x in &r.centroids {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let crc = crc32c::crc32c(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    /// What is written comes back, field for field. The sidecar decides which
    /// shard owns which row, so a value that changes across a save/load is a
    /// row served from the wrong shard, silently.
    #[test]
    fn a_saved_router_reads_back_exactly() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        let written = router(3, 4);
        written.save(&path).expect("save");
        assert_eq!(Router::load(&path, expect(3, 4)).expect("load"), written);
        // And the name is the one the set looks under.
        assert_eq!(path.file_name().unwrap(), "router-docs.bin");
    }

    /// The file is untrusted input: every field that sizes an allocation or
    /// decides an owner is checked before it is used. Each case here is a
    /// byte a corrupt or foreign file could carry.
    #[test]
    fn a_damaged_sidecar_is_refused_rather_than_read() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(3, 4).save(&path).expect("save");
        let good = std::fs::read(&path).unwrap();

        type Damage = (&'static str, Box<dyn Fn(&mut Vec<u8>)>);
        let damage: [Damage; 6] = [
            ("foreign magic", Box::new(|b: &mut Vec<u8>| b[0] ^= 0xff)),
            (
                "a version this build does not speak",
                Box::new(|b: &mut Vec<u8>| b[4] += 1),
            ),
            (
                "k of zero",
                Box::new(|b: &mut Vec<u8>| b[8..12].copy_from_slice(&0u32.to_le_bytes())),
            ),
            (
                "dim of zero",
                Box::new(|b: &mut Vec<u8>| b[12..16].copy_from_slice(&0u32.to_le_bytes())),
            ),
            (
                "a k that does not match the body",
                Box::new(|b: &mut Vec<u8>| b[8..12].copy_from_slice(&9u32.to_le_bytes())),
            ),
            (
                "a flipped centroid byte, crc unchanged",
                Box::new(|b: &mut Vec<u8>| {
                    b[HEAD_V2 + 1] ^= 0x01;
                }),
            ),
        ];
        for (case, break_it) in damage {
            let mut bytes = good.clone();
            break_it(&mut bytes);
            std::fs::write(&path, &bytes).unwrap();
            let err =
                Router::load(&path, expect(3, 4)).expect_err(&format!("{case} must be refused"));
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::InvalidData,
                "{case}: refused for the wrong reason: {err}"
            );
        }

        // Truncation at every length: none may panic, none may succeed.
        for cut in 0..good.len() {
            std::fs::write(&path, &good[..cut]).unwrap();
            assert!(
                Router::load(&path, expect(3, 4)).is_err(),
                "a file cut to {cut} of {} bytes was accepted",
                good.len()
            );
        }
        // The undamaged bytes still load, so the loop above proved refusals
        // and not that the fixture was broken from the start.
        std::fs::write(&path, &good).unwrap();
        assert!(Router::load(&path, expect(3, 4)).is_ok());
    }

    #[test]
    fn a_zero_count_is_refused_even_by_a_caller_expecting_zero() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(3, 4).save(&path).expect("save");
        let good = std::fs::read(&path).unwrap();

        for (case, at, shards, dim) in [("k", 8, 0, 4), ("dim", 12, 3, 0)] {
            // Header and checksum only: the size a zero count asks for, sealed,
            // so nothing but the zero check can refuse it.
            let mut bytes = good[..HEAD_V2 + 4].to_vec();
            bytes[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
            reseal(&mut bytes);
            std::fs::write(&path, &bytes).unwrap();
            let err = Router::load(&path, expect(shards, dim))
                .expect_err(&format!("{case} of zero must be refused"));
            assert_eq!(
                err.to_string(),
                "corrupt router sidecar",
                "{case}: refused for the wrong reason"
            );
        }
    }

    /// The four operations, on a model of what a crash keeps: content survives
    /// only once its file is synced, a new name only once its directory is.
    /// `states` is every set of files a crash after each operation can leave.
    #[derive(Default)]
    struct Model {
        /// Content a crash keeps, by name.
        durable: BTreeMap<PathBuf, Vec<u8>>,
        /// Content written and not synced, by the name it was written under.
        unsynced: BTreeMap<PathBuf, Vec<u8>>,
        /// Renames not yet made durable by a directory sync.
        renames: Vec<(PathBuf, PathBuf)>,
        states: Vec<Vec<BTreeMap<PathBuf, Vec<u8>>>>,
    }

    impl Model {
        /// What a crash now can leave: each pending rename made or not, each
        /// unsynced file with its content or empty.
        fn record(&mut self) {
            let mut out = Vec::new();
            for made in [false, true] {
                for kept in [false, true] {
                    let mut files = self.durable.clone();
                    let name = |from: &PathBuf| -> PathBuf {
                        let rename = self
                            .renames
                            .iter()
                            .find(|(f, _)| f == from)
                            .filter(|_| made);
                        rename.map_or_else(|| from.clone(), |(_, to)| to.clone())
                    };
                    for (file, bytes) in &self.unsynced {
                        files.insert(name(file), if kept { bytes.clone() } else { Vec::new() });
                    }
                    if made {
                        for (from, to) in &self.renames {
                            if let Some(bytes) = files.remove(from) {
                                files.insert(to.clone(), bytes);
                            }
                        }
                    }
                    out.push(files);
                }
            }
            self.states.push(out);
        }
    }

    impl super::SaveIo for Model {
        fn write(&mut self, tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
            self.unsynced.insert(tmp.to_path_buf(), bytes.to_vec());
            self.record();
            Ok(())
        }
        fn sync_file(&mut self, tmp: &Path) -> std::io::Result<()> {
            if let Some(bytes) = self.unsynced.remove(tmp) {
                self.durable.insert(tmp.to_path_buf(), bytes);
            }
            self.record();
            Ok(())
        }
        fn rename(&mut self, tmp: &Path, path: &Path) -> std::io::Result<()> {
            self.renames.push((tmp.to_path_buf(), path.to_path_buf()));
            self.record();
            Ok(())
        }
        fn sync_dir(&mut self, _: &Path) -> std::io::Result<()> {
            for (from, to) in std::mem::take(&mut self.renames) {
                if let Some(bytes) = self.durable.remove(&from) {
                    self.durable.insert(to.clone(), bytes);
                }
                if let Some(bytes) = self.unsynced.remove(&from) {
                    self.unsynced.insert(to, bytes);
                }
            }
            self.record();
            Ok(())
        }
    }

    /// At every crash point the sidecar is the old file or the whole new one,
    /// or absent if there was none: never a file `load` refuses, which would
    /// hold the store shut. Once `save` has returned it is the new one in
    /// every state a crash can leave, and a reshard moves rows only after that.
    #[test]
    fn every_crash_of_a_save_leaves_a_whole_sidecar() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        let old = router(3, 4);
        let mut new = router(3, 4);
        new.epoch = old.epoch + 1;
        let bytes_of = |r: &Router| {
            let at = tmp.path().join("bytes.bin");
            r.save(&at).unwrap();
            std::fs::read(&at).unwrap()
        };
        let (old_bytes, new_bytes) = (bytes_of(&old), bytes_of(&new));
        std::fs::remove_file(tmp.path().join("bytes.bin")).unwrap();

        for before in [None, Some(old_bytes.clone())] {
            let mut model = Model::default();
            if let Some(bytes) = &before {
                model.durable.insert(path.clone(), bytes.clone());
            }
            super::save_through(&mut model, &path, &new_bytes).unwrap();
            let last = model.states.len() - 1;
            for (step, states) in model.states.iter().enumerate() {
                for files in states {
                    let at = files.get(&path);
                    if at == Some(&new_bytes) {
                        // A whole file, and one `load` takes.
                        std::fs::write(&path, &new_bytes).unwrap();
                        assert_eq!(Router::load(&path, expect(3, 4)).unwrap().epoch, new.epoch);
                        std::fs::remove_file(&path).unwrap();
                        continue;
                    }
                    assert!(
                        step != last,
                        "after it returned: {:?} bytes where the sidecar should be",
                        at.map(Vec::len)
                    );
                    assert!(
                        at == before.as_ref(),
                        "step {step}: torn target, {:?} bytes",
                        at.map(Vec::len)
                    );
                }
            }
        }
    }

    /// Rewrite `bytes`'s trailing crc so a deliberately altered body is
    /// CONSISTENT: the point of the test below is a file that passes every
    /// integrity check and still cannot be used.
    fn reseal(bytes: &mut [u8]) {
        let n = bytes.len();
        let crc = crc32c::crc32c(&bytes[..n - 4]);
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
    }

    /// A centroid that is not a finite number is refused, crc or no crc.
    ///
    /// Integrity and meaning are different questions. `nearest_centroid`
    /// keeps the best score seen so far and compares with `>`, and every
    /// comparison against NaN is false - so a NaN centroid is never chosen,
    /// and a file where they all are routes every row to shard 0 while
    /// looking perfectly intact. The damage is silent and it is placement:
    /// rows written to the wrong shard, found by nobody.
    #[test]
    fn a_sidecar_whose_centroids_are_not_numbers_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(3, 4).save(&path).expect("save");
        let good = std::fs::read(&path).unwrap();

        for (case, bad) in [
            ("NaN", f32::NAN),
            ("+inf", f32::INFINITY),
            ("-inf", f32::NEG_INFINITY),
        ] {
            for at in [0usize, 5, 11] {
                let mut bytes = good.clone();
                let off = HEAD_V2 + at * 4;
                bytes[off..off + 4].copy_from_slice(&bad.to_le_bytes());
                reseal(&mut bytes);
                std::fs::write(&path, &bytes).unwrap();
                // The file is intact by every check that came before this one.
                assert_eq!(
                    crc32c::crc32c(&bytes[..bytes.len() - 4]),
                    u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap()),
                    "{case}: the fixture did not re-seal the file"
                );
                let err = Router::load(&path, expect(3, 4))
                    .expect_err(&format!("{case} at centroid {at} must be refused"));
                assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "{case}: {err}");
            }
        }
    }

    /// A sidecar belongs to ONE set. Perfect bytes that describe another
    /// store's partition are refused, because "internally consistent" and
    /// "the right file" are different questions and only the caller can
    /// answer the second.
    #[test]
    fn a_sidecar_from_another_set_is_refused_however_intact_it_is() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(4, 8).save(&path).expect("save");
        // Its own set loads it.
        assert!(Router::load(&path, expect(4, 8)).is_ok());

        // Fewer shards here than the file partitions: rows would be placed on
        // shards this store does not have.
        let err = Router::load(&path, expect(2, 8)).expect_err("4 != 2 shards");
        let msg = format!("{err}");
        assert!(
            msg.contains("partitions 4 shards") && msg.contains("has 2"),
            "the refusal must say which side is which, got: {msg}"
        );
        // More shards here: the last two would never own anything.
        assert!(Router::load(&path, expect(8, 8)).is_err(), "4 != 8 shards");

        // Right shard count, wrong index: centroids of another width.
        let err = Router::load(&path, expect(4, 16)).expect_err("8 != 16 dims");
        assert!(
            format!("{err}").contains("8-dimensional"),
            "the refusal must name the dimension it found, got: {err}"
        );
    }

    /// The header decides how much is read; the file's own size does not.
    ///
    /// Measured, not reasoned about: a header that declares a small table
    /// inside a large file must allocate for the table. Reading the file
    /// first and validating afterwards - which is what this did - lets any
    /// file on disk size an allocation at open, and open is the moment with
    /// the least room to spare.
    #[test]
    fn a_load_allocates_for_the_header_not_for_the_file() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(2, 4).save(&path).expect("save");
        let good = std::fs::read(&path).unwrap();
        // The same header, followed by four megabytes of anything.
        let mut fat = good.clone();
        fat.extend(std::iter::repeat_n(0u8, 4 << 20));
        std::fs::write(&path, &fat).unwrap();

        crate::counting_allocator::reset_peak();
        let before = crate::counting_allocator::live_bytes();
        let refused = Router::load(&path, expect(2, 4));
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert!(
            refused.is_err(),
            "a file longer than its header says must be refused"
        );
        assert!(
            peak < (1 << 20),
            "the load allocated {peak} bytes for a 4 MiB file it then refused"
        );
    }

    /// A sidecar describes ONE incarnation of a name. Same set, same width,
    /// same intact bytes, and still the wrong file once the name has been
    /// dropped and created again: those centroids partition rows that no
    /// longer exist, and using them places live writes by a dead map.
    #[test]
    fn a_sidecar_from_a_previous_incarnation_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(3, 4).save(&path).expect("save");
        // Its own incarnation loads it.
        assert!(Router::load(&path, expect(3, 4)).is_ok());

        let successor = Expected {
            shards: 3,
            dim: 4,
            generation: IndexGeneration::new(GEN + 1),
        };
        let err = Router::load(&path, successor).expect_err("another incarnation");
        let msg = format!("{err}");
        assert!(
            msg.contains("partitions incarnation") && msg.contains("no longer exist"),
            "the refusal must say what is wrong with it, got: {msg}"
        );
        // And it is not the crc doing the work: the bytes are still valid.
        let b = std::fs::read(&path).unwrap();
        assert_eq!(
            crc32c::crc32c(&b[..b.len() - 4]),
            u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap())
        );
    }

    /// V1 predates generations, and so does the index that may still use it:
    /// a store written before this existed opens and routes exactly as it
    /// did. The compatibility is granted by the INDEX being legacy, not by
    /// the file asking.
    #[test]
    fn a_v1_sidecar_serves_an_index_that_also_predates_generations() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        let want = router(3, 4);
        std::fs::write(&path, v1_bytes(&want)).unwrap();

        let legacy = Expected {
            shards: 3,
            dim: 4,
            generation: IndexGeneration::LEGACY,
        };
        let loaded = Router::load(&path, legacy).expect("a legacy index keeps its router");
        assert_eq!(loaded.centroids, want.centroids);
        assert_eq!(
            loaded.generation,
            IndexGeneration::LEGACY,
            "a V1 file names no incarnation and must not claim one"
        );
        // The shape checks still apply to it.
        assert!(
            Router::load(
                &path,
                Expected {
                    shards: 2,
                    dim: 4,
                    generation: IndexGeneration::LEGACY
                }
            )
            .is_err(),
            "compatibility is not an exemption from the shard count"
        );
    }

    /// The case the compatibility must not cover: an index minted since
    /// generations exist, and a sidecar that cannot say which incarnation it
    /// partitions. Adopting it is precisely the drop-then-create bug, with a
    /// file old enough to have no opinion about it.
    #[test]
    fn a_v1_sidecar_is_refused_by_an_index_that_has_a_generation() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        std::fs::write(&path, v1_bytes(&router(3, 4))).unwrap();

        let err = Router::load(&path, expect(3, 4)).expect_err("no incarnation named");
        let msg = format!("{err}");
        assert!(
            msg.contains("predates index generations") && msg.contains("Reshard"),
            "the refusal must name the remedy, got: {msg}"
        );
    }

    /// A V2 file is read as V2, a V1 file as V1: the version decides the
    /// header length, so reading one as the other would take the first
    /// centroids for a generation, or a generation for centroids.
    #[test]
    fn the_version_decides_where_the_centroids_start() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        let want = router(2, 4);
        want.save(&path).expect("save");
        let v2 = std::fs::read(&path).unwrap();
        assert_eq!(v2.len(), HEAD_V2 + 2 * 4 * 4 + 4);
        assert_eq!(
            Router::load(&path, expect(2, 4)).unwrap().centroids,
            want.centroids
        );

        std::fs::write(&path, v1_bytes(&want)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap().len(), HEAD_V1 + 2 * 4 * 4 + 4);
        let legacy = Expected {
            shards: 2,
            dim: 4,
            generation: IndexGeneration::LEGACY,
        };
        assert_eq!(
            Router::load(&path, legacy).unwrap().centroids,
            want.centroids,
            "the same centroids, read from a shorter header"
        );
    }

    /// A vector of the wrong dimension is a client error the caller has
    /// already refused; reaching here it must not abort the process.
    #[test]
    fn assign_answers_rather_than_panicking_on_a_wrong_dimension() {
        let r = router(3, 4);
        assert_eq!(r.assign(&[1.0, 0.0, 0.0]), 0, "a short vector");
        assert_eq!(r.assign(&[]), 0, "an empty vector");
        assert!(
            r.assign(&[1.0, 0.0, 0.0, 0.0]) < r.k,
            "a valid vector picks a shard"
        );
    }

    /// The header this build writes is the one it claims to write: a test
    /// that only round-trips cannot tell a changed format from a consistent
    /// pair of bugs.
    #[test]
    fn the_header_on_disk_is_the_documented_one() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        router(2, 3).save(&path).expect("save");
        let b = std::fs::read(&path).unwrap();
        assert_eq!(&b[0..4], MAGIC);
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), VERSION_V2);
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 7);
        assert_eq!(u128::from_le_bytes(b[24..40].try_into().unwrap()), GEN);
        assert_eq!(b.len(), HEAD_V2 + 2 * 3 * 4 + 4);
    }

    /// A save leaves no temporary behind: the next open lists this directory
    /// looking for sidecars, and a leftover `router-<name>.bin.tmp` is a file
    /// nobody owns.
    #[test]
    fn a_save_leaves_only_the_sidecar() {
        let tmp = tempfile::TempDir::new().unwrap();
        router(2, 2).save(&router_path(tmp.path(), "docs")).unwrap();
        let mut names: Vec<String> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec!["router-docs.bin".to_owned()]);
    }

    /// The squares of this centroid sum to a finite number in the scalar order
    /// and to infinity in NEON's lanes. Its checksum is right: a row in its own
    /// direction would go to the other shard, because the score is zero.
    const ACROSS_KERNELS: [u32; 16] = [
        1582664078, 1566915964, 1577759030, 1586753495, 1574847990, 1585177475, 1540509947,
        1590000910, 1589977758, 1566245053, 1588451734, 1590121473, 1584022913, 1589163919,
        1570116344, 1579196985,
    ];

    /// `c` and the unit vector on the first axis: two shards.
    fn two_shards(c: &[f32]) -> Router {
        let mut centroids = c.to_vec();
        let mut other = vec![0.0f32; c.len()];
        other[0] = 1.0;
        centroids.extend(other);
        Router {
            k: 2,
            dim: c.len(),
            epoch: 7,
            generation: IndexGeneration::new(GEN),
            centroids,
        }
    }

    fn direction(c: &[f32]) -> Vec<f32> {
        let norm = c
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        c.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
    }

    #[test]
    fn a_centroid_finite_in_one_kernel_s_order_and_not_in_another_s_is_refused() {
        let c = ACROSS_KERNELS.map(f32::from_bits);
        assert!(
            c.iter().map(|x| x * x).sum::<f32>().is_finite(),
            "the fixture is finite in the scalar order"
        );
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        two_shards(&c).save(&path).expect("save");
        match Router::load(&path, expect(2, 16)) {
            Ok(r) => panic!(
                "adopted: a row in the first centroid's own direction goes to shard {}",
                r.assign(&direction(&c))
            ),
            Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::InvalidData),
        }
    }

    /// The same centroid in the format that names no generation.
    #[test]
    fn the_same_centroid_is_refused_from_a_v1_sidecar() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        let legacy = Router {
            generation: IndexGeneration::LEGACY,
            ..two_shards(&ACROSS_KERNELS.map(f32::from_bits))
        };
        std::fs::write(&path, v1_bytes(&legacy)).unwrap();
        let refused = Router::load(
            &path,
            Expected {
                shards: 2,
                dim: 16,
                generation: IndexGeneration::LEGACY,
            },
        )
        .expect_err("adopted");
        assert_eq!(refused.kind(), std::io::ErrorKind::InvalidData);
    }

    /// Around the kernels' block sizes, with magnitudes that differ widely: just
    /// under the limit a centroid loads and takes the rows in its own direction.
    /// Just over, it is refused.
    #[test]
    fn a_centroid_at_the_limit_places_right_and_past_it_is_refused() {
        // The figure itself, not the constant: this holds the policy in place.
        const LIMIT: f64 = f32::MAX as f64 / 2.0;
        let tmp = tempfile::TempDir::new().unwrap();
        let path = router_path(tmp.path(), "docs");
        for dim in [
            2usize, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 1024,
        ] {
            for seed in 0..16u64 {
                let mixed: Vec<f64> = (0..dim as u64)
                    .map(|i| {
                        let h = (i + 1)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9));
                        let h = (h ^ (h >> 29)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        1.0 + (h % 1000) as f64
                    })
                    .collect();
                let squared: f64 = mixed.iter().map(|x| x * x).sum();
                let scaled = |to: f64| -> Vec<f32> {
                    mixed
                        .iter()
                        .map(|x| (x * (to / squared).sqrt()) as f32)
                        .collect()
                };
                let what = format!("dim {dim}, seed {seed}");
                let under = scaled(LIMIT * (1.0 - 1e-6));
                two_shards(&under).save(&path).expect("save");
                let loaded = Router::load(&path, expect(2, dim))
                    .unwrap_or_else(|e| panic!("{what}: under the limit, refused: {e}"));
                assert_eq!(
                    loaded.assign(&direction(&under)),
                    0,
                    "{what}: a row went to the other shard"
                );
                two_shards(&scaled(LIMIT * (1.0 + 1e-6)))
                    .save(&path)
                    .expect("save");
                assert!(
                    Router::load(&path, expect(2, dim)).is_err(),
                    "{what}: over the limit, admitted"
                );
            }
        }
    }
}
