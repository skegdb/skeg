// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The IVF router and the attribute column beside it: when a segment wants
//! one, how it is built, loaded and refreshed, and the zone map it keeps for
//! range queries.
//!
//! Methods of `DiskVamanaIndex`. The router itself lives in `crate::ivf_router`:
//! this file is only the segment's side of that relationship.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::ivf_router::IvfRouter;

use super::format::{ATTR_FILE, ATTR_TMP_FILE, BASE_ID_FILE, IVF_FILE};
use smallvec::SmallVec;

use super::{DiskVamanaIndex, FinishOutcome, FinishResult, IvfBuilt, IvfJob, Segment, VecId};

/// What an open did with the persisted router, and why it refused one.
///
/// `Checksum` and `Generation` are different answers on purpose: the first
/// says the file is damaged, the second that it is intact and belongs to
/// another base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvfSidecarVerdict {
    Adopted,
    Absent,
    /// A sidecar without a header: it carries no identity, so it cannot prove
    /// which base it describes.
    Legacy,
    Version,
    Checksum,
    Generation,
    Shape,
    Body,
    /// The sidecar, the base directory or the generation id could not be
    /// read: refused rather than trusted.
    Unreadable,
}

/// How far publishing a router's sidecar got. The router is live in this
/// process in every case; what differs is what an open will find.
#[derive(Debug)]
pub enum SidecarPublish {
    Durable,
    /// Failed before the rename: whatever was published before is still what
    /// an open finds.
    NotPublished(io::Error),
    /// Renamed into place, but the directory sync failed: visible now, not
    /// certified to survive a crash.
    PublishedNotDurable(io::Error),
}

/// The base a sidecar has to belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BaseIdentity {
    pub id: Option<[u8; 16]>,
    pub n: usize,
    pub dim: usize,
    /// The base's space: a router read back ranks cells in it.
    pub space: crate::Space,
}

/// The persistent identity of the base generation in `bdir`, if it has one.
///
/// Absent is a base written before generation ids existed. A file of the
/// wrong length is an error, not an absence: reading it as "no id" would let
/// a damaged identity pass as a legacy one.
pub(super) fn base_generation_id(bdir: &Path) -> io::Result<Option<[u8; 16]>> {
    match std::fs::read(bdir.join(BASE_ID_FILE)) {
        Ok(b) => <[u8; 16]>::try_from(b.as_slice()).map(Some).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{BASE_ID_FILE}: {} bytes, expected 16", b.len()),
            )
        }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The generation id of the base in `bdir`, minting one for a base that has
/// none. The mint is durable before it is returned: a sidecar must never be
/// bound to an id a crash can take back.
fn ensure_base_generation_id(bdir: &Path) -> io::Result<[u8; 16]> {
    if let Some(id) = base_generation_id(bdir)? {
        return Ok(id);
    }
    let id: [u8; 16] = rand::random();
    let tmp = bdir.join(format!("{BASE_ID_FILE}.tmp"));
    let mut f = super::fsx::create(&tmp)?;
    f.write_all(&id)?;
    f.sync_all()?;
    super::fsx::rename(&tmp, &bdir.join(BASE_ID_FILE))?;
    super::fsx::sync_dir(bdir)?;
    Ok(id)
}

/// The sidecar's layout: a header, the router's own bytes, and a CRC32C of
/// everything before it. The checksum only says the file is intact; which
/// base it belongs to is the generation id in the header.
const SIDECAR_MAGIC: u32 = 0x5346_5649; // "IVFS"
const SIDECAR_VERSION: u32 = 1;
const SIDECAR_HEAD: usize = 4 + 4 + 16;

/// The one place the sidecar's path is spelled: inside the base directory,
/// so a base swap leaves the old router behind with the old slot.
pub(super) fn sidecar_path(bdir: &Path) -> PathBuf {
    bdir.join(IVF_FILE)
}

/// Serialise `router` as the sidecar of the base whose generation id is `id`.
pub(super) fn encode_sidecar(router: &IvfRouter, id: [u8; 16]) -> Vec<u8> {
    let body = router.to_bytes();
    let mut b = Vec::with_capacity(SIDECAR_HEAD + body.len() + 4);
    b.extend_from_slice(&SIDECAR_MAGIC.to_le_bytes());
    b.extend_from_slice(&SIDECAR_VERSION.to_le_bytes());
    b.extend_from_slice(&id);
    b.extend_from_slice(&body);
    let crc = crc32c::crc32c(&b);
    b.extend_from_slice(&crc.to_le_bytes());
    b
}

/// Decode a sidecar and check it belongs to `base`, in this order: header,
/// checksum, generation, then the router itself. A base without a
/// generation id can own no sidecar.
pub(super) fn check_sidecar(
    bytes: &[u8],
    base: BaseIdentity,
) -> Result<IvfRouter, IvfSidecarVerdict> {
    use IvfSidecarVerdict as V;
    let u32_at =
        |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    if bytes.len() < 4 || u32_at(0) != SIDECAR_MAGIC {
        return Err(V::Legacy);
    }
    if bytes.len() < 8 || u32_at(4) != SIDECAR_VERSION {
        return Err(V::Version);
    }
    if bytes.len() < SIDECAR_HEAD + 4 {
        return Err(V::Checksum);
    }
    let end = bytes.len() - 4;
    if crc32c::crc32c(&bytes[..end]) != u32_at(end) {
        return Err(V::Checksum);
    }
    if base.id.is_none_or(|id| bytes[8..SIDECAR_HEAD] != id) {
        return Err(V::Generation);
    }
    let router = IvfRouter::from_bytes(&bytes[SIDECAR_HEAD..end], base.space).ok_or(V::Body)?;
    if router.len() != base.n || router.dim() != base.dim || router.n_cells() > base.n {
        return Err(V::Shape);
    }
    Ok(router)
}

/// The most a sidecar of a base of `n` rows of `dim` can hold: a cell per row at
/// most, as [`check_sidecar`] requires. The header's own sizes are not read yet.
pub(super) fn sidecar_limit(n: usize, dim: usize) -> u64 {
    let (n, dim) = (n as u64, dim as u64);
    SIDECAR_HEAD as u64
        + 4
        + 12
        + n.saturating_mul(dim)
            .saturating_mul(4)
            .saturating_add(n.saturating_mul(4))
}

/// The file at `path`, or `None` if it holds more than `limit` bytes: no byte
/// past the limit is read or allocated, whatever the file says it is.
fn read_bounded(path: &Path, limit: u64) -> io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= limit).then_some(bytes))
}

/// Publish `bytes` as the sidecar in the base directory `bdir`: temporary,
/// sync, rename, directory sync. Each failure is reported for the window it
/// happened in, because each leaves a different file for the next open.
pub(super) fn publish_ivf_sidecar(bdir: &Path, bytes: &[u8]) -> SidecarPublish {
    let tmp = bdir.join("ivf.bin.tmp");
    let staged = (|| {
        let mut f = super::fsx::create(&tmp)?;
        f.write_all(bytes)?;
        crate::fp!(
            crate::failpoint::WriteFailpoint::IvfSidecarWrite,
            Err(io::Error::other("failpoint: ivf sidecar sync refused"))
        );
        f.sync_all()?;
        super::fsx::rename(&tmp, &sidecar_path(bdir))
    })();
    if let Err(e) = staged {
        return SidecarPublish::NotPublished(match super::fsx::remove_file(&tmp) {
            Err(r) if r.kind() != io::ErrorKind::NotFound => io::Error::new(
                e.kind(),
                format!("{e}; the temporary {} was not removed: {r}", tmp.display()),
            ),
            _ => e,
        });
    }
    let synced = super::sync_dir_behind(
        crate::failpoint::WriteFailpoint::IvfSidecarDirSync,
        bdir,
        "failpoint: ivf sidecar directory sync refused",
    );
    match synced {
        Ok(()) => SidecarPublish::Durable,
        Err(e) => SidecarPublish::PublishedNotDurable(e),
    }
}

/// Which file this is, as the kernel names it: `(device, inode)`.
///
/// The identity a maintenance job needs and a row count cannot give. A job
/// keeps its own handle open for as long as it lives, so the inode behind it
/// cannot be reused by another file while there is still something to
/// compare.
pub(super) fn base_file_id(f: &std::fs::File) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let m = f.metadata()?;
    Ok((m.dev(), m.ino()))
}

/// The seeds of `cache`, rows of the base whose ids are `ids` at `epoch`, as
/// ids: each filled slot's index, sketch and the ids of its rows. A cache of
/// another epoch has none.
pub(super) fn entry_seed_ids(
    cache: &super::EntrySlotCache,
    ids: &[u64],
    epoch: u64,
) -> Vec<(usize, u16, SmallVec<[u64; 8]>)> {
    if cache.epoch != epoch {
        return Vec::new();
    }
    cache
        .slots
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| {
            let (sketch, rows) = slot.as_ref()?;
            Some((
                i,
                *sketch,
                rows.iter()
                    .filter_map(|&r| ids.get(r as usize).copied())
                    .collect(),
            ))
        })
        .collect()
}

/// `cache` made the cache of `new` at `epoch`, holding `seeds` (from
/// `entry_seed_ids`): each id looked up in `new`, an id it no longer holds or
/// a `deleted` one dropped, a slot left with none empty.
pub(super) fn place_entry_seeds(
    cache: &mut super::EntrySlotCache,
    seeds: Vec<(usize, u16, SmallVec<[u64; 8]>)>,
    new: &Segment,
    deleted: impl Fn(u64) -> bool,
    epoch: u64,
) {
    cache.slots.iter_mut().for_each(|s| *s = None);
    for (i, sketch, ids) in seeds {
        let rows: SmallVec<[VecId; 8]> = ids
            .into_iter()
            .filter(|&id| !deleted(id))
            .filter_map(|id| new.id_to_main_row.get(&id).copied())
            .collect();
        if !rows.is_empty() {
            cache.slots[i] = Some((sketch, rows));
        }
    }
    cache.epoch = epoch;
}

impl DiskVamanaIndex {
    /// True if this index is large enough to benefit from a routed filtered
    /// search (below it, an exact scan of the match set is already cheap). Used
    /// by the background idle-consolidate to decide whether to build the router.
    #[must_use]
    pub fn wants_ivf(&self) -> bool {
        /// Base size at/above which the IVF router pays for itself.
        const IVF_MIN: u32 = 50_000;
        self.ivf.is_none() && self.base.main_n >= IVF_MIN
    }

    /// Build the coarse IVF router over the base segment (the "cells" branch of
    /// hybrid filtered search). In-memory; rebuild after a `consolidate`. Reads
    /// the base vectors once for k-means. `n_cells == 0` picks ~sqrtn.
    ///
    /// # Errors
    /// I/O error if a base vector read fails - that is, before the router
    /// exists. A router that was built but whose sidecar was not durably
    /// published comes back as [`FinishOutcome::CommittedCleanupFailed`]: it
    /// is live for this process, and the error says which window failed and
    /// so what the next open finds (see `SidecarPublish`).
    pub fn build_ivf(&mut self, n_cells: usize, iters: usize) -> FinishResult {
        let n = self.base.main_n;
        if n == 0 {
            // Nothing to route: no router, and nothing left behind either.
            self.ivf = None;
            return Ok(FinishOutcome::Committed);
        }
        let dim = self.dim;
        let mut all = vec![0.0f32; n as usize * dim];
        for r in 0..n {
            let v = self.read_vector(&self.base, r)?;
            all[r as usize * dim..r as usize * dim + dim].copy_from_slice(&v);
        }
        let n_cells = if n_cells == 0 {
            IvfRouter::cells_for(n as usize)
        } else {
            n_cells
        };
        let router = IvfRouter::build(&all, n, dim, n_cells, iters, self.graph_space);
        Ok(self.persist_and_install(router))
    }

    /// Publish the router's sidecar, bound to the live base's generation,
    /// then make the router live. The install happens whatever the publish
    /// did: the router describes the live base, and only its persistence is
    /// in question.
    fn persist_and_install(&mut self, router: IvfRouter) -> FinishOutcome {
        let published = super::base_dir(&self.dir).and_then(|bdir| {
            let id = self.bind_generation(&bdir)?;
            Ok(publish_ivf_sidecar(&bdir, &encode_sidecar(&router, id)))
        });
        self.install_router(router);
        match published {
            Ok(SidecarPublish::Durable) => FinishOutcome::Committed,
            Ok(SidecarPublish::NotPublished(e)) => {
                FinishOutcome::CommittedCleanupFailed(io::Error::new(
                    e.kind(),
                    format!("ivf sidecar not published, the previous one stays: {e}"),
                ))
            }
            Ok(SidecarPublish::PublishedNotDurable(e)) => {
                FinishOutcome::CommittedCleanupFailed(io::Error::new(
                    e.kind(),
                    format!("ivf sidecar published but not durable: {e}"),
                ))
            }
            Err(e) => FinishOutcome::CommittedCleanupFailed(io::Error::new(
                e.kind(),
                format!("ivf sidecar not published: {e}"),
            )),
        }
    }

    /// The generation id a router built from `self.base` is published under,
    /// provided `bdir` - the live base directory - holds that same base.
    ///
    /// The id comes from the segment in memory, read when it was opened; the
    /// directory only has to agree. A base without an id gets one minted,
    /// and only when the directory has none either: the base in memory and
    /// the one on disk are then the same legacy base.
    fn bind_generation(&mut self, bdir: &Path) -> io::Result<[u8; 16]> {
        use super::BaseId;
        let on_disk = base_generation_id(bdir)?;
        match (self.base.id, on_disk) {
            (BaseId::Known(mine), Some(theirs)) if mine == theirs => Ok(mine),
            (BaseId::Absent, None) => {
                let id = ensure_base_generation_id(bdir)?;
                self.base.id = BaseId::Known(id);
                Ok(id)
            }
            (BaseId::Unreadable, _) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the base's generation id was unreadable when it was opened",
            )),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the live base directory holds another generation than the base the router was built from",
            )),
        }
    }

    /// Begin an OFF-THREAD IVF rebuild: dup the base vectors fd (O(1)). `None`
    /// if the base is empty. The read + k-means happen in [`IvfJob::build`].
    ///
    /// # Errors
    ///
    /// I/O error if the fd cannot be duped.
    pub fn ivf_begin(&self, n_cells: usize, iters: usize) -> io::Result<Option<IvfJob>> {
        let n = self.base.main_n;
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(IvfJob {
            seg_file: self.base.vectors_file.try_clone()?,
            n,
            dim: self.dim,
            n_cells,
            iters,
            space: self.graph_space,
        }))
    }

    /// Install the router built off-thread (short, exclusive) and persist it.
    ///
    /// # Errors
    ///
    /// The job was built from a base this index no longer holds. Nothing is
    /// written and nothing is installed: the router describes rows that were
    /// replaced while it was being built, and `adopt_base` dropped the old
    /// one precisely so it would not be used. The rebuild is the next tick's,
    /// which is why this is an error BEFORE the commit point rather than an
    /// outcome after it.
    pub fn ivf_finish(&mut self, built: IvfBuilt) -> FinishResult {
        if base_file_id(&built.base_file)? != base_file_id(&self.base.vectors_file)? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ivf job built for a base this index has replaced",
            ));
        }
        Ok(self.persist_and_install(built.router))
    }

    /// Take a rebuilt base, and with it everything that described the OLD
    /// one.
    ///
    /// The IVF router holds one cell id per base row and the attribute column
    /// one value per base row: both are indexed BY ROW, so a base whose rows
    /// were rebuilt, reordered or removed leaves them describing positions
    /// that now mean something else. The failure is not a crash, it is a
    /// filtered search answering about other rows - `refresh_zonemap` only
    /// compares LENGTHS, so a rebuild that happens to keep the row count
    /// would pair the new base with the old column and look healthy.
    ///
    /// Every path that installs a base goes through here, which is the point:
    /// a third one added later gets the invalidation by construction instead
    /// of having to remember it. `a_base_swap_always_invalidates_what_indexes_it`
    /// is the sentinel that says so.
    pub(super) fn adopt_base(&mut self, mut base: Segment) {
        // The old base's bytes pay for the new one's cache.
        self.base.row_cache = None;
        self.take_into_cache(&mut base);
        // The entry cache carries over, its rows the old base's: each seed's
        // id looked up in the new base, an id it no longer holds or a deleted
        // one dropped, a slot left with none emptied; then it is the new
        // epoch's. A seed changes where the walk starts and so, with the beam
        // bounded, what it returns: a carried seed is a live row of the new
        // base, never a stale one.
        let epoch = self.base_epoch + 1;
        if let Some(cache) = &self.entry_cache {
            let mut cache = cache.lock().expect("entry cache poisoned");
            let seeds = entry_seed_ids(&cache, &self.base.ids, self.base_epoch);
            place_entry_seeds(
                &mut cache,
                seeds,
                &base,
                |id| self.tombstones.contains_key(&id),
                epoch,
            );
        }
        self.base_epoch = epoch;
        self.base = base;
        self.ivf = None;
        self.attr = None;
        // Invalidating what describes the old base is half of it: a rebuild
        // that STARTED on that base can still come back and ask to be
        // installed, and the length check it would meet says nothing about
        // which rows it routed. `ivf_finish` is where that one is caught.
    }

    /// Publish a router and the state derived from it, together.
    ///
    /// The member lists are ordered by the base's external ids, so they are
    /// only meaningful beside the base they were built from; preparing them
    /// HERE, before the swap, is what keeps "a router is installed" and "its
    /// members describe this base" from being two separate things a later
    /// caller has to remember to do in order. Every install goes through this
    /// one function for the same reason every base swap goes through
    /// `adopt_base`.
    fn install_router(&mut self, mut router: IvfRouter) {
        router.attach_members(&self.base.ids);
        self.ivf = Some(Box::new(router));
        self.refresh_zonemap();
    }

    /// Load the persisted IVF router if it belongs to the live base; record
    /// what happened either way. A refused sidecar is counted and leaves the
    /// index without a router, which `wants_ivf` then asks to rebuild - it is
    /// never adopted because it looks the right shape.
    pub(super) fn load_ivf(&mut self) {
        self.ivf_verdict = match self.read_ivf_sidecar() {
            Ok(Some(router)) => {
                self.install_router(router);
                IvfSidecarVerdict::Adopted
            }
            Ok(None) => IvfSidecarVerdict::Absent,
            Err(verdict) => {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::IvfSidecarRejected);
                verdict
            }
        };
    }

    /// The live base's sidecar, `None` if it has none.
    fn read_ivf_sidecar(&self) -> Result<Option<IvfRouter>, IvfSidecarVerdict> {
        let bdir = super::base_dir(&self.dir).map_err(|_| IvfSidecarVerdict::Unreadable)?;
        let bytes = match read_bounded(
            &sidecar_path(&bdir),
            sidecar_limit(self.base.main_n as usize, self.dim),
        ) {
            Ok(Some(b)) => b,
            Ok(None) => return Err(IvfSidecarVerdict::Shape),
            // A router at the index level of a slot layout predates the
            // binding: a migration to report, not a store without a router.
            // The next base install reclaims the file.
            Err(e)
                if e.kind() == io::ErrorKind::NotFound
                    && bdir != self.dir
                    && sidecar_path(&self.dir).exists() =>
            {
                return Err(IvfSidecarVerdict::Legacy);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(IvfSidecarVerdict::Unreadable),
        };
        let id = match self.base.id {
            super::BaseId::Known(id) => Some(id),
            super::BaseId::Absent => None,
            super::BaseId::Unreadable => return Err(IvfSidecarVerdict::Unreadable),
        };
        let base = BaseIdentity {
            id,
            n: self.base.main_n as usize,
            dim: self.dim,
            space: self.graph_space,
        };
        check_sidecar(&bytes, base).map(Some)
    }

    /// What the last open did with the persisted router.
    #[must_use]
    pub fn ivf_sidecar_verdict(&self) -> IvfSidecarVerdict {
        self.ivf_verdict
    }

    /// Load the live base's attribute column, if present and sized to it.
    /// Best-effort: a missing or wrong-sized file just leaves `attr` unset.
    pub(super) fn load_attr(&mut self) {
        let Ok(bdir) = super::base_dir(&self.dir) else {
            return;
        };
        let n = self.base.main_n as usize;
        let Ok(Some(bytes)) = read_bounded(&bdir.join(ATTR_FILE), n as u64 * 8) else {
            return;
        };
        if bytes.len() != n * 8 {
            return;
        }
        let attr: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        self.attr = Some(attr);
    }

    /// (Re)build the router's zone-map from the attribute column. Called after
    /// any router install and by [`set_attr`]; the zone-map is RAM-only (not in
    /// the IVF sidecar), so it must be rebuilt whenever either side changes.
    fn refresh_zonemap(&mut self) {
        if let (Some(r), Some(a)) = (self.ivf.as_mut(), self.attr.as_ref())
            && a.len() == r.len()
        {
            r.set_zonemap(a);
        }
    }

    /// Attach a u64 attribute column (one value per BASE row, in row order) for
    /// range-filtered search. Persists it beside this base, and builds the
    /// router zone-map if the IVF router is present. A replaced base has rows in
    /// another order and no column until this is called on it. The column is opaque - a time axis, an
    /// importance score, any monotone-comparable key.
    ///
    /// # Errors
    /// I/O error if the sidecar write fails.
    ///
    /// # Panics
    /// Panics if `attr.len()` does not equal the base row count.
    pub fn set_attr(&mut self, attr: &[u64]) -> io::Result<()> {
        assert_eq!(
            attr.len(),
            self.base.main_n as usize,
            "attr/base-rows mismatch"
        );
        let mut bytes = Vec::with_capacity(attr.len() * 8);
        for &a in attr {
            bytes.extend_from_slice(&a.to_le_bytes());
        }
        // Whole or not at all: a crash must not leave a column of the right
        // length with another column's rows in it.
        let bdir = super::base_dir(&self.dir)?;
        let tmp = bdir.join(ATTR_TMP_FILE);
        let mut f = super::fsx::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        super::fsx::rename(&tmp, &bdir.join(ATTR_FILE))?;
        super::fsx::sync_dir(&bdir)?;
        self.attr = Some(attr.to_vec());
        self.refresh_zonemap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

    /// A base and the two things that index it BY ROW, so a swap has
    /// something to invalidate.
    fn index_with_row_indexed_state(dir: &std::path::Path, n: usize) -> DiskVamanaIndex {
        let dim = 8;
        let vectors: Vec<f32> = (0..n * dim).map(|i| (i % 97) as f32 / 97.0).collect();
        let ids: Vec<u64> = (0..n as u64).collect();
        VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default())
            .save(dir)
            .unwrap();
        let mut idx = DiskVamanaIndex::open(dir).unwrap();
        let attr: Vec<u64> = (0..n as u64).collect();
        idx.set_attr(&attr).unwrap();
        idx.build_ivf(4, 2).unwrap().expect_clean();
        assert!(
            idx.ivf.is_some() && idx.attr.is_some(),
            "the fixture built neither, so an invalidation would prove nothing"
        );
        idx
    }

    /// The invariant, stated where it can be checked: a base swap takes the
    /// router and the attribute column with it.
    ///
    /// Both are indexed by base row. A rebuilt base means those positions
    /// describe other rows, and the damage is a filtered search answering
    /// about the wrong ones - not a crash. `refresh_zonemap` compares only
    /// LENGTHS, so a rebuild that kept the row count would pair the new base
    /// with the old column and look healthy.
    #[test]
    fn a_base_swap_always_invalidates_what_indexes_it() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_with_row_indexed_state(tmp.path(), 64);
        // A second, independent read of the same base: what a rebuild hands
        // over, without needing a rebuild to produce it.
        let (base, _, _) = super::super::open_segment(
            tmp.path(),
            crate::QuantKind::Int8,
            false,
            false,
            false,
            crate::Space::Cosine,
        )
        .unwrap();
        idx.adopt_base(base);
        assert!(idx.ivf.is_none(), "the router survived a base swap");
        assert!(
            idx.attr.is_none(),
            "the attribute column survived a base swap"
        );
    }

    /// The textual half of the same guarantee: one assignment, inside the
    /// helper. A sentinel over the source rather than over behaviour, because
    /// what it guards is a path that does not exist yet - the third one
    /// someone adds, which would compile and pass every test while leaving an
    /// index describing rows it no longer has.
    #[test]
    fn nothing_else_installs_a_base() {
        // Built at runtime: written out, the pattern would appear in this
        // test's own source and the sentinel would count itself.
        let needle = format!("self.{} = ", "base");
        let mut found = Vec::new();
        for file in ["lsm.rs", "ivf.rs", "mod.rs", "search.rs"] {
            // `file!()` is workspace-relative and the test runs from the
            // crate root, so the manifest directory is what resolves.
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/vamana")
                .join(file);
            let Ok(src) = std::fs::read_to_string(&path) else {
                continue;
            };
            for (n, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                if code.contains(&needle) {
                    found.push(format!("{file}:{}", n + 1));
                }
            }
        }
        assert_eq!(
            found.len(),
            1,
            "a base is installed in {} places; every one of them must invalidate \
             the router and the attribute column, which is what `adopt_base` is \
             for: {found:?}",
            found.len()
        );
        assert!(
            found[0].starts_with("ivf.rs"),
            "the one assignment must be the helper's: {found:?}"
        );
    }

    /// The router half of `nothing_else_installs_a_base`, for the same
    /// reason: the member lists are ordered by the base's external ids, so a
    /// router published by a path that did not prepare them would route with
    /// no members (falling back silently, forever) or with another base's
    /// order. One assignment, in the helper.
    #[test]
    fn nothing_else_installs_a_router() {
        let needle = format!("self.{} = Some(", "ivf");
        let mut found = Vec::new();
        for file in ["lsm.rs", "ivf.rs", "mod.rs", "search.rs"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/vamana")
                .join(file);
            let Ok(src) = std::fs::read_to_string(&path) else {
                continue;
            };
            for (n, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                if code.contains(&needle) {
                    found.push(format!("{file}:{}", n + 1));
                }
            }
        }
        assert_eq!(
            found.len(),
            1,
            "a router is installed in {} places; every one of them must attach \
             the member lists of the base it describes first, which is what \
             `install_router` is for: {found:?}",
            found.len()
        );
    }

    /// A router's member lists belong to the base whose ids ordered them.
    ///
    /// Within a cell the rows are ordered by EXTERNAL id, because that is the
    /// order a match set arrives in and the one the reference probe gathers in.
    /// A base replaced by one with the same rows under different ids changes
    /// that order completely, and lists carried over from before would order
    /// the shortlist by ids no row has any more.
    #[test]
    fn member_lists_follow_the_ids_of_the_base_they_describe() {
        let tmp = tempfile::TempDir::new().unwrap();
        let n = 64usize;
        let idx = index_with_row_indexed_state(tmp.path(), n);
        let cells = 4;
        for c in 0..cells {
            let rows = idx.ivf.as_ref().unwrap().members_of_cell(c);
            assert!(
                rows.windows(2).all(|w| w[0] < w[1]),
                "ids ascend with the rows here, so the members must too: {rows:?}"
            );
        }

        // The same vectors under ids that run the other way: same cardinality,
        // same cells, every member list reversed.
        let other = tempfile::TempDir::new().unwrap();
        let dim = 8;
        let vectors: Vec<f32> = (0..n * dim).map(|i| (i % 97) as f32 / 97.0).collect();
        let ids: Vec<u64> = (0..n as u64).rev().collect();
        VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default())
            .save(other.path())
            .unwrap();
        let (base, _, _) = super::super::open_segment(
            other.path(),
            crate::QuantKind::Int8,
            false,
            false,
            false,
            crate::Space::Cosine,
        )
        .unwrap();
        let mut idx = idx;
        idx.adopt_base(base);
        assert_eq!(idx.base.main_n as usize, n, "same cardinality, other ids");
        assert_eq!(idx.base.ids[0], n as u64 - 1, "the ids really did change");
        // The adopted base lives in another directory, so its router must not
        // be published into this one: the router is live, its sidecar refused.
        let out = idx.build_ivf(cells, 2).unwrap();
        assert!(
            out.cleanup_error().is_some(),
            "published into another base's directory"
        );
        for c in 0..cells {
            let rows = idx.ivf.as_ref().unwrap().members_of_cell(c);
            assert!(
                rows.windows(2).all(|w| w[0] > w[1]),
                "members still ordered by the ids of the base that is gone: {rows:?}"
            );
        }
    }

    /// The other caller of `adopt_base`. The consolidate path had a test and
    /// this one did not, which is exactly the shape of gap a helper is meant
    /// to close and a fixture is meant to prove closed.
    #[test]
    fn a_delete_patch_invalidates_the_router_too() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_with_row_indexed_state(tmp.path(), 64);
        idx.delete(1).unwrap();
        let job = idx
            .delete_patch_begin()
            .unwrap()
            .expect("a tombstoned row is something to reclaim");
        let built = job.build(tmp.path()).unwrap();
        idx.delete_patch_finish(built).unwrap().expect_clean();
        assert!(idx.ivf.is_none(), "the router survived a delete patch");
        assert!(idx.attr.is_none(), "the attribute column survived one");
    }

    /// What the router holds is counted where an index's memory is counted,
    /// and stops being counted when the base it describes is replaced.
    ///
    /// Not a query cache: nothing evicts it and it lives as long as the base,
    /// so an admission decision that could not see it would admit against
    /// memory already committed.
    #[test]
    fn the_router_and_its_members_are_counted_and_released() {
        let tmp = tempfile::TempDir::new().unwrap();
        let n = 64usize;
        let mut idx = index_with_row_indexed_state(tmp.path(), n);
        // The same index without what the router adds, so the difference is
        // the router's and not a number large enough to hide it.
        let other = tempfile::TempDir::new().unwrap();
        let bare = {
            let dim = 8;
            let vectors: Vec<f32> = (0..n * dim).map(|i| (i % 97) as f32 / 97.0).collect();
            let ids: Vec<u64> = (0..n as u64).collect();
            VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default())
                .save(other.path())
                .unwrap();
            let mut bare = DiskVamanaIndex::open(other.path()).unwrap();
            bare.set_attr(&(0..n as u64).collect::<Vec<_>>()).unwrap();
            bare.memory_breakdown()
        };
        assert_eq!(bare.router_heap, 0, "nothing to count without a router");
        let with = idx.memory_breakdown();
        assert!(
            with.router_heap as usize >= n * 4 + 5 * 4,
            "the member lists are not in the accounting: {} bytes",
            with.router_heap
        );
        // Two builds need not link the same rows, and a graph is charged by
        // its links.
        let but_graph = |m: &super::super::IndexMemory| m.estimated_heap_bytes() - m.graph_heap;
        assert_eq!(
            but_graph(&with) - but_graph(&bare),
            with.router_heap,
            "counted in the breakdown and dropped from the total an admission              decision actually reads"
        );
        let resident = idx.resident_bytes();
        assert!(resident as u64 >= with.router_heap);

        let (base, _, _) = super::super::open_segment(
            tmp.path(),
            crate::QuantKind::Int8,
            false,
            false,
            false,
            crate::Space::Cosine,
        )
        .unwrap();
        idx.adopt_base(base);
        assert_eq!(idx.memory_breakdown().router_heap, 0, "released");
        assert!(idx.resident_bytes() < resident);
    }

    // ---- persistent binding of the sidecar to its base generation ----

    use super::{BaseIdentity, IvfSidecarVerdict as V, SidecarPublish};
    use crate::failpoint::{self, WriteFailpoint};
    use std::path::{Path, PathBuf};

    /// Where the live base's sidecar lives: inside the base's own directory.
    fn sidecar(dir: &Path) -> PathBuf {
        super::super::base_dir(dir).unwrap().join(super::IVF_FILE)
    }

    /// An index over `ids` with vectors from `vec_of(row, j)`, router built.
    fn index_of(dir: &Path, ids: &[u64], vec_of: impl Fn(usize, usize) -> f32) -> DiskVamanaIndex {
        let dim = 8;
        let vectors: Vec<f32> = (0..ids.len() * dim)
            .map(|i| vec_of(i / dim, i % dim))
            .collect();
        VamanaIndex::build(vectors, ids.to_vec(), dim, &VamanaConfig::default())
            .save(dir)
            .unwrap();
        let mut idx = DiskVamanaIndex::open(dir).unwrap();
        idx.build_ivf(4, 2).unwrap().expect_clean();
        assert!(idx.ivf.is_some());
        idx
    }

    fn identity_of(dir: &Path, n: usize) -> BaseIdentity {
        let bdir = super::super::base_dir(dir).unwrap();
        BaseIdentity {
            id: super::base_generation_id(&bdir).unwrap(),
            n,
            dim: 8,
            space: crate::Space::Cosine,
        }
    }

    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap() {
            let e = e.unwrap();
            let t = to.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                copy_dir(&e.path(), &t);
            } else {
                std::fs::copy(e.path(), t).unwrap();
            }
        }
    }

    fn ids(n: u64) -> Vec<u64> {
        (0..n).collect()
    }

    fn wave(r: usize, j: usize) -> f32 {
        ((r * 8 + j) % 97) as f32 / 97.0
    }

    fn other_wave(r: usize, j: usize) -> f32 {
        ((r * 31 + j * 7) % 89) as f32 / 89.0 - 0.5
    }

    /// Rows whose squared norm is finite in `f32`, which is all the server asks
    /// of a row, train a router the next open must adopt. Training does not
    /// normalize, so a centroid is as long as its rows.
    #[test]
    fn a_router_trained_on_admitted_rows_is_adopted_by_the_next_open() {
        let tmp = tempfile::TempDir::new().unwrap();
        let long = |r: usize, j: usize| if j == 0 { 1.5e19 } else { wave(r, j) };
        let squared: f32 = (0..8).map(|j| long(0, j) * long(0, j)).sum();
        assert!(
            squared.is_finite(),
            "the fixture's row would be refused at ingress"
        );
        let idx = index_of(tmp.path(), &ids(64), long);
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(
            idx.ivf_sidecar_verdict(),
            V::Adopted,
            "the open refused what training wrote"
        );
    }

    /// The router narrows what the walk would have found, so it is trained,
    /// probed and read back in the graph's space, not in the one the index
    /// scores in.
    #[test]
    fn a_router_works_in_the_graphs_space() {
        use crate::contract::{GraphKind, IndexContract};
        use crate::{Placement, Space};
        let tmp = tempfile::TempDir::new().unwrap();
        drop(index_of(tmp.path(), &ids(64), wave));
        let tier = super::super::read_tier(tmp.path()).unwrap();
        let l = DiskVamanaIndex::open(tmp.path()).unwrap().l_search() as u32;
        let mixed =
            IndexContract::with_defaults(Space::Dot, GraphKind::Vamana, Space::Cosine, tier, l);
        let open = || {
            DiskVamanaIndex::open_with_contract(tmp.path(), &mixed, Placement::default(), false)
                .unwrap()
        };
        let space = |idx: &DiskVamanaIndex| idx.ivf.as_ref().expect("a router").space();

        let mut idx = open();
        assert_eq!(space(&idx), Space::Cosine, "read back");
        idx.build_ivf(4, 2).unwrap().expect_clean();
        assert_eq!(space(&idx), Space::Cosine, "built in place");
        let job = idx.ivf_begin(4, 2).unwrap().expect("rows to route");
        let built = job.build().unwrap();
        idx.ivf_finish(built).unwrap().expect_clean();
        assert_eq!(space(&idx), Space::Cosine, "built off-thread");
    }

    /// `iters = 0` publishes the seeds as they are bounded, and training leaves
    /// the saved rows byte for byte as they were.
    #[test]
    fn a_router_with_no_iteration_is_adopted_and_the_rows_stay_as_saved() {
        let tmp = tempfile::TempDir::new().unwrap();
        let long = |r: usize, j: usize| if j == 0 { 1.5e19 } else { wave(r, j) };
        let mut idx = index_of(tmp.path(), &ids(64), long);
        let vectors = super::super::base_dir(tmp.path())
            .unwrap()
            .join(super::super::VECTORS_FILE);
        let saved = std::fs::read(&vectors).unwrap();
        idx.build_ivf(4, 0).unwrap().expect_clean();
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(
            idx.ivf_sidecar_verdict(),
            V::Adopted,
            "the open refused the seeds"
        );
        assert_eq!(
            std::fs::read(&vectors).unwrap(),
            saved,
            "training changed the rows"
        );
    }

    /// Identical rows all go to the first cell and leave the rest empty: an
    /// empty cell keeps its seed, which must already be within the limit.
    #[test]
    fn a_cell_left_empty_keeps_a_seed_the_next_open_adopts() {
        let tmp = tempfile::TempDir::new().unwrap();
        let same = |_: usize, j: usize| if j == 0 { 1.5e19 } else { 0.0 };
        let idx = index_of(tmp.path(), &ids(64), same);
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(
            idx.ivf_sidecar_verdict(),
            V::Adopted,
            "the open refused an empty cell's seed"
        );
    }

    /// A base with no rows has nothing to route, so nothing
    /// is written and nothing is read back.
    #[test]
    fn an_empty_base_writes_and_reads_no_sidecar() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 8, 32).unwrap();
        assert_eq!(idx.base.main_n, 0, "the fixture did not empty the base");
        idx.build_ivf(4, 2).unwrap().expect_clean();
        assert!(!sidecar(tmp.path()).exists(), "a sidecar for zero rows");
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.ivf.is_none());
        assert_eq!(idx.ivf_sidecar_verdict(), V::Absent);
    }

    /// The live base's own sidecar is adopted, byte for
    /// byte the router that was written, and it lives in the base's slot -
    /// not beside it, where a base swap would leave it behind.
    #[test]
    fn the_sidecar_of_the_live_base_is_adopted_as_written() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_of(tmp.path(), &ids(64), wave);
        idx.insert(1_000, &[0.25; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
        idx.build_ivf(4, 2).unwrap().expect_clean();
        let written = idx.ivf.as_ref().unwrap().to_bytes();
        let bdir = super::super::base_dir(tmp.path()).unwrap();
        assert_ne!(bdir, tmp.path(), "the fixture must be on the slot layout");
        assert!(
            sidecar(tmp.path()).exists(),
            "not published in the base slot"
        );
        assert!(
            !tmp.path().join(super::IVF_FILE).exists(),
            "published beside the slot"
        );
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(idx.ivf_sidecar_verdict(), V::Adopted);
        assert_eq!(idx.ivf.as_ref().unwrap().to_bytes(), written);
    }

    /// Every base carries its own generation id, published with it: a new
    /// base gets a new one even when it holds the same ids and the same
    /// vectors.
    #[test]
    fn every_base_carries_its_own_generation_id() {
        let a = tempfile::TempDir::new().unwrap();
        let b = tempfile::TempDir::new().unwrap();
        let mut ia = index_of(a.path(), &ids(64), wave);
        let _ib = index_of(b.path(), &ids(64), wave);
        let id_a = identity_of(a.path(), 64)
            .id
            .expect("a saved base has an id");
        let id_b = identity_of(b.path(), 64)
            .id
            .expect("a saved base has an id");
        assert_ne!(id_a, id_b, "two bases with identical content share an id");
        ia.insert(1_000, &[0.25; 8]).unwrap();
        ia.consolidate().unwrap().expect_clean();
        let id_a2 = identity_of(a.path(), 65)
            .id
            .expect("a consolidated base has an id");
        assert_ne!(id_a, id_a2, "a consolidate kept the old generation id");
    }

    /// Another base of the same shape: (a) other ids and vectors,
    /// (b) SAME ids, same order, same width, other vectors - which a
    /// fingerprint of the ids and a checksum both let through - and (c) the
    /// same path dropped and recreated with identical data.
    #[test]
    fn a_sidecar_of_another_base_of_the_same_shape_is_refused_for_its_generation() {
        let live = tempfile::TempDir::new().unwrap();
        let _l = index_of(live.path(), &ids(64), wave);
        drop(_l);
        let reopen_with = |bytes: &[u8]| {
            std::fs::write(sidecar(live.path()), bytes).unwrap();
            DiskVamanaIndex::open(live.path()).unwrap()
        };

        let other = tempfile::TempDir::new().unwrap();
        let other_ids: Vec<u64> = (500..564).collect();
        drop(index_of(other.path(), &other_ids, other_wave));
        let idx = reopen_with(&std::fs::read(sidecar(other.path())).unwrap());
        assert!(idx.ivf.is_none(), "(a) other ids, other vectors");
        assert_eq!(idx.ivf_sidecar_verdict(), V::Generation, "(a)");
        drop(idx);

        let twin = tempfile::TempDir::new().unwrap();
        drop(index_of(twin.path(), &ids(64), other_wave));
        let idx = reopen_with(&std::fs::read(sidecar(twin.path())).unwrap());
        assert!(idx.ivf.is_none(), "(b) same ids and order, other vectors");
        assert_eq!(idx.ivf_sidecar_verdict(), V::Generation, "(b)");
        drop(idx);

        let old = std::fs::read(sidecar(live.path())).unwrap();
        std::fs::remove_dir_all(live.path()).unwrap();
        VamanaIndex::build(
            (0..64 * 8).map(|i| wave(i / 8, i % 8)).collect(),
            ids(64),
            8,
            &VamanaConfig::default(),
        )
        .save(live.path())
        .unwrap();
        let idx = reopen_with(&old);
        assert!(idx.ivf.is_none(), "(c) DROP -> CREATE with identical data");
        assert_eq!(idx.ivf_sidecar_verdict(), V::Generation, "(c)");
        drop(idx);

        // (d) A base with no generation id owns no sidecar, whatever id the
        // sidecar carries: it has nothing to be bound to.
        let bdir = super::super::base_dir(live.path()).unwrap();
        std::fs::remove_file(bdir.join(super::super::BASE_ID_FILE)).unwrap();
        let idx = reopen_with(&old);
        assert!(
            idx.ivf.is_none(),
            "(d) a base without an id adopted a sidecar"
        );
        assert_eq!(idx.ivf_sidecar_verdict(), V::Generation, "(d)");
    }

    /// The checksum and the binding are two checks with two
    /// answers. Every single-bit flip is caught - by the header check where
    /// it hits the magic or the version, by the checksum everywhere else -
    /// and every truncation is refused without a panic. An intact sidecar of
    /// another generation is refused for its generation, not its checksum.
    #[test]
    fn damage_is_refused_for_its_checksum_and_another_generation_for_its_binding() {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = index_of(tmp.path(), &ids(64), wave);
        let live = identity_of(tmp.path(), 64);
        let good = std::fs::read(sidecar(tmp.path())).unwrap();
        drop(idx);
        assert!(
            super::check_sidecar(&good, live).is_ok(),
            "the good one must pass"
        );

        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 0x10;
            let want = match i {
                0..4 => V::Legacy,
                4..8 => V::Version,
                _ => V::Checksum,
            };
            assert_eq!(
                super::check_sidecar(&bad, live).err(),
                Some(want),
                "bit flipped at byte {i}"
            );
        }
        for len in 0..good.len() {
            assert!(
                super::check_sidecar(&good[..len], live).is_err(),
                "truncated to {len} bytes"
            );
        }

        let other = tempfile::TempDir::new().unwrap();
        drop(index_of(other.path(), &ids(64), other_wave));
        let foreign = std::fs::read(sidecar(other.path())).unwrap();
        assert_eq!(
            super::check_sidecar(&foreign, live).err(),
            Some(V::Generation)
        );

        // Shape and body are checked on an intact sidecar of this generation.
        let id = live.id.unwrap();
        let wide = crate::ivf_router::IvfRouter::build(
            &vec![0.5; 64 * 4],
            64,
            4,
            4,
            2,
            crate::Space::Cosine,
        );
        assert_eq!(
            super::check_sidecar(&super::encode_sidecar(&wide, id), live).err(),
            Some(V::Shape)
        );
        let short = crate::ivf_router::IvfRouter::build(
            &vec![0.5; 63 * 8],
            63,
            8,
            4,
            2,
            crate::Space::Cosine,
        );
        assert_eq!(
            super::check_sidecar(&super::encode_sidecar(&short, id), live).err(),
            Some(V::Shape)
        );
        // A NaN centroid or a cell id past the table, in an intact sidecar of
        // this generation: refused for the body.
        // Layout: header, then the router's own bytes, then a CRC32C of all
        // that precedes it. The body is edited in place and the checksum
        // recomputed, so only the body check can object.
        let raw_len = super::check_sidecar(&good, live).unwrap().to_bytes().len();
        let head = good.len() - 4 - raw_len;
        let body = |f: &dyn Fn(&mut [u8])| {
            let mut b = good.clone();
            let end = b.len() - 4;
            f(&mut b[head..end]);
            let crc = crc32c::crc32c(&b[..end]);
            b[end..].copy_from_slice(&crc.to_le_bytes());
            super::check_sidecar(&b, live).err()
        };
        assert_eq!(
            body(&|b| b[12..16].copy_from_slice(&f32::NAN.to_le_bytes())),
            Some(V::Body),
            "NaN centroid"
        );
        assert_eq!(
            body(&|b| {
                let l = b.len() - 4;
                b[l..].copy_from_slice(&9_999u32.to_le_bytes());
            }),
            Some(V::Body),
            "cell out of range"
        );
    }

    /// Every path that replaces the base leaves the old router
    /// behind. The new slot has no sidecar; an old slot that survived with
    /// its sidecar is not read; the old sidecar copied into the new slot is
    /// refused for its generation.
    #[test]
    fn a_base_replacement_leaves_the_old_router_behind_on_every_path() {
        type Replace = fn(&mut DiskVamanaIndex, &Path);
        let paths: [(&str, Replace); 3] = [
            ("inline consolidate", |idx, _| {
                idx.insert(1_000, &[0.25; 8]).unwrap();
                idx.consolidate().unwrap().expect_clean();
            }),
            ("background consolidate", |idx, dir| {
                idx.insert(1_000, &[0.25; 8]).unwrap();
                let job = idx.consolidate_begin().unwrap().expect("a delta to fold");
                let built = job.build(dir).unwrap();
                idx.consolidate_finish(built).unwrap().expect_clean();
            }),
            ("delete patch", |idx, dir| {
                idx.delete(1).unwrap();
                let job = idx
                    .delete_patch_begin()
                    .unwrap()
                    .expect("a tombstone to reclaim");
                let built = job.build(dir).unwrap();
                idx.delete_patch_finish(built).unwrap().expect_clean();
            }),
        ];
        for (name, replace) in paths {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = index_of(tmp.path(), &ids(64), wave);
            // Start from the slot layout, so an old SLOT exists to survive.
            idx.insert(2_000, &[0.5; 8]).unwrap();
            idx.consolidate().unwrap().expect_clean();
            idx.build_ivf(4, 2).unwrap().expect_clean();
            let old_slot = super::super::base_dir(tmp.path()).unwrap();
            let old = std::fs::read(sidecar(tmp.path())).unwrap();

            replace(&mut idx, tmp.path());
            assert!(idx.ivf.is_none(), "{name}: router survived in memory");
            assert!(
                !sidecar(tmp.path()).exists(),
                "{name}: the new slot has a sidecar"
            );
            drop(idx);

            std::fs::create_dir_all(&old_slot).unwrap();
            std::fs::write(old_slot.join(super::IVF_FILE), &old).unwrap();
            let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert!(
                idx.ivf.is_none(),
                "{name}: read the router of a surviving old slot"
            );
            assert_eq!(idx.ivf_sidecar_verdict(), V::Absent, "{name}");
            drop(idx);

            std::fs::write(sidecar(tmp.path()), &old).unwrap();
            let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert!(
                idx.ivf.is_none(),
                "{name}: adopted the old router copied into the new slot"
            );
            assert_eq!(idx.ivf_sidecar_verdict(), V::Generation, "{name}");
        }
    }

    /// Each publish window has its own outcome. A failure before
    /// the rename leaves the previously published sidecar in place and no
    /// temporary behind; a failure at the directory sync leaves the new one
    /// visible but not certified durable. The router is live either way.
    #[test]
    fn each_publish_window_reports_what_an_open_will_find() {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = index_of(tmp.path(), &ids(64), wave);
        let bdir = super::super::base_dir(tmp.path()).unwrap();
        let before = std::fs::read(sidecar(tmp.path())).unwrap();
        let id = identity_of(tmp.path(), 64).id.unwrap();
        let rebuilt = crate::ivf_router::IvfRouter::build(
            &(0..64 * 8)
                .map(|i| wave(i / 8, i % 8))
                .collect::<Vec<f32>>(),
            64,
            8,
            5,
            2,
            crate::Space::Cosine,
        );
        let next = super::encode_sidecar(&rebuilt, id);
        assert_ne!(
            before, next,
            "the fixture needs a different router to publish"
        );
        drop(idx);
        let leftovers = || {
            std::fs::read_dir(&bdir)
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .contains("tmp")
                })
                .count()
        };

        failpoint::arm(WriteFailpoint::IvfSidecarWrite);
        let out = super::publish_ivf_sidecar(&bdir, &next);
        failpoint::disarm_all();
        assert!(
            failpoint::fired(WriteFailpoint::IvfSidecarWrite),
            "the write window was never entered"
        );
        assert!(matches!(out, SidecarPublish::NotPublished(_)), "{out:?}");
        assert_eq!(
            std::fs::read(sidecar(tmp.path())).unwrap(),
            before,
            "the previous sidecar was touched"
        );
        assert_eq!(leftovers(), 0, "a temporary was left behind");

        failpoint::arm(WriteFailpoint::IvfSidecarDirSync);
        let out = super::publish_ivf_sidecar(&bdir, &next);
        failpoint::disarm_all();
        assert!(
            failpoint::fired(WriteFailpoint::IvfSidecarDirSync),
            "the sync window was never entered"
        );
        assert!(
            matches!(out, SidecarPublish::PublishedNotDurable(_)),
            "{out:?}"
        );
        assert_eq!(
            std::fs::read(sidecar(tmp.path())).unwrap(),
            next,
            "renamed, so visible"
        );

        assert!(matches!(
            super::publish_ivf_sidecar(&bdir, &before),
            SidecarPublish::Durable
        ));
        assert_eq!(std::fs::read(sidecar(tmp.path())).unwrap(), before);
        assert_eq!(leftovers(), 0);

        // Through the index: the router stays live, the outcome says the
        // publish failed, and a reopen finds the router published before.
        let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        failpoint::arm(WriteFailpoint::IvfSidecarWrite);
        let out = idx.build_ivf(5, 2).unwrap();
        failpoint::disarm_all();
        assert!(failpoint::fired(WriteFailpoint::IvfSidecarWrite));
        assert!(
            out.cleanup_error().is_some(),
            "a failed publish reported as clean"
        );
        assert!(idx.ivf.is_some(), "the router must be live in this process");
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(idx.ivf_sidecar_verdict(), V::Adopted);
        let published = super::check_sidecar(&before, identity_of(tmp.path(), 64)).unwrap();
        assert_eq!(
            idx.ivf.as_ref().unwrap().to_bytes(),
            published.to_bytes(),
            "not the router published before"
        );
    }

    /// The sidecar is named only through the base
    /// directory, and no publish or removal of it discards its error.
    #[test]
    fn the_sidecar_is_reached_only_through_the_base_directory() {
        let src = |f: &str| {
            let s = std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("src/vamana")
                    .join(f),
            )
            .unwrap();
            s.split("#[cfg(test)]\nmod tests")
                .next()
                .unwrap()
                .to_string()
        };
        for f in ["lsm.rs", "mod.rs", "search.rs"] {
            let code = src(f);
            assert!(
                !code.contains("IVF_FILE"),
                "{f} names the IVF sidecar; only ivf.rs may"
            );
        }
        let code = src("ivf.rs");
        let uses: Vec<&str> = code
            .lines()
            .filter(|l| l.contains("IVF_FILE") && !l.trim_start().starts_with("use "))
            .collect();
        assert_eq!(
            uses.len(),
            1,
            "the sidecar path must be built in exactly one place: {uses:#?}"
        );
        assert!(
            uses[0].contains("bdir"),
            "and from the base directory: {}",
            uses[0]
        );
        // The base install removes what the new base supersedes: none of it
        // may discard its error either.
        let modrs = src("mod.rs");
        let install = &modrs[modrs.find("fn install_base_generation(").unwrap()..];
        let install = &install[..install.find("\n}\n").unwrap()];
        assert!(
            !install.contains("let _ ="),
            "install_base_generation discards an error"
        );
        for (n, l) in code.lines().enumerate() {
            if l.contains("let _ =") {
                assert!(
                    !(l.contains("sidecar") || l.contains("ivf") || l.contains("IVF")),
                    "ivf.rs:{}: a sidecar operation's error is discarded: {l}",
                    n + 1
                );
            }
        }
    }

    /// A sidecar in the format without a header is
    /// refused - counted, never adopted - and its rebuild is adopted.
    #[test]
    fn a_legacy_sidecar_is_refused_counted_and_rebuilt() {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = index_of(tmp.path(), &ids(64), wave);
        let legacy = idx.ivf.as_ref().unwrap().to_bytes();
        drop(idx);
        std::fs::write(sidecar(tmp.path()), &legacy).unwrap();
        let before = skeg_telemetry::counter_value(skeg_telemetry::Counter::IvfSidecarRejected);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.ivf.is_none(), "a sidecar with no identity was adopted");
        assert_eq!(idx.ivf_sidecar_verdict(), V::Legacy);
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::IvfSidecarRejected) > before,
            "not counted"
        );
        // `wants_ivf` is `ivf.is_none()` above a size floor this fixture is
        // under; what it would trigger is checked directly: the rebuild
        // publishes a sidecar the next open adopts.
        let mut idx = idx;
        idx.build_ivf(4, 2).unwrap().expect_clean();
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(
            idx.ivf_sidecar_verdict(),
            V::Adopted,
            "the rebuild was not adopted"
        );
    }

    /// A store whose router still sits at the index
    /// level, beside the slots, is migrating - refused as legacy and counted,
    /// not taken for a store that never had a router.
    #[test]
    fn a_legacy_sidecar_beside_the_slots_is_refused_as_legacy() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_of(tmp.path(), &ids(64), wave);
        idx.insert(1_000, &[0.25; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
        idx.build_ivf(4, 2).unwrap().expect_clean();
        let legacy = idx.ivf.as_ref().unwrap().to_bytes();
        drop(idx);
        std::fs::remove_file(sidecar(tmp.path())).unwrap();
        std::fs::write(tmp.path().join(super::IVF_FILE), &legacy).unwrap();
        let before = skeg_telemetry::counter_value(skeg_telemetry::Counter::IvfSidecarRejected);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.ivf.is_none());
        assert_eq!(idx.ivf_sidecar_verdict(), V::Legacy);
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::IvfSidecarRejected) > before,
            "not counted"
        );
    }

    /// A base install that fails AFTER `CURRENT` names the new base has
    /// committed: the index must serve the new base from then on, report the
    /// failure, and bind the next router to that base - never build a router
    /// from the old vectors and sign it with the new base's id. Same shape
    /// before and after (a value overwrite), so only the binding tells them
    /// apart. Every path that installs a base.
    #[test]
    fn a_base_install_failing_after_current_commits_the_new_base() {
        type Replace = fn(&mut DiskVamanaIndex, &Path) -> super::super::FinishOutcome;
        let paths: [(&str, Replace); 3] = [
            ("inline consolidate", |idx, _| {
                overwrite_all(idx);
                idx.consolidate().unwrap()
            }),
            ("background consolidate", |idx, dir| {
                overwrite_all(idx);
                let job = idx.consolidate_begin().unwrap().expect("a delta to fold");
                let built = job.build(dir).unwrap();
                idx.consolidate_finish(built).unwrap()
            }),
            ("delete patch", |idx, dir| {
                idx.delete(7).unwrap();
                let job = idx
                    .delete_patch_begin()
                    .unwrap()
                    .expect("a tombstone to reclaim");
                let built = job.build(dir).unwrap();
                idx.delete_patch_finish(built).unwrap()
            }),
        ];
        for (name, replace) in paths {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut idx = index_of(tmp.path(), &ids(64), wave);
            let old_id = identity_of(tmp.path(), 64).id;

            failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
            let out = replace(&mut idx, tmp.path());
            failpoint::disarm_all();
            assert!(
                failpoint::fired(WriteFailpoint::BaseCurrentDirSync),
                "{name}: window never entered"
            );
            assert!(
                out.cleanup_error().is_some(),
                "{name}: a commit that is not durable reported clean"
            );

            let live_id = identity_of(tmp.path(), idx.base.main_n as usize).id;
            assert_ne!(
                live_id, old_id,
                "{name}: the fixture did not publish a new base"
            );
            assert_eq!(
                idx.base.id,
                super::super::BaseId::Known(live_id.unwrap()),
                "{name}: RAM still holds the old base"
            );

            idx.build_ivf(4, 2).unwrap().expect_clean();
            drop(idx);
            // The router a reopen adopts must be the one the live base
            // produces: k-means is deterministic, so a rebuild from the base
            // on disk is the reference.
            let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(idx.ivf_sidecar_verdict(), V::Adopted, "{name}");
            let adopted = idx.ivf.as_ref().unwrap().to_bytes();
            idx.build_ivf(4, 2).unwrap().expect_clean();
            assert_eq!(
                adopted,
                idx.ivf.as_ref().unwrap().to_bytes(),
                "{name}: adopted a router of the old vectors"
            );
        }
    }

    /// Every row rewritten with other vectors: same ids, same count.
    fn overwrite_all(idx: &mut DiskVamanaIndex) {
        for r in 0..64u64 {
            let v: Vec<f32> = (0..8).map(|j| other_wave(r as usize, j)).collect();
            idx.insert(r, &v).unwrap();
        }
    }

    /// While the new `CURRENT` is not certified durable, the old generation
    /// is the only base a crash can fall back to: it is kept - the old slot,
    /// or the flat files of a legacy layout - and reclaimed by the next
    /// install, once a `CURRENT` is certified.
    #[test]
    fn the_old_generation_survives_until_the_new_current_is_durable() {
        let g_dirs = |dir: &Path| {
            let mut v: Vec<String> = std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|n| n == "g0" || n == "g1")
                .collect();
            v.sort();
            v
        };
        // Flat layout: the first install moves the base into a slot.
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_of(tmp.path(), &ids(64), wave);
        failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
        let out = {
            overwrite_all(&mut idx);
            idx.consolidate().unwrap()
        };
        failpoint::disarm_all();
        assert!(failpoint::fired(WriteFailpoint::BaseCurrentDirSync));
        assert!(out.cleanup_error().is_some());
        assert!(
            tmp.path().join("graph.vmn").exists(),
            "flat base reclaimed before CURRENT was durable"
        );
        assert!(
            tmp.path().join("vectors.bin").exists(),
            "flat vectors reclaimed before CURRENT was durable"
        );
        idx.insert(1_000, &[0.5; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
        assert!(
            !tmp.path().join("graph.vmn").exists(),
            "flat base never reclaimed"
        );
        assert!(
            !tmp.path().join("vectors.bin").exists(),
            "flat vectors never reclaimed"
        );
        assert_eq!(g_dirs(tmp.path()).len(), 1, "{:?}", g_dirs(tmp.path()));

        // Slot layout: the old slot stays until a durable CURRENT.
        let old_slot = super::super::base_dir(tmp.path()).unwrap();
        failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
        let out = {
            overwrite_all(&mut idx);
            idx.consolidate().unwrap()
        };
        failpoint::disarm_all();
        assert!(out.cleanup_error().is_some());
        assert!(
            old_slot.join("graph.vmn").exists(),
            "old slot reclaimed before CURRENT was durable"
        );
        assert_eq!(g_dirs(tmp.path()).len(), 2);
        idx.insert(1_001, &[0.5; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
        assert_eq!(
            g_dirs(tmp.path()).len(),
            1,
            "old generation never reclaimed: {:?}",
            g_dirs(tmp.path())
        );
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.base.main_n > 0);
    }

    /// The sidecar is published only into a directory holding the base the
    /// router was built from. If the live directory names another generation
    /// than the base in memory, the publish is refused and reported, and
    /// nothing is written there.
    #[test]
    fn a_router_is_not_published_into_another_generations_directory() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_of(tmp.path(), &ids(64), wave);
        let bdir = super::super::base_dir(tmp.path()).unwrap();
        std::fs::remove_file(sidecar(tmp.path())).unwrap();
        // Another generation of the same shape takes the live directory
        // behind the index's back.
        std::fs::write(bdir.join(super::super::BASE_ID_FILE), [0xAB; 16]).unwrap();
        let out = idx.build_ivf(4, 2).unwrap();
        assert!(
            out.cleanup_error().is_some(),
            "published into another generation's directory"
        );
        assert!(!sidecar(tmp.path()).exists(), "a sidecar was written there");
        assert!(
            idx.ivf.is_some(),
            "the router is still this base's, live in memory"
        );
    }

    /// A legacy base gets its id minted once, and the base in memory keeps
    /// it: a second router built in the same process publishes cleanly
    /// under the same id instead of finding the directory "another base".
    #[test]
    fn a_minted_generation_id_is_the_one_the_base_keeps() {
        let tmp = tempfile::TempDir::new().unwrap();
        drop(index_of(tmp.path(), &ids(64), wave));
        let bdir = super::super::base_dir(tmp.path()).unwrap();
        std::fs::remove_file(bdir.join(super::super::BASE_ID_FILE)).unwrap();
        let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        idx.build_ivf(4, 2).unwrap().expect_clean();
        let minted = identity_of(tmp.path(), 64).id.expect("minted");
        idx.build_ivf(5, 2).unwrap().expect_clean();
        assert_eq!(identity_of(tmp.path(), 64).id, Some(minted), "minted twice");
    }

    /// A generation id that exists but cannot be read refuses the sidecar
    /// for that reason - not as a sidecar of another generation.
    #[test]
    fn an_unreadable_generation_id_refuses_the_sidecar_as_unreadable() {
        let tmp = tempfile::TempDir::new().unwrap();
        drop(index_of(tmp.path(), &ids(64), wave));
        let bdir = super::super::base_dir(tmp.path()).unwrap();
        std::fs::write(bdir.join(super::super::BASE_ID_FILE), b"bad").unwrap();
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.ivf.is_none());
        assert_eq!(idx.ivf_sidecar_verdict(), V::Unreadable);
    }

    /// A copy of the whole index directory carries the base, its
    /// generation id and its router together, so the copy adopts it.
    #[test]
    fn a_restored_copy_of_the_whole_index_keeps_its_router() {
        let src = tempfile::TempDir::new().unwrap();
        let mut idx = index_of(src.path(), &ids(64), wave);
        idx.insert(1_000, &[0.25; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
        idx.build_ivf(4, 2).unwrap().expect_clean();
        let written = idx.ivf.as_ref().unwrap().to_bytes();
        drop(idx);
        let dst = tempfile::TempDir::new().unwrap();
        copy_dir(src.path(), &dst.path().join("copy"));
        let idx = DiskVamanaIndex::open(&dst.path().join("copy")).unwrap();
        assert_eq!(idx.ivf_sidecar_verdict(), V::Adopted);
        assert_eq!(idx.ivf.as_ref().unwrap().to_bytes(), written);
    }

    // Through the public begin/build/finish and reopen, not the B replay.
    #[test]
    fn a_stale_ivf_job_is_not_installed_after_a_base_replacement() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = index_with_row_indexed_state(tmp.path(), 64);
        let job = idx.ivf_begin(4, 2).unwrap().unwrap();
        idx.insert(1_000, &[0.25; 8]).unwrap();
        idx.consolidate().unwrap().expect_clean();
        assert_eq!(idx.base.main_n, 65);
        assert!(idx.ivf.is_none());
        let built = job.build().unwrap();
        let _outcome = idx.ivf_finish(built);
        assert!(
            idx.ivf.is_none(),
            "installed router for {} rows on a {}-row base after invalidation",
            idx.ivf.as_ref().map_or(0, |r| r.len()),
            idx.base.main_n,
        );
    }

    #[test]
    fn a_reopen_rejects_a_same_length_router_of_another_width() {
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = index_with_row_indexed_state(tmp.path(), 64);
        drop(idx);
        let wrong = crate::ivf_router::IvfRouter::build(
            &vec![0.5; 64 * 4],
            64,
            4,
            4,
            2,
            crate::Space::Cosine,
        );
        let id = identity_of(tmp.path(), 64).id.unwrap();
        std::fs::write(sidecar(tmp.path()), super::encode_sidecar(&wrong, id)).unwrap();
        let reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(reopened.dim, 8);
        assert!(
            reopened.ivf.is_none(),
            "accepted a 4-dimensional router for an 8-dimensional base"
        );
        assert_eq!(reopened.ivf_sidecar_verdict(), V::Shape);
    }
}
