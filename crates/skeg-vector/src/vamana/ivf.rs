//! The IVF router and the attribute column beside it: when a segment wants
//! one, how it is built, loaded and refreshed, and the zone map it keeps for
//! range queries.
//!
//! Split out of the `DiskVamanaIndex` impl; these are the same methods on the
//! same type. The router itself lives in `crate::ivf_router` - this file is
//! only the segment's side of that relationship.

use std::io;

use crate::ivf_router::IvfRouter;

use super::format::{ATTR_FILE, IVF_FILE};
use super::{DiskVamanaIndex, FinishOutcome, FinishResult, IvfBuilt, IvfJob, Segment};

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
    /// exists. A router that was built but whose sidecar could not be written
    /// comes back as [`FinishOutcome::CommittedCleanupFailed`]: it is live for
    /// this process and gone at the next open, which is worth saying out loud
    /// rather than dropping on the floor.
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
        let router = IvfRouter::build(&all, n, dim, n_cells, iters);
        // The sidecar is what carries the router across a reopen; the swap
        // below is what makes it live now. Dropping the write error with
        // `let _ =` meant the router silently vanished at the next open, and
        // every filtered search above the scan threshold went back to scanning
        // the whole match set - measured once at 19,976 rows per shard.
        let write = std::fs::write(self.dir.join(IVF_FILE), router.to_bytes());
        self.ivf = Some(Box::new(router));
        self.refresh_zonemap();
        Ok(match write {
            Ok(()) => FinishOutcome::Committed,
            Err(e) => FinishOutcome::CommittedCleanupFailed(e),
        })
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
        }))
    }

    /// Install the router built off-thread (short, exclusive) and persist it.
    ///
    /// # Errors
    ///
    /// Infallible today; `io::Result` for symmetry.
    pub fn ivf_finish(&mut self, built: IvfBuilt) -> FinishResult {
        // The sidecar is what carries the router across a reopen; the swap
        // below is what makes it live NOW. A failed write used to be dropped
        // on the floor with `let _ =`, so the router silently vanished at the
        // next open and every filtered search above the scan threshold went
        // back to scanning the whole match set - which this engine has already
        // measured once, at 19,976 rows scored per shard.
        let write = std::fs::write(self.dir.join(IVF_FILE), built.router.to_bytes());
        self.ivf = Some(Box::new(built.router));
        self.refresh_zonemap();
        Ok(match write {
            Ok(()) => FinishOutcome::Committed,
            Err(e) => FinishOutcome::CommittedCleanupFailed(e),
        })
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
    pub(super) fn adopt_base(&mut self, base: Segment) {
        self.base = base;
        self.ivf = None;
        self.attr = None;
    }

    /// Load the persisted IVF router, if present + consistent with the base.
    /// Best-effort: a missing / stale sidecar just leaves the router unbuilt.
    pub(super) fn load_ivf(&mut self) {
        let Ok(bytes) = std::fs::read(self.dir.join(IVF_FILE)) else {
            return;
        };
        if let Some(r) = IvfRouter::from_bytes(&bytes)
            && r.len() == self.base.main_n as usize
        {
            self.ivf = Some(Box::new(r));
            self.refresh_zonemap();
        }
    }

    /// Load the persisted attribute column, if present + sized to the base.
    /// Best-effort: a missing / stale sidecar just leaves `attr` unset.
    pub(super) fn load_attr(&mut self) {
        let Ok(bytes) = std::fs::read(self.dir.join(ATTR_FILE)) else {
            return;
        };
        let n = self.base.main_n as usize;
        if bytes.len() != n * 8 {
            return; // stale (base resized) - ignore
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
    /// range-filtered search. Persists a sidecar and builds the router zone-map
    /// if the IVF router is present. The column is opaque - a time axis, an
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
        std::fs::write(self.dir.join(ATTR_FILE), &bytes)?;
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
        let (base, _, _) =
            super::super::open_segment(tmp.path(), crate::QuantKind::Int8, false, false, false)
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
}
