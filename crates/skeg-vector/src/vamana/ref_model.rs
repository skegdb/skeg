// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The reference model of a test: the accepted operations only, by the write
//! contract (a version at least the id's known one is accepted, ties
//! included), kept apart from the engine. And the one seeded history the
//! diagnosis and the cost bench both apply, so they measure the same state.

use std::collections::{HashMap, HashSet};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use std::path::Path;

use super::{DiskVamanaIndex, VectorVersion};
use crate::QuantKind;

pub(super) struct Model {
    known: HashMap<u64, u64>,
    pub live: HashMap<u64, (u64, Vec<f32>)>,
    /// Live ids overwritten at least once in the history: a cohort, kept
    /// across folds.
    pub overwritten: HashSet<u64>,
    /// Live ids whose current copy the base does not hold: overwritten since
    /// the base was built. Emptied by [`Model::folded`].
    pub superseded: HashSet<u64>,
    /// The vector an overwritten id had in the base it was built with.
    pub origin: HashMap<u64, Vec<f32>>,
}

impl Model {
    pub fn new(base: impl IntoIterator<Item = (u64, Vec<f32>)>) -> Self {
        let live: HashMap<u64, (u64, Vec<f32>)> = base.into_iter().map(|(id, v)| (id, (0, v))).collect();
        Model {
            known: live.keys().map(|&id| (id, 0)).collect(),
            live,
            overwritten: HashSet::new(),
            superseded: HashSet::new(),
            origin: HashMap::new(),
        }
    }

    pub fn insert(&mut self, idx: &mut DiskVamanaIndex, id: u64, v: &[f32], ver: u64) {
        idx.insert_versioned(id, v, VectorVersion::new(ver)).unwrap();
        if ver >= self.known.get(&id).copied().unwrap_or(0) {
            if let Some((_, old)) = self.live.get(&id) {
                self.origin.entry(id).or_insert_with(|| old.clone());
                self.overwritten.insert(id);
                self.superseded.insert(id);
            }
            self.known.insert(id, ver);
            self.live.insert(id, (ver, v.to_vec()));
        }
    }

    pub fn delete(&mut self, idx: &mut DiskVamanaIndex, id: u64, ver: u64) {
        idx.delete_versioned(id, VectorVersion::new(ver)).unwrap();
        if ver >= self.known.get(&id).copied().unwrap_or(0) {
            self.known.insert(id, ver);
            self.live.remove(&id);
            self.overwritten.remove(&id);
            self.superseded.remove(&id);
        }
    }

    /// The engine folded every layer into a new base: every current copy is
    /// in it now.
    pub fn folded(&mut self) {
        self.superseded.clear();
    }

    /// Cosine distance from the vector an id had in the original base to its
    /// current one; `None` if it was never overwritten or is not live. For
    /// the diagnosis, which the cost bench's build leaves out.
    #[cfg(not(feature = "bench-jemalloc"))]
    pub fn moved(&self, id: u64) -> Option<f32> {
        let old = self.origin.get(&id)?;
        let (_, cur) = self.live.get(&id)?;
        Some(1.0 - super::cosine_f32(old, cur))
    }

    /// The reference the trace classifier takes. The classifier is not built
    /// with the cost bench.
    #[cfg(not(feature = "bench-jemalloc"))]
    pub fn reference(&self) -> super::filtered_trace::Reference {
        super::filtered_trace::Reference { live: self.live.clone() }
    }
}

/// How many operations of each kind a history applies.
#[derive(Debug, Clone, Copy)]
pub(super) struct Ops {
    pub overwrites: usize,
    pub deletes: usize,
    pub inserts: usize,
}

/// Id of the `i`-th new row of a history: above any corpus id.
pub(super) const NEW_ID_BASE: u64 = 1_000_000;

/// The seeded history: overwrites of base rows with another corpus row
/// (nudged, so the copy is not the row), deletes, new ids. Applied to the
/// engine and to the model together.
pub(super) fn apply_history(idx: &mut DiskVamanaIndex, corpus: &[f32], n: usize, dim: usize, seed: u64, ops: Ops) -> Model {
    let mut model = Model::new((0..n as u64).map(|id| (id, corpus[id as usize * dim..(id as usize + 1) * dim].to_vec())));
    let mut rng = StdRng::seed_from_u64(seed);
    let nudged = |rng: &mut StdRng| {
        let row = rng.random_range(0..n);
        corpus[row * dim..(row + 1) * dim].iter().map(|x| x + rng.random_range(-1e-3..1e-3)).collect::<Vec<f32>>()
    };
    for _ in 0..ops.overwrites {
        let id = rng.random_range(0..n as u64);
        let v = nudged(&mut rng);
        model.insert(idx, id, &v, 1);
    }
    for _ in 0..ops.deletes {
        let id = rng.random_range(0..n as u64);
        model.delete(idx, id, 2);
    }
    for i in 0..ops.inserts as u64 {
        let v = nudged(&mut rng);
        model.insert(idx, NEW_ID_BASE + i, &v, 1);
    }
    model
}

/// The history size, from `SKEG_NA6_OPS=overwrites,deletes,inserts`.
pub(super) fn env_ops() -> Ops {
    let v: Vec<usize> = std::env::var("SKEG_NA6_OPS")
        .unwrap_or_else(|_| "5000,3000,3000".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    Ops { overwrites: v[0], deletes: v[1], inserts: v[2] }
}

/// A private clone of the prebuilt index, which a run writes into; its
/// corpus digest must be the corpus's.
pub(super) fn clone_index(corpus: &[f32], n: usize, dim: usize, src: &str, work: &Path) -> DiskVamanaIndex {
    let digest = format!("{:016x} {n} {dim}\n", super::phase_audit::fnv64(corpus));
    assert_eq!(std::fs::read_to_string(Path::new(src).join("corpus.fnv64")).unwrap(), digest, "index built from another corpus");
    let _ = std::fs::remove_dir_all(work);
    let ok = std::process::Command::new("cp").args(["-cR", src, work.to_str().unwrap()]).status().unwrap();
    assert!(ok.success(), "cannot clone the index");
    let mut idx = DiskVamanaIndex::open_with_tier(work, QuantKind::TurboQuant { bits: 2 }).unwrap();
    idx.set_auto_flush(false);
    if idx.ivf.is_none() {
        idx.build_ivf(0, 8).unwrap().expect_clean();
    }
    idx
}

