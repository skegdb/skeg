// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The reference model of a test: the accepted operations only, by the write
//! contract (a version at least the id's known one is accepted, ties
//! included), kept apart from the engine.

use std::collections::{HashMap, HashSet};

use super::{DiskVamanaIndex, VectorVersion};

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
        let live: HashMap<u64, (u64, Vec<f32>)> =
            base.into_iter().map(|(id, v)| (id, (0, v))).collect();
        Self {
            known: live.keys().map(|&id| (id, 0)).collect(),
            live,
            overwritten: HashSet::new(),
            superseded: HashSet::new(),
            origin: HashMap::new(),
        }
    }

    pub fn insert(&mut self, idx: &mut DiskVamanaIndex, id: u64, v: &[f32], ver: u64) {
        idx.insert_versioned(id, v, VectorVersion::new(ver))
            .unwrap();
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

    /// The reference the trace classifier takes. The classifier is not built
    /// under `bench-jemalloc`.
    #[cfg(not(feature = "bench-jemalloc"))]
    pub fn reference(&self) -> super::filtered_trace::Reference {
        super::filtered_trace::Reference {
            live: self.live.clone(),
        }
    }
}
