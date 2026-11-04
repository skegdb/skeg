// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A walk over layers laid end to end, read in windows: which part of one
//! layer a window covers. Pure, so the walk's contract can be checked on
//! this body alone.

/// The part of the layer at `start`, `size` positions long, inside the
/// window `[from, end)` of the walk: its first and past-last positions,
/// relative to the layer. `None` when they do not meet.
#[must_use]
pub fn span(from: usize, end: usize, start: usize, size: usize) -> Option<(usize, usize)> {
    let stop = start.checked_add(size)?;
    let (lo, hi) = (from.max(start), end.min(stop));
    (lo < hi).then(|| (lo - start, hi - start))
}
