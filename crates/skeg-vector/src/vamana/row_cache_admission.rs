// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Allocation-free admission shared by the constructor and external proofs.
//! Callers validate dimensions before admission. This models resident slots
//! and exact-sized row buffers, not readers retaining evicted rows or RSS.

use super::{CachedRow, VecId};
use std::sync::Arc;

pub(super) type RowCacheSlot = Option<(VecId, Arc<CachedRow>)>;

/// The cached-row allocation model; allocator tests check it
/// against actual allocations on the engine's target/toolchain.
pub(super) fn row_cache_slots(budget_bytes: usize, dim: usize) -> usize {
    budget_bytes / per_row(dim)
}

/// What a cache of every row would cost: the ceiling above which a budget
/// buys slots that can only stay empty. Saturating, so a corpus whose rows do
/// not fit in bytes names the largest budget instead of wrapping to a small
/// one.
pub(super) fn budget_for_rows(rows: usize, dim: usize) -> usize {
    rows.saturating_mul(per_row(dim))
}

/// What one slot of a `dim`-wide row cache costs when occupied: its share of
/// the table and the row it holds. The admission divides the budget by this,
/// so a table full of rows fits the budget.
pub(super) fn per_row(dim: usize) -> usize {
    row_bytes(dim) + std::mem::size_of::<RowCacheSlot>()
}

/// What one cached row asks of the allocator: the `Arc`'s two counts, the
/// `CachedRow` (the `Vec` header and its credit) and `dim` floats. Reserved
/// before the row's buffer is allocated.
pub(super) fn row_bytes(dim: usize) -> usize {
    2 * std::mem::size_of::<usize>() + std::mem::size_of::<CachedRow>() + dim * 4
}

/// The most the row cache of a segment of `rows` rows of `dim` floats holds
/// from the query-cache budget: its table and every row in it, each at
/// `per_row`. A segment's slots are never more than its rows. `None` past
/// a `u64`. Readers retaining evicted rows are outside it.
#[must_use]
pub fn row_cache_bound(rows: u64, dim: usize) -> Option<u64> {
    let fixed = 2 * std::mem::size_of::<usize>()
        + std::mem::size_of::<CachedRow>()
        + std::mem::size_of::<RowCacheSlot>();
    let per_row = dim.checked_mul(4)?.checked_add(fixed)?;
    rows.checked_mul(u64::try_from(per_row).ok()?)
}

/// What the table of `slots` asks of the allocator, reserved before
/// `vec![None; slots]`. `None` when it does not fit in a `usize`.
pub(super) fn table_bytes(slots: usize) -> Option<usize> {
    slots.checked_mul(std::mem::size_of::<RowCacheSlot>())
}
