//! Allocation-free admission shared by the constructor and external proofs.
//! Callers validate dimensions before admission. This models resident slots
//! and exact-sized row buffers, not readers retaining evicted rows or RSS.

use super::VecId;
use std::sync::Arc;

pub(super) type RowCacheSlot = Option<(VecId, Arc<Vec<f32>>)>;

/// Bytes for a configured number of mebibytes.
///
/// Saturating, because a configured number that does not fit in bytes is a
/// ceiling nobody can reach rather than a wrap to a small one: unchecked,
/// 2^44 mebibytes came out as zero, which reads as "no cache" - the opposite
/// of what was asked for.
pub(super) fn budget_bytes(mib: usize) -> usize {
    mib.saturating_mul(1024 * 1024)
}

/// The existing Arc<Vec<f32>> allocation model; allocator tests check it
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

/// What every slot of a `dim`-wide row cache costs, occupied or not: the
/// table is fixed-size at construction (`vec![None; n]`), so reporting its
/// memory is `slots * per_row(dim)` regardless of how many are populated -
/// the same reservation the admission side already charges.
pub(super) fn per_row(dim: usize) -> usize {
    let shared = 2 * std::mem::size_of::<usize>() + std::mem::size_of::<Vec<f32>>();
    dim * 4 + shared + std::mem::size_of::<RowCacheSlot>()
}
