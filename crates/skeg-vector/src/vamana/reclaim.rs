// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What maintenance may forget: the WAL operations a fold folded, and the
//! tombstones no layer needs any more.
//!
//! Both answers depend on the same thing, the layers a recovery could bring
//! back or a finish could still publish, and on nothing an operation just
//! did. A clean last step says nothing about a retirement left pending by an
//! earlier one: the decision reads the whole state, never an outcome.
//!
//! Pure functions of that state. The caller settles the retirements first
//! (the I/O), then asks, then applies the answer at once, with nothing
//! published, adopted or replayed in between that the answer did not see.

/// A run out of the served set whose retirement is not certified, by
/// sequence number: its marker may still be recognised at recovery. The ids
/// it holds, or `None` when they are not known.
pub(super) type Pending = (u64, Option<Vec<u64>>);

/// Which tombstones a pruning keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TombstoneKeep {
    /// Every one: some layer that may still appear holds ids nobody knows.
    All,
    /// Those whose id some layer still holds: the base, a served run, or a
    /// pending one. Any other tombstone masks nothing that can come back.
    Covering,
}

/// May a fold drop the operations it folded, tombstones included, from the
/// WAL? Only with no retirement pending: a pending run can be reopened as a
/// layer, and the folded deletes in the WAL are what still mask its rows.
/// Conservative on purpose - the WAL is kept whole even when every pending
/// id is known - since a selective rewrite needs a proof of its own.
///
/// `base_certified`: a base whose `CURRENT` is not durable may be lost to a
/// crash, and the old base it would fall back to does not hold what the
/// fold folded; the WAL does.
pub(super) fn may_drop_folded_wal(pending: &[Pending], base_certified: bool) -> bool {
    base_certified && pending.is_empty()
}

/// Which tombstones a pruning may drop.
///
/// `flush_reserved`: a flush job holds rows it will publish as a run. A
/// delete arriving during its build takes the row out of the staged buffer,
/// but the run being written still holds it, and only the tombstone masks it
/// once published. The staged ids are no longer known in memory, so a
/// reserved flush counts like a pending run with unknown ids.
///
/// Separate from [`may_drop_folded_wal`]: keeping a tombstone in memory and
/// keeping a folded operation in the WAL protect different layers, and a
/// flush may rewrite the WAL from the tombstones it keeps.
///
/// `base_certified`: while it is not, a crash may come back to the previous
/// base, which still holds rows the new one dropped; every tombstone stays.
pub(super) fn tombstone_keep(
    pending: &[Pending],
    flush_reserved: bool,
    base_certified: bool,
) -> TombstoneKeep {
    if !base_certified || flush_reserved || pending.iter().any(|(_, ids)| ids.is_none()) {
        TombstoneKeep::All
    } else {
        TombstoneKeep::Covering
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_pending_run_lets_a_fold_drop_its_operations() {
        assert!(may_drop_folded_wal(&[], true));
    }

    #[test]
    fn any_pending_run_keeps_the_folded_operations() {
        assert!(!may_drop_folded_wal(&[(3, Some(vec![1]))], true));
        assert!(!may_drop_folded_wal(&[(3, Some(Vec::new()))], true));
        assert!(!may_drop_folded_wal(&[(3, None)], true));
    }

    #[test]
    fn an_uncertified_base_keeps_the_folded_operations() {
        assert!(!may_drop_folded_wal(&[], false));
    }

    #[test]
    fn known_pending_ids_prune_by_coverage() {
        assert_eq!(tombstone_keep(&[], false, true), TombstoneKeep::Covering);
        assert_eq!(
            tombstone_keep(&[(1, Some(vec![7])), (2, Some(Vec::new()))], false, true),
            TombstoneKeep::Covering
        );
    }

    #[test]
    fn unknown_ids_anywhere_keep_every_tombstone() {
        assert_eq!(
            tombstone_keep(&[(1, Some(vec![7])), (2, None)], false, true),
            TombstoneKeep::All
        );
        assert_eq!(
            tombstone_keep(&[(2, None), (1, Some(vec![7]))], false, true),
            TombstoneKeep::All
        );
    }

    #[test]
    fn a_reserved_flush_keeps_every_tombstone() {
        assert_eq!(tombstone_keep(&[], true, true), TombstoneKeep::All);
        assert_eq!(
            tombstone_keep(&[(1, Some(vec![7]))], true, true),
            TombstoneKeep::All
        );
    }

    #[test]
    fn an_uncertified_base_keeps_every_tombstone() {
        assert_eq!(tombstone_keep(&[], false, false), TombstoneKeep::All);
    }
}
