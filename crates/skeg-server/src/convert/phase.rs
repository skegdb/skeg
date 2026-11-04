// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A phase's memory, composed of its owners before any of them is made: the
//! bytes of each owner the phase keeps alive at once, summed without
//! wrapping, held to what the budget has free. Pure: no allocation, no I/O,
//! nothing of the crate - what a caller attests (which owners are alive
//! together, and how much each takes) is the caller's.

/// Who holds a phase's memory: the plan and listings; two resident sets; the
/// sorts of the verdict, of a replay and of the writer; the rows or results a
/// phase keeps; its diagnostics; the runtime it runs on.
/// Every owner of the contract has its bit, whether or not a caller composes
/// it yet: the mask and the proof range over all of them.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Owner {
    Metadata = 0,
    ResidentA = 1,
    ResidentB = 2,
    VerdictSort = 3,
    ReplaySort = 4,
    WriterSort = 5,
    Rows = 6,
    Diagnostics = 7,
    Runtime = 8,
}

pub(crate) const OWNERS: usize = 9;
pub(crate) const VALID_MASK: u16 = (1 << OWNERS) - 1;

/// The bit of `owner` in a phase's mask.
pub(crate) const fn bit(owner: Owner) -> u16 {
    1 << owner as u16
}

/// Why a phase does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhaseError {
    /// A bit of the mask names no owner.
    UnknownOwner,
    /// The owners' bytes do not sum in a u64.
    Overflow,
    /// They sum past `cap`.
    Exceeds,
}

/// The bytes of the owners in `mask`, each counted once, if they fit in
/// `cap`.
///
/// # Errors
/// An unknown owner bit, a sum past u64, or a sum past `cap`.
pub(crate) fn phase_total(bytes: [u64; OWNERS], mask: u16, cap: u64) -> Result<u64, PhaseError> {
    if mask & !VALID_MASK != 0 {
        return Err(PhaseError::UnknownOwner);
    }
    let mut total = 0u64;
    let mut i = 0;
    while i < OWNERS {
        if mask & (1 << i) != 0 {
            total = match total.checked_add(bytes[i]) {
                Some(t) => t,
                None => return Err(PhaseError::Overflow),
            };
        }
        i += 1;
    }
    if total > cap {
        return Err(PhaseError::Exceeds);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_phase_is_its_owners_once_each_within_its_cap() {
        let mut b = [0u64; OWNERS];
        b[Owner::VerdictSort as usize] = 16 << 20;
        b[Owner::ReplaySort as usize] = 16 << 20;
        b[Owner::WriterSort as usize] = 16 << 20;
        let sorts = bit(Owner::VerdictSort) | bit(Owner::ReplaySort) | bit(Owner::WriterSort);
        assert_eq!(phase_total(b, sorts, 48 << 20), Ok(48 << 20));
        assert_eq!(phase_total(b, sorts, (48 << 20) - 1), Err(PhaseError::Exceeds));
        assert_eq!(phase_total(b, bit(Owner::Metadata), 0), Ok(0), "an owner not alive costs nothing");
        assert_eq!(phase_total(b, 1 << OWNERS, u64::MAX), Err(PhaseError::UnknownOwner));
        b[Owner::Metadata as usize] = u64::MAX;
        assert_eq!(phase_total(b, bit(Owner::Metadata) | bit(Owner::VerdictSort), u64::MAX), Err(PhaseError::Overflow));
    }
}
