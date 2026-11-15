// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Which flags of a native frame an operation implements, checked before the
//! operation decodes its payload or reaches a shard. Pure: the predicate over
//! the masks, and the table of what each operation implements, apart.

/// The wire bit of `NO_REPLY` (`skeg_proto::Flags::NO_REPLY`).
pub(crate) const NO_REPLY: u32 = 1 << 1;

/// Whether `raw` names only flags that are both `known` and `allowed`. Takes
/// the whole raw mask: nothing of it is dropped before it is judged.
pub(crate) fn accepted_flags(raw: u32, known: u32, allowed: u32) -> bool {
    raw & !known == 0 && raw & !allowed == 0
}

/// The flags operation `op_byte` implements: `NO_REPLY` on SET (0x02) and
/// VSET (0x12), which answer nothing when it is set; no flag on any other
/// operation, an unimplemented one included.
pub(crate) fn allowed_flags_for(op_byte: u8) -> u32 {
    match op_byte {
        0x02 | 0x12 => NO_REPLY,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_proto::{Flags, Op};

    /// The table's numbers are the protocol's: `NO_REPLY`'s bit, SET's and
    /// VSET's codes.
    #[test]
    fn the_table_names_the_protocol_s_bits_and_codes() {
        assert_eq!(NO_REPLY, Flags::NO_REPLY.bits());
        assert_eq!(allowed_flags_for(Op::Set as u8), NO_REPLY);
        assert_eq!(allowed_flags_for(Op::Vset as u8), NO_REPLY);
        for code in 0..=u8::MAX {
            if let Some(op) = Op::from_u8(code)
                && !matches!(op, Op::Set | Op::Vset)
            {
                assert_eq!(allowed_flags_for(code), 0, "{op:?}");
            }
        }
    }

    #[test]
    fn a_flag_is_accepted_only_known_and_implemented() {
        let known = Flags::all().bits();
        assert!(accepted_flags(0, known, 0));
        assert!(accepted_flags(NO_REPLY, known, NO_REPLY));
        assert!(
            !accepted_flags(NO_REPLY, known, 0),
            "NO_REPLY where nothing implements it"
        );
        assert!(!accepted_flags(
            Flags::SET_NX.bits() | Flags::SET_XX.bits(),
            known,
            NO_REPLY
        ));
        assert!(
            !accepted_flags(1 << 31, known, u32::MAX),
            "an unknown bit, whatever is allowed"
        );
    }
}
