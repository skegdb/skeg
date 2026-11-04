// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The sorted-inventory lookup shared by the vLog's segment handles.
//!
//! It is generic so production and the bounded Kani harness execute the same
//! binary-search operation rather than matching copies.

pub(crate) fn position_by_id<T>(segs: &[T], id: u16, key: impl FnMut(&T) -> u16) -> Option<usize> {
    segs.binary_search_by_key(&id, key).ok()
}

#[cfg(test)]
mod tests {
    use super::position_by_id;

    #[test]
    fn finds_present_ids_and_rejects_holes() {
        let ids = [0u16, 1, 3, 7, u16::MAX];
        for (at, id) in ids.into_iter().enumerate() {
            assert_eq!(position_by_id(&ids, id, |id| *id), Some(at));
        }
        for id in [2, 4, 6, 8, u16::MAX - 1] {
            assert_eq!(position_by_id(&ids, id, |id| *id), None);
        }
    }
}
