// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Pure paging rules shared by reshard and boundary collection.

pub(crate) const EXAMINE_PER_EMITTED: usize = 8;

/// Maximum number of live ids a page may inspect, with overflow saturation.
pub(crate) fn examine_limit(limit: usize) -> usize {
    limit.saturating_mul(EXAMINE_PER_EMITTED).max(limit)
}

/// Return the resume cursor for a page. `None` is reserved for exhaustion.
pub(crate) fn cursor_after(
    last_examined: Option<u64>,
    examined: usize,
    emitted: usize,
    limit: usize,
    examine_limit: usize,
) -> Option<u64> {
    match last_examined {
        Some(last) if examined == examine_limit || emitted >= limit => Some(last),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{cursor_after, examine_limit};

    #[test]
    fn examination_is_bounded_and_saturates() {
        assert_eq!(examine_limit(0), 0);
        assert_eq!(examine_limit(10), 80);
        assert_eq!(examine_limit(usize::MAX), usize::MAX);
    }

    #[test]
    fn an_empty_page_with_more_input_keeps_the_cursor() {
        assert_eq!(cursor_after(Some(41), 80, 0, 10, 80), Some(41));
    }

    #[test]
    fn exhausted_input_has_no_cursor() {
        assert_eq!(cursor_after(Some(41), 3, 0, 10, 80), None);
        assert_eq!(cursor_after(None, 80, 0, 10, 80), None);
    }
}
