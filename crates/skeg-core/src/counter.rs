// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A counter's arithmetic, apart from where it is stored: how a stored value
//! reads as a counter, and the sum it becomes. Pure.

/// Why a counter update leaves the counter as it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// The stored value is not a decimal i64.
    NotInteger,
    /// The sum does not fit an i64.
    Overflow,
}

/// `value` read as a counter: a decimal i64 as `str::parse` reads it (an
/// optional sign, ASCII digits, nothing else).
#[must_use]
pub fn parse_counter(value: &[u8]) -> Option<i64> {
    std::str::from_utf8(value).ok()?.parse().ok()
}

/// `value + delta`, if it fits an i64.
#[must_use]
pub const fn counter_add(value: i64, delta: i64) -> Option<i64> {
    value.checked_add(delta)
}

/// DECRBY's `delta` as the increment it applies: refused for `i64::MIN`,
/// whose negation does not fit, even where the subtraction itself would.
#[must_use]
pub const fn decrement_delta(delta: i64) -> Option<i64> {
    delta.checked_neg()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_counter_reads_as_str_parse_and_sums_without_wrapping() {
        assert_eq!(parse_counter(b"+7"), Some(7));
        assert_eq!(parse_counter(b"-0042"), Some(-42));
        for bad in [
            b" 1".as_slice(),
            b"1_0",
            b"",
            b"-",
            b"\xff",
            b"9223372036854775808",
        ] {
            assert_eq!(parse_counter(bad), None, "{bad:?}");
        }
        assert_eq!(counter_add(i64::MAX - 1, 1), Some(i64::MAX));
        assert_eq!(counter_add(i64::MAX, 1), None);
        assert_eq!(counter_add(i64::MIN, -1), None);
        assert_eq!(decrement_delta(i64::MIN), None);
        assert_eq!(decrement_delta(i64::MAX), Some(-i64::MAX));
    }
}
