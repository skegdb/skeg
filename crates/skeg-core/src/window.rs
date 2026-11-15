// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The arithmetic of a resumable walk read in windows: whether a window
//! takes one more record. Pure, so the
//! cursor's contract can be checked on these bodies alone.

/// Whether a window holding `taken` records of `bytes` bytes takes one more
/// of `len` bytes: its bytes after it if so. At most `max_records`, within
/// `max_bytes`; never on an overflow.
#[must_use]
pub fn window_take(
    taken: usize,
    bytes: usize,
    len: usize,
    max_records: usize,
    max_bytes: usize,
) -> Option<usize> {
    let after = bytes.checked_add(len)?;
    (taken < max_records && after <= max_bytes).then_some(after)
}
