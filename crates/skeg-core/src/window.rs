// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The arithmetic of a resumable walk read in windows: whether a window
//! takes one more record, and where the next window starts. Pure, so the
//! cursor's contract can be checked on these bodies alone.

/// Whether a window holding `taken` records of `bytes` bytes takes one more
/// of `len` bytes: its bytes after it if so. At most `max_records`, within
/// `max_bytes`; never on an overflow.
#[must_use]
pub fn window_take(taken: usize, bytes: usize, len: usize, max_records: usize, max_bytes: usize) -> Option<usize> {
    let after = bytes.checked_add(len)?;
    (taken < max_records && after <= max_bytes).then_some(after)
}

/// Where the window after one from `from` that took `taken` positions of a
/// walk of `len` starts: never before `from`, never past the end.
///
/// No walk resumes through it: the key walk resumes at a record
/// ([`crate::vlog::KeyCursor`]), and what holds of this does not hold of it.
#[must_use]
pub fn window_next(from: usize, taken: usize, len: usize) -> usize {
    from.saturating_add(taken).min(len).max(from.min(len))
}
