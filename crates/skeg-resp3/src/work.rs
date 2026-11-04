// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The decoder's work, counted per thread: bytes a line scan examined,
//! frames visited, bytes a buffer growth copied. A unit of work is one of
//! those; a decoder whose work grows faster than its input re-reads it.

use std::cell::Cell;

thread_local! {
    static WORK: Cell<u64> = const { Cell::new(0) };
}

pub(crate) fn add(n: usize) {
    WORK.with(|w| w.set(w.get().saturating_add(n as u64)));
}

/// The work counted on this thread since the last call; resets it.
#[must_use]
pub fn take() -> u64 {
    WORK.with(|w| w.replace(0))
}
