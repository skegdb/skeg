// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! When a group committer, per-file or cross-shard, writes the batch it
//! holds instead of waiting for more entries or its timer.
//!
//! The timer lets writes share one sync. A batch with no entry that asks
//! for one has nothing to share, so once nothing else is queued it is
//! written at once: tokio's timer ticks in milliseconds, and the wait would
//! cost every write in the batch a millisecond or two.

/// Entries one batch takes before it is written.
pub(crate) const MAX_BATCH_ENTRIES: usize = 256;
/// Bytes one batch takes before it is written.
pub(crate) const MAX_BATCH_BYTES: usize = 256 * 1024;

/// Why a batch is written now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteNow {
    /// The batch reached the entry or the byte limit.
    Full,
    /// No entry asked for a sync and nothing else is queued.
    Unsynced,
}

/// Whether a batch of `entries` holding `bytes` is written now; `None`
/// waits for more entries or the timer. `unsynced`: no entry asked for a
/// sync. `inbox_empty`: no message is queued behind the batch.
pub(crate) fn write_now(
    entries: usize,
    bytes: usize,
    unsynced: bool,
    inbox_empty: bool,
) -> Option<WriteNow> {
    if entries >= MAX_BATCH_ENTRIES || bytes >= MAX_BATCH_BYTES {
        Some(WriteNow::Full)
    } else if entries > 0 && unsynced && inbox_empty {
        Some(WriteNow::Unsynced)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_batch_is_written_whatever_it_holds() {
        for (unsynced, inbox_empty) in [(true, true), (false, false), (true, false), (false, true)]
        {
            assert_eq!(
                write_now(MAX_BATCH_ENTRIES, 1, unsynced, inbox_empty),
                Some(WriteNow::Full)
            );
            assert_eq!(
                write_now(1, MAX_BATCH_BYTES, unsynced, inbox_empty),
                Some(WriteNow::Full)
            );
        }
    }

    #[test]
    fn only_an_unsynced_batch_with_nothing_queued_is_written_early() {
        assert_eq!(write_now(1, 64, true, true), Some(WriteNow::Unsynced));
        assert_eq!(write_now(1, 64, false, true), None, "a sync to share waits");
        assert_eq!(write_now(1, 64, true, false), None, "more is queued");
        assert_eq!(
            write_now(0, 0, true, true),
            None,
            "an empty batch is not written"
        );
        assert_eq!(
            write_now(MAX_BATCH_ENTRIES - 1, MAX_BATCH_BYTES - 1, false, true),
            None,
            "just under both limits"
        );
    }
}
