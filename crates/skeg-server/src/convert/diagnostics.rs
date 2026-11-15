// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What leaves a conversion undecided, within a fixed charge: every
//! occurrence counted by kind, the first [`EXAMPLES`] rendered in reading
//! order (indexes in plan order, shards by id, keys by key), each at most
//! [`EXAMPLE_BYTES`]. The rest is counted, never formatted.
//!
//! INCOMPLETE follows from any occurrence, not from the examples kept.

use std::fmt;

use super::NotDecided;
use super::budget::{Budget, Charge, Refusal};

/// Examples kept, over every kind together.
pub(crate) const EXAMPLES: usize = 64;

/// The most one example holds, its truncation mark included.
pub(crate) const EXAMPLE_BYTES: usize = 1 << 10;

/// Ends an example cut at its limit.
pub(crate) const TRUNCATED: &str = "…";

/// The report's lines past the examples: how many more, one per kind, the
/// total.
pub(crate) const SUMMARY_LINES: usize = Undecided::ALL.len() + 2;

/// The most one summary line holds: a kind's name and a count.
pub(crate) const SUMMARY_LINE_BYTES: usize = 128;

/// The diagnostics' charge, taken before anything is made and handed to the
/// report: list slots for examples and summary, every example buffer and
/// summary line at its limit.
pub(crate) const DIAGNOSTICS_BYTES: u64 = ((EXAMPLES + SUMMARY_LINES)
    * std::mem::size_of::<String>()
    + EXAMPLES * EXAMPLE_BYTES
    + SUMMARY_LINES * SUMMARY_LINE_BYTES) as u64;

/// Why a record or an index is left undecided: a fixed set, never one made
/// from a key or a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Undecided {
    /// The indexes' files: damage, read no further.
    IndexDamage,
    RouterDamage,
    /// A name this build cannot use as a path: decided before any file of
    /// the source is read by it.
    IndexNameNotHeld,
    /// An index of a kind the disk backend does not build: every
    /// destination index is a disk one.
    IndexKindNotBuilt,
    IndexWithoutTenant,
    IndexOfTwoDims,
    IndexOfTwoKinds,
    IndexOfTwoGenerations,
    RoutedCurrentIndex,
    VersionOrder,
    RowOffShard,
    TombstoneOffShard,
    RoutedCopiesDiffer,
    ValueLogNotIntact,
    BlobAtGenerationZero,
    BlobOfAnotherTenant,
    OrphanBlob,
    BlobOfNoIndexGeneration,
    LegacyKeyOfCurrentIndex,
    LegacyBlobOfAnotherTenant,
    LegacyBlobWithoutCopy,
    LegacyBlobOfNoLiveRow,
    PayloadShapedUnreached,
    RecordUnreached,
    RoutedPayloadsDiffer,
    DeclaredBlobMissing,
    ClearedBlobHeld,
    DestinationKeyTwice,
    UndeclaredPrefixedKey,
    /// The destination read back after its reopen, unlike the source.
    DestinationDiffers,
}

impl Undecided {
    pub(crate) const ALL: [Self; 30] = [
        Self::IndexDamage,
        Self::RouterDamage,
        Self::IndexNameNotHeld,
        Self::IndexKindNotBuilt,
        Self::IndexWithoutTenant,
        Self::IndexOfTwoDims,
        Self::IndexOfTwoKinds,
        Self::IndexOfTwoGenerations,
        Self::RoutedCurrentIndex,
        Self::VersionOrder,
        Self::RowOffShard,
        Self::TombstoneOffShard,
        Self::RoutedCopiesDiffer,
        Self::ValueLogNotIntact,
        Self::BlobAtGenerationZero,
        Self::BlobOfAnotherTenant,
        Self::OrphanBlob,
        Self::BlobOfNoIndexGeneration,
        Self::LegacyKeyOfCurrentIndex,
        Self::LegacyBlobOfAnotherTenant,
        Self::LegacyBlobWithoutCopy,
        Self::LegacyBlobOfNoLiveRow,
        Self::PayloadShapedUnreached,
        Self::RecordUnreached,
        Self::RoutedPayloadsDiffer,
        Self::DeclaredBlobMissing,
        Self::ClearedBlobHeld,
        Self::DestinationKeyTwice,
        Self::UndeclaredPrefixedKey,
        Self::DestinationDiffers,
    ];

    /// Its name in a report.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::IndexDamage => "damage in the indexes",
            Self::RouterDamage => "a router that does not read",
            Self::IndexNameNotHeld => "an index name this build cannot hold",
            Self::IndexKindNotBuilt => "an index kind the disk backend does not build",
            Self::IndexWithoutTenant => "an index naming no tenant",
            Self::IndexOfTwoDims => "an index of two dims",
            Self::IndexOfTwoKinds => "an index of two kinds",
            Self::IndexOfTwoGenerations => "an index of two generations",
            Self::RoutedCurrentIndex => "a routed current index",
            Self::VersionOrder => "a newer layer holding an older version",
            Self::RowOffShard => "a row on a shard no read of it reaches",
            Self::TombstoneOffShard => "a tombstone on a shard no write of it reaches",
            Self::RoutedCopiesDiffer => "copies of a routed row that differ",
            Self::ValueLogNotIntact => "a value log not intact",
            Self::BlobAtGenerationZero => "a payload at generation zero",
            Self::BlobOfAnotherTenant => "a payload under another tenant",
            Self::OrphanBlob => "a payload at a version not live",
            Self::BlobOfNoIndexGeneration => "a payload of a generation no index has",
            Self::LegacyKeyOfCurrentIndex => "a 0.7 payload key of a current index",
            Self::LegacyBlobOfAnotherTenant => "a 0.7 payload under another tenant",
            Self::LegacyBlobWithoutCopy => "a 0.7 payload where no copy of its row is",
            Self::LegacyBlobOfNoLiveRow => "a 0.7 payload of a row not live",
            Self::PayloadShapedUnreached => "a payload-shaped record no read reaches",
            Self::RecordUnreached => "a record no GET reaches",
            Self::RoutedPayloadsDiffer => "payloads of a routed row that differ",
            Self::DeclaredBlobMissing => "a payload the log declares and no blob holds",
            Self::ClearedBlobHeld => "a payload the log clears and a blob holds",
            Self::DestinationKeyTwice => "two records of one destination key",
            Self::UndeclaredPrefixedKey => "a prefixed key no declaration decides",
            Self::DestinationDiffers => "a destination that does not read back as the source",
        }
    }
}

/// A line as it is written: never past `limit`, cut on a character, marked
/// when cut. Its buffer is made at the limit, so writing never grows it.
struct Bounded<'a> {
    text: &'a mut String,
    limit: usize,
    full: bool,
}

impl Bounded<'_> {
    /// `render` written into a buffer made at `limit`.
    fn line(limit: usize, render: impl FnOnce(&mut dyn fmt::Write) -> fmt::Result) -> String {
        let mut text = String::with_capacity(limit);
        // A render cut short has said what fits: an error here is the cut.
        let _ = render(&mut Bounded {
            text: &mut text,
            limit,
            full: false,
        });
        text
    }
}

impl fmt::Write for Bounded<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.full {
            return Err(fmt::Error);
        }
        let room = self.limit - TRUNCATED.len() - self.text.len();
        if s.len() <= room {
            self.text.push_str(s);
            return Ok(());
        }
        let mut cut = room;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        self.text.push_str(&s[..cut]);
        self.text.push_str(TRUNCATED);
        self.full = true;
        Err(fmt::Error)
    }
}

/// `bytes` into `w`, printable ASCII as itself and every other byte as
/// `\xNN`: any key or path, whatever it holds.
#[cfg(test)]
pub(crate) fn escaped(w: &mut dyn fmt::Write, bytes: &[u8]) -> fmt::Result {
    for b in bytes {
        if b.is_ascii_graphic() || *b == b' ' {
            w.write_char(*b as char)?;
        } else {
            write!(w, "\\x{b:02x}")?;
        }
    }
    Ok(())
}

/// The undecided occurrences of one run, as they are found.
#[derive(Debug)]
pub(crate) struct Diagnostics {
    // The examples before their charge: freed first, the fields' order.
    examples: Vec<String>,
    counts: [u64; Undecided::ALL.len()],
    total: u64,
    _charge: Charge,
}

impl Diagnostics {
    /// Charges [`DIAGNOSTICS_BYTES`] on `budget` first.
    ///
    /// # Errors
    /// Budget refusal.
    pub(crate) fn new(budget: &Budget) -> Result<Self, Refusal> {
        let charge = budget.charge("the conversion's diagnostics", DIAGNOSTICS_BYTES)?;
        Ok(Self {
            examples: Vec::with_capacity(EXAMPLES + SUMMARY_LINES),
            counts: [0; Undecided::ALL.len()],
            total: 0,
            _charge: charge,
        })
    }

    /// One occurrence of `kind`: counted; rendered by `render` only while
    /// examples are still kept.
    ///
    /// # Errors
    /// The count would pass `u64::MAX`; nothing changes.
    pub(crate) fn record(
        &mut self,
        kind: Undecided,
        render: impl FnOnce(&mut dyn fmt::Write) -> fmt::Result,
    ) -> Result<(), Refusal> {
        let overflow = || Refusal::Overflow {
            what: "a count of undecided records".into(),
        };
        let count = self.counts[kind as usize]
            .checked_add(1)
            .ok_or_else(overflow)?;
        let total = self.total.checked_add(1).ok_or_else(overflow)?;
        self.counts[kind as usize] = count;
        self.total = total;
        if self.examples.len() < EXAMPLES {
            self.examples.push(Bounded::line(EXAMPLE_BYTES, render));
        }
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.total == 0
    }

    pub(crate) fn total(&self) -> u64 {
        self.total
    }

    #[cfg(test)]
    pub(crate) fn count(&self, kind: Undecided) -> u64 {
        self.counts[kind as usize]
    }

    #[cfg(test)]
    pub(crate) fn examples(&self) -> &[String] {
        &self.examples
    }

    /// Occurrences counted and not shown.
    pub(crate) fn omitted(&self) -> u64 {
        self.total - self.examples.len() as u64
    }

    /// The report these diagnostics make, owning the examples - moved, not
    /// copied - and the charge they and its summary are inside.
    pub(crate) fn into_report(self) -> Report {
        let omitted = self.omitted();
        let Self {
            mut examples,
            counts,
            total,
            _charge,
        } = self;
        let shown = examples.len();
        if omitted > 0 {
            examples.push(Bounded::line(SUMMARY_LINE_BYTES, |w| {
                write!(w, "and {omitted} more")
            }));
        }
        for k in Undecided::ALL {
            let n = counts[k as usize];
            if n > 0 {
                examples.push(Bounded::line(SUMMARY_LINE_BYTES, |w| {
                    write!(w, "{}: {n}", k.name())
                }));
            }
        }
        examples.push(Bounded::line(SUMMARY_LINE_BYTES, |w| {
            write!(w, "undecided in all: {total}")
        }));
        Report {
            lines: examples,
            shown,
            counts,
            total,
            _charge,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_count_for_test(&mut self, kind: Undecided, count: u64) {
        self.counts[kind as usize] = count;
    }

    #[cfg(test)]
    pub(crate) fn set_total_for_test(&mut self, total: u64) {
        self.total = total;
    }
}

/// What a run left undecided: examples, how many more, per-kind counts and
/// total. Lives within the diagnostics' charge, freed before it.
#[derive(Debug)]
pub(crate) struct Report {
    lines: Vec<String>,
    /// The examples among the lines, first.
    shown: usize,
    counts: [u64; Undecided::ALL.len()],
    total: u64,
    _charge: Charge,
}

impl Report {
    #[cfg(test)]
    pub(crate) fn lines(&self) -> &[String] {
        &self.lines
    }

    #[cfg(test)]
    pub(crate) fn examples(&self) -> &[String] {
        &self.lines[..self.shown]
    }

    /// Examples, per-kind counts and total, moved out of the report and its
    /// charge: what a run hands back as it ends.
    pub(crate) fn into_not_decided(self) -> NotDecided {
        let Self {
            mut lines,
            shown,
            counts,
            total,
            _charge,
        } = self;
        drop(_charge);
        lines.truncate(shown);
        let kinds = Undecided::ALL
            .iter()
            .filter(|k| counts[**k as usize] > 0)
            .map(|k| (k.name(), counts[*k as usize]))
            .collect();
        NotDecided {
            examples: lines,
            kinds,
            total,
        }
    }

    #[cfg(test)]
    pub(crate) fn total(&self) -> u64 {
        self.total
    }

    #[cfg(test)]
    pub(crate) fn count(&self, kind: Undecided) -> u64 {
        self.counts[kind as usize]
    }
}

#[cfg(test)]
#[path = "diagnostics_tests.rs"]
mod tests;
