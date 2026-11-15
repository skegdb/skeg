// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An index's replay as facts per id: what each layer and log record says of
//! one id, in replay order, folded into the id's outcome (where its live
//! vector is, version, tombstone, payload reference). No vector is held.
//! Facts come out of an external sort keyed by (id, order), so a shard of
//! any size replays in the sort's memory.
//!
//! The folds decide exactly as [`super::source072::replay`] and
//! [`super::source072::replay_versioned`]: each id from its own layers and
//! records alone.

use super::source072::PayloadRef;

/// Where a live vector is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Location {
    /// Row `row` of the base (`run: None`) or of the run with that sequence.
    Segment { run: Option<u64>, row: u64 },
    /// The insert at this offset of the log.
    Log { offset: u64 },
}

/// One thing a layer or the log says of an id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fact {
    /// A segment holds the id at this version.
    Row {
        run: Option<u64>,
        row: u64,
        version: u64,
    },
    /// The log inserts it.
    Insert {
        offset: u64,
        version: u64,
        payload: Option<PayloadRef>,
    },
    /// The log deletes it.
    Delete { version: u64 },
}

/// A fact's place in the replay: base, then runs oldest first (`rank` 1,
/// 2, ...), then the log; within each, its position. `None` past 2^24 ranks
/// or 2^40 positions, never wrapped.
#[must_use]
pub(crate) fn order(rank: u32, position: u64) -> Option<u64> {
    (rank <= LOG_RANK && position < 1 << 40).then(|| (u64::from(rank) << 40) | position)
}

/// The rank of the log, after every segment.
pub(crate) const LOG_RANK: u32 = (1 << 24) - 1;

/// The sort key of a fact: its id, then its order, both big-endian.
#[must_use]
pub(crate) fn key(id: u64, order: u64) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[..8].copy_from_slice(&id.to_be_bytes());
    k[8..].copy_from_slice(&order.to_be_bytes());
    k
}

/// A sort key's id and order: exactly sixteen bytes, or nothing.
#[must_use]
pub(crate) fn split_key(key: &[u8]) -> Option<(u64, u64)> {
    let key: &[u8; 16] = key.try_into().ok()?;
    let (id, order) = key.split_at(8);
    Some((
        u64::from_be_bytes(id.try_into().ok()?),
        u64::from_be_bytes(order.try_into().ok()?),
    ))
}

/// The id a sort key names, the key exactly sixteen bytes.
#[must_use]
pub(crate) fn id_of(key: &[u8]) -> Option<u64> {
    split_key(key).map(|(id, _)| id)
}

/// A segment's order: `place` 0 for the base, then each run's place. The
/// log's rank is never a segment's.
#[must_use]
pub(crate) fn segment_order(place: usize, position: u64) -> Option<u64> {
    let rank = u32::try_from(place).ok().filter(|r| *r < LOG_RANK)?;
    order(rank, position)
}

/// A log record's order.
#[must_use]
pub(crate) fn log_order(position: u64) -> Option<u64> {
    order(LOG_RANK, position)
}

const ROW: u8 = 1;
const INSERT: u8 = 2;
const DELETE: u8 = 3;

/// A fact as bytes, for the sort.
#[must_use]
pub(crate) fn encode(f: &Fact) -> Vec<u8> {
    let mut b = Vec::with_capacity(27);
    match *f {
        Fact::Row { run, row, version } => {
            b.push(ROW);
            b.push(u8::from(run.is_some()));
            b.extend_from_slice(&run.unwrap_or(0).to_le_bytes());
            b.extend_from_slice(&row.to_le_bytes());
            b.extend_from_slice(&version.to_le_bytes());
        }
        Fact::Insert {
            offset,
            version,
            payload,
        } => {
            b.push(INSERT);
            b.extend_from_slice(&offset.to_le_bytes());
            b.extend_from_slice(&version.to_le_bytes());
            match payload {
                None => b.push(0),
                Some(PayloadRef::Unchanged) => b.push(1),
                Some(PayloadRef::Cleared) => b.push(2),
                Some(PayloadRef::Blob(v)) => {
                    b.push(3);
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        Fact::Delete { version } => {
            b.push(DELETE);
            b.extend_from_slice(&version.to_le_bytes());
        }
    }
    b
}

/// A fact back from its bytes; `None` for bytes that are not one.
#[must_use]
pub(crate) fn decode(b: &[u8]) -> Option<Fact> {
    let u64_at = |at: usize| Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?));
    match *b.first()? {
        ROW if b.len() == 26 => {
            let run = match b[1] {
                0 => None,
                1 => Some(u64_at(2)?),
                _ => return None,
            };
            Some(Fact::Row {
                run,
                row: u64_at(10)?,
                version: u64_at(18)?,
            })
        }
        INSERT => {
            let payload = match (b.get(17)?, b.len()) {
                (0, 18) => None,
                (1, 18) => Some(PayloadRef::Unchanged),
                (2, 18) => Some(PayloadRef::Cleared),
                (3, 26) => Some(PayloadRef::Blob(u64_at(18)?)),
                _ => return None,
            };
            Some(Fact::Insert {
                offset: u64_at(1)?,
                version: u64_at(9)?,
                payload,
            })
        }
        DELETE if b.len() == 9 => Some(Fact::Delete {
            version: u64_at(1)?,
        }),
        _ => None,
    }
}

/// The segment the last row fact came from: a segment's rows for an id are
/// adjacent in replay order, so a second one is the segment naming it twice.
#[derive(Default)]
struct Segment(Option<Option<u64>>);

impl Segment {
    fn row(&mut self, run: Option<u64>, row: u64) -> Result<(), FoldError> {
        if self.0 == Some(run) {
            return Err(FoldError::Duplicate { run, row });
        }
        self.0 = Some(run);
        Ok(())
    }
}

/// Legacy replay of one id, a fact at a time: base row, then the log in
/// order (insert sets the row, delete removes it). Versions are ignored.
#[derive(Default)]
pub(crate) struct LegacyFold {
    live: Option<Location>,
    segment: Segment,
}

impl LegacyFold {
    /// # Errors
    /// A segment naming the id twice.
    pub(crate) fn push(&mut self, f: Fact) -> Result<(), FoldError> {
        match f {
            Fact::Row { run, row, .. } => {
                self.segment.row(run, row)?;
                self.live = Some(Location::Segment { run, row });
            }
            Fact::Insert { offset, .. } => self.live = Some(Location::Log { offset }),
            Fact::Delete { .. } => self.live = None,
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Option<Location> {
        self.live
    }
}

/// [`LegacyFold`] over every fact of one id.
///
/// # Errors
/// A segment naming the id twice.
#[cfg(test)]
pub(crate) fn fold_legacy(
    facts: impl IntoIterator<Item = Fact>,
) -> Result<Option<Location>, FoldError> {
    let mut f = LegacyFold::default();
    for fact in facts {
        f.push(fact)?;
    }
    Ok(f.finish())
}

/// What a current index's replay leaves of one id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct IdState {
    /// The live copy and its version.
    pub live: Option<(Location, u64)>,
    pub tombstone: Option<u64>,
    /// What the log said of the live row's payload, where it said something.
    pub payload: Option<PayloadRef>,
}

/// Why an id's facts do not replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FoldError {
    /// A newer segment holding a copy older than an earlier one's.
    OutOfOrder {
        run: Option<u64>,
        version: u64,
        known: u64,
    },
    /// A segment naming the id twice: the second at this row.
    Duplicate { run: Option<u64>, row: u64 },
}

/// Current replay of one id, a fact at a time: segments in order, each newer
/// copy at least as new as the previous; then the log in order. A record
/// below what the id already knows is dropped, ties apply, a delete leaves a
/// tombstone.
#[derive(Default)]
pub(crate) struct VersionedFold {
    known: Option<u64>,
    held: Option<(Location, u64)>,
    delta: Option<(Location, u64)>,
    tombstone: Option<u64>,
    payload: Option<PayloadRef>,
    segment: Segment,
}

impl VersionedFold {
    fn above(&self) -> u64 {
        [self.known, self.delta.map(|d| d.1), self.tombstone]
            .into_iter()
            .flatten()
            .max()
            .unwrap_or(0)
    }

    /// # Errors
    /// A segment's copy older than an earlier segment's; a segment naming
    /// the id twice.
    pub(crate) fn push(&mut self, f: Fact) -> Result<(), FoldError> {
        match f {
            Fact::Row { run, row, version } => {
                self.segment.row(run, row)?;
                if let Some(k) = self.known
                    && version < k
                {
                    return Err(FoldError::OutOfOrder {
                        run,
                        version,
                        known: k,
                    });
                }
                self.known = Some(version);
                self.held = Some((Location::Segment { run, row }, version));
            }
            Fact::Insert {
                offset,
                version,
                payload: reference,
            } => {
                if version < self.above() {
                    return Ok(());
                }
                self.tombstone = None;
                self.delta = Some((Location::Log { offset }, version));
                self.payload = match reference {
                    Some(PayloadRef::Unchanged) | None => None,
                    Some(r) => Some(r),
                };
            }
            Fact::Delete { version } => {
                if version < self.above() {
                    return Ok(());
                }
                self.delta = None;
                self.payload = None;
                self.tombstone = Some(version);
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> IdState {
        let live = if self.tombstone.is_some() {
            None
        } else {
            self.delta.or(self.held)
        };
        IdState {
            live,
            tombstone: self.tombstone,
            payload: live.and(self.payload),
        }
    }
}

/// [`VersionedFold`] over every fact of one id.
///
/// # Errors
/// As [`VersionedFold::push`].
#[cfg(test)]
pub(crate) fn fold_versioned(facts: impl IntoIterator<Item = Fact>) -> Result<IdState, FoldError> {
    let mut f = VersionedFold::default();
    for fact in facts {
        f.push(fact)?;
    }
    Ok(f.finish())
}

#[cfg(test)]
#[path = "fold_tests.rs"]
mod tests;
