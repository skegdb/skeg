// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `skeg convert --from <source> --to <destination>`. Phases, each needing
//! the ones before:
//!
//! 1. **lock** every source shard and check the destination, before reading
//!    anything of the source;
//! 2. **digest** the source: without it nothing can be verified, so nothing
//!    is written;
//! 3. **refuse** a source with entries a store never writes (links, FIFOs,
//!    sockets, devices), before writing;
//! 4. **create** the destination, marked `CONVERTING`;
//! 5. **convert**: read the source, write the destination, verify after a
//!    reopen ([`super::copy`]). Damage or ambiguity is INCOMPLETE: nothing
//!    written or nothing published;
//! 6. **verify** the source: digested again and compared with the first
//!    digest, whenever there was one, whatever failed after it. A difference
//!    is reported by entry; a destination the run made keeps both listings
//!    (`SOURCE-LISTING.first`, `.second`);
//! 7. **publish**, only for a VERIFIED conversion of an unchanged source:
//!    report and manifest written, `CONVERTING` removed. Activation then
//!    waits for the security declarations.
//!
//! A run reports where and why it ended, its outcome, the source's state and
//! what it left of the destination.

use std::path::{Path, PathBuf};

use super::copy::{self, Carried, Converted};
use super::{
    Change, Destination, Reached, check_destination, create_destination, differences, lock_source,
};

/// The phase a run stopped at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Lock,
    Digest,
    Special,
    Destination,
    Convert,
    Publish,
}

/// What a run achieved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// An error: I/O, a lock, a source that changed, a publication that
    /// failed.
    Failed,
    /// Damage or ambiguity in the source, or a destination that did not read
    /// back as the source: each said. Nothing published.
    Incomplete(NotDecided),
    /// Carried, verified after a reopen, published.
    Verified(Carried),
    /// The budget could not hold the conversion; carries the numbers.
    /// Implies nothing about the source; nothing published.
    OutOfBudget(super::budget::Refusal),
}

/// What a run left undecided: the examples it kept, each kind's count and
/// the total, apart - a count is never read off the lines shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotDecided {
    /// The first occurrences, in the order they were found.
    pub examples: Vec<String>,
    /// Each kind found and its count, in the kinds' order; empty for a list
    /// whose every line is one finding.
    pub kinds: Vec<(&'static str, u64)>,
    /// Every occurrence, the examples among them.
    pub total: u64,
}

impl NotDecided {
    /// Findings listed whole: each line one, none omitted.
    pub(crate) fn listed(examples: Vec<String>) -> Self {
        Self {
            total: examples.len() as u64,
            examples,
            kinds: Vec::new(),
        }
    }

    /// What a terminal shows: the first `shown` examples, how many more
    /// there are, each kind's count.
    pub fn summary(&self, shown: usize) -> Vec<String> {
        let mut lines: Vec<String> = self
            .examples
            .iter()
            .take(shown)
            .map(|e| format!("not decided: {e}"))
            .collect();
        let omitted = self.total.saturating_sub(lines.len() as u64);
        if omitted > 0 {
            lines.push(format!("... and {omitted} more not decided"));
        }
        lines.extend(self.kinds.iter().map(|(kind, n)| format!("{kind}: {n}")));
        lines
    }
}

/// What became of the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceCheck {
    /// There was no first digest to compare with.
    NotTaken,
    /// The second digest equals the first.
    Unchanged,
    /// Second digest differs: the source changed while held. Entries whose
    /// listing differs, by path.
    Changed(Vec<(PathBuf, Change)>),
    /// The second digest could not be taken.
    Unverified(String),
}

/// What a run left of its destination, known from what it did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DestinationState {
    /// Nothing: no destination was created, or all of it was removed.
    None,
    /// Nothing at the final path; a hidden directory beside it was left,
    /// `marked` when this run knows it holds `CONVERTING`.
    HiddenLeft { path: PathBuf, marked: bool },
    /// At the final path, marked `CONVERTING` - no open takes it -
    /// `certified` when its publication was made durable.
    Marked { path: PathBuf, certified: bool },
    /// Converted and published at the final path, `CONVERTING` gone; it
    /// opens once its security is declared.
    Published { path: PathBuf },
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Where it ended, and why.
    pub stopped: (Phase, String),
    pub outcome: Outcome,
    pub source: SourceCheck,
    pub destination: DestinationState,
    /// The listings of the source's two digests, kept in the destination
    /// when the run made one: empty when it did not.
    pub listings: Vec<PathBuf>,
}

/// The listing each digest hashed, kept in the destination.
pub const LISTING_FIRST: &str = "SOURCE-LISTING.first";
pub const LISTING_SECOND: &str = "SOURCE-LISTING.second";

/// Run a conversion of `from` into `to`.
#[must_use]
pub fn run(from: &Path, to: &Path) -> Report {
    run_with(
        from,
        to,
        copy::PrefixedKeys::Undeclared,
        super::budget::DEFAULT_BUDGET,
    )
}

/// [`run`] with the operator's declaration of the long keys' owner (see
/// [`copy::PrefixedKeys`]) and a memory budget in bytes.
#[must_use]
pub fn run_with(
    from: &Path,
    to: &Path,
    prefixed: copy::PrefixedKeys,
    memory_budget: u64,
) -> Report {
    let stop = |phase, why: String| Report {
        stopped: (phase, why),
        outcome: Outcome::Failed,
        source: SourceCheck::NotTaken,
        destination: DestinationState::None,
        listings: Vec::new(),
    };
    let budget = match super::budget::Budget::new(memory_budget) {
        Ok(b) => b,
        Err(e) => return stop(Phase::Lock, e),
    };
    let governor = budget.governor();
    let mut lock = super::trace::phase("lock", Some(&governor));
    let locks = match lock_source(from) {
        Ok(l) => l,
        Err(e) => return stop(Phase::Lock, e.to_string()),
    };
    lock.add("shards", locks.shards().len() as u64);
    lock.ok();
    drop(lock);
    // A destination that cannot be one is refused before the source is read.
    if let Err(e) = check_destination(&locks, to) {
        return stop(Phase::Destination, e.to_string());
    }
    let mut first_listing = Vec::new();
    let mut digest = super::trace::phase("digest-first", Some(&governor));
    let first = match locks.digest(Some(&mut first_listing)) {
        Ok(d) => d,
        Err(e) => return stop(Phase::Digest, e.to_string()),
    };
    digest.ok();
    drop(digest);
    // Everything from here depends on the first digest; the source is
    // verified against it however the phases end. A destination the run made
    // keeps both listings.
    let verify = |report: Report, keep: Option<&Destination>| -> Report {
        let mut second_listing = Vec::new();
        let mut digest = super::trace::phase("digest-second", Some(&governor));
        let second = locks.digest(Some(&mut second_listing));
        if second.is_ok() {
            digest.ok();
        }
        drop(digest);
        let source = match &second {
            Ok(d) if d.sha256 == first.sha256 => SourceCheck::Unchanged,
            Ok(_) => match differences(&first_listing, &second_listing) {
                Ok(changed) => SourceCheck::Changed(changed),
                Err(e) => SourceCheck::Unverified(format!(
                    "the digests differ, and their listings do not compare: {e}"
                )),
            },
            Err(e) => SourceCheck::Unverified(e.to_string()),
        };
        let mut listings = Vec::new();
        if let Some(dest) = keep {
            // A second listing cut short by an error is not one.
            let kept = [
                (LISTING_FIRST, &first_listing, true),
                (LISTING_SECOND, &second_listing, second.is_ok()),
            ];
            for (name, bytes, whole) in kept {
                if whole && keep_listing(dest, name, bytes).is_ok() {
                    listings.push(dest.path().join(name));
                }
            }
        }
        Report {
            source,
            listings,
            ..report
        }
    };
    if !first.special.is_empty() {
        let named: Vec<String> = first
            .special
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        return verify(
            stop(
                Phase::Special,
                format!(
                    "the source holds entries a store never writes and a conversion does not carry \
                     (a link, a FIFO, a socket or a device): {}",
                    named.join(", ")
                ),
            ),
            None,
        );
    }
    let destination = match create_destination(&locks, to) {
        Ok(d) => d,
        Err(e) => {
            let left = match &e.reached {
                Reached::Nothing => DestinationState::None,
                Reached::HiddenLeft { path, marked } => DestinationState::HiddenLeft {
                    path: path.clone(),
                    marked: *marked,
                },
                Reached::PublishedUncertified(p) => DestinationState::Marked {
                    path: p.clone(),
                    certified: false,
                },
            };
            return verify(
                Report {
                    destination: left,
                    ..stop(Phase::Destination, e.to_string())
                },
                None,
            );
        }
    };
    let marked = DestinationState::Marked {
        path: destination.path().to_path_buf(),
        certified: true,
    };
    // A runtime of its own, on a thread of its own: the caller may be running
    // one already, and a runtime cannot block inside another.
    let mut converting = super::trace::phase("convert", Some(&governor));
    let converted = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                tokio::runtime::Builder::new_multi_thread()
                    .thread_name("skeg-convert")
                    .worker_threads(super::budget::CONVERT_WORKERS)
                    .max_blocking_threads(super::budget::CONVERT_BLOCKING)
                    .enable_all()
                    .build()
                    .and_then(|rt| {
                        rt.block_on(copy::convert(&locks, &destination, prefixed, &budget))
                    })
            })
            .join()
            .unwrap_or_else(|_| Err(std::io::Error::other("the conversion's thread panicked")))
    });
    if matches!(converted, Ok(Converted::Verified(_))) {
        converting.ok();
    } else if matches!(converted, Ok(Converted::OutOfBudget(_))) {
        converting.refused();
    }
    drop(converting);
    let carried = match converted {
        Err(e) => {
            return verify(
                Report {
                    destination: marked,
                    ..stop(Phase::Convert, e.to_string())
                },
                Some(&destination),
            );
        }
        Ok(Converted::Incomplete(why)) => {
            return verify(
                Report {
                    destination: marked,
                    outcome: Outcome::Incomplete(why.clone()),
                    ..stop(
                        Phase::Convert,
                        format!("INCOMPLETE: {} records or files not decided", why.total),
                    )
                },
                Some(&destination),
            );
        }
        Ok(Converted::OutOfBudget(refused)) => {
            return verify(
                Report {
                    destination: marked,
                    outcome: Outcome::OutOfBudget(refused.clone()),
                    ..stop(Phase::Convert, format!("RESOURCES: {refused}"))
                },
                Some(&destination),
            );
        }
        Ok(Converted::Verified(c)) => c,
    };
    #[cfg(test)]
    converted_probe(from);
    let report = verify(
        Report {
            destination: marked,
            ..stop(Phase::Publish, String::new())
        },
        Some(&destination),
    );
    if report.source != SourceCheck::Unchanged {
        return Report {
            stopped: (
                Phase::Publish,
                "the source is not known unchanged: nothing published".to_owned(),
            ),
            ..report
        };
    }
    let mut publishing = super::trace::phase("publish", Some(&governor));
    let text = copy::report_text(&carried, &first.sha256);
    match copy::publish(&destination, &first.sha256, &text) {
        Ok(()) => Report {
            stopped: (Phase::Publish, {
                publishing.ok();
                "converted, verified and published".to_owned()
            }),
            outcome: Outcome::Verified(carried),
            destination: DestinationState::Published {
                path: destination.path().to_path_buf(),
            },
            ..report
        },
        Err(e) => Report {
            stopped: (Phase::Publish, format!("publishing: {e}")),
            ..report
        },
    }
}

/// A probe run once, for a source, after its rows are converted and before
/// it is digested again: what a writer ignoring the locks would do then.
#[cfg(test)]
pub(crate) static CONVERTED_PROBES: parking_lot::Mutex<Vec<super::RootProbe>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
fn converted_probe(from: &Path) {
    let probe = {
        let mut probes = CONVERTED_PROBES.lock();
        probes
            .iter()
            .position(|(p, _)| p == from)
            .map(|i| probes.remove(i).1)
    };
    if let Some(probe) = probe {
        probe();
    }
}

/// Write one listing into the destination through its directory descriptor,
/// durably. One that cannot be written is left out of the report's list.
fn keep_listing(dest: &Destination, name: &str, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut f = dest.dir().create_new(std::ffi::OsStr::new(name))?;
    f.write_all(bytes)?;
    skeg_platform::sync_file(&f)?;
    dest.dir().sync()
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
