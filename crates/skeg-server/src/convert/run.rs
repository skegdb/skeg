//! The command: `skeg convert --from <source> --to <destination>`, its
//! phases in order, each depending on the ones before it:
//!
//! 1. **lock** every shard of the source - without it nothing is read;
//! 2. **digest** the source - without it nothing can be verified, so nothing
//!    is written;
//! 3. **refuse** a source holding entries a conversion cannot carry (FIFOs,
//!    sockets, devices), before anything is written;
//! 4. **create** the destination, marked `CONVERTING`;
//! 5. **convert** - not implemented yet: this build always stops here,
//!    declaring it, with the destination left marked, which no open takes;
//! 6. **verify** the source: digested again and compared with the first
//!    digest, whenever there was one, whatever failed after it.
//!
//! A run that stops reports the phase that stopped it and why, what became
//! of the source, and whether a destination was left (always marked).

use std::path::{Path, PathBuf};

use super::{Reached, SourceDigest, create_destination, lock_source};

/// The phase a run stopped at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Lock,
    Digest,
    Special,
    Destination,
    Convert,
}

/// What became of the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceCheck {
    /// There was no first digest to compare with.
    NotTaken,
    /// The second digest equals the first.
    Unchanged,
    /// The second digest differs: the source changed while it was held.
    Changed,
    /// The second digest could not be taken.
    Unverified(String),
}

/// What a run left of its destination, known from what it did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DestinationState {
    /// Nothing: no destination was created, or all of it was removed.
    None,
    /// Nothing at the final path; a hidden directory beside it was left.
    HiddenLeft(PathBuf),
    /// At the final path, marked `CONVERTING` - no open takes it -
    /// `certified` when its publication was made durable.
    Marked { path: PathBuf, certified: bool },
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Where it stopped, and why.
    pub stopped: (Phase, String),
    pub source: SourceCheck,
    pub destination: DestinationState,
}

/// Run a conversion of `from` into `to`.
#[must_use]
pub fn run(from: &Path, to: &Path) -> Report {
    let stop = |phase, why: String| Report {
        stopped: (phase, why),
        source: SourceCheck::NotTaken,
        destination: DestinationState::None,
    };
    let locks = match lock_source(from) {
        Ok(l) => l,
        Err(e) => return stop(Phase::Lock, e.to_string()),
    };
    let first = match locks.digest(None) {
        Ok(d) => d,
        Err(e) => return stop(Phase::Digest, e.to_string()),
    };
    // Every phase from here on depends on the first digest, and the source
    // is verified against it however they end.
    let verify = |report: Report| -> Report {
        let source = match locks.digest(None) {
            Ok(SourceDigest { sha256, .. }) if sha256 == first.sha256 => SourceCheck::Unchanged,
            Ok(_) => SourceCheck::Changed,
            Err(e) => SourceCheck::Unverified(e.to_string()),
        };
        Report { source, ..report }
    };
    if !first.special.is_empty() {
        let named: Vec<String> = first.special.iter().map(|p| p.display().to_string()).collect();
        return verify(stop(
            Phase::Special,
            format!(
                "the source holds entries a store never writes and a conversion cannot carry \
                 (a FIFO, a socket or a device): {}",
                named.join(", ")
            ),
        ));
    }
    let destination = match create_destination(&locks, to) {
        Ok(d) => d,
        Err(e) => {
            let left = match &e.reached {
                Reached::Nothing => DestinationState::None,
                Reached::HiddenLeft(p) => DestinationState::HiddenLeft(p.clone()),
                Reached::PublishedUncertified(p) => DestinationState::Marked {
                    path: p.clone(),
                    certified: false,
                },
            };
            return verify(Report {
                destination: left,
                ..stop(Phase::Destination, e.to_string())
            });
        }
    };
    verify(Report {
        stopped: (
            Phase::Convert,
            "the conversion of rows is not implemented yet: the destination stays marked \
             CONVERTING and no server opens it"
                .to_owned(),
        ),
        source: SourceCheck::NotTaken,
        destination: DestinationState::Marked {
            path: destination.path().to_path_buf(),
            certified: true,
        },
    })
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
