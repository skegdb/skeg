//! The command: `skeg convert --from <source> --to <destination>`, its
//! phases in order, each depending on the ones before it:
//!
//! 1. **lock** every shard of the source - without it nothing is read - and
//!    check the destination, before anything of the source is read;
//! 2. **digest** the source - without it nothing can be verified, so nothing
//!    is written;
//! 3. **refuse** a source holding entries a store never writes (links, FIFOs,
//!    sockets, devices), before anything is written;
//! 4. **create** the destination, marked `CONVERTING`;
//! 5. **convert** - not implemented yet: this build always stops here,
//!    declaring it, with the destination left marked, which no open takes;
//! 6. **verify** the source: digested again and compared with the first
//!    digest, whenever there was one, whatever failed after it. A difference
//!    is reported by the entries whose listing differs; a destination the
//!    run made keeps both listings (`SOURCE-LISTING.first`, `.second`).
//!
//! A run that stops reports the phase that stopped it and why, what became
//! of the source, and whether a destination was left (always marked).

use std::path::{Path, PathBuf};

use super::{Change, Destination, Reached, check_destination, create_destination, differences, lock_source};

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
    /// The entries whose listing differs, by path - what changed, not who
    /// changed it.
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
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Where it stopped, and why.
    pub stopped: (Phase, String),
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
    let stop = |phase, why: String| Report {
        stopped: (phase, why),
        source: SourceCheck::NotTaken,
        destination: DestinationState::None,
        listings: Vec::new(),
    };
    let locks = match lock_source(from) {
        Ok(l) => l,
        Err(e) => return stop(Phase::Lock, e.to_string()),
    };
    // A destination that cannot be one is refused before the source is read.
    if let Err(e) = check_destination(&locks, to) {
        return stop(Phase::Destination, e.to_string());
    }
    let mut first_listing = Vec::new();
    let first = match locks.digest(Some(&mut first_listing)) {
        Ok(d) => d,
        Err(e) => return stop(Phase::Digest, e.to_string()),
    };
    // Every phase from here on depends on the first digest, and the source
    // is verified against it however they end. A destination of the run's
    // own keeps both listings.
    let verify = |report: Report, keep: Option<&Destination>| -> Report {
        let mut second_listing = Vec::new();
        let second = locks.digest(Some(&mut second_listing));
        let source = match &second {
            Ok(d) if d.sha256 == first.sha256 => SourceCheck::Unchanged,
            Ok(_) => match differences(&first_listing, &second_listing) {
                Ok(changed) => SourceCheck::Changed(changed),
                Err(e) => SourceCheck::Unverified(format!("the digests differ, and their listings do not compare: {e}")),
            },
            Err(e) => SourceCheck::Unverified(e.to_string()),
        };
        let mut listings = Vec::new();
        if let Some(dest) = keep {
            // A second listing cut short by an error is not one.
            let kept = [(LISTING_FIRST, &first_listing, true), (LISTING_SECOND, &second_listing, second.is_ok())];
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
        let named: Vec<String> = first.special.iter().map(|p| p.display().to_string()).collect();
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
    verify(
        Report {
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
            listings: Vec::new(),
        },
        Some(&destination),
    )
}

/// Write one listing into the destination, through its directory's
/// descriptor, durably. One that cannot be written is left out of the
/// report's list, not reported as kept.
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
