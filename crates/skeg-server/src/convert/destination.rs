// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a conversion writes: a new directory that a server never takes for
//! a store.
//!
//! Created under a hidden name beside its final place (same filesystem),
//! with `CONVERTING` written and made durable (file and directory) before
//! anything else. Then renamed to its final name without replacing anything
//! (a destination that appeared meanwhile fails the rename), and the parent
//! synced. The final path therefore holds nothing, or a directory marked
//! `CONVERTING` that every open refuses (`conversion_marker::gate`); never
//! an empty directory a server would start a store in.
//!
//! Bounds are checked on the filesystem, not on path spelling: the
//! destination's parent and every directory above it, reached through `..`
//! from descriptors, must not be the source's root.

use std::ffi::{OsStr, OsString};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use skeg_platform::Dir;

use super::SourceLocks;
use crate::conversion_marker::CONVERTING;

/// A conversion's destination, marked `CONVERTING` at its final path.
#[derive(Debug)]
pub struct Destination {
    dir: Dir,
    named: PathBuf,
}

impl Destination {
    /// The destination as named: for messages only. Writes go through
    /// [`Destination::dir`]; the name could lead elsewhere if reopened.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.named
    }

    /// The destination's directory, held since it was made: every write
    /// into the destination goes through it.
    #[must_use]
    pub fn dir(&self) -> &Dir {
        &self.dir
    }
}

/// The stages a test can stop a creation at, or act in.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    Checked,
    TempMade,
    MarkerWritten,
    Renamed,
    Remark,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DestEvent {
    MarkerSynced,
    TempSynced,
    Renamed,
    ParentSynced,
}

#[cfg(test)]
type Probe = (PathBuf, Stage, Box<dyn FnOnce() -> io::Result<()> + Send>);
#[cfg(test)]
pub(crate) static PROBES: parking_lot::Mutex<Vec<Probe>> = parking_lot::Mutex::new(Vec::new());
#[cfg(test)]
pub(crate) static EVENTS: parking_lot::Mutex<Vec<(PathBuf, DestEvent)>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
fn at(dst: &Path, stage: Stage) -> io::Result<()> {
    let probe = {
        let mut probes = PROBES.lock();
        let i = probes.iter().position(|(p, s, _)| p == dst && *s == stage);
        i.map(|i| probes.remove(i).2)
    };
    probe.map_or(Ok(()), |p| p())
}

/// Keep the hidden directories under `parent` from being removed, for every
/// user, root included: each gets an entry the cleanup does not know of.
#[cfg(test)]
pub(crate) fn pin_hidden(parent: &Path) -> io::Result<()> {
    for e in std::fs::read_dir(parent)? {
        let e = e?;
        if e.file_name().to_string_lossy().starts_with('.') {
            std::fs::write(e.path().join("pin"), b"")?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn event(dst: &Path, e: DestEvent) {
    EVENTS.lock().push((dst.to_path_buf(), e));
}

/// Syncs a test can make fail, by destination and step.
#[cfg(test)]
pub(crate) static FAIL_SYNC: parking_lot::Mutex<Vec<(PathBuf, DestEvent)>> =
    parking_lot::Mutex::new(Vec::new());

/// Make `step` durable with `sync`. Tests can fail a step, and read which
/// resource each sync hit from `skeg_platform::sync_log`.
fn durable(dst: &Path, step: DestStep, sync: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    #[cfg(test)]
    {
        let e = step.event();
        let mut fail = FAIL_SYNC.lock();
        if let Some(i) = fail.iter().position(|(p, s)| p == dst && *s == e) {
            fail.remove(i);
            return Err(io::Error::other("a sync failed"));
        }
    }
    sync()?;
    #[cfg(test)]
    event(dst, step.event());
    #[cfg(not(test))]
    let _ = (dst, step);
    Ok(())
}

/// The syncs of a creation, in the order they must happen.
#[derive(Debug, Clone, Copy)]
enum DestStep {
    Marker,
    Temp,
    Parent,
}

#[cfg(test)]
impl DestStep {
    fn event(self) -> DestEvent {
        match self {
            Self::Marker => DestEvent::MarkerSynced,
            Self::Temp => DestEvent::TempSynced,
            Self::Parent => DestEvent::ParentSynced,
        }
    }
}

/// How far a creation that failed got, known from what it did - never by
/// looking at the final path afterwards, where a directory could be anyone's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reached {
    /// Nothing of it is left: no hidden directory, nothing at the final path.
    Nothing,
    /// Nothing at the final path, but the hidden directory could not be
    /// removed and stays. `marked` only when this run knows it left
    /// `CONVERTING` in it: a server would take an unmarked empty directory
    /// for a new store.
    HiddenLeft { path: PathBuf, marked: bool },
    /// Its own rename put it at the final path, marked `CONVERTING`, and the
    /// publication was not made durable: it is there, and no open takes it.
    PublishedUncertified(PathBuf),
}

/// A creation that failed, and how far it got.
#[derive(Debug)]
pub struct DestinationError {
    pub error: io::Error,
    pub reached: Reached,
}

impl DestinationError {
    /// The kind of the underlying error.
    #[must_use]
    pub fn kind(&self) -> io::ErrorKind {
        self.error.kind()
    }
}

impl std::fmt::Display for DestinationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.reached {
            Reached::Nothing => write!(f, "{}", self.error),
            Reached::HiddenLeft { path, marked } => write!(
                f,
                "{}; the hidden directory {} was left behind{}",
                self.error,
                path.display(),
                if *marked {
                    ", marked CONVERTING"
                } else {
                    ", NOT known to be marked CONVERTING"
                }
            ),
            Reached::PublishedUncertified(p) => write!(
                f,
                "{}; {} was published, marked CONVERTING, without its publication made durable",
                self.error,
                p.display()
            ),
        }
    }
}

impl std::error::Error for DestinationError {}

const MARKER_TEXT: &[u8] = b"skeg convert: this directory is a conversion that has not concluded\n";

fn nothing(error: io::Error) -> DestinationError {
    DestinationError {
        error,
        reached: Reached::Nothing,
    }
}

fn refused(dst: &Path, why: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("{} cannot be the destination: {why}", dst.display()),
    )
}

/// Create the destination `dst` for converting `source`.
///
/// # Errors
/// No plain final name or parent, parent cannot be opened, inside the
/// source, already exists (now or at publish), or an error creating, writing
/// or syncing. Each says how far the creation got.
pub fn create_destination(
    source: &SourceLocks,
    dst: &Path,
) -> Result<Destination, DestinationError> {
    let (parent, parent_path, name, temp) = prepare(source, dst).map_err(nothing)?;
    publish(dst, &parent, parent_path, name, &temp)
}

/// Whether `dst` can be the destination for `source`: plain final name,
/// parent opens, not inside the source, not already there. Creates nothing,
/// so the command can ask before reading the source.
///
/// # Errors
/// Why it cannot.
pub fn check_destination(source: &SourceLocks, dst: &Path) -> io::Result<()> {
    checked(source, dst).map(|_| ())
}

/// The checks and the hidden directory: nothing of this is at the final path.
fn prepare<'a>(
    source: &SourceLocks,
    dst: &'a Path,
) -> io::Result<(Dir, &'a Path, &'a OsStr, OsString)> {
    let (parent, parent_path, name) = checked(source, dst)?;
    #[cfg(test)]
    at(dst, Stage::Checked)?;

    let temp = temp_name(name);
    parent.mkdir(&temp, 0o755)?;
    Ok((parent, parent_path, name, temp))
}

fn checked<'a>(source: &SourceLocks, dst: &'a Path) -> io::Result<(Dir, &'a Path, &'a OsStr)> {
    let name = dst
        .file_name()
        .ok_or_else(|| refused(dst, "it has no final name"))?;
    if dst.components().next_back() != Some(std::path::Component::Normal(name)) {
        return Err(refused(dst, "its last component is not a plain name"));
    }
    let parent_path = match dst.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let parent = Dir::open(parent_path)?;
    // Not inside the source: the parent and every directory above it, by
    // identity, reached through `..` from descriptors.
    let source_root = source.root.identity()?;
    let mut above = parent.parent()?;
    let mut here = parent.identity()?;
    loop {
        if here == source_root {
            return Err(refused(dst, "it is inside the source"));
        }
        let up = above.identity()?;
        if up == here {
            break;
        }
        here = up;
        above = above.parent()?;
    }
    match parent.stat_at(name) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "{} exists: a conversion writes into a new directory only",
                    dst.display()
                ),
            ));
        }
    }
    Ok((parent, parent_path, name))
}

/// Mark the hidden directory, rename it into place and make that durable.
fn publish(
    dst: &Path,
    parent: &Dir,
    parent_path: &Path,
    name: &OsStr,
    temp: &OsStr,
) -> Result<Destination, DestinationError> {
    let mut wrote_marker = false;
    let made = (|| {
        #[cfg(test)]
        at(dst, Stage::TempMade)?;
        let dir = parent.subdir(temp)?;
        let mut marker = dir.create_new(OsStr::new(CONVERTING))?;
        wrote_marker = true;
        marker.write_all(MARKER_TEXT)?;
        #[cfg(test)]
        at(dst, Stage::MarkerWritten)?;
        durable(dst, DestStep::Marker, || skeg_platform::sync_file(&marker))?;
        durable(dst, DestStep::Temp, || dir.sync())?;
        parent.rename_noreplace(temp, name)?;
        Ok(dir)
    })();
    let dir = match made {
        Ok(dir) => dir,
        Err(e) => {
            // Nothing published: remove the hidden directory; whatever
            // appeared at the final name is not touched. A hidden directory
            // that will not go is reported, with whether this run knows it
            // is marked.
            let left = match parent.subdir(temp) {
                Ok(d) => match d.remove_file(OsStr::new(CONVERTING)) {
                    Err(m) if m.kind() != io::ErrorKind::NotFound => Some((m, wrote_marker)),
                    _ => parent.remove_dir(temp).err().map(|c| {
                        // The directory stays without its marker: marked
                        // again, and reported unmarked if that fails too.
                        let remarked = (|| {
                            #[cfg(test)]
                            at(dst, Stage::Remark)?;
                            d.create_new(OsStr::new(CONVERTING))?.write_all(MARKER_TEXT)
                        })();
                        (c, remarked.is_ok())
                    }),
                },
                Err(c) if c.kind() != io::ErrorKind::NotFound => Some((c, false)),
                Err(_) => None,
            };
            return Err(match left {
                None => nothing(e),
                Some((c, marked)) => DestinationError {
                    error: io::Error::new(
                        e.kind(),
                        format!("{e} (removing the hidden directory: {c})"),
                    ),
                    reached: Reached::HiddenLeft {
                        path: parent_path.join(temp),
                        marked,
                    },
                },
            });
        }
    };
    // From here the destination is at its final path, by this run's own
    // rename: whatever fails now leaves it there, marked.
    let uncertified = |error| DestinationError {
        error,
        reached: Reached::PublishedUncertified(dst.to_path_buf()),
    };
    #[cfg(test)]
    event(dst, DestEvent::Renamed);
    #[cfg(test)]
    at(dst, Stage::Renamed).map_err(uncertified)?;
    durable(dst, DestStep::Parent, || parent.sync()).map_err(uncertified)?;
    Ok(Destination {
        dir,
        named: dst.to_path_buf(),
    })
}

/// A hidden name beside `name`, unique enough to be taken only by this run.
fn temp_name(name: &OsStr) -> OsString {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    let mut t = OsString::from(".");
    t.push(name);
    t.push(format!(".skeg-convert-{:016x}", h.finish()));
    t
}

#[cfg(test)]
#[path = "destination_tests.rs"]
mod tests;
