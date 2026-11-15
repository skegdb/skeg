// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Update a converted store's security declarations: the `auth` and `quotas`
//! lines of its `CONVERTED` manifest, nothing else.
//!
//! Offline, under every shard's lock (a running server holds them). Both
//! declarations are given every time: `none` is a choice, not a default.
//! Each declared file is checked before anything is written: an absolute
//! path the manifest can hold (UTF-8, one line), opened without following a
//! link or blocking, a regular file, read by the server's own parser from
//! that same descriptor. The pair is checked as the server loads it: quotas
//! are always `<auth>.quotas`.
//!
//! The manifest is replaced durably: written beside it (`CONVERTED.tmp`),
//! synced, renamed over it, root synced. How far a failure got (not
//! published, published but not certified, certified) is known from what was
//! done, never from the directory's state afterwards.

use std::ffi::OsStr;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::conversion_marker::{
    CONVERTED, CONVERTED_TMP, CONVERTING, Declared, Manifest, Security,
};

/// How far an update got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclareReached {
    /// The manifest in force is the old one.
    Unchanged,
    /// The new manifest is the one the directory names, its publication not
    /// made durable: a crash may bring the old one back.
    PublishedUncertified,
    /// The new manifest is in force and durable.
    Certified,
}

/// A declared file as it was checked: its path and the identity of the file
/// the server's parser read there. Diagnostic only - nothing persists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedFile {
    pub what: &'static str,
    pub path: PathBuf,
    pub identity: (u64, u64),
}

/// A finished update.
#[derive(Debug)]
pub struct DeclareOutcome {
    pub before: Security,
    pub after: Security,
    pub files: Vec<CheckedFile>,
    /// A `CONVERTED.tmp` an earlier, unpublished update left, removed first.
    pub removed_leftover: bool,
}

/// An update that stopped, and how far it got.
#[derive(Debug)]
pub struct DeclareError {
    pub error: io::Error,
    pub reached: DeclareReached,
    /// A `CONVERTED.tmp` this update wrote and could not remove.
    pub tmp_left: bool,
}

impl std::fmt::Display for DeclareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for DeclareError {}

/// Replace the security declarations of the converted store at `to`.
///
/// # Errors
/// See [`DeclareError`]. A refusal before the write leaves the store
/// `Unchanged`.
pub fn declare(to: &Path, wanted: &Security) -> Result<DeclareOutcome, DeclareError> {
    let unchanged = |error: io::Error| DeclareError {
        error,
        reached: DeclareReached::Unchanged,
        tmp_left: false,
    };
    // Checked before the store is touched: what is declared, and the files.
    let files = check_declarations(wanted).map_err(unchanged)?;
    let locks = super::lock_source(to).map_err(unchanged)?;
    let root = &locks.root;
    let (before, leftover) = read_converted(root, to).map_err(unchanged)?;
    let next = Manifest {
        security: wanted.clone(),
        ..before.clone()
    };
    let bytes = next.encode().map_err(unchanged)?;
    // Only once the new manifest is whole: a refusal leaves the leftover,
    // and the activation it blocks, as they were.
    if leftover {
        root.remove_file(OsStr::new(CONVERTED_TMP))
            .map_err(unchanged)?;
    }
    let removed_leftover = leftover;
    publish(root, to, &bytes)?;
    // Read back, by the root held: what is in force is what was written.
    let back = read_manifest(root, to).map_err(|error| DeclareError {
        error,
        reached: DeclareReached::Certified,
        tmp_left: false,
    })?;
    if back != next {
        return Err(DeclareError {
            error: io::Error::new(
                io::ErrorKind::InvalidData,
                "the manifest read back is not the one written",
            ),
            reached: DeclareReached::Certified,
            tmp_left: false,
        });
    }
    Ok(DeclareOutcome {
        before: before.security,
        after: next.security,
        files,
        removed_leftover,
    })
}

/// The declarations, and every file they name, as the server would read
/// them - before anything is written.
#[cfg_attr(not(feature = "tenant-auth"), allow(unused_mut))]
fn check_declarations(wanted: &Security) -> io::Result<Vec<CheckedFile>> {
    let refuse = |msg: String| io::Error::new(io::ErrorKind::InvalidInput, msg);
    for (what, d) in [("authentication", &wanted.auth), ("quotas", &wanted.quotas)] {
        if *d == Declared::Undeclared {
            return Err(refuse(format!(
                "{what} must be declared: none or a file - never left undeclared"
            )));
        }
    }
    let mut files = Vec::new();
    match (&wanted.auth, &wanted.quotas) {
        (Declared::None, Declared::External(q)) => {
            return Err(refuse(format!(
                "quotas declared in {} with no authentication file: a server reads its quotas \
                 beside its authentication file, so no server could satisfy this",
                q.display()
            )));
        }
        #[cfg(not(feature = "tenant-auth"))]
        (Declared::External(a), _) => {
            return Err(refuse(format!(
                "authentication declared in {}: this build has no tenant-auth support to read it",
                a.display()
            )));
        }
        #[cfg(feature = "tenant-auth")]
        (Declared::External(a), quotas) => {
            files.push(check_file("authentication", a, &|p, f| {
                skeg_tenant::AuthStore::read_open(p, f)
                    .map(|_| ())
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
            })?);
            if let Declared::External(q) = quotas {
                let mut beside = a.clone().into_os_string();
                beside.push(".quotas");
                if q.as_os_str() != beside {
                    return Err(refuse(format!(
                        "quotas declared in {}, but a server started with {} reads its quotas from \
                         {}.quotas",
                        q.display(),
                        a.display(),
                        a.display()
                    )));
                }
                files.push(check_file("quotas", q, &|p, f| {
                    crate::tenant_auth::limits::LimitsStore::read_open(p, f).map(|_| ())
                })?);
            }
        }
        _ => {}
    }
    Ok(files)
}

/// The server's decoding of a declared file, through a descriptor already
/// opened and checked.
#[cfg(feature = "tenant-auth")]
type Parser<'a> = &'a dyn Fn(&Path, &mut std::fs::File) -> io::Result<()>;

/// One declared file: a path the manifest can hold, a regular file opened
/// without following a link or blocking on a FIFO, parsed by the server's
/// own parser through that descriptor, and still the file the path names
/// once read. A replacement is never opened.
#[cfg(feature = "tenant-auth")]
fn check_file(what: &'static str, path: &Path, parse: Parser<'_>) -> io::Result<CheckedFile> {
    use std::os::unix::fs::MetadataExt;
    let refuse =
        |msg: String| io::Error::new(io::ErrorKind::InvalidInput, format!("{what}: {msg}"));
    let text = path.to_str().ok_or_else(|| {
        refuse(format!(
            "{} is not UTF-8: the manifest cannot hold it",
            path.display()
        ))
    })?;
    if !path.is_absolute() || text.contains(['\n', '\r']) {
        return Err(refuse(format!(
            "{} is not an absolute path on one line",
            path.display()
        )));
    }
    let mut opened = skeg_platform::open_regular_nofollow(path).map_err(|e| {
        refuse(format!(
            "{} is not a plain regular file (links are not followed): {e}",
            path.display()
        ))
    })?;
    let m = opened.metadata()?;
    let identity = (m.dev(), m.ino());
    #[cfg(test)]
    file_opened(path);
    let decoded = parse(path, &mut opened);
    // Still the file the path names, asked without opening it: a FIFO or a
    // link put there meanwhile is neither waited on nor followed.
    let named = std::fs::symlink_metadata(path)
        .map(|m| (m.dev(), m.ino()))
        .ok();
    if named != Some(identity) {
        return Err(refuse(format!(
            "{} changed while it was checked",
            path.display()
        )));
    }
    decoded.map_err(|e| refuse(format!("{} does not read as one: {e}", path.display())))?;
    Ok(CheckedFile {
        what,
        path: path.to_path_buf(),
        identity,
    })
}

/// The manifest in force (store checked to be a finished conversion), and
/// whether an unpublished update left a temporary (a plain file). Removes
/// nothing.
fn read_converted(root: &skeg_platform::Dir, to: &Path) -> io::Result<(Manifest, bool)> {
    let refuse = |msg: String| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {msg}", to.display()),
        )
    };
    match root.stat_at(OsStr::new(CONVERTING)) {
        Ok(_) => {
            return Err(refuse(format!(
                "{CONVERTING} is present: the conversion did not conclude"
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let manifest = read_manifest(root, to)?;
    let leftover = match root.stat_at(OsStr::new(CONVERTED_TMP)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(e),
        // A file, and only a file, is what an update leaves before its
        // rename; the name is never followed.
        Ok(st) if st.kind == skeg_platform::Kind::File => true,
        Ok(_) => {
            return Err(refuse(format!(
                "{CONVERTED_TMP} is there and is not a file an update leaves"
            )));
        }
    };
    Ok((manifest, leftover))
}

fn read_manifest(root: &skeg_platform::Dir, to: &Path) -> io::Result<Manifest> {
    const MAX: u64 = crate::conversion_marker::MANIFEST_MAX_BYTES;
    let refuse = |msg: String| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {msg}", to.display()),
        )
    };
    let st = root
        .stat_at(OsStr::new(CONVERTED))
        .map_err(|e| refuse(format!("no {CONVERTED}: {e}")))?;
    if st.kind != skeg_platform::Kind::File {
        return Err(refuse(format!("{CONVERTED} is not a file")));
    }
    let mut bytes = Vec::new();
    root.open_beneath(Path::new(CONVERTED))?
        .take(MAX + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX {
        return Err(refuse(format!("{CONVERTED} is larger than a manifest")));
    }
    Manifest::parse(&bytes).map_err(|e| refuse(format!("{CONVERTED} is not a valid manifest: {e}")))
}

/// Write `bytes` beside the manifest, sync, rename over it, sync the root -
/// saying how far it got when a step fails.
fn publish(root: &skeg_platform::Dir, to: &Path, bytes: &[u8]) -> Result<(), DeclareError> {
    let tmp = OsStr::new(CONVERTED_TMP);
    let mut created = false;
    let before_rename = (|| {
        #[cfg(test)]
        at(to, Stage::BeforeTmp)?;
        let mut f = root.create_new(tmp)?;
        created = true;
        f.write_all(bytes)?;
        #[cfg(test)]
        at(to, Stage::TmpWritten)?;
        skeg_platform::sync_file(&f)?;
        #[cfg(test)]
        at(to, Stage::TmpSynced)?;
        root.rename_replacing(tmp, OsStr::new(CONVERTED))
    })();
    if let Err(error) = before_rename {
        // Not published: the old manifest is in force. Remove the
        // temporary if this attempt created it; a name it could not
        // create is someone else's and stays. Otherwise report it left.
        let tmp_left = created
            && match root.remove_file(tmp) {
                Ok(()) => false,
                Err(e) => e.kind() != io::ErrorKind::NotFound,
            };
        return Err(DeclareError {
            error,
            reached: DeclareReached::Unchanged,
            tmp_left,
        });
    }
    let uncertified = |error| DeclareError {
        error,
        reached: DeclareReached::PublishedUncertified,
        tmp_left: false,
    };
    #[cfg(test)]
    at(to, Stage::Renamed).map_err(uncertified)?;
    let _ = to;
    root.sync().map_err(uncertified)
}

/// The windows of the publication a test can stop an update in.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// Just before the new manifest is created beside the old.
    BeforeTmp,
    /// The new manifest written beside the old, not yet synced.
    TmpWritten,
    /// Synced, not yet renamed.
    TmpSynced,
    /// Renamed over the old, the root not yet synced.
    Renamed,
}

#[cfg(test)]
type Probe = (
    std::path::PathBuf,
    Stage,
    Box<dyn FnOnce() -> io::Result<()> + Send>,
);

#[cfg(test)]
static PROBES: parking_lot::Mutex<Vec<Probe>> = parking_lot::Mutex::new(Vec::new());

/// Arm a probe for the next update of `to` reaching `stage`; its error is
/// the step's.
#[cfg(test)]
pub(crate) fn probe(to: &Path, stage: Stage, f: impl FnOnce() -> io::Result<()> + Send + 'static) {
    PROBES.lock().push((to.to_path_buf(), stage, Box::new(f)));
}

#[cfg(all(test, feature = "tenant-auth"))]
type FileProbe = (PathBuf, Box<dyn FnOnce() + Send>);
#[cfg(all(test, feature = "tenant-auth"))]
static FILE_PROBES: parking_lot::Mutex<Vec<FileProbe>> = parking_lot::Mutex::new(Vec::new());

/// Arm a probe run once the declared file `path` has been opened and before
/// it is read.
#[cfg(all(test, feature = "tenant-auth"))]
pub(crate) fn probe_file(path: &Path, f: impl FnOnce() + Send + 'static) {
    FILE_PROBES.lock().push((path.to_path_buf(), Box::new(f)));
}

#[cfg(all(test, feature = "tenant-auth"))]
fn file_opened(path: &Path) {
    let p = {
        let mut probes = FILE_PROBES.lock();
        let i = probes.iter().position(|(p, _)| p == path);
        i.map(|i| probes.remove(i).1)
    };
    if let Some(f) = p {
        f();
    }
}

/// The first line of a report, from the state reached.
#[must_use]
pub fn headline(reached: DeclareReached) -> &'static str {
    match reached {
        DeclareReached::Unchanged => "declarations NOT updated",
        DeclareReached::PublishedUncertified => "declarations published, NOT certified",
        DeclareReached::Certified => "declarations updated and certified",
    }
}

#[cfg(test)]
fn at(to: &Path, stage: Stage) -> io::Result<()> {
    let p = {
        let mut probes = PROBES.lock();
        let i = probes.iter().position(|(p, s, _)| p == to && *s == stage);
        i.map(|i| probes.remove(i).2)
    };
    p.map_or(Ok(()), |f| f())
}

#[cfg(test)]
#[path = "declare_tests.rs"]
mod tests;
