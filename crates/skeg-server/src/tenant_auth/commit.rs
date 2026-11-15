// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Replacing a credentials file: the one commit `auth.kdb` and its `.quotas`
//! both go through. A temporary beside the file, owner-only, written and
//! synced; renamed over the file, which is the commit; the directory synced,
//! which is the durability. A caller applies the new contents in memory only
//! once the rename is done, and then whatever the directory sync answers:
//! the file a restart reads is already the new one.

use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use crate::failpoint::WriteFailpoint as W;

/// A replacement that published the new file.
#[derive(Debug)]
pub(crate) enum Commit {
    Durable,
    /// Renamed but its directory not synced: a crash may bring the old file
    /// back. Any later sync of the same directory makes it durable.
    NotDurable(io::Error),
}

/// Replace `path` with `bytes`. `Err` only before the rename: nothing
/// changed, and no temporary left.
///
/// # Errors
///
/// Creating, writing, syncing or renaming the temporary.
pub(crate) fn replace(path: &Path, bytes: &[u8]) -> io::Result<Commit> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let key = path.display().to_string();
    let published = write_synced(&tmp, bytes, &key).and_then(|()| {
        crate::fp_at!(
            W::CredentialRename,
            &key,
            Err(io::Error::other("failpoint: credentials not renamed"))
        );
        std::fs::rename(&tmp, path)?;
        #[cfg(test)]
        trace::note("rename", &tmp);
        Ok(())
    });
    if let Err(e) = published {
        if std::fs::remove_file(&tmp).is_ok() {
            #[cfg(test)]
            trace::note("unlink", &tmp);
        }
        return Err(e);
    }
    #[cfg(test)]
    pause::after_rename(&key);
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    Ok(match sync_dir(dir, &key) {
        Ok(()) => Commit::Durable,
        Err(e) => Commit::NotDurable(e),
    })
}

/// A fresh temporary: one a crash left behind is removed first, so the
/// owner-only mode is the one this creation sets.
fn write_synced(tmp: &Path, bytes: &[u8], key: &str) -> io::Result<()> {
    match std::fs::remove_file(tmp) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(tmp)?;
    #[cfg(test)]
    trace::note("create", tmp);
    crate::fp_at!(
        W::CredentialWrite,
        key,
        Err(io::Error::other("failpoint: credentials not written"))
    );
    f.write_all(bytes)?;
    #[cfg(test)]
    trace::note("write", tmp);
    crate::fp_at!(
        W::CredentialFileSync,
        key,
        Err(io::Error::other("failpoint: credentials not synced"))
    );
    skeg_platform::sync_file(&f)?;
    #[cfg(test)]
    trace::note("sync", tmp);
    Ok(())
}

/// The operations a commit made on this thread, by kind and file name, in
/// order: what the crash model's bridge compares with the model's log.
#[cfg(test)]
pub(crate) mod trace {
    use std::cell::RefCell;
    use std::path::Path;

    thread_local! {
        static OPS: RefCell<Option<Vec<(String, String)>>> = const { RefCell::new(None) };
    }

    /// Record from now on, dropping what was recorded.
    pub(crate) fn start() {
        OPS.with(|o| *o.borrow_mut() = Some(Vec::new()));
    }

    /// What was recorded since [`start`], and stop recording.
    pub(crate) fn take() -> Vec<(String, String)> {
        OPS.with(|o| o.borrow_mut().take().unwrap_or_default())
    }

    pub(super) fn note(op: &str, path: &Path) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        OPS.with(|o| {
            if let Some(ops) = o.borrow_mut().as_mut() {
                ops.push((op.to_owned(), name));
            }
        });
    }
}

/// A test holds a replacement of one file between its rename and the return.
#[cfg(test)]
pub(crate) mod pause {
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, Sender, channel};

    type Held = (String, Sender<()>, Receiver<()>);
    static AT: Mutex<Vec<Held>> = Mutex::new(Vec::new());

    /// The next replacement of the file `key` stops after its rename: the
    /// first receiver hears it get there, the sender lets it go on.
    pub(crate) fn hold(key: &str) -> (Receiver<()>, Sender<()>) {
        let (reached_tx, reached_rx) = channel();
        let (release_tx, release_rx) = channel();
        AT.lock()
            .unwrap()
            .push((key.to_owned(), reached_tx, release_rx));
        (reached_rx, release_tx)
    }

    pub(super) fn after_rename(key: &str) {
        let held = {
            let mut at = AT.lock().unwrap();
            at.iter().position(|(k, ..)| k == key).map(|i| at.remove(i))
        };
        if let Some((_, reached, release)) = held {
            reached.send(()).unwrap();
            release.recv().unwrap();
        }
    }
}

fn sync_dir(dir: &Path, key: &str) -> io::Result<()> {
    crate::fp_at!(
        W::CredentialDirSync,
        key,
        Err(io::Error::other(
            "failpoint: credentials directory not synced"
        ))
    );
    skeg_platform::sync_dir(dir)?;
    #[cfg(test)]
    trace::note("syncdir", dir);
    Ok(())
}
