// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The file system operations of the base and router publication protocols
//! and of the WAL's replacement,
//! routed through one place so a test can record exactly what they did.
//!
//! In production each function is the `std` call it names, in the same
//! order, with the same errors - except [`remove_dir_all`], which walks the
//! tree itself so that the steps it takes are the steps a recording sees.
//! Under test, a recorder on the calling thread (see [`record`]) keeps every
//! operation that took effect, by inode rather than by path, together with
//! every error, for the crash model to replay.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

/// A file opened for writing by one of these protocols.
pub(super) struct FsFile {
    file: File,
    #[cfg(test)]
    rec: Option<recorder::Handle>,
}

/// `File::create`: a new empty file, or an existing one truncated.
pub(super) fn create(path: &Path) -> io::Result<FsFile> {
    #[cfg(test)]
    let existed = path.is_file();
    let file = File::create(path);
    #[cfg(test)]
    let rec = recorder::on_create(path, existed, &file);
    Ok(FsFile {
        file: file?,
        #[cfg(test)]
        rec,
    })
}

/// `OpenOptions::new().append(true).open`: an existing file, opened for
/// appends.
#[allow(dead_code)] // the engine uses it; a crate that includes this module alone does not
pub(super) fn open_append(path: &Path) -> io::Result<FsFile> {
    let file = std::fs::OpenOptions::new().append(true).open(path);
    #[cfg(test)]
    let rec = recorder::on_open_append(path, &file);
    Ok(FsFile {
        file: file?,
        #[cfg(test)]
        rec,
    })
}

/// `std::fs::write`, through [`create`] and [`FsFile::write_all`].
pub(super) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    create(path)?.write_all(bytes)
}

/// Sync an existing file's content without writing it.
pub(super) fn sync_file(path: &Path) -> io::Result<()> {
    let r = File::open(path).and_then(|f| f.sync_all());
    #[cfg(test)]
    let r = recorder::injected(recorder::Fault::Sync, r);
    #[cfg(test)]
    recorder::on_sync_path(path, false, &r);
    r
}

/// Sync a directory's entries.
pub(super) fn sync_dir(path: &Path) -> io::Result<()> {
    let r = File::open(path).and_then(|f| f.sync_all());
    #[cfg(test)]
    let r = recorder::injected(recorder::Fault::DirSync, r);
    #[cfg(test)]
    recorder::on_sync_path(path, true, &r);
    r
}

pub(super) fn rename(from: &Path, to: &Path) -> io::Result<()> {
    let r = std::fs::rename(from, to);
    #[cfg(test)]
    recorder::on_rename(from, to, &r);
    r
}

pub(super) fn remove_file(path: &Path) -> io::Result<()> {
    #[cfg(test)]
    if let Some(e) = recorder::refuse_remove() {
        recorder::on_remove(path, false, &Err(io::Error::other(e.to_string())));
        return Err(e);
    }
    let r = std::fs::remove_file(path);
    #[cfg(test)]
    recorder::on_remove(path, false, &r);
    r
}

fn remove_dir(path: &Path) -> io::Result<()> {
    #[cfg(test)]
    if let Some(e) = recorder::refuse_remove() {
        recorder::on_remove(path, true, &Err(io::Error::other(e.to_string())));
        return Err(e);
    }
    let r = std::fs::remove_dir(path);
    #[cfg(test)]
    recorder::on_remove(path, true, &r);
    r
}

/// `std::fs::create_dir`: exclusive, an existing `path` is an error.
#[allow(dead_code)] // the engine uses it; a crate that includes this module alone does not
pub(super) fn create_dir(path: &Path) -> io::Result<()> {
    let r = std::fs::create_dir(path);
    #[cfg(test)]
    recorder::on_mkdir(path, &r);
    r
}

/// Create `path` and any missing parent, one mkdir at a time.
pub(super) fn create_dir_all(path: &Path) -> io::Result<()> {
    if path.is_dir() {
        return Ok(());
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_dir_all(parent)?;
    }
    let r = match std::fs::create_dir(path) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => return Ok(()),
        r => r,
    };
    #[cfg(test)]
    recorder::on_mkdir(path, &r);
    r
}

/// Remove `path` and everything under it, one unlink or rmdir at a time,
/// children before their directory. Stops at the first error: what was
/// removed before it stays removed.
///
/// A symlink - at the root or inside - is removed as a link, never
/// followed. The walk goes by path, not by descriptor: it relies on the
/// directories it removes being private to the index that holds the
/// directory lock, with nothing else renaming or replacing them meanwhile.
pub(super) fn remove_dir_all(path: &Path) -> io::Result<()> {
    if std::fs::symlink_metadata(path)?.file_type().is_symlink() {
        return remove_file(path);
    }
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if entry.file_type()?.is_dir() {
            remove_dir_all(&p)?;
        } else {
            remove_file(&p)?;
        }
    }
    remove_dir(path)
}

impl FsFile {
    pub(super) fn sync_all(&self) -> io::Result<()> {
        let r = self.file.sync_all();
        #[cfg(test)]
        let r = recorder::injected(recorder::Fault::Sync, r);
        #[cfg(test)]
        recorder::on_sync_handle(self.rec, &r);
        r
    }

    #[allow(dead_code)] // the engine uses it; a crate that includes this module alone does not
    pub(super) fn metadata(&self) -> io::Result<std::fs::Metadata> {
        self.file.metadata()
    }

    /// The `std` handle, for I/O after this point that is not routed here.
    #[allow(dead_code)] // the engine uses it; a crate that includes this module alone does not
    pub(super) fn into_file(self) -> File {
        self.file
    }
}

impl Write for FsFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // An injected short write passes a prefix to the OS and reports
        // it the way a short write from the OS would: `Ok(n)` for the whole
        // buffer.
        #[cfg(test)]
        let pass = match recorder::inject_write(buf.len()) {
            Err(e) => {
                recorder::failed("write".into(), &e);
                return Err(e);
            }
            Ok(n) => n,
        };
        #[cfg(not(test))]
        let pass = buf.len();
        let r = self.file.write(&buf[..pass]);
        #[cfg(test)]
        recorder::on_write(&mut self.rec, buf, &r);
        r
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
#[allow(unused_imports)]
// the engine's tests use `Trace`; a crate that includes this module alone does not
pub(super) use recorder::{Event, Fault, Trace, fail_next, record};

#[cfg(test)]
mod recorder {
    use super::super::crash_model::{Initial, Ino, Op};
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;
    use std::io;
    use std::path::{Path, PathBuf};

    /// A file handle's identity in the recording.
    #[derive(Debug, Clone, Copy)]
    pub(in super::super) struct Handle {
        pub ino: Ino,
        pub pos: usize,
        /// The recording the handle was opened in: an inode number means
        /// nothing in another one.
        pub session: u64,
        /// Opened for appends: each write lands at the file's end at that
        /// moment, an offset the recording does not hold.
        pub append: bool,
    }

    /// What a protocol did, in order.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(in super::super) enum Event {
        /// An operation that took effect.
        Did(Op),
        /// An operation that returned an error and took no effect.
        Failed { what: String, kind: io::ErrorKind },
        /// An operation the crash model does not represent: the trace is
        /// refused rather than approximated.
        Unmodelled(String),
    }

    /// A recording: the durable starting state and what happened after it.
    #[derive(Debug)]
    pub(in super::super) struct Trace {
        pub initial: Initial,
        pub events: Vec<Event>,
    }

    impl Trace {
        /// The completed operations, for the crash model; refused if any
        /// operation was outside what the model represents.
        pub fn ops(&self) -> Result<Vec<Op>, String> {
            let mut out = Vec::new();
            for e in &self.events {
                match e {
                    Event::Did(op) => out.push(op.clone()),
                    Event::Failed { .. } => {}
                    Event::Unmodelled(what) => return Err(format!("not representable: {what}")),
                }
            }
            Ok(out)
        }
    }

    struct State {
        session: u64,
        root: PathBuf,
        /// Live namespace: path relative to the root -> inode.
        names: BTreeMap<PathBuf, Ino>,
        dirs: std::collections::BTreeSet<Ino>,
        next: Ino,
        events: Vec<Event>,
    }

    thread_local! {
        static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
        static FAULT: Cell<Option<Fault>> = const { Cell::new(None) };
    }

    /// Session numbers, unique across threads: a handle can be sent to
    /// another thread, and must not match a recording that happens to have
    /// the same per-thread count.
    static SESSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Start recording the operations under `root` on this thread. What is
    /// under `root` now is the starting state, taken as durable.
    pub(in super::super) fn record(root: &Path) -> Recording {
        assert!(
            STATE.with(|s| s.borrow().is_none()),
            "already recording on this thread"
        );
        let session = SESSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let mut st = State {
            session,
            root: root.to_path_buf(),
            names: BTreeMap::new(),
            dirs: [0].into_iter().collect(),
            next: 1,
            events: Vec::new(),
        };
        let mut initial = Initial {
            files: vec![],
            dirs: vec![],
        };
        // Only plain files and directories, each with one name: a symlink, a
        // special file or a hard link is something the model would get wrong,
        // so the trace is refused from the start.
        let mut stack = vec![root.to_path_buf()];
        let mut found = Vec::new();
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).expect("scan the recorded root") {
                let p = e.expect("scan").path();
                let m = std::fs::symlink_metadata(&p).expect("scan");
                let t = m.file_type();
                if t.is_dir() {
                    stack.push(p.clone());
                } else if !t.is_file() {
                    st.unmodelled(format!("not a plain file or directory: {}", p.display()));
                    continue;
                } else if std::os::unix::fs::MetadataExt::nlink(&m) > 1 {
                    st.unmodelled(format!("a file with more than one name: {}", p.display()));
                }
                found.push(p);
            }
        }
        found.sort();
        for p in found {
            let rel = p.strip_prefix(root).unwrap().to_path_buf();
            let ino = st.next;
            st.next += 1;
            let name = rel.to_string_lossy().into_owned();
            if std::fs::symlink_metadata(&p).expect("scan").is_dir() {
                st.dirs.insert(ino);
                initial.dirs.push((name, ino));
            } else {
                initial
                    .files
                    .push((name, ino, std::fs::read(&p).expect("read")));
            }
            st.names.insert(rel, ino);
        }
        STATE.with(|s| *s.borrow_mut() = Some(st));
        Recording {
            initial,
            _thread: std::marker::PhantomData,
        }
    }

    /// A recording in progress. Not `Send`: its state lives on the thread
    /// that started it, so `finish` and `drop` must run there.
    pub(in super::super) struct Recording {
        initial: Initial,
        _thread: std::marker::PhantomData<*const ()>,
    }

    impl Recording {
        pub fn finish(mut self) -> Trace {
            let st = STATE
                .with(|s| s.borrow_mut().take())
                .expect("a recording in progress");
            FAULT.with(|f| f.set(None));
            let initial = std::mem::replace(
                &mut self.initial,
                Initial {
                    files: vec![],
                    dirs: vec![],
                },
            );
            Trace {
                initial,
                events: st.events,
            }
        }
    }

    impl Drop for Recording {
        /// A recording abandoned early - an error, a panic - leaves nothing
        /// armed or recording behind for the next one on this thread.
        fn drop(&mut self) {
            STATE.with(|s| s.borrow_mut().take());
            FAULT.with(|f| f.set(None));
        }
    }

    /// Test injection: the next matching operation on this thread fails.
    /// `Write(n)` lets `n` more bytes through, then fails the write after.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(in super::super) enum Fault {
        Write(usize),
        Interrupted,
        Sync,
        DirSync,
        /// Let `n` removals (unlink or rmdir) through, then refuse the next
        /// one before it takes effect.
        Remove(usize),
    }

    pub(in super::super) fn fail_next(f: Fault) {
        FAULT.with(|c| c.set(Some(f)));
    }

    /// A sync that ran and then reported failure, when `kind` is armed:
    /// the work it did is not certified, which is what an OS error means.
    pub(super) fn injected(kind: Fault, r: io::Result<()>) -> io::Result<()> {
        FAULT.with(|c| {
            if c.get() == Some(kind) {
                c.set(None);
                return Err(io::Error::other("injected sync fault"));
            }
            r
        })
    }

    /// The injected error of a removal, if one is due now; counts down the
    /// removals let through before it.
    pub(super) fn refuse_remove() -> Option<io::Error> {
        FAULT.with(|c| match c.get() {
            Some(Fault::Remove(0)) => {
                c.set(None);
                Some(io::Error::other("injected remove fault"))
            }
            Some(Fault::Remove(n)) => {
                c.set(Some(Fault::Remove(n - 1)));
                None
            }
            _ => None,
        })
    }

    /// How many bytes a write may pass, or its injected error.
    pub(super) fn inject_write(len: usize) -> io::Result<usize> {
        FAULT.with(|c| match c.get() {
            Some(Fault::Interrupted) => {
                c.set(None);
                Err(io::Error::from(io::ErrorKind::Interrupted))
            }
            Some(Fault::Write(0)) => {
                c.set(None);
                Err(io::Error::other("injected write fault"))
            }
            Some(Fault::Write(n)) => {
                let pass = n.min(len);
                c.set(Some(Fault::Write(n - pass)));
                Ok(pass)
            }
            _ => Ok(len),
        })
    }

    fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
        STATE.with(|s| s.borrow_mut().as_mut().map(f))
    }

    impl State {
        fn rel(&self, path: &Path) -> Option<PathBuf> {
            path.strip_prefix(&self.root).ok().map(Path::to_path_buf)
        }

        /// (parent inode, name) of a path under the root.
        fn place(&self, path: &Path) -> Option<(Ino, String, PathBuf)> {
            let rel = self.rel(path)?;
            let name = rel.file_name()?.to_string_lossy().into_owned();
            let parent = rel.parent().map(Path::to_path_buf).unwrap_or_default();
            let dir = if parent.as_os_str().is_empty() {
                0
            } else {
                *self.names.get(&parent)?
            };
            Some((dir, name, rel))
        }

        fn ino_of(&self, path: &Path) -> Option<Ino> {
            let rel = self.rel(path)?;
            if rel.as_os_str().is_empty() {
                Some(0)
            } else {
                self.names.get(&rel).copied()
            }
        }

        fn unmodelled(&mut self, what: String) {
            self.events.push(Event::Unmodelled(what));
        }
    }

    pub(super) fn failed(what: String, e: &io::Error) {
        with(|st| {
            st.events.push(Event::Failed {
                what,
                kind: e.kind(),
            })
        });
    }

    fn fail_or<T>(what: impl FnOnce() -> String, r: &io::Result<T>) -> bool {
        if let Err(e) = r {
            failed(what(), e);
            return true;
        }
        false
    }

    pub(super) fn on_create(
        path: &Path,
        existed: bool,
        r: &io::Result<std::fs::File>,
    ) -> Option<Handle> {
        if fail_or(|| format!("create {}", path.display()), r) {
            return None;
        }
        with(|st| {
            let Some((dir, name, rel)) = st.place(path) else {
                st.unmodelled(format!("create outside the root: {}", path.display()));
                return None;
            };
            let ino = match st.names.get(&rel) {
                Some(&ino) if existed => {
                    st.events.push(Event::Did(Op::Truncate { ino, len: 0 }));
                    ino
                }
                _ => {
                    let ino = st.next;
                    st.next += 1;
                    st.names.insert(rel, ino);
                    st.events.push(Event::Did(Op::Create { dir, name, ino }));
                    ino
                }
            };
            Some(Handle {
                ino,
                pos: 0,
                session: st.session,
                append: false,
            })
        })
        .flatten()
    }

    /// An existing file opened for appends: its inode from the recorded
    /// namespace. A name the recording does not hold refuses the trace, and
    /// so does any write through the handle (see [`on_write`]).
    #[allow(dead_code)] // the engine uses it; a crate that includes this module alone does not
    pub(super) fn on_open_append(path: &Path, r: &io::Result<std::fs::File>) -> Option<Handle> {
        if fail_or(|| format!("open {}", path.display()), r) {
            return None;
        }
        with(|st| match st.ino_of(path) {
            Some(ino) if !st.dirs.contains(&ino) => Some(Handle {
                ino,
                pos: 0,
                session: st.session,
                append: true,
            }),
            _ => {
                st.unmodelled(format!(
                    "open of a file this recording cannot place: {}",
                    path.display()
                ));
                None
            }
        })
        .flatten()
    }

    /// This recording's handle, or `None` after refusing the trace: I/O
    /// through a handle opened elsewhere cannot be placed, and leaving it out
    /// would make the replay disagree with the disk.
    fn own(st: &mut State, h: Option<Handle>, what: &str) -> Option<Handle> {
        match h {
            Some(h) if h.session == st.session => Some(h),
            _ => {
                st.unmodelled(format!(
                    "{what} through a handle opened outside this recording"
                ));
                None
            }
        }
    }

    pub(super) fn on_write(h: &mut Option<Handle>, buf: &[u8], r: &io::Result<usize>) {
        if fail_or(|| "write".into(), r) {
            return;
        }
        let Ok(n) = r else { return };
        let n = *n;
        let placed = with(|st| {
            let mine = own(st, *h, "write")?;
            if mine.append {
                st.unmodelled("write through an append handle: its offset is not recorded".into());
                return None;
            }
            st.events.push(Event::Did(Op::Write {
                ino: mine.ino,
                off: mine.pos,
                data: buf[..n].to_vec(),
            }));
            Some(())
        })
        .flatten();
        if placed.is_some()
            && let Some(h) = h.as_mut()
        {
            h.pos += n;
        }
    }

    pub(super) fn on_sync_handle(h: Option<Handle>, r: &io::Result<()>) {
        if fail_or(|| "sync file".into(), r) {
            return;
        }
        with(|st| {
            if let Some(mine) = own(st, h, "sync") {
                st.events.push(Event::Did(Op::SyncFile { ino: mine.ino }));
            }
        });
    }

    pub(super) fn on_sync_path(path: &Path, dir: bool, r: &io::Result<()>) {
        if fail_or(|| format!("sync {}", path.display()), r) {
            return;
        }
        with(|st| match st.ino_of(path) {
            Some(ino) if dir => st.events.push(Event::Did(Op::SyncDir { ino })),
            Some(ino) => st.events.push(Event::Did(Op::SyncFile { ino })),
            None => st.unmodelled(format!("sync outside the root: {}", path.display())),
        });
    }

    pub(super) fn on_rename(from: &Path, to: &Path, r: &io::Result<()>) {
        if fail_or(
            || format!("rename {} -> {}", from.display(), to.display()),
            r,
        ) {
            return;
        }
        with(|st| {
            let (Some((d1, n1, r1)), Some((d2, n2, r2))) = (st.place(from), st.place(to)) else {
                st.unmodelled(format!("rename outside the root: {}", from.display()));
                return;
            };
            if d1 != d2 {
                st.unmodelled(format!(
                    "rename across directories: {} -> {}",
                    from.display(),
                    to.display()
                ));
                return;
            }
            // Move the name and everything under it; a replaced target and
            // what was under it are gone.
            let replaced: Vec<PathBuf> = st
                .names
                .keys()
                .filter(|k| k.starts_with(&r2))
                .cloned()
                .collect();
            for k in replaced {
                st.names.remove(&k);
            }
            let moved: Vec<(PathBuf, Ino)> = st
                .names
                .iter()
                .filter(|(k, _)| k.starts_with(&r1))
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            for (k, v) in moved {
                st.names.remove(&k);
                st.names.insert(r2.join(k.strip_prefix(&r1).unwrap()), v);
            }
            st.events.push(Event::Did(Op::Rename {
                dir: d1,
                from: n1,
                to: n2,
            }));
        });
    }

    pub(super) fn on_remove(path: &Path, dir: bool, r: &io::Result<()>) {
        if fail_or(|| format!("remove {}", path.display()), r) {
            return;
        }
        with(|st| {
            let Some((d, name, rel)) = st.place(path) else {
                st.unmodelled(format!("remove outside the root: {}", path.display()));
                return;
            };
            st.names.remove(&rel);
            st.events.push(Event::Did(if dir {
                Op::Rmdir { dir: d, name }
            } else {
                Op::Unlink { dir: d, name }
            }));
        });
    }

    pub(super) fn on_mkdir(path: &Path, r: &io::Result<()>) {
        if fail_or(|| format!("mkdir {}", path.display()), r) {
            return;
        }
        with(|st| {
            let Some((d, name, rel)) = st.place(path) else {
                st.unmodelled(format!("mkdir outside the root: {}", path.display()));
                return;
            };
            let ino = st.next;
            st.next += 1;
            st.dirs.insert(ino);
            st.names.insert(rel, ino);
            st.events.push(Event::Did(Op::Mkdir { dir: d, name, ino }));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::crash_model::{Op, Tree, live};
    use super::*;

    fn tree_on_disk(root: &Path) -> Tree {
        let mut t = Tree::default();
        fn walk(root: &Path, dir: &Path, t: &mut Tree) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().into_owned();
                if p.is_dir() {
                    t.dirs.insert(rel);
                    walk(root, &p, t);
                } else {
                    t.files.insert(rel, std::fs::read(&p).unwrap());
                }
            }
        }
        walk(root, root, &mut t);
        t
    }

    fn ops(events: &[Event]) -> Vec<Op> {
        events
            .iter()
            .filter_map(|e| {
                if let Event::Did(op) = e {
                    Some(op.clone())
                } else {
                    None
                }
            })
            .collect()
    }

    /// What the recording says is on disk is what is on disk: the model's
    /// view with every operation applied matches the directory.
    #[test]
    fn the_recording_replays_to_the_directory_it_left() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        write(&root.join("old"), b"kept").unwrap();
        let rec = record(root);
        create_dir_all(&root.join("d/e")).unwrap();
        write(&root.join("d/e/x"), b"x").unwrap();
        let mut f = create(&root.join("t")).unwrap();
        f.write_all(b"hello").unwrap();
        f.sync_all().unwrap();
        rename(&root.join("t"), &root.join("old")).unwrap();
        sync_dir(root).unwrap();
        remove_file(&root.join("d/e/x")).unwrap();
        // Two writes on one handle land one after the other.
        let mut g = create(&root.join("g")).unwrap();
        g.write_all(b"ab").unwrap();
        g.write_all(b"cd").unwrap();
        // A directory renamed with what is in it, then reached by its new name.
        create_dir_all(&root.join("s")).unwrap();
        write(&root.join("s/f"), b"in s").unwrap();
        rename(&root.join("s"), &root.join("g1")).unwrap();
        sync_file(&root.join("g1/f")).unwrap();
        write(&root.join("g1/h"), b"after").unwrap();
        let trace = rec.finish();
        assert!(trace.ops().is_ok(), "{:?}", trace.events);
        let replayed = live(&trace.initial, &trace.ops().unwrap());
        assert_eq!(replayed, tree_on_disk(root));
    }

    /// A write that fails after `k` bytes records the `k` bytes, and the
    /// failure.
    #[test]
    fn a_partial_write_records_only_what_was_written() {
        let tmp = tempfile::TempDir::new().unwrap();
        let rec = record(tmp.path());
        let mut f = create(&tmp.path().join("f")).unwrap();
        fail_next(Fault::Write(3));
        assert!(f.write_all(b"abcdef").is_err());
        let trace = rec.finish();
        let writes: Vec<_> = ops(&trace.events)
            .into_iter()
            .filter(|o| matches!(o, Op::Write { .. }))
            .collect();
        assert_eq!(
            writes,
            vec![Op::Write {
                ino: writes_ino(&writes),
                off: 0,
                data: b"abc".to_vec()
            }]
        );
        assert!(
            trace
                .events
                .iter()
                .any(|e| matches!(e, Event::Failed { .. })),
            "the failure left no trace"
        );
        assert_eq!(std::fs::read(tmp.path().join("f")).unwrap(), b"abc");
    }

    fn writes_ino(w: &[Op]) -> u32 {
        match w.first() {
            Some(Op::Write { ino, .. }) => *ino,
            _ => u32::MAX,
        }
    }

    /// An interrupted write is retried by `write_all` without doubling or
    /// inventing bytes.
    #[test]
    fn an_interrupted_write_is_recorded_once() {
        let tmp = tempfile::TempDir::new().unwrap();
        let rec = record(tmp.path());
        let mut f = create(&tmp.path().join("f")).unwrap();
        fail_next(Fault::Interrupted);
        f.write_all(b"abc").unwrap();
        let trace = rec.finish();
        let data: Vec<u8> = ops(&trace.events)
            .into_iter()
            .filter_map(|o| {
                if let Op::Write { data, .. } = o {
                    Some(data)
                } else {
                    None
                }
            })
            .flatten()
            .collect();
        assert_eq!(data, b"abc");
    }

    /// A failed sync certifies nothing; a rename that succeeded before a
    /// failed directory sync is recorded, the sync is not.
    #[test]
    fn a_failed_sync_is_not_recorded_as_a_sync() {
        let tmp = tempfile::TempDir::new().unwrap();
        let rec = record(tmp.path());
        let mut f = create(&tmp.path().join("t")).unwrap();
        f.write_all(b"x").unwrap();
        fail_next(Fault::Sync);
        assert!(f.sync_all().is_err());
        rename(&tmp.path().join("t"), &tmp.path().join("f")).unwrap();
        fail_next(Fault::DirSync);
        assert!(sync_dir(tmp.path()).is_err());
        let trace = rec.finish();
        let done = ops(&trace.events);
        assert!(
            !done
                .iter()
                .any(|o| matches!(o, Op::SyncFile { .. } | Op::SyncDir { .. })),
            "{done:?}"
        );
        assert!(done.iter().any(|o| matches!(o, Op::Rename { .. })));
        assert_eq!(
            trace
                .events
                .iter()
                .filter(|e| matches!(e, Event::Failed { .. }))
                .count(),
            2
        );
    }

    /// Identities are inodes: a handle keeps its file across a rename; a
    /// new file under the old name is a new inode; recreating an existing
    /// file truncates the same inode.
    #[test]
    fn handles_follow_inodes_not_names() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let rec = record(root);
        let mut a = create(&root.join("a")).unwrap();
        rename(&root.join("a"), &root.join("b")).unwrap();
        let mut a2 = create(&root.join("a")).unwrap();
        a.write_all(b"1").unwrap();
        a2.write_all(b"2").unwrap();
        let _b = create(&root.join("b")).unwrap();
        let trace = rec.finish();
        let done = ops(&trace.events);
        let (ino_a, ino_a2) = match (&done[0], &done[2]) {
            (Op::Create { ino: x, .. }, Op::Create { ino: y, .. }) => (*x, *y),
            other => panic!("{other:?}"),
        };
        assert_ne!(
            ino_a, ino_a2,
            "a new file under a reused name got the old identity"
        );
        assert_eq!(
            done[3],
            Op::Write {
                ino: ino_a,
                off: 0,
                data: b"1".to_vec()
            }
        );
        assert_eq!(
            done[4],
            Op::Write {
                ino: ino_a2,
                off: 0,
                data: b"2".to_vec()
            }
        );
        assert_eq!(
            done[5],
            Op::Truncate { ino: ino_a, len: 0 },
            "recreating b must truncate the inode b names"
        );
    }

    /// What the model cannot represent is refused, never approximated.
    #[test]
    fn a_rename_across_directories_refuses_the_trace() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        std::fs::create_dir(root.join("d")).unwrap();
        std::fs::write(root.join("f"), b"x").unwrap();
        let rec = record(root);
        rename(&root.join("f"), &root.join("d/f")).unwrap();
        let trace = rec.finish();
        assert!(trace.ops().is_err(), "{:?}", trace.events);
    }

    /// The recursive removal records each unlink and rmdir it performed, in
    /// the order it performed them, children before their directory.
    #[test]
    fn a_recursive_removal_records_its_own_steps() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("d/e")).unwrap();
        std::fs::write(root.join("d/x"), b"x").unwrap();
        std::fs::write(root.join("d/e/y"), b"y").unwrap();
        let rec = record(root);
        remove_dir_all(&root.join("d")).unwrap();
        let trace = rec.finish();
        let done = ops(&trace.events);
        assert_eq!(done.len(), 4, "{done:?}");
        assert!(
            matches!(done.last(), Some(Op::Rmdir { name, .. }) if name == "d"),
            "{done:?}"
        );
        assert!(!root.join("d").exists());
        let replayed = live(&trace.initial, &trace.ops().unwrap());
        assert_eq!(replayed, tree_on_disk(root));
    }

    /// A symlink inside the tree is removed as a link: what it points to
    /// is not touched.
    #[cfg(unix)]
    #[test]
    fn a_recursive_removal_unlinks_a_child_symlink_without_following_it() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        std::fs::create_dir(root.join("outside")).unwrap();
        std::fs::write(root.join("outside/keep"), b"keep").unwrap();
        std::fs::create_dir(root.join("d")).unwrap();
        std::os::unix::fs::symlink(root.join("outside"), root.join("d/link")).unwrap();
        remove_dir_all(&root.join("d")).unwrap();
        assert!(!root.join("d").exists());
        assert_eq!(std::fs::read(root.join("outside/keep")).unwrap(), b"keep");
    }

    /// A handle opened in one recording is not this recording's: its I/O
    /// refuses the trace instead of landing on a reused inode number.
    #[test]
    fn a_handle_from_an_earlier_recording_refuses_the_trace() {
        let tmp = tempfile::TempDir::new().unwrap();
        let first = record(tmp.path());
        let mut f = create(&tmp.path().join("f")).unwrap();
        drop(first.finish());
        let second = record(tmp.path());
        f.write_all(b"late").unwrap();
        let trace = second.finish();
        assert!(trace.ops().is_err(), "{:?}", trace.events);
    }

    /// The starting state holds only what the model represents: a symlink
    /// in it refuses the trace.
    #[cfg(unix)]
    #[test]
    fn a_symlink_in_the_starting_state_refuses_the_trace() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::write(tmp.path().join("f"), b"x").unwrap();
        std::os::unix::fs::symlink(tmp.path().join("f"), tmp.path().join("l")).unwrap();
        let trace = record(tmp.path()).finish();
        assert!(trace.ops().is_err(), "{:?}", trace.events);
    }

    /// One recording per thread at a time.
    #[test]
    #[should_panic(expected = "already recording")]
    fn a_nested_recording_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let _outer = record(tmp.path());
        let _inner = record(tmp.path());
    }

    /// Without a recorder the functions are the plain calls.
    #[test]
    fn without_a_recorder_nothing_is_recorded_and_everything_happens() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        create_dir_all(&root.join("d")).unwrap();
        write(&root.join("d/f"), b"x").unwrap();
        sync_file(&root.join("d/f")).unwrap();
        sync_dir(&root.join("d")).unwrap();
        rename(&root.join("d/f"), &root.join("d/g")).unwrap();
        assert_eq!(std::fs::read(root.join("d/g")).unwrap(), b"x");
        remove_dir_all(&root.join("d")).unwrap();
        assert!(!root.join("d").exists());
    }

    /// Bytes written through append handles land at the file's end at each
    /// write, which the recording does not know: a trace with such a write
    /// is refused, never accepted with bytes other than the disk's.
    #[test]
    fn a_write_through_an_append_handle_is_never_accepted_with_other_bytes() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        write(&root.join("f"), b"A").unwrap();
        let rec = record(root);
        let mut first = open_append(&root.join("f")).unwrap();
        let mut second = open_append(&root.join("f")).unwrap();
        first.write_all(b"B").unwrap();
        second.write_all(b"C").unwrap();
        let trace = rec.finish();
        assert_eq!(std::fs::read(root.join("f")).unwrap(), b"ABC");
        if let Ok(ops) = trace.ops() {
            let replayed = live(&trace.initial, &ops);
            assert_eq!(
                replayed,
                tree_on_disk(root),
                "an accepted trace replays to other bytes than the disk's"
            );
        }
    }
}
