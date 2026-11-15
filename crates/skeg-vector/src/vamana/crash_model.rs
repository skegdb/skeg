// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A crash model of the file system, for checking what a recorded sequence
//! of operations can leave behind when the machine stops at any point.
//!
//! Conservative within these assumptions, not a model of one file system:
//!
//! - File content: the durable version is the one fixed by the last sync.
//!   Writes after it are pending; each survives absent, whole, or torn at
//!   block granularity ([`BLOCK`]): a prefix of whole blocks persists (every
//!   such prefix is enumerated; other tearing patterns are not modelled), and
//!   the rest of its extent reads as zeros beyond the durable length (the
//!   length persisted without the data), else as the previous content.
//! - Rename: within one directory it persists whole or not at all; the
//!   target names the old inode or the new one, never neither. This is
//!   assumed, not shown: `rename` is atomic to other processes by POSIX,
//!   its atomicity after a crash is a premise of whatever this model checks.
//! - Directory entries: the pending creates, renames and removals of one
//!   directory survive in any subset closed under dependencies on the same
//!   name - an operation on a name needs the earlier one on that name.
//! - Recursive removals are recorded as the unlinks and rmdirs they
//!   perform, each an entry operation like any other.
//! - An inode no longer reachable after the crash does not exist.
//!
//! Syncing a directory fixes its entries only - not the content of the
//! files they name, nor the entries of its child directories.
//!
//! Exploration is bounded by a work budget per crash point; a budget that
//! stops it reports the run as incomplete, never as passed.

use std::collections::BTreeMap;

/// Granularity of a torn write.
pub(super) const BLOCK: usize = 4096;

pub(super) type Ino = u32;

/// One completed file system operation, on inodes rather than paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Op {
    /// A new empty file linked as `name` in `dir`.
    Create {
        dir: Ino,
        name: String,
        ino: Ino,
    },
    /// A new empty directory linked as `name` in `dir`.
    Mkdir {
        dir: Ino,
        name: String,
        ino: Ino,
    },
    Write {
        ino: Ino,
        off: usize,
        data: Vec<u8>,
    },
    /// Truncation of an existing file to `len` (an `O_TRUNC` open).
    Truncate {
        ino: Ino,
        len: usize,
    },
    /// Rename within one directory.
    Rename {
        dir: Ino,
        from: String,
        to: String,
    },
    Unlink {
        dir: Ino,
        name: String,
    },
    Rmdir {
        dir: Ino,
        name: String,
    },
    SyncFile {
        ino: Ino,
    },
    SyncDir {
        ino: Ino,
    },
}

/// A materialised file system: what a crash left, from the root.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub(super) struct Tree {
    pub files: BTreeMap<String, Vec<u8>>,
    pub dirs: std::collections::BTreeSet<String>,
}

/// What an exploration covered.
#[derive(Debug, Default)]
pub(super) struct Report {
    /// Crash points examined: after each prefix of the trace, 0..=len.
    pub points: usize,
    /// Distinct crash states handed to the oracle.
    pub states: usize,
    /// The same, per crash point: what each point had to choose between.
    pub states_by_point: Vec<usize>,
    /// Enumeration nodes visited, over all points: every include/exclude
    /// decision on a pending entry, every fate chosen for a pending change,
    /// every state built.
    pub work: usize,
    /// False when the work budget stopped some crash point before it was
    /// exhausted. What was left is unknown, not zero.
    pub complete: bool,
    /// (crash point, violation) - the first few.
    pub violations: Vec<(usize, String)>,
}

/// A durable starting file system: `files` and `dirs` by path under the root
/// (inode 0), all of it synced.
#[derive(Debug, Clone)]
pub(super) struct Initial {
    pub files: Vec<(String, Ino, Vec<u8>)>,
    pub dirs: Vec<(String, Ino)>,
}

/// Every state a crash after each prefix of `trace` can leave under the
/// assumptions above,
/// checked with `check(point, tree)`. `budget` bounds the enumeration work
/// per crash point; reaching it makes the report incomplete.
pub(super) fn explore(
    initial: &Initial,
    trace: &[Op],
    budget: usize,
    check: &mut dyn FnMut(usize, &Tree) -> Result<(), String>,
) -> Report {
    let mut fs = Fs::durable(initial);
    let mut report = Report {
        complete: true,
        ..Report::default()
    };
    for point in 0..=trace.len() {
        if point > 0 {
            fs.apply(&trace[point - 1]);
        }
        report.points += 1;
        report.states_by_point.push(0);
        let mut seen = std::collections::HashSet::new();
        let mut e = Enumeration::new(&fs, budget);
        e.dirs(0, 0, &mut |tree| {
            if seen.insert(tree.clone()) {
                report.states += 1;
                *report.states_by_point.last_mut().expect("this point") += 1;
                if let Err(v) = check(point, &tree)
                    && report.violations.len() < 20
                {
                    report.violations.push((point, v));
                }
            }
        });
        report.work += e.work;
        if e.stopped {
            report.complete = false;
        }
    }
    report
}

/// The file system as a running process sees it after `trace`: every
/// operation in effect, durable or not. What a recording must agree with.
#[allow(dead_code)] // the recorder's tests use it; a crate that includes the model alone does not
pub(super) fn live(initial: &Initial, trace: &[Op]) -> Tree {
    let mut fs = Fs::durable(initial);
    for op in trace {
        fs.apply(op);
    }
    let files: Vec<Ino> = fs.files.keys().copied().collect();
    let dirs: Vec<Ino> = fs.dirs.keys().copied().collect();
    for ino in files {
        fs.apply(&Op::SyncFile { ino });
    }
    for ino in dirs {
        fs.apply(&Op::SyncDir { ino });
    }
    let mut out = None;
    Enumeration::new(&fs, usize::MAX).dirs(0, 0, &mut |t| out = Some(t));
    out.expect("a file system with nothing pending has exactly one state")
}

/// A pending change to a file's content.
#[derive(Debug, Clone)]
enum Pend {
    Write { off: usize, data: Vec<u8> },
    Truncate(usize),
}

/// A pending change to a directory's entries.
#[derive(Debug, Clone)]
enum Entry {
    Link { name: String, ino: Ino },
    Unlink { name: String },
    Rename { from: String, to: String },
}

impl Entry {
    fn names(&self) -> Vec<&str> {
        match self {
            Self::Link { name, .. } | Self::Unlink { name } => vec![name],
            Self::Rename { from, to } => vec![from, to],
        }
    }

    fn apply(&self, map: &mut BTreeMap<String, Ino>) {
        match self {
            Self::Link { name, ino } => {
                map.insert(name.clone(), *ino);
            }
            Self::Unlink { name } => {
                map.remove(name);
            }
            Self::Rename { from, to } => {
                if let Some(ino) = map.remove(from) {
                    map.insert(to.clone(), ino);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct FileSt {
    durable: Vec<u8>,
    pending: Vec<Pend>,
}

#[derive(Debug, Clone, Default)]
struct DirSt {
    durable: BTreeMap<String, Ino>,
    pending: Vec<Entry>,
}

#[derive(Debug, Clone, Default)]
struct Fs {
    files: BTreeMap<Ino, FileSt>,
    dirs: BTreeMap<Ino, DirSt>,
}

/// How a pending write survives a crash.
#[derive(Debug, Clone, Copy)]
enum Fate {
    Absent,
    /// This many bytes of the write's data, from its start; the rest of its
    /// extent is length without data.
    Bytes(usize),
}

fn apply_pend(buf: &mut Vec<u8>, p: &Pend, fate: Fate) {
    match (p, fate) {
        (_, Fate::Absent) => {}
        (Pend::Truncate(len), Fate::Bytes(_)) => buf.truncate(*len),
        (Pend::Write { off, data }, Fate::Bytes(k)) => {
            if buf.len() < off + data.len() {
                buf.resize(off + data.len(), 0);
            }
            buf[*off..off + k].copy_from_slice(&data[..k]);
        }
    }
}

/// Every fate the model admits for a pending change: absent, whole, or torn after
/// any number of whole blocks.
fn fates(p: &Pend) -> Vec<Fate> {
    match p {
        Pend::Truncate(_) => vec![Fate::Absent, Fate::Bytes(0)],
        Pend::Write { data, .. } => {
            let mut v = vec![Fate::Absent, Fate::Bytes(data.len())];
            v.extend(
                (0..data.len().div_ceil(BLOCK))
                    .map(|k| k * BLOCK)
                    .filter(|&b| b < data.len())
                    .map(Fate::Bytes),
            );
            v
        }
    }
}

/// For each pending entry of `d`, the latest earlier pending entry on each
/// of its names: what it depends on.
fn entry_deps(d: &DirSt) -> Vec<Vec<usize>> {
    (0..d.pending.len())
        .map(|i| {
            d.pending[i]
                .names()
                .into_iter()
                .filter_map(|n| (0..i).rev().find(|&j| d.pending[j].names().contains(&n)))
                .collect()
        })
        .collect()
}

/// A lazy, budgeted walk over the crash states of one file system: first
/// which pending entries of each directory survive, then the fate of each
/// pending change of each file still reachable. Nothing is materialised
/// ahead of the walk, so the budget bounds the work itself.
struct Enumeration<'a> {
    fs: &'a Fs,
    dirs: Vec<Ino>,
    deps: Vec<Vec<Vec<usize>>>,
    chosen: Vec<Vec<bool>>,
    budget: usize,
    work: usize,
    stopped: bool,
}

impl<'a> Enumeration<'a> {
    fn new(fs: &'a Fs, budget: usize) -> Self {
        let dirs: Vec<Ino> = fs.dirs.keys().copied().collect();
        let deps = dirs.iter().map(|i| entry_deps(&fs.dirs[i])).collect();
        let chosen = dirs
            .iter()
            .map(|i| vec![false; fs.dirs[i].pending.len()])
            .collect();
        Enumeration {
            fs,
            dirs,
            deps,
            chosen,
            budget,
            work: 0,
            stopped: false,
        }
    }

    /// Count one node; refuse it once the budget is spent.
    fn tick(&mut self) -> bool {
        if self.work >= self.budget {
            self.stopped = true;
            return false;
        }
        self.work += 1;
        true
    }

    fn dirs(&mut self, di: usize, oi: usize, f: &mut dyn FnMut(Tree)) {
        if self.stopped {
            return;
        }
        if di == self.dirs.len() {
            self.files(f);
            return;
        }
        if oi == self.chosen[di].len() {
            self.dirs(di + 1, 0, f);
            return;
        }
        if !self.tick() {
            return;
        }
        self.chosen[di][oi] = false;
        self.dirs(di, oi + 1, f);
        if self.deps[di][oi].iter().all(|&j| self.chosen[di][j]) {
            self.chosen[di][oi] = true;
            self.dirs(di, oi + 1, f);
            self.chosen[di][oi] = false;
        }
    }

    fn files(&mut self, f: &mut dyn FnMut(Tree)) {
        let fs = self.fs;
        let mut entries = BTreeMap::new();
        for (k, ino) in self.dirs.iter().enumerate() {
            let d = &fs.dirs[ino];
            let mut map = d.durable.clone();
            for (e, &on) in d.pending.iter().zip(&self.chosen[k]) {
                if on {
                    e.apply(&mut map);
                }
            }
            entries.insert(*ino, map);
        }
        // What is reachable from the root; nothing else exists.
        let mut reach = Vec::new();
        let mut dirs = std::collections::BTreeSet::new();
        let mut stack = vec![(0 as Ino, String::new())];
        while let Some((d, prefix)) = stack.pop() {
            for (name, ino) in &entries[&d] {
                let path = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{name}")
                };
                if fs.dirs.contains_key(ino) {
                    dirs.insert(path.clone());
                    stack.push((*ino, path));
                } else {
                    reach.push((path, *ino));
                }
            }
        }
        let items: Vec<(usize, usize)> = reach
            .iter()
            .enumerate()
            .flat_map(|(r, (_, ino))| (0..fs.files[ino].pending.len()).map(move |p| (r, p)))
            .collect();
        let mut picks = Vec::with_capacity(items.len());
        self.fates(0, &items, &reach, &dirs, &mut picks, f);
    }

    fn fates(
        &mut self,
        k: usize,
        items: &[(usize, usize)],
        reach: &[(String, Ino)],
        dirs: &std::collections::BTreeSet<String>,
        picks: &mut Vec<Fate>,
        f: &mut dyn FnMut(Tree),
    ) {
        if self.stopped || !self.tick() {
            return;
        }
        if k == items.len() {
            let mut tree = Tree {
                files: BTreeMap::new(),
                dirs: dirs.clone(),
            };
            let mut next = 0;
            for (r, (path, ino)) in reach.iter().enumerate() {
                let st = &self.fs.files[ino];
                let mut buf = st.durable.clone();
                for p in &st.pending {
                    debug_assert_eq!(items[next].0, r);
                    apply_pend(&mut buf, p, picks[next]);
                    next += 1;
                }
                tree.files.insert(path.clone(), buf);
            }
            f(tree);
            return;
        }
        let (r, p) = items[k];
        for fate in fates(&self.fs.files[&reach[r].1].pending[p]) {
            picks.push(fate);
            self.fates(k + 1, items, reach, dirs, picks, f);
            picks.pop();
            if self.stopped {
                return;
            }
        }
    }
}

impl Fs {
    fn durable(init: &Initial) -> Self {
        let mut fs = Self::default();
        fs.dirs.insert(0, DirSt::default());
        let link = |fs: &mut Self, path: &str, ino: Ino| {
            let (parent, name) = match path.rsplit_once('/') {
                Some((p, n)) => (fs.resolve(p), n),
                None => (0, path),
            };
            fs.dirs
                .get_mut(&parent)
                .expect("parent dir")
                .durable
                .insert(name.to_string(), ino);
        };
        for (path, ino) in &init.dirs {
            fs.dirs.insert(*ino, DirSt::default());
            link(&mut fs, path, *ino);
        }
        for (path, ino, content) in &init.files {
            fs.files.insert(
                *ino,
                FileSt {
                    durable: content.clone(),
                    pending: vec![],
                },
            );
            link(&mut fs, path, *ino);
        }
        fs
    }

    fn resolve(&self, path: &str) -> Ino {
        path.split('/').fold(0, |dir, n| self.dirs[&dir].durable[n])
    }

    fn apply(&mut self, op: &Op) {
        match op {
            Op::Create { dir, name, ino } => {
                self.files.insert(*ino, FileSt::default());
                self.pend_entry(
                    *dir,
                    Entry::Link {
                        name: name.clone(),
                        ino: *ino,
                    },
                );
            }
            Op::Mkdir { dir, name, ino } => {
                self.dirs.insert(*ino, DirSt::default());
                self.pend_entry(
                    *dir,
                    Entry::Link {
                        name: name.clone(),
                        ino: *ino,
                    },
                );
            }
            Op::Write { ino, off, data } => self.file(*ino).pending.push(Pend::Write {
                off: *off,
                data: data.clone(),
            }),
            Op::Truncate { ino, len } => self.file(*ino).pending.push(Pend::Truncate(*len)),
            Op::Rename { dir, from, to } => self.pend_entry(
                *dir,
                Entry::Rename {
                    from: from.clone(),
                    to: to.clone(),
                },
            ),
            Op::Unlink { dir, name } | Op::Rmdir { dir, name } => {
                self.pend_entry(*dir, Entry::Unlink { name: name.clone() });
            }
            Op::SyncFile { ino } => {
                let f = self.file(*ino);
                for p in std::mem::take(&mut f.pending) {
                    let fate = match &p {
                        Pend::Write { data, .. } => Fate::Bytes(data.len()),
                        Pend::Truncate(_) => Fate::Bytes(0),
                    };
                    apply_pend(&mut f.durable, &p, fate);
                }
            }
            Op::SyncDir { ino } => {
                let d = self
                    .dirs
                    .get_mut(ino)
                    .expect("sync of an unknown directory");
                for e in std::mem::take(&mut d.pending) {
                    e.apply(&mut d.durable);
                }
            }
        }
    }

    fn file(&mut self, ino: Ino) -> &mut FileSt {
        self.files
            .get_mut(&ino)
            .expect("an operation on an unknown file")
    }

    fn pend_entry(&mut self, dir: Ino, e: Entry) {
        self.dirs
            .get_mut(&dir)
            .expect("an entry in an unknown directory")
            .pending
            .push(e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: Ino = 0;

    fn initial_with(name: &str, content: &[u8]) -> Initial {
        Initial {
            files: vec![(name.into(), 1, content.to_vec())],
            dirs: vec![],
        }
    }

    /// write tmp, sync it, rename over the target, sync the directory.
    fn atomic_replace(sync_file: bool, sync_dir: bool) -> Vec<Op> {
        let mut t = vec![
            Op::Create {
                dir: ROOT,
                name: "f.tmp".into(),
                ino: 2,
            },
            Op::Write {
                ino: 2,
                off: 0,
                data: b"new".to_vec(),
            },
        ];
        if sync_file {
            t.push(Op::SyncFile { ino: 2 });
        }
        t.push(Op::Rename {
            dir: ROOT,
            from: "f.tmp".into(),
            to: "f".into(),
        });
        if sync_dir {
            t.push(Op::SyncDir { ino: ROOT });
        }
        t
    }

    /// `f` is always old or new; once the whole protocol ran, it is new.
    fn replace_oracle(len: usize) -> impl FnMut(usize, &Tree) -> Result<(), String> {
        move |point, tree| {
            let f = tree.files.get("f").map(Vec::as_slice);
            match f {
                Some(b"old" | b"new") => {}
                other => return Err(format!("f is {other:?}")),
            }
            if point == len && f != Some(b"new") {
                return Err("the completed protocol left the old content".into());
            }
            Ok(())
        }
    }

    #[test]
    fn a_correct_atomic_replace_has_no_counterexample() {
        let trace = atomic_replace(true, true);
        let r = explore(
            &initial_with("f", b"old"),
            &trace,
            10_000,
            &mut replace_oracle(trace.len()),
        );
        assert!(r.complete, "{r:?}");
        assert_eq!(r.points, trace.len() + 1);
        assert!(r.violations.is_empty(), "{:?}", r.violations);
    }

    #[test]
    fn a_rename_without_the_file_sync_can_publish_an_empty_file() {
        let trace = atomic_replace(false, true);
        let r = explore(
            &initial_with("f", b"old"),
            &trace,
            10_000,
            &mut replace_oracle(trace.len()),
        );
        assert!(r.complete);
        assert!(
            r.violations.iter().any(|(_, v)| v.contains("f is")),
            "the model did not find the unsynced content: {r:?}"
        );
    }

    #[test]
    fn a_rename_without_the_directory_sync_is_not_certified() {
        let trace = atomic_replace(true, false);
        let r = explore(
            &initial_with("f", b"old"),
            &trace,
            10_000,
            &mut replace_oracle(trace.len()),
        );
        assert!(r.complete);
        assert!(
            r.violations.iter().any(|(_, v)| v.contains("old content")),
            "{r:?}"
        );
        // But never a torn f: the content was synced before the rename.
        assert!(
            r.violations.iter().all(|(_, v)| !v.contains("f is")),
            "{r:?}"
        );
    }

    /// A write through a handle lands in the inode, whatever it is called
    /// now: rename, then write, then sync.
    #[test]
    fn a_handle_follows_its_inode_across_a_rename() {
        let trace = vec![
            Op::Create {
                dir: ROOT,
                name: "a".into(),
                ino: 2,
            },
            Op::SyncDir { ino: ROOT },
            Op::Rename {
                dir: ROOT,
                from: "a".into(),
                to: "b".into(),
            },
            Op::SyncDir { ino: ROOT },
            Op::Write {
                ino: 2,
                off: 0,
                data: b"x".to_vec(),
            },
            Op::SyncFile { ino: 2 },
        ];
        let init = Initial {
            files: vec![],
            dirs: vec![],
        };
        let r = explore(&init, &trace, 10_000, &mut |point, tree| {
            if point == 6 && tree.files.get("b").map(Vec::as_slice) != Some(b"x") {
                return Err(format!("b = {:?}", tree.files.get("b")));
            }
            Ok(())
        });
        assert!(r.complete && r.violations.is_empty(), "{r:?}");
    }

    /// Syncing a parent fixes the entry of a child directory, not the
    /// child's own entries.
    #[test]
    fn a_parent_sync_does_not_sync_a_child_directory() {
        let trace = vec![
            Op::Mkdir {
                dir: ROOT,
                name: "d".into(),
                ino: 2,
            },
            Op::Create {
                dir: 2,
                name: "x".into(),
                ino: 3,
            },
            Op::SyncFile { ino: 3 },
            Op::SyncDir { ino: ROOT },
        ];
        let init = Initial {
            files: vec![],
            dirs: vec![],
        };
        let mut saw_empty_d = false;
        let r = explore(&init, &trace, 10_000, &mut |point, tree| {
            if point == 4 && tree.dirs.contains("d") && !tree.files.contains_key("d/x") {
                saw_empty_d = true;
            }
            Ok(())
        });
        assert!(r.complete, "{r:?}");
        assert!(
            saw_empty_d,
            "the child's entry was taken as synced by its parent"
        );
    }

    /// Without a sync, a write can land torn at block granularity: the
    /// length persisted, the tail block not.
    #[test]
    fn an_unsynced_write_can_land_torn_at_block_granularity() {
        let data = vec![7u8; BLOCK + 10];
        let trace = vec![
            Op::Create {
                dir: ROOT,
                name: "f".into(),
                ino: 2,
            },
            Op::SyncDir { ino: ROOT },
            Op::Write {
                ino: 2,
                off: 0,
                data: data.clone(),
            },
        ];
        let init = Initial {
            files: vec![],
            dirs: vec![],
        };
        let mut seen = std::collections::BTreeSet::new();
        let r = explore(&init, &trace, 10_000, &mut |point, tree| {
            if point == 3 {
                let f = tree.files.get("f").unwrap();
                seen.insert((f.len(), f.iter().filter(|b| **b == 7).count()));
            }
            Ok(())
        });
        assert!(r.complete);
        assert!(seen.contains(&(0, 0)), "absent: {seen:?}");
        assert!(seen.contains(&(BLOCK + 10, BLOCK + 10)), "whole: {seen:?}");
        assert!(
            seen.contains(&(BLOCK + 10, BLOCK)),
            "torn after one block: {seen:?}"
        );
        assert!(
            seen.contains(&(BLOCK + 10, 0)),
            "length without data: {seen:?}"
        );
    }

    /// A rename cannot survive without the create of the name it moves.
    #[test]
    fn a_rename_never_survives_without_the_create_it_moves() {
        let trace = vec![
            Op::Create {
                dir: ROOT,
                name: "t".into(),
                ino: 2,
            },
            Op::Write {
                ino: 2,
                off: 0,
                data: b"n".to_vec(),
            },
            Op::SyncFile { ino: 2 },
            Op::Rename {
                dir: ROOT,
                from: "t".into(),
                to: "f".into(),
            },
        ];
        let r = explore(
            &initial_with("f", b"old"),
            &trace,
            10_000,
            &mut |_, tree| {
                if tree.files.get("f").map(Vec::as_slice) == Some(b"") {
                    return Err("f names an inode whose create did not survive".into());
                }
                Ok(())
            },
        );
        assert!(r.complete && r.violations.is_empty(), "{r:?}");
    }

    /// A write after a sync leaves the synced version as one possible
    /// outcome - it is pending on top of it, not in place of it.
    #[test]
    fn a_later_write_does_not_erase_the_durable_version() {
        let trace = vec![Op::Write {
            ino: 1,
            off: 0,
            data: b"new".to_vec(),
        }];
        let mut seen = std::collections::BTreeSet::new();
        let r = explore(
            &initial_with("f", b"old"),
            &trace,
            10_000,
            &mut |point, tree| {
                if point == 1 {
                    seen.insert(tree.files["f"].clone());
                }
                Ok(())
            },
        );
        assert!(r.complete);
        assert!(
            seen.contains(b"old".as_slice()) && seen.contains(b"new".as_slice()),
            "{seen:?}"
        );
    }

    /// An `O_TRUNC` open of an existing file and the write after it survive
    /// independently: the old content, nothing, or the new content.
    #[test]
    fn a_truncating_rewrite_can_leave_old_empty_or_new() {
        let trace = vec![
            Op::Truncate { ino: 1, len: 0 },
            Op::Write {
                ino: 1,
                off: 0,
                data: b"n".to_vec(),
            },
        ];
        let mut seen = std::collections::BTreeSet::new();
        let r = explore(
            &initial_with("f", b"old"),
            &trace,
            10_000,
            &mut |point, tree| {
                if point == 2 {
                    seen.insert(tree.files["f"].clone());
                }
                Ok(())
            },
        );
        assert!(r.complete);
        for want in [&b"old"[..], b"", b"n", b"nld"] {
            assert!(seen.contains(want), "missing {want:?} in {seen:?}");
        }
    }

    /// A create on a name cannot survive without the earlier rename that
    /// moved the previous inode away from it - which would lose that inode.
    #[test]
    fn a_create_never_survives_without_the_rename_that_freed_its_name() {
        let trace = vec![
            Op::Rename {
                dir: ROOT,
                from: "a".into(),
                to: "b".into(),
            },
            Op::Create {
                dir: ROOT,
                name: "a".into(),
                ino: 2,
            },
        ];
        let r = explore(
            &initial_with("a", b"kept"),
            &trace,
            10_000,
            &mut |_, tree| {
                if !tree.files.values().any(|c| c == b"kept") {
                    return Err(format!("the renamed inode is gone: {tree:?}"));
                }
                Ok(())
            },
        );
        assert!(r.complete && r.violations.is_empty(), "{r:?}");
    }

    /// A synced truncation is durable: the content it removed cannot come
    /// back after a crash.
    #[test]
    fn a_synced_truncation_does_not_resurrect_the_old_content() {
        let trace = vec![
            Op::Write {
                ino: 1,
                off: 0,
                data: b"stale".to_vec(),
            },
            Op::SyncFile { ino: 1 },
            Op::Truncate { ino: 1, len: 0 },
            Op::SyncFile { ino: 1 },
        ];
        let r = explore(
            &initial_with("f", b""),
            &trace,
            10_000,
            &mut |point, tree| {
                if point == 4 && !tree.files["f"].is_empty() {
                    return Err(format!("resurrected {:?}", tree.files["f"]));
                }
                Ok(())
            },
        );
        assert!(r.complete && r.violations.is_empty(), "{r:?}");
    }

    /// A recursive removal is its unlinks and rmdirs. With only the
    /// parent synced, the directory is gone; before that, it can survive
    /// with or without the file it held.
    #[test]
    fn a_recursive_removal_survives_as_its_steps() {
        let init = Initial {
            files: vec![("d/x".into(), 2, b"x".to_vec())],
            dirs: vec![("d".into(), 1)],
        };
        let trace = vec![
            Op::Unlink {
                dir: 1,
                name: "x".into(),
            },
            Op::Rmdir {
                dir: ROOT,
                name: "d".into(),
            },
            Op::SyncDir { ino: ROOT },
        ];
        let mut at2 = std::collections::BTreeSet::new();
        let r = explore(&init, &trace, 10_000, &mut |point, tree| {
            if point == 2 {
                at2.insert((tree.dirs.contains("d"), tree.files.contains_key("d/x")));
            }
            if point == 3 && tree.dirs.contains("d") {
                return Err("the synced removal did not hold".into());
            }
            Ok(())
        });
        assert!(r.complete && r.violations.is_empty(), "{r:?}");
        assert_eq!(
            at2,
            [(false, false), (true, false), (true, true)]
                .into_iter()
                .collect()
        );
    }

    /// The budget bounds the WORK, not only the states handed to the
    /// oracle: with 2^24 admissible namespaces and a budget of 100 nodes,
    /// the enumeration visits about 100 nodes and says it stopped.
    #[test]
    fn the_budget_bounds_the_enumeration_work() {
        let trace: Vec<Op> = (0..24)
            .map(|i| Op::Create {
                dir: ROOT,
                name: format!("f{i}"),
                ino: 2 + i,
            })
            .collect();
        let init = Initial {
            files: vec![],
            dirs: vec![],
        };
        let mut delivered = 0usize;
        let r = explore(&init, &trace[..], 100, &mut |point, _| {
            if point == trace.len() {
                delivered += 1;
            }
            Ok(())
        });
        assert!(!r.complete, "{r:?}");
        // One budget per crash point; each point stops at the budget.
        assert!(
            r.work <= (trace.len() + 1) * 101,
            "work {} exceeds the budget",
            r.work
        );
        assert!(delivered <= 100, "delivered {delivered}");

        // Exact: never a node past the budget, not even inside a descent.
        // A budget of 10 runs out in the first descent of every late point.
        let r = explore(&init, &trace[..], 10, &mut |_, _| Ok(()));
        assert!(!r.complete);
        assert!(
            r.work <= r.points * 10,
            "work {} over {} points",
            r.work,
            r.points
        );
    }

    /// The work counter is deterministic and counts every node: one pending
    /// create gives, at the point before it, one state (1 node) and, at the
    /// point after it, one include/exclude decision and two states (3).
    #[test]
    fn the_work_counter_counts_decisions_and_states() {
        let trace = vec![Op::Create {
            dir: ROOT,
            name: "f".into(),
            ino: 2,
        }];
        let init = Initial {
            files: vec![],
            dirs: vec![],
        };
        let r = explore(&init, &trace, 1_000, &mut |_, _| Ok(()));
        assert!(r.complete);
        assert_eq!(r.work, 4, "{r:?}");
    }

    #[test]
    fn a_bound_that_stops_the_exploration_reports_incomplete() {
        let mut trace = Vec::new();
        for i in 0..12 {
            trace.push(Op::Create {
                dir: ROOT,
                name: format!("f{i}"),
                ino: 2 + i,
            });
        }
        let init = Initial {
            files: vec![],
            dirs: vec![],
        };
        let r = explore(&init, &trace, 50, &mut |_, _| Ok(()));
        assert!(!r.complete, "{r:?}");
    }
}
