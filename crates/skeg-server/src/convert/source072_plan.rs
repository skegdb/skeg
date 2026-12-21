// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The plan: the source's vector indexes as [`read_vectors`] finds them
//! (registries, directories, slots, runs, catalogue) without reading a
//! segment or a log. Each index is then replayed through the external sort
//! ([`replay_index`]) and a live row's vector read by position
//! ([`VectorFiles`]).
//!
//! Makes every check [`read_vectors`] and [`read_index`] make, in their
//! order; content checks happen as each segment or log is streamed.

use std::io;
use std::path::{Path, PathBuf};

use super::stream::{DefectGrowth, Defects, StreamError, log_facts, segment_facts};
use super::*;
use crate::convert::SourceFile;
use crate::convert::budget::{Budget, Charge, Refusal};
use crate::convert::fold::{self, FoldError, IdState, LegacyFold, Location, VersionedFold};
use crate::convert::spill::{Sorter, SpillError};

/// The control files read whole - registries, a slot, the catalogue - at
/// most this long; past it the file is refused, never read as its prefix.
pub(crate) const SMALL_FILE_LIMIT: u64 = 1 << 20;

/// What a plan keeps besides its own entries: the paths, handles and
/// strings of the calls that build it, each gone before the next.
const PLAN_WORK: u64 = 16 << 10;

impl From<SpillError> for StreamError {
    fn from(e: SpillError) -> Self {
        match e {
            SpillError::Io(e) => Self::Io(e),
            SpillError::Refused(r) => Self::Refused(r),
        }
    }
}

/// The plan's credit: grown before each thing it keeps, so what it holds is
/// always inside it.
#[derive(Debug)]
struct Held(Charge);

impl Held {
    fn grow(&mut self, bytes: usize) -> Result<(), StreamError> {
        let want = self.0.bytes().checked_add(bytes as u64).ok_or_else(|| {
            StreamError::Refused(Refusal::Overflow {
                what: "the source's plan".into(),
            })
        })?;
        self.0.resize(want).map_err(StreamError::Refused)
    }

    fn shrink(&mut self, bytes: usize) {
        let want = self.0.bytes().saturating_sub(bytes as u64).max(PLAN_WORK);
        self.0.resize(want).expect("a shrink is never refused");
    }

    /// Keep a defect, charged as [`DefectGrowth`] says before it is pushed.
    fn defect(&mut self, defects: &mut Vec<Defect>, d: Defect) -> Result<(), StreamError> {
        let growth = DefectGrowth::of(defects, &d);
        let adds = growth
            .adds
            .and_then(|b| usize::try_from(b).ok())
            .ok_or_else(|| {
                StreamError::Refused(Refusal::Overflow {
                    what: "the source's plan".into(),
                })
            })?;
        self.grow(adds)?;
        let freed = growth.push(defects, d);
        self.shrink(freed as usize);
        Ok(())
    }
}

/// What a listed run costs while the listing lives, besides its name: its
/// sequence and name in the map, and the map's node.
const LISTED: usize = 2 * std::mem::size_of::<(u64, OsString)>() + 64;

/// The most run directories a current index lists: the next one is a
/// defect of the index, named before its marker is looked for. The engine
/// sets no bound of its own (maintenance merges runs as it goes); this is
/// the conversion's, past every store it is qualified on.
pub(crate) const MAX_RUNS_LISTED: usize = 4096;

/// What a decoded registry keeps per entry, besides its name, the vector it
/// is in growing to twice its length at most.
const ENTRY_KEPT: usize = 2 * std::mem::size_of::<RegistryEntry>();
/// Upper bound on what decoding a registry of `n` bytes allocates: an entry
/// takes at least seven bytes and keeps itself, its name and the decoder's
/// name set.
fn decode_cost(n: usize) -> usize {
    (n / 7 + 1) * (ENTRY_KEPT + 2 * std::mem::size_of::<String>() + 64) + 2 * n
}

/// A small file whole, its bytes charged while they are held; past the
/// limit, refused.
fn read_small(
    locks: &SourceLocks,
    rel: &Path,
    budget: &Budget,
) -> Result<Option<(Vec<u8>, Charge)>, StreamError> {
    let f = match locks.open(rel) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let len = f.metadata()?.len();
    if len > SMALL_FILE_LIMIT {
        return Err(StreamError::Refused(Refusal::Exceeds {
            what: format!(
                "the control file {} of the source, longer than a control file is read",
                rel.display()
            )
            .into(),
            requested: len,
            reserved: 0,
            cap: SMALL_FILE_LIMIT,
        }));
    }
    let charge = budget
        .charge("a control file of the source", len)
        .map_err(StreamError::Refused)?;
    Ok(Some((read_exactly(f, len, rel)?, charge)))
}

/// One index of one shard, located but not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexPlan {
    pub shard: usize,
    pub name: String,
    pub generation: u128,
    pub dim: u32,
    pub kind: Option<u8>,
    /// The contract its registry entry records, decoded; `None` where the
    /// source wrote none, and the destination derives one as it always did.
    pub contract: Option<skeg_vector::contract::IndexContract>,
    /// The index's directory, its log in it.
    pub dir: PathBuf,
    /// The live base: the directory, or a current index's slot.
    pub base: PathBuf,
    /// A current index's marked runs, oldest first.
    pub runs: Vec<(u64, PathBuf)>,
}

impl IndexPlan {
    /// What it keeps besides its runs (charged as made): itself twice (the
    /// plan vector grows to at most twice its length), plus its name and
    /// paths.
    fn kept(&self) -> usize {
        2 * std::mem::size_of::<Self>()
            + self.name.capacity()
            + self.dir.capacity()
            + self.base.capacity()
    }
}

#[derive(Debug, Default)]
pub(crate) struct VectorPlan {
    pub registries: Vec<(usize, Option<Registry>)>,
    pub indexes: Vec<IndexPlan>,
    pub defects: Vec<Defect>,
    /// The credit of all of the above, held as long as they are.
    held: Option<Charge>,
}

/// Plan every vector index of the source held by `locks`, charged on
/// `budget` while it lives.
///
/// # Errors
/// I/O, a control file past its limit, or the plan past the budget.
pub(crate) fn plan_vectors(
    locks: &SourceLocks,
    budget: &Budget,
) -> Result<VectorPlan, StreamError> {
    let mut held = Held(
        budget
            .charge("the source's plan", PLAN_WORK)
            .map_err(StreamError::Refused)?,
    );
    let mut out = VectorPlan::default();
    held.grow(2 * std::mem::size_of::<(usize, Option<Registry>)>() * locks.shards().len())?;
    out.registries.reserve_exact(locks.shards().len());
    for shard in locks.shards() {
        let sdir = PathBuf::from(format!("shard-{shard}"));
        // The index directories, nothing else of the shard kept.
        let mut dirs: BTreeMap<OsString, skeg_platform::Kind> = BTreeMap::new();
        {
            use std::os::unix::ffi::OsStrExt;
            let shard_dir = locks.root.subdir(sdir.as_os_str())?;
            let mut refused = None;
            shard_dir
                .for_each_entry(|name, kind| {
                    if !name.starts_with(INDEX_DIR_PREFIX.as_bytes()) {
                        return Ok(());
                    }
                    if let Err(e) = held.grow(
                        name.len()
                            + 2 * std::mem::size_of::<(OsString, skeg_platform::Kind)>()
                            + 64,
                    ) {
                        refused = Some(e);
                        return Err(io::Error::other("the plan's credit"));
                    }
                    dirs.insert(std::ffi::OsStr::from_bytes(name).to_os_string(), kind);
                    Ok(())
                })
                .or_else(|e| refused.take().map_or(Err(StreamError::Io(e)), Err))?;
        }
        let rel = sdir.join(REGISTRY);
        let registry = match read_small(locks, &rel, budget)? {
            None => None,
            Some((bytes, _charge)) => {
                // The decoder's own allocations, bytes and output together;
                // then only what the registry keeps.
                let cost = decode_cost(bytes.len());
                held.grow(cost)?;
                let (reg, defects) = decode_registry(&rel, &bytes);
                drop(bytes);
                // Its defects into the plan, each charged, while the
                // decoding's credit still covers them where they are.
                for d in defects {
                    held.defect(&mut out.defects, d)?;
                }
                let kept = reg
                    .entries
                    .iter()
                    .map(|e| ENTRY_KEPT + e.name.len())
                    .sum::<usize>();
                held.shrink(cost - kept.min(cost));
                Some(reg)
            }
        };
        for entry in registry.iter().flat_map(|r| &r.entries) {
            let dir_name = OsString::from(format!("{INDEX_DIR_PREFIX}{}", entry.name));
            let idir = sdir.join(&dir_name);
            match dirs.remove(&dir_name) {
                None => held.defect(
                    &mut out.defects,
                    defect(
                        &rel,
                        None,
                        DefectKind::EntryWithoutDirectory,
                        format!("{} is registered and has no directory", entry.name),
                    ),
                )?,
                Some(skeg_platform::Kind::Dir) => {
                    if let Some(index) = plan_index(
                        locks,
                        shard,
                        &idir,
                        entry,
                        budget,
                        &mut held,
                        &mut out.defects,
                    )? {
                        held.grow(index.kept())?;
                        out.indexes.push(index);
                    }
                }
                Some(kind) => held.defect(
                    &mut out.defects,
                    defect(&idir, None, DefectKind::NotADirectory, format!("{kind:?}")),
                )?,
            }
        }
        for (name, kind) in dirs {
            held.defect(
                &mut out.defects,
                defect(
                    &sdir.join(&name),
                    None,
                    if kind == skeg_platform::Kind::Dir {
                        DefectKind::DirectoryWithoutEntry
                    } else {
                        DefectKind::NotADirectory
                    },
                    "no registry entry names it",
                ),
            )?;
        }
        out.registries.push((shard, registry));
    }
    // Every name, and the shards holding it: borrowed from the registries,
    // charged while they are compared.
    let entries: usize = out
        .registries
        .iter()
        .flat_map(|(_, r)| r.iter().map(|r| r.entries.len()))
        .sum();
    let n = out.registries.len();
    let compared = entries * (64 + std::mem::size_of::<&str>()) + n * std::mem::size_of::<usize>();
    held.grow(compared)?;
    {
        let names: BTreeSet<&str> = out
            .registries
            .iter()
            .flat_map(|(_, r)| r.iter().flat_map(|r| &r.entries))
            .map(|e| e.name.as_str())
            .collect();
        for name in names {
            let on: Vec<usize> = out
                .registries
                .iter()
                .filter(|(_, r)| {
                    r.as_ref()
                        .is_some_and(|r| r.entries.iter().any(|e| e.name == name))
                })
                .map(|(s, _)| *s)
                .collect();
            for (shard, _) in out.registries.iter().filter(|(s, _)| !on.contains(s)) {
                // Charged as it is made: the file and the detail's bounds,
                // then the defect itself.
                held.grow(64 + name.len() + 128)?;
                let d = defect(
                    &PathBuf::from(format!("shard-{shard}")).join(REGISTRY),
                    None,
                    DefectKind::NotOnEveryShard,
                    format!(
                        "index {name} is registered on {} of {n} shards and not on shard-{shard}",
                        on.len()
                    ),
                );
                held.defect(&mut out.defects, d)?;
                held.shrink(64 + name.len() + 128);
            }
        }
    }
    held.shrink(compared);
    let intents = Path::new(CATALOG_INTENTS);
    if let Some((bytes, _charge)) = read_small(locks, intents, budget)? {
        // Each operation a line of at least seven bytes: its `String`, its
        // slot in a vector grown to twice its length, its text.
        let cost = (bytes.len() / 7 + 1) * 3 * std::mem::size_of::<String>() + 2 * bytes.len();
        held.grow(cost)?;
        let decoded = decode_intents(intents, &bytes);
        drop(bytes);
        match decoded {
            Ok(pending) => {
                for op in pending {
                    let d = defect(
                        intents,
                        None,
                        DefectKind::CatalogueIntent,
                        format!("an unfinished catalogue operation: {op}"),
                    );
                    held.defect(&mut out.defects, d)?;
                }
            }
            Err(d) => held.defect(&mut out.defects, d)?,
        }
        held.shrink(cost);
    }
    out.held = Some(held.0);
    Ok(out)
}

/// What [`read_index`] decides before it reads a segment or the log.
fn plan_index(
    locks: &SourceLocks,
    shard: usize,
    dir: &Path,
    entry: &RegistryEntry,
    budget: &Budget,
    held: &mut Held,
    defects: &mut Vec<Defect>,
) -> Result<Option<IndexPlan>, StreamError> {
    let wp = dir.join(DELTA_LOG);
    let mut head = [0u8; 5];
    let log_head = match locks.open(&wp) {
        Ok(f) => {
            let n = super::stream::read_prefix(f, &mut head)?;
            &head[..n]
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            held.defect(
                defects,
                defect(&wp, None, DefectKind::MissingFile, "an index always has it"),
            )?;
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    let current = read_small(locks, &dir.join(CURRENT), budget)?;
    let v3 = log_head.starts_with(WAL_V3_HEADER);
    if entry.generation == 0 && (current.is_some() || v3) {
        held.defect(
            defects,
            defect(
                dir,
                None,
                DefectKind::HybridLegacy,
                format!(
                    "legacy index {} (generation zero) is in the current layout ({}): a 0.8 build rewrote it",
                    entry.name,
                    if current.is_some() { "a generation slot" } else { "a V3 log" }
                ),
            ),
        )?;
        return Ok(None);
    }
    let base = match &current {
        None => dir.to_path_buf(),
        Some((b, _)) => {
            if let Ok(slot @ ("0" | "1")) = std::str::from_utf8(b).map(str::trim) {
                dir.join(format!("g{slot}"))
            } else {
                held.defect(
                    defects,
                    defect(
                        &dir.join(CURRENT),
                        Some(0),
                        DefectKind::CurrentLayout,
                        "names no slot",
                    ),
                )?;
                return Ok(None);
            }
        }
    };
    drop(current);
    if entry.generation != 0 && !v3 {
        held.defect(
            defects,
            defect(
                &wp,
                Some(0),
                DefectKind::CurrentLayout,
                "a current index's log is not V3",
            ),
        )?;
        return Ok(None);
    }
    let mut runs = Vec::new();
    if entry.generation != 0 {
        use std::os::unix::ffi::OsStrExt;
        let mut seqs: BTreeMap<u64, OsString> = BTreeMap::new();
        let mut parts = dir.components();
        let first = parts
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "an empty path"))?;
        let mut index_dir = locks.root.subdir(first.as_os_str())?;
        for part in parts {
            index_dir = index_dir.subdir(part.as_os_str())?;
        }
        let mut stop: Option<StreamError> = None;
        let mut twice: Option<(OsString, OsString, u64)> = None;
        let (mut seen, mut too_many) = (0usize, false);
        index_dir
            .for_each_entry(|name, kind| {
                let Some(seq) = std::str::from_utf8(name)
                    .ok()
                    .and_then(|n| n.strip_prefix(RUN_PREFIX))
                    .and_then(|n| n.parse::<u64>().ok())
                else {
                    return Ok(());
                };
                // Counted before anything of it is made: past the limit the
                // listing stops, this entry not probed.
                if seen == MAX_RUNS_LISTED {
                    too_many = true;
                    return Err(io::Error::other("more runs than a conversion lists"));
                }
                seen += 1;
                // Its place in the listing and the path its marker is looked
                // for at, charged before either is made.
                let probe = dir.as_os_str().len() + 1 + name.len() + 1 + RUN_OK.len();
                if let Err(e) = held.grow(LISTED + name.len() + probe) {
                    stop = Some(e);
                    return Err(io::Error::other("the plan's credit"));
                }
                let os = std::ffi::OsStr::from_bytes(name);
                let marked = match locks.open(&dir.join(os).join(RUN_OK)) {
                    Ok(_) => true,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                    Err(e) => return Err(e),
                };
                held.shrink(probe);
                if kind != skeg_platform::Kind::Dir || !marked {
                    held.shrink(LISTED + name.len());
                    return Ok(());
                }
                if let Some(other) = seqs.insert(seq, os.to_os_string()) {
                    twice = Some((other, os.to_os_string(), seq));
                    return Err(io::Error::other("a sequence twice"));
                }
                Ok(())
            })
            .or_else(|e| match (stop.take(), &twice) {
                (Some(s), _) => Err(s),
                (None, Some(_)) => Ok(()),
                (None, None) if too_many => Ok(()),
                (None, None) => Err(StreamError::Io(e)),
            })?;
        let listed: usize = seqs.values().map(|n| LISTED + n.len()).sum();
        // The listing goes before its credit, on every way out.
        if too_many {
            drop(seqs);
            held.shrink(listed);
            held.defect(
                defects,
                defect(
                    dir,
                    None,
                    DefectKind::CurrentLayout,
                    format!("lists more than {MAX_RUNS_LISTED} runs, past what a conversion lists"),
                ),
            )?;
            return Ok(None);
        }
        if let Some((other, name, seq)) = twice {
            drop(seqs);
            held.defect(
                defects,
                defect(
                    dir,
                    None,
                    DefectKind::CurrentLayout,
                    format!("runs {other:?} and {name:?} are both sequence {seq}"),
                ),
            )?;
            held.shrink(listed);
            return Ok(None);
        }
        // The runs kept: the vector at its length, each path as it is made,
        // at what it holds; then the listing they came from is let go.
        held.grow(seqs.len() * std::mem::size_of::<(u64, PathBuf)>())?;
        runs.reserve_exact(seqs.len());
        for (seq, name) in seqs {
            let mut path = PathBuf::with_capacity(dir.as_os_str().len() + 1 + name.len());
            held.grow(path.capacity())?;
            path.push(dir);
            path.push(&name);
            runs.push((seq, path));
        }
        held.shrink(listed);
    }
    let contract = match entry
        .contract
        .as_deref()
        .map(skeg_vector::contract::IndexContract::decode)
    {
        None => None,
        Some(Ok((c, _))) => Some(c),
        Some(Err(e)) => {
            held.defect(
                defects,
                defect(
                    dir,
                    None,
                    DefectKind::RegistryBadContract,
                    format!(
                        "index {}: a contract this build cannot read: {e}",
                        entry.name
                    ),
                ),
            )?;
            return Ok(None);
        }
    };
    Ok(Some(IndexPlan {
        shard,
        name: entry.name.clone(),
        generation: entry.generation,
        dim: entry.dim,
        kind: entry.kind,
        contract,
        dir: dir.to_path_buf(),
        base,
        runs,
    }))
}

/// What a replay hands out for each id it decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decided {
    /// A legacy index: the live copy, if any.
    Legacy(Option<Location>),
    /// A current index: its row, tombstone and payload reference.
    Versioned(IdState),
}

/// How much a replay may hold: the sort's charge and each read window.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReplayMemory {
    pub sort: u64,
    pub window: usize,
}

/// The largest fact the sort holds: its key and its longest encoding.
pub(crate) const FACT_MAX: u64 = 16 + 26;

/// No fewer than the ids a replay of `plan` hands on, from its files'
/// lengths alone: an id is eight bytes of a segment's graph file and a row
/// of the plan's dim in its vectors file (a segment of another dim hands on
/// none), and eight bytes of any record of the log. A file not there holds
/// none.
///
/// # Errors
/// I/O other than a file's absence.
pub(crate) fn facts_bound(locks: &SourceLocks, plan: &IndexPlan) -> io::Result<u64> {
    let len = |path: PathBuf| match locks.open(&path) {
        Ok(f) => Ok(f.metadata()?.len()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    };
    let row = (u64::from(plan.dim) * 4).max(1);
    let mut facts = len(plan.dir.join(DELTA_LOG))? / 8;
    for dir in std::iter::once(&plan.base).chain(plan.runs.iter().map(|(_, dir)| dir)) {
        facts =
            facts.saturating_add((len(dir.join(GRAPH))? / 8).min(len(dir.join(VECTORS))? / row));
    }
    Ok(facts)
}

/// Replay one index: segments and log streamed into the external sort under
/// `scratch`, each id's facts folded, every id with an outcome handed to
/// `decided` in id order. Content defects are pushed as [`read_index`] and
/// the replays report them; after the first, nothing more is handed out.
///
/// # Errors
/// I/O, a budget refusal, or whatever `decided` returns.
pub(crate) fn replay_index(
    locks: &SourceLocks,
    plan: &IndexPlan,
    budget: &Budget,
    scratch: &Path,
    memory: ReplayMemory,
    defects: &mut Defects,
    mut decided: impl FnMut(u64, Decided) -> Result<(), StreamError>,
) -> Result<(), StreamError> {
    let mut sorter = Sorter::new(budget, scratch, memory.sort, FACT_MAX)?;
    let ordered = |o: Option<u64>| {
        o.ok_or_else(|| {
            StreamError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "a position past what a replay orders",
            ))
        })
    };
    let mut found = defects.len();
    // The base, then the runs oldest first: each a place in the order.
    let segments = std::iter::once((None, &plan.base))
        .chain(plan.runs.iter().map(|(seq, dir)| (Some(*seq), dir)));
    let mut dim = None;
    for (place, (run, dir)) in segments.enumerate() {
        let shape = segment_facts(
            locks,
            dir,
            run,
            budget,
            memory.window,
            defects,
            |id, row, f| {
                sorter.push(
                    &fold::key(id, ordered(fold::segment_order(place, row))?),
                    &fold::encode(&f),
                )?;
                Ok(())
            },
        )?;
        let Some(shape) = shape else { return Ok(()) };
        match (run, dim) {
            (None, _) if shape.dim != plan.dim => {
                defects.push(
                    budget,
                    defect(
                        &dir.join(GRAPH),
                        Some(12),
                        DefectKind::DimMismatch,
                        format!("dim {}, the registry's {}", shape.dim, plan.dim),
                    ),
                )?;
                return Ok(());
            }
            (Some(seq), Some(base)) if shape.dim != base => {
                defects.push(
                    budget,
                    defect(
                        &plan.dir,
                        None,
                        DefectKind::DimMismatch,
                        format!("run {seq} has dim {}", shape.dim),
                    ),
                )?;
                return Ok(());
            }
            _ => {}
        }
        dim.get_or_insert(shape.dim);
    }
    let wp = plan.dir.join(DELTA_LOG);
    let f = locks.open(&wp)?;
    let total = f.metadata()?.len();
    let log = log_facts(
        &wp,
        f,
        total,
        plan.dim,
        budget,
        memory.window,
        |id, i, f| {
            sorter.push(
                &fold::key(id, ordered(fold::log_order(i))?),
                &fold::encode(&f),
            )?;
            Ok(())
        },
    )?;
    match log {
        Err(d) => {
            defects.push(budget, d)?;
            return Ok(());
        }
        Ok(shape) => {
            if let Some((at, len)) = shape.torn_tail {
                defects.push(
                    budget,
                    Defect {
                        file: wp.clone(),
                        offset: Some(at),
                        kind: DefectKind::WalTornTail,
                        detail: format!("{len} bytes of an incomplete record"),
                    },
                )?;
                // Said, and the records before it still read, as the whole
                // reader reads them.
                found = defects.len();
            }
        }
    }
    // Each id's facts, adjacent in the merge, folded as they come.
    enum Fold {
        Legacy(LegacyFold),
        Versioned(VersionedFold),
    }
    let fresh = || {
        if plan.generation == 0 {
            Fold::Legacy(LegacyFold::default())
        } else {
            Fold::Versioned(VersionedFold::default())
        }
    };
    let mut merge = sorter.finish()?;
    let mut current: Option<(u64, Fold)> = None;
    let damaged = |e: FoldError, id: u64| -> Defect {
        let segment = |run: Option<u64>| match run {
            None => plan.base.clone(),
            Some(seq) => plan
                .runs
                .iter()
                .find(|(s, _)| *s == seq)
                .map_or_else(|| plan.dir.clone(), |(_, d)| d.clone()),
        };
        match e {
            FoldError::Duplicate { run, row } => defect(
                &segment(run).join(GRAPH),
                Some(HEADER_LEN + row as usize * 8),
                DefectKind::DuplicateBaseId,
                format!("id {id}"),
            ),
            FoldError::OutOfOrder {
                run,
                version,
                known,
            } => defect(
                Path::new(&plan.name),
                None,
                DefectKind::VersionOrder,
                format!(
                    "id {id}: run {run:?} holds version {version} over an older layer's {known}"
                ),
            ),
        }
    };
    let mut hand = |id: u64, f: Fold| -> Result<(), StreamError> {
        match f {
            Fold::Legacy(l) => decided(id, Decided::Legacy(l.finish())),
            Fold::Versioned(v) => decided(id, Decided::Versioned(v.finish())),
        }
    };
    while let Some(r) = merge.next() {
        let (k, v) = r?;
        let (Some(id), Some(fact)) = (fold::id_of(k), fold::decode(v)) else {
            return Err(StreamError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "a sort run holds no fact",
            )));
        };
        if current.as_ref().is_some_and(|(c, _)| *c != id) {
            let (c, f) = current.take().expect("just checked");
            if defects.len() == found {
                hand(c, f)?;
            }
        }
        let (_, f) = current.get_or_insert_with(|| (id, fresh()));
        let pushed = match f {
            Fold::Legacy(l) => l.push(fact),
            Fold::Versioned(v) => v.push(fact),
        };
        if let Err(e) = pushed {
            defects.push(budget, damaged(e, id))?;
            return Ok(());
        }
    }
    if let Some((c, f)) = current
        && defects.len() == found
    {
        hand(c, f)?;
    }
    Ok(())
}

/// Read the stored vector at `at` into `out` (`dim * 4` bytes): a segment
/// row from `vectors.bin`, a log insert from its record. Opens and closes
/// what it reads; for row after row use [`VectorFiles`].
///
/// # Errors
/// I/O, or a file shorter than the position the replay found.
#[cfg(test)]
pub(crate) fn read_vector(
    locks: &SourceLocks,
    plan: &IndexPlan,
    at: Location,
    out: &mut [u8],
) -> io::Result<()> {
    VectorFiles::new(locks, plan).read(at, out)
}

/// Which file of an index a vector is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Segment(Option<u64>),
    Log,
}

/// Most files a [`VectorFiles`] keeps open, whatever the runs.
pub(crate) const OPEN_FILES: usize = 8;

/// Files one index's vectors are read from, kept open between reads: at
/// most [`OPEN_FILES`], least recently used closed first. Descriptor count
/// does not grow with runs. All close on drop.
pub(crate) struct VectorFiles<'a> {
    locks: &'a SourceLocks,
    plan: &'a IndexPlan,
    /// Most recently used last.
    open: Vec<(Source, SourceFile<'a>)>,
    /// Vectors read so far: where a test makes a read fail.
    #[cfg(any(test, feature = "failpoints"))]
    reads: usize,
}

impl<'a> VectorFiles<'a> {
    pub(crate) fn new(locks: &'a SourceLocks, plan: &'a IndexPlan) -> Self {
        Self {
            locks,
            plan,
            open: Vec::with_capacity(OPEN_FILES),
            #[cfg(any(test, feature = "failpoints"))]
            reads: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.open.len()
    }

    fn file(&mut self, source: Source) -> io::Result<&SourceFile<'a>> {
        if let Some(i) = self.open.iter().position(|(s, _)| *s == source) {
            let used = self.open.remove(i);
            self.open.push(used);
        } else {
            let path = match source {
                Source::Log => self.plan.dir.join(DELTA_LOG),
                Source::Segment(None) => self.plan.base.join(VECTORS),
                Source::Segment(Some(seq)) => self
                    .plan
                    .runs
                    .iter()
                    .find(|(s, _)| *s == seq)
                    .map(|(_, d)| d.join(VECTORS))
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("run {seq} is not in the plan"),
                        )
                    })?,
            };
            let f = self.locks.open(&path)?;
            if self.open.len() == OPEN_FILES {
                self.open.remove(0);
            }
            self.open.push((source, f));
        }
        Ok(&self.open.last().expect("just placed").1)
    }

    /// Read the stored vector at `at` into `out` (`dim * 4` bytes).
    ///
    /// # Errors
    /// I/O, or a file shorter than the position the replay found.
    pub(crate) fn read(&mut self, at: Location, out: &mut [u8]) -> io::Result<()> {
        // The row of the format, never the buffer's: a buffer of another
        // length would read across rows.
        let row_bytes = usize::try_from(self.plan.dim)
            .ok()
            .and_then(|d| d.checked_mul(4))
            .ok_or_else(too_far)?;
        if out.len() != row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a buffer of {} bytes for a row of {row_bytes}", out.len()),
            ));
        }
        #[cfg(any(test, feature = "failpoints"))]
        {
            let key = format!(
                "{}@shard-{}:vector:{}",
                self.plan.name, self.plan.shard, self.reads
            );
            self.reads += 1;
            crate::fp_at!(
                crate::failpoint::WriteFailpoint::SourceReadError,
                &key,
                Err(io::Error::other("failpoint: a source read failed"))
            );
        }
        match at {
            Location::Segment { run, row } => {
                let offset = row
                    .checked_mul(row_bytes as u64)
                    .and_then(|b| b.checked_add(HEADER_LEN as u64))
                    .ok_or_else(too_far)?;
                self.file(Source::Segment(run))?.read_exact_at(out, offset)
            }
            Location::Log { offset } => {
                // An insert's vector ends its body, before the checksum.
                let v3 = self.plan.generation != 0;
                let lead: u64 = if v3 { 1 + 8 + 8 } else { 1 + 8 };
                let log = self.file(Source::Log)?;
                let reference: u64 = if v3 {
                    let mut tag = [0u8; 1];
                    log.read_exact_at(&mut tag, offset + lead)?;
                    if tag[0] == WAL_REF_BLOB { 9 } else { 1 }
                } else {
                    0
                };
                log.read_exact_at(out, offset + lead + reference)
            }
        }
    }
}

fn too_far() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "a position past what a file holds",
    )
}

#[cfg(test)]
#[path = "source072_plan_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "replay_bridge_tests.rs"]
pub(crate) mod replay_bridge_tests;
