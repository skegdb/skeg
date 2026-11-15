// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! External sort on the run's budget: records sorted by key in a buffer
//! within its charge, spilled to scratch runs when full, merged back in key
//! order. Equal keys keep push order.
//!
//! Everything is sized at creation from the charge and the largest record
//! admitted: buffer, the merge's readers, heads and output slot, a writer,
//! and the run list. The list is compacted into one run whenever it fills,
//! so it never grows with the data.
//!
//! The scratch is a directory of the sorter's own; a run is its own once
//! created. A run file is tagged records plus an end tag. A run cut short,
//! or holding a record larger than admitted, is an error before anything is
//! allocated for it.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::budget::{Budget, Charge, Refusal};

/// Read or write buffer of one run, at most; a small sorter takes an eighth
/// of its charge.
const BUF: u64 = 4 << 10;
/// One run's reader during a merge, beyond its buffer and head: the file,
/// the reader and its slots in the merge's vectors.
const READER: u64 = 128;
/// A record held whole (a head, the output slot): its two `Vec`s.
const HELD: u64 = 48;
/// The sorter itself, its scratch directory's path and the merge's vectors.
const FIXED: u64 = 1 << 10;
const TAG_RECORD: u8 = 1;
const TAG_END: u8 = 0;

type Record = (Vec<u8>, Vec<u8>);
/// A record and the order it was pushed in: sorted in place by both, so equal
/// keys keep that order without a stable sort's scratch.
type Buffered = (Vec<u8>, Vec<u8>, u64);
/// What one buffered record costs beyond its bytes: its slot, three times -
/// a growing buffer holds the old allocation and the new one at once.
const ENTRY: u64 = 3 * std::mem::size_of::<Buffered>() as u64;

fn buf_size(charge: u64) -> u64 {
    (charge / 8).clamp(64, BUF)
}

#[derive(Debug)]
pub(crate) enum SpillError {
    Refused(Refusal),
    Io(io::Error),
}

impl From<io::Error> for SpillError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Distinguishes the sorters of one process.
static SORTERS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// On this thread: runs written, compactions, and runs the last merges
    /// read - what a test shows a sort took the disk's way.
    static EVENTS: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// This thread's sort events so far: runs spilled, compactions, runs merged
/// by the merges handed out.
#[cfg(test)]
pub(crate) fn events() -> (u64, u64, u64) {
    EVENTS.with(std::cell::Cell::get)
}

/// Runs spilled by every sort of the process, whatever thread it ran on.
#[cfg(test)]
pub(crate) static RUNS_SPILLED: AtomicU64 = AtomicU64::new(0);

/// The least charge, in bytes, whose sort merges records of up to `max`
/// bytes: the merge and push requirements of [`shape`], which a larger
/// charge never loses. `None` past 1 TiB.
pub(crate) fn least_charge(max: u64) -> Option<u64> {
    let (mut lo, mut hi) = (1u64, 1u64 << 40);
    shape(hi, max)?;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if shape(mid, max).is_some() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

/// The `k` largest of the sizes offered, summed: what `k` of them in flight
/// at once can hold, however the rest are sized. Its own table is charged.
pub(crate) struct Largest {
    k: usize,
    sizes: std::collections::BinaryHeap<std::cmp::Reverse<u64>>,
    _charge: Charge,
}

impl Largest {
    /// # Errors
    /// The budget cannot hold the table of `k` sizes.
    pub(crate) fn new(budget: &Budget, k: usize) -> Result<Self, Refusal> {
        let bytes = (k as u64)
            .checked_mul(std::mem::size_of::<u64>() as u64)
            .ok_or(Refusal::Overflow {
                what: "the largest writes, counted".into(),
            })?;
        let _charge = budget.charge("the largest writes, counted", bytes)?;
        Ok(Self {
            k,
            sizes: std::collections::BinaryHeap::with_capacity(k),
            _charge,
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    pub(crate) fn offer(&mut self, size: u64) {
        if self.sizes.len() < self.k {
            self.sizes.push(std::cmp::Reverse(size));
        } else if self
            .sizes
            .peek()
            .is_some_and(|std::cmp::Reverse(least)| size > *least)
        {
            self.sizes.pop();
            self.sizes.push(std::cmp::Reverse(size));
        }
    }

    /// The most of its sizes, largest first, that fit `room` with `each`
    /// more bytes apiece, and their sum; whether every size it holds fits.
    pub(crate) fn fitting(self, each: u64, room: u64) -> (usize, u64, bool) {
        // Ascending by `Reverse`: the largest size first.
        let sizes = self.sizes.into_sorted_vec();
        let (mut count, mut sum, mut held) = (0usize, 0u64, 0u64);
        for std::cmp::Reverse(size) in &sizes {
            let Some(with) = held
                .checked_add(*size)
                .and_then(|h| h.checked_add(each))
                .filter(|h| *h <= room)
            else {
                break;
            };
            held = with;
            sum += size;
            count += 1;
        }
        (count, sum, count == sizes.len())
    }

    /// The sum, and how many sizes it holds (at most `k`); `None` past `u64`.
    pub(crate) fn sum(&self) -> Option<(u64, usize)> {
        self.sizes
            .iter()
            .try_fold(0u64, |a, std::cmp::Reverse(b)| a.checked_add(*b))
            .map(|s| (s, self.sizes.len()))
    }
}

/// What each of a phase's `sorts`, alive together, may be charged: the
/// phase's `ceiling` shared among them, lowered only when
/// the budget has less free, after what is held and the `others` the phase
/// charges while they live. Refused, naming the phase, when that quota
/// cannot merge two runs of records of up to `max` bytes; an overflow or no
/// sort at all is refused too.
pub(crate) fn sort_quota(
    budget: &Budget,
    phase: &'static str,
    ceiling: u64,
    sorts: u64,
    others: u64,
    max: u64,
) -> Result<u64, Refusal> {
    let overflow = || Refusal::Overflow { what: phase.into() };
    if sorts == 0 {
        return Err(overflow());
    }
    let (cap, reserved) = (budget.cap(), budget.reserved());
    // Less free than `others` leaves nothing: refused below, never wrapped.
    let available = cap.saturating_sub(reserved).saturating_sub(others);
    let quota = ceiling.min(available) / sorts;
    if shape(quota, max).is_some() {
        return Ok(quota);
    }
    let requested = least_charge(max)
        .and_then(|least| least.checked_mul(sorts))
        .and_then(|b| b.checked_add(others))
        .ok_or_else(overflow)?;
    Err(Refusal::Exceeds {
        what: phase.into(),
        requested,
        reserved,
        cap,
    })
}

#[cfg(test)]
fn event(f: impl FnOnce(&mut (u64, u64, u64))) {
    EVENTS.with(|e| {
        let mut v = e.get();
        f(&mut v);
        e.set(v);
    });
}

/// A sorter's own directory and the runs it created there, removed when
/// their owner goes.
#[derive(Debug)]
struct Scratch {
    dir: Option<PathBuf>,
    runs: Vec<u64>,
    next: u64,
}

impl Scratch {
    /// A directory no one else has: created, never reused.
    fn make(parent: &Path, capacity: usize) -> io::Result<Self> {
        loop {
            let n = SORTERS.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!("sort-{}-{n}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => {
                    return Ok(Self {
                        dir: Some(dir),
                        runs: Vec::with_capacity(capacity),
                        next: 0,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }

    fn path(&self, run: u64) -> PathBuf {
        self.dir
            .as_ref()
            .expect("a scratch in use has its directory")
            .join(format!("{run}.run"))
    }

    /// A new run file, the sorter's once created.
    fn create(&mut self) -> io::Result<(u64, File)> {
        self.next += 1;
        let run = self.next;
        let f = File::create_new(self.path(run))?;
        Ok((run, f))
    }

    fn remove(&self, run: u64) -> io::Result<()> {
        std::fs::remove_file(self.path(run))
    }

    /// Every run and the directory; the first failure, after trying all.
    fn clear(&mut self) -> io::Result<()> {
        let Some(dir) = self.dir.clone() else {
            return Ok(());
        };
        let mut first = None;
        for run in std::mem::take(&mut self.runs) {
            if let Err(e) = self.remove(run) {
                first.get_or_insert(e);
            }
        }
        match std::fs::remove_dir(&dir) {
            Ok(()) => self.dir = None,
            Err(e) => {
                first.get_or_insert(e);
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// The directory and its runs, handed to a new owner.
    fn take(&mut self) -> Self {
        Self {
            dir: self.dir.take(),
            runs: std::mem::take(&mut self.runs),
            next: self.next,
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}

/// How a sorter of a charge spends it.
#[derive(Debug, Clone, Copy)]
struct Shape {
    buf: u64,
    fan_in: usize,
    allowance: u64,
}

/// `None` when the charge cannot merge two runs of records up to `max`.
fn shape(charge: u64, max: u64) -> Option<Shape> {
    let buf = buf_size(charge);
    let record = max.checked_add(HELD)?;
    // Merge cost: per run a buffer, a head, a reader and its number twice (a
    // compaction keeps the old list until the new run is written); once a
    // writer and the output slot; plus the sorter's fixed part.
    let per_run = buf
        .checked_add(record)?
        .checked_add(READER)?
        .checked_add(16)?;
    let once = buf.checked_add(record)?.checked_add(FIXED)?;
    let fan_in = charge.checked_sub(once)? / per_run;
    if fan_in < 2 {
        return None;
    }
    // While pushing: the buffer, a writer for a spill, the run numbers.
    let numbers = fan_in.checked_mul(16)?;
    let allowance = charge
        .checked_sub(buf)?
        .checked_sub(numbers)?
        .checked_sub(FIXED)?;
    if allowance < max.checked_add(ENTRY)? {
        return None;
    }
    Some(Shape {
        buf,
        fan_in: usize::try_from(fan_in).ok()?,
        allowance,
    })
}

#[derive(Debug)]
pub(crate) struct Sorter {
    max: u64,
    shape: Shape,
    buf: Vec<Buffered>,
    pushed: u64,
    held: u64,
    scratch: Scratch,
    /// Last: dropped after the records and the scratch it covers, on every
    /// path, an error's included.
    charge: Charge,
}

impl Sorter {
    /// A sorter with `bytes` of the budget for records of at most `max`
    /// bytes (key plus value), spilling into its own directory under `dir`.
    ///
    /// # Errors
    /// The budget cannot give `bytes`, `bytes` cannot merge two runs of such
    /// records, or the scratch directory cannot be made.
    pub(crate) fn new(
        budget: &Budget,
        dir: &Path,
        bytes: u64,
        max: u64,
    ) -> Result<Self, SpillError> {
        let shape = shape(bytes, max).ok_or_else(|| {
            SpillError::Refused(Refusal::Exceeds {
                what: format!(
                    "an external sort of {bytes} bytes merging records of up to {max} bytes"
                )
                .into(),
                requested: max
                    .saturating_add(HELD)
                    .saturating_mul(3)
                    .saturating_add(buf_size(bytes) * 3),
                reserved: 0,
                cap: bytes,
            })
        })?;
        let charge = budget
            .charge("an external sort", bytes)
            .map_err(SpillError::Refused)?;
        let scratch = Scratch::make(dir, shape.fan_in)?;
        Ok(Self {
            max,
            shape,
            buf: Vec::new(),
            pushed: 0,
            held: 0,
            scratch,
            charge,
        })
    }

    /// Set aside while what it cannot size takes the budget: its buffer
    /// written out as a run, its charge down to the sorter and its run list.
    /// Nothing is pushed or merged until [`Self::resume`].
    ///
    /// # Errors
    /// A scratch write.
    pub(crate) fn park(&mut self) -> Result<(), SpillError> {
        self.spill()?;
        let parked = FIXED + (self.scratch.runs.capacity() * 16) as u64;
        if parked < self.charge.bytes() {
            self.charge.resize(parked).map_err(SpillError::Refused)?;
        }
        Ok(())
    }

    /// Charged `bytes` again, to push and merge within them.
    ///
    /// # Errors
    /// The budget cannot give `bytes`, or `bytes` cannot merge, with one
    /// more, the runs already written.
    pub(crate) fn resume(&mut self, bytes: u64) -> Result<(), SpillError> {
        let runs = self.scratch.runs.len();
        // More runs than `bytes` merges at once are refused, not merged in
        // passes.
        let shape = shape(bytes, self.max).filter(|s| s.fan_in > runs).ok_or_else(|| {
            SpillError::Refused(Refusal::Exceeds {
                what: format!("an external sort of {bytes} bytes merging its {runs} runs of records up to {} bytes", self.max).into(),
                requested: bytes,
                reserved: 0,
                cap: bytes,
            })
        })?;
        self.charge.resize(bytes).map_err(SpillError::Refused)?;
        self.scratch.runs.reserve_exact(shape.fan_in - runs);
        self.shape = shape;
        Ok(())
    }

    /// # Errors
    /// A record past what the sorter admits, or a scratch write.
    pub(crate) fn push(&mut self, key: &[u8], value: &[u8]) -> Result<(), SpillError> {
        let bytes = key.len() as u64 + value.len() as u64;
        if bytes > self.max {
            return Err(SpillError::Refused(Refusal::Exceeds {
                what: format!(
                    "a record of {bytes} bytes in an external sort of records up to {}",
                    self.max
                )
                .into(),
                requested: bytes,
                reserved: self.held,
                cap: self.max,
            }));
        }
        let cost = bytes + ENTRY;
        if self.held + cost > self.shape.allowance {
            self.spill()?;
        }
        self.buf.push((key.to_vec(), value.to_vec(), self.pushed));
        self.pushed += 1;
        self.held += cost;
        Ok(())
    }

    fn spill(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let buf = sorted(std::mem::take(&mut self.buf));
        self.held = 0;
        let (run, f) = self.scratch.create()?;
        self.scratch.runs.push(run);
        write_run(
            f,
            buf.into_iter().map(|(k, v, _)| Ok((k, v))),
            self.shape.buf,
        )?;
        #[cfg(test)]
        {
            event(|e| e.0 += 1);
            RUNS_SPILLED.fetch_add(1, Ordering::Relaxed);
        }
        if self.scratch.runs.len() == self.shape.fan_in {
            self.compact()?;
        }
        Ok(())
    }

    /// Merge every run into one: the run list never outgrows its capacity.
    // Rewrites the oldest records at every compaction: I/O about
    // N^2 / (charge * fan_in), quadratic at a small charge.
    fn compact(&mut self) -> io::Result<()> {
        // The list stays the scratch's until each old run is gone: a merge
        // or a write that fails leaves every file to the cleanup.
        let runs = self.scratch.runs.clone();
        let mut merged = Merge::open(&self.scratch, &runs, self.shape, self.max)?;
        #[cfg(test)]
        event(|e| e.1 += 1);
        let (run, f) = self.scratch.create()?;
        self.scratch.runs.push(run);
        write_run(
            f,
            std::iter::from_fn(|| merged.next_owned()),
            self.shape.buf,
        )?;
        drop(merged);
        for r in runs {
            self.scratch.remove(r)?;
            self.scratch.runs.retain(|&x| x != r);
        }
        Ok(())
    }

    /// The records in key order.
    ///
    /// # Errors
    /// A scratch write or read.
    pub(crate) fn finish(mut self) -> Result<Merge, SpillError> {
        if self.scratch.runs.is_empty() {
            let buf = sorted(std::mem::take(&mut self.buf));
            return Ok(Merge::memory(
                buf,
                self.charge,
                self.scratch.take(),
                self.shape,
            ));
        }
        self.spill()?;
        let runs = self.scratch.runs.clone();
        let mut m = Merge::open(&self.scratch, &runs, self.shape, self.max)?;
        #[cfg(test)]
        event(|e| e.2 += runs.len() as u64);
        m.owned = Some((self.scratch.take(), self.charge));
        m.shrink();
        Ok(m)
    }
}

fn sorted(mut buf: Vec<Buffered>) -> Vec<Buffered> {
    buf.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)));
    buf
}

fn write_run(
    f: File,
    records: impl Iterator<Item = io::Result<Record>>,
    buf: u64,
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(buf as usize, f);
    for r in records {
        let (k, v) = r?;
        w.write_all(&[TAG_RECORD])?;
        w.write_all(
            &u32::try_from(k.len())
                .map_err(io::Error::other)?
                .to_le_bytes(),
        )?;
        w.write_all(
            &u32::try_from(v.len())
                .map_err(io::Error::other)?
                .to_le_bytes(),
        )?;
        w.write_all(&k)?;
        w.write_all(&v)?;
    }
    w.write_all(&[TAG_END])?;
    w.flush()
}

#[derive(Debug)]
struct RunReader {
    r: BufReader<File>,
    max: u64,
}

impl RunReader {
    fn next(&mut self) -> io::Result<Option<Record>> {
        let mut tag = [0u8; 1];
        self.r.read_exact(&mut tag)?;
        match tag[0] {
            TAG_RECORD => {
                let mut lens = [0u8; 8];
                self.r.read_exact(&mut lens)?;
                let k = u64::from(u32::from_le_bytes(
                    lens[..4].try_into().expect("four bytes"),
                ));
                let v = u64::from(u32::from_le_bytes(
                    lens[4..].try_into().expect("four bytes"),
                ));
                // Checked before anything is sized from them.
                if k + v > self.max {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "a sort run names a record of {} bytes, past the {} it admits",
                            k + v,
                            self.max
                        ),
                    ));
                }
                let mut key = vec![0u8; k as usize];
                self.r.read_exact(&mut key)?;
                let mut value = vec![0u8; v as usize];
                self.r.read_exact(&mut value)?;
                Ok(Some((key, value)))
            }
            TAG_END => Ok(None),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "a sort run holds an unknown tag",
            )),
        }
    }
}

/// Merge of a sorter's runs in key order; ties by run, then by order within
/// the run. Records are lent: each borrow ends before the next and before
/// the merge, and so before the charge they are in.
///
/// The last merge keeps of its charge what it can still hold
/// ([`Merge::holds`]), released as records are lent and runs end, each time
/// after what it covered is freed.
#[derive(Debug)]
pub(crate) struct Merge {
    heads: Vec<Option<Record>>,
    /// A run's reader until the run is read to its end.
    readers: Vec<Option<RunReader>>,
    memory: std::vec::IntoIter<Buffered>,
    /// The bytes of the records still in `memory`, and its slots.
    memory_bytes: u64,
    memory_slots: u64,
    current: Option<Record>,
    shape: Shape,
    max: u64,
    /// The last record has been lent and let go.
    done: bool,
    /// The scratch and the charge, when this merge is the sorter's last.
    owned: Option<(Scratch, Charge)>,
}

impl Merge {
    fn open(scratch: &Scratch, runs: &[u64], shape: Shape, max: u64) -> io::Result<Self> {
        let mut readers = Vec::with_capacity(runs.len());
        let mut heads = Vec::with_capacity(runs.len());
        for &run in runs {
            let mut r = RunReader {
                r: BufReader::with_capacity(shape.buf as usize, File::open(scratch.path(run))?),
                max,
            };
            heads.push(r.next()?);
            readers.push(Some(r));
        }
        Ok(Self {
            heads,
            readers,
            memory: Vec::new().into_iter(),
            memory_bytes: 0,
            memory_slots: 0,
            current: None,
            shape,
            max,
            done: false,
            owned: None,
        })
    }

    fn memory(buf: Vec<Buffered>, charge: Charge, scratch: Scratch, shape: Shape) -> Self {
        let memory_bytes = buf.iter().map(|(k, v, _)| (k.len() + v.len()) as u64).sum();
        let memory_slots = (buf.capacity() * std::mem::size_of::<Buffered>()) as u64;
        let mut m = Self {
            heads: Vec::new(),
            readers: Vec::new(),
            memory: buf.into_iter(),
            memory_bytes,
            memory_slots,
            current: None,
            shape,
            max: 0,
            done: false,
            owned: Some((scratch, charge)),
        };
        m.shrink();
        m
    }

    /// What this merge can still hold: fixed part and run numbers; per run
    /// its reader's slots, plus buffer and head while it is read; records
    /// still in memory with their slots; the output slot until the last
    /// record is let go.
    fn holds(&self) -> u64 {
        let numbers = self.owned.as_ref().map_or(0, |(scratch, _)| {
            (scratch.runs.capacity() * std::mem::size_of::<u64>()) as u64
        });
        let reading = self.readers.iter().filter(|r| r.is_some()).count() as u64;
        let out = if self.done {
            0
        } else {
            self.current
                .as_ref()
                .map_or(self.max, |(k, v)| (k.len() + v.len()) as u64)
                + HELD
        };
        FIXED
            + numbers
            + self.readers.len() as u64 * READER
            + reading * (self.shape.buf + self.max + HELD)
            + self.memory_bytes
            + self.memory_slots
            + out
    }

    /// The charge down to [`Self::holds`], never up.
    fn shrink(&mut self) {
        let holds = self.holds();
        if let Some((_, charge)) = self.owned.as_mut()
            && holds < charge.bytes()
        {
            charge.resize(holds).expect("a charge shrinks");
        }
    }

    /// The next record, lent until the next call.
    pub(crate) fn next(&mut self) -> Option<io::Result<(&[u8], &[u8])>> {
        self.current = None;
        // Released once the record lent before is gone and the one lent now
        // is counted where it is held.
        match self.next_owned() {
            None => {
                self.done = true;
                self.shrink();
                None
            }
            Some(Err(e)) => {
                self.shrink();
                Some(Err(e))
            }
            Some(Ok(r)) => {
                self.current = Some(r);
                self.shrink();
                let (k, v) = self.current.as_ref().expect("just set");
                Some(Ok((k, v)))
            }
        }
    }

    /// Remove the scratch now.
    ///
    /// # Errors
    /// A run or the directory could not be removed.
    pub(crate) fn close(mut self) -> io::Result<()> {
        self.readers.clear();
        match self.owned.as_mut() {
            Some((scratch, _)) => scratch.clear(),
            None => Ok(()),
        }
    }

    fn next_owned(&mut self) -> Option<io::Result<Record>> {
        if self.readers.is_empty() {
            let Some((k, v, _)) = self.memory.next() else {
                // Its slots, freed before they are released.
                self.memory = Vec::new().into_iter();
                self.memory_slots = 0;
                return None;
            };
            self.memory_bytes -= (k.len() + v.len()) as u64;
            return Some(Ok((k, v)));
        }
        let mut best: Option<usize> = None;
        for (i, h) in self.heads.iter().enumerate() {
            if let Some((k, _)) = h
                && best.is_none_or(|b| self.heads[b].as_ref().is_some_and(|(bk, _)| k < bk))
            {
                best = Some(i);
            }
        }
        let i = best?;
        let out = self.heads[i].take();
        let reader = self.readers[i]
            .as_mut()
            .expect("a run with a head is still read");
        match reader.next() {
            Ok(Some(next)) => self.heads[i] = Some(next),
            // Read to its end: its buffer goes now.
            Ok(None) => self.readers[i] = None,
            Err(e) => return Some(Err(e)),
        }
        out.map(Ok)
    }
}

#[cfg(test)]
#[path = "spill_tests.rs"]
mod tests;
