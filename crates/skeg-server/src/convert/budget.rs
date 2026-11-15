// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Conversion memory: one budget for the run.
//!
//! Charge before the bytes exist (read, alloc, decode); held as long as they
//! live. The engine promises on the same governor, so the two never take the
//! same room. What the engine holds outside its promises is charged up front
//! as its floor.
//!
//! Logical accounting only: allocator and kernel are measured apart.

use std::sync::Arc;

use crate::memory::{Headroom, MemoryGovernor, MemoryRejected, MemoryReservation, MemorySource};

/// The budget when the operator gives none.
pub const DEFAULT_BUDGET: u64 = 1 << 30;

/// The process query cache of a conversion's own process: none. A conversion
/// queries nothing and its verification reads each row once, so a row cache
/// would only hold memory the budget charges; with none, the engine makes no
/// cache and the floor charges none (`classify::query_cache_bound` reads it).
pub const CONVERSION_QUERY_CACHE_BYTES: u64 = 0;

/// The step a destination index's promise moves by in a conversion's own
/// process (`shard::install_promise_step`): at the engine's megabyte, every
/// index would keep that much of the budget on every shard, whatever it
/// holds.
pub const CONVERSION_PROMISE_STEP: u64 = 64 << 10;

/// What a refusal names: a charge's literal, which allocates nothing, or a
/// text made for the refusal.
pub type What = std::borrow::Cow<'static, str>;

/// Where a table's hold leaves its refusal.
pub(crate) type TableRefusal = Arc<parking_lot::Mutex<Option<Refusal>>>;

/// Why a conversion did not take memory it asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    Exceeds {
        what: What,
        requested: u64,
        reserved: u64,
        cap: u64,
    },
    Overflow {
        what: What,
    },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exceeds {
                what,
                requested,
                reserved,
                cap,
            } => write!(
                f,
                "memory budget: {what} needs {requested} bytes, {reserved} of the {cap} allowed are already held"
            ),
            Self::Overflow { what } => write!(f, "memory budget: the size of {what} overflows"),
        }
    }
}

impl std::error::Error for Refusal {}

/// No platform reading: the cap is the whole budget, whatever the machine.
#[derive(Debug)]
struct Fixed;

impl MemorySource for Fixed {
    fn headroom(&self) -> Headroom {
        Headroom::Unlimited
    }
}

/// The run's memory: a fixed cap, nothing read from the platform.
#[derive(Debug)]
pub struct Budget {
    governor: Arc<MemoryGovernor>,
    cap: u64,
    #[cfg(test)]
    asks: Arc<Asks>,
}

/// Every ask for credit a budget and its charges make, counted: the one at
/// `refuse` refused whatever room is left.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct Asks {
    pub seen: std::sync::atomic::AtomicU64,
    pub refuse: std::sync::atomic::AtomicU64,
}

#[cfg(test)]
impl Asks {
    fn refused(
        &self,
        what: &'static str,
        requested: u64,
        reserved: u64,
        cap: u64,
    ) -> Result<(), Refusal> {
        use std::sync::atomic::Ordering;
        if self.seen.fetch_add(1, Ordering::AcqRel) == self.refuse.load(Ordering::Acquire) {
            return Err(Refusal::Exceeds {
                what: what.into(),
                requested,
                reserved,
                cap,
            });
        }
        Ok(())
    }
}

/// Bytes the run holds for one purpose, released when dropped.
#[derive(Debug)]
pub struct Charge {
    /// A literal: naming a charge allocates nothing outside it.
    what: &'static str,
    reservation: MemoryReservation,
    cap: u64,
    #[cfg(test)]
    asks: Arc<Asks>,
}

fn refusal(what: &'static str, cap: u64, rejected: MemoryRejected) -> Refusal {
    match rejected {
        MemoryRejected::NoHeadroom {
            reserved,
            requested,
            ..
        } => Refusal::Exceeds {
            what: what.into(),
            requested,
            reserved,
            cap,
        },
        MemoryRejected::ArithmeticOverflow { .. } | MemoryRejected::Unknown => {
            Refusal::Overflow { what: what.into() }
        }
    }
}

impl Budget {
    /// # Errors
    /// A cap of zero.
    pub fn new(cap: u64) -> Result<Arc<Self>, String> {
        if cap == 0 {
            return Err("a memory budget of zero bytes admits nothing".to_owned());
        }
        let governor = Arc::new(MemoryGovernor::new(Arc::new(Fixed), Some(cap), Some(0))?);
        Ok(Arc::new(Self {
            governor,
            cap,
            #[cfg(test)]
            asks: Arc::new(Asks {
                seen: 0.into(),
                refuse: u64::MAX.into(),
            }),
        }))
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    /// The authority the engine opened for the run promises on.
    pub fn governor(&self) -> Arc<MemoryGovernor> {
        Arc::clone(&self.governor)
    }

    /// What the run holds of its cap now.
    pub fn reserved(&self) -> u64 {
        self.governor.reserved_bytes()
    }

    #[cfg(test)]
    pub fn peak(&self) -> u64 {
        self.governor.peak_reserved_bytes()
    }

    /// The asks for credit counted so far, and the one to refuse.
    #[cfg(test)]
    pub(crate) fn asks(&self) -> &Asks {
        &self.asks
    }

    /// # Errors
    /// The cap would be passed.
    pub fn charge(&self, what: &'static str, bytes: u64) -> Result<Charge, Refusal> {
        #[cfg(test)]
        self.asks.refused(what, bytes, self.reserved(), self.cap)?;
        let reservation = self
            .governor
            .try_reserve(bytes)
            .map_err(|e| refusal(what, self.cap, e))?;
        Ok(Charge {
            what,
            reservation,
            cap: self.cap,
            #[cfg(test)]
            asks: Arc::clone(&self.asks),
        })
    }

    /// A disk counter whose table is charged here as it grows, named `what`,
    /// its credit kept by the counter and gone with it; and where a refusal
    /// is left, for an open that reports the error as text. A write answers
    /// with the governor's rejection.
    pub(crate) fn held_table(
        &self,
        what: &'static str,
    ) -> (skeg_core::SharedTenantDisk, TableRefusal) {
        let refused = TableRefusal::default();
        let (governor, cap, left) = (self.governor(), self.cap, Arc::clone(&refused));
        let mut held: Option<MemoryReservation> = None;
        let disk = skeg_core::vlog::new_shared_disk_held(Box::new(move |bytes| {
            let made = match held.as_mut() {
                Some(held) => held.resize(bytes),
                None => governor
                    .try_reserve(bytes)
                    .map(|credit| held = Some(credit)),
            };
            made.map_err(|why| {
                *left.lock() = Some(refusal(what, cap, why));
                std::io::Error::new(std::io::ErrorKind::OutOfMemory, why)
            })
        }));
        (disk, refused)
    }

    /// Charge a checked size. `None` is an overflow, refused by name.
    ///
    /// # Errors
    /// Overflow, or over the cap.
    pub fn charge_size(&self, what: &'static str, bytes: Option<u64>) -> Result<Charge, Refusal> {
        match bytes {
            Some(bytes) => self.charge(what, bytes),
            None => Err(Refusal::Overflow { what: what.into() }),
        }
    }
}

impl Charge {
    pub fn bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    /// # Errors
    /// Growth past the cap; the charge keeps its size.
    pub fn resize(&mut self, bytes: u64) -> Result<(), Refusal> {
        #[cfg(test)]
        if bytes > self.bytes() {
            self.asks
                .refused(self.what, bytes - self.bytes(), 0, self.cap)?;
        }
        self.reservation
            .resize(bytes)
            .map_err(|e| refusal(self.what, self.cap, e))
    }

    /// Merge `other` into this charge, no release in between.
    ///
    /// # Panics
    /// `other` is another budget's.
    pub fn absorb(&mut self, other: Self) {
        assert!(
            self.reservation.merge(other.reservation).is_ok(),
            "a charge of another budget"
        );
    }

    /// The whole charge, for a holder outside the converter: the engine's
    /// request that carries the buffers it covers.
    #[must_use]
    pub fn into_reservation(self) -> MemoryReservation {
        self.reservation
    }

    /// Hand `bytes` of this charge to whoever now holds the buffer they
    /// cover; `None` if this charge holds less.
    #[must_use]
    #[cfg(test)]
    pub fn transfer(&mut self, what: &'static str, bytes: u64) -> Option<Self> {
        let reservation = self.reservation.split(bytes)?;
        Some(Self {
            what,
            reservation,
            cap: self.cap,
            #[cfg(test)]
            asks: Arc::clone(&self.asks),
        })
    }
}

/// `rows` vectors of `dim` f32.
#[must_use]
#[cfg(test)]
pub fn rows_bytes(rows: u64, dim: u32) -> Option<u64> {
    rows.checked_mul(u64::from(dim))?.checked_mul(4)
}

/// One slot of the index table: the key's `Vec` and its entry.
const SLOT: u64 = 40;
/// The control bytes hashbrown keeps past the slots: one group, the widest
/// of the supported targets (16 with SSE2, 8 with NEON).
const GROUP: u64 = 16;

/// Buckets of a table that holds `n` without growing: hashbrown's rule.
fn buckets(n: u64) -> Option<u64> {
    if n < 4 {
        return Some(4);
    }
    if n < 8 {
        return Some(8);
    }
    (n.checked_mul(8)? / 7).checked_next_power_of_two()
}

fn table(buckets: u64) -> Option<u64> {
    buckets.checked_mul(SLOT + 1)?.checked_add(GROUP)
}

/// An upper bound on the heap of a value-log key index of `keys` keys whose
/// lengths sum to `key_bytes`, growth included.
///
/// Every builder of the index (writes, recovery's winners, a snapshot's
/// entries) grows it one insertion at a time and moves in keys whose
/// capacity is their length. Its last growth holds the new table and the one
/// it replaces at once, and with the longest keys inserted first, all the
/// key bytes: the bound is reached. An empty index allocates nothing, and
/// its first table replaces none.
#[must_use]
pub fn key_index_bytes(keys: u64, key_bytes: u64) -> Option<u64> {
    if keys == 0 {
        return Some(key_bytes);
    }
    let b = buckets(keys)?;
    let replaced = if b > 4 { table(b / 2)? } else { 0 };
    table(b)?.checked_add(replaced)?.checked_add(key_bytes)
}

/// What the engine opened for a conversion holds outside its own promises,
/// besides the key index of each shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Floor {
    pub shards: u64,
    /// 0 for a conversion: a converting store's value cache keeps nothing
    /// (`CONVERSION_VALUE_CACHE`), and what the empty cache holds is inside
    /// the store's own structures, paid by `open_destination`'s resident
    /// charge for each shard until the shard has exited.
    pub value_cache_per_shard: u64,
    pub segments: u64,
    /// What the destination's row caches can hold of the process query
    /// cache: every row's table slot and cached row, capped at the process
    /// limit (`classify::query_cache_bound`).
    pub query_cache_process: u64,
}

/// One shard's key index: its keys and their bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyTable {
    pub keys: u64,
    pub key_bytes: u64,
}

impl KeyTable {
    /// One key of `len` bytes more; `None`, the table unchanged, past a u64.
    pub fn add(&mut self, len: u64) -> Option<()> {
        let keys = self.keys.checked_add(1)?;
        let key_bytes = self.key_bytes.checked_add(len)?;
        *self = Self { keys, key_bytes };
        Some(())
    }
}

/// Segments a destination of `shards` shards can make for these rows: per
/// index, two per shard plus a run per full flush. `None` on overflow.
#[must_use]
pub fn segments(shards: u64, rows: impl IntoIterator<Item = u64>) -> Option<u64> {
    let flush = crate::shard::CONVERSION_FLUSH_ROWS as u64;
    let mut segments = 0u64;
    for r in rows {
        segments = segments.checked_add(shards.checked_mul(2)?.checked_add(r / flush)?)?;
    }
    Some(segments)
}

/// The conversion runtime's workers.
pub(crate) const CONVERT_WORKERS: usize = 2;
/// The conversion runtime's blocking threads: its verify, and the worker a
/// writer hands over while it blocks on its replay.
pub(crate) const CONVERT_BLOCKING: usize = 2;
/// The shared committer's thread and the blocking threads it was seen to
/// keep: process-wide and shared with serving, so declared, not capped here.
#[cfg(test)]
const COMMITTER_THREADS: usize = 3;

/// The threads a conversion of `n_shards` shards runs beside its caller:
/// the thread its runtime runs on, the runtime's workers and blocking
/// threads, a writer's replay thread, and per shard its thread and its
/// blocking threads, with the shared committer's; and its flushes, one at a
/// time: the build's own pool (a quarter of the cores, as the engine sizes
/// it while serving) and the process's pool (a thread per core), which the
/// new run's reopen encodes on. `None` on overflow.
#[cfg(test)]
pub(crate) fn conversion_threads(n_shards: usize) -> Option<usize> {
    let per_shard = 1usize.checked_add(crate::shard::SHARD_IO_CONVERTING)?;
    let cores = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let flush = cores.checked_add((cores / 4).max(1))?;
    (1 + CONVERT_WORKERS + CONVERT_BLOCKING + 1 + COMMITTER_THREADS + flush)
        .checked_add(n_shards.checked_mul(per_shard)?)
}

#[must_use]
pub fn floor_bytes(f: &Floor, tables: &[KeyTable]) -> Option<u64> {
    // A table per shard, each rounded up on its own.
    let mut indexes = 0u64;
    for t in tables {
        indexes = indexes.checked_add(key_index_bytes(t.keys, t.key_bytes)?)?;
    }
    f.shards
        .checked_mul(f.value_cache_per_shard)?
        .checked_add(indexes)?
        .checked_add(if f.segments == 0 {
            0
        } else {
            f.query_cache_process
        })
}

#[cfg(test)]
pub(crate) fn test_budget() -> Arc<Budget> {
    Budget::new(DEFAULT_BUDGET).expect("a non-zero budget")
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
