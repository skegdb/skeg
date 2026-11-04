// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! S3-FIFO cache - byte-budgeted RAM cache for hot keys.
//!
//! `F_NOCACHE` disables the OS page cache, so every uncached read hits the SSD.
//! This cache is the explicit replacement. S3-FIFO (Yang et al., SOSP 2023)
//! matches W-TinyLFU hit rates with three FIFO queues and no per-entry locks.
//!
//! The budget is **in bytes, strict**: an insert that would exceed the budget
//! evicts entries first, so `current_bytes` never crosses `budget_bytes`. A
//! count-based budget cannot bound RAM when value sizes vary (an embedding is
//! ~4 KB, a scalar a few bytes), which would break the project's RAM-frugal
//! goal.
//!
//! Three structures:
//!   - **Small** (`small`, ~10% of the budget): newcomers; one-hit wonders die.
//!   - **Main** (`main`, ~90%): survivors - entries touched >= 2x while in Small.
//!   - **Ghost** (`ghost`): fingerprints of recent evictions - a readmission hint.
//!
//! Each entry carries a 2-bit frequency counter (0..=3, saturating).
//!
//! The cache is **single-threaded per shard** - it lives behind the shard's
//! `RefCell`, never shared across threads - so no internal locking is needed.

use std::collections::VecDeque;

use ahash::{AHashMap, AHashSet};
use xxhash_rust::xxh3::xxh3_64;

/// Fixed per-entry bookkeeping charged to the budget, on top of key and value
/// bytes: the hashmap node, the token held in a queue (its key clone and its
/// generation), and the entry struct.
const ENTRY_OVERHEAD: usize = 64;

/// Ghost queue size, in fingerprints (8 bytes each -> ~512 KiB max).
const GHOST_CAPACITY: usize = 1 << 16;

/// Max consecutive under-share entries Main eviction will skip while looking for
/// an over-share victim, before falling back to plain FIFO. Bounds the fairness
/// cost per eviction and guarantees termination.
const MAX_FAIR_SKIPS: u32 = 16;

/// What an entry carries instead of its tenant's full id.
///
/// Four bytes, so it fits beside the other fields without growing the entry -
/// the eviction walk reads those in sequence. Handle `0` is the unscoped
/// tenant, always present and never interned, so the single-tenant path pays an
/// index and not a hash.
type TenantHandle = u32;

/// Per-tenant charged bytes, keyed by the WHOLE tenant id.
///
/// The id is a `u128` at the API and on disk, and a tenant's id comes from the
/// first sixteen bytes of its keys: two tenants whose names share their first
/// eight characters have the same low 64 bits. Keeping only those bits merged
/// such tenants in the accounting and in eviction fairness, which is a
/// multi-tenant boundary and not a rounding error. So the id is interned: the
/// map holds it whole, and an entry carries the handle.
struct TenantBytes {
    /// Whole id -> handle. The unscoped tenant is not in here.
    handles: AHashMap<u128, TenantHandle>,
    /// Handle -> `(whole id, bytes charged)`. Slot zero is the unscoped tenant.
    slots: Vec<(u128, usize)>,
    /// Handles whose tenant reached zero bytes. Nothing references them - zero
    /// bytes means no entry - so the next tenant can have them.
    free: Vec<TenantHandle>,
    /// How many slots hold more than nothing, for the fair-share target.
    active: usize,
}

impl TenantBytes {
    fn new() -> Self {
        Self {
            handles: AHashMap::new(),
            slots: vec![(0, 0)],
            free: Vec::new(),
            active: 0,
        }
    }

    /// The handle for `id`, interning it if this is the first time.
    fn handle_for(&mut self, id: u128) -> TenantHandle {
        if id == 0 {
            return 0;
        }
        if let Some(&handle) = self.handles.get(&id) {
            return handle;
        }
        let handle = match self.free.pop() {
            Some(reused) => {
                self.slots[reused as usize] = (id, 0);
                reused
            }
            None => {
                self.slots.push((id, 0));
                // A tenant is only here while it holds at least one entry, and
                // every entry costs at least `ENTRY_OVERHEAD`, so running out
                // of handles would take a cache of hundreds of gigabytes made
                // entirely of single-entry tenants.
                TenantHandle::try_from(self.slots.len() - 1)
                    .expect("one handle per tenant holding a cached entry")
            }
        };
        self.handles.insert(id, handle);
        handle
    }

    fn add(&mut self, handle: TenantHandle, bytes: usize) {
        let slot = &mut self.slots[handle as usize];
        let before = slot.1;
        slot.1 += bytes;
        if before == 0 && slot.1 > 0 {
            self.active += 1;
        }
    }

    /// Swap one charge for another on the same tenant.
    ///
    /// One step, `bytes - old + incoming`, because neither order of the two
    /// works here: adding first builds a total holding both charges at once,
    /// which near the top of the range is not a number; subtracting first takes
    /// the slot to zero and hands it back while an entry still points at it.
    /// The tenant holds something before and after, so nothing about its
    /// presence changes.
    fn replace(&mut self, handle: TenantHandle, old: usize, incoming: usize) {
        let slot = &mut self.slots[handle as usize];
        slot.1 = slot.1 - old + incoming;
    }

    fn sub(&mut self, handle: TenantHandle, bytes: usize) {
        let slot = &mut self.slots[handle as usize];
        slot.1 -= bytes;
        if slot.1 == 0 {
            self.active -= 1;
            // The unscoped tenant keeps its slot: it is not interned, so there
            // is nothing to free and handle zero always means the same thing.
            if handle != 0 {
                let id = slot.0;
                self.handles.remove(&id);
                self.free.push(handle);
            }
        }
    }

    fn bytes(&self, handle: TenantHandle) -> usize {
        self.slots[handle as usize].1
    }

    /// Bytes charged to the whole id, `0` for a tenant holding nothing.
    fn bytes_of(&self, id: u128) -> usize {
        if id == 0 {
            return self.slots[0].1;
        }
        self.handles
            .get(&id)
            .map_or(0, |&handle| self.slots[handle as usize].1)
    }

    /// Tenants holding something: the divisor of the fair share.
    fn active(&self) -> usize {
        self.active
    }

    /// Is any tenant over `target`? A freed slot holds nothing, so it cannot be.
    fn any_over(&self, target: usize) -> bool {
        self.slots.iter().any(|&(_, bytes)| bytes > target)
    }
}

/// A queue's claim on an entry: which key, and which incarnation of it.
///
/// The key alone is not an identity. A removed entry leaves its token behind -
/// the queues are drained by eviction, not by removal - and if the key is
/// inserted again, that token names a different entry with different bytes and
/// a different queue. The generation is what tells the two apart.
struct QueueRef {
    key: Vec<u8>,
    generation: u32,
}

/// What a token costs in memory: the struct and the key it owns.
const fn token_bytes(key_len: usize) -> usize {
    std::mem::size_of::<QueueRef>() + key_len
}

struct CacheEntry<V> {
    value: V,
    /// Bytes this entry charges against the budget.
    size: usize,
    freq: u8,
    in_small: bool,
    /// Which incarnation of the key this is. A token acts on this entry only if
    /// it carries the same number.
    ///
    /// A `u32`, so it fits in the padding the other fields already leave and
    /// the entry stays 8-aligned and 32 bytes - the eviction walk reads these
    /// in sequence. The range is not large enough to ignore, which is why
    /// reaching its end renumbers instead of wrapping silently.
    generation: u32,
    /// Which tenant is charged for this entry, as a handle into
    /// [`TenantBytes`]. A `u128` field here would force 16-byte struct
    /// alignment and roughly double `CacheEntry`, hurting eviction-walk
    /// locality; a truncated id would merge two tenants. The handle is neither.
    tenant: TenantHandle,
}

/// S3-FIFO cache mapping key bytes -> value `V`, bounded by a byte budget.
pub struct S3Fifo<V> {
    map: AHashMap<Vec<u8>, CacheEntry<V>>,
    small: VecDeque<QueueRef>,
    main: VecDeque<QueueRef>,
    ghost: VecDeque<u64>,
    ghost_set: AHashSet<u64>,
    /// Bytes charged per tenant, by whole id. Sums to `total_bytes`; a tenant
    /// that reaches zero stops being counted, so this tracks only tenants with
    /// live cache residency.
    tenants: TenantBytes,
    budget_bytes: usize,
    small_budget: usize,
    total_bytes: usize,
    small_bytes: usize,
    /// The next incarnation number to hand out. Never reused while any token
    /// carries it; see `compact_queues_renumbering`.
    next_generation: u32,
    /// What the queues are spending on tokens, live and stale together. Kept as
    /// the tokens move so that reading it costs nothing: a caller watching a
    /// churn does not want an O(queue) walk per sample.
    queue_bytes: usize,
    /// What the queues are spending on tokens that no longer name a live entry.
    ///
    /// Removal cannot reach into a queue - finding a token there is O(queue) and
    /// a store under churn would pay it per key - so the bytes are counted here
    /// instead, and the queues are rebuilt once the total is worth a walk. That
    /// is what bounds them without an eviction ever happening.
    stale_queue_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<V: Clone> S3Fifo<V> {
    /// Create a cache with a `budget_bytes` byte budget.
    ///
    /// # Panics
    ///
    /// Panics if `budget_bytes` is zero.
    #[must_use]
    pub fn new(budget_bytes: usize) -> Self {
        assert!(budget_bytes >= 1, "budget must be >= 1 byte");
        Self {
            map: AHashMap::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: AHashSet::new(),
            tenants: TenantBytes::new(),
            budget_bytes,
            small_budget: (budget_bytes / 10).max(1),
            total_bytes: 0,
            small_bytes: 0,
            next_generation: 1,
            queue_bytes: 0,
            stale_queue_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Would the cache still be inside its budget while holding
    /// `already + incoming` bytes?
    ///
    /// A sum that does not fit a machine word is not "inside": it is not a
    /// number the budget can be compared against at all. Saturating it instead
    /// answered "inside" whenever the budget was `usize::MAX`, and the update
    /// that followed overflowed - a panic in a debug build, and in a release
    /// build a total that wrapped around and no longer described the entries.
    ///
    /// One predicate for every path that makes room, so the fresh insert and
    /// the overwrite cannot come to different answers about the same sum.
    fn within_budget(&self, already: usize, incoming: usize) -> bool {
        already
            .checked_add(incoming)
            .is_some_and(|total| total <= self.budget_bytes)
    }

    /// Look up `key`. On a hit, bumps the entry's frequency counter.
    pub fn get(&mut self, key: &[u8]) -> Option<V> {
        if let Some(e) = self.map.get_mut(key) {
            e.freq = (e.freq + 1).min(3);
            self.hits += 1;
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::CacheHits);
            Some(e.value.clone())
        } else {
            self.misses += 1;
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::CacheMisses);
            None
        }
    }

    /// Insert or overwrite `key` -> `value` for the unscoped (single-tenant)
    /// default tenant `0`. `value_bytes` is the value's size, charged (with the
    /// key and a fixed overhead) against the budget.
    pub fn insert(&mut self, key: &[u8], value: V, value_bytes: usize) {
        self.insert_for(key, value, value_bytes, 0);
    }

    /// Insert or overwrite `key` -> `value`, charging the bytes to `tenant` for
    /// per-tenant accounting. Rewriting a key under a different tenant moves its
    /// charged bytes from the old tenant to the new one.
    pub fn insert_for(&mut self, key: &[u8], value: V, value_bytes: usize, tenant: u128) {
        // `value_bytes` comes from the caller, so the charge is computed with
        // checked arithmetic: a size that does not fit in a `usize` is not a
        // number the budget can be compared against, and it behaves like any
        // other entry too large to cache. Unchecked, it panicked in debug and
        // wrapped in release - which admitted an entry of impossible size.
        let Some(entry_size) = key
            .len()
            .checked_add(value_bytes)
            .and_then(|n| n.checked_add(ENTRY_OVERHEAD))
        else {
            self.remove(key);
            return;
        };

        // An entry that cannot fit on its own is not cached at all. There is
        // nothing to evict that would make room, and admitting it would put the
        // cache over the budget it exists to hold: the value is still in the
        // log, so a later read pays a miss and answers correctly.
        if entry_size > self.budget_bytes {
            self.remove(key);
            return;
        }
        if self.map.contains_key(key) {
            // Overwrite. The new size has to fit before it is published, so
            // room is made first - and if making room evicted this very entry,
            // the fresh-insert path below takes over.
            let old = self.map[key].size;
            // `old` is part of the total, so subtracting it first cannot
            // underflow; whether what remains plus the new size is inside the
            // budget is the one question `within_budget` answers.
            while !self.within_budget(self.total_bytes - old, entry_size) {
                if !self.evict_one() || !self.map.contains_key(key) {
                    break;
                }
            }
            // Room could not be made and the entry is still here: publishing
            // the new size would cross the budget, so the entry goes instead.
            // The value stays in the log, which is what answers the next read.
            if self.map.contains_key(key) && !self.within_budget(self.total_bytes - old, entry_size)
            {
                self.remove(key);
                return;
            }
            // Interned only now: making room can have evicted this tenant's
            // last entry, and a handle taken before that would name a slot the
            // eviction has since handed back.
            let tenant = self.tenants.handle_for(tenant);
            if let Some(e) = self.map.get_mut(key) {
                let old = e.size;
                let old_tenant = e.tenant;
                let was_small = e.in_small;
                e.value = value;
                e.size = entry_size;
                e.tenant = tenant;
                self.total_bytes = self.total_bytes - old + entry_size;
                if was_small {
                    self.small_bytes = self.small_bytes - old + entry_size;
                }
                // Comparing handles is comparing tenants: a slot is handed
                // back only when its tenant holds nothing, which cannot happen
                // while this entry is charged to it, so the same id still has
                // the same handle.
                if old_tenant == tenant {
                    // One charge takes the place of the other.
                    self.tenants.replace(tenant, old, entry_size);
                } else {
                    // Two tenants, so the new charge goes on before the old one
                    // comes off: the other way round would take the old slot to
                    // zero and hand it back while this entry still names it.
                    // No total holds both charges here - the receiving slot
                    // never held the old one - so there is nothing to overflow.
                    self.tenants.add(tenant, entry_size);
                    self.tenants.sub(old_tenant, old);
                }
                return;
            }
        }

        // Strict: evict until the new entry fits within the budget.
        while !self.within_budget(self.total_bytes, entry_size) && !self.map.is_empty() {
            if !self.evict_one() {
                break;
            }
        }
        // Nothing left to give and still no room. Unreachable while every live
        // entry is evictable, and checked anyway: no path may publish an entry
        // the budget does not have room for.
        if !self.within_budget(self.total_bytes, entry_size) {
            return;
        }

        let kh = xxh3_64(key);
        let in_small = !self.ghost_set.remove(&kh);
        // After the evictions, for the same reason as above.
        let tenant = self.tenants.handle_for(tenant);
        let generation = self.take_generation();
        let token = QueueRef {
            key: key.to_vec(),
            generation,
        };
        self.queue_bytes += token_bytes(key.len());
        if in_small {
            self.small.push_back(token);
            self.small_bytes += entry_size;
        } else {
            self.main.push_back(token);
        }
        self.map.insert(
            key.to_vec(),
            CacheEntry {
                value,
                size: entry_size,
                freq: 0,
                in_small,
                tenant,
                generation,
            },
        );
        self.total_bytes += entry_size;
        self.tenants.add(tenant, entry_size);
    }

    /// Hand out the next incarnation number.
    ///
    /// At the end of the range the queues are compacted and every live entry is
    /// renumbered from one, so a number in use is never handed out twice. Four
    /// billion inserts is a long-lived server rather than an impossibility,
    /// which is why this is handled and not merely documented.
    fn take_generation(&mut self) -> u32 {
        if self.next_generation == u32::MAX {
            self.compact_queues_renumbering();
        }
        let g = self.next_generation;
        self.next_generation += 1;
        g
    }

    /// Bytes currently charged to `tenant` (0 if the tenant holds nothing).
    #[must_use]
    pub fn charged_bytes(&self, tenant: u128) -> usize {
        self.tenants.bytes_of(tenant)
    }

    /// Equal fair-share target per active tenant: `budget / active_tenants`.
    fn share_target(&self) -> usize {
        self.budget_bytes / self.tenants.active().max(1)
    }

    /// Remove `key`. Returns `true` if it was cached.
    ///
    /// The token this entry left in a queue is not hunted down - that walk is
    /// O(queue) and a store under churn would pay it per key. Its bytes are
    /// counted as stale instead, and once enough of them have accumulated the
    /// queues are rebuilt in one pass.
    pub fn remove(&mut self, key: &[u8]) -> bool {
        if let Some(e) = self.map.remove(key) {
            self.total_bytes -= e.size;
            if e.in_small {
                self.small_bytes -= e.size;
            }
            self.tenants.sub(e.tenant, e.size);
            self.stale_queue_bytes += token_bytes(key.len());
            self.bound_queue_storage();
            true
        } else {
            false
        }
    }

    /// What the queues may spend on stale tokens before being rebuilt.
    ///
    /// A slice of the budget, never more than a mebibyte: the rebuild is
    /// O(queue), and tying its frequency to a byte figure is what makes the
    /// cost amortised rather than per-removal.
    ///
    /// The amortisation is in throughput, not in tail latency: one removal in
    /// every ceiling's worth pays a whole pass over the queues, which is as long
    /// as the live set. A cache holding millions of entries therefore has a
    /// removal that takes milliseconds where its neighbours take nanoseconds.
    /// Making that tail disappear would mean draining a few tokens per operation
    /// instead, which is a different design.
    fn max_stale_queue_bytes(&self) -> usize {
        (self.budget_bytes / 64).clamp(1, 1 << 20)
    }

    /// Rebuild the queues if their stale tokens are worth a walk.
    fn bound_queue_storage(&mut self) {
        if self.map.is_empty() {
            // Nothing in the queues can name a live entry, so none of it is
            // worth keeping - and a fresh deque releases the old capacity too.
            self.small = VecDeque::new();
            self.main = VecDeque::new();
            self.queue_bytes = 0;
            self.stale_queue_bytes = 0;
            return;
        }
        if self.stale_queue_bytes > self.max_stale_queue_bytes() {
            self.compact_queues();
        }
    }

    /// Drop every token that does not name a live entry, keeping the order of
    /// those that do.
    fn compact_queues(&mut self) {
        let map = &self.map;
        let keep = |token: &QueueRef, in_small: bool| {
            map.get(&token.key)
                .is_some_and(|e| e.generation == token.generation && e.in_small == in_small)
        };
        let small: VecDeque<QueueRef> = std::mem::take(&mut self.small)
            .into_iter()
            .filter(|t| keep(t, true))
            .collect();
        let main: VecDeque<QueueRef> = std::mem::take(&mut self.main)
            .into_iter()
            .filter(|t| keep(t, false))
            .collect();
        self.queue_bytes = small
            .iter()
            .chain(main.iter())
            .map(|t| token_bytes(t.key.len()))
            .sum();
        self.small = small;
        self.main = main;
        self.stale_queue_bytes = 0;
    }

    /// Compact, then renumber every live entry from one.
    ///
    /// Only for the end of the generation range. Compaction first, so that what
    /// is renumbered is exactly one token per live entry.
    fn compact_queues_renumbering(&mut self) {
        self.compact_queues();
        let mut next = 1u32;
        for token in self.small.iter_mut().chain(self.main.iter_mut()) {
            if let Some(e) = self.map.get_mut(&token.key) {
                e.generation = next;
                token.generation = next;
                next += 1;
            }
        }
        self.next_generation = next;
    }

    /// Number of cached entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// True if the cache holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Byte budget.
    #[must_use]
    pub fn budget(&self) -> usize {
        self.budget_bytes
    }

    /// Bytes currently charged to the budget (never exceeds `budget`).
    #[must_use]
    pub fn current_bytes(&self) -> usize {
        self.total_bytes
    }

    /// What the queues themselves cost: `(tokens held, bytes held, bytes of
    /// them stale, the ceiling those may reach)`.
    ///
    /// The entries' own bytes are [`Self::current_bytes`]; this is the
    /// structure around them, which the byte budget does not cover and which a
    /// store under churn would grow without limit if stale tokens had no
    /// ceiling. Read in O(1), so a gate
    /// can sample it per operation.
    #[must_use]
    pub fn queue_state(&self) -> (usize, usize, usize, usize) {
        (
            self.small.len() + self.main.len(),
            self.queue_bytes,
            self.stale_queue_bytes,
            self.max_stale_queue_bytes(),
        )
    }

    /// Number of entries evicted from the cache over its lifetime.
    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Fraction of lookups that hit, over the cache's lifetime.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let r = self.hits as f64 / total as f64;
            r
        }
    }

    // ── Eviction ──────────────────────────────────────────────────────────────

    /// Evict exactly one entry from the cache. `false` when there was nothing
    /// left to evict, so a caller making room stops instead of spinning.
    ///
    /// Small is asked first only while it is over its share of the budget, and
    /// Main after that. If Main has nothing to give, Small is asked again even
    /// under its share: the share decides WHERE the room comes from, and the
    /// budget decides THAT it has to come from somewhere. A store holding one
    /// small entry and nothing in Main would otherwise publish a large entry
    /// over the budget, having found nobody willing to make room.
    fn evict_one(&mut self) -> bool {
        if self.small_bytes >= self.small_budget && self.evict_from_small() {
            return true;
        }
        if self.evict_from_main() {
            return true;
        }
        self.evict_from_small()
    }

    /// Drain Small: promote touched entries to Main, evict the first cold one.
    /// Returns `true` if an entry was actually removed from the cache.
    fn evict_from_small(&mut self) -> bool {
        while let Some(token) = self.small.pop_front() {
            // A token acts only on the incarnation it named, and only while
            // that incarnation is still in this queue. Anything else is a
            // leftover: its bytes stop being stale because the token is gone.
            //
            // The generation is what does the work here. The queue match cannot
            // fire today - the only thing that moves an entry between queues is
            // the promotion below, which consumes the token it moves - and it is
            // kept for the change that moves an entry without consuming its
            // token, where the generation alone would not notice.
            let (freq, sz, tnt) = match self.map.get(&token.key) {
                Some(e) if e.generation == token.generation && e.in_small => {
                    (e.freq, e.size, e.tenant)
                }
                _ => {
                    self.forget_stale_token(&token);
                    continue;
                }
            };
            if freq > 1 {
                if let Some(e) = self.map.get_mut(&token.key) {
                    e.freq = 0;
                    e.in_small = false;
                }
                self.small_bytes -= sz;
                self.main.push_back(token);
            } else {
                let kh = xxh3_64(&token.key);
                self.queue_bytes -= token_bytes(token.key.len());
                self.map.remove(&token.key);
                self.total_bytes -= sz;
                self.small_bytes -= sz;
                self.tenants.sub(tnt, sz);
                self.ghost_push(kh);
                self.evictions += 1;
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::CacheEvictions);
                return true;
            }
        }
        false
    }

    /// A stale token has been popped and dropped: its bytes are no longer
    /// waiting to be reclaimed by a rebuild.
    fn forget_stale_token(&mut self, token: &QueueRef) {
        let bytes = token_bytes(token.key.len());
        self.stale_queue_bytes = self.stale_queue_bytes.saturating_sub(bytes);
        self.queue_bytes = self.queue_bytes.saturating_sub(bytes);
    }

    /// Evict from Main, giving touched entries a second chance, and (under real
    /// multi-tenancy) biasing the victim toward tenants over their fair share so
    /// a greedy tenant cannot evict a small tenant's hot set.
    fn evict_from_main(&mut self) -> bool {
        // Fairness engages only with >1 tenant AND when someone is over share;
        // single-tenant short-circuits (`over_exists == false`) to plain S3-FIFO.
        let (target, over_exists) = if self.tenants.active() <= 1 {
            (0, false)
        } else {
            let target = self.share_target();
            (target, self.tenants.any_over(target))
        };
        let mut skips = 0u32;
        while let Some(token) = self.main.pop_front() {
            let (freq, sz, tnt) = match self.map.get(&token.key) {
                Some(e) if e.generation == token.generation && !e.in_small => {
                    (e.freq, e.size, e.tenant)
                }
                _ => {
                    self.forget_stale_token(&token);
                    continue;
                }
            };
            if freq > 0 {
                if let Some(e) = self.map.get_mut(&token.key) {
                    e.freq -= 1;
                }
                self.main.push_back(token);
                continue;
            }
            // freq == 0: eviction candidate. Spare an under-share tenant while an
            // over-share one exists, up to MAX_FAIR_SKIPS, to hit the greedy one.
            if over_exists && skips < MAX_FAIR_SKIPS && self.tenants.bytes(tnt) <= target {
                self.main.push_back(token);
                skips += 1;
                continue;
            }
            self.queue_bytes -= token_bytes(token.key.len());
            self.map.remove(&token.key);
            self.total_bytes -= sz;
            self.tenants.sub(tnt, sz);
            self.evictions += 1;
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::CacheEvictions);
            return true;
        }
        false
    }

    fn ghost_push(&mut self, kh: u64) {
        if self.ghost_set.insert(kh) {
            self.ghost.push_back(kh);
        }
        while self.ghost.len() > GHOST_CAPACITY {
            if let Some(old) = self.ghost.pop_front() {
                self.ghost_set.remove(&old);
            }
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // A u32-valued entry costs key.len() + 4 + ENTRY_OVERHEAD bytes.
    // Most test keys are ~6-9 bytes, so an entry is ~74-77 bytes; budgets below
    // are sized in those units.
    const KIB: usize = 1024;

    /// A one-byte cache refuses every entry before it allocates for it: its
    /// heap is the unscoped tenant's slot, at its peak too, however many
    /// tenants write, read and remove. This thread's bytes, after the hash
    /// maps' process-wide seeds, which the first one made keeps for good.
    #[test]
    fn a_one_byte_cache_holds_its_tenant_slot_and_nothing_else() {
        use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
        drop(S3Fifo::<&[u8]>::new(1));
        let value = vec![7u8; 4 * KIB];
        let before = live_bytes();
        reset_peak();
        let mut c: S3Fifo<&[u8]> = S3Fifo::new(1);
        for i in 0..10_000u32 {
            let key = i.to_le_bytes();
            c.insert_for(&key, &value, value.len(), u128::from(i % 7));
            c.insert_for(&key, &value[..0], 0, 0);
            assert_eq!(c.get(&key), None);
            assert!(!c.remove(&key));
        }
        let slot = std::mem::size_of::<(u128, usize)>() as isize;
        assert_eq!(live_bytes() - before, slot);
        assert_eq!(peak_bytes() - before, slot);
        assert_eq!((c.len(), c.current_bytes(), c.evictions()), (0, 0, 0));
    }

    #[test]
    fn test_cache_hit_after_set() {
        let mut c: S3Fifo<u32> = S3Fifo::new(4 * KIB);
        c.insert(b"k", 42, 4);
        assert_eq!(c.get(b"k"), Some(42));
    }

    #[test]
    fn test_cache_miss_returns_none() {
        let mut c: S3Fifo<u32> = S3Fifo::new(4 * KIB);
        assert_eq!(c.get(b"ghost"), None);
    }

    #[test]
    fn test_cache_overwrite() {
        let mut c: S3Fifo<u32> = S3Fifo::new(4 * KIB);
        c.insert(b"k", 1, 4);
        let after_first = c.current_bytes();
        c.insert(b"k", 2, 4);
        assert_eq!(c.get(b"k"), Some(2));
        assert_eq!(c.len(), 1);
        assert_eq!(
            c.current_bytes(),
            after_first,
            "same-size overwrite must not grow the budget"
        );
    }

    #[test]
    fn test_cache_remove() {
        let mut c: S3Fifo<u32> = S3Fifo::new(4 * KIB);
        c.insert(b"k", 1, 4);
        assert!(c.remove(b"k"));
        assert_eq!(c.current_bytes(), 0, "remove must release bytes");
        assert!(!c.remove(b"k"));
        assert_eq!(c.get(b"k"), None);
    }

    #[test]
    fn test_strict_budget_never_exceeded() {
        // Strict eviction: current_bytes must never cross the budget.
        let budget = 8 * KIB;
        let mut c: S3Fifo<u32> = S3Fifo::new(budget);
        for i in 0u32..2000 {
            c.insert(format!("key{i}").as_bytes(), i, 4);
            assert!(
                c.current_bytes() <= budget,
                "budget exceeded at insert {i}: {} > {budget}",
                c.current_bytes()
            );
        }
    }

    #[test]
    fn test_eviction_counter() {
        let mut c: S3Fifo<u32> = S3Fifo::new(8 * KIB);
        assert_eq!(c.evictions(), 0);
        for i in 0u32..3000 {
            c.insert(format!("key{i}").as_bytes(), i, 4);
        }
        assert!(c.evictions() > 0, "inserting far past budget must evict");
    }

    #[test]
    fn test_value_size_affects_budget() {
        // A cache budgeted for a few large entries holds many more small ones.
        let budget = 64 * KIB;
        let mut big: S3Fifo<u8> = S3Fifo::new(budget);
        for i in 0u32..1000 {
            big.insert(format!("k{i}").as_bytes(), 0, 4096); // 4 KiB values
        }
        let big_count = big.len();

        let mut small: S3Fifo<u8> = S3Fifo::new(budget);
        for i in 0u32..1000 {
            small.insert(format!("k{i}").as_bytes(), 0, 8); // tiny values
        }
        assert!(
            small.len() > big_count * 4,
            "small values must pack denser: small={} big={big_count}",
            small.len()
        );
    }

    #[test]
    fn test_s3fifo_small_to_main_promotion() {
        // ~75-byte entries; an 8 KiB budget holds ~100, small ~10.
        let mut c: S3Fifo<u32> = S3Fifo::new(8 * KIB);
        c.insert(b"hot", 999, 4);
        for _ in 0..3 {
            assert_eq!(c.get(b"hot"), Some(999));
        }
        for i in 0u32..400 {
            c.insert(format!("cold{i}").as_bytes(), i, 4);
        }
        assert_eq!(
            c.get(b"hot"),
            Some(999),
            "a touched key must survive in Main"
        );
    }

    #[test]
    fn test_s3fifo_one_hit_wonder_evicted() {
        let mut c: S3Fifo<u32> = S3Fifo::new(8 * KIB);
        c.insert(b"cold_once", 1, 4);
        for i in 0u32..600 {
            c.insert(format!("flood{i}").as_bytes(), i, 4);
        }
        assert_eq!(
            c.get(b"cold_once"),
            None,
            "an untouched newcomer must be evicted"
        );
    }

    #[test]
    fn test_s3fifo_ghost_readmission() {
        let mut c: S3Fifo<u32> = S3Fifo::new(8 * KIB);
        c.insert(b"x", 1, 4);
        for i in 0u32..600 {
            c.insert(format!("f{i}").as_bytes(), i, 4);
        }
        assert_eq!(c.get(b"x"), None, "x should have been evicted");

        c.insert(b"x", 2, 4); // ghost hit routes x straight to Main
        for i in 0u32..40 {
            c.insert(format!("g{i}").as_bytes(), i, 4);
        }
        assert_eq!(
            c.get(b"x"),
            Some(2),
            "a ghost-readmitted key belongs in Main"
        );
    }

    #[test]
    fn test_hit_rate_tracking() {
        let mut c: S3Fifo<u32> = S3Fifo::new(4 * KIB);
        c.insert(b"k", 1, 4);
        let _ = c.get(b"k"); // hit
        let _ = c.get(b"miss"); // miss
        assert!((c.hit_rate() - 0.5).abs() < 1e-9);
    }

    // ── Hit-rate quality: skewed vs uniform ──────────────────────────────────

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn unit(&mut self) -> f64 {
            #[allow(clippy::cast_precision_loss)]
            let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            v
        }
    }

    /// Run `accesses` lookups against a cache budgeted for ~10% of the keyspace.
    /// A fraction `hot_prob` of accesses target a hot set of 5% of `keyspace`.
    fn run_workload(keyspace: u32, accesses: usize, hot_prob: f64, seed: u64) -> f64 {
        // 4-byte key + 4-byte value + overhead.
        let entry = 4 + 4 + ENTRY_OVERHEAD;
        let budget = (keyspace as usize / 10) * entry;
        let hot_set = (keyspace / 20).max(1);
        let mut c: S3Fifo<u32> = S3Fifo::new(budget);
        let mut rng = Rng(seed);
        for _ in 0..accesses {
            #[allow(clippy::cast_possible_truncation)]
            let id = if rng.unit() < hot_prob {
                (rng.next_u64() % u64::from(hot_set)) as u32
            } else {
                (rng.next_u64() % u64::from(keyspace)) as u32
            };
            let key = id.to_le_bytes();
            if c.get(&key).is_none() {
                c.insert(&key, id, 4);
            }
        }
        c.hit_rate()
    }

    #[test]
    fn test_hit_rate_zipf_like() {
        let hr = run_workload(10_000, 200_000, 0.90, 0x9E37_79B9);
        assert!(hr > 0.80, "skewed hit rate too low: {hr:.3}");
    }

    #[test]
    fn test_hit_rate_uniform() {
        let hr = run_workload(10_000, 200_000, 0.0, 0x1234_5678);
        assert!(hr < 0.20, "uniform hit rate implausibly high: {hr:.3}");
        let skewed = run_workload(10_000, 200_000, 0.90, 0x1234_5678);
        assert!(
            skewed > hr * 3.0,
            "skew {skewed:.3} should dominate uniform {hr:.3}"
        );
    }

    // ── Per-tenant byte accounting ────────────────────────────────────────────

    // Charged size of one u32-valued entry with the given key.
    fn entry_size(key: &[u8]) -> usize {
        key.len() + 4 + ENTRY_OVERHEAD
    }

    #[test]
    fn test_cache_entry_stays_compact() {
        // The tenant is a four-byte handle into `TenantBytes`, not the whole
        // id: a `u128` field would force 16-byte struct alignment and roughly
        // double the entry, hurting eviction-walk locality (see the cache
        // accounting bench). The generation shares the same padding.
        assert!(
            std::mem::size_of::<CacheEntry<u64>>() <= 32,
            "CacheEntry grew to {} bytes; keep what it carries per tenant small",
            std::mem::size_of::<CacheEntry<u64>>()
        );
    }

    #[test]
    fn test_per_tenant_charged_bytes() {
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        c.insert_for(b"a", 1, 4, 100);
        c.insert_for(b"b", 2, 4, 100);
        c.insert_for(b"c", 3, 4, 200);
        assert_eq!(c.charged_bytes(100), entry_size(b"a") + entry_size(b"b"));
        assert_eq!(c.charged_bytes(200), entry_size(b"c"));
        assert_eq!(c.charged_bytes(999), 0, "unknown tenant charges nothing");
        assert_eq!(
            c.charged_bytes(100) + c.charged_bytes(200),
            c.current_bytes()
        );
    }

    #[test]
    fn test_insert_defaults_tenant_zero() {
        let mut c: S3Fifo<u32> = S3Fifo::new(4 * KIB);
        c.insert(b"k", 1, 4);
        assert_eq!(
            c.charged_bytes(0),
            c.current_bytes(),
            "bare insert must charge tenant 0"
        );
    }

    #[test]
    fn test_per_tenant_invariant_under_eviction() {
        // Invariant: sum over tenants == current_bytes, held through eviction.
        let mut c: S3Fifo<u32> = S3Fifo::new(8 * KIB);
        for i in 0u32..3000 {
            let tenant = u128::from(i % 4);
            c.insert_for(format!("key{i}").as_bytes(), i, 4, tenant);
            let sum: usize = (0..4u128).map(|t| c.charged_bytes(t)).sum();
            assert_eq!(
                sum,
                c.current_bytes(),
                "per-tenant sum must equal total at insert {i}"
            );
        }
        assert!(c.evictions() > 0, "inserting past budget must evict");
    }

    #[test]
    fn test_per_tenant_remove_and_overwrite() {
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        c.insert_for(b"k", 1, 4, 7);
        let after = c.charged_bytes(7);
        c.insert_for(b"k", 2, 4, 7); // same-size overwrite, same tenant
        assert_eq!(c.charged_bytes(7), after, "same-size overwrite keeps bytes");
        assert!(c.remove(b"k"));
        assert_eq!(c.charged_bytes(7), 0, "remove releases per-tenant bytes");
        assert_eq!(c.current_bytes(), 0);
    }

    #[test]
    fn test_per_tenant_overwrite_reassigns_tenant() {
        // A key rewritten under a different tenant moves its bytes across.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        c.insert_for(b"k", 1, 4, 7);
        c.insert_for(b"k", 2, 4, 9);
        assert_eq!(c.charged_bytes(7), 0, "old tenant released");
        assert_eq!(c.charged_bytes(9), entry_size(b"k"), "new tenant charged");
        assert_eq!(c.charged_bytes(9), c.current_bytes());
    }

    #[test]
    fn tenant_accounting_does_not_alias_ids_with_equal_low_bits() {
        // Tenant ids are u128 on the public API and on disk. Two independently
        // authenticated tenants may therefore differ only above bit 63; cache
        // accounting and eviction fairness must still treat them separately.
        let low = 7u128;
        let high = (1u128 << 96) | low;
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);

        c.insert_for(b"low", 1, 4, low);
        c.insert_for(b"high", 2, 4, high);

        assert_eq!(c.charged_bytes(low), entry_size(b"low"));
        assert_eq!(c.charged_bytes(high), entry_size(b"high"));
        assert_eq!(
            c.charged_bytes(low) + c.charged_bytes(high),
            c.current_bytes()
        );
    }

    #[test]
    fn a_tenant_charged_again_after_its_last_entry_was_evicted_keeps_its_identity() {
        // Making room for an entry can evict the last entry of the very tenant
        // that entry belongs to. A tenant holding nothing is forgotten - that is
        // what keeps the table the size of the live tenants - so the charge that
        // follows has to name the tenant again, not the place it used to have.
        let entry = 1 + 4 + ENTRY_OVERHEAD;
        let mut c: S3Fifo<u32> = S3Fifo::new(entry * 2 + 2);
        c.insert_for(b"a", 1, 4, 7);
        c.insert_for(b"b", 2, 4, 9);
        assert_eq!(c.len(), 2);

        // `c` belongs to 7 as well, and there is only room for two: `a` is at
        // the front of the queue, so 7's only entry is what makes way.
        c.insert_for(b"c", 3, 4, 7);
        assert_eq!(c.get(b"a"), None, "the fixture needs 7's entry evicted");
        assert_eq!(c.get(b"c"), Some(3));
        assert_eq!(
            c.charged_bytes(7),
            entry,
            "the tenant must still be charged for the entry it now holds"
        );
        assert_eq!(c.charged_bytes(9), entry);
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn test_eviction_fairness_protects_small_tenant() {
        // Noisy neighbor: tenant 7 keeps a tiny hot set; tenant 9 floods a large
        // one. Both get promoted to Main. Fair eviction must keep tenant 7's set
        // resident (it is far under its fair share) instead of letting tenant 9's
        // flood evict it as plain FIFO would.
        let entry = 8 + 8 + ENTRY_OVERHEAD; // 8-byte key + u64 value + overhead
        let budget = 100 * entry;
        let mut c: S3Fifo<u64> = S3Fifo::new(budget);

        // Tenant 7: 5 keys, accessed repeatedly so they promote to Main.
        let hot: Vec<[u8; 8]> = (0..5u64).map(|i| (1_000_000 + i).to_le_bytes()).collect();
        for _ in 0..4 {
            for k in &hot {
                c.insert_for(k, 0, 8, 7);
                let _ = c.get(k);
                let _ = c.get(k);
            }
        }
        // Tenant 9: flood 500 keys, each touched twice -> also promoted, competing
        // in Main and forcing many evictions.
        for i in 0..500u64 {
            let k = i.to_le_bytes();
            c.insert_for(&k, 0, 8, 9);
            let _ = c.get(&k);
            let _ = c.get(&k);
        }

        let survived = hot.iter().filter(|k| c.get(k.as_slice()).is_some()).count();
        assert!(
            survived >= 4,
            "fair eviction must protect the small tenant's hot set: {survived}/5 survived"
        );
    }

    // ── The queues must be bounded, and a token must name one incarnation ─

    /// A queue token's key. Today a token is the key; the shape may change, and
    /// these two are where the tests say so.
    fn queue_key(token: &QueueRef) -> &[u8] {
        &token.key
    }

    fn queue_key_len(token: &QueueRef) -> usize {
        token.key.len()
    }

    /// The ceiling the queues' stale storage has to stay under, from the plan's
    /// formula: a slice of the budget, never more than a mebibyte.
    fn stale_ceiling(budget: usize) -> usize {
        (budget / 64).clamp(1, 1 << 20)
    }

    /// Every live entry must have exactly one token, in the queue it claims.
    fn assert_one_token_per_live_entry(c: &S3Fifo<u32>) {
        for (key, e) in &c.map {
            let (mine, theirs) = if e.in_small {
                (&c.small, &c.main)
            } else {
                (&c.main, &c.small)
            };
            assert_eq!(
                mine.iter()
                    .filter(|t| queue_key(t) == key.as_slice() && t.generation == e.generation)
                    .count(),
                1,
                "a live entry must have one token in the queue it claims"
            );
            assert_eq!(
                theirs
                    .iter()
                    .filter(|t| queue_key(t) == key.as_slice() && t.generation == e.generation)
                    .count(),
                0,
                "and none in the other one"
            );
        }
    }

    /// What the two queues spend holding their tokens, as the test can see it:
    /// each token owns its key, plus the token struct itself.
    fn queue_storage_bytes(c: &S3Fifo<u32>) -> usize {
        c.small
            .iter()
            .chain(c.main.iter())
            .map(|t| token_bytes(queue_key_len(t)))
            .sum()
    }

    /// Recompute every accounting field from the map alone and compare. The map
    /// is the authority; the counters are caches of it, and a cache that
    /// disagrees with its authority is what these tests are about.
    fn assert_accounting_matches_the_map(c: &S3Fifo<u32>) {
        let mut total = 0usize;
        let mut small = 0usize;
        let mut per_handle: AHashMap<TenantHandle, usize> = AHashMap::new();
        for e in c.map.values() {
            total += e.size;
            if e.in_small {
                small += e.size;
            }
            *per_handle.entry(e.tenant).or_insert(0) += e.size;
        }
        assert_eq!(c.total_bytes, total, "total_bytes against the map");
        assert_eq!(c.small_bytes, small, "small_bytes against the map");
        // Per tenant, recomputed from the map by handle, and then the whole id
        // read back through the public accessor: the handle must stand for one
        // id and the id for one handle, or two tenants share a total.
        assert_eq!(
            c.tenants.active(),
            per_handle.len(),
            "active tenants against the map"
        );
        for (&handle, &bytes) in &per_handle {
            assert_eq!(c.tenants.bytes(handle), bytes, "handle {handle}");
            let id = c.tenants.slots[handle as usize].0;
            assert_eq!(c.charged_bytes(id), bytes, "whole id {id}");
            if id != 0 {
                assert_eq!(
                    c.tenants.handles.get(&id).copied(),
                    Some(handle),
                    "the id must map back to its own handle"
                );
            }
        }
        for (index, &(id, bytes)) in c.tenants.slots.iter().enumerate() {
            let handle = TenantHandle::try_from(index).unwrap();
            assert_eq!(
                bytes,
                per_handle.get(&handle).copied().unwrap_or(0),
                "slot {index} (id {id}) holds bytes no live entry accounts for"
            );
            if bytes == 0 && index != 0 {
                assert!(
                    c.tenants.free.contains(&handle),
                    "an empty slot must be free for the next tenant"
                );
            }
        }
        assert!(
            c.total_bytes <= c.budget_bytes,
            "over budget: {} > {}",
            c.total_bytes,
            c.budget_bytes
        );
        assert!(
            c.stale_queue_bytes <= c.max_stale_queue_bytes(),
            "stale queue bytes {} over the ceiling {}",
            c.stale_queue_bytes,
            c.max_stale_queue_bytes()
        );
        // The O(1) figure a gate reads must agree with walking the queues.
        assert_eq!(
            c.queue_bytes,
            queue_storage_bytes(c),
            "queue_bytes against the queues themselves"
        );
        assert_one_token_per_live_entry(c);
    }

    #[test]
    fn remove_churn_releases_fifo_storage_when_the_map_is_empty() {
        // Insert and remove 100_000 distinct keys. The map ends empty, and so
        // must the queues: their storage cannot depend on an eviction that a
        // cache well under its budget never triggers.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        for i in 0..100_000u64 {
            let k = i.to_le_bytes();
            c.insert(&k, 1, 4);
            c.remove(&k);
        }
        assert_eq!(c.len(), 0);
        assert_eq!(c.current_bytes(), 0);
        assert_eq!(c.small.len(), 0, "Small still holds tokens");
        assert_eq!(c.main.len(), 0, "Main still holds tokens");
        assert_eq!(c.small.capacity(), 0, "Small still holds its storage");
        assert_eq!(c.main.capacity(), 0, "Main still holds its storage");
    }

    #[test]
    fn remove_churn_with_a_small_live_set_keeps_stale_queue_bytes_bounded() {
        // A live set of 64 keys and 100_000 invalidations around it. The live
        // bytes stay far under budget, so nothing forces an eviction: the bound
        // has to come from the invalidation path itself.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        for i in 0..64u64 {
            c.insert(&i.to_le_bytes(), 1, 4);
        }
        let live_storage = queue_storage_bytes(&c);
        let ceiling = live_storage + stale_ceiling(c.budget());
        for i in 0..100_000u64 {
            let k = (1_000_000 + i).to_le_bytes();
            c.insert(&k, 1, 4);
            c.remove(&k);
            if i % 1_000 == 0 {
                assert!(
                    queue_storage_bytes(&c) <= ceiling,
                    "queue storage {} over the ceiling {ceiling} after {i} cycles",
                    queue_storage_bytes(&c)
                );
                assert_eq!(
                    c.tenants.slots.iter().map(|&(_, b)| b).sum::<usize>(),
                    c.current_bytes(),
                    "per-tenant bytes must sum to the total"
                );
            }
        }
        assert_eq!(c.len(), 64);
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn a_stale_small_token_cannot_act_on_the_reinserted_main_entry() {
        // K is inserted, removed, inserted again and touched twice, so the
        // living K belongs in Main. The token the first incarnation left in
        // Small names a key that exists again: acting on it moves bytes that
        // were never counted for this entry, and can evict it outright.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        c.insert(b"subject", 1, 4);
        c.remove(b"subject");
        c.insert(b"subject", 2, 4);
        let _ = c.get(b"subject");
        let _ = c.get(b"subject");
        c.evict_from_small();
        c.evict_from_small();

        assert_eq!(
            c.get(b"subject"),
            Some(2),
            "the living entry is the new one"
        );
        assert_eq!(
            c.main.iter().filter(|t| queue_key(t) == b"subject").count(),
            1,
            "one copy of K in Main"
        );
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn a_stale_token_does_not_take_the_turn_of_another_entry() {
        // The contract is that a token of a past incarnation cannot ACT on the
        // present one, and the counters surviving is not the same thing. Here
        // the stale token of K sits at the front of Small while K's new
        // incarnation sits at the back, behind A and B. Acting on the stale
        // token evicts K - which is not its turn - and spares A, whose turn it
        // was. Matching the queue alone does not catch this: the entry really
        // is in Small. Only its number says the token is not about it.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        // A resident first, so removing K does not empty the map: an empty map
        // has nothing for a token to act on and the queues are dropped whole.
        c.insert(b"first", 9, 4);
        c.insert(b"subject", 1, 4);
        c.remove(b"subject");
        c.insert(b"a", 10, 4);
        c.insert(b"b", 11, 4);
        c.insert(b"subject", 2, 4);
        assert_eq!(
            c.small
                .iter()
                .filter(|t| queue_key(t) == b"subject")
                .count(),
            2,
            "the fixture needs the stale token still in Small"
        );

        // Small is [first, K(stale), a, b, K]. The first eviction takes
        // `first`, whose turn it is. The second reaches the stale token.
        assert!(c.evict_from_small(), "the front of the queue goes first");
        assert_eq!(c.get(b"first"), None);
        assert!(
            c.evict_from_small(),
            "and then the next one whose turn it is"
        );
        assert_eq!(c.get(b"a"), None, "A's turn came and A was evicted");
        assert_eq!(
            c.get(b"subject"),
            Some(2),
            "K was at the back of the queue: a token from its past life must \
             not have brought its eviction forward"
        );
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn a_stale_main_token_cannot_evict_the_reinserted_small_entry() {
        // K is promoted into Main, removed, then inserted again - the new
        // incarnation starts in Small. Draining Main must ignore the old token
        // instead of evicting an entry that now lives elsewhere.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        c.insert(b"subject", 1, 4);
        let _ = c.get(b"subject");
        let _ = c.get(b"subject");
        c.evict_from_small();
        assert!(!c.map[b"subject".as_slice()].in_small, "K is in Main");

        c.remove(b"subject");
        c.insert(b"subject", 2, 4);
        assert!(
            c.map[b"subject".as_slice()].in_small,
            "the new K starts in Small"
        );
        c.evict_from_main();

        assert_eq!(c.get(b"subject"), Some(2), "the new entry survived");
        assert!(
            c.map[b"subject".as_slice()].in_small,
            "and is still in Small"
        );
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn generation_exhaustion_renumbers_only_live_tokens_before_reuse() {
        // Exercise the otherwise four-billion-operation boundary directly.
        // A stale token must be removed before live entries are renumbered, and
        // the inserted entry must receive a number distinct from every survivor.
        let mut c: S3Fifo<u32> = S3Fifo::new(64 * KIB);
        c.insert(b"stale", 1, 4);
        c.insert(b"live", 2, 4);
        assert!(c.remove(b"stale"));
        c.next_generation = u32::MAX;

        c.insert(b"new", 3, 4);

        assert!(
            c.small.iter().all(|t| queue_key(t) != b"stale"),
            "compaction at exhaustion must drop stale tokens"
        );
        assert_ne!(
            c.map[b"live".as_slice()].generation,
            c.map[b"new".as_slice()].generation
        );
        assert_ne!(c.next_generation, 0, "the generation must not wrap");
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn an_entry_larger_than_the_budget_is_not_cached() {
        // Nothing to evict and no room: the entry must be refused, not admitted
        // over the budget. The value is still in the log, so a later read pays a
        // miss and nothing is lost.
        let mut c: S3Fifo<u32> = S3Fifo::new(128);
        let key = b"k";
        let value_bytes = 129 - key.len() - ENTRY_OVERHEAD;
        c.insert(key, 7, value_bytes);
        assert_eq!(c.get(key), None, "an entry that cannot fit is not cached");
        assert_eq!(c.len(), 0);
        assert_eq!(c.current_bytes(), 0);
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn an_unrepresentable_entry_size_is_not_cached_or_allowed_to_panic() {
        // `value_bytes` is supplied through the public API. Its sum with the
        // key and overhead can exceed usize even though no allocation of that
        // size is attempted; that still has to behave like any other entry
        // larger than the budget in debug and release builds.
        let mut c: S3Fifo<u32> = S3Fifo::new(128);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.insert(b"k", 7, usize::MAX);
        }));

        assert!(result.is_ok(), "size accounting must not overflow or panic");
        assert_eq!(c.get(b"k"), None);
        assert_eq!(c.len(), 0);
        assert_eq!(c.current_bytes(), 0);
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn accumulated_entry_sizes_cannot_overflow_at_the_maximum_budget() {
        // Every individual charge is representable, but their mathematical
        // sum is not. `value_bytes` is logical accounting supplied by the
        // public API, so this boundary needs no enormous allocation to reach.
        // Saturating the fit check to `usize::MAX` is insufficient when the
        // budget itself is `usize::MAX`: the following update must make room,
        // not overflow in debug or wrap the authoritative total in release.
        let mut c: S3Fifo<u8> = S3Fifo::new(usize::MAX);
        let half = usize::MAX / 2;
        let half_value = half - 1 - ENTRY_OVERHEAD;
        c.insert(b"a", 1, half_value);
        c.insert(b"b", 2, half_value);
        assert_eq!(c.current_bytes(), half * 2);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.insert(b"c", 3, 1);
        }));

        assert!(result.is_ok(), "the accumulated charge must not overflow");
        let live_total = c
            .map
            .values()
            .try_fold(0usize, |sum, entry| sum.checked_add(entry.size));
        assert_eq!(live_total, Some(c.current_bytes()));
        assert!(c.current_bytes() <= c.budget());
    }

    #[test]
    fn a_fresh_insert_at_the_maximum_budget_makes_room_instead_of_refusing() {
        // Not overflowing is half the contract: the entry must also be cached.
        // A sum that is not representable means "does not fit", and what a
        // cache does when something does not fit is evict - the same as at any
        // ordinary budget. Answering "it fits" by saturating and then refusing
        // the entry would be arithmetically safe and functionally wrong: a
        // cache near a maximal budget would stop caching.
        let mut c: S3Fifo<u8> = S3Fifo::new(usize::MAX);
        let half = usize::MAX / 2;
        let half_value = half - 1 - ENTRY_OVERHEAD;
        c.insert(b"a", 1, half_value);
        c.insert(b"b", 2, half_value);

        c.insert(b"c", 3, 1);

        assert_eq!(c.get(b"c"), Some(3), "the newcomer is cached");
        assert_eq!(c.get(b"a"), None, "the front of the queue made the room");
        assert_eq!(c.get(b"b"), Some(2), "and nothing more than needed went");
        assert!(c.current_bytes() <= c.budget());
    }

    #[test]
    fn growing_overwrite_cannot_overflow_at_the_maximum_budget() {
        // The overwrite path subtracts the old charge before adding the new
        // one, but the remaining total plus the replacement can still exceed
        // `usize::MAX`. It must evict another entry before publication just as
        // it does when the mathematical total exceeds an ordinary budget.
        let mut c: S3Fifo<u8> = S3Fifo::new(usize::MAX);
        let half = usize::MAX / 2;
        let half_value = half - 1 - ENTRY_OVERHEAD;
        c.insert(b"a", 1, half_value);
        c.insert(b"b", 2, half_value);
        let grown_value = half_value + 100;

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.insert(b"a", 3, grown_value);
        }));

        assert!(result.is_ok(), "the replacement charge must not overflow");
        assert_eq!(c.get(b"a"), Some(3));
        let live_total = c
            .map
            .values()
            .try_fold(0usize, |sum, entry| sum.checked_add(entry.size));
        assert_eq!(live_total, Some(c.current_bytes()));
        assert!(c.current_bytes() <= c.budget());
    }

    #[test]
    fn same_tenant_overwrite_cannot_overflow_while_replacing_its_charge() {
        // Adding the complete replacement before subtracting the old charge
        // protects handle lifetime, but can overflow transiently even when the
        // final tenant total is unchanged and fits the cache. Logical sizes on
        // the public API make the boundary reachable without large allocations.
        let mut c: S3Fifo<u8> = S3Fifo::new(usize::MAX);
        let half = usize::MAX / 2;
        let half_value = half - 1 - ENTRY_OVERHEAD;
        c.insert_for(b"a", 1, half_value, 7);
        c.insert_for(b"b", 2, half_value, 7);
        assert_eq!(c.charged_bytes(7), half * 2);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.insert_for(b"a", 3, half_value, 7);
        }));

        assert!(
            result.is_ok(),
            "replacing one charge must not overflow an intermediate total"
        );
        assert_eq!(c.get(b"a"), Some(3));
        assert_eq!(c.charged_bytes(7), c.current_bytes());
        assert_eq!(c.current_bytes(), half * 2);
    }

    #[test]
    fn a_large_entry_evicts_from_small_when_main_has_nothing_to_give() {
        // Eviction prefers Small only while Small is over its tenth of the
        // budget, and falls to Main otherwise. With everything in Small and
        // Main empty, a big entry found neither willing to give: the loop that
        // makes room gave up and the entry was published over the budget.
        // The budget is not negotiable, so Small gives even under its share.
        let mut c: S3Fifo<u32> = S3Fifo::new(1000);
        c.insert(b"a", 1, 4); // 69 bytes, under the 100-byte Small share
        assert_eq!(c.len(), 1);

        c.insert(b"big", 2, 900); // 967 bytes: fits alone, not beside `a`
        assert!(
            c.current_bytes() <= c.budget(),
            "budget crossed: {} > {}",
            c.current_bytes(),
            c.budget()
        );
        assert_eq!(
            c.get(b"big"),
            Some(2),
            "the entry that fits alone is cached"
        );
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn a_growing_overwrite_makes_room_before_publication() {
        // Two residents, then the first grows to a size that fits alone but not
        // beside the second. Growing in place without making room is how the
        // budget was crossed.
        let entry = |value_bytes: usize| 1 + value_bytes + ENTRY_OVERHEAD;
        let mut c: S3Fifo<u32> = S3Fifo::new(entry(4) + entry(40) + 8);
        c.insert(b"a", 1, 4);
        c.insert(b"b", 2, 4);
        assert_eq!(c.len(), 2);

        c.insert(b"a", 3, 40);
        assert_eq!(c.get(b"a"), Some(3), "the overwrite is visible");
        assert!(
            c.current_bytes() <= c.budget(),
            "budget crossed: {} > {}",
            c.current_bytes(),
            c.budget()
        );
        assert_accounting_matches_the_map(&c);

        // And when the new size cannot fit at all, the old value must not stay
        // behind as an answer to a read.
        let too_big = c.budget() * 2;
        c.insert(b"a", 4, too_big);
        assert_eq!(
            c.get(b"a"),
            None,
            "a refused overwrite leaves no stale value"
        );
        assert_accounting_matches_the_map(&c);
    }

    #[test]
    fn random_churn_preserves_every_internal_accounting_invariant() {
        // A fixed sequence, so a failure is reproducible: 100_000 operations
        // over 256 keys and four tenants, with the accounting recomputed from
        // the map after every one of them.
        let mut c: S3Fifo<u32> = S3Fifo::new(8 * KIB);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..100_000 {
            let r = next();
            let key = (r % 256).to_le_bytes();
            let tenant = u128::from((r >> 8) % 4);
            match (r >> 16) % 4 {
                0 => c.insert_for(&key, 1, (r >> 24) as usize % 96, tenant),
                1 => c.insert_for(&key, 2, 4, tenant),
                2 => {
                    let _ = c.get(&key);
                }
                _ => {
                    c.remove(&key);
                }
            }
            assert_accounting_matches_the_map(&c);
        }
    }
}
