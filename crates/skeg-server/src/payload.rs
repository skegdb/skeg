// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Typed payload fields, the per-vindex payload index, and the filter AST that
//! turns a `SKEG.VSEARCH ... FILTER` clause into the set of matching vector ids.
//!
//! Pure and synchronous: the shard owns one [`PayloadIndex`] per vindex, feeds it
//! the fields parsed from a VSET payload, and queries it on a filtered VSEARCH.
//! The blob itself is still stored verbatim (see `shard::payload_key`) for
//! WITHPAYLOAD return; this module only derives the searchable index from it.
//!
//! Grammar: keyword and i64 fields; predicates `=`, `IN (...)`, the ranges
//! `>=`, `>`, `<=`, `<`, `BETWEEN a AND b`, and `field EXISTS`; combined with
//! `AND`, `OR`, `NOT` and parentheses. Wider types (f64) and roaring-bitmap
//! postings are deferred.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

/// A typed payload value. A token that parses as an `i64` is an `Int`, otherwise
/// a `Keyword`. `Ord` (derived) gives ranges their order and keys a `BTreeMap`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Value {
    Keyword(String),
    Int(i64),
}

impl std::fmt::Display for Value {
    /// The token as it was written: a keyword as itself, an integer in
    /// decimal. What `SKEG.VINDEX.INFO` unions across shards.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Keyword(s) => f.write_str(s),
            Self::Int(n) => write!(f, "{n}"),
        }
    }
}

impl Value {
    fn parse(tok: &str) -> Self {
        match tok.parse::<i64>() {
            Ok(n) => Self::Int(n),
            Err(_) => Self::Keyword(tok.to_owned()),
        }
    }
}

/// Parse a payload blob into `(field, value)` pairs. Format: `key=value` tokens
/// separated by whitespace. A token without `=`, an empty key, or non-UTF-8
/// content is skipped rather than rejected: the same blob is returned verbatim to
/// clients, so the index must tolerate free-form content it cannot field-ize.
#[must_use]
pub fn parse_fields(blob: &[u8]) -> Vec<(String, Value)> {
    let Ok(text) = std::str::from_utf8(blob) else {
        return Vec::new();
    };
    text.split_whitespace()
        .filter_map(|tok| tok.split_once('='))
        .filter(|(k, _)| !k.is_empty())
        .map(|(k, v)| (k.to_owned(), Value::parse(v)))
        .collect()
}

#[cfg(test)]
thread_local! {
    /// Test probe: calls of [`PayloadIndex::memory_bytes`] on this thread,
    /// and the units of accounting work done here: one per map entry a
    /// getter walks (the directory's included), one per term an update
    /// adjusts.
    pub(crate) static ACCOUNTING_WORK: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// Per-vindex payload index. For each field, `value -> set of vector ids`; plus
/// `by_id` so an overwrite or delete drops an id's previous values without a
/// scan. Postings are `BTreeSet<u64>` (stdlib); roaring bitmaps are the upgrade
/// if a scale bench asks for it.
#[derive(Default)]
pub struct PayloadIndex {
    /// The id lists built before this process started, read back from
    /// `payload.idx`. Immutable: nothing is ever inserted into or removed from
    /// it. Changes since it was built live in the maps below, and `shadowed`
    /// says which of its ids to disregard.
    ///
    /// This is what keeps the index off the heap. Held as `BTreeSet`s the
    /// postings cost 178 bytes per vector on a real corpus; the same ids
    /// delta-encoded on disk cost 12,2.
    disk: Option<crate::payload_disk::DiskPostings>,
    /// Ids written or deleted since `disk` was built. A shadowed id is ignored
    /// wherever `disk` mentions it, so an overwrite never has to rewrite the
    /// file, and a delete never has to know which postings to withdraw.
    shadowed: std::collections::HashSet<u64>,
    by_field: BTreeMap<String, BTreeMap<Value, BTreeSet<u64>>>,
    /// What `id` currently contributes to `by_field`, kept as the canonical
    /// `key=value` text rather than as parsed pairs.
    ///
    /// This map answers no query. It exists only so an overwrite knows which
    /// postings to withdraw. Holding `Vec<(String, Value)>` for that cost 488
    /// bytes per vector on a real corpus of 103-byte payloads: ten `String`
    /// allocations per record for ten field names shared by every record, plus
    /// a `Value` each. The text is the same information, and re-parsing it on
    /// the rare path (an overwrite or a delete) is cheaper than carrying the
    /// parse for every record for the life of the process.
    by_id: BTreeMap<u64, Box<[u8]>>,
    /// Bumped by every [`Self::remove`] call, including the ones `upsert`
    /// makes internally - so every mutation, no-ops included, moves it.
    /// What a fold compares before/after writing a snapshot to decide
    /// whether the mutable maps above still describe exactly what the
    /// file on disk does: over-triggering (a no-op counted as a change)
    /// only costs a fold that could have swapped and did not; missing one
    /// would swap over a write nobody folded in.
    /// `u64::MAX` is poisoned, not a usable epoch: wrapping it to zero would
    /// let a snapshot taken 2^64 mutations ago pass the equality check.
    /// Saturation therefore disables folding until a reopen rebuilds a fresh
    /// index, which is conservative but never publishes stale postings.
    epoch: u64,
    /// What [`Self::memory_bytes`] sums over `by_field` and `by_id`, kept by
    /// every insert and removal so reading it walks nothing.
    totals: Totals,
}

/// Running sums of the terms [`PayloadIndex::memory_bytes`] adds up over
/// `by_field` and `by_id`. Each is exactly what a walk of the maps sums;
/// the tests hold them to that walk after every step.
#[derive(Default, Clone, Copy)]
struct Totals {
    /// The fields' names.
    field_text: u64,
    /// Per field, its inner map's `node_floored` over its values.
    inner: u64,
    /// Per value, its text and its id set's `node_floored`.
    values: u64,
    /// `by_id`'s canonical texts.
    by_id_text: u64,
}

/// What a value's text costs: its bytes, or 8 for an `Int`, stored as the
/// variant and never as decimal text.
fn value_text(v: &Value) -> u64 {
    match v {
        Value::Int(_) => 8,
        Value::Keyword(s) => s.len() as u64,
    }
}

/// Take back from `total` a term an earlier update added. Below zero is
/// drift in this accounting: a test build stops on it, a release build
/// saturates rather than wrap.
fn untake(total: &mut u64, part: u64) {
    debug_assert!(
        *total >= part,
        "payload accounting drifted: {part} taken from {total}"
    );
    *total = total.saturating_sub(part);
}

/// One unit of accounting work for the test probe.
#[cfg(test)]
fn worked() {
    ACCOUNTING_WORK.with(|w| {
        let (calls, units) = w.get();
        w.set((calls, units + 1));
    });
}

#[cfg(not(test))]
fn worked() {}

/// `id` into `f = v`'s postings, the totals moved by what that changes: a
/// new field's name, a new value's text, the floors of the two maps it
/// grows. A pair already there changes nothing.
fn insert_posting(
    by_field: &mut BTreeMap<String, BTreeMap<Value, BTreeSet<u64>>>,
    totals: &mut Totals,
    f: &str,
    v: &Value,
    id: u64,
) {
    worked();
    if !by_field.contains_key(f) {
        totals.field_text = totals.field_text.saturating_add(f.len() as u64);
    }
    let values = by_field.entry(f.to_owned()).or_default();
    let n_values = values.len() as u64;
    let ids = values.entry(v.clone()).or_default();
    let n_ids = ids.len() as u64;
    if !ids.insert(id) {
        return;
    }
    if n_ids == 0 {
        totals.values = totals.values.saturating_add(value_text(v));
    }
    let set_grew = node_floored(n_ids + 1, SET_ENTRY, SET_NODE_FLOOR)
        - node_floored(n_ids, SET_ENTRY, SET_NODE_FLOOR);
    totals.values = totals.values.saturating_add(set_grew);
    let now_values = values.len() as u64;
    let map_grew = node_floored(now_values, VALUE_ENTRY, BTREE_NODE_FLOOR)
        - node_floored(n_values, VALUE_ENTRY, BTREE_NODE_FLOOR);
    totals.inner = totals.inner.saturating_add(map_grew);
}

/// `id` out of `f = v`'s postings, the totals taken back by exactly what
/// [`insert_posting`] added for what this empties. A pair already gone
/// changes nothing.
fn remove_posting(
    by_field: &mut BTreeMap<String, BTreeMap<Value, BTreeSet<u64>>>,
    totals: &mut Totals,
    f: &str,
    v: &Value,
    id: u64,
) {
    worked();
    let Some(values) = by_field.get_mut(f) else {
        return;
    };
    let n_values = values.len() as u64;
    if let Some(ids) = values.get_mut(v) {
        let n_ids = ids.len() as u64;
        if ids.remove(&id) {
            untake(
                &mut totals.values,
                node_floored(n_ids, SET_ENTRY, SET_NODE_FLOOR)
                    - node_floored(n_ids - 1, SET_ENTRY, SET_NODE_FLOOR),
            );
            if ids.is_empty() {
                values.remove(v);
                untake(&mut totals.values, value_text(v));
                untake(
                    &mut totals.inner,
                    node_floored(n_values, VALUE_ENTRY, BTREE_NODE_FLOOR)
                        - node_floored(n_values - 1, VALUE_ENTRY, BTREE_NODE_FLOOR),
                );
            }
        }
    }
    if values.is_empty() {
        by_field.remove(f);
        untake(&mut totals.field_text, f.len() as u64);
    }
}

/// Fixed per-entry overheads the allocator does not expose, shared by
/// [`PayloadIndex::memory_bytes`] and [`PayloadIndex::estimate_upsert_bytes`]
/// so an upfront admission estimate and the accounting it is later checked
/// against never drift apart into two formulas.
///
/// Sized at each collection's WORST per-entry cost, not its asymptote: a
/// `BTreeMap`/`BTreeSet` node holds up to 11 entries, so the ratio of
/// allocated nodes to entries peaks just past the first split (12 entries in
/// three nodes), where the per-entry cost is roughly 1,6x-2,5x what it
/// settles to by 100 entries. An amortized figure is an average, not a
/// bound, and admission needs a bound: measured per-entry maxima on this
/// platform's allocator across 1..50.000 entries are 150,8 for `by_field`'s
/// outer map, 248,0 for a field's inner map WITH its one-id `BTreeSet`,
/// 34,0 for a `BTreeSet` alone, 78,0 for `by_id` and 44,0 for `shadowed`.
/// Each constant below carries a small margin over its own maximum, and the
/// inner map's excludes the set charged separately beside it.
const HASH_ENTRY: u64 = 48;
/// `by_field`'s outer `BTreeMap<String, _>` slot, text charged separately.
const FIELD_ENTRY: u64 = 160;
/// One field's inner `BTreeMap<Value, BTreeSet<u64>>` slot, value text and
/// the set's own ids charged separately.
const VALUE_ENTRY: u64 = 224;
/// `by_id`'s `BTreeMap<u64, Box<[u8]>>` slot, canonical text charged
/// separately.
const BY_ID_ENTRY: u64 = 80;
const SET_ENTRY: u64 = 40;

/// A `BTreeMap`'s own node allocation, measured with a single entry in it.
/// Below 12 entries no split has happened, so one node's whole cost falls on
/// however few entries are in it and the per-entry rates above undercount
/// it. Taking `max(n * per_entry, floor-when-non-empty)` per collection -
/// not per entry - keeps this correction inert for any collection past that
/// point (where the linear term already exceeds the floor and wins the
/// `max`) while still bounding the sparse case the rates alone miss.
const BTREE_NODE_FLOOR: u64 = 544;
/// The same correction for a `BTreeSet`'s own node allocation, measured
/// nearly empty (one id). Smaller than `BTREE_NODE_FLOOR` because a
/// `BTreeSet<u64>`'s slots are narrower than a `BTreeMap<Value, BTreeSet>`'s.
const SET_NODE_FLOOR: u64 = 104;
/// The same correction for `by_id`'s `BTreeMap<u64, Box<[u8]>>`, measured
/// nearly empty (one entry, zero-length value) - its own figure because its
/// slot shape (a `u64` key, a boxed-slice value) differs from the two above.
const BY_ID_NODE_FLOOR: u64 = 280;

/// `max(n * per_entry, floor)`, `0` for an empty collection: the aggregate,
/// amortized version of the sparse-collection correction described at
/// [`BTREE_NODE_FLOOR`]. Shared by every collection in
/// [`PayloadIndex::memory_bytes`], and by `payload_disk`'s own
/// `directory_heap_bytes`/pre-parse estimate - the same B-tree sparseness
/// applies to `Directory`'s two levels, and a second copy of this function
/// would be exactly the kind of second formula this exists to avoid.
pub(crate) fn node_floored(n: u64, per_entry: u64, floor: u64) -> u64 {
    if n == 0 {
        0
    } else {
        n.saturating_mul(per_entry).max(floor)
    }
}

impl PayloadIndex {
    /// What this index accounts for, split the way the vindex-wide memory
    /// report wants it: the parsed directory and the mutable maps written
    /// since `disk`
    /// was built are heap; the postings themselves are a mapped file view,
    /// reported by their whole length, not walked entry by entry.
    ///
    /// The mutable side is a conservative estimate, documented rather than
    /// exact, built from each collection's own text/id count plus
    /// [`node_floored`]'s structural correction: `shadowed`'s hash table;
    /// `by_field`'s outer map (amortized over its distinct fields), each
    /// field's own key text (a `String` that map owns, independent of how
    /// many values share it), each field's inner map (amortized over its
    /// distinct values) and each value's own text and `BTreeSet` of ids
    /// (amortized over its id count); `by_id`'s map (amortized over its
    /// entries) plus its stored canonical text. None of these know the
    /// allocator's real per-node cost, which is why the fixed parts exist
    /// and are named rather than folded silently into the totals.
    #[must_use]
    pub fn memory_bytes(
        &self,
    ) -> (
        u64, /* directory_heap */
        u64, /* postings_mapped */
        u64, /* delta_heap */
    ) {
        let (directory_heap, postings_mapped) = self
            .disk
            .as_ref()
            .map_or((0, 0), |d| (d.directory_heap_bytes(), d.mapped_len()));

        let shadowed = (self.shadowed.len() as u64).saturating_mul(HASH_ENTRY + 8);
        // The outer map's own node cost, amortized across however many
        // distinct fields exist - not per field, so a schema with a normal
        // handful of field names pays this once, floored, rather than once
        // per field. The rest is the running totals: see `Totals`.
        let outer_structural =
            node_floored(self.by_field.len() as u64, FIELD_ENTRY, BTREE_NODE_FLOOR);
        let t = self.totals;
        let by_field = outer_structural
            .saturating_add(t.field_text)
            .saturating_add(t.inner)
            .saturating_add(t.values);
        let by_id_structural = node_floored(self.by_id.len() as u64, BY_ID_ENTRY, BY_ID_NODE_FLOOR);
        let by_id = by_id_structural.saturating_add(t.by_id_text);
        #[cfg(test)]
        ACCOUNTING_WORK.with(|w| {
            let (calls, units) = w.get();
            w.set((calls + 1, units));
        });

        (
            directory_heap,
            postings_mapped,
            shadowed.saturating_add(by_field).saturating_add(by_id),
        )
    }

    /// The walk the accounting is checked against: every map entry read
    /// again, the totals never.
    #[cfg(test)]
    fn memory_bytes_walked(
        &self,
    ) -> (
        u64, /* directory_heap */
        u64, /* postings_mapped */
        u64, /* delta_heap */
    ) {
        let (directory_heap, postings_mapped) = self
            .disk
            .as_ref()
            .map_or((0, 0), |d| (d.directory_heap_walked(), d.mapped_len()));

        let shadowed = (self.shadowed.len() as u64).saturating_mul(HASH_ENTRY + 8);
        // The outer map's own node cost, amortized across however many
        // distinct fields exist - not per field, so a schema with a normal
        // handful of field names pays this once, floored, rather than once
        // per field.
        let outer_structural =
            node_floored(self.by_field.len() as u64, FIELD_ENTRY, BTREE_NODE_FLOOR);
        let field_name_text: u64 = self
            .by_field
            .keys()
            .map(|f| f.len() as u64)
            .fold(0, u64::saturating_add);
        let by_field_content: u64 = self
            .by_field
            .values()
            .map(|values| {
                // Once per field: that field's own inner map, amortized
                // across its distinct values the same way as the outer map.
                let inner_structural =
                    node_floored(values.len() as u64, VALUE_ENTRY, BTREE_NODE_FLOOR);
                let per_value: u64 = values
                    .iter()
                    .map(|(value, ids)| {
                        let value_len = match value {
                            Value::Int(_) => 8,
                            Value::Keyword(s) => s.len() as u64,
                        };
                        // Once per value: that value's own `BTreeSet` of
                        // ids, amortized across however many ids it holds.
                        let set_structural =
                            node_floored(ids.len() as u64, SET_ENTRY, SET_NODE_FLOOR);
                        value_len.saturating_add(set_structural)
                    })
                    .fold(0, u64::saturating_add);
                inner_structural.saturating_add(per_value)
            })
            .fold(0, u64::saturating_add);
        let by_field = outer_structural
            .saturating_add(field_name_text)
            .saturating_add(by_field_content);
        let by_id_structural = node_floored(self.by_id.len() as u64, BY_ID_ENTRY, BY_ID_NODE_FLOOR);
        let by_id_text: u64 = self
            .by_id
            .values()
            .map(|text| text.len() as u64)
            .fold(0, u64::saturating_add);
        let by_id = by_id_structural.saturating_add(by_id_text);

        (
            directory_heap,
            postings_mapped,
            shadowed.saturating_add(by_field).saturating_add(by_id),
        )
    }

    /// The single source of truth for what admission must reserve: the
    /// directory `memory_bytes` reports is an ordinary heap `BTreeMap`, not
    /// a mapped view, and stays resident across a fold exactly like the
    /// delta does - only the POSTINGS become a mapping. A promise sized to
    /// the delta alone makes a folded index's directory invisible to the
    /// governor the moment the delta it replaces clears to zero.
    #[must_use]
    pub fn payload_heap_bytes(&self) -> u64 {
        let (directory_heap, _postings_mapped, delta_heap) = self.memory_bytes();
        directory_heap.saturating_add(delta_heap)
    }

    /// An upper bound on how much `delta_heap` (the third element of
    /// [`Self::memory_bytes`]) one `upsert(id, fields)` could add, computed
    /// from `fields` alone before the mutation happens - the admission a
    /// write needs BEFORE it stages anything.
    ///
    /// Deliberately never nets out what an overwrite's implicit `remove`
    /// will free: `upsert` does not know here whether `id` was already
    /// indexed, and undercounting a reservation is the one mistake this
    /// estimate must not make. The cost is a reservation that can look
    /// larger than the index settles at after the write; the alternative is
    /// a bound that is not one.
    #[must_use]
    pub fn estimate_upsert_bytes(fields: &[(String, Value)]) -> u64 {
        if fields.is_empty() {
            return 0;
        }
        let mut canonical_len = 0u64;
        let mut by_field = 0u64;
        for (i, (f, v)) in fields.iter().enumerate() {
            // `by_field`'s per-value cost matches `memory_bytes`: an `Int` is
            // stored as the 8-byte variant, never as its decimal text. `f`'s
            // own length is charged here too, once per (field, value) pair
            // rather than once per distinct field - conservative when the
            // same call repeats a field name or the field already exists,
            // but this estimate does not know either without inspecting
            // `by_field` itself, and undercounting is the mistake to avoid.
            //
            // Charged at `BTREE_NODE_FLOOR`/`SET_NODE_FLOOR`, not the
            // amortized per-entry rates: unlike `memory_bytes`,
            // which sees the WHOLE index and can amortize a node's cost
            // over however many entries it already holds, this estimate
            // sees only this one call and must assume the worst case - that
            // this field, its value map, and this value's `BTreeSet` are
            // all being created fresh by it.
            let by_field_value_len = match v {
                Value::Int(_) => 8,
                Value::Keyword(s) => s.len() as u64,
            };
            by_field = by_field.saturating_add(
                BTREE_NODE_FLOOR // the outer map's key, if `f` is new
                    .saturating_add(f.len() as u64)
                    .saturating_add(BTREE_NODE_FLOOR) // this field's inner map, if new
                    .saturating_add(by_field_value_len)
                    .saturating_add(SET_NODE_FLOOR), // this value's `BTreeSet`, if new
            );
            // The canonical text `by_id` stores IS the decimal/keyword form,
            // so its length tracks what `Display` would write.
            let canonical_value_len = match v {
                Value::Int(n) => n.to_string().len() as u64,
                Value::Keyword(s) => s.len() as u64,
            };
            canonical_len = canonical_len.saturating_add(
                u64::from(i > 0)
                    .saturating_add(f.len() as u64)
                    .saturating_add(1)
                    .saturating_add(canonical_value_len),
            );
        }
        // `by_id`'s own map, if `id` is not already indexed - see the
        // reasoning above for why this is the floor, not the per-entry rate.
        let by_id = BY_ID_NODE_FLOOR.saturating_add(canonical_len);
        let shadow = HASH_ENTRY.saturating_add(8);
        shadow.saturating_add(by_field).saturating_add(by_id)
    }

    /// Index `id`'s fields, replacing anything previously indexed for that id.
    /// Indexing the same id again is how an overwrite VSET stays consistent.
    pub fn upsert(&mut self, id: u64, fields: Vec<(String, Value)>) {
        self.remove(id);
        if self.disk.is_some() {
            self.shadowed.insert(id);
        }
        if fields.is_empty() {
            return;
        }
        let mut canonical = String::new();
        for (f, v) in &fields {
            insert_posting(&mut self.by_field, &mut self.totals, f, v, id);
            if !canonical.is_empty() {
                canonical.push(' ');
            }
            canonical.push_str(f);
            canonical.push('=');
            match v {
                Value::Keyword(s) => canonical.push_str(s),
                Value::Int(n) => {
                    use std::fmt::Write;
                    let _ = write!(canonical, "{n}");
                }
            }
        }
        worked();
        self.totals.by_id_text = self
            .totals
            .by_id_text
            .saturating_add(canonical.len() as u64);
        if let Some(old) = self
            .by_id
            .insert(id, canonical.into_bytes().into_boxed_slice())
        {
            untake(&mut self.totals.by_id_text, old.len() as u64);
        }
    }

    /// The mutation epoch: see the field doc on [`Self::epoch`]'s backing
    /// field for what moves it and why a fold compares it.
    #[must_use]
    pub fn epoch(&self) -> Option<u64> {
        (self.epoch != u64::MAX).then_some(self.epoch)
    }

    /// Drop all of `id`'s postings. No-op if `id` was never indexed.
    /// Withdraw every id the on-disk postings list that `live` does not hold,
    /// and return how many. What a cache read back from disk needs for the
    /// rows deleted after it was stamped: they are no longer live, so nothing
    /// that walks the live rows ever meets them, and the file still lists
    /// them.
    ///
    /// `count` is [`Self::disk_ids_not_in`]'s answer for the same `live`: the
    /// list of them is sized to it once.
    pub fn withdraw_disk_ids_not_in(&mut self, live: impl Fn(u64) -> bool, count: usize) -> usize {
        let Some(disk) = &self.disk else {
            return 0;
        };
        let mut gone = Vec::with_capacity(count);
        gone.extend(
            disk.all_ids()
                .filter(|&id| !live(id) && !self.shadowed.contains(&id)),
        );
        for &id in &gone {
            self.remove(id);
        }
        gone.len()
    }

    /// How many ids [`Self::withdraw_disk_ids_not_in`] would withdraw for
    /// `live`, counted without allocating.
    #[must_use]
    pub fn disk_ids_not_in(&self, live: impl Fn(u64) -> bool) -> usize {
        self.disk.as_ref().map_or(0, |d| {
            d.all_ids()
                .filter(|&id| !live(id) && !self.shadowed.contains(&id))
                .count()
        })
    }

    /// What `n` more shadowed ids add to the delta heap, at most: the same
    /// per-entry figure [`Self::memory_bytes`] charges them.
    #[must_use]
    pub fn estimate_shadow_bytes(n: u64) -> u64 {
        n.saturating_mul(HASH_ENTRY + 8)
    }

    pub fn remove(&mut self, id: u64) {
        self.epoch = self.epoch.saturating_add(1);
        if self.disk.is_some() {
            self.shadowed.insert(id);
        }
        let Some(blob) = self.by_id.remove(&id) else {
            return;
        };
        worked();
        untake(&mut self.totals.by_id_text, blob.len() as u64);
        // Re-parsed rather than stored parsed: see the note on `by_id`. The
        // text is canonical, produced by `upsert` from the same pairs, so this
        // yields exactly the fields that were indexed.
        for (f, v) in parse_fields(&blob) {
            remove_posting(&mut self.by_field, &mut self.totals, &f, &v, id);
        }
    }

    /// The most [`Self::remove`] could grow `payload_heap_bytes` for `id`,
    /// computed without mutating - so a caller can reserve BEFORE calling
    /// `remove` rather than after, when the growth has already happened.
    ///
    /// `remove` only ever shrinks `by_field`/`by_id`: the one way a delete
    /// can grow the heap it is deleting from is `shadowed`, which gains an
    /// entry when this index has a disk part and `id` is not shadowed
    /// already. Idempotent re-shadowing and a purely in-memory index (no
    /// disk part yet, nothing to hide a stale posting from) both cost
    /// nothing.
    #[must_use]
    pub fn estimate_remove_growth_bytes(&self, id: u64) -> u64 {
        if self.disk.is_some() && !self.shadowed.contains(&id) {
            HASH_ENTRY + 8
        } else {
            0
        }
    }

    /// `id`'s payload in the blob form `parse_fields` accepts.
    ///
    /// Lets the index be persisted without reading a single blob back from the
    /// log: everything the index knows about an id is already here, in the form
    /// the parser accepts. Tokens the parser skipped when the blob first
    /// arrived are not here and are not missed, since they were never indexed,
    /// so an index built from this is the same index.
    ///
    /// An id with nothing indexed yields an empty blob, which is the honest
    /// answer and lets a caller record that the id is covered rather than
    /// unknown.
    #[must_use]
    pub fn field_blob(&self, id: u64) -> Vec<u8> {
        self.by_id.get(&id).map(|b| b.to_vec()).unwrap_or_default()
    }

    /// Build an index whose id lists come from `disk`.
    ///
    /// Nothing is copied out of the file: the maps here start empty and take
    /// only what changes afterwards.
    #[must_use]
    pub fn from_disk(disk: crate::payload_disk::DiskPostings) -> Self {
        Self {
            disk: Some(disk),
            ..Self::default()
        }
    }

    /// Number of ids this index currently answers for.
    #[must_use]
    pub fn len(&self) -> usize {
        self.all_ids().len()
    }

    /// Whether this index answers for no ids.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Write the current state to `payload.idx` in `dir`, stamped with the log
    /// position it reflects.
    ///
    /// The lists come from the same merge the reads use, so a file written from
    /// an index that already had a disk part folds that part in rather than
    /// layering another one: reopening never has to walk a chain. They are
    /// merged one at a time into one buffer, sized once for the longest, and
    /// streamed to the file: what this allocates is what
    /// [`Self::persist_bytes_bound`] says, before any of it exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written, synced or renamed.
    pub fn persist(
        &self,
        dir: &std::path::Path,
        stamp: (u64, u64),
        generation: u128,
    ) -> std::io::Result<()> {
        let mut all = Vec::with_capacity(self.all_ids_bound());
        if let Some(d) = &self.disk {
            all.extend(d.all_ids().filter(|id| !self.shadowed.contains(id)));
        }
        all.extend(self.by_id.keys().copied());
        all.sort_unstable();
        all.dedup();
        crate::payload_disk::write_streamed(
            dir,
            stamp,
            generation,
            &all,
            || self.persist_keys(),
            |_, f, v, ids| self.postings_into(f, v, ids),
            Vec::with_capacity(self.longest_list_bound()),
        )
    }

    /// An upper bound on what [`Self::persist`] allocates, from counts this
    /// index already holds: the all-ids list, the one buffer every list is
    /// merged into (sized for the longest, a disk list's count plus the
    /// memory set's), the directory being written (charged as
    /// the parsed directory of both halves, `node_floored` being
    /// subadditive), and the write buffer.
    #[must_use]
    pub fn persist_bytes_bound(&self) -> u64 {
        let ids = (self.all_ids_bound() + self.longest_list_bound()) as u64 * 8;
        let directory = self
            .disk
            .as_ref()
            .map_or(0, crate::payload_disk::DiskPostings::directory_heap_bytes)
            + crate::payload_disk::directory_heap_bound(
                self.by_field.iter().map(|(f, vs)| (f.len(), vs.keys())),
            );
        ids.saturating_add(directory)
            .saturating_add(crate::payload_disk::WRITE_BUFFER as u64 + PERSIST_FIXED)
    }

    fn all_ids_bound(&self) -> usize {
        self.disk
            .as_ref()
            .map_or(0, crate::payload_disk::DiskPostings::len)
            + self.by_id.len()
    }

    fn longest_list_bound(&self) -> usize {
        self.persist_keys()
            .map(|(f, v)| {
                let disk = self.disk.as_ref().map_or(0, |d| d.postings_len(f, v));
                let mem = self
                    .by_field
                    .get(f)
                    .and_then(|vs| vs.get(v))
                    .map_or(0, BTreeSet::len);
                disk + mem
            })
            .max()
            .unwrap_or(0)
    }

    /// Every `(field, value)` either half holds, in order, each once.
    fn persist_keys(&self) -> impl Iterator<Item = (&str, &Value)> {
        let disk = self
            .disk
            .as_ref()
            .map(crate::payload_disk::DiskPostings::directory);
        let fields = merge_sorted(
            disk.into_iter().flat_map(|d| d.keys().map(String::as_str)),
            self.by_field.keys().map(String::as_str),
        );
        fields.flat_map(move |f| {
            let on_disk = disk
                .and_then(|d| d.get(f))
                .into_iter()
                .flat_map(|vs| vs.keys());
            let in_memory = self.by_field.get(f).into_iter().flat_map(|vs| vs.keys());
            merge_sorted(on_disk, in_memory).map(move |v| (f, v))
        })
    }

    /// [`Self::postings`] into `out`, which allocates nothing while it has
    /// room for the disk list and the memory set together.
    fn postings_into(&self, field: &str, value: &Value, out: &mut Vec<u64>) {
        if let Some(d) = &self.disk {
            d.postings_into(field, value, out);
            if !self.shadowed.is_empty() {
                out.retain(|id| !self.shadowed.contains(id));
            }
        }
        if let Some(m) = self.by_field.get(field).and_then(|vs| vs.get(value)) {
            out.extend(m.iter().copied());
        }
        out.sort_unstable();
        out.dedup();
    }

    /// Merge a disk id list with the in-memory one for the same key.
    ///
    /// Order matters only in that the result must come out sorted; the two
    /// sources are each sorted already. A shadowed id is one the memory side
    /// has an opinion about, so the disk side does not get a vote on it.
    fn merge(&self, from_disk: Vec<u64>, mem: Option<&BTreeSet<u64>>) -> Vec<u64> {
        let mut out: Vec<u64> = if self.shadowed.is_empty() {
            from_disk
        } else {
            from_disk
                .into_iter()
                .filter(|id| !self.shadowed.contains(id))
                .collect()
        };
        if let Some(m) = mem {
            out.extend(m.iter().copied());
        }
        sort_dedup(out)
    }

    /// Ids for one `(field, value)`, sorted.
    fn postings(&self, field: &str, value: &Value) -> Vec<u64> {
        let mem = self.by_field.get(field).and_then(|vs| vs.get(value));
        match &self.disk {
            Some(d) => self.merge(d.postings(field, value), mem),
            None => mem.map(|s| s.iter().copied().collect()).unwrap_or_default(),
        }
    }

    /// Every id that has any value for `field` (the `EXISTS` predicate), sorted.
    fn field_ids(&self, field: &str) -> Vec<u64> {
        let mut mem = Vec::new();
        if let Some(vs) = self.by_field.get(field) {
            for ids in vs.values() {
                mem.extend(ids.iter().copied());
            }
        }
        match &self.disk {
            Some(d) => {
                let mut out: Vec<u64> = d
                    .field_ids(field)
                    .into_iter()
                    .filter(|id| !self.shadowed.contains(id))
                    .collect();
                out.extend(mem);
                sort_dedup(out)
            }
            None => sort_dedup(mem),
        }
    }

    /// Ids whose `field` value lies in `[lo, hi]` (per the bounds), sorted.
    fn range_ids(&self, field: &str, lo: &Bound<Value>, hi: &Bound<Value>) -> Vec<u64> {
        let mut mem = Vec::new();
        if let Some(vs) = self.by_field.get(field) {
            for (_, ids) in vs.range((lo.as_ref(), hi.as_ref())) {
                mem.extend(ids.iter().copied());
            }
        }
        match &self.disk {
            Some(d) => {
                let mut out: Vec<u64> = d
                    .range_ids(field, lo, hi)
                    .into_iter()
                    .filter(|id| !self.shadowed.contains(id))
                    .collect();
                out.extend(mem);
                sort_dedup(out)
            }
            None => sort_dedup(mem),
        }
    }

    /// Every indexed id (the universe `NOT` complements against), sorted.
    fn all_ids(&self) -> Vec<u64> {
        let mem = self.by_id.keys().copied();
        match &self.disk {
            Some(d) => {
                let mut out: Vec<u64> = d
                    .all_ids()
                    .filter(|id| !self.shadowed.contains(id))
                    .collect();
                out.extend(mem);
                sort_dedup(out)
            }
            None => mem.collect(),
        }
    }
}

/// What [`PayloadIndex::persist`] holds beside its lists and directory: the
/// file's paths, and the stream's handle.
const PERSIST_FIXED: u64 = 4 << 10;

/// Two sorted iterators as one, each item once.
fn merge_sorted<'a, T: Ord + ?Sized + 'a>(
    a: impl Iterator<Item = &'a T>,
    b: impl Iterator<Item = &'a T>,
) -> impl Iterator<Item = &'a T> {
    let (mut a, mut b) = (a.peekable(), b.peekable());
    std::iter::from_fn(move || match (a.peek(), b.peek()) {
        (Some(x), Some(y)) => match x.cmp(y) {
            std::cmp::Ordering::Less => a.next(),
            std::cmp::Ordering::Greater => b.next(),
            std::cmp::Ordering::Equal => {
                b.next();
                a.next()
            }
        },
        (Some(_), None) => a.next(),
        (None, _) => b.next(),
    })
}

/// Sort + dedup an id list into the canonical sorted form the planner expects.
fn sort_dedup(mut v: Vec<u64>) -> Vec<u64> {
    v.sort_unstable();
    v.dedup();
    v
}

/// Intersection of two SORTED id lists (two-pointer, cache-friendly).
fn intersect_sorted(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (mut i, mut j) = (0usize, 0usize);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

/// A filter over payload fields. Built by [`parse_filter`], evaluated against a
/// [`PayloadIndex`] into the set of matching ids.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Eq(String, Value),
    In(String, Vec<Value>),
    /// `field` value within `[lo, hi]` (bounds carry inclusivity). Covers `>=`,
    /// `>`, `<=`, `<`, and `BETWEEN`.
    Range {
        field: String,
        lo: Bound<Value>,
        hi: Bound<Value>,
    },
    /// `field EXISTS`: the id has any value for `field`.
    Exists(String),
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
}

impl Filter {
    /// The set of vector ids matching this filter against `idx`. An unknown
    /// field or value contributes the empty set; `NOT` complements against the
    /// indexed universe: the ids with at least one field. A row stored without
    /// a payload, or with one that holds no `key=value` token, is in no `NOT`
    /// (`tests/filter_not_contract.rs`).
    #[must_use]
    pub fn evaluate(&self, idx: &PayloadIndex) -> Vec<u64> {
        match self {
            // A posting is already sorted (BTreeSet iteration order).
            Self::Eq(f, v) => idx.postings(f, v),
            Self::In(f, vs) => {
                let mut out = Vec::new();
                for v in vs {
                    out.extend(idx.postings(f, v));
                }
                sort_dedup(out)
            }
            Self::Range { field, lo, hi } => idx.range_ids(field, lo, hi),
            Self::Exists(field) => idx.field_ids(field),
            Self::And(parts) => {
                // Split direct `NOT x` children from the rest: intersect the
                // positives, then SUBTRACT each negated set (`acc \ B`). This
                // turns `A AND NOT B` into a difference, never materialising a
                // full universe-complement just to intersect it away.
                let mut positives: Vec<&Self> = Vec::new();
                let mut negated: Vec<&Self> = Vec::new();
                for p in parts {
                    match p {
                        Self::Not(inner) => negated.push(inner),
                        other => positives.push(other),
                    }
                }
                let mut acc: Vec<u64> = if positives.is_empty() {
                    // Only negations: start from the universe, then subtract.
                    idx.all_ids()
                } else {
                    // Intersect smallest-first so the running set only shrinks.
                    let mut sets: Vec<Vec<u64>> =
                        positives.iter().map(|p| p.evaluate(idx)).collect();
                    sets.sort_by_key(Vec::len);
                    let mut iter = sets.into_iter();
                    let mut a = iter.next().unwrap();
                    for s in iter {
                        a = intersect_sorted(&a, &s);
                        if a.is_empty() {
                            break;
                        }
                    }
                    a
                };
                for neg in negated {
                    if acc.is_empty() {
                        break;
                    }
                    let b = neg.evaluate(idx); // sorted
                    acc.retain(|id| b.binary_search(id).is_err());
                }
                acc
            }
            Self::Or(parts) => sort_dedup(parts.iter().flat_map(|p| p.evaluate(idx)).collect()),
            Self::Not(inner) => {
                // A standalone `NOT` (top level, or inside `OR`) genuinely
                // returns the universe minus the excluded set. `A AND NOT B`
                // does NOT take this path: `And` subtracts instead (see above).
                let excluded = inner.evaluate(idx); // sorted
                idx.all_ids()
                    .into_iter()
                    .filter(|id| excluded.binary_search(id).is_err())
                    .collect()
            }
        }
    }
}

// ── parser ────────────────────────────────────────────────────────────────────

fn is_keyword(t: &str, kw: &str) -> bool {
    t.eq_ignore_ascii_case(kw)
}

fn is_reserved(t: &str) -> bool {
    matches!(t, "=" | ">" | "<" | ">=" | "<=" | "(" | ")" | ",")
        || ["AND", "OR", "NOT", "IN", "BETWEEN", "EXISTS"]
            .iter()
            .any(|k| is_keyword(t, k))
}

/// Split a filter string into tokens. `( ) , = > < >= <=` are standalone tokens
/// so punctuation needs no surrounding spaces.
fn tokenize(s: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    let flush = |cur: &mut String, toks: &mut Vec<String>| {
        if !cur.is_empty() {
            toks.push(std::mem::take(cur));
        }
    };
    while let Some(c) = chars.next() {
        match c {
            '(' | ')' | ',' | '=' => {
                flush(&mut cur, &mut toks);
                toks.push(c.to_string());
            }
            '>' | '<' => {
                flush(&mut cur, &mut toks);
                if chars.peek() == Some(&'=') {
                    chars.next();
                    toks.push(format!("{c}="));
                } else {
                    toks.push(c.to_string());
                }
            }
            c if c.is_whitespace() => flush(&mut cur, &mut toks),
            c => cur.push(c),
        }
    }
    flush(&mut cur, &mut toks);
    toks
}

/// Parse a `FILTER` clause into a [`Filter`]. Grammar (lowest to highest
/// precedence): `OR` of `AND` of `NOT`-able atoms; an atom is a parenthesised
/// expression or a predicate (`field <op> value`, `field IN (...)`,
/// `field BETWEEN a AND b`).
///
/// # Errors
///
/// Returns a human-readable message on malformed input.
pub fn parse_filter(s: &str) -> Result<Filter, String> {
    let toks = tokenize(s);
    if toks.is_empty() {
        return Err("empty filter".to_owned());
    }
    let mut i = 0;
    let f = parse_or(&toks, &mut i)?;
    if i != toks.len() {
        return Err(format!("unexpected trailing token '{}'", toks[i]));
    }
    Ok(f)
}

fn parse_or(toks: &[String], i: &mut usize) -> Result<Filter, String> {
    let mut parts = vec![parse_and(toks, i)?];
    while toks.get(*i).is_some_and(|t| is_keyword(t, "OR")) {
        *i += 1;
        parts.push(parse_and(toks, i)?);
    }
    Ok(if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        Filter::Or(parts)
    })
}

fn parse_and(toks: &[String], i: &mut usize) -> Result<Filter, String> {
    let mut parts = vec![parse_not(toks, i)?];
    while toks.get(*i).is_some_and(|t| is_keyword(t, "AND")) {
        *i += 1;
        parts.push(parse_not(toks, i)?);
    }
    Ok(if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        Filter::And(parts)
    })
}

fn parse_not(toks: &[String], i: &mut usize) -> Result<Filter, String> {
    if toks.get(*i).is_some_and(|t| is_keyword(t, "NOT")) {
        *i += 1;
        return Ok(Filter::Not(Box::new(parse_not(toks, i)?)));
    }
    parse_atom(toks, i)
}

fn parse_atom(toks: &[String], i: &mut usize) -> Result<Filter, String> {
    if toks.get(*i).map(String::as_str) == Some("(") {
        *i += 1;
        let f = parse_or(toks, i)?;
        if toks.get(*i).map(String::as_str) != Some(")") {
            return Err("expected ')'".to_owned());
        }
        *i += 1;
        return Ok(f);
    }
    parse_predicate(toks, i)
}

fn take_value(toks: &[String], i: &mut usize, what: &str) -> Result<Value, String> {
    let tok = toks.get(*i).ok_or_else(|| format!("expected {what}"))?;
    if is_reserved(tok) {
        return Err(format!("expected {what}, got '{tok}'"));
    }
    *i += 1;
    Ok(Value::parse(tok))
}

fn parse_predicate(toks: &[String], i: &mut usize) -> Result<Filter, String> {
    let field = toks.get(*i).ok_or("expected a field name")?.clone();
    if is_reserved(&field) {
        return Err(format!("expected a field name, got '{field}'"));
    }
    *i += 1;
    let op = toks
        .get(*i)
        .ok_or("expected an operator after the field")?
        .clone();
    *i += 1;
    match op.as_str() {
        "=" => Ok(Filter::Eq(field, take_value(toks, i, "a value")?)),
        ">=" => Ok(range(
            field,
            Bound::Included(take_value(toks, i, "a value")?),
            Bound::Unbounded,
        )),
        ">" => Ok(range(
            field,
            Bound::Excluded(take_value(toks, i, "a value")?),
            Bound::Unbounded,
        )),
        "<=" => Ok(range(
            field,
            Bound::Unbounded,
            Bound::Included(take_value(toks, i, "a value")?),
        )),
        "<" => Ok(range(
            field,
            Bound::Unbounded,
            Bound::Excluded(take_value(toks, i, "a value")?),
        )),
        _ if is_keyword(&op, "EXISTS") => Ok(Filter::Exists(field)),
        _ if is_keyword(&op, "IN") => parse_in(field, toks, i),
        _ if is_keyword(&op, "BETWEEN") => {
            let lo = take_value(toks, i, "the BETWEEN lower bound")?;
            if !toks.get(*i).is_some_and(|t| is_keyword(t, "AND")) {
                return Err("expected AND in BETWEEN".to_owned());
            }
            *i += 1;
            let hi = take_value(toks, i, "the BETWEEN upper bound")?;
            Ok(range(field, Bound::Included(lo), Bound::Included(hi)))
        }
        _ => Err(format!("expected an operator, got '{op}'")),
    }
}

fn range(field: String, lo: Bound<Value>, hi: Bound<Value>) -> Filter {
    Filter::Range { field, lo, hi }
}

fn parse_in(field: String, toks: &[String], i: &mut usize) -> Result<Filter, String> {
    if toks.get(*i).map(String::as_str) != Some("(") {
        return Err("expected '(' after IN".to_owned());
    }
    *i += 1;
    let mut vals = Vec::new();
    loop {
        vals.push(take_value(toks, i, "a value in the IN list")?);
        match toks.get(*i).map(String::as_str) {
            Some(",") => *i += 1,
            Some(")") => {
                *i += 1;
                break;
            }
            _ => return Err("expected ',' or ')' in the IN list".to_owned()),
        }
    }
    Ok(Filter::In(field, vals))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kw(s: &str) -> Value {
        Value::Keyword(s.to_owned())
    }

    #[test]
    fn parse_fields_types_and_skips() {
        let f = parse_fields(b"user=alice age=42 loose tag=");
        assert_eq!(
            f,
            vec![
                ("user".to_owned(), kw("alice")),
                ("age".to_owned(), Value::Int(42)),
                ("tag".to_owned(), kw("")),
            ]
        );
        assert!(parse_fields(&[0xff, 0xfe]).is_empty());
    }

    /// A fresh index costs nothing. Upserting grows the mutable side and
    /// only it; `remove` shrinks it back. Adopting a `disk` snapshot (a
    /// fold) is what puts anything on the mapped/directory side, and it
    /// does so without disturbing the mutable accounting already there.
    #[test]
    fn memory_bytes_tracks_mutation_and_a_disk_fold_separately() {
        let mut idx = PayloadIndex::default();
        assert_eq!(idx.memory_bytes(), (0, 0, 0));

        idx.upsert(1, vec![("user".into(), kw("alice"))]);
        let (dir0, mapped0, delta0) = idx.memory_bytes();
        assert_eq!((dir0, mapped0), (0, 0));
        assert!(delta0 > 0, "an upsert grew nothing");

        idx.upsert(2, vec![("user".into(), kw("alice"))]);
        let (_, _, delta1) = idx.memory_bytes();
        assert!(delta1 > delta0, "a second upsert did not grow the delta");

        idx.remove(2);
        let (_, _, delta2) = idx.memory_bytes();
        assert!(
            delta2 < delta1,
            "removing an id did not shrink the delta back"
        );

        let tmp = tempfile::TempDir::new().unwrap();
        crate::payload_disk::write(
            tmp.path(),
            (1, 0),
            0xabc,
            &[10, 20],
            std::iter::once(("user", &kw("alice"), [10u64, 20].as_slice())),
        )
        .unwrap();
        let disk = crate::payload_disk::DiskPostings::open(tmp.path(), (1, 0), 0xabc).unwrap();
        let mut folded = PayloadIndex::from_disk(disk);
        let (dir3, mapped3, delta3) = folded.memory_bytes();
        assert!(dir3 > 0, "a disk-backed index reported no directory heap");
        assert!(mapped3 > 0, "a disk-backed index reported no mapped bytes");
        assert_eq!(delta3, 0, "a fresh fold should carry no shadow/mutation");

        folded.upsert(30, vec![("user".into(), kw("dave"))]);
        let (dir4, mapped4, delta4) = folded.memory_bytes();
        assert_eq!(dir4, dir3, "a mutation after a fold moved the directory");
        assert_eq!(
            mapped4, mapped3,
            "a mutation after a fold moved the mapping"
        );
        assert!(delta4 > 0, "a mutation after a fold grew no delta");
    }

    /// The number admission reserves BEFORE an upsert must never be smaller
    /// than what `memory_bytes` reports AFTER it, on a fresh id (the case
    /// with nothing to net out): a reservation this test proved too small
    /// would let a write past the governor and grow the delta unbounded
    /// anyway, defeating the whole point of reserving first.
    #[test]
    fn estimate_upsert_bytes_never_undercounts_a_fresh_insert() {
        let cases: Vec<Vec<(String, Value)>> = vec![
            vec![],
            vec![("user".into(), kw("alice"))],
            vec![("user".into(), kw("alice")), ("age".into(), Value::Int(42))],
            vec![(
                "tag".into(),
                kw("a-fairly-long-keyword-value-worth-a-few-bytes"),
            )],
            vec![("n".into(), Value::Int(-9_223_372_036_854_775_808))],
        ];
        for fields in cases {
            let mut idx = PayloadIndex::default();
            let estimate = PayloadIndex::estimate_upsert_bytes(&fields);
            idx.upsert(1, fields.clone());
            let (_, _, actual) = idx.memory_bytes();
            assert!(
                estimate >= actual,
                "estimate {estimate} undercounted actual {actual} for {fields:?}"
            );
        }
    }

    /// Admission adds the estimate to the heap already held, so overwrite
    /// shapes matter too: duplicate fields, reused names, and a larger value
    /// replacing a smaller one must still fit beneath that conservative sum.
    #[test]
    fn estimate_upsert_bytes_covers_overwrites_and_duplicate_fields() {
        let writes = vec![
            vec![("a".into(), kw("one")), ("b".into(), Value::Int(7))],
            vec![
                ("a".into(), kw("a-longer-replacement-value")),
                ("a".into(), kw("a-longer-replacement-value")),
                ("b".into(), Value::Int(i64::MIN)),
            ],
            vec![("wide".repeat(256), kw(&"v".repeat(8 * 1024)))],
            vec![],
        ];
        let mut idx = PayloadIndex::default();
        for fields in writes {
            let before = idx.memory_bytes().2;
            let estimate = PayloadIndex::estimate_upsert_bytes(&fields);
            idx.upsert(9, fields.clone());
            let after = idx.memory_bytes().2;
            assert!(
                before.saturating_add(estimate) >= after,
                "estimate {estimate} plus prior {before} undercounted {after} for {fields:?}"
            );
        }
    }

    /// Every `upsert` (which calls `remove` internally) and every direct
    /// `remove` - even a no-op one, on an id never indexed - moves the
    /// epoch. A fold's before/after comparison only works if nothing that
    /// could touch the maps it is about to swap leaves the epoch standing
    /// still.
    #[test]
    fn epoch_moves_on_every_mutation_including_a_no_op_remove() {
        let mut idx = PayloadIndex::default();
        let e0 = idx.epoch().unwrap();
        idx.upsert(1, vec![("user".into(), kw("alice"))]);
        let e1 = idx.epoch().unwrap();
        assert_ne!(e0, e1, "upsert did not move the epoch");
        idx.remove(404); // never indexed: a no-op on the maps
        let e2 = idx.epoch().unwrap();
        assert_ne!(e1, e2, "a no-op remove did not move the epoch");
        idx.remove(1);
        assert_ne!(
            e2,
            idx.epoch().unwrap(),
            "a real remove did not move the epoch"
        );
    }

    #[test]
    fn saturated_epoch_fails_closed_for_folding() {
        let mut idx = PayloadIndex {
            epoch: u64::MAX - 1,
            ..PayloadIndex::default()
        };
        idx.remove(1);
        assert_eq!(
            idx.epoch(),
            None,
            "a wrapped epoch would admit a stale fold"
        );
    }

    #[test]
    fn index_upsert_remove_overwrite() {
        let mut idx = PayloadIndex::default();
        idx.upsert(1, vec![("user".into(), kw("alice"))]);
        idx.upsert(2, vec![("user".into(), kw("alice"))]);
        idx.upsert(3, vec![("user".into(), kw("bob"))]);
        assert_eq!(idx.postings("user", &kw("alice")), vec![1, 2]);
        idx.upsert(1, vec![("user".into(), kw("carol"))]);
        assert_eq!(idx.postings("user", &kw("alice")), vec![2]);
        idx.remove(3);
        assert!(idx.postings("user", &kw("bob")).is_empty());
    }

    #[test]
    fn parse_grammar() {
        assert_eq!(
            parse_filter("user = alice").unwrap(),
            Filter::Eq("user".into(), kw("alice"))
        );
        assert_eq!(
            parse_filter("doc IN (a,b,c)").unwrap(),
            Filter::In("doc".into(), vec![kw("a"), kw("b"), kw("c")])
        );
        assert_eq!(
            parse_filter("age >= 18").unwrap(),
            Filter::Range {
                field: "age".into(),
                lo: Bound::Included(Value::Int(18)),
                hi: Bound::Unbounded
            }
        );
        assert_eq!(
            parse_filter("ts BETWEEN 100 AND 200").unwrap(),
            Filter::Range {
                field: "ts".into(),
                lo: Bound::Included(Value::Int(100)),
                hi: Bound::Included(Value::Int(200))
            }
        );
        // Precedence: NOT > AND > OR; parens override.
        assert_eq!(
            parse_filter("a = 1 OR b = 2 AND NOT c = 3").unwrap(),
            Filter::Or(vec![
                Filter::Eq("a".into(), Value::Int(1)),
                Filter::And(vec![
                    Filter::Eq("b".into(), Value::Int(2)),
                    Filter::Not(Box::new(Filter::Eq("c".into(), Value::Int(3)))),
                ]),
            ])
        );
        assert!(matches!(
            parse_filter("(a = 1 OR b = 2)").unwrap(),
            Filter::Or(_)
        ));
        assert_eq!(
            parse_filter("source EXISTS").unwrap(),
            Filter::Exists("source".into())
        );
        // Errors.
        assert!(parse_filter("").is_err());
        assert!(parse_filter("a =").is_err());
        assert!(parse_filter("doc IN (a,").is_err());
        assert!(parse_filter("a = 1 b = 2").is_err()); // missing connective
        assert!(parse_filter("(a = 1").is_err()); // unbalanced paren
    }

    #[test]
    fn evaluate_all_predicates() {
        let mut idx = PayloadIndex::default();
        idx.upsert(
            1,
            vec![("u".into(), kw("a")), ("age".into(), Value::Int(20))],
        );
        idx.upsert(
            2,
            vec![("u".into(), kw("a")), ("age".into(), Value::Int(40))],
        );
        idx.upsert(
            3,
            vec![("u".into(), kw("b")), ("age".into(), Value::Int(60))],
        );
        idx.upsert(4, vec![("u".into(), kw("c"))]); // no `age` field

        // evaluate returns a sorted Vec; collect to a set for order-free asserts.
        let eval = |s: &str| {
            parse_filter(s)
                .unwrap()
                .evaluate(&idx)
                .into_iter()
                .collect::<BTreeSet<u64>>()
        };
        assert_eq!(eval("u = a"), BTreeSet::from([1, 2]));
        assert_eq!(eval("age >= 40"), BTreeSet::from([2, 3]));
        assert_eq!(eval("age > 40"), BTreeSet::from([3]));
        assert_eq!(eval("age < 40"), BTreeSet::from([1]));
        assert_eq!(eval("age BETWEEN 20 AND 40"), BTreeSet::from([1, 2]));
        assert_eq!(eval("u = a AND age >= 40"), BTreeSet::from([2]));
        assert_eq!(eval("u = b OR age < 40"), BTreeSet::from([1, 3]));
        // A AND NOT B is the difference A \ B (no full complement built).
        assert_eq!(eval("u = a AND NOT age = 20"), BTreeSet::from([2]));
        // Pure-negative AND starts from the universe {1,2,3,4} then subtracts.
        assert_eq!(eval("NOT u = a AND NOT u = b"), BTreeSet::from([4]));
        assert_eq!(eval("age EXISTS"), BTreeSet::from([1, 2, 3]));
        assert_eq!(eval("NOT age EXISTS"), BTreeSet::from([4]));
        // NOT complements against the indexed universe {1,2,3,4}.
        assert_eq!(eval("NOT u = a"), BTreeSet::from([3, 4]));
        assert!(eval("u = nobody").is_empty());
    }
}

#[cfg(test)]
mod blob_roundtrip_tests {
    use super::*;

    /// Persisting the index depends on this: the reconstructed blob must parse
    /// back to exactly the fields it came from, or a restart would serve a
    /// different index than the one that was running.
    #[test]
    fn field_blob_round_trips_through_the_parser() {
        let cases: &[&[u8]] = &[
            b"dl=10 likes=0 lic=apache-2.0 task=text-generation",
            b"params_m=7000 alive=1 enr=0",
            b"k=-42 neg=-0 big=9223372036854775807",
            b"single=x",
            b"",
            b"no_equals_token dl=5", // the parser skips the bare token
            b"=novalue dl=5",        // and an empty key
        ];
        for blob in cases {
            let mut idx = PayloadIndex::default();
            let fields = parse_fields(blob);
            idx.upsert(1, fields.clone());
            let again = parse_fields(&idx.field_blob(1));
            assert_eq!(
                again,
                fields,
                "blob {:?} did not round trip",
                String::from_utf8_lossy(blob)
            );
        }
    }

    /// A value that looks like an integer must not come back as a keyword, and
    /// the other way round: the two are ordered differently, so a swap would
    /// quietly change what a range filter matches.
    #[test]
    fn field_blob_preserves_the_value_type() {
        let mut idx = PayloadIndex::default();
        idx.upsert(1, parse_fields(b"n=7 s=seven z=007"));
        let back = parse_fields(&idx.field_blob(1));
        assert_eq!(back[0], ("n".into(), Value::Int(7)));
        assert_eq!(back[1], ("s".into(), Value::Keyword("seven".into())));
        assert_eq!(
            back[2],
            ("z".into(), Value::Int(7)),
            "leading zeros parse as the number"
        );
    }
}

#[cfg(test)]
#[path = "payload_totals_tests.rs"]
mod totals_tests;
