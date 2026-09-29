//! Payload blobs as the shard stores them: the reserved key and its one
//! parser, the live-row set an open shard computes, the reclaim of blobs no
//! live row names, the exact-name sweep and the prefix sweep.
//!
//! Items used by the worker and tenant handlers are `pub(super)`; all other
//! payload storage details remain private to this module.

use std::collections::{BTreeSet, HashMap};

use futures_util::stream::{self, StreamExt};
use parking_lot::RwLock;
use skeg_core::{Durability, VLog};

use super::{
    ERASE_CONCURRENCY, IndexGeneration, PAYLOAD_DURABILITY, PAYLOAD_MARKER, PAYLOAD_MARKER_V2,
    VindexSet,
};

/// A payload blob key, taken apart.
///
/// One parser, so "what does this key say" has a single answer. The sweep, the
/// count and the open-time collection all ask it; three hand-rolled length
/// arithmetics would be three chances to reclaim a key that is not garbage.
struct BlobKey<'a> {
    tenant: u128,
    /// `None` for the pre-generation key, which names no incarnation.
    generation: Option<IndexGeneration>,
    name: &'a [u8],
    id: u64,
    /// `None` for the pre-generation key, which names no copy of the row.
    version: Option<u64>,
}

fn parse_payload_blob_key(key: &[u8]) -> Option<BlobKey<'_>> {
    if key.len() <= 16 + PAYLOAD_MARKER.len() {
        return None;
    }
    let tenant = u128::from_le_bytes(key[..16].try_into().ok()?);
    let take_u64 = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("8-byte window"));
    let (marker, rest) = key[16..].split_at(PAYLOAD_MARKER.len());
    if marker == PAYLOAD_MARKER {
        // tenant | marker | name | id, and a name is never empty.
        if rest.len() <= 8 {
            return None;
        }
        let (name, id) = rest.split_at(rest.len() - 8);
        return Some(BlobKey {
            tenant,
            generation: None,
            name,
            id: take_u64(id),
            version: None,
        });
    }
    if marker == PAYLOAD_MARKER_V2 {
        // tenant | marker | generation | name | id | version.
        if rest.len() <= 16 + 16 {
            return None;
        }
        let generation = IndexGeneration::new(u128::from_le_bytes(rest[..16].try_into().ok()?));
        let body = &rest[16..];
        let (name, tail) = body.split_at(body.len() - 16);
        return Some(BlobKey {
            tenant,
            generation: Some(generation),
            name,
            id: take_u64(&tail[..8]),
            version: Some(take_u64(&tail[8..])),
        });
    }
    None
}

/// Is this a payload blob key of `(tenant, name)`, in ANY generation?
///
/// Every incarnation, deliberately: a blob left by an earlier one is precisely
/// what a sweep of the name must not leave behind.
fn is_payload_blob_key(key: &[u8], tenant: u128, name: &str) -> bool {
    parse_payload_blob_key(key).is_some_and(|k| k.tenant == tenant && k.name == name.as_bytes())
}

/// What one resident index would answer for: its incarnation, and every
/// `(id, version)` pair it holds live.
type LiveRows = (IndexGeneration, BTreeSet<(u64, u64)>);

/// Every resident index's [`LiveRows`], keyed by its scoped name.
///
/// Read ONCE per open, because two things need it and walking every vindex
/// twice would double the only O(rows) work inside the readiness barrier: the
/// orphan blob reclamation below, and the vector-quota rebuild that turns
/// these rows into a per-tenant count.
///
/// Keyed by the NAME, and the incarnation is checked against the GENERATION.
/// Not by the tenant, and above all not by a tenant recovered from the name: a
/// vindex name is a client-chosen string, `:` is a legal character in one, and
/// `scope_key` leaves a tenant-0 name untouched - so a client on tenant 0
/// could once call its index `<32 hex>::x` and have `unscope_key` read it back
/// as some other tenant's. That index is still tenant 0's: created by tenant
/// 0, blobs written under tenant 0, every read of them using tenant 0. Only
/// the recovery disagreed, and it disagreed by MISSING - the lookup found no
/// index of that name under that tenant, so every one of its blobs fell into
/// the "nothing here names this" branch and was deleted, leaving live rows
/// with no payload and nothing said about it.
///
/// The name alone identifies the index: a shard holds at most one per scoped
/// name, because that is the key of the map being read here. The generation
/// then pins WHICH incarnation of it, and a generation is minted by the
/// server, never spelled by a client. The tenant adds nothing those two do not
/// already decide, and it is the only part of the key a name can lie about.
///
/// Takes each index's lock BLOCKING: for the shard's open, before it serves
/// anything, when no search can hold one. Not for the request path.
pub(super) fn collect_live_rows(vindexes: &RwLock<VindexSet>) -> HashMap<String, LiveRows> {
    let vs = vindexes.read();
    vs.iter()
        .map(|(scoped, arc)| {
            let g = arc.read();
            let rows = g
                .backend
                .live_ids_with_versions()
                .into_iter()
                .map(|(id, v)| (id, v.get()))
                .collect();
            (scoped.clone(), (g.generation, rows))
        })
        .collect()
}

/// Delete every payload blob no live row on this shard names.
///
/// Three kinds of garbage end up here, and they are the same kind of garbage:
///
/// - a blob STAGED for a write whose commit never landed. Prepare-before-
///   commit is what makes the pair atomic, and its price is exactly this: a
///   blob at a version no row ever took.
/// - a blob a committed overwrite SUPERSEDED, whose post-commit reclamation
///   did not run - because the process died, or because reporting the failure
///   would have lied to the client.
/// - a blob of an earlier INCARNATION of a name, or of an index this shard no
///   longer has, left by a drop whose sweep did not finish.
///
/// None of them can ever be read: a payload lookup is keyed by the index's
/// generation and the row's live version. Which is why they are collected
/// HERE, at open, once, and not by any request path - the store is quiescent,
/// the registry has just been read, and every live row's version is in hand.
///
/// # Cost
///
/// One pass over the WHOLE keyspace of the shard, unconditional and with no
/// ceiling - the same shape `count_tenant_keys` and the DROP sweep already
/// declare, but this one runs at every open rather than when an operator asks
/// for it. It is proportional to the number of KV keys the shard holds, not to
/// the number of blobs or of orphans, so a store with a large keyspace and no
/// vindexes pays for it too.
///
/// Measured 2026-09-03 in release on macOS arm64 with the pass isolated behind
/// an env var: at 20k blobs the difference is UNDER THE NOISE (best of
/// three, 2,81 s with against 3,02 s without) and at 80k a single pair gives
/// +220 ms on a 14,1 s open. Neither of those opens is anywhere near the
/// 14 ms / 2,1 s cold-start budget to begin with - the cost is dominated by
/// pre-existing vLog recovery - which is the reason the pass does not show up,
/// not a reason to think it is free. Do not extrapolate from these two points:
/// they were taken on a store whose open is already an order of magnitude over
/// budget, and the slope has not been measured.
///
/// If it ever does hurt, the answer is the same one the DROP sweep's bench
/// records: an index on blob keys, not a return to walking `live_ids` - that
/// path cannot see an index which will not open.
pub(super) async fn reclaim_orphan_blobs(vlog: &VLog, live: &HashMap<String, LiveRows>) -> u64 {
    let victims: Vec<Vec<u8>> = {
        let mut v = Vec::new();
        vlog.for_each_key(|k| {
            let Some(key) = parse_payload_blob_key(k) else {
                return;
            };
            // A vindex name is a Rust `String`, so a blob key whose name
            // bytes are not UTF-8 names no resident index - the same answer
            // the byte-for-byte lookup this replaced would give, reached one
            // step earlier.
            let named = std::str::from_utf8(key.name).ok().and_then(|n| live.get(n));
            let alive = match (named, key.generation, key.version) {
                // No such index here. Nothing on this shard can serve it, in
                // any generation.
                (None, _, _) => false,
                // An index that predates generations: which blob a row owns
                // cannot be told - rows replayed from a log without versions
                // carry none - so nothing under its name is collected. Its
                // store is the conversion's to read, as it was left.
                (Some((generation, _)), _, _) if generation.is_legacy() => true,
                (Some(_), None, _) => false,
                (Some((generation, rows)), Some(g), Some(version)) => {
                    *generation == g && rows.contains(&(key.id, version))
                }
                (Some(_), Some(_), None) => false,
            };
            if !alive {
                v.push(k.to_vec());
            }
        });
        v
    };
    let results: Vec<_> = stream::iter(victims.iter())
        .map(|key| vlog.del(key, PAYLOAD_DURABILITY))
        .buffer_unordered(ERASE_CONCURRENCY)
        .collect()
        .await;
    let mut reclaimed = 0u64;
    for r in results {
        match r {
            Ok(true) => reclaimed += 1,
            Ok(false) => {}
            // Best effort by design: this runs inside the readiness barrier
            // and it is a reclamation, not a repair. A blob that will not go
            // is disk, not a wrong answer, and refusing to open over it would
            // trade a leak for an outage.
            Err(e) => tracing::error!(error = %e, "reclaiming an orphaned payload blob failed"),
        }
    }
    reclaimed
}

/// Payload blobs the shard holds for `(tenant, name)`, every generation
/// included.
pub(super) fn count_payload_blobs(vlog: &VLog, tenant: u128, name: &str) -> u64 {
    let mut n = 0u64;
    vlog.for_each_key(|k| {
        if is_payload_blob_key(k, tenant, name) {
            n += 1;
        }
    });
    n
}

/// Delete every payload blob belonging to exactly this vindex.
///
/// Without this, a recreated index reusing the same name and id resurfaces a
/// stale blob under the same reserved key.
///
/// Selected by EXACT name, not by prefix. Nothing separates the name from the
/// fixed-width tail that follows it, so `starts_with` on the name would also
/// take the blobs of every index whose name this one prefixes - dropping `ev`
/// would eat `ev2`. Requiring the key to be the head plus exactly the tail is
/// what makes it exact, and it is checked for both key shapes: the
/// pre-generation one and the generation-and-version one.
///
/// EVERY generation of the name, not only the live one. A blob left by an
/// earlier incarnation is precisely what this is for - the generation stops it
/// being SERVED, and the sweep is what stops it being stored for ever.
///
/// Enumerating keys rather than the index's own `live_ids` is deliberate: it
/// needs no open index, so the orphan path reclaims blobs too, and it catches
/// blobs an earlier partial failure left behind. Deletes run
/// `buffer_unordered` so they share the group committer's flushes - awaiting
/// each in turn put one record per batch and paid a flush per key (~1.4 ms
/// each, ~14 s per 10k).
pub(super) async fn sweep_payload_blobs(
    vlog: &VLog,
    tenant: u128,
    name: &str,
) -> Result<u64, String> {
    // The sweep runs AFTER the catalogue has stopped naming the index, so its
    // failure is the state the generation exists to survive: blobs on disk
    // with nothing left to remove them. Modelled here rather than by taking
    // permissions off something, because the sweep is a KV walk and there is
    // no file to take them off.
    crate::fp_at!(crate::failpoint::WriteFailpoint::DropBlobSweep, name, Ok(0));
    let victims: Vec<Vec<u8>> = {
        let mut v = Vec::new();
        vlog.for_each_key(|k| {
            if is_payload_blob_key(k, tenant, name) {
                v.push(k.to_vec());
            }
        });
        v
    };
    let results: Vec<_> = stream::iter(victims.iter())
        .map(|key| vlog.del(key, PAYLOAD_DURABILITY))
        .buffer_unordered(ERASE_CONCURRENCY)
        .collect()
        .await;
    let mut deleted = 0u64;
    for r in results {
        match r {
            Ok(true) => deleted += 1,
            Ok(false) => {}
            Err(e) => return Err(format!("vindex drop payload failed: {e}")),
        }
    }
    Ok(deleted)
}

/// Delete every live KV key that starts with `prefix`, concurrently. Returns
/// the count deleted.
///
/// Collect under the index borrow, filtering on the prefix so only the matching
/// keys are materialised, then release the borrow before deleting: the
/// `for_each_key` callback is sync and `del` is async (and takes the index
/// mutably anyway). Deletes run `buffer_unordered` so they share the group
/// committer's flushes - awaiting each in turn put one record per batch and
/// paid a flush per key (~1.4 ms each, ~14 s per 10k). The bound stays inside
/// the concurrency ordinary client writes already drive the shard at.
///
/// Logical only: `del` tombstones, it does not reclaim the value bytes. Follow
/// with a `Reclaim` when the bytes must physically leave the disk.
pub(super) async fn sweep_prefix(
    vlog: &VLog,
    prefix: &[u8],
    durability: Durability,
) -> Result<u64, String> {
    let victims: Vec<Vec<u8>> = {
        let mut v = Vec::new();
        vlog.for_each_key(|k| {
            if k.starts_with(prefix) {
                v.push(k.to_vec());
            }
        });
        v
    };
    let results: Vec<_> = stream::iter(victims.iter())
        .map(|key| vlog.del(key, durability))
        .buffer_unordered(ERASE_CONCURRENCY)
        .collect()
        .await;
    let mut erased = 0u64;
    for r in results {
        match r {
            Ok(true) => erased += 1,
            Ok(false) => {}
            Err(e) => return Err(format!("erase failed: {e}")),
        }
    }
    Ok(erased)
}
