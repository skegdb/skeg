# ADR: one commit point for a vector and its payload

Status: **accepted** (branch `fix/vector-payload-commit`).

## Context

`SKEG.VSET name id vector payload` writes three things:

1. the vector, into the engine's delta and its WAL;
2. the payload's fields, into the in-RAM postings a filtered search reads;
3. the payload blob itself, into the shard's KV vLog.

They used to happen in that order, and each step after the first could fail on
its own. The result was reported to the client as a failed write while the
vector it had already published stood: a search returned a row the client had
been told did not exist, carrying either no payload or the payload of the value
it had just replaced. A `SKEG.VDEL` had the same shape - the tombstone is
durable before the blob is reclaimed, and a failure reclaiming it reported a
delete that had happened as a delete that had not.

Two more holes sat beside it.

A vindex name is reusable. Dropping `notes` and creating `notes` again is
ordinary, and the two shared a tenant, a name and an id space - so they shared
their blob keys too. The drop's blob sweep runs AFTER the catalogue has stopped
naming the index, deliberately, so that a failure there cannot fail a committed
drop; a crash or an error in that window left blobs behind, and the next
incarnation served them as its own. `sweep_payload_blobs` documented the hazard
and could not close it.

And `SKEG.VMSET` answered n writes with one integer. Its body awaited a
`JoinSet` with `??`, and a `JoinSet` aborts its outstanding tasks when it is
dropped - so one malformed item cancelled its siblings mid-write, including a
task that had already committed and had not yet published its row in the owner
map. That row is durable, acknowledged by the engine, and unreachable.

## Decision

**The WAL record is the commit point of the pair, and the blob is staged before
it.**

A blob's key is `tenant | marker | generation | name | id | version`. Two facts
in there are new, and each closes one of the holes above:

- the **generation**, minted once by the coordinator at `VINDEX.CREATE`,
  broadcast to every shard and persisted in the registry (`SVI3`). A recreated
  name does not inherit the blobs of the index it replaced.
- the **row version** (the authoritative version from
  [`adr-vector-version.md`](adr-vector-version.md)). A blob belongs to one COPY
  of a row, so a blob can be staged for a write that has not committed without
  overwriting the blob of the value that write is replacing.

The order is therefore:

1. **Admit.** Everything that can refuse the write - the dimension, a superseded
   relocation, the tenant quota, memory admission - decided under the write
   lock, before a byte is staged. A refusal leaves nothing behind because
   nothing has been written.
2. **Stage.** The blob is written at the key of the version this write is about
   to take. No live row carries that version; a search walks live ids and a
   payload read is keyed by the row's own version, so the staged blob is
   unreachable. A payload-less overwrite carries the row's existing blob to the
   same place, so it still keeps the payload it had.
3. **Commit.** One append: `Insert{id, version, payload_ref}`. Before it neither
   half is reachable, after it both are. This is the only step allowed to fail
   the call.
4. **Reclaim.** The blob the commit superseded. Post-commit, so it logs and
   cannot fail the call.

## The durability contract

**Process death (a kill, a panic, an OOM): the pair is atomic, with no fsync.**
The blob and the WAL record both go through the OS buffer (`Durability::Relaxed`
for the blob, a plain append for the record), and a process that dies leaves
both in the kernel. The record either reached the file or it did not, and the
blob is unreadable until it does - so a restart sees the old row with the old
payload, or the new row with the new payload, and never a mixture.

**Power loss before a checkpoint: the record may outlive its blob.** The blob
and the record are in two files, and with no sync between them the device may
commit either one without the other. Blob only is harmless: a blob at a version
no row took is unreadable, and the open collects it. Record only is **a vector
whose payload blob did not survive**. Because blob keys carry the row's
version, it is never a vector wearing the payload of the value it replaced. That
row reads back with no payload.

**A checkpoint covers the rows it captured.** A maintenance job that makes
rows durable (a flush's run, a fold's base, a patch, a merge) runs the shard
value log's barrier after its build and before it publishes. The barrier syncs
every `Relaxed` byte the log holds. Each row the job captured at its begin had
its blob staged before its WAL record, so before the begin, and that blob is
on stable storage before the publication makes the row durable. If the
barrier fails, the job publishes nothing and the next tick retries.

**Rows written after the barrier are outside it.** Writes go on while the job
runs. The publication can rewrite and sync the WAL (a flush compacts it, a
fold rewrites its suffix), and that makes the records of rows written after
the barrier durable while their blobs are still `Relaxed`. Those rows keep the
contract above: after a power cut one may read back with no payload, never
with another value's payload. The next job's barrier covers them.

This is deliberately not stronger between checkpoints. Making every pair
power-safe means an fsync per blob: on macOS a device-wide barrier of about 7 ms,
which turns a 100k bulk load from 31 s into roughly 13 minutes. It would also
make the payload strictly MORE durable than the vector it annotates, which is
the wrong shape. The checkpoint is the one durability point for both, and costs
one barrier per job.

## What a failed commit leaves, and who collects it

Prepare-before-commit's price is a blob at a version no row ever took. It cannot
be read, and nothing on the write path removes it - by design, since the write
path's remaining job after the commit point is to not fail.

The collector is the open. Inside the readiness barrier, once per shard, one
pass over the keyspace deletes every payload blob that no resident index names
live. Three kinds of garbage have the same shape and all go here:

- a blob staged for a commit that never landed;
- a blob a committed overwrite superseded whose reclamation did not run;
- a blob of an earlier incarnation of a name, or of an index this shard no
  longer holds, left by a drop whose sweep did not finish.

It belongs at open and nowhere else: the store is quiescent, the registry has
just been read, every live row's version is in hand, and no request has yet
staged a blob whose commit has not landed - which is the one state this must not
mistake for garbage.

A blob is kept when the index of its NAME is resident, its generation is that
index's, and its `(id, version)` is live. The name and the generation are both
facts the server holds; the tenant in the key is deliberately not consulted,
because a vindex name is a client-chosen string that can spell another tenant's
scope key, and recovering an owner by re-reading one deleted the blobs of a live
index.

**The pass is O(the shard's whole keyspace), unconditional and uncapped.** It is
proportional to the KV keys the shard holds, not to the blobs or the orphans.
Measured 2026-09-03 (release, macOS arm64, isolated behind an env var): under
the noise at 20k blobs, +220 ms on a 14,1 s open at 80k. Both of those opens are
already far outside the 14 ms / 2,1 s cold-start budget for reasons that predate
this - the vLog recovery - so the pass is invisible rather than free, and the
slope between those two points has not been measured. If it ever matters, the
answer is an index on blob keys, not a return to walking `live_ids`: that cannot
see an index which will not open.

## Disk quota

`max_disk_bytes` is a tenant's hard limit on live on-disk KV bytes, and a KV
`SET` enforced it from the start. `stage_payload_blob` did not: it wrote
straight to the vLog with no limit, so an authenticated tenant could fill the
shared disk through `VSET`/`VMSET` payloads alone, unbounded by the number
that already bounded everything else it wrote.

A payload blob's key carries the same 16-byte tenant prefix a KV key does
(`payload_blob_key`, above), so `VLog::tenant_disk_bytes` already counted it -
the gap was that nothing REFUSED a write against that count. The fix reuses
the KV path exactly: `stage_payload_blob` takes the tenant's `max_disk_bytes`
and passes it to the same `VLog::set` builder (`.with_disk_limit`) a `SET`
already called, checked before anything is written
(`VLog::set_scoped`: "over-limit ... rejected ... BEFORE anything is
written"). **Quota = live KV bytes plus live blob bytes**, by construction:
one counter, one key format, one check, for both.

Reached from three call sites, mirroring `limit` (the vector-count quota)
exactly: `ShardSet::vset_with_disk_limit`, the per-item calls inside
`ShardSet::vmset_with_disk_limit`, and `ShardSet::overlap_with_disk_limit`
(below), all fed from the tenant's `max_disk_bytes` at the RESP3 entry point.
`vset`/`vmset`/`overlap` (no `_with_disk_limit`) still exist, unenforced, for
every caller with no limit to enforce: the reshard move, every existing test,
and the native listener, which has no pluggable tenant backend to read a limit
from at all.

**The temporary physical margin.** Prepare-before-commit means a write is, for
a while, TWO physical keys: an overwrite's staged blob at the new version's
key while the one it supersedes is still resident (reclaimed only after the
commit, per above), or - on a crash or a refused reclaim - an orphan that
lives until the next open collects it. Both are real bytes on disk, and both
are counted, because the counter is physical, not logical: it cannot tell a
candidate or an orphan from a live blob, and it must not try to, because the
same reclamation path that frees them is what makes the count exact again.
("Physical" here means every record the vLog index still names, staged and
orphaned ones included. It is not the filesystem's own footprint: a record
that has been overwritten or deleted stops counting at once and gives its
space back only at the next compaction, so a churn-heavy tenant occupies more
of the disk than its number says - see `docs/multi-tenancy.md`.)
The consequence is stated plainly rather than hidden: **a tenant sitting
exactly at its `max_disk_bytes` can see a payload-less overwrite refused for
the width of the staging-to-commit window**, because the carried-forward copy
needs room for both keys at once. This is not a bug to route around - doing
so would mean an overwrite could grow a tenant's resident bytes with nothing
counting them - it is the same trade the vector-count quota already makes for
`Move`/`Replica` (uncharged, because refusing an internal relocation can
strand a row mid-move) inverted: here the write IS the tenant's own, so it is
charged, and a tenant that operates payload-heavy workloads near its limit
should leave headroom for one blob's worth of margin.

**The reshard move: no disk limit, because it is a move.** `CollectMoves`
writes the destination copy and then deletes the source, so the tenant's
counted bytes are the same on both sides of it - pinned by
`a_reshard_move_does_not_duplicate_a_blob` (two shards, 60 rows of 4 KiB
payload, `tenant_disk_bytes` identical before and after), not merely argued.
It therefore passes `disk_limit: None`, for the same reason `Move` passes no
vector-count limit: refusing it would leave a shard's data placement stuck
rather than a tenant's disk usage smaller. Its own margin is stated for
symmetry: the write and the delete are one row apart and the loop is
sequential, so a reshard is over the tenant's limit by **at most one blob
record, for the width of one row**, and an abort or a crash between the two
leaves that one duplicate until the next open reclaims it.

**Boundary replicas: a permanent duplicate, and therefore charged.** The
other internal relocation does not move - it duplicates. A boundary replica
(`ShardReq::Vset` with `effect: Replica`) writes a SECOND physical copy of the
row's blob on a second shard's vLog and never deletes the first: the two stand
side by side for as long as the row's margin keeps it replicated, which is not
a window like the overwrite one above - it is indefinite. With
`disk_limit: None` it was also invisible to admission: the counter saw the
copy, nothing refused it, and a tenant sitting exactly at `max_disk_bytes`
could be carried one blob past its limit for every row it replicated, through
an operation it triggers itself (`SKEG.VINDEX.OVERLAP`).

Closed by `ShardSet::overlap_with_disk_limit`, which carries the tenant's
`max_disk_bytes` into the replica's `Vset` like any client write - and by
what it does with the refusal. **A replica that does not fit is SKIPPED, not
refused.** A boundary replica is an optimisation: the row is reachable through
its primary from either side of the boundary, only the probe-narrowed search
loses recall at the seam. Turning the refusal into a failed run would strand
a maintenance operation for a tenant whose only offence is being at its own
limit - the very shape the `Move`/`Replica` reasoning exists to avoid - so
`overlap` treats `AdmissionError::DiskQuota` from the destination as "not
this row", ticks `skeg_overlap_replicas_skipped_quota_total`, and carries on
to the next one. Every other refusal (memory, vector quota) still fails the
run: a shard that could not do what it was asked must not be reported as a
quiet skip.

Nothing is left behind by a skip. The refusal happens inside
`VLog::set_scoped` before a byte is appended, and therefore before the vector
commit, so there is no half-written replica to take back out and no copy the
owner map does not name - the ghost the undo path below exists for. The
primary is untouched by construction: `overlap` only ever writes to the
second-nearest shard.

Consequences, stated rather than hidden: a tenant at its ceiling gets an
UNDER-REPLICATED boundary, so a probe-narrowed `VSEARCH` can miss rows near
a shard seam that a full fan-out still finds; the counter is how an operator
tells that state from a boundary with nothing to replicate; and a later
overlap re-run replicates the rows that now fit, since the decision is per
row and per run, not a latch. Where headroom covers only part of the
boundary, the run fills it and skips the rest
(`an_overlap_with_room_for_one_replica_writes_one_and_skips_the_rest`).

**Concurrent writers of one tenant.** The check above and the counter update
happen in the SAME critical section inside `VLog::set_scoped` (no `await`
between them), so the bound is exact, not probabilistic: N writers racing
the same tenant's headroom can never jointly land it past `max_disk_bytes`,
whatever N is and whatever order they finish in. Before this, the check read
the counter and the update wrote it on either side of the write's own
`await`, so two writers of different keys could each read the same
pre-write total and both proceed - reproduced at 5.3x a 1.5-unit budget with
8 concurrent writers.

**The refusal is typed.** A disk-quota rejection reaches both wires as
`AdmissionError::DiskQuota { tenant, limit, needed }`, classified exactly
like its sibling `QuotaExceeded` (the vector-count quota): `Permanent`,
`ERR ...` on RESP3, `InvalidRequest` on native - a tenant at its own ceiling
is the request's fault, not the server's, and telling a client `Internal`
sends it looking for a bug that is not there. One place builds it
(`disk_quota_refused` in `shard.rs`) for both the payload blob path and the
KV `SET`/`APPEND` path, so the two cannot drift the way the RESP3 and native
wires once did before `admission.rs` existed.

**Refund.** There is no separate reservation counter to refund: the count IS
the physical bytes on disk, so "refund" is exactly the reclamation path this
ADR already describes - `VLog::del` decrements the same counter `VLog::set`
incremented, called by the post-commit cleanup (superseded blob), the open-time
reclamation (orphans, superseded blobs the cleanup failed to reach, a dropped
index's stragglers) and nothing else. A write refused before staging never
incremented it. Idempotent because `VLog::del` is: a key already gone is a
no-op, not a second decrement.

**Reopen.** The counter (`SharedTenantDisk`) lives in RAM. `VLog::open`
already rebuilds it from the recovered index before `ShardSet::open`'s
readiness barrier reclaims the shard's orphans - both steps predate this
change (`VLog::recover_tenant_disk`, the reclamation described above) and
needed no new scan: a payload blob is a KV key like any other, so the
existing rebuild already covers it byte for byte, and the reclamation that
runs after it (still inside the barrier, before `ready.send`) removes what a
crash left staged. No request is admitted until both have run.

**MSET.** `VLog::set_many` shared none of the above:
it wrote its whole batch with no limit check at all - a deterministic
bypass, not a race. `set_many_with_disk_limit` closes it with the batch's
net delta (its sum, folding a duplicate key inside one batch to its LAST
occurrence, the same way the per-key write loop already does) checked and
reserved atomically, in the SAME critical section as `set_scoped` above,
before a single byte of the batch is written - so a batch that would cross
the limit writes NONE of its members, the same all-or-nothing contract
`set_many` already has for a crash.

That left one caveat, inherited rather than introduced: an `MSET` whose keys
span shards was never atomic
ACROSS shards - each shard's portion is its own commit, run in sequence - so
a batch split across two shards could have the first shard's portion admitted
and durable before the second shard's was checked and refused. The client saw
`ERR`. A durable write acknowledged as a failure is not a caveat, it is the
one answer a store must never give, and documenting it does not make a
command whose public meaning is all-or-nothing behave that way.

**The span is refused, before the first write.** `ShardSet::mset_with_disk_limit`
routes the batch over the borrowed keys first and, if they do not all land on
one shard, returns `AdmissionError::CrossSlot` - before a byte is copied and
before a shard worker is spoken to, so there is nothing that could have been
made durable. On RESP3 that is Redis's own line,
`CROSSSLOT Keys in request don't hash to the same slot`; on the native wire
`ErrCode::InvalidRequest`; permanent on both, because the same keys hash the
same way on every attempt. It is the semantics Redis Cluster gives the same
shape, and it needs no cross-shard prepare/commit: what a real two-phase
commit would buy is a batch that spans shards succeeding, not one failing
more honestly, and that is a larger change than a release tranche should
carry (see "What this deliberately does not do").

There are no hash tags. `{tag}` is an ordinary part of the key and does not
steer routing, so a client cannot force two keys onto one shard the way a
Redis Cluster client can. Making `shard_for` tag-aware is not the cheap
extension it looks like: routing is `xxh3_64(key) % n_shards` over the WHOLE
scoped key, the shard count is pinned in `LAYOUT`, and each shard is its own
store - so changing what is hashed would move every existing key containing
braces to a different shard, leaving data that is still on disk and no longer
reachable, with no migration in this release to move it. It would also have
to read the tag out of the SCOPED key, whose first sixteen bytes are a raw
tenant id that can contain `{` and `}` by coincidence. If hash tags are
wanted later they belong with a routing version in `LAYOUT` and a migration,
not in a point release.

A batch whose keys all route to one shard - which is every batch on a
single-shard deployment - is unaffected: one atomic `set_many`, its disk
quota reserved before the first byte, exactly as above.

What this costs, stated: on a multi-shard store a multi-key `MSET` is refused
unless its keys collide by luck (`c^(1-k)` for `k` unrelated keys over `c`
shards), so a client either sends one key per command or groups its batch by
shard. Grouping WORKS, and on multi-tenant deployments too: `SKEG.WHOAMI`
publishes the connection's sixteen-byte prefix as `tenant=<32 hex>` in the
same byte order `scope_key` prepends it, `SKEG.SHARDS` publishes the count,
and the routing is `xxh3_64(prefix ++ key) % n` with the default seed. That
recipe is deliberately NOT a contract - the hash, the prefix layout and the
count are internals, a later release may change any of them, and a client
that hard-codes them gets `CROSSSLOT` again rather than a wrong answer.
The refusal is the contract; the grouping is an optimisation with a fallback.

Note too that this "slot" is the shard index, not Redis's `CRC16 mod 16384`,
and skeg never emits `MOVED` or `ASK` - a cluster-aware client will not try
to reroute, it will surface the error. The same key pair can be accepted by
one deployment and refused by another with a different shard count. The word
is shared because the remedy is: split the batch.

## Compatibility

A store written before generations existed reads as `IndexGeneration::LEGACY` -
not as an error, and not as a freshly minted one, because an index recorded by
an `SVI2` registry HAS no incarnation and inventing one would move its blobs out
from under it. A legacy-generation index reads the pre-generation key
(`tenant | \x00vp | name | id`) when the new key misses, which is how such a
store keeps answering; an index created since never pays that second lookup. Its
own new writes go to the new key, so it gains the transaction as it is written
to.

`payload.idx` carries the generation too, and is refused to another one. The log
position it was already stamped with says which LOG the file describes, not
which INDEX, and the `vindex-<name>/` directory outlives a drop that failed
partway.

## Consequences, stated

- **A payload-less overwrite now copies the blob forward.** It has to: the row's
  new version has a new key, and leaving the blob at the old one would silently
  drop the payload of a row nobody asked to change. The copy is skipped for a
  row the shard does not already hold - every insert and every arriving
  relocation - so the bulk path pays nothing. A CROSS-SHARD payload-less
  overwrite still loses the payload, exactly as it did before this change: the
  blob lives in the old owner's vLog and the new owner has no way to reach it.
- **`PayloadRef::Unchanged` is now only written by the unversioned engine API**
  and by V1/V2 records. A server write says `Blob(version)` or `Cleared`, so the
  record states what the row's payload is rather than declining to say.
- **`payload_ref_of` reaches the delta and its flush staging, not the whole
  index.** A fold takes a row into a segment and no segment column holds a
  payload reference, so the answer goes back to `Unchanged`. That is the honest
  reach: the window a crash leaves behind is the window a recovery has to
  reconcile.
- **Nothing reads `payload_ref` today, and a future reader must not trust the
  records already written.** The field is encoded, replayed and readable, and
  its only callers are the tests that pin the round trip. The commit-point
  property does not come from it - it comes from the versioned key plus the
  live row's version, which is why the per-segment column was rejected above.
  So `Blob(v)` against `Cleared` currently has NO observable effect anywhere,
  which means the two have never been distinguished by anything that could have
  caught them being wrong. Whoever writes the first real reader has to treat
  existing records as unverified: `Cleared` in particular has never had to be
  true, only written.
- **Both point paths take the row stripe now, routed or not.** A VSET stopped
  being one shard message the moment it staged, committed and reclaimed with
  awaits in between, and a shard runs its requests concurrently.
- **`SKEG.VMSET` replies with an array of n**, `+OK` or that item's error, in
  request order. This is a wire change. Nothing across items is atomic and
  nothing pretends to be.

## Rejected

- **An fsync per blob.** See the contract above: it is 13 minutes per 100k
  vectors, and it makes the annotation more durable than the thing it annotates.
- **A blob key without the version, plus a staging namespace promoted after the
  commit.** The promotion is a second write, and a crash between the commit and
  the promotion leaves a new row wearing the old payload - which is the state
  this whole change exists to remove.
- **A persisted payload-reference column per segment**, mirroring
  `versions.bin`. It would let `payload_ref_of` answer for folded rows too, but
  nothing needs that answer: the read path derives the key from the row's live
  version, which the version column already persists. A second column with no
  reader is a second thing to keep in lockstep.
- **Two-phase commit across shards for VMSET.** For a command whose reason to
  exist is throughput, and whose per-item checks (quota, admission, dimension)
  are already per item.
- **Two-phase commit across shards for MSET.** It would let a spanning batch
  succeed rather than be refused, which is a feature and not a fix: the
  correctness hole was a spanning batch being half durable behind an error,
  and refusing the span closes that with no coordinator, no prepared state to
  recover, and nothing new on disk. A prepare/commit protocol here means a
  participant log, a recovery path for a coordinator that died between the two
  phases, and a second durability contract to test - a release of its own, not
  a line in this one.
- **Redis hash tags in `shard_for`.** Reasons under "MSET" above: it would
  silently relocate existing keys, and it would have to read the tag out of a
  key whose first sixteen bytes are a raw tenant id.
