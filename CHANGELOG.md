# Changelog

All notable changes to the engine are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This file tracks the engine and the multi-tenant server, both in this
repository.

## [Unreleased]

## [0.8.0]

The release notes, `releases/0.8.0.md`, are the short version: what to do before
upgrading, what is new, what is incompatible and the limits. This section is the
whole record, with the reasons.

### Upgrading to 0.8.0 - read this first

This release changes the on-disk formats, the wire, and the crate versions
together. The sections below give the reasons; this one is the checklist.

**Maintenance no longer drops a row ahead of the writes before it.** A runs merge
and a delete patch drop the persisted copies a delete or a newer write supersedes,
and they did so while those writes could still be only appended to the delta WAL:
after a crash of the system that lost the WAL's unsynced tail, a reopen could hold
the drop without an earlier write, a state no order of the writes gives. Both now
make the WAL durable before they decide what to drop. The contract, per index: a
recovery holds the writes of a prefix of the WAL's order, every write a successful
`sync_wal` covered included.

**Eleven settings the engine read from the environment are configuration.**
`search.deadline_ms`, `search.speed_window`, `maintenance.idle_interval_ms`,
`maintenance.fold_concurrency`, `maintenance.consolidate_threads`,
`maintenance.vacuum_garbage`, `server.max_fds`, `server.shutdown_timeout_ms` and
`observability.trace_*` take a configuration-file key and a schema-form environment
name beside their 0.8 one, are read once at start and are listed by `skeg config
show` ([settings read at start](docs/reference.md#settings-read-at-start)). For the
`skeg` server, a value that does not parse or falls out of range now refuses the
start: before, most were ignored for the default, and `SKEG_TRACE_SAMPLE_RATE` was
clamped. `SKEG_VACUUM_GARBAGE=0` now means a run is rewritten once it holds 4096 dead
rows; it used to fall back to 0.25. A build without `tracing-otlp` refuses an
endpoint instead of ignoring it, and the log shows an endpoint with its credentials
replaced by `***`. A program embedding `skeg-vector` reads the same variables as
before, or sets them with `install_speed_window`, `install_vacuum_garbage` and
`install_consolidate_threads`. The engine's other environment variables are
[unstable switches](docs/unstable-switches.md), not configuration. Two of them,
`SKEG_TQ1_NAV_F32` and `SKEG_TQ1_QUIVER`, are removed with the code they switched on.

**`VamanaIndex::build_quiver_tq1` is removed from the public API of `skeg-vector`.**
It chose a `tq1` graph's edges by the 1-bit popcount distance, a measured null
result. A program that calls it no longer compiles. `VamanaIndex::build` with a
`tq1` configuration builds the index with the default edges, and
`build_from_source_with_metric` still takes a caller's own build metric. Listed with
the crate's other incompatible changes in the version table below.

**A failed drop no longer removes the router of an index it left whole.** A
`VINDEX DROP` refused by every shard removed nothing, but its router sidecar went, so
the index served and reopened unrouted over rows a reshard had moved: reads missed
them with no error. The sidecar now goes only if at least one shard no longer lists
the index. A store that already lost its router this way needs its index resharded.

**A router or IVF sidecar with a centroid above the norm limit is refused.** The
limit is half of `f32::MAX` on the squared norm, and it is conservative: above it,
some kernels can score NaN or zero, depending on their order of summation, and the
file's checksum does not show it. A placement router refuses the index's open as it does a NaN, and
an IVF sidecar leaves the index serving without a router, as a damaged one does. An
IVF sidecar with more cells than base rows, or larger than its base allows, is
refused too, before it is read.

**IVF training keeps its centroids within that limit.** Rows the server admits can be
long enough that a seed or a mean is above it, and the next open then refused what
the build had just written. Such a centroid is now scaled by one positive factor
before any assignment compares with it. Rows, ingress and every centroid already
within the limit keep their bytes. A sidecar an earlier build wrote above the limit
stays refused, and the index serves without a router until it is rebuilt.

**A RESP3 error line carries a code after its first word.** *(RESP3 wire change.)*
A refusal the server decides from a typed value now reads `WORD [CODE] reason`, for
example `ERR [NOT_FOUND] vindex 'docs' not found; ...` or `BACKPRESSURE [BUSY] vsearch
queue is full`. The first word is unchanged and still decides how to treat the line:
`BACKPRESSURE` and `RATELIMITED` are a temporary condition, and what was refused may be
sent again with bounded backoff; `NOTDURABLE` (from the admin commands that change
credentials and quotas) is a change applied but not yet durable, which the same command
sent again finishes; the other lines authorize no automatic retry, and what was applied and
the remedy depend on the command and the error. The code
names the cause and does not decide retry: `MEMORY` comes as `BACKPRESSURE [MEMORY]` when
there is no headroom now and as `ERR [MEMORY]` for a request that can never fit. Send
again only what the reply says was refused (`docs/reference.md`, "Retrying"). The codes are `NOT_FOUND`, `EXISTS`, `DIM_MISMATCH`, `INVALID`, `INDEX_FAULT`,
`NEEDS_CONVERSION`, `STORAGE`, `MEMORY`, `QUOTA`, `TOO_LARGE`, `BUSY`, `CHANGED`,
`SYNTAX`, `INTEGER_OVERFLOW`, `NOT_INTEGER`, `DENIED` and `UNKNOWN_COMMAND`. A line with no code is an argument the server checked inline; `CROSSSLOT`,
`NOAUTH`, `WRONGPASS` and a tenant backend's own line carry none. A client that matched
the text after `ERR ` now finds the code first: match the code, never the reason. In a
`SKEG.VMSET` reply each failed item's line follows the same form; one error for the
whole command means no item was applied. The native wire keeps its error byte.

**`SKEG.CAPABILITIES` announces the write limits.** `limits` gains `vmset_max_items`
(4096), `vmset_max_vector_bytes` (64 MiB, the vector arguments of one `SKEG.VMSET`;
payloads are not counted), `payload_max_bytes` (1 MiB per item) and
`index_name_max_bytes` (240, less a tenant's scope for the connection that asks). They
are ceilings, not admission: memory, the ingress budget and quotas can refuse below
them. An absent entry, from an older server, means not announced, not unlimited.

**Every f32 cosine kernel scores admitted rows within 1e-3 of the cosine in f64.**
Rows the server admits could score 0 for a cosine of 1: very short rows, whose
squares fall below the normal range, and rows long enough that their dot product
overflows. A NEON or AVX2 kernel now scores a pair in f64 when either norm is below
`sqrt(len * f32::MIN_POSITIVE)`, or when the dot or the product of the norms is not
finite; every other pair keeps its score bit for bit. The scalar kernels, used where
neither NEON nor AVX2 with FMA is available and exported as `cosine_f32_scalar`,
`cosine_f32_normed_scalar` and `norm_f32_scalar`, now sum in f64 for every pair: their
scores change in the last bits on ordinary rows too, for example 0.06898184 becomes
0.06898189 at 17 dimensions. A ranking on such a host can change where two scores
were that close.

**`attr.bin` now lives with its base.** A column belongs to the base's rows, so a
replaced base has none until `set_attr` is called on it. A column left at the index
level beside the slots is no longer read: call `set_attr` again after upgrading.

**`DiskVamanaIndex::consolidate` takes the same path as the background fold,** with
no reopen after its commit. `SKEG_CONSOLIDATE_TIMING` no longer prints anything.

**The ingress settings are checked like the other memory limits.**
`SKEG_INGRESS_FRACTION`, `SKEG_INGRESS_BUDGET_BYTES` and
`SKEG_INGRESS_STALL_MS` keep working, beside `SKEG_MEMORY__INGRESS_FRACTION`,
`SKEG_MEMORY__INGRESS_BUDGET_BYTES`, `SKEG_MEMORY__INGRESS_STALL_MS` and the
file's `memory.ingress_*`. A value that does not parse or falls out of range
now refuses the start, where it used to be dropped for the default. So do a
fraction and a budget together, where the budget used to win, and a value with
spaces around it, where the spaces used to be trimmed.

`memory.ingress_budget_bytes` is at least 8192, the floor a connection reserves,
and a figure above what the memory limit and the platform's headroom leave after
the reserve refuses the start, where it used to be reduced. This can stop a
restart when the room has shrunk; see `docs/observability.md`. `skeg config check`
asks the platform the same and reports the cap it read at that moment, which
promises nothing about a later start. A
`memory.ingress_fraction` with no limit known warns at the start.

**The store-wide commands are the operator's.** `SKEG.STATS`, `SKEG.SHARDS`
and `SKEG.RECLAIM` (and the native `Stats` and `Shards`) report or act on
the whole store, every tenant's data included. A server with `--tenant-auth`
answers them only to its admin tenant, authenticated. A server without one
answers them only when started with `--admin-channel loopback`, and then
only to clients on a loopback address; the default is `--admin-channel
none`, which refuses them to everyone, on localhost too. Everyone else gets
`ERR admin privileges required`. `loopback` names no user: every local
process that can reach the port is the operator. With `--tenant-auth` the
flag is refused at startup. To keep a single-tenant deployment's
monitoring working, start it with `--admin-channel loopback` (or
`SKEG_ADMIN_CHANNEL=loopback`) and scrape from the same host. `skeg-cli
stats` and `skeg-tui` report a refusal as "admin access required", apart
from a server that cannot be reached. The `/metrics` exporter is a separate
port and is not governed by this flag.

**`SKEG.QOS.GET` and `SKEG.QOS.SET` answer unsupported on a backend that
stores no QoS** (the shipped one), instead of reporting unlimited limits as
if a policy were configured.

**Re-rank cache tuning is explicit.** The default stays at 8 MiB **per open
vector segment**, configurable with `SKEG_RERANK_CACHE_MB` before startup.
Set `0` to disable it when memory is the priority; larger budgets are an
option to measure on workloads with row reuse, not a promised speedup. This
is not a process-wide cap: base segments, runs, shards and indexes multiply
the budget. See [the operations guide](docs/operations.md#re-rank-row-cache-memory-versus-latency)
for configuration semantics, memory exclusions and how to compare latency.

**`SKEG.VINDEX.CREATE` separates the search backend from whether the index
survives a restart.** A flat (in-RAM) index is never written to the on-disk
registry, so it has never survived one - but with `flat` sitting among the
backends, "accept data, then disappear on restart" was a choice a client
could reach for by accident, thinking it a normal backend. The two
properties are now stated separately: `BACKEND` (`flat` or `disk`) is the
search structure, `PERSISTENCE` (`ephemeral` or `durable`) is what happens
at restart, and `SKEG.CAPABILITIES` advertises them as two keys. Of the four
pairings, two exist: `BACKEND flat PERSISTENCE ephemeral` and `BACKEND disk
PERSISTENCE durable`. An ephemeral disk index is not offered - a disk index
is its files - and a durable flat index is designed but not built; both
refusals say so.

The positional form has no place to declare persistence, so it can no longer
ask for flat: `SKEG.VINDEX.CREATE <name> <dim> <kind> flat` (or `0`) is
refused, naming the keyword form. A client that passed `flat` for a quick,
throwaway index keeps it by spelling the pairing out:
`BACKEND flat PERSISTENCE ephemeral`.

On the native binary wire the persistence byte is a **v2** payload field. A
v1 `VindexCreate` carried four fields and could negotiate nothing beyond
them, so it means disk + durable and nothing else: a v1 frame asking for
flat, or carrying the byte at all, is refused pointing at v2. The payload is
read by frame version, never by length - a v2 payload re-stamped into a v1
frame would otherwise hand an ephemeral index to a client whose protocol
version has no way to ask for one.

**An erasure says what it cost.** `SKEG.RECLAIM` answered with the bytes
it freed and nothing else, so the expensive half was invisible: the work
is reading and rewriting every segment that held a dead record, and those
segments hold live records too. The core now produces a receipt
(`ReclaimStats`: segments completed, bytes read, bytes written, bytes
freed, and what its tombstone ledger OWNED against the 16 MiB ceiling plus
whether that ceiling was reached - a capped ledger carries every tombstone of
the keys it could not record, so it gives back less). That ceiling now counts
what the ledger's structures allocate - key buffers plus a slot for every slot
its tables hold - and not one sum per live key: a ledger of 300,000 short keys
reported 16 MiB while its table had allocated 458,752 slots, 26 MiB in all. The
room a segment set may need is reserved before any key is admitted, because that
set grows after admission, where there is nothing left to refuse. and four monotonic counters carry it to `/metrics`
(`skeg_reclaim_segments_total`, `skeg_reclaim_scanned_bytes_total`,
`skeg_reclaim_destination_bytes_total`, `skeg_reclaim_reclaimed_bytes_total`),
from which scan and write amplification follow. `SKEG.RECLAIM` still
answers with the freed bytes alone and no format changes. Corrections
came with it. A tombstone carried into the destination reported zero bytes
written, and a segment counted as done before its source was unlinked. A
pass that cannot finish a segment returns an error, not a receipt for the
part that worked.

**And the number `SKEG.RECLAIM` returns was wrong.** It came from the
segments' file lengths, and a segment is preallocated to the rotation cap,
so a nearly empty sealed segment counted as gigabytes of dead bytes - which
is exactly the case `SKEG.RECLAIM` creates for itself, since it seals the
active segment before it starts. A reclaim of a few kilobytes could answer
two gibibytes. The bytes now come from the records a segment actually
holds, summed by the scan the compaction already does; the reply's shape is
unchanged and its value is true. The same mistake made every sealed segment
look recoverable, so a reclaim read, rewrote and unlinked segments that had
no dead byte in them to give back nothing: a segment whose every record is
still the live copy of its key is now left where it is. The periodic
compactor was measuring the same way, so a half-empty segment holding
nothing but live records was
picked, found to have nothing to recover, left alone and picked again on
every tick, with the segments behind it never reached. And a tombstone
carried forward was counted as given back although it was written again,
which handed the same bytes back on every pass and after every restart;
freed is now what a segment held less what was written out of it, so a
second pass over the same store frees nothing. Measured on 4000 records in
8 KiB segments: deletes concentrated in a few segments reclaim at 3.40 bytes
read per byte freed, the same deletes spread through the store at 65.80.

The hot-key cache charged two tenants as one when their ids agreed in their
low 64 bits. An id is 128 bits at the API and on disk, and a tenant's id is
the first sixteen bytes of its keys, so two tenants whose names share their
first eight characters had one set of accounting and one place in eviction
fairness: `acme-prod-eu` and `acme-prod-us` were the same tenant to the
cache. The cache now holds the whole id and gives each one a small handle for
its entries to carry, so the entries stay as compact as the eviction walk
needs. Every cache size is computed with checked
arithmetic, one entry's and the accumulated total's alike: a sum that does not
fit in a machine word means "does not fit", so the entry is refused if it is
alone too large and room is made for it otherwise. Before, one entry's size
panicked in a debug build and wrapped in a release one, and the total was
compared by saturating it - which answers "it fits" at a budget of
`usize::MAX`, and the update that followed overflowed or wrapped.

The hot-key cache's queues could grow without limit. They are drained by
eviction, and invalidating a key - which `set_many` and a delete both do -
left its place in a queue behind, so a store that stays under its cache
budget never reclaimed any of it: a million invalidations cost a million
places. Worse, a place named only a key, so once that key was cached again
the leftover acted on the new entry - bringing its eviction forward, or
moving bytes that were never counted for it. A place now names one
incarnation of a key and a leftover acts on nothing, and the queues are
rebuilt once their leftovers are worth a pass, which bounds them whether or
not anything is ever evicted. Two smaller things with the same contract: an
entry too large for the whole budget is no longer cached at all, and an
overwrite that grows makes room before it publishes its new size.

A write acknowledged while a recovery snapshot was being written could be
lost at the next open. A write reserves its place in the log before it waits
on the IO and publishes its index entry after, so a snapshot taken in that
window recorded a resume point past a record its own index did not mention:
recovery skipped it. A snapshot is now taken at an instant when no write is
between those two steps. And because a compaction moves a record without
changing its timestamp, recovery no longer replays the log after a snapshot
in the order the bytes lie in: the snapshot holds the winning state of
everything stamped before it, and what follows is applied by timestamp. The
same three cases that could lose a write could also resurrect a deleted key
or bury a live value. Recovery summarises that log within a declared memory
ceiling and applies it only once the whole summary fits; a store whose log
after the snapshot is larger than that reads the whole log instead, which
needs no summary at all.

A tombstone also stops being kept once its key is written again, so the
space a deleted-and-recreated key used to hold comes back instead of
staying on disk for ever; and where a key was deleted more than once, only
the newest tombstone is kept, since only that one keeps anything buried.
The reply counts dead LOGICAL bytes removed - padded records - and not a
change in the space the filesystem has allocated: a segment reserves its
whole rotation cap when it is created, so what the filesystem gets back is
the cap of the segments that were unlinked. No format changed: a recovery
snapshot lets an open skip reading the segments it covers, so nothing is
known about what those hold, and the first reclaim after such an open reads
them - which it reports. After that the numbers come from real reads and the
cost goes back to the segments that hold dead records.

**Versions shipped by the `v0.8.0` tag** (one workflow, one crates.io token,
dependency order):

| crate | from | to | why |
|---|---|---|---|
| skeg-proto | 0.2.0 | **0.3.0** | `ErrCode::Backpressure` (0x04) and its decoder helpers |
| skeg-simd | 0.1.6 | 0.1.7 | additive kernels |
| skeg-platform | 0.1.5 | 0.1.6 | additive |
| skeg-config | - | **0.1.0** | new: the configuration file's check and the server's setting resolution, a dependency of `skeg-server` |
| skeg-telemetry | 0.2.2 | **0.3.0** | `Counter`/`Gauge` enums grew variants and are not `non_exhaustive`; gauge source registry |
| skeg-resp3 | 0.2.4 | **0.3.0** | `MAX_BULK_LEN` 512 MiB -> 64 MiB changes what is accepted |
| skeg-core | 0.3.4 | 0.3.5 | additive (`S3Fifo::queue_state`); disk-quota reservation is atomic; the cache's queues are bounded under invalidation |
| skeg-vector | 0.1.8 | **0.2.0** | WAL `SKWL\x03` + `versions.bin`: no downgrade; the embedder's API: each `*_finish` returns `FinishResult` (`Committed` / `CommittedCleanupFailed`), `VamanaIndex::build_quiver_tq1` is removed; bounded runs merge added |
| skeg-tenant | 0.1.3 | 0.1.4 | the auth store and quotas commit as one file (sync, rename, directory sync); tenant id zero is refused |
| skeg-server | 0.7.2 | **0.8.0** | registry `SVI3`, `payload.idx` v2, `SKEG.VMSET` array reply, `::` refused in names, ingress/maintenance budgets, graceful shutdown, admission classification, `skeg convert` |
| skeg-server-tenant | 0.2.4 | **0.3.0** | now a compatibility shim: it ships no binary, and re-exports the multi-tenant profile that moved into `skeg-server` |

Not published by the `v0.8.0` tag: they live in other repositories or wait
for engines published by it, and follow it.

| crate | from | to | why |
|---|---|---|---|
| skeg-rigging / -skeg / -ingest | 0.1.4 | 0.1.5 | one `skeg-vector 0.2` engine; committed-cleanup outcome propagated |
| skeg-rigging-net / -resp3 / -http | 0.1.1 | 0.1.2 | `skeg-resp3 0.3`; exact retryability table for remote admission errors |
| skeg-multi-tenant | 0.1.0 | 0.1.1 | registry-clean graph over Rigging 0.1.5, Rigging Net 0.1.2 and the v0.8 engine/protocol generation |

**Operators.** Stop the server. Take a copy of the store root: this is the
only way back. Start 0.8.0 once: it opens every store written by 0.7.x (the
registry, `payload.idx` and the WAL all read the previous formats) and from
the first write the store is 0.8-only - 0.7.x refuses to open it (`SKWL`
version check fails the open; there is no repair). A vector index 0.7 created
takes no writes in 0.8 (`ERR [NEEDS_CONVERSION]`): convert the store offline
with `skeg convert` into a new one, as `docs/operations.md` ("A store written
by an older skeg") describes; the old store is never written. Vindex names containing
`::` created by an earlier build on tenant 0: grep each shard's
`vindexes.registry` for `::` and confirm every scoped key belongs to the
tenant it spells (see "A tenant is not something a client can spell").
Resharded indexes must still have their `router-<name>.bin` after any
restore. New ceilings you may hit by name instead of by OOM: a payload blob
is at most 1 MiB (`MAX_PAYLOAD_BYTES`); one RESP3 frame at most ~129 MiB; a
VMSET at most 4096 items / 64 MiB; a dense vector has at most 65,536
components, and values whose components or f32 squared L2 norm are not finite
are refused before routing or storage; Vamana graph builds reject `R` past 64,
`l_build` past 8192, empty medoid samples and non-finite pruning parameters;
an invalid `SKEG_L_BUILD` is a startup error instead of a delayed maintenance
failure;
`max_disk_bytes` now counts payload blobs and MSET; in a 256 MiB container the
ingress class is ~21 MiB and a maximum VMSET is refused rather than OOM-killing
the process. Direct Rust searches clamp `k` to the live row count before using
it in heap, beam or rerank capacity arithmetic. Connection and maintenance-fold
counts outside Tokio's semaphore range no longer reach a delayed runtime panic.

**One server executable.** `skeg-resp3` is gone; `skeg` speaks RESP3 by
default and the native binary wire with `--protocol native`, exports
Prometheus metrics on either wire with `--metrics-port`, and serves the
authenticated multi-tenant profile with `--tenant-auth --tenant-strict`.
Until now the two binaries had disjoint capabilities: the recommended RESP3
one could authenticate but had no metrics exporter, the native one had
metrics and no authentication, and they disagreed on defaults in silence
(the tier, below). `--tenant-auth` with `--protocol native` is a startup
error: the native wire has no authentication step. The default address
follows the protocol (6379 for RESP3, 7379 for native); `SKEG_ADDR` is read
for both and `SKEG_RESP3_ADDR` is still honoured under RESP3; `SKEG_SHARDS`
is read for both. **Behaviour change:** whoever started the native wire as
`skeg` with no flag must add `--protocol native`; whoever started
`skeg-resp3` runs `skeg` with the same flags. The tarball carries one
executable and the image entrypoint is `/usr/local/bin/skeg`
(`crates/repo-audit/tests/release_surface.rs` refuses a second one, and
checks that the compose example publishes each port under the wire that
serves it). `--protocol` is resolved once, the flag before `SKEG_PROTOCOL`;
given twice it is refused. **`--metrics-port` fails fast:** a port the
exporter cannot bind, or a build without `metrics-http`, stops the server
before it listens. 0.7 announced the exporter before the bind happened and
lost a bind failure inside a thread handle nobody joined, so it ran without
the exporter it was asked for and said the opposite. The whole command line
is now fail-closed: an unknown flag, a value option without a value or
followed by another flag, a value that does not parse (`--mode`,
`--workers`, `--metrics-port`, `--tier`, and the `SKEG_*` environment),
`--tenant-strict` or `--admin-tenant` without `--tenant-auth`, and any
tenant flag under `--protocol native` are configuration errors before the
store is opened; 0.7 skipped what it did not understand.

**The two errors of the first day name the expected value, the received
value and the fix.** A vector or query of the wrong dimension answers
`ERR vector dim mismatch: index 'docs' expects 1024, got 768
(SKEG.VINDEX.INFO docs)` on `VSET`, `VMSET` and `VSEARCH` (filtered or
not; before this release `VSET` said `vindex 'docs' dim 1024 but vector
has 768` and `VSEARCH` said the same with `query`, neither naming what to
run), and an index that does not exist answers `ERR vindex 'docs' not
found; SKEG.VINDEX.LIST lists the indexes you can see` on every command
that names one (before, `ERR storage error: vindex 'docs' not found`,
classified as the server's fault). Both are typed on the shard
(`ShardError::DimMismatch`, `ShardError::NotFound`, data only: the
shard's scoped name and the numbers) and each wire composes its own
sentence: RESP with the index name the client wrote, not the
tenant-scoped one the shard works with (an authenticated tenant used to
read `<tenant-hex>::docs`, in `already exists` too), and with the RESP
commands as remedies; the native protocol with its own codes,
`InvalidRequest` and `NotFound` where a missing index used to be
`Internal`, and only the remedies it has (`VindexList`; it has no
`VindexInfo`). A registered index whose files will not open, after an
eviction, is no longer reported as missing: the reopen now tells "never
had it" from "have it, cannot open it", and the client gets
`ERR storage error: vindex 'docs' is registered but cannot be opened`
(typed, with the public name and no diagnosis: paths and I/O errors are
logged where they happen) on every command, `VINDEX.INFO` included; a
registry that cannot be read says `whether vindex 'docs' exists cannot
be determined`, not "registered". A fan-out adds its shards' answers up
once every shard has answered, whatever order they answer in, on one
model: every per-shard answer says whether the shard has the index (a
success or any refusal proves it, "not found" denies it, a fault says
nothing). A server fault on any shard wins; an index some shards hold
and some do not is `vindex 'docs' is held by 1 of 2 shards; a partial
index is neither served nor reported as missing`, a server fault too,
on `VSEARCH`, `VINDEX.INFO` and the maintenance commands, whatever the
other shards answered (a healthy shard plus an absent one used to
answer "not found", a refusing shard plus an absent one answered the
refusal, and a shard that never had the index hid a corrupt copy); all
shards absent is "not found"; a refusal for the client's reasons is
returned only when no shard served and every shard refused alike,
otherwise `the shards disagree about vindex 'docs'`, a server fault. Every
shard's answer to `VSEARCH` now carries the identity of the copy that
produced its hits (dimension, kind, backend, `L`, generation), read
under the same lock as the hits' versions; a refusal of the query's
dimension carries it too. The coordinator compares the identities of
every answer, routed or not: copies that are not one index are `the
shards hold different incarnations or configurations of vindex
'docs'`, a server fault, never results (a full fan-out over two
incarnations used to merge them in silence; a routed search used to
read the identities after the search, so hits of one incarnation could
be certified by copies of another when the index was replaced in
between). A routed `VSEARCH` (a probe below the shard count) then asks
the shards it did not search for the identity of their copy, in
parallel and under the request's deadline, and each answers from a
catalogue of identities it keeps in RAM for every index it holds, open
or evicted, without reading a file or taking an index lock (a search
walk holds that lock for its whole duration). The probe reads no
file: with probe 1, an absent unsearched shard let a
partial index be served and an absent searched one reported it
missing; the fix that opened every unsearched copy reopened evicted
copies without bound, on the search path, and writable on a `--mode
serve` server; the one that read the registry and the graph header did
so on the shard's single-threaded runtime, where a slow filesystem
stalled every request on the shard (all three existed only in unreleased
0.8 builds). What the probe does not certify is written in
`docs/observability.md`: damage to an unsearched copy's files surfaces
when that copy is searched. The identity probe is a phase of the search
and `EXPLAIN` shows it (`probe N shards X.XXms`). An index recorded by
0.7.3 or earlier carries no generation, and its copies cannot be told
apart: held by more than one shard it is refused on every search,
routed or not, with `ERR storage error: vindex 'docs' predates index
generations: its copies cannot be certified as one index; recreate it`
(searching every copy would avoid an omission, not prove the copies
belong together); a store with one shard searches as before; a legacy
copy next to one created since is two indexes. Opening such a store
says so, with one warning per index naming it, its shards, its
dimension and its kind, in serve mode too, and the same for copies that
differ from one another rather than naming no incarnation;
`SKEG.HEALTH` reports either state as its own line and grades the index
`CRITICAL`, because no search of it is served, and `SKEG.CHECK` names it
among its findings. Both read the shards as they are, so recreating the
index clears the report without a restart. A shard probed that way counts for
presence, never for the request's own outcome: a routed search of the
wrong dimension, when the copies are one index, is that refusal, not a
disagreement. Evicting a flat index is refused
(`vindex 'docs' is a flat index and lives in RAM only: it cannot be
evicted`): it is in no registry and cannot be reopened, so the eviction
destroyed it while the shard went on answering for it. Neither the
eviction nor the index stats the memory policy reads wait on an index's
lock any more: a search walk holds it for its whole duration, and an
eviction during a long search parked every request on the shard. The
eviction decides flat from disk off the identity catalogue, and
succeeds only when no request in flight holds the copy: the copy is
dropped under the map's lock, so `true` means the RAM is free before
the answer leaves (it used to remove the entry and answer `true` while
a search still held it, so the RAM stayed and the next request reopened
a second copy beside it); a copy in use answers `BUSY`, stays resident
and stays counted. Each index keeps a mirror of its resident
RAM and live rows beside its lock, rewritten every time a write lock on
it is released (an insert, a delete, a flush, a consolidate, a search
walk), and the stats read the mirror, never the index: an index in use
is reported as of its lock's acquisition, marked busy
(`IndexStat::busy`, new) and not evictable for that tick, so
`open_indices` lists every open index and `total_resident_bytes` counts
every one (leaving the busy ones out read a total of zero with one
index in use; a snapshot refreshed only when the lock was found free
under-counted a busy index by two orders of magnitude).
`ControlHandle::open_indices` and `total_resident_bytes` now return a
`Result`: a shard that cannot answer is an error, not an empty shard,
so a memory policy never budgets against a partial inventory (the
failure used to be swallowed). `SKEG.STATS` reads the same mirror for
its vector gauges, so a scrape no longer waits on a walk either; the
idle maintenance sweep resolves one index at a time and holds no other
(it used to hold every entry for its whole duration, so an eviction of
any index answered Busy while any one was under maintenance); and the
engine counts its delta in O(1) (it walked every delta row on each
read, now at every release of the index's write lock). No lock on an
index is taken blocking on a shard's runtime any more: every request
handler, the maintenance sweep and the three acquisitions of an
off-thread maintenance job (begin, finish, abort) try the lock and
wait to be told of its release, so a search walk holding it on the
pool keeps only that task waiting and the shard goes on serving
(the sweep's `try_read` was a pre-probe; the tick's own acquisitions
behind it still parked the shard). The mirror's two numbers are
published under a sequence counter and read as one pair: a reader
never sees the bytes of one release with the rows of another. Not counted, in
this release, by any of these numbers: the payload index a filtered
search builds, and a flat index's quantized layout. Release note for
stores written by 0.7.3 or earlier: a store with one shard upgrades and
searches as before; a store with more than one shard must be recreated
and loaded again before it can be searched. The lazy reopen of
an evicted index now honours the server's mode: a `--mode serve` server reopens
read-only, and rebuilds no tier cache, creates no delta log and
sweeps no unfinished run. Refusals are
compared as values, not as text. `VINDEX.DROP` treats a shard that
never had the index as nothing to drop once any shard dropped it, so a
partial index can be removed; all absent is "not found". A scoped name that is not the connection's tenant's is redacted
on the wire rather than shown. The rule for every error this release touches: name the
expected value, the received value and the command that resolves it.

**The release smoke reads RESP3 booleans.** `HELLO 3` now carries the
capabilities map, with `auth.supported` and `auth.required` as booleans,
and `scripts/smoke-resp3-artifact.py` stopped at its first `HELLO` with
`unsupported RESP type b'#'`; its decoder reads `#t`/`#f`, with a test on
the reply a strict 0.8 server really sends.

**`--tenant-strict` is a barrier, not a `HELLO` rule.** The strict
policy was checked inside the `HELLO` handler only: a connection that
never said `HELLO` ran `GET`, `SET`, `SKEG.CAPABILITIES` and the rest as
the anonymous tenant, pipelined or not (reproduced on unreleased 0.8
builds). One gate now sits after the parse and before both
execution paths, with an explicit per-connection authenticated state,
distinct from the tenant id, that only a verified `HELLO 2|3 AUTH` sets
(the login is accepted on either protocol version, as Redis accepts it; a
RESP2 login gets the flat array `HELLO 2` always answered). On a strict
server, until then, every frame but a `HELLO` carrying `AUTH` answers
`-NOAUTH`: `GET`, `PING`, an unknown name, a bare `HELLO`, a command the
parser refuses, and a frame the decoder cannot read (which then closes the
connection, as a protocol error always did), so an unauthenticated peer
learns nothing about the surface; a refused write writes nothing
(measured: the same data directory reopened without auth has no such
key). After the login a
bare `HELLO` keeps the session and its tenant, a wrong password after it
neither drops nor moves the session, and the state does not outlive the
socket.

**`SKEG.CAPABILITIES` and `HELLO 3` say what this server can do.** A
new command with no arguments answers a map: `server`, `version`, `wire`
(`resp`) and `resp_versions` (`[2, 3]`), `kinds` (the tiers
`VINDEX.CREATE` accepts, in wire order), `kind_constraints` (per kind,
`dim_multiple`: 8 for tq1, 4 for tq2, 2 for tq4, 1 otherwise, the rule
`VINDEX.CREATE` enforces, from the same function, which now also refuses a
TurboQuant `bits` this build does not implement instead of dividing by
it: 0, 3 and 8 validated as if they packed and 9 and 255 panicked, from
the library API only, never from the wire; and the disk reopen validates
the tier against the header's dimension in the one place every
`open_with_tier*` goes through, before any tier cache or streaming build,
so an embedder reopening with a tier the index cannot take gets
`InvalidInput` and untouched files instead of a panic; a header whose
dimension is zero is `InvalidData` there, and `validate_dim` refuses zero
for every kind, where it used to answer Ok because zero divides evenly by
anything), `create_default_kind`
(the kind `VINDEX.CREATE` applies without one: `tq2`, whatever `--tier`
says), `backends`, `features` (the build's surface: `vindex.info`,
`vindex.create.keywords`, `vindex.create.l`, `vindex.create.ifnotexists`,
`vsearch.withpayload`, `vsearch.filter`, `vsearch.explain`), `limits`
(`max_dim` 65536, `max_k` 4096, `max_l` 8192), `access_mode` (`read-write`, or
`read-only` for a serve process: the surface is still parsed, every
mutation refused) and `auth` (`supported`, `required`). `HELLO`
carries the same map under one namespaced key, `skeg`, whenever the
connection's resulting protocol is RESP3 (`HELLO 3`, or a later `HELLO`
that keeps it); on RESP2 `HELLO` is the seven Redis fields it always was
(redis-cli 8.10.1 negotiates RESP3 against it and prints the nested map;
`HELLO 2` still answers 14 elements). Every value is read from the
constant the server enforces, not copied. This is a contract, unlike
`EXPLAIN`'s text: the keys never disappear or change type, a feature name
is never reused, the server only adds, and a client ignores what it does
not know and reads the arrays as sets, except `kinds`; for all of 0.8.x
feature names and `limits` entries can only be added and a name never
changes meaning. It is O(1), asks no shard, and follows the normal auth
and admission rules. `SKEG.CHECK` remains the operator's per-index fsck,
but its O(rows + edges) graph walk runs on the blocking pool: holding an
index read lock no longer occupies the shard runtime or stalls unrelated KV
and health traffic.

**`SKEG.VSEARCH ... EXPLAIN` profiles the query it ran.** `EXPLAIN` is a
trailing flag like `WITHPAYLOAD`, in any order with the others and at most
once. The reply becomes an Array of two: the hits, byte-identical to what
the same query returns without `EXPLAIN` (a client that reads hits today
takes element 0 and changes nothing else), and a Bulk string of text. The
text is a profile of the search that just ran, not a plan: per shard, which
`L` the walk used and why (`(index default)`, `(clamped)`), the candidates
visited, the f32 rows re-ranked against their budget, the filter's match
set (size, share of the shard, bytes materialised) and the plan it took
(`walk`, `exact-scan`, `ivf-route`, `flat-scan`; a flat index reports the
rows its scan compared and the scan's time), and the time of each phase;
then a total, with the coordinator's merge and wall time. A line, a count
or a time that is absent is a phase that did not run: `l` appears only
when a walk ran (from the first shard that walked), `payload` only when
`WITHPAYLOAD` had a hit to attach, `delta` only on the walk, `prepare`
only when the search paid a one-time cost, and a shard whose search
returned before any phase (no rows, `k` zero, which now also skips the
filter) says `nothing ran`, one whose filter matched nothing the index
holds says `search skipped` under its filter line. The flat index counts
the rows its kernel processed itself, dead block lanes included on tq4,
and its quantized tiers report the exact-cosine re-rank of their
survivors as `rerank cosines N width W`, in RAM, apart from the scan. A
filtered search that has to load or rebuild the payload index its filter
reads - once, on the first filtered search after the index was reopened
following an eviction - reports that as `payload_index`, in front of the
`filter` it enabled, instead of hiding an O(rows) cost in the wall time;
and a `k` of zero no longer pays that load at all, since it answers
before the filter; nor does a query of the wrong dimension, which is
refused before it. **The text is declared unstable**, on
its own first line: lines, names and units may change between releases, it
is for a person at a terminal, not for a program; a parsable map would be a
compatibility commitment and is out of scope for 0.8. The conformance
suite checks the shape, not the content. `EXPLAIN` changes nothing about
the search: the probes it reports are the ones the telemetry counters were
already taking (walk, re-rank, filter, hybrid), now read from one
`SearchStats` per search and published from it, so `EXPLAIN` and
`/metrics` cannot disagree; the native protocol does not expose it in 0.8.
In `skeg-vector`, `search_with_l_stats` and `search_filtered_hybrid_stats`
return the same stats to a direct consumer.

**`SKEG.VINDEX.CREATE` has a keyword form, persistence, `L`, and
`IFNOTEXISTS`.** `SKEG.VINDEX.CREATE name dim [KIND kind] BACKEND flat|disk
[PERSISTENCE ephemeral|durable] [L n] [IFNOTEXISTS]`, pairs in any order,
each at most once, is told apart from the positional form by a keyword in
third position or by more than four arguments. The positional forms `name dim
[kind] backend` are unchanged and stay the fast path, but only create the
durable disk form: positional `flat`/`0` is refused and names the keyword
form. Of the four backend/persistence combinations, only `flat` +
`ephemeral` and `disk` + `durable` exist; a keyword flat request must name
`PERSISTENCE ephemeral`, and disk defaults to durable when it is omitted.
`L` is the search list length of a disk index, written
into the base graph's header at create, read back at open, and kept by
every flush, consolidate and reopen (before this release the first
consolidate put every index back to 100). `L` has one ceiling, 8192, set by
the engine (`skeg_vector::MAX_L_SEARCH`) and applied wherever an `L` enters
it: the create's argument, the header at open, a search override, a build's
`VamanaConfig` (`VamanaIndex::try_build` returns the error, `build` panics
as it does for any invalid input) and `save`, so no path can build, persist
or walk with an `L` another path would refuse (before this ceiling any
`u32` was accepted and `VSEARCH` with `L` 0 walked with it). `L` on a flat index, `L` of zero or past the ceiling, a
keyword twice or without its value (`IFNOTEXISTS` included), and an unknown
keyword are refused before any shard is touched. `R`, the graph's out-degree, is a property of
the on-disk format (64) and is not a keyword; `VINDEX.INFO` reports it.
`IFNOTEXISTS` makes the create idempotent on the server, against the
index's effective configuration: an existing index with the same `dim`,
`kind`, `backend`, `persistence` and `L` is a no-op and the same incarnation,
one that differs is an error naming the field, expected and found; the
decision is the server's because on a client it would be a race between INFO
and CREATE. Two creates of one name racing each other have one winner: the
other gets `ERR vindex '<name>' already exists` (native: `InvalidRequest`),
or `OK` when it carried `IFNOTEXISTS` and matches the winner.

**The container surface.** Two flags had no environment variable, and both
are the ones a container image needs: `SKEG_MODE` (`rw|serve`) and
`SKEG_TIER`, with the same precedence as every other field - the flag wins,
and a variable no flag replaces is validated. A bad `SKEG_TIER` names the
variable and not `--tier`, which is the flag the operator did not type. And a
value that cannot be read is no longer a default: `std::env::var` answers the
same `Err` for "unset" and "not UTF-8", so every `SKEG_*` variable whose bytes
are not UTF-8 used to be ignored - on Unix `SKEG_MODE=serve\xff` started a
read-write process and `SKEG_TIER=int8\xff` started tq2. Both are now startup
errors that name the variable, and so is every other string variable in the
same position - read in precedence order and no earlier, so a variable the
command line replaces is never consulted and cannot refuse the start, and
`SKEG_RESP3_ADDR` is read only when RESP3 has no address from anywhere else. The
image now carries a `HEALTHCHECK`: a TCP connect to the endpoint the listener
actually bound, which is a readiness signal rather than a liveness ping
because both bind paths recover every shard before the listener binds. The
server records that endpoint - the only place it is known, since `--addr`
overrides `SKEG_ADDR` and a wildcard address is not a destination - in the
path named by the new `SKEG_LISTEN_FILE`, and the check reads it, falling back
to `SKEG_ADDR`. A wildcard bind is probed on the loopback of its family and an
IPv6 literal as one, so a server on `[::1]` is no longer called unhealthy by a
check aimed at 127.0.0.1. It needs no client in the image, holds under either
wire, and declares a 120 s start period so recovery of a large store is not
read as a failure. The same resolved endpoint is what the `next:` line
advertises, `-h` included. And the server prints
three lines on start - version, address and wire; data directory with the
number of indexes it holds and the tier a create defaults to; one command to
run next - on stdout, so they appear whatever `RUST_LOG` says. Before this,
a server started without `RUST_LOG` printed nothing at all: the one line it
had went through a filter that, with no directives, passes only ERROR. A
write that cannot land is dropped: `skeg | head -3`, or any log reader that
exits, closes the pipe, and printing a greeting is not a reason to refuse to
serve.

**A refused `SKEG.VINDEX.CREATE` no longer drops the index it refused to
overwrite.** Until now a create of an existing name fanned out, every shard
answered "already exists", and the coordinator undid what it took for a
partly created index by dropping the existing one on every shard: the
caller heard "already exists" and the data was gone. The name is checked
on every shard before the fan-out, under the catalogue lock, and an
existing one is refused with nothing touched.

**`SKEG.VINDEX.INFO name`.** The effective configuration of one index, as a
RESP3 map (a flat array of pairs on RESP2): `dim`, `kind`, `backend`, `r`
and `l` (the graph's max degree and search list length; 0 for a flat
index), `count`, `bytes_disk` (null when a shard's directory could not be
walked in full), `bytes_ram`, `created_at` (unix milliseconds of the
index's generation, null for a legacy one), `incarnation` (the index's
identity: 32 lowercase hex digits, one value for the index on every shard,
kept across flush, consolidate, restart and evict, and another one after a
drop and re-create under the same configuration; null for an index written
before identities existed, which records none. It is there to be compared
and not read, and INFO mints nothing), `base_written_at` (the
filesystem write time of the live base graph: a consolidate moves it, a
flush does not, and so does an offline build or a restore, which is why it
is not called last_consolidate), `dirty` (the engine's own answer: rows in the
delta, a flush in flight, runs not merged, or rows deleted from the base
and not yet patched out), and a
payload sample: `rows_considered`, `payload_rows`, `sample_incomplete`,
`sample_coverage`, `payload_fields` (per field observed, the distinct
values seen and the payload rows, `truncated` when a cap was hit) and
`payload_fields_truncated`. The sample is one budget for the whole index
across every shard, 64 rows visited and 1 MiB of blobs, split across the
shards so the shares add up to exactly that, with 64 fields and 256 values per field on the union; it visits at
most its bound of the live set, dead rows included, and never materialises
it, so it may return fewer rows than the bound. No count is extrapolated
from it. Nothing is recorded for INFO and no format changes. INFO fails
closed: a shard that cannot open the index, an index held by some shards
and not others, or a configuration that differs between shards is an
error naming the shard, never a partial figure. A missing index answers
`vindex 'name' not found; SKEG.VINDEX.LIST lists the indexes you can see`.
This is the command `ensure()` and the declarative tooling build on.

**The binaries now honour the documented default tier.** 0.7.0 announced
`tq2` as the default and `--mode serve` without `--tier` as serving tq2; the
two 0.7.x binaries (`skeg`, `skeg-resp3`) actually served `int8` in that
case, because their config started from int8 and only an explicit `--tier`
reached the parser whose default is tq2. Measured on the binaries, serve
mode over an empty directory: `tier Int8`. Both now start from the parser's
default. A deployment that relied on the implicit int8 gets tq2 on restart
(recall-neutral, leaner; the tier cache is rebuilt once); pass `--tier int8`
to keep int8. Pinned by `crates/skeg-server/tests/cli_defaults.rs`, which
reads the tier off the process.

The same governor now admits the transient working set of graph maintenance.
Set `SKEG_MEMORY_LIMIT_BYTES` only when cgroup accounting is unavailable; keep
`SKEG_MEMORY_RESERVE_BYTES` below it. A fold, run merge, delete patch or flush
that cannot reserve its conservative byte estimate does not take a snapshot
and is retried or answered as retryable `BACKPRESSURE`. Concurrency limits still
bound simultaneous graph builds; they are not substitutes for the byte limit.

`SIGTERM` and Ctrl-C are graceful, from the moment readiness is announced. The
server stops accepting and starts nothing new: idle connections close at once,
and the requests already started are answered within `SKEG_SHUTDOWN_TIMEOUT_MS`
(30 seconds by default). Then it closes the
shard inboxes, joins accepted requests and background work, synchronises every
vector WAL and flushes every VLog. Exit zero means the whole barrier succeeded;
a connection deadline, worker panic or any shard flush failure produces a
non-zero exit. Supervisors must allow longer than the connection deadline for
the subsequent maintenance joins and disk barriers.

**One RESP3 binary, two profiles.** The authenticated multi-tenant server was
a second executable in its own crate; an operator could start the wrong one,
or forget which of the two the deployment needed. It is now a profile of
`skeg-resp3`: no tenant flags serves the single-tenant profile, and
`--tenant-auth <auth.kdb> --tenant-strict` serves the authenticated
multi-tenant one, with `--admin-tenant` naming the tenant allowed to run
`SKEG.QUOTA.SET/GET`. The non-loopback guard treats only the strict profile
as authenticated, so a lenient `--tenant-auth` still needs the explicit
opt-in. A build without the `tenant-auth` feature refuses those flags with a
message instead of quietly serving the single profile. `skeg-server-tenant`
remains as a re-export for code that named its `AuthStoreBackend`; it ships
no binary, and neither the image nor the release tarball carries one.

**Clients and SDKs.** `SKEG.VMSET` replies with an array of one result per
item, in request order, instead of an integer. `MSET` refuses a batch whose
keys do not all route to one shard - see the next paragraph, it is the change
most likely to break working code. The native wire has a new error code
`0x04 Backpressure` (retry); old decoders that map unknown codes to
`Internal` keep working but lose the retry hint. On RESP3, retryable refusals
begin with `BACKPRESSURE` or, from a tenant backend, `RATELIMITED`:
`is_retryable` must be a table, not a prefix check. A vindex name containing
`::` is refused at create. Conformance cases carry `want.retryable`. The
SDK changes land
after the tag (skeg-py and skeg-client-rs depend on the published crates;
skeg-gleam implements the wire directly and can be updated before).

**`MSET` across shards is now refused, not half written.** A multi-key `MSET`
whose keys do not all route to the same shard is answered

```
-CROSSSLOT Keys in request don't hash to the same slot
```

with nothing written, instead of being committed shard by shard. It is a
permanent refusal (`ErrCode::InvalidRequest` = `2` on the native wire) and a
client must not retry it unchanged. **On a default deployment the shard count
is the host's performance-core count, so most multi-key `MSET`s will be
refused**: assume every batch of more than one key needs changing. With `c`
shards, a batch of `k` unrelated keys survives with probability `c^(1-k)` -
at eight shards that is 1.6% for three keys and effectively never for ten.

**The simple shape is one key per `MSET`** (or `SET`), and it needs nothing
from the server. **Grouping a batch by shard also works**, on single-tenant
and multi-tenant deployments alike, and everything it needs is published:

1. `SKEG.WHOAMI` returns `tenant=<32 hex> mode=...`. Those 16 bytes are the
   prefix the server puts in front of your key before it routes it, in that
   order. Anonymous connections get all zeros and no prefix at all.
2. `SKEG.SHARDS` returns one row per shard; the count is `n`.
3. The routing key is `prefix ++ your_key` (just `your_key` when the prefix
   is all zeros), and the shard is `xxh3_64(routing_key) % n` - XXH3-64 with
   the default seed.

Group the pairs by that number and send one `MSET` per group.
`skeg_crossslot_refused_total` counts the refusals, so an operator can see a
client that has not been updated.

**This recipe is not a stable contract.** The hash, the prefix layout and the
shard count are internals: they can change in a later release, and a client
that hard-codes them will start getting `CROSSSLOT` again rather than wrong
answers. Treat the refusal as the contract and the grouping as an
optimisation - keep the one-key-per-command fallback for when it stops
matching.

There are no Redis hash tags: `{tag}` is an ordinary part of the key and does
not steer routing, so a client cannot force two keys onto one shard the way a
Redis Cluster client can. Note also that skeg's "slot" is the shard index,
not Redis's `CRC16 mod 16384`, and **skeg never emits `MOVED` or `ASK`**: a
cluster-aware client will not try to reroute, it will surface the error. A
key pair accepted by one deployment can be refused by another with a
different shard count. The word is shared because the remedy is - split the
batch. `is_retryable` tables gain a third word, `CROSSSLOT`, on the permanent
side.

Why a refusal and not a fix: `MSET` is exposed under a name whose public
meaning is all-or-nothing, and the engine only ever gave it per shard. Each
shard's portion was its own commit, run in sequence, so a disk-quota or I/O
failure on a later shard returned `ERR` with an earlier shard's keys already
durable - a write acknowledged as a failure. Refusing the span is the same
answer Redis Cluster gives the same shape, and it needs no cross-shard
transaction. A single-shard store, and any batch whose keys land on one
shard, is unaffected and keeps the atomic `set_many` and the disk-quota
reservation it already had.


### Memory profiles, and a mapped index stays mapped

`--memory-profile latency|balanced|capacity` (`SKEG_MEMORY_PROFILE`,
`memory.profile`) chooses where disk indexes keep their graph and TurboQuant
codes, and the query cache's size (64, 16 or 4 MiB; an explicit
`--query-cache-bytes` wins). The default, `latency`, keeps today's placement.
`--graph-mmap` and `--tier-mmap` still apply, on top of the profile.

A disk index now keeps its placement through everything that rebuilds or reopens
it: create, flush, run merge, consolidate, delete patch, and its runs at the next
open. Before this, a mapped index came back onto the heap after its first flush
or consolidate, without saying so. `SKEG.VINDEX.INFO` reports each index's
`graph_backing` and `codes_backing` (`heap`, `pageable` or `mixed`).
`SKEG.CAPABILITIES` reports the profile and the placement it asks for. A tier
cache that could not be mapped logs a warning naming the index.

### A flush that failed says so

`flush_batch` returned `()` in both group committers and the `Flush` message
answered `Ok(())` whatever happened, so `VLog::flush()` reported a barrier
over a batch whose write returned `ENOSPC` or whose sync returned `EIO`. The
shard's shutdown discarded the result outright. Individual writers were
already told the truth; the caller who asked for the barrier was not, and
nothing outside the process counted the failure.

Both committers now return `io::Result<()>` and the reply carries it. The
shared (device-global) committer aggregates per file: one file's failed write
no longer takes the healthy files' writers down with it, and no longer buys
the flusher an `Ok(())` - the error says how many of the batch's files did not
commit, and keeps the `ErrorKind` when they all failed the same way, so a
caller looking for ENOSPC still finds it.

Every failed flush ticks the new counter `skeg_vlog_flush_failures_total`
(`/metrics` and `SKEG.STATS`), including the three that have no request caller
to answer: a full batch, the batch timer, and the last flush as the committer
shuts down. There is no healthy value above zero. A final shard failure is
aggregated with failures from every other shard, logged, and makes the server
process exit non-zero.

An explicit flush is now a **barrier**, not just the batch in front of it.
Both committers count the bytes they have written that no sync has covered,
and `flush()` syncs while that count is above zero whatever tier the pending
batch asked for. This matters because `Relaxed` is a client-reachable tier:
`PAYLOAD_DURABILITY` is the durability of every VSET payload blob and of four
tombstone sweeps, and a sweep is N deletes with no durable write behind them -
so the flush that followed used to answer OK over bytes living in the page
cache. The shared committer keeps the count per file, because its batch path
syncs one file by design. The cost falls only on `flush()`, which the server
calls once per shard at shutdown.

`SKEG_DURABILITY_MODEL=device-global` is now **refused off Apple**, with a
warning naming the reason. It selects a committer that issues one durability
call for a batch spanning several files, which is a barrier for all of them
only where that call is device-wide: `F_FULLFSYNC` plus `F_NOCACHE`, both
macOS-only. On Linux `fsync(2)` covers one file, so the same code acked every
other file in a batch as durable over pages nothing flushed. `per-file` stays
selectable everywhere. This was reachable only by setting the variable; the
compiled default was never affected.

A cancelled append no longer reads as a failing disk. An entry whose file was
detached before the batch reached it - the caller hung up - used to tick
`skeg_vlog_flush_failures_total`; it now ticks
`skeg_vlog_commit_orphaned_entries_total`, which is benign.

Nothing about which bytes go where changed, and the durability tiers
themselves are untouched. `docs/adr-flush-barrier.md` records the contract, the
platform facts it rests on (notably: on Apple `sync_data` is `F_FULLFSYNC`, so
`Kernel` and `Power` are one primitive there), and the three things it still
does not fix - among them that no client-visible barrier exists on either
wire.

### A refusal now says whether retrying is worth it, on both wires

A request can be refused before it runs for half a dozen reasons, and the
only thing a client needs from any of them is whether sending the same
request again is worth doing. That bit was decided in three unconnected
places and spelled in two unconnected ways. The ingress budget wrote the
word `BACKPRESSURE` at the front of a string and the RESP3 handler
passed it through by matching on that PREFIX; the shard worker wrote the
same word at the front of a different string for the memory governor and
wrote nothing at all for the quota, so a tenant at its ceiling got a
plain `ERR` and looked, from outside, exactly like one that had stopped
writing. The binary protocol had no way to say it: every refusal arrived
as `ErrCode::Internal`, which tells a caller to give up, with the word
buried as prose at byte 16 of a message.

**One classification, two spellings.** `AdmissionError::retryability` is
now the only place the bit is decided, and both the RESP3 code word and
the native error code are DERIVED from it rather than chosen beside it -
there is no way to write a retryable refusal that does not carry the
retryable code. Every match in it is exhaustive, so a refusal added later
does not compile until somebody classifies it. No code outside a test now
decides anything from the text of an error.

**`ErrCode::Backpressure = 0x04`, additive, no version gate.** The three
existing codes keep their bytes. It has no gate on purpose: the refusal
that matters most is taken at accept, before any request exists, so
there is no negotiated version to gate on - and released clients carry
the byte rather than match it exhaustively, so a build that has not been
updated behaves exactly as it does today. `ErrCode::from_u8` answers
`None` for a byte it cannot name, never a substitution: handing back
`Internal` for an unknown code is a client inventing a classification the
server never sent. Full table in `docs/observability.md`.

**A full VSEARCH pool now says `BACKPRESSURE`, not `ERR`.** *(RESP3 wire
change, one error line.)* The bounded search pool refusing before it
scatters is the most obviously momentary refusal the server has - what
fills it is other traffic, and other traffic ends - and both wires agreed
it was permanent. They agreed on the wrong answer: a client told `ERR` on a
full queue does not retry, which is the only sensible thing to do. RESP3
now sends `BACKPRESSURE vsearch queue is full` (the text is unchanged, only
the code word in front of it) and the native wire sends `0x04`.

**A frame over the connection's allowance is refused by name.** The
parser catches a declared payload larger than the allowance on the 24
bytes that declared it, and the server then closed the socket without a
word - which a client reads as a network fault and answers by
reconnecting and sending the same frame. That is a loop. It now gets one
`Err` frame naming the limit and the length.

**How far the classification reaches.** It covers every refusal the SERVER
decides. For one a tenant backend decides it covers the leading code word
and nothing more: `AdmitRejected` is `struct { message: String }`, written
by a backend outside this tree, and its contract promises only that the
string is a complete RESP3 error line beginning with an uppercase code. The
engine reads that word, passes the line through **untouched** - a client
that routes on `RATELIMITED` keeps routing on it - and derives the native
byte from it, so a rate limit is `0x04` there. A message with no code word,
or one this build does not know, is treated as permanent (the safe answer:
guessing that an unclassified refusal clears is how a client loops) and
counted by `skeg_backend_refusal_unclassified_total`, with a warning naming
the message. Giving `AdmitRejected` a typed `Retryability` is the straight
fix and belongs to a revision that may break the trait; it is deliberately
not this one.

**SDK note.** Clients that want the distinction need one change each:
`skeg-client-rs` currently maps any unknown code byte to
`ErrCode::Internal`, and `skeg-py` and `skeg-gleam` carry the raw
integer and need a constant plus a `retryable` accessor. Until then a
retryable refusal is reported as an ordinary error, which is what
happens today.

**On RESP3, `is_retryable` must be a table, not a prefix.** There are now
TWO retryable code words: `BACKPRESSURE` for every refusal the server
decides, and `RATELIMITED` for a tenant backend's rate limit, which is
passed through exactly as the backend wrote it so existing clients keep
routing on it. A backend may also emit a third word this server has never
seen; the server calls that permanent and counts it in
`skeg_backend_refusal_unclassified_total`, and a client should do the same
rather than guess. `starts_with("BACKPRESSURE")` is not the rule and never
was on the backend path. The native wire has no such ambiguity - one byte,
and `ErrCode::is_retryable` answers for it.

### The memory budget and the ingress class reach `/metrics`

`SKEG.STATS` assembled them by hand in its own handler, so the two
numbers that say whether the server is about to start refusing were
visible only to whoever typed a Redis command; a Prometheus scrape saw
neither. Both objects publish themselves now, to the registry both
surfaces read, so the reply and the scrape carry the same series by
construction rather than because two blocks of formatting were kept in
step.

Both state gauges become **state sets**: all their series on every
scrape, exactly one at 1. Alert on
`skeg_memory_budget_state{state="unknown"} == 1` rather than on
`absent()` - which is what an alert had to use when only the true state
was emitted, and which also left a dashboard showing the previous state
until its series went stale. `skeg_memory_headroom_bytes` stays absent in
the states where nobody could read it: publishing 0 there says "no room
left", which is a different fact.

New counter `skeg_quota_refused_total`.

### `GET` and `MGET` measure the answer before they fetch it

The reply-side reservation added for mutations, `SKEG.VSEARCH`,
`SKEG.VGET` and `SKEG.VGRAPH` skipped the two KV reads on the grounds that
neither is pipelineable, so no one connection can accumulate several of
them. That bounds the MULTIPLICATION and not the SIZE. `MGET k1 ... kn`
names its keys in a few hundred bytes and each value behind them is
bounded only by `MAX_BULK_LEN` (64 MiB); every value was materialised into
the reply frame first and charged afterwards, so the governor read the
peak off an allocation that had already happened - on any number of
connections at once.

Both wires now take the length from the INDEX before reading a byte of
any value. A key's padded on-disk record size is already in the in-RAM
index (one hashmap lookup, no segment touched); the sizes are summed with
checked arithmetic, the sum is reserved against the connection's ingress
allowance, and only then are the values fetched. A read that does not fit
is refused with the existing admission classification - `-ERR ingress
budget: ...` on RESP3, `2` `InvalidRequest` on the native wire - and
nothing is fetched.

Each fetch then carries the size that was reserved for it. Between the
measurement and the read another writer can overwrite the key with a
larger value; `VLog::get_bounded` checks the same `IndexEntry` the `pread`
allocates from, in the same borrow, before the allocation, so a value that
grew in that window is refused rather than materialised.

`EXISTS` changed for a stronger reason: it fetched every value in full and
discarded them all to answer with one integer. It counts index entries
now.

`Op::Vget` on the native wire joins `native_reply_upper_bound`; RESP3 has
reserved that bound since 0.8.0's earlier tranche, and the binary wire
answered with the same vector under no bound at all.

A measurement that goes stale is **retried once**, not refused. Failing
closed on a legitimate four-byte `GET` because another client happened to
write that key is a denial of service the client cannot fix, and it
happened: 4 refusals in 4000 reads under a writer alternating 1 KiB and
256 KiB, and with certainty for a key created inside the window (an absent
key measures as zero). The read re-measures, re-reserves and fetches
again; only a value that has moved a second time is refused, as a
**retryable** condition whose message names the value's size, not the
request's.

**`MGET` is capped at 4096 keys**, refused with the same typed
classification `SKEG.VMSET`'s item cap uses, checked before the first
allocation. A key costs about nine bytes on the wire and about 256 bytes
in the structures that answer it; without a cap the cheap side of that
ratio was the client's. The cap also bounds the shard batch, which is one
request per shard.

**What this costs.** One extra shard round trip per KV read (an mpsc send
and a oneshot; no IO), a reservation taken against the PADDED record size
(which over-states the value by the record header, the key, and up to 127
bytes of padding per key), and a flat 256 bytes per key reserved for the
preflight's own structures. Under a tight class a large `MGET` that would
just have fitted can be refused. Three counters make it visible:
`skeg_kv_read_bytes_total` (value bytes materialised by a read, counted at
the shard), `skeg_kv_read_refused_total`, and
`skeg_kv_read_remeasured_total` (reads whose measurement went stale and
were retried).

### What the network may hold is now part of the memory budget

Every limit on incoming bytes was per connection, and the connection
semaphore multiplied it. RESP3 checked its 129 MiB frame ceiling against
the buffer's LENGTH while `BytesMut::reserve` doubles its capacity, so
one legitimate `SKEG.VMSET` reached 256 MiB of buffer and the parser
copied on top of that; a thousand connections was 256 GiB before the
memory governor was consulted about anything, because nothing consults it
until a command exists and no command exists until the frame is whole.
The binary protocol had no connection limit at all, an eager 64 KiB
buffer per socket, and a frame header that allocated its declared
`payload_len` before a byte of it arrived - 24 bytes bought 16 MiB.

The reply buffer was the other half of it, and it was worse: `out` is
per connection, cleared but never trimmed, and `BytesMut` does not give
capacity back. One `SKEG.VMSET` of 4096 failing items - one reply line
each, each capped at 256 bytes - left that buffer at 2 MiB for the rest
of the connection's life.

**The budget covers what a connection holds, not what a request peaks
at.** Socket buffers in and out, for as long as the connection holds
them - not the decoded frame tree, the parsed vectors, or the fan-out of
one command into concurrent per-item work. That memory belongs to a
request, is gone when the request is answered, and charging it would
charge the same bytes twice. What bounds it is the request's own limits:
`MAX_VMSET_ITEMS`, `MAX_VMSET_BYTES`, and now `VMSET_INFLIGHT`.

**Ingress AND egress are now a class inside the same budget the delta
uses.** A connection reserves through the same `MemoryGovernor`, so a
byte a socket holds and a byte a delta holds compete for one headroom
figure and show up in one total. Inside that budget the network gets a
class cap - 25% of usable headroom by default - and inside the class each
connection gets a quarter as its allowance. A connection is charged for
the CAPACITY of its read buffer plus its reply buffer, times two for the
parse copy that is live at the same time, in 512 KiB steps, granted
before the buffer grows and given back when it drains. The reply buffer
is handed back the moment the reply is on the wire.

Requests are refused when the budget cannot cover them; replies are not.
A reply answers work that has already committed, so withdrawing it would
make a client retry a batch that has been applied. When a reply's buffer
takes the connection past its allowance the answer still goes out and the
overshoot is counted on `skeg_ingress_reply_over_budget_total` - the one
place the budget is knowingly exceeded, and it is visible rather than
silent. Read that counter as "a reply could not be charged", not "a reply
was large": under a full class it ticks for any reply at all, a
seven-byte `+PONG` included.

Both listeners take the same route: a floor reserved at accept, before
the connection permit and never awaited (a budget awaited at accept is a
listener that stops accepting); a refusal answered by name rather than a
socket shut in the peer's face. The binary protocol joins the connection
semaphore, raises the descriptor limit at boot, starts its buffer at the
floor, and builds its frame parser with the connection's allowance so a
declared length too large to hold is refused on the header.

Both parsers now allocate for what arrived rather than for what was
claimed: the native payload buffer starts empty and grows from real
bytes, and a RESP3 aggregate reserves the smallest of the count claimed,
the existing 1024-slot ceiling, and the number of frames the buffered
input could possibly contain.

**One request's fan-out is now bounded too.** `SKEG.VMSET` answers per
item, and to do that the coordinator spawns one task per item - which was
unbounded, so a maximum batch was 4096 concurrent item writes on one
connection and four million at the default connection limit. That is
per-request memory and the ingress budget does not charge it: the budget
covers the socket buffers, not the tree a single request expands into
while it is being served. The window is now 64 (`VMSET_INFLIGHT`), one
task out and one in, so results stay in request order and a panicking
item still cannot take its siblings with it - both of which a buffered
stream would have cost.

Measured 2026-09-03, macOS arm64, release, driving `ShardSet::vmset`
directly so the figure is the fan-out alone: 24 callers with one
4096-item batch each cost **+208.0 and +209.9 MiB** resident unbounded,
against **+25.0 and +28.0 MiB** with the window - 8.7 MiB per caller down
to about 1.1. Batch throughput over seven runs of each: median 153,091
items/s unbounded against 147,689 bounded, best 168,215 against 182,715.
The window costs about three and a half per cent of the median and the
run-to-run spread is wider than that, so 64 stands; nothing larger was
needed.

**What clients see.** A refusal that will not change - a frame larger
than one connection may ever hold - comes back as
`ERR ingress budget: this connection may hold at most N bytes and the
frame needs M`, and means the batch must be split. A refusal that is
momentary - the class is full, or the governor has no headroom - comes
back as `BACKPRESSURE ingress budget: ...` after the connection has
stopped reading for `SKEG_INGRESS_STALL_MS` (500 ms) waiting for room,
and should be retried. On the binary protocol the same text arrives in an
`Internal` error frame with request id 0: the native error enum has no
retryable code yet, which is separate work.

**Declare this before upgrading.** In a 256 MiB container the arithmetic
is: 150 MiB of headroom, less a 64 MiB reserve, is 86 MiB usable; a
quarter of that is a 21.5 MiB ingress class; a quarter of the class is
one connection's 5.375 MiB charge, which is 2.7 MiB of buffer. A
`SKEG.VMSET` at the 129 MiB frame ceiling no longer fits, and is refused
by name where an earlier build accepted it and was OOM-killed part-way
through. Raise `SKEG_INGRESS_BUDGET_BYTES`, or give the container more
memory, if you send frames that size. Off Linux, where there is no cgroup
to read, the class cap is a static 1 GiB or four maximum frames if that
is larger - it is the larger, so nothing narrows on a machine with no
limit at all.

**When the headroom cannot be read there is no class cap at all.** A
limit applies, the governor cannot say how much room is left, and
refusing every connection would turn an accounting fault into an outage -
so each connection gets its 8 KiB floor without a reservation and nothing
may grow past it. The only ceiling left is `SKEG_MAX_CONNECTIONS`: the
floors total `max_connections x 8 KiB`, counted by nothing, which is
8 MiB at the default and whatever the flag says otherwise. That product,
not the 8 MiB, is the constraint when raising it.

One more number worth stating: the factor of two in the charge covers
both the parser's copies and `BytesMut::reserve`'s over-allocation, which
doubles and can leave capacity above the figure just charged. Measured at
eight full `SKEG.VMSET`s of 623 KiB each (2026-09-03, macOS arm64) the
resident cost was 1.35x the charge - class peak 1.5 MiB against RSS
+2.0 MiB. The factor holds, with no margin to spare if either passenger
grows.

`SKEG.STATS` reports `skeg_ingress_state` (known / default /
unreadable), `_cap_bytes`, `_held_bytes` and
`_per_connection_max_bytes`. Five counters - refusals at accept,
refusals of growth, stalls, accepts made while the budget could not be
read, and replies that took a connection past its allowance - go to the
telemetry registry, so those also reach `/metrics`;
the gauges do not, for the same reason the existing memory gauges do not,
which is that both are assembled inside the `SKEG.STATS` handler. See
[docs/observability.md](docs/observability.md) for the sizing table.

Measured 2026-09-03, macOS arm64, release build:

- A thousand idle RESP3 connections against the real binary hold
  8,200,192 bytes - 8,192 per connection, exactly the floor. Sixteen
  connections each dribbling a 64 MiB bulk peak inside the class cap
  instead of at sixteen times one connection's ceiling.
- Pipelined RESP3 throughput, one connection, 20,000 `SKEG.VSET` at
  dim 128, eight runs of each build back to back: best 135,246 ops/s on
  the unchanged build against 136,335 here, medians 132k against 128k;
  re-measured after the reply buffer joined the budget, best 137,848. The
  spread within one build (99k to 138k) is several times the difference
  between builds, so this measures "no regression the probe can see", not
  a speedup or a slowdown.

### A tenant is not something a client can spell

A vindex map key carries its tenant as a `<32 hex>::<name>` prefix, and five
places read the owner back OUT of that key and act on it: `ERASE TENANT` to
decide what to destroy, the payload warm-up at open to decide whose blobs to
read, two blob sweeps to decide what to reclaim, and the tiering stats to
decide which tenant to report. That is sound only while the prefix can only
have been written by the server, and it could not be - the name charset
allowed `:`, tenant `0` is stored unscoped, and the native binary protocol is
always tenant `0` with the client's raw name. So a client could create an
index literally named `<another tenant's 32 hex>::x`, and all five sites read
it as that tenant's: `ERASE TENANT` for the named tenant deleted it - vectors,
payload blobs and quota - while reporting zero indexes erased, and that tenant
could no longer create its own index of that name.

**A raw, client-supplied vindex name containing `::` is now refused at
create**, on the RESP3 command, on the native protocol, and on the library's
`ShardSet::vindex_create`. A caller that has already scoped a name against a
tenant it authenticated uses `vindex_create_scoped` instead; in this
repository that is the RESP3 layer, which refuses the separator in the raw
name before prepending its own prefix. Nothing else changes: a name without
`::` behaves exactly as before, and existing indexes keep their keys.

**Upgrading a store an earlier build wrote.** The door only stops NEW squats.
A key an earlier build let tenant 0 create in the exact form
`<32 lowercase hex>::<name>` round-trips, so it survives the registry check
below and goes on being attributed to the tenant its name spells: `ERASE
TENANT` for that tenant still destroys it (and now counts it). Nothing can
distinguish it from a legitimate index of that tenant, so nothing tries: grep
each shard's `vindexes.registry` for `::` and confirm every scoped key belongs
to the tenant it names.

At open, the registry additionally refuses any key that
`scope_key(unscope_key(k))` does not reproduce, naming the key in the error. A
key the server's own round trip does not reproduce cannot have been written by
the server, so there is no owner to serve it under - and serving it under a
guess is the misattribution the create door exists to prevent. The registry
format is unchanged.

An earlier build could write such a key - `<32 UPPERCASE hex>::x` is the
reachable form - and the whole shard then refuses to open, naming the key.
There is no flag to skip it and no tool to rewrite it, so the repair is by
hand: with the server stopped, replace those bytes in the shard's
`vindexes.registry` with a same-length name (lowercasing the hex restores the
attribution the key was meant to have; replacing `::` makes it tenant 0's) and
rename `vindex-<old key>/` to match. Same length keeps it a byte substitution -
the entry carries a `u16` name length. Do not delete the registry: the next
write rebuilds it from what it read, and an empty one drops every index on the
shard.

**`ERASE TENANT` now removes the tenant's semantic routers.** It swept the
router map with a prefix built by hand from the tenant `u128`, whose `Display`
is decimal (`42::`), against keys carrying the tenant's 32 hex digits. The
prefix matched nothing, so no non-zero tenant ever lost a router: an erasure
that reported success left the centroids trained on the erased vectors both on
disk and loaded. The prefix now comes from the same helper that writes the
keys.

**Every native-protocol op that takes an index name refuses `::` too.** The
create door stops a client MAKING a key that reads as another tenant's; it
does not stop one NAMING a key that already exists. A tenant's index, created
over RESP3 from an id the server authenticated, was just a string to the
native listener, which has no tenant of its own - so `VGET` read that tenant's
vectors, `VSET` wrote into its index, and `VDEL` and `VINDEX.DROP` destroyed
them, from a connection that authenticated as nobody. `VINDEX.CREATE`,
`VINDEX.DROP`, `VSET`, `VGET`, `VDEL` and `VSEARCH` now share one name check,
so an op added later cannot quietly skip it. Native `VINDEX.LIST` takes no
name but had the matching hole: it listed every index of every tenant, and a
scoped name is the tenant id in hex, so it enumerated the tenants too. It now
hides scoped names, the same rule RESP3 applies to an anonymous connection.
All of this matters where the native listener is exposed over a store a
multi-tenant RESP3 listener also serves; a single-tenant store has no such
names.

### The disk quota holds against the engine's own maintenance

`max_disk_bytes` had come to cover every client write - KV `SET`, `MSET`,
`APPEND` and the payload blob of `SKEG.VSET`/`SKEG.VMSET`, one counter and one
check for all of them - but one INTERNAL write still bypassed it. The boundary
replica `SKEG.VINDEX.OVERLAP` writes is a second permanent physical copy of a
row's payload blob on a second shard, and it went out with no limit attached:
the counter saw the copy, nothing refused it, and a tenant sitting exactly at
its ceiling could be carried one blob past it for every row it replicated,
through a command it issues itself. The quota was a limit on what the tenant
wrote, not on what the tenant held.

**A replica that does not fit is now skipped, not written - and the run still
completes.** The tenant's limit rides into the replica's write like any client
write, and the refusal (which happens before a byte is appended and before the
vector commit, so nothing is left half-written) is treated as "not this row"
rather than "not this overlap": a boundary replica is an optimisation - the row
is reachable through its primary either way - and failing the run would strand
a maintenance operation for a tenant whose only offence is being at its own
limit. Every other refusal still fails the run. Each skip ticks
`skeg_overlap_replicas_skipped_quota_total`, without which an under-replicated
boundary is indistinguishable from a boundary with nothing to replicate; a
later run replicates whatever fits by then.

The other internal relocation, the reshard MOVE, keeps no disk limit and now
has a test rather than a paragraph: it writes the destination copy and deletes
the source, so a tenant's counted bytes are identical on both sides of it, and
it is over the limit by at most one blob record for the width of one row.

**What the number does and does not include** is now written down rather than
implied: it counts the tenant's LIVE vLog bytes, so the vector index files
(bounded by `max_vectors` instead), dead records still waiting for compaction,
and the native listener's tenant `0` writes are outside it. See
[`docs/multi-tenancy.md`](docs/multi-tenancy.md#per-tenant-quotas) and
[`docs/adr-payload-transaction.md`](docs/adr-payload-transaction.md).

### A tenant's vector quota survives a restart

`max_vectors` counted a tenant's rows in process memory only. Nothing put the
count back at startup, so a tenant sitting at its limit got its whole budget
back by restarting the server: the limit was a limit per uptime, and a store
could grow past it as often as it was restarted.

**Every open now counts what the shards hold, before the listener binds.** The
count is taken inside the readiness barrier that already existed, out of the
same pass over the live rows the payload-blob reclamation makes, so no vindex
is walked twice. A restart no longer changes what a tenant may write.

It counts LOGICAL rows, which is what the quota always meant. A semantically
resharded index keeps a second physical copy of every boundary row, and a
crash between a move's write to its destination and the delete of its source
leaves another; those are one row each, deduplicated by id across shards the
same way the owner map picks a primary. An index with no router is
hash-placed - an id lives on exactly one shard - and its shards simply add up.

An index's rows are counted against the tenant its scoped registry key names,
which is the same key a write from that tenant resolves through. On a store
written before `::` was refused in raw names, a squatted key is still
attributed to the tenant it spells - see the upgrade note above; the count now
follows that attribution as well as the erase did.

The rebuild only STATES what is there: it never refuses. A tenant found over
its limit - a limit lowered underneath it, or a store grown past it by the
restarts this closes - keeps its rows readable and is refused its next write,
which is what a quota means. A read-only (`--mode serve`) open counts nothing:
it admits no writes.

**Dropping an index credits back what the tenant spent, not what the shards
held.** A drop used to give back each shard's PHYSICAL rows, and a resharded
index keeps a second physical copy of every boundary row - so dropping one
returned more slots than the tenant had ever taken, the counter saturated at
zero, and the tenant could then write a whole further `max_vectors` on top of
what it already held until the next restart. Reachable with four ordinary
commands: create, reshard, overlap, drop. The credit is now decided by the
coordinator, from the owner map, which counts one entry per logical row
however many copies of it exist; a hash-placed index still credits per shard,
where the two numbers are the same. `ERASE TENANT` states zero once every
shard has answered, for the same reason: a tenant with no indexes left holds
nothing, and no sum of fragments is that fact.

One case is left, and it errs the safe way: dropping a committed index that
will not open credits nothing at all, because only the open index knew what it
held, so the tenant stays charged until the next open counts again.

**A DROP of a routed index can now be slow.** The logical credit is read from
the owner map, and if nothing has needed that map yet this uptime it is built
first, with one `LiveIds` round trip to every shard - O(rows) work inside a
command that used to be O(1) on the accounting side. Measured at **77.7 ms for
a 5000-row index over 2 shards dropped immediately after an open**; a map that
is already warm costs nothing. It is the first drop after a restart that pays,
and only for an index that was resharded.

**A vindex router sidecar that will not read now fails the open**, naming the
file. It used to warn and be skipped, which left the index looking unrouted:
point ops placed by hash over rows a reshard had moved, and the vector count
doubled where an overlap had replicated. This applies to a read-only
`--mode serve` open too, which now also refuses to start: a replica routing by
hash over re-partitioned rows answers wrongly whether or not it can write.

**Known gap: a sidecar that is MISSING is not detected, and costs the same.**
An absent sidecar is legitimate - an index that was never resharded has none -
and nothing on disk distinguishes that from the sidecar of a resharded index
being deleted or not restored from a backup. In the second case the index
opens as unrouted and the count doubles exactly as the corrupt case used to:
**79 against 40 logical rows**, measured. If a vindex was ever resharded, its
`router-<name>.bin` must be present; check for it after any restore or manual
cleanup of the store root, and either put the file back or reshard the index
again, which writes a new one. The fix that would close it is recording in the
vindex registry that an index is routed, so a missing sidecar becomes a refusal
like a corrupt one; the registry does not carry that today.

### A vector and its payload are one write

`SKEG.VSET name id vector payload` published the vector first and its blob
afterwards, so a failure in between was reported to the client as a failed
write while the vector stood: a search returned a row the client had been told
did not exist, carrying no payload or the payload of the value it had just
replaced. `SKEG.VDEL` had the same shape - the tombstone is durable before the
blob is reclaimed, and a failure reclaiming it reported a delete that had
happened as one that had not.

The order is now stage, commit, reclaim. A blob's key carries the index's
GENERATION and the row's VERSION, so a blob belongs to one copy of one
incarnation of a row; it is staged at the key of the version the write is about
to take, which no live row carries and nothing can read; the WAL record that
publishes the row names it, and IS the commit point; everything after that logs
and cannot fail the call. For the crash class `Relaxed` covers - process death -
the pair is now atomic with no fsync. Under power loss exactly one skew is
reachable, a vector whose blob did not survive, and never the reverse. See
[`docs/adr-payload-transaction.md`](docs/adr-payload-transaction.md).

The generation also closes a hole a comment used to document: a vindex name is
reusable, the drop's blob sweep runs after the catalogue has already stopped
naming the index, and a failure there left blobs that the next index of the
same name served as its own. Blobs no live row names - staged for a commit that
never landed, superseded by one that did, or left by an unfinished drop - are
collected in one pass at open, inside the readiness barrier.

**On disk.** The vindex registry becomes `SVI3`, sixteen bytes wider per
record; `SVI2` still reads, and an index recorded by it reads as the LEGACY
generation and keeps reading its blobs at the pre-generation key, so a store
written before this opens and answers as it did. `payload.idx` becomes version
2 and carries the generation; a version 1 file is refused and rebuilt from the
log. An older engine does not open an `SVI3` registry - it already could not
open this version's stores, see the WAL note below.

**Breaking on the wire.** `SKEG.VMSET` replies with an ARRAY of n - `+OK` or
that item's own error, in request order - instead of one integer. It also
stopped aborting siblings: the previous body awaited a `JoinSet` with `??`, and
a `JoinSet` cancels its outstanding tasks when it is dropped, so one malformed
item could cancel a sibling that had already committed its write and had not
yet published the row. That row was durable, acknowledged and unreachable.

### One placement authority per index

A routed vindex's owner map says which shard holds each row. Point ops read it
to decide and write it to record; `rebuild_owner_maps` scanned every shard and
then replaced the whole map. Nothing ordered the two, so a publish whose scan
predated a point op undid that op's record - and both directions were real
losses.

A `VDEL` read the map four times (shard, version, replica slot, removal) with
shard round trips between them. A publish landing in one of those gaps sent the
delete to the shard the row had already left: the client got `false` while the
row stayed live and searchable, and because the delete "did not exist" its map
entry was never removed either. It reproduced on real rows in 30-70%
of runs. A `VSET` in the same window committed on its new owner, published its
entry, and had the entry replaced by the rebuild's pre-scan copy - which names
the shard the VSET's own cleanup had just emptied. An acknowledged write, and
nothing could read it. A `VINDEX.DROP` during a first reshard counted the rows
the reshard had moved so far and left the tenant charged for the rest.

Each index now has one authority: a `tokio::sync::RwLock` per scoped name.
Exclusive for a rebuild (the scan AND the publish) and for the removal of an
index's derived state; shared for the whole decision-and-commit of `VSET`,
`VDEL`, `VGET`, `owners_of`, `SKEG.CHECK`, the drop's cardinality read, and
each row of a reshard or an overlap. PER INDEX, so a reshard of one tenant's
index does not stall another tenant's point ops. Lock order is
`placement -> owner stripe -> shard mailbox`, documented in the module and
enforced by making the owner map reachable only through accessors that take the
guard as an argument. `VSEARCH` stays outside it deliberately - it uses the map
only as a tie-break after comparing versions - and says so.

No wire change: the epoch behind the lock is internal. Measured 2026-09-04,
release, dim 16, 2 shards, quiet machine: the exclusive window is 829 µs at
20k rows (799 µs before) and 10,1 ms at 200k (10,3 ms before), and routed
point ops are at parity (VSET p50 41,5 µs / p99 87,2 µs against 43,7 / 115,5;
VDEL 11,5 / 29,4 against 12,0 / 63,3). See
[`docs/adr-placement-authority.md`](docs/adr-placement-authority.md) for the
security definitions and what is still open - chiefly that the 200k window is
the one every reader of that index waits behind.

### A vector row says which copy of it is live

A vector id can have more than one physical copy at once - mid-reshard, as a
boundary replica, as the leftover of an overwrite whose cleanup failed - and
which one was LIVE was inferred from position: the higher LSM layer, the lower
shard number, the order a map happened to be iterated in. Position is not
identity, and three losses followed, all silent. A `reshard` republished rows a
concurrent `VSET` had replaced (63 of 240 on the run that pinned it), acking the
overwrite and then undoing it. An `overlap` replicated rows a concurrent `VDEL`
had removed, leaving a searchable copy no map pointed at. And a restart promoted
whichever copy of a duplicated row sat on the lower shard, so `VGET` and
`VSEARCH` agreed on the value the overwrite had replaced.

Every row now carries a version: allocated by the write that creates it, carried
unchanged by anything that only relocates it, higher wins, and equal versions
fall back to the old positional rule so nothing changes for data at rest. It is
persisted in the delta WAL (`SKWL\x03`, which also reserves a payload reference
for the next change) and in a `versions.bin` column per segment, published by
the same rename as the graph. V1 and V2 WALs still open and read as legacy;
promotion happens at the first fold, never at an open. See
[`docs/adr-vector-version.md`](docs/adr-vector-version.md).

The owner-map rebuild reads the base's version column directly, so a cold start
is now cheaper WITH versions than it was without them. Measured 2026-09-02,
release, 200k rows on a folded base, best of three: 0,6 ms for the live ids
alone before this change, 2,1 ms through a per-row version lookup (the first
version of it), 73 µs for the column read that shipped - cheaper than the ids
alone because it also skips a sort and dedup that only exist to merge layers
that are not there. `rebuild_owner_maps` end to end, 20k rows over two shards,
is unchanged at ~0,5 ms.

**Breaking on disk, no downgrade path.** A store created or folded by this
version does not open on `skeg-vector` 0.1.9 or earlier. It is not limited to
stores that have been folded: the WAL header is written at CREATION, so every
disk vindex created by this version is already `SKWL\x03`, and the published
engine's header check REFUSES an unknown `SKWL` version rather than ignoring
the file - the open fails. `versions.bin` is harmless by comparison; an older
engine never looks for it. Rolling back means restoring a copy taken before the
upgrade.

### `create_empty` refuses a directory that already holds an index

`DiskVamanaIndex::create_empty_with_tier` called `create_dir_all` and then
wrote an empty graph, vectors, `CURRENT` and WAL over whatever was there.
The server guards its own call site; embedders did not. `skeg-rigging-skeg`
0.1.3's `Tenant::open` decided whether a tenant existed from its metadata
sidecar, which only `flush` writes, so a tenant that inserted and never
flushed lost its vectors on the next open (reproduced: one vector, then
none). A tier file or a `CURRENT` pointer now makes `create_empty` fail
with `AlreadyExists`: a repeat of that mistake by any caller is an error,
not a silent wipe. `skeg-multi-tenant` requires `skeg-rigging-skeg` 0.1.4,
which reopens such an index and writes the sidecar at create, and pins
the scenario in `tests/reopen_without_flush.rs`.

The `open_scoped` perf gate timed the creation of a new tenant per
iteration; a durable create is four fsyncs (~10 ms on APFS) and could
never meet 5 ms - which is also why the gate only turned red once the
crate embedded the workspace engine instead of the fsync-less 0.1.3. It
now creates in the warm-up and times the reopen.

### A release is one gated transaction

`release.yml` used to run `publish-crates` and `build-binaries` side by
side, both waiting only on the tag-ancestry guard: a crate could reach
crates.io - irreversibly - while a binary build was failing. And
`docker-publish.yml` answered `v*` tags on its own, without that guard, so
a tag the release workflow rejected still produced `:<version>` and
`:latest` images.

Now the workflow is split into build and promote. guard -> test ->
{build-binaries, docker-build} produce nothing public: each tarball is a
run artifact (it used to be uploaded to the GitHub Release by its own
matrix job, so one architecture could publish while another failed), and
the image is pushed by digest only - untagged, unreachable by any tag.
Only once all of them succeeded does promotion start: `promote-release`
creates the GitHub Release with every tarball at once, `docker-promote`
binds the digests under `:<version>` / `:latest` (the Docker workflow is
called twice, `stage: build` and `stage: promote`; it no longer answers
`v*` on its own), then `publish-crates` (irreversible), then Homebrew. A
failed build of any single target leaves nothing public behind.
`scripts/check-release-graph.rb` asserts that shape against the YAML:
every publishing job transitively needs every build job, no build job
publishes. What remains non-atomic is the promotion chain itself: it is
sequential and each step re-runnable, but a failure in crates.io or the
Homebrew bump leaves the GitHub Release and the image already visible.

Off the tag path, the Docker workflow keeps its own copy of the ancestry
guard and of the test job (workflows cannot share jobs): `:release-edge`
and any manual image dispatch are pushed only once fmt, clippy and the
suite are green on that commit (`release` has no CI run of its own, so
this is the only test `release-edge` ever sees). The ancestry guard runs on
every Docker dispatch (each one pushes at least its custom tag and
`sha-*`), so a dispatch from a feature branch cannot push an image.

A manual run of the release workflow is now always a dry run: guard, test,
binary and image builds, nothing promoted. The former `dry_run: false`
dispatch had no tag, so it would have shipped crates and tagged the image,
then failed the Homebrew bump looking for a GitHub Release that was never
created. Not in this change: SHA-pinned actions, SBOM, provenance,
cargo-deny, cleanup of untagged candidate digests left on ghcr.io by a tag
run that failed before promotion.

### The single-tenant servers refuse a network bind without an opt-in

`skeg` and `skeg-resp3` have no authentication. They now refuse any
non-loopback `--addr` (including `0.0.0.0` and `::`) unless
`--allow-unauthenticated-network` (env `SKEG_ALLOW_UNAUTHENTICATED_NETWORK=1`)
is given, and log a warning at startup when it is. The quickstart publishes
the container port on the host loopback only (`-p 127.0.0.1:6379:6379`);
the image itself keeps `0.0.0.0` inside the container and sets the opt-in,
because a container needs to bind all interfaces to be reachable through
`-p` at all. For network exposure use `skeg-server-tenant` with
`--tenant-auth --tenant-strict`, or an authenticating proxy.

`skeg-server-tenant` applies the same guard unless auth is actually
enforced: `--tenant-auth` alone (lenient mode) still maps an anonymous
`HELLO 3` to tenant ZERO, so only `--tenant-auth --tenant-strict` lifts the
check. An earlier version lifted it on `--tenant-auth` alone.

### One RESP3 connection is bounded to one legitimate frame

`MAX_BULK_LEN` drops from Redis's 512 MiB default to 64 MiB: no KV value,
vector or payload has a legitimate reason to arrive in a bigger bulk. The
per-connection ceiling is a *frame* cap (the parser yields a frame only once
the whole aggregate is buffered), so it is sized from both limits a
`SKEG.VMSET` can reach at once - 64 MiB of vectors plus a 64 MiB bulk of
ids/payloads, ~129 MiB - where it used to be ~513 MiB, more than the
256 MiB cgroup the engine is gated under. The 256 KiB read reservation is
now taken only while a frame is mid-flight and given back once the buffer
drains; a socket that never sent a byte, or that finished its last frame,
holds 4 KiB. Still open: the native protocol handler and a connection/buffer
budget owned by the governor - a thousand connections each mid-frame can
still pin a thousand ceilings.

### `skeg-multi-tenant` embeds the workspace engine

The crate reaches its vector engine through `skeg-rigging-skeg`, which
depends on `skeg-vector = "0.1"` from crates.io. That resolved to
`skeg-vector 0.1.3` next to the workspace's `0.1.9`: two engines in one
build, and the multi-tenant one was never the one this repository tests.

A `[patch.crates-io]` entry now points that dependency at
`crates/skeg-vector` (and `skeg-simd`, `skeg-platform` with it); the
rigging chain is moved to `skeg-rigging` / `skeg-rigging-skeg` 0.1.3 and
`skeg-rigging-net` / `-resp3` 0.1.1. `tests/engine_alignment.rs` asserts
that the resolved graph holds exactly one `skeg-vector`, the workspace one,
and that a tenant written through `MultiTenantRoot` reopens with
`skeg_vector::DiskVamanaIndex` directly. Still duplicated: `skeg-resp3`
(`^0.1.3` through `skeg-rigging-net-resp3`, 0.2.5 here - the caret cannot
reach a 0.2) - a transport crate, not the engine.

`skeg-multi-tenant` 0.1.0 -> 0.1.1.

### The on-disk layout is declared, not deduced

A store now carries a `LAYOUT` file at its root stating what it is: format
version, shard count, store identity, and the feature flags its files were
written with. Every server constructor asks that file and nothing else, so
there is exactly ONE place that decides how many shards a store has.

Before, the count was inferred by scanning for `shard-N` directories. The
scan was made fail-closed after serve mode was found opening one shard of an
eight-shard store - 597 rows of 5,000, recall 0.115, no error and no warning
- but a refusal still leaves the reader deducing something the writer knew
and never wrote down.

Every ambiguity is now a startup error: a failed checksum, a format version
this build does not read, a feature flag it cannot honour, a shard count that
disagrees with the caller, or a manifest that disagrees with the directories
beside it. The file is a fixed 44 bytes with a CRC32C over its body, checked
before any field is believed - the version of a corrupt file is itself
corrupt. A longer file is rejected rather than read as a prefix, so a future
writer's extra data can never be silently ignored by an older reader.

Deliberately absent: base generations and router epochs. Those advance per
vindex many times a minute and already have their own atomic per-vindex
files; putting them here would turn one rarely-written file into a contended
one, and recreate the rule-in-two-places shape behind every defect this engine
has had.

Stores written before this existed still open. A writable open adopts a
manifest once, keeping the fail-closed rules; a read-only open reads the
layout and changes nothing on disk, because serve mode runs over copies an
operator may have mounted read-only. Directory scanning survives only as
that one-way migration.

### The catalogue decides what exists, not the resident map

A vindex can be evicted from RAM without being dropped: its files stay, its
registry entry stays, and the next access reopens it. `DROP` read absence off
the resident map, so it answered "not found" for an index that was committed,
on disk, and about to come back - and a tenant erasure, which built its work
list the same way, walked past the tenant's own vectors. The KV sweep then
took their payload blobs, the call reported success, and the vectors stayed on
disk. The existing erasure test could not see it: it builds a flat index,
which cannot be evicted, and its final assertion reads `VINDEX.LIST`, which
walks the same map.

Existence is now decided by the registry. A resident miss reopens through the
same path a search uses, and only a miss there is a real absence.

An index that is committed but will not OPEN can now be dropped too. Reading
"cannot open" as "does not exist" left the store with a catalogue row nobody
could remove. Its payload blobs are reclaimed by matching the key shape
exactly rather than by asking the index for its live ids - which needs no open
index, and which also stops `DROP ev` from taking the blobs of `ev2`, whose
name it prefixes.

`LIST`, `CHECK` and `HEALTH` stop drawing conclusions from the map's silence.
`LIST` reports committed-but-evicted indexes and ends each line
`resident=k/n`, where `n` is the store's shard count, so a row whose counts
were summed over only some shards says so. `CHECK` no longer answers
`Problems([])` - nothing wrong - about an index it never opened, and an
unreadable registry is a finding rather than an error that takes the report
down with it. `HEALTH` no longer answers "no such vindex" for an index
committed on every shard and merely evicted from all of them; it reports
`not_assessed` and has a state of its own, `UNASSESSED`, directly under
`MISSING` because it carries the same information about health: none.

`DROP` now walks the shard's key space to find blobs, so it is O(keyspace) -
the property `SKEG.COUNT` and the erase sweep already declare. Measured at
36-68 ns per key, which is +9 to +17 ms across 250k unrelated keys and, by
extrapolation, under a second at ten million. `LIST` gained a per-shard
registry read: 27-71 us per shard including the round trip, +0.9 us per index.

### A catalogue fan-out that failed left the store split

`VINDEX CREATE` and `DROP` reach every shard and each shard commits into its
own registry. Nothing coordinated them: the first error was returned and the
shards that had succeeded stayed committed, so the caller got an error
describing a store it no longer had. Measured on four shards with one unable
to write: a failed CREATE left the index on three of them accepting writes the
caller believed impossible, and recreating the name with a different dim then
took on the shard that had failed while the others refused it - one name, two
dims, reported by `LIST` as a single agreed row. A failed DROP had already
removed the data from three shards, leaving the fourth unreachable through
search, still on disk, still catalogued, and back at the next open.

A name is now recorded at the store root before the fan-out starts and cleared
before any success is returned, so its presence means exactly "not
acknowledged". A create that fails is undone at once on the shards that took
it; anything left is resolved at the next open, before a shard serves
anything, and the payload blobs and router sidecar go with it.

The record names the operation, because the two do not resolve alike in one
case: when the fan-out reached no shard at all, a create that succeeded
unacknowledged must still be undone, but a DROP the store refused has an
intact index and a caller who was told it failed. On a single-shard store that
is every failed drop, not a corner.

A read-only open cannot resolve, so it refuses to open a store with an
unfinished fan-out and names the indexes, rather than serve around a
half-state. Skipping those names at open is not a guard: the first query
reopens the index lazily from the registry.

### A point read could return a stale vector

`DiskVamanaIndex::get` checked the BASE before the RUNS, under a comment
claiming the opposite ("newest run wins on a shadowed id"). A run holds a
freshly flushed delta and is therefore NEWER than the base, so any id
present in both read back at its old value: an acknowledged overwrite
stayed invisible to point lookups (SKEG.VGET, and anything built on it)
until a consolidate happened to fold that run into the base.

Search was never affected - `score_ids_quantized` walks runs newest-first
and falls back to the base - so recall stayed high while point reads
lied. That divergence is why it survived: every recall gate passed.

Measured on a settled 60,000-row index holding one run: 3,534 rows
(5.9%) returned the previous generation. With runs and delta at zero, the
count was zero - which is why a bench that consolidated between rounds
could never see it.

Precedence is now delta -> flush staging -> runs newest-first -> base.
Pinned by a test that fails against the old order with the diagnosis in
its message (cosine 0.255 to the new vector, 1.000 to the old one).

### Read-only serve mode served a fraction of the index

`bind_serve*` opened the shard set with a hardcoded count of 1. A set
written with eight shards therefore served exactly the rows that landed
in shard 0 - an eighth of the index - with no error, no warning and no
hint, answering every query with complete confidence. Measured: 597 of
5,000 vectors, before and after a consolidate; recall against the full
corpus read 0.115.

The count now comes from the DATA (`ShardSet::discover_shard_count`
counts `shard-N` directories) and is logged at open. Pinned: an
eight-shard set is discovered as eight and a reopen sees all 800 of 800
rows.

Found while chasing something else entirely - a churn-gate recall drop -
which is the usual way: the frozen-state experiment built to isolate that
bug ran in serve mode, and its impossible numbers (more re-rank budget
producing WORSE recall) were this bug, not the one under investigation.

### mmap graph validation

The mmap open route cast `graph.vmn`'s node region straight into `&[Node]`
with no per-node pass, while the in-RAM route validated every degree and
every neighbour. So the mmap route ACCEPTED graphs the in-RAM route
refuses, and the walk then followed whatever those bytes said - and a
degree past MAX_R sliced out of range, which under `panic = "abort"` is a
dead server. Both routes now run the same structural validation at open,
and `Node::slice` clamps to MAX_R so a corrupt degree can never panic a
neighbour read (which also keeps CHECK - the tool you reach for when a
file IS corrupt - safe to run). Pinned: a dangling edge and a
degree > MAX_R are each refused by BOTH routes, and a forged degree of
u32::MAX still yields a MAX_R-long slice.

### SKEG.CHECK

The operator's fsck. `SKEG.CHECK <index>` reports every integrity problem
found across the shards, or `OK` when the index is healthy; an unknown
index is an error, not a clean bill of health. Read-only and O(rows +
edges), safe on a serving index.

What it checks is exactly the failure shapes this engine has produced:
ids/graph/vectors.bin row-count disagreement, edges pointing past a
segment's rows (the mmap reader skips the per-node validation the in-RAM
reader does), a medoid outside its segment, a run directory missing its
run.ok durability marker, a CURRENT pointer naming an absent generation
slot, and - for a resharded index - a router whose dim or centroid count
disagrees with the index, or an owner map naming a shard out of range.

### Hardening

kill -9 at the four worst moments - mid-bulk-write, mid-consolidate,
mid-reshard, mid-overlap - all four reopen with zero acked ids lost, the
reshard resumes to completion, and a post-crash delete leaves no replica
ghost. The routed probe is set aside with
its numbers: 0,9445 at probe 3 against a 0,955 bar - the dense local
graphs' recall stacks onto routing coverage, so cell health (the graph
doctor and usage-driven stitching) is the dependency that reopens it.
Targeted overlap ships with tau from the measured margin distribution.

### Semantic shards

The "galaxies" idea becomes engine machinery. `balanced_kmeans`
(SPANN-style size penalty) gives every shard a semantic identity;
`router-<name>.bin` persists the centroids with an epoch;
`SKEG.VINDEX.RESHARD` physically moves every live row to its owner
(payload included, vset-then-vdel so a crash duplicates and never
loses, cursor-resumable, the search merge dedups by id); an id-to-owner
map keeps point ops O(1) and rebuilds itself lazily after open.

Live baptism on the demo: 386.047 rows moved in 22 minutes with the
count exact at every check, residual debt folded in 19s. The recall
gate then caught a real -3pt regression, root-caused to lonely queries
in the dense per-shard graphs (top-1 perfect, tail scores -0,003..-0,028;
NOT a boundary effect - margins identical); beam 256 restores parity
(0,9915 vs 0,9925 hash control) and, under a 24-user storm, the
semantic layout at beam 256 beats the old hash layout's server p99
(20,0 vs ~28 ms) at double the load with zero errors. Routed probing and boundary overlap come next.

### The full rebuild leaves the normal path

The consolidate rebuilt the whole graph from scratch on every fold: measured
O(n^1,5), 46s at 400k vectors, with the write throughput falling as 1/live-set.
The engine now folds at a cost proportional to what changed, not to what it
holds. Measured on real 1024-dim embeddings: steady fold slices of 18-21s per
125k rows at 500k and 42-54s per 250k rows at 1M (flat per-vector cost across
scale), stream/bulk recall ratio 0,995 at 500k and 0,994 at 1M, and a fold with
nothing new to add costs 13-25ms instead of a rebuild.

### Added

- **`SKEG.VGET name id`** on the RESP3 surface: the stored f32 vector as
  little-endian bytes (the encoding VSEARCH accepts), Null for unknown or
  deleted ids, tenant-scoped like its write twin. A client never re-embeds
  a document whose vector the index already holds: the demo's
  similar-search dropped from ~250ms to under 4ms by fetching the anchor
  vector instead of re-embedding its summary.

- **Permute-dot ADC kernels (default).** The 2- and 4-bit TurboQuant proxy
  scored by widening every TBL-picked centroid to f32 and paying four FMAs
  per 16 dims; the query is now quantised to i8 once per search and the
  decoded levels feed `sdot` - sixteen multiply-accumulates per instruction,
  exact i32 accumulation. Measured at dim 1024: tq2 151,6 -> 40,3 ns
  (3,76x), tq4 146,7 -> 40,9 ns (3,59x). Recall gated on 50k real mxbai
  embeddings against brute force: 0,9968 -> 0,9970. `SKEG_TQ_QI8=0`
  restores the f32 path. An `sdot` kernel also backs `dot_int8` on aarch64
  (the baseline-NEON `vmull` kernel measures slower than the
  auto-vectorized scalar and stays undispatched); the 100k-vector flat
  scan drops 23,8%.
- **Int8 walk proxy for the build** (default on; `SKEG_BUILD_INT8_WALK=0`
  restores the f32 walk): navigation ranks candidates by the i8 dot on the
  sdot kernel at a quarter of the memory traffic; the prune re-scores in
  f32 (mandatory, the int8-prune verdict stands). Gated at 150k real mxbai
  rows: fold 28,3s -> 14,9s (1,90x), recall 0,9878 -> 0,9880. An earlier
  1,09x verdict was invalid - measured on a binary that lacked the flag,
  i.e. two identical runs; the re-measure on the merged binary is the
  number that stands.

- **Patched fold.** `ConsolidateJob` now captures the base adjacency, and the
  fold reuses it: rows whose neighbours all survive are remapped verbatim at
  zero distance computations, rows touching dead neighbours are re-pruned, and
  new points are inserted with a single greedy+prune+back-edge pass. The full
  rebuild remains as fallback, chosen by measured shape: patched only while the
  base is at most 20% dead (the delete-patch verdict places the losing regime
  above ~25%) and the new rows do not outnumber the live base.
  `SKEG_PATCH_FOLD=off|force` overrides the route.
- **Fold concurrency budget.** Heavy maintenance builds (consolidate,
  runs-merge, delete-patch, IVF) share a process-wide budget
  (`SKEG_FOLD_CONCURRENCY`, default 2). Explicit commands park and wait;
  background maintenance skips and retries at the next tick, counted by
  `MaintenanceBudgetSkips` and the `skeg_folds_waiting` gauge. The delta flush
  is exempt: parking it froze search behind a growing flat-scanned delta,
  which was the actual latency degradation observed, not CPU contention.
- **Consolidate pace.** A serving store folds on a quarter of the cores; an
  idle one uses the whole machine (`SKEG_CONSOLIDATE_THREADS` overrides).
- **Per-kind maintenance counters.** Flush, consolidate, runs-merge,
  delete-patch and budget skips are now counted, so a soak can prove which
  path ran instead of guessing.

### Changed

- **Maintenance ladder order.** Cheap first, expensive last: flush, then
  delete-patch, then runs-merge, then consolidate. The fold used to be checked
  first, so whenever it was due the paths proportional to the change never got
  a turn.
- **The idle clause is gone.** A store that went quiet with one flush behind
  it used to rebuild its entire base (`idle && delta + run_rows >= 4096`).
  A quiet store needs its runs merged, which is what runs-merge is for; the
  fold now fires only on the geometric trigger or on a heavily-dead base.

### Fixed

- **Filtered scans paid four hash probes per id.** The phase decomposition
  under storm caught the hybrid route (58% of shard calls on the demo)
  scoring 12,3k ids at 212ns each against a 40ns kernel. In the folded
  steady state the loop now does one base lookup per id: scoring per call
  2,60 -> 1,85ms, re-rank 0,57 -> 0,23ms under the same storm. The
  scan-vs-IVF crossover re-measured on current kernels at the demo's
  regime: the exact scan wins the tail (the compiled threshold was right;
  `SKEG_HYBRID_SCAN_MAX` exists to re-measure as kernels move). The
  remaining 151ns/id is the per-id hash walk - the block-32 layout's
  target number.

- **A restart replayed everything since the last fold into the RAM delta.**
  `clean_stale_runs` deleted every run directory at open and recovered the
  whole WAL: on the demo, a restart after a 218k-row growth put 900 MB back
  into a flat-scanned delta. Flushed runs are durable graphs: `flush_finish`
  now fsyncs the run, writes a `run.ok` marker and compacts the WAL down to
  the current delta plus live tombstones; a reopen loads every marked run
  and replays only the WAL suffix. Unmarked (torn) runs stay WAL-covered
  and are deleted as before.

- **Delete-patch ran in its losing regime.** It had a lower tombstone bound
  but no upper one, and fired on a base 61% dead, where the measurement says
  it loses 3x. Past a quarter dead the ladder now routes to the full fold,
  which also gained a heavy-dead arm: without it, nothing would ever have
  reclaimed such a base, because the geometric trigger only watches run
  growth.
- **Connectivity repair scanned the whole index per stranded node.**
  `patch_connectivity` found each stranded node's attachment point by an exact
  scan over all rows: O(stranded x n) distances, ~0,5s per node at 460k rows,
  and the entire cost of the ~50s per-shard folds observed on dirty history
  with zero new writes. It now walks the graph itself (a walk from the medoid
  can only visit reachable nodes), and logs the stranded count and repair
  time.


What a restart and a filtered search actually cost, found while running a
471.918-vector corpus (HuggingFace model metadata, dim 1024, `tq2`, disk
backend, 8 shards) as a live service. Every number below is measured on that
corpus, not projected.

```
                                  before     after
open to queryable                   ~24s     10,6s
first filtered search after open  5247 ms     28 ms
vlog records re-decoded at open     472k         0
one client search counts as           8x        1x
```

Three of these were invisible in the configurations most people run: the
snapshot only paid off after a segment rollover, the search counter only
inflated on a multi-shard server, and the payload rebuild only showed up on a
restart with a filtered query.

### Fixed

- **A restart re-read the whole active vlog segment, however recent the
  snapshot.** `Snapshot::hwm` is a segment id, and its own documentation says it
  lets recovery skip segments with a *lower* id. With a single active segment
  there is no lower id, so the mechanism never engaged before the first segment
  rollover and a 512 MB segment was decoded again on every open. Snapshots now
  also record `hwm_offset`, the byte length of the active segment they cover,
  and recovery resumes there. Opening the corpus above went from 39,0s to 0,5s;
  in production the recovery counter now reports zero records replayed.

- **One client search counted as one operation per shard.** `VSEARCH` is the
  only operation that scatters to every shard, and the counter and latency
  histogram were recorded inside each shard worker. On an 8-shard server a
  single search reported 8 operations, and the histogram observed one shard's
  fragment of the work rather than what the client waited for, so both
  published query traffic and published query latency were wrong by the shard
  count. Measured on a live server: 5 searches moved the counter by 40. The
  measurement now happens once at the scatter, spanning fan-out, replies and
  merge. Nothing is lost: every shard receives exactly one message per search,
  so per-shard counters carry no information for a scattered operation.

- **The first filtered search after a restart paid for the whole reopening.** A
  filtered `VSEARCH` evaluates the payload index, and that index was rebuilt
  lazily on the first filter to arrive, reading every live id's payload blob
  from the vlog. On the corpus above that search took 5247 ms against 6 ms for
  every one after it. An unfiltered search neither pays this nor prevents it:
  without a filter only the k results' payloads are read. The rebuild now runs
  at open, inside the readiness barrier that already waits for recovery.

- **Explicit `SKEG.VINDEX.CONSOLIDATE` held the vindex write lock for the whole
  graph rebuild**, blocking every read for its duration: on 4.000 vectors a read
  waited 3,81s on a 3,81s consolidate. Automatic maintenance already did this
  correctly; only the explicit command was left behind. It now uses the same
  three-phase path (short lock to begin, build off-thread with no lock, short
  lock to finish). The command still returns when the work is done; it just
  stops blocking readers meanwhile.

### Changed

- **The readiness barrier now also waits for payload indexes to load.** The
  barrier exists so that an open port means queryable, and a search that still
  has to rebuild an index is not being served. Consequence to know about: there
  is no timeout on it. On a slow or degraded disk the port stays shut rather
  than opening and making the first filtered query pay, so a health check will
  time out where it previously saw one slow response. Warming is best effort per
  vindex: one that fails is logged and still loads lazily on first use.

- **Payload indexes are resident from open, for every recovered vindex.**
  Measured at 338 MB for 471.918 records across two indexes, which extrapolates
  to roughly 2 GB at 3M. Previously this was paid lazily and only for vindexes
  actually filtered on, so a deployment that never uses `FILTER` now pays memory
  and open time for nothing. On macOS the compressor hides this: an idle process
  reports 3 MB resident until the index is touched.

- **Snapshot format is now v2** (adds `hwm_offset`). A v1 file is rejected and
  recovery falls back to a full scan, which is correct and only slower, so
  downgrading is safe but gives up the faster open.

- **A bulk write no longer evicts the working set.** `set_many`, the batch
  behind MSET, wrote every value through into the hot-key cache. That is right
  for a single SET, where reading the key back next is normal, and wrong for
  the bulk primitive. Loading 669.405 keys into a store that was serving
  traffic filled the 256 MB budget exactly and evicted 150.760 entries. It now
  invalidates instead: removing rather than skipping, since a key already
  cached would otherwise keep its old value and be served stale.

- **The key index is sized from the snapshot instead of growing into it.**
  Recovery built it with `Index::new()` and let it double its way up, so the
  table ended up sized for the next power of two and kept the slack for the
  life of the process. The count was known all along. Measured on 1.383.158
  keys shaped like a real store's, 21,3 MB of actual key bytes: 149 bytes per
  key grown against 86 pre-sized, same structure and same lookups.

### Added

- **The payload index moved off the heap.** It was rebuilt at every open by
  reading each live id's blob back from the log, one random read per id, and
  then held entirely in memory. Both halves are fixed.

  It cost 449 bytes per vector on a real corpus whose payloads are 103 bytes of
  text. Two thirds of that was the posting sets, many small `BTreeSet`s that
  are mostly node overhead; the rest was a parsed copy of every payload kept
  only so an overwrite would know which postings to withdraw. The posting ids
  now live in `payload.idx` beside the vindex, sorted and delta-varint encoded,
  and the parsed copy is gone: the canonical text is kept instead and re-parsed
  on the rare path.

  ```
  one vindex, 28.019 vectors, index built in isolation
    before            ~1120 B/vector
    text not parsed     449 B/vector
    postings on disk     56 B/vector      file 0,8 MB

  production artifact, 471.918 vectors over two indexes
    open                10,5s  ->  1,6s
    process RSS          842 MB -> 159 MB
  ```

  The directory, which fields exist and which values, stays in memory as a
  `BTreeMap`. Range filters depend on `Value`'s ordering, and reimplementing
  that ordering inside a binary format is the kind of mistake that returns the
  wrong rows and says nothing; the `BTreeMap` makes it correct by construction,
  and it is not the part that weighs.

  Staleness is the risk that governs the design, because payload blobs live in
  the log and keep changing after the file is written, and a payload index that
  is quietly wrong makes filtered searches drop results with no error anywhere.
  Three rules, each with a test that fails without it:

  - the file carries the log snapshot position it reflects, is written in the
    same step as that snapshot, and is refused unless recovery seeded from
    exactly that snapshot;
  - an id whose payload key appears in the replayed log tail is refused and
    read from the log instead;
  - it is read only during the open-time warm, never when a vindex is reopened
    after an eviction, because by then writes may have landed that no tail
    records.

  Writes after the file was built go to an in-memory overlay whose ids shadow
  the file, so an overwrite never rewrites it and a delete never has to know
  which postings to withdraw. Writing it again folds the previous file in
  rather than chaining.

  The gate is equivalence rather than "it works": a disk-backed index is
  compared against an in-memory one over every shape of the filter grammar,
  including a check that the filters match enough ids to be comparing
  something. It is created `0600`, carries a crc32c, and its header is
  validated and its counts bounded before anything is allocated, so a length
  field on disk cannot drive an allocation. Truncation at every length and a
  flipped bit are refused.

  Stressed on the real corpus as well: payloads rewritten around a snapshot,
  the store restarted, and the filter's view compared against the stored blobs.
  `skeg_payload_index_from_disk_total` reports how many ids came from the file,
  and reads the total minus exactly the ids rewritten after the stamp, so the
  refusal is visible in the number rather than only asserted.

  On the RSS figures: they moved in the right direction, but macOS compresses
  idle pages and the same process reported 3 MB and 338 MB minutes apart during
  this work. The per-vector measurements, taken in isolation in separate
  processes, are the ones to trust.

- **Quantised tier cache.** The `tq2` tier was recomputed from the source
  vectors on every open; it is now serialised to `tier.cache.bin` in the vindex
  directory and read back, with a fingerprint (vector count, dim, tier tag,
  source length and mtime) that invalidates it when the corpus changes. A
  foreign, truncated or corrupt cache is ignored rather than trusted. Worth 21%
  of open time on the corpus above.

- **`skeg_vlog_recovery_records_total`** counts records decoded while replaying
  the log at open. A value close to the total key count means the snapshot is
  not doing its job.

- **`skeg_payload_index_rebuilds_total`** counts payload indexes rebuilt from
  blobs. Any increase while serving traffic means a query paid for a rebuild.

- Each payload warm logs its vector count and duration at `info`, since it is
  now a visible share of open time.

## [0.7.3] - 2026-08-22

Hardens the boundaries where skeg trusts network bytes or on-disk data. No
protocol or API changes; published SDKs and
adapters are unaffected.

### Security

- **Path traversal via vindex names on the native binary protocol.** Name
  validation lived only in the RESP3 layer, so a native-protocol
  `VINDEX.CREATE "../../x"` escaped the data dir. Validation now runs in the
  shard layer (create/drop/consolidate), the choke point both protocols cross.
- **Unbounded `k`/`l_search` on the disk VSEARCH path** sized an allocation
  straight from the wire (a large `l_search` could request tens of GiB and
  abort the process). Both are now clamped.
- **Recovery allocated from on-disk length fields before the CRC.** A bit-flip
  in a record header could drive a multi-GiB allocation and OOM at startup; the
  length is now bounded against the segment ceiling first. The snapshot decoder
  clamps its entry count the same way.
- **No throttle on failed authentication.** HELLO/AUTH bypass the QoS gate, so
  online guessing was unbounded. Failed attempts are now counted per source IP
  over a rolling window (blocked before the password verify) and each failure is
  tarpitted.
- **Crafted `graph.vmn` could crash the server** on open or first search: the
  owned open path trusted `n`/`degree`/`medoid`/neighbour ids off disk. These
  are validated, returning a clean error instead of an out-of-bounds panic.
- **Data and WAL files inherited the umask** (world-readable on a shared host);
  they are now created `0600`, matching the auth store. Segment opens use
  `O_NOFOLLOW`.
- **Missing parent-directory fsync** on segment rotation and snapshot rename
  could drop a `Durability::Power` write on power loss; the directory entry is
  now persisted.
- Bounded the speculative RESP3 aggregate pre-allocation and added a
  per-connection input-buffer ceiling.

## [0.7.2] - 2026-08-19

### Fixed

- **`SKEG.VINDEX.CREATE` rejected its own documented default.** The three-arg
  form `name dim backend`, which takes the server's default tier, is
  implemented in the dispatcher and documented in `skeg-resp3 --help`, but the
  command parser refused arity 3 before the dispatcher ran. The default was
  unreachable from the wire and the code implementing it was dead. Arity
  disambiguates the two forms: kind and backend share the numeric aliases 0
  and 1, so a three-arg call is always `[name, dim, backend]`.

### Added

- `conformance/`: the case files every skeg client is checked against (106
  RESP3, 49 native) and two standalone validators that speak the wire
  directly. They were in a private repo, where no public client's CI could
  read them.

## [0.7.1] - 2026-08-15

x86 support for the SIMD kernels, validated on real hardware for the first
time, and a cleanup pass over the engine that turned up a data-loss bug.

### Fixed

- **The native protocol silently created the wrong index type.** Its wire
  contract documents three kinds (0 f32, 1 int8, 2 binary), but the server
  passes that byte to the shared six-value table, where 3 is TQ1. Byte 3 was
  historically PQ, so a native client asking for PQ got a TurboQuant 1-bit
  index instead: no error, a different index. Native v1 now refuses kind 3 and
  says where to go, and the TurboQuant tiers are reachable through native v2,
  which states its kind map explicitly. Nothing about a v1 byte changed
  meaning.

- **Consolidate dropped vectors staged by an in-flight flush.** `flush_begin`
  moves the delta into a staging map and releases the write lock while the new
  segment builds off-thread; a `SKEG.VINDEX.CONSOLIDATE` arriving in that
  window folded `delta > runs > base`, skipping the staging map, then truncated
  the WAL and reopened from disk. The staged vectors were left in neither the
  rebuilt graph, the log, nor memory. Silent: no error, no crash, the ids
  simply stopped being found. The fold now follows the documented precedence,
  `delta > flushing > runs > base`.

- **A wrong vector dimension aborted a shard thread.** `DiskVamanaIndex::insert`
  and the search path asserted on a dimension mismatch, so one client's bad
  request could take down a thread serving every other vindex on that shard.
  Both already returned `io::Result`; they now return `InvalidInput`. The flat
  backend is guarded at the seam, where its signature cannot change.

- **NaN was bucketed to the top instead of the bottom on AVX-512 builds.**
  `bucketize_x8_avx512` used an unordered compare as if it were an ordered `>`,
  which is true for NaN, so any vector containing one was silently mis-encoded.
  Only on AVX-512 builds, only on x86. It had passed clippy, an assembly
  read-through and an instruction-selection guard in CI; executing it on x86
  found it in one run.

- **Public SIMD kernels did not enforce the preconditions their dispatchers
  checked.** `skeg-simd` exports the individual kernels, not only the
  dispatchers, and eleven of them index with `get_unchecked` or raw pointer
  loads. They took a loop bound from one slice and read from another, assumed
  a bit-packed layout, or relied on a `debug_assert` that a release build
  compiles away: `tq1_masked_sum_neon` given a short slice aborted the process
  instead of panicking, and a non-power-of-two length walked the FWHT
  butterfly stages off the end of its slice. The ADC entry points had a
  related gap, accepting a dimension with no packed representation at all,
  because `dim * BITS / 8` truncates to zero for `dim = 1`. Every caller
  inside the workspace goes through a dispatcher or a quantizer that
  validates, so the engine was not exposed; a direct `skeg-simd` user was.
  Each public kernel now validates for itself through the same helper its
  dispatcher uses, and the FWHT and bit-plane preconditions are runtime
  asserts rather than debug-only ones. Verified by walking every public path
  to an unchecked access: 47 reach one, none through an unguarded route.

- **The AVX-512 ADC declared fewer target features than it uses.** The kernel
  is compiled with AVX-512F, BW, VL and SSSE3, but the tq4 wrapper declared two
  of those and the tq2 wrapper three, and the tq4 dispatcher did not check
  SSSE3. Zen 4 and Zen 5 have all four so nothing surfaced there, but a CPU
  with a partial combination, or a caller following the documented contract of
  the unsafe entry point, could execute an instruction it does not have. All
  five sites now read one shared predicate, `avx512_adc_supported`.

- **VSEARCH had two separately written paths**, one for the worker pool and one
  inline. They agreed, but nothing kept them agreeing, and a fix applied to one
  and not the other would surface only where `workers > 0`. Now one path, with
  the equivalence test extended to cover filters and payloads.

- **The io_uring batch reader rebuilt its ring on every call**, an
  `io_uring_setup` plus two mmaps and two munmaps per batch, which erased the
  overlap it exists for. With the ring reused, a cold batch of 800 reads costs
  3.5 us per read against `pread`'s 100 us; the backend had measured slower
  than `pread` before the fix.

### Added

- **Native protocol v2**, negotiated rather than assumed. The 24-byte frame
  header already carried a version byte; the parser now accepts 1 and 2, and
  every response goes back at the request's version. `NativeHello` reports what
  the server supports. The default encoder still emits v1, so existing clients
  are untouched.

- **AVX2 and AVX-512 kernels for x86**, dispatched at runtime, with the
  `avx512` feature off by default. AVX-512 is selected only where the wider
  instruction set offers something AVX2 lacks: VNNI for the int8 dot,
  VPOPCNTDQ for Hamming, mask registers for tq1 and sign flips, and a
  register-resident 16-entry table for the ADC. Where it is only the same trick
  at twice the width it loses on cores that split 512-bit operations, so those
  kernels ship built and tested but not dispatched.

- **NEON kernels for the rotation path** (`fwht_f32`, `flip_signs`,
  `bucketize_x8`), which ran scalar on aarch64. At dim 1536 on an M1 Pro:
  `flip_signs` 950 ns to 157 ns, `bucketize_x8` 6.22 us to 1.59 us, `fwht_f32`
  1.94 us to 1.39 us.

- **A batch-read seam in the platform layer** with a blocking implementation
  and an optional `io_uring` one, plus `preallocate_sync`,
  `write_vectored_at_sync`, `advise_huge` and `open_populated`. The vLog
  preallocates and fsyncs segments through it.

- **An x86_64 release.** The tarball matrix gains
  `x86_64-unknown-linux-gnu`, and the container image now publishes
  `linux/amd64` alongside `linux/arm64` under one manifest, so `docker pull`
  resolves the architecture by itself. Both carry the AVX-512 kernels: kernel
  selection is a runtime CPU check, so a machine without AVX-512 simply never
  picks them. The x86 CI job runs that build on an AVX2-only runner, which is
  what turns "carries the kernels" into something other than a claim. The Cargo
  feature stays opt-in, because compiling those kernels needs Rust 1.89 and the
  MSRV promised to people building from source is 1.88.

- **A kernel coverage test**: which kernel exists for which instruction set and
  which one the dispatcher picks. A gap has to carry a reason, and a kernel
  that exists but loses to its neighbour is recorded as present-but-not-chosen
  rather than as coverage.

### Changed

- **Only one workflow publishes the container image.** `release.yml` and
  `docker-publish.yml` both fired on a `v*` tag and both pushed
  `ghcr.io/skegdb/skeg:<version>` and `:latest`; the one that finished last
  won. The images were identical, so it never showed. It would have started
  showing now that one of them publishes a multi-architecture manifest and the
  other an arm64-only image. `release.yml` still builds the Dockerfile, to fail
  the release run if it is broken, but no longer pushes.

- **The ADC kernels keep their centroid table in a register** and permute it
  instead of gathering it from memory and unpacking codes in a scalar loop. At
  dim 1536 on a Zen 4 EPYC the AVX-512 kernel went from 464 ns to 63.7 ns and
  AVX2 from 431 ns to 147 ns, so machines without AVX-512 gain too. End to end
  on 99k vectors, an AVX-512 build serves tq2 and tq4 36% to 61% more queries
  per second than an AVX2 one, at identical recall and RSS.

- **Flat 4-bit TurboQuant search uses the block-32 kernel**, which scores 32
  rows against one pre-computed table: 939 ns against 11.9 us for the scalar
  reference at dim 1536. Same candidate width and same exact-f32 rerank, so the
  answer is unchanged.

- **One ADC kernel per instruction set** over a code-width parameter, instead
  of one per tier, so a technique fix lands once per instruction set. Kernels
  are grouped by operation, each module holding every instruction set for it.

- **One source of truth for the quantization wire encoding**
  (`QuantKind::from_wire` / `to_wire` / `wire_kinds`), replacing four
  hand-written byte tables. The byte values are unchanged and now pinned by a
  test, because on-disk registries written by earlier versions depend on them.

- **The idle maintenance decision is a named function**, not a 110-line closure
  nested inside the shard loop. It chooses flush against consolidate against
  runs-merge against delete-patch, so it is what gets read during a memory or
  latency incident, and it used to appear in traces as an anonymous closure.

### Removed

- `crossbeam-channel` and `lz4_flex` from the workspace manifest. Neither was
  referenced by any crate or any source file.

### Versions bumped

- `skeg-proto` 0.2.0. A breaking bump for a 0.x crate: `Op`, `ParseError`,
  `ErrCode` and `NativeVectorKindV2` gained variants, which breaks an
  exhaustive `match` in another crate. All four are now `#[non_exhaustive]`,
  so the next op, error code or kind is an additive change instead of another
  breaking one. It costs nothing here: the server's dispatch already ends in a
  catch-all, because a wire protocol has to answer an op it does not know.
- `skeg-simd` 0.1.6, `skeg-platform` 0.1.5, `skeg-core` 0.3.4,
  `skeg-telemetry` 0.2.2, `skeg-vector` 0.1.8, `skeg-server` 0.7.1,
  `skeg-server-tenant` 0.2.4

## [0.7.0] - 2026-07-21

### Added

- **Subject and tenant erasure with physical reclaim (GDPR).** `SKEG.SUBJECT.ERASE
  <prefix>` (tenant-facing) tombstones a subject's keys; `SKEG.TENANT.ERASE` and
  `SKEG.TENANT.DELETE` (admin) erase a whole tenant's footprint, the latter also
  removing its identity so an out-of-band delete can no longer orphan data.
  `SKEG.RECLAIM` (admin) then reclaims the bytes. Erasure is a fast logical
  delete; reclaim is a heavy offline pass (tens of seconds on a large store), so
  they are separate calls. Backed by `ShardSet::{erase_tenant, erase_prefix,
  reclaim}` and zero-alloc key enumeration (`VLog::keys` / `for_each_key`). Three
  latent concurrency bugs in compaction and relocation were fixed along the way.

- **Atomic multi-key write (honest MSET).** `VLog::set_many` writes all pairs
  behind one batch header as a single group-commit append; recovery applies a
  batch only if all its members survived, dropping a torn batch whole. MSET is
  now atomic per shard (was N sequential sets, partial on crash), matching
  Redis's contract for single-shard deployments. Keys hashing across shards are
  still not globally atomic (no cross-shard coordination).

- **APPEND.** The Redis `APPEND` command, serialised per key so concurrent
  same-key appends never drop a delta.

- **Range-filtered VSEARCH.** An optional per-vector `u64` attribute column with
  zone-map pruning, so a vector search can be bounded to an attribute range
  without scanning filtered-out rows.

- **Store hardening.** An advisory open lock bars concurrent opens of the same
  store; startup fails loudly when a shard cannot open its store;
  `VLog::write_seq` exposes a monotonic per-store write counter.

- **Off-thread maintenance.** Every graph rebuild (consolidate, runs-merge,
  delete-patch, and the new delta flush) now runs as begin then build then
  finish: a short write-lock snapshot, an off-thread build on a capped pool, and
  a short write-lock swap of the prebuilt segment. On a single-threaded shard a
  synchronous build used to stall every concurrent query; under sustained churn
  the query tail drops from ~200 ms to ~17 ms. A per-shard maintenance loop
  drives flush, consolidate, runs-merge, and delete-patch by priority and
  threshold, so ingest never blocks the shard.

- **Off-thread delta flush.** A delta flush moves to a staging buffer built on a
  blocking thread and is still searched at full precedence while it runs, so the
  shard keeps serving during a flush.

- **Runs-merge and delete-patch scaling levels.** Runs-merge folds immutable run
  segments into one merged run for a bounded per-query traversal (best p99 under
  churn, largest win at high dimension). Delete-patch reclaims deleted rows in
  place in O(deleted) instead of an O(live) rebuild, about 4.5 to 10x cheaper
  while dead rows stay under a few percent; it is gated at a low tombstone
  threshold, with full consolidate as the fallback above the crossover.

- **Parallel quant-tier build.** The TurboQuant tier build on the streaming path
  encodes rows across all cores (the rotation dominates and is independent per
  row), byte-identical to the sequential output. Serve-open recovery of a 500k
  tq2 index drops from ~9.6 s to ~2.1 s.

- **Serve readiness barrier.** In serve mode the listen port opens only after the
  shard has recovered and built its tier, so a connecting client can query at
  once. First-query latency at 500k drops from ~8 s (the client used to race
  recovery and wait in the backlog) to ~15 ms.

### Changed

- **Default read-write tier is now tq2** (TurboQuant 2-bit), was int8, and
  `--tier` applies to both `rw` and `serve` modes. On real embeddings tq2 roughly
  halves index RAM versus int8 at equal recall@10, with recall@100 within about
  0.5 points at 384 to 1536 dimensions. Low-dimension corpora (for example GloVe
  104d) keep more recall on tq4 or int8. Pass `--tier int8` to restore the old
  default.

## [0.6.1] - 2026-07-11

### Fixed

- **Auth store file permissions.** `auth.kdb` (usernames plus argon2id password
  hashes) is now created `0600` on Unix instead of inheriting the process umask,
  so other local users on a shared machine cannot read it. Thanks to Simone
  Zannini and Matteo Cese ([devop.sbs](https://www.devop.sbs/it)) for the report.

## [0.6.0] - 2026-07-11

### Added

- **Filtered search that scales.** A filtered query no longer scores every
  matching vector. Its matching set is routed by a coarse k-means IVF index to
  the query-nearest cells that actually contain matches (predicate-aware, so a
  filter whose matches sit away from the query is still found), then quantized
  scored and f32 re-ranked. A tiny match set still takes an exact quantized scan;
  a large one takes the routed path, which stays sub-linear as the corpus grows.
  On mxbai 500k a 10% filter drops from ~15 ms (scan every match) to ~2.6 ms at
  the same recall. The router is built off the request path during the idle
  consolidate and persisted next to the graph, so it survives a restart.

- **`skeg-bench`, a unified benchmark tool.** One binary that reports recall@10
  and recall@100 (both from real k-searches against brute-force truth), build
  time, RSS, p50/p99 and QPS, per dataset and tier. RSS is read in a subprocess
  that opens the index but never loads the corpus, so the number is the index's
  footprint, not the harness's. Replaces the pile of ad-hoc benches.

- **Memory-mapped tier (`--tier-mmap`, `SKEG_TIER_MMAP=1`).** The TurboQuant
  codes can be backed by a file instead of owned RAM, so the OS can reclaim them
  under memory pressure and drop them when an index goes idle. Latency is
  unchanged while the codes are hot (they stay in the page cache).

### Changed

- **Payload ingest is much faster.** The RESP3 connection now dispatches a
  client's pipelined data-plane commands concurrently (bounded window, replies
  still in order), so the payload blob writes reach the vLog group committer in
  batches instead of one blob per commit. Streaming 100k vectors with payloads
  went from ~260 s to ~26 s.

- **Faster graph builds.** The on-disk build width defaults to `l_build = 48`
  (was 64): recall-neutral on the tested corpora, ~24% less build work. The
  graph build dominates consolidate, so this shortens ingest too. `SKEG_L_BUILD`
  still overrides it.

- **Leaner consolidate.** The IVF router is no longer built inline during the
  ingest-triggered consolidate (which stalled ingest); it is built in the
  background idle consolidate instead.

### Fixed

- **Pipeline command ordering.** Only the vector commands and read-only commands
  run concurrently within a single connection. The scalar KV verbs
  (`GET/SET/DEL/INCR/...`) are serial again, so a pipelined `SET k a; SET k b`
  and `INCR` keep their guaranteed order and atomicity.

- **IVF sidecar crash consistency.** The persisted router is dropped before the
  consolidate rewrites the base, so a crash cannot leave a stale router that a
  length-only load check would accept against reordered rows. `from_bytes` also
  rejects a corrupt-but-right-length file.

### Notes

- Tier guidance: `tq2` (2-bit) is the default and holds recall@10 and recall@100
  nearly flat as the corpus grows. `tq1` (1-bit) is faster and about half the
  RAM, but recall@100 falls off with scale; it fits small tenants and workloads
  that only need recall@10. Both keep the full f32 re-rank, so the top result is
  exact either way.

## [0.5.0] - 2026-06-22

### Added

- **Filtered vector search.** A vector can carry an optional payload, and a
  search can restrict its results to vectors whose payload matches a filter.
  `SKEG.VSET <name> <id> <vector> [PAYLOAD <blob>]` stores an opaque blob beside
  the vector (in the KV vLog under a reserved, tenant-scoped key, so the
  quantized graph stays dense). `SKEG.VSEARCH <name> <k> <l_search> <query>
  [WITHPAYLOAD] [FILTER <expr>]` returns the blob with each hit (`WITHPAYLOAD`)
  and/or applies a payload filter (`FILTER`). The blob's `key=value` fields are
  parsed into a per-index payload index; the filter grammar supports `field =
  value`, `field IN (...)`, the ranges `>= > <= < BETWEEN a AND b`, `field
  EXISTS`, and `AND` / `OR` / `NOT` with parentheses. A field repeated in a
  payload is multi-valued (matches any of its values).

- **Adaptive filtered-search planner.** A selective filter (small matching set)
  is scored exactly over just the matching vectors. A broad filter runs a
  filtered graph search: two complementary walks merged (one that explores only
  the matching subgraph, one that navigates the whole graph and filters at
  re-rank), so recall holds whether the matching vectors cluster together (real
  metadata) or scatter. Validated on real 1024-dim embeddings at 100k and 500k:
  recall@10 0.98 to 1.00 across selectivities and metadata shapes, at query time
  with no extra build cost. The payload index is rebuilt from the stored blobs
  on the first filtered search after a restart.

- **TurboQuant tiers on the read-write disk path.** `SKEG.VINDEX.CREATE name dim
  tq1|tq2|tq4 disk` builds a live-writable disk index whose resident tier is
  TurboQuant (`dim*bits/8` bytes/vector) instead of int8. No trained codebook
  (unlike PQ, which stays serve-only), so it works under streaming writes. The
  tier kind persists in a sidecar and is rebuilt on open and consolidate. tq2 is
  the recommended sweet spot (recall ~1.0, sub-int8 RAM, latency ~int8); tq1 is
  the leanest but best-effort below 512d.

- **`SKEG.VMSET` bulk insert.** One `name` followed by `(id, vector, payload)`
  triples; the server fans the items out concurrently so durable payload writes
  batch in the group committer. Combined with relaxed payload durability and a
  geometric delta rebuild, 100k ingest dropped from 1928s to 28s.

- **`SKEG.VINDEX.CONSOLIDATE name`** force-folds a disk index's delta into the
  graph after a bulk load. Idle indexes also self-consolidate: a per-shard
  background task folds a delta that has been stable across ticks, so an index
  is lean by default without an explicit call.

- **Vindex tiering control plane (mechanism, not policy).** A new
  `Server::control_handle()` returns a `ControlHandle` for managing resident
  vindexes out of band: `open_indices()` enumerates every open index per shard
  with its `IndexStat` (resident bytes, last-access, vector count, whether it is
  evictable), `total_resident_bytes()` sums the fleet, and `evict(tenant, index)`
  drops an index from RAM non-destructively: the `vindex-<name>/` files stay
  and the next access reopens it lazily. A disk-backed index reopens off the
  shard thread (`spawn_blocking`), so a cold-start reopen does not stall other
  indexes on the same shard. The eviction *policy* (RAM budget, LRU, hysteresis)
  is left to an external controller; the engine ships only the knobs.

- **tq2 is now the default tier.** `SKEG.VINDEX.CREATE name dim backend` (kind
  omitted, 3 args) builds a tq2 disk index, and `--mode serve` without `--tier`
  serves tq2. Validated recall-neutral vs int8 across 100-784d real embeddings
  (r@10 >= 0.999, r@100 within 0.004) at lower RAM. Pass an explicit kind / `--tier
  int8` for the prior full-fidelity tier. Behavior change on upgrade: an existing
  serve deployment that relied on the implicit int8 default now serves tq2
  (recall-neutral, leaner) unless it passes `--tier int8`.

- **Per-command admission carries the command kind.** `TenantBackend::admit` now
  takes an `Admission { tenant, op, cost }` (was `(tenant, cost)`), where `op` is
  a coarse `CommandKind`. A backend can apply command-level RBAC (e.g. refuse
  `VINDEX.DROP` for some tenants) and per-operation metering from one gate. Both
  types are `#[non_exhaustive]`. Single-tenant deployments and the default
  (admit-everything) backend are unaffected.

### Changed

- **Vindex RAM accounting (`VindexSizeBytes` gauge) is now tier-accurate.** Disk
  indexes report their own `resident_bytes()` (graph + quantized tier + delta)
  instead of an `n*dim` int8 estimate, so the gauge tracks tq1/tq2/tq4 correctly.

- **Plain (non-filtered) search and writes are unchanged.** A VSET without
  `PAYLOAD` does no extra work; a VSEARCH without `FILTER`/`WITHPAYLOAD` takes
  the existing path byte-for-byte. The native binary protocol stays
  payload/filter-free; RESP3 is the surface for the new feature.

- **`ShardSet::vset` / `ShardSet::vsearch` gained parameters** (payload, the
  tenant, `want_payload`, and an optional filter), and `skeg-vector` gained
  `DiskVamanaIndex::search_filtered` / `score_ids` / `live_ids`. Library code on
  these APIs must update its call sites, which is why `skeg-server` takes a minor
  version bump.

- **`TenantBackend::admit` signature changed** from `admit(tenant, cost)` to
  `admit(Admission)`. Backends that override it must update; the default
  (admit-everything) is unchanged, so single-tenant and non-overriding backends
  need no change.

### Versions bumped

- `skeg-vector` 0.1.5, `skeg-resp3` 0.2.1, `skeg-server` 0.5.0,
  `skeg-server-tenant` 0.2.1

## [0.4.1] - 2026-06-15

### Added

- **Fair per-tenant cache eviction.** Per-tenant cache accounting already
  shipped; eviction itself was tenant-blind, so under a noisy neighbour a
  tenant with a large hot set could evict another tenant's small hot set in
  FIFO order. The Main queue's victim selection is now share-aware: it
  computes an equal share (`cache budget / active tenants`) once per
  eviction and, when some tenant is over its share, briefly skips
  under-share victims (bounded to 16 re-queues) to evict an over-share
  tenant instead. The Small queue stays tenant-blind on purpose: it already
  absorbs scan floods, so no fairness is needed there. A flooding tenant can
  no longer starve a quiet tenant's working set out of the cache.

### Changed

- **Single-tenant and anonymous traffic is unchanged.** Fairness activates
  only when more than one tenant is resident in a cache shard; with a single
  tenant the eviction path is byte-identical to before and adds no
  measurable overhead. The over-share scan is `O(active tenants)` once per
  eviction but short-circuits on the first over-share tenant; a scaling
  bench (1 to 10000 resident tenants) shows eviction cost stays flat.

### Versions bumped

- `skeg-core` 0.3.1, `skeg-server` 0.4.1

## [0.4.0] - 2026-06-14

### Added

- **Per-tenant resource accounting and hard quotas.** The engine now
  tracks, per tenant, the hot-key cache bytes and the live on-disk KV
  bytes each tenant holds, and can enforce optional hard limits at
  admission. `VLog` gains a `tenant(id)` view that scopes cache
  residency and disk accounting to a tenant; the per-tenant disk total
  is rebuilt from the index on restart. A `TenantBackend::limits(tenant)`
  hook lets a deployment cap a tenant's vector count (`max_vectors`,
  checked on `SKEG.VSET`) and its on-disk KV bytes (`max_disk_bytes`,
  checked on `SET`); an over-limit write is rejected before anything is
  stored. The vector quota is enforced under the index write lock so an
  insert is counted exactly once and overwrites stay free; the disk
  quota counter is shared across shards so the limit is global per
  tenant. New public surface: `VLog::tenant`, `TenantView`,
  `SharedTenantDisk`, `new_shared_disk` (skeg-core); `TenantLimits`,
  `TenantVectorQuota` (skeg-server).

- **`SKEG.QUOTA.SET` / `SKEG.QUOTA.GET` admin commands.** An operator can
  set a tenant's quotas at runtime over RESP3:
  `SKEG.QUOTA.SET <tenant> <max_vectors> <max_disk_bytes>` (`*` = unlimited),
  and read them back with `SKEG.QUOTA.GET <tenant>`. The commands require
  an admin connection; the multi-tenant binary designates the admin tenant
  with `--admin-tenant <name>` and persists the limits in a sidecar next to
  `auth.kdb`, so they survive a restart.

### Changed

- **Single-tenant and anonymous traffic is unchanged.** With no limit
  configured nothing is counted and the write path is byte-identical to
  before; the per-tenant accounting adds no measurable overhead on the
  single-tenant path.

- **`skeg_core::Error` and `skeg_resp3::Command` gained variants**
  (`Error::DiskQuota`; `Command::SkegQuotaSet` / `SkegQuotaGet`). Code that
  matches these enums with a wildcard arm is unaffected; an exhaustive
  match must add the new arms. This is why `skeg-core` and `skeg-resp3`
  take a breaking version bump.

### Versions bumped

- `skeg-core` 0.3.0, `skeg-resp3` 0.2.0, `skeg-server` 0.4.0,
  `skeg-server-tenant` 0.2.0, `skeg-vector` 0.1.4

## [0.3.8] - 2026-06-09

### Added

- **`skeg-multi-tenant` first crates.io publish.** The crate moves
  back into the engine workspace now that all of its sibling rigging
  transports (notably `skeg-rigging-net-resp3`) are on the registry.
  Path overrides on the rigging deps were dropped in favour of plain
  version requirements so the local copy of `skeg-rigging` and the
  one pulled in transitively by `skeg-rigging-net-resp3` resolve to a
  single shared instance; without it the `live-attach` feature would
  refuse to compile because `TenantId` would surface as two distinct
  types.

### Changed

- **`Cargo.toml` workspace lint config** gains
  `unknown_lints = "allow"` so the MSRV CI rustc no longer screams
  when it meets the `clippy::manual_is_multiple_of` allow line we ship
  for the dev toolchain.

### Versions bumped

- `skeg-multi-tenant` 0.1.0 (first publish)

## [0.3.7] - 2026-06-08

### Added

- **Child spans inside `VSEARCH`.** `DiskVamanaIndex::search_with_l`
  now emits `vsearch.walk` (fields: `list_size`, `rerank`, `early`,
  `visited`, `returned`) and `vsearch.rerank` (fields: `candidates`,
  `disk_reads`, `skipped`) nested under the `vsearch` parent the
  handler creates. Traces shipped through the OTLP exporter carry the
  full hierarchy without extra configuration.

- **`compat-tests/redis_py_compat.py`** - end-to-end smoke against a
  live `skeg-resp3` driven through `redis-py` 5+. Exercises every
  typed command from v0.3.5, asserts byte-exact error strings, and
  validates RESP2/RESP3 negotiation. Manual gate (not part of `cargo
  test`); runs in ~3 seconds and exits non-zero on any divergence.

### Changed

- **`skeg-server::resp3_handler`** folds the v0.3.5 `_typed` wrapper
  layer into the `dispatch_command` match arms and drops the legacy
  `dispatch_unknown` / `dispatch_skeg` arms that the typed parse path
  made unreachable. Net: about 190 lines removed, identical wire
  behaviour preserved.

### Versions bumped

- `skeg-server` 0.3.2 -> 0.3.3 (handler simplification, span
  hierarchy; no new public API surface)

## [0.3.6] - 2026-06-07

### Added

- **Default-on Prometheus exporter.** The `metrics-http` cargo feature
  is now part of `skeg-server`'s default set, so released binaries
  serve `/metrics` out of the box when `--metrics-port <PORT>` is
  passed. Drop it with `--no-default-features` to get a slim build;
  the `--metrics-port` flag stays parseable and logs a warning when the
  feature is off.

- **OTLP/gRPC tracing exporter** (`tracing-otlp` feature, default-on).
  When `SKEG_TRACE_OTLP_ENDPOINT=<url>` is set, spans flow to an
  OpenTelemetry collector through a `tracing-opentelemetry` bridge with
  head-based sampling. Env knobs:

  - `SKEG_TRACE_OTLP_ENDPOINT`: OTLP/gRPC URL (unset disables export).
  - `SKEG_TRACE_SAMPLE_RATE`: `[0.0, 1.0]` head sampler, default `1.0`.
  - `SKEG_TRACE_RESOURCE_ATTRS`: `k1=v1,k2=v2` resource labels.

  Both binaries (`skeg`, `skeg-resp3`) install the layer; the exporter
  is shut down cleanly on exit so in-flight spans flush.

- **`vsearch` span** emitted from both protocol handlers (binary +
  RESP3), with structured fields: tenant, vindex, k, l_search,
  vector_dim, hits. Resource attributes include `service.name=skeg`
  and `service.version=<crate version>`.

- **Documentation and operator assets.** New `OBSERVABILITY.md` covers
  the metric schema, a Prometheus scrape config, OTel collector
  integration, and the tracing overhead numbers. `assets/grafana/`
  ships an overview dashboard JSON, `prometheus.yml`, and a starter
  `otel-collector-config.yaml`.

- **Tracing overhead microbench** at
  `crates/skeg-server/benches/tracing_overhead.rs`. Measured on M1 Pro:
  1.54 ns/span with subscriber installed and filter dropping; 1116
  ns/span when fully serialised. The overhead target (under 5% relative to
  the no-subscriber baseline) clears with a ~70x margin.

### Changed

- **`skeg-vector` sort sites** switched from `sort_unstable_by(|a, b|
  b.0.cmp(&a.0))` to `sort_unstable_by_key(|x|
  std::cmp::Reverse(x.0))` where the key type is `Copy`. Identical
  ordering; quiets the new clippy 1.96 `unnecessary_sort_by` lint
  without changing behaviour.

### Versions bumped

- `skeg-server` 0.3.1 -> 0.3.2 (new default features, span
  instrumentation; depends on the same skeg-vector / skeg-resp3 as
  v0.3.5)

## [0.3.5] - 2026-06-04

### Added

- **`skeg-resp3` typed `Command` variants** for the 21 KV and `SKEG.*`
  verbs the server already exposed via the legacy untyped fallback. KV
  (11): `GET`, `SET`, `DEL`, `EXISTS`, `MGET`, `MSET`, `INCR`, `DECR`,
  `INCRBY`, `DECRBY`, `SELECT`. `SKEG.*` (10): `STATS`, `SHARDS`,
  `WHOAMI`, `AUTH`, `VINDEX.LIST`, `VINDEX.CREATE`, `VINDEX.DROP`,
  `VSET`, `VDEL`, `VSEARCH`. The new `CommandError` variants
  (`WrongArity`, `WrongAritySkeg`, `SelectDbOutOfRange`,
  `SelectInvalidIndex`, `NotAnInteger`) render the same error strings
  the server emitted byte-for-byte, so existing `redis-cli` scripts and
  Redis client libraries that match on `ERR ...` text keep working.

  Effect on consumers:

  - `skeg-resp3` is now the source of truth for command arity + simple
    arg parsing. Downstream crates (`skeg-server`, future
    `skeg-client-rs` / `skeg-py`) get the same typed dispatch instead
    of duplicating the validation logic.
  - 180 unit tests in `skeg-resp3` (43 new typed-command tests + 5
    proptests covering KV byte-preservation across random inputs).
  - Verified end-to-end with `redis-cli` on the live binary: 14
    commands round-trip with identical error strings.

### Changed

- **`skeg-server::resp3_handler` dispatches the new typed variants
  directly**, bypassing the legacy `dispatch_unknown` for KV and
  `SKEG.*`. The legacy untyped path is preserved for genuinely unknown
  commands (`FOO bar` -> `ERR unknown command 'FOO'`).

### Versions bumped

- `skeg-resp3` 0.1.2 -> 0.1.3 (added public `Command` and
  `CommandError` variants; backwards-compatible additive change)
- `skeg-server` 0.3.0 -> 0.3.1 (depends on `skeg-resp3` 0.1.3; dispatch
  rewired)

## [0.3.4] - 2026-06-04

### Added

- **`skeg-simd` block-32 SIMD scoring for TurboQuant 4-bit codes.**
  New public API: `build_tq4_lut_f32`, `interleave_tq4_codes`,
  `quantize_tq4_lut_u8`, `tq4_block32_score_scalar`,
  `tq4_block32_score_u8_scalar`, and (on aarch64)
  `tq4_block32_score_u8_neon`. The block kernel scores 32 vectors in
  parallel via `vqtbl1q_u8` lookups into a per-query u8 LUT with a
  periodic widening flush to f32. Measured on M1 Pro, 100k synthetic
  vectors, single-thread flat scan:

  - dim=384: row 275 QPS -> block 1359 QPS (4.93x)
  - dim=1024: row 107 QPS -> block 515 QPS (4.80x)
  - dim=1536: row 73 QPS -> block 342 QPS (4.71x)

- **`skeg-vector::FlatIndex::search_block_tq4`**: opt-in entry point
  routing the flat scan through the block-32 kernel for the
  `TurboQuant { bits: 4 }` tier. Returns `None` for other tiers so the
  caller falls back to the row-major `search` path. Recall is
  equivalent to row scoring (proptest verified, |delta| < 1e-3).

- **`skeg-vector` pq32 / pq64 aliases**: cache-fit experiments for
  PQ with smaller `m` values.

- **Diagnostic benches**: `flat_block_throughput`,
  `flat_block_pareto`, `vamana_rerank_pipe`.

### Changed

- **`skeg-simd::tq4_adc_i8_neon`**: further +100% via 8-accumulator
  unroll + native nibble unpack (on top of v0.3.3's +35-66%). 32 coords
  per outer iteration over 8 independent f32x4 accumulator chains,
  replacing the SWAR+stack-roundtrip nibble unpack with a NEON-native
  `vand_u8 + vshr_n_u8 + vzip1_u8 + vzip2_u8 + vcombine_u8` sequence
  (~6 cycles/chunk saved). Bit-equivalent to the previous kernel within
  the existing equivalence test tolerance.

- **`skeg-simd::tq2_adc_i8_neon`**: +70-74% via the same NEON-native
  nibble unpack pattern adapted to 2-bit codes.

### Versions bumped

- `skeg-simd` 0.1.3 -> 0.1.4 (added block-32 API; row kernels still
  binary-compatible)
- `skeg-vector` 0.1.2 -> 0.1.3 (added `FlatIndex::search_block_tq4`)

## [0.3.3] - 2026-06-02

### Changed

- **`skeg-simd::tq4_adc_i8_neon` and `tq2_adc_i8_neon`**: refactor the
  TurboQuant ADC NEON kernels to use multiple independent f32x4
  accumulators (4 for tq4, 8 for tq2) and defer the `i8_scale`
  multiply until after the horizontal sum. Breaks the serial-FMA
  dependency chain that previously throttled per-row throughput.

  Measured on M1 Pro, 100k synthetic vectors, single-thread flat
  scan via `cargo bench -p skeg-vector --bench flat_throughput`:

  - tq2 at dim=1024: 32 QPS -> 55 QPS (+72%)
  - tq2 at dim=1536: 21 QPS -> 38 QPS (+81%)
  - tq4 at dim=1024: 32 QPS -> 43-53 QPS (+35-66%)
  - tq4 at dim=1536: 21 QPS -> 35 QPS (+67%)

  Result is bit-equivalent to the previous kernel within the
  existing equivalence test tolerance (float multiply distributes
  over the scale factor; per-test 1e-5 budget).

### Versions bumped

- `skeg-simd` 0.1.2 -> 0.1.3 (kernel refactor, behaviour unchanged)

## [0.3.2] - 2026-06-02

### Fixed

- **`release.yml`**: the publish-crates loop hard-coded the list of
  crates and was missing `skeg-tenant` and `skeg-server-tenant`. They
  shipped to GitHub Releases in v0.3.1 but never reached crates.io.
  The loop is now extended to include them, and both crates are
  bumped to 0.1.1 so the diff-based skip logic re-publishes them.

### Versions bumped

- `skeg-tenant` 0.1.0 -> 0.1.1
- `skeg-server-tenant` 0.1.0 -> 0.1.1

## [0.3.1] - 2026-06-01

### Added

- **`skeg-tenant` crate.** Multi-tenant primitives shipped as a
  first-class workspace member: tenant id (xxh3_128), argon2id
  password hashing, HMAC-SHA256 tokens, on-disk auth store
  (`auth.kdb`), quota tracker. Apache-2.0, same as the engine.
- **`skeg-server-tenant` crate.** Multi-tenant server binary
  that wraps `skeg-server` and installs `skeg-tenant` as the
  `TenantBackend`. Ships a binary called `skeg-server` (same name
  as the OSS one; different package). Two extra flags vs the OSS
  server: `--tenant-auth <path>` (enable tenant resolution against
  an `auth.kdb`) and `--tenant-strict` (reject anonymous `HELLO 3`).
  Apache-2.0.

### Versions bumped

- `skeg-tenant` (new) 0.1.0
- `skeg-server-tenant` (new) 0.1.0

## [0.3.0] - 2026-06-01

### Added

- **`SharedCommitter` for multi-shard write throughput on Apple Silicon.**
  `F_FULLFSYNC` (the macOS power-loss durability call) is a device-wide
  barrier: concurrent fsyncs on different files serialize at the
  hardware. Previously, multi-shard write throughput on macOS regressed
  going from 1 shard to 4 shards because each shard issued its own
  barrier. The new process-wide `SharedCommitter` aggregates pending
  writes from every shard into a single fsync per batch, amortising
  the barrier across all shards.

  Measured on a MacBook Pro M1 (1000 power-durable appends per shard,
  128 byte records, 5 runs each variant, median wall clock):

  | variant       | durability model | shards | median  | ops/s   |
  | ------------- | ---------------- | ------ | ------- | ------- |
  | 1sh_perfile   | per-file fsync   | 1      | 6.60 s  | 152     |
  | 4sh_perfile   | per-file fsync   | 4      | 20.52 s | 195     |
  | 1sh_devglobal | shared committer | 1      | 6.93 s  | 144     |
  | 4sh_devglobal | shared committer | 4      | 7.87 s  | **508** |

  4-shard shared committer recovers to within 1.19x of the 1-shard
  baseline (cap 1.5x), a 2.61x improvement over the per-shard fsync
  regression (floor 1.5x). A 100-iteration random-seed crash-recovery
  test passes with zero data loss.

- **Per-platform durability dispatch via `skeg-platform::DurabilityModel`.**
  Linux keeps the per-file group committer (per-file `fdatasync`
  parallelism is already efficient there); macOS routes through the
  shared committer. The model is detected at runtime via
  `resolve_durability_model()`. Tests can override the model via the
  `testing` feature of `skeg-platform`.

### Changed

- **`skeg-core::group_commit::GroupCommitter::start` is now `async`.**
  Required because the shared-committer arm attaches the file to its
  internal registry before the first append. In-tree callers
  (`VLog::open`, `VLog::maybe_rotate`) are already updated to `.await`.
  **Breaking** for any out-of-tree user of `GroupCommitter`.

### Versions bumped

- `skeg-core` 0.1.3 -> 0.2.0 (breaking: `GroupCommitter::start` async)
- `skeg-platform` 0.1.2 -> 0.1.3 (additive: `DurabilityModel`)
- `skeg-server` 0.2.2 -> 0.3.0

## [0.2.2] - 2026-05-29

### Changed

- **Per-vindex locks.** The shard's vindex set was
  previously wrapped in a single `RwLock<HashMap<String,
  VectorBackend>>`, so any `VSET` / `VSEARCH` held the outer write
  lock for its entire duration and blocked operations on every
  other vindex on the same shard. Each entry is now its own
  `Arc<RwLock<VectorBackend>>`:
  - The outer map is held only for the lookup, then released.
  - The per-vindex lock serialises operations on the **same**
    vindex (still required: `VectorBackend::search` mutates the
    working-set cache and the streaming-insert buffer).
  - The worker-pool path (`--workers N` since v0.1) now lifts two
    concurrent `VSEARCH` calls on different vindexes to the
    blocking pool without contention.
  - SoL gate (`test_per_vindex_locks_concurrency_gate`): two-thread
    workload at 2,000-vector, 256-dim flat indexes, `workers=2`,
    requires `baseline / concurrent >= 1.4x`. Measured 1.99x on
    Apple M1 (theoretical max 2.0x). Floor sits below the measurement
    to absorb noise on slower CI runners.

### Notes

- Wire format unchanged, public `ShardSet` API unchanged. Existing
  callers see no behavioural change beyond the new parallelism on
  multi-vindex workloads.
- `VINDEX DROP` keeps its previous semantics: the entry is popped
  from the map before the data directory is removed. In-flight
  operations on the dropped vindex hold their own `Arc` clone and
  finish their inner lock window before dropping it; on POSIX the
  directory deletion is decoupled from the file-handle lifetime.

## [0.2.1] - 2026-05-29

### Added

- All seven engine gauges now report live values; the five that read
  `0` in v0.2.0 are wired:
  - `skeg_vlog_segments_live`     refreshed on each `SKEG.STATS` call
    from `VLog::segment_count()`.
  - `skeg_vlog_total_bytes`       refreshed similarly via the new
    `VLog::disk_bytes_total()` helper (sealed × max_seg_size + active
    write offset, no `stat()`).
  - `skeg_compaction_in_progress` and
    `skeg_vlog_segments_compacting` use an RAII guard in
    `VLog::compact_segment` so every return path (including `?` and
    early no-ops) leaves the gauges balanced.
  - `skeg_vindex_vectors` and `skeg_vindex_size_bytes` are aggregated
    on `STATS` from the shard's vindex set; the size approximation is
    `n * dim * 4` for flat indexes and `n * dim` for disk (tier-1
    int8 codes only; the graph and full f32 vectors live on disk and
    are not counted as RAM).
- `skeg_telemetry::incr_gauge` / `decr_gauge` / `add_gauge` for
  delta-style updates on gauges (used by the compaction RAII guard).
  The closed-enum and dynamic registry APIs both gain the new
  helpers; same `#[inline(always)]` / no-op compile-out story.

### Notes

- v0.2.1 is an additive release: no engine behaviour change, no wire
  format change, no schema change. Dashboards built against v0.2.0
  start displaying real values on the previously-empty gauges with
  no rewrite.

## [0.2.0] - 2026-05-28

### Added

- **`skeg-telemetry` dynamic registry.** Downstream consumers
  (`skeg-kv-cache`, `skeg-tenant`, applications on top of skeg) can now
  register their own counters, histograms, and gauges without patching
  the engine's closed enums.
  - `register_counter(name) -> &'static [AtomicU64; MAX_SHARDS]`
  - `register_histogram(name) -> &'static DynHistogram`
  - `register_gauge(name) -> &'static AtomicU64`
  - `register_op!("base_name")` macro: derives `<name>_total` (sharded
    counter) and `<name>_duration_seconds` (histogram) from a single
    base, returns a `DynOp` bundling both.
  - Idempotent: repeated calls with the same name return the same
    `&'static` handle, so `OnceLock::get_or_init(|| register_*(…))`
    patterns are safe.
  - Pool sizing: 256 sharded counter slots (64 KiB), 64 histogram
    slots (14 KiB), 64 gauge slots (512 B). All `static` `AtomicU64`s,
    no allocator on the hot path.
  - Hot-path cost: same shape as the closed-enum path (one
    `OnceLock::get` branch + one or two `fetch_add(Relaxed)`). Measured
    ~2 ns on Apple M1.
- Histogram buckets extended from 22 to 26 (1 µs → 16.78 s upper
  bound, then `+Inf`). The previous range clipped any observation
  ≥ 1.05 s into the sentinel; downstream consumers with longer-tail
  operations (`skeg-kv-cache` blob restore, tenant quota probes) now
  observe the real distribution out to ~16 s.
- `SKEG.STATS` and `/metrics` output now appends the dynamic registry
  contents (sorted by name) after the engine's static metric block.
  Engine schema is grep-stable; downstream metrics are added below the
  blank-line separator.

### Changed

- **Per-crate versioning** (workspace-level): each crate now carries
  its own `version` field instead of inheriting from
  `[workspace.package]`. The release workflow diffs each crate's tree
  against the previous tag and skips `cargo publish` for unchanged
  crates, so a release that touches only `skeg-telemetry` no longer
  republishes the seven other crates as identical no-op bumps on
  crates.io.
- `skeg-server` bumped to `0.2.0` to track the new telemetry dep
  surface and stay aligned with the user-facing release tag (the
  Homebrew / GitHub Release naming follows the tag).

### Notes

- `skeg-core` keeps version `0.1.2` on crates.io: its source did not
  change in this release. The local workspace dep requirement was
  bumped to `skeg-telemetry = "0.2"` so the bench/dev path build
  works; a future skeg-core release will carry that requirement out.
- The seven unwired gauges from v0.1.2 (`VlogSegmentsLive`,
  `VlogSegmentsCompacting`, `VlogTotalBytes`, `CompactionInProgress`,
  `VindexSizeBytes`, `VindexVectors`) are still TODO. The schema is
  stable; dashboards written against v0.1.2 keep working.

## [0.1.2] - 2026-05-28

### Added

- **Telemetry.** New `skeg-telemetry` crate provides zero-overhead
  `AtomicU64` counters and exponential histograms for the hot path.
  - Per-op counters (`skeg_ops_total{op}`) and duration histograms
    (`skeg_op_duration_seconds_*`) for `get`, `set`, `del`, `vset`,
    `vsearch`, `vdel`, `ping`.
  - Cache counters: `skeg_cache_hits_total`, `_misses_total`,
    `_evictions_total` (wired in `skeg-core/cache`).
  - vLog counters: `skeg_vlog_syncs_total`,
    `_group_commit_batches_total`, `_compaction_runs_total`,
    `_compaction_bytes_total`. Gauge `skeg_vlog_live_bytes`
    refreshes on each `STATS` call.
  - Measured hot-path cost: `record_op` ≈ 4.7 ns on Apple M1;
    `criterion` gate in `crates/skeg-telemetry/benches/overhead.rs`.
  - Three exposure modes:
    - default: counters compiled in, dump via RESP3 `SKEG.STATS`.
    - `--no-default-features` on the crate: every public function
      is a compile-out `#[inline(always)]` no-op.
    - `--features metrics-http` on `skeg-server`: tiny HTTP
      exporter on a dedicated thread, surfaces `/metrics` in
      Prometheus text format.
- **`--metrics-port <PORT>` CLI flag** on `skeg` (and the matching
  `SKEG_METRICS_PORT` env). Spawns the Prometheus exporter on
  `127.0.0.1:PORT` when the binary is built with `metrics-http`.
- `SKEG.STATS` response is now extended with the full telemetry
  dump after the legacy `cache_bytes=…` summary line, separated by
  a blank line. Old clients that grep for `cache_bytes=` keep
  working unchanged.

### Notes

- Five gauges remain unwired in this release
  (`VlogSegmentsLive`, `VlogSegmentsCompacting`, `VlogTotalBytes`,
  `CompactionInProgress`, `VindexSizeBytes`, `VindexVectors`). They
  read `0` from `STATS` and `/metrics`. Wiring sites are marked
  with `TODO(telemetry):` comments in `vlog.rs` and `shard.rs` and
  will land in a follow-up; the schema is stable and dashboards
  written today will not need to change.

## [0.1.1] - 2026-05-26

### Added

- `skeg --help`, `skeg -h`, `skeg --version`, `skeg -V` (and the same on
  `skeg-resp3`). The binaries now print a usage block and exit
  cleanly instead of starting the server when these flags are
  passed. Unblocks the canonical `brew install` smoke test.

### Fixed

- README quickstart used the wrong vector command syntax. All vector
  operations are namespaced under `SKEG.*` and take positional args
  (`SKEG.VINDEX.CREATE <name> <dim> <kind> <backend>`), not the
  `VINDEX.CREATE docs DIM 1024 METRIC cosine` form that the previous
  README implied.

## [0.6.1] - 2026-07-11 - pre-release v0.1.0

### Added

- New `tenant` Cargo feature (default off) in `skeg-server`. When
  enabled at compile time, the server accepts a `TenantContext`
  provided by an external crate and scopes KV and vector ops per
  tenant. Without the feature the engine ships as a pure single-tenant
  store with byte-identical wire and disk layout to pre-tenancy code.
- `tune_socket` applies `TCP_NODELAY` and `SO_KEEPALIVE` (60s idle, 10s
  probe interval) on every accepted server connection and every client
  connection from `SkegClient`. Catches half-open TCP states that
  otherwise leak file descriptors in long-running deployments.
- `--workers <N>` (env `SKEG_WORKERS`) dispatches `VSEARCH` requests to
  `tokio::task::spawn_blocking` so KV ops on the same shard do not
  queue behind multi-ms searches. Default `0` keeps the inline
  behaviour that matches the public benchmark numbers.
- `--tier-mmap` (env `SKEG_TIER_MMAP`): the TurboQuant `codes` buffer
  is persisted to `tier.cache.bin` at open and memory-mapped. The OS
  page cache can reclaim tier pages under pressure instead of pushing
  anonymous memory to swap.
- `--graph-mmap` (env `SKEG_GRAPH_MMAP`): `graph.vmn` is opened as a
  memory map and the `Node` array is reinterpreted directly from the
  mmap'd bytes. No per-`Node` parsing at open, OS page cache reclaim
  on the graph. Combines with `--tier-mmap` to make the whole disk
  index paginable.
- New RESP3 verbs in the `SKEG.*` namespace for vector ops:
  `SKEG.VINDEX.CREATE`, `SKEG.VINDEX.DROP`, `SKEG.VINDEX.LIST`,
  `SKEG.VSET`, `SKEG.VDEL`, `SKEG.VSEARCH`. Vector payloads are RESP
  bulk-strings carrying raw little-endian `f32` bytes; length must be
  exactly `dim * 4`. When the `tenant` feature is on, names are scoped
  per tenant; otherwise they pass through unchanged.
- Workspace metadata: root `Cargo.toml` declares `[workspace.package]`
  with `edition = "2024"` and `rust-version = "1.86"`. Older
  toolchains get a clear error instead of a cryptic build failure.

### Changed

- `set_speed_enabled` returns `Result<(), SpeedAlreadySet>` instead of
  `Result<(), ()>`. Caller can format or log a meaningful message;
  behaviour is unchanged.

### Documentation

- `README.md`, `CHANGELOG.md`, `LICENSE`, `NOTICE`, and `SECURITY.md`
  added at the repo root for the public release.
