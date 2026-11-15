# Production operations

This runbook describes the process contract implemented by the one server
binary, `skeg` (RESP3 by default, `--protocol native` for the binary wire;
the single-tenant profile without tenant flags, the authenticated
multi-tenant one with `--tenant-auth --tenant-strict`). It does not
turn a
single node into a replicated service: skeg has no quorum, automatic failover,
or built-in backup scheduler.

## Memory and maintenance

On Linux the process reads the tightest cgroup v2 headroom and retains a
reserve before admitting request buffers, vector delta growth, and maintenance
working sets. `SKEG_MEMORY_LIMIT_BYTES` may make that headroom smaller, never
larger. `SKEG_MEMORY_RESERVE_BYTES` overrides the retained margin; the default
is `max(64 MiB, limit/10)`.

Every flush, runs merge, delete patch, full fold, and IVF rebuild estimates its
peak transient heap before its snapshot is materialised. The job holds both a
byte reservation and, for graph-heavy work, a concurrency permit through its
finish phase. An automatic job that cannot reserve returns its ladder turn and
lets cheaper work run; an explicit consolidate returns retryable
`BACKPRESSURE`. Watch:

- `skeg_memory_headroom_bytes` and `skeg_memory_reserved_bytes`;
- `skeg_maintenance_budget_skips_total` for deferred jobs;
- `skeg_maintenance_failures_total` for jobs that ran and failed.

The release gate runs concurrent ingest plus a real fold inside independent
256 MiB and 512 MiB cgroups:

```sh
scripts/check-maintenance-cgroup.sh
```

It is intentionally Linux-only and requires Docker. A test run outside a real
`memory.max` is not equivalent evidence.

### Memory profiles: heap, mapped, page cache

`--memory-profile` (`SKEG_MEMORY_PROFILE`, file key `memory.profile`) chooses
where disk indexes keep their graph and their TurboQuant codes, and how large
the process query cache is, as one setting:

| Profile | Graph | TurboQuant codes | Query cache |
|---|---|---|---|
| `latency` (default) | heap | heap | 64 MiB |
| `balanced` | mapped | heap | 16 MiB |
| `capacity` | mapped | mapped | 4 MiB |

Ownership and residency are separate questions:
- **Heap** is anonymous memory the process allocated. It stays the index's and
  is counted against the memory budget for as long as the index holds it.
- **Mapped** is file-backed memory: the component is read from its file through
  the page cache.

What is resident, and so counted in RSS, is up to the kernel in both cases:
- **Heap pages** can be compressed or swapped out. Memory the process frees is
  not always given back to the system at once, so RSS can stay high after an
  index is dropped.
- **Mapped pages** can count toward RSS while they are resident. Under pressure
  the kernel can drop them without writing anything, and read them back from
  the file on the next access, which costs latency on that access.

Mapping changes what the kernel can reclaim cheaply, not what is resident at a
given moment.

- `--graph-mmap` and `--tier-mmap` map one more component on top of the profile.
  They never bring one back to the heap.
- An explicit `--query-cache-bytes` wins over the profile's size.
- int8 and pq codes have no mapped form, and a flat index maps nothing: those
  stay on the heap under every profile.
- The mutable delta, which holds writes not yet flushed, is always heap.
- `payload.idx` is mapped whenever it is loaded from its file.

The startup line `memory profile P: graph X, codes Y` and `SKEG.CAPABILITIES`
(`memory_profile`, `graph_placement`, `codes_placement`) say what the process
asks for. `SKEG.VINDEX.INFO` says what each index actually holds:
- `graph_backing` and `codes_backing` are `heap`, `pageable` or `mixed`, read
  from the bytes, never from the configuration;
- `pageable` is used rather than "cold", because an open may have touched every
  page.

When a TurboQuant index meant to map its codes finds its `tier.cache.bin` missing
or damaged and cannot write it back, those codes are rebuilt on the heap. This
happens in serve mode, which writes nothing, or when the write fails. The server
logs a warning naming the index, and INFO shows `codes_backing` as `heap` or
`mixed`. The answers do not change.

### Re-rank row cache: memory versus latency

`SKEG_RERANK_CACHE_MB` sets the re-rank row-cache budget in **MiB per open
vector segment**, including both the base and runs. The default remains **8**.
This is a conservative, configurable default, not a demonstrated optimum for
every workload.

| Priority | Setting | What it changes |
|---|---|---|
| Minimise this cache's memory | `SKEG_RERANK_CACHE_MB=0` | Disables row caching; vector reads still work. |
| Keep the default | `SKEG_RERANK_CACHE_MB=8` | Retains the existing per-segment budget. |
| Explore more reuse | `SKEG_RERANK_CACHE_MB=32` | Allows more cached rows; measure whether latency improves enough to justify the memory. |

For example, configure the process before starting it:

```sh
SKEG_RERANK_CACHE_MB=0 skeg --data-dir /var/lib/skeg
```

The value is read when segments open; this is not a live per-query or
per-index setting. Change the service environment and restart to apply a
consistent value to all segments. Use a non-negative integer: absent or
unparseable values currently fall back to 8, rather than rejecting startup.

**This is not a process-wide memory limit.** Sixteen open segments at 8 MiB
have a nominal combined budget of 128 MiB for these caches alone; at 32 MiB
that becomes 512 MiB. Empty/small segments need fewer slots, and row buffers
fill on demand. The local budget accounts for cache slots and cached rows,
not the rest of the index, semantic entry caches, I/O scratch, allocator
overhead, or evicted rows still held by active readers. Do not equate it
with RSS or with the server's admission reserve.

More cache is not automatically faster. Repeated/range-local queries may
reuse rows, while sparse queries or OS-cached reads may not repay the cache's
lookup and ownership costs. Compare identical query sets and explicit `L`,
separate warm-up from measurement, and track p50/p99 together with process
memory and the number of open segments. The counters
`skeg_rerank_cache_hits_total` and `skeg_rerank_cache_misses_total` show reuse
when caching is enabled; they are not a latency result, and the miss counter
does not count uncached reads when the cache is disabled. Cache tuning does
not change the search breadth or replace tuning `L` for recall versus latency.

## Graceful shutdown

`SIGTERM` and Ctrl-C use one lifecycle on both wire protocols:

1. close the listener, so no new connection can be accepted;
2. on every connection, start nothing new: a connection waiting for its next
   request is closed at once, a request received but not yet started is not
   run (its client sees the connection close), and the requests already
   started are answered;
3. drain those connections for `SKEG_SHUTDOWN_TIMEOUT_MS` (default 30000);
   abort only the ones that exceeded it - a client that stops reading its
   answers can hold one - and record failure;
4. close every shard inbox and drain requests already accepted by a shard;
5. stop and join compaction, snapshot, and maintenance loops cooperatively;
6. synchronise every persistent vector index's mutable delta WAL;
7. flush every shard VLog, join every worker, and aggregate all failures.

The signal handler is in place before the server announces readiness (the
banner on stdout and `SKEG_LISTEN_FILE`), so a stop sent the moment either
appears runs this sequence too.

Exit status zero means every step completed and every file barrier succeeded.
An expired connection deadline, a task panic, `EIO`, `ENOSPC`, or another sync
failure produces a non-zero exit after the remaining shards have still been
attempted. `SIGKILL` cannot run this sequence and carries no durability
promise.

The counters are `skeg_shutdown_started_total`,
`skeg_shutdown_completed_total`, `skeg_shutdown_failures_total`, and
`skeg_shutdown_connection_timeouts_total`. Because a successful shutdown ends
the process immediately after incrementing them, retain the final scrape or
use the supervisor's exit status and logs as the authoritative outcome.

### Docker and Compose

The image declares `STOPSIGNAL SIGTERM`. Allow longer than the internal
connection deadline for maintenance already in flight and filesystem syncs:

```sh
docker stop --time 120 skeg
```

The supplied Compose example sets `stop_grace_period: 2m`. Do not set the
container runtime's grace period equal to `SKEG_SHUTDOWN_TIMEOUT_MS`; that
would leave no time for the shard barriers after connection draining.

### systemd

Use an ordinary foreground service and let systemd observe the exit code:

```ini
[Service]
ExecStart=/usr/local/bin/skeg --data-dir /var/lib/skeg
Environment=SKEG_SHUTDOWN_TIMEOUT_MS=30000
KillSignal=SIGTERM
TimeoutStopSec=120
Restart=on-failure
```

An unclean stop should be investigated before an automatic restart loop hides
it. In particular, any increase in `skeg_vlog_flush_failures_total` or a log
line containing `vector WAL sync` means the last durability barrier failed.

## When a store refuses or ignores a file

Each case says what it does to the data. Keep a copy of the store before anything
that writes to it.

### A named ingress budget does not fit

The start ends with `memory.ingress_budget_bytes N does not fit`, and prints what the
limit and the platform leave after the reserve.

**Data:** none touched. The check runs before the store opens, and again once it has.

**Do one of:** lower the figure; raise `memory.limit_bytes` or the container's limit;
or name `memory.ingress_fraction` instead, which follows the headroom. Nothing reduces
a named budget by itself. `skeg config check` reports the cap it reads, on that host
at that moment, which promises nothing about a later start: a cgroup with less room,
or a larger store, can refuse a restart that fitted yesterday. A process that must
come back unattended is better served by a fraction.

### A placement router will not load

The open ends naming `router-<index>.bin`: `corrupt router sidecar`, or a statement
that it describes another set, another width or another incarnation. Since this
release that includes a centroid whose squared norm is above half of `f32::MAX`, even
with a correct checksum. Router training does not write such a centroid.

**Do not delete the file to get the store open.** The router says which shard owns
each row. With no router an index opens unrouted: point reads and writes go by hash,
over rows a reshard placed elsewhere. Rows look missing, a write lands on another
shard beside the old copy, and a delete misses it. It opens, and this is how data
goes wrong without an error.

**Do, in order:**

1. Stop, and copy the whole directory as it is.
2. Restore `router-<index>.bin` from a backup of the same store, taken after its last
   reshard. A router from another store or an earlier incarnation is refused, and an
   earlier one from this incarnation may describe placements that have moved.
3. With no such backup, restore the whole store from its last backup, and accept what
   was written since.

There is no in-place repair. A rebuild from a copy with the file removed is recovery
work on a copy: it has not been qualified, and checking row counts per shard and point
reads against known ids is the least it needs before anything is trusted.

### An IVF sidecar is refused

The index serves without the router, and `skeg_vindex_ivf_sidecar_rejected_total`
counts it. This includes a centroid above the same norm limit, more cells than rows, and a
file larger than its base allows.

**Data:** none touched. Rows are unaffected. Filtered searches above the scan threshold
are slower until maintenance builds a new router, which replaces the file. Nothing to
do unless it keeps coming back, which points at the storage or at what writes there.

### `attr.bin` is not read

`DiskVamanaIndex::set_attr` is a library API; the server does not call it. The column
now lives with its base, so these are expected, and none is reported:

- **A replaced base has no column.** Consolidation and delete patches change row order,
  so the old column would attach to the wrong rows. Until `set_attr` runs on the new
  base, `search_range` returns nothing: an empty answer, not an error.
- **A column at the index level beside the slots** is from before this release, and is
  not read. **It is deleted at the next base install.**

**Data:** vectors are unaffected. Do not copy an old file into a slot: only its length is
checked, and it would select rows by another row's value. Call `set_attr` again from
where the values came from, by row of the current base. If that source is gone, take a
copy of the old file before the next install, and map it back only if you hold its row
order.

## A store written by an older skeg

A vector index registered before index generations (stores created by 0.7), or whose
delta log does not record row versions, takes no writes: `VSET`, `VMSET`, `VDEL` and
maintenance are refused with `ERR [NEEDS_CONVERSION]` before anything is written, and
a search of an index whose copies cannot be certified as one is refused with
`INDEX_FAULT`. Point reads still answer. The store itself is not changed.

`skeg convert` copies such a store into a new one this build writes when
every such index is in the layout 0.7 wrote: no generation, a flat base and a
delta log before V3. An index a 0.8 build wrote into before this release (a
generation slot or a V3 log without a generation), or one with a generation
and a delta log missing or before V3, is reported and not converted: load its
rows from their source into a new store. The refusal's line says which
([observability](observability.md)). The command:

```
skeg convert --from <old store> --to <new directory> [--memory-budget <bytes>] \
             [--declare-prefixed-keys tenant|anonymous]
skeg convert --declare-auth <none|FILE> --declare-quotas <none|FILE> --to <new store>
```

- **Offline.** Stop every server on the old store first: the conversion locks each of
  its shards before reading any file, and refuses if it cannot. It never writes the
  old store; it reads it twice and reports whether it changed in between.
- **A new destination.** It writes under a `CONVERTING` marker, verifies every row
  (id, vector, version, payload) and every KV record against the source, and only then
  publishes `CONVERTED`. A store with `CONVERTING`, or without a declaration for both
  authentication and quotas, is refused by every open. Declare both with the second
  form, then point the server at the new directory. Swapping directories is the
  operator's step.
- **The outcome is the exit code.** `0` `VERIFIED`: published, with what was carried
  (indexes, rows, payloads, KV records). `3` `INCOMPLETE`: the source is damaged or
  ambiguous, and the first cases are listed. `4` `RESOURCES`: the memory budget could
  not hold the conversion; the refusal names what did not fit. `1` `FAILED`: another
  error, and the phase it stopped at. `2`: not a valid command line.
- **What changes.** An index that was routed by a placement router is placed by hash
  in the new store, with identical copies collapsed: recall and cost of its queries may
  differ, and the report says so. Keys whose owner the old store cannot tell need
  `--declare-prefixed-keys`; the report counts them.

**Memory.** `--memory-budget` (default 1 GiB) bounds what the conversion holds, sorts,
caches and the destination's indexes included. A source shard larger than what is free
is read one key partition at a time; each partition reads its shard's log again, so a
tight budget trades memory for repeated reads of the source (about a hundred times the
source in the tightest case measured). A source shard whose single partition does not
fit is refused by name: give a larger budget, or convert on a larger machine.

**Data:** the old store is the way back, and stays untouched. Keep it until the new one
has served.

## Backup boundary

Stopping the process successfully gives a quiescent, durable directory that
can be copied as a unit. A live filesystem copy is not a snapshot protocol:
use a storage-level atomic snapshot or stop the process first. Restore into an
empty directory and validate it with the same binary version before exposing
the listener.
