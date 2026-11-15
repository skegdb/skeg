# Observability

skeg exposes operational metrics in Prometheus text format and structured
logs through the `tracing` crate. This document covers what is shipped in
v0.3.6, how to wire it up, and what is coming next.

## TL;DR

```bash
# Start skeg with the Prometheus exporter on port 9090.
# skeg has no authentication, so a non-loopback --addr needs the explicit
# opt-in below (or bind --addr 127.0.0.1:7379 instead).
skeg --mode serve --tier pq:128:256 --data-dir /var/skeg \
     --addr 0.0.0.0:7379 --metrics-port 9090 \
     --allow-unauthenticated-network

# Scrape it.
curl http://127.0.0.1:9090/metrics
```

Released binaries from v0.3.6 onwards include the exporter by default; no
extra Cargo feature is needed.

## Metric schema

The `/metrics` endpoint produces three families.

### `skeg_ops_total{op="..."}` (counter)

Total number of operations served, broken down by op. Stable labels:
`get`, `set`, `del`, `mget`, `mset`, `incr`, `decr`, `vset`, `vdel`,
`vsearch`, `ping`. Counters are monotonic for the lifetime of the process.

### `skeg_op_duration_seconds{op="...",le="..."}` (histogram)

Per-op latency, in seconds. Reported as Prometheus cumulative buckets
plus `_count` and `_sum`. The bucket bounds are fixed at compile time
and documented in [`skeg-telemetry/src/histograms.rs`](../crates/skeg-telemetry/src/histograms.rs).
Useful queries:

```promql
# p99 latency for VSEARCH over the last 5 minutes.
histogram_quantile(0.99,
  sum(rate(skeg_op_duration_seconds_bucket{op="vsearch"}[5m])) by (le))

# Throughput per op.
rate(skeg_ops_total[1m])
```

### Global counters and gauges

Cache and shard health gauges (`skeg_cache_bytes`, `skeg_cache_evictions_total`,
`skeg_n_keys`, etc.) are emitted with stable names. Run `curl /metrics |
grep '^# TYPE'` against a live binary to see the current set; the list
is grep-stable across patch releases.

`skeg_overlap_replicas_skipped_quota_total` belongs to the tenant quotas
rather than to the cache: it counts boundary replicas `SKEG.VINDEX.OVERLAP`
did NOT write because the second copy of the row's payload blob would have
taken the tenant past `max_disk_bytes`. The run completes either way - a
replica is an optimisation, so the row stays reachable through its primary -
which is precisely why the number matters: a rising count means a tenant's
indexes are under-replicated at the shard seams, where a probe-narrowed
`VSEARCH` loses recall, and nothing else says so. Alert on it moving, not on
its absolute value; the fix is headroom (raise `max_disk_bytes`, or reclaim),
after which a later overlap replicates what now fits.

### What an erasure costs

`SKEG.RECLAIM` answers with the bytes it gave back. That number is not the
cost: the work is reading and rewriting every segment that held a dead
record, and a segment holds live records too. Four monotonic counters say
what the work was.

| counter | what it counts |
| --- | --- |
| `skeg_reclaim_segments_total` | source segments read, rewritten and unlinked in full |
| `skeg_reclaim_scanned_bytes_total` | every byte the pass read, those segments and the ones it read and left alone |
| `skeg_reclaim_destination_bytes_total` | bytes appended while relocating, carried tombstones included |
| `skeg_reclaim_reclaimed_bytes_total` | dead bytes given back, what `SKEG.RECLAIM` returns |

Two ratios follow, and they are the numbers to watch:

```
scan amplification  = skeg_reclaim_scanned_bytes_total / skeg_reclaim_reclaimed_bytes_total
write amplification = skeg_reclaim_destination_bytes_total / skeg_reclaim_reclaimed_bytes_total
```

A store whose dead records sit together in a few segments reclaims cheaply;
one whose deletes are spread over every segment pays to read and rewrite
most of the store to give back a little.

**What the counts mean, exactly.** Reclaimed is what the segments that were
unlinked held, less what had to be written out of them again. A tombstone
that had to be carried forward was written again, so it is part of
destination and not part of what came back. Scanned is larger than that
difference whenever the pass read a segment and left it where it was, which
is the cost of finding out that nothing in it was recoverable - so scanned is
the honest numerator of the amplification and the one used above.

**These are logical bytes, not disk space.** They count padded records. A
segment reserves its whole rotation cap the moment it is created, so what the
filesystem gets back is the cap of every segment that was unlinked, less the
cap of the segments the relocation had to create - a different number, which
`skeg_reclaim_segments_total` and `skeg_vlog_segments_live` give you and
which none of these four counters restates. `SKEG.RECLAIM` answers with dead
logical bytes removed; that is the whole of its contract.

Three of them count work that FINISHED: a segment is credited to
`segments_total`, `destination_bytes_total` and `reclaimed_bytes_total` only
once its file is gone. `scanned_bytes_total` counts reads, so it moves for
every segment the pass opened, including the ones it decided to leave alone
and including the one it was working on when a failure stopped it. A pass
that finds no candidate at all moves nothing. A pass that fails part way
leaves what it did finish counted, because that work was really done, and
returns an error rather than a receipt.

**Three reasons a pass reads more than it gives back.**

A pass reads before it writes. Which of two tombstones for one key keeps that
key buried is the one with the higher timestamp, and a compaction moves a
record to a newer place without changing its timestamp, so physical order
answers nothing: the pass reads its candidates first, notes every tombstone,
and only then rewrites. The reading is one pass over the candidates; the
rewriting touches only what the reading showed was worth rewriting, and those
segments are read a second time as they are rewritten.

A pass reads every segment that holds a tombstone. A tombstone is worth
keeping only while its key stays deleted, and only the highest-timestamped one
for that key keeps anything buried. In a store with many deleted keys this is
a standing part of what an erasure costs, and it is what the surviving
tombstones are worth: without it the same key deleted twice leaves two copies
on disk for ever.

A pass also reads every segment a recovery snapshot let the open skip. The
snapshot carries the index, not an account of what each segment holds, so
after such an open the store does not know which old segments have dead bytes
in them - and a number it could not check is not something to trust for an
erasure. The first pass reads them, reports the reading, and from then on the
numbers come from what was actually there. An open with no snapshot reads the
whole log anyway, so its first pass pays nothing extra. The background
compactor reaches those segments too, a few per tick, so a store that is
never asked to reclaim still heals.

### The memory budget and the ingress class

Two gauge families report what the process has promised and to whom.

**Where to read them.** Both places, and the same values.  The governor
and the ingress class publish themselves to the telemetry registry, which
is what `/metrics` serves and what `SKEG.STATS` appends to its reply, so
a scrape and a probe carry the same series. (Until 0.7.4 these were
assembled by hand inside the `SKEG.STATS` handler and `/metrics` did not
carry them at all.)

`skeg_memory_budget_state{state="known"|"unlimited"|"unknown"}` is the
governor: whether a ceiling applies, whether none does, and whether one
applies whose headroom could not be read. The third is a refusal, not a
licence - it is the state in which writes are declined - so `unknown` is
the one to alert on.

These are **state sets**: all three series are present on every scrape,
exactly one of them at 1. Alert on `skeg_memory_budget_state{state="unknown"} == 1`,
not on `absent()`. Earlier builds emitted only the series that was true,
which left `absent()` as the only way to write that alert and left the
previous state showing on a dashboard until its series went stale.

`skeg_memory_headroom_bytes` is what is left when the state is `known`.
It is **absent** in the other two states, deliberately: publishing 0 for
a headroom nobody could read says "no room left", which is a different
fact and the one you would page on. `skeg_memory_reserved_bytes` is what
is promised and not yet allocated, and `skeg_memory_reserve_bytes` the
margin deliberately held back.

`skeg_ingress_state{state="known"|"default"|"unreadable"}` is the share
of that budget the network may hold - a state set too, same rule - with `skeg_ingress_cap_bytes`,
`skeg_ingress_held_bytes` and
`skeg_ingress_per_connection_max_bytes`. `held` is a SUBSET of
`skeg_memory_reserved_bytes`: the two are one total seen whole and seen
by class, which is how you tell a store that is full of buffered requests
from one that is full of data.

Six counters go with them:
`skeg_ingress_refused_accept_total` (peers
turned away because the class was full - too many clients),
`skeg_ingress_refused_growth_total` (frames refused because the buffer
they needed was not available - frames too large, or too much other
traffic), `skeg_ingress_stalls_total` (reads paused waiting for room; a
stall that ends in room shows up to a client only as latency),
`skeg_ingress_budget_unreadable_total` (connections served while the
budget could not be established),
`skeg_ingress_reply_over_budget_total`, and
`skeg_quota_refused_total` (writes declined because the tenant already
held every vector its limit allows - a tenant at its ceiling used to look
from outside exactly like a tenant that had stopped writing).

Three more belong to the KV read path:
`skeg_kv_read_bytes_total` (value bytes actually materialised to answer a
`GET`/`MGET`, on either wire, counted at the shard worker beside the fetch
itself), `skeg_kv_read_remeasured_total` (reads whose measured lengths went
stale under a concurrent write and were re-measured and re-fetched once -
the absorbed half of the story), and `skeg_kv_read_refused_total` (reads
refused because the summed value lengths did not fit the connection's
allowance, because a value moved a SECOND time, or because the request
named more than 4096 keys).
Read the pair together: a climb in refusals with a flat byte count is the
preflight doing its job, and a climb in BOTH means clients are asking for
more than the class can hand back and getting some of it. Note the second
is about a request refused an ANSWER, where
`skeg_ingress_refused_growth_total` is about a connection refused a
BUFFER.

Maintenance working sets use that same process governor. A job that cannot
reserve its estimated transient bytes increments
`skeg_maintenance_budget_skips_total`; it has not taken a snapshot and is not
counted as run. Graph-heavy jobs also hold the existing concurrency permits,
while a flush is exempt from the CPU gate but never from the byte budget.

Four lifecycle counters distinguish a shutdown request from a durable exit:
`skeg_shutdown_started_total`, `skeg_shutdown_completed_total`,
`skeg_shutdown_failures_total`, and
`skeg_shutdown_connection_timeouts_total`. The last two should remain zero.
The process exit code and final logs remain authoritative because an exporter
may not scrape the successful final increment before the process exits. See
the [operations runbook](operations.md#graceful-shutdown).

**Read that last one as "a reply could not be charged", not "a reply was
large".** A reply is written whether or not the class can cover its
buffer, because it answers work that has already committed; the counter
records that the charge failed. Under a full class it therefore ticks for
ANY reply, including a seven-byte `+PONG` - measured at ten ticks for ten
`+PONG`s with the class at 1,040,384 of 1,048,576 bytes. It is a signal
about the class being full, read alongside
`skeg_ingress_refused_growth_total`, and not a measure of reply volume.

#### What the budget covers, and what it does not

It covers the socket buffers a connection holds, in and out, for as long
as it holds them, and - since 0.8.0 - the reply a `GET`/`MGET` is about to
build, reserved BEFORE the values are read rather than measured after.
Those two commands are the only ones whose answer is sized by the store
rather than by the request, and the size is knowable without paying for
it: a key's padded on-disk record size is in the in-RAM index. The sizes
are summed with checked arithmetic, reserved, and only then fetched, with
each fetch bounded by the size reserved for it so a concurrent overwrite
cannot make the measurement stale. A measurement that DOES go stale is
re-measured and retried once rather than refused - a small legitimate read
must not fail because another client is writing that key - and only a value
that moves a second time is refused, retryably. A read that does not fit is
refused with nothing fetched, and `MGET` is capped at 4096 keys so the
preflight's own per-key structures (charged at 256 bytes each, before they
are built) cannot be bought for nine bytes of wire. The reservation uses the PADDED record size, so it
over-states the reply by the record header, the key and up to 127 bytes
per key; under a tight class a large `MGET` that would just have fitted
can be refused.

It does NOT cover the peak a single request reaches
while it is being served: the decoded frame tree, the parsed vectors, and
the fan-out of one command into concurrent per-item work. That memory
belongs to a request rather than to a connection, it is gone when the
request is answered, and charging it would mean charging the same bytes
twice.

What bounds it instead is the request itself. `MAX_VMSET_ITEMS` (4096)
and `MAX_VMSET_BYTES` (64 MiB) cap what one command may ask for, and
`VMSET_INFLIGHT` (64) caps how much of it runs at once - that last one
because an unbounded fan-out made a maximum batch 4096 concurrent item
writes per connection, which is the same multiplication the ingress
budget exists to close, arriving by a different door. Measured at 24
callers with one maximum batch each (2026-09-03, macOS arm64, release):
+208 MiB resident unbounded against +25 MiB with the window.

#### The three charges, and why they do not overlap

1. **Ingress and egress**: the CAPACITY of a connection's read buffer and
   of its reply buffer, times two. That factor of two carries two
   passengers, not one - the copies the parser makes out of the buffer
   while the buffer still holds them, AND the over-allocation of
   `BytesMut::reserve`, which doubles and can leave capacity above the
   figure just charged. Measured at eight full `SKEG.VMSET`s of 623 KiB
   each (2026-09-03, macOS arm64): class peak 1.5 MiB against RSS
   +2.0 MiB, so the resident cost was 1.35x the charge. The factor holds,
   with no margin to spare if either passenger grows.
   Charged for as long as the buffers are that big, given back when they
   drain or the connection closes - the reply buffer as soon as the reply
   is on the wire.
2. **Delta**: the rows a committed write puts in the in-memory delta,
   charged per megabyte as it grows. A row reaches it only after it has
   stopped being wire bytes; the buffer it arrived in is drained before
   the command runs.
3. **`MAX_VMSET_BYTES`** (64 MiB): a constant early reject on one
   command's vector bytes, with no reservation at all. It is a ceiling on
   what a single frame may ask for, applied upstream of both budgets, and
   reserving for it would charge the same bytes twice.

#### Sizing

| setting | default | what it does |
| --- | --- | --- |
| `SKEG_MEMORY_LIMIT_BYTES` | cgroup headroom | ceiling on headroom; only ever makes the budget smaller |
| `SKEG_MEMORY_RESERVE_BYTES` | max(64 MiB, limit/10) | margin held back from the budget |
| `SKEG_MEMORY__INGRESS_FRACTION` (`SKEG_INGRESS_FRACTION`), `memory.ingress_fraction` | 25 | percent of usable headroom the network may hold, 1 to 100; with no limit known it does not apply, and the start warns |
| `SKEG_MEMORY__INGRESS_BUDGET_BYTES` (`SKEG_INGRESS_BUDGET_BYTES`), `memory.ingress_budget_bytes` | derived | an explicit class cap, replacing the fraction, at least 8192; naming both refuses the start, and so does a figure that does not fit (below) |
| `SKEG_MEMORY__INGRESS_STALL_MS` (`SKEG_INGRESS_STALL_MS`), `memory.ingress_stall_ms` | 500 | how long a connection waits for room before its frame is refused, reported as `skeg_ingress_stall_ms`; 0 does not wait |
| `SKEG_MAX_CONNECTIONS` | 1024 | concurrent connections per listener, both protocols. **In `unreadable` mode this is the only ceiling** - see below |
| `SKEG_SERVER__MAX_FDS` (`SKEG_MAX_FDS`), `server.max_fds` | 65536 | descriptor limit raised at boot |

An explicit ingress budget is what the configuration asked for, so one that does
not fit refuses the start instead of being reduced. It is compared with the
headroom read at that start: the smaller of the limit and what the platform
reports, less the reserve. The platform's figure already counts what the process
and its cgroup siblings use, the store just opened among them. **This can stop a
restart.** A budget that fitted yesterday refuses today if the cgroup has less room
now, or if the store grew. To run through that, name a `memory.ingress_fraction`
instead, which follows the headroom, or lower the figure. There is no mode that
reduces a named budget by itself.

`skeg config check` asks the same of the platform and reports the cap it read. It
says what it observed at that moment on that host, before any store is opened. It
is no promise about a later start.

Worked example, a 256 MiB container with about 100 MiB resident:
headroom 150 MiB, less a 64 MiB reserve, leaves 86 MiB usable. A quarter
of that is the ingress class, 21.5 MiB; a quarter of the class is one
connection's allowance, 5.375 MiB charged, which is 2.7 MiB of actual
buffer. An idle connection holds 8 KiB, so a thousand of them hold
8 MiB - measured at exactly that against the real binary.

**Declare this to your clients.** In a container that size, a `SKEG.VMSET`
at the protocol's 129 MiB frame ceiling no longer fits one connection's
allowance and is refused by name, where an earlier build accepted it and
was killed by the kernel part-way through. A refusal that says
`ERR ingress budget: this connection may hold at most N bytes and the
frame needs M` is not retryable and means the batch must be split. A
refusal that says `BACKPRESSURE ingress budget: ...` is momentary and
should be retried.

Off Linux there is no cgroup to read, so the class cap is a static
default: 1 GiB, or four maximum frames if that is larger. It is the
larger, by three per cent, so a machine with no memory limit at all still
admits a frame at the protocol ceiling.

**`unreadable` has no class cap.** When a limit applies and its headroom
cannot be read, the governor has no answer to give, so each connection is
granted its 8 KiB floor WITHOUT a reservation and nothing may grow past
it. What bounds the total is then `SKEG_MAX_CONNECTIONS` alone:
`max_connections x 8 KiB`, which is 8 MiB at the default and rises with
the flag, counted by nothing. Treat that product as the constraint on
raising the flag, not the 8 MiB the default happens to give. Set
`SKEG_MEMORY_LIMIT_BYTES` or `SKEG_INGRESS_BUDGET_BYTES` to get a real
cap back; `skeg_ingress_budget_unreadable_total` counts every connection
served in this state.

## What a refusal tells a client

Every refusal taken BEFORE a request runs answers one question: is
sending the same request again worth doing? One classification answers it
(`crates/skeg-server/src/admission.rs`), and both wires derive their
spelling from it, so they cannot say different things.

| condition | retry? | RESP3 | native `ErrCode` |
| --- | --- | --- | --- |
| ingress class full (at accept, or mid-frame) | yes | `-BACKPRESSURE ingress budget: ...` | `4` Backpressure |
| ingress budget unreadable | yes | `-BACKPRESSURE ...` | `4` Backpressure |
| memory governor out of headroom | yes | `-BACKPRESSURE out of budget at the write: ...` | `4` Backpressure |
| VSEARCH pool saturated | yes | `-BACKPRESSURE vsearch queue is full` | `4` Backpressure |
| tenant backend refused, `RATELIMITED ...` | yes | the backend's own line, verbatim | `4` Backpressure |
| tenant backend refused, any other message | no | the backend's own line, verbatim | `3` Internal |
| frame over the connection allowance | no | `-ERR ingress budget: this connection may hold at most N ...` | `2` InvalidRequest |
| tenant vector quota exceeded | no | `-ERR tenant vector quota exceeded: ...` | `2` InvalidRequest |
| request over a fixed ceiling (`SKEG.VMSET` items or bytes, native frame payload) | no | `-ERR ...: at most N, got M ...` | `2` InvalidRequest |
| `GET`/`MGET` reply over the connection allowance | no | `-ERR ingress budget: this connection may hold at most N ...` | `2` InvalidRequest |
| a value moved twice under one read | yes | `-BACKPRESSURE the value under this key was rewritten while the read was being admitted: ...` | `4` Backpressure |
| more than 4096 keys in one `MGET` | no | `-ERR keys in one KV read: at most 4096, got M ...` | `2` InvalidRequest |
| headroom could not be read at all | no | `-ERR ...` | `3` Internal |
| vector of the wrong dimension | no | `-ERR vindex '...' dim N but vector has M` | `2` InvalidRequest |
| `MSET` whose keys do not all route to one shard | no | `-CROSSSLOT Keys in request don't hash to the same slot` | `2` InvalidRequest |

**RESP3: two words mean retry, not one.** `BACKPRESSURE` for everything the
server decides, and `RATELIMITED` for a tenant backend's rate limit, which is
passed through as the backend wrote it. A client's `is_retryable` must
therefore be a TABLE of code words, not `starts_with("BACKPRESSURE")` - and a
backend can introduce a fourth word this server has never seen, which it
classifies as permanent and counts in
`skeg_backend_refusal_unclassified_total`. On the native wire there is no such
ambiguity: one byte, `0x04`.

The table is of refusals taken before a request runs. `NOTDURABLE` is not one: an
admin command that changes credentials or quotas answers it after it applied the
change, and the same command sent again makes it durable or finishes it. The code in
brackets after the word names the cause, never the retry: see
[Retrying](reference.md#retrying).

**Three words are reserved on the RESP3 wire**, and a tenant backend's
message passes through verbatim: a backend that writes `BACKPRESSURE`,
`RATELIMITED` or `CROSSSLOT` at the front of its own refusal produces a line
whose word says one thing while the native error byte says another. Backends
are deployment code rather than client input, so this is a note and not a
check; if you write one, do not open with those three.

**And one word means "never", not "not now".** `CROSSSLOT` is the last row of
the table and the one exception to "permanent is spelled `ERR`": Redis spells
a multi-key command whose keys do not share a slot that way, and a client that
already routes on the word should not have to learn a second spelling for the
same condition. It is permanent - the same keys hash the same way on every
attempt - so a client's `is_retryable` table must place it on the give-up
side, and its caller must split the batch rather than resend it.
`skeg_crossslot_refused_total` counts these; a climb is a client that is
sending multi-key `MSET`s to a multi-shard store and getting none of them
written.

An unclassified backend refusal is `3` Internal there, not `2`: what failed
is the server's reading of the backend's answer, and the caller's request may
have been perfectly fine.

**The quota row is RESP3-only in practice.** The native listener has no
tenant backend - `Server::run` drops it and every request on that wire is
tenant `0` - so `handler.rs` passes `limit: None` and the vector quota is
never active there. The row above says what the byte WOULD be, and a test
arms the limit to prove it, but no production native deployment reaches it.
The same applies to a tenant backend's refusal, which cannot arrive on that
wire at all.

**Native:** the code is the first byte of the `Err` payload.
`0x04 Backpressure` was added in 0.7.4 and is the only retryable code.
It is emitted without a version gate: the refusal that matters most is
taken at accept, before any request exists, so there is no negotiated
version to gate it on. Released clients carry the byte rather than match
it exhaustively - `skeg-py` hands back the integer, `skeg-gleam` keeps it
in a plain `Int`, `skeg-client-rs` falls through to `Internal` - so a
build that has not been updated behaves exactly as it does today, and a
client that wants the distinction reads
`ErrCode::from_u8(byte).is_some_and(ErrCode::is_retryable)`. A code a
build does not know is NOT retryable: guessing that an unknown refusal
clears on its own is how a client loops on a permanent one.

A frame declaring more than the connection may ever hold is now refused
by name on the header. Before 0.7.4 the server closed the socket without
a word, which a client reads as a network fault and answers by
reconnecting and sending the same frame.

## What a storage error tells a client

A refusal answers for one request. A storage error answers for the index:
it is a server fault, `-ERR storage error: ...` on RESP3 and `3` Internal
on the native wire, and retrying does not help until an operator has
looked. The message names the index by its public name and says which of
these it is; the path and the I/O error behind it are in the log, at the
shard that hit it, never on the wire.

| message | meaning |
| --- | --- |
| `vindex 'docs' is registered but cannot be opened` | a shard lists the index and its files will not open |
| `whether vindex 'docs' exists cannot be determined` | a shard's registry will not read |
| `vindex 'docs' is held by 1 of 2 shards; a partial index is neither served nor reported as missing` | a create or drop that did not reach every shard |
| `the shards disagree about vindex 'docs'` | the shards refused the same request for different reasons |
| `the shards hold different incarnations or configurations of vindex 'docs'` | the copies differ in generation, dimension, kind, backend or `L` |
| `vindex 'docs' predates index generations: its copies cannot be certified as one index; a store holding it opens only read-only: load its rows from their source into a new store` | a store from before generations, held by more than one shard (see below) |

A fan-out (`VSEARCH`, `VINDEX.INFO`, the maintenance commands) adds every
shard's answer up before deciding: a server fault on any shard wins; a
partial index is a fault whatever the other shards said; "not found" is
only every shard's answer; a refusal for the client's reasons is returned
only when every shard refused alike.

**Every search answer names the copy it came from.** A shard's answer to
`VSEARCH` carries the identity of the copy that produced its hits
(dimension, kind, backend, `L`, generation), read under the same lock as
the hits' versions, and a refusal of the query's dimension carries it
too. The coordinator compares the identities of every answer, routed or
not: copies that are not one index are `the shards hold different
incarnations or configurations`, a server fault, and no hit of theirs
is served. That is what makes the answer causal: hits produced by one
incarnation cannot be certified by copies of another, whatever happens
under the name between the search and the verdict.

A routed `VSEARCH` searches fewer shards than it has, and still answers
for the whole index. After the searched shards have answered, it asks
the others for the identity of their copy, in parallel and under the
request's deadline, and the verdict compares those too. Each shard
answers from a catalogue of identities it keeps in RAM for every index
it holds, open or evicted, built when the shard opened and kept by its
creates and drops. **The probe reads no file and takes no index lock**
(a search walk holds that lock for its whole duration; a probe waiting
on it would stall every request on the shard; the eviction and the
index stats the memory policy reads do not wait on it either: each
index keeps a mirror of its resident RAM and live rows beside its lock,
rewritten every time a write lock on it is released and read as one
pair, so the stats read the mirror and never the index; nothing on the
shard's runtime takes an index's lock blocking, requests and maintenance
included, so a walk holding it keeps only the task that wants it
waiting; an index in use is reported as of its
lock's acquisition, marked busy and not evictable for that tick, and an
eviction of it answers Busy and touches nothing, because "evicted"
means the RAM is free, and the RAM of a copy a search still holds is
not). It certifies that every
shard holds the same incarnation and configuration of the index, and
catches a copy that a drop or a create did not reach; it does not look
at the unsearched copies' files, so damage to them (a missing
directory, a corrupt graph, a bad run) surfaces when that copy is
searched, as `registered but cannot be opened`, and until then the
searches that do not touch it are served. The alternatives this
replaced: opening every unsearched copy on every routed search (which
reopened evicted copies without bound, on the search path, and
writable on a read-only server), and reading the registry and the graph
header on the shard's single-threaded runtime (where a slow filesystem
stalled every request on the shard). `EXPLAIN` shows the probe as a
phase (`probe N shards X.XXms`, `N` being the shards not searched).

**An index from before generations is never merged across shards.** A
registry written by 0.7.3 or earlier records no generation for its
indexes; they read as the legacy generation, which is the value their
payload keys are written under and not an incarnation, so two such
copies cannot be told apart. Searching every copy would avoid an
omission but would not prove the copies belong together, so an index
held by more than one shard with no incarnation to compare is refused
on every search, routed or not, with the message above: a server fault,
whatever the request (a query of the wrong dimension is that fault too,
as every server fault ranks above a refusal). A store with one shard
has nothing to compare and is searched as before. A legacy copy next to
one created since generations existed is two indexes, and inconsistent.

**A store holding such an index opens only read-only.** Its registries
record no generation, or its delta logs no row versions, and a write to
it could be lost on replay. A writable open checks for both before it
writes anything - no layout, no value-log snapshot, no cache, no blob
reclamation - and refuses the whole store, mixed ones included:

```
vindex 'docs' was written by an older skeg: this build does not open the store for writing; open it read-only (--mode serve), or convert the store offline into a new one with `skeg convert`
```

`--mode serve` opens it and leaves every byte as it was. The remedy the
line names depends on what the index is, as `skeg convert` reads it:

| the index | the line says | remedy |
|---|---|---|
| no generation, a flat base, a delta log before V3: the layout 0.7 wrote | `was written by an older skeg` | `skeg convert` into a new store ([operations](operations.md#a-store-written-by-an-older-skeg)) |
| no generation, and a generation slot, a V3 log or no log: a 0.8 build wrote into it | `predates index generations in a layout 0.7 did not write` | load its rows from their source into a new store; `skeg convert` reports it and does not convert it |
| a generation, and a delta log missing or before V3 | `has a delta log that records no row versions` | load its rows from their source into a new store |

The same text follows `ERR [NEEDS_CONVERSION]` when a write reaches such a
copy, and the reports on copies with no incarnation name `skeg convert`
only when every copy is in the layout 0.7 wrote. An export read back
through the search path is not a substitute for either remedy: a search
is approximate, so it cannot guarantee every row, and neither 0.7.2 nor
this build lists a legacy index's ids.

You are told at the door, not at the first search. Opening a store logs
one warning per index whose copies are not one index, whatever the
server's mode: `LEGACY_MULTI_SHARD_UNADOPTED` for copies that name no
incarnation, `INDEX_INCONSISTENT` for copies that differ.

```
WARN state="LEGACY_MULTI_SHARD_UNADOPTED" index=docs tenant=0 shards=2 of=2 dim=768 kind=4
```

`SKEG.HEALTH <name>` reports it as a line of its own and grades the
index `CRITICAL`: the files are intact, and no search of it is served,
which is not something maintenance will fix or an operator can wait out.

```
state CRITICAL
legacy_multi_shard_unadopted 2 of 2 shards; nothing tells the copies apart, so every search of it is refused; a store holding it opens only read-only: load its rows from their source into a new store
reason the copies of this index name no incarnation: nothing tells them apart, so every search of it is refused; a store holding it opens only read-only: load its rows from their source into a new store
```

`SKEG.CHECK <name>` names it among its findings, with the same remedy.
Both read the identity catalogue each shard built when it opened, kept
current by the creates and drops made through the server. They are not
a check of the files on disk as they are now: a copy whose files are
replaced under a running server is not reported until the next open,
although the request path refuses writes to it.

## Refusals in the log: counted in full, shouted about once

A refusal is caused by the CALLER, and a caller that keeps causing one keeps
causing it as fast as it can send. Logging a line per refusal turns a 54-byte
request into ~119 bytes of log: measured on the real binary, one anonymous
connection produced 36 832 refusals/s = **4.38 MB/s of log, 2.2x the bytes it
sent**. That is a denial-of-service surface against
your disk and your log pipeline, not against the server's memory, and no
counter or budget was watching it.

So the two channels do different jobs:

- **`debug!`: every refusal, always.** Turn it on for one connection's worth
  of investigation, not for a fleet.
- **`warn!`: at most one line per KIND of refusal per 10 seconds**
  (`REFUSAL_WARN_WINDOW`). Nine kinds, one clock each, claimed with a CAS -
  so a flood of one kind cannot silence the first occurrence of another, and
  two threads refusing in the same instant produce one line rather than two.
  The line says the window applies, so a reader does not mistake one line for
  one event.
- **`skeg_*_refused_total`: every refusal, unsampled.** This is the volume.
  Alert on the counter's rate; use the warn line to notice, not to count.

Same rule on both wires, and the same code: `shard_error` (RESP3) and
`shard_err_to_response` (native) choose the level per arm. What is sampled is
what the caller decided - every `AdmissionError`, a full VSEARCH pool, and a
request wrong for the index it names. What is NOT sampled is what the SERVER
suffered - storage errors, an unreachable shard - because no client is
throttling those and an operator needs each one.

After the change, the same 20 000-refusal flood produces **one warn line, 327
bytes**, and `skeg_crossslot_refused_total` reads 20 000 on the same
connection (2026-09-04).

## Prometheus scrape config

Drop into your `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: skeg
    scrape_interval: 15s
    static_configs:
      - targets: ['skeg-host:9090']
        labels:
          tier: pq128       # whatever you pass to --tier
          environment: prod
```

That is enough to populate the dashboard JSON shipped under
[`assets/grafana/`](../assets/grafana/).

## OpenTelemetry: use the collector's Prometheus receiver

skeg does not link the OpenTelemetry SDK directly on the hot path. Atomic
counters keep the per-op overhead near zero; an OpenTelemetry receiver in
your collector picks up the same `/metrics` endpoint and forwards it as
OTLP. Sample [otel-collector-config.yaml](../assets/grafana/otel-collector-config.yaml):

```yaml
receivers:
  prometheus:
    config:
      scrape_configs:
        - job_name: skeg
          scrape_interval: 15s
          static_configs:
            - targets: ['skeg-host:9090']

exporters:
  otlphttp:
    endpoint: https://your-backend.example.com/v1/metrics
    headers:
      authorization: Bearer ${OTEL_TOKEN}

service:
  pipelines:
    metrics:
      receivers: [prometheus]
      exporters: [otlphttp]
```

The collector handles batching, retry, auth, and TLS. skeg stays in its
lane (zero-overhead counters + Prometheus expose).

## EXPLAIN

`SKEG.VSEARCH name k l_search vector [WITHPAYLOAD] [FILTER expr] EXPLAIN`
answers `[hits, text]`: the hits exactly as the same query returns them
without `EXPLAIN`, then one Bulk string. The text is a profile of the search
that just ran, for a person at a terminal. Three captures from the test
suite (one shard, a few hundred rows, so the times are small):

A walk with `WITHPAYLOAD`, on an index flushed but not yet consolidated,
so its one run held every live row and was scanned rather than walked:

```
skeg explain v0 (unstable: lines, names and units may change between releases; not for programs)
index docs kind tq2 backend disk l 37 (index default) k 5 shards 1
shard 0:
  walk visited 0 segments 1 candidates 20 entry_cache off run_scan_fallback 1
  rerank reads 20 budget 64 adaptive_skips 0
  plan walk
  time walk 0.05ms rerank 0.03ms delta 0.00ms payload 0.02ms
total:
  visited 0 candidates 20 rerank_reads 20
  time candidates 0.05ms rerank 0.03ms delta 0.00ms payload 0.02ms merge 0.02ms wall 0.22ms
```

A filtered query on disk, its three rows still in the delta:

```
skeg explain v0 (unstable: lines, names and units may change between releases; not for programs)
index docs kind tq2 backend disk k 3 shards 1
shard 0:
  rerank reads 0 budget 64 adaptive_skips 0
  filter matched 2 of 3 (66.7%) bytes 16 plan exact-scan
  time filter 0.00ms scan 0.00ms rerank 0.00ms
total:
  candidates 2 rerank_reads 0 matched 2
  time filter 0.00ms candidates 0.00ms rerank 0.00ms merge 0.00ms wall 0.04ms
```

A quantized flat index (`tq2`), on its first search after an insert:

```
skeg explain v0 (unstable: lines, names and units may change between releases; not for programs)
index docs kind tq2 backend flat k 3 shards 1
shard 0:
  scan rows 3 plan flat-scan
  rerank cosines 3 width 3
  time scan 0.00ms rerank 0.00ms prepare 0.15ms
total:
  candidates 3 rerank_cosines 3
  time candidates 0.00ms rerank 0.00ms prepare 0.15ms merge 0.00ms wall 0.20ms
```

- `l` is the list length the walk ran with: `(index default)` when the
  request passed `0`, `(clamped)` when the request-side ceiling cut it. It
  appears only when a walk ran, taken from the first shard that walked: a
  filtered scan or route and a flat index use no `L` and claim none.
- `walk` is the graph walk (disk, no filter): candidates visited, segments
  walked (base plus runs), whether the entry cache seeded it, and how many
  runs were scanned instead of walked because maintenance was behind. A
  filtered query on disk takes a `plan` instead: `exact-scan` of the match
  set below the crossover, `ivf-route` above it (with the router's
  `shortlist`).
- `rerank` on disk is the f32 rows read from disk against the budget the
  query was allowed (`k * 8`, at least 64).
- A flat index reports `scan rows N plan flat-scan`, where `rows` is what
  its kernel processed, counted by the engine: the live rows on the
  row-major paths, whole blocks (dead lanes included) plus the live tail on
  the tq4 block path. On the exact tier (`f32`) that scan is the whole
  search. On the quantized tiers the scan ranks on the proxy and the
  survivors get an exact cosine, in RAM: `rerank cosines N width W`, named
  as what it is rather than as disk reads, with its own `rerank` time.
- `filter` is the match set the filter materialised: how many ids, their
  share of the shard's rows, the bytes they hold in RAM (`matched * 8`).
- `time` is per phase, per shard: `payload_index` when this search had to
  load or rebuild the payload index before its filter could read it (once,
  on the first filtered search after the index was reopened following an
  eviction; absent on every search after that one), then `filter`, then
  `walk` or `scan` (the
  candidate phase), `rerank`, `delta` (the in-RAM memtable, a phase only the
  walk has of its own: the filtered plans score delta rows inside their
  scan), `prepare` only when this search happened to pay a one-time cost (a
  flat index quantising its rows or laying out its blocks after an insert;
  the capture above shows that cost dwarfing the scan), and `payload` only
  when `WITHPAYLOAD` had a hit to attach. In `total:` counts are summed
  over the shards and times are the slowest shard's (the shards run in
  parallel), plus the coordinator's `probe` when the search was routed
  (the shards asked for their copy's identity, and what that round trip
  cost; a full fan-out has no probe and no line for it), its `merge`, and
  the `wall` time from parse to reply.
- `nothing ran` is a shard whose search returned before any phase: no
  rows, or a `k` of zero (which also skips the filter: no match set is
  built for nothing, and no payload index is loaded to build one from).
  `search skipped` is a shard whose filter ran and
  matched nothing the index holds, so no search phase followed; the filter
  is still reported. A scan over a match set the index does not hold, or a
  route whose shortlist came out empty, did run: they report their time and
  zero candidates.

A line, a count or a time that is absent is a phase that did not run.
**The text is not stable**: it says so on its first line, and nothing
should parse it. The probes are the same ones the counters in this
document publish (`skeg_vsearch_walk_hops_total`,
`skeg_vsearch_rerank_reads_total`, and their siblings), read from one
`SearchStats` per search; `EXPLAIN` adds only the formatting. The native
protocol does not expose it in 0.8.

## Tracing

`skeg-server` uses the `tracing` crate. The default subscriber writes
structured log lines to stdout; level is controlled by `RUST_LOG`
(`RUST_LOG=info,skeg_server=debug` is a reasonable production setting).

### OTLP span export

When the binary is built with `--features tracing-otlp` (released
binaries from v0.3.6 onwards include it by default) and the env var
`SKEG_TRACE_OTLP_ENDPOINT` points at an OTLP/gRPC collector, spans flow
to the collector in addition to stdout.

```bash
export SKEG_TRACE_OTLP_ENDPOINT=http://collector:4317
export SKEG_TRACE_SAMPLE_RATE=1.0
export SKEG_TRACE_RESOURCE_ATTRS="region=eu-west-1,host=skeg-01"
skeg --mode serve --tier pq:128:256 --data-dir /var/skeg --addr :7379
```

| Env var (file key under `observability.`) | Meaning | Default |
|---|---|---|
| `SKEG_TRACE_OTLP_ENDPOINT` (`trace_otlp_endpoint`) | OTLP/gRPC URL. Unset = no export. | unset |
| `SKEG_TRACE_SAMPLE_RATE` (`trace_sample_rate`) | Head-based sampling, 0.0 to 1.0; a value outside it refuses the start. | `1.0` |
| `SKEG_TRACE_RESOURCE_ATTRS` (`trace_resource_attrs`) | `k1=v1,k2=v2` resource labels. | unset |

Read at start; see [settings read at start](reference.md#settings-read-at-start).
The log and `skeg config show` print the endpoint with its credentials,
query and fragment replaced by `***`.

Spans currently emitted by `VSEARCH`:

- `vsearch` (parent): tenant, vindex, k, l_search, vector_dim, hits.

Span hierarchy expands in subsequent releases (child spans for walk and
rerank phases).

### Overhead

Microbenched on M1 Pro (`crates/skeg-server/benches/tracing_overhead.rs`):

| Configuration             | ns / span | vs baseline |
|---------------------------|-----------|-------------|
| no subscriber             | 1.64      | 1.00x       |
| subscriber + filter drops | 1.54      | 0.94x       |
| subscriber + emit to sink | 1116      | 680x        |

For VSEARCH (~1500 us per query) the overhead at full-trace
visibility is around 0.07%.

## Opting out

If you build skeg from source and want a slim binary with no HTTP
exporter, drop the default feature:

```bash
cargo build --release -p skeg-server --no-default-features
```

The `--metrics-port` flag stays parseable but logs a warning instead of
binding. No tiny_http link, no thread spawn.

## Performance notes

- Hot path: every counter increment is a single relaxed atomic add. Per
  op overhead measured around 3-5 ns on M1 Pro.
- Scrape cost: serialising the full metric set into Prometheus text takes
  ~150 us for the default schema (about 1 KB of output). Safe to scrape
  at 1 Hz; the cost is in the scrape handler, not the hot path.
- Memory: counters are static globals; total footprint stays under
  64 KB regardless of traffic volume.
