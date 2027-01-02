# Vector commands and server capabilities

Look up the arguments and replies for Skeg vector commands over RESP.
See [index management](../guides/managing-indexes.md) for a worked example
or [write outcomes](../guides/write-outcomes.md) for retry and recovery.

| Task | Commands |
|---|---|
| Create or remove an index | [`VINDEX.CREATE`](#create-an-index), [`VINDEX.DROP`](#drop-an-index) |
| Change an index in place | [`VINDEX.ALTER`](#change-an-index) |
| Find an index or inspect its configuration | [`VINDEX.LIST`, `VINDEX.INFO`](#inspect-an-index) |
| Write, read or delete a row | [`VSET`, `VGET`, `VDEL`](#write-read-and-delete-rows) |
| Write several rows | [`VMSET`](#write-a-batch) |
| Run a nearest-neighbour query | [`VSEARCH`](#search) |
| Inspect or consolidate an index | [`VINDEX.SHARDS`, `HEALTH`, `CHECK`](#inspect-index-health), [`VINDEX.CONSOLIDATE`](#consolidate-an-index) |
| Discover features and limits | [`CAPABILITIES`](#server-capabilities) |

## Command reference

### Index names

Use ASCII letters, digits, `.`, `_` and `-`. Names cannot be empty or contain
`..`. The maximum stored name is 240 bytes, including the tenant prefix.
Read `limits.index_name_max_bytes` for the space available to the caller.

Skeg refuses a name beyond this limit rather than shortening it. Conversion
from a legacy store reports an incomplete conversion for an index whose name
cannot fit, including legacy names of 241–248 bytes.

### Create an index

```text
SKEG.VINDEX.CREATE <name> <dim> [KIND <kind>] BACKEND flat|disk
                   [PERSISTENCE ephemeral|durable] [L <n>]
                   [METRIC <space>] [GRAPH <graph>] [GRAPHSPACE <space>]
                   [TEMPLATE <name>] [IFNOTEXISTS]
```

The positional form, `SKEG.VINDEX.CREATE <name> <dim> [<kind>] disk`, creates
a durable disk index. Both forms default to `tq2` when the kind is omitted.

What a create does not name comes from the template it names with `TEMPLATE`,
else from the server's `index_defaults`. See
[index defaults and templates](configuration.md#index-defaults-and-templates).
`METRIC`, `GRAPH`, `GRAPHSPACE` and `TEMPLATE` need Skeg 0.8.2 or later.

### Backend and persistence

| Backend | Persistence | Behaviour |
|---|---|---|
| `disk` | `durable` or omitted | Stores a persistent Disk/Vamana index. |
| `flat` | `ephemeral` | Creates a temporary in-memory search index. |
| `disk` | `ephemeral` | Refused. |
| `flat` | `durable` or omitted | Refused. |

The kind determines which backends accept the index and which dimensions
are valid. The dimension must be positive, within `limits.max_dim`, and
divisible by the value in the last column.

| Kind | Backends | Dimension multiple |
|---|---|---:|
| `f32`, `binary` | `flat` | 1 |
| `int8` | `flat`, `disk` | 1 |
| `tq1` | `flat`, `disk` | 8 |
| `tq2` | `flat`, `disk` | 4 |
| `tq4` | `flat`, `disk` | 2 |

For example, create a temporary flat index for 768-dimensional vectors:

```text
SKEG.VINDEX.CREATE articles 768 KIND f32 BACKEND flat PERSISTENCE ephemeral
```

`L` applies to disk indexes. It defaults to 100 and accepts values from 1
through `limits.max_l`. A search with `l_search=0` uses that default. A nonzero
search effort overrides it for the query. See [choosing search effort](../guides/search-quality.md).

`IFNOTEXISTS` returns `OK` for an existing index whose dimension, kind, backend,
persistence, `L`, metric, graph and graph space match the request. A mismatch returns an error naming the
field; the option does not change an existing index's settings.

### Metric and graph space

`METRIC` is the space results are scored in. `GRAPH` is the kind of graph a
disk index walks, and `GRAPHSPACE` the space that graph is built in; without
it the graph uses the index's `METRIC`. `GRAPH` and `GRAPHSPACE` apply to disk
indexes. This build serves `GRAPH vamana` and three metrics:

- `cosine`, the default: scores lie in `[-1, 1]` and a vector's norm does
  not change its rank;
- `dot`: the score is the raw inner product, higher is closer and unbounded.
  It needs `KIND tq2` or `tq4` unless `GRAPHSPACE` is `cosine`; a flat index
  takes `f32`, `tq2` or `tq4`;
- `l2`: the score is minus the Euclidean distance, `-||q - x||`, so higher is
  closer and an identical vector scores 0. It takes the same kinds as `dot`.
  On a disk index, a query much longer than the rows can need a larger `L`.

On a disk index with `METRIC dot` or `l2`, a search can miss some of the best
rows when they are a small group, under about 1% of the index, much longer than
the rest, such as a few rows scaled up to rank first. Raise `L` or the search's
`l_search` to 800 or more in that case, and check the results on your own data.

`METRIC dot GRAPHSPACE cosine` finds candidates by direction, on a cosine
graph and its codes, and scores them by inner product. A long row that is not
close in direction can be missed; `METRIC dot` alone looks for it. When vector
lengths vary widely, most of the best rows are missed and a larger `L` does not
bring them back, so use this only when lengths are close to each other.

`METRIC l2 GRAPHSPACE cosine` likewise finds candidates by direction and ranks
them by distance, so a row near the query but at a wide angle to it, as short
vectors can be, can be missed; `METRIC l2` alone looks for it.

### Change an index

Needs Skeg 0.8.2 or later. Check for `vindex.alter` in `features`.

```text
SKEG.VINDEX.ALTER <name> [METRIC <space>] [GRAPH <graph>]
                  [GRAPHSPACE <space>] [KIND <kind>] [L <n>]
                  [TEMPLATE <name>]
```

`SKEG.VINDEX.ALTER` changes a disk index in place, on every shard or on none,
from the vectors it already holds. What is not named stays as it is, except
that `METRIC` alone also asks for a graph in that space. With `TEMPLATE`, what is
not named comes from the template, as at a create. When it answers `OK`, searches
use the new settings; a new `l_build` applies to the graphs built from then on.

- `L`, and `METRIC dot` or `l2` with `GRAPHSPACE cosine` on a cosine index,
  change at once.
- `KIND`, and a change of the graph's space, first read every vector to encode
  it again. The index serves its old settings until then.
- After a change of the graph's space, each shard builds its graph again in the
  background. Until it has, searches walk the old graph and can miss more;
  `dirty` in `SKEG.VINDEX.INFO` stays true. `SKEG.VINDEX.CONSOLIDATE` builds it
  now.

If the index is dropped or altered by someone else while it is encoded, the
command fails and changes nothing.

### Inspect an index

```text
SKEG.VINDEX.LIST
SKEG.VINDEX.INFO <name>
```

`LIST` returns a text bulk string with one line per visible index. An empty
listing is an empty string. Names are relative to the authenticated tenant's
namespace. Operational counts in a listing are not a complete inventory of
application documents.

`INFO` returns a RESP3 map, or a flat array of key/value pairs on RESP2.
An unknown index returns an error. A registered but unreadable or incomplete
index is a storage error rather than an empty index or a missing one.

The response includes the index's backend, persistence and `incarnation`.
The incarnation identifies this creation of the index: it survives flush,
consolidation, restart and eviction, but changes after a drop and re-creation.
It is null for older stores without recorded identities. Use it when a client
needs to distinguish a cached index from a new index with the same name.
A creation timestamp alone cannot distinguish two creates in one millisecond.

Configuration fields include `dim`, `kind`, `backend`, `persistence`, `l` and
`metric`. A disk index also reports `graph`, `graph_space`, `rerank` (its `mult`,
`floor` and `stop`) and `cache_size` in MiB. The first three are null for a
flat index, and `cache_size` is null where none was set. The `count` field is the vector count. `graph_backing` and
`codes_backing` report where this index keeps those structures. `bytes_ram` is
the heap the index holds; see
[memory per index](../operations/operations.md#memory-per-index) for its parts. Use process
metrics for total RSS. Read `sample_coverage`, `sample_incomplete` and the
truncation indicators when interpreting sampled `payload_fields`.

### Inspect index health

```text
SKEG.VINDEX.SHARDS <name>
SKEG.HEALTH <name>
SKEG.CHECK <name>
```

All three address an index in the caller's tenant namespace and return a text
bulk string. They are inspection commands, not repair requests.

| Command | Purpose | How to read the response |
|---|---|---|
| `VINDEX.SHARDS` | Inspect per-shard LSM state | Read live rows, delta, runs and debt per shard. A shard without the index can be reported with `absent=1`. |
| `HEALTH` | Assess maintenance backlog and index coverage | Read the `state` and accompanying details. `UNASSESSED` or `PARTIAL` does not mean zero backlog or full coverage. |
| `CHECK` | Inspect index consistency | A report with no detected problems is the text `OK\n`; otherwise read each reported problem. |

The RESP reply's success does not by itself mean the index is healthy: a
problem report is still a returned bulk string. Unknown, unreadable or
incomplete states require investigation. A consistency check cannot certify
application document completeness, semantic relevance or backup recoverability.
See [monitoring](../operations/observability.md#inspect-one-index) for how to
combine these reports with metrics and logs.

### Write, read and delete rows

```text
SKEG.VSET <name> <id> <vector> [PAYLOAD <blob>]
SKEG.VGET <name> <id> [WITHPAYLOAD]
SKEG.VDEL <name> <id>
```

An ID is a decimal unsigned 64-bit integer. Vector arguments contain exactly
`dim × 4` bytes, with one little-endian float32 per coordinate. Use the same
encoding for every kind, including `binary`.

`VSET` creates or replaces the row and returns `OK`. Omit `PAYLOAD` to keep an
existing payload. Supply `PAYLOAD` to replace the entire payload, using an
empty bulk string to store an empty payload. The server advertises the
per-item limit in `limits.payload_max_bytes`.

`VGET` returns the stored vector bytes, or null for a missing row. When the
server advertises `vget.withpayload`, `WITHPAYLOAD` returns
`[vector, payload, version, incarnation]` from one observation on RESP2 and RESP3.
The payload is null when absent and an empty bulk string when stored empty.
The version is a decimal unsigned integer encoded as a bulk string. For
a missing row, the first three fields are null. The incarnation is the
32-digit hexadecimal identifier from `VINDEX.INFO`, or null for an older
index without a recorded identity.

`VDEL` returns 1 for a removed live row and 0 when no live row was removed.

Follow [update and delete an article](../guides/updating-data.md) for a worked
example of coordinating vector rows with application records.

### Drop an index

```text
SKEG.VINDEX.DROP <name>
```

A successful drop returns `OK`. Manage independent application keys
separately. A later create with the same name has a new incarnation.

### Write a batch

```text
SKEG.VMSET <name> <id> <vector> <payload> [<id> <vector> <payload> ...]
SKEG.VMSET <name> NOPAYLOAD <id> <vector> [<id> <vector> ...]
```

**Arguments.** One or more triples with a payload field each, or, with
`NOPAYLOAD`, one or more pairs without it. `NOPAYLOAD` needs Skeg 0.8.2 or later. Each vector
uses the same little-endian float32 encoding as `VSET`. An empty payload field
leaves a new row without a payload and preserves the current payload when
replacing an existing row. To store an empty payload or clear its previous
contents, use `VSET ... PAYLOAD` with an empty blob.

**Limits.** In 0.8, at most 4096 items, 64 MiB of vector bytes across the batch
and 1 MiB for any one payload. Read the corresponding fields under
[`limits`](#server-capabilities) for the connected server. Additional RESP and
memory-admission limits apply. Size and structural checks occur before item dispatch;
dimension, finite-coordinate and item-admission checks can fail per item.

**Response.** An array of exactly one result per input item, in request order.
Each entry is simple-string `OK` or a RESP error. Clients can represent nested
errors as objects inside the result array instead of raising one exception.
Item error descriptions are bounded and can be truncated; do not use their
full prose as a stable application interface.

**Atomicity and concurrency.** Items are independently applied and may run
concurrently. There is no batch rollback. Avoid repeated IDs within a batch;
reply order is not an ordering guarantee for writes to the same ID. Only a
new live ID consumes another logical vector-quota slot.

**Failure handling.** A complete item success remains a success when a sibling
fails. A top-level validation refusal is different from losing the reply after
dispatch. Follow [batch ingestion](../guides/bulk-ingestion.md) for a complete
partial-failure example and [write outcomes](../guides/write-outcomes.md) for
retry and reconciliation rules. Read-only serving refuses this mutation.

### Consolidate an index

```text
SKEG.VINDEX.CONSOLIDATE <name>
```

**Purpose.** Fold disk-index delta/run data into the graph. The operation is a
no-op for flat indexes and returns `OK` when the requested work succeeds or
is not needed. Read-only serving refuses it.

**Failures.** An unknown or unreadable index returns an error. A maintenance
memory refusal returns `BACKPRESSURE`. The command spans shards, so a failure
does not establish that every shard remained unchanged. A failed consolidation
does not roll back previously ingested rows. Handle it as maintenance, separately
from the outcome of the writes that preceded it.

### Search

```text
SKEG.VSEARCH <name> <k> <l_search> <query>
             [WITHPAYLOAD] [FILTER <expr>] [EXPLAIN]
```

`k` is the maximum number of results. `l_search` controls graph-search effort,
and filters can select another query plan. The server clamps the arguments to
`limits.max_k` and `limits.max_l`. Query vectors use the same byte format and
dimension as stored vectors.

Payloads containing `key=value` fields can be filtered with `=`, `IN (...)`,
`>=`, `>`, `<=`, `<`, `BETWEEN a AND b`, `EXISTS`, and boolean `AND`, `OR`, `NOT`
with parentheses. See [the filter reference](filters.md) for types, complete
grammar and which rows `NOT` can match, or
[payloads and filters](../guides/filtered-search.md) for an example.

`EXPLAIN` adds a human-readable query profile. Its wording is not a stable
interface; use it to investigate a query rather than as an application response
schema. See [observability](../operations/observability.md#understand-a-query).

## Result formats

| Options | Reply |
|---|---|
| Default | Flat array `[id, score, id, score, ...]` |
| `WITHPAYLOAD` | Flat array `[id, score, payload, id, score, payload, ...]` |
| `EXPLAIN` | Array `[hits, profile_text]`. The first element keeps the requested pair or triple format. |

Each ID is a decimal bulk string. Scores are RESP3 doubles or decimal bulk
strings on RESP2. A missing payload is null. A stored empty payload is an
empty bulk string. If the query finds no hits, the hit array is empty.

## Temporary index files

Ephemeral indexes may use per-shard `scratch/` files while the process runs.
The next writable open discards the temporary indexes and attempts to remove
that scratch directory, including after an unclean exit. A read-only open
does not remove it.

If scratch cleanup fails, the store can still open, but obsolete files remain
on disk. `skeg_scratch_not_removed_at_open_total` records the failure. Payload
snapshot failures can also increase `skeg_payload_index_write_failures_total`
and keep more data resident. Check permissions and reclaim obsolete scratch
files while the writer is stopped; do not delete files from an active store.

## Server capabilities

Ask the server which commands, kinds and limits it advertises:

```text
SKEG.CAPABILITIES
```

The response is a RESP3 map, or a flat array of pairs on RESP2. `HELLO 3`
also includes this map under `skeg`; `HELLO 2` does not. On a strict server,
authenticate before requesting capabilities.

| Field | Meaning |
|---|---|
| `server`, `version` | Server name and version. |
| `wire`, `resp_versions` | Transport and supported RESP versions. Read `proto` in `HELLO` for the connection's negotiated version. |
| `kinds`, `kind_constraints`, `create_default_kind` | Kinds in wire order, each kind's `dim_multiple`, and the kind used when creation omits `KIND`: the `code` of `index_defaults`, or `tq2` without one. |
| `backends`, `persistence` | Backend and persistence options. Use the [compatibility table](#backend-and-persistence) to choose a supported combination. |
| `features` | Feature names advertised by the build. |
| `limits` | Dimension, search, batch, payload and name limits. |
| `access_mode` | `read-write` or `read-only`. Read-only mode refuses mutations. |
| `auth` | `supported` indicates a tenant backend is configured. `required` indicates strict mode. |
| `memory_profile`, `graph_placement`, `codes_placement` | Process profile and requested disk-index placement. Inspect the index itself with `VINDEX.INFO` for its current backing. |

| Limit field | Effect |
|---|---|
| `max_dim` | Maximum accepted vector dimension. |
| `max_k`, `max_l` | Search clamps arguments to these values. Creation rejects an `L` above `max_l`. |
| `vmset_max_items`, `vmset_max_vector_bytes` | Maximum batch item count and total bytes of vector arguments. |
| `payload_max_bytes` | Maximum payload size for one `VSET` or `VMSET` item. |
| `index_name_max_bytes` | Maximum name length available in the caller's tenant. |

### Read capabilities in a client

Check the relevant entry in `features` before using an optional argument.
For `VGET ... WITHPAYLOAD`, check `vget.withpayload`. The search features are
`vsearch.withpayload`, `vsearch.filter` and `vsearch.explain`. The index features are `vindex.info`,
`vindex.create.keywords`, `vindex.create.persistence`, `vindex.create.l`,
`vindex.create.ifnotexists` and `vindex.alter`. Use `access_mode` to determine whether the
process accepts mutations and `auth` to determine the login policy.

During the 0.8.x series, existing keys keep their types and meanings. New keys,
feature names and limit entries can be added. Clients should ignore unknown
fields and avoid depending on array order, except for the advertised wire order
of `kinds`.

Limit values can change between releases. Read them from the connected server
instead of treating a value from this manual as permanent. Capability lookup
does not inspect the store or check its health.
