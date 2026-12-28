# Client reference

This page is for people who write a skeg client or call the server directly.
It covers errors, retries, authentication, timeouts, limits, filters and
persistence: what the server answers, and what a client may rely on.

See [index commands](#index-commands), [filtered search](filtered-search.md)
and [multi-tenancy](multi-tenancy.md) for command syntax.
The wire contract itself is the case files in
[`conformance/`](../conformance/README.md).

## Redis compatibility

RESP2/RESP3 is transport compatibility, not all Redis functionality. The
command parser supports `HELLO`, `PING`, `ECHO`, `GET`, `SET`, `APPEND`,
`DEL`, `EXISTS`, `MGET`, `MSET`, `INCR`, `DECR`, `INCRBY`, `DECRBY`,
`SELECT` and the documented `SKEG.*` surface. Argument support is
command-specific; see the [conformance cases](../conformance/README.md).
Transactions (`MULTI`/`EXEC`), scripting (`EVAL`), Redis Cluster commands,
pub/sub and RediSearch `FT.*` are not supported.

- MSET is atomic only within one storage shard. A cross-shard request is
  rejected before writes with `CROSSSLOT`. Redis hash tags do not alter
  routing. A client must not silently split a batch while promising atomicity.
- SKEG.VMSET returns per-item outcomes; inspect every item rather than treating
  receipt of an array as success of the whole batch.
- Strict tenant authentication is `HELLO 2|3 AUTH user pass`, enabled explicitly
  with `--tenant-auth` and `--tenant-strict`. No tenant flags means anonymous,
  single-tenant operation, not authenticated tenancy.
- Overload can return BACKPRESSURE. Retry only where the operation contract
  allows it, with a deadline; invalid requests are not retryable overload.
- The native binary has a different command surface and no equivalent
  multi-tenant listener. A shared command name is not a parity guarantee.

## Discovering the server

`SKEG.CAPABILITIES` returns a map on RESP3 and a flat array of alternating
keys and values on RESP2. `HELLO 3` includes the same map under `skeg`.
`HELLO 2` omits it.

| key | value |
|---|---|
| `server`, `version` | `skeg` and the server's version |
| `wire`, `resp_versions` | `resp` and `[2, 3]`: what the server speaks (the connection's own protocol is `proto` in `HELLO`) |
| `kinds` | the tiers `SKEG.VINDEX.CREATE` accepts, in wire order: `f32 int8 binary tq1 tq2 tq4` |
| `kind_constraints` | per kind, the rule a dimension must satisfy: `dim_multiple` (8 for `tq1`, 4 for `tq2`, 2 for `tq4`, 1 otherwise), the same rule `SKEG.VINDEX.CREATE` enforces |
| `create_default_kind` | the kind `SKEG.VINDEX.CREATE` uses when the request names none: the `code` of `index_defaults`, or `tq2` without one; `--tier` does not change it |
| `backends` | `flat` and `disk`: the search structure |
| `persistence` | `ephemeral` and `durable`: whether the index survives a restart. Advertised separately from `backends` because the create takes them separately; not every pairing is accepted, and the create's own refusals name which |
| `features` | names a client checks before using them, the build's surface: `vindex.info`, `vindex.create.keywords`, `vindex.create.persistence`, `vindex.create.l`, `vindex.create.ifnotexists`, `vindex.alter`, `vsearch.withpayload`, `vsearch.filter`, `vsearch.explain`, `vget.withpayload` |
| `limits` | `max_dim` (a wider dense vector is refused), `max_k` (a larger `k` is clamped by `SKEG.VSEARCH`) and `max_l` (`SKEG.VINDEX.CREATE L` past it is refused, `SKEG.VSEARCH l_search` past it is clamped) |
| `access_mode` | `read-write`, or `read-only` for a serve process, which parses every command and refuses every mutation |
| `auth` | `supported` (a tenant backend is configured) and `required` (it is strict: nothing but a `HELLO` carrying `AUTH` runs before a verified login) |
| `memory_profile`, `graph_placement`, `codes_placement` | the memory profile in force and the placement it and `--graph-mmap` / `--tier-mmap` ask of disk indexes (`heap` or `pageable`): a target, not any index's backing, which `SKEG.VINDEX.INFO` reports |

During 0.8.x, existing keys keep their types and meanings. New keys, features
and limit names may be added. Existing capability names stay supported during
that release series. Clients should tolerate unknown entries. Numeric limit
values may change. The command follows normal authentication and admission
rules and requires no shard lookup.

The native wire has its own handshake: a native hello needs frame version 2,
has an empty payload, and answers the protocol version and a mask of the
vector kinds the server accepts.

## Errors

### RESP3 error line

A RESP3 error line has this form:

```text
WORD [CODE] reason
```

- `WORD` is the first word. It says what kind of refusal this is and whether
  the condition can pass (see [Retrying](#retrying)).
- `[CODE]` says what the refusal is. It is present when the server decided
  the refusal from a typed value.
- `reason` is text for people. It can change between releases.

Match the word and the code. Never match the reason.

Examples:

```text
ERR [NOT_FOUND] vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see
ERR [DIM_MISMATCH] vector dim mismatch: index 'docs' expects 8, got 2 (SKEG.VINDEX.INFO docs)
ERR [SYNTAX] wrong number of arguments for 'GET'
ERR VINDEX name: 1-240 bytes, [A-Za-z0-9._-] only, no '..'
```

A line without a code says only what its word says. Do not read it as
"nothing was applied" unless the command states that guarantee (see
[Batches](#batches)). `CROSSSLOT`, `NOAUTH`, `WRONGPASS`, `NOTDURABLE` and
lines from a tenant backend (`RATELIMITED ...`) carry no code.

### Codes

| code | meaning |
|---|---|
| `NOT_FOUND` | the named index does not exist |
| `EXISTS` | the index already exists |
| `DIM_MISMATCH` | the vector's dimension is not the index's; the line names both and the command to check |
| `TOO_LARGE` | an argument is over a size limit |
| `SYNTAX` | the parser refused the command |
| `NOT_INTEGER` | the stored value is not an integer |
| `INTEGER_OVERFLOW` | the result does not fit a signed 64-bit integer; the value is unchanged |
| `DENIED` | the connection may not run this command |
| `UNKNOWN_COMMAND` | no such command |
| `INVALID` | the request is invalid for the index |
| `INDEX_FAULT` | the index's files or shards are inconsistent; the server neither serves it nor calls it missing |
| `NEEDS_CONVERSION` | an index written by an older skeg takes no writes |
| `STORAGE` | a storage failure, or a shard that did not answer in time |
| `MEMORY` | no memory headroom for the request |
| `QUOTA` | the tenant is at its vector or disk quota |
| `BUSY` | a queue is full |
| `CHANGED` | another writer changed the value while it was read |

Accept codes you do not know and treat them by their word.

### Retrying

The first word tells how to treat a refusal:

| word | meaning | what to do |
|---|---|---|
| `BACKPRESSURE`, `RATELIMITED` | a temporary condition: no memory headroom now, a full queue, or a tenant over its rate | wait, then send again what was refused, with bounded backoff |
| `NOTDURABLE` | the change was applied, but its durability or completion is not yet certain | send the same command again to make it durable or finish it; do not treat the change as absent |
| `ERR`, `CROSSSLOT`, `NOAUTH`, `WRONGPASS`, any other | no automatic retry; what was applied and the remedy depend on the command and the error (`ERR [STORAGE]` proves neither a permanent failure nor that nothing was applied) | read the code and the reason; fix the request, the login or the state, or check what was applied, before sending again |

A temporary word does not authorize replaying a whole operation. Send again
only what the reply says was refused. In a `SKEG.VMSET` reply, look at each
item: send again the items refused with a temporary word, not the items that
answered `OK`.

The code does not decide retry. `MEMORY`, for example, comes as
`BACKPRESSURE [MEMORY]` when there is no headroom now and as `ERR [MEMORY]`
for a request that can never fit.

`NOTDURABLE` comes from the admin commands that change credentials and
quotas (`SKEG.QUOTA.SET`, `SKEG.QOS.SET`, `SKEG.TENANT.DELETE`). The line says
what was applied and what is left; the same command sent again finishes it.

Retry with bounded backoff and an overall deadline, never without limit
([deployment](deployment.md)). Treat a word you do not know as not
retryable, with an unknown outcome.

### Batches

`SKEG.VMSET` answers one result per item, in request order. A failed item
carries its own error line; the other items are applied.

`SKEG.VMSET` checks the whole request before it applies any item: the
argument count, the item count, the vector and payload sizes, every id and
vector, and the index name. One error line for the whole command, instead of
an array, therefore means that no item was applied.

A multi-key `MSET` whose keys do not route to one shard is refused with
`CROSSSLOT` and writes nothing. A one-pair `MSET` is always accepted. The
server never sends `MOVED` or `ASK`.

### Native error byte

The native wire answers an error frame with a code byte and a message.

| byte | name | meaning |
|---|---|---|
| `0x01` | `NotFound` | the key, row or index does not exist |
| `0x02` | `InvalidRequest` | the request is wrong and stays wrong |
| `0x03` | `Internal` | the server's own fault |
| `0x04` | `Backpressure` | a temporary condition; the same request may succeed later |

Only `0x04` is temporary. Do not map an unknown byte to one of these codes.

On the native wire a missing key is an error with code `0x01`; on RESP it is
a null reply. A frame that declares more bytes than a connection may hold is
refused with code `0x02` and a message that says so. Ops that `skeg-proto`
defines but the server does not implement are refused by name.

## Authentication

Authentication exists on the RESP wire only. The native wire has no
authentication step, and `--tenant-auth` with `--protocol native` refuses
to start.

### Without an auth store

A server started without `--tenant-auth` refuses `HELLO ... AUTH`. Every
connection is the anonymous tenant, all zeros. Tenant and quota commands
answer that no multi-tenant backend is configured. `SKEG.SUBJECT.ERASE`
needs an authenticated tenant.

### With an auth store

With `--tenant-auth <auth.kdb>`, a client logs in with
`HELLO 2|3 AUTH <user> <pass>`. In lenient mode (no `--tenant-strict`), the
`auth` map has `supported` true and `required` false, and a connection that
does not log in is tenant zero.

In strict mode (`--tenant-strict`), every frame except a `HELLO` carrying
`AUTH` answers `NOAUTH authentication required (server is in strict mode)`
until a login succeeds on the connection. That includes `PING`, a bare
`HELLO` and `SKEG.CAPABILITIES`. See
[multi-tenancy](multi-tenancy.md#one-binary-two-profiles).

Login refusals:

| line | when |
|---|---|
| `WRONGPASS invalid username-password pair` | wrong user or password |
| `WRONGPASS too many failed attempts, try again later` | too many failures from one address |
| `BACKPRESSURE authentication workers busy` | the password-check pool is full; temporary |
| `NOAUTH authentication deadline expired` | the login did not complete in time; see [Timeouts](#timeouts) |
| `NOAUTH too many unauthenticated connections` (or `... from this address`) | strict server at its limit of connections not yet logged in, overall or for one address; the connection is closed |

### Who may run what

A tenant's keys and indexes are scoped to it; the scope takes 34 bytes of an
index name.

The store-wide commands (`SKEG.STATS`, `SKEG.SHARDS`, `SKEG.RECLAIM`) belong
to the operator. A tenant gets `ERR [DENIED]`; the admin tenant may run them.
On a server without an auth store they run only for loopback clients, and
only when the server was started with `--admin-channel loopback`; by default
nobody may run them.

Tenant administration is the admin's: a tenant gets `ERR [DENIED] admin
privileges required`. The admin reads and sets quotas; an unknown tenant is
named as such. The shipped tenant backend stores no QoS, so `SKEG.QOS.GET`
and `SKEG.QOS.SET` answer that QoS is not supported.

An index name may not contain `::` on either wire, so a client cannot name
another tenant's scope.

## Settings read at start

Each is a key of the configuration file (`--config`), and an environment
variable: its schema form (`SKEG_SEARCH__DEADLINE_MS` for
`search.deadline_ms`) or the 0.8 name in the table. The environment
replaces the file. Each is read once, when the server starts: a change
takes a restart. A value that does not parse, or falls outside its range,
refuses the start. `skeg config show` lists each with its value and where it
came from. The file itself, the order of its sources and every setting it
accepts are in [configuration](configuration.md).

| key | 0.8 environment name | range | default | what it sets |
|---|---|---|---|---|
| `search.deadline_ms` | `SKEG_VSEARCH_DEADLINE_MS` | 1 or more | 30000 | how long a vector search waits for each shard |
| `search.speed_window` | `SKEG_SPEED_WINDOW` | 1 to 2^32-1 | 5 | expansions without a change in the top `k` before `--speed` stops a walk; wider keeps recall, narrower is faster |
| `maintenance.idle_interval_ms` | `SKEG_IDLE_MAINT_MS` | 1 or more | 10000 | how often each shard looks for runs to merge, rows to patch out or a delta to fold |
| `maintenance.fold_concurrency` | `SKEG_FOLD_CONCURRENCY` | 1 to 2^32-1 | 2 | folds the process runs at once; a fold waits for a free one |
| `maintenance.consolidate_threads` | `SKEG_CONSOLIDATE_THREADS` | `auto` or 0 to 2^32-1 | `auto` | threads a rebuild takes while queries are served: `auto` is a quarter of the cores (at least one). A consolidate may take more while writes are quiet, up to the cores searches leave free. A count caps every rebuild; 0, or a count at or past the cores, is no cap |
| `maintenance.max_threads` | `SKEG_MAINTENANCE__MAX_THREADS` | `auto` or 1 to 2^32-1 | `auto` | threads all rebuilds take together, flushes and `ALTER` included; `auto` is no limit. Each consolidate takes at most its share, the maximum divided by `maintenance.fold_concurrency`. A rebuild that finds no thread free runs on one instead of waiting. Searches, and the opening of the store at start, are not counted |
| `maintenance.vacuum_garbage` | `SKEG_VACUUM_GARBAGE` | 0 to 1 | 0.25 | fraction of a run's rows that must be garbage before the run is rewritten on its own; at 0 a run is rewritten once it holds 4096 dead rows |
| `server.max_fds` | `SKEG_MAX_FDS` | 1 to 2^32-1 | 65536 | descriptor limit raised toward at start |
| `server.shutdown_timeout_ms` | `SKEG_SHUTDOWN_TIMEOUT_MS` | 1 or more | 30000 | how long `SIGTERM` lets running requests finish |
| `observability.trace_otlp_endpoint` | `SKEG_TRACE_OTLP_ENDPOINT` | `http(s)://host[:port]` | none | OTLP/gRPC collector; none, no export. Needs the `tracing-otlp` feature (default); a build without it refuses an endpoint |
| `observability.trace_sample_rate` | `SKEG_TRACE_SAMPLE_RATE` | 0 to 1 | 1.0 | fraction of traces kept |
| `observability.trace_resource_attrs` | `SKEG_TRACE_RESOURCE_ATTRS` (`k1=v1,k2=v2`) | a table of text | none | labels on every span |

The file refuses an endpoint with credentials, a query or a fragment; the
environment takes one as given. `skeg config show` and the log replace
credentials, query and fragment with `***`.

A program that embeds `skeg-vector` or `skeg-server` without the `skeg`
binary reads the 0.8 environment names as before, at first use:
`install_speed_window`, `install_vacuum_garbage`,
`install_consolidate_threads` and `install_max_maintenance_threads` in
`skeg-vector`, and the `install_*`
functions of `skeg-server`, set them instead, once, before first use.
Other environment variables the engine reads are not configuration: see
[unstable switches](unstable-switches.md).

## Timeouts

### Server deadlines

| deadline | default | how to set it | what the client sees |
|---|---|---|---|
| login, strict server on RESP | 10 s from accept | `--pre-auth-deadline-ms` (100 to 600000) or its configuration-file key | `NOAUTH authentication deadline expired`, then the connection closes |
| vector search | 30 s for the whole search | `search.deadline_ms` ([settings read at start](#settings-read-at-start)) | `ERR [STORAGE]` naming the shard and the bound |
| shutdown drain | 30 s | `server.shutdown_timeout_ms` ([settings read at start](#settings-read-at-start)) | see below |

- The login deadline ends with the first successful login. A login that
  completes after it does not sign in.
- The search deadline is a bound for a shard that never answers, not a
  latency target. A value that does not parse as milliseconds, or is 0,
  refuses the start.
- On `SIGTERM` an idle connection closes at once. A request received but not
  yet started is not run, and its client sees the connection close. A
  request already running is answered or cut at the drain deadline. See
  [operations](operations.md#graceful-shutdown).

### Client timeouts

The server has no notion of a client's request timeout; each SDK sets its
own. When a client gives up on a reply, the outcome is unknown: the server
may still apply the request. A closed connection proves nothing either way.

Before sending a request again after a timeout, consider what it does twice:

- `SET` and `SKEG.VSET` write the value you send, over whatever is there at
  that moment. If nothing else touched the key or id in between, the result
  is what the first send would have left. If another writer changed it, the
  value expired, the payload changed, or the index was dropped and created
  again, the second send overwrites what happened in between.
- `SKEG.VINDEX.CREATE ... IFNOTEXISTS` answers `OK` for an identical index.
  Without it, a second create answers `ERR [EXISTS]`.
- `DEL` and `SKEG.VDEL` count only what they removed. A delete sent again can
  answer 0 although the first one removed the row.
- `APPEND`, `INCR` and `INCRBY` add on every send. Sent again after a
  timeout, they can apply twice.

## Limits

`SKEG.CAPABILITIES` announces these under `limits`:

| name | value | meaning |
|---|---|---|
| `max_dim` | 65536 | a wider vector is refused |
| `max_k` | 4096 | a larger `k` in `SKEG.VSEARCH` is clamped |
| `max_l` | 8192 | `SKEG.VINDEX.CREATE ... L` above it is refused; `SKEG.VSEARCH` `l_search` above it is clamped |
| `vmset_max_items` | 4096 | items in one `SKEG.VMSET` |
| `vmset_max_vector_bytes` | 67108864 (64 MiB) | vector arguments of one `SKEG.VMSET`; payloads are not counted |
| `payload_max_bytes` | 1048576 (1 MiB) | one item's payload |
| `index_name_max_bytes` | 240, or 206 for an authenticated tenant | index name length for the connection that asks |

Read the limits this way:

- They are ceilings the handlers enforce, not admission. Memory, the ingress
  budget and quotas can refuse a request below them.
- An absent entry, from an older server, means not announced. It does not
  mean unlimited.
- Values can change between releases. Read them from the server; do not
  copy them into a client.

Other limits on names and values:

- An index name is 1 to 240 bytes of `[A-Za-z0-9._-]`, without `..` and
  without `::`.
- Each kind has a dimension rule, reported under `kind_constraints` in the
  capabilities map.
- Counters are signed 64-bit.
- Only database 0 exists.
- Per-tenant quotas (vectors and disk bytes) are set by the admin and refuse
  with `ERR [QUOTA]`; see [multi-tenancy](multi-tenancy.md#per-tenant-quotas).

## Filters and payloads

Payloads and filters are on the RESP wire only. See
[filtered search](filtered-search.md#scope).

A vector can carry a payload: `SKEG.VSET <name> <id> <vector> PAYLOAD <blob>`.
The keyword `PAYLOAD` is required before the blob. The blob is returned
verbatim; its whitespace-separated `key=value` tokens are also indexed for
filtering. A `SKEG.VSET` without `PAYLOAD` on an id that already has a payload
keeps that payload; `PAYLOAD ""` replaces it with an empty one. Each
`SKEG.VMSET` item carries a payload field, and an empty field there means no
payload: on an id that already has one, it keeps it. When no item has a
payload, leave the fields out:
`SKEG.VMSET <name> NOPAYLOAD <id> <vector> [<id> <vector> ...]`. To clear a
payload, send `SKEG.VSET` with `PAYLOAD ""`.

`SKEG.VSEARCH` reply shapes:

| request | reply |
|---|---|
| plain | `[id, score, id, score, ...]` |
| `WITHPAYLOAD` | `[id, score, payload, ...]`; `payload` is null for a vector without one |
| `EXPLAIN` | `[hits, text]`; the text format is not stable |

Ids are bulk strings and scores are doubles. Ties have no defined order.

`FILTER <expr>` restricts the hits to vectors whose payload matches. A
malformed expression answers `bad FILTER`, and `FILTER` without an
expression is refused. Modifiers other than `WITHPAYLOAD`, `FILTER` and
`EXPLAIN` are refused, and so is `EXPLAIN` given twice.

The grammar (`=`, `IN`, ranges, `BETWEEN`, `EXISTS`, `AND`, `OR`, `NOT`) and
how values are typed (integer or keyword) are in
[filtered search](filtered-search.md#filter-grammar).

### Reading a row

`SKEG.VGET <name> <id>` returns the vector or null. On RESP2 and RESP3,
`SKEG.VGET <name> <id> WITHPAYLOAD` returns the same four-element array.
The modifier is case-insensitive.

| # | field | live row | no live row |
|---|---|---|---|
| 1 | vector | bulk, f32 little-endian | null |
| 2 | payload | bulk when one is stored, empty included; null when none is | null |
| 3 | version | decimal `u64` as a bulk | null |
| 4 | incarnation | 32 lowercase hex digits, as `SKEG.VINDEX.INFO` gives it; null for an index written before identities existed | same |

The four come from one observation: never the vector of one write with the
payload of another, never two incarnations. A deleted and a never-written id
read the same. Compare the incarnation with the one you hold to tell an index
dropped and created again under the same name.

Check the feature `vget.withpayload` before sending the form; any other
third argument is refused as a wrong number of arguments. A row that keeps
changing while it is read answers `BACKPRESSURE [BUSY]`: read again within
your deadline. The reply is reserved before the read at its largest size
(vector, `payload_max_bytes`, version and incarnation), and refused whole
when it does not fit.

A vector written before a checkpoint whose payload did not survive a power
loss reads back with a null payload, as if none had been stored.

## Persistence

### Index commands

Use the keyword form to set the storage tier, backend and persistence.

```text
SKEG.VINDEX.CREATE <name> <dim> [KIND <kind>] BACKEND flat|disk
                   [PERSISTENCE ephemeral|durable] [L <n>]
                   [METRIC <space>] [GRAPH <graph>] [GRAPHSPACE <space>]
                   [TEMPLATE <name>] [IFNOTEXISTS]
```

The positional form `SKEG.VINDEX.CREATE <name> <dim> [<kind>] <backend>`
creates a durable disk index. The built-in default kind is `tq2`. See
[architecture](architecture.md) for the available tiers. `L` applies to disk
indexes. It sets the search list length used when `SKEG.VSEARCH` passes
`0` for `l_search`. The built-in default is 100 and the maximum is 8192.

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

What a create does not name comes from the template it names with
`TEMPLATE`, else from the server's `index_defaults`; see
[configuration](configuration.md#index-defaults-and-templates).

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

`SKEG.VINDEX.INFO <name>` describes an index. For vector write and search
syntax, see [filtered search](filtered-search.md).

### Backend and persistence

An index has two separate properties. `BACKEND` (`flat` or `disk`) is the
search structure. `PERSISTENCE` (`ephemeral` or `durable`) is whether the
index survives a restart. Two pairings exist:

| backend | persistence | result |
|---|---|---|
| `flat` | `ephemeral` | created |
| `disk` | `durable` | created |
| `flat` | `durable` | refused: a flat index is ephemeral |
| `disk` | `ephemeral` | refused: not offered |

Other create rules:

- The positional form cannot say `flat`; it is refused, naming the keyword
  form.
- `BACKEND flat` without `PERSISTENCE` is refused.
- `BACKEND disk` without `PERSISTENCE` means durable.
- An unknown persistence value is refused.

On the native wire, persistence is a field of a version 2 create. A
version 1 create means disk and durable and nothing else.

### Reading it back

`SKEG.VINDEX.INFO` reports `backend` and `persistence` separately, so a
client never infers durability from the backend. It reports `metric`, and for
a disk index `graph`, `graph_space` and `rerank`; the three are null for a
flat index. `rerank` holds the index's `mult`, `floor` and `stop`, and
`cache_size` its own cache size in MiB, null where none was given (see
[configuration](configuration.md#index-defaults-and-templates)).

It also reports `incarnation`, 32 lowercase hex digits. Compare it; do not
parse it. It tells "the index I cached against" from "a new index with the
same name". It is null only for a store written before identities existed.

### Create, drop and reuse

`IFNOTEXISTS` makes a create idempotent. An identical existing index answers
`OK`; the comparison includes persistence, metric, graph and graph space. A different one names the field
that differs. A refused create leaves the existing index untouched.

A drop frees the name. A new index with that name starts empty: it inherits
no rows from the dropped one.

### Restart

- An ephemeral index disappears on restart. A writable open removes its
  payload snapshots from each shard's `scratch/` directory. If removal fails,
  the remaining files stay on disk and cannot be adopted by an index with
  a new incarnation. Check `skeg_scratch_not_removed_at_open_total` to detect
  cleanup failures. Persistent failures can also prevent payload snapshot
  writes and keep their data in memory. A read-only open leaves the files alone.
- A durable index and its `incarnation` survive a restart.
- What an acknowledged write promises across a crash or a power loss is in
  [deployment](deployment.md#durability-and-recovery).
