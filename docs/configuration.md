# Configuration file

Every setting of the `skeg` server can come from a flag, an environment
variable or a configuration file. The file is optional: a server started with
flags alone behaves as it always did. This page covers the file, how it
combines with the other sources, and the two commands that show what a start
would use.

## A minimal file

Copy the YAML example or download [skeg.yaml](examples/configuration/skeg.yaml).

```yaml
version: 1
server:
  addr: "127.0.0.1:6380"
  data_dir: "./data"
  shards:
    count: 1
```

For TOML, copy the equivalent example or download
[skeg.toml](examples/configuration/skeg.toml).

```toml
version = 1

[server]
addr = "127.0.0.1:6380"
data_dir = "./data"

[server.shards]
count = 1
```

`version: 1` is required. Keys are nested tables: a literal dotted key such
as `server.addr:` in YAML, or a quoted `"server.addr"` in TOML, is refused.
A relative `data_dir` is taken from the directory the server starts in, not
from the file's.

## Shards

```yaml
version: 1
server:
  shards:
    count: 16
```

`server.shards.count` is `auto`, the number of performance cores of the machine,
or a count from 1 to 32. The environment is over the file: `SKEG_SHARDS` (or the
canonical `SKEG_SERVER__SHARDS__COUNT`) wins, and two names that disagree refuse
the start. `skeg config show server.shards.count` gives the count the start would
ask for and which layer it came from; the `data-dir` line of the start says how
many shards it opened and why (`3 shards (SKEG_SHARDS)`).

The count is part of a store. A store records the number of shards it was written
with and keeps it. What each way of opening does with it:

- **Read-write.** Asking for another count refuses the open, with the declared and
  the requested numbers in the message, and changes nothing on disk. Nothing is
  redistributed and nothing is reinterpreted: a different `server.shards.count`
  does not move the data to the new count.
- **`auto`.** `auto` is the performance-core count of the machine that starts the
  server. Moving a store to a machine with a different number of cores makes `auto`
  disagree with the store, and the open is refused as above.
- **Read-only (`--mode serve`).** The count is the store's. A configured count that
  differs is not used, and the start says so.

The remedy for a refused open is to set the number the store already has:
`server.shards.count: N` in the file or `SKEG_SHARDS=N`, with N the number in the
message (`declares N shards`). The count of an existing store is changed by building
a new store from it, not by a setting.

`server.shards.on_core_mismatch` is in the configuration schema and is not
supported by this build: a file that sets it is refused.

More shards run more searches at once and make each shard smaller; the count
changes recall at a given `l`, throughput, and the time of a rebuild. Compare two
runs only at the same effective count.

## Start with it

```sh
skeg --config skeg.yaml
```

or `SKEG_CONFIG=skeg.yaml skeg`. The server reads the file once, at start.
A file that does not parse, a value out of range, or a key this build does
not apply refuses the start with the file and the key named:

```text
--config bad.yaml: filters.scan_max is not applied by this build
--config bad.yaml: line 3: search.deadline_ms: expected an integer in 1..=18446744073709551615
```

## Check it before starting

`skeg config check` resolves the configuration as the server would, with
the same file, environment and flags, without opening the store, binding a
port or writing anything. It also checks what the start asks of this host's
memory.

```sh
$ skeg config check --config skeg.yaml
valid
data_dir /srv/skeg/data (file:skeg.yaml)
ingress cap 1082130432 bytes (default), on this platform now
```

Exit 0 means the server would accept it; exit 2 means it would refuse it,
with the same message on stderr. `--format json` prints one JSON object
instead. `--no-config` ignores `SKEG_CONFIG`.

## See where each value comes from

`skeg config show` prints every setting the server applies, its value and
the source it came from, and the value it overrides. Name settings to see
only those; `--sources` lists every source that has a value, not only the
next one down.

```sh
$ SKEG_VSEARCH_DEADLINE_MS=20000 skeg config show --config skeg.yaml --workers 4 --sources server.workers search.deadline_ms
server.workers = 4 (flag:--workers)
    shadows 2 (file:skeg.yaml)
    shadows 0 (default)
search.deadline_ms = 20000 (env:SKEG_VSEARCH_DEADLINE_MS)
    shadows 10000 (file:skeg.yaml)
    shadows 30000 (default)
```

`--format json` gives the same as one object: `value`, `source` and
`shadows` per setting. An endpoint's credentials, query and fragment are
shown as `***`.

## Which source wins

From lowest to highest:

1. the built-in default;
2. the file (`--config` or `SKEG_CONFIG`);
3. `skeg.auto.json` in the data directory, if present;
4. the environment;
5. the command line.

Each setting has two environment names: the schema form,
`SKEG_<SECTION>__<KEY>` in capitals (`SKEG_SEARCH__DEADLINE_MS` for
`search.deadline_ms`), and, for most, the name 0.8 already read
(`SKEG_VSEARCH_DEADLINE_MS`). Set to different values, the two refuse the
start; so does a flag given twice. The data directory is resolved first,
because the auto file is read from it.

`skeg.auto.json` may hold only `server.protocol`, `server.mode`,
`server.workers`, `storage.tier_mmap`, `storage.graph_mmap`, `search.speed`
and `observability.metrics_port`, never a setting of who listens, where the
store is or who is admin. It must be the server user's own file with mode
0600. This release reads it but has no command that writes it; with no such
file, the layer is empty.

## Changes take a restart

The server resolves every setting once, when it starts, and does not watch
the file or the environment. A change to any of them, in the file or
elsewhere, takes effect at the next start. Run `skeg config check` on the
changed file first: a file the running server would refuse is found before
the restart, not by it.

## Settings the file accepts

These are the settings 0.8 applies. The configuration schema designs more
(`filters.*`, `search.probe` and others); `skeg-config-check` accepts them,
but this server refuses a file that sets them, naming the key.

## Index defaults and templates

`index_defaults` sets what a `SKEG.VINDEX.CREATE` starts from: `space`,
`code`, `graph` (`degree`, `l_build`, `space`), `search` (`l`), `rerank`
(`mult`, `floor`, `stop`) and `cache` (`size`). Each entry of `templates`
starts from `index_defaults` and changes what it names; a create picks one
with `TEMPLATE <name>`. Keywords of the create replace both. An index keeps
what it was created with: changing the file later does not change indexes
that already exist.

`space` is `cosine`, `dot` or `l2`. `graph.space` is the space the graph is
built in; without it the graph follows the index's metric. It goes with the
`space` it was written for: a template that sets `space`, or a create that
names `METRIC`, does not inherit it.

```yaml
version: 1
index_defaults:
  code: { type: tq4 }
templates:
  small:
    code: { type: int8 }
    search: { l: 64 }
```

`rerank` sets how many full vectors a search reads from disk to order its final
candidates: on each shard, `mult` times the results asked for and never fewer
than `floor`. The defaults, 8 and 64, read 80 rows for 10 results. More rows
raise recall where the codes are imprecise, and cost reads.

`rerank.stop: true` ends those reads early, once the rows already read show
that no later one can enter the result. It is off by default. It helps where
the codes are precise and rows come from disk; where they are not, a search
still reads almost every row and pays a little for the check. It acts on
cosine indexes with `tq2` or `tq4` codes, and changes nothing on the others.

Where to start depends on the embedding model, so measure on your own data:

- Try `stop: true` first on vectors of 768 dimensions or more. On six such
  models, 100,000 rows each, it gave 6 to 28% more searches per second at
  `l` 100 with the same recall.
- On short vectors, or where recall is low even with a large `l`, it saves
  little. Raise `mult` to 16 there, and see whether recall moves.
- With `mult: 16`, set `stop: true` too: the extra rows are then read only by
  the searches that need them.

```yaml
templates:
  fewer_reads:
    rerank: { stop: true }
  more_recall:
    rerank: { mult: 16, stop: true }
```

`SKEG.VINDEX.ALTER <name> TEMPLATE <template>` applies a template to an index
that already exists. It takes every setting of the template, not `rerank`
alone.

`memory.query_cache` is one budget for the whole server, 64 MiB by
default. It holds vectors read for the final candidates, first come, first
served: once it is full, rows read later are not kept, and an index opened
after that may get no cache. Results do not change. With many indexes on
slow disks, raise it if `skeg_query_cache_skipped_rows` or
`skeg_query_cache_skipped_tables` keeps growing; the extra cache is extra RAM.
`0` turns it off and gives the RAM back; searches then read those vectors
from the file each time and use more CPU:

```yaml
version: 1
memory:
  query_cache: 256   # MiB; 0 for no cache
```

`cache.size`, in `index_defaults` or a template, is the most one index may
use of that budget, in MiB over all its shards. `0` gives the index no cache.
Without it, an index uses what the others leave. It sets nothing aside: if the
other indexes have filled the budget, this one still gets less.

```yaml
version: 1
memory:
  query_cache: 256
templates:
  main:
    cache: { size: 192 }
  archive:
    cache: { size: 0 }
```

In the file, `memory.limit`, `memory.reserve`, `memory.ingress_budget` and
`memory.query_cache` are whole numbers of MiB. The same names ending in
`_bytes` take bytes; give one or the other. Flags and environment variables
take bytes.

| key | flag | 0.8 environment name | described in, or what it sets, range, default |
|---|---|---|---|
| `server.protocol` | `--protocol` | `SKEG_PROTOCOL` | `skeg --help` |
| `server.addr` | `--addr` | `SKEG_ADDR` (`SKEG_RESP3_ADDR` under resp3) | `skeg --help` |
| `server.data_dir` | `--data-dir` | `SKEG_DATA_DIR` | `skeg --help` |
| `server.mode` | `--mode` | `SKEG_MODE` | `skeg --help` |
| `server.shards.count` | - | `SKEG_SHARDS` (or `SKEG_SERVER__SHARDS__COUNT`) | `auto` (the performance-core count) or 1 to 32; see [Shards](#shards) |
| `server.workers` | `--workers` | `SKEG_WORKERS` | `skeg --help` |
| `server.max_connections` | `--max-connections` | `SKEG_MAX_CONNECTIONS` | [observability](observability.md) |
| `server.max_fds` | - | `SKEG_MAX_FDS` | [reference](reference.md#settings-read-at-start) |
| `server.shutdown_timeout_ms` | - | `SKEG_SHUTDOWN_TIMEOUT_MS` | [reference](reference.md#settings-read-at-start) |
| `auth.tenant_auth` | `--tenant-auth` | `SKEG_TENANT_AUTH` | [multi-tenancy](multi-tenancy.md) |
| `auth.tenant_strict` | `--tenant-strict` | `SKEG_TENANT_STRICT` | [reference](reference.md#with-an-auth-store) |
| `auth.admin_tenant` | `--admin-tenant` | `SKEG_ADMIN_TENANT` | [multi-tenancy](multi-tenancy.md) |
| `auth.admin_channel` | `--admin-channel` | `SKEG_ADMIN_CHANNEL` | `skeg --help` |
| `auth.pre_auth_deadline_ms` | `--pre-auth-deadline-ms` | schema form only | [reference](reference.md#server-deadlines): login deadline, 100 to 600000, 10000 |
| `auth.password_waiters` | `--password-waiters` | schema form only | logins waiting for a password check, 1 to 4096, 64 |
| `auth.password_waiters_per_source` | `--password-waiters-per-source` | schema form only | the same, per client address, 1 to 4096; default the smaller of 4 and `password_waiters` |
| `auth.password_wait_ms` | `--password-wait-ms` | schema form only | how long a login waits for its check, 0 to 600000; default the smaller of 2000 and the login deadline |
| `listener.pre_auth_connections` | `--pre-auth-connections` | schema form only | connections not yet signed in; default half of `max_connections` |
| `listener.pre_auth_connections_per_source` | `--pre-auth-connections-per-source` | schema form only | the same, per client address; default the smaller of 16 and `pre_auth_connections` |
| `storage.tier_mmap` | `--tier-mmap` | `SKEG_TIER_MMAP` | `skeg --help` |
| `storage.graph_mmap` | `--graph-mmap` | `SKEG_GRAPH_MMAP` | `skeg --help` |
| `memory.profile` | `--memory-profile` | `SKEG_MEMORY_PROFILE` | `skeg --help` |
| `memory.query_cache_bytes` | `--query-cache-bytes` | `SKEG_QUERY_CACHE_BYTES` (`SKEG_RERANK_CACHE_MB`, in MiB) | `skeg --help` |
| `memory.limit_bytes` | - | `SKEG_MEMORY_LIMIT_BYTES` | [operations](operations.md) |
| `memory.reserve_bytes` | - | `SKEG_MEMORY_RESERVE_BYTES` | [operations](operations.md) |
| `memory.ingress_fraction` | - | `SKEG_INGRESS_FRACTION` | [observability](observability.md) |
| `memory.ingress_budget_bytes` | - | `SKEG_INGRESS_BUDGET_BYTES` | [observability](observability.md) |
| `memory.ingress_stall_ms` | - | `SKEG_INGRESS_STALL_MS` | [observability](observability.md) |
| `search.speed` | `--speed` | `SKEG_SPEED` | `skeg --help` |
| `search.payload_read_slots` | `--payload-read-slots` | schema form only | payload reads in flight in the process, 1 to 1024, 8 |
| `search.deadline_ms` | - | `SKEG_VSEARCH_DEADLINE_MS` | [reference](reference.md#settings-read-at-start) |
| `search.speed_window` | - | `SKEG_SPEED_WINDOW` | [reference](reference.md#settings-read-at-start) |
| `maintenance.idle_interval_ms` | - | `SKEG_IDLE_MAINT_MS` | [reference](reference.md#settings-read-at-start) |
| `maintenance.fold_concurrency` | - | `SKEG_FOLD_CONCURRENCY` | [reference](reference.md#settings-read-at-start) |
| `maintenance.consolidate_threads` | - | `SKEG_CONSOLIDATE_THREADS` | [reference](reference.md#settings-read-at-start) |
| `maintenance.max_threads` | - | schema form only | [reference](reference.md#settings-read-at-start) |
| `maintenance.vacuum_garbage` | - | `SKEG_VACUUM_GARBAGE` | [reference](reference.md#settings-read-at-start) |
| `observability.metrics_port` | `--metrics-port` | `SKEG_METRICS_PORT` | [observability](observability.md) |
| `observability.trace_otlp_endpoint` | - | `SKEG_TRACE_OTLP_ENDPOINT` | [reference](reference.md#settings-read-at-start) |
| `observability.trace_sample_rate` | - | `SKEG_TRACE_SAMPLE_RATE` | [reference](reference.md#settings-read-at-start) |
| `observability.trace_resource_attrs` | - | `SKEG_TRACE_RESOURCE_ATTRS` | [reference](reference.md#settings-read-at-start) |

Not in the file: `--tier` (`SKEG_TIER`) and
`--allow-unauthenticated-network` are flags or environment variables only.
Other `SKEG_*` variables are [unstable switches](unstable-switches.md), not
configuration.
