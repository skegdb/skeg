# Server configuration

Use a YAML or TOML file to keep a server's startup settings together. The
examples below create a local writable store on port 6380. Use Skeg 0.8, an
unused port and a directory you can write to. For a network service, see
[deployment](../operations/deployment.md) and
[authentication and tenants](../guides/multi-tenancy.md).

## Write a configuration file

Copy the example below or download [skeg.yaml](../examples/configuration/skeg.yaml).
Set `data_dir` to a new directory if you already have a store at `./data`.

```yaml
version: 1
server:
  addr: "127.0.0.1:6380"
  data_dir: "./data"
  shards:
    count: 1
```

For TOML, copy the equivalent example or download
[skeg.toml](../examples/configuration/skeg.toml).

```toml
version = 1

[server]
addr = "127.0.0.1:6380"
data_dir = "./data"

[server.shards]
count = 1
```

Use `version: 1` in YAML or `version = 1` in TOML. Use nested mappings or
tables for settings. Relative data paths are resolved from the server's
working directory. Run the check and the server from the same directory,
or use an absolute data path.

## Check the settings before starting

Run the check with the same working directory, environment and overrides
you plan to use for the server. Use `skeg.toml` instead if you chose TOML.

```sh
skeg config check --config skeg.yaml
skeg config show --config skeg.yaml --sources server.addr server.data_dir server.shards.count
```

The check prints `valid` and exits with status 0 on success. It exits with
status 2 and reports the error if the configuration is refused. Use
`--format json` with either command for machine-readable output. The check
resolves the settings and checks host memory requirements without opening
the store or binding a socket. The server checks the port and the store
layout at startup.

The second command shows each selected value and its source. With the sample
file and no overrides, all three values come from the file. Omit the setting
names to inspect the full configuration. `--sources` includes the overridden
values. Sensitive parts of the tracing endpoint are redacted.

## Start the server

Start Skeg from the same working directory you used for the check.

```sh
skeg --config skeg.yaml
```

The startup output shows the listening address and the number of shards it
opened. If you have `redis-cli`, check the listener from another terminal:

```sh
redis-cli -h 127.0.0.1 -p 6380 PING
```

Expect `PONG`. Press Ctrl+C in the server terminal to stop this foreground
example. Check your changes and restart the server to apply them.

## Set a memory profile and fold limit

To map disk index graphs and run at most one fold at a time, add these
sections to the example file. See [memory profiles](#memory-profiles-and-ingress)
and [maintenance settings](#search-and-maintenance) for the trade-offs.

```yaml
memory:
  profile: balanced
maintenance:
  fold_concurrency: 1
```

For TOML, use the equivalent sections.

```toml
[memory]
profile = "balanced"

[maintenance]
fold_concurrency = 1
```

Check both values before restarting. Use `skeg.toml` in the command if
you chose TOML.

```sh
skeg config check --config skeg.yaml
skeg config show --config skeg.yaml --sources memory.profile maintenance.fold_concurrency
```

Expect `balanced` and `1`, both from the file, unless a higher-priority
source sets a different value.

## Which source wins

From lowest to highest priority:

1. Built-in defaults.
2. The optional YAML or TOML file selected by `--config` or `SKEG_CONFIG`.
3. `skeg.auto.json` in the resolved data directory, if present.
4. Environment variables.
5. Command-line flags.

Use `--no-config` to ignore `SKEG_CONFIG`. Most settings have a short
environment alias alongside the schema name. For example,
`SKEG_SEARCH__DEADLINE_MS` and `SKEG_VSEARCH_DEADLINE_MS` set the same key.
If both supply different values, startup fails. Use `config show --sources`
when a file edit appears to have no effect.

The auto file must be owned by the server user and have mode `0600`. It
can set `server.protocol`, `server.mode`, `server.workers`,
`storage.tier_mmap`, `storage.graph_mmap`, `search.speed` and
`observability.metrics_port`. Skeg 0.8 reads the file when present.
For ordinary configuration, edit the YAML or TOML file.

## Shards

For a new store, set `server.shards.count` to `auto` (the performance-core
count) or to an integer from 1 through 32. The environment aliases are
`SKEG_SERVER__SHARDS__COUNT` and `SKEG_SHARDS`.

A writable open must match the shard count recorded in the store. If
`auto` resolves differently on a new host, set the count shown in the
`declares N shards` error and retry. To redistribute data, build a new
store. In read-only mode (`--mode serve`), Skeg uses the count recorded by
the store and reports a mismatch if the requested count differs.

## Metrics, memory and shutdown

Use `memory.limit` to cap the headroom used by the admission governor.
Use `memory.reserve` to set the margin it retains. Both are whole MiB.
The limit controls admission and the operating system enforces any process or
container memory limit. See [memory and maintenance](../operations/operations.md#memory-and-maintenance).

When enabled, `observability.metrics_port` serves `/metrics` on loopback
through a separate listener. `server.shutdown_timeout_ms` controls how long
connections can drain. The default is 30,000 ms. See [observability](../operations/observability.md)
and [operating Skeg](../operations/operations.md) for deployment details.

In the file, `memory.limit`, `memory.reserve`, `memory.ingress_budget` and
`memory.query_cache` are whole numbers of MiB. The same names ending in
`_bytes` take bytes; give one or the other. Flags and environment variables
take bytes.

## Memory profiles and ingress

`memory.profile` selects the backing for disk indexes and the default
query-cache budget:

| Profile | Graph | TurboQuant codes | Shared query cache |
|---|---|---|---|
| `latency` (default) | Heap | Heap | 64 MiB |
| `balanced` | Mapped | Heap | 16 MiB |
| `capacity` | Mapped | Mapped | 4 MiB |

Explicit `storage.graph_mmap`, `storage.tier_mmap` and
`memory.query_cache` settings apply on top of the profile. The query
cache budget is shared by all indexes and segments in the process. Zero
disables the cache. Use `SKEG.VINDEX.INFO` to inspect the actual backing of
an index.

- `memory.ingress_fraction` sets the network's share of usable headroom as a
  percentage from 1 to 100. The default is 25 when headroom is known.
- `memory.ingress_budget` sets an explicit ingress cap in MiB. Choose either the fraction or the fixed budget. Startup fails
  if the fixed budget exceeds the available headroom after the reserve.
- `memory.ingress_stall_ms` sets how long a connection waits for room before
  Skeg refuses its frame. The default is 500 ms. Zero refuses immediately.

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

## Search and maintenance

| Setting | Default | What it controls |
|---|---|---|
| `search.deadline_ms` | 30,000 ms | Deadline for collecting shard replies to a vector search. Use a positive value in milliseconds. |
| `search.speed_window` | 5 | Expansions without a change in the top results before early termination when `search.speed` is enabled. |
| `search.payload_read_slots` | 8 | Concurrent payload reads across the process. Accepts 1 through 1024. |
| `maintenance.idle_interval_ms` | 10,000 ms | How often each shard checks for maintenance work while idle. |
| `maintenance.fold_concurrency` | 2 | Concurrent folds across the process. A `CONSOLIDATE` can request work on multiple shards. Folds wait for a free slot. |
| `maintenance.consolidate_threads` | `auto` | Thread limit per rebuild while serving. `auto` uses a quarter of the cores, with a minimum of one. A consolidate may take more while writes are quiet, up to the cores searches leave free. A count caps every rebuild. Zero removes the cap. |
| `maintenance.max_threads` | `auto` | Threads all rebuilds take together, flushes and `ALTER` included. `auto` is no limit. Each consolidate takes at most the maximum divided by `maintenance.fold_concurrency`. A rebuild that finds no thread free runs on one instead of waiting. Searches are not counted. |
| `maintenance.vacuum_garbage` | 0.25 | Fraction of dead rows that triggers rewriting a run on its own. Accepts 0 through 1. At zero the run still needs at least 4096 dead rows. |

The fold limit controls how many rebuilds run together. The thread limit
controls how much CPU each rebuild can use. Raising either can shorten
maintenance at the cost of query latency while it runs.

## File descriptors and tracing

- `server.max_fds` is the file-descriptor limit Skeg tries to raise toward at
  startup. The default is 65,536, subject to operating-system limits.
- `observability.trace_otlp_endpoint` enables OTLP/gRPC export to an HTTP or
  HTTPS collector. An endpoint requires a build with `tracing-otlp`.
  In the configuration file, use an endpoint without credentials, query
  parameters or a fragment.
- `observability.trace_sample_rate` sets the fraction of traces sampled,
  from 0 to 1, default 1. `observability.trace_resource_attrs` adds text
  attributes to the exported traces. In YAML and TOML use a table of strings.
  The short environment alias accepts comma-separated `key=value` pairs.

## Unsupported file keys

The server rejects keys it cannot apply, including
`server.shards.on_core_mismatch`, `filters.scan_max` and `search.probe`.
Use `skeg config show` to list the settings applied by the binary.
`--tier` and `--allow-unauthenticated-network` use flags or environment
variables.

## Supported file keys

The environment column gives the short alias where one exists. The schema name
is formed from the uppercase key with double underscores between its parts.

| File key | Flag | Environment alias | Details |
|---|---|---|---|
| `server.protocol` | `--protocol` | `SKEG_PROTOCOL` | `skeg --help` |
| `server.addr` | `--addr` | `SKEG_ADDR` (`SKEG_RESP3_ADDR` under resp3) | `skeg --help` |
| `server.data_dir` | `--data-dir` | `SKEG_DATA_DIR` | `skeg --help` |
| `server.mode` | `--mode` | `SKEG_MODE` | `skeg --help` |
| `server.shards.count` | - | `SKEG_SHARDS` (or `SKEG_SERVER__SHARDS__COUNT`) | `auto` (the performance-core count) or 1 to 32; see [Shards](#shards) |
| `server.workers` | `--workers` | `SKEG_WORKERS` | `skeg --help` |
| `server.max_connections` | `--max-connections` | `SKEG_MAX_CONNECTIONS` | [Observability](../operations/observability.md) |
| `server.max_fds` | - | `SKEG_MAX_FDS` | [File descriptors](#file-descriptors-and-tracing) |
| `server.shutdown_timeout_ms` | - | `SKEG_SHUTDOWN_TIMEOUT_MS` | [Metrics, memory and shutdown](#metrics-memory-and-shutdown) |
| `auth.tenant_auth` | `--tenant-auth` | `SKEG_TENANT_AUTH` | [Authentication](../guides/multi-tenancy.md) |
| `auth.tenant_strict` | `--tenant-strict` | `SKEG_TENANT_STRICT` | [Authentication](../guides/multi-tenancy.md) |
| `auth.admin_tenant` | `--admin-tenant` | `SKEG_ADMIN_TENANT` | [Authentication](../guides/multi-tenancy.md) |
| `auth.admin_channel` | `--admin-channel` | `SKEG_ADMIN_CHANNEL` | `skeg --help` |
| `auth.pre_auth_deadline_ms` | `--pre-auth-deadline-ms` | schema form only | login deadline, 100 to 600000, 10000 |
| `auth.password_waiters` | `--password-waiters` | schema form only | logins waiting for a password check, 1 to 4096, 64 |
| `auth.password_waiters_per_source` | `--password-waiters-per-source` | schema form only | the same, per client address, 1 to 4096; default the smaller of 4 and `password_waiters` |
| `auth.password_wait_ms` | `--password-wait-ms` | schema form only | how long a login waits for its check, 0 to 600000; default the smaller of 2000 and the login deadline |
| `listener.pre_auth_connections` | `--pre-auth-connections` | schema form only | connections not yet signed in; default half of `max_connections` |
| `listener.pre_auth_connections_per_source` | `--pre-auth-connections-per-source` | schema form only | the same, per client address; default the smaller of 16 and `pre_auth_connections` |
| `storage.tier_mmap` | `--tier-mmap` | `SKEG_TIER_MMAP` | `skeg --help` |
| `storage.graph_mmap` | `--graph-mmap` | `SKEG_GRAPH_MMAP` | `skeg --help` |
| `memory.profile` | `--memory-profile` | `SKEG_MEMORY_PROFILE` | [Memory profiles and ingress](#memory-profiles-and-ingress) |
| `memory.query_cache` (MiB) or `memory.query_cache_bytes` | `--query-cache-bytes` | `SKEG_QUERY_CACHE_BYTES` (`SKEG_RERANK_CACHE_MB`, in MiB) | [Memory profiles and ingress](#memory-profiles-and-ingress) |
| `memory.limit` (MiB) or `memory.limit_bytes` | - | `SKEG_MEMORY_LIMIT_BYTES` | [Memory and shutdown](#metrics-memory-and-shutdown) |
| `memory.reserve` (MiB) or `memory.reserve_bytes` | - | `SKEG_MEMORY_RESERVE_BYTES` | [Memory and shutdown](#metrics-memory-and-shutdown) |
| `memory.ingress_fraction` | - | `SKEG_INGRESS_FRACTION` | [Memory profiles and ingress](#memory-profiles-and-ingress) |
| `memory.ingress_budget` (MiB) or `memory.ingress_budget_bytes` | - | `SKEG_INGRESS_BUDGET_BYTES` | [Memory profiles and ingress](#memory-profiles-and-ingress) |
| `memory.ingress_stall_ms` | - | `SKEG_INGRESS_STALL_MS` | [Memory profiles and ingress](#memory-profiles-and-ingress) |
| `search.speed` | `--speed` | `SKEG_SPEED` | `skeg --help` |
| `search.payload_read_slots` | `--payload-read-slots` | schema form only | [Search and maintenance](#search-and-maintenance) |
| `search.deadline_ms` | - | `SKEG_VSEARCH_DEADLINE_MS` | [Search and maintenance](#search-and-maintenance) |
| `search.speed_window` | - | `SKEG_SPEED_WINDOW` | [Search and maintenance](#search-and-maintenance) |
| `maintenance.idle_interval_ms` | - | `SKEG_IDLE_MAINT_MS` | [Search and maintenance](#search-and-maintenance) |
| `maintenance.fold_concurrency` | - | `SKEG_FOLD_CONCURRENCY` | [Search and maintenance](#search-and-maintenance) |
| `maintenance.consolidate_threads` | - | `SKEG_CONSOLIDATE_THREADS` | [Search and maintenance](#search-and-maintenance) |
| `maintenance.max_threads` | - | schema form only | [Search and maintenance](#search-and-maintenance) |
| `maintenance.vacuum_garbage` | - | `SKEG_VACUUM_GARBAGE` | [Search and maintenance](#search-and-maintenance) |
| `index_defaults`, `templates` | - | file only | [Index defaults and templates](#index-defaults-and-templates) |
| `observability.metrics_port` | `--metrics-port` | `SKEG_METRICS_PORT` | [Observability](../operations/observability.md) |
| `observability.trace_otlp_endpoint` | - | `SKEG_TRACE_OTLP_ENDPOINT` | [Tracing](#file-descriptors-and-tracing) |
| `observability.trace_sample_rate` | - | `SKEG_TRACE_SAMPLE_RATE` | [Tracing](#file-descriptors-and-tracing) |
| `observability.trace_resource_attrs` | - | `SKEG_TRACE_RESOURCE_ATTRS` | [Tracing](#file-descriptors-and-tracing) |
