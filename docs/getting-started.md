# Getting started

New to skeg? The [quickstart](quickstart.md) walks through a server with a
login, a durable index, filtered search and a restart, in Python, Rust or the CLI.

Install skeg first (see the [README](../README.md#install)), then run it.

## Run

```sh
skeg --data-dir ./data --addr 127.0.0.1:6379 &                   # Redis-compatible (default)
skeg --protocol native --data-dir ./data --addr 127.0.0.1:7379 & # native binary wire
```

Every configuration option has an environment variable, `--mode` and `--tier`
included (`SKEG_MODE=rw|serve`, `SKEG_TIER=tq2|int8|pq|...`); `--help` and
`--version` ask a question rather than configure anything, so they have none. A
flag on the command line wins over the variable, and a variable no flag replaces must still be valid or
the server refuses to start. The same settings can come from a file,
`skeg --config skeg.yaml`; [configuration](configuration.md) has a minimal
file, the order in which file, environment and flags win, and the
`skeg config check` and `skeg config show` commands. On start it prints three
lines, whatever `RUST_LOG` says:

```text
skeg 0.8.0 listening on 127.0.0.1:6379 (resp3)
data-dir ./data: 3 indexes, default tier tq2
next: redis-cli -3 -p 6379 SKEG.VINDEX.LIST
```

The index count is what the data directory holds, so "0 indexes" on a store
you expected to be full means the path or the volume is not the one you meant.

`SKEG.VINDEX.CREATE` states two separate properties: `BACKEND` is the search
structure (`disk` or `flat`), `PERSISTENCE` is whether the index survives a
restart (`durable` or `ephemeral`). A flat index is held in RAM and is never
written to the on-disk registry, so it is ephemeral and has to say so:

```sh
SKEG.VINDEX.CREATE cache 768 BACKEND flat PERSISTENCE ephemeral
```

The positional form - `SKEG.VINDEX.CREATE <name> <dim> <kind> <backend>` -
has no place to declare persistence, so it cannot ask for flat: a positional
create naming `flat` or `0` is refused, naming the keyword form, rather than
handing back an index that disappears on the next restart. `BACKEND flat`
without `PERSISTENCE` is refused for the same reason. Of the four pairings,
two exist today: flat + ephemeral and disk + durable. An ephemeral disk index
is not offered - a disk index is its files - and a durable flat index is
designed but not built.

On the native protocol the same split needs v2: v1 carried four fields and
could negotiate no persistence, so a v1 create means disk + durable and
nothing else.

An ephemeral index keeps its payload index in a per-shard `scratch/`
directory while the process runs - a memory optimisation for that run, never
read by another. The next writable open removes the whole root, whether the
previous process exited cleanly or was killed, so the index is gone from
every listing and its bytes go with it. If the filesystem refuses the
removal (permissions, a read-only volume), the store still opens: the index
is gone all the same, and what is left cannot be adopted by a later index of
the same name - the file names the incarnation that wrote it, and a new one
rebuilds from the log instead. `skeg_scratch_not_removed_at_open_total`
counts it. Until the permissions are repaired and the directory reclaimed,
ephemeral indexes on that shard still serve every read and write, but their
payload snapshot keeps failing - `skeg_payload_index_write_failures_total`
climbs once per index per tick - so the memory that folding the file into a
mapped view would release stays held. A serve-mode (read-only) process removes nothing: it does
not own the store it reads.

## Key-value

Use a RESP2/RESP3 client with the supported command subset. Skeg is not a
Redis drop-in; unsupported commands and batch semantics are described in
[Redis compatibility](reference.md#redis-compatibility).

```text
$ redis-cli -3 -p 6379
> SET greeting "hello"
OK
> INCRBY counter 7
(integer) 7
```

## Vectors

Vector ops are namespaced under `SKEG.*` to stay out of the Redis command
surface:

```text
> SKEG.VINDEX.CREATE docs 1024 tq2 disk
OK
> SKEG.VSET docs 1 <1024-float vector as bytes>
OK
> SKEG.VSEARCH docs 10 100 <query vector bytes>
1) "1"
2) (double) 0.987
...
```

Runnable client examples (ingest, multi-tenant, filtered search) live in
[`skeg-bench/examples`](https://github.com/skegdb/skeg-bench/tree/main/examples).

## What this server can do

A client talks to servers of different generations. Instead of a table per
version, it asks once:

```
SKEG.CAPABILITIES
```

answers a RESP3 map (a flat array of pairs on RESP2), and `HELLO 3` carries
the same map under the key `skeg`, so a client that already negotiates
RESP3 has it without another round trip. `HELLO 2` carries nothing extra.
The keys:

| key | value |
|---|---|
| `server`, `version` | `skeg` and the server's version |
| `wire`, `resp_versions` | `resp` and `[2, 3]`: what the server speaks (the connection's own protocol is `proto` in `HELLO`) |
| `kinds` | the tiers `SKEG.VINDEX.CREATE` accepts, in wire order: `f32 int8 binary tq1 tq2 tq4` |
| `kind_constraints` | per kind, the rule a dimension must satisfy: `dim_multiple` (8 for `tq1`, 4 for `tq2`, 2 for `tq4`, 1 otherwise), the same rule `SKEG.VINDEX.CREATE` enforces |
| `create_default_kind` | the kind `SKEG.VINDEX.CREATE` uses when the request names none (`tq2`; `--tier` does not change it) |
| `backends` | `flat` and `disk`: the search structure |
| `persistence` | `ephemeral` and `durable`: whether the index survives a restart. Advertised separately from `backends` because the create takes them separately; not every pairing is accepted, and the create's own refusals name which |
| `features` | names a client checks before using them, the build's surface: `vindex.info`, `vindex.create.keywords`, `vindex.create.persistence`, `vindex.create.l`, `vindex.create.ifnotexists`, `vsearch.withpayload`, `vsearch.filter`, `vsearch.explain`, `vget.withpayload` |
| `limits` | `max_dim` (a wider dense vector is refused), `max_k` (a larger `k` is clamped by `SKEG.VSEARCH`) and `max_l` (`SKEG.VINDEX.CREATE L` past it is refused, `SKEG.VSEARCH l_search` past it is clamped) |
| `access_mode` | `read-write`, or `read-only` for a serve process, which parses every command and refuses every mutation |
| `auth` | `supported` (a tenant backend is configured) and `required` (it is strict: nothing but a `HELLO` carrying `AUTH` runs before a verified login) |
| `memory_profile`, `graph_placement`, `codes_placement` | the memory profile in force and the placement it and `--graph-mmap` / `--tier-mmap` ask of disk indexes (`heap` or `pageable`): a target, not any index's backing, which `SKEG.VINDEX.INFO` reports |

This map is a contract, unlike `EXPLAIN`'s text. `features` is the
build's surface: what this version parses and can execute, the same on
every process of it; `access_mode` and `auth` say what this process does
with it. The evolution rule, for all of 0.8.x: these keys never disappear
or change type, feature names and `limits` entries can only be added, and
a name never changes meaning; a feature to be retired stays accepted for
0.8.x, and an incompatible contract would be a new, explicitly versioned
line. Read it accordingly: ignore what you do not know, treat arrays as
sets, except `kinds`, whose order is the wire's. The values in `limits`
are limits, not promises, and may change between releases. The call is
O(1): no shard is asked, and it follows the normal authentication and
admission rules (on a strict server, `HELLO 2|3 AUTH` first: nothing else
runs before it).

## Command reference

`SKEG.VINDEX.CREATE <name> <dim> [<kind>] <backend>` remains the positional
form for durable Disk/Vamana only. `kind` is optional and defaults to `tq2`;
it selects the storage tier: `f32 | int8 | tq1 | tq2 | tq4 | binary` (see
[`architecture.md`](architecture.md) for their costs). The keyword form is
the complete contract:

```text
SKEG.VINDEX.CREATE <name> <dim> [KIND <kind>] BACKEND flat|disk
                   [PERSISTENCE ephemeral|durable] [L <n>] [IFNOTEXISTS]
```

`BACKEND flat PERSISTENCE ephemeral` creates an in-RAM index which is removed
at the next writable restart. `BACKEND disk` is durable; it may omit
`PERSISTENCE`, which then means `durable`. The two other pairings are refused:
durable Flat is not implemented and ephemeral Disk is not offered. A
positional `flat` (or `0`) and a keyword `flat` without `PERSISTENCE` are
refused rather than silently creating an index a caller did not declare as
temporary. `L` applies only to Disk: it is the graph search-list length used
when `SKEG.VSEARCH` passes `0` (default 100, at most 8192). `IFNOTEXISTS`
makes the create idempotent: an existing index with the same `dim`, `kind`,
`backend`, `persistence` and `L` answers `OK`; one that differs names the
field. `SKEG.VINDEX.INFO <name>` reports both `backend` and `persistence`,
plus `incarnation`: an opaque token for the index itself, the same across
flush, consolidate, restart and evict, and different after a drop and
re-create. Compare it to distinguish "the index I cached against" from "an
index with that name"; `null` means a store written before identities existed.
`created_at` cannot answer that - two creates can share a millisecond. The
vector in `SKEG.VSET` / `SKEG.VSEARCH` is a raw byte buffer on the native
protocol, a bulk string on RESP3.

Filtered search (RESP3): `SKEG.VSET <name> <id> <vector> [PAYLOAD <blob>]`
attaches `key=value` fields; `SKEG.VSEARCH <name> <k> <l_search> <query>
[WITHPAYLOAD] [FILTER <expr>] [EXPLAIN]` returns payloads and/or restricts to
matches. `SKEG.VGET <name> <id> WITHPAYLOAD` reads one row whole: vector,
payload, version and index incarnation from one observation (see
[reading a row](reference.md#reading-a-row)). The grammar covers `=`, `IN (...)`, ranges `>= > <= < BETWEEN a AND b`,
`EXISTS`, and `AND` / `OR` / `NOT` with parentheses. See
[`filtered-search.md`](filtered-search.md). `EXPLAIN` returns `[hits, text]`:
the same hits, plus a human-readable profile of the search (walk, re-rank,
filter, per shard and in total) whose wording is not stable; see
[`observability.md`](observability.md#explain).

Multi-tenant setup (quotas, auth, key scoping) is in
[`multi-tenancy.md`](multi-tenancy.md).

Errors, retries, authentication, timeouts, limits and persistence, as a
client sees them, are in the [client reference](reference.md).
