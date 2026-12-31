# Changelog

All notable changes to the engine are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This file tracks the engine and the multi-tenant server, both in this
repository.

## [Unreleased]

### Changed

- Disk indexes use 13 to 33% less memory under the default `latency` profile: a graph kept on the heap takes room only for the links it has. Results and files are unchanged. ([@lupodevelop](https://github.com/lupodevelop))
- A consolidate, a run merge and a cleanup of deleted rows hold less memory while they run: they share the graph being served instead of copying it, and free the new one, returning its memory to the system, before reading it back. They also no longer copy the graph while the index is locked. ([@lupodevelop](https://github.com/lupodevelop))
- Preparing filtered search after a consolidate, on a shard of 50,000 rows or more, no longer copies every vector into memory: it reads them from their file. The result is the same. ([@lupodevelop](https://github.com/lupodevelop))
- Under a memory limit, a consolidate, a run merge or a cleanup of deleted rows no longer gets `BACKPRESSURE` for memory it would not use: what it reserves before it starts no longer counts copies of the vectors, which it reads from their files. ([@lupodevelop](https://github.com/lupodevelop))
- Under a container memory limit, the memory an index already uses is no longer counted twice, so more writes and maintenance fit in the same limit. A limit set with `memory.limit_bytes` counts as before. ([@lupodevelop](https://github.com/lupodevelop))
- Under a tight memory limit, rows loaded faster than maintenance takes them no longer stay in memory for good with every consolidate refused: they move to disk a part at a time. ([@lupodevelop](https://github.com/lupodevelop))
- In a container, file cache that Linux can drop at once no longer counts as memory in use, so loading close to the limit is faster and fewer searches are refused meanwhile. A large flush that would leave no room for requests goes in parts. ([@lupodevelop](https://github.com/lupodevelop))
- A consolidate or a run merge no longer needs room for all its vectors in the file cache: in a container smaller than the vectors it now finishes, where it read the same pages from disk over and over. It compares rows through 8-bit copies in memory, about 1 byte per dimension for each row while it runs. ([@lupodevelop](https://github.com/lupodevelop))
- Building a graph from nothing is usually faster, with the same recall. With `dot` and `l2` it takes more memory while it runs, about 1 byte per dimension for each row, as `cosine` already did. ([@lupodevelop](https://github.com/lupodevelop))
- In a container, maintenance is no longer refused because of the write log's file cache: it is given back to the system when a job lacks memory, and the job is tried again at once. ([@lupodevelop](https://github.com/lupodevelop))
- Flushes and consolidates ask for much less memory: they no longer reserve a second copy of rows already in RAM, so they start sooner under a tight limit. Rows deleted or rewritten while a job still holds them stay counted until it ends. ([@lupodevelop](https://github.com/lupodevelop))
- Writes close to the memory limit no longer fill it until nothing can be moved to disk: they get `BACKPRESSURE` a little earlier, a flush starts at once, and the same rows are accepted when sent again. ([@lupodevelop](https://github.com/lupodevelop))
- Moving new rows to disk asks for less memory with large vectors: about 23 MB instead of 66 MB for 4096 rows of 1024 dimensions. ([@lupodevelop](https://github.com/lupodevelop))
- Moving new rows to disk no longer builds a copy of the write log in memory, as large as the rows still waiting. ([@lupodevelop](https://github.com/lupodevelop))
- Searches made while rows are loaded under a tight memory limit wait about half as long at worst: the write log is rewritten before the index is locked, not while it is. ([@lupodevelop](https://github.com/lupodevelop))

## [0.8.2] - 2026-12-28

### Upgrade notes

- Back up the store before upgrading. Creating, altering or dropping a disk index writes the index registry in a new format, and 0.8.1 refuses to open a store that has it.

### Crates

| crate | from | to | why |
|---|---|---|---|
| skeg-simd | 0.1.8 | 0.1.9 | additive (L2 kernels, one-pass tq1 scoring); 8-bit queries on x86 |
| skeg-platform | 0.1.7 | 0.1.8 | additive (`MappedFile::from_file`) |
| skeg-config | 0.1.0 | 0.1.1 | `maintenance.max_threads`; memory sizes in MiB; `dot`, `l2`, `rerank.stop` and `cache.size` in index settings |
| skeg-resp3 | 0.3.0 | **0.4.0** | `Command` grew `SkegVindexAlter` and is not `non_exhaustive`; `VINDEX_CREATE_KEYWORDS` is longer |
| skeg-core | 0.3.6 | 0.3.7 | additive (`VLog::live_bytes`) |
| skeg-vector | 0.2.1 | **0.3.0** | metric per index: `IndexContract`, `Space`, `recode_begin` / `recode_finish`; `IvfRouter::build`, `IvfRouter::from_bytes` and `nearest_centroid` take the space |
| skeg-server | 0.8.1 | 0.8.2 | the changes below |

### Added

- `METRIC dot` and `METRIC l2` at `SKEG.VINDEX.CREATE` rank a disk index by inner product or by Euclidean distance; `cosine` stays the default. The graph is built for the same metric, on `KIND tq2` or `tq4`; `GRAPHSPACE cosine` keeps a cosine graph and applies the metric to the final ranking only. `BACKEND flat` indexes take both metrics too, on `KIND f32`, `tq2` or `tq4`. ([#98](https://github.com/skegdb/skeg/pull/98), [#100](https://github.com/skegdb/skeg/pull/100), [#103](https://github.com/skegdb/skeg/pull/103), [#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `SKEG.VINDEX.ALTER` changes the metric, graph space, kind or `L` of a disk index in place, from the vectors it already holds; `TEMPLATE <name>` takes them from a template. ([#102](https://github.com/skegdb/skeg/pull/102), [#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `index_defaults` and `templates` in the config file set what a create starts from, and `TEMPLATE <name>` picks one. An index keeps the settings it was created with. ([#98](https://github.com/skegdb/skeg/pull/98), [@lupodevelop](https://github.com/lupodevelop))
- `rerank.stop: true` in `index_defaults` or a template ends the final disk reads of a search once the rows read show that no later one can enter the result, on cosine indexes with tq2 or tq4. Off by default: it saves reads where the codes are precise, and little elsewhere. ([@lupodevelop](https://github.com/lupodevelop))
- `cache.size` in `index_defaults` or a template limits, in MiB, how much of the server's query cache one disk index uses; `0` gives it none. `SKEG.VINDEX.INFO` shows it as `cache_size`. ([@lupodevelop](https://github.com/lupodevelop))
- `SKEG.VINDEX.INFO` shows a disk index's `rerank` settings: `mult`, `floor` and `stop`. ([@lupodevelop](https://github.com/lupodevelop))
- `SKEG.VMSET <name> NOPAYLOAD <id> <vector> ...` inserts vectors without a payload field for each. The form with a payload per item is unchanged, and its argument error now says that an empty field means none. ([#57](https://github.com/skegdb/skeg/issues/57), [@lupodevelop](https://github.com/lupodevelop))
- `SKEG.VINDEX.INFO` says what `bytes_ram` is made of: `bytes_ram_vectors`, `_graph`, `_codes`, `_ids`, `_writes`, `_router` and `_payload`. The total now includes the codes of `BACKEND flat` indexes and the router of disk indexes. ([#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `memory.limit`, `memory.reserve`, `memory.ingress_budget` and `memory.query_cache` in the config file take MiB; the `_bytes` keys still work. ([@lupodevelop](https://github.com/lupodevelop))
- `maintenance.max_threads` in the config file limits the threads that consolidates, merges, flushes and `ALTER` take together, for a machine shared with other work. The default is no limit. ([#111](https://github.com/skegdb/skeg/pull/111), [@lupodevelop](https://github.com/lupodevelop))
- `skeg healthcheck` exits 0 when the server accepts connections. ([@lupodevelop](https://github.com/lupodevelop))

### Changed

- tq1 bit-plane scoring, the default tq1 walk, is faster on NEON, AVX2 and AVX-512, and so are Hamming distances on short codes. ([#89](https://github.com/skegdb/skeg/pull/89), [@lupodevelop](https://github.com/lupodevelop))
- On x86 with AVX2, and with AVX-512 VNNI in builds with the `avx512` feature, tq2 and tq4 indexes and the tq1 asymmetric mode score with an 8-bit query, as ARM already did: lower query latency, recall within 0.003 on the sets measured. `SKEG_TQ_QI8=0` restores the previous kernels. ([#89](https://github.com/skegdb/skeg/pull/89), [@lupodevelop](https://github.com/lupodevelop))
- Rebuilding a disk index (consolidate, runs merge, delete patch, flush) no longer copies its vectors into memory: it reads them from the file it writes and from the rows already held, and reads only the new part of the write log at the end. On a set of 1.2 million rows peak memory fell by 16%, and a consolidate took about 5% longer. ([#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `BACKEND flat` indexes with `KIND tq4` hold their codes once instead of twice, and codes count towards the memory limit from the first write. ([#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- The Docker image is smaller and contains only skeg and the system libraries it needs. It has no shell: a custom health check that calls `bash` must call `skeg healthcheck`. ([@lupodevelop](https://github.com/lupodevelop))
- Building from source needs Rust 1.101 (was 1.100); the published binaries and images are unaffected. ([@lupodevelop](https://github.com/lupodevelop))
- Release binaries no longer contain paths of the machine that built them. ([@lupodevelop](https://github.com/lupodevelop))

### Removed

- `skeg-multi-tenant` leaves the repository: it was a leftover from the old `skeg-tenant` repository, nothing in skeg uses it, and the multi-tenant server lives in `skeg-server`. Version 0.1.0 stays on crates.io. ([#88](https://github.com/skegdb/skeg/pull/88), [@lupodevelop](https://github.com/lupodevelop))

### Fixed

- A disk index keeps its query cache when a consolidate or a runs merge finds the cache full. It could be left without one until the next rebuild or a restart, and read those vectors from the file each time. ([@lupodevelop](https://github.com/lupodevelop))
- On macOS the server gives memory back after a consolidate or a dropped index instead of keeping it. ([@lupodevelop](https://github.com/lupodevelop))
- The `skeg_vlog_*`, `skeg_vindex_*` and `skeg_query_cache_*` gauges on `/metrics` stay current without `SKEG.STATS`, and add up all shards instead of showing the last one. `skeg_vlog_live_bytes` now reports live bytes on disk; it reported the value cache. ([@lupodevelop](https://github.com/lupodevelop))
- `BACKEND flat` indexes with `KIND int8`, `tq1`, `tq2` or `tq4` find the closest rows by cosine when vector lengths differ. They favoured long vectors and could miss most of the best rows. ([#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `BACKEND flat` indexes with `KIND tq4` no longer let the last rows inserted, up to 31 of them, displace closer ones from the candidates. ([#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `SKEG.VINDEX.INFO`, `CREATE ... IFNOTEXISTS`, `VSEARCH` and consolidate sent while another client creates or drops the same index wait for that to finish and answer from the result, instead of failing with `INDEX_FAULT`. ([#48](https://github.com/skegdb/skeg/issues/48), [@lupodevelop](https://github.com/lupodevelop))
- An index opened as a library, with automatic flush on, keeps every row after a second flush, a delete patch or an idle compaction of its log. A reopen could lose the rows of an earlier automatic flush. The server was not affected. ([#109](https://github.com/skegdb/skeg/pull/109), [@lupodevelop](https://github.com/lupodevelop))
- `maintenance.consolidate_threads` also limits the build of the search router of a large index, which took every core. ([#111](https://github.com/skegdb/skeg/pull/111), [@lupodevelop](https://github.com/lupodevelop))
- The HAProxy example no longer closes a connection after 60 seconds without traffic, which cut off a client waiting for a long consolidate. ([#111](https://github.com/skegdb/skeg/pull/111), [@lupodevelop](https://github.com/lupodevelop))
- Results with equal scores come back in id order when an index spans several shards. ([#103](https://github.com/skegdb/skeg/pull/103), [@lupodevelop](https://github.com/lupodevelop))

## [0.8.1] - 2026-12-10

### Crates

| crate | from | to | why |
|---|---|---|---|
| skeg-simd | 0.1.7 | 0.1.8 | needs Rust 1.100 |
| skeg-platform | 0.1.6 | 0.1.7 | macOS: a new file's length is set without reserving its blocks |
| skeg-telemetry | 0.3.0 | **0.4.0** | `Counter` grew `VlogUnsyncedBatches` and is not `non_exhaustive` |
| skeg-core | 0.3.5 | 0.3.6 | additive (`snapshot_lag`); unsynced batches skip the committer's timer; snapshot when quiet |
| skeg-vector | 0.2.0 | 0.2.1 | additive (fold thread sizing, `build_with_thread_cap`, `fold_load::within`, `configured_thread_cap`); lower peak memory on open and fold |
| skeg-server | 0.8.0 | 0.8.1 | the changes below |

### Changed

- `SKEG.VINDEX.CONSOLIDATE` builds on the cores that searches leave free instead of a fixed quarter of them, so a consolidate after a bulk load finishes sooner; maintenance folds follow the same rule. A count set in `maintenance.consolidate_threads` still caps both. ([#56](https://github.com/skegdb/skeg/pull/56), [@lupodevelop](https://github.com/lupodevelop))
- Writes that ask for no sync, such as the payloads of `SKEG.VMSET`, no longer wait for the group-commit timer; ingest with payloads from one client is back to the 0.7.2 rate. ([#60](https://github.com/skegdb/skeg/pull/60), [@lupodevelop](https://github.com/lupodevelop))
- Opening a segment, at start and after every flush or fold, no longer holds a second copy of the graph on the heap, which lowers peak memory in every memory profile. ([#63](https://github.com/skegdb/skeg/pull/63), [#65](https://github.com/skegdb/skeg/pull/65), [@lupodevelop](https://github.com/lupodevelop))
- Ingest from several clients at once is faster: writes to different ids no longer wait on each other, and small writes that ask for no sync skip a thread hand-off. ([#69](https://github.com/skegdb/skeg/pull/69), [@lupodevelop](https://github.com/lupodevelop))
- A fold frees its copy of the new rows before it builds the graph, which lowers peak memory during and after a large load. ([#79](https://github.com/skegdb/skeg/pull/79), [@lupodevelop](https://github.com/lupodevelop))
- Building from source needs Rust 1.100 (was 1.88); the published binaries and images are unaffected. ([#87](https://github.com/skegdb/skeg/pull/87), [@lupodevelop](https://github.com/lupodevelop))

### Fixed

- macOS: a new log segment no longer reserves its full size on disk, so conversion and verification no longer read hundreds of megabytes of unused space per segment. A full disk now surfaces at the write that needs the space, as `StorageFull`; stores stay compatible both ways with 0.8.0. ([#50](https://github.com/skegdb/skeg/pull/50), [@lupodevelop](https://github.com/lupodevelop))
- macOS: the server no longer prints a jemalloc `background_thread` warning at every start. ([#53](https://github.com/skegdb/skeg/pull/53), [@GiuseppeSaluto](https://github.com/GiuseppeSaluto))
- A clean shutdown now saves the log snapshot and the payload indexes, so a restart soon after a bulk load no longer replays the load and rebuilds the payload indexes from the log. ([#68](https://github.com/skegdb/skeg/pull/68), [@lupodevelop](https://github.com/lupodevelop))
- A crash soon after a bulk load no longer makes the next start replay the load: a store that stops receiving writes saves its snapshot within seconds. ([#72](https://github.com/skegdb/skeg/pull/72), [@lupodevelop](https://github.com/lupodevelop))
- Stopping the server right after a consolidate no longer waits for a flush whose rows the consolidate already took, and that flush is no longer logged as an error. ([#74](https://github.com/skegdb/skeg/pull/74), [@lupodevelop](https://github.com/lupodevelop))
- A consolidate, flush, run merge or delete patch keeps to its thread cap for the whole job, and runs no longer carry an empty write-ahead log. ([#75](https://github.com/skegdb/skeg/pull/75), [@lupodevelop](https://github.com/lupodevelop))
- `skeg convert`: the answer channel of each request to a shard stays within the conversion's memory budget until both ends are gone. ([#80](https://github.com/skegdb/skeg/pull/80), [@lupodevelop](https://github.com/lupodevelop))
- Release pages show the current logo. ([#81](https://github.com/skegdb/skeg/pull/81), [@lupodevelop](https://github.com/lupodevelop))

## [0.8.0] - Medb

### Upgrade notes

- Back up the store before upgrading; stores written in the new format cannot be downgraded to 0.7.
- Convert supported 0.7 stores offline with `skeg convert --from <source> --to <new directory>`; the source is unchanged and the destination is published only after data verification.
- Declare authentication and quotas for a converted store with `skeg convert --declare-auth <none|FILE> --declare-quotas <none|FILE> --to <destination>`.
- Legacy vector indexes reject writes and maintenance with `NEEDS_CONVERSION`; point reads remain available, but searches reject copies whose shared identity cannot be established. Unsupported legacy layouts must be reloaded from their source.
- Replace the `skeg-resp3` executable with `skeg`; RESP3 is now the default, and native-protocol deployments must pass `--protocol native`.
- Disk formats change to vector WAL v3, per-row version columns, index registry SVI3 and payload index v2.
- Attribute columns now belong to their base segment; call `set_attr` again after upgrading an index with an old index-level column.
- Preserve semantic router sidecars when restoring a store; recreating shard directories alone does not restore routing.

### Added

- YAML and TOML configuration through `--config` or `SKEG_CONFIG`, with `skeg config check` and `skeg config show` for validation and effective values.
- Configuration precedence is defaults, file, automatic settings, environment and CLI; server settings are resolved at startup and require a restart to change.
- `SKEG.CAPABILITIES` and `HELLO 3` advertise supported features, backends, persistence modes and request limits.
- RESP3 `SKEG.VGET` reads the stored vector; `WITHPAYLOAD` returns vector, payload, version and index incarnation from a consistent observation.
- `SKEG.VINDEX.CREATE` accepts named backend and persistence options, search width `L` and `IFNOTEXISTS`; `SKEG.VINDEX.INFO` reports effective settings and incarnation.
- `SKEG.VSEARCH ... EXPLAIN` returns a profile of the executed search; its text is not a stable machine-readable format.
- Semantic resharding and overlap preserve payloads, resolve duplicate rows by version and resume interrupted moves.
- `SKEG.CHECK` reports index integrity problems across shards; missing or unreadable indexes are not reported as healthy.
- Memory profiles `latency`, `balanced` and `capacity` select graph/code placement and process-wide query-cache budgets of 64, 16 and 4 MiB; explicit cache and mmap settings override the profile.
- Network buffers, queued requests and replies participate in memory admission; `GET` and `MGET` reserve space before fetching values.
- Bounded runs merge for Rust embedders through `runs_merge_plan` and `merge_runs_begin_planned`, with a declared memory requirement before the job begins.
- Graceful SIGTERM and Ctrl-C handling drains connections, synchronizes vector WALs and flushes logs; failed shutdown steps produce a nonzero exit.
- Persistent payload indexes and quantized tier caches reduce work at reopen while rejecting stale or corrupt cache data.
- Metrics expose ingress admission, memory budgets, reclaim work, recovery reads and flush failures.

### Changed

- The `skeg` executable serves both single-tenant and authenticated multi-tenant RESP3 deployments; `skeg-server-tenant` becomes a compatibility library without a binary.
- RESP3 errors carry typed causes as `WORD [CODE] reason`; clients should match the code rather than the explanation text. Some argument and authentication errors remain uncoded.
- `BACKPRESSURE` and `RATELIMITED` permit bounded retries of refused work; administrative `NOTDURABLE` means applied but not durable. Other errors do not authorize automatic retries or prove that nothing was applied.
- `SKEG.VMSET` returns one result per item in request order; a single error for the whole command means no item was applied.
- Multi-key `MSET` spanning shards is rejected with `CROSSSLOT` before writing; group keys by shard or send single-key writes.
- Supported backend/persistence pairs are `flat/ephemeral` and `disk/durable`; positional flat creation is rejected. Native persistence options require protocol v2; v1 creation is disk/durable only.
- RESP3 bulk values are limited to 64 MiB; `MGET` and `VMSET` accept at most 4096 items, and a `VMSET` accepts at most 64 MiB of vector arguments. Payloads are limited to 1 MiB and vectors to 65,536 components; admission can refuse smaller requests.
- Store-wide `STATS`, `SHARDS` and `RECLAIM` require the authenticated admin tenant, or explicit `--admin-channel loopback` on an unauthenticated server; the metrics endpoint is separate.
- Non-loopback listening without enforced authentication requires `--allow-unauthenticated-network`; strict tenant mode rejects data commands until authentication succeeds.
- Invalid configuration values, conflicting environment aliases and unavailable requested exporters fail startup instead of silently falling back.
- Search, maintenance, file-descriptor, shutdown and tracing settings now use the configuration system; OTLP credentials, query strings and fragments are redacted from configuration output and logs.
- `maintenance.vacuum_garbage=0` triggers vacuum at 4096 dead rows; it previously fell back to 0.25. A consolidate thread limit of zero remains uncapped.
- Conflicting ingress fraction and byte budgets are rejected; an explicit ingress budget must fit available headroom and is no longer silently reduced.
- Disk indexes retain heap or mmap placement through flush, merge, consolidate, delete patch and reopen.
- Maintenance prioritizes flush, delete patch and run merge before full consolidation; patched folds reuse surviving graph edges, with full rebuild as fallback.
- Int8 build-walk and query-scoring kernels are enabled by default; exact f32 reranking remains in place.
- Bulk KV writes invalidate cached entries rather than filling the cache; recovery sizes the key index from its snapshot.
- Readiness waits for recovered indexes and payload filters; snapshot v2 resumes within the active log segment, while older snapshots fall back to scanning.
- `ControlHandle::open_indices` and `total_resident_bytes` return errors for unavailable shards; busy indexes remain included in memory accounting.
- Maintenance finish methods return `FinishResult`, distinguishing `Committed` from `CommittedCleanupFailed`; errors before publication can still leave files for the engine to retire.
- A failed retirement blocks new planned merges until `retry_retirements` succeeds; callers must not repeat a merge that was already published.
- Release builds precede public promotion; partial publication requires manual recovery, and pushing the release branch no longer publishes an edge image.

### Fixed

- Merge and delete patch synchronize the vector WAL before discarding superseded rows; recovery preserves a per-index WAL prefix containing all writes covered by a successful sync, excluding arbitrary corruption before the tail.
- Vector WAL recovery accepts a final append left zero-filled by an interrupted write while continuing to reject invalid data before the recoverable tail.
- Vector and payload publication share a commit point, preventing failed writes from exposing a new vector with unrelated metadata; power loss can still lose an unsynchronized payload.
- Versioned rows prevent stale point reads and resurrection of overwritten or deleted copies during resharding and recovery.
- Recovery snapshots no longer skip writes acknowledged while the snapshot was being taken; replay respects record ordering after compaction.
- Flushed runs survive reopen instead of being discarded and rebuilt in the in-memory delta; idle WAL compaction removes obsolete records and unneeded tombstones.
- Flush and shutdown propagate write and sync failures; a failed file in the shared committer no longer fails unrelated files' writers.
- Index creation no longer overwrites an existing index directory or removes an index when duplicate creation is refused.
- Catalogue operations coordinate shard changes and recover incomplete operations; read-only startup refuses unresolved catalogue changes.
- Failed index drops preserve the router when the index remains intact; drop and tenant erasure also handle evicted indexes and remove the corresponding payloads and routers.
- Searches reject partial indexes and mismatched shard incarnations instead of merging incompatible results; errors distinguish missing indexes from damaged registered copies.
- Read-only serve mode opens every shard and keeps lazy reopens read-only; the layout manifest validates shard count and store identity.
- Eviction refuses flat indexes and busy disk indexes; stats and memory accounting no longer block the shard on a running search.
- Mapped graphs receive the same structural validation as heap-backed graphs; router and IVF centroids are checked for finite, safe norms.
- IVF training scales oversized centroids before assignment so a build does not produce a sidecar that reopening rejects.
- Cosine kernels handle very small and very large finite vectors without invalid scores; scalar accumulation uses f64, which can reorder near-ties.
- Tenant isolation rejects raw index names containing `::` on both protocols and redacts scoped names in errors.
- Tenant vector quotas recover after restart and count routed replicas logically; disk reservations cover payloads, batches and maintenance copies.
- Cache accounting preserves all 128 bits of tenant identity, checks size arithmetic and bounds eviction queues under repeated invalidation.
- `SKEG.RECLAIM` reports reclaimed logical bytes rather than preallocated file sizes, skips segments with no dead records and bounds its tombstone ledger.
- Explicit consolidate builds outside the index write lock; query metrics count client searches rather than individual shard searches.
- Unsupported QoS backends return an explicit unsupported response instead of reporting an unlimited configured policy.
- Linux process accounting compiles with 64-bit time fields; platform-specific conversions no longer fail Linux lint checks.

### Removed

- Experimental `SKEG_TQ1_NAV_F32` and `SKEG_TQ1_QUIVER` switches and the public `VamanaIndex::build_quiver_tq1` and `tq1_sign_metric_vectors` helpers; use the standard tq1 builder or an explicit build metric.

### Crates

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

### Known limits

- Tight conversion budgets can require repeated source-log scans; an individual partition that cannot fit is refused.
- A budget refusal does not promise that a larger dataset will complete under the same cap; supported dimensions, payloads and resident state affect the minimum.
- Bounded merge examples use a single caller; concurrent integration remains the embedder's responsibility.
- `filters.scan_max`, `filters.shortlist` and `search.probe` are not applied configuration keys and are rejected.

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
