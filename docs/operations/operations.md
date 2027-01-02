# Operating Skeg

Watch memory headroom, storage space and maintenance failures while the server
runs. When stopping it, allow time for accepted work to finish and for files to
be synchronised. This page covers those day-to-day tasks; use
[deployment](deployment.md) for network and storage setup.

## Check startup and recovery

Check the startup log for the bound address and shard count. On a local
RESP listener, run these commands from an interactive client.
Sign in first if the server requires authentication.

```text
PING
GET document:42
SKEG.VINDEX.INFO documents
```

`PONG` confirms that the listener responds. Compare the other replies
with a known application key and index, using the tenant and protocol the
application will use. Substitute your own key and index names.

Before the listener opens, Skeg must recover each shard. When a shard has
no usable snapshot, it can scan its value log. With a tight recovery budget,
Skeg can scan the log in multiple passes. After a successful full scan, the
shard logs `log recovered by a full scan: no usable snapshot` with the number
of passes, bytes scanned and elapsed time. Use those fields to diagnose a
slow start. If startup exits instead, read the first shard-open error.

If startup reports that an explicit `memory.ingress_budget` exceeds
available memory, check the configured reserve and actual headroom. Lower
the fixed budget or use `memory.ingress_fraction` to derive it from headroom.
See [memory profiles and ingress](../reference/configuration.md#memory-profiles-and-ingress).

## Memory and maintenance

On Linux the admission governor reads available headroom across the process's
cgroup v2 hierarchy. It retains a margin before admitting request buffers,
vector growth and maintenance working sets. If headroom is known at startup,
the default retained margin is `max(64 MiB, initial effective headroom/10)`;
otherwise it is 64 MiB. Set `memory.reserve`, in MiB, to override
that margin. File cache the kernel can drop at once counts as free. See
[configuration](../reference/configuration.md#metrics-memory-and-shutdown).

`SKEG_MEMORY_LIMIT_BYTES` sets a ceiling on admission headroom. It can tighten a
known cgroup reading, but it is not a total process RSS limit and does not
subtract existing RSS from the configured value. On a platform without a
finite cgroup reading, the governor is unlimited unless an explicit ceiling
is configured. Use OS/container controls for the process envelope and monitor
actual memory consumption separately.

Read `skeg_memory_budget_state` before interpreting
`skeg_memory_headroom_bytes`: the headroom series is absent when the budget
is unlimited or unknown. `skeg_memory_reserved_bytes` reports all
that is reserved, including the memory indexes already use; it is different from the retained margin,
`skeg_memory_reserve_bytes`. See [memory signals](observability.md#read-memory-and-maintenance-signals).

Writes stop short of the limit: once an index holds enough new rows for a
flush, a write that would take the memory a flush of part of them needs is refused
with `BACKPRESSURE`, and the refusal starts that flush without waiting for the
next maintenance round. Send the refused rows again after a short pause; in a
`SKEG.VMSET` reply, look at each item. When there is no memory to read a request
at all, the whole of it is refused with `BACKPRESSURE` and the connection is
closed: connect again and send it again. With a limit too small for even one such
flush, writes go on until the memory ends.

A flush, a consolidate and a runs merge compare rows through 8-bit copies held
in memory while they run, about 1 byte per dimension for each row, and count
them in what they reserve. A consolidate that only adds to an existing graph
reads the vectors from their file instead, while the container has room to keep
them cached: 4 bytes per dimension for each row, and an eighth may be missing.
Without that room it uses the copies too.

Maintenance estimates its working set before starting. Graph-heavy work also
needs a concurrency permit. Distinguish the resulting signals:

| Observation | First action |
|---|---|
| Automatic maintenance is deferred | Check headroom and whether backlog continues to grow; deferral alone is not a failed job. |
| Explicit consolidation returns `BACKPRESSURE` | Defer it with a bounded retry policy rather than repeatedly forcing the same work. |
| Maintenance-failure counters increase | Inspect the associated logs and storage state. |
| Cleanup failures increase after a committed job | Inspect leftover files and free space; the committed job is not automatically rolled back. |

Use `SKEG.HEALTH <index>` and `SKEG.VINDEX.SHARDS <index>` for per-index and
per-shard maintenance state. Check which shard reports a growing backlog
before changing a process-wide setting. See
[inspect one index](observability.md#inspect-one-index) for how to read the replies.

### Memory per index

`SKEG.VINDEX.INFO` says what each index holds.

`bytes_ram` is the heap the index holds, and these fields add up to it:

| field | what it holds |
|---|---|
| `bytes_ram_vectors` | the full vectors, on a flat index only: on disk they stay in the files |
| `bytes_ram_graph` | the graph |
| `bytes_ram_codes` | the compressed codes; on a flat index, once a search has built them |
| `bytes_ram_ids` | ids, versions and the tables that find a row |
| `bytes_ram_writes` | rows written and not yet flushed to disk |
| `bytes_ram_router` | what sends a search to a part of the index |
| `bytes_ram_payload` | the payload index |

`query_cache_bytes` is counted apart, under its own budget. The process uses more
than the sum of its indexes: request buffers, the key-value cache, and pages the
allocator has not returned yet.

### Re-rank row cache: memory versus latency

`memory.query_cache` sets a shared budget for the re-rank row caches
across the process. The default depends on the
[memory profile](../reference/configuration.md#memory-profiles-and-ingress).
Zero disables row caching. The `SKEG_RERANK_CACHE_MB` alias sets the same
shared budget in MiB.

To compare performance with caching disabled, set this in your configuration
file before restarting:

```yaml
memory:
  query_cache: 0
```

Use `skeg config show --config skeg.yaml --sources memory.query_cache`
to confirm the budget and check for overrides.

Compare the same queries and explicit search effort, with warm-up separated
from measurement. Track memory, open segments and latency alongside
`skeg_rerank_cache_hits_total` and `skeg_rerank_cache_misses_total`. The miss
counter does not count uncached reads when this cache is disabled. Cache reuse
is not itself a latency result, and cache tuning does not replace recall
measurement when changing search effort.

## Graceful shutdown

Use the supervisor's normal stop command, `SIGTERM` or Ctrl+C. The server
closes its listener, drains accepted connections, finishes accepted shard work,
joins background maintenance and synchronises persistent vector WALs and shard
VLogs before reporting its final status.

The connection-drain deadline is `SKEG_SHUTDOWN_TIMEOUT_MS` (default 30000).
Expired connection tasks are aborted and the shutdown records a failure;
remaining shard barriers are still attempted. The deadline does not bound disk
I/O or total shutdown time.

For a planned stop:

1. Pause application writes and import jobs.
2. Stop the service and allow it to finish. For a systemd unit named
   `skeg.service`, use `systemctl stop skeg.service`.
3. Check the final exit status and logs before copying files or treating the stop
   as clean.

Exit zero means the shutdown barriers reported success. A timeout, task panic
or synchronisation error produces a nonzero result. A forced `SIGKILL` cannot
run the shutdown sequence. For the different meanings of operation replies,
read [write outcomes](../guides/write-outcomes.md#separate-acknowledgement-durability-and-maintenance).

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

The supplied Compose example sets `stop_grace_period: 2m`. These example
allowances must be checked against your store's observed stop time. Do not set the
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

## Watch disk space

Tenant disk quotas count logical live records and payloads, not all physical
files. Leave room for vector data, graphs, WALs, obsolete records and temporary
maintenance files. Deletion does not immediately shrink the store directory.

Inspect the filesystem holding the data path, for example:

```sh
df -h /var/lib/skeg
du -sh /var/lib/skeg
```

`df` reports filesystem capacity and free space; `du` walks the named directory
and reports its allocated usage. They measure different things. A directory
walk can be expensive on a large store, so do not put it on every request or
high-frequency liveness check. Monitor the volume's free space separately from
logical quota usage.

Keep auth files and any external paths in the operating inventory too. A full
filesystem can prevent writes, maintenance or clean shutdown. Investigate an
`ENOSPC` error before resuming a failed import; replaying requests does not
create space.

## Back up the store

Stop the server successfully before copying its files, and keep the data root,
authentication store and quota sidecar from the same stopped state. Follow
[backup and restore](backup-and-restore.md) for the procedure.
