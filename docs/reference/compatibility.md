# Protocol compatibility

RESP2/RESP3 is transport compatibility, not all Redis functionality. The
current command parser supports `HELLO`, `PING`, `ECHO`, `GET`, `SET`,
`APPEND`, `DEL`, `EXISTS`, `MGET`, `MSET`, `INCR`, `DECR`, `INCRBY`,
`DECRBY`, `SELECT` and the documented `SKEG.*` surface. Argument support is
command-specific; consult the [vector API reference](vector-api.md#command-reference).
Transactions (`MULTI`/`EXEC`), scripting (`EVAL`), Redis Cluster commands,
pub/sub and RediSearch `FT.*` are not supported by this parser.

- MSET is atomic only within one storage shard. A cross-shard request is
  rejected before writes with `CROSSSLOT`. Redis hash tags do not alter
  routing. A client must not silently split a batch while promising atomicity.
- SKEG.VMSET returns per-item outcomes; inspect every item rather than treating
  receipt of an array as success of the whole batch.
  See [batch ingestion](../guides/bulk-ingestion.md) for a complete example.
- Strict tenant authentication is `HELLO 2|3 AUTH user pass`, enabled explicitly
  with `--tenant-auth` and `--tenant-strict`. No tenant flags means anonymous,
  single-tenant operation, not authenticated tenancy.
- Overload can return BACKPRESSURE. Retry only where the operation contract
  allows it, with a deadline; invalid requests are not retryable overload.
- The native binary has a different command surface and no equivalent
  multi-tenant listener. A shared command name is not a parity guarantee.

For timeout, partial-failure and retry handling, read
[write outcomes](../guides/write-outcomes.md). A generic server error or a lost
reply does not establish that an entire application workflow was rolled back.
