<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img src="https://raw.githubusercontent.com/skegdb/skeg/v0.8.0/assets/skeg-logo.webp" alt="skeg" width="480">
</p>

<p align="center">
  <strong>The vector database that fits.</strong><br>
  Quantized search with full-precision reranking from disk.<br>
  Tenant-scoped vectors and key-value in one process.
</p>

<p align="center">
  <a href="https://crates.io/crates/skeg-server"><img src="https://img.shields.io/crates/v/skeg-server.svg" alt="crates.io"></a>
  <a href="https://github.com/skegdb/skeg/releases"><img src="https://img.shields.io/github/v/release/skegdb/skeg.svg" alt="release"></a>
  <a href="https://github.com/skegdb/skeg/actions"><img src="https://img.shields.io/github/actions/workflow/status/skegdb/skeg/ci.yml?branch=main" alt="CI"></a>
  <img src="https://img.shields.io/badge/MSRV-1.88-orange.svg" alt="MSRV 1.88">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0"></a>
  <a href="https://github.com/skegdb/skeg-bench"><img src="https://img.shields.io/badge/benchmarks-reproducible-brightgreen.svg" alt="benchmarks"></a>
</p>

<p align="center">
  <a href="https://www.producthunt.com/products/github-449?embed=true&amp;utm_source=badge-featured&amp;utm_medium=badge&amp;utm_campaign=badge-skeg" target="_blank" rel="noopener noreferrer"><img alt="Skeg - The memory-efficient vector DB with high recall. | Product Hunt" width="250" height="54" src="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1202792&amp;theme=neutral&amp;t=1784904821678"></a>
</p>
<!-- markdownlint-enable MD033 MD041 -->

---

skeg is a vector database and key-value store in one process, speaking the Redis
protocol. The full vectors stay on SSD and only a small quantized working set
sits in RAM, so memory grows far more slowly than the corpus it serves.

[Documentation](https://github.com/skegdb/skeg/tree/v0.8.0/docs) &middot;
[Benchmarks](https://skegdb.github.io/bench/) &middot;
[Getting started](https://github.com/skegdb/skeg/blob/v0.8.0/docs/getting-started.md)

## Quickstart

```sh
docker run -d --name skeg -p 127.0.0.1:6379:6379 -v skeg-data:/var/lib/skeg \
  -e SKEG_ALLOW_UNAUTHENTICATED_NETWORK=1 \
  ghcr.io/skegdb/skeg:latest
```

The image entrypoint is `skeg` (RESP3 by default; `--protocol native` for the
binary wire) and its container default is `0.0.0.0:6379`. This server has no
authentication - anyone who can reach it can read, write and drop indices -
so binding `0.0.0.0` needs the explicit opt-in above; the same command
without it fails fast with an operator-facing message instead of starting
unprotected. The port is then published on the host's loopback interface
only. For network exposure, run the same `skeg` with
`--tenant-auth <auth.kdb> --tenant-strict` - its authenticated multi-tenant
profile - or put an authenticating proxy in front, instead of publishing the
port directly.

It speaks RESP2/RESP3 and supports a documented Redis command subset, not a
drop-in replacement for Redis. Use a client that sends supported commands;
see [Redis compatibility](https://github.com/skegdb/skeg/blob/v0.8.0/docs/reference.md#redis-compatibility).

```console
$ redis-cli -3 SET greeting "hello"
OK
$ redis-cli -3 INCRBY counter 7
7
```

It is also a vector database. Vectors travel as raw little-endian f32, under
`SKEG.*` commands that stay clear of the Redis command surface:

```python
import struct, redis

r = redis.Redis(protocol=3)
vec = lambda *xs: struct.pack(f"<{len(xs)}f", *xs)

r.execute_command("SKEG.VINDEX.CREATE", "docs", 4, "tq2", "disk")
r.execute_command("SKEG.VSET", "docs", 1, vec(1.0, 0.0, 0.0, 0.0))
r.execute_command("SKEG.VSET", "docs", 2, vec(0.0, 1.0, 0.0, 0.0))
r.execute_command("SKEG.VSET", "docs", 3, vec(0.9, 0.1, 0.0, 0.0))

r.execute_command("SKEG.VSEARCH", "docs", 2, 32, vec(1.0, 0.0, 0.0, 0.0))
# [b'1', 1.0, b'3', 0.9938837289810181]
```

`tq2` is the 2-bit TurboQuant tier, `disk` the on-disk graph. That pairing is
what the benchmarks below measure. The full command reference and the filter
grammar are in [`docs/getting-started.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/getting-started.md).
For the same path through the Python, Rust and CLI clients, with a login and
a restart, follow the [quickstart](https://github.com/skegdb/skeg/blob/v0.8.0/docs/quickstart.md).

## Why skeg

**Disk-backed search with a quantized working set.** A quantized
proxy walks the graph and the shortlist is re-ranked from disk at full
precision. Reranking is exact within that shortlist, not an exact global
nearest-neighbour guarantee. Historical measurements on real embeddings:
r@10 and r@100 at or above 0.993 from 100k to 400k across the tq2, tq1 and
int8 tiers. A
semantically resharded set trades a little of that for locality - 0.988 at the
production beam - which is a real number and stated as one. That is what puts a vector store where it did not fit: many
tenants on one machine, or a RAG index beside the model answering from it.

- **Storage-level tenant isolation.** Tenant-scoped KV and vector indexes,
  exercised by cross-tenant tests. CPU, filesystem and process resources are
  still shared; namespace isolation is not a guarantee against every side
  channel or noisy neighbour. See [Multi-tenancy](#multi-tenancy).
- **Payload filters with bounded reranking.** Ranges, sets and boolean
  composition restrict eligible IDs. Disk search uses a quantized scan or
  an IVF shortlist followed by f32 reranking: eligible results are filtered,
  but nearest-neighbour recall is approximate. Materialising the match set
  still has a cost. Local 0.8 int8 planner tests on 100k real embeddings and
  200 held-out queries measured recall@10 0.958--1.000 across the nonempty
  grammar cases, not universal recall 1.0.
- **Vectors and key-value in the same process.** One protocol, one thing to
  deploy, one thing to back up. No cache in front, no second database beside it.
- **Six tiers, chosen per index.** Exact `f32` down to 1-bit, so a hot index and
  a cold archive can share a server at the memory each deserves.

Historical Apple Silicon comparison: 100K vectors at 1024 dimensions,
recall against exact brute force, default configurations except LanceDB
tuning. This is not a refreshed 0.8 comparison or a comparison of each
competitor's memory-optimized profile:

| engine | serve RAM | recall@10 | p50 latency |
| --- | ---: | ---: | ---: |
| **skeg** (tq2) | **47 MB** | **1.000** | **2.5 ms** |
| Milvus Lite | 108 MB | 0.934 | 2.7 ms |
| LanceDB (IVF-PQ) | 198 MB | 0.998 | 59 ms |
| hnswlib (raw HNSW) | 426 MB | 0.985 | 2.0 ms |
| Chroma (HNSW) | 682 MB | 0.985 | 3.9 ms |
| Qdrant (HNSW, f32) | 885 MB | 0.997 | 2.6 ms |

The same latency band as the fastest servers there, at a fraction of the memory.
Which is what makes co-residency work: a 3B LLM answering RAG over 1M vectors,
both on one M1 Pro (16 GiB), index on SSD, with the resident set flat under
read traffic. Under sustained WRITE churn it is not flat: the delta and the
runs are memory, and the figures below are read-side.

| Co-resident, 1M vectors | backend RSS p50 | backend RSS max |
| --- | ---: | ---: |
| **skeg** (pq128) | **54 MiB** | **67 MiB** |
| Qdrant (HNSW) | 254 MiB | 2,387 MiB |

<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img src="https://raw.githubusercontent.com/skegdb/skeg/v0.8.0/assets/coresidence-rss.svg" alt="Backend RSS while a 3B LLM serves RAG, swept from 10K to 1M vectors on an M1 Pro 16 GiB. skeg stays under 80 MiB; Qdrant climbs into multi-GiB territory." width="760">
</p>
<!-- markdownlint-enable MD033 MD041 -->

Every number is reproducible from [`skeg-bench`](https://github.com/skegdb/skeg-bench):
public harness, real embeddings, brute-force ground truth. Measured
single-machine on Apple Silicon; memory ratios depend on configuration,
hardware, cache accounting and workload. The
full matrix, plus the multi-tenant and container-OOM runs, is on the
[dashboard](https://skegdb.github.io/bench/).

## Why not skeg

- **Single-query latency.** 2.5 ms p50 is competitive, not a record. Qdrant
  matches it at p99 and raw hnswlib beats it. If a few hundred microseconds
  decide your design, measure both.
- **Throughput per process.** One process saturates near 780 QPS at 1024
  dimensions. Past that you add processes, not threads.
- **Cold bulk-loads.** Loading a fresh corpus builds the graph rather than
  streaming into a finished one, so the first load costs more than the writes
  that follow it.

If memory is not your limiting resource, benchmark alternatives at matched
recall and workload. Skeg does not promise recall 1.0 for every corpus.

## Multi-tenancy

Tenancy is a property of the storage layout, not a filter convention. Each
tenant gets its own index, and an adversarial leak-fuzz holds it to that: query
one tenant's index with another tenant's exact vector, and zero rows cross the
boundary in the tested cases. This is evidence for those isolation invariants,
not a proof against every possible leak.

- Hard quotas: `max_vectors` and `max_disk_bytes`, set and read at runtime
  through `SKEG.QUOTA.SET` / `SKEG.QUOTA.GET`. `max_disk_bytes` bounds the
  tenant's live vLog bytes - KV values and vector payload blobs, one counter
  shared across shards - and it bounds them against internal maintenance as
  well as client writes: a boundary replica that would not fit is skipped
  rather than written. It does not cover the vector index files themselves,
  which `max_vectors` bounds instead, nor dead records still waiting for
  compaction. [What is inside the number, and what is
  not.](https://github.com/skegdb/skeg/blob/v0.8.0/docs/multi-tenancy.md#per-tenant-quotas)
- Fair eviction, so a noisy tenant cannot starve a quiet one out of the cache.
- Authentication via `HELLO 2|3 AUTH user pass` (argon2id), with prefix-routed
  namespaces.

Details in [`docs/multi-tenancy.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/multi-tenancy.md).

## Install

The quickstart above pulls the container. The other routes:

Published tags and packages may predate this checkout. Pin a released
version or image digest before deployment.

```sh
brew tap skegdb/tap && brew install skeg     # macOS and Linux ARM
cargo install skeg-server                    # from source, MSRV 1.88
```

Homebrew installs both binaries and a launchd/systemd service. `cargo install`
puts them in `$CARGO_HOME/bin`.

Pre-built tarballs, one per platform, with a `.sha256` beside each:

```sh
TARGET=aarch64-apple-darwin   # see Platforms for the full list
TAG=$(curl -s https://api.github.com/repos/skegdb/skeg/releases/latest | grep tag_name | cut -d'"' -f4)
curl -L -o skeg.tar.gz \
  "https://github.com/skegdb/skeg/releases/latest/download/skeg-${TAG}-${TARGET}.tar.gz"
tar -xzf skeg.tar.gz && ./skeg --help
```

Or from a checkout:

```sh
git clone https://github.com/skegdb/skeg && cd skeg
cargo build --release --bin skeg -p skeg-server --features tenant-auth
```

The image and the tarball carry the same one binary: RESP3 by default,
`--protocol native` for the binary wire, single-tenant without tenant flags and
strict multi-tenant with `--tenant-auth` plus `--tenant-strict` (the RESP wire,
not the native one). An
Ollama companion setup lives in
[`docker-compose.example.yml`](https://github.com/skegdb/skeg/blob/v0.8.0/docker-compose.example.yml).

## Platforms

| your machine | tarball | container |
| --- | --- | --- |
| Mac, Apple Silicon | `aarch64-apple-darwin` | not published |
| Linux, ARM | `aarch64-unknown-linux-gnu` | `:latest` |
| Linux, x86_64 | `x86_64-unknown-linux-gnu` | `:latest` |

`:latest` carries both Linux architectures and resolves the right one on
`docker pull`. There is no Intel Mac or Windows build.

One binary per platform, and it adapts: skeg checks the CPU and picks NEON,
AVX-512, AVX2 or a scalar fallback accordingly. The x86_64 build carries the
AVX-512 kernels, and CI runs that build on a machine without AVX-512, so
"carries them" cannot quietly become "requires them".

Building from source is the one place this is a choice, because those kernels
need Rust 1.89 while the rest of the project builds on 1.88. They sit behind a
feature flag so the lower toolchain keeps working:

```sh
cargo build --release --bin skeg -p skeg-server --features skeg-server/avx512
```

Which kernel runs on which instruction set, and why some are built but
deliberately not selected, is asserted in a test rather than described in prose:
`cargo test -p skeg-simd --test coverage`.

## Protocols

Build against **RESP3**. It is the supported public API and names the vector
tiers directly: `f32`, `int8`, `tq1`, `tq2`, `tq4`, `binary`.

The native transport on 7379 is for specialised clients, and its version decides
which tiers it can name:

| | v1 | v2 |
| --- | --- | --- |
| kinds | `0=f32` `1=int8` `2=binary` | the same, plus `3=tq1` `4=tq2` `5=tq4` |
| kind `3` | rejected: historical clients used it for PQ | `tq1` |

A v2 client opens with `NativeHello` (op `0x84`) and reads the tier capability
mask it gets back. No v1 byte changed meaning, so existing clients keep working.

## Documentation

- [`getting-started.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/getting-started.md): run it, command reference, filter grammar.
- [`architecture.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/architecture.md): on-disk index, tiers, filtered-search planner.
- [`multi-tenancy.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/multi-tenancy.md): tenants, key scoping, quotas, fair eviction.
- [`filtered-search.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/filtered-search.md): payloads, filter grammar, the planner.
- [`configuration.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/configuration.md): the configuration file, its sources, `skeg config check|show`.
- [`observability.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/observability.md): Prometheus, OTel, tracing.
- [`operations.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/operations.md): memory limits, graceful stop, Docker/systemd runbook.
- [`ecosystem.md`](https://github.com/skegdb/skeg/blob/v0.8.0/docs/ecosystem.md): federation and ingest pipelines.

Long-form design and benchmark write-ups are on the
[project blog](https://amanitaproject.com/): *Constraints as Method*, *Seven More
Hypotheses*, *The Substrate*, *What Was Measured*.

Published crates: `skeg-proto`, `skeg-simd`, `skeg-platform`, `skeg-telemetry`,
`skeg-resp3`, `skeg-core`, `skeg-vector`, `skeg-server`, `skeg-tenant`,
`skeg-server-tenant` (a compatibility shim; the multi-tenant profile is
served by `skeg` itself), `skeg-multi-tenant`. Network adapters live in
[`skeg-rigging`](https://github.com/skegdb/skeg-rigging) and
[`skeg-rigging-net`](https://github.com/skegdb/skeg-rigging-net).

## Contributing

Bug reports, design discussions, and pull requests are welcome. Before opening a
PR run `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`,
`scripts/check-rustdoc.sh` (rustdoc at `-D warnings`, per crate, with and
without features), and `cargo test --workspace`. The pre-push hook at
`.githooks/pre-push` runs the same four; enable it with
`git config core.hooksPath .githooks` (a docs-only push can skip it with
`SKIP_PREPUSH=1`).

## Security

Report vulnerabilities through [private vulnerability reporting](https://github.com/skegdb/skeg/security/advisories/new).
See [`SECURITY.md`](https://github.com/skegdb/skeg/blob/v0.8.0/SECURITY.md) and the [deployment runbook](https://github.com/skegdb/skeg/blob/v0.8.0/docs/deployment.md).

## License

[Apache-2.0](https://github.com/skegdb/skeg/blob/v0.8.0/LICENSE). See [`NOTICE`](https://github.com/skegdb/skeg/blob/v0.8.0/NOTICE) for attribution.
