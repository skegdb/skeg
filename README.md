<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skegdb/skeg/v0.8.0/assets/skeg-logo-color.svg">
    <img src="https://raw.githubusercontent.com/skegdb/skeg/v0.8.0/assets/skeg-logo-black.svg" alt="Skeg" width="320">
  </picture>
</p>

<p align="center"><strong>Skeg · 0.8.0 · Medb</strong></p>

<p align="center">
  <a href="https://crates.io/crates/skeg-server"><img src="https://img.shields.io/crates/v/skeg-server.svg" alt="crates.io"></a>
  <a href="https://github.com/skegdb/skeg/releases"><img src="https://img.shields.io/github/v/release/skegdb/skeg.svg" alt="Latest release"></a>
  <a href="https://github.com/skegdb/skeg/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/skegdb/skeg/ci.yml?branch=main" alt="CI on main"></a>
  <img src="https://img.shields.io/badge/MSRV-1.88-orange.svg" alt="Minimum Rust version 1.88">
  <a href="https://github.com/skegdb/skeg/blob/v0.8.0/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0"></a>
</p>
<!-- markdownlint-enable MD033 MD041 -->

Skeg is an open-source vector database and key-value store that runs in one
process. You supply the vectors and can attach metadata to each one. For
example, you can search document embeddings for similar passages and limit the
results to a language or category. A single deployment can keep each tenant's
data separate.

A disk-backed index stores the full-precision vectors on disk. Search uses
compact vector codes to find candidates, then reads their original vectors
from disk to rerank them. The graph search is approximate.

Use a Redis client for the supported key-value commands and the `SKEG.*`
vector commands. See [Redis compatibility](https://github.com/skegdb/skeg/blob/v0.8.0/docs/reference.md#redis-compatibility)
for the supported command subset.

## Install

Choose the archive for your machine from the
[0.8.0 release](https://github.com/skegdb/skeg/releases/tag/v0.8.0).

| Platform | Archive |
| --- | --- |
| macOS on Apple Silicon | [`skeg-v0.8.0-aarch64-apple-darwin.tar.gz`](https://github.com/skegdb/skeg/releases/download/v0.8.0/skeg-v0.8.0-aarch64-apple-darwin.tar.gz) |
| Linux on ARM64 | [`skeg-v0.8.0-aarch64-unknown-linux-gnu.tar.gz`](https://github.com/skegdb/skeg/releases/download/v0.8.0/skeg-v0.8.0-aarch64-unknown-linux-gnu.tar.gz) |
| Linux on x86-64 | [`skeg-v0.8.0-x86_64-unknown-linux-gnu.tar.gz`](https://github.com/skegdb/skeg/releases/download/v0.8.0/skeg-v0.8.0-x86_64-unknown-linux-gnu.tar.gz) |

Each archive contains the `skeg` executable and has a separate `.sha256` file
on the release page. Below you can also start the Docker image, which is built
for Linux on ARM64 and x86-64.

To build and install the server with Cargo:

```sh
cargo install skeg-server --version 0.8.0 --locked
```

## Quickstart

Use a fresh data directory or volume for this local demo. It has no
authentication. Anyone who can reach the listener can read and change data.

From the directory where you extracted the archive, run:

```sh
./skeg --data-dir ./data --addr 127.0.0.1:6379
```

If you installed with Cargo, use `skeg` in place of `./skeg`.

Or start the Docker image on a trusted container network. The image listens
on all interfaces inside the container. The `127.0.0.1` port mapping keeps
the published host port on loopback:

```sh
docker run -d --name skeg -p 127.0.0.1:6379:6379 \
  -v skeg-data:/var/lib/skeg -e SKEG_ALLOW_UNAUTHENTICATED_NETWORK=1 \
  ghcr.io/skegdb/skeg:0.8.0
```

Run `redis-cli -3 PING` to check that the server responds with `PONG`.

### First vector search

With the `redis` package installed in your Python environment, run this example
against the local server. It creates an index named `readme-demo`, inserts two
four-dimensional vectors and returns the nearest one.

```python
import struct

from redis import Redis

client = Redis(host="127.0.0.1", port=6379, protocol=3)
index = "readme-demo"
first = struct.pack("<4f", 1, 0, 0, 0)
second = struct.pack("<4f", 0, 1, 0, 0)

client.execute_command("SKEG.VINDEX.CREATE", index, 4, "tq2", "disk")
client.execute_command("SKEG.VSET", index, 1, first)
client.execute_command("SKEG.VSET", index, 2, second)
nearest_id, _ = client.execute_command("SKEG.VSEARCH", index, 1, 32, first)
print(nearest_id.decode("ascii"))
```

The expected result is `1`. To remove the example index, run
`redis-cli -3 SKEG.VINDEX.DROP readme-demo`.

Follow the [full quickstart](https://github.com/skegdb/skeg/blob/v0.8.0/docs/quickstart.md)
to add a login, filter by metadata and verify the data after a restart.

## Documentation

- [Configuration](https://github.com/skegdb/skeg/blob/v0.8.0/docs/configuration.md) for YAML and TOML examples.
- [Command reference](https://github.com/skegdb/skeg/blob/v0.8.0/docs/reference.md) for syntax and replies.
- [Multi-tenancy](https://github.com/skegdb/skeg/blob/v0.8.0/docs/multi-tenancy.md) for authentication and tenant isolation.
- [Operations](https://github.com/skegdb/skeg/blob/v0.8.0/docs/operations.md) for running Skeg and converting a 0.7 store.

If you are upgrading from 0.7, follow the
[upgrade guide](https://github.com/skegdb/skeg/blob/v0.8.0/docs/upgrading.md)
and read the [Medb release notes](https://github.com/skegdb/skeg/blob/v0.8.0/releases/0.8.0.md).

> [!NOTE]
> **Release names.** All Skeg `0.x.x` releases share the name Medb, after the
> queen of Connacht in the Ulster Cycle of Irish mythology. Where possible, we
> will continue to name release series after women from folklore and mythology.

## Security

For network deployments, use RESP with strict tenant authentication
(`--tenant-auth` and `--tenant-strict`). Terminate TLS at a proxy and keep
the plaintext Skeg listener private. See the
[deployment guide](https://github.com/skegdb/skeg/blob/v0.8.0/docs/deployment.md#tenant-exposure-and-resource-limits)
for setup and a TLS proxy example.

[Report vulnerabilities privately on GitHub](https://github.com/skegdb/skeg/security/advisories/new).
See the [security policy](https://github.com/skegdb/skeg/blob/v0.8.0/SECURITY.md)
for what to include.

## Project

[Contributing](https://github.com/skegdb/skeg/blob/v0.8.0/CONTRIBUTING.md) ·
[Report a general issue](https://github.com/skegdb/skeg/issues) ·
[Apache-2.0 license](https://github.com/skegdb/skeg/blob/v0.8.0/LICENSE)
