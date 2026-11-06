# skeg-config

The configuration library of the `skeg` server: it reads and checks a
configuration file, and resolves each process setting across its layers.
The server uses it for `--config`, for `skeg.auto.json` in the data directory
and for `skeg config check|show`.

The crate also ships `skeg-config-check`, an offline checker of a file against
schema 1. Schema 1 designs more settings than a given server build applies:
a file can pass `skeg-config-check` and still be refused by `skeg --config`,
which names the setting it does not apply. To check a file against the
server you run, use `skeg config check --config FILE`.

## Check a file

```sh
cargo run -p skeg-config --bin skeg-config-check -- skeg.yaml
```

Add `--json` to see process settings, their sources, index defaults,
templates and requested listener endpoints. Success exits 0; invalid input,
missing files and invalid command arguments exit 2. Diagnostics go to stderr.
The checker opens no store, binds no socket and consults no environment settings.
Its JSON status is `valid_prepared_schema` with `installed: false`: the file
is valid for schema 1; nothing about a running server is implied.

```yaml
version: 1
server:
  protocol: resp3
  addr: "127.0.0.1:6385"
observability:
  metrics_port: 9190
index_defaults:
  code: {type: tq2}
  graph: {degree: 64, l_build: 48}
  search: {l: 100}
templates:
  compact:
    code: {type: int8}
    cache: {size_mib: 0}
```

This example passes `skeg-config-check`. The server applies its `server` and
`observability` settings and refuses `index_defaults` and `templates`, which
an index takes at CREATE.

Literal dotted YAML keys (for example `server.addr: ...`) are rejected: use
a nested `server` table. TOML dotted-key syntax constructs nested tables and is
accepted; a quoted literal `"server.addr"` is rejected.

The same schema is accepted in TOML. `server.addr` is a full IP socket address,
including brackets for IPv6. An omitted address follows the resolved protocol;
an explicit address survives a protocol change. An explicit port 0 requests an
OS-assigned port. Omitted metrics means disabled; metrics port 0 means enabled
with an OS-assigned port. Actual bound endpoints remain unknown offline.

## What the checker rejects

Unknown keys, duplicates, wrong types, unsupported component versions,
inconsistent authentication settings and conflicting memory settings.
It accepts the code types `tq1`, `tq2`, `tq4` and `int8`, and refuses PQ,
f32 and binary. Dimensions are checked at CREATE, where they are available.
The legacy `--tier` is not an alias for `index_defaults.code.type`.

Templates resolve omitted component types to the schema's implied type;
`code.type` is mandatory when a code component is supplied. The same type and
version inherits parameters from the lower layer; a different identity starts
from registry defaults. Output pins component identities to `@1`. Existing
index manifests are never read or changed.

## Input limits

- One regular UTF-8 file, at most 1 MiB; bounded read also catches a growing file.
- Depth 32, 4,096 mapping entries, 16,384 nodes, 256 templates.
- YAML: 128 aliases; retained anchors and alias expansions consume the node,
  entry and string budgets **before cloning**. Recursive aliases are rejected.
- YAML tags, merge keys, tabs, multiple documents, null and ambiguous YAML 1.1
  scalar spellings are rejected. Small ordinary anchors are accepted.
- TOML syntax and duplicate detection use the TOML parser. The file limit applies
  before parsing; structural limits apply to its parsed tree. This is not a
  total heap cap for either third-party parser.

YAML schema diagnostics include key paths and event lines. TOML syntax diagnostics
include parser spans; semantic TOML diagnostics identify the key path without a
line number.

## Layers

`layers.rs` resolves typed opinions in the order default < file < automatic <
environment < command line. It preserves explicit false, zero and values equal
to a default. A forbidden automatic opinion is rejected even when shadowed.
`listeners.rs` resolves the protocol before its dependent default address; its
caller supplies the defaults.
