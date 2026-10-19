# Configuration preparation

This crate contains an offline configuration checker and the typed process-layer
resolver intended for T1. It builds independently of the engine workspace.
It does **not** enable a configuration file in the `skeg` server yet.

## Check a file

```sh
cargo run --manifest-path crates/skeg-config/Cargo.toml \
  --bin skeg-config-check -- skeg.yaml
```

Add `--json` to see process settings, their sources, index defaults,
templates and requested listener endpoints. Success exits 0; invalid input,
missing files and invalid command arguments exit 2. Diagnostics go to stderr.
The checker opens no store, binds no socket and consults no environment settings.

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

Literal dotted YAML keys (for example `server.addr: ...`) are rejected: use
a nested `server` table. TOML dotted-key syntax constructs nested tables and is
accepted; a quoted literal `"server.addr"` is rejected.

The same schema is accepted in TOML. `server.addr` is a full IP socket address,
including brackets for IPv6. An omitted address follows the resolved protocol;
an explicit address survives a protocol change. An explicit port 0 requests an
OS-assigned port. Omitted metrics means disabled; metrics port 0 means enabled
with an OS-assigned port. Actual bound endpoints remain unknown offline.

## What a passing check means

The document is valid for the **prepared schema**, not installed in the server.
The JSON status is `valid_prepared_schema`, with `installed: false` and an explicit
list of remaining integration checks. The registry in `schema.rs` is a snapshot
of design v2: the implementer must reconcile its descriptors, defaults, supported
types and ranges with the engine before connecting it to startup.

The checker rejects unknown keys, duplicates, wrong types, unsupported component
versions, inconsistent authentication settings and conflicting memory settings.
It accepts the stable prepared code types `tq1`, `tq2`, `tq4`, and `int8`.
It refuses PQ, f32 and binary rather than promising disk support that is absent.
Dimensions are checked at CREATE, where they are available, not invented here.
The legacy `--tier` is not an alias for `index_defaults.code.type`.

Templates resolve omitted component types to the schema's frozen implied type;
`code.type` is mandatory when a code component is supplied. The same type/version
inherits parameters from the lower layer; a different identity starts from registry
defaults. Output pins component identities to `@1`. Existing index manifests are
never read or changed by this tool.

## Input limits

- One regular UTF-8 file, at most 1 MiB; bounded read also catches a growing file.
- Depth 32, 4,096 mapping entries, 16,384 nodes, 256 templates.
- YAML: 128 aliases; retained anchors and alias expansions consume the node,
  entry and string budgets **before cloning**. Recursive aliases are rejected.
- YAML tags, merge keys, tabs, multiple documents, null and ambiguous YAML 1.1
  scalar spellings are rejected. Small ordinary anchors are accepted.
- TOML syntax and duplicate detection use the TOML parser. The file limit applies
  before parsing; structural limits apply to its parsed tree. This is not a proof
  of a total heap cap for either third-party parser.

YAML schema diagnostics include key paths and event lines. TOML syntax diagnostics
include parser spans; semantic TOML diagnostics currently identify the key path
without a line number. No claim of identical source spans across formats.

## Integration boundary

`layers.rs` accepts already typed opinions, with default < file < automatic <
environment < command line. It preserves explicit false, zero and values equal to
a default. A forbidden automatic opinion is rejected even when shadowed.
`listeners.rs` resolves protocol before its dependent default address. Its caller
supplies engine defaults; the standalone checker supplies a labelled design snapshot.

Still required for T1:

1. Reconcile parser placement with the existing design/addendum; dependencies here
   are isolated in the preparation crate, not added to core/vector or the root lock.
2. Add strict automatic-file, CLI and environment adapters, alias conflict checks,
   bootstrap of `data_dir`, and complete per-value source spans.
3. Inject the actual build's registry/defaults and feature availability. Check
   resolved network exposure, auth and existing-store constraints before opening.
4. Add this crate to the root workspace and remove its temporary `[workspace]`.
   Wire resolved values to the actual API listener/exporter and report `local_addr`.
5. Run LP1–LP5 on those consumers. Prepared-schema success does not cover hot
   changes, persistence, revision publication or the state of existing indices.

The lab's source-based Kani runner is `scripts/check_config_core.py`. Its receipt
states the input domain and the exact claim; tests of the loader are not formal
proofs of YAML/TOML, and an independent TLC specification does not prove this Rust.
