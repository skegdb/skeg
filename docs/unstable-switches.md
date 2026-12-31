# Unstable environment switches

For development and measurement. These variables are not configuration:
`skeg config show` does not list them, the configuration file has no key for
them, and any of them may change meaning or go without notice. Supported
settings are in [settings read at start](reference.md#settings-read-at-start).

Each is read from the environment of the process that links the engine: the
`skeg` server, or a program that embeds `skeg-vector`. Most are read once, at
first use. Unset, each leaves the default in force.

## Diagnostics: results unchanged

| variable | where | what it does |
|---|---|---|
| `SKEG_CONVERT_TRACE=1` | every build | `skeg convert` writes one stderr line per phase: times, credit held, counters |
| `SKEG_DIAG_TIMINGS_OUT=<path>`, `SKEG_DIAG_TIMINGS_RECORDS=<n>` | only a build with the `diag-timing` feature | request and maintenance timings, written to the path at shutdown |
| `SKEG_LISTEN_FILE=<path>` | every build | the server writes the endpoint it bound, `HOST PORT`, for a harness that started it on port 0 |
| `SKEG_BENCH_DATA_DIR=<path>` | the `skeg-bench` binary of `skeg-vector` | where the benchmark reads its data |

## Switches that turn a default off

Each restores the path the default replaced. Results, cost or the graph a
build makes can differ.

| variable | what it turns off |
|---|---|
| `SKEG_TQ_QI8=0` | the 8-bit query kernels of `tq2`/`tq4` scoring, on aarch64 and on x86 with AVX2: scoring goes back to f32 |
| `SKEG_BUILD_INT8_WALK=0` | the 8-bit copies a graph build from nothing compares rows by: it reads the vectors, slower |
| `SKEG_ENTRY_CACHE=0` | the base entry cache that seeds a search from earlier ones: every search starts from the medoid |

## Tuning under measurement

These change results, latency or the graph a build makes. Their defaults
are the measured ones; a variable exists to measure again on another corpus.

| variable | default | what it moves |
|---|---|---|
| `SKEG_PATCH_FOLD=off\|force` | by the share of dead rows | whether a fold patches the base graph or rebuilds it |
| `SKEG_HYBRID_SCAN_MAX=<n>` | 12288 | below this many matches a filtered search scans them instead of routing |
| `SKEG_HYBRID_SHORTLIST=<n>` | 4096 | rows a routed filtered search scores |
| `SKEG_PROBE=<n>` | 0 (every shard) | shards a routed search asks |
| `SKEG_RERANK_MULT=<n>`, `SKEG_RERANK_FLOOR=<n>` | 8, 64 | per-shard re-rank budget: `k` times the multiple, never below the floor |
| `SKEG_L_BUILD=<n>` | 48 | candidate list of a graph build; the server refuses a value outside 1 to the engine's maximum |
| `SKEG_TQ1_MODE=pop\|hybrid\|asym\|bitplane`, `SKEG_TQ1_BITPLANE_B=<1-8>` | bitplane, 4 | the 1-bit proxy a `tq1` walk scores with |

The configuration schema has keys for the filtered-search thresholds and the
probe (`filters.scan_max`, `filters.shortlist`, `search.probe`); this build
does not apply them and refuses a file that sets them.

## Experiments, off by default

Not supported. Each changes results; the first three also change the 1-bit
codes an index writes.

| variable | what it does |
|---|---|
| `SKEG_TQ1_ANISO=1`, `SKEG_TQ1_SHIFT=1` | per-coordinate scale (and shift) of 1-bit codes, calibrated on a sample at encode and stored with the codes |
| `SKEG_TQ1_CENTER=1` | subtracts the corpus mean before 1-bit encoding, stored with the codes |
| `SKEG_TQ1_ADAPTIVE_RR=1`, `SKEG_TQ24_ADAPTIVE_RR=1`, `SKEG_ADAPTIVE_MARGIN=<x>` | skips re-rank reads a bound says cannot enter the top `k`. The tq2 and tq4 switch turns on [`rerank.stop`](configuration.md#index-defaults-and-templates) for every index; the margin sets the tq1 bound only. Counted in `skeg_rerank_adaptive_skips_total` and `EXPLAIN` |
| `SKEG_TQ1_NO_RERANK=1` | ranks `tq1` candidates by the proxy alone, with no f32 re-rank |

`SKEG_TQ1_NAV_F32` and `SKEG_TQ1_QUIVER`, two measurements of `tq1`
navigation and graph building, are gone: setting them does nothing.

## Expert override

| variable | what it does |
|---|---|
| `SKEG_DURABILITY_MODEL=per-file\|device-global` | the vlog's sync model; `device-global` is refused off Apple. See the [flush barrier ADR](adr-flush-barrier.md) |

## Test hooks

`SKEG_TEST_*` variables are read only in a build with the `failpoints`
feature, which the release build does not have.
