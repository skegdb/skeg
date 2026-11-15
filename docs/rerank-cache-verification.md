# Re-rank cache: contributor checks

The operational contract is in [operations](operations.md#re-rank-row-cache-memory-versus-latency):
8 MiB per open segment by default, configurable before startup. These checks
do not turn that local budget into a process-wide cap or establish an optimal
default.

## Fast regression checks

```sh
cargo test --locked -p skeg-vector --lib row_cache_audit -- --nocapture
cargo test --locked -p skeg-vector --lib cache_bench -- --nocapture
```

The allocation probes run with the normal test counting allocator. The
configuration test launches isolated child processes with their environment
already set, creates two durable runs and reopens them. No test changes the
parent's environment while workers might be alive. It covers the default,
disabled cache, 1/8/32 MiB, invalid input fallback and saturation.

The paired-driver tests check execution order, emitted raw pairs and the
even-sized median. A fixture with a different row count or dimension is
rejected. This shape check is not proof that two fixtures contain the same
vectors: retain corpus provenance and binary digests with performance runs.

## Optional timing experiment

The external `cargo bench --bench rerank_cache_matrix` entry exits with
instructions in benchmark mode (`--bench`). Ordinary `cargo test --benches`
visits only a harmless compatibility entry, which explicitly reports that it
performed no measurements. The workload is private to the crate; no public
budget setter was introduced for benchmarking.

```sh
SKEG_MATRIX_PROTOCOL=1 RUSTFLAGS='--cfg skeg_rerank_bench' \
  cargo test --locked --release -p skeg-vector --lib \
  vamana::cache_bench::rerank_cache_matrix -- \
  --ignored --exact --nocapture --test-threads=1
```

Use an isolated host and capture stdout, including every `PAIR` line. The
benchmark requires the local mxbai corpus at the path declared in
`src/vamana/cache_bench.rs`; `MXBAI_BENCH_DIR` selects a dedicated fixture
directory. Missing corpus or mismatched fixture is failure, not success.
Do not point it at a production store.

`skeg_rerank_bench` disables allocation counting in this special test build;
do not run the ordinary allocation tests with that flag. The performance
entry does not exist in the normal test build, including ordinary ignored
test runs. Its smoke test checks that the allocator is not counting.

Each round opens an index, assigns empty base/run caches a private budget,
warms 200 queries and then times the query pass. Opening and cache reset are
outside the timing interval. This is neither a memory measurement nor an
opening-latency measurement. Raw pairs retain left/right budgets, AB/BA
execution order, both observations and their signed percentage difference.
A/A variability is descriptive, not a universal noise threshold or proof of
equivalence. OS page-cache eviction is not established by the no-cache hint.

## External Kani link

An external verification harness runs
`scripts/check_row_cache.py --source /path/to/skeg --solver z3 --timeout 60`.
The runner captures `src/vamana/row_cache_admission.rs` byte-for-byte, plus
the caller wiring, row-id type and dimension limit. Its harness compiles that
production admission module, not a handwritten duplicate formula.

When changing admission, slot layout, supported dimensions or constructor
wiring, review the runner guards and rerun both the positive proof and the
floor mutant. Require its expected budget assertion counterexample; a
compilation error, timeout or missing check is inconclusive. Preserve source,
harness and tool digests with the receipt.

Current proof scope: byte-budget admission arithmetic over supported
dimensions and target-width budgets. It does not verify environment parsing,
MiB saturation, corpus capping, allocation success, reader-held evicted rows,
latency or the whole engine. Rust integration/allocator tests cover separate
assumptions. No verifier is linked into release binaries.
