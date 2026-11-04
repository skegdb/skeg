// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Compatibility entry: benchmark uses private budget injection.
fn main() {
    eprintln!("Compatibility entry only: no benchmark measurements performed.");
    eprintln!(
        "Run: SKEG_MATRIX_PROTOCOL=1 RUSTFLAGS='--cfg skeg_rerank_bench' cargo test --locked --release -p skeg-vector --lib vamana::cache_bench::rerank_cache_matrix -- --ignored --exact --nocapture --test-threads=1"
    );
    // Cargo passes --bench for a benchmark run, but not for cargo test.
    // Keep ordinary --benches/--all-targets checks harmless and lightweight.
    if std::env::args().any(|arg| arg == "--bench") {
        std::process::exit(2);
    }
}
