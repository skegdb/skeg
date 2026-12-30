// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! skeg: the one server executable. It speaks the RESP3 wire by default and
//! the native binary wire with `--protocol native`; exports Prometheus
//! metrics on either; serves the single-tenant profile with no tenant flags
//! and the authenticated multi-tenant profile with `--tenant-auth`.
//!
//! One main, one config, one set of defaults, whichever wire and profile are
//! chosen.

use skeg_server::Server;
use skeg_vector::QuantKind;
use std::io::Write;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// jemalloc as the global allocator. The system allocator on macOS keeps
/// freed pages mapped - they stay in RSS until memory pressure - so the
/// transient buffers a streaming-insert consolidation allocates never leave
/// the process footprint. jemalloc returns decayed pages to the OS on a
/// timer, which is the foundation of consolidation hygiene.
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// jemalloc tuning, read once at allocator init via the `malloc_conf` symbol.
///
/// `background_thread:true` reclaims decayed pages on a dedicated thread, so
/// an idle server returns memory without an allocation to drive the decay;
/// `dirty_decay_ms:1000` returns dirty pages to the OS ~1 s after they fall
/// idle (default is 10 s), keeping streaming-insert consolidation churn from
/// piling up in RSS; `muzzy_decay_ms:0` purges the intermediate state at once.
/// jemalloc supports `background_thread` only with pthreads, so macOS leaves
/// it out: there it would do nothing but print a warning at every start, and
/// `spawn_purge` does its work.
///
/// jemalloc reads `malloc_conf` as a C `const char *`, so the exported symbol
/// must be a thin pointer to a NUL-terminated string (`Option<&c_char>` has
/// exactly that layout). `#[export_name]` and the `&u8` -> `&c_char`
/// reinterpret are an allocator-configuration ABI hook with no memory-safety
/// logic, so the crate-wide `deny(unsafe_code)` is relaxed for this one item.
#[allow(non_upper_case_globals, unsafe_code)]
#[unsafe(export_name = "_rjem_malloc_conf")]
pub static malloc_conf: Option<&'static core::ffi::c_char> = Some(
    // SAFETY: the C string literal is NUL-terminated, so jemalloc reads a
    // valid C string; dereferencing its pointer yields the `&c_char` that
    // jemalloc's `const char *` ABI expects.
    unsafe {
        &*if cfg!(target_os = "macos") {
            c"dirty_decay_ms:1000,muzzy_decay_ms:0"
        } else {
            c"background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0"
        }
        .as_ptr()
    },
);

/// Return every arena's freed pages to the system; false if jemalloc refuses.
fn purge_freed_pages() -> bool {
    // 4096 is `MALLCTL_ARENAS_ALL`. `arena.<i>.decay` leaves most pages there.
    const PURGE_ALL: &std::ffi::CStr = c"arena.4096.purge";
    // SAFETY: the name is NUL-terminated, and this control reads and writes
    // nothing, which null pointers and a zero length say.
    #[allow(unsafe_code)]
    let refused = unsafe {
        tikv_jemalloc_sys::mallctl(
            PURGE_ALL.as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    };
    refused == 0
}

/// Purge once a second. An arena purges by itself only while its own threads
/// allocate, so on macOS, which has no `background_thread`, the memory of a
/// consolidate or of a dropped index stayed with the process.
#[cfg(target_os = "macos")]
fn spawn_purge() -> std::io::Result<()> {
    let every_second = || {
        while purge_freed_pages() {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    };
    std::thread::Builder::new()
        .name("skeg-purge".into())
        .spawn(every_second)
        .map(drop)
}

const HELP: &str = concat!(
    "\
skeg ",
    env!("CARGO_PKG_VERSION"),
    "

USAGE:
    skeg [OPTIONS]
    skeg config <check|show> ...   the configuration, resolved offline (skeg config --help)
    skeg healthcheck               exit 0 when the server accepts connections, at the
                             address in SKEG_LISTEN_FILE or else SKEG_ADDR

OPTIONS:
    --config <FILE>        A .yaml/.yml/.toml configuration file, below flags and
                             the environment. Env: SKEG_CONFIG. Every Env name
                             below also has its schema form, e.g.
                             SKEG_SERVER__ADDR; two names that disagree, or a
                             value flag given twice, refuse the start.
    --protocol <WIRE>      'resp3' (default; Redis-compatible, use redis-cli,
                             redis-py, etc.) or 'native' (the binary wire).
                             Env: SKEG_PROTOCOL.
    --addr <IP:PORT>       Listen address, numeric (IPv6 as [addr]:port); no name
                             is resolved. Default 127.0.0.1:6379 under resp3,
                             127.0.0.1:7379 under native. Env: SKEG_ADDR
                             (SKEG_RESP3_ADDR is still read under resp3).
    --data-dir <PATH>      Data directory. Default ./data. Env: SKEG_DATA_DIR.
                             Resolved first, made absolute; then its
                             skeg.auto.json (mode 0600) sits between the
                             --config file and the environment.
    --mode <MODE>          'rw' (default) or 'serve' (read-only, mmap tier).
                             Env: SKEG_MODE.
    --tier <KIND>          Compatibility code for legacy indexes without a recorded kind:
                             tq2 (default) | int8 | pq | pq:M:K |
                             turboquant-1 | turboquant-2 | turboquant-4
                             (aliases: tq1, tq2, tq4). Env: SKEG_TIER.
                             Recorded kinds win; legacy PQ open is refused until a
                             durable model is qualified. CREATE selects its own kind.
    --speed                Opt-in early-termination in greedy walk
                             (-0.3 to -0.7% recall@10, +40-60% QPS).
                             Also: SKEG_SPEED=1.
    --workers <N>          Dedicated SKEG.VSEARCH workers per shard with bounded queues.
                             0 (default) = inline; overload is rejected. Also: SKEG_WORKERS.
    --tier-mmap            mmap the TurboQuant tier (tier.cache.bin) instead of
                             holding it in RAM. Also: SKEG_TIER_MMAP=1.
    --graph-mmap           mmap the Vamana graph Node array. Also: SKEG_GRAPH_MMAP=1.
    --metrics-port <PORT>  Bind a Prometheus /metrics exporter on 127.0.0.1:PORT,
                            under either protocol. A port that cannot be bound
                            is a startup error: the server does not run without
                            the exporter it was asked for. Requires the
                            `metrics-http` cargo feature (on by default).
                            Default: off. Env: SKEG_METRICS_PORT.
    --memory-profile <latency|balanced|capacity>
                            Where disk indexes keep their graph and TurboQuant
                            codes, and the query caches' total. latency
                            (default): both on the heap, 64 MiB. balanced: the
                            graph mapped, 16 MiB. capacity: both mapped, 4 MiB.
                            Mapped pages are file-backed: the kernel can drop
                            them under pressure and read them back; heap is
                            the process's own, counted in the memory budget.
                            Tiers
                            with no mapped form (int8, pq) and flat indexes
                            stay on the heap; SKEG.VINDEX.INFO shows each
                            index's actual backing. --graph-mmap, --tier-mmap
                            and an explicit --query-cache-bytes apply on top.
                            Env: SKEG_MEMORY_PROFILE.
    --query-cache-bytes <N>
                            Bytes every query cache of the process shares (the
                            re-rank row caches of all indexes and segments).
                            0 disables them. A full budget skips caching, never
                            the query. Default: 64 MiB.
                            Env: SKEG_QUERY_CACHE_BYTES, or the 0.8
                            SKEG_RERANK_CACHE_MB, now a total in MiB.
    --tenant-auth <PATH>   Serve the multi-tenant profile against this auth.kdb.
                            Clients pick their tenant with HELLO 2|3 AUTH. The
                            RESP wire only, not the native one: with --protocol
                            native this is a startup error, the native wire has
                            no authentication step.
                            Env: SKEG_TENANT_AUTH.
    --tenant-strict        Answer NOAUTH to every frame but HELLO 2|3 AUTH
                            until a login is verified. Without it an
                            unauthenticated client is tenant ZERO, which is not
                            a multi-tenant deployment: the bind guard below
                            still applies. Env: SKEG_TENANT_STRICT=1.
    --admin-tenant <NAME>  The one tenant allowed to run SKEG.QUOTA.SET/GET.
                            Env: SKEG_ADMIN_TENANT.
    --admin-channel <none|loopback>
                            Who runs the store-wide operator commands (global
                            SKEG.STATS / SKEG.SHARDS, SKEG.RECLAIM; native Stats
                            and Shards) on a server without --tenant-auth.
                            none (default): nobody, loopback included.
                            loopback: any peer on a loopback address - every
                            local process that reaches the port, not one user.
                            With --tenant-auth only its admin does, and this
                            flag is refused. Env: SKEG_ADMIN_CHANNEL.
    --allow-unauthenticated-network
                            Without --tenant-auth --tenant-strict this server
                            has no authentication, and a non-loopback --addr is
                            refused. Pass this flag (or set
                            SKEG_ALLOW_UNAUTHENTICATED_NETWORK=1) to accept the
                            risk and bind it anyway. Loopback addresses
                            (127.0.0.1, ::1) never need this flag.
    -h, --help             Print this help.
    -V, --version          Print the version.

ENV:      SKEG_SHARDS=<N> overrides server.shards.count, the shard count of the file
          (auto = performance cores, 1 to 32). A store keeps the count it was written with.
          SKEG_MEMORY__LIMIT_BYTES=<N> (0.8: SKEG_MEMORY_LIMIT_BYTES) caps the memory
          budget; SKEG_MEMORY__RESERVE_BYTES=<N> (0.8: SKEG_MEMORY_RESERVE_BYTES) is
          the margin held back from it. File: memory.limit_bytes, reserve_bytes.
          SKEG_MEMORY__INGRESS_FRACTION=<1-100> (0.8: SKEG_INGRESS_FRACTION) or
          SKEG_MEMORY__INGRESS_BUDGET_BYTES=<N> (0.8: SKEG_INGRESS_BUDGET_BYTES), not
          both, size the network's share; SKEG_MEMORY__INGRESS_STALL_MS=<N> (0.8:
          SKEG_INGRESS_STALL_MS) is how long a connection waits for room. File:
          memory.ingress_fraction, ingress_budget_bytes, ingress_stall_ms.
          A value that does not parse or falls out of range refuses the start.
          Read at start, changed by a restart; file key, then its 0.8 name:
          search.deadline_ms (SKEG_VSEARCH_DEADLINE_MS, 30000),
          search.speed_window (SKEG_SPEED_WINDOW, 5),
          maintenance.idle_interval_ms (SKEG_IDLE_MAINT_MS, 10000),
          maintenance.fold_concurrency (SKEG_FOLD_CONCURRENCY, 2),
          maintenance.consolidate_threads (SKEG_CONSOLIDATE_THREADS, auto = a
          quarter of the cores while serving; 0 = no cap),
          maintenance.max_threads (SKEG_MAINTENANCE__MAX_THREADS, auto = no
          limit), the threads all maintenance takes together,
          maintenance.vacuum_garbage (SKEG_VACUUM_GARBAGE, 0 to 1, 0.25),
          server.max_fds (SKEG_MAX_FDS, 65536),
          server.shutdown_timeout_ms (SKEG_SHUTDOWN_TIMEOUT_MS, 30000),
          observability.trace_otlp_endpoint, trace_sample_rate,
          trace_resource_attrs (SKEG_TRACE_OTLP_ENDPOINT, SKEG_TRACE_SAMPLE_RATE,
          SKEG_TRACE_RESOURCE_ATTRS=k=v,k=v).
WIRES:    resp3 is the application API. native v1 supports f32, int8, binary;
          native v2 adds tq1, tq2, tq4 after NativeHello.
DOCS:     https://github.com/skegdb/skeg
"
);

/// Build the tracing subscriber and (when the `tracing-otlp` feature
/// is on AND `SKEG_TRACE_OTLP_ENDPOINT` is set) chain the OTLP span
/// exporter on top. The fmt layer always emits to stdout via the env
/// filter from `RUST_LOG`.
fn init_tracing(
    otlp: &skeg_server::trace_settings::OtlpSettings,
) -> Result<(), Box<dyn std::error::Error>> {
    let env_filter = EnvFilter::from_default_env();
    let fmt_layer = tracing_subscriber::fmt::layer();

    #[cfg(feature = "tracing-otlp")]
    {
        let otlp_layer = skeg_server::tracing_otlp::install_with(otlp)?;
        let installed = otlp_layer.is_some();
        tracing_subscriber::registry()
            .with(env_filter)
            .with(fmt_layer)
            .with(otlp_layer)
            .init();
        // Once the subscriber is up, or the line goes nowhere. The endpoint
        // may carry credentials.
        if installed {
            tracing::info!(
                target: "skeg::tracing_otlp",
                endpoint = %skeg_server::trace_settings::redact_endpoint(otlp.endpoint.as_deref().unwrap_or_default()),
                sample_rate = otlp.sample_rate,
                "OTLP/gRPC tracing exporter installed"
            );
        }
    }
    #[cfg(not(feature = "tracing-otlp"))]
    {
        let _ = otlp;
        tracing_subscriber::registry()
            .with(env_filter)
            .with(fmt_layer)
            .init();
    }
    Ok(())
}

/// Spawn the Prometheus exporter on `127.0.0.1:port`, or say why not.
///
/// An operator who asks for the exporter asks for the alarms: a server
/// that started without it would be the "alarms not reachable from what
/// ships" failure, so a port that cannot be bound, or a build without the
/// `metrics-http` feature, is an error the caller turns into an exit,
/// before the listener exists.
fn spawn_metrics_exporter(port: u16) -> Result<(), String> {
    #[cfg(feature = "metrics-http")]
    {
        let addr: std::net::SocketAddr = ([127, 0, 0, 1], port).into();
        let (bound, _handle) = skeg_telemetry::http::spawn(addr)
            .map_err(|e| format!("--metrics-port {port}: the exporter cannot bind {addr}: {e}"))?;
        tracing::info!("--metrics-port {port}: Prometheus exporter on http://{bound}/metrics");
        // Said whatever RUST_LOG is: a requested port 0 is found here. A
        // reader that went away does not stop the server, as for the startup
        // summary.
        {
            use std::io::Write;
            let _ = writeln!(
                std::io::stdout().lock(),
                "skeg metrics on http://{bound}/metrics"
            );
        }
        Ok(())
    }
    #[cfg(not(feature = "metrics-http"))]
    {
        Err(format!(
            "--metrics-port {port}: this build has no `metrics-http` feature; rebuild with it, \
             or drop the flag and read STATS over RESP3"
        ))
    }
}

/// `skeg convert --from <source> --to <destination>`: the exit code, 0 for a
/// conversion verified and published, 1 for one that stopped on an error, 2
/// for a command line that is not one, 3 for damage or ambiguity in the
/// source, 4 for a memory budget that could not hold the conversion.
fn convert_main(args: &[std::ffi::OsString]) -> i32 {
    let usage = "usage: skeg convert --from <source store> --to <new destination> \
                 [--declare-prefixed-keys tenant|anonymous] [--memory-budget <bytes>]\n       \
                 skeg convert --declare-auth <none|FILE> --declare-quotas <none|FILE> --to <converted store>";
    let (mut from, mut to, mut auth, mut quotas, mut prefixed) = (None, None, None, None, None);
    let mut budget: Option<u64> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match (a.to_str(), it.next()) {
            (Some("--from"), Some(v)) if from.is_none() => from = Some(std::path::PathBuf::from(v)),
            (Some("--to"), Some(v)) if to.is_none() => to = Some(std::path::PathBuf::from(v)),
            (Some("--declare-auth"), Some(v)) if auth.is_none() => auth = Some(declared(v)),
            (Some("--declare-quotas"), Some(v)) if quotas.is_none() => quotas = Some(declared(v)),
            (Some("--memory-budget"), Some(v)) if budget.is_none() => {
                if let Some(b) = v
                    .to_str()
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|b| *b > 0)
                {
                    budget = Some(b)
                } else {
                    eprintln!("{usage}");
                    return 2;
                }
            }
            (Some("--declare-prefixed-keys"), Some(v)) if prefixed.is_none() => {
                prefixed = Some(match v.to_str() {
                    Some("tenant") => skeg_server::convert::PrefixedKeys::Tenant,
                    Some("anonymous") => skeg_server::convert::PrefixedKeys::Anonymous,
                    _ => {
                        eprintln!("{usage}");
                        return 2;
                    }
                });
            }
            _ => {
                eprintln!("{usage}");
                return 2;
            }
        }
    }
    // Declarations: both, every time, and on a store already converted.
    if auth.is_some() || quotas.is_some() {
        let (None, None, None, Some(to), Some(auth), Some(quotas)) =
            (from, prefixed, budget, to, auth, quotas)
        else {
            eprintln!("{usage}");
            return 2;
        };
        return declare_main(
            &to,
            skeg_server::conversion_marker::Security { auth, quotas },
        );
    }
    let (Some(from), Some(to)) = (from, to) else {
        eprintln!("{usage}");
        return 2;
    };
    // Before anything opens an index: the conversion's process caches no row.
    if let Err(held) =
        skeg_vector::install_query_cache_budget(skeg_server::convert::CONVERSION_QUERY_CACHE_BYTES)
    {
        eprintln!(
            "query cache budget: {held} bytes already in force, {} not applied",
            skeg_server::convert::CONVERSION_QUERY_CACHE_BYTES
        );
        return 1;
    }
    // Its indexes' promises move by a small step, not the server's megabyte.
    skeg_server::shard::install_promise_step(skeg_server::convert::CONVERSION_PROMISE_STEP);
    // Nor a search's entry cache: a conversion searches nothing.
    if skeg_vector::install_entry_cache(false) == Err(true) {
        eprintln!("entry cache: already in use, not turned off");
        return 1;
    }
    let report = skeg_server::convert::run_with(
        &from,
        &to,
        prefixed.unwrap_or(skeg_server::convert::PrefixedKeys::Undeclared),
        budget.unwrap_or(skeg_server::convert::DEFAULT_BUDGET),
    );
    let (phase, why) = &report.stopped;
    let phase = match phase {
        skeg_server::convert::Phase::Lock => "lock",
        skeg_server::convert::Phase::Digest => "digest",
        skeg_server::convert::Phase::Special => "special entries",
        skeg_server::convert::Phase::Destination => "destination",
        skeg_server::convert::Phase::Convert => "convert",
        skeg_server::convert::Phase::Publish => "publish",
    };
    let (verdict, code) = match &report.outcome {
        skeg_server::convert::Outcome::Verified(_) => ("VERIFIED", 0),
        skeg_server::convert::Outcome::Incomplete(_) => ("INCOMPLETE", 3),
        skeg_server::convert::Outcome::Failed => ("FAILED", 1),
        skeg_server::convert::Outcome::OutOfBudget(_) => ("RESOURCES", 4),
    };
    eprintln!("skeg convert: {verdict}");
    eprintln!("ended at: {phase}: {why}");
    match &report.outcome {
        skeg_server::convert::Outcome::Incomplete(why) => {
            // A routed index can leave hundreds of thousands: the first ones
            // say what kind, the counts say how many.
            for line in why.summary(20) {
                eprintln!("{line}");
            }
        }
        skeg_server::convert::Outcome::Verified(c) => {
            eprintln!(
                "carried: {} indexes, {} rows, {} payloads, {} kv records ({} in the reserved payload namespace)",
                c.indexes, c.rows, c.payloads, c.kv, c.reserved_kv
            );
            match c.prefixed {
                (_, 0) => eprintln!("keys decided by a declaration: none needed one"),
                (skeg_server::convert::PrefixedKeys::Tenant, n) => {
                    eprintln!(
                        "keys decided by a declaration: {n}, declared the tenant's their prefix names"
                    );
                }
                (_, n) => eprintln!(
                    "keys decided by a declaration: {n}, declared the anonymous subject's, whole"
                ),
            }
            for i in &c.current {
                eprintln!(
                    "current index carried: {} (generation {:#034x}), {} rows and {} tombstones at the versions the \
                     source still represented",
                    i.name, i.generation, i.rows, i.tombstones
                );
            }
            for r in &c.routed {
                eprintln!(
                    "routing changed: index {} was routed (router epoch {}); {} ids, {} identical copies \
                     collapsed; now placed by hash - query recall and cost may differ",
                    r.name, r.epoch, r.ids, r.copies_collapsed
                );
            }
        }
        skeg_server::convert::Outcome::OutOfBudget(refused) => {
            eprintln!(
                "not enough memory: {refused}; give a larger --memory-budget, or convert on a larger machine"
            );
        }
        skeg_server::convert::Outcome::Failed => {}
    }
    eprintln!(
        "source: {}",
        match &report.source {
            skeg_server::convert::SourceCheck::NotTaken =>
                "not verified (never digested)".to_owned(),
            skeg_server::convert::SourceCheck::Unchanged => "unchanged".to_owned(),
            skeg_server::convert::SourceCheck::Changed(changed) => format!(
                "CHANGED while it was held: the second digest differs from the first, in {}",
                changed
                    .iter()
                    .map(|(p, c)| format!(
                        "{} ({})",
                        p.display(),
                        match c {
                            skeg_server::convert::Change::Added => "added",
                            skeg_server::convert::Change::Removed => "removed",
                            skeg_server::convert::Change::Modified => "modified",
                        }
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            skeg_server::convert::SourceCheck::Unverified(e) => format!("not verified: {e}"),
        }
    );
    match &report.destination {
        skeg_server::convert::DestinationState::None => eprintln!("destination: none created"),
        skeg_server::convert::DestinationState::HiddenLeft { path, marked } => eprintln!(
            "destination: none at the final path; a hidden directory was left behind: {}{}",
            path.display(),
            if *marked {
                " (marked CONVERTING)"
            } else {
                " (NOT known to be marked CONVERTING: remove it by hand)"
            }
        ),
        skeg_server::convert::DestinationState::Marked { path, certified } => eprintln!(
            "destination: {} - left marked CONVERTING; no server opens it{}",
            path.display(),
            if *certified {
                ""
            } else {
                " (its publication was not made durable)"
            }
        ),
        skeg_server::convert::DestinationState::Published { path } => eprintln!(
            "destination: {} - converted and published; it opens once its security is declared: \
             skeg convert --declare-auth <none|FILE> --declare-quotas <none|FILE> --to {}",
            path.display(),
            path.display()
        ),
    }
    if report.listings.is_empty() {
        eprintln!("source listings: not kept");
    } else {
        for p in &report.listings {
            eprintln!("source listing: {}", p.display());
        }
    }
    code
}

/// A declaration as given: `none`, or a file - taken as the OS gives it; a
/// path the manifest cannot hold is refused by the update, not converted.
fn declared(v: &std::ffi::OsStr) -> skeg_server::conversion_marker::Declared {
    if v == "none" {
        skeg_server::conversion_marker::Declared::None
    } else {
        skeg_server::conversion_marker::Declared::External(std::path::PathBuf::from(v))
    }
}

/// `skeg convert --declare-auth … --declare-quotas … --to <store>`.
fn declare_main(to: &std::path::Path, wanted: skeg_server::conversion_marker::Security) -> i32 {
    use skeg_server::convert::DeclareReached;
    let show = |d: &skeg_server::conversion_marker::Declared| match d {
        skeg_server::conversion_marker::Declared::None => "none".to_owned(),
        skeg_server::conversion_marker::Declared::Undeclared => "undeclared".to_owned(),
        skeg_server::conversion_marker::Declared::External(p) => p.display().to_string(),
    };
    let reached = |r: DeclareReached| match r {
        DeclareReached::Unchanged => "unchanged: the declarations in force are the ones before",
        DeclareReached::PublishedUncertified => {
            "published, NOT certified: the new declarations are in force, and a crash before the \
             store's directory reaches the disk may bring the old ones back; run the same command again"
        }
        DeclareReached::Certified => "certified",
    };
    match skeg_server::convert::declare(to, &wanted) {
        Ok(done) => {
            eprintln!(
                "skeg convert: {} in {}",
                skeg_server::convert::headline(DeclareReached::Certified),
                to.display()
            );
            eprintln!(
                "authentication: {} -> {}",
                show(&done.before.auth),
                show(&done.after.auth)
            );
            eprintln!(
                "quotas: {} -> {}",
                show(&done.before.quotas),
                show(&done.after.quotas)
            );
            for f in &done.files {
                eprintln!(
                    "checked {}: {} (device {}, inode {})",
                    f.what,
                    f.path.display(),
                    f.identity.0,
                    f.identity.1
                );
            }
            if done.removed_leftover {
                eprintln!("removed CONVERTED.tmp left by an earlier update that was not published");
            }
            eprintln!("state: {}", reached(DeclareReached::Certified));
            0
        }
        Err(e) => {
            eprintln!(
                "skeg convert: {} in {}: {}",
                skeg_server::convert::headline(e.reached),
                to.display(),
                e.error
            );
            eprintln!("state: {}", reached(e.reached));
            if e.tmp_left {
                eprintln!("CONVERTED.tmp could not be removed: the next update removes it");
            }
            1
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Offline: its own path, before anything a server sets up - no listener,
    // no store opened for writing, no maintenance. Its arguments are paths,
    // taken as the OS gives them: a name that is not UTF-8 is still a name.
    let raw: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if raw.first().is_some_and(|a| a == "convert") {
        std::process::exit(convert_main(&raw[1..]));
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Offline too, and before the server's help: `skeg config check -h` is
    // the config help.
    if args.first().is_some_and(|a| a == "config") {
        std::process::exit(config_main(&args[1..]));
    }
    if args == ["healthcheck"] {
        if let Err(why) = healthcheck() {
            eprintln!("skeg healthcheck: {why}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", HELP);
        return Ok(());
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("skeg {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    // Resolved before the subscriber exists: the exporter's settings are
    // among the configuration's.
    let cfg = match Config::parse(args.into_iter()) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    init_tracing(&cfg.process.otlp)?;
    let _ = skeg_vector::install_return_freed_memory(|| {
        purge_freed_pages();
    });
    #[cfg(target_os = "macos")]
    spawn_purge()?;
    tracing::info!(
        "data_dir {} ({}){}{}",
        cfg.data_dir,
        cfg.data_dir_source,
        cfg.data_dir_shadows
            .as_deref()
            .map(|s| format!(" shadows {s}"))
            .unwrap_or_default(),
        cfg.auto_revision
            .map(|r| format!(", auto file revision {r}"))
            .unwrap_or_default()
    );
    if let Err(msg) = unsupported_by_this_build(&cfg) {
        eprintln!("{msg}");
        std::process::exit(1);
    }
    // Tenant flags on the native wire are refused in Config::parse, before
    // any bind, and again in the library for consumers that drive it
    // directly. A deployment whose authentication depends on which flag was
    // typed is the failure release_surface.rs describes.
    {
        match exposure(&cfg) {
            Ok(true) => {
                tracing::warn!(
                    "--allow-unauthenticated-network: {} is reachable over the network with no \
                     authentication (no --tenant-auth, or lenient mode without --tenant-strict)",
                    cfg.addr
                );
            }
            Ok(false) => {}
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        }
    }
    // Before anything opens an index: every segment's cache takes its credit
    // from this one budget.
    if let Err(held) = skeg_vector::install_query_cache_budget(cfg.query_cache_bytes) {
        eprintln!(
            "query cache budget: {held} bytes already in force, {} not applied",
            cfg.query_cache_bytes
        );
        std::process::exit(1);
    }
    tracing::info!(
        "query caches: {} bytes for the process",
        cfg.query_cache_bytes
    );
    // Before the first search: every payload read takes one of these slots.
    if let Err(held) = skeg_server::shard::install_payload_read_slots(cfg.limits.payload_read_slots)
    {
        eprintln!(
            "payload read slots: {held} already in force, {} not applied",
            cfg.limits.payload_read_slots
        );
        std::process::exit(1);
    }
    // Before anything reads them: the shards, the router, a rebuild, a bind.
    match cfg.process.install() {
        Ok(applied) => tracing::info!("process settings: {applied}"),
        Err(msg) => {
            eprintln!("{msg}, not applied");
            std::process::exit(1);
        }
    }
    if cfg.speed {
        // Latch the opt-in into skeg-vector's process-wide flag. Has to
        // happen before the first search, which is what `Server::bind*`
        // can trigger via recovery; doing it here in main is the earliest
        // safe point. Failure means it was already set (e.g. from the
        // env-var fallback path) - benign.
        let _ = skeg_vector::set_speed_enabled(true);
        tracing::info!("--speed: early-termination enabled (recall@10 -0.3 to -0.7%, +40-60% QPS)");
    }
    if cfg.workers > 0 {
        tracing::info!(
            "--workers {}: dedicated VSEARCH workers per shard enabled; KV ops stay inline",
            cfg.workers
        );
    }
    if cfg.tier_mmap {
        tracing::info!(
            "--tier-mmap: TurboQuant codes persisted to tier.cache.bin and memory-mapped"
        );
    }
    if cfg.graph_mmap {
        tracing::info!(
            "--graph-mmap: graph.vmn opened as MappedFile, Node array reinterpreted from mmap"
        );
    }
    let (graph_pageable, codes_pageable) = target_placement(&cfg);
    tracing::info!(
        "memory profile {}: graph {}, codes {}",
        cfg.memory_profile.name(),
        if graph_pageable { "pageable" } else { "heap" },
        if codes_pageable { "pageable" } else { "heap" },
    );
    if let Some(port) = cfg.metrics_port
        && let Err(msg) = spawn_metrics_exporter(port)
    {
        eprintln!("{msg}");
        std::process::exit(1);
    }
    let data_dir = std::path::Path::new(&cfg.data_dir);
    let (memory, _) =
        skeg_server::memory_on_this_platform(cfg.memory_limit, cfg.memory_reserve, cfg.ingress)
            .map_err(std::io::Error::other)?;
    let server = if cfg.serve {
        tracing::info!(
            "{} serve mode (read-only) on {} over {}, tier {:?}",
            cfg.protocol,
            cfg.addr,
            cfg.data_dir,
            cfg.tier
        );
        Server::bind_serve_governed(
            &cfg.addr,
            data_dir,
            cfg.tier,
            cfg.workers,
            codes_pageable,
            graph_pageable,
            memory,
            cfg.ingress,
        )
        .await?
    } else {
        // The shard count governs fan-out cost, per-shard fold size and the
        // max-of-K tail all at once; the sweep that picks it needs to vary it
        // without recompiling. Default stays the performance-core count.
        let n_shards = cfg
            .shards
            .unwrap_or_else(skeg_platform::num_performance_cores);
        tracing::info!("shards: {n_shards}");
        Server::bind_full_governed(
            &cfg.addr,
            data_dir,
            n_shards,
            cfg.workers,
            codes_pageable,
            graph_pageable,
            cfg.tier,
            memory,
            cfg.ingress,
        )
        .await?
    };
    server
        .shards()
        .set_memory_profile(cfg.memory_profile.name());
    if let Some(settings) = cfg.index_settings.clone() {
        server.shards().set_index_settings(settings);
    }
    #[cfg(feature = "tenant-auth")]
    let server = match cfg.tenant_auth.as_ref() {
        Some(path) => {
            if cfg.tenant_strict {
                tracing::info!("--tenant-auth {path} (strict): anonymous HELLO rejected");
            } else {
                tracing::info!("--tenant-auth {path} (lenient): anonymous HELLO maps to ZERO");
            }
            let open = if cfg.serve {
                skeg_server::tenant_auth::AuthStoreBackend::open_read_only
            } else {
                skeg_server::tenant_auth::AuthStoreBackend::open
            };
            let backend = open(path, cfg.tenant_strict, cfg.admin_tenant.as_deref())?;
            server.with_tenant_backend(backend)
        }
        None => server,
    };
    let l = &cfg.limits;
    let server = server
        .with_admin_channel(cfg.admin_channel.unwrap_or_default())
        .with_max_connections(l.max_connections)
        .with_pre_auth_deadline(std::time::Duration::from_millis(l.pre_auth_deadline_ms))
        .with_pre_auth_limits(l.pre_auth_connections, l.pre_auth_connections_per_source)
        .with_password_queue(
            l.password_waiters,
            l.password_waiters_per_source,
            std::time::Duration::from_millis(l.password_wait_ms),
        );
    // Before readiness is announced: a SIGTERM from then on is an orderly stop.
    let shutdown = skeg_server::arm_shutdown_signal()?;
    print_startup_summary(&server, &cfg).await;
    // Holds the process between readiness and its run loop, so a test can put
    // a signal in that window every time.
    #[cfg(feature = "failpoints")]
    if let Some(ms) = std::env::var("SKEG_TEST_AFTER_READY_DELAY_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
    }
    let run_result = match cfg.protocol {
        Protocol::Resp3 => server.run_resp3_until(shutdown).await,
        Protocol::Native => server.run_until(shutdown).await,
    };
    // After the connections drained and the shards stopped: every search
    // trace has ended by now, or is counted open.
    if let Err(e) = skeg_server::diag_timing::dump_from_env() {
        tracing::warn!("diag-timing: writing the timings failed: {e}");
    }
    #[cfg(feature = "tracing-otlp")]
    skeg_server::tracing_otlp::shutdown();
    run_result?;
    Ok(())
}

/// Parse the compatibility code used only when a legacy registry has no kind.
/// PQ remains parseable for compatibility, but the server refuses an actual
/// legacy PQ open rather than rebuilding and mislabelling its model.
/// - `None` (flag absent): `tq2`, the product tier of record
/// - `int8`: 8-bit symmetric, max recall
/// - `pq` / `pq:M:K`: Product Quantization (default M=128 K=256)
/// - `turboquant-N` where N in {1, 2, 4}: `TurboQuant` data-oblivious tier
///   (`turboquant-1` matches the PQ-128 footprint without k-means training)
///
/// An unknown value is an error: falling back to int8 with a warning
/// would give the operator a tier they did not ask for.
///
/// `Err` is the reason alone, without a source: the same values arrive from
/// `--tier` and from `SKEG_TIER`, and the caller names the one the operator
/// actually used.
fn parse_tier(arg: Option<&str>) -> Result<QuantKind, String> {
    Ok(match arg {
        None => skeg_server::DEFAULT_RW_TIER,
        Some("int8") => QuantKind::Int8,
        Some("pq") => QuantKind::Pq { m: 128, k: 256 },
        Some(s) if s.starts_with("pq:") => {
            let mut parts = s[3..].split(':');
            let m = parts.next().and_then(|x| x.parse().ok());
            let k = parts.next().and_then(|x| x.parse().ok());
            match (m, k, parts.next()) {
                (Some(m), Some(k), None) => QuantKind::Pq { m, k },
                _ => return Err("expected pq:M:K with two integers".to_owned()),
            }
        }
        Some("turboquant-1" | "tq1") => QuantKind::TurboQuant { bits: 1 },
        Some("turboquant-2" | "tq2") => QuantKind::TurboQuant { bits: 2 },
        Some("turboquant-4" | "tq4") => QuantKind::TurboQuant { bits: 4 },
        Some(_) => {
            return Err(
                "expected tq2, int8, pq, pq:M:K, turboquant-1, turboquant-2 or \
                        turboquant-4"
                    .to_owned(),
            );
        }
    })
}

/// The address a client on this host can connect to, and the port, out of the
/// address the listener actually bound.
///
/// A wildcard bind is not a destination: `0.0.0.0` becomes `127.0.0.1` and
/// `::` becomes `::1`, each the loopback of the family that was bound. Any
/// other address is already a destination and is passed through. The host
/// carries no brackets, because every consumer of this - `redis-cli -h`,
/// [`healthcheck`] - wants the bare literal.
fn probe_endpoint(addr: std::net::SocketAddr) -> (String, u16) {
    let host = if addr.ip().is_unspecified() {
        match addr {
            std::net::SocketAddr::V4(_) => "127.0.0.1".to_owned(),
            std::net::SocketAddr::V6(_) => "::1".to_owned(),
        }
    } else {
        addr.ip().to_string()
    };
    (host, addr.port())
}

/// Record the endpoint a health check or a supervisor should probe, when
/// `SKEG_LISTEN_FILE` names a path: `HOST PORT`, one line, space separated.
///
/// It exists because everything else that could be read instead is a guess.
/// `SKEG_ADDR` is not the effective address (`--addr` overrides it, and
/// `--protocol` changes its default), and a container's health check cannot
/// see the flags the entrypoint was given. What the listener bound is known
/// only here, after the bind.
///
/// A path that cannot be written is reported and does not stop the server:
/// the store is open and the port is accepting, which is what the process was
/// started to do.
fn record_listen_endpoint(host: &str, port: u16) {
    let Some(path) = std::env::var_os("SKEG_LISTEN_FILE") else {
        return;
    };
    if let Err(why) = std::fs::write(&path, format!("{host} {port}\n")) {
        tracing::warn!(
            "SKEG_LISTEN_FILE {}: {why}; a health check that reads it will not find this endpoint",
            std::path::Path::new(&path).display()
        );
    }
}

/// Connect to the server this host or container runs and hang up. The shards
/// are open before the listener binds, so a connection means ready.
///
/// The endpoint is the one [`record_listen_endpoint`] wrote. `SKEG_ADDR` is
/// the fallback when there is no such file; a wildcard there is probed on the
/// loopback of its family.
fn healthcheck() -> Result<(), String> {
    use std::net::{TcpStream, ToSocketAddrs};

    let recorded = std::env::var_os("SKEG_LISTEN_FILE")
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|line| {
            let (host, port) = line.trim_end().split_once(' ')?;
            Some((host.to_owned(), port.parse::<u16>().ok()?))
        });
    let (host, port) = match recorded {
        Some(endpoint) => endpoint,
        None => {
            let addr = std::env::var("SKEG_ADDR")
                .map_err(|_| "neither SKEG_LISTEN_FILE nor SKEG_ADDR gives an address")?;
            let (host, port) = addr
                .rsplit_once(':')
                .and_then(|(host, port)| Some((host, port.parse::<u16>().ok()?)))
                .ok_or_else(|| format!("SKEG_ADDR {addr:?} is not HOST:PORT"))?;
            let host = host.trim_start_matches('[').trim_end_matches(']');
            (
                if host.is_empty() { "0.0.0.0" } else { host }.to_owned(),
                port,
            )
        }
    };
    let mut last = "no address".to_owned();
    for addr in (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("{host}:{port}: {e}"))?
    {
        let (host, port) = probe_endpoint(addr);
        let ip = host.parse().expect("an address literal");
        let addr = std::net::SocketAddr::new(ip, port);
        match TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(1)) {
            Ok(_) => return Ok(()),
            Err(e) => last = format!("{addr}: {e}"),
        }
    }
    Err(last)
}

/// Three lines on stdout, for the operator who started the process: what is
/// running and where, what it found in the data directory, and one command to
/// type next.
///
/// On stdout and not through `tracing`: the subscriber is
/// `EnvFilter::from_default_env()`, so with `RUST_LOG` unset - which is how a
/// binary run by hand is configured - an `info!` line is filtered out and the
/// process says nothing at all. These three lines are a product surface, not
/// diagnostics.
///
/// A write that fails is dropped, never propagated: `println!` panics on a
/// broken pipe, and a greeting is not a reason to refuse to serve. `skeg |
/// head -3` and a log reader that exits both close the pipe.
async fn print_startup_summary(server: &Server, cfg: &Config) {
    let bound = server.local_addr().ok();
    let shown = bound.map_or_else(|| cfg.addr.clone(), |a| a.to_string());
    let endpoint = bound.map(probe_endpoint);
    if let Some((host, port)) = endpoint.as_ref() {
        record_listen_endpoint(host, *port);
    }
    let mode = if cfg.serve { ", serve: read-only" } else { "" };
    // What is in the store, not what could be: an empty count is the signal
    // that the data directory is not the one the operator meant. Collected
    // before stdout is locked - that lock is process-global and blocking, and
    // nothing else should wait on this await behind it.
    let store = match server.shards().vindex_list().await {
        Ok(rows) if rows.len() == 1 => "1 index".to_owned(),
        Ok(rows) => format!("{} indexes", rows.len()),
        Err(why) => format!("indexes unreadable ({why})"),
    };
    let tier = cfg
        .tier
        .wire_name()
        .map_or_else(|| format!("{:?}", cfg.tier), std::borrow::ToOwned::to_owned);
    let next = match (cfg.protocol, endpoint) {
        // The endpoint the listener actually bound, not the one that was
        // asked for: a wildcard bind has no destination of its own, and
        // `--addr` may have moved the port the environment named.
        (Protocol::Resp3, Some((host, port))) => {
            // Under strict tenant auth every frame but the login is refused,
            // so the command has to log in ON the connection it then uses:
            // redis-cli sends `HELLO 3 AUTH` when it is given credentials, and
            // `--askpass` prompts for the password instead of taking it from
            // the command line, so nothing here or in a shell history carries
            // a secret. A separate instruction would have authenticated a
            // connection the next command does not use.
            let login = if cfg.tenant_strict {
                "--user <tenant> --askpass "
            } else {
                ""
            };
            format!("next: redis-cli -3 {login}-h {host} -p {port} SKEG.VINDEX.LIST")
        }
        // redis-cli cannot speak the native wire, and a command that fails is
        // worse than none: the clients that can are documented.
        (Protocol::Native, _) => {
            "next: native clients are listed in docs/getting-started.md".to_owned()
        }
        // No bound address to name: the two lines above still hold.
        (Protocol::Resp3, None) => "next: see docs/getting-started.md".to_owned(),
    };
    let mut out = std::io::stdout().lock();
    let mut say = |line: &str| {
        let _ = writeln!(out, "{line}");
    };
    say(&format!(
        "skeg {} listening on {shown} ({}{mode})",
        env!("CARGO_PKG_VERSION"),
        cfg.protocol
    ));
    // How many shards were opened and why: what the store declares when it is
    // read-only, else the setting that decided the count.
    let opened = server.n_shards();
    let how = if cfg.serve {
        match cfg.shards {
            Some(asked) if asked != opened => format!(
                "declared by the store; server.shards.count {asked} is not used in serve mode"
            ),
            _ => "declared by the store".to_owned(),
        }
    } else {
        cfg.shards_source.clone()
    };
    let plural = if opened == 1 { "shard" } else { "shards" };
    say(&format!(
        "data-dir {}: {store}, {opened} {plural} ({how}), legacy index code {tier}",
        cfg.data_dir
    ));
    say(&next);
}

/// Parse a `--mode` / `SKEG_MODE` value into "is this a serve process".
/// `Err` is the reason alone; the caller names the flag or the variable.
fn parse_mode(value: &str) -> Result<bool, String> {
    match value {
        "rw" => Ok(false),
        "serve" => Ok(true),
        _ => Err("expected rw or serve".to_owned()),
    }
}

/// A string environment variable: absent is `None`, and present-but-not-UTF-8
/// is a configuration error.
///
/// `std::env::var` returns `Err` for both, so every caller that treated `Err`
/// as "unset" ran its default over a value the operator did set: on Unix
/// `SKEG_MODE=serve\xff` started a read-write process, and `SKEG_TIER=int8\xff`
/// started tq2. A value that cannot be read is not a default.
fn env_str(name: &str) -> Result<Option<String>, String> {
    match std::env::var_os(name) {
        None => Ok(None),
        Some(raw) => raw
            .into_string()
            .map(Some)
            .map_err(|bad| format!("{name}={}: not valid UTF-8", bad.to_string_lossy())),
    }
}

/// A boolean environment variable: absent or empty is `false`; anything
/// else must be one of the spellings below, or it is a configuration error
/// rather than a silent `false`.
fn env_bool(name: &str) -> Result<bool, String> {
    match env_str(name)?.as_deref() {
        None | Some("" | "0" | "false" | "off" | "no") => Ok(false),
        Some("1" | "true" | "on" | "yes") => Ok(true),
        Some(other) => Err(format!(
            "{name}={other}: expected 1/true/on/yes or 0/false/off/no"
        )),
    }
}

/// The environment's opinion on the schema's `key`: its canonical name,
/// `SKEG_<SECTION>__<KEY>`, then the `legacy` names it replaces. Each one
/// set is parsed, `None` from `parse` being no opinion; two that disagree
/// once parsed are refused, naming both, rather than one taken over the
/// other.
// An agreeing legacy name is taken without a warning: no logger is up while
// the configuration is resolved.
fn env_layer<T: PartialEq>(
    key: &str,
    legacy: &[&str],
    parse: impl Fn(&str, String) -> Result<Option<T>, String>,
) -> Result<Option<T>, String> {
    Ok(env_layer_named(key, legacy, parse)?.map(|(_, v)| v))
}

/// [`env_layer`], with the name the value was read under.
fn env_layer_named<T: PartialEq>(
    key: &str,
    legacy: &[&str],
    parse: impl Fn(&str, String) -> Result<Option<T>, String>,
) -> Result<Option<(String, T)>, String> {
    let canonical = format!("SKEG_{}", key.to_ascii_uppercase().replace('.', "__"));
    let mut seen: Option<(&str, T)> = None;
    for name in std::iter::once(canonical.as_str()).chain(legacy.iter().copied()) {
        let Some(raw) = env_str(name)? else { continue };
        let Some(value) = parse(name, raw)? else {
            continue;
        };
        match &seen {
            Some((first, held)) if *held != value => {
                return Err(format!("{first} and {name} disagree: set one of them"));
            }
            Some(_) => {}
            None => seen = Some((name, value)),
        }
    }
    Ok(seen.map(|(n, v)| (n.to_owned(), v)))
}

/// [`env_bool`]'s spellings for one value: empty is no opinion.
fn parse_env_bool(name: &str, v: String) -> Result<Option<bool>, String> {
    match v.as_str() {
        "" => Ok(None),
        "0" | "false" | "off" | "no" => Ok(Some(false)),
        "1" | "true" | "on" | "yes" => Ok(Some(true)),
        other => Err(format!(
            "{name}={other}: expected 1/true/on/yes or 0/false/off/no"
        )),
    }
}

fn parse_env<T: std::str::FromStr>(name: &str, v: String) -> Result<Option<T>, String> {
    v.parse()
        .map(Some)
        .map_err(|_| format!("{name}={v}: not a valid value"))
}

/// The wire on the listen port.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Protocol {
    /// Redis-compatible RESP2/RESP3: the application API, and the default.
    Resp3,
    /// The binary wire: no authentication, no tenant scoping.
    Native,
}

impl std::fmt::Display for Protocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Resp3 => "resp3",
            Self::Native => "native",
        })
    }
}

impl std::str::FromStr for Protocol {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "resp3" => Ok(Self::Resp3),
            "native" => Ok(Self::Native),
            other => Err(format!(
                "unknown --protocol '{other}': expected resp3 or native"
            )),
        }
    }
}

/// Server configuration: CLI flags override the `SKEG_*` environment vars.
struct Config {
    protocol: Protocol,
    addr: String,
    /// Absolute: resolved once against the working directory.
    data_dir: String,
    /// The layer `data_dir` came from, and the next one it shadows.
    data_dir_source: &'static str,
    data_dir_shadows: Option<String>,
    /// The auto file's revision, when there is one.
    auto_revision: Option<u64>,
    /// Where each applied setting's value came from: `skeg config show`.
    origins: Vec<Origin>,
    /// The listener resolver's answer, with every layer it set aside.
    listeners: Option<skeg_config::listeners::ListenerRequests>,
    serve: bool,
    /// Tier-1 quantisation, applied in both read-write and serve modes.
    tier: QuantKind,
    /// Opt-in early-termination on the Vamana graph walk: trades
    /// 0.3-0.7% recall@10 for +40-60% QPS. Maps to `SKEG_SPEED=1` so
    /// skeg-vector picks it up at first search.
    speed: bool,
    /// Opt-in VSEARCH worker pool.
    /// `0` = inline VSEARCH on the shard thread (default; matches the public
    /// bench numbers). `> 0` creates that many dedicated VSEARCH workers per
    /// shard so KV ops do not queue behind VSEARCH.
    workers: usize,
    /// Opt-in `TurboQuant` tier paging. When set, the `TurboQuant`
    /// `codes` buffer is persisted to `tier.cache.bin` at open and
    /// memory-mapped: the OS page cache can reclaim tier pages under
    /// pressure instead of pushing anonymous memory to swap. `int8` and
    /// `pq` tiers are unaffected for now. Env var `SKEG_TIER_MMAP`.
    tier_mmap: bool,
    /// Opt-in graph paging. When set, `graph.vmn` is opened
    /// as a `MappedFile` and the Node array is reinterpreted directly from
    /// the mmap'd bytes - no per-Node parsing into `Vec<Node>` at open,
    /// and OS page cache can reclaim graph pages under pressure. Combines
    /// with `--tier-mmap` to make the whole disk index paginable.
    /// Env var `SKEG_GRAPH_MMAP`.
    graph_mmap: bool,
    /// Opt-in Prometheus metrics HTTP exporter. When set, a tiny HTTP
    /// server runs on `127.0.0.1:<port>` and serves `/metrics` in the
    /// Prometheus text format from the same telemetry counters that the
    /// RESP3 `STATS` command reads. Only available when the binary is
    /// built with `--features metrics-http`. Env var `SKEG_METRICS_PORT`.
    metrics_port: Option<u16>,
    /// Opt-in to binding a non-loopback `--addr` on a server with no
    /// authentication. See `skeg_server::check_unauthenticated_bind`.
    /// Env var `SKEG_ALLOW_UNAUTHENTICATED_NETWORK`.
    allow_unauthenticated_network: bool,
    /// Path of the `auth.kdb` that turns this into the multi-tenant profile.
    /// The RESP wire only, not the native one. Env var `SKEG_TENANT_AUTH`.
    tenant_auth: Option<String>,
    /// Env var `SKEG_TENANT_STRICT`.
    tenant_strict: bool,
    /// Env var `SKEG_ADMIN_TENANT`.
    admin_tenant: Option<String>,
    /// Who is the operator without a backend; `None` when neither flag nor
    /// env named one (the policy's default). Env var `SKEG_ADMIN_CHANNEL`.
    admin_channel: Option<skeg_server::AdminChannel>,
    /// `server.shards.count` for read-write mode: `None` is `auto`, the
    /// performance-core count. The environment (`SKEG_SERVER__SHARDS__COUNT`,
    /// or `SKEG_SHARDS` as it was before the file had the setting) is over the
    /// file. A store keeps the layout it was written with: a count that
    /// disagrees with it refuses the open.
    shards: Option<usize>,
    /// How `shards` was decided, as the start says it.
    shards_source: String,
    /// Connections, pre-auth and the password queue.
    limits: Limits,
    /// The process budget every query cache draws from, in bytes.
    query_cache_bytes: u64,
    /// `memory.profile`. `tier_mmap` / `graph_mmap` above are what the
    /// operator set; the placement asked of indexes is either of those or
    /// the profile's.
    memory_profile: MemoryProfile,
    /// The file's `index_defaults` and templates; `None` without a file.
    index_settings: Option<skeg_server::index_settings::IndexSettings>,
    /// `memory.limit_bytes` and `memory.reserve_bytes`: `None` is no opinion.
    memory_limit: Option<u64>,
    memory_reserve: Option<u64>,
    /// `memory.ingress_*`.
    ingress: skeg_server::IngressSettings,
    /// Search, maintenance, process and tracing settings, read at start.
    process: ProcessSettings,
}

/// Settings each installed once at start into the component that reads it.
#[derive(Clone, Debug)]
struct ProcessSettings {
    /// `search.deadline_ms`.
    deadline_ms: u64,
    /// `search.speed_window`.
    speed_window: u64,
    /// `maintenance.idle_interval_ms`.
    idle_interval_ms: u64,
    /// `maintenance.fold_concurrency`.
    fold_concurrency: u64,
    /// `maintenance.consolidate_threads`: `None` is `auto`.
    consolidate_threads: Option<u64>,
    /// `maintenance.max_threads`: `None` is `auto`.
    max_threads: Option<u64>,
    /// `maintenance.vacuum_garbage`.
    vacuum_garbage: f64,
    /// `server.max_fds`.
    max_fds: u64,
    /// `server.shutdown_timeout_ms`.
    shutdown_timeout_ms: u64,
    /// `observability.trace_*`.
    otlp: skeg_server::trace_settings::OtlpSettings,
}

/// `maintenance.consolidate_threads`: `auto`, or a count where 0 is no cap.
fn parse_threads(name: &str, v: &str) -> Result<Option<u64>, String> {
    if v == "auto" {
        return Ok(None);
    }
    v.parse::<u64>()
        .ok()
        .filter(|&n| n <= u64::from(u32::MAX))
        .map(Some)
        .ok_or_else(|| format!("{name}={v}: expected auto or a thread count, 0 for no cap"))
}

/// `maintenance.max_threads`: `auto`, or a count of one or more.
fn parse_max_threads(name: &str, v: &str) -> Result<Option<u64>, String> {
    match parse_threads(name, v) {
        Ok(Some(0)) | Err(_) => Err(format!(
            "{name}={v}: expected auto or a thread count of 1 or more"
        )),
        threads => threads,
    }
}

/// `server.shards.count`: `auto`, or a count the engine can run.
fn parse_shard_count(name: &str, v: &str) -> Result<Option<usize>, String> {
    let max = skeg_server::layout_manifest::MAX_SHARDS;
    if v == "auto" {
        return Ok(None);
    }
    v.parse::<usize>()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .map(Some)
        .ok_or_else(|| format!("{name}={v}: expected auto or a shard count from 1 to {max}"))
}

/// The shard count, the environment over the file over `auto`, and how it was
/// decided. An empty variable is no opinion. Two names that disagree refuse
/// the start. The file's own value was checked against the schema when it was
/// read; it is read again here with the same rule.
fn resolve_shards(file: &FileLayer) -> Result<(Option<usize>, String), String> {
    const KEY: &str = "server.shards.count";
    let from_env = env_layer_named(KEY, &["SKEG_SHARDS"], |name, raw| {
        if raw.is_empty() {
            Ok(None)
        } else {
            parse_shard_count(name, &raw).map(Some)
        }
    })?;
    if let Some((name, count)) = from_env {
        let how = count.map_or_else(
            || format!("{name}=auto: the performance-core count"),
            |_| name.clone(),
        );
        return Ok((count, how));
    }
    match file.settings.get(KEY) {
        None => Ok((None, "auto: the performance-core count".to_owned())),
        Some(value) => {
            let raw = match value {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let count = parse_shard_count(KEY, &raw)?;
            let at = file.path.as_deref().unwrap_or("the configuration");
            Ok((count, format!("{KEY} in {at}")))
        }
    }
}

/// A ratio in `0..=1`.
fn parse_ratio(name: &str, v: &str) -> Result<f64, String> {
    v.parse::<f64>()
        .ok()
        .filter(|r| (0.0..=1.0).contains(r))
        .ok_or_else(|| format!("{name}={v}: expected a number from 0 to 1"))
}

impl ProcessSettings {
    /// Each from the environment (canonical name, then the 0.8 one), else the
    /// file, else the default. A value that does not parse, or falls out of
    /// the schema's range, refuses the start.
    fn resolve(file: &FileLayer) -> Result<Self, String> {
        let uint =
            |key: &str, legacy: &str, lo: u64, hi: u64, default: u64| -> Result<u64, String> {
                Ok(uint_setting(key, legacy, lo, hi, file)?.unwrap_or(default))
            };
        let millis = |d: std::time::Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let u32_max = u64::from(u32::MAX);
        let consolidate_threads = match env_layer(
            "maintenance.consolidate_threads",
            &["SKEG_CONSOLIDATE_THREADS"],
            |name, v| {
                if v.is_empty() {
                    Ok(None)
                } else {
                    parse_threads(name, &v).map(Some)
                }
            },
        )? {
            Some(threads) => threads,
            None => match file.settings.get("maintenance.consolidate_threads") {
                Some(serde_json::Value::String(s)) => {
                    parse_threads("maintenance.consolidate_threads", s)?
                }
                Some(v) => v.as_u64(),
                None => None,
            },
        };
        let max_threads = match env_layer("maintenance.max_threads", &[], |name, v| {
            if v.is_empty() {
                Ok(None)
            } else {
                parse_max_threads(name, &v).map(Some)
            }
        })? {
            Some(threads) => threads,
            None => match file.settings.get("maintenance.max_threads") {
                Some(serde_json::Value::String(s)) => {
                    parse_max_threads("maintenance.max_threads", s)?
                }
                Some(v) => v.as_u64(),
                None => None,
            },
        };
        let vacuum_garbage = match env_layer(
            "maintenance.vacuum_garbage",
            &["SKEG_VACUUM_GARBAGE"],
            |name, v| {
                if v.is_empty() {
                    Ok(None)
                } else {
                    parse_ratio(name, &v).map(Some)
                }
            },
        )? {
            Some(r) => r,
            None => file
                .settings
                .get("maintenance.vacuum_garbage")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(f64::from(skeg_vector::DEFAULT_VACUUM_GARBAGE)),
        };
        let text = |_: &str, v: String| Ok(if v.is_empty() { None } else { Some(v) });
        let endpoint = env_layer(
            "observability.trace_otlp_endpoint",
            &["SKEG_TRACE_OTLP_ENDPOINT"],
            text,
        )?
        .or_else(|| file.str("observability.trace_otlp_endpoint"));
        let sample_rate = match env_layer(
            "observability.trace_sample_rate",
            &["SKEG_TRACE_SAMPLE_RATE"],
            |name, v| {
                if v.is_empty() {
                    Ok(None)
                } else {
                    parse_ratio(name, &v).map(Some)
                }
            },
        )? {
            Some(r) => r,
            None => file
                .settings
                .get("observability.trace_sample_rate")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1.0),
        };
        let resource_attrs = match env_layer(
            "observability.trace_resource_attrs",
            &["SKEG_TRACE_RESOURCE_ATTRS"],
            text,
        )? {
            Some(raw) => skeg_server::trace_settings::parse_resource_attrs(&raw),
            None => file
                .settings
                .get("observability.trace_resource_attrs")
                .and_then(serde_json::Value::as_object)
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                        .collect()
                })
                .unwrap_or_default(),
        };
        Ok(Self {
            deadline_ms: uint(
                "search.deadline_ms",
                "SKEG_VSEARCH_DEADLINE_MS",
                1,
                u64::MAX,
                millis(skeg_server::shard::DEFAULT_VSEARCH_DEADLINE),
            )?,
            speed_window: uint(
                "search.speed_window",
                "SKEG_SPEED_WINDOW",
                1,
                u32_max,
                skeg_vector::DEFAULT_SPEED_WINDOW as u64,
            )?,
            idle_interval_ms: uint(
                "maintenance.idle_interval_ms",
                "SKEG_IDLE_MAINT_MS",
                1,
                u64::MAX,
                millis(skeg_server::shard::DEFAULT_IDLE_MAINT_INTERVAL),
            )?,
            fold_concurrency: uint(
                "maintenance.fold_concurrency",
                "SKEG_FOLD_CONCURRENCY",
                1,
                u32_max,
                skeg_server::shard::DEFAULT_FOLD_CONCURRENCY as u64,
            )?,
            consolidate_threads,
            max_threads,
            vacuum_garbage,
            max_fds: uint(
                "server.max_fds",
                "SKEG_MAX_FDS",
                1,
                u32_max,
                skeg_server::DEFAULT_MAX_FDS,
            )?,
            shutdown_timeout_ms: uint(
                "server.shutdown_timeout_ms",
                "SKEG_SHUTDOWN_TIMEOUT_MS",
                1,
                u64::MAX,
                millis(skeg_server::DEFAULT_SHUTDOWN_TIMEOUT),
            )?,
            otlp: skeg_server::trace_settings::OtlpSettings {
                endpoint,
                sample_rate,
                resource_attrs,
            },
        })
    }

    /// Hand each value to the component that reads it, before any of them
    /// does; then read each back from there, for the start's log.
    fn install(&self) -> Result<String, String> {
        use std::time::Duration;
        let held =
            |key: &str, held: &dyn std::fmt::Debug| format!("{key}: {held:?} already in force");
        skeg_server::shard::install_vsearch_deadline(Duration::from_millis(self.deadline_ms))
            .map_err(|h| held("search.deadline_ms", &h))?;
        skeg_vector::install_speed_window(self.speed_window as usize)
            .map_err(|h| held("search.speed_window", &h))?;
        skeg_server::shard::install_idle_maint_interval(Duration::from_millis(
            self.idle_interval_ms,
        ))
        .map_err(|h| held("maintenance.idle_interval_ms", &h))?;
        skeg_server::shard::install_fold_concurrency(self.fold_concurrency as usize)
            .map_err(|h| held("maintenance.fold_concurrency", &h))?;
        skeg_vector::install_consolidate_threads(self.consolidate_threads.map(|n| n as usize))
            .map_err(|h| held("maintenance.consolidate_threads", &h))?;
        skeg_vector::install_max_maintenance_threads(self.max_threads.map(|n| n as usize))
            .map_err(|h| held("maintenance.max_threads", &h))?;
        skeg_vector::install_vacuum_garbage(self.vacuum_garbage as f32)
            .map_err(|h| held("maintenance.vacuum_garbage", &h))?;
        skeg_server::install_max_fds(self.max_fds).map_err(|h| held("server.max_fds", &h))?;
        skeg_server::install_shutdown_timeout(Duration::from_millis(self.shutdown_timeout_ms))
            .map_err(|h| held("server.shutdown_timeout_ms", &h))?;
        Ok(format!(
            "search.deadline_ms={} search.speed_window={} maintenance.idle_interval_ms={} maintenance.fold_concurrency={} \
             maintenance.consolidate_threads={} maintenance.max_threads={} maintenance.vacuum_garbage={} server.max_fds={} server.shutdown_timeout_ms={}",
            skeg_server::shard::vsearch_deadline().as_millis(),
            skeg_vector::speed_window(),
            skeg_server::shard::idle_maint_interval().as_millis(),
            skeg_server::shard::fold_concurrency(),
            skeg_vector::consolidate_threads().map_or("auto".to_owned(), |n| n.to_string()),
            skeg_vector::max_maintenance_threads().map_or("auto".to_owned(), |n| n.to_string()),
            skeg_vector::run_vacuum_debt(),
            skeg_server::max_fds(),
            skeg_server::shutdown_timeout().as_millis(),
        ))
    }
}

/// What the command line said, and nothing else: every flag validated, no
/// default filled in. The environment is consulted afterwards, field by
/// field, only where the flag is absent.
/// The server's options that take a value.
const VALUE_FLAGS: &[&str] = &[
    "--config",
    "--protocol",
    "--addr",
    "--data-dir",
    "--mode",
    "--tier",
    "--workers",
    "--metrics-port",
    "--tenant-auth",
    "--admin-tenant",
    "--admin-channel",
    "--max-connections",
    "--pre-auth-deadline-ms",
    "--password-waiters",
    "--password-waiters-per-source",
    "--password-wait-ms",
    "--pre-auth-connections",
    "--pre-auth-connections-per-source",
    "--query-cache-bytes",
    "--memory-profile",
    "--payload-read-slots",
];

/// The connection, pre-auth and password-queue limits, and the payload read
/// slots: key, flag, legacy environment names, and the range an explicit
/// value must fall in. The ranges that depend on another key are checked
/// once both are resolved.
const LIMIT_KEYS: [(&str, &str, &[&str], u64, u64); 8] = [
    (
        "server.max_connections",
        "--max-connections",
        &["SKEG_MAX_CONNECTIONS"],
        1,
        u32::MAX as u64,
    ),
    (
        "auth.pre_auth_deadline_ms",
        "--pre-auth-deadline-ms",
        &[],
        100,
        600_000,
    ),
    ("auth.password_waiters", "--password-waiters", &[], 1, 4096),
    (
        "auth.password_waiters_per_source",
        "--password-waiters-per-source",
        &[],
        1,
        4096,
    ),
    (
        "auth.password_wait_ms",
        "--password-wait-ms",
        &[],
        0,
        600_000,
    ),
    (
        "listener.pre_auth_connections",
        "--pre-auth-connections",
        &[],
        1,
        u32::MAX as u64,
    ),
    (
        "listener.pre_auth_connections_per_source",
        "--pre-auth-connections-per-source",
        &[],
        1,
        u32::MAX as u64,
    ),
    (
        "search.payload_read_slots",
        "--payload-read-slots",
        &[],
        1,
        1024,
    ),
];

/// The placement asked of disk indexes: the profile's, each component
/// promoted to mapped by its own flag, never demoted by one.
fn target_placement(cfg: &Config) -> (bool, bool) {
    (
        cfg.graph_mmap || cfg.memory_profile.graph_mapped(),
        cfg.tier_mmap || cfg.memory_profile.codes_mapped(),
    )
}

/// `memory.profile`: what disk indexes keep on the heap or mapped, and the
/// query caches' total, as one choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoryProfile {
    Latency,
    Balanced,
    Capacity,
}

impl MemoryProfile {
    fn parse(name: &str, value: &str) -> Result<Self, String> {
        match value {
            "latency" => Ok(Self::Latency),
            "balanced" => Ok(Self::Balanced),
            "capacity" => Ok(Self::Capacity),
            other => Err(format!(
                "{name} {other}: expected latency, balanced or capacity"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Balanced => "balanced",
            Self::Capacity => "capacity",
        }
    }

    fn graph_mapped(self) -> bool {
        !matches!(self, Self::Latency)
    }

    fn codes_mapped(self) -> bool {
        matches!(self, Self::Capacity)
    }

    /// The query caches' total when nobody set one.
    fn query_cache_bytes(self) -> u64 {
        match self {
            Self::Latency => skeg_vector::DEFAULT_QUERY_CACHE_BYTES,
            Self::Balanced => skeg_vector::DEFAULT_QUERY_CACHE_BYTES / 4,
            Self::Capacity => skeg_vector::DEFAULT_QUERY_CACHE_BYTES / 16,
        }
    }
}

/// `memory.profile`: the flag, else the environment (its canonical name,
/// then the 0.8 `SKEG_MEMORY_PROFILE`), else the file, else `latency`. The
/// flag is taken without reading the environment, so a bad variable cannot
/// stop a start that names its profile; a bad effective value refuses it.
fn memory_profile(flag: Option<MemoryProfile>, file: &FileLayer) -> Result<MemoryProfile, String> {
    if let Some(profile) = flag {
        return Ok(profile);
    }
    let parse = |name: &str, v: String| -> Result<Option<MemoryProfile>, String> {
        if v.is_empty() {
            return Ok(None);
        }
        MemoryProfile::parse(name, &v)
            .map(Some)
            .map_err(|_| format!("{name}={v}: expected latency, balanced or capacity"))
    };
    if let Some(profile) = env_layer("memory.profile", &["SKEG_MEMORY_PROFILE"], parse)? {
        return Ok(profile);
    }
    match file.str("memory.profile") {
        Some(v) => MemoryProfile::parse("memory.profile", &v),
        None => Ok(MemoryProfile::Latency),
    }
}

/// `memory.query_cache_bytes`: the flag, else the environment (its canonical
/// name, `SKEG_QUERY_CACHE_BYTES`, or the 0.8 `SKEG_RERANK_CACHE_MB` read as a
/// total in mebibytes, not one per segment), else the file, else the default.
/// Zero disables the caches.
fn query_cache_bytes(
    flag: Option<u64>,
    file: &FileLayer,
    profile: MemoryProfile,
) -> Result<u64, String> {
    if let Some(bytes) = flag {
        return Ok(bytes);
    }
    let parse = |name: &str, v: String| -> Result<Option<u64>, String> {
        let n: u64 = v
            .parse()
            .map_err(|_| format!("{name}={v}: not a byte count"))?;
        if name == "SKEG_RERANK_CACHE_MB" {
            return n
                .checked_mul(1 << 20)
                .map(Some)
                .ok_or_else(|| format!("{name}={v}: more bytes than a u64 holds"));
        }
        Ok(Some(n))
    };
    if let Some(bytes) = env_layer(
        "memory.query_cache_bytes",
        &["SKEG_QUERY_CACHE_BYTES", "SKEG_RERANK_CACHE_MB"],
        parse,
    )? {
        return Ok(bytes);
    }
    Ok(file
        .uint("memory.query_cache_bytes")
        .unwrap_or(profile.query_cache_bytes()))
}

/// A number setting in `lo..=hi`: the environment (its canonical name, then
/// the 0.8 `legacy` one), else the file, else no opinion. A value that does
/// not parse, or falls outside the range, refuses the start: read as absent, a
/// bad limit would leave the process with no ceiling at all.
fn uint_setting(
    key: &str,
    legacy: &str,
    lo: u64,
    hi: u64,
    file: &FileLayer,
) -> Result<Option<u64>, String> {
    let parse = |name: &str, v: String| -> Result<Option<u64>, String> {
        if v.is_empty() {
            return Ok(None);
        }
        let n: u64 = v
            .parse()
            .map_err(|_| format!("{name}={v}: not a whole number"))?;
        if n < lo {
            return Err(format!("{name}={v}: {key} is at least {lo}"));
        }
        if n > hi {
            return Err(format!("{name}={v}: {key} is at most {hi}"));
        }
        Ok(Some(n))
    };
    // The file's value is checked against the schema's range when it loads.
    Ok(env_layer(key, &[legacy], parse)?.or_else(|| file.uint(key)))
}

/// The limits as resolved, and the keys whose value was derived.
#[derive(Clone, Debug, Default)]
struct Limits {
    max_connections: usize,
    pre_auth_deadline_ms: u64,
    password_waiters: usize,
    password_waiters_per_source: usize,
    password_wait_ms: u64,
    pre_auth_connections: usize,
    pre_auth_connections_per_source: usize,
    payload_read_slots: usize,
    /// Derived keys, each with the keys it was derived from.
    derived: Vec<(&'static str, &'static str)>,
}

impl Limits {
    /// Each key's explicit value, from the highest layer with an opinion
    /// (flag, environment, file; never the auto file), checked against its
    /// own range; then the absent ones derived, and every explicit value
    /// checked against the ones it depends on, derived or not.
    fn resolve(
        flags: &std::collections::HashMap<&'static str, u64>,
        file: &FileLayer,
    ) -> Result<Self, String> {
        let mut given: std::collections::HashMap<&'static str, u64> =
            std::collections::HashMap::new();
        for (key, flag, legacy, lo, hi) in LIMIT_KEYS {
            let (value, at) = match flags.get(key) {
                Some(v) => (*v, format!("flag {flag}")),
                None => match env_layer_named(key, legacy, parse_env::<u64>)? {
                    Some((name, v)) => (v, format!("env {name}")),
                    None => match file.uint(key) {
                        Some(v) => (v, "the configuration file".to_owned()),
                        None => continue,
                    },
                },
            };
            if !(lo..=hi).contains(&value) {
                return Err(format!("{key}: {value} ({at}) is outside {lo}..={hi}"));
            }
            given.insert(key, value);
        }
        let mut derived = Vec::new();
        let mut take = |key: &'static str, from: &'static str, default: u64| -> u64 {
            given.get(key).copied().unwrap_or_else(|| {
                derived.push((key, from));
                default
            })
        };
        let max_connections = take(
            "server.max_connections",
            "",
            skeg_server::DEFAULT_MAX_CONNECTIONS as u64,
        );
        let deadline = take(
            "auth.pre_auth_deadline_ms",
            "",
            skeg_server::DEFAULT_PRE_AUTH_DEADLINE.as_millis() as u64,
        );
        let waiters = take(
            "auth.password_waiters",
            "",
            skeg_server::DEFAULT_PASSWORD_WAITERS as u64,
        );
        let waiters_per_source = take(
            "auth.password_waiters_per_source",
            "auth.password_waiters",
            skeg_server::derived_password_waiters_per_source(waiters as usize) as u64,
        );
        let wait = take(
            "auth.password_wait_ms",
            "auth.pre_auth_deadline_ms",
            skeg_server::derived_password_wait(std::time::Duration::from_millis(deadline))
                .as_millis() as u64,
        );
        let pre_auth = take(
            "listener.pre_auth_connections",
            "server.max_connections",
            skeg_server::derived_pre_auth_connections(max_connections as usize) as u64,
        );
        let pre_auth_per_source = take(
            "listener.pre_auth_connections_per_source",
            "listener.pre_auth_connections",
            skeg_server::derived_pre_auth_connections_per_source(pre_auth as usize) as u64,
        );
        let payload_read_slots = take(
            "search.payload_read_slots",
            "",
            skeg_server::shard::DEFAULT_PAYLOAD_READ_SLOTS as u64,
        );
        if skeg_server::valid_max_connections(max_connections as usize).is_none() {
            return Err(format!(
                "server.max_connections: {max_connections} is more than this platform can hold"
            ));
        }
        for (key, value, bound, of) in [
            (
                "auth.password_waiters_per_source",
                waiters_per_source,
                waiters,
                "auth.password_waiters",
            ),
            (
                "auth.password_wait_ms",
                wait,
                deadline,
                "auth.pre_auth_deadline_ms",
            ),
            (
                "listener.pre_auth_connections",
                pre_auth,
                max_connections,
                "server.max_connections",
            ),
            (
                "listener.pre_auth_connections_per_source",
                pre_auth_per_source,
                pre_auth,
                "listener.pre_auth_connections",
            ),
        ] {
            if value > bound {
                return Err(format!(
                    "{key}: {value} is more than {of} ({bound}); set them so they agree"
                ));
            }
        }
        // Default entries carry no dependency: only the derived ones are kept.
        derived.retain(|(_, from)| !from.is_empty());
        Ok(Self {
            max_connections: max_connections as usize,
            pre_auth_deadline_ms: deadline,
            password_waiters: waiters as usize,
            password_waiters_per_source: waiters_per_source as usize,
            password_wait_ms: wait,
            pre_auth_connections: pre_auth as usize,
            pre_auth_connections_per_source: pre_auth_per_source as usize,
            payload_read_slots: payload_read_slots as usize,
            derived,
        })
    }
}

#[derive(Default, Clone)]
struct Cli {
    config: Option<String>,
    protocol: Option<Protocol>,
    addr: Option<String>,
    data_dir: Option<String>,
    serve: Option<bool>,
    tier: Option<QuantKind>,
    speed: bool,
    workers: Option<usize>,
    tier_mmap: bool,
    graph_mmap: bool,
    metrics_port: Option<u16>,
    allow_unauthenticated_network: bool,
    tenant_auth: Option<String>,
    tenant_strict: bool,
    admin_tenant: Option<String>,
    admin_channel: Option<skeg_server::AdminChannel>,
    /// The limits' flags by key, as given.
    limits: std::collections::HashMap<&'static str, u64>,
    query_cache_bytes: Option<u64>,
    memory_profile: Option<MemoryProfile>,
}

impl Cli {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut cli = Self::default();
        let mut given = std::collections::HashSet::new();
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                // Value options: the value is the next argument and must
                // not be a flag itself.
                flag if VALUE_FLAGS.contains(&flag) => {
                    let value = value_of(args, i)?;
                    // Neither of two values is the operator's: refused, not
                    // the last one taken.
                    if !given.insert(flag) {
                        return Err(format!("{flag} given twice: pass it once"));
                    }
                    match flag {
                        "--config" => cli.config = Some(value.to_owned()),
                        "--protocol" => cli.protocol = Some(value.parse()?),
                        "--addr" => cli.addr = Some(value.to_owned()),
                        "--data-dir" => cli.data_dir = Some(value.to_owned()),
                        "--mode" => {
                            cli.serve = Some(
                                parse_mode(value)
                                    .map_err(|why| format!("--mode {value}: {why}"))?,
                            );
                        }
                        "--tier" => {
                            cli.tier = Some(
                                parse_tier(Some(value))
                                    .map_err(|why| format!("--tier {value}: {why}"))?,
                            );
                        }
                        "--workers" => {
                            cli.workers = Some(
                                value
                                    .parse()
                                    .map_err(|_| format!("--workers {value}: not a count"))?,
                            );
                        }
                        "--metrics-port" => {
                            cli.metrics_port = Some(
                                value
                                    .parse()
                                    .map_err(|_| format!("--metrics-port {value}: not a port"))?,
                            );
                        }
                        "--tenant-auth" => cli.tenant_auth = Some(value.to_owned()),
                        "--admin-tenant" => cli.admin_tenant = Some(value.to_owned()),
                        "--admin-channel" => {
                            cli.admin_channel = Some(
                                value
                                    .parse()
                                    .map_err(|why| format!("--admin-channel: {why}"))?,
                            );
                        }
                        "--memory-profile" => {
                            cli.memory_profile =
                                Some(MemoryProfile::parse("--memory-profile", value)?);
                        }
                        "--query-cache-bytes" => {
                            cli.query_cache_bytes = Some(value.parse().map_err(|_| {
                                format!("--query-cache-bytes {value}: not a byte count")
                            })?);
                        }
                        limit => {
                            let (key, ..) = LIMIT_KEYS
                                .iter()
                                .find(|k| k.1 == limit)
                                .expect("listed above");
                            let n = value
                                .parse()
                                .map_err(|_| format!("{limit} {value}: not a count ({key})"))?;
                            cli.limits.insert(key, n);
                        }
                    }
                    i += 2;
                }
                "--speed" => {
                    cli.speed = true;
                    i += 1;
                }
                "--tier-mmap" => {
                    cli.tier_mmap = true;
                    i += 1;
                }
                "--graph-mmap" => {
                    cli.graph_mmap = true;
                    i += 1;
                }
                "--allow-unauthenticated-network" => {
                    cli.allow_unauthenticated_network = true;
                    i += 1;
                }
                "--tenant-strict" => {
                    cli.tenant_strict = true;
                    i += 1;
                }
                other => return Err(format!("unknown flag {other}; see --help")),
            }
        }
        Ok(cli)
    }
}

impl Config {
    /// Three phases. The command line is parsed and validated first, into
    /// `Cli`, with nothing defaulted. Then each field takes its flag if
    /// given, else its environment variable, validated only then, else its
    /// default: a bad SKEG_* value is an error only where no flag replaces
    /// it, which is what "flags override the environment" means. Last, the
    /// combinations that mean nothing are refused. `Err` is a configuration
    /// error the caller turns into an exit before the store is opened or a
    /// socket bound.
    ///
    /// A parser that skips what it does not understand would run
    /// `--protcol native` as RESP3, `--tenant-strict` without
    /// `--tenant-auth` as lenient and `--metrics-port nope` with no
    /// exporter, and let `--addr` with no value swallow the next flag.
    /// None of that is a default.
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        Self::resolve(args, false)
    }

    /// [`parse`](Self::parse), the one resolution the server and `skeg config`
    /// share. `no_config` leaves `SKEG_CONFIG` unread, as `config check
    /// --no-config` asks.
    fn resolve(args: impl Iterator<Item = String>, no_config: bool) -> Result<Self, String> {
        let args: Vec<String> = args.collect();
        let cli = Cli::parse(&args)?;
        let given = cli.clone();
        if no_config && cli.config.is_some() {
            return Err("--no-config and --config: pass one".to_owned());
        }
        let file = match cli.config.clone() {
            Some(path) => FileLayer::load(&path, "--config")?,
            None if no_config => FileLayer::default(),
            None => match env_str("SKEG_CONFIG")? {
                Some(path) => FileLayer::load(&path, "SKEG_CONFIG")?,
                None => FileLayer::default(),
            },
        };
        let file_alone = file.clone();

        // `data_dir` alone, first: the auto file lives in it, so it has no
        // say. The value is chosen as every other field is, a lower layer
        // read only when no higher one has an opinion, so a variable a flag
        // replaces cannot refuse the start; it is made absolute once. What it
        // shadows is a diagnostic only, read without failing.
        let (raw, data_dir_source) = match cli.data_dir.clone() {
            Some(d) => (d, "flag"),
            None => match env_layer("server.data_dir", &["SKEG_DATA_DIR"], |_, v| Ok(Some(v)))? {
                Some(d) => (d, "env"),
                None => match file.str("server.data_dir") {
                    Some(d) => (d, "file"),
                    None => ("./data".to_owned(), "default"),
                },
            },
        };
        let data_dir = std::path::absolute(&raw)
            .map_err(|e| format!("data_dir {raw}: {e}"))?
            .into_os_string()
            .into_string()
            .map_err(|p| format!("data_dir {}: not valid UTF-8", p.to_string_lossy()))?;
        let env_shadow = || {
            ["SKEG_SERVER__DATA_DIR", "SKEG_DATA_DIR"]
                .iter()
                .find_map(std::env::var_os)
                .map(|v| format!("{:?} (env)", v))
        };
        let data_dir_shadows = match data_dir_source {
            "flag" => env_shadow()
                .or_else(|| file.str("server.data_dir").map(|d| format!("{d:?} (file)"))),
            "env" => file.str("server.data_dir").map(|d| format!("{d:?} (file)")),
            _ => None,
        };
        // The one auto file of that directory, between the user file and
        // the environment.
        let (auto_settings, auto_revision) = auto_layer(std::path::Path::new(&data_dir))?;
        let auto_alone = auto_settings.clone();
        let file = file.under(auto_settings);
        let (shards, shards_source) = resolve_shards(&file)?;

        // Protocol, address and metrics port through the one listener
        // resolver: protocol first, the default address derived from it
        // only when no layer names one, an explicit address never rewritten.
        let listeners = listener_requests(&cli, &file_alone, &auto_alone)?;
        let protocol = match listeners.protocol.effective.value {
            skeg_config::listeners::Protocol::Resp3 => Protocol::Resp3,
            skeg_config::listeners::Protocol::Native => Protocol::Native,
        };
        let addr = listeners.address.effective.value.to_string();
        let text = |_: &str, v: String| Ok(Some(v));
        let tenant_auth = match cli.tenant_auth {
            Some(path) => Some(path),
            None => env_layer("auth.tenant_auth", &["SKEG_TENANT_AUTH"], text)?
                .or_else(|| file.str("auth.tenant_auth")),
        };
        let admin_tenant = match cli.admin_tenant {
            Some(name) => Some(name),
            None => env_layer("auth.admin_tenant", &["SKEG_ADMIN_TENANT"], text)?
                .or_else(|| file.str("auth.admin_tenant")),
        };
        let admin_channel = match cli.admin_channel {
            Some(channel) => Some(channel),
            None => match env_layer("auth.admin_channel", &["SKEG_ADMIN_CHANNEL"], |name, v| {
                v.parse().map(Some).map_err(|why| format!("{name}: {why}"))
            })? {
                Some(c) => Some(c),
                None => match file.str("auth.admin_channel") {
                    Some(v) => Some(
                        v.parse()
                            .map_err(|why| format!("auth.admin_channel: {why}"))?,
                    ),
                    None => None,
                },
            },
        };
        // A flag can only say true; an environment variable that is set says
        // either; only then does the file, whose false is as explicit.
        let flag_env_or_file = |flag: bool, name: &str, key: &str| -> Result<bool, String> {
            if flag {
                return Ok(true);
            }
            if let Some(v) = env_layer(key, &[name], parse_env_bool)? {
                return Ok(v);
            }
            Ok(file.bool(key).unwrap_or(false))
        };
        let profile = memory_profile(cli.memory_profile, &file)?;
        let cfg = Self {
            protocol,
            addr,
            data_dir,
            data_dir_source,
            data_dir_shadows,
            auto_revision,
            origins: Vec::new(),
            listeners: None,
            serve: match cli.serve {
                Some(v) => v,
                None => match env_layer("server.mode", &["SKEG_MODE"], |name, v| {
                    parse_mode(&v)
                        .map(Some)
                        .map_err(|why| format!("{name}={v}: {why}"))
                })? {
                    Some(v) => v,
                    None => match file.str("server.mode") {
                        Some(v) => parse_mode(&v).map_err(|why| format!("server.mode: {why}"))?,
                        None => false,
                    },
                },
            },
            // The documented default, the same one `--tier` with no value
            // would pick: the field must not start from a different tier.
            tier: match cli.tier {
                Some(t) => t,
                None => match env_str("SKEG_TIER")? {
                    Some(v) => {
                        parse_tier(Some(&v)).map_err(|why| format!("SKEG_TIER={v}: {why}"))?
                    }
                    None => parse_tier(None)?,
                },
            },
            speed: flag_env_or_file(cli.speed, "SKEG_SPEED", "search.speed")?,
            workers: match cli.workers {
                Some(n) => n,
                None => match env_layer("server.workers", &["SKEG_WORKERS"], parse_env)? {
                    Some(n) => n,
                    None => file
                        .uint("server.workers")
                        .map_or(Ok(0), usize::try_from)
                        .map_err(|_| "server.workers: too large".to_owned())?,
                },
            },
            tier_mmap: flag_env_or_file(cli.tier_mmap, "SKEG_TIER_MMAP", "storage.tier_mmap")?,
            graph_mmap: flag_env_or_file(cli.graph_mmap, "SKEG_GRAPH_MMAP", "storage.graph_mmap")?,
            metrics_port: listeners.metrics_port.effective.value,
            // Not a file setting: a bind policy override stays on the command
            // line or in the environment of the process that takes the risk.
            allow_unauthenticated_network: cli.allow_unauthenticated_network
                || env_bool("SKEG_ALLOW_UNAUTHENTICATED_NETWORK")?,
            tenant_auth,
            tenant_strict: flag_env_or_file(
                cli.tenant_strict,
                "SKEG_TENANT_STRICT",
                "auth.tenant_strict",
            )?,
            admin_tenant,
            admin_channel,
            shards,
            shards_source,
            limits: Limits::resolve(&cli.limits, &file)?,
            query_cache_bytes: query_cache_bytes(cli.query_cache_bytes, &file, profile)?,
            memory_profile: profile,
            index_settings: file.index.clone(),
            memory_limit: uint_setting(
                "memory.limit_bytes",
                "SKEG_MEMORY_LIMIT_BYTES",
                1,
                u64::MAX,
                &file,
            )?,
            memory_reserve: uint_setting(
                "memory.reserve_bytes",
                "SKEG_MEMORY_RESERVE_BYTES",
                0,
                u64::MAX,
                &file,
            )?,
            ingress: skeg_server::IngressSettings {
                fraction_percent: uint_setting(
                    "memory.ingress_fraction",
                    "SKEG_INGRESS_FRACTION",
                    1,
                    100,
                    &file,
                )?,
                budget_bytes: uint_setting(
                    "memory.ingress_budget_bytes",
                    "SKEG_INGRESS_BUDGET_BYTES",
                    skeg_server::ingress::FLOOR_BYTES,
                    u64::MAX,
                    &file,
                )?,
                stall_ms: uint_setting(
                    "memory.ingress_stall_ms",
                    "SKEG_INGRESS_STALL_MS",
                    0,
                    u64::MAX,
                    &file,
                )?,
            },
            process: ProcessSettings::resolve(&file)?,
        };
        // The reserve the governor will hold, named or not.
        let held = cfg.memory_limit.map(|limit| {
            (
                limit,
                skeg_server::memory::effective_reserve(cfg.memory_reserve, Some(limit)),
            )
        });
        if let Some((limit, reserve)) = held
            && reserve >= limit
        {
            return Err(format!(
                "memory.reserve_bytes {reserve} is not below memory.limit_bytes {limit}"
            ));
        }
        // The schema's two rules on one file, over whichever layers named them.
        if cfg.ingress.fraction_percent.is_some() && cfg.ingress.budget_bytes.is_some() {
            return Err(
                "memory.ingress_fraction and memory.ingress_budget_bytes are mutually exclusive"
                    .to_owned(),
            );
        }
        if let (Some((limit, reserve)), Some(budget)) = (held, cfg.ingress.budget_bytes)
            && budget > limit - reserve
        {
            return Err(format!(
                "memory.ingress_budget_bytes {budget} exceeds available memory: {limit} less {reserve}"
            ));
        }

        // The engine reads this diagnostic build knob when maintenance makes
        // a graph. Validate it at startup too: an enormous value sizes one
        // candidate list per in-flight build point and must not reach an
        // allocator hours after an otherwise successful start.
        if let Some(raw) = env_str("SKEG_L_BUILD")? {
            let value = raw
                .parse::<usize>()
                .map_err(|_| format!("SKEG_L_BUILD={raw}: not a count"))?;
            if !(1..=skeg_vector::MAX_L_BUILD).contains(&value) {
                return Err(format!(
                    "SKEG_L_BUILD={raw}: expected 1..={}",
                    skeg_vector::MAX_L_BUILD
                ));
            }
        }

        // The native wire has no authentication step and does not scope
        // keys by tenant, so no tenant flag can be honoured on it; checked
        // first so the refusal names the wire.
        if cfg.protocol == Protocol::Native {
            for (set, name) in [
                (cfg.tenant_auth.is_some(), "--tenant-auth"),
                (cfg.tenant_strict, "--tenant-strict"),
                (cfg.admin_tenant.is_some(), "--admin-tenant"),
            ] {
                if set {
                    return Err(format!(
                        "{name} needs the RESP3 wire: --protocol native has no authentication \
                         step and does not scope keys by tenant"
                    ));
                }
            }
        }
        // Combinations that mean nothing are refused, not defaulted: a
        // strict flag without an auth store is the dangerous typo, a lenient
        // server where a strict one was meant.
        // With a backend its admin is the operator; a local channel beside it
        // would be a second operator the backend does not know.
        if cfg.admin_channel.is_some() && cfg.tenant_auth.is_some() {
            return Err(
                "--admin-channel is for a server without --tenant-auth: with one, its admin \
                        tenant is the operator"
                    .to_owned(),
            );
        }
        if cfg.tenant_auth.is_none() {
            if cfg.tenant_strict {
                return Err("--tenant-strict needs --tenant-auth <auth.kdb>".to_owned());
            }
            if cfg.admin_tenant.is_some() {
                return Err("--admin-tenant needs --tenant-auth <auth.kdb>".to_owned());
            }
        }
        let mut cfg = cfg;
        let auto_label = cfg.auto_revision.map(|r| {
            format!(
                "auto:{}#rev{r}",
                std::path::Path::new(&cfg.data_dir)
                    .join(AUTO_FILE)
                    .display()
            )
        });
        cfg.listeners = Some(listeners);
        cfg.origins = origins(
            &cfg,
            &given,
            &file_alone,
            &auto_alone,
            auto_label.as_deref(),
        );
        Ok(cfg)
    }
}

/// The settings a configuration file gives, by schema path: validated by
/// `skeg-config`, and only the ones the file holds. The file is the lowest
/// layer above the defaults: a flag or an environment variable replaces it.
#[derive(Default, Clone)]
struct FileLayer {
    settings: serde_json::Map<String, serde_json::Value>,
    /// Its `index_defaults` and templates, read whether it gave them or not.
    index: Option<skeg_server::index_settings::IndexSettings>,
    /// The file it was read from.
    path: Option<String>,
}

/// The file's settings this build applies. A file that holds any other one,
/// designed in the schema but not yet applied here, is refused rather than
/// ignored or applied process-wide in place of a per-index scope.
const FILE_APPLIED: &[&str] = &[
    "server.max_connections",
    "auth.pre_auth_deadline_ms",
    "auth.password_waiters",
    "auth.password_waiters_per_source",
    "auth.password_wait_ms",
    "listener.pre_auth_connections",
    "listener.pre_auth_connections_per_source",
    "search.payload_read_slots",
    "server.protocol",
    "server.addr",
    "server.data_dir",
    "server.mode",
    "server.shards.count",
    "server.workers",
    "auth.tenant_auth",
    "auth.tenant_strict",
    "auth.admin_tenant",
    "auth.admin_channel",
    "storage.tier_mmap",
    "storage.graph_mmap",
    "search.speed",
    "observability.metrics_port",
    "memory.query_cache_bytes",
    "memory.profile",
    "memory.limit_bytes",
    "memory.reserve_bytes",
    "memory.ingress_fraction",
    "memory.ingress_budget_bytes",
    "memory.ingress_stall_ms",
    "search.deadline_ms",
    "search.speed_window",
    "maintenance.idle_interval_ms",
    "maintenance.fold_concurrency",
    "maintenance.consolidate_threads",
    "maintenance.max_threads",
    "maintenance.vacuum_garbage",
    "server.max_fds",
    "server.shutdown_timeout_ms",
    "observability.trace_otlp_endpoint",
    "observability.trace_sample_rate",
    "observability.trace_resource_attrs",
];

impl FileLayer {
    fn load(path: &str, whence: &str) -> Result<Self, String> {
        let checked = skeg_config::checker::check_file(std::path::Path::new(path))
            .map_err(|e| format!("{whence} {path}: {e}"))?;
        let index = skeg_server::index_settings::IndexSettings::from_checked(
            &checked["index_defaults"],
            &checked["templates"],
        )
        .map_err(|e| format!("{whence} {path}: {e}"))?;
        // The checker's process map holds every setting, defaults included;
        // its sources say which the file gave.
        let given = |key: &String| checked["sources"][key.as_str()] == "file";
        let settings: serde_json::Map<_, _> = checked["process"]
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(k, _)| given(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if let Some(key) = settings
            .keys()
            .find(|k| !FILE_APPLIED.contains(&k.as_str()))
        {
            return Err(format!(
                "{whence} {path}: {key} is not applied by this build"
            ));
        }
        Ok(Self {
            settings,
            index: Some(index),
            path: Some(path.to_owned()),
        })
    }

    fn str(&self, key: &str) -> Option<String> {
        self.settings
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    }

    /// This layer with `auto`'s settings over it.
    fn under(mut self, auto: serde_json::Map<String, serde_json::Value>) -> Self {
        self.settings.extend(auto);
        self
    }

    fn bool(&self, key: &str) -> Option<bool> {
        self.settings.get(key).and_then(serde_json::Value::as_bool)
    }

    fn uint(&self, key: &str) -> Option<u64> {
        self.settings.get(key).and_then(serde_json::Value::as_u64)
    }
}

/// A typed opinion and where it was read.
type Opinion<T> = Option<(String, T)>;

/// One setting's layers, highest first. Below a layer with an opinion a
/// layer is read as a diagnostic only: one that does not parse is left out
/// rather than refuse the start. Where it is the value, its refusal holds.
fn layered<T>(
    flag: Opinion<T>,
    env: impl FnOnce() -> Result<Opinion<T>, String>,
    auto: impl FnOnce() -> Result<Opinion<T>, String>,
    file: impl FnOnce() -> Result<Opinion<T>, String>,
) -> Result<skeg_config::layers::Layers<T>, String> {
    use skeg_config::layers::{Candidate, Layers};
    let mut decided = flag.is_some();
    let mut read = |r: Result<Opinion<T>, String>| -> Result<Option<Candidate<T>>, String> {
        match r {
            Ok(o) => {
                decided |= o.is_some();
                Ok(o.map(|(location, value)| Candidate {
                    value,
                    location: Some(location),
                }))
            }
            Err(_) if decided => Ok(None),
            Err(e) => Err(e),
        }
    };
    let command_line = flag.map(|(location, value)| Candidate {
        value,
        location: Some(location),
    });
    let environment = read(env())?;
    let automatic = read(auto())?;
    let file = read(file())?;
    Ok(Layers {
        file,
        automatic,
        environment,
        command_line,
    })
}

/// An address as every layer must give it: a numeric socket address,
/// `IP:PORT` with the port in 0..=65535 and IPv6 in brackets. No name is
/// resolved, so no DNS is asked.
fn socket(source: &str, raw: &str) -> Result<std::net::SocketAddr, String> {
    raw.parse().map_err(|_| {
        format!("{source} {raw}: expected IP:port, with port 0..=65535; IPv6 uses [address]:port")
    })
}

/// The protocol, address and metrics port the server listens on, from the
/// command line, the environment, the auto file and the user file.
fn listener_requests(
    cli: &Cli,
    file: &FileLayer,
    auto: &serde_json::Map<String, serde_json::Value>,
) -> Result<skeg_config::listeners::ListenerRequests, String> {
    use skeg_config::listeners::{
        ListenerDefaults, ListenerLayers, Protocol as P, resolve_listeners,
    };
    let to_p = |p: Protocol| match p {
        Protocol::Resp3 => P::Resp3,
        Protocol::Native => P::Native,
    };
    let file_at = |key: &str| {
        file.settings.get(key).map(|v| {
            (
                format!("file:{}", file.path.as_deref().unwrap_or("")),
                v.clone(),
            )
        })
    };
    let auto_at = |key: &str| auto.get(key).map(|v| ("auto".to_owned(), v.clone()));
    let protocol_of = |(at, v): (String, serde_json::Value)| -> Result<(String, P), String> {
        let p: Protocol = v
            .as_str()
            .ok_or_else(|| format!("{at} server.protocol: expected a string"))?
            .parse()?;
        Ok((at, to_p(p)))
    };
    let protocol = layered(
        cli.protocol
            .map(|p| ("flag:--protocol".to_owned(), to_p(p))),
        || {
            Ok(
                env_layer_named("server.protocol", &["SKEG_PROTOCOL"], |_, v| {
                    v.parse::<Protocol>().map(Some)
                })?
                .map(|(n, p)| (format!("env:{n}"), to_p(p))),
            )
        },
        || auto_at("server.protocol").map(protocol_of).transpose(),
        || file_at("server.protocol").map(protocol_of).transpose(),
    )?;
    let defaults = ListenerDefaults {
        protocol: P::Resp3,
        resp3: "127.0.0.1:6379".parse().expect("a socket address"),
        native: "127.0.0.1:7379".parse().expect("a socket address"),
    };
    // The RESP-only name for the address is read under RESP3 alone, so the
    // protocol is settled before the address's layers are read.
    let resolved_protocol = skeg_config::layers::resolve(defaults.protocol, protocol.clone(), true)
        .map_err(|e| format!("server.protocol: {e:?}"))?
        .effective
        .value;
    let addr_names: &[&str] = match resolved_protocol {
        P::Resp3 => &["SKEG_ADDR", "SKEG_RESP3_ADDR"],
        P::Native => &["SKEG_ADDR"],
    };
    let address = layered(
        cli.addr
            .as_deref()
            .map(|a| socket("--addr", a).map(|s| ("flag:--addr".to_owned(), s)))
            .transpose()?,
        || {
            Ok(env_layer_named("server.addr", addr_names, |name, v| {
                socket(name, &v).map(Some)
            })?
            .map(|(n, s)| (format!("env:{n}"), s)))
        },
        // Never from the auto file: auto_layer refuses it there.
        || Ok(None),
        || {
            file_at("server.addr")
                .map(|(at, v)| socket(&at, v.as_str().unwrap_or_default()).map(|s| (at, s)))
                .transpose()
        },
    )?;
    let port_of = |(at, v): (String, serde_json::Value)| -> Result<(String, u16), String> {
        let p = v
            .as_u64()
            .and_then(|p| u16::try_from(p).ok())
            .ok_or_else(|| format!("{at} observability.metrics_port: not a port"))?;
        Ok((at, p))
    };
    let metrics_port = layered(
        cli.metrics_port
            .map(|p| ("flag:--metrics-port".to_owned(), p)),
        || {
            Ok(env_layer_named(
                "observability.metrics_port",
                &["SKEG_METRICS_PORT"],
                parse_env,
            )?
            .map(|(n, p)| (format!("env:{n}"), p)))
        },
        || {
            auto_at("observability.metrics_port")
                .map(port_of)
                .transpose()
        },
        || {
            file_at("observability.metrics_port")
                .map(port_of)
                .transpose()
        },
    )?;
    resolve_listeners(
        defaults,
        ListenerLayers {
            protocol,
            address,
            metrics_port,
        },
    )
    .map_err(|e| format!("listeners: {e:?}"))
}

/// What this build cannot serve, refused before any bind by the server and by
/// `config check` alike: a build never degrades in silence, to single-tenant
/// or to a server without the alarms it was asked for.
fn unsupported_by_this_build(cfg: &Config) -> Result<(), String> {
    #[cfg(not(feature = "tenant-auth"))]
    if cfg.tenant_auth.is_some() || cfg.tenant_strict || cfg.admin_tenant.is_some() {
        return Err(
            "this build has no tenant-auth support: --tenant-auth / --tenant-strict / \
                    --admin-tenant are not available. Rebuild with the `tenant-auth` feature."
                .to_owned(),
        );
    }
    #[cfg(not(feature = "tracing-otlp"))]
    if cfg
        .process
        .otlp
        .endpoint
        .as_deref()
        .is_some_and(|e| !e.is_empty())
    {
        return Err("observability.trace_otlp_endpoint: this build has no `tracing-otlp` feature; rebuild with it, \
                    or unset the endpoint"
            .to_owned());
    }
    #[cfg(not(feature = "metrics-http"))]
    if let Some(port) = cfg.metrics_port {
        return Err(format!(
            "--metrics-port {port}: this build has no `metrics-http` feature; rebuild with it, \
             or drop the flag and read STATS over RESP3"
        ));
    }
    let _ = cfg;
    Ok(())
}

/// Whether binding `cfg.addr` exposes an unauthenticated server: the same
/// decision for the server, which then exits 1, and `config check`. No name
/// is resolved: the address is numeric.
fn exposure(cfg: &Config) -> Result<bool, String> {
    // Only `--tenant-auth --tenant-strict` makes a bind authenticated:
    // lenient mode maps an anonymous HELLO to tenant ZERO, which is the same
    // unauthenticated engine the single profile serves.
    if cfg.tenant_auth.is_none() || !cfg.tenant_strict {
        return skeg_server::check_unauthenticated_bind(
            &cfg.addr,
            cfg.allow_unauthenticated_network,
        );
    }
    Ok(false)
}

/// One applied setting: its effective value and every layer that has an
/// opinion on it, highest first, each with its raw value. The first is where
/// the value came from; none means the default.
#[derive(Debug, Clone)]
struct Origin {
    key: &'static str,
    value: serde_json::Value,
    chain: Vec<(String, String)>,
    /// The key its value was derived from, when no layer gave one.
    derived_from: Option<&'static str>,
}

impl Origin {
    fn source(&self) -> &str {
        match (self.chain.first(), self.derived_from) {
            (Some((s, _)), _) => s.as_str(),
            (None, Some(_)) => "derived",
            (None, None) => "default",
        }
    }
}

/// The layers' opinions on every applied setting, read as a diagnostic:
/// nothing here can refuse what the resolution accepted.
fn origins(
    cfg: &Config,
    cli: &Cli,
    file: &FileLayer,
    auto: &serde_json::Map<String, serde_json::Value>,
    auto_label: Option<&str>,
) -> Vec<Origin> {
    use serde_json::{Value, json};
    let opt = |v: &Option<String>| v.clone().map_or(Value::Null, Value::from);
    let channel = |c: Option<skeg_server::AdminChannel>| match c {
        Some(skeg_server::AdminChannel::None) => json!("none"),
        Some(skeg_server::AdminChannel::Loopback) => json!("loopback"),
        None => Value::Null,
    };
    let yes = |b: bool| b.then(|| "true".to_owned());
    let p = &cfg.process;
    let redact = skeg_server::trace_settings::redact_endpoint;
    // key, flag, the flag's raw value, legacy env names, whether resolution
    // takes an empty variable as no opinion, effective
    type Row<'a> = (
        &'static str,
        &'a str,
        Option<String>,
        &'a [&'a str],
        bool,
        Value,
    );
    let addr_legacy: &[&str] = match cfg.protocol {
        Protocol::Resp3 => &["SKEG_ADDR", "SKEG_RESP3_ADDR"],
        Protocol::Native => &["SKEG_ADDR"],
    };
    let rows: Vec<Row> = vec![
        (
            "server.protocol",
            "--protocol",
            cli.protocol.map(|p| p.to_string()),
            &["SKEG_PROTOCOL"],
            false,
            json!(cfg.protocol.to_string()),
        ),
        (
            "server.addr",
            "--addr",
            cli.addr.clone(),
            addr_legacy,
            false,
            json!(cfg.addr),
        ),
        (
            "server.data_dir",
            "--data-dir",
            cli.data_dir.clone(),
            &["SKEG_DATA_DIR"],
            false,
            json!(cfg.data_dir),
        ),
        (
            "server.mode",
            "--mode",
            cli.serve.map(|s| if s { "serve" } else { "rw" }.to_owned()),
            &["SKEG_MODE"],
            false,
            json!(if cfg.serve { "serve" } else { "rw" }),
        ),
        (
            "server.shards.count",
            "",
            None,
            &["SKEG_SHARDS"],
            true,
            json!(
                cfg.shards
                    .unwrap_or_else(skeg_platform::num_performance_cores)
            ),
        ),
        (
            "server.workers",
            "--workers",
            cli.workers.map(|w| w.to_string()),
            &["SKEG_WORKERS"],
            false,
            json!(cfg.workers),
        ),
        (
            "auth.tenant_auth",
            "--tenant-auth",
            cli.tenant_auth.clone(),
            &["SKEG_TENANT_AUTH"],
            false,
            opt(&cfg.tenant_auth),
        ),
        (
            "auth.tenant_strict",
            "--tenant-strict",
            yes(cli.tenant_strict),
            &["SKEG_TENANT_STRICT"],
            true,
            json!(cfg.tenant_strict),
        ),
        (
            "auth.admin_tenant",
            "--admin-tenant",
            cli.admin_tenant.clone(),
            &["SKEG_ADMIN_TENANT"],
            false,
            opt(&cfg.admin_tenant),
        ),
        (
            "auth.admin_channel",
            "--admin-channel",
            cli.admin_channel
                .map(|c| channel(Some(c)).as_str().unwrap_or_default().to_owned()),
            &["SKEG_ADMIN_CHANNEL"],
            false,
            channel(cfg.admin_channel),
        ),
        (
            "storage.tier_mmap",
            "--tier-mmap",
            yes(cli.tier_mmap),
            &["SKEG_TIER_MMAP"],
            true,
            json!(cfg.tier_mmap),
        ),
        (
            "storage.graph_mmap",
            "--graph-mmap",
            yes(cli.graph_mmap),
            &["SKEG_GRAPH_MMAP"],
            true,
            json!(cfg.graph_mmap),
        ),
        (
            "search.speed",
            "--speed",
            yes(cli.speed),
            &["SKEG_SPEED"],
            true,
            json!(cfg.speed),
        ),
        (
            "observability.metrics_port",
            "--metrics-port",
            cli.metrics_port.map(|p| p.to_string()),
            &["SKEG_METRICS_PORT"],
            false,
            cfg.metrics_port.map_or(Value::Null, Value::from),
        ),
        (
            "memory.query_cache_bytes",
            "--query-cache-bytes",
            cli.query_cache_bytes.map(|b| b.to_string()),
            &["SKEG_QUERY_CACHE_BYTES", "SKEG_RERANK_CACHE_MB"],
            false,
            json!(cfg.query_cache_bytes),
        ),
        (
            "memory.profile",
            "--memory-profile",
            cli.memory_profile.map(|p| p.name().to_owned()),
            &["SKEG_MEMORY_PROFILE"],
            true,
            json!(cfg.memory_profile.name()),
        ),
        (
            "memory.limit_bytes",
            "",
            None,
            &["SKEG_MEMORY_LIMIT_BYTES"],
            true,
            json!(cfg.memory_limit),
        ),
        (
            "memory.reserve_bytes",
            "",
            None,
            &["SKEG_MEMORY_RESERVE_BYTES"],
            true,
            json!(cfg.memory_reserve),
        ),
        (
            "memory.ingress_fraction",
            "",
            None,
            &["SKEG_INGRESS_FRACTION"],
            true,
            json!(cfg.ingress.fraction_percent),
        ),
        (
            "memory.ingress_budget_bytes",
            "",
            None,
            &["SKEG_INGRESS_BUDGET_BYTES"],
            true,
            json!(cfg.ingress.budget_bytes),
        ),
        (
            "memory.ingress_stall_ms",
            "",
            None,
            &["SKEG_INGRESS_STALL_MS"],
            true,
            json!(cfg.ingress.stall_ms),
        ),
        (
            "search.deadline_ms",
            "",
            None,
            &["SKEG_VSEARCH_DEADLINE_MS"],
            true,
            json!(p.deadline_ms),
        ),
        (
            "search.speed_window",
            "",
            None,
            &["SKEG_SPEED_WINDOW"],
            true,
            json!(p.speed_window),
        ),
        (
            "maintenance.idle_interval_ms",
            "",
            None,
            &["SKEG_IDLE_MAINT_MS"],
            true,
            json!(p.idle_interval_ms),
        ),
        (
            "maintenance.fold_concurrency",
            "",
            None,
            &["SKEG_FOLD_CONCURRENCY"],
            true,
            json!(p.fold_concurrency),
        ),
        (
            "maintenance.consolidate_threads",
            "",
            None,
            &["SKEG_CONSOLIDATE_THREADS"],
            true,
            p.consolidate_threads.map_or(json!("auto"), |n| json!(n)),
        ),
        (
            "maintenance.max_threads",
            "",
            None,
            &[],
            true,
            p.max_threads.map_or(json!("auto"), |n| json!(n)),
        ),
        (
            "maintenance.vacuum_garbage",
            "",
            None,
            &["SKEG_VACUUM_GARBAGE"],
            true,
            json!(p.vacuum_garbage),
        ),
        (
            "server.max_fds",
            "",
            None,
            &["SKEG_MAX_FDS"],
            true,
            json!(p.max_fds),
        ),
        (
            "server.shutdown_timeout_ms",
            "",
            None,
            &["SKEG_SHUTDOWN_TIMEOUT_MS"],
            true,
            json!(p.shutdown_timeout_ms),
        ),
        (
            "observability.trace_otlp_endpoint",
            "",
            None,
            &["SKEG_TRACE_OTLP_ENDPOINT"],
            true,
            p.otlp
                .endpoint
                .as_deref()
                .map_or(Value::Null, |e| json!(redact(e))),
        ),
        (
            "observability.trace_sample_rate",
            "",
            None,
            &["SKEG_TRACE_SAMPLE_RATE"],
            true,
            json!(p.otlp.sample_rate),
        ),
        (
            "observability.trace_resource_attrs",
            "",
            None,
            &["SKEG_TRACE_RESOURCE_ATTRS"],
            true,
            Value::Object(
                p.otlp
                    .resource_attrs
                    .iter()
                    .map(|(k, v)| (k.clone(), json!(v)))
                    .collect(),
            ),
        ),
    ];
    let l = &cfg.limits;
    let mut rows = rows;
    for (key, flag, legacy, value) in [
        (
            "server.max_connections",
            "--max-connections",
            &["SKEG_MAX_CONNECTIONS"][..],
            l.max_connections as u64,
        ),
        (
            "auth.pre_auth_deadline_ms",
            "--pre-auth-deadline-ms",
            &[][..],
            l.pre_auth_deadline_ms,
        ),
        (
            "auth.password_waiters",
            "--password-waiters",
            &[][..],
            l.password_waiters as u64,
        ),
        (
            "auth.password_waiters_per_source",
            "--password-waiters-per-source",
            &[][..],
            l.password_waiters_per_source as u64,
        ),
        (
            "auth.password_wait_ms",
            "--password-wait-ms",
            &[][..],
            l.password_wait_ms,
        ),
        (
            "listener.pre_auth_connections",
            "--pre-auth-connections",
            &[][..],
            l.pre_auth_connections as u64,
        ),
        (
            "listener.pre_auth_connections_per_source",
            "--pre-auth-connections-per-source",
            &[][..],
            l.pre_auth_connections_per_source as u64,
        ),
        (
            "search.payload_read_slots",
            "--payload-read-slots",
            &[][..],
            l.payload_read_slots as u64,
        ),
    ] {
        rows.push((
            key,
            flag,
            cli.limits.get(key).map(u64::to_string),
            legacy,
            false,
            json!(value),
        ));
    }
    rows.into_iter()
        .map(|(key, flag, flag_raw, legacy, blank_is_none, value)| {
            let mut chain = Vec::new();
            if let Some(raw) = flag_raw {
                chain.push((format!("flag:{flag}"), raw));
            }
            let canonical = format!("SKEG_{}", key.to_ascii_uppercase().replace('.', "__"));
            for name in std::iter::once(canonical.as_str()).chain(legacy.iter().copied()) {
                if let Some(raw) =
                    std::env::var_os(name).filter(|v| !(blank_is_none && v.is_empty()))
                {
                    chain.push((format!("env:{name}"), raw.to_string_lossy().into_owned()));
                }
            }
            // The auto file has no say on data_dir.
            if key != "server.data_dir"
                && let (Some(label), Some(v)) = (auto_label, auto.get(key))
            {
                chain.push((label.to_owned(), v.to_string()));
            }
            if let (Some(path), Some(v)) = (&file.path, file.settings.get(key)) {
                chain.push((format!("file:{path}"), v.to_string()));
            }
            // The build's default is the last opinion under every other; a
            // setting no layer names takes it as its value, with no chain.
            let default = skeg_config::schema::SETTINGS
                .iter()
                .find(|s| s.path == key)
                .map_or("null", |s| s.default);
            let value = if value.is_null() {
                serde_json::from_str(default).unwrap_or(Value::Null)
            } else {
                value
            };
            if !chain.is_empty() {
                chain.push(("default".to_owned(), default.to_owned()));
            }
            let derived_from = cfg
                .limits
                .derived
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, from)| *from);
            Origin {
                key,
                value,
                chain,
                derived_from,
            }
        })
        .map(|o| match (&cfg.listeners, o.key) {
            (Some(l), "server.protocol") => listener_origin(
                o,
                &l.protocol,
                |p| format!("{p:?}").to_ascii_lowercase(),
                auto_label,
            ),
            (Some(l), "server.addr") => {
                listener_origin(o, &l.address, std::string::ToString::to_string, auto_label)
            }
            (Some(l), "observability.metrics_port") => listener_origin(
                o,
                &l.metrics_port,
                |p| p.map_or("null".to_owned(), |p| p.to_string()),
                auto_label,
            ),
            // A budget replaces the fraction: its default is not in force.
            (_, "memory.ingress_fraction") if cfg.ingress.budget_bytes.is_some() => Origin {
                value: Value::Null,
                ..o
            },
            // An endpoint may carry credentials: no layer's raw value is shown.
            (_, "observability.trace_otlp_endpoint") => Origin {
                chain: o
                    .chain
                    .iter()
                    .map(|(at, raw)| (at.clone(), redact(raw)))
                    .collect(),
                ..o
            },
            _ => o,
        })
        .collect()
}

/// A listener setting's chain as its resolver gave it: the effective
/// opinion, then every one it set aside, highest first, down to the build's
/// default.
fn listener_origin<T>(
    o: Origin,
    r: &skeg_config::layers::Resolved<T>,
    raw: impl Fn(&T) -> String,
    auto_label: Option<&str>,
) -> Origin {
    use skeg_config::layers::{Layer, Sourced};
    let label = |s: &Sourced<T>| match (s.origin.layer, s.origin.location.as_deref()) {
        (Layer::BuiltIn, _) => "default".to_owned(),
        (Layer::Automatic, _) => auto_label.unwrap_or("auto").to_owned(),
        (_, Some(at)) => at.to_owned(),
        (_, None) => format!("{:?}", s.origin.layer),
    };
    let mut chain = Vec::new();
    if r.effective.origin.layer != Layer::BuiltIn {
        chain.push((label(&r.effective), raw(&r.effective.value)));
        let mut lower: Vec<_> = r.shadowed.iter().collect();
        lower.reverse();
        chain.extend(lower.into_iter().map(|s| (label(s), raw(&s.value))));
    }
    Origin { chain, ..o }
}

const CONFIG_HELP: &str = "\
skeg config: the server's configuration, resolved as the server would resolve
it, offline and read-only: no store opened, no socket, nothing written.

USAGE:
    skeg config check [--config P | --no-config] [server options] [--format text|json]
    skeg config show  [--config P | --no-config] [server options] [--format text|json]
                      [--sources] [key ...]

check   0 valid, 2 invalid; prints the resolved data_dir, its source and the
        auto file's revision.
show    0, 2; every applied setting with its value, its source and the value
        it shadows (--sources: every layer that has an opinion). Keys name
        settings, e.g. server.workers.

Server options are those of `skeg --help`; the environment is read as the
server reads it. --strict, --require-portable and --format yaml|toml are not
supported by this build.
";

/// `skeg config <check|show>`: exit code.
fn config_main(args: &[String]) -> i32 {
    let unsupported = |what: &str| {
        eprintln!("skeg config: {what} is not supported by this build");
        2
    };
    let sub = match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            print!("{CONFIG_HELP}");
            return 0;
        }
        Some(s @ ("check" | "show")) => s,
        Some(other) => {
            eprintln!("skeg config: unknown subcommand {other}: check or show");
            return 2;
        }
        None => {
            eprintln!(
                "skeg config: a subcommand is needed: check or show (see skeg config --help)"
            );
            return 2;
        }
    };
    let (mut json, mut no_config, mut sources) = (false, false, false);
    let (mut server, mut keys) = (Vec::new(), Vec::new());
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print!("{CONFIG_HELP}");
                return 0;
            }
            "--format" => {
                match args.get(i + 1).map(String::as_str) {
                    Some("text") => json = false,
                    Some("json") => json = true,
                    Some(f @ ("yaml" | "toml")) => return unsupported(&format!("--format {f}")),
                    other => {
                        eprintln!(
                            "skeg config: --format {}: text or json",
                            other.unwrap_or("")
                        );
                        return 2;
                    }
                }
                i += 2;
                continue;
            }
            "--strict" | "--require-portable" => return unsupported(a),
            "--no-config" => no_config = true,
            "--sources" if sub == "show" => sources = true,
            flag if VALUE_FLAGS.contains(&flag) => {
                server.push(a.to_owned());
                if let Some(v) = args.get(i + 1) {
                    server.push(v.clone());
                }
                i += 2;
                continue;
            }
            flag if flag.starts_with('-') => server.push(a.to_owned()),
            key if sub == "show" => keys.push(key.to_owned()),
            other => {
                eprintln!("skeg config check: unexpected argument {other}");
                return 2;
            }
        }
        i += 1;
    }
    let cfg = match Config::resolve(server.into_iter(), no_config) {
        Ok(cfg) => cfg,
        Err(msg) => {
            if json {
                println!("{}", serde_json::json!({ "valid": false, "error": msg }));
            } else {
                eprintln!("{msg}");
            }
            return 2;
        }
    };
    let data_dir = cfg
        .origins
        .iter()
        .find(|o| o.key == "server.data_dir")
        .expect("data_dir is applied");
    if sub == "check" {
        // The server's own refusals before a bind: what this build cannot
        // serve, then the exposure of a numeric address; no port is tried.
        // Then what the start asks of this platform: the configuration may be
        // sound and this host still leave it too little.
        let checked = unsupported_by_this_build(&cfg)
            .and_then(|()| exposure(&cfg).map(drop))
            .and_then(|()| {
                skeg_server::memory_on_this_platform(
                    cfg.memory_limit,
                    cfg.memory_reserve,
                    cfg.ingress,
                )
            });
        let cap = match checked {
            Ok((_, cap)) => cap,
            Err(msg) => {
                if json {
                    println!("{}", serde_json::json!({ "valid": false, "error": msg }));
                } else {
                    eprintln!("{msg}");
                }
                return 2;
            }
        };
        if json {
            println!(
                "{}",
                serde_json::json!({ "valid": true, "data_dir": cfg.data_dir, "source": data_dir.source(), "auto_revision": cfg.auto_revision, "ingress_cap_bytes": cap.bytes(), "ingress_state": cap.state_name() })
            );
        } else {
            println!("valid");
            println!("data_dir {} ({})", cfg.data_dir, data_dir.source());
            println!(
                "ingress cap {} bytes ({}), on this platform now",
                cap.bytes(),
                cap.state_name()
            );
            if let Some(r) = cfg.auto_revision {
                println!("auto file revision {r}");
            }
        }
        return 0;
    }
    if let Some(unknown) = keys
        .iter()
        .find(|k| !cfg.origins.iter().any(|o| o.key == k.as_str()))
    {
        eprintln!("skeg config show: {unknown} is not a setting this build applies");
        return 2;
    }
    let shown: Vec<&Origin> = cfg
        .origins
        .iter()
        .filter(|o| keys.is_empty() || keys.iter().any(|k| k == o.key))
        .collect();
    if json {
        let settings: serde_json::Map<String, serde_json::Value> = shown
            .iter()
            .map(|o| {
                let shadows: Vec<_> = o.chain.iter().skip(1).map(|(s, r)| serde_json::json!({ "source": s, "raw": r })).collect();
                let mut entry = serde_json::json!({ "value": o.value, "source": o.source(), "shadows": shadows });
                if let Some(from) = o.derived_from {
                    entry["derived_from"] = serde_json::json!(from);
                }
                (o.key.to_owned(), entry)
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({ "data_dir": cfg.data_dir, "auto_revision": cfg.auto_revision, "settings": settings })
        );
    } else {
        for o in shown {
            match o.derived_from {
                Some(from) if o.chain.is_empty() => {
                    println!("{} = {} (derived from {from})", o.key, o.value)
                }
                _ => println!("{} = {} ({})", o.key, o.value, o.source()),
            }
            let lower = o.chain.iter().skip(1);
            for (s, r) in lower.take(if sources { usize::MAX } else { 1 }) {
                println!("    shadows {r} ({s})");
            }
        }
    }
    0
}

/// The auto file, in the resolved data directory.
const AUTO_FILE: &str = "skeg.auto.json";
/// Settings an auto file may hold in this build: static, not security, and
/// applied here. `SET ... AT RESTART` is what writes them.
const AUTO_APPLIED: &[&str] = &[
    "server.protocol",
    "server.mode",
    "server.workers",
    "storage.tier_mmap",
    "storage.graph_mmap",
    "search.speed",
    "observability.metrics_port",
];
/// Never from the auto file: who listens, where the store is, who is admin,
/// and how much an unauthenticated client may hold.
const SECURITY: &[&str] = &[
    "server.max_connections",
    "auth.pre_auth_deadline_ms",
    "auth.password_waiters",
    "auth.password_waiters_per_source",
    "auth.password_wait_ms",
    "listener.pre_auth_connections",
    "listener.pre_auth_connections_per_source",
    "server.addr",
    "server.data_dir",
    "auth.tenant_auth",
    "auth.tenant_strict",
    "auth.admin_tenant",
    "auth.admin_channel",
];

/// `<data_dir>/skeg.auto.json`'s settings and revision: none when the
/// directory or the file is absent (a leftover `.tmp` is never read). The
/// file must be opened beneath the directory without a link, be the process
/// user's own with mode exactly 0600, be JSON within the loader's limits with
/// no key twice and exactly the auto file's fields, and hold only settings in
/// [`AUTO_APPLIED`]; anything else refuses the start, naming the file. Any
/// JSON of that shape is read: canonical bytes are the writer's to produce.
fn auto_layer(
    data_dir: &std::path::Path,
) -> Result<(serde_json::Map<String, serde_json::Value>, Option<u64>), String> {
    let path = data_dir.join(AUTO_FILE);
    let at = |why: String| format!("auto file {}: {why}", path.display());
    let file = match skeg_platform::Dir::open(data_dir)
        .and_then(|d| d.open_beneath(std::path::Path::new(AUTO_FILE)))
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((serde_json::Map::new(), None));
        }
        Err(e) => return Err(at(format!("cannot open it without following a link: {e}"))),
    };
    let bytes =
        skeg_config::files::read_checked(file, skeg_config::files::auto_file_policy).map_err(at)?;
    let doc = skeg_config::json::decode(&bytes)
        .map_err(|e| at(format!("not JSON within the loader's limits: {e}")))?;
    let root = doc
        .as_object()
        .ok_or_else(|| at("not a JSON object".into()))?;
    const FIELDS: [&str; 6] = ["_note", "format", "meta", "revision", "settings", "version"];
    if let Some(extra) = root.keys().find(|k| !FIELDS.contains(&k.as_str())) {
        return Err(at(format!("unknown field {extra}")));
    }
    if root.get("format").and_then(serde_json::Value::as_str) != Some("skeg-auto") {
        return Err(at("format: expected \"skeg-auto\"".into()));
    }
    if root.get("version").and_then(serde_json::Value::as_u64) != Some(1) {
        return Err(at("version: expected 1".into()));
    }
    let revision = root
        .get("revision")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| at("revision: expected an unsigned integer".into()))?;
    if !root.get("meta").is_some_and(serde_json::Value::is_object)
        || !root.get("_note").is_some_and(serde_json::Value::is_string)
    {
        return Err(at("meta and _note are required".into()));
    }
    let settings = root
        .get("settings")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| at("settings: expected an object".into()))?;
    let mut nested = serde_json::json!({ "version": 1 });
    for (key, value) in settings {
        if SECURITY.contains(&key.as_str()) {
            return Err(at(format!(
                "{key} is a security setting, never taken from the auto file"
            )));
        }
        if !AUTO_APPLIED.contains(&key.as_str()) {
            return Err(at(format!(
                "{key} is not a setting the auto file may hold in this build"
            )));
        }
        let mut node = &mut nested;
        let parts: Vec<&str> = key.split('.').collect();
        for p in &parts[..parts.len() - 1] {
            node = node
                .as_object_mut()
                .expect("built as objects")
                .entry(*p)
                .or_insert_with(|| serde_json::json!({}));
        }
        node.as_object_mut()
            .expect("built as objects")
            .insert(parts[parts.len() - 1].to_owned(), value.clone());
    }
    skeg_config::schema::validate_process(&nested).map_err(at)?;
    Ok((settings.clone(), Some(revision)))
}

/// The value of the option at `i`: the next argument, which must exist and
/// must not be a flag, or the option ate the flag that followed it.
fn value_of(args: &[String], i: usize) -> Result<&str, String> {
    match args.get(i + 1).map(String::as_str) {
        Some(v) if !v.starts_with("--") => Ok(v),
        _ => Err(format!("{} needs a value", args[i])),
    }
}

#[cfg(test)]
mod purge_tests {
    #[test]
    fn jemalloc_accepts_the_purge_of_every_arena() {
        assert!(super::purge_freed_pages());
    }
}
