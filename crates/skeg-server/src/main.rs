#![deny(unsafe_code)]

//! skeg: the one server executable. It speaks the RESP3 wire by default and
//! the native binary wire with `--protocol native`; exports Prometheus
//! metrics on either; serves the single-tenant profile with no tenant flags
//! and the authenticated multi-tenant profile with `--tenant-auth`.
//!
//! Until 0.8.0 there were two binaries with disjoint capabilities: the RESP3
//! one could authenticate but had no metrics exporter, the native one had
//! metrics and no authentication, and the two disagreed on defaults in
//! silence (the tier, measured). One main, one config, one set of defaults.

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
    unsafe { &*c"background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0".as_ptr() },
);

const HELP: &str = concat!(
    "\
skeg ",
    env!("CARGO_PKG_VERSION"),
    "

USAGE:
    skeg [OPTIONS]

OPTIONS:
    --protocol <WIRE>      'resp3' (default; Redis-compatible, use redis-cli,
                             redis-py, etc.) or 'native' (the binary wire).
                             Env: SKEG_PROTOCOL.
    --addr <HOST:PORT>     Listen address. Default 127.0.0.1:6379 under resp3,
                             127.0.0.1:7379 under native. Env: SKEG_ADDR
                             (SKEG_RESP3_ADDR is still read under resp3).
    --data-dir <PATH>      Data directory. Default ./data. Env: SKEG_DATA_DIR.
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

ENV:      SKEG_SHARDS=<N> overrides the shard count (default: performance cores).
WIRES:    resp3 is the application API. native v1 supports f32, int8, binary;
          native v2 adds tq1, tq2, tq4 after NativeHello.
DOCS:     https://github.com/skegdb/skeg
"
);

/// Build the tracing subscriber and (when the `tracing-otlp` feature
/// is on AND `SKEG_TRACE_OTLP_ENDPOINT` is set) chain the OTLP span
/// exporter on top. The fmt layer always emits to stdout via the env
/// filter from `RUST_LOG`.
fn init_tracing() -> Result<(), Box<dyn std::error::Error>> {
    let env_filter = EnvFilter::from_default_env();
    let fmt_layer = tracing_subscriber::fmt::layer();

    #[cfg(feature = "tracing-otlp")]
    {
        let otlp_layer = skeg_server::tracing_otlp::install()?;
        tracing_subscriber::registry()
            .with(env_filter)
            .with(fmt_layer)
            .with(otlp_layer)
            .init();
    }
    #[cfg(not(feature = "tracing-otlp"))]
    {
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
                match v.to_str().and_then(|v| v.parse::<u64>().ok()).filter(|b| *b > 0) {
                    Some(b) => budget = Some(b),
                    None => {
                        eprintln!("{usage}");
                        return 2;
                    }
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
        let (None, None, None, Some(to), Some(auth), Some(quotas)) = (from, prefixed, budget, to, auth, quotas) else {
            eprintln!("{usage}");
            return 2;
        };
        return declare_main(&to, skeg_server::conversion_marker::Security { auth, quotas });
    }
    let (Some(from), Some(to)) = (from, to) else {
        eprintln!("{usage}");
        return 2;
    };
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
                    eprintln!("keys decided by a declaration: {n}, declared the tenant's their prefix names")
                }
                (_, n) => eprintln!("keys decided by a declaration: {n}, declared the anonymous subject's, whole"),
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
            eprintln!("not enough memory: {refused}; give a larger --memory-budget, or convert on a larger machine");
        }
        skeg_server::convert::Outcome::Failed => {}
    }
    eprintln!(
        "source: {}",
        match &report.source {
            skeg_server::convert::SourceCheck::NotTaken => "not verified (never digested)".to_owned(),
            skeg_server::convert::SourceCheck::Unchanged => "unchanged".to_owned(),
            skeg_server::convert::SourceCheck::Changed(changed) => format!(
                "CHANGED while it was held: the second digest differs from the first, in {}",
                changed
                    .iter()
                    .map(|(p, c)| format!("{} ({})", p.display(), match c {
                        skeg_server::convert::Change::Added => "added",
                        skeg_server::convert::Change::Removed => "removed",
                        skeg_server::convert::Change::Modified => "modified",
                    }))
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
            if *marked { " (marked CONVERTING)" } else { " (NOT known to be marked CONVERTING: remove it by hand)" }
        ),
        skeg_server::convert::DestinationState::Marked { path, certified } => eprintln!(
            "destination: {} - left marked CONVERTING; no server opens it{}",
            path.display(),
            if *certified { "" } else { " (its publication was not made durable)" }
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
            eprintln!("skeg convert: {} in {}", skeg_server::convert::headline(DeclareReached::Certified), to.display());
            eprintln!("authentication: {} -> {}", show(&done.before.auth), show(&done.after.auth));
            eprintln!("quotas: {} -> {}", show(&done.before.quotas), show(&done.after.quotas));
            for f in &done.files {
                eprintln!("checked {}: {} (device {}, inode {})", f.what, f.path.display(), f.identity.0, f.identity.1);
            }
            if done.removed_leftover {
                eprintln!("removed CONVERTED.tmp left by an earlier update that was not published");
            }
            eprintln!("state: {}", reached(DeclareReached::Certified));
            0
        }
        Err(e) => {
            eprintln!("skeg convert: {} in {}: {}", skeg_server::convert::headline(e.reached), to.display(), e.error);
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
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", HELP);
        return Ok(());
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("skeg {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    init_tracing()?;

    let cfg = match Config::parse(args.into_iter()) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    #[cfg(not(feature = "tenant-auth"))]
    if cfg.tenant_auth.is_some() || cfg.tenant_strict || cfg.admin_tenant.is_some() {
        // Never degrade to single-tenant in silence: a build without the
        // adapter cannot serve the profile these flags ask for.
        eprintln!(
            "this build has no tenant-auth support: --tenant-auth / --tenant-strict / \
             --admin-tenant are not available. Rebuild with the `tenant-auth` feature."
        );
        std::process::exit(1);
    }
    // Tenant flags on the native wire are refused in Config::parse, before
    // any bind, and again in the library for consumers that drive it
    // directly. A deployment whose authentication depends on which flag was
    // typed is the failure release_surface.rs describes.
    // Only `--tenant-auth --tenant-strict` makes a bind authenticated: lenient
    // mode maps an anonymous HELLO to tenant ZERO, which is the same
    // unauthenticated engine the single profile serves.
    if cfg.tenant_auth.is_none() || !cfg.tenant_strict {
        match skeg_server::check_unauthenticated_bind(&cfg.addr, cfg.allow_unauthenticated_network)
        {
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
    if let Some(port) = cfg.metrics_port
        && let Err(msg) = spawn_metrics_exporter(port)
    {
        eprintln!("{msg}");
        std::process::exit(1);
    }
    let data_dir = std::path::Path::new(&cfg.data_dir);
    let server = if cfg.serve {
        tracing::info!(
            "{} serve mode (read-only) on {} over {}, tier {:?}",
            cfg.protocol,
            cfg.addr,
            cfg.data_dir,
            cfg.tier
        );
        Server::bind_serve_full_mmap(
            &cfg.addr,
            data_dir,
            cfg.tier,
            cfg.workers,
            cfg.tier_mmap,
            cfg.graph_mmap,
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
        Server::bind_full_mmap(
            &cfg.addr,
            data_dir,
            n_shards,
            cfg.workers,
            cfg.tier_mmap,
            cfg.graph_mmap,
            cfg.tier,
        )
        .await?
    };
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
    let server = server.with_admin_channel(cfg.admin_channel.unwrap_or_default());
    print_startup_summary(&server, &cfg).await;
    let run_result = match cfg.protocol {
        Protocol::Resp3 => server.run_resp3_until(skeg_server::shutdown_signal()).await,
        Protocol::Native => server.run_until(skeg_server::shutdown_signal()).await,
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
/// - `turboquant-N` where N in {1, 2, 4}: TurboQuant data-oblivious tier
///   (`turboquant-1` matches the PQ-128 footprint without k-means training)
///
/// An unknown value is an error: it used to fall back to int8 with a
/// warning, which is a tier the operator did not ask for.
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
        Some("turboquant-1") | Some("tq1") => QuantKind::TurboQuant { bits: 1 },
        Some("turboquant-2") | Some("tq2") => QuantKind::TurboQuant { bits: 2 },
        Some("turboquant-4") | Some("tq4") => QuantKind::TurboQuant { bits: 4 },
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
/// bash's `/dev/tcp/HOST/PORT` - wants the bare literal.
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
    say(&format!(
        "data-dir {}: {store}, legacy index code {tier}",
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
        None | Some("") | Some("0") | Some("false") | Some("off") | Some("no") => Ok(false),
        Some("1") | Some("true") | Some("on") | Some("yes") => Ok(true),
        Some(other) => Err(format!(
            "{name}={other}: expected 1/true/on/yes or 0/false/off/no"
        )),
    }
}

/// A parsed environment variable: absent is `None`; present must parse.
fn env_parsed<T: std::str::FromStr>(name: &str) -> Result<Option<T>, String> {
    match env_str(name)? {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| format!("{name}={v}: not a valid value")),
    }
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
            Protocol::Resp3 => "resp3",
            Protocol::Native => "native",
        })
    }
}

impl std::str::FromStr for Protocol {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "resp3" => Ok(Protocol::Resp3),
            "native" => Ok(Protocol::Native),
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
    data_dir: String,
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
    /// Opt-in TurboQuant tier paging. When set, the TurboQuant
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
    /// Shard count override for read-write mode; `None` is the
    /// performance-core count. Env var `SKEG_SHARDS`, at least 1.
    shards: Option<usize>,
}

/// What the command line said, and nothing else: every flag validated, no
/// default filled in. The environment is consulted afterwards, field by
/// field, only where the flag is absent.
#[derive(Default)]
struct Cli {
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
}

impl Cli {
    fn parse(args: &[String]) -> Result<Cli, String> {
        let mut cli = Cli::default();
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                // Value options: the value is the next argument and must
                // not be a flag itself.
                "--protocol" | "--addr" | "--data-dir" | "--mode" | "--tier" | "--workers"
                | "--metrics-port" | "--tenant-auth" | "--admin-tenant" | "--admin-channel" => {
                    let value = value_of(args, i)?;
                    match flag {
                        "--protocol" => {
                            if cli.protocol.is_some() {
                                return Err("--protocol given twice: pass it once".to_owned());
                            }
                            cli.protocol = Some(value.parse()?);
                        }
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
                            cli.admin_channel =
                                Some(value.parse().map_err(|why| format!("--admin-channel: {why}"))?);
                        }
                        _ => unreachable!("listed above"),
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
    /// This parser used to skip what it did not understand: `--protcol
    /// native` ran RESP3, `--tenant-strict` without `--tenant-auth` ran
    /// lenient, `--metrics-port nope` ran with no exporter, and `--addr`
    /// with no value swallowed the next flag. None of that is a default.
    fn parse(args: impl Iterator<Item = String>) -> Result<Config, String> {
        let args: Vec<String> = args.collect();
        let cli = Cli::parse(&args)?;

        let protocol = match cli.protocol {
            Some(p) => p,
            None => match env_str("SKEG_PROTOCOL")? {
                Some(v) => v.parse()?,
                None => Protocol::Resp3,
            },
        };
        // Resolved in precedence order and never ahead of it: a value only a
        // lower precedence would use is not read at all, so a variable the
        // command line replaces cannot refuse the start. `SKEG_RESP3_ADDR` is
        // the last resort under RESP3 and is not consulted under native.
        let addr = match cli.addr {
            Some(addr) => addr,
            None => match env_str("SKEG_ADDR")? {
                Some(addr) => addr,
                None => match protocol {
                    Protocol::Resp3 => {
                        env_str("SKEG_RESP3_ADDR")?.unwrap_or_else(|| "127.0.0.1:6379".to_owned())
                    }
                    Protocol::Native => "127.0.0.1:7379".to_owned(),
                },
            },
        };
        let data_dir = match cli.data_dir {
            Some(dir) => dir,
            None => env_str("SKEG_DATA_DIR")?.unwrap_or_else(|| "./data".to_owned()),
        };
        let tenant_auth = match cli.tenant_auth {
            Some(path) => Some(path),
            None => env_str("SKEG_TENANT_AUTH")?,
        };
        let admin_tenant = match cli.admin_tenant {
            Some(name) => Some(name),
            None => env_str("SKEG_ADMIN_TENANT")?,
        };
        let admin_channel = match cli.admin_channel {
            Some(channel) => Some(channel),
            None => match env_str("SKEG_ADMIN_CHANNEL")? {
                Some(v) => Some(v.parse().map_err(|why| format!("SKEG_ADMIN_CHANNEL: {why}"))?),
                None => None,
            },
        };
        let flag_or_env_bool = |flag: bool, name: &str| -> Result<bool, String> {
            if flag { Ok(true) } else { env_bool(name) }
        };
        let cfg = Config {
            protocol,
            addr,
            data_dir,
            serve: match cli.serve {
                Some(v) => v,
                None => match env_str("SKEG_MODE")? {
                    Some(v) => parse_mode(&v).map_err(|why| format!("SKEG_MODE={v}: {why}"))?,
                    None => false,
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
            speed: flag_or_env_bool(cli.speed, "SKEG_SPEED")?,
            workers: match cli.workers {
                Some(n) => n,
                None => env_parsed("SKEG_WORKERS")?.unwrap_or(0),
            },
            tier_mmap: flag_or_env_bool(cli.tier_mmap, "SKEG_TIER_MMAP")?,
            graph_mmap: flag_or_env_bool(cli.graph_mmap, "SKEG_GRAPH_MMAP")?,
            metrics_port: match cli.metrics_port {
                Some(p) => Some(p),
                None => env_parsed("SKEG_METRICS_PORT")?,
            },
            allow_unauthenticated_network: flag_or_env_bool(
                cli.allow_unauthenticated_network,
                "SKEG_ALLOW_UNAUTHENTICATED_NETWORK",
            )?,
            tenant_auth,
            tenant_strict: flag_or_env_bool(cli.tenant_strict, "SKEG_TENANT_STRICT")?,
            admin_tenant,
            admin_channel,
            shards: match env_parsed::<usize>("SKEG_SHARDS")? {
                Some(0) => return Err("SKEG_SHARDS=0: at least one shard".to_owned()),
                other => other,
            },
        };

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
            return Err("--admin-channel is for a server without --tenant-auth: with one, its admin \
                        tenant is the operator"
                .to_owned());
        }
        if cfg.tenant_auth.is_none() {
            if cfg.tenant_strict {
                return Err("--tenant-strict needs --tenant-auth <auth.kdb>".to_owned());
            }
            if cfg.admin_tenant.is_some() {
                return Err("--admin-tenant needs --tenant-auth <auth.kdb>".to_owned());
            }
        }
        Ok(cfg)
    }
}

/// The value of the option at `i`: the next argument, which must exist and
/// must not be a flag, or the option ate the flag that followed it.
fn value_of(args: &[String], i: usize) -> Result<&str, String> {
    match args.get(i + 1).map(String::as_str) {
        Some(v) if !v.starts_with("--") => Ok(v),
        _ => Err(format!("{} needs a value", args[i])),
    }
}
