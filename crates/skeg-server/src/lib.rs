// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]
// Server::bind_* funcs take many tuning knobs (workers, mmap flags,
// shard count, ...). Wrapping them in a config struct would push the
// complexity to every call site without a real win.
#![allow(clippy::too_many_arguments)]

//! `skeg-server` - TCP server library.
//!
//! Ships single-tenant by default. A separate crate (see the
//! `tenant` module docs) can install a multi-tenant layer at runtime
//! via [`Server::with_tenant_backend`].

pub mod admission;
mod auth_admission;
// `take`, `close` and `counts` serve the module's tests and the Loom and Kani
// harnesses that compile the file on its own; shutdown here reaches waiters
// through the server's own signal, not `close`.
pub mod bind_policy;
mod capabilities;
pub mod catalog_intent;
pub mod conversion_marker;
pub mod convert;
pub mod diag_timing;
#[cfg(all(test, feature = "diag-timing"))]
mod diag_timing_tests;
pub mod failpoint;
pub mod handler;
pub mod index_settings;
pub mod ingress;
pub mod layout_manifest;
pub mod memory;
mod native_flags;
#[allow(dead_code)]
mod password_queue;
pub mod payload;
pub mod payload_disk;
mod preauth_gate;
pub mod quota;
pub mod resp3_handler;
pub mod router;
pub mod shard;
pub mod tenant;
#[cfg(feature = "tenant-auth")]
pub mod tenant_auth;
pub mod trace_settings;
#[cfg(feature = "tracing-otlp")]
pub mod tracing_otlp;

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use std::{future::Future, io};
use tokio::net::{TcpListener, TcpStream};
use tracing::{info, warn};

pub use admission::{AdmissionError, Retryability};
pub use bind_policy::{ALLOW_ENV, ALLOW_FLAG, check_unauthenticated_bind};
pub mod admin_channel;
pub use admin_channel::AdminChannel;
use handler::handle_connection;
pub use ingress::{ConnectionBudget, IngressBudget, IngressCap, IngressRejected, IngressSettings};

/// What a start asks of this platform before it opens anything, and what
/// `skeg config check` asks with it: the governor on the headroom read now, and
/// the ingress cap the resolved values give on it.
///
/// # Errors
///
/// The reserve leaves the governor nothing, or a named ingress budget does not fit.
pub fn memory_on_this_platform(
    limit: Option<u64>,
    reserve: Option<u64>,
    ingress: IngressSettings,
) -> Result<(std::sync::Arc<memory::MemoryGovernor>, IngressCap), String> {
    let governor = memory::MemoryGovernor::platform(limit, reserve)?;
    let cap =
        IngressBudget::configured_cap(&governor, ingress, resp3_handler::MAX_CONN_BUFFER as u64)?;
    Ok((std::sync::Arc::new(governor), cap))
}
pub use quota::{TenantLimits, TenantQos, TenantVectorQuota};
use shard::ShardSet;
pub use shard::{ControlHandle, IndexStat};
use skeg_vector::QuantKind;
pub use tenant::{
    Admission, AdmitGuard, AdmitRejected, AnonymousPolicy, CommandKind, QuotaAdminError,
    TenantBackend, TenantId,
};

/// Default quantiser tier for the read-write path and the CLI. `TurboQuant` 2-bit:
/// the product's tier of record (data-oblivious, 4x smaller than int8), cheap to
/// rebuild since the tier build parallelises across cores. Requires `dim % 4 == 0`.
pub const DEFAULT_RW_TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };

/// Time allowed for already-accepted connections to finish after shutdown.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy)]
enum WireProtocol {
    Native,
    Resp3,
}

pub struct Server {
    listener: TcpListener,
    shards: ShardSet,
    /// The aggregate ingress budget. Built from the same `MemoryGovernor` the
    /// shard set carries, so a byte a socket holds and a byte the delta holds
    /// are counted in one place.
    ingress: Arc<IngressBudget>,
    /// Concurrent connections this listener will serve. Each one can buffer
    /// up to the frame ceiling, so an unbounded accept loop is a memory-DoS
    /// surface; both protocols hold a permit for the connection's lifetime.
    max_connections: usize,
    /// How long a connection to a strict tenant backend may stay
    /// unauthenticated, from its accept: past it the connection is closed and
    /// its slot comes back. See [`Server::with_pre_auth_deadline`].
    pre_auth_deadline: std::time::Duration,
    /// Places for connections to a strict backend that have not signed in
    /// yet: a cap over all of them and one per peer address. Derived from
    /// `max_connections` unless set with [`Server::with_pre_auth_limits`].
    pre_auth_gate: Arc<preauth_gate::Gate<std::net::IpAddr>>,
    pre_auth_limits_set: bool,
    /// The process's password queue as this server asks for it: waiters,
    /// waiters per source, wait. `None`: the contract's defaults.
    password_queue: Option<(usize, usize, Duration)>,
    /// Optional multi-tenant backend. `None` keeps single-tenant
    /// semantics; wiring an `Arc<dyn TenantBackend>` enables RESP3
    /// AUTH + per-tenant key scoping on this listener.
    tenant_backend: Option<Arc<dyn TenantBackend>>,
    /// Who is the operator when there is no backend. See [`AdminChannel`].
    admin_channel: AdminChannel,
}

impl Server {
    /// The shard set this server serves from. Exists so a test can assert
    /// what a SERVE-mode bind actually opened - the shard-count bug lived in
    /// the bind, so a test that never crosses the bind cannot catch it.
    #[must_use]
    pub fn shards(&self) -> &ShardSet {
        &self.shards
    }

    /// Bind the server to `addr` with data sharded under `data_dir`.
    ///
    /// The shard count equals the number of performance cores.
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or a shard cannot start.
    pub async fn bind(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
    ) -> std::io::Result<Self> {
        let n_shards = skeg_platform::num_performance_cores();
        Self::bind_full(addr, data_dir, n_shards, 0, false, DEFAULT_RW_TIER).await
    }

    /// Bind the server with an explicit shard count and worker-pool size.
    ///
    /// `workers == 0` (default) keeps VSEARCH inline on the shard thread.
    /// `workers > 0` creates dedicated bounded
    /// VSEARCH workers per shard so KV ops do not queue behind vector searches.
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or a shard cannot start.
    pub async fn bind_with_shards(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        n_shards: usize,
        workers: usize,
    ) -> std::io::Result<Self> {
        Self::bind_full(addr, data_dir, n_shards, workers, false, DEFAULT_RW_TIER).await
    }

    /// Full-knob constructor for the read-write path: shard count, worker
    /// pool, and the opt-in `mmap_tier` flag (see `--tier-mmap` in the
    /// server CLI). Other entry points delegate here with defaults.
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or a shard cannot start.
    pub async fn bind_full(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        n_shards: usize,
        workers: usize,
        mmap_tier: bool,
        tier: QuantKind,
    ) -> std::io::Result<Self> {
        Self::bind_full_mmap(addr, data_dir, n_shards, workers, mmap_tier, false, tier).await
    }

    /// All-knobs constructor for the read-write path. Adds `mmap_graph`
    /// to [`bind_full`](Self::bind_full).
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or a shard cannot start.
    pub async fn bind_full_mmap(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        n_shards: usize,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
        tier: QuantKind,
    ) -> std::io::Result<Self> {
        let memory =
            Arc::new(memory::MemoryGovernor::platform(None, None).map_err(std::io::Error::other)?);
        Self::bind_full_governed(
            addr,
            data_dir,
            n_shards,
            workers,
            mmap_tier,
            mmap_graph,
            tier,
            memory,
            IngressSettings::default(),
        )
        .await
    }

    /// [`bind_full_mmap`](Self::bind_full_mmap) under the governor the
    /// configuration built (`memory.limit_bytes`, `memory.reserve_bytes`).
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or a shard cannot start.
    #[allow(clippy::too_many_arguments)]
    pub async fn bind_full_governed(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        n_shards: usize,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
        tier: QuantKind,
        memory: Arc<memory::MemoryGovernor>,
        ingress: IngressSettings,
    ) -> std::io::Result<Self> {
        // Recover shards before binding so the port only opens once queries can
        // be served (see bind_serve_full_mmap for the phantom-stall rationale).
        // The server's runtime owns the routed writes' pool for the
        // governor's life.
        shard::open_routed_scope(&memory, tokio::runtime::Handle::current())
            .map_err(std::io::Error::other)?;
        let shards = ShardSet::open_mode_full_governed(
            data_dir, n_shards, false, tier, workers, mmap_tier, mmap_graph, memory,
        )?;
        let listener = TcpListener::bind(addr).await?;
        let ingress = Arc::new(
            ingress::IngressBudget::configured(
                Arc::clone(shards.memory()),
                ingress,
                resp3_handler::MAX_CONN_BUFFER as u64,
            )
            .map_err(std::io::Error::other)?,
        );
        ingress.register_metrics();
        Ok(Self {
            listener,
            shards,
            ingress,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            pre_auth_deadline: DEFAULT_PRE_AUTH_DEADLINE,
            pre_auth_gate: pre_auth_gate(derived_pre_auth_limits(DEFAULT_MAX_CONNECTIONS)),
            pre_auth_limits_set: false,
            password_queue: None,
            tenant_backend: None,
            admin_channel: AdminChannel::None,
        })
    }

    /// Install a multi-tenant backend on a server already built by one
    /// of the `bind*` constructors. Builder-style for clarity at the
    /// call site. When set, the RESP handler honours `HELLO 2|3 AUTH`
    /// and scopes KV / vector ops by tenant id.
    ///
    /// The backend binds this server to the RESP3 wire. The native protocol
    /// has no authentication step and does not scope keys, so [`Server::run`]
    /// and the other native entry points refuse a server carrying a backend
    /// rather than serve every tenant's keys unscoped. Use
    /// [`Server::run_resp3`].
    #[must_use]
    pub fn with_tenant_backend(mut self, backend: Arc<dyn TenantBackend>) -> Self {
        self.tenant_backend = Some(backend);
        self
    }

    /// Who runs the operator commands (global STATS and SHARDS, RECLAIM)
    /// when there is no tenant backend; with one, only its admin does.
    #[must_use]
    pub fn with_admin_channel(mut self, channel: AdminChannel) -> Self {
        self.admin_channel = channel;
        self
    }

    /// Serve with the ingress budget supplied, instead of the one derived from
    /// this process's memory governor.
    ///
    /// Exists so a test can bind a real listener against a budget it chose -
    /// a cap of a few hundred kilobytes, refusals in milliseconds - rather
    /// than by arranging for the machine to run out of memory. Same seam, and
    /// the same reason, as `ShardSet::open_full_with_memory`.
    #[must_use]
    pub fn with_ingress_budget(mut self, budget: Arc<IngressBudget>) -> Self {
        // The gauges follow the budget the server actually admits against,
        // not the one it was built with; otherwise a test that injects a
        // budget scrapes numbers belonging to a budget nothing uses.
        budget.register_metrics();
        self.ingress = budget;
        self
    }

    /// The ingress budget this server admits connections against.
    #[must_use]
    pub fn ingress(&self) -> &Arc<IngressBudget> {
        &self.ingress
    }

    /// Serve at most `n` concurrent connections instead of
    /// [`DEFAULT_MAX_CONNECTIONS`]: the value `server.max_connections`
    /// resolves to. Values outside the semaphore's supported range are
    /// clamped to it; the resolver refuses them before they get here.
    #[must_use]
    pub fn with_max_connections(mut self, n: usize) -> Self {
        self.max_connections = bounded_max_connections(n);
        if !self.pre_auth_limits_set {
            self.pre_auth_gate = pre_auth_gate(derived_pre_auth_limits(self.max_connections));
        }
        self
    }

    /// Hold at most `global` connections to a strict backend unauthenticated
    /// at once, and at most `per_source` from one peer address, instead of
    /// the figures derived from the connection limit: the values
    /// `listener.pre_auth_connections` and its per-source cap resolve to.
    #[must_use]
    pub fn with_pre_auth_limits(mut self, global: usize, per_source: usize) -> Self {
        self.pre_auth_gate = pre_auth_gate(preauth_gate::Limits { global, per_source });
        self.pre_auth_limits_set = true;
        self
    }

    /// Ask for the process's password queue with `waiters` in all, at most
    /// `per_source` from one address, each waiting at most `wait`, instead of
    /// the defaults derived from the pre-auth deadline. The queue is the
    /// process's: while one with other settings is still in use, by a
    /// listener, a waiter or a job, running this server is refused.
    #[must_use]
    pub fn with_password_queue(
        mut self,
        waiters: usize,
        per_source: usize,
        wait: Duration,
    ) -> Self {
        self.password_queue = Some((waiters, per_source, wait));
        self
    }

    /// The places this server's unauthenticated connections hold.
    #[must_use]
    pub fn pre_auth_connections(&self) -> PreAuthConnections {
        PreAuthConnections(Arc::clone(&self.pre_auth_gate))
    }

    /// Close a connection to a strict tenant backend that has not
    /// authenticated within `d` of its accept, instead of
    /// [`DEFAULT_PRE_AUTH_DEADLINE`]: the value `auth.pre_auth_deadline_ms`
    /// resolves to.
    #[must_use]
    pub fn with_pre_auth_deadline(mut self, d: std::time::Duration) -> Self {
        self.pre_auth_deadline = d;
        self
    }

    /// Bind the server in serve mode: a single shard over the offline-built
    /// index at `data_dir`, read-only. Every mutation (KV and vector) is
    /// rejected; the index is served at its clean resident footprint.
    ///
    /// `data_dir` is a directory produced by `skeg-tool build`. `tier` is the
    /// compatibility code for a legacy index without a recorded kind. A
    /// recorded kind wins; legacy PQ is refused until a durable model is
    /// qualified. `workers > 0` enables
    /// the VSEARCH dispatch pool described in [`Server::bind_with_shards`].
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or the shard cannot
    /// start.
    pub async fn bind_serve(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        tier: QuantKind,
        workers: usize,
    ) -> std::io::Result<Self> {
        Self::bind_serve_full(addr, data_dir, tier, workers, false).await
    }

    /// Full-knob serve mode: like [`Server::bind_serve`] plus the opt-in
    /// `mmap_tier` flag that swaps the `TurboQuant` codes for a
    /// memory-mapped view of `tier.cache.bin` at open.
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or the shard cannot start.
    pub async fn bind_serve_full(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
    ) -> std::io::Result<Self> {
        Self::bind_serve_full_mmap(addr, data_dir, tier, workers, mmap_tier, false).await
    }

    /// All-knobs serve mode. Adds `mmap_graph` to
    /// [`bind_serve_full`](Self::bind_serve_full).
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or the shard cannot start.
    pub async fn bind_serve_full_mmap(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
    ) -> std::io::Result<Self> {
        let memory =
            Arc::new(memory::MemoryGovernor::platform(None, None).map_err(std::io::Error::other)?);
        Self::bind_serve_governed(
            addr,
            data_dir,
            tier,
            workers,
            mmap_tier,
            mmap_graph,
            memory,
            IngressSettings::default(),
        )
        .await
    }

    /// [`bind_serve_full_mmap`](Self::bind_serve_full_mmap) under the
    /// governor the configuration built.
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be bound or the shard cannot start.
    #[allow(clippy::too_many_arguments)]
    pub async fn bind_serve_governed(
        addr: impl tokio::net::ToSocketAddrs,
        data_dir: &Path,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
        memory: Arc<memory::MemoryGovernor>,
        ingress: IngressSettings,
    ) -> std::io::Result<Self> {
        // Open (and eagerly recover) the shard BEFORE binding, so the listen
        // port only comes up once the index is queryable. Otherwise the kernel
        // accepts connections into the backlog during the multi-second recover
        // and the first query blocks until `run()` starts, a phantom ~8s stall
        // at 500k. Bind-after-open makes `wait_tcp` mean "ready".
        let shards = {
            // The count comes from the DATA, never from a constant: with a
            // hardcoded 1, a read-only replica of an eight-shard set would
            // silently serve an eighth of it.
            // No `.max(1)`: an empty directory is not a one-shard
            // replica. A layout that cannot be established is a refusal
            // to start, not a guess.
            let layout = crate::layout_manifest::LayoutManifest::open_or_migrate(
                data_dir,
                crate::layout_manifest::OpenMode::ReadOnly,
            )?;
            let n = layout.shard_count().get();
            tracing::info!("serve mode: {n} shard(s) declared by the store");
            shard::open_routed_scope(&memory, tokio::runtime::Handle::current())
                .map_err(std::io::Error::other)?;
            ShardSet::open_mode_full_governed(
                data_dir, n, true, tier, workers, mmap_tier, mmap_graph, memory,
            )?
        };
        let listener = TcpListener::bind(addr).await?;
        let ingress = Arc::new(
            ingress::IngressBudget::configured(
                Arc::clone(shards.memory()),
                ingress,
                resp3_handler::MAX_CONN_BUFFER as u64,
            )
            .map_err(std::io::Error::other)?,
        );
        ingress.register_metrics();
        Ok(Self {
            listener,
            shards,
            ingress,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            pre_auth_deadline: DEFAULT_PRE_AUTH_DEADLINE,
            pre_auth_gate: pre_auth_gate(derived_pre_auth_limits(DEFAULT_MAX_CONNECTIONS)),
            pre_auth_limits_set: false,
            password_queue: None,
            tenant_backend: None,
            admin_channel: AdminChannel::None,
        })
    }

    /// Return the local address the server is listening on.
    ///
    /// # Errors
    ///
    /// Returns an error if the OS cannot retrieve the socket address.
    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Number of shards backing this server.
    #[must_use]
    pub fn n_shards(&self) -> usize {
        self.shards.n_shards()
    }

    /// Control-plane handle for vindex tiering (enumerate / report RAM /
    /// evict). An external policy crate attaches a background task to it; the
    /// engine provides only the mechanism.
    #[must_use]
    pub fn control_handle(&self) -> ControlHandle {
        self.shards.control_handle()
    }

    /// Accept connections and handle them until an I/O error on `accept`.
    ///
    /// # Errors
    ///
    /// Returns the first error from `TcpListener::accept`.
    pub async fn run(self) -> std::io::Result<()> {
        self.run_until(std::future::pending::<io::Result<()>>())
            .await
    }

    /// Run the binary protocol until `shutdown` resolves, then stop accepting,
    /// drain connections and execute the durable shard barrier.
    pub async fn run_until<F>(self, shutdown: F) -> io::Result<()>
    where
        F: Future<Output = io::Result<()>>,
    {
        self.run_until_with_timeout(shutdown, shutdown_timeout())
            .await
    }

    /// [`Server::run_until`] with an explicit connection-drain deadline.
    pub async fn run_until_with_timeout<F>(self, shutdown: F, timeout: Duration) -> io::Result<()>
    where
        F: Future<Output = io::Result<()>>,
    {
        self.run_protocol_until(WireProtocol::Native, shutdown, timeout)
            .await
    }

    /// Like `run`, but speaks RESP3 (Redis wire) on the listener instead of
    /// the skeg binary protocol. Same shard set, same storage, different
    /// encoding.
    ///
    /// # Errors
    ///
    /// Returns the first error from `TcpListener::accept`.
    pub async fn run_resp3(self) -> std::io::Result<()> {
        self.run_resp3_until(std::future::pending::<io::Result<()>>())
            .await
    }

    /// RESP3 counterpart of [`Server::run_until`].
    pub async fn run_resp3_until<F>(self, shutdown: F) -> io::Result<()>
    where
        F: Future<Output = io::Result<()>>,
    {
        self.run_resp3_until_with_timeout(shutdown, shutdown_timeout())
            .await
    }

    /// [`Server::run_resp3_until`] with an explicit connection-drain deadline.
    pub async fn run_resp3_until_with_timeout<F>(
        self,
        shutdown: F,
        timeout: Duration,
    ) -> io::Result<()>
    where
        F: Future<Output = io::Result<()>>,
    {
        self.run_protocol_until(WireProtocol::Resp3, shutdown, timeout)
            .await
    }

    async fn run_protocol_until<F>(
        self,
        protocol: WireProtocol,
        shutdown: F,
        timeout: Duration,
    ) -> io::Result<()>
    where
        F: Future<Output = io::Result<()>>,
    {
        let Self {
            listener,
            shards,
            ingress,
            max_connections,
            pre_auth_deadline,
            pre_auth_gate,
            pre_auth_limits_set: _,
            password_queue,
            tenant_backend,
            admin_channel,
        } = self;
        // The backend authenticates and scopes keys inside the RESP3 handler;
        // the native branch of the dispatch below drops it. Serving the native
        // wire with one mounted hands every tenant's keys to an unauthenticated
        // client, while the startup log below reports `tenant = true` and tells
        // the operator the opposite. Refuse the combination rather than honour
        // half of it. Here is as early as the wire is known: `bind` has already
        // opened the listener and the store, but the process-wide descriptor
        // limit is still untouched and the accept loop has not started, so the
        // refusal serves nothing and leaves no global state behind.
        if matches!(protocol, WireProtocol::Native) && tenant_backend.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a tenant backend is mounted, but the native wire cannot \
                 authenticate or scope keys: serve RESP3 with run_resp3(), or \
                 build the server without with_tenant_backend()",
            ));
        }
        // A converted store is served only with the authentication and quotas
        // its conversion declared: the data directory holds neither, and
        // without this it would come up with none.
        if let Some(declared) = shards.conversion() {
            let loaded = tenant_backend.as_ref().and_then(|b| b.loaded_files());
            crate::conversion_marker::check_backend(declared, loaded)?;
        }
        // The process's password queue, taken before anything is served and
        // held to the end of the run: refused, with nothing served, while one
        // with other settings is still in use.
        let password_settings = match password_queue {
            Some((waiters, per_source, wait)) => auth_admission::PasswordSettings {
                waiters,
                per_source,
                wait,
            },
            None => auth_admission::PasswordSettings {
                waiters: DEFAULT_PASSWORD_WAITERS,
                per_source: derived_password_waiters_per_source(DEFAULT_PASSWORD_WAITERS),
                wait: derived_password_wait(pre_auth_deadline),
            },
        };
        let passwords = match (protocol, &tenant_backend) {
            (WireProtocol::Resp3, Some(_)) => Some(
                auth_admission::passwords(password_settings)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?,
            ),
            _ => None,
        };
        let fds = raise_descriptor_limit();
        info!(
            addr = ?listener.local_addr()?,
            n_shards = shards.n_shards(),
            tenant = tenant_backend.is_some(),
            max_fds = fds,
            protocol = match protocol { WireProtocol::Native => "native", WireProtocol::Resp3 => "resp3" },
            max_connections,
            pre_auth_deadline_ms = pre_auth_deadline.as_millis() as u64,
            pre_auth_connections = pre_auth_gate.limits().global,
            pre_auth_connections_per_source = pre_auth_gate.limits().per_source,
            password_waiters = password_settings.waiters,
            password_waiters_per_source = password_settings.per_source,
            password_wait_ms = password_settings.wait.as_millis() as u64,
            "server listening"
        );
        let conn_limit = std::sync::Arc::new(tokio::sync::Semaphore::new(max_connections));
        let fp_key: Arc<str> = Arc::from(listener.local_addr()?.port().to_string());
        let mut connections = tokio::task::JoinSet::new();
        let mut failures = Vec::new();
        tokio::pin!(shutdown);
        let (closing_tx, closing_rx) = tokio::sync::watch::channel(false);

        'accept: loop {
            while let Some(done) = connections.try_join_next() {
                if let Err(e) = done {
                    failures.push(format!("connection task failed: {e}"));
                }
            }
            // Take capacity before accept. This keeps the backlog bounded
            // without parking an already-admitted socket, and the select
            // keeps a saturated listener responsive to shutdown.
            let permit = tokio::select! {
                signal = &mut shutdown => {
                    if let Err(e) = signal { failures.push(format!("shutdown signal failed: {e}")); }
                    break 'accept;
                }
                permit = conn_limit.clone().acquire_owned() => {
                    permit.expect("connection semaphore is never closed")
                }
            };
            // An error that leaves the listener usable - one connection's,
            // or a resource that frees itself - is retried, holding the slot
            // taken above, after a wait that doubles up to a second and that
            // a shutdown ends. Logged at the 1st, 2nd, 4th, 8th... failure in
            // a row, and nothing is kept: a storm costs a few lines, not
            // memory. Any other error ends the loop and fails the run.
            let mut failed_in_a_row = 0u32;
            let (stream, peer) = loop {
                let accepted = tokio::select! {
                    signal = &mut shutdown => {
                        if let Err(e) = signal { failures.push(format!("shutdown signal failed: {e}")); }
                        break 'accept;
                    }
                    accepted = async {
                        #[cfg(any(test, feature = "failpoints"))]
                        if let Some(e) = crate::failpoint::accept_fault(&fp_key) {
                            return Err(e);
                        }
                        listener.accept().await
                    } => accepted,
                };
                match accepted {
                    Ok(pair) => {
                        if failed_in_a_row > 0 {
                            info!(failures = failed_in_a_row, "listener accept recovered");
                        }
                        break pair;
                    }
                    Err(e) if skeg_platform::accept_error_is_transient(&e) => {
                        #[cfg(any(test, feature = "failpoints"))]
                        crate::failpoint::accept_retried(&fp_key, &e);
                        failed_in_a_row = failed_in_a_row.saturating_add(1);
                        if failed_in_a_row.is_power_of_two() {
                            warn!(error = %e, failures = failed_in_a_row, "listener accept failed; retrying");
                        }
                        tokio::select! {
                            signal = &mut shutdown => {
                                if let Err(e) = signal { failures.push(format!("shutdown signal failed: {e}")); }
                                break 'accept;
                            }
                            () = tokio::time::sleep(accept_retry_wait(failed_in_a_row)) => {}
                        }
                    }
                    Err(e) => {
                        failures.push(format!("listener accept failed: {e}"));
                        break 'accept;
                    }
                }
            };
            // The pre-auth deadline counts from here, not from when the
            // connection's task first runs.
            let accepted_at = tokio::time::Instant::now();
            let refusal_wire = match protocol {
                WireProtocol::Native => RefusalWire::Native,
                WireProtocol::Resp3 => RefusalWire::Resp3,
            };
            let (budget, stream) = match admit_or_refuse(&ingress, stream, refusal_wire) {
                Ok(admitted) => admitted,
                // The answer is the listener's task like any connection's: it
                // holds its connection slot until it is done, so refusals are
                // bounded by the same limit, and it is drained at shutdown.
                Err(answer) => {
                    #[cfg(any(test, feature = "failpoints"))]
                    let fp_key = Arc::clone(&fp_key);
                    connections.spawn(async move {
                        let _permit = permit;
                        #[cfg(any(test, feature = "failpoints"))]
                        let _alive = RefusalAlive::new(&fp_key);
                        #[cfg(any(test, feature = "failpoints"))]
                        crate::gate_at!(
                            crate::failpoint::PlacementFailpoint::RefusalAnswering,
                            &*fp_key
                        );
                        answer.await;
                    });
                    continue;
                }
            };
            // A connection to a strict backend takes its unauthenticated
            // place here, before its task exists; the task owns it from then.
            let strict = matches!(protocol, WireProtocol::Resp3)
                && tenant_backend
                    .as_ref()
                    .is_some_and(|b| matches!(b.anonymous_policy(), AnonymousPolicy::Strict));
            let pre_auth = if strict {
                match preauth_gate::Gate::admit(&pre_auth_gate, preauth_gate::source_of(peer)) {
                    Ok(place) => Some(auth_admission::PreAuth::new(
                        accepted_at + pre_auth_deadline,
                        place,
                    )),
                    Err(refused) => {
                        skeg_telemetry::tick_counter(match refused {
                            preauth_gate::Refused::Global => {
                                skeg_telemetry::Counter::PreAuthRefusedGlobal
                            }
                            preauth_gate::Refused::Source => {
                                skeg_telemetry::Counter::PreAuthRefusedSource
                            }
                        });
                        drop(budget);
                        connections.spawn(async move {
                            let _permit = permit;
                            answer_and_close(
                                stream,
                                format!("-{}\r\n", pre_auth_refusal(refused)).into_bytes(),
                            )
                            .await;
                        });
                        continue;
                    }
                }
            } else {
                None
            };
            tune_socket(&stream);
            let shards = shards.clone();
            let backend = tenant_backend.clone();
            let fp_key = Arc::clone(&fp_key);
            let closing = closing_rx.clone();
            let passwords = passwords.clone();
            connections.spawn(async move {
                let _permit = permit;
                #[cfg(any(test, feature = "failpoints"))]
                crate::gate_at!(
                    crate::failpoint::PlacementFailpoint::ConnectionStarting,
                    &*fp_key
                );
                match protocol {
                    WireProtocol::Native => {
                        auth_admission::under_server(
                            closing,
                            passwords,
                            handle_connection(stream, shards, budget, fp_key, admin_channel),
                        )
                        .await;
                    }
                    WireProtocol::Resp3 => {
                        let conn = auth_admission::under_server(
                            closing,
                            passwords,
                            resp3_handler::handle_connection_resp3(
                                stream,
                                shards,
                                backend,
                                budget,
                                fp_key,
                                admin_channel,
                            ),
                        );
                        match pre_auth {
                            Some(pre_auth) => {
                                until_signed_in_or(
                                    auth_admission::under_pre_auth(Arc::clone(&pre_auth), conn),
                                    &pre_auth,
                                )
                                .await;
                            }
                            None => conn.await,
                        }
                    }
                }
            });
        }

        // Dropping the listener is the accept barrier. Existing tasks retain
        // only their streams and shard handles; their logins admit nothing new
        // and their waiting logins give up their places.
        drop(listener);
        let _ = closing_tx.send(true);
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::ShutdownStarted);
        let drain = async {
            while let Some(done) = connections.join_next().await {
                if let Err(e) = done {
                    failures.push(format!("connection task failed: {e}"));
                }
            }
        };
        if tokio::time::timeout(timeout, drain).await.is_err() {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::ShutdownConnectionTimeouts);
            let remaining = connections.len();
            connections.abort_all();
            while connections.join_next().await.is_some() {}
            failures.push(format!(
                "connection drain deadline expired after {} ms with {remaining} task(s)",
                timeout.as_millis()
            ));
        }

        if let Err(e) = shards.shutdown().await {
            failures.extend(e.failures().iter().cloned());
        }
        if failures.is_empty() {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::ShutdownCompleted);
            Ok(())
        } else {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::ShutdownFailures);
            Err(io::Error::other(failures.join("; ")))
        }
    }
}

/// `conn` to its end, unless it has not signed in by its pre-auth deadline:
/// then it is dropped there, closing its socket and returning its connection
/// slot. The connection is polled before the timer, so a login that ended in
/// time signs it in even when the timer is seen late; one that ended on the
/// deadline or after is refused by the login path itself. A login still
/// verifying keeps its own password slot and memory, which its blocking job
/// owns (`auth_admission::verify`); work the connection already spawned keeps
/// its holds the same way. The deadline is kept as far as the runtime runs
/// the task: a starved runtime closes the socket at its next poll.
async fn until_signed_in_or(conn: impl Future<Output = ()>, pre_auth: &auth_admission::PreAuth) {
    tokio::pin!(conn);
    tokio::select! {
        biased;
        () = &mut conn => {}
        () = tokio::time::sleep_until(pre_auth.deadline()) => {
            if pre_auth.signed_in() {
                conn.await;
            } else {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::PreAuthDeadlineCloses);
                tracing::debug!("pre-auth deadline reached, closing the connection");
            }
        }
    }
}

/// Which wire an accept-time refusal has to be spelled in.
///
/// The two protocols agree on nothing except that the peer must be told, so
/// the refusal is composed here rather than in either handler.
#[derive(Clone, Copy)]
enum RefusalWire {
    Resp3,
    Native,
}

/// Descriptor headroom, the way every production database handles it: the
/// default soft limit is a shell convention (256 on macOS, 1024 on many Linux
/// distros), not a capacity decision, and this engine holds one descriptor per
/// vlog segment and per vindex segment file - plus one per connection, which
/// is what makes it a listener's business and not only the store's. Raise it
/// toward the hard limit at boot; a refusal is logged, not hidden, so an
/// operator can raise the hard limit themselves.
/// The wait before the next accept after `n` failed in a row: 1 ms,
/// doubling, at most a second.
fn accept_retry_wait(n: u32) -> Duration {
    Duration::from_millis((1u64 << n.saturating_sub(1).min(10)).min(1000))
}

fn raise_descriptor_limit() -> u64 {
    let want_fds = max_fds();
    let fds = skeg_platform::raise_fd_limit(want_fds);
    if fds < want_fds {
        warn!(
            soft = fds,
            wanted = want_fds,
            "file-descriptor limit below the target; raise the hard limit \
             (ulimit -n) if the store grows past a few hundred segments"
        );
    }
    fds
}

/// Take the connection's floor, or refuse the connection by name.
///
/// Returns the answer to send when the peer was refused: the caller runs it on
/// a task of the listener's, holding the connection's slot, so a peer that
/// never reads the answer cannot wedge the accept loop. That task holds one
/// socket and one short string for at most a second, which is less than the
/// connection would have cost admitted.
///
/// Answered BY NAME rather than shut in the peer's face: a connection dropped
/// without a word looks to a client like a network fault, and the retry it
/// schedules is the one thing a server out of room cannot afford.
#[allow(clippy::result_large_err)] // the refusal is a future spawned once, moved and never copied
fn admit_or_refuse(
    ingress: &Arc<IngressBudget>,
    stream: TcpStream,
    wire: RefusalWire,
) -> Result<(ConnectionBudget, TcpStream), impl std::future::Future<Output = ()> + Send + 'static> {
    match ingress.try_accept() {
        Ok(budget) => Ok((budget, stream)),
        Err(e) => {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressRefusedAccept);
            warn!("ingress refused a connection: {e}");
            let admission = crate::admission::AdmissionError::from(e);
            Err(async move {
                let bytes = match wire {
                    RefusalWire::Resp3 => format!("-{}\r\n", admission.wire_message()).into_bytes(),
                    // req_id 0: there is no request yet, and inventing one
                    // would make a client match this to something it sent.
                    // The code byte says retryable and the message says why:
                    // this refusal happens before any request exists, so
                    // there is no negotiated version to gate the byte on and
                    // none is asked for.
                    RefusalWire::Native => {
                        skeg_proto::encode_err(0, admission.code(), &admission.to_string()).to_vec()
                    }
                };
                answer_and_close(stream, bytes).await;
            })
        }
    }
}

/// Send a refusal and close, giving up after a second: a peer that never
/// reads cannot hold the answering task longer.
async fn answer_and_close(mut stream: TcpStream, bytes: Vec<u8>) {
    let write = async {
        use tokio::io::AsyncWriteExt;
        let _ = stream.write_all(&bytes).await;
        let _ = stream.shutdown().await;
    };
    let _ = tokio::time::timeout(Duration::from_secs(1), write).await;
}

/// The answer to a connection that found no unauthenticated place: NOAUTH,
/// as for any connection refused before it signs in.
fn pre_auth_refusal(refused: preauth_gate::Refused) -> &'static str {
    match refused {
        preauth_gate::Refused::Global => "NOAUTH too many unauthenticated connections",
        preauth_gate::Refused::Source => {
            "NOAUTH too many unauthenticated connections from this address"
        }
    }
}

/// One refused connection's answer alive on a listener, counted while it is.
#[cfg(any(test, feature = "failpoints"))]
struct RefusalAlive(String);

#[cfg(any(test, feature = "failpoints"))]
impl RefusalAlive {
    fn new(key: &str) -> Self {
        let mut alive = crate::failpoint::REFUSAL_ANSWERS_ALIVE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *alive.entry(key.to_owned()).or_default() += 1;
        Self(key.to_owned())
    }
}

#[cfg(any(test, feature = "failpoints"))]
impl Drop for RefusalAlive {
    fn drop(&mut self) {
        let mut alive = crate::failpoint::REFUSAL_ANSWERS_ALIVE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(n) = alive.get_mut(&self.0) {
            *n -= 1;
        }
    }
}

/// What a server's unauthenticated connections hold: read by tests and
/// counters, never by the admission itself.
#[derive(Clone)]
pub struct PreAuthConnections(Arc<preauth_gate::Gate<std::net::IpAddr>>);

impl PreAuthConnections {
    /// Places held by connections not signed in yet.
    #[must_use]
    pub fn held(&self) -> usize {
        self.0.counts().0
    }

    /// Peer addresses holding at least one place.
    #[must_use]
    pub fn sources(&self) -> usize {
        self.0.counts().1
    }
}

fn pre_auth_gate(limits: preauth_gate::Limits) -> Arc<preauth_gate::Gate<std::net::IpAddr>> {
    Arc::new(preauth_gate::Gate::new(limits))
}

fn derived_pre_auth_limits(max_connections: usize) -> preauth_gate::Limits {
    let global = derived_pre_auth_connections(max_connections);
    preauth_gate::Limits {
        global,
        per_source: derived_pre_auth_connections_per_source(global),
    }
}

// The defaults the resolver derives when a key is absent, and a server built
// without one: one computation for both.

/// `listener.pre_auth_connections` when absent: half the connections, so
/// signed-in clients keep room under a flood of logins.
pub fn derived_pre_auth_connections(max_connections: usize) -> usize {
    (max_connections / 2).max(1)
}

/// `listener.pre_auth_connections_per_source` when absent.
pub fn derived_pre_auth_connections_per_source(pre_auth_connections: usize) -> usize {
    pre_auth_connections.min(16)
}

/// `auth.password_waiters` when absent.
pub const DEFAULT_PASSWORD_WAITERS: usize = 64;

/// `auth.password_waiters_per_source` when absent.
pub fn derived_password_waiters_per_source(password_waiters: usize) -> usize {
    password_waiters.min(4)
}

/// `auth.password_wait_ms` when absent: two seconds, never past the
/// pre-auth deadline.
pub fn derived_password_wait(pre_auth_deadline: Duration) -> Duration {
    pre_auth_deadline.min(Duration::from_millis(2000))
}

/// Concurrent connections a listener serves unless told otherwise.
///
/// The default is a capacity decision, not a shell convention: each connection
/// can hold its floor of the ingress budget for as long as it is open.
pub const DEFAULT_MAX_CONNECTIONS: usize = 1024;

/// How long a connection to a strict tenant backend may stay
/// unauthenticated: room for a login's verification and its retries.
pub const DEFAULT_PRE_AUTH_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);

/// The connection counts a semaphore can hold, the range of
/// `server.max_connections`.
pub fn valid_max_connections(n: usize) -> Option<usize> {
    (1..=tokio::sync::Semaphore::MAX_PERMITS)
        .contains(&n)
        .then_some(n)
}

fn bounded_max_connections(n: usize) -> usize {
    n.clamp(1, tokio::sync::Semaphore::MAX_PERMITS)
}

static SHUTDOWN_TIMEOUT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
static MAX_FDS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// Default of `server.max_fds`.
pub const DEFAULT_MAX_FDS: u64 = 65_536;

/// Set the connection-drain deadline of [`Server::run_until`] and
/// [`Server::run_resp3_until`] (`server.shutdown_timeout_ms`), once. `Err`
/// with the deadline already installed when they differ.
pub fn install_shutdown_timeout(timeout: Duration) -> Result<(), Duration> {
    match *SHUTDOWN_TIMEOUT.get_or_init(|| timeout) {
        held if held == timeout => Ok(()),
        held => Err(held),
    }
}

/// Set the descriptor limit a bind raises toward (`server.max_fds`), once.
/// `Err` with the limit already installed when they differ.
pub fn install_max_fds(fds: u64) -> Result<(), u64> {
    match *MAX_FDS.get_or_init(|| fds) {
        held if held == fds => Ok(()),
        held => Err(held),
    }
}

/// The installed drain deadline; without one, `SKEG_SHUTDOWN_TIMEOUT_MS`
/// (above zero), else the default.
pub fn shutdown_timeout() -> Duration {
    SHUTDOWN_TIMEOUT
        .get()
        .copied()
        .unwrap_or_else(shutdown_timeout_from_env)
}

/// The installed descriptor target; without one, `SKEG_MAX_FDS`, else the
/// default.
pub fn max_fds() -> u64 {
    MAX_FDS.get().copied().unwrap_or_else(|| {
        std::env::var("SKEG_MAX_FDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_FDS)
    })
}

fn shutdown_timeout_from_env() -> Duration {
    std::env::var("SKEG_SHUTDOWN_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map_or(DEFAULT_SHUTDOWN_TIMEOUT, Duration::from_millis)
}

/// Register for SIGTERM and Ctrl-C now, and return the wait for either.
///
/// From this call on a termination request is kept until the returned future
/// is polled, and consumed by the graceful lifecycle; before it, SIGTERM's
/// default action ends the process with no barrier. So arm it before
/// announcing readiness: a supervisor may stop the server the moment it sees
/// the banner or the listen file. Must be called inside a Tokio runtime.
pub fn arm_shutdown_signal() -> io::Result<impl Future<Output = io::Result<()>> + Send + 'static> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate())?;
        let mut interrupt = signal(SignalKind::interrupt())?;
        Ok(async move {
            tokio::select! {
                _ = terminate.recv() => Ok(()),
                _ = interrupt.recv() => Ok(()),
            }
        })
    }
    #[cfg(not(unix))]
    {
        Ok(tokio::signal::ctrl_c())
    }
}

/// Wait for Ctrl-C or SIGTERM, registering for them on the first poll. A
/// process that announces readiness first wants [`arm_shutdown_signal`].
pub async fn shutdown_signal() -> io::Result<()> {
    arm_shutdown_signal()?.await
}

/// Apply per-connection socket tuning: `TCP_NODELAY` for low-latency
/// request/reply traffic, and `SO_KEEPALIVE` + `TCP_KEEPIDLE` so a
/// half-open connection (peer dropped without FIN) gets detected
/// before the OS default of ~2h. Failures here are logged and
/// swallowed because they don't prevent the connection from working
/// (they just degrade tail-case behaviour).
fn tune_socket(stream: &TcpStream) {
    if let Err(e) = stream.set_nodelay(true) {
        warn!("set_nodelay failed: {e}");
    }
    let sock = socket2::SockRef::from(stream);
    let ka = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(60))
        .with_interval(Duration::from_secs(10));
    if let Err(e) = sock.set_tcp_keepalive(&ka) {
        warn!("set_tcp_keepalive failed: {e}");
    }
}

#[cfg(test)]
mod config_snapshot_tests;

#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/support/child.rs"]
pub(crate) mod test_child;

#[cfg(test)]
mod configuration_tests {
    use super::{DEFAULT_MAX_CONNECTIONS, bounded_max_connections, valid_max_connections};

    #[test]
    fn connection_limit_cannot_exceed_the_semaphore_capacity() {
        let max = tokio::sync::Semaphore::MAX_PERMITS;
        assert_eq!(valid_max_connections(0), None);
        assert_eq!(valid_max_connections(1), Some(1));
        assert_eq!(valid_max_connections(max), Some(max));
        assert_eq!(valid_max_connections(max + 1), None);
        assert_eq!(valid_max_connections(usize::MAX), None);
        assert!(
            valid_max_connections(DEFAULT_MAX_CONNECTIONS).is_some(),
            "the compiled default must remain constructible"
        );
        assert_eq!(bounded_max_connections(0), 1);
        assert_eq!(bounded_max_connections(usize::MAX), max);
    }
}

/// Thread-local allocation counting, active only under `cargo test`. A
/// trimmed copy of `skeg-vector`'s: this crate needs no bench-time variant,
/// only the test-time question "did this touch the heap".
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) mod counting_allocator {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicI64, AtomicIsize, AtomicPtr, AtomicU64, Ordering};

    /// Every thread's allocations together. Meaningful only in a process
    /// that runs one test: a test that needs it re-executes this binary with
    /// that test alone.
    static PROCESS_LIVE: AtomicIsize = AtomicIsize::new(0);
    static PROCESS_PEAK: AtomicIsize = AtomicIsize::new(0);
    /// What open source stores hold, set aside from the workspace's count.
    static SET_ASIDE: AtomicIsize = AtomicIsize::new(0);
    /// Source stores opening now: the workspace's count stands still meanwhile.
    static OPENING: AtomicIsize = AtomicIsize::new(0);
    /// The most the process held at once past what was set aside.
    static WORK_PEAK: AtomicIsize = AtomicIsize::new(0);

    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        /// The highest `LIVE` has been since the last reset. A measurement
        /// taken after the fact sees what a window KEPT, and a window that
        /// allocated a lot and freed it before returning looks identical to
        /// one that allocated nothing.
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }

    pub struct Counting;

    /// Bytes in front of every block: the [`ProcessWatch`] it was allocated
    /// under, zero for none, then its [`site_trace`] tag, zero for none. A
    /// free or a growth is then counted against a watch, or a site, only for
    /// a block it counted when it was made.
    const TAG: usize = 16;

    /// The block `System` holds for `layout`, tag in front.
    fn tagged(layout: Layout) -> Option<(Layout, usize)> {
        let head = layout.align().max(TAG);
        let full = Layout::from_size_align(layout.size().checked_add(head)?, head).ok()?;
        Some((full, head))
    }

    // SAFETY: every block is `System`'s, `head` bytes larger and aligned to
    // `head`, a multiple of the caller's alignment; the caller's pointer is
    // `head` past the block's start and the tag sits at the start. Nothing
    // here allocates.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let Some((full, head)) = tagged(layout) else {
                return std::ptr::null_mut();
            };
            let base = unsafe { System.alloc(full) };
            if base.is_null() {
                return base;
            }
            let watch = WATCH.load(Ordering::Acquire);
            unsafe { base.cast::<u64>().write(watch) };
            unsafe {
                base.cast::<u64>()
                    .add(1)
                    .write(site_trace::made(layout.size()))
            };
            if watch != 0 {
                margin_moved(-(layout.size() as i64), deficit_trace::ALLOC);
            }
            add(layout.size() as isize);
            unsafe { base.add(head) }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            // A layout that was allocated was tagged once already.
            let Some((full, head)) = tagged(layout) else {
                std::process::abort()
            };
            let base = unsafe { pointer.sub(head) };
            let watch = unsafe { base.cast::<u64>().read() };
            if watch != 0 && watch == WATCH.load(Ordering::Acquire) {
                margin_moved(layout.size() as i64, deficit_trace::ALLOC);
            }
            site_trace::freed(unsafe { base.cast::<u64>().add(1).read() }, layout.size());
            add(-(layout.size() as isize));
            unsafe { System.dealloc(base, full) };
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // A layout that was allocated was tagged once already.
            let Some((full, head)) = tagged(layout) else {
                std::process::abort()
            };
            let Some(grown) = new_size.checked_add(head) else {
                return std::ptr::null_mut();
            };
            let base = unsafe { pointer.sub(head) };
            let was = unsafe { base.cast::<u64>().read() };
            let site = unsafe { base.cast::<u64>().add(1).read() };
            let moved = unsafe { System.realloc(base, full, grown) };
            if moved.is_null() {
                return moved;
            }
            // The block's bytes move to the site that grew it.
            site_trace::freed(site, layout.size());
            unsafe { moved.cast::<u64>().add(1).write(site_trace::made(new_size)) };
            let watch = WATCH.load(Ordering::Acquire);
            unsafe { moved.cast::<u64>().write(watch) };
            if watch != 0 {
                // A block the watch counted moves by the difference; one
                // from before it is new to it, whole.
                let counted = if was == watch {
                    layout.size() as i64
                } else {
                    0
                };
                margin_moved(counted - new_size as i64, deficit_trace::ALLOC);
            }
            add(new_size as isize - layout.size() as isize);
            unsafe { moved.add(head) }
        }
    }

    thread_local! {
        /// While set, every allocation on this thread is checked against a
        /// governor's credit: `(governor, live when watching began)`.
        static WATCHED: Cell<Option<(*const crate::memory::MemoryGovernor, isize)>> = const { Cell::new(None) };
        /// The most this thread held past the credit at any allocation.
        static EXCESS: Cell<isize> = const { Cell::new(0) };
    }

    /// Whether this thread's allocations are being checked.
    #[must_use]
    pub fn watching() -> bool {
        WATCHED.with(|w| w.get().is_some())
    }

    /// Run `f` checking, at every allocation on this thread and every
    /// release or shrink of `governor`'s credit made from it, that what it
    /// holds since the start is inside that credit at that moment; the most
    /// it held past it, zero if never.
    pub fn excess_over(governor: &crate::memory::MemoryGovernor, f: impl FnOnce()) -> isize {
        excess_over_beside(governor, 0, f)
    }

    /// [`excess_over`], `aside` bytes counted as held from the start: the
    /// part of the credit that pays for memory this watch does not see
    /// freed, so the rest has to cover what it sees.
    pub fn excess_over_beside(
        governor: &crate::memory::MemoryGovernor,
        aside: isize,
        f: impl FnOnce(),
    ) -> isize {
        /// Disarms the watch however the call ends, unwinding included: the
        /// governor it points to may not outlive it.
        struct Disarm;
        impl Drop for Disarm {
            fn drop(&mut self) {
                let _ = WATCHED.try_with(|w| w.set(None));
            }
        }
        // One watch at a time: a nested one would reset the excess and
        // disarm the outer watch on its way out. Refused before touching it.
        assert!(
            WATCHED.with(|w| w.get().is_none()),
            "a watch inside a watch"
        );
        let base = LIVE.with(Cell::get) - aside;
        EXCESS.with(|e| e.set(0));
        WATCHED.with(|w| w.set(Some((std::ptr::from_ref(governor), base))));
        let disarm = Disarm;
        f();
        drop(disarm);
        EXCESS.with(Cell::get)
    }

    fn add(delta: isize) {
        let now = PROCESS_LIVE.fetch_add(delta, Ordering::AcqRel) + delta;
        PROCESS_PEAK.fetch_max(now, Ordering::AcqRel);
        if OPENING.load(Ordering::Acquire) == 0 {
            WORK_PEAK.fetch_max(now - SET_ASIDE.load(Ordering::Acquire), Ordering::AcqRel);
        }
        if delta > 0 {
            site_trace::high(now);
        }
        if delta > 0 {
            let _ = WATCHED.try_with(|w| {
                if let Some((governor, base)) = w.get() {
                    let held = LIVE.with(Cell::get) + delta - base;
                    // SAFETY: the governor outlives the call that set it; an
                    // atomic load, nothing allocated.
                    let credit = unsafe { &*governor }.reserved_bytes() as isize;
                    if held > credit {
                        let _ = EXCESS.try_with(|e| e.set(e.get().max(held - credit)));
                    }
                }
            });
        }
        // A thread that has already destroyed its locals is past counting.
        let _ = LIVE.try_with(|live| {
            let now = live.get() + delta;
            live.set(now);
            let _ = PEAK.try_with(|peak| {
                if now > peak.get() {
                    peak.set(now);
                }
            });
        });
    }

    /// What a [`ProcessWatch`] saw.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Watched {
        /// The most the process held past the watched governor's credit, at
        /// any allocation or any release of credit; zero if never.
        pub deficit: i64,
        /// Bytes live when the watch began: outside it, whether they are
        /// freed inside it or not.
        pub unwatched: isize,
        /// The governor's credit when the watch began: room it starts with,
        /// whatever it covers from before.
        pub credit: i64,
    }

    /// The governor a [`ProcessWatch`] checks the process against; while a
    /// watch is being set up, [`ARMING`], which matches no governor.
    static WATCHED_GOVERNOR: AtomicPtr<crate::memory::MemoryGovernor> =
        AtomicPtr::new(std::ptr::null_mut());
    /// The watch blocks are tagged with now; zero for none.
    static WATCH: AtomicU64 = AtomicU64::new(0);
    /// The last watch's number: each one is new, so a block a finished
    /// watch counted is never taken for one the next counts.
    static WATCHES: AtomicU64 = AtomicU64::new(0);
    const ARMING: *mut crate::memory::MemoryGovernor = std::ptr::dangling_mut();
    /// Its credit minus what the process allocated since the watch began
    /// and holds. Allocations, frees, reservations and releases all move
    /// this one atomic, so each is a point in a single order: a check never
    /// sets a heap read at one instant against a credit read at another.
    static MARGIN: AtomicI64 = AtomicI64::new(0);
    /// The lowest `MARGIN` reached after a move that could lower it.
    static LOWEST: AtomicI64 = AtomicI64::new(0);

    fn margin_moved(delta: i64, kind: u8) {
        let after = MARGIN.fetch_add(delta, Ordering::AcqRel) + delta;
        if delta < 0 {
            let lowest = LOWEST.fetch_min(after, Ordering::AcqRel);
            if after < lowest && after < 0 {
                deficit_trace::record(kind, -after, -delta);
            }
        }
    }

    /// The entry and close of a diagnostic trace written from inside the
    /// allocator by any thread. A writer counts itself in BEFORE it looks at
    /// `armed`, and the closer clears `armed` BEFORE it looks at the count,
    /// both sequentially consistent: either the writer sees the trace closed
    /// and writes nothing, or the closer sees the writer and waits for it to
    /// leave. A writer leaves only once everything it writes is written, with
    /// a release the closer's wait acquires, so what the closer reads after
    /// the wait is complete. Opening again waits for the same count to be
    /// zero, so no reset runs under a write either. One controller at a
    /// time: opening and closing are the test's, never concurrent.
    pub struct TraceGate {
        armed: std::sync::atomic::AtomicBool,
        writers: std::sync::atomic::AtomicUsize,
    }

    impl TraceGate {
        pub const fn new() -> Self {
            Self {
                armed: std::sync::atomic::AtomicBool::new(false),
                writers: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        /// Count in; `false`, counted out again, when the trace is closed.
        fn enter(&self) -> bool {
            use std::sync::atomic::Ordering::SeqCst;
            self.writers.fetch_add(1, SeqCst);
            if self.armed.load(SeqCst) {
                return true;
            }
            self.writers.fetch_sub(1, SeqCst);
            false
        }

        /// Count out, after the last write.
        fn leave(&self) {
            self.writers
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }

        fn wait_for_writers(&self) {
            while self.writers.load(std::sync::atomic::Ordering::SeqCst) != 0 {
                std::hint::spin_loop();
            }
        }

        /// Reset with no writer inside, then admit writers.
        fn open(&self, reset: impl FnOnce()) {
            use std::sync::atomic::Ordering::SeqCst;
            assert!(!self.armed.load(SeqCst), "a trace opened twice");
            self.wait_for_writers();
            reset();
            self.armed.store(true, SeqCst);
        }

        /// Refuse new writers and wait for those already inside.
        fn close(&self) {
            self.armed.store(false, std::sync::atomic::Ordering::SeqCst);
            self.wait_for_writers();
        }
    }

    /// The return addresses of the calling stack, read from the frame
    /// records into `out`, nothing allocated; the number read.
    ///
    /// Only on aarch64 macOS, whose ABI keeps every frame record linked
    /// through x29 (the Rust target keeps frame pointers there as well);
    /// elsewhere nothing is read. A link is followed only while the record
    /// lies inside this thread's own stack, as the thread library reports
    /// it, is 8-aligned and higher than the one before: the walk never reads
    /// outside the stack, whatever a frame holds.
    #[inline(always)]
    fn stack_frames(out: &mut [usize]) -> usize {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            unsafe extern "C" {
                fn pthread_self() -> usize;
                fn pthread_get_stackaddr_np(thread: usize) -> *mut u8;
                fn pthread_get_stacksize_np(thread: usize) -> usize;
            }
            // SAFETY: the thread library's own description of the calling
            // thread's stack: its top and its size, plain reads.
            let (high, size) = unsafe {
                let t = pthread_self();
                (
                    pthread_get_stackaddr_np(t) as usize,
                    pthread_get_stacksize_np(t),
                )
            };
            let low = high.saturating_sub(size);
            let mut fp: usize;
            // SAFETY: reads x29, nothing else.
            unsafe { std::arch::asm!("mov {}, x29", out(reg) fp) };
            let mut n = 0;
            while n < out.len() {
                if fp % 8 != 0 || fp < low || fp.saturating_add(16) > high {
                    break;
                }
                // SAFETY: the record's 16 bytes lie inside this thread's
                // stack, checked just above, which is mapped while it runs.
                let (next, lr) = unsafe { (*(fp as *const usize), *((fp + 8) as *const usize)) };
                out[n] = lr;
                n += 1;
                if next <= fp {
                    break;
                }
                fp = next;
            }
            n
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        {
            let _ = out;
            0
        }
    }

    /// The load address of this executable, for symbolising printed frames.
    fn image_base() -> usize {
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn _dyld_get_image_header(index: u32) -> *const u8;
            }
            // SAFETY: image 0 is this executable, loaded for the process's life.
            unsafe { _dyld_get_image_header(0) as usize }
        }
        #[cfg(not(target_os = "macos"))]
        0
    }

    fn frames_text(frames: &[usize]) -> String {
        frames
            .iter()
            .take_while(|a| **a != 0)
            .map(|a| format!("{a:#x}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Where a watch's deficit grew: each time it reaches a new most, the
    /// event - an allocation or a release of credit - its deficit and bytes,
    /// and the return addresses of the stack that made it. Symbolised after
    /// the measurement (the parent runs `atos` on the addresses printed with
    /// the image's base). Diagnosis only: a qualification watches with this
    /// disarmed. It sees NEW deficits only; heap the credit covers leaves no
    /// event here (see [`site_trace`]).
    pub mod deficit_trace {
        use std::cell::UnsafeCell;
        use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicUsize, Ordering};

        pub const ALLOC: u8 = 1;
        pub const CREDIT: u8 = 2;
        const EVENTS: usize = 128;
        const FRAMES: usize = 48;

        /// The events of one trace. A slot is written only by the writer that
        /// took its index, inside the gate, and marked ready once written.
        pub(super) struct EventLog {
            gate: super::TraceGate,
            next: AtomicUsize,
            kind: [AtomicU8; EVENTS],
            deficit: [AtomicI64; EVENTS],
            bytes: [AtomicI64; EVENTS],
            ready: [AtomicBool; EVENTS],
            stacks: UnsafeCell<[[usize; FRAMES]; EVENTS]>,
            /// Test hook: a writer that took a slot waits here while set.
            #[allow(dead_code)]
            pub(super) hold_after_slot: AtomicBool,
            pub(super) held: AtomicBool,
        }

        // SAFETY: `stacks[i]` is written only by the writer holding index
        // `i`, inside the gate; it is read only after `close` has waited every
        // writer out, and only where `ready[i]` says the write is complete.
        unsafe impl Sync for EventLog {}

        /// One event as read after the trace closed.
        #[derive(Debug)]
        pub(super) struct Event {
            pub(super) kind: u8,
            pub(super) deficit: i64,
            pub(super) bytes: i64,
            pub(super) frames: [usize; FRAMES],
        }

        impl EventLog {
            pub(super) const fn new() -> Self {
                Self {
                    gate: super::TraceGate::new(),
                    next: AtomicUsize::new(0),
                    kind: [const { AtomicU8::new(0) }; EVENTS],
                    deficit: [const { AtomicI64::new(0) }; EVENTS],
                    bytes: [const { AtomicI64::new(0) }; EVENTS],
                    ready: [const { AtomicBool::new(false) }; EVENTS],
                    stacks: UnsafeCell::new([[0; FRAMES]; EVENTS]),
                    hold_after_slot: AtomicBool::new(false),
                    held: AtomicBool::new(false),
                }
            }

            pub(super) fn arm(&self) {
                self.gate.open(|| {
                    self.next.store(0, Ordering::Relaxed);
                    for r in &self.ready {
                        r.store(false, Ordering::Relaxed);
                    }
                });
            }

            pub(super) fn record(&self, kind: u8, deficit: i64, bytes: i64) {
                if !self.gate.enter() {
                    return;
                }
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i < EVENTS {
                    while self.hold_after_slot.load(Ordering::Acquire) {
                        self.held.store(true, Ordering::Release);
                        std::hint::spin_loop();
                    }
                    self.kind[i].store(kind, Ordering::Relaxed);
                    self.deficit[i].store(deficit, Ordering::Relaxed);
                    self.bytes[i].store(bytes, Ordering::Relaxed);
                    // SAFETY: slot `i` is this writer's alone (see `Sync`).
                    let slot = unsafe { &mut (*self.stacks.get())[i] };
                    *slot = [0; FRAMES];
                    super::stack_frames(slot);
                    self.ready[i].store(true, Ordering::Release);
                }
                self.gate.leave();
            }

            /// Close, wait for writers inside, and read the complete events;
            /// with the number of events past the log's room.
            pub(super) fn close(&self) -> (Vec<Event>, usize) {
                self.gate.close();
                let taken = self.next.load(Ordering::Relaxed);
                let events = (0..taken.min(EVENTS))
                    .filter(|&i| self.ready[i].load(Ordering::Acquire))
                    .map(|i| Event {
                        kind: self.kind[i].load(Ordering::Relaxed),
                        deficit: self.deficit[i].load(Ordering::Relaxed),
                        bytes: self.bytes[i].load(Ordering::Relaxed),
                        // SAFETY: closed and waited out; slot `i` is ready.
                        frames: unsafe { (*self.stacks.get())[i] },
                    })
                    .collect();
                (events, taken.saturating_sub(EVENTS))
            }
        }

        static LOG: EventLog = EventLog::new();

        pub fn arm() {
            LOG.arm();
        }

        pub(in super::super) fn record(kind: u8, deficit: i64, bytes: i64) {
            LOG.record(kind, deficit, bytes);
        }

        /// Close and print each event: `DEFICIT-EVENT kind deficit bytes base
        /// addr...`, `base` the image's load address, then the number lost.
        pub fn print() {
            let (events, lost) = LOG.close();
            let base = super::image_base();
            for e in &events {
                println!(
                    "DEFICIT-EVENT kind={} deficit={} bytes={} base={base:#x} {}",
                    if e.kind == CREDIT { "credit" } else { "alloc" },
                    e.deficit,
                    e.bytes,
                    super::frames_text(&e.frames)
                );
            }
            println!("DEFICIT-EVENTS recorded={} lost={lost}", events.len());
        }
    }

    /// Heap held per allocation site while a trace is open: each block made
    /// inside it is tagged with its site - the return addresses of the stack
    /// that made it - and its bytes are added to that site's live count, and
    /// taken off when it is freed or moved. At every new high of the
    /// process's live heap, at least [`site_trace::STEP`] above the last one
    /// taken, every site's live count is copied: the copy taken last is the
    /// sites' share at the window's peak, within `STEP`. Atomic counts, read
    /// one by one while other threads move them: a copy is a diagnosis, not a
    /// consistent cut. Diagnosis only, armed by a phase named in
    /// `SKEG_SITE_TRACE`; a qualification runs with it closed.
    pub mod site_trace {
        use std::cell::UnsafeCell;
        use std::sync::atomic::{
            AtomicBool, AtomicI64, AtomicIsize, AtomicU32, AtomicU64, AtomicUsize, Ordering,
        };

        const SITES: usize = 4096;
        const FRAMES: usize = 24;
        /// The frames a site is keyed on: past the allocator's own.
        const KEY_FRAMES: usize = 16;
        pub const STEP: isize = 4 << 10;

        struct Sites {
            gate: super::TraceGate,
            /// The trace's number, in a tag's high half: a block from another
            /// trace is not taken for one of this.
            generation: AtomicU32,
            keys: [AtomicU64; SITES],
            live: [AtomicI64; SITES],
            most: [AtomicI64; SITES],
            at_peak: [AtomicI64; SITES],
            ready: [AtomicBool; SITES],
            frames: UnsafeCell<[[usize; FRAMES]; SITES]>,
            /// The process live heap when the copy was taken; the most seen.
            copied_at: AtomicIsize,
            /// The process live heap when the trace opened.
            start: AtomicIsize,
            copying: AtomicBool,
            full: AtomicUsize,
        }

        // SAFETY: `frames[i]` is written once, by the writer whose CAS put
        // its key in `keys[i]`, inside the gate; read only after `close` and
        // only where `ready[i]` says it is complete.
        unsafe impl Sync for Sites {}

        static T: Sites = Sites {
            gate: super::TraceGate::new(),
            generation: AtomicU32::new(0),
            keys: [const { AtomicU64::new(0) }; SITES],
            live: [const { AtomicI64::new(0) }; SITES],
            most: [const { AtomicI64::new(0) }; SITES],
            at_peak: [const { AtomicI64::new(0) }; SITES],
            ready: [const { AtomicBool::new(false) }; SITES],
            frames: UnsafeCell::new([[0; FRAMES]; SITES]),
            copied_at: AtomicIsize::new(0),
            start: AtomicIsize::new(0),
            copying: AtomicBool::new(false),
            full: AtomicUsize::new(0),
        };

        pub fn open() {
            T.gate.open(|| {
                T.generation.fetch_add(1, Ordering::Relaxed);
                for i in 0..SITES {
                    T.keys[i].store(0, Ordering::Relaxed);
                    T.live[i].store(0, Ordering::Relaxed);
                    T.most[i].store(0, Ordering::Relaxed);
                    T.at_peak[i].store(0, Ordering::Relaxed);
                    T.ready[i].store(false, Ordering::Relaxed);
                }
                let live = super::process_live_bytes();
                T.copied_at.store(live, Ordering::Relaxed);
                T.start.store(live, Ordering::Relaxed);
                T.full.store(0, Ordering::Relaxed);
            });
        }

        /// The tag of a block of `bytes` made now: `generation << 32 | site
        /// + 1`, zero when no trace is open or the table is full.
        #[inline(never)]
        pub(super) fn made(bytes: usize) -> u64 {
            if !T.gate.enter() {
                return 0;
            }
            let mut stack = [0usize; FRAMES];
            let n = super::stack_frames(&mut stack);
            // FNV over the frames: a call path, not just the caller.
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for a in &stack[..n.min(KEY_FRAMES)] {
                h = (h ^ *a as u64).wrapping_mul(0x0100_0000_01b3);
            }
            let h = h.max(1);
            let mut tag = 0;
            let mut i = (h as usize) % SITES;
            for _ in 0..SITES {
                match T.keys[i].compare_exchange(0, h, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => {
                        // SAFETY: this writer's CAS claimed site `i`.
                        unsafe { (*T.frames.get())[i] = stack };
                        T.ready[i].store(true, Ordering::Release);
                    }
                    Err(k) if k == h => {}
                    Err(_) => {
                        i = (i + 1) % SITES;
                        continue;
                    }
                }
                let now = T.live[i].fetch_add(bytes as i64, Ordering::Relaxed) + bytes as i64;
                T.most[i].fetch_max(now, Ordering::Relaxed);
                tag = (u64::from(T.generation.load(Ordering::Relaxed)) << 32) | (i as u64 + 1);
                break;
            }
            if tag == 0 {
                T.full.fetch_add(1, Ordering::Relaxed);
            }
            T.gate.leave();
            tag
        }

        /// A block tagged `tag` gave back `bytes`.
        pub(super) fn freed(tag: u64, bytes: usize) {
            if tag == 0 || !T.gate.enter() {
                return;
            }
            if (tag >> 32) as u32 == T.generation.load(Ordering::Relaxed) {
                let i = (tag & 0xffff_ffff) as usize - 1;
                T.live[i].fetch_sub(bytes as i64, Ordering::Relaxed);
            }
            T.gate.leave();
        }

        /// The process's live heap is `now`, a new high: copy every site's
        /// count when it is `STEP` past the last copy. One copier at a time;
        /// a high reached while another copies is skipped.
        pub(super) fn high(now: isize) {
            if now < T.copied_at.load(Ordering::Relaxed) + STEP || !T.gate.enter() {
                return;
            }
            if T.copying
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                if now >= T.copied_at.load(Ordering::Relaxed) + STEP {
                    for i in 0..SITES {
                        T.at_peak[i].store(T.live[i].load(Ordering::Relaxed), Ordering::Relaxed);
                    }
                    T.copied_at.store(now, Ordering::Relaxed);
                }
                T.copying.store(false, Ordering::Release);
            }
            T.gate.leave();
        }

        /// Close the trace and print it under `label`: one `SITE-TRACE`
        /// line, then each site with heap at the copy or at its own most,
        /// largest at the copy first.
        pub fn close(label: &str) {
            T.gate.close();
            let base = super::image_base();
            let mut sites: Vec<(i64, i64, i64, [usize; FRAMES])> = (0..SITES)
                .filter(|&i| T.ready[i].load(Ordering::Acquire))
                .map(|i| {
                    // SAFETY: closed and waited out; site `i` is ready.
                    let frames = unsafe { (*T.frames.get())[i] };
                    (
                        T.at_peak[i].load(Ordering::Relaxed),
                        T.most[i].load(Ordering::Relaxed),
                        T.live[i].load(Ordering::Relaxed),
                        frames,
                    )
                })
                .filter(|s| s.0 != 0 || s.1 != 0)
                .collect();
            sites.sort_by_key(|s| std::cmp::Reverse(s.0));
            eprintln!(
                "SITE-TRACE {label} start={} copied_at={} sites={} full={} step={STEP} base={base:#x}",
                T.start.load(Ordering::Relaxed),
                T.copied_at.load(Ordering::Relaxed),
                sites.len(),
                T.full.load(Ordering::Relaxed)
            );
            for (at_peak, most, end, frames) in &sites {
                eprintln!(
                    "SITE {label} at_peak={at_peak} most={most} end={end} {}",
                    super::frames_text(frames)
                );
            }
        }
    }

    mod trace_tests {
        use super::deficit_trace::{ALLOC, CREDIT, EventLog};
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        fn log() -> &'static EventLog {
            Box::leak(Box::new(EventLog::new()))
        }

        /// A writer that took its slot and has not written it yet, the trace
        /// closed meanwhile from another thread: the close waits for it, and
        /// reads the slot as written, not before.
        #[test]
        fn a_trace_closed_under_a_writer_waits_for_it_and_reads_its_slot_whole() {
            let log = log();
            log.arm();
            log.hold_after_slot.store(true, Ordering::Release);
            let writer = std::thread::spawn(move || log.record(CREDIT, 7, 9));
            while !log.held.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let (tx, rx) = std::sync::mpsc::channel();
            let closer = std::thread::spawn(move || {
                let read = log.close();
                tx.send(()).unwrap();
                read
            });
            assert!(
                rx.recv_timeout(Duration::from_millis(300)).is_err(),
                "the trace closed with a writer inside its slot"
            );
            log.hold_after_slot.store(false, Ordering::Release);
            writer.join().unwrap();
            let (events, lost) = closer.join().unwrap();
            assert_eq!(lost, 0);
            assert_eq!(events.len(), 1, "{events:?}");
            assert_eq!(
                (events[0].kind, events[0].deficit, events[0].bytes),
                (CREDIT, 7, 9)
            );
            // Closed: a later writer writes nothing.
            log.record(ALLOC, 1, 1);
            log.arm();
            assert!(
                log.close().0.is_empty(),
                "a write after the close, or the reopen kept the last trace's events"
            );
        }

        /// Past the log's room events are counted as lost, not overwritten.
        #[test]
        fn events_past_the_log_s_room_are_counted_lost() {
            let log = log();
            log.arm();
            for d in 0..130 {
                log.record(ALLOC, d, 1);
            }
            let (events, lost) = log.close();
            assert_eq!((events.len(), lost), (128, 2));
            assert_eq!(events.last().map(|e| e.deficit), Some(127));
        }
    }

    /// Every thread of the process checked against one governor's credit,
    /// at every allocation and every release or shrink of that credit.
    pub struct ProcessWatch {
        _governor: std::sync::Arc<crate::memory::MemoryGovernor>,
        unwatched: isize,
        credit: i64,
    }

    impl ProcessWatch {
        /// Arm on `governor`, with nothing moving its credit meanwhile.
        ///
        /// # Panics
        ///
        /// If a watch is already armed.
        #[must_use]
        pub fn arm(governor: &std::sync::Arc<crate::memory::MemoryGovernor>) -> Self {
            // Taken before anything is touched: a watch inside a watch is
            // refused with the outer one's state as it was.
            let taken = WATCHED_GOVERNOR.compare_exchange(
                std::ptr::null_mut(),
                ARMING,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            assert!(taken.is_ok(), "a process watch inside a process watch");
            skeg_core::failpoint::detach_gate::prime();
            let credit = i64::try_from(governor.reserved_bytes()).expect("a credit within i64");
            MARGIN.store(credit, Ordering::Release);
            LOWEST.store(credit.min(0), Ordering::Release);
            let unwatched = process_live_bytes();
            WATCHED_GOVERNOR.store(
                std::sync::Arc::as_ptr(governor).cast_mut(),
                Ordering::Release,
            );
            WATCH.store(
                WATCHES.fetch_add(1, Ordering::AcqRel) + 1,
                Ordering::Release,
            );
            Self {
                _governor: std::sync::Arc::clone(governor),
                unwatched,
                credit,
            }
        }

        #[must_use]
        pub fn finish(self) -> Watched {
            Watched {
                deficit: -LOWEST.load(Ordering::Acquire).min(0),
                unwatched: self.unwatched,
                credit: self.credit,
            }
        }
    }

    impl Drop for ProcessWatch {
        fn drop(&mut self) {
            WATCH.store(0, Ordering::Release);
            WATCHED_GOVERNOR.store(std::ptr::null_mut(), Ordering::Release);
        }
    }

    /// A move of `governor`'s credit by `delta` bytes, for a watch on it:
    /// the process's, and this thread's after a release.
    pub fn credit_moved(governor: *const crate::memory::MemoryGovernor, delta: i64) {
        if std::ptr::eq(WATCHED_GOVERNOR.load(Ordering::Acquire), governor) {
            margin_moved(delta, deficit_trace::CREDIT);
        }
        if delta < 0 {
            let _ = WATCHED.try_with(|w| {
                if let Some((watched, base)) = w.get().filter(|(g, _)| std::ptr::eq(*g, governor)) {
                    let held = LIVE.with(Cell::get) - base;
                    // SAFETY: as in `add`; an atomic load, nothing allocated.
                    let credit = unsafe { &*watched }.reserved_bytes() as isize;
                    if held > credit {
                        let _ = EXCESS.try_with(|e| e.set(e.get().max(held - credit)));
                    }
                }
            });
        }
    }

    /// Bytes the whole process has allocated and not freed.
    #[must_use]
    pub fn process_live_bytes() -> isize {
        PROCESS_LIVE.load(Ordering::Acquire)
    }

    /// Start a process-wide window at what is live now.
    pub fn process_reset_peak() {
        PROCESS_PEAK.store(PROCESS_LIVE.load(Ordering::Acquire), Ordering::Release);
    }

    /// The most the process held at once since [`process_reset_peak`].
    #[must_use]
    pub fn process_peak_bytes() -> isize {
        PROCESS_PEAK.load(Ordering::Acquire)
    }

    /// Give back to an enclosing window the peak it had before an inner one
    /// reset it.
    pub fn process_raise_peak(to: isize) {
        PROCESS_PEAK.fetch_max(to, Ordering::AcqRel);
    }

    /// The process's heap less what open source stores hold: what a
    /// verification works in beside them.
    #[must_use]
    pub fn process_work_bytes() -> isize {
        PROCESS_LIVE.load(Ordering::Acquire) - SET_ASIDE.load(Ordering::Acquire)
    }

    /// Start a workspace window at what it holds now.
    pub fn process_reset_work_peak() {
        WORK_PEAK.store(process_work_bytes(), Ordering::Release);
    }

    /// The most the workspace held at once since [`process_reset_work_peak`],
    /// counted at every allocation and free.
    #[must_use]
    pub fn process_work_peak_bytes() -> isize {
        WORK_PEAK.load(Ordering::Acquire)
    }

    /// A source store begins to open: what the process holds now. Until
    /// [`source_opened`], the workspace's count stands still.
    #[must_use]
    pub fn source_opening() -> isize {
        OPENING.fetch_add(1, Ordering::AcqRel);
        PROCESS_LIVE.load(Ordering::Acquire)
    }

    /// The store opened since `mark` holds what the process gained: set
    /// aside until [`source_closed`] gives it back. Returns it.
    pub fn source_opened(mark: isize) -> isize {
        let resident = PROCESS_LIVE.load(Ordering::Acquire) - mark;
        SET_ASIDE.fetch_add(resident, Ordering::AcqRel);
        OPENING.fetch_sub(1, Ordering::AcqRel);
        resident
    }

    /// A store that held `resident` closed: the workspace counts what it left.
    pub fn source_closed(resident: isize) {
        SET_ASIDE.fetch_sub(resident, Ordering::AcqRel);
    }

    /// Bytes this thread has allocated and not freed, as the allocator saw it.
    #[must_use]
    pub fn live_bytes() -> isize {
        LIVE.with(Cell::get)
    }

    /// Start a window: the peak follows what is live from here on.
    pub fn reset_peak() {
        let live = LIVE.with(Cell::get);
        PEAK.with(|peak| peak.set(live));
    }

    /// The highest live total seen since [`reset_peak`].
    #[must_use]
    pub fn peak_bytes() -> isize {
        PEAK.with(Cell::get)
    }
}

#[cfg(test)]
mod process_watch_tests;

#[cfg(test)]
#[global_allocator]
static COUNTING: counting_allocator::Counting = counting_allocator::Counting;
