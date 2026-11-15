// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A listener on a runtime of its own, for tests that end the listener whole
//! while a shard keeps working.

use std::sync::Arc;
use std::time::Duration;

use skeg_server::Server;
use skeg_server::ingress::IngressBudget;

/// A listener on a runtime of its own, so that a test can end it whole: every
/// task of the listener - the server, its connections, whatever they spawned -
/// is gone once [`OwnRuntime::end`] returns. The shards run on threads of their
/// own; the test keeps them, so they outlive the listener and are joined only
/// when this is dropped.
pub struct OwnRuntime {
    rt: Option<tokio::runtime::Runtime>,
    _shards: skeg_server::shard::ShardSet,
    _dir: tempfile::TempDir,
}

impl OwnRuntime {
    /// A listener on its own runtime; each shard's VSEARCH walks on a pool of
    /// `workers` threads (none: inline on the shard).
    pub fn start(
        ingress: &Arc<IngressBudget>,
        native: bool,
        workers: usize,
    ) -> (std::net::SocketAddr, Self) {
        let ingress = Arc::clone(ingress);
        // A runtime is neither built nor dropped inside another's context.
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("runtime");
            let dir = tempfile::tempdir().expect("tempdir");
            let addr = rt.block_on(async {
                let server = if workers == 0 {
                    Server::bind("127.0.0.1:0", dir.path()).await
                } else {
                    Server::bind_full(
                        "127.0.0.1:0",
                        dir.path(),
                        2,
                        workers,
                        false,
                        skeg_server::DEFAULT_RW_TIER,
                    )
                    .await
                };
                let server = server
                    .expect("bind")
                    .with_ingress_budget(ingress)
                    .with_max_connections(8);
                let addr = server.local_addr().expect("addr");
                let shards = server.shards().clone();
                let never = std::future::pending::<std::io::Result<()>>();
                let zero = Duration::from_millis(0);
                tokio::spawn(async move {
                    let _ = if native {
                        server.run_until_with_timeout(never, zero).await
                    } else {
                        server.run_resp3_until_with_timeout(never, zero).await
                    };
                });
                (addr, shards)
            });
            let (addr, shards) = addr;
            (
                addr,
                Self {
                    rt: Some(rt),
                    _shards: shards,
                    _dir: dir,
                },
            )
        })
        .join()
        .expect("listener runtime")
    }

    /// Ends the listener's runtime and returns once all its tasks are dropped.
    pub fn end(&mut self) {
        if let Some(rt) = self.rt.take() {
            std::thread::spawn(move || drop(rt))
                .join()
                .expect("runtime dropped");
        }
    }
}

impl Drop for OwnRuntime {
    fn drop(&mut self) {
        self.end();
    }
}

/// Releases a search gate however the test ends, so a failed assertion does
/// not leave a shard parked.
pub struct Gate(pub skeg_server::failpoint::SearchFailpoint, pub String);

impl Drop for Gate {
    fn drop(&mut self) {
        skeg_server::failpoint::release_search_gate_at(self.0, &self.1);
    }
}
