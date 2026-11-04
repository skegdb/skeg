// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A tenant backend mounted on the native wire must be refused, not ignored.
//!
//! `docs/deployment.md` states that the native listener is an unauthenticated
//! single-tenant interface. The dispatch honours that for the handler and not
//! for the caller: it passes the backend to the RESP3 branch and drops it on
//! the native one, so a native listener with a backend mounted serves every
//! tenant's keys unscoped while the startup log reports `tenant = true`.
//!
//! The shipped binaries do not reach this state, but `skeg-server` is a
//! published crate and a consumer composes the two calls directly.

use std::sync::Arc;
use std::time::Duration;

use skeg_server::{Server, TenantBackend, TenantId};

/// The smallest backend the trait admits: the two methods without defaults.
struct NoTenants;

impl TenantBackend for NoTenants {
    fn verify_login(&self, _user: &str, _password: &[u8]) -> Option<TenantId> {
        None
    }

    fn has_tenant(&self, _id: TenantId) -> bool {
        false
    }
}

/// Bounded on purpose. Before the guard exists `run()` never returns - it
/// serves - and an unbounded await here would hang the suite instead of
/// failing it, so a missing guard becomes a bounded test failure.
const REFUSAL_DEADLINE: Duration = Duration::from_secs(5);

#[tokio::test]
async fn the_native_wire_refuses_a_mounted_tenant_backend() {
    let dir = tempfile::tempdir().expect("tempdir");
    let server = Server::bind("127.0.0.1:0", dir.path())
        .await
        .expect("bind")
        .with_tenant_backend(Arc::new(NoTenants));

    let outcome = tokio::time::timeout(REFUSAL_DEADLINE, server.run())
        .await
        .expect(
            "the native wire accepted connections with a tenant backend mounted: \
             it is serving every tenant's keys unscoped",
        );

    let error = outcome.expect_err("a mounted tenant backend must refuse the native wire");
    assert_eq!(
        error.kind(),
        std::io::ErrorKind::InvalidInput,
        "the refusal is a configuration error, not an I/O failure: {error}"
    );
    assert!(
        error.to_string().contains("native"),
        "the message must name the wire that cannot honour the backend: {error}"
    );
}

#[tokio::test]
async fn the_native_wire_still_serves_without_a_backend() {
    // The refusal must be about the backend, not about the native wire: a
    // single-tenant native server keeps serving until its shutdown fires.
    let dir = tempfile::tempdir().expect("tempdir");
    let server = Server::bind("127.0.0.1:0", dir.path()).await.expect("bind");
    let (stop, rx) = tokio::sync::oneshot::channel::<()>();

    let served = tokio::spawn(async move {
        server
            .run_until(async move {
                let _ = rx.await;
                Ok(())
            })
            .await
    });

    stop.send(()).expect("the server is still listening");
    served
        .await
        .expect("the server task panicked")
        .expect("a native server without a backend must serve and shut down cleanly");
}
