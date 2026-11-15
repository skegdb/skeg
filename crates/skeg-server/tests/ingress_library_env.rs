// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A library caller's server takes no ingress value from the environment: the
//! values come resolved, from the binary. One test, alone in its process, because
//! it sets the variables.

use std::time::Duration;

use skeg_server::{IngressCap, Server};

#[tokio::test]
async fn no_environment_reaches_a_library_caller() {
    for name in [
        "SKEG_INGRESS_BUDGET_BYTES",
        "SKEG_MEMORY__INGRESS_BUDGET_BYTES",
    ] {
        // SAFETY: the only test of this binary, before anything reads the environment.
        unsafe { std::env::set_var(name, "12345") };
    }
    for name in ["SKEG_INGRESS_STALL_MS", "SKEG_MEMORY__INGRESS_STALL_MS"] {
        // SAFETY: as above.
        unsafe { std::env::set_var(name, "7") };
    }
    let dir = tempfile::tempdir().unwrap();
    let server = Server::bind("127.0.0.1:0", dir.path()).await.unwrap();
    assert!(
        !matches!(
            server.ingress().cap(),
            IngressCap::Room(12345) | IngressCap::Default(12345)
        ),
        "{:?}",
        server.ingress().cap()
    );
    assert_eq!(server.ingress().stall(), Duration::from_millis(500));
}
