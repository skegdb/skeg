// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A named ingress budget against the headroom the platform reports, which only
//! a source can stage on any host: refused by the bind, on both constructors,
//! rather than reduced in silence. A real cgroup is a Linux evidence cell.

use std::sync::Arc;

use skeg_server::memory::{Headroom, MemoryGovernor, MemorySource};
use skeg_server::{DEFAULT_RW_TIER, IngressSettings, Server};

const MIB: u64 = 1 << 20;
const LIMIT: u64 = 1024 * MIB;

#[derive(Debug)]
struct Stage(Headroom);

impl MemorySource for Stage {
    fn headroom(&self) -> Headroom {
        self.0
    }
}

fn governor(headroom: Headroom) -> Result<Arc<MemoryGovernor>, String> {
    MemoryGovernor::new(Arc::new(Stage(headroom)), Some(LIMIT), None).map(Arc::new)
}

fn budget(bytes: u64) -> IngressSettings {
    IngressSettings {
        budget_bytes: Some(bytes),
        ..IngressSettings::default()
    }
}

/// 256 MiB of headroom leave 192 after the governor's default reserve of 64.
#[tokio::test]
async fn a_read_write_bind_refuses_a_budget_the_platform_cannot_give() {
    let dir = tempfile::tempdir().unwrap();
    let bind = |bytes: u64| {
        let memory = governor(Headroom::Known(256 * MIB)).unwrap();
        let path = dir.path().to_path_buf();
        async move {
            Server::bind_full_governed(
                "127.0.0.1:0",
                &path,
                1,
                0,
                false,
                false,
                DEFAULT_RW_TIER,
                memory,
                budget(bytes),
            )
            .await
        }
    };
    let refused = bind(512 * MIB)
        .await
        .err()
        .expect("512 MiB does not fit 192")
        .to_string();
    assert!(
        refused.contains("memory.ingress_budget_bytes 536870912"),
        "{refused}"
    );
    let served = bind(192 * MIB).await.expect("192 MiB fits");
    assert_eq!(served.ingress().cap().bytes(), 192 * MIB);
}

#[tokio::test]
async fn a_serving_bind_refuses_a_budget_the_platform_cannot_give() {
    let dir = tempfile::tempdir().unwrap();
    drop(
        Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 0)
            .await
            .unwrap(),
    );
    let memory = governor(Headroom::Known(256 * MIB)).unwrap();
    let refused = Server::bind_serve_governed(
        "127.0.0.1:0",
        dir.path(),
        DEFAULT_RW_TIER,
        0,
        false,
        false,
        memory,
        budget(512 * MIB),
    )
    .await
    .err()
    .expect("512 MiB does not fit 192")
    .to_string();
    assert!(
        refused.contains("memory.ingress_budget_bytes 536870912"),
        "{refused}"
    );
}

/// Too little headroom for the reserve: the governor refuses, naming both.
#[test]
fn headroom_under_the_reserve_refuses_the_governor() {
    let refused =
        governor(Headroom::Known(32 * MIB)).expect_err("32 MiB does not hold the reserve");
    assert!(refused.contains("memory reserve"), "{refused}");
}

/// With no ceiling to compare with, the figure stands: nothing reduces it.
#[test]
fn with_no_ceiling_known_a_named_budget_stands() {
    for headroom in [Headroom::Unlimited, Headroom::Unknown] {
        let governor = MemoryGovernor::new(Arc::new(Stage(headroom)), None, None).unwrap();
        let cap = skeg_server::IngressBudget::configured_cap(&governor, budget(512 * MIB), 1 << 20)
            .unwrap();
        assert_eq!(cap.bytes(), 512 * MIB, "{headroom:?}");
    }
}
