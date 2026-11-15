// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The configuration schema's defaults and bounds, held to this build: the
//! engine is the source of each, the schema a copy checked against it.

use serde_json::{Value, json};
use skeg_config::schema::{Kind, SETTINGS, Setting, index_settings};
use skeg_vector::QuantKind;

fn setting(path: &str) -> &'static Setting {
    SETTINGS
        .iter()
        .find(|s| s.path == path)
        .unwrap_or_else(|| panic!("{path} is not in the schema"))
}

fn default(path: &str) -> Value {
    serde_json::from_str(setting(path).default).unwrap()
}

#[test]
fn process_defaults_are_the_builds() {
    assert_eq!(
        default("server.max_connections"),
        json!(crate::DEFAULT_MAX_CONNECTIONS)
    );
    assert_eq!(
        default("server.shutdown_timeout_ms"),
        json!(crate::DEFAULT_SHUTDOWN_TIMEOUT.as_millis() as u64)
    );
    assert_eq!(
        default("memory.ingress_fraction"),
        json!(crate::ingress::DEFAULT_FRACTION)
    );
    assert_eq!(
        default("memory.ingress_stall_ms"),
        json!(crate::ingress::DEFAULT_STALL.as_millis() as u64)
    );
    assert_eq!(
        default("auth.pre_auth_deadline_ms"),
        json!(crate::DEFAULT_PRE_AUTH_DEADLINE.as_millis() as u64)
    );
    assert_eq!(
        default("auth.password_waiters"),
        json!(crate::DEFAULT_PASSWORD_WAITERS)
    );
    // Derived when absent: the schema holds no figure of its own.
    for derived in [
        "auth.password_waiters_per_source",
        "auth.password_wait_ms",
        "listener.pre_auth_connections",
        "listener.pre_auth_connections_per_source",
    ] {
        assert_eq!(default(derived), Value::Null, "{derived}");
    }
}

#[test]
fn the_shard_count_is_bounded_as_the_build_bounds_it() {
    match setting("server.shards.count").kind {
        Kind::Auto(lo, hi) => assert_eq!((lo, hi), (1, crate::layout_manifest::MAX_SHARDS as u64)),
        _ => panic!("server.shards.count is not auto-or-count"),
    }
}

/// An index's defaults are the ones a CREATE without options gets, and the
/// code types the schema takes are the ones this build's disk backend builds.
#[test]
fn index_defaults_and_code_types_are_the_builds() {
    let d = index_settings(None, None, "index_defaults").unwrap();
    let default_kind = QuantKind::from_wire(crate::resp3_handler::DEFAULT_KIND_TQ2)
        .and_then(|k| k.wire_name())
        .unwrap();
    assert_eq!(d["code"]["type"], json!(format!("{default_kind}@1")));
    assert_eq!(d["search"]["l"], json!(crate::shard::VAMANA_L_SEARCH));
    let l = |l: usize| {
        index_settings(Some(&json!({"search": {"l": l}})), None, "index_defaults").is_ok()
    };
    assert!(
        l(skeg_vector::MAX_L_SEARCH) && !l(skeg_vector::MAX_L_SEARCH + 1),
        "the search L's ceiling is not the build's"
    );
    for byte in 0..=u8::MAX {
        let Some(kind) = QuantKind::from_wire(byte) else {
            continue;
        };
        let name = kind.wire_name().unwrap();
        let taken = index_settings(
            Some(&json!({"code": {"type": name}})),
            None,
            "index_defaults",
        )
        .is_ok();
        let built = crate::shard::code_policy::select_create_kind(kind, true).is_some();
        assert_eq!(
            taken, built,
            "code type {name}: the schema takes it {taken}, the disk backend builds it {built}"
        );
    }
}
