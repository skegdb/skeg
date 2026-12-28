// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Schema-1 preparation registry. This is not the server's installed capability list.
use serde_json::{Map, Value, json};

#[derive(Clone, Copy)]
pub enum Kind {
    Bool,
    Uint(u64, u64),
    Number(f64, f64),
    Text,
    Choice(&'static [&'static str]),
    Auto(u64, u64),
    Socket,
    Endpoint,
}
pub struct Setting {
    pub path: &'static str,
    pub kind: Kind,
    pub default: &'static str,
}
use Kind::*;
// Defaults are snapshots of design v2, not independently rediscovered at runtime.
pub const SETTINGS: &[Setting] = &[
    Setting {
        path: "server.protocol",
        kind: Choice(&["resp3", "native"]),
        default: "\"resp3\"",
    },
    Setting {
        path: "server.addr",
        kind: Socket,
        default: "null",
    },
    Setting {
        path: "server.data_dir",
        kind: Text,
        default: "\"./data\"",
    },
    Setting {
        path: "server.mode",
        kind: Choice(&["rw", "serve"]),
        default: "\"rw\"",
    },
    Setting {
        path: "server.shards.count",
        // The engine's `layout_manifest::MAX_SHARDS`.
        kind: Auto(1, 32),
        default: "\"auto\"",
    },
    Setting {
        path: "server.shards.on_core_mismatch",
        kind: Choice(&["signal", "refuse"]),
        default: "\"signal\"",
    },
    Setting {
        path: "server.shards.placement.type",
        kind: Choice(&["xxh3_mod", "xxh3_mod@1"]),
        default: "\"xxh3_mod\"",
    },
    Setting {
        path: "server.workers",
        kind: Uint(0, u32::MAX as u64),
        default: "0",
    },
    Setting {
        path: "server.max_connections",
        kind: Uint(1, u32::MAX as u64),
        default: "1024",
    },
    Setting {
        path: "server.max_fds",
        kind: Uint(1, u32::MAX as u64),
        default: "65536",
    },
    Setting {
        path: "server.shutdown_timeout_ms",
        kind: Uint(1, u64::MAX),
        default: "30000",
    },
    Setting {
        path: "auth.tenant_auth",
        kind: Text,
        default: "null",
    },
    Setting {
        path: "auth.tenant_strict",
        kind: Bool,
        default: "false",
    },
    Setting {
        path: "auth.admin_tenant",
        kind: Text,
        default: "null",
    },
    Setting {
        path: "auth.admin_channel",
        kind: Choice(&["none", "loopback"]),
        default: "\"none\"",
    },
    // Pre-auth and the password queue (contract of 2026-10-21). `null`: the
    // server derives the value when the key is absent, from the keys it
    // depends on; an explicit value that disagrees with them is refused by
    // the server's resolver, not here.
    Setting {
        path: "auth.pre_auth_deadline_ms",
        kind: Uint(100, 600_000),
        default: "10000",
    },
    Setting {
        path: "auth.password_waiters",
        kind: Uint(1, 4096),
        default: "64",
    },
    Setting {
        path: "auth.password_waiters_per_source",
        kind: Uint(1, 4096),
        default: "null",
    },
    Setting {
        path: "auth.password_wait_ms",
        kind: Uint(0, 600_000),
        default: "null",
    },
    Setting {
        path: "listener.pre_auth_connections",
        kind: Uint(1, u32::MAX as u64),
        default: "null",
    },
    Setting {
        path: "listener.pre_auth_connections_per_source",
        kind: Uint(1, u32::MAX as u64),
        default: "null",
    },
    Setting {
        path: "storage.tier_mmap",
        kind: Bool,
        default: "false",
    },
    Setting {
        path: "storage.graph_mmap",
        kind: Bool,
        default: "false",
    },
    Setting {
        path: "memory.profile",
        kind: Choice(&["latency", "balanced", "capacity"]),
        default: "\"latency\"",
    },
    Setting {
        path: "memory.limit_bytes",
        kind: Uint(1, u64::MAX),
        default: "null",
    },
    Setting {
        path: "memory.reserve_bytes",
        kind: Uint(0, u64::MAX),
        default: "null",
    },
    Setting {
        path: "memory.ingress_fraction",
        kind: Uint(1, 100),
        default: "25",
    },
    Setting {
        path: "memory.ingress_budget_bytes",
        // The ingress floor: a connection is admitted by reserving 8192 bytes,
        // so less refuses every one. `skeg_server::ingress::FLOOR_BYTES`.
        kind: Uint(8192, u64::MAX),
        default: "null",
    },
    Setting {
        path: "memory.query_cache_bytes",
        kind: Uint(0, u64::MAX),
        default: "67108864",
    },
    Setting {
        path: "memory.ingress_stall_ms",
        kind: Uint(0, u64::MAX),
        default: "500",
    },
    Setting {
        path: "maintenance.idle_interval_ms",
        kind: Uint(1, u64::MAX),
        default: "10000",
    },
    Setting {
        path: "maintenance.fold_concurrency",
        kind: Uint(1, u32::MAX as u64),
        default: "2",
    },
    Setting {
        path: "maintenance.consolidate_threads",
        kind: Auto(0, u32::MAX as u64),
        default: "\"auto\"",
    },
    Setting {
        path: "maintenance.max_threads",
        kind: Auto(1, u32::MAX as u64),
        default: "\"auto\"",
    },
    Setting {
        path: "maintenance.vacuum_garbage",
        kind: Number(0.0, 1.0),
        default: "0.25",
    },
    Setting {
        path: "search.speed",
        kind: Bool,
        default: "false",
    },
    Setting {
        path: "search.speed_window",
        kind: Uint(1, u32::MAX as u64),
        default: "5",
    },
    Setting {
        path: "search.probe",
        kind: Uint(0, u32::MAX as u64),
        default: "0",
    },
    Setting {
        path: "search.deadline_ms",
        kind: Uint(1, u64::MAX),
        default: "30000",
    },
    Setting {
        path: "search.payload_read_slots",
        kind: Uint(1, 1024),
        default: "8",
    },
    Setting {
        path: "filters.scan_max",
        kind: Uint(0, u32::MAX as u64),
        default: "12288",
    },
    Setting {
        path: "filters.shortlist",
        kind: Uint(1, u32::MAX as u64),
        default: "4096",
    },
    Setting {
        path: "observability.metrics_port",
        kind: Uint(0, 65535),
        default: "null",
    },
    Setting {
        path: "observability.trace_otlp_endpoint",
        kind: Endpoint,
        default: "null",
    },
    Setting {
        path: "observability.trace_sample_rate",
        kind: Number(0.0, 1.0),
        default: "1.0",
    },
];

pub fn validate_value(path: &str, value: &Value, kind: Kind) -> Result<(), String> {
    let valid = match kind {
        Bool => value.is_boolean(),
        Uint(lo, hi) => value.as_u64().is_some_and(|n| n >= lo && n <= hi),
        Number(lo, hi) => value
            .as_f64()
            .is_some_and(|n| n.is_finite() && n >= lo && n <= hi),
        Text => value
            .as_str()
            .is_some_and(|s| !s.is_empty() && !s.contains('\0')),
        Choice(choices) => value.as_str().is_some_and(|s| choices.contains(&s)),
        Auto(lo, hi) => {
            value.as_str() == Some("auto") || value.as_u64().is_some_and(|n| n >= lo && n <= hi)
        }
        Socket => value
            .as_str()
            .is_some_and(|s| s.parse::<std::net::SocketAddr>().is_ok()),
        Endpoint => value.as_str().is_some_and(|s| {
            let Ok(uri) = s.parse::<http::Uri>() else {
                return false;
            };
            matches!(uri.scheme_str(), Some("http" | "https"))
                && uri.authority().is_some_and(|a| {
                    !a.host().is_empty()
                        && !a.as_str().contains('@')
                        && a.as_str().get(a.host().len()..).is_some_and(|suffix| {
                            suffix.is_empty()
                                || suffix.strip_prefix(':').is_some_and(|port| {
                                    !port.is_empty()
                                        && port.bytes().all(|c| c.is_ascii_digit())
                                        && port.parse::<u16>().is_ok()
                                })
                        })
                })
                && uri.query().is_none()
                && !s.contains('#')
        }),
    };
    if valid {
        Ok(())
    } else {
        let expected = match kind {
            Bool => "expected true or false".into(),
            Uint(lo,hi) => format!("expected an integer in {lo}..={hi}"),
            Number(lo,hi) => format!("expected a finite number in {lo}..={hi}"),
            Text => "expected a non-empty string without NUL".into(),
            Choice(choices) => format!("expected one of: {}",choices.join(", ")),
            Auto(lo,hi) => format!("expected auto or an integer in {lo}..={hi}"),
            Socket => "expected IP:port, with port 0..=65535; IPv6 uses [address]:port".into(),
            Endpoint => "expected an HTTP(S) endpoint with a host and optional decimal port 0..=65535, without credentials, query or fragment".into(),
        };
        Err(format!("{path}: {expected}"))
    }
}

const MIB: u64 = 1 << 20;

/// The memory settings whose name says no unit take MiB: each becomes its
/// `_bytes` setting, and giving both is refused.
pub fn sizes_to_bytes(root: &mut Value) -> Result<(), String> {
    let Some(memory) = root.get_mut("memory").and_then(Value::as_object_mut) else {
        return Ok(());
    };
    for name in ["limit", "reserve", "ingress_budget", "query_cache"] {
        let Some(mib) = memory.remove(name) else {
            continue;
        };
        let path = format!("memory.{name}");
        let in_bytes = format!("{name}_bytes");
        let setting = SETTINGS
            .iter()
            .find(|s| s.path == format!("memory.{in_bytes}"))
            .expect("every size has its setting in bytes");
        let Uint(lo, hi) = setting.kind else {
            unreachable!("sizes in bytes are integers")
        };
        validate_value(&path, &mib, Uint(lo.div_ceil(MIB), hi / MIB))
            .map_err(|e| format!("{e}, in MiB"))?;
        if memory.contains_key(&in_bytes) {
            return Err(format!("{path}: give it or memory.{in_bytes}, not both"));
        }
        let bytes = mib.as_u64().expect("validated") * MIB;
        memory.insert(in_bytes, bytes.into());
    }
    Ok(())
}

pub fn validate_process(value: &Value) -> Result<Map<String, Value>, String> {
    fn walk(v: &Value, path: &str, out: &mut Map<String, Value>) -> Result<(), String> {
        if let Some(setting) = SETTINGS.iter().find(|s| s.path == path) {
            validate_value(path, v, setting.kind)?;
            out.insert(path.into(), v.clone());
            return Ok(());
        }
        if path == "observability.trace_resource_attrs" {
            for (key, value) in v
                .as_object()
                .ok_or("observability.trace_resource_attrs: expected table")?
            {
                validate_value(&format!("{path}.{key}"), value, Text)?;
            }
            out.insert(path.into(), v.clone());
            return Ok(());
        }
        if path == "hybrid" {
            if v.as_object().is_some_and(serde_json::Map::is_empty) {
                return Ok(());
            }
            return Err("hybrid: reserved; no settings available".into());
        }
        let prefix = format!("{path}.");
        if !path.is_empty()
            && !SETTINGS.iter().any(|s| s.path.starts_with(&prefix))
            && path != "observability"
        {
            return Err(format!("{path}: unknown key"));
        }
        let map = v
            .as_object()
            .ok_or_else(|| format!("{path}: expected table"))?;
        for (key, value) in map {
            if key.contains('.') {
                let field = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                return Err(format!("{field}: literal dotted key; use nested tables"));
            }
            if path.is_empty() && ["version", "index_defaults", "templates"].contains(&key.as_str())
            {
                continue;
            }
            let p = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            walk(value, &p, out)?;
        }
        Ok(())
    }
    let mut supplied = Map::new();
    walk(value, "", &mut supplied)?;
    let mut effective = Map::new();
    for setting in SETTINGS {
        let v = supplied
            .get(setting.path)
            .cloned()
            .unwrap_or_else(|| serde_json::from_str(setting.default).expect("registry default"));
        effective.insert(setting.path.into(), v);
    }
    effective.insert(
        "observability.trace_resource_attrs".into(),
        supplied
            .get("observability.trace_resource_attrs")
            .cloned()
            .unwrap_or(json!({})),
    );
    let has_auth = !effective["auth.tenant_auth"].is_null();
    if !has_auth
        && (effective["auth.tenant_strict"] == true || !effective["auth.admin_tenant"].is_null())
    {
        return Err("auth.tenant_strict / auth.admin_tenant require auth.tenant_auth".into());
    }
    if has_auth && effective["server.protocol"] == "native" {
        return Err("server.protocol: tenant authentication requires resp3".into());
    }
    if has_auth && effective["auth.admin_channel"] != "none" {
        return Err("auth.admin_channel: cannot be combined with auth.tenant_auth".into());
    }
    if supplied.contains_key("memory.ingress_fraction")
        && supplied.contains_key("memory.ingress_budget_bytes")
    {
        return Err(
            "memory.ingress_fraction and memory.ingress_budget_bytes are mutually exclusive".into(),
        );
    }
    if supplied.contains_key("memory.ingress_budget_bytes") {
        effective.insert("memory.ingress_fraction".into(), Value::Null);
    }
    if let (Some(limit), Some(reserve)) = (
        effective["memory.limit_bytes"].as_u64(),
        effective["memory.reserve_bytes"].as_u64(),
    ) {
        if reserve >= limit {
            return Err("memory.reserve_bytes must be below memory.limit_bytes".into());
        }
        if effective["memory.ingress_budget_bytes"]
            .as_u64()
            .is_some_and(|n| n > limit - reserve)
        {
            return Err("memory.ingress_budget_bytes exceeds available memory".into());
        }
    }
    Ok(effective)
}

const SPACES: &[&str] = &["cosine", "dot", "l2"];

const COMPONENTS: &[(&str, &str, &str)] = &[
    ("space", "cosine", r#"{"type":"cosine@1"}"#),
    ("code", "", r#"{"type":"tq2@1"}"#),
    (
        "graph",
        "vamana",
        r#"{"type":"vamana@1","degree":64,"l_build":48}"#,
    ),
    ("search", "fixed_l", r#"{"type":"fixed_l@1","l":100}"#),
    (
        "rerank",
        "exact",
        r#"{"type":"exact@1","mult":8,"floor":64,"stop":false}"#,
    ),
    (
        "cache",
        "direct_mapped",
        r#"{"type":"direct_mapped@1","size_mib":8}"#,
    ),
];

fn component(path: &str, kind: &str, input: &Value, lower: &Value) -> Result<Value, String> {
    let (_, implied, defaults) = COMPONENTS
        .iter()
        .find(|(k, _, _)| *k == kind)
        .ok_or_else(|| format!("{path}: unknown component"))?;
    let input = input
        .as_object()
        .ok_or_else(|| format!("{path}: expected component table"))?;
    let requested = match input.get("type") {
        Some(v) => v
            .as_str()
            .ok_or_else(|| format!("{path}.type: expected string"))?,
        None if implied.is_empty() => return Err(format!("{path}.type: required")),
        None => implied,
    };
    let (name, version) = requested.split_once('@').unwrap_or((requested, "1"));
    let allowed = match kind {
        "code" => ["tq1", "tq2", "tq4", "int8"].contains(&name),
        "space" => SPACES.contains(&name),
        _ => name == *implied,
    };
    if !allowed || version != "1" {
        return Err(format!(
            "{path}.type: unsupported component or version {requested:?}"
        ));
    }
    let identity = format!("{name}@{version}");
    let mut output: Value = if lower["type"] == identity {
        lower.clone()
    } else {
        serde_json::from_str(defaults).expect("component default")
    };
    output["type"] = identity.into();
    for (param, value) in input {
        if param == "type" {
            continue;
        }
        let rule = match (kind, param.as_str()) {
            ("graph", "space") => Choice(SPACES),
            ("graph", "degree") => Uint(64, 64),
            ("graph", "l_build") | ("search", "l") => Uint(1, 8192),
            ("rerank", "mult" | "floor") => Uint(1, u64::from(u32::MAX)),
            ("rerank", "stop") => Bool,
            ("cache", "size_mib") => Uint(0, u64::MAX / (1024 * 1024)),
            _ => return Err(format!("{path}.{param}: unknown parameter for {name}")),
        };
        validate_value(&format!("{path}.{param}"), value, rule)?;
        output[param] = value.clone();
    }
    Ok(output)
}

/// The component tables of `input` over those of `lower`, or over the
/// built-in defaults. `graph.space` is present only where it was given: a
/// table that sets `space` drops the graph space it would inherit, which was
/// chosen for another metric.
pub fn index_settings(
    input: Option<&Value>,
    lower: Option<&Value>,
    path: &str,
) -> Result<Value, String> {
    let mut out = lower.cloned().unwrap_or_else(|| {
        Value::Object(
            COMPONENTS
                .iter()
                .map(|(name, _, defaults)| {
                    (
                        (*name).into(),
                        serde_json::from_str(defaults).expect("component defaults"),
                    )
                })
                .collect(),
        )
    });
    if let Some(input) = input {
        let input = input
            .as_object()
            .ok_or_else(|| format!("{path}: expected component table"))?;
        if input.contains_key("space")
            && let Some(graph) = out["graph"].as_object_mut()
        {
            graph.remove("space");
        }
        for (kind, value) in input {
            out[kind] = component(&format!("{path}.{kind}"), kind, value, &out[kind])?;
        }
    }
    Ok(out)
}

pub fn templates(input: Option<&Value>, defaults: &Value) -> Result<Value, String> {
    let mut out = Map::new();
    if let Some(input) = input {
        let input = input.as_object().ok_or("templates: expected table")?;
        if input.len() > 256 {
            return Err("templates: limit is 256".into());
        }
        for (name, value) in input {
            if name.is_empty()
                || name.len() > 32
                || !name.as_bytes()[0].is_ascii_lowercase()
                || !name
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-')
                || ["y", "n", "yes", "no", "on", "off", "true", "false", "null"]
                    .contains(&name.as_str())
            {
                return Err(format!("templates.{name}: invalid template name"));
            }
            out.insert(
                name.clone(),
                index_settings(Some(value), Some(defaults), &format!("templates.{name}"))?,
            );
        }
    }
    Ok(out.into())
}
