// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Offline file validation. A successful check does not install a server configuration.
pub use crate::document::Format;
use crate::{
    document,
    layers::{Candidate, Layers},
    listeners::*,
    schema,
};
use serde_json::{Value, json};

pub fn check(text: &str, format: Format) -> Result<Value, String> {
    let doc = document::decode(text, format)?;
    let validate = || {
        let root = doc
            .value
            .as_object()
            .ok_or("configuration must be a table")?;
        if root.get("version").and_then(Value::as_u64) != Some(1) {
            return Err("version: required integer 1".into());
        }
        let process = schema::validate_process(&doc.value)?;
        let defaults = schema::index_settings(root.get("index_defaults"), None, "index_defaults")?;
        let templates = schema::templates(root.get("templates"), &defaults)?;
        let mut ls = ListenerLayers::default();
        fn candidate<T>(v: T) -> Layers<T> {
            Layers {
                file: Some(Candidate {
                    value: v,
                    location: Some("file".into()),
                }),
                ..Layers::default()
            }
        }
        if let Some(protocol) = doc
            .value
            .pointer("/server/protocol")
            .and_then(Value::as_str)
        {
            ls.protocol = candidate(if protocol == "native" {
                Protocol::Native
            } else {
                Protocol::Resp3
            });
        }
        if let Some(address) = doc.value.pointer("/server/addr").and_then(Value::as_str) {
            ls.address = candidate(
                address
                    .parse()
                    .map_err(|_| "server.addr: invalid socket address")?,
            );
        }
        if let Some(port) = doc
            .value
            .pointer("/observability/metrics_port")
            .and_then(Value::as_u64)
        {
            ls.metrics_port = candidate(port as u16);
        }
        // Standalone design snapshot. Integration must inject the engine's defaults.
        let listeners = resolve_listeners(
            ListenerDefaults {
                protocol: Protocol::Resp3,
                resp3: "127.0.0.1:6379".parse().unwrap(),
                native: "127.0.0.1:7379".parse().unwrap(),
            },
            ls,
        )
        .map_err(|e| format!("{e:?}"))?;
        let mut sources = serde_json::Map::new();
        for key in process.keys() {
            let pointer = format!("/{}", key.replace('.', "/"));
            sources.insert(
                key.clone(),
                if doc.value.pointer(&pointer).is_some() {
                    "file"
                } else {
                    "design-default"
                }
                .into(),
            );
        }
        Ok(
            json!({"status":"valid_prepared_schema", "installed":false,"schema_version":1,
            "given":root.keys().collect::<Vec<_>>(),
            "scope":"offline user file; no environment, automatic file, CLI overlays, store or socket validation",
            "process":process,"sources":sources,"index_defaults":defaults,"templates":templates,
            "listeners":{"requested_addr":listeners.address.effective.value.to_string(),"bound_addr":null,
                "metrics_port":listeners.metrics_port.effective.value,"metrics_bound_addr":null},
            "pending_checks":["engine capabilities and defaults", "dimensions and CREATE constraints", "network exposure policy", "bind and port availability", "store compatibility"]}),
        )
    };
    validate().map_err(|error: String| {
        let key = error.split(':').next().unwrap_or("");
        let line = doc
            .locations
            .iter()
            .filter(|(path, _)| {
                !path.is_empty() && (key == path.as_str() || key.starts_with(&format!("{path}.")))
            })
            .max_by_key(|(path, _)| path.len())
            .map(|(_, line)| *line);
        match line {
            Some(line) => format!("line {line}: {error}"),
            None => error,
        }
    })
}

/// The user file at `path`, read through the one descriptor whose type and
/// permissions were checked ([`crate::files::read_user_file`]).
pub fn check_file(path: &std::path::Path) -> Result<Value, String> {
    let format = match path.extension().and_then(|s| s.to_str()) {
        Some("yaml" | "yml") => Format::Yaml,
        Some("toml") => Format::Toml,
        _ => return Err("expected .yaml, .yml or .toml file".into()),
    };
    let bytes = crate::files::read_user_file(path)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "configuration must be UTF-8")?;
    check(text, format)
}
