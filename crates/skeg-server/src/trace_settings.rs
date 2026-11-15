// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The OTLP span exporter's settings, in every build: the server resolves
//! and shows them whether or not it can export.

/// The exporter's settings: `observability.trace_otlp_endpoint`,
/// `trace_sample_rate` and `trace_resource_attrs`.
#[derive(Debug, Clone, PartialEq)]
pub struct OtlpSettings {
    /// `None` or empty: no export.
    pub endpoint: Option<String>,
    /// Head-based sampling, 0.0 to 1.0.
    pub sample_rate: f64,
    /// Resource labels, in order.
    pub resource_attrs: Vec<(String, String)>,
}

impl OtlpSettings {
    /// As the environment alone gives them: `SKEG_TRACE_*`, a sample rate
    /// that does not parse taken as 1.0 and one out of range clamped.
    pub fn from_env() -> Self {
        Self {
            endpoint: std::env::var("SKEG_TRACE_OTLP_ENDPOINT").ok(),
            sample_rate: std::env::var("SKEG_TRACE_SAMPLE_RATE")
                .ok()
                .map_or(1.0, |raw| {
                    raw.parse::<f64>().map_or(1.0, |v| v.clamp(0.0, 1.0))
                }),
            resource_attrs: std::env::var("SKEG_TRACE_RESOURCE_ATTRS")
                .map(|raw| parse_resource_attrs(&raw))
                .unwrap_or_default(),
        }
    }
}

/// `k1=v1,k2=v2`, each side trimmed; a pair without `=` or with an empty side
/// is left out.
pub fn parse_resource_attrs(raw: &str) -> Vec<(String, String)> {
    raw.split(',')
        .filter_map(|pair| pair.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

/// An endpoint as it may be written to a log or shown: credentials before
/// the host, the query and the fragment replaced by `***`.
pub fn redact_endpoint(endpoint: &str) -> String {
    let (head, tail) = match endpoint.find(['?', '#']) {
        Some(at) => (&endpoint[..at], "***"),
        None => (endpoint, ""),
    };
    let after_scheme = head.find("://").map_or(0, |at| at + 3);
    let authority_end = head[after_scheme..]
        .find('/')
        .map_or(head.len(), |at| after_scheme + at);
    let out = match head[after_scheme..authority_end].rfind('@') {
        Some(at) => format!(
            "{}***@{}",
            &head[..after_scheme],
            &head[after_scheme + at + 1..]
        ),
        None => head.to_owned(),
    };
    if tail.is_empty() {
        out
    } else {
        format!("{out}?{tail}")
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_resource_attrs, redact_endpoint};

    #[test]
    fn an_endpoint_is_shown_without_credentials_query_or_fragment() {
        assert_eq!(
            redact_endpoint("http://collector:4317"),
            "http://collector:4317"
        );
        assert_eq!(
            redact_endpoint("https://user:secret@collector:4317/v1"),
            "https://***@collector:4317/v1"
        );
        assert_eq!(
            redact_endpoint("https://collector:4317/v1?token=secret"),
            "https://collector:4317/v1?***"
        );
        assert_eq!(
            redact_endpoint("https://u:p@collector#frag"),
            "https://***@collector?***"
        );
        assert_eq!(redact_endpoint("collector:4317/a@b"), "collector:4317/a@b");
        for shown in [
            redact_endpoint("https://user:secret@h/?k=secret"),
            redact_endpoint("http://secret@h"),
        ] {
            assert!(!shown.contains("secret"), "{shown}");
        }
    }

    #[test]
    fn resource_labels_are_pairs_with_both_sides() {
        assert_eq!(
            parse_resource_attrs(" region = eu ,host=a,bad,=x,y=,k=v=w"),
            vec![
                ("region".into(), "eu".into()),
                ("host".into(), "a".into()),
                ("k".into(), "v=w".into())
            ]
        );
    }
}
