// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What the offline checker refuses and accepts: invalid and ambiguous documents,
//! size bounds, aliases and templates.

use skeg_config::checker::{Format, check};

#[test]
fn rejects_invalid_documents_before_resolution() {
    let cases = [
        ("version: 2", "version"),
        ("version: 1\nserver.addr: '127.0.0.1:6385'", "server.addr"),
        ("version: 1\nserver.protocol: native", "server.protocol"),
        (
            "version: 1\nobservability.metrics_port: 9190",
            "metrics_port",
        ),
        ("version: 1\nserver: {shards.count: 4}", "shards.count"),
        ("version: 1\nserver: {port: 1234}", "server.port"),
        (
            "version: 1\nserver: {addr: 'localhost:6379'}",
            "server.addr",
        ),
        (
            "version: 1\nobservability: {metrics_port: 65536}",
            "metrics_port",
        ),
        (
            "version: 1\nobservability: {metrics_port: '9190'}",
            "metrics_port",
        ),
        ("version: 1\nauth: {tenant_strict: true}", "tenant_strict"),
        (
            "version: 1\nauth: {tenant_auth: auth.kdb, admin_channel: loopback}",
            "admin_channel",
        ),
        (
            "version: 1\nmemory: {ingress_fraction: 25, ingress_budget_bytes: 10000}",
            "ingress",
        ),
        (
            "version: 1\nindex_defaults: {code: {type: pq}}",
            "code.type",
        ),
        (
            "version: 1\nindex_defaults: {graph: {degree: 32}}",
            "degree",
        ),
        (
            "version: 1\nindex_defaults: {code: {type: tq2, l: 50}}",
            "code.l",
        ),
        (
            "version: 1\nserver: {protocol: native}\nauth: {tenant_auth: auth.kdb}",
            "protocol",
        ),
        ("version: 1\nserver: {workers: -1}", "workers"),
        (
            "version: 1\nserver: {max_connections: 0}",
            "max_connections",
        ),
    ];
    for (input, diagnostic) in cases {
        let err = check(input, Format::Yaml).expect_err(input);
        assert!(err.contains(diagnostic), "{input}: {err}");
    }
}

#[test]
fn rejects_ambiguous_yaml_and_duplicate_keys() {
    for input in [
        "version: 1\nversion: 1",
        "version: 1\nserver: {workers: 01}",
        "version: 1\nsearch: {speed: yes}",
        "version: 1\nsearch: {speed: null}",
        "version: 1\n---\nversion: 1",
        "version: 1\nserver: !!map {}",
    ] {
        assert!(check(input, Format::Yaml).is_err(), "{input}");
    }
}

#[test]
fn preserves_zero_and_explicit_address() {
    let v = check(
        "version: 1\nserver: {protocol: native, addr: '[::1]:0'}\nobservability: {metrics_port: 0}",
        Format::Yaml,
    )
    .unwrap();
    assert_eq!(v["listeners"]["requested_addr"], "[::1]:0");
    assert_eq!(v["listeners"]["metrics_port"], 0);
    assert_eq!(v["listeners"]["bound_addr"], serde_json::Value::Null);
    let native = check("version: 1\nserver: {protocol: native}", Format::Yaml).unwrap();
    assert_eq!(native["listeners"]["requested_addr"], "127.0.0.1:7379");
    assert_eq!(native["listeners"]["metrics_port"], serde_json::Value::Null);
}

#[test]
fn formats_share_the_same_typed_tree() {
    let y = "version: 1\nserver: {addr: '127.0.0.1:6385'}\nindex_defaults: {code: {type: tq4}}";
    let t = "version = 1\n[server]\naddr = '127.0.0.1:6385'\n[index_defaults.code]\ntype = 'tq4'";
    assert_eq!(
        check(y, Format::Yaml).unwrap(),
        check(t, Format::Toml).unwrap()
    );
    assert!(check("version = 1\nversion = 1", Format::Toml).is_err());
    assert!(
        check(
            "version = 1\n\"server.addr\" = '127.0.0.1:6385'",
            Format::Toml
        )
        .is_err()
    );
    let dotted = "version = 1\nserver.addr = '127.0.0.1:6385'\nindex_defaults.code.type = 'tq4'";
    assert_eq!(
        check(y, Format::Yaml).unwrap(),
        check(dotted, Format::Toml).unwrap()
    );
}

#[test]
fn bounds_depth_entries_and_alias_expansion() {
    let deep = format!("version: 1\nx: {}0{}", "[".repeat(40), "]".repeat(40));
    assert!(check(&deep, Format::Yaml).unwrap_err().contains("depth"));
    let big = format!("version: 1\n#{}", "x".repeat(1024 * 1024));
    assert!(check(&big, Format::Yaml).unwrap_err().contains("bytes"));
    let aliases = "version: 1\na: &a [x,x,x,x,x,x,x,x,x,x]\nb: &b [*a,*a,*a,*a,*a,*a,*a,*a,*a,*a]\nc: &c [*b,*b,*b,*b,*b,*b,*b,*b,*b,*b]\nd: &d [*c,*c,*c,*c,*c,*c,*c,*c,*c,*c]\ne: [*d,*d]";
    assert!(check(aliases, Format::Yaml).unwrap_err().contains("limit"));
    // An expansion past the entries but well within the nodes: only the
    // entry limit stops it (64 elements retained, 64 copies of them).
    let a = vec!["x"; 64].join(",");
    let copies = vec!["*a"; 64].join(",");
    let wide = format!("version: 1\na: &a [{a}]\nb: [{copies}]\n");
    assert!(check(&wide, Format::Yaml).unwrap_err().contains("limit"));
}

#[test]
fn template_merge_is_type_aware() {
    let v = check("version: 1\nindex_defaults: {code: {type: tq4}, cache: {size_mib: 16}}\ntemplates: {small: {code: {type: int8}, cache: {size_mib: 0}}}", Format::Yaml).unwrap();
    assert_eq!(v["templates"]["small"]["code"]["type"], "int8@1");
    assert_eq!(v["templates"]["small"]["cache"]["size_mib"], 0);
}

#[test]
fn aliases_are_bounded_but_small_anchors_work() {
    let v=check("version: 1\nindex_defaults: {cache: &cache {size_mib: 16}}\ntemplates: {same: {cache: *cache}}",Format::Yaml).unwrap();
    assert_eq!(v["templates"]["same"]["cache"]["size_mib"], 16);
    assert!(check("version: 1\nserver: {workers: &r [*r]}", Format::Yaml).is_err());
}

#[test]
fn template_limits_versions_and_parameters_are_checked() {
    for input in [
        "version: 1\ntemplates: {Upper: {}}",
        "version: 1\nindex_defaults: {code: {}}",
        "version: 1\nindex_defaults: {code: {type: tq2@2}}",
        "version: 1\nindex_defaults: {cache: {size_mib: 17592186044416}}",
        "version: 1\nindex_defaults: {search: {l: 8193}}",
        "version: 1\nindex_defaults: {rerank: {floor: 0}}",
        "version: 1\nindex_defaults: {rerank: {stop: 1}}",
        "version: 1\nindex_defaults: {space: {type: euclidean}}",
        "version: 1\nserver: {shards: {count: 2, placement: {type: semantic}}}",
    ] {
        assert!(check(input, Format::Yaml).is_err(), "{input}");
    }
    let many = (0..257)
        .map(|i| format!("  t{i}: {{}}\n"))
        .collect::<String>();
    assert!(
        check(&format!("version: 1\ntemplates:\n{many}"), Format::Yaml)
            .unwrap_err()
            .contains("256")
    );
}

#[test]
fn reports_explicit_default_as_file_opinion() {
    let v = check("version: 1\nsearch: {speed: false}", Format::Yaml).unwrap();
    assert_eq!(v["sources"]["search.speed"], "file");
    assert_eq!(v["process"]["search.speed"], false);
    assert_eq!(v["sources"]["server.workers"], "design-default");
}

#[test]
fn memory_sizes_without_a_unit_in_their_name_are_mib() {
    let v = check(
        "version: 1\nmemory: {limit: 4096, reserve: 512, ingress_budget: 64, query_cache: 256}",
        Format::Yaml,
    )
    .unwrap();
    for (key, mib) in [
        ("limit", 4096u64),
        ("reserve", 512),
        ("ingress_budget", 64),
        ("query_cache", 256),
    ] {
        let key = format!("memory.{key}_bytes");
        assert_eq!(v["process"][&key], mib << 20, "{key}");
        assert_eq!(v["sources"][&key], "file", "{key}");
    }
    let off = check("version = 1\n[memory]\nquery_cache = 0", Format::Toml).unwrap();
    assert_eq!(off["process"]["memory.query_cache_bytes"], 0);
    for (memory, named) in [
        ("query_cache: 256MiB", "memory.query_cache"),
        ("query_cache: 1.5", "memory.query_cache"),
        ("query_cache: -1", "memory.query_cache"),
        ("query_cache: 17592186044416", "memory.query_cache"),
        ("ingress_budget: 0", "memory.ingress_budget"),
        ("query_cache: 1, query_cache_bytes: 1048576", "not both"),
        ("limit: 1, reserve: 1", "memory.reserve"),
    ] {
        let text = format!("version: 1\nmemory: {{{memory}}}");
        let why = check(&text, Format::Yaml).unwrap_err().to_string();
        assert!(
            why.contains(named) && why.contains("line 2"),
            "{memory}: {why}"
        );
    }
}

#[test]
fn endpoints_and_memory_combinations_fail_closed() {
    for text in [
        "version: 1\nobservability: {trace_otlp_endpoint: 'http://?'}",
        "version: 1\nobservability: {trace_otlp_endpoint: 'http://localhost:70000'}",
        "version: 1\nobservability: {trace_otlp_endpoint: 'http://localhost:abc'}",
        "version: 1\nobservability: {trace_otlp_endpoint: 'http://[::1]:70000'}",
        "version: 1\nmemory: {limit_bytes: 10000, reserve_bytes: 0, ingress_budget_bytes: 10001}",
        "version: 1\nmemory: {ingress_budget_bytes: 8191}",
        "version: 1\nmemory: {limit_bytes: 100, reserve_bytes: 100}",
    ] {
        assert!(check(text, Format::Yaml).is_err(), "{text}");
    }
    for endpoint in [
        "http://127.0.0.1:4317",
        "https://collector.example",
        "http://[::1]:4317",
        "https://[::1]",
    ] {
        let text = format!("version: 1\nobservability: {{trace_otlp_endpoint: '{endpoint}'}}");
        assert!(check(&text, Format::Yaml).is_ok(), "{endpoint}");
    }
}

#[test]
fn explicit_absolute_ingress_budget_disables_the_fraction_default() {
    let v = check(
        "version: 1\nmemory: {ingress_budget_bytes: 100000}",
        Format::Yaml,
    )
    .unwrap();
    assert!(v["process"]["memory.ingress_fraction"].is_null());
}

#[test]
fn diagnostic_states_the_expected_type_and_range() {
    let error = check(
        "version: 1\nobservability: {metrics_port: 70000}",
        Format::Yaml,
    )
    .unwrap_err();
    assert!(
        error.contains("integer") && error.contains("65535"),
        "{error}"
    );
    let error = check("version: 1\nsearch: {speed: 1}", Format::Yaml).unwrap_err();
    assert!(error.contains("true") && error.contains("false"), "{error}");
}
