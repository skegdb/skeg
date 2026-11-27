// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! One server executable, both wires behind `--protocol`: the release surface
//! as the manifests, the Dockerfile and the release workflows declare it.

/// The product rule, pinned where it can be broken: one server executable,
/// both wires behind `--protocol`, and nothing that tells an operator to
/// start another one.
///
/// A second binary is not a documentation problem - it is a deployment whose
/// authentication depends on which of two commands someone typed. Measured
/// on 2026-09-09 before the merge: the RESP3 binary could authenticate but
/// had no metrics exporter, the native one had metrics and no
/// authentication, and the two disagreed on the default tier. This test
/// reads the manifests, the Dockerfile and the release workflows, so adding
/// one back fails here rather than in production.
#[test]
fn the_workspace_ships_one_server_executable() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    let server = std::fs::read_to_string(root.join("crates/skeg-server/Cargo.toml"))
        .expect("read the server crate's manifest");
    assert_eq!(
        server.matches("[[bin]]").count(),
        1,
        "crates/skeg-server/Cargo.toml must declare exactly one [[bin]]"
    );
    assert!(
        server.contains("name = \"skeg\""),
        "the one binary is named skeg"
    );

    let shim = std::fs::read_to_string(root.join("crates/skeg-server-tenant/Cargo.toml"))
        .expect("read the compatibility crate's manifest");
    assert!(
        !shim.contains("[[bin]]"),
        "skeg-server-tenant declares a binary again: the multi-tenant profile \
         belongs to skeg"
    );

    for (file, what) in [
        ("Dockerfile", "the image"),
        (
            ".github/workflows/build-artifacts.yml",
            "the artifact build",
        ),
        (".github/workflows/release.yml", "the release build"),
    ] {
        // Only the build commands, joined across `\` continuations: the
        // release workflow also packages skeg-server-tenant, which builds no
        // binary.
        let text = std::fs::read_to_string(root.join(file))
            .expect("read")
            .replace("\\\n", " ");
        let builds: Vec<&str> = text.lines().filter(|l| l.contains("cargo build")).collect();
        assert!(!builds.is_empty(), "{what} has no cargo build: {file}");
        for second in [
            "--bin skeg-resp3",
            "--bin skeg-server",
            "-p skeg-server-tenant",
        ] {
            assert!(
                !builds.iter().any(|l| l.contains(second)),
                "{what} builds a second server binary ({second}): {file}"
            );
        }
    }

    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).expect("read Dockerfile");
    assert!(
        dockerfile.contains("ENTRYPOINT [\"/usr/local/bin/skeg\"]"),
        "the image's entrypoint is the one binary"
    );
}

/// The compose example is the deployment an operator copies. Each skeg
/// service must publish the port of the wire it actually speaks: 7379 with
/// `--protocol native`, 6379 with the RESP3 default and no such flag.
/// Measured: the demo service published 7379 with no protocol
/// flag, so it served RESP3 on the native port, and the commented
/// alternative said native and published 6379. Two services must also not
/// share one writable volume: one store has one writer.
#[test]
fn the_compose_example_matches_each_port_to_its_wire() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let text = std::fs::read_to_string(root.join("docker-compose.example.yml")).expect("read");
    // Uncomment the alternative so both services are read the same way.
    let text: String = text
        .lines()
        .map(|l| {
            l.strip_prefix("  # ")
                .map_or(l.to_owned(), |rest| format!("  {rest}"))
        })
        .collect::<Vec<_>>()
        .join("\n");

    // A service is the lines from `  skeg…:` up to the next two-space key.
    let mut blocks: Vec<(String, Vec<&str>)> = Vec::new();
    let mut section = "";
    for line in text.lines() {
        if !line.starts_with(' ') && line.ends_with(':') {
            section = line.trim_end_matches(':');
            blocks.push((String::new(), Vec::new()));
            continue;
        }
        let is_key = line.starts_with("  ") && !line.starts_with("   ") && line.ends_with(':');
        if is_key && section != "services" {
            blocks.push((String::new(), Vec::new()));
        } else if is_key {
            let name = line.trim().trim_end_matches(':').to_owned();
            blocks.push((
                if name.starts_with("skeg") {
                    name
                } else {
                    String::new()
                },
                Vec::new(),
            ));
        } else if let Some((_, lines)) = blocks.last_mut() {
            lines.push(line);
        }
    }
    let mut services: Vec<(String, bool, Vec<String>, Vec<String>)> = Vec::new();
    for (name, lines) in blocks.into_iter().filter(|(n, _)| !n.is_empty()) {
        let native = lines
            .iter()
            .any(|l| l.contains("\"--protocol\", \"native\""));
        // Both halves of the mapping: "host:container". A published 7379
        // that reaches 6379 inside is the inversion this test exists for.
        let ports: Vec<String> = lines
            .iter()
            .filter_map(|l| l.trim().strip_prefix("- \"127.0.0.1:"))
            .map(|p| {
                let mut halves = p.split('"').next().unwrap().split(':');
                let host = halves.next().unwrap();
                let container = halves.next().unwrap_or("");
                assert_eq!(
                    host, container,
                    "{name}: the published port must be the container port"
                );
                host.to_owned()
            })
            .collect();
        let volumes: Vec<String> = lines
            .iter()
            .filter_map(|l| {
                l.trim()
                    .strip_prefix("- ")
                    .filter(|v| v.contains(":/var/lib/skeg"))
            })
            .map(|v| v.split(':').next().unwrap().to_owned())
            .collect();
        services.push((name, native, ports, volumes));
    }
    assert!(
        services.len() >= 2,
        "expected the demo service and its alternative: {services:?}"
    );
    for (name, native, ports, volumes) in &services {
        let expected = if *native { "7379" } else { "6379" };
        assert_eq!(
            ports,
            &[expected.to_owned()],
            "{name}: a {} service must publish {expected} and nothing else",
            if *native { "native" } else { "RESP3" }
        );
        assert_eq!(volumes.len(), 1, "{name}: exactly one data volume");
    }
    let all_volumes: Vec<&String> = services.iter().flat_map(|s| &s.3).collect();
    let mut distinct = all_volumes.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        all_volumes.len(),
        "two skeg services must not share a writable volume: {all_volumes:?}"
    );
}
