// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The `skeg-config-check` command line: exit codes and diagnostics.

use std::process::Command;

#[test]
fn invalid_document_exits_two_with_a_diagnostic() {
    let path = std::env::temp_dir().join(format!("skeg-config-check-{}.yaml", std::process::id()));
    std::fs::write(&path, "version: 1\nobservability: {metrics_port: 70000}\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_skeg-config-check"))
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("metrics_port")
    );
}

#[test]
fn missing_file_and_unknown_flags_never_pass() {
    for arg in ["/no/such/skeg-config-file.yaml", "--unknown"] {
        let output = Command::new(env!("CARGO_BIN_EXE_skeg-config-check"))
            .arg(arg)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}
