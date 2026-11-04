// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `skeg-config-check`: validates a YAML or TOML configuration file offline and
//! prints its diagnostics, as text or with `--json`.

use std::{path::PathBuf, process::ExitCode};
fn main() -> ExitCode {
    let mut path = None;
    let mut json = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: skeg-config-check FILE.yaml|FILE.toml [--json]\nOffline prepared-schema validation. Does not configure the running server."
                );
                return ExitCode::SUCCESS;
            }
            "--json" if !json => json = true,
            _ if !arg.starts_with('-') && path.is_none() => path = Some(PathBuf::from(arg)),
            _ => {
                eprintln!("unexpected argument; use --help");
                return ExitCode::from(2);
            }
        }
    }
    let Some(path) = path else {
        eprintln!("configuration file required; use --help");
        return ExitCode::from(2);
    };
    match skeg_config::checker::check_file(&path) {
        Ok(report) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).expect("JSON report")
                );
            } else {
                println!(
                    "{}: valid for prepared schema 1 (not installed)",
                    path.display()
                );
                println!(
                    "API requested: {}; metrics requested: {}",
                    report["listeners"]["requested_addr"], report["listeners"]["metrics_port"]
                );
                println!(
                    "Engine capabilities, CREATE constraints, network policy and bind remain integration checks."
                );
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{}: {error}", path.display());
            ExitCode::from(2)
        }
    }
}
