//! What the server does when a flag is NOT passed, read off the binary.
//!
//! The help text, the docs and the 0.7 changelog all say the default tier is
//! `tq2`. Measured on 6f6c780, both binaries logged `tier Int8` in serve mode
//! without `--tier`: `Config` started from `Int8` and only `--tier` reached
//! `parse_tier`, whose `None` arm returns tq2 and was never taken. Two mains
//! drifted from one contract in silence; this test reads the contract off
//! the process so the next drift fails here.
//!
//! Serve mode over an empty directory is used on purpose: the server logs
//! the tier it will serve, then refuses the unknown layout and exits, so the
//! test needs no data and no listener.

use std::process::Command;

fn serve_log(bin: &str, extra: &[&str]) -> String {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = Command::new(bin)
        .args(["--mode", "serve", "--addr", "127.0.0.1:0", "--data-dir"])
        .arg(dir.path())
        .args(extra)
        .env("RUST_LOG", "info")
        .output()
        .expect("spawn the server");
    assert!(
        !out.status.success(),
        "serve over an empty directory must refuse the unknown layout"
    );
    // The fmt layer writes to stdout, the refusal to stderr: read both.
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

fn asserts_default_tier(bin: &str) {
    let log = serve_log(bin, &[]);
    assert!(
        log.contains("tier TurboQuant { bits: 2 }"),
        "without --tier the server must serve tq2, the documented default; it logged:\n{log}"
    );
    let log = serve_log(bin, &["--tier", "int8"]);
    assert!(
        log.contains("tier Int8"),
        "--tier int8 must still select int8; it logged:\n{log}"
    );
}

#[test]
fn the_resp3_binary_serves_tq2_when_no_tier_is_passed() {
    asserts_default_tier(env!("CARGO_BIN_EXE_skeg-resp3"));
}

#[test]
fn the_native_binary_serves_tq2_when_no_tier_is_passed() {
    asserts_default_tier(env!("CARGO_BIN_EXE_skeg"));
}
