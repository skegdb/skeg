// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `skeg convert` as an operator runs it: the binary, offline - no listener,
//! no server - reporting where it stopped and what became of the source.

use std::path::Path;
use std::process::Command;

fn small_source(root: &Path) {
    for shard in 0..2 {
        let s = root.join(format!("shard-{shard}"));
        std::fs::create_dir_all(&s).unwrap();
        std::fs::write(s.join(".skeg.lock"), b"").unwrap();
        std::fs::write(s.join("vindexes.registry"), b"r").unwrap();
    }
}

/// A source the reader cannot decide (its registries are one byte): the
/// command says INCOMPLETE and why, exits 3, and leaves the destination
/// marked.
#[test]
fn the_command_reports_and_leaves_the_destination_marked() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    small_source(src.path());
    let dst = out.path().join("converted");
    let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
        .args(["convert", "--from"])
        .arg(src.path())
        .arg("--to")
        .arg(&dst)
        .env_remove("SKEG_DATA_DIR")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "{err}");
    assert!(err.contains("skeg convert: INCOMPLETE"), "{err}");
    assert!(err.contains("ended at: convert"), "{err}");
    assert!(
        err.contains("not decided: shard-0/vindexes.registry"),
        "{err}"
    );
    assert!(err.contains("source: unchanged"), "{err}");
    assert!(err.contains(&*dst.display().to_string()), "{err}");
    assert!(dst.join("CONVERTING").is_file());
}

#[test]
fn a_command_without_its_paths_is_a_usage_error() {
    for args in [
        vec!["convert"],
        vec!["convert", "--from", "/x"],
        vec!["convert", "--to", "/y"],
        vec!["convert", "--from", "/x", "--to", "/y", "--extra"],
    ] {
        let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(
            o.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
    }
}

/// Paths are taken as the OS gives them: one that is not UTF-8 is reported
/// on, never a panic before the report.
#[test]
fn a_path_that_is_not_utf8_is_reported_on() {
    use std::os::unix::ffi::OsStrExt;
    let out = tempfile::TempDir::new().unwrap();
    let from = out
        .path()
        .join(std::ffi::OsStr::from_bytes(b"no-such-store-\xff"));
    let to = out
        .path()
        .join(std::ffi::OsStr::from_bytes(b"converted-\xfe"));
    let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
        .arg("convert")
        .arg("--from")
        .arg(&from)
        .arg("--to")
        .arg(&to)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("ended at: lock"), "{err}");
}

/// A source and a destination whose names are not UTF-8 go all the way: the
/// run reaches the conversion, and the marker is at the destination's exact
/// bytes. (APFS refuses such names; this runs where they exist.)
#[cfg(target_os = "linux")]
#[test]
fn names_that_are_not_utf8_go_all_the_way() {
    use std::os::unix::ffi::OsStrExt;
    let out = tempfile::TempDir::new().unwrap();
    let src = out.path().join(std::ffi::OsStr::from_bytes(b"src-\xff"));
    small_source(&src);
    let dst = out.path().join(std::ffi::OsStr::from_bytes(b"dst-\xfe"));
    let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
        .arg("convert")
        .arg("--from")
        .arg(&src)
        .arg("--to")
        .arg(&dst)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "{err}");
    assert!(err.contains("ended at: convert"), "{err}");
    assert!(err.contains("source: unchanged"), "{err}");
    assert!(dst.join("CONVERTING").is_file());
}

/// A converted store: shards and a manifest declaring nothing yet.
fn converted(root: &Path) {
    use skeg_server::conversion_marker::{CONVERTED, Declared, Manifest, Security};
    small_source(root);
    let m = Manifest {
        converter: "0.8.0".into(),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security {
            auth: Declared::Undeclared,
            quotas: Declared::Undeclared,
        },
    };
    std::fs::write(root.join(CONVERTED), m.encode().unwrap()).unwrap();
}

fn declare(to: &Path, auth: &str, quotas: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_skeg"))
        .args([
            "convert",
            "--declare-auth",
            auth,
            "--declare-quotas",
            quotas,
            "--to",
        ])
        .arg(to)
        .output()
        .unwrap()
}

#[test]
fn declaring_updates_the_manifest_and_reports_it() {
    let d = tempfile::TempDir::new().unwrap();
    converted(d.path());
    let o = declare(d.path(), "none", "none");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert!(
        err.contains("declarations updated") && err.contains("certified"),
        "{err}"
    );
    let m = skeg_server::conversion_marker::Manifest::parse(
        &std::fs::read(d.path().join("CONVERTED")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        m.security.auth,
        skeg_server::conversion_marker::Declared::None
    );
    // A refusal: exit 1, the state it reached, nothing changed.
    let before = std::fs::read(d.path().join("CONVERTED")).unwrap();
    let o = declare(d.path(), "relative/auth.kdb", "none");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("unchanged"), "{err}");
    assert_eq!(std::fs::read(d.path().join("CONVERTED")).unwrap(), before);
}

#[test]
fn a_declaration_command_that_is_not_whole_is_a_usage_error() {
    for args in [
        vec!["convert", "--declare-auth", "none", "--to", "/y"],
        vec!["convert", "--declare-quotas", "none", "--to", "/y"],
        vec![
            "convert",
            "--declare-auth",
            "none",
            "--declare-quotas",
            "none",
        ],
        vec![
            "convert",
            "--from",
            "/x",
            "--declare-auth",
            "none",
            "--declare-quotas",
            "none",
            "--to",
            "/y",
        ],
    ] {
        let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(
            o.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
    }
}

/// `--to` is taken as the OS gives it, UTF-8 or not.
#[cfg(target_os = "linux")]
#[test]
fn declaring_on_a_store_whose_path_is_not_utf8_works() {
    use std::os::unix::ffi::OsStrExt;
    let d = tempfile::TempDir::new().unwrap();
    let to = d.path().join(std::ffi::OsStr::from_bytes(b"store-\xff"));
    std::fs::create_dir(&to).unwrap();
    converted(&to);
    let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
        .args([
            "convert",
            "--declare-auth",
            "none",
            "--declare-quotas",
            "none",
            "--to",
        ])
        .arg(&to)
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
}

/// Many undecided records - a routed index's rows, say - are summarized: a
/// count on the line that ends the run, the first twenty listed, and how
/// many more. The full list is not dumped on the terminal.
#[test]
fn many_undecided_records_are_summarized() {
    // Under the diagnostics' examples and past them.
    for n in [30, 70] {
        summarized(n);
    }
}

fn summarized(n: usize) {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    for shard in 0..n {
        let s = src.path().join(format!("shard-{shard}"));
        std::fs::create_dir_all(&s).unwrap();
        std::fs::write(s.join(".skeg.lock"), b"").unwrap();
        std::fs::write(s.join("vindexes.registry"), b"r").unwrap();
    }
    let o = Command::new(env!("CARGO_BIN_EXE_skeg"))
        .args(["convert", "--from"])
        .arg(src.path())
        .arg("--to")
        .arg(out.path().join("converted"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "{err}");
    assert!(
        err.contains(&format!(
            "ended at: convert: INCOMPLETE: {n} records or files not decided\n"
        )),
        "{err}"
    );
    assert_eq!(
        err.lines()
            .filter(|l| l.starts_with("not decided: "))
            .count(),
        20,
        "{err}"
    );
    assert_eq!(
        err.lines()
            .filter(|l| l.contains(" more not decided"))
            .count(),
        1,
        "{err}"
    );
    assert!(
        err.contains(&format!("\n... and {} more not decided\n", n - 20)),
        "{err}"
    );
    assert!(
        err.contains(&format!("\ndamage in the indexes: {n}\n")),
        "{err}"
    );
}

/// A build without the tenant adapter cannot read an authentication file,
/// so it cannot certify one: the declaration is refused and nothing changes.
#[cfg(not(feature = "tenant-auth"))]
#[test]
fn without_tenant_auth_an_authentication_file_cannot_be_declared() {
    let d = tempfile::TempDir::new().unwrap();
    converted(d.path());
    let auth = d.path().join("auth.kdb");
    std::fs::write(&auth, b"any").unwrap();
    let before = std::fs::read(d.path().join("CONVERTED")).unwrap();
    let o = declare(d.path(), auth.to_str().unwrap(), "none");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(
        err.contains("no tenant-auth support") && err.contains("unchanged"),
        "{err}"
    );
    assert_eq!(std::fs::read(d.path().join("CONVERTED")).unwrap(), before);
}
