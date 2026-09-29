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

#[test]
fn the_command_reports_and_leaves_the_destination_marked() {
    let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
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
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("stopped at: convert"), "{err}");
    assert!(err.contains("not implemented"), "{err}");
    assert!(err.contains("source: unchanged"), "{err}");
    assert!(err.contains(&*dst.display().to_string()), "{err}");
    assert!(dst.join("CONVERTING").is_file());
}

#[test]
fn a_command_without_its_paths_is_a_usage_error() {
    for args in [vec!["convert"], vec!["convert", "--from", "/x"], vec!["convert", "--to", "/y"], vec!["convert", "--from", "/x", "--to", "/y", "--extra"]] {
        let o = Command::new(env!("CARGO_BIN_EXE_skeg")).args(&args).output().unwrap();
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
    }
}

/// Paths are taken as the OS gives them: one that is not UTF-8 is reported
/// on, never a panic before the report.
#[test]
fn a_path_that_is_not_utf8_is_reported_on() {
    use std::os::unix::ffi::OsStrExt;
    let out = tempfile::TempDir::new().unwrap();
    let from = out.path().join(std::ffi::OsStr::from_bytes(b"no-such-store-\xff"));
    let to = out.path().join(std::ffi::OsStr::from_bytes(b"converted-\xfe"));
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
    assert!(err.contains("stopped at: lock"), "{err}");
}
