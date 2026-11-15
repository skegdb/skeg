// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Declarations on a converted store: what an update replaces, what `none`
//! means, and what is refused.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::*;
#[cfg(feature = "tenant-auth")]
use crate::conversion_marker::gate;

/// A converted store: shards with their lock files and a registry, and a
/// `CONVERTED` manifest declaring nothing yet.
fn converted() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    for shard in 0..2 {
        let s = d.path().join(format!("shard-{shard}"));
        std::fs::create_dir_all(&s).unwrap();
        std::fs::write(s.join(skeg_platform::LOCK_FILE), b"").unwrap();
        std::fs::write(s.join("vindexes.registry"), format!("registry {shard}")).unwrap();
    }
    let m = Manifest {
        converter: "0.8.0".into(),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security {
            auth: Declared::Undeclared,
            quotas: Declared::Undeclared,
        },
    };
    std::fs::write(d.path().join(CONVERTED), m.encode().unwrap()).unwrap();
    d
}

/// An authentication file and its quotas beside it, both valid and empty.
#[cfg(feature = "tenant-auth")]
fn auth_files(dir: &Path, name: &str) -> (PathBuf, PathBuf) {
    let auth = dir.join(name);
    skeg_tenant::AuthStore::open(&auth).unwrap().save().unwrap();
    let quotas = dir.join(format!("{name}.quotas"));
    std::fs::write(&quotas, b"").unwrap();
    (auth, quotas)
}

/// Every file under `dir`, by path, with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let (p, t) = (e.path(), e.file_type().unwrap());
        if t.is_dir() {
            out.extend(snapshot(&p));
        } else if t.is_file() {
            out.insert(p.clone(), std::fs::read(&p).unwrap());
        } else {
            out.insert(p, b"(special)".to_vec());
        }
    }
    out
}

fn manifest(dir: &Path) -> Manifest {
    Manifest::parse(&std::fs::read(dir.join(CONVERTED)).unwrap()).unwrap()
}

fn ext(p: &Path) -> Declared {
    Declared::External(p.to_path_buf())
}

fn sec(auth: Declared, quotas: Declared) -> Security {
    Security { auth, quotas }
}

/// A refusal: an error, `Unchanged`, and not a byte of the store different.
fn refused(dir: &Path, wanted: &Security, what: &str) -> io::Error {
    let before = snapshot(dir);
    let e = declare(dir, wanted).expect_err(what);
    assert_eq!(e.reached, DeclareReached::Unchanged, "{what}: {e}");
    assert_eq!(snapshot(dir), before, "{what}: the store changed");
    e.error
}

#[cfg(feature = "tenant-auth")]
#[test]
fn an_update_replaces_the_declarations_and_nothing_else() {
    let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
    let (auth, quotas) = auth_files(files.path(), "auth.kdb");
    let before = manifest(d.path());
    let others: BTreeMap<_, _> = snapshot(d.path())
        .into_iter()
        .filter(|(p, _)| !p.ends_with(CONVERTED))
        .collect();
    let wanted = sec(ext(&auth), ext(&quotas));
    let done = declare(d.path(), &wanted).unwrap();
    assert_eq!(done.before, before.security);
    assert_eq!(done.after, wanted);
    let after = manifest(d.path());
    assert_eq!(
        (&after.converter, &after.source, &after.report),
        (&before.converter, &before.source, &before.report),
        "a field outside the declarations changed"
    );
    assert_eq!(after.security, wanted);
    let now: BTreeMap<_, _> = snapshot(d.path())
        .into_iter()
        .filter(|(p, _)| !p.ends_with(CONVERTED))
        .collect();
    assert_eq!(now, others, "a file other than the manifest changed");
    assert!(!d.path().join(CONVERTED_TMP).exists());
    assert_eq!(
        gate(d.path()).unwrap(),
        Some(wanted.clone()),
        "the store opens under the new declarations"
    );
    // The backend that reads those files satisfies them; another does not.
    let backend = crate::tenant_auth::AuthStoreBackend::open(&auth, false, None).unwrap();
    crate::conversion_marker::check_backend(&wanted, crate::TenantBackend::loaded_files(&*backend))
        .unwrap();
    let (other, _) = auth_files(files.path(), "other.kdb");
    let other = crate::tenant_auth::AuthStoreBackend::open(&other, false, None).unwrap();
    assert!(
        crate::conversion_marker::check_backend(
            &wanted,
            crate::TenantBackend::loaded_files(&*other)
        )
        .is_err()
    );
    // The files as checked, for the report.
    let paths: Vec<&Path> = done.files.iter().map(|f| f.path.as_path()).collect();
    assert_eq!(paths, vec![auth.as_path(), quotas.as_path()]);
}

#[cfg(feature = "tenant-auth")]
#[test]
fn none_is_declared_as_a_choice_and_undeclared_is_not_one() {
    if crate::convert::alone_in_a_child(
        "convert::declare::tests::none_is_declared_as_a_choice_and_undeclared_is_not_one",
    ) {
        return;
    }
    let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
    let (auth, _) = auth_files(files.path(), "auth.kdb");
    declare(d.path(), &sec(Declared::None, Declared::None)).unwrap();
    assert_eq!(
        manifest(d.path()).security,
        sec(Declared::None, Declared::None)
    );
    declare(d.path(), &sec(ext(&auth), Declared::None)).unwrap();
    assert_eq!(manifest(d.path()).security, sec(ext(&auth), Declared::None));
    for wanted in [
        sec(Declared::Undeclared, Declared::None),
        sec(Declared::None, Declared::Undeclared),
    ] {
        refused(d.path(), &wanted, "an undeclared choice");
    }
}

#[cfg(feature = "tenant-auth")]
#[test]
fn a_pair_no_server_could_satisfy_is_refused() {
    let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
    let (auth, _) = auth_files(files.path(), "auth.kdb");
    let (_, other_quotas) = auth_files(files.path(), "other.kdb");
    let e = refused(
        d.path(),
        &sec(Declared::None, ext(&other_quotas)),
        "quotas without authentication",
    );
    assert!(e.to_string().contains("quotas"), "{e}");
    let e = refused(
        d.path(),
        &sec(ext(&auth), ext(&other_quotas)),
        "quotas not beside the authentication file",
    );
    assert!(e.to_string().contains(".quotas"), "{e}");
}

#[cfg(feature = "tenant-auth")]
#[test]
fn a_declared_file_that_is_not_a_plain_readable_valid_file_is_refused() {
    let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
    let f = files.path();
    let (auth, _) = auth_files(f, "auth.kdb");
    std::os::unix::fs::symlink(&auth, f.join("link.kdb")).unwrap();
    std::fs::create_dir(f.join("dir.kdb")).unwrap();
    std::fs::write(f.join("garbage.kdb"), b"not an auth store").unwrap();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(f.join("fifo.kdb"))
            .status()
            .unwrap()
            .success()
    );
    let (bad_quotas_auth, bad_quotas) = auth_files(f, "badq.kdb");
    std::fs::write(&bad_quotas, b"this is not a quota line\n").unwrap();
    // Declared beside its auth store, where a server reads it, and not there.
    let (no_quotas_auth, no_quotas) = auth_files(f, "noq.kdb");
    std::fs::remove_file(&no_quotas).unwrap();
    let cases: Vec<(&str, Security)> = vec![
        (
            "relative",
            sec(
                Declared::External(PathBuf::from("auth.kdb")),
                Declared::None,
            ),
        ),
        ("missing", sec(ext(&f.join("missing.kdb")), Declared::None)),
        ("a directory", sec(ext(&f.join("dir.kdb")), Declared::None)),
        ("a link", sec(ext(&f.join("link.kdb")), Declared::None)),
        ("a FIFO", sec(ext(&f.join("fifo.kdb")), Declared::None)),
        (
            "not an auth store",
            sec(ext(&f.join("garbage.kdb")), Declared::None),
        ),
        (
            "quotas that do not parse",
            sec(ext(&bad_quotas_auth), ext(&bad_quotas)),
        ),
        (
            "a missing quotas file declared",
            sec(ext(&no_quotas_auth), ext(&no_quotas)),
        ),
    ];
    for (what, wanted) in cases {
        // A FIFO must be refused, not waited on.
        let (tx, rx) = std::sync::mpsc::channel();
        let (dir, w) = (d.path().to_path_buf(), wanted.clone());
        std::thread::spawn(move || {
            let before = snapshot(&dir);
            let r = declare(&dir, &w);
            tx.send((
                r.map(|_| ()).map_err(|e| (e.reached, e.error.to_string())),
                snapshot(&dir) == before,
            ))
            .unwrap();
        });
        let (r, same) = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap_or_else(|_| panic!("{what}: blocked"));
        let (reached, msg) = r.expect_err(what);
        assert_eq!(reached, DeclareReached::Unchanged, "{what}: {msg}");
        assert!(
            !msg.contains("reads its quotas from"),
            "{what}: refused for where it is, not for what it is: {msg}"
        );
        assert!(same, "{what}: the store changed");
    }
}

#[test]
fn a_path_the_manifest_cannot_hold_is_refused_not_converted() {
    let d = converted();
    let line = Path::new("/tmp/a\nb.kdb");
    refused(
        d.path(),
        &sec(ext(line), Declared::None),
        "a path over two lines",
    );
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        let files = tempfile::TempDir::new().unwrap();
        let name = std::ffi::OsStr::from_bytes(b"auth-\xff.kdb");
        let path = files.path().join(name);
        skeg_tenant::AuthStore::open(&path).unwrap().save().unwrap();
        let e = refused(
            d.path(),
            &sec(ext(&path), Declared::None),
            "a path that is not UTF-8",
        );
        assert!(e.to_string().contains("UTF-8"), "{e}");
    }
}

#[test]
fn a_store_that_is_not_a_finished_conversion_is_refused() {
    let none = Security {
        auth: Declared::None,
        quotas: Declared::None,
    };
    let d = converted();
    std::fs::remove_file(d.path().join(CONVERTED)).unwrap();
    refused(d.path(), &none, "no manifest");
    let d = converted();
    std::fs::write(d.path().join(CONVERTING), b"").unwrap();
    refused(d.path(), &none, "a conversion that did not conclude");
    let d = converted();
    let mut bytes = std::fs::read(d.path().join(CONVERTED)).unwrap();
    bytes[10] ^= 1;
    std::fs::write(d.path().join(CONVERTED), bytes).unwrap();
    refused(d.path(), &none, "a manifest whose checksum fails");
    let d = converted();
    std::fs::remove_file(d.path().join(CONVERTED)).unwrap();
    std::fs::create_dir(d.path().join(CONVERTED)).unwrap();
    refused(d.path(), &none, "a manifest that is a directory");
    let d = converted();
    std::fs::remove_file(d.path().join(CONVERTED)).unwrap();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(d.path().join(CONVERTED))
            .status()
            .unwrap()
            .success()
    );
    let (tx, rx) = std::sync::mpsc::channel();
    let dir = d.path().to_path_buf();
    std::thread::spawn(move || tx.send(declare(&dir, &none).is_err()).unwrap());
    assert_eq!(
        rx.recv_timeout(std::time::Duration::from_secs(10)),
        Ok(true),
        "a manifest that is a FIFO"
    );
}

#[test]
fn a_store_a_server_holds_is_refused_before_anything_is_read() {
    if crate::convert::alone_in_a_child(
        "convert::declare::tests::a_store_a_server_holds_is_refused_before_anything_is_read",
    ) {
        return;
    }
    let d = converted();
    let held = skeg_platform::ExclusiveDirLock::acquire(&d.path().join("shard-1")).unwrap();
    refused(
        d.path(),
        &sec(Declared::None, Declared::None),
        "a store held by another process",
    );
    drop(held);
    declare(d.path(), &sec(Declared::None, Declared::None)).unwrap();
}

#[test]
fn a_linked_shard_is_refused() {
    let d = converted();
    let elsewhere = tempfile::TempDir::new().unwrap();
    let moved = elsewhere.path().join("shard-1");
    std::fs::rename(d.path().join("shard-1"), &moved).unwrap();
    std::os::unix::fs::symlink(&moved, d.path().join("shard-1")).unwrap();
    refused(
        d.path(),
        &sec(Declared::None, Declared::None),
        "a linked shard",
    );
}

/// A `CONVERTED.tmp` a crash left before its rename is the residue of an
/// update that was not published: removed, and the update goes on. Anything
/// else by that name is not one, and is not touched.
#[test]
fn a_leftover_temporary_is_removed_only_when_it_is_a_plain_file() {
    let none = sec(Declared::None, Declared::None);
    let d = converted();
    std::fs::write(d.path().join(CONVERTED_TMP), b"half an update").unwrap();
    let done = declare(d.path(), &none).unwrap();
    assert!(done.removed_leftover);
    assert!(!d.path().join(CONVERTED_TMP).exists());
    let d = converted();
    std::fs::create_dir(d.path().join(CONVERTED_TMP)).unwrap();
    refused(d.path(), &none, "a temporary that is a directory");
    let d = converted();
    let outside = tempfile::TempDir::new().unwrap();
    std::fs::write(outside.path().join("target"), b"untouched").unwrap();
    std::os::unix::fs::symlink(outside.path().join("target"), d.path().join(CONVERTED_TMP))
        .unwrap();
    refused(d.path(), &none, "a temporary that is a link");
    assert_eq!(
        std::fs::read(outside.path().join("target")).unwrap(),
        b"untouched"
    );
}

/// Each window reports what it reached: a failure before the rename leaves
/// the old manifest in force and no temporary; one after the rename leaves
/// the new manifest published and says it is not certified - the store
/// opens on it, and a second update certifies it.
#[test]
fn each_window_reports_how_far_it_got() {
    if crate::convert::alone_in_a_child(
        "convert::declare::tests::each_window_reports_how_far_it_got",
    ) {
        return;
    }
    let none = sec(Declared::None, Declared::None);
    for stage in [Stage::TmpWritten, Stage::TmpSynced] {
        let d = converted();
        let old = std::fs::read(d.path().join(CONVERTED)).unwrap();
        probe(d.path(), stage, || Err(io::Error::other("stopped here")));
        let e = declare(d.path(), &none).expect_err("stopped");
        assert_eq!(
            (e.reached, e.tmp_left),
            (DeclareReached::Unchanged, false),
            "{stage:?}: {e}"
        );
        assert_eq!(
            std::fs::read(d.path().join(CONVERTED)).unwrap(),
            old,
            "{stage:?}"
        );
        assert!(!d.path().join(CONVERTED_TMP).exists(), "{stage:?}");
    }
    let d = converted();
    probe(d.path(), Stage::Renamed, || {
        Err(io::Error::other("the directory sync failed"))
    });
    let e = declare(d.path(), &none).expect_err("stopped");
    assert_eq!(e.reached, DeclareReached::PublishedUncertified, "{e}");
    assert_eq!(manifest(d.path()).security, none, "published");
    declare(d.path(), &none).expect("a second update certifies");
}

/// The temporary is synced before it is renamed, and the root after - each
/// observed on the resource itself.
#[test]
fn the_new_manifest_is_synced_before_its_rename_and_the_root_after() {
    use std::os::unix::fs::MetadataExt;
    let d = converted();
    let root = std::fs::metadata(d.path()).unwrap();
    let mark = skeg_platform::sync_log::mark();
    // Taken just before the rename: the temporary, and whether its sync is
    // already recorded by then.
    type Seen = Option<((u64, u64), bool)>;
    let renamed: std::sync::Arc<parking_lot::Mutex<Seen>> = Default::default();
    let seen = renamed.clone();
    let path = d.path().join(CONVERTED_TMP);
    probe(d.path(), Stage::TmpSynced, move || {
        let m = std::fs::metadata(&path)?;
        let id = (m.dev(), m.ino());
        *seen.lock() = Some((id, !skeg_platform::sync_log::since(mark, &[id]).is_empty()));
        Ok(())
    });
    declare(d.path(), &sec(Declared::None, Declared::None)).unwrap();
    let (tmp, synced_before_rename) = renamed.lock().expect("the probe ran");
    assert!(
        synced_before_rename,
        "the temporary was not synced before its rename"
    );
    let ids = [tmp, (root.dev(), root.ino())];
    assert_eq!(
        skeg_platform::sync_log::since(mark, &ids),
        ids.to_vec(),
        "the temporary, then the root"
    );
}

#[test]
fn a_second_identical_update_changes_nothing_and_succeeds() {
    if crate::convert::alone_in_a_child(
        "convert::declare::tests::a_second_identical_update_changes_nothing_and_succeeds",
    ) {
        return;
    }
    let d = converted();
    let none = sec(Declared::None, Declared::None);
    declare(d.path(), &none).unwrap();
    let once = std::fs::read(d.path().join(CONVERTED)).unwrap();
    declare(d.path(), &none).unwrap();
    assert_eq!(std::fs::read(d.path().join(CONVERTED)).unwrap(), once);
}

/// The declared file is read through the descriptor that was checked. A
/// path replaced between that check and the parse - by a FIFO, a link, or
/// another file - is never opened, never waited on, never read: the update
/// is refused because the path no longer names the file checked.
#[cfg(feature = "tenant-auth")]
#[test]
fn a_declared_file_replaced_while_it_is_checked_is_refused_without_reading_the_replacement() {
    for replacement in ["fifo", "link", "garbage"] {
        let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
        let (auth, _) = auth_files(files.path(), "auth.kdb");
        let (valid, _) = auth_files(files.path(), "valid.kdb");
        let swap = auth.clone();
        probe_file(&auth, move || {
            std::fs::remove_file(&swap).unwrap();
            match replacement {
                "fifo" => assert!(
                    std::process::Command::new("mkfifo")
                        .arg(&swap)
                        .status()
                        .unwrap()
                        .success()
                ),
                "link" => std::os::unix::fs::symlink(&valid, &swap).unwrap(),
                _ => std::fs::write(&swap, b"not an auth store").unwrap(),
            }
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let (dir, w) = (d.path().to_path_buf(), sec(ext(&auth), Declared::None));
        let before = snapshot(d.path());
        std::thread::spawn(move || {
            tx.send(
                declare(&dir, &w)
                    .map(|_| ())
                    .map_err(|e| (e.reached, e.error.to_string())),
            )
            .unwrap()
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap_or_else(|_| panic!("{replacement}: blocked"));
        let (reached, msg) = got.expect_err(replacement);
        assert_eq!(reached, DeclareReached::Unchanged, "{replacement}: {msg}");
        assert!(
            msg.contains("changed while it was checked"),
            "{replacement}: the replacement was read: {msg}"
        );
        assert_eq!(
            snapshot(d.path()),
            before,
            "{replacement}: the store changed"
        );
    }
}

/// A `CONVERTED.tmp` that appears after the start of the update is not this
/// update's: the exclusive creation fails, and it is left exactly as found.
#[test]
fn a_temporary_this_update_did_not_create_is_not_removed() {
    let d = converted();
    let tmp = d.path().join(CONVERTED_TMP);
    let put = tmp.clone();
    probe(d.path(), Stage::BeforeTmp, move || {
        std::fs::write(&put, b"someone else's")?;
        Ok(())
    });
    let e =
        declare(d.path(), &sec(Declared::None, Declared::None)).expect_err("the creation failed");
    assert_eq!(
        (e.reached, e.tmp_left),
        (DeclareReached::Unchanged, false),
        "{e}"
    );
    assert_eq!(
        std::fs::read(&tmp).unwrap(),
        b"someone else's",
        "removed a file this update did not create"
    );
}

/// One bound for writing and reading a manifest: an update that would write
/// one the reader refuses fails before the store changes.
#[cfg(feature = "tenant-auth")]
#[test]
fn an_update_that_would_outgrow_the_manifest_bound_changes_nothing() {
    use crate::conversion_marker::MANIFEST_MAX_BYTES;
    let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
    let (auth, _) = auth_files(files.path(), "auth.kdb");
    // Just under the bound as it stands.
    let mut m = manifest(d.path());
    let room = MANIFEST_MAX_BYTES as usize - m.encode().unwrap().len() - 8;
    m.converter = "x".repeat(m.converter.len() + room);
    std::fs::write(d.path().join(CONVERTED), m.encode().unwrap()).unwrap();
    assert!(
        gate(d.path()).is_err(),
        "fixture: a valid manifest, declaring nothing yet"
    );
    let e = refused(
        d.path(),
        &sec(ext(&auth), Declared::None),
        "a manifest over the bound",
    );
    assert!(e.to_string().contains("larger"), "{e}");
}

/// A leftover temporary keeps the store from opening; an update refused
/// for its size must not remove it on the way to the refusal.
#[cfg(feature = "tenant-auth")]
#[test]
fn an_update_refused_for_its_size_leaves_a_leftover_temporary_in_place() {
    use crate::conversion_marker::MANIFEST_MAX_BYTES;
    let (d, files) = (converted(), tempfile::TempDir::new().unwrap());
    let (auth, _) = auth_files(files.path(), "auth.kdb");
    let mut m = manifest(d.path());
    let room = MANIFEST_MAX_BYTES as usize - m.encode().unwrap().len() - 8;
    m.converter = "x".repeat(m.converter.len() + room);
    std::fs::write(d.path().join(CONVERTED), m.encode().unwrap()).unwrap();
    std::fs::write(d.path().join(CONVERTED_TMP), b"half an update").unwrap();
    let e = refused(
        d.path(),
        &sec(ext(&auth), Declared::None),
        "a leftover and a manifest over the bound",
    );
    assert!(e.to_string().contains("larger"), "{e}");
    assert_eq!(
        std::fs::read(d.path().join(CONVERTED_TMP)).unwrap(),
        b"half an update"
    );
}

/// The bound the update reads by is the one it writes by.
#[test]
fn a_manifest_in_force_over_the_bound_is_refused() {
    use crate::conversion_marker::MANIFEST_MAX_BYTES;
    let d = converted();
    let mut bytes = std::fs::read(d.path().join(CONVERTED)).unwrap();
    bytes.resize(MANIFEST_MAX_BYTES as usize + 1, b'x');
    std::fs::write(d.path().join(CONVERTED), bytes).unwrap();
    let e = refused(
        d.path(),
        &sec(Declared::None, Declared::None),
        "a manifest in force over the bound",
    );
    assert!(e.to_string().contains("larger"), "{e}");
}

#[test]
fn a_manifest_over_the_bound_is_never_encoded() {
    use crate::conversion_marker::MANIFEST_MAX_BYTES;
    let m = Manifest {
        converter: "x".repeat(MANIFEST_MAX_BYTES as usize),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security {
            auth: Declared::None,
            quotas: Declared::None,
        },
    };
    assert!(m.encode().is_err());
}

/// The report's first line says what happened, from the state reached.
#[test]
fn the_headline_follows_the_state_reached() {
    assert!(headline(DeclareReached::Unchanged).contains("NOT updated"));
    assert!(
        headline(DeclareReached::PublishedUncertified).contains("published")
            && !headline(DeclareReached::PublishedUncertified).contains("NOT updated")
    );
    assert!(
        headline(DeclareReached::Certified).contains("updated")
            && !headline(DeclareReached::Certified).contains("NOT")
    );
}
