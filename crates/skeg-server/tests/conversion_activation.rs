// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A converted store declares how its authentication and quotas are
//! provided, and the server serves it only as declared: a store whose
//! conversion names an authentication file does not start without that
//! file, however the rest of the server is configured. The data directory
//! does not hold either setting, so without this a converted store would
//! come up with none at all, and nothing would say so.

#![cfg(feature = "tenant-auth")]

use std::path::Path;

use skeg_server::Server;
use skeg_server::conversion_marker::{CONVERTED, Declared, Manifest, Security};
use skeg_server::tenant_auth::AuthStoreBackend;

fn converted(dir: &Path, auth: Declared, quotas: Declared) {
    let m = Manifest {
        converter: "test".into(),
        source: "ab".repeat(32),
        report: "cd".repeat(32),
        security: Security { auth, quotas },
    };
    std::fs::write(dir.join(CONVERTED), m.encode().unwrap()).unwrap();
}

/// An authentication file and its quotas beside it, both on disk.
fn auth_files(dir: &Path, name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let auth = dir.join(name);
    skeg_tenant::AuthStore::open(&auth).unwrap().save().unwrap();
    let quotas = dir.join(format!("{name}.quotas"));
    std::fs::write(&quotas, b"").unwrap();
    (auth, quotas)
}

async fn serve_once(server: Server) -> std::io::Result<()> {
    server.run_resp3_until(async { Ok(()) }).await
}

#[tokio::test]
async fn a_store_converted_with_external_auth_serves_only_with_that_file() {
    let secrets = tempfile::TempDir::new().unwrap();
    let (auth, quotas) = auth_files(secrets.path(), "auth.kdb");
    let (other, _) = auth_files(secrets.path(), "other.kdb");
    let alias = secrets.path().join("alias.kdb");
    std::os::unix::fs::symlink(&auth, &alias).unwrap();

    let data = tempfile::TempDir::new().unwrap();
    converted(
        data.path(),
        Declared::External(auth.clone()),
        Declared::External(quotas.clone()),
    );

    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap();
    let e = serve_once(server).await.unwrap_err();
    assert!(
        e.to_string().contains("--tenant-auth"),
        "no authentication: {e}"
    );

    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap()
        .with_tenant_backend(AuthStoreBackend::open(&other, true, None).unwrap());
    let e = serve_once(server).await.unwrap_err();
    assert!(e.to_string().contains("--tenant-auth"), "another file: {e}");

    // The authentication file by another name - a link - is not opened at
    // all: its lock would be another file than the real name's.
    assert!(
        AuthStoreBackend::open(&alias, true, None).is_err(),
        "credentials through a link"
    );
    std::os::unix::fs::symlink(&quotas, secrets.path().join("alias.kdb.quotas")).unwrap();
    assert!(
        AuthStoreBackend::open(&alias, true, None).is_err(),
        "credentials and quotas through links"
    );

    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap()
        .with_tenant_backend(AuthStoreBackend::open(&auth, true, None).unwrap());
    serve_once(server)
        .await
        .expect("the declared files, by their own names");
}

/// The file compared is the file the server read, not whatever the path
/// names by the time it starts serving: one replaced in between does not
/// pass for the declared one.
#[tokio::test]
async fn a_file_replaced_after_it_was_read_does_not_pass_for_the_declared_one() {
    let secrets = tempfile::TempDir::new().unwrap();
    let (auth, quotas) = auth_files(secrets.path(), "auth.kdb");
    let (other, other_quotas) = auth_files(secrets.path(), "other.kdb");
    let data = tempfile::TempDir::new().unwrap();
    converted(
        data.path(),
        Declared::External(auth.clone()),
        Declared::External(quotas.clone()),
    );

    // Read from one file, then the declared path atomically names another.
    let backend = AuthStoreBackend::open(&other, true, None).unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap()
        .with_tenant_backend(backend);
    std::fs::remove_file(&other).unwrap();
    std::fs::remove_file(&other_quotas).unwrap();
    std::os::unix::fs::symlink(&auth, &other).unwrap();
    std::os::unix::fs::symlink(&quotas, &other_quotas).unwrap();
    let e = serve_once(server).await.unwrap_err();
    assert!(e.to_string().contains("--tenant-auth"), "{e}");

    // A legitimate atomic replacement at the declared path - a new file, a
    // new inode - is what the next start reads, and passes.
    let (fresh, fresh_quotas) = auth_files(secrets.path(), "fresh.kdb");
    std::fs::rename(&fresh, &auth).unwrap();
    std::fs::rename(&fresh_quotas, &quotas).unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap()
        .with_tenant_backend(AuthStoreBackend::open(&auth, true, None).unwrap());
    serve_once(server)
        .await
        .expect("the replaced file, read at start");
}

/// The identity compared is only as good as the descriptor that keeps it:
/// the backend holds the files it read open, so the inode it names cannot
/// be reused by another file while the backend lives.
#[test]
fn the_backend_holds_the_files_it_read() {
    use skeg_server::tenant::TenantBackend;
    use std::os::unix::fs::MetadataExt;
    let secrets = tempfile::TempDir::new().unwrap();
    let (auth, quotas) = auth_files(secrets.path(), "auth.kdb");
    let before = [
        std::fs::metadata(&auth).unwrap(),
        std::fs::metadata(&quotas).unwrap(),
    ]
    .map(|m| (m.dev(), m.ino()));
    let backend = AuthStoreBackend::open(&auth, true, None).unwrap();
    std::fs::remove_file(&auth).unwrap();
    std::fs::remove_file(&quotas).unwrap();
    let loaded = backend.loaded_files().expect("the files read");
    for (file, was) in [loaded.auth, loaded.quotas].into_iter().zip(before) {
        let m = file
            .expect("held")
            .metadata()
            .expect("a descriptor still open");
        assert_eq!((m.dev(), m.ino()), was, "the same file");
        assert_eq!(m.nlink(), 0, "unlinked, and still held");
    }
}

/// A declared file unlinked and created again while a server that read the
/// old one is starting is another file: the old one is still held, so the
/// new one cannot take its identity.
#[tokio::test]
async fn a_declared_file_recreated_after_the_read_is_another_file() {
    let secrets = tempfile::TempDir::new().unwrap();
    let (auth, quotas) = auth_files(secrets.path(), "auth.kdb");
    let data = tempfile::TempDir::new().unwrap();
    converted(
        data.path(),
        Declared::External(auth.clone()),
        Declared::External(quotas.clone()),
    );
    let backend = AuthStoreBackend::open(&auth, true, None).unwrap();
    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap()
        .with_tenant_backend(backend);
    std::fs::remove_file(&auth).unwrap();
    std::fs::remove_file(&quotas).unwrap();
    auth_files(secrets.path(), "auth.kdb");
    let e = serve_once(server).await.unwrap_err();
    assert!(e.to_string().contains("--tenant-auth"), "{e}");
}

#[tokio::test]
async fn a_store_converted_with_nothing_declared_external_serves_as_declared() {
    let data = tempfile::TempDir::new().unwrap();
    converted(data.path(), Declared::None, Declared::None);
    let server = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0)
        .await
        .unwrap();
    serve_once(server).await.expect("declared none");
}

#[tokio::test]
async fn a_store_whose_conversion_declares_nothing_does_not_open() {
    let data = tempfile::TempDir::new().unwrap();
    converted(data.path(), Declared::Undeclared, Declared::None);
    let Err(e) = Server::bind_with_shards("127.0.0.1:0", data.path(), 2, 0).await else {
        panic!("a store with an undeclared authentication opened");
    };
    assert!(e.to_string().contains("activation is blocked"), "{e}");
}
