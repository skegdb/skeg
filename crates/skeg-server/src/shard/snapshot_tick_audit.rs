//! Contract probes for the periodic log/payload coordinator, without timers.
use super::*;
use crate::payload::Value;
use crate::payload_disk::DiskPostings;
use std::path::PathBuf;
use tempfile::TempDir;

struct Fixture {
    dir: TempDir,
    vlog: VLog,
    indexes: RwLock<VindexSet>,
    written: HashMap<String, (u64, u64)>,
}

impl Fixture {
    async fn new(names: &[&str]) -> Self {
        let dir = TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let mut indexes = HashMap::new();
        for name in names {
            let mut index = Vindex::new(
                VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
                    4,
                    skeg_vector::QuantKind::F32,
                ))),
                0,
            );
            index
                .payload
                .upsert(1, vec![("tag".into(), Value::Keyword("old".into()))]);
            indexes.insert(
                (*name).to_owned(),
                Arc::new(index_lock::IndexLock::new(name, index)),
            );
            std::fs::create_dir(dir.path().join(format!("vindex-{name}"))).unwrap();
        }
        vlog.set(b"fixture-payload", b"old", skeg_core::Durability::Relaxed)
            .await
            .unwrap();
        Self {
            dir,
            vlog,
            indexes: RwLock::new(indexes),
            written: HashMap::new(),
        }
    }

    fn vdir(&self, name: &str) -> PathBuf {
        self.dir.path().join(format!("vindex-{name}"))
    }
    fn payload(&self, name: &str) -> PathBuf {
        self.vdir(name).join("payload.idx")
    }
    fn stamp(&self) -> (u64, u64) {
        let snap = skeg_core::snapshot::read(self.dir.path()).expect("valid log snapshot");
        (u64::from(snap.hwm), snap.hwm_offset)
    }
    async fn tick(&mut self) {
        snapshot_and_payload_indexes(
            &self.vlog,
            &self.indexes,
            self.dir.path(),
            0,
            &mut self.written,
            false,
        )
        .await;
    }
    async fn change(&self, name: &str, value: &str) {
        self.vlog
            .set(
                b"fixture-payload",
                value.as_bytes(),
                skeg_core::Durability::Relaxed,
            )
            .await
            .unwrap();
        let index = self.indexes.read().get(name).unwrap().clone();
        index
            .with_write(|g| {
                g.payload
                    .upsert(1, vec![("tag".into(), Value::Keyword(value.into()))])
            })
            .await;
    }
    fn assert_payload(&self, name: &str, value: &str) {
        let stamp = self.stamp();
        assert_eq!(
            self.written.get(name),
            Some(&stamp),
            "memo must describe persisted data"
        );
        let payload = DiskPostings::open(&self.vdir(name), stamp, 0)
            .expect("payload has current stamp and valid CRC");
        assert_eq!(
            payload.postings("tag", &Value::Keyword(value.into())),
            vec![1]
        );
    }
}

#[cfg(unix)]
fn identity(file: &std::fs::File) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata().unwrap();
    (m.dev(), m.ino())
}

#[cfg(unix)]
#[tokio::test]
async fn idle_tick_replaces_neither_log_nor_payload_files() {
    let mut f = Fixture::new(&["a", "b"]).await;
    f.tick().await;
    let paths = [
        skeg_core::snapshot::snapshot_path(f.dir.path()),
        f.payload("a"),
        f.payload("b"),
    ];
    // Keep descriptors open, so unlink+recreate cannot reuse the old inode.
    let handles: Vec<_> = paths
        .iter()
        .map(|p| std::fs::File::open(p).unwrap())
        .collect();
    f.tick().await;
    for (path, old) in paths.iter().zip(handles.iter()) {
        assert_eq!(
            identity(old),
            identity(&std::fs::File::open(path).unwrap()),
            "idle tick rewrote {path:?}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn retry_of_one_payload_does_not_rewrite_the_successful_peer_or_log() {
    let mut f = Fixture::new(&["a", "b"]).await;
    std::fs::create_dir(f.payload("a")).unwrap();
    f.tick().await;
    assert!(!f.written.contains_key("a"));
    f.assert_payload("b", "old");
    let log_path = skeg_core::snapshot::snapshot_path(f.dir.path());
    let log = std::fs::File::open(&log_path).unwrap();
    let peer = std::fs::File::open(f.payload("b")).unwrap();
    std::fs::remove_dir(f.payload("a")).unwrap();
    f.tick().await;
    f.assert_payload("a", "old");
    assert_eq!(
        identity(&log),
        identity(&std::fs::File::open(log_path).unwrap())
    );
    assert_eq!(
        identity(&peer),
        identity(&std::fs::File::open(f.payload("b")).unwrap())
    );
}

#[tokio::test]
async fn payload_loaded_after_first_tick_is_not_permanently_skipped() {
    let mut f = Fixture::new(&["a"]).await;
    let index = f.indexes.read().get("a").unwrap().clone();
    index.with_write(|g| g.payload_loaded = false).await;
    f.tick().await;
    assert!(skeg_core::snapshot::read(f.dir.path()).is_some());
    assert!(!f.payload("a").exists());
    assert!(!f.written.contains_key("a"));
    index.with_write(|g| g.payload_loaded = true).await;
    f.tick().await;
    f.assert_payload("a", "old");
}

#[tokio::test]
async fn two_failed_payloads_recover_independently_across_ticks() {
    let mut f = Fixture::new(&["a", "b"]).await;
    std::fs::create_dir(f.payload("a")).unwrap();
    std::fs::create_dir(f.payload("b")).unwrap();
    f.tick().await;
    assert!(f.written.is_empty());
    let stamp = f.stamp();
    std::fs::remove_dir(f.payload("a")).unwrap();
    f.tick().await;
    f.assert_payload("a", "old");
    assert!(!f.written.contains_key("b"));
    assert!(f.payload("b").is_dir());
    std::fs::remove_dir(f.payload("b")).unwrap();
    f.tick().await;
    f.assert_payload("a", "old");
    f.assert_payload("b", "old");
    assert_eq!(f.stamp(), stamp, "no log mutation occurred during retries");
}

#[tokio::test]
async fn failed_payload_update_preserves_old_file_and_retries_new_stamp() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let old_stamp = f.stamp();
    let old = std::fs::read(f.payload("a")).unwrap();
    f.change("a", "new").await;
    let blocker = f.vdir("a").join("payload.idx.tmp");
    std::fs::create_dir(&blocker).unwrap();
    f.tick().await;
    assert_ne!(
        f.stamp(),
        old_stamp,
        "log must advance despite the payload failure"
    );
    assert_eq!(f.written.get("a"), Some(&old_stamp));
    assert_eq!(std::fs::read(f.payload("a")).unwrap(), old);
    std::fs::remove_dir(&blocker).unwrap();
    f.tick().await;
    f.assert_payload("a", "new");
}

#[tokio::test]
async fn log_failure_does_not_advance_payload_memo_and_retry_is_consistent() {
    let mut f = Fixture::new(&["a"]).await;
    f.tick().await;
    let stamp = f.stamp();
    let old = std::fs::read(f.payload("a")).unwrap();
    f.change("a", "new").await;
    let blocker = f.dir.path().join("index.snapshot.tmp");
    std::fs::create_dir(&blocker).unwrap();
    f.tick().await;
    std::fs::remove_dir(&blocker).unwrap();
    assert_eq!(f.stamp(), stamp);
    assert_eq!(f.written.get("a"), Some(&stamp));
    assert_eq!(std::fs::read(f.payload("a")).unwrap(), old);
    f.tick().await;
    f.assert_payload("a", "new");
}

#[tokio::test]
async fn mutation_between_payload_failure_and_retry_uses_latest_stamp() {
    let mut f = Fixture::new(&["a"]).await;
    std::fs::create_dir(f.payload("a")).unwrap();
    f.tick().await;
    let old_stamp = f.stamp();
    std::fs::remove_dir(f.payload("a")).unwrap();
    f.change("a", "new").await;
    f.tick().await;
    assert_ne!(f.stamp(), old_stamp);
    f.assert_payload("a", "new");
}

#[tokio::test]
async fn explicit_force_recreates_payload_even_when_log_is_unchanged() {
    let dir = TempDir::new().unwrap();
    let shards =
        ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
            .unwrap();
    shards.vindex_create("idx", 4, 0, 1).await.unwrap();
    shards
        .vset(
            "idx",
            1,
            vec![1.0; 4],
            0,
            None,
            Some(Bytes::from("tag=old")),
        )
        .await
        .unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    let payload = dir.path().join("shard-0/vindex-idx/payload.idx");
    assert!(payload.is_file());
    std::fs::remove_file(&payload).unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    assert!(
        payload.is_file(),
        "explicit force skipped a missing payload cache"
    );
}

/// An explicit request writes the log snapshot even when nothing changed.
///
/// The periodic pass skips a store that has not moved; an explicit one is a
/// different question - it is asked when a file may be missing or suspect, and
/// answering "nothing changed" would leave whatever is on disk in place.
#[cfg(unix)]
#[tokio::test]
async fn explicit_force_rewrites_the_log_snapshot_of_an_unchanged_store() {
    let dir = TempDir::new().unwrap();
    let shards =
        ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
            .unwrap();
    shards
        .set(b"k", b"v", skeg_core::group_commit::Durability::Relaxed)
        .await
        .unwrap();
    shards.write_snapshot_and_payload_indexes().await;

    let path = skeg_core::snapshot::snapshot_path(&dir.path().join("shard-0"));
    let before = std::fs::File::open(&path).unwrap();
    shards.write_snapshot_and_payload_indexes().await;
    let after = std::fs::File::open(&path).unwrap();
    assert_ne!(
        identity(&before),
        identity(&after),
        "an explicit request left the snapshot it was asked to write"
    );
}
