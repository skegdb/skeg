// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A log on a volume smaller than its segment cap, written until the volume
//! is full. On macOS a segment reserves no blocks, so the full disk shows at
//! the write that needs the space: that write is refused as `StorageFull`,
//! every write acknowledged before it reads back after a reopen, and the log
//! takes writes again once space is freed. A refused write is not proven
//! absent: its bytes may have reached the file before the sync failed, and a
//! reopen may find them whole - never torn. APFS refuses with some room still
//! free, so a write retried after the refusal may be refused again or taken;
//! one that is taken is acknowledged and reads back like any other.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::*;

/// A small APFS volume mounted for one test, detached on drop.
struct Volume {
    _dir: tempfile::TempDir,
    mount: PathBuf,
}

impl Volume {
    fn new(megabytes: u32) -> Self {
        let dir = tempfile::TempDir::new().unwrap();
        let image = dir.path().join("volume.dmg");
        let mount = dir.path().join("mnt");
        std::fs::create_dir(&mount).unwrap();
        let size = format!("{megabytes}m");
        run(Command::new("hdiutil")
            .args([
                "create", "-quiet", "-size", &size, "-fs", "APFS", "-volname", "skegfull",
            ])
            .arg(&image));
        run(Command::new("hdiutil")
            .args(["attach", "-quiet", "-nobrowse", "-mountpoint"])
            .arg(&mount)
            .arg(&image));
        Self { _dir: dir, mount }
    }

    fn path(&self) -> &Path {
        &self.mount
    }
}

impl Drop for Volume {
    fn drop(&mut self) {
        let _ = Command::new("hdiutil")
            .args(["detach", "-quiet", "-force"])
            .arg(&self.mount)
            .status();
    }
}

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap();
    assert!(status.success(), "{cmd:?}: {status}");
}

fn is_full(e: &Error) -> bool {
    matches!(e, Error::Io(io) if io.kind() == std::io::ErrorKind::StorageFull)
}

#[tokio::test]
async fn a_full_disk_refuses_the_write_and_keeps_every_acknowledged_one() {
    const MB: u64 = 1 << 20;
    let volume = Volume::new(32);
    let dir = volume.path().join("log");
    std::fs::create_dir(&dir).unwrap();
    // Room held outside the log, given back once the log is full.
    let filler = volume.path().join("filler");
    std::fs::write(&filler, vec![1u8; 4 << 20]).unwrap();
    let value = vec![0x5au8; 64 << 10];
    let mut acked = 0u32;
    let mut retry_taken = false;
    {
        // A cap past the whole volume: the segment opens, its tail a hole.
        let v = VLog::open_with_max_segment(&dir, 256 * MB).await.unwrap();
        let refused = loop {
            match v
                .set(format!("k{acked}").as_bytes(), &value, Durability::Power)
                .await
            {
                Ok(()) => acked += 1,
                Err(e) => break e,
            }
            assert!(acked < 4096, "32 MB never filled");
        };
        assert!(is_full(&refused), "the refusal: {refused:?}");
        assert!(
            acked > 8,
            "the volume filled after {acked} writes: the case proves nothing"
        );
        match v.set(b"after", &value, Durability::Power).await {
            Ok(()) => retry_taken = true,
            Err(again) => assert!(is_full(&again), "the second refusal: {again:?}"),
        }
        if retry_taken {
            assert_eq!(
                v.get(b"after").await.unwrap().as_deref(),
                Some(&value[..]),
                "the taken retry before the reopen"
            );
        }
        for i in 0..acked {
            assert_eq!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
                Some(&value[..]),
                "k{i} before the reopen"
            );
        }
    }
    let v = VLog::open_with_max_segment(&dir, 256 * MB).await.unwrap();
    for i in 0..acked {
        assert_eq!(
            v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
            Some(&value[..]),
            "k{i} after the reopen"
        );
    }
    let retried = v.get(b"after").await.unwrap();
    if retry_taken {
        assert_eq!(
            retried.as_deref(),
            Some(&value[..]),
            "the taken retry after the reopen"
        );
    } else {
        assert!(
            retried.is_none() || retried.as_deref() == Some(&value[..]),
            "a refused write came back torn"
        );
    }
    drop(v);
    std::fs::remove_file(&filler).unwrap();
    let v = VLog::open_with_max_segment(&dir, 256 * MB).await.unwrap();
    v.set(b"after", &value, Durability::Power).await.unwrap();
    drop(v);
    let v = VLog::open_with_max_segment(&dir, 256 * MB).await.unwrap();
    assert_eq!(
        v.get(b"after").await.unwrap().as_deref(),
        Some(&value[..]),
        "the write after space came back"
    );
    for i in 0..acked {
        assert_eq!(
            v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
            Some(&value[..]),
            "k{i} at the end"
        );
    }
}
