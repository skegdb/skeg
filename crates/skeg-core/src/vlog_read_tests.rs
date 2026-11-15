// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What each read path hands back: the stored value byte for byte, and an
//! error for a record whose checksum or framing does not hold.

use super::*;
use crate::record::HEADER_SIZE;
use std::io::{Read, Seek, SeekFrom, Write};
use tempfile::TempDir;

/// Edges of the record's padding and of the read buffer, an empty value first.
const SIZES: [usize; 7] = [0, 1, 107, 108, 4096, 65_537, 1 << 20];

/// Where in a record a bit is flipped, and whether the checksum is what
/// refuses it. A flip in a length or in the kind may be refused by the framing
/// first.
const FLIPS: [(&str, Damage, bool); 7] = [
    ("stored checksum", Damage::At(0), true),
    ("timestamp", Damage::At(4), true),
    ("key length", Damage::At(15), false),
    ("value length", Damage::At(19), false),
    ("key", Damage::At(HEADER_SIZE), true),
    ("first value byte", Damage::Value(0), true),
    ("last value byte", Damage::Value(VALUE_LEN - 1), true),
];

const VALUE_LEN: usize = 300;

#[derive(Clone, Copy)]
enum Damage {
    At(usize),
    Value(usize),
}

#[derive(Clone, Copy)]
enum ReadPath {
    BoundedOnThisThread,
    Bounded,
    Full,
}

async fn read(v: &VLog, key: &[u8], path: ReadPath) -> Result<Option<Bytes>> {
    let bounded = match path {
        ReadPath::Full => return v.get(key).await,
        ReadPath::Bounded => v.get_bounded(key, u32::MAX).await?,
        ReadPath::BoundedOnThisThread => v.get_bounded_sync(key, u32::MAX)?,
    };
    Ok(match bounded {
        BoundedGet::Found(value) => Some(value),
        BoundedGet::Missing => None,
        BoundedGet::Oversize { record_bytes } => panic!("oversize at {record_bytes}"),
    })
}

/// Reopened, so the hot-key cache starts empty and a read reaches the file.
async fn reopened(dir: &Path, records: &[(Vec<u8>, Vec<u8>)]) -> VLog {
    {
        let v = VLog::open(dir).await.unwrap();
        for (key, value) in records {
            v.set(key, value, Durability::Relaxed).await.unwrap();
        }
        v.flush().await.unwrap();
    }
    VLog::open(dir).await.unwrap()
}

fn flip_bit(dir: &Path, v: &VLog, key: &[u8], damage: Damage) {
    let entry = v.inner.index.borrow().get(key).copied().unwrap();
    let within = match damage {
        Damage::At(at) => at,
        Damage::Value(at) => HEADER_SIZE + key.len() + at,
    };
    let at = u64::from(entry.offset) + within as u64;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(segment_path(dir, entry.segment_id))
        .unwrap();
    let mut byte = [0u8];
    file.seek(SeekFrom::Start(at)).unwrap();
    file.read_exact(&mut byte).unwrap();
    byte[0] ^= 0x40;
    file.seek(SeekFrom::Start(at)).unwrap();
    file.write_all(&byte).unwrap();
}

async fn returns_the_stored_value(path: ReadPath) {
    let dir = TempDir::new().unwrap();
    let records: Vec<(Vec<u8>, Vec<u8>)> = SIZES
        .iter()
        .map(|&n| {
            let value = (0..n).map(|i| (i % 251) as u8).collect();
            (format!("k{n}").into_bytes(), value)
        })
        .collect();
    let v = reopened(dir.path(), &records).await;
    for (key, value) in &records {
        let got = read(&v, key, path).await.unwrap().unwrap();
        assert_eq!(&got[..], &value[..], "{} bytes", value.len());
    }
    assert_eq!(read(&v, b"absent", path).await.unwrap(), None);
}

/// Each flip on its own key: a read that succeeds caches its value, and the
/// next read of that key would not reach the damage. Flipping the bit back
/// shows the bit was the reason for the refusal. Every flip is judged before
/// the test fails, so one damage let through does not hide another.
async fn refuses_a_damaged_record(path: ReadPath) {
    let dir = TempDir::new().unwrap();
    let records: Vec<(Vec<u8>, Vec<u8>)> = (0..FLIPS.len())
        .map(|i| (format!("key{i}").into_bytes(), vec![0x5A; VALUE_LEN]))
        .collect();
    let v = reopened(dir.path(), &records).await;
    let mut let_through = Vec::new();
    for ((what, damage, by_checksum), (key, value)) in FLIPS.into_iter().zip(&records) {
        flip_bit(dir.path(), &v, key, damage);
        let refused = match read(&v, key, path).await {
            Err(Error::CrcMismatch { .. }) => true,
            Err(_) => !by_checksum,
            Ok(_) => false,
        };
        if !refused {
            let_through.push(what);
            continue;
        }
        flip_bit(dir.path(), &v, key, damage);
        assert_eq!(
            &read(&v, key, path).await.unwrap().unwrap()[..],
            &value[..],
            "{what}: bit restored"
        );
    }
    assert!(
        let_through.is_empty(),
        "read past its checks: {let_through:?}"
    );
}

#[tokio::test]
async fn a_read_on_the_calling_thread_returns_the_stored_value() {
    returns_the_stored_value(ReadPath::BoundedOnThisThread).await;
}

#[tokio::test]
async fn a_bounded_read_returns_the_stored_value() {
    returns_the_stored_value(ReadPath::Bounded).await;
}

#[tokio::test]
async fn a_full_read_returns_the_stored_value() {
    returns_the_stored_value(ReadPath::Full).await;
}

#[tokio::test]
async fn a_read_on_the_calling_thread_refuses_a_damaged_record() {
    refuses_a_damaged_record(ReadPath::BoundedOnThisThread).await;
}

#[tokio::test]
async fn a_bounded_read_refuses_a_damaged_record() {
    refuses_a_damaged_record(ReadPath::Bounded).await;
}

#[tokio::test]
async fn a_full_read_refuses_a_damaged_record() {
    refuses_a_damaged_record(ReadPath::Full).await;
}
