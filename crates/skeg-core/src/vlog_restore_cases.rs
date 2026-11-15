// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The hot copy's sixteen restore cases, driven on the real `VLog`: for each,
//! a new store takes the fixture's history up to its cut, a lease is begun,
//! the case's schedule runs against the producer or the consumer's staging,
//! and the consumer copies, checks every object against its attestation,
//! seals, checks the binding, publishes a head and opens the copy with the
//! native recovery.
//!
//! Run by the lab, not by the suite: `SKEG_RESTORE_CASES` names the fixture,
//! `SKEG_RESTORE_OBSERVED` where the observed cases go. The lab's wrapper
//! adds the source state and hands the result to the judge.
//!
//! `sync_class` is the class the lease's context names, the one its
//! receipt binds.

use super::*;
use crate::backup::{
    BackupError, BackupLease, BackupOptions, InventoryEntry, ObjectAttestation, manifest,
};
use crate::failpoint::{CommitFailpoint, arm_at, disarm_at, file_key, fired_at};
use serde_json::{Value, json};

const FIXTURE: &str = "SKEG_RESTORE_CASES";
const OBSERVED: &str = "SKEG_RESTORE_OBSERVED";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}

/// One batch of the fixture's history through the API it names.
async fn apply(v: &VLog, batch: &Value) {
    let ops = batch["ops"].as_array().unwrap();
    match batch["api"].as_str().unwrap() {
        "set_many" => {
            let pairs: Vec<(Vec<u8>, Vec<u8>)> = ops
                .iter()
                .map(|o| {
                    (
                        unhex(o["key_hex"].as_str().unwrap()),
                        unhex(o["value_hex"].as_str().unwrap()),
                    )
                })
                .collect();
            let refs: Vec<(&[u8], &[u8])> = pairs
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            // Relaxed: the Begin's barrier is what makes the cut durable.
            v.set_many(&refs, Durability::Relaxed).await.unwrap();
        }
        "del" => {
            assert_eq!(ops.len(), 1, "a del batch is one delete");
            v.del(
                &unhex(ops[0]["key_hex"].as_str().unwrap()),
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        other => panic!("unknown api {other}"),
    }
}

/// Why the consumer refused, as the fixture names it.
fn kind(e: &BackupError) -> &'static str {
    match e {
        BackupError::InvalidRequest(_) => "InvalidRequest",
        BackupError::LeaseExpired => "LeaseExpired",
        BackupError::DurabilityFault(_) | BackupError::LineageFailed => "DurabilityFault",
        BackupError::LeaseClosed => "LeaseClosed",
        BackupError::Sealed => "Sealed",
        BackupError::Deadline => "Deadline",
        BackupError::Busy(_) => "Busy",
        BackupError::RetentionExceeded { .. } => "RetentionExceeded",
        BackupError::Io(_) => "Io",
    }
}

/// What the consumer keeps of each object before it trusts the copy.
struct Staged {
    path: std::path::PathBuf,
    prefix_len: Option<u64>,
    attestation: ObjectAttestation,
}

/// The consumer's check of its staging against the producer's attestations:
/// every object present, at its prefix length, with its digest, of this cut.
fn verify(
    staging: &std::path::Path,
    lease: &BackupLease,
    staged: &[Staged],
) -> std::result::Result<(), String> {
    for (e, s) in lease.inventory().iter().zip(staged) {
        let prefix_len = s
            .prefix_len
            .ok_or("an object's prefix length is missing from the staging manifest")?;
        if s.attestation.object != e.object
            || s.attestation.prefix_len != prefix_len
            || prefix_len != e.prefix_len
        {
            return Err(format!(
                "the attestation of {:?} is not of this cut",
                e.path
            ));
        }
        let bytes =
            std::fs::read(staging.join(&s.path)).map_err(|err| format!("{:?}: {err}", s.path))?;
        if bytes.len() as u64 != prefix_len || sha256(&bytes) != s.attestation.sha256 {
            return Err(format!("{:?} is not what the producer attests", s.path));
        }
    }
    Ok(())
}

fn fsync_dir(dir: &std::path::Path) {
    std::fs::File::open(dir).unwrap().sync_all().unwrap();
}

async fn run_case(case: &Value) -> Value {
    let id = case["id"].as_str().unwrap();
    let schedule = case["schedule"].as_str().unwrap();
    let cut = case["cut_sequence"].as_u64().unwrap();
    let history = case["history"].as_array().unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let staging = tempfile::TempDir::new().unwrap();
    let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    for b in history
        .iter()
        .filter(|b| b["sequence"].as_u64().unwrap() <= cut)
    {
        apply(&v, b).await;
    }
    let mut row = json!({"id": id, "executed": true, "schedule": schedule, "cut_sequence": cut});
    let mut reached = schedule == "none";
    let mut evidence = Vec::<String>::new();
    let refuse = |mut row: Value, error: &str, reached: bool, evidence: Vec<String>| {
        row["outcome"] = json!("rejected");
        row["error"] = json!(error);
        row["head_published"] = json!(false);
        row["entries"] = Value::Null;
        row["schedule_reached"] = json!(reached);
        row["schedule_evidence"] = json!(evidence);
        row
    };

    let ttl = if schedule.starts_with("expire") {
        1500
    } else {
        60_000
    };
    let options = BackupOptions {
        ttl: std::time::Duration::from_millis(ttl),
        max_chunk_bytes: 1024,
        ..BackupOptions::default()
    };
    let begun = if schedule == "producer-sync-fault" {
        let key = file_key(&v.inner.read_segments.borrow().last().unwrap().file);
        let points = [
            CommitFailpoint::PerFileBatchSync,
            CommitFailpoint::SharedBatchSync,
        ];
        points.iter().for_each(|fp| arm_at(*fp, key));
        let begun = v.begin_backup(options).await;
        points.iter().for_each(|fp| disarm_at(*fp, key));
        reached = points.iter().any(|fp| fired_at(*fp, key));
        evidence.push(format!(
            "commit sync failpoint fired at the cut's barrier: {reached}"
        ));
        begun
    } else {
        v.begin_backup(options).await
    };
    let lease = match begun {
        Ok(lease) => lease,
        Err(e) => return refuse(row, kind(&e), reached, evidence),
    };
    let inventory = lease.inventory().to_vec();
    row["sync_class"] = json!(format!("{:?}", lease.context().durability));
    let session_id = format!(
        "{}-{}",
        inventory[0].object.opening, inventory[0].object.session
    );
    row["descriptor"] = json!({"session_id": session_id, "cut_id": session_id, "object_count": inventory.len(), "recipe": crate::backup::RECIPE});

    // The producer goes on while the copy is made.
    if matches!(
        schedule,
        "append-after-empty-cut" | "append-after-cut" | "rotate-compact"
    ) {
        let before = v.inner.layout_revision.get();
        for b in history
            .iter()
            .filter(|b| b["sequence"].as_u64().unwrap() > cut)
        {
            apply(&v, b).await;
        }
        reached = true;
        evidence.push(format!(
            "{} later batches applied after Begin",
            history
                .iter()
                .filter(|b| b["sequence"].as_u64().unwrap() > cut)
                .count()
        ));
        if schedule == "rotate-compact" {
            for i in 0..96u32 {
                v.set(
                    format!("fill{i}").as_bytes(),
                    &[0u8; 64],
                    Durability::Relaxed,
                )
                .await
                .unwrap();
                v.del(format!("fill{i}").as_bytes(), Durability::Relaxed)
                    .await
                    .unwrap();
            }
            let active = v.inner.active.borrow().id;
            let sealed: Vec<u16> = v
                .inner
                .read_segments
                .borrow()
                .iter()
                .map(|s| s.id)
                .filter(|id| *id != active)
                .collect();
            for seg in &sealed {
                v.compact_segment(*seg).await.unwrap();
            }
            let held = inventory.iter().all(|e| dir.path().join(&e.path).exists());
            reached = v.inner.layout_revision.get() > before && !sealed.is_empty() && held;
            evidence.push(format!("layout revision {before} -> {}, compacted {sealed:?}, cut's files still on disk: {held}", v.inner.layout_revision.get()));
        }
    }

    // Requests the producer must refuse.
    if schedule == "read-foreign-session-object" {
        let other = v.begin_backup(BackupOptions::default()).await.unwrap();
        let theirs = other.inventory()[0].object;
        let e = lease.read(theirs, 0, 16).await.unwrap_err();
        evidence.push(format!(
            "read of session {}'s object under session {}: {e}",
            theirs.session, inventory[0].object.session
        ));
        return refuse(row, kind(&e), true, evidence);
    }
    if schedule == "read-past-object-prefix" {
        let e = &inventory[0];
        let err = lease
            .read(e.object, e.prefix_len + 1, 16)
            .await
            .unwrap_err();
        evidence.push(format!(
            "read at {} of a prefix of {}: {err}",
            e.prefix_len + 1,
            e.prefix_len
        ));
        return refuse(row, kind(&err), true, evidence);
    }

    // Copy, attest, stage.
    let mut staged = Vec::new();
    for e in &inventory {
        let mut bytes = Vec::new();
        loop {
            let chunk = lease
                .read(e.object, bytes.len() as u64, 1024)
                .await
                .unwrap();
            if chunk.as_ref().is_empty() {
                break;
            }
            bytes.extend_from_slice(chunk.as_ref());
        }
        let attestation = lease.object_digest(e.object).await.unwrap();
        let file = staging.path().join(&e.path);
        std::fs::write(&file, &bytes).unwrap();
        std::fs::File::open(&file).unwrap().sync_all().unwrap();
        staged.push(Staged {
            path: e.path.clone(),
            prefix_len: Some(e.prefix_len),
            attestation,
        });
    }
    fsync_dir(staging.path());

    // Damage between the producer's word and the consumer's check.
    let first = staging.path().join(&staged[0].path);
    match schedule {
        "remove-object" => std::fs::remove_file(&first).unwrap(),
        "flip-object-byte" | "truncate-object" => {
            let mut bytes = std::fs::read(&first).unwrap();
            assert!(!bytes.is_empty(), "{id}: the damaged object is empty");
            if schedule == "flip-object-byte" {
                let mid = bytes.len() / 2;
                bytes[mid] ^= 0x01;
            } else {
                bytes.pop();
            }
            std::fs::write(&first, &bytes).unwrap();
        }
        "omit-required-metadata" => staged[0].prefix_len = None,
        "replace-attestation-with-foreign-cut" => {
            let other = v.begin_backup(BackupOptions::default()).await.unwrap();
            staged[0].attestation = other
                .object_digest(other.inventory()[0].object)
                .await
                .unwrap();
        }
        _ => {}
    }
    if matches!(
        schedule,
        "remove-object"
            | "flip-object-byte"
            | "truncate-object"
            | "omit-required-metadata"
            | "replace-attestation-with-foreign-cut"
    ) {
        reached = true;
        evidence.push(format!(
            "{schedule} applied to {:?} in staging",
            staged[0].path
        ));
    }
    if let Err(why) = verify(staging.path(), &lease, &staged) {
        evidence.push(format!("consumer check: {why}"));
        return refuse(row, "Corruption", reached, evidence);
    }

    if schedule == "expire-before-seal" {
        tokio::time::sleep(std::time::Duration::from_millis(ttl + 300)).await;
        let e = lease.seal().unwrap_err();
        evidence.push(format!("seal {}ms after a {ttl}ms lease: {e}", ttl + 300));
        return refuse(row, kind(&e), true, evidence);
    }
    let receipt = lease.seal().unwrap();
    let attestations: Vec<ObjectAttestation> =
        staged.iter().map(|s| s.attestation.clone()).collect();
    let specs: Vec<_> = inventory.iter().map(InventoryEntry::spec).collect();
    let recomputed =
        manifest::Manifest::new(lease.context(), &specs, &attestations).map(|m| m.binding());
    if receipt.context != lease.context()
        || receipt.attestations != attestations
        || recomputed != Ok(receipt.binding)
    {
        evidence.push("receipt binding differs from the consumer's attestations".into());
        return refuse(row, "Corruption", reached, evidence);
    }
    let sealed_id = format!("{}-{}", receipt.context.opening, receipt.context.session);
    row["seal"] = json!({"session_id": sealed_id, "cut_id": sealed_id, "binding": hex(&receipt.binding), "producer": hex(&receipt.context.producer)});
    row["objects"] = json!(inventory.iter().zip(&staged).map(|(e, s)| {
        let local = sha256(&std::fs::read(staging.path().join(&s.path)).unwrap());
        json!({
            "object_id": format!("{}-{}-{}-{}-{}", e.object.opening, e.object.session, e.object.segment, e.object.dev, e.object.ino),
            "session_id": session_id, "cut_id": session_id,
            "generation": format!("{}-{}", e.object.dev, e.object.ino),
            "path": e.path.to_string_lossy(),
            "prefix_len": e.prefix_len,
            "digest_sha256": hex(&s.attestation.sha256),
            "local_sha256": hex(&local),
        })
    }).collect::<Vec<_>>());
    if schedule == "expire-after-seal" {
        tokio::time::sleep(std::time::Duration::from_millis(ttl + 300)).await;
        reached = std::time::Instant::now() > lease.status().deadline;
        evidence.push(format!("lease past its deadline after Seal: {reached}"));
    }
    drop(lease);

    // Publish: the head names the binding, durable before it is announced.
    let head = staging.path().join("HEAD");
    std::fs::write(&head, hex(&receipt.binding)).unwrap();
    std::fs::File::open(&head).unwrap().sync_all().unwrap();
    fsync_dir(staging.path());
    row["head_published"] = json!(true);
    if schedule == "consumer-crash-after-publication" {
        // Everything of the consumer and the producer is dropped; only what
        // is on disk in staging is left to reopen.
        drop(v);
        reached = std::fs::read_to_string(&head).unwrap() == hex(&receipt.binding);
        evidence.push(format!("producer and consumer dropped after a durable head; head on disk names the binding: {reached}"));
    }
    std::fs::remove_file(&head).unwrap();
    let restored = VLog::open_with_max_segment(staging.path(), 4096)
        .await
        .unwrap();
    row["native_reopen"] = json!(true);
    let mut entries = Vec::new();
    let mut keys = restored.keys();
    keys.sort();
    for k in keys {
        let value = restored
            .get(&k)
            .await
            .unwrap()
            .expect("a listed key has a value");
        entries.push(json!({"key_hex": hex(&k), "value_hex": hex(&value)}));
    }
    row["entries"] = json!(entries);
    row["outcome"] = json!("restored");
    row["schedule_reached"] = json!(reached);
    row["schedule_evidence"] = json!(evidence);
    row
}

/// The lab's entry point: every case of the fixture, once, in order.
#[tokio::test]
#[ignore = "run by the lab's restore-case wrapper"]
async fn the_restore_cases() {
    let fixture =
        std::fs::read(std::env::var_os(FIXTURE).expect("SKEG_RESTORE_CASES names the fixture"))
            .unwrap();
    let spec: Value = serde_json::from_slice(&fixture).unwrap();
    let mut cases = Vec::new();
    for case in spec["cases"].as_array().unwrap() {
        cases.push(run_case(case).await);
    }
    let out = json!({"fixture_sha256": hex(&sha256(&fixture)), "cases": cases});
    std::fs::write(
        std::env::var_os(OBSERVED).expect("SKEG_RESTORE_OBSERVED names the output"),
        serde_json::to_vec_pretty(&out).unwrap(),
    )
    .unwrap();
}
