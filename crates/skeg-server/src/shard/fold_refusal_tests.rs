// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A payload fold refused on a pass says why on exactly one counter, once;
//! the refusals of one incarnation are counted until it folds, and the
//! eighth in a row is warned about once while the fold is still tried. Each
//! case runs alone in a child process: the counters are process-wide.
use super::*;
use crate::payload::Value;
use crate::payload_disk::DiskPostings;
use skeg_telemetry::Counter;

const NAME: &str = "refused";
/// Room for a one-row index's `payload.idx` write and less than a chunk.
const WRITE_ROOM: u64 = 128 << 10;
const REASONS: [(FoldRefusal, Counter); 5] = [
    (FoldRefusal::WriteRoom, Counter::PayloadFoldRefusedWriteRoom),
    (
        FoldRefusal::CandidateCredit,
        Counter::PayloadFoldRefusedCandidateCredit,
    ),
    (
        FoldRefusal::CandidateGrowth,
        Counter::PayloadFoldRefusedCandidateGrowth,
    ),
    (FoldRefusal::Stale, Counter::PayloadFoldRefusedStale),
    (
        FoldRefusal::Unreadable,
        Counter::PayloadFoldRefusedUnreadable,
    ),
];

/// In the parent, run `test` alone in a child and return `None`; in the
/// child, a current-thread runtime to run the case on.
fn in_child(test: &str) -> Option<tokio::runtime::Runtime> {
    if crate::convert::alone_in_a_child(&format!("shard::fold_refusal_tests::{test}")) {
        return None;
    }
    Some(
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
    )
}

#[derive(Debug)]
struct FixedRoom(u64);

impl crate::memory::MemorySource for FixedRoom {
    fn headroom(&self) -> crate::memory::Headroom {
        crate::memory::Headroom::Known(self.0)
    }
}

fn index_at(
    memory: &Arc<crate::memory::MemoryGovernor>,
    generation: u128,
) -> Arc<index_lock::IndexLock> {
    let mut index = Vindex::new_at(
        VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(4, QuantKind::F32))),
        0,
        IndexGeneration::new(generation),
        memory.clone(),
    )
    .with_persistence(super::Persistence::Durable);
    index.payload.upsert(1, vec![("tag".into(), Value::Int(7))]);
    let live = index.payload.payload_heap_bytes();
    index.reserve_payload_memory(memory, live).unwrap();
    assert_eq!(
        Vindex::reservation_bytes(&index.payload_memory),
        MEMORY_CHUNK,
        "fixture: the live index holds one chunk"
    );
    Arc::new(index_lock::IndexLock::new(NAME, index))
}

fn counts() -> [u64; 5] {
    REASONS.map(|(_, c)| skeg_telemetry::counter_value(c))
}

/// One index `NAME` of incarnation 7 on a governor of two chunks, half of
/// it the live index's.
struct Store {
    dir: tempfile::TempDir,
    vlog: VLog,
    memory: Arc<crate::memory::MemoryGovernor>,
    indexes: RwLock<VindexSet>,
    written: HashMap<String, PayloadMemo>,
}

impl Store {
    async fn new() -> Self {
        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        vlog.set(b"seed", b"value", Durability::Relaxed)
            .await
            .unwrap();
        let memory = Arc::new(
            crate::memory::MemoryGovernor::new(
                Arc::new(FixedRoom(2 * MEMORY_CHUNK)),
                None,
                Some(0),
            )
            .unwrap(),
        );
        let indexes = RwLock::new(HashMap::from([(NAME.to_owned(), index_at(&memory, 7))]));
        Self {
            dir,
            vlog,
            memory,
            indexes,
            written: HashMap::new(),
        }
    }

    fn entry(&self) -> Arc<index_lock::IndexLock> {
        vindex_entry(&self.indexes, NAME).unwrap()
    }

    fn file(&self) -> std::path::PathBuf {
        self.dir.path().join(format!("vindex-{NAME}/payload.idx"))
    }

    /// Everything the governor has left, taken.
    fn take_the_rest(&self) -> crate::memory::MemoryReservation {
        self.memory
            .try_reserve(2 * MEMORY_CHUNK - self.memory.reserved_bytes())
            .unwrap()
    }

    /// Room for the file's write and not for the candidate.
    fn leave_write_room(&self) -> crate::memory::MemoryReservation {
        self.memory
            .try_reserve(2 * MEMORY_CHUNK - self.memory.reserved_bytes() - WRITE_ROOM)
            .unwrap()
    }

    /// A write: the index's epoch and the log's stamp move, so a fold is
    /// owed again and its file is rewritten.
    async fn write(&self, id: u64) {
        self.entry()
            .write()
            .payload
            .upsert(id, vec![("tag".into(), Value::Int(8))]);
        self.vlog
            .set(format!("k{id}").as_bytes(), b"v", Durability::Relaxed)
            .await
            .unwrap();
    }

    async fn pass(&mut self) {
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

    /// The pass since `before` refused for `why`: its counter alone moved,
    /// by one, and the memo's streak is `streak` with `why` last.
    fn was_refused(&self, before: [u64; 5], why: FoldRefusal, streak: u32) {
        let after = counts();
        let moved: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        let want: Vec<u64> = REASONS.iter().map(|(r, _)| u64::from(*r == why)).collect();
        let memo = self.written.get(NAME);
        assert_eq!(
            (
                moved,
                memo.and_then(|m| m.last_refusal),
                memo.map_or(0, |m| m.refusals)
            ),
            (want, Some(why), streak),
            "a refused fold did not name its reason"
        );
    }

    async fn refused(&mut self, why: FoldRefusal, streak: u32) {
        let before = counts();
        self.pass().await;
        self.was_refused(before, why, streak);
    }

    fn adopted(&self) -> bool {
        self.entry().read().payload.memory_bytes().1 > 0
    }
}

#[test]
fn a_fold_without_room_to_write_names_write_room() {
    let Some(rt) = in_child("a_fold_without_room_to_write_names_write_room") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let _rest = s.take_the_rest();
        s.refused(FoldRefusal::WriteRoom, 1).await;
        s.refused(FoldRefusal::WriteRoom, 2).await;
        assert!(!s.file().exists(), "fixture: a refused write wrote a file");
        assert!(!s.adopted());
    });
}

#[test]
fn a_fold_without_room_for_its_candidate_names_candidate_credit() {
    let Some(rt) = in_child("a_fold_without_room_for_its_candidate_names_candidate_credit") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let _rest = s.leave_write_room();
        s.refused(FoldRefusal::CandidateCredit, 1).await;
        assert!(s.file().exists(), "fixture: the file was not written");
        s.refused(FoldRefusal::CandidateCredit, 2).await;
        assert!(!s.adopted());
    });
}

#[test]
fn a_fold_raced_by_a_write_names_stale() {
    use crate::failpoint::{
        SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
    };
    let Some(rt) = in_child("a_fold_raced_by_a_write_names_stale") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let entry = s.entry();
        arm_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, NAME);
        let before = counts();
        let race = async {
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                wait_search_reached(SearchFailpoint::PayloadFoldBeforeSwap, NAME),
            )
            .await
            .expect("fixture: the fold never reached its swap");
            entry
                .write()
                .payload
                .upsert(2, vec![("tag".into(), Value::Int(8))]);
            release_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, NAME);
        };
        tokio::join!(s.pass(), race);
        s.was_refused(before, FoldRefusal::Stale, 1);
        assert!(!s.adopted());
    });
}

/// The file written, then cut short: no header to estimate from.
#[test]
fn a_fold_with_no_estimate_names_unreadable() {
    let Some(rt) = in_child("a_fold_with_no_estimate_names_unreadable") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let rest = s.leave_write_room();
        s.refused(FoldRefusal::CandidateCredit, 1).await;
        std::fs::write(s.file(), b"skeg").unwrap();
        let generation = s.written[NAME].generation;
        let stamp = s.written[NAME]
            .stamp
            .expect("fixture: the file was written");
        assert!(
            DiskPostings::peek_directory_heap_bytes(
                &s.dir.path().join(format!("vindex-{NAME}")),
                stamp,
                generation
            )
            .is_none(),
            "fixture: the cut file still has an estimate"
        );
        drop(rest);
        s.refused(FoldRefusal::Unreadable, 2).await;
        assert!(!s.adopted());
    });
}

/// The file written, then one byte of its body flipped: the header gives an
/// estimate, the open refuses the body.
#[test]
fn a_fold_whose_file_does_not_open_names_unreadable() {
    let Some(rt) = in_child("a_fold_whose_file_does_not_open_names_unreadable") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let rest = s.leave_write_room();
        s.refused(FoldRefusal::CandidateCredit, 1).await;
        let mut bytes = std::fs::read(s.file()).unwrap();
        *bytes.last_mut().unwrap() ^= 0xff;
        std::fs::write(s.file(), &bytes).unwrap();
        let (vdir, stamp, generation) = (
            s.dir.path().join(format!("vindex-{NAME}")),
            s.written[NAME]
                .stamp
                .expect("fixture: the file was written"),
            s.written[NAME].generation,
        );
        assert!(
            DiskPostings::peek_directory_heap_bytes(&vdir, stamp, generation).is_some(),
            "fixture: the header was damaged"
        );
        assert!(
            DiskPostings::open(&vdir, stamp, generation).is_none(),
            "fixture: the damaged body still opens"
        );
        drop(rest);
        s.refused(FoldRefusal::Unreadable, 2).await;
        assert!(!s.adopted());
    });
}

/// Eight refusals in a row, through a rewrite of the file and a change of
/// reason, warn once; the ninth is still tried and counted; room back, the
/// next pass folds and the streak ends; a new streak warns once again.
#[test]
fn a_fold_refused_past_the_limit_warns_once_and_is_still_tried() {
    let Some(rt) = in_child("a_fold_refused_past_the_limit_warns_once_and_is_still_tried") else {
        return;
    };
    let (log, _guard) = crate::admission::capture::counting();
    let warns = || {
        log.warn_lines()
            .iter()
            .filter(|l| l.contains("payload fold") && l.contains(NAME))
            .count()
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let rest = s.leave_write_room();
        for n in 1..=3 {
            s.refused(FoldRefusal::CandidateCredit, n).await;
        }
        let first = s.written[NAME].stamp;
        s.write(2).await;
        s.refused(FoldRefusal::CandidateCredit, 4).await;
        assert_ne!(
            s.written[NAME].stamp, first,
            "fixture: the file was not rewritten"
        );
        for n in 5..=6 {
            s.refused(FoldRefusal::CandidateCredit, n).await;
        }
        let no_write = s.take_the_rest();
        s.write(3).await;
        s.refused(FoldRefusal::WriteRoom, 7).await;
        assert_eq!(warns(), 0, "a fold refused 7 times was warned about");
        s.refused(FoldRefusal::WriteRoom, 8).await;
        assert_eq!(
            warns(),
            1,
            "the 8th refusal in a row was not warned about once"
        );
        s.refused(FoldRefusal::WriteRoom, 9).await;
        assert_eq!(warns(), 1, "a refusal past the 8th was warned about again");

        drop((no_write, rest));
        let before = counts();
        s.pass().await;
        assert!(s.adopted(), "the fold was not tried once there was room");
        assert_eq!(
            counts(),
            before,
            "a fold that happened was counted as refused"
        );
        assert_eq!(
            (s.written[NAME].refusals, s.written[NAME].last_refusal),
            (0, None),
            "the fold did not end the streak"
        );

        s.write(4).await;
        let _rest = s.take_the_rest();
        for n in 1..=8 {
            s.refused(FoldRefusal::WriteRoom, n).await;
        }
        assert_eq!(warns(), 2, "a new streak did not warn once");
    });
}

/// An index dropped and created again under the same name is a new
/// incarnation: its refusals start from one.
#[test]
fn a_new_incarnation_starts_a_new_streak() {
    let Some(rt) = in_child("a_new_incarnation_starts_a_new_streak") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        let rest = s.leave_write_room();
        s.refused(FoldRefusal::CandidateCredit, 1).await;
        s.refused(FoldRefusal::CandidateCredit, 2).await;
        drop(rest);
        let again = index_at(&s.memory, 8);
        s.indexes.write().insert(NAME.to_owned(), again);
        let _rest = s.leave_write_room();
        s.refused(FoldRefusal::CandidateCredit, 1).await;
        assert_eq!(
            s.written[NAME].generation, 8,
            "the streak is not the new incarnation's"
        );
    });
}

/// A fold adopted at a stamp, then the index created again under its name
/// with the log not moved: the new incarnation's fold is still owed.
#[test]
fn an_adopted_fold_is_owed_again_for_a_new_incarnation() {
    let Some(rt) = in_child("an_adopted_fold_is_owed_again_for_a_new_incarnation") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        s.pass().await;
        assert!(s.adopted(), "fixture: the first fold was not adopted");
        let again = index_at(&s.memory, 8);
        s.indexes.write().insert(NAME.to_owned(), again);
        s.pass().await;
        assert!(s.adopted(), "an adopted memo hid a fold still owed");
    });
}

/// A fold adopted at a stamp, then a payload write that moves the epoch and
/// not the log: the fold is still owed.
#[test]
fn an_adopted_fold_is_owed_again_after_its_epoch_moves() {
    let Some(rt) = in_child("an_adopted_fold_is_owed_again_after_its_epoch_moves") else {
        return;
    };
    rt.block_on(async {
        let mut s = Store::new().await;
        s.pass().await;
        assert!(s.adopted(), "fixture: the first fold was not adopted");
        s.entry()
            .write()
            .payload
            .upsert(2, vec![("tag".into(), Value::Int(8))]);
        assert!(
            s.entry().read().payload.memory_bytes().2 > 0,
            "fixture: the write left no delta"
        );
        s.pass().await;
        assert_eq!(
            s.entry().read().payload.memory_bytes().2,
            0,
            "an adopted memo hid a fold still owed"
        );
    });
}
