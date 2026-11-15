// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A placement job (router training, reshard, overlap) holds the store's one
//! permit and its memory until its task ends, not until its caller gives up;
//! a cancel and a publication race for one decision; the index it publishes
//! for is the incarnation it was granted, checked where DROP and CREATE are
//! serialised; training runs off the runtime.
//!
//! The windows are gates (`PlacementFailpoint::Placement*`), keyed by the
//! scoped index name, so no test races a timer to land in one.

use skeg_server::admission::AdmissionError;
use skeg_server::failpoint::{
    PlacementFailpoint, WriteFailpoint, arm_at, arm_gate_at, disarm_at, fired_at, fired_gate_at,
    release_gate_at, training_thread, wait_reached,
};
use skeg_server::shard::{ShardError, ShardSet};
use skeg_vector::QuantKind;
use std::time::{Duration, Instant};

const TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };
const DIM: usize = 16;
const ROWS: u64 = 120;
const LIMIT: Option<u64> = Some(1_000_000);
const TRAINING: PlacementFailpoint = PlacementFailpoint::PlacementTraining;
const BEFORE: PlacementFailpoint = PlacementFailpoint::PlacementBeforeArbitration;
const WON: PlacementFailpoint = PlacementFailpoint::PlacementPublishWon;

fn cluster_vec(id: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[(id % 2) as usize] = 1.0;
    let mut s = (id << 1) | 1;
    for slot in v.iter_mut().skip(2) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *slot = if s % 2 == 0 { 0.5 } else { -0.5 };
    }
    v
}

fn scoped(tenant: u128, index: &str) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    for b in tenant.to_le_bytes() {
        let _ = write!(s, "{b:02x}");
    }
    s.push_str("::");
    s.push_str(index);
    s
}

fn open(dir: &std::path::Path) -> ShardSet {
    ShardSet::open_mode_with_workers(dir, 2, false, TIER, 1).unwrap()
}

async fn index(shards: &ShardSet, tenant: u128, name: &str) {
    shards
        .vindex_create_scoped(name, DIM as u32, 4, 1)
        .await
        .unwrap();
    for id in 0..ROWS {
        shards
            .vset(name, id, cluster_vec(id), tenant, LIMIT, None)
            .await
            .unwrap();
    }
}

fn router_file(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    dir.join(format!("router-{name}.bin"))
}

/// Until `f` answers true, within `deadline`.
async fn until(what: &str, deadline: Duration, mut f: impl AsyncFnMut() -> bool) {
    let end = Instant::now() + deadline;
    while !f().await {
        assert!(Instant::now() < end, "{what}: not within {deadline:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn busy(r: &Result<u64, ShardError>) -> bool {
    matches!(
        r,
        Err(ShardError::Admission(AdmissionError::PlacementJobBusy))
    )
}

/// One permit per store: tenant B is refused while A's job lives - its
/// caller gone - and runs once A's task has ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_tenant_s_job_waits_for_the_first_job_s_task_not_its_caller() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let (a, b) = (scoped(1, "cm-a"), scoped(2, "cm-b"));
    index(&shards, 1, &a).await;
    index(&shards, 2, &b).await;
    let baseline = shards.memory().reserved_bytes();

    arm_gate_at(TRAINING, &a);
    let caller = {
        let (s, n) = (shards.clone(), a.clone());
        tokio::spawn(async move { s.train_router(&n, 0.25, 5).await })
    };
    wait_reached(TRAINING, &a).await;
    assert!(
        shards.memory().reserved_bytes() > baseline,
        "the training's samples are charged"
    );
    caller.abort();
    let _ = caller.await;
    assert!(
        busy(&shards.train_router(&b, 0.25, 5).await),
        "B ran beside A's live job"
    );
    release_gate_at(TRAINING, &a);
    assert!(fired_gate_at(TRAINING, &a));

    until("B after A drains", Duration::from_secs(20), async || {
        !busy(&shards.train_router(&b, 0.25, 5).await)
    })
    .await;
    assert!(shards.router(&b).is_some(), "B's router published");
    assert!(
        shards.router(&a).is_none(),
        "A's job was cancelled by its caller going away"
    );
    assert!(!router_file(dir.path(), &a).exists());
    assert_eq!(
        shards.memory().reserved_bytes(),
        baseline,
        "every job's credit back"
    );
}

/// A cancel that wins the decision: nothing published, the permit back
/// after the job ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_before_the_decision_publishes_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let a = scoped(3, "cm-cancel");
    index(&shards, 3, &a).await;
    let baseline = shards.memory().reserved_bytes();

    arm_gate_at(BEFORE, &a);
    let caller = {
        let (s, n) = (shards.clone(), a.clone());
        tokio::spawn(async move { s.reshard(&n, 0.25, 5, 3).await })
    };
    wait_reached(BEFORE, &a).await;
    caller.abort();
    let _ = caller.await;
    release_gate_at(BEFORE, &a);
    until("the permit back", Duration::from_secs(20), async || {
        !busy(&shards.train_router(&a, 0.25, 5).await)
    })
    .await;
    // The probe above trained and published once: what matters is what the
    // cancelled job left, so look before it - the cancelled reshard moved
    // nothing and published no router of its own (epoch 1 is the probe's).
    assert_eq!(
        shards.router(&a).map(|r| r.epoch),
        Some(1),
        "only the probe's router, the cancelled job's none"
    );
    assert_eq!(shards.memory().reserved_bytes(), baseline);
}

/// A publication that won: a cancel after it changes nothing, the commit
/// lands once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_after_publication_won_does_not_undo_it() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let a = scoped(4, "cm-won");
    index(&shards, 4, &a).await;

    arm_gate_at(WON, &a);
    let caller = {
        let (s, n) = (shards.clone(), a.clone());
        tokio::spawn(async move { s.train_router(&n, 0.25, 5).await })
    };
    wait_reached(WON, &a).await;
    caller.abort();
    let _ = caller.await;
    release_gate_at(WON, &a);
    until("the job ends", Duration::from_secs(20), async || {
        shards.router(&a).is_some()
    })
    .await;
    assert_eq!(
        shards.router(&a).map(|r| r.epoch),
        Some(1),
        "exactly one commit"
    );
    assert!(
        router_file(dir.path(), &a).exists(),
        "the commit is on disk"
    );
}

/// An index dropped and recreated while its job ran: the job refuses to
/// publish for the new incarnation, which keeps no router.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_for_a_recreated_index_publishes_nothing_for_the_new_one() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let a = scoped(5, "cm-stale");
    index(&shards, 5, &a).await;

    arm_gate_at(BEFORE, &a);
    let job = {
        let (s, n) = (shards.clone(), a.clone());
        tokio::spawn(async move { s.train_router(&n, 0.25, 5).await })
    };
    wait_reached(BEFORE, &a).await;
    shards.vindex_drop(&a, 5).await.unwrap();
    index(&shards, 5, &a).await;
    release_gate_at(BEFORE, &a);
    let got = job.await.unwrap();
    assert!(
        matches!(&got, Err(ShardError::InvalidRequest(m)) if m.contains("recreated")),
        "{got:?}"
    );
    assert!(
        shards.router(&a).is_none(),
        "the new incarnation got the old one's router"
    );
    assert!(!router_file(dir.path(), &a).exists());
}

/// A job failing after its caller left: no publication, permit and credit
/// back exactly.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_that_fails_after_its_caller_left_gives_everything_back() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let a = scoped(6, "cm-error");
    index(&shards, 6, &a).await;
    let baseline = shards.memory().reserved_bytes();

    arm_at(WriteFailpoint::PlacementJobError, &a);
    arm_gate_at(TRAINING, &a);
    let caller = {
        let (s, n) = (shards.clone(), a.clone());
        tokio::spawn(async move { s.train_router(&n, 0.25, 5).await })
    };
    wait_reached(TRAINING, &a).await;
    caller.abort();
    let _ = caller.await;
    release_gate_at(TRAINING, &a);
    until("the permit back", Duration::from_secs(20), async || {
        fired_at(WriteFailpoint::PlacementJobError, &a)
            && shards.memory().reserved_bytes() == baseline
    })
    .await;
    disarm_at(WriteFailpoint::PlacementJobError, &a);
    assert!(shards.router(&a).is_none());
    assert!(
        !busy(&shards.train_router(&a, 0.25, 5).await),
        "the permit came back"
    );
}

/// A training that panics: the caller hears a failure, nothing is
/// published, the permit and the credit come back once the task is over.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_that_panics_is_a_failure_and_releases_once_over() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let a = scoped(7, "cm-panic");
    index(&shards, 7, &a).await;
    let baseline = shards.memory().reserved_bytes();

    arm_at(WriteFailpoint::PlacementTrainingPanic, &a);
    let got = shards.train_router(&a, 0.25, 5).await;
    assert!(fired_at(WriteFailpoint::PlacementTrainingPanic, &a));
    disarm_at(WriteFailpoint::PlacementTrainingPanic, &a);
    assert!(
        matches!(&got, Err(ShardError::Storage(m)) if m.contains("training")),
        "{got:?}"
    );
    assert!(shards.router(&a).is_none());
    assert_eq!(shards.memory().reserved_bytes(), baseline);
    assert!(!busy(&shards.train_router(&a, 0.25, 5).await));
}

/// The router's save failing after the job won publication: the caller
/// gets that error, nothing claims success, the permit comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_commit_after_publication_won_is_reported_not_hidden() {
    let dir = tempfile::TempDir::new().unwrap();
    let shards = open(dir.path());
    let a = scoped(8, "cm-commit");
    index(&shards, 8, &a).await;

    arm_at(WriteFailpoint::RouterSave, &a);
    let got = shards.train_router(&a, 0.25, 5).await;
    assert!(fired_at(WriteFailpoint::RouterSave, &a));
    disarm_at(WriteFailpoint::RouterSave, &a);
    assert!(
        matches!(&got, Err(ShardError::Storage(m)) if m.contains("router save failed")),
        "{got:?}"
    );
    assert!(shards.router(&a).is_none(), "an unsaved router served");
    assert!(!router_file(dir.path(), &a).exists());
    assert!(!busy(&shards.train_router(&a, 0.25, 5).await));
}

/// Training parked on its thread does not hold the runtime: on a runtime of
/// one worker, a read completes meanwhile, and the training's thread is not
/// that worker.
#[test]
fn a_training_parked_on_its_thread_leaves_the_runtime_serving() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let a = scoped(9, "cm-runtime");
    let shards = rt.block_on(async {
        let shards = open(dir.path());
        index(&shards, 9, &a).await;
        shards
    });
    let worker = rt.block_on(async {
        tokio::spawn(async { std::thread::current().id() })
            .await
            .unwrap()
    });
    arm_gate_at(TRAINING, &a);
    let job = {
        let (s, n) = (shards.clone(), a.clone());
        rt.spawn(async move { s.train_router(&n, 0.25, 5).await })
    };
    rt.block_on(wait_reached(TRAINING, &a));
    let read = rt.block_on(async {
        let (s, n) = (shards.clone(), a.clone());
        tokio::time::timeout(
            Duration::from_secs(10),
            rt_spawned(async move { s.vget(&n, 3).await }),
        )
        .await
    });
    release_gate_at(TRAINING, &a);
    assert!(
        matches!(read, Ok(Ok(Some(_)))),
        "a read waited on the parked training: {read:?}"
    );
    assert_ne!(
        training_thread(&a),
        Some(worker),
        "the training ran on the runtime's worker"
    );
    assert!(rt.block_on(job).unwrap().is_ok());
}

async fn rt_spawned<T: Send + 'static>(
    f: impl std::future::Future<Output = T> + Send + 'static,
) -> T {
    tokio::spawn(f).await.unwrap()
}

mod cross_tenant {
    use super::*;
    use skeg_server::{AnonymousPolicy, Server, TenantBackend, TenantId};
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;
    use std::sync::Arc;

    struct Backend;
    fn id(user: &str) -> TenantId {
        TenantId::from_bytes([if user == "a" { 1 } else { 2 }; 16])
    }
    impl TenantBackend for Backend {
        fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
            ((user == "a" || user == "b") && password == b"pw").then(|| id(user))
        }
        fn has_tenant(&self, t: TenantId) -> bool {
            t == id("a") || t == id("b")
        }
        fn anonymous_policy(&self) -> AnonymousPolicy {
            AnonymousPolicy::Strict
        }
    }

    fn call(stream: &mut TcpStream, reader: &mut BufReader<TcpStream>, args: &[&str]) -> String {
        write!(stream, "*{}\r\n", args.len()).unwrap();
        for a in args {
            write!(stream, "${}\r\n{}\r\n", a.len(), a).unwrap();
        }
        read(reader)
    }

    /// One reply, its first line kept: what the assertions read.
    fn read(reader: &mut BufReader<TcpStream>) -> String {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let (marker, rest) = line.trim_end().split_at(1);
        match marker {
            "$" | "=" | "!" => {
                let n: i64 = rest.parse().unwrap();
                if n >= 0 {
                    let mut body = vec![0u8; n as usize + 2];
                    std::io::Read::read_exact(reader, &mut body).unwrap();
                }
            }
            "*" | "%" | "~" => {
                let n: usize = rest.parse().unwrap();
                for _ in 0..n * if marker == "%" { 2 } else { 1 } {
                    read(reader);
                }
            }
            _ => {}
        }
        line
    }

    /// Tenant A naming B's index - by its plain name, or by B's scope spelled
    /// out - reaches nothing of B's: refused before any job, B's files and
    /// rows as they were.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_tenant_s_placement_job_never_reaches_another_tenant_s_index() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 2, 1)
            .await
            .unwrap()
            .with_tenant_backend(Arc::new(Backend));
        let b_index = scoped(u128::from_le_bytes([2; 16]), "shared-name");
        index(server.shards(), u128::from_le_bytes([2; 16]), &b_index).await;
        let shards = server.shards().clone();
        let addr = server.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(server.run_resp3_until(async move {
            let _ = stopped.await;
            Ok(())
        }));
        let before = std::fs::read_dir(dir.path()).unwrap().count();
        let b_scope = b_index.split("::").next().unwrap().to_owned();
        let replies = tokio::task::spawn_blocking(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            call(&mut s, &mut r, &["HELLO", "3", "AUTH", "a", "pw"]);
            [
                call(&mut s, &mut r, &["SKEG.VINDEX.RESHARD", "shared-name"]),
                call(&mut s, &mut r, &["SKEG.VINDEX.OVERLAP", "shared-name"]),
                call(
                    &mut s,
                    &mut r,
                    &["SKEG.VINDEX.RESHARD", &format!("{b_scope}::shared-name")],
                ),
            ]
        })
        .await
        .unwrap();
        for id in [0u64, 7, ROWS - 1] {
            assert!(
                shards.vget(&b_index, id).await.unwrap().is_some(),
                "B's row {id}"
            );
        }
        let _ = stop.send(());
        let _ = tokio::time::timeout(Duration::from_secs(20), task).await;
        assert!(replies[0].contains("not found"), "{replies:?}");
        assert!(replies[1].contains("not found"), "{replies:?}");
        assert!(replies[2].contains("::"), "{replies:?}");
        assert!(shards.router(&b_index).is_none(), "B's index got a router");
        assert!(!router_file(dir.path(), &b_index).exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), before);
    }
}
