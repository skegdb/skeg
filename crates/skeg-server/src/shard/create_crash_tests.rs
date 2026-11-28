// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a crash can leave of a VINDEX CREATE, and what the next open makes of
//! it. A finite abstraction, not every crash state of the file system.
//!
//! One create runs on the product with probes at its steps: the intent
//! recorded and cleared (`R`, `C`, where the file is written), and on each
//! shard the create entered, the index made, the namespace certified and the
//! registry published (`S`, `D`, `V`, `G`). Each probe copies what its thread
//! owns: the base-level files, or that shard's directory. Some stages are
//! derived from those copies with the names and write order the code uses:
//! an empty index directory, one without CURRENT and delta log, a registry
//! temporary beside the old registry, an intent temporary. A composite state
//! is one coordinator stage and one stage per shard, admitted when it agrees
//! with the observed order between the coordinator and each shard; the
//! observed order is also checked against the required one.
//!
//! Per state: a writable open, a second writable open on its result, then a
//! CREATE of the name from a third; a read-only open on its own copy. Trees
//! are compared with the store closed. Presence is judged by
//! the listing and a point read, never by an empty search. Syncs are not
//! observed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tempfile::TempDir;

use super::legacy_store_tests::{DIM, made, v};
use super::registry::{VINDEX_REGISTRY, read_registry};
use super::{ShardError, ShardSet};
use crate::catalog_intent;

const NAME: &str = "fresh";
const KEEP: &str = "keep";
const KEEP_ROWS: u64 = 50;
/// The intent file's name, as `catalog_intent` writes it.
const INTENTS: &str = "catalog-intents";
const INCOMPLETE: &str = "crash exploration incomplete";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Thread {
    Coordinator,
    Shard(usize),
}

const COORDINATOR_EVENTS: [&str; 2] = ["R", "C"];
const SHARD_EVENTS: [&str; 4] = ["S", "D", "V", "G"];

struct Capture {
    root: PathBuf,
    images: PathBuf,
    events: Vec<(u64, Thread, &'static str, PathBuf)>,
}

static ARMED: parking_lot::Mutex<Vec<Capture>> = parking_lot::Mutex::new(Vec::new());
static CLOCK: AtomicU64 = AtomicU64::new(0);

/// A step of a create under an armed store: copies what the calling thread
/// owns, stamped with the global order.
pub(crate) fn probe(event: &'static str, dir: &Path) {
    let mut armed = ARMED.lock();
    let Some(c) = armed.iter_mut().find(|c| dir.starts_with(&c.root)) else {
        return;
    };
    let t = CLOCK.fetch_add(1, Ordering::SeqCst);
    let image = c.images.join(format!("{t}-{event}"));
    let thread = if dir == c.root {
        copy_base(dir, &image);
        Thread::Coordinator
    } else {
        copy_tree(dir, &image);
        let id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("shard-"));
        Thread::Shard(id.and_then(|n| n.parse().ok()).expect("a shard directory"))
    };
    c.events.push((t, thread, event, image));
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let kind = e.file_type().unwrap();
        assert!(!kind.is_symlink(), "the store holds a link");
        if kind.is_dir() {
            copy_tree(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

fn is_shard_dir(name: &str) -> bool {
    name.strip_prefix("shard-")
        .is_some_and(|n| n.parse::<usize>().is_ok())
}

/// The store's root without its shard directories.
fn copy_base(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if is_shard_dir(&e.file_name().to_string_lossy()) {
            continue;
        }
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

/// Every entry by path: its type, and a file's length and digest.
fn state(dir: &Path) -> BTreeMap<String, String> {
    use std::hash::Hasher;
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap();
            let (p, kind) = (e.path(), e.file_type().unwrap());
            let key = p.strip_prefix(dir).unwrap().display().to_string();
            let v = if kind.is_dir() {
                stack.push(p);
                "dir".to_owned()
            } else {
                let bytes = std::fs::read(&p).unwrap();
                let mut h = std::collections::hash_map::DefaultHasher::new();
                h.write(&bytes);
                format!("file {} {:x}", bytes.len(), h.finish())
            };
            out.insert(key, v);
        }
    }
    out
}

/// The registries and every `vindex-*` entry of the shards.
fn catalogue_state(root: &Path) -> BTreeMap<String, String> {
    state(root)
        .into_iter()
        .filter(|(k, _)| {
            let mut parts = Path::new(k).components();
            let first = parts
                .next()
                .map(|c| c.as_os_str().to_string_lossy().into_owned());
            let second = parts
                .next()
                .map(|c| c.as_os_str().to_string_lossy().into_owned());
            first.is_some_and(|f| is_shard_dir(&f))
                && second.is_some_and(|s| s.starts_with("vindex-"))
        })
        .collect()
}

fn decision(at: &Path) -> Option<Vec<String>> {
    let mut probes = super::OPEN_DECISIONS.lock();
    let i = probes.iter().position(|(p, ..)| p == at)?;
    Some(probes.remove(i).1)
}

fn drain(at: &Path) {
    while decision(at).is_some() {}
    super::recovery::PREFLIGHT_REMOVED
        .lock()
        .retain(|(p, _)| p != at);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coord {
    C0,
    C1,
    C2,
    C3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    S0,
    S1a,
    S1b,
    S2,
    S2c,
    S3,
    S5,
}

const COORDS: [Coord; 4] = [Coord::C0, Coord::C1, Coord::C2, Coord::C3];
const STAGES: [St; 7] = [St::S0, St::S1a, St::S1b, St::S2, St::S2c, St::S3, St::S5];

/// How many of its thread's events a stage comes after.
fn coord_prefix(c: Coord) -> usize {
    match c {
        Coord::C0 | Coord::C1 => 0,
        Coord::C2 => 1,
        Coord::C3 => 2,
    }
}

fn shard_prefix(s: St) -> usize {
    match s {
        St::S0 => 0,
        St::S1a | St::S1b => 1,
        St::S2 => 2,
        St::S2c | St::S3 => 3,
        St::S5 => 4,
    }
}

/// Event times: the coordinator's `R`, `C`, then per shard `S`, `D`, `V`, `G`.
struct Times {
    coordinator: [u64; 2],
    shards: Vec<[u64; 4]>,
}

/// The order the contract requires: R, then the shards in any order, then C.
fn required(n: usize) -> Times {
    Times {
        coordinator: [0, 10],
        shards: vec![[1, 2, 3, 4]; n],
    }
}

/// Admitted when no event in the state follows, in `times`, an event of the
/// other side the state does not contain. Shards are unordered among
/// themselves.
fn admitted(times: &Times, c: Coord, ss: &[St]) -> bool {
    let pc = coord_prefix(c);
    for (i, s) in ss.iter().enumerate() {
        let ps = shard_prefix(*s);
        for (k, tc) in times.coordinator.iter().enumerate() {
            for (j, ts) in times.shards[i].iter().enumerate() {
                let (in_c, in_s) = (k < pc, j < ps);
                if (tc < ts && in_s && !in_c) || (ts < tc && in_c && !in_s) {
                    return false;
                }
            }
        }
    }
    true
}

fn composites(n: usize, times: &Times, slice: Option<St>) -> Vec<(Coord, Vec<St>)> {
    let mut out = Vec::new();
    for c in COORDS {
        let mut ss = vec![St::S0; n];
        loop {
            if slice.is_none_or(|x| ss[0] == x) && admitted(times, c, &ss) {
                out.push((c, ss.clone()));
            }
            // next tuple
            let mut i = 0;
            loop {
                if i == n {
                    break;
                }
                let at = STAGES.iter().position(|s| *s == ss[i]).unwrap();
                if at + 1 < STAGES.len() {
                    ss[i] = STAGES[at + 1];
                    break;
                }
                ss[i] = St::S0;
                i += 1;
            }
            if i == n {
                break;
            }
        }
    }
    out
}

struct Observed {
    _dir: TempDir,
    fixture: PathBuf,
    images: BTreeMap<(Thread, &'static str), PathBuf>,
    times: Option<Times>,
    /// Order failures and missing probes, kept apart.
    order: Vec<String>,
    missing: Vec<String>,
    keep_rows: Vec<Option<Vec<f32>>>,
    keep_tags: BTreeMap<u64, Vec<u8>>,
}

async fn keep_answers(
    s: &ShardSet,
) -> Result<(Vec<Option<Vec<f32>>>, BTreeMap<u64, Vec<u8>>), String> {
    let mut rows = Vec::new();
    for id in 0..KEEP_ROWS {
        rows.push(
            s.vget(KEEP, id)
                .await
                .map_err(|e| format!("vget {KEEP} {id}: {e}"))?,
        );
    }
    let hits = s
        .vsearch(KEEP, v(0), KEEP_ROWS as usize, 128, 0, true, None)
        .await
        .map_err(|e| format!("search {KEEP}: {e}"))?;
    let tags = hits
        .iter()
        .filter_map(|(id, _, p)| p.as_ref().map(|p| (*id, p.to_vec())))
        .collect();
    Ok((rows, tags))
}

/// One create on a fixture holding `keep`, its steps copied as they happen.
async fn capture(n: usize) -> Observed {
    let dir = TempDir::new().unwrap();
    let fixture = dir.path().join("fixture");
    std::fs::create_dir(&fixture).unwrap();
    made(&fixture, n, KEEP).await;
    let store = dir.path().join("store");
    copy_tree(&fixture, &store);
    let images = dir.path().join("images");
    std::fs::create_dir(&images).unwrap();

    let s = ShardSet::open(&store, n).unwrap();
    drain(&store);
    let (keep_rows, keep_tags) = keep_answers(&s).await.unwrap();
    assert_eq!(keep_tags.len(), 40, "fixture: keep's payloads");
    ARMED.lock().push(Capture {
        root: store.clone(),
        images,
        events: Vec::new(),
    });
    let created = s.vindex_create(NAME, DIM, 1, 1).await;
    let events = {
        let mut armed = ARMED.lock();
        let i = armed.iter().position(|c| c.root == store).unwrap();
        armed.remove(i).events
    };
    created.unwrap();
    s.shutdown().await.unwrap();

    let mut order = Vec::new();
    let mut missing = Vec::new();
    let mut images = BTreeMap::new();
    let mut at = BTreeMap::new();
    let mut sequence: BTreeMap<Thread, Vec<&str>> = BTreeMap::new();
    for (t, thread, event, image) in events {
        sequence.entry(thread).or_default().push(event);
        if at.insert((thread, event), t).is_some() {
            order.push(format!("order: {event} on {thread:?} more than once"));
        }
        images.entry((thread, event)).or_insert(image);
    }
    let mut want = vec![(Thread::Coordinator, &COORDINATOR_EVENTS[..])];
    want.extend((0..n).map(|i| (Thread::Shard(i), &SHARD_EVENTS[..])));
    for (thread, events) in &want {
        for e in *events {
            if !at.contains_key(&(*thread, *e)) {
                missing.push(format!("probe {e} on {thread:?} did not fire"));
            }
        }
        let seen = sequence.get(thread).cloned().unwrap_or_default();
        let mut sorted = seen.clone();
        sorted.sort_by_key(|e| events.iter().position(|x| x == e));
        if seen != sorted {
            order.push(format!("order: {thread:?} ran {seen:?}"));
        }
    }
    let times = missing.is_empty().then(|| Times {
        coordinator: [
            at[&(Thread::Coordinator, "R")],
            at[&(Thread::Coordinator, "C")],
        ],
        shards: (0..n)
            .map(|i| SHARD_EVENTS.map(|e| at[&(Thread::Shard(i), e)]))
            .collect(),
    });
    if let Some(t) = &times {
        for (i, s) in t.shards.iter().enumerate() {
            if s[0] < t.coordinator[0] {
                order.push(format!(
                    "order: shard {i} entered the create before the intent was recorded"
                ));
            }
            if t.coordinator[1] < s[3] {
                order.push(format!(
                    "order: the intent was cleared before shard {i} published its registry"
                ));
            }
        }
    }
    Observed {
        _dir: dir,
        fixture,
        images,
        times,
        order,
        missing,
        keep_rows,
        keep_tags,
    }
}

impl Observed {
    fn image(&self, thread: Thread, event: &'static str) -> &Path {
        &self.images[&(thread, event)]
    }

    fn build(&self, c: Coord, ss: &[St], at: &Path) {
        match c {
            Coord::C0 => copy_base(&self.fixture, at),
            Coord::C1 => {
                copy_base(&self.fixture, at);
                let intent = self.image(Thread::Coordinator, "R").join(INTENTS);
                std::fs::copy(intent, at.join(format!("{INTENTS}.tmp"))).unwrap();
            }
            Coord::C2 => copy_base(self.image(Thread::Coordinator, "R"), at),
            Coord::C3 => copy_base(self.image(Thread::Coordinator, "C"), at),
        }
        for (i, s) in ss.iter().enumerate() {
            let sdir = at.join(format!("shard-{i}"));
            let vdir = sdir.join(format!("vindex-{NAME}"));
            let img = |e| self.image(Thread::Shard(i), e);
            match s {
                St::S0 => copy_tree(&self.fixture.join(format!("shard-{i}")), &sdir),
                St::S1a => {
                    copy_tree(&self.fixture.join(format!("shard-{i}")), &sdir);
                    std::fs::create_dir(&vdir).unwrap();
                }
                St::S1b => {
                    copy_tree(&self.fixture.join(format!("shard-{i}")), &sdir);
                    copy_tree(&img("D").join(format!("vindex-{NAME}")), &vdir);
                    std::fs::remove_file(vdir.join("CURRENT")).unwrap();
                    std::fs::remove_file(vdir.join("delta.log")).unwrap();
                }
                St::S2 => copy_tree(img("D"), &sdir),
                St::S2c => copy_tree(img("V"), &sdir),
                St::S3 => {
                    copy_tree(img("V"), &sdir);
                    std::fs::copy(
                        img("G").join(VINDEX_REGISTRY),
                        sdir.join(format!("{VINDEX_REGISTRY}.tmp")),
                    )
                    .unwrap();
                }
                St::S5 => copy_tree(img("G"), &sdir),
            }
        }
    }

    fn keep_entries(&self, root: &Path, n: usize) -> Vec<String> {
        let mut out = Vec::new();
        for i in 0..n {
            let entry = |r: &Path| {
                read_registry(&r.join(format!("shard-{i}")))
                    .ok()
                    .and_then(|es| es.into_iter().find(|e| e.name == KEEP))
                    .map(|e| (e.dim, e.kind, e.generation.get()))
            };
            if entry(root) != entry(&self.fixture) {
                out.push(format!("P4: keep's registry entry on shard {i} changed"));
            }
        }
        out
    }

    async fn keep_intact(&self, s: &ShardSet, tag: &str) -> Vec<String> {
        match keep_answers(s).await {
            Ok((rows, tags)) => {
                let mut out = Vec::new();
                if rows != self.keep_rows {
                    out.push(format!("P4 ({tag}): keep's rows differ"));
                }
                if tags != self.keep_tags {
                    out.push(format!("P4 ({tag}): keep's payloads differ"));
                }
                out
            }
            Err(e) => vec![format!("P4 ({tag}): keep does not answer: {e}")],
        }
    }
}

/// Present: listed with every shard resident and a point read answers.
/// Absent: not listed and a point read refuses with `NotFound` for the
/// name. Any other answer, another error included, is neither.
fn classify(
    listed: Option<u32>,
    read: &Result<Option<Vec<f32>>, ShardError>,
    n: usize,
) -> Result<bool, String> {
    match (listed, read) {
        (Some(r), Ok(_)) if r as usize == n => Ok(true),
        (None, Err(ShardError::NotFound { index })) if index == NAME => Ok(false),
        _ => Err(format!(
            "neither present nor absent: listed on {listed:?} shards, point read {read:?}"
        )),
    }
}

async fn presence(s: &ShardSet, n: usize) -> Result<bool, String> {
    let listed = s
        .vindex_list()
        .await
        .map_err(|e| format!("list: {e}"))?
        .into_iter()
        .find(|r| r.name == NAME)
        .map(|r| r.shards_resident);
    classify(listed, &s.vget(NAME, 0).await, n)
}

/// The contract's reference for a read-only open, from the stages alone: it
/// is blocked when the intent is durable and some shard's published registry
/// lists the name (s5); everywhere else it opens.
fn read_only_blocked(c: Coord, ss: &[St]) -> bool {
    c == Coord::C2 && ss.contains(&St::S5)
}

/// A read-only open's outcome against the reference: a blocked state must be
/// refused over the intent, any other must open.
fn judge_read_only(c: Coord, ss: &[St], outcome: &Result<(), String>) -> Option<String> {
    let blocked = read_only_blocked(c, ss);
    match outcome {
        Ok(()) if blocked => Some("P5: read-only opened a durable intent on a listed name".into()),
        Err(e) if !blocked => Some(format!(
            "P5: read-only refused where nothing is blocked: {e}"
        )),
        Err(e) if !e.contains("unfinished catalogue operation") => {
            Some(format!("P5: read-only refused, not over the intent: {e}"))
        }
        _ => None,
    }
}

fn lists(root: &Path, i: usize) -> bool {
    read_registry(&root.join(format!("shard-{i}")))
        .is_ok_and(|es| es.iter().any(|e| e.name == NAME))
}

/// Every property of one state; each failure names its property.
async fn check(obs: &Observed, n: usize, c: Coord, ss: &[St], work: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let present = c == Coord::C3;
    let copy = |tag: &str| {
        let root = work.join(tag);
        obs.build(c, ss, &root);
        root
    };

    // Read-only.
    let r = copy("read-only");
    let before = state(&r);
    let ro = ShardSet::open_mode_with_workers(&r, n, true, super::legacy_store_tests::TIER, 0);
    drain(&r);
    let outcome = match ro {
        Ok(s) => {
            match presence(&s, n).await {
                Ok(p) if p != present => out.push(format!(
                    "P5: read-only, present {p}, the persisted commit point says {present}"
                )),
                Err(e) => out.push(format!("P5: read-only, {e}")),
                Ok(_) => {}
            }
            out.extend(obs.keep_intact(&s, "read-only").await);
            s.shutdown().await.unwrap();
            Ok(())
        }
        Err(e) => Err(e.to_string()),
    };
    out.extend(judge_read_only(c, ss, &outcome));
    if state(&r) != before {
        out.push("P5: a read-only open changed the persistent state".into());
    }

    // Writable open of the copy.
    let w = copy("writable");
    let opened = ShardSet::open(&w, n);
    drain(&w);
    let s = match opened {
        Ok(s) => s,
        Err(e) => {
            out.push(format!("P1: the writable open failed: {e}"));
            if present {
                out.push("P3: the persisted commit is not served: the open failed".into());
            }
            return out;
        }
    };
    let listed = (0..n).filter(|i| lists(&w, *i)).count();
    let dirs = (0..n)
        .filter(|i| w.join(format!("shard-{i}/vindex-{NAME}")).exists())
        .count();
    if listed != 0 && listed != n {
        out.push(format!("P2: listed on {listed} of {n} shards"));
    }
    if listed == 0 && dirs > 0 {
        out.push(format!(
            "P2: unlisted everywhere, a directory left on {dirs} shards"
        ));
    }
    match presence(&s, n).await {
        Ok(p) if p != present => out.push(format!(
            "P3: present {p}, the persisted commit point says {present}"
        )),
        Err(e) => out.push(format!("P3: {e}")),
        Ok(_) => {}
    }
    out.extend(obs.keep_intact(&s, "writable").await);
    out.extend(obs.keep_entries(&w, n));
    if !catalog_intent::pending(&w).is_ok_and(|p| p.is_empty()) {
        out.push("P4: an intent is left after the open".into());
    }
    s.shutdown().await.unwrap();

    // Second writable open, before any CREATE.
    let after_w1 = catalogue_state(&w);
    let opened = ShardSet::open(&w, n);
    let decided = decision(&w);
    drain(&w);
    let s = match opened {
        Ok(s) => s,
        Err(e) => {
            out.push(format!("P6: the second open failed: {e}"));
            return out;
        }
    };
    match decided {
        Some(in_flight) if !in_flight.is_empty() => {
            out.push(format!("P6: the second open decided {in_flight:?}"))
        }
        None => out.push("P6: the second open's decision was not observed".into()),
        Some(_) => {}
    }
    s.shutdown().await.unwrap();
    let after_w2 = catalogue_state(&w);
    if after_w2 != after_w1 {
        out.push("P6: the second open changed registries or index directories".into());
    }

    // CREATE on the recovered result, from a third open.
    let s = match ShardSet::open(&w, n) {
        Ok(s) => s,
        Err(e) => {
            out.push(format!("P2: the open for the CREATE failed: {e}"));
            return out;
        }
    };
    drain(&w);
    let mut duplicate = false;
    match presence(&s, n).await {
        Ok(false) => match s.vindex_create(NAME, DIM, 1, 1).await {
            Ok(()) => {
                if presence(&s, n).await != Ok(true) {
                    out.push("P2: created after recovery, but not served".into());
                }
            }
            Err(e) => out.push(format!("P2: absent after recovery, CREATE failed: {e}")),
        },
        Ok(true) => {
            duplicate = true;
            match s.vindex_create(NAME, DIM, 1, 1).await {
                Err(ShardError::AlreadyExists(_)) => {}
                other => out.push(format!(
                    "P2: present after recovery, CREATE answered {:?}",
                    other.err()
                )),
            }
        }
        Err(e) => out.push(format!("P2: after the second open, {e}")),
    }
    s.shutdown().await.unwrap();
    if duplicate && catalogue_state(&w) != after_w2 {
        out.push("P2: the refused duplicate changed registries or index directories".into());
    }
    out
}

async fn explore(n: usize, slice: Option<St>) {
    let obs = capture(n).await;
    if !obs.missing.is_empty() {
        panic!("{INCOMPLETE}: {:?}", obs.missing);
    }
    let times = obs.times.as_ref().unwrap();
    let states = composites(n, times, slice);
    let baseline = composites(n, &required(n), slice).len();
    let work = TempDir::new().unwrap();
    let mut failures = obs.order.clone();
    for (k, (c, ss)) in states.iter().enumerate() {
        let at = work.path().join(k.to_string());
        for f in check(&obs, n, *c, ss, &at).await {
            failures.push(format!("{c:?} {ss:?}: {f}"));
        }
        let _ = std::fs::remove_dir_all(&at);
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        states.len() == baseline,
        "{INCOMPLETE}: reached {}, the baseline has {baseline}",
        states.len()
    );
}

#[tokio::test]
async fn one_shard() {
    explore(1, None).await;
}

macro_rules! two_shards {
    ($($test:ident: $stage:expr;)*) => {$(
        #[tokio::test]
        async fn $test() {
            explore(2, Some($stage)).await;
        }
    )*};
}

two_shards! {
    two_shards_shard_0_at_s0: St::S0;
    two_shards_shard_0_at_s1a: St::S1a;
    two_shards_shard_0_at_s1b: St::S1b;
    two_shards_shard_0_at_s2: St::S2;
    two_shards_shard_0_at_s2c: St::S2c;
    two_shards_shard_0_at_s3: St::S3;
    two_shards_shard_0_at_s5: St::S5;
}

/// The baseline's count, from the required order: 2 + 7^n + 1.
#[test]
fn the_baseline_has_62_states() {
    let one = composites(1, &required(1), None).len();
    let two = composites(2, &required(2), None).len();
    assert_eq!((one, two), (10, 52));
}

/// The oracle: a persisted commit with shard-1's registry never
/// published is reported by P3.
#[tokio::test]
async fn the_oracle_sees_a_lost_commit() {
    let obs = capture(2).await;
    assert!(
        obs.missing.is_empty() && obs.order.is_empty(),
        "{:?} {:?}",
        obs.missing,
        obs.order
    );
    let work = TempDir::new().unwrap();
    let failures = check(&obs, 2, Coord::C3, &[St::S5, St::S3], work.path()).await;
    assert!(
        failures.iter().any(|f| f.starts_with("P3")),
        "a lost commit went unseen: {failures:?}"
    );
}

/// The oracle: absence needs `NotFound` for the name; another error, or
/// `NotFound` for another name, is neither present nor absent.
#[test]
fn the_oracle_refuses_an_error_as_absence() {
    let missing = Err(ShardError::NotFound {
        index: NAME.to_owned(),
    });
    assert_eq!(classify(None, &missing, 2), Ok(false));
    let storage = Err(ShardError::Storage("disk unreadable".into()));
    assert!(
        classify(None, &storage, 2).is_err(),
        "a storage error passed as absence"
    );
    let other = Err(ShardError::NotFound {
        index: KEEP.to_owned(),
    });
    assert!(
        classify(None, &other, 2).is_err(),
        "another name's NotFound passed as absence"
    );
}

/// O3, the oracle: a read-only refusal over the intent where the reference
/// blocks nothing is reported, as is an open where it blocks.
#[test]
fn the_oracle_sees_a_false_read_only_refusal() {
    let refused = Err("a read-only open: unfinished catalogue operation on 'fresh'".to_owned());
    assert!(
        judge_read_only(Coord::C3, &[St::S5, St::S5], &refused).is_some(),
        "a refusal of a committed index passed"
    );
    assert!(
        judge_read_only(Coord::C2, &[St::S3, St::S0], &refused).is_some(),
        "a refusal of an unlisted intent passed"
    );
    assert!(
        judge_read_only(Coord::C2, &[St::S5, St::S0], &Ok(())).is_some(),
        "an open over a listed intent passed"
    );
    assert!(
        judge_read_only(Coord::C2, &[St::S5, St::S0], &refused).is_none(),
        "the expected refusal was flagged"
    );
    assert!(
        judge_read_only(Coord::C3, &[St::S5, St::S5], &Ok(())).is_none(),
        "the expected open was flagged"
    );
}
